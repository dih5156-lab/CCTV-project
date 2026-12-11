"""완료된 재시작 복구 증거가 같은 실행에서만 다음 자동 인계를 허용하는지 확인한다."""

import copy
import json
import sqlite3
import uuid

import pytest

from runners.run_edge_orchestration import build_parser
from src.services.edge_auto_handoff import EdgeAutoHandoff
from src.services.edge_handoff import EdgeHandoff
from tests.test_edge_auto_handoff import automatic as automatic  # noqa: F401
from tests.test_edge_auto_handoff import warmup
from tests.test_edge_handoff import Steps
from tests.test_edge_handoff import handoff_lab as handoff_lab  # noqa: F401
from tests.test_edge_ownership import lab as lab  # noqa: F401


@pytest.fixture(params=["jetson-a", "jetson-b"])
def recovered(automatic, tmp_path, request):
    env, source = automatic, request.param
    peers = env.make(tmp_path / "peers")
    if source == "jetson-b":
        assert peers.run("camera_1", source, "lab-v1", stop=Steps())["status"] == "complete"
    old = copy.deepcopy(env.lab.store.camera("camera_1")["active"])
    service = env.lab.nodes[source]["report"]["service"]
    service.update(status="stopped", ready=False)
    assert EdgeHandoff._matches(service, old)
    stopped = copy.deepcopy(service)
    new_boot = str(uuid.uuid4())
    service.update(supervisor_boot_id=new_boot, assignment_id=None, epoch=0,
                   session_id=None, activation=None)

    class Recovery(EdgeHandoff):
        """장비 복구 실행기처럼 확인된 구세대 정지 후 새 세대를 시작한다."""

        def _advance(self):
            initial = self.state["controller_boot_id"] is None
            answer = super()._advance()
            if initial and not answer:
                self.state.update(assignment=None, previous=old, recovery={
                    "previous": old, "new_boot_id": new_boot,
                })
                self._save()
            return answer

        def _stop_execution(self, name, assignment):
            if name == "stop_previous" and assignment == old:
                assert stopped["status"] == "stopped" and self._matches(stopped, old)
                return "stopped"
            return super()._stop_execution(name, assignment)

    directory = tmp_path / "completed"
    with_recovery = Recovery(directory, peers.controller, peers.nodes,
                             config_id="test-config", clock=lambda: env.lab.clock.now)
    try:
        assert with_recovery.run("camera_1", source, "lab-v1", stop=Steps())["status"] == "complete"
        state = copy.deepcopy(with_recovery.state)
    finally:
        with_recovery.close()
        peers.close()
    target = next(node for node in env.lab.nodes if node != source)
    env.resources[source]["gpu_percent"] = 99
    env.resources[target] = dict(cpu_percent=10, gpu_percent=10, memory_percent=20)
    env.refresh()

    def make(*, proof=directory, node=source, root=None):
        task = EdgeAutoHandoff(
            root or tmp_path / "auto", peers.controller, peers.nodes, env.policy,
            config_id="test-config", local_node_id=node, completed_handoff=proof,
            clock=lambda: env.lab.clock.now, monotonic=lambda: env.monotonic,
            shared_mode=False,
        )
        env.created.append(task)
        return task

    return env, source, target, directory, state, make


def rewrite(directory, state):
    with sqlite3.connect(directory / "handoff.sqlite3") as db:
        db.execute("UPDATE operation SET body=? WHERE id=1", (json.dumps(state),))


def test_completed_restart_allows_next_transfer_but_keeps_off_and_cooldown(recovered):
    env, source, target, directory, state, make = recovered
    task = make()
    assert task.step(Steps())["status"] == "disabled"
    task.control(task.root, "on")
    assert task.step(Steps())["reason"] == "ownership_cooldown"
    env.refresh(61)
    warmup(env, task)
    assert task.step(Steps())["status"] == "complete"
    assert env.lab.store.camera("camera_1")["active"]["node_id"] == target
    assert task.decision["outcome"]["previous_stop"] == "stopped"
    assert [item[0] for item in env.stops][-1] == source


@pytest.mark.parametrize("changed", ["no_proof", "controller", "previous", "session", "activation", "epoch", "stale"])
def test_recovery_proof_cannot_authorize_different_execution(recovered, changed):
    env, source, target, directory, state, make = recovered
    task = make(proof=None if changed == "no_proof" else directory)
    task.control(task.root, "on")
    assert task.step(Steps())["reason"] == "ownership_cooldown"
    env.refresh(61)
    current = env.lab.store.result_progress("camera_1")
    entries = copy.deepcopy(list(env.lab.nodes.values()))
    if changed == "controller":
        current["controller_boot_id"] = "another-controller"
    elif changed == "previous":
        current["previous_assignment"]["supervisor_boot_id"] = "another-previous-boot"
    elif changed in ("session", "activation", "epoch"):
        key = {"session": "session_id", "activation": "activation_id", "epoch": "epoch"}[changed]
        current["active"][key] = 100 if key == "epoch" else "changed"
    elif changed == "stale":
        next(entry for entry in entries if entry["node_id"] == source)["freshness"] = "offline"
    # 앞선 cooldown/현재 실행 검사를 통과시켜 복구 연결 대조 자체가 차단하는지 확인한다.
    owner = current["active"]
    task.observed_local_owner = (current["controller_boot_id"], owner["assignment_id"], owner["epoch"])
    live = next(entry for entry in entries if entry["node_id"] == source)["report"]["service"]
    live.update(epoch=owner["epoch"], session_id=owner["session_id"])
    live["activation"]["activation_id"] = owner["activation_id"]
    decision, reason = task._candidate(current, entries)
    assert decision is None
    assert reason == ("report_not_fresh" if changed == "stale" else "previous_execution_not_stopped")
    assert task.decision is None


@pytest.mark.parametrize("field,value", [
    ("status", "waiting_for_result"), ("previous_stop", "replaced"),
    ("rollback", {}), ("proof", None), ("recovery", None),
    ("recovery.new_boot_id", "wrong-boot"), ("target_boot_id", "wrong-boot"),
    ("activated.expected_id", "wrong-assignment"), ("activated.node_id", "wrong-node"),
    ("proof.event_sequence", 0), ("proof.sha256", "not-a-sha"),
])
def test_incomplete_journal_is_rejected(recovered, field, value):
    env, source, target, directory, state, make = recovered
    parent, _, key = field.rpartition(".")
    (state[parent] if parent else state)[key] = value
    rewrite(directory, state)
    with pytest.raises(ValueError):
        make()


def test_evidence_identity_and_storage_are_checked(recovered, tmp_path):
    env, source, target, directory, state, make = recovered
    with pytest.raises(ValueError, match="local node"):
        make(node=target)
    lock = env.make(directory)
    try:
        with pytest.raises(BlockingIOError):
            make()
    finally:
        lock.close()
    db = directory / "handoff.sqlite3"
    db.chmod(0o666)
    with pytest.raises(ValueError, match="owner-only"):
        make()
    db.chmod(0o600)
    saved = directory / "saved.sqlite3"
    db.rename(saved)
    db.symlink_to(saved)
    with pytest.raises(ValueError, match="symlinks"):
        make()
    db.unlink()
    saved.rename(db)
    with sqlite3.connect(db) as connection:
        connection.execute("PRAGMA application_id=123")
    with pytest.raises(ValueError, match="not a handoff"):
        make()


def test_recovery_identity_is_bound_to_automatic_journal(recovered):
    env, source, target, directory, state, make = recovered
    task = make()
    task.close()
    state["activated"]["session_id"] = str(uuid.uuid4())
    rewrite(directory, state)
    with pytest.raises(ValueError, match="another configuration"):
        make()


def test_cli_accepts_completed_handoff():
    args = build_parser().parse_args([
        "auto", "--node-id", "jetson-a", "--config", "peers.json", "--policy", "policy.json",
        "--state-dir", "auto", "--completed-handoff", "completed-recovery",
    ])
    assert str(args.completed_handoff) == "completed-recovery"


def test_completed_evacuation_proof_unblocks_failback_only_when_restarted_node_is_stopped(automatic, tmp_path):
    # 장애 대피(previous_stop=node_down) 후 재기동된 원소속 노드가 새 boot에서 stopped·비배정 상태일 때만 자동 복귀를 허용한다.
    env = automatic
    evac_dir = tmp_path / "evac-handoff"
    evac = env.make(evac_dir)
    env.lab.nodes["jetson-a"]["received_at"] = "2020-01-01T00:00:00+00:00"
    orig_stop = evac._stop_execution

    def stop_down(name, assignment):
        if name == "stop_previous":
            return "node_down"
        return orig_stop(name, assignment)

    evac._stop_execution = stop_down
    try:
        out = evac.run("camera_1", "jetson-b", "lab-v1", stop=Steps(), allow_down_previous=True)
        assert out["status"] == "complete"
        assert out["previous_stop"] == "node_down"
    finally:
        evac.close()

    new_boot_a = str(uuid.uuid4())
    env.lab.nodes["jetson-a"]["report"]["service"].update(
        supervisor_boot_id=new_boot_a,
        status="stopped",
        ready=False,
        assignment_id=None,
        epoch=0,
        session_id=None,
        activation=None,
    )
    env.resources["jetson-b"]["gpu_percent"] = 99
    env.resources["jetson-a"] = dict(cpu_percent=10, gpu_percent=10, memory_percent=20)
    env.refresh()

    task = EdgeAutoHandoff(
        tmp_path / "auto-b",
        evac.controller,
        evac.nodes,
        env.policy,
        config_id="test-config",
        local_node_id="jetson-b",
        clock=lambda: env.lab.clock.now,
        monotonic=lambda: env.monotonic,
        shared_mode=False,
    )
    env.created.append(task)
    task.control(task.root, "on")
    assert task.step(Steps())["reason"] == "ownership_cooldown"
    env.refresh(61)

    assert task.step(Steps())["reason"] == "previous_execution_not_stopped"

    task.register_completed_evacuation(evac_dir)
    env.lab.nodes["jetson-a"]["report"]["service"]["status"] = "running"
    assert task.step(Steps())["reason"] == "previous_execution_not_stopped"

    env.lab.nodes["jetson-a"]["report"]["service"].update(
        status="stopped",
        ready=False,
        session_id=None,
        # 복귀 첫 시도가 드레인 타임아웃 등으로 abort·정지되면 EdgeService에 후보 assignment_id가 남는다.
        assignment_id="aborted-failback-candidate",
        epoch=99,
    )
    warmup(env, task)
    assert task.step(Steps())["status"] == "complete"
    assert env.lab.store.camera("camera_1")["active"]["node_id"] == "jetson-a"
