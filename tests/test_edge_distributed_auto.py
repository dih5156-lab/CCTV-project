"""같은 자동 실행기로 네 노드가 담당권을 주고받는 경계를 검사한다."""

import copy
import itertools

import pytest

from runners.run_edge_orchestration import build_parser
from src.services.edge_auto_handoff import EdgeAutoHandoff
from src.services.edge_shared_owner.owner_http_store import SharedOwnerStore
from tests.test_edge_auto_handoff import automatic as automatic  # noqa: F401
from tests.test_edge_auto_handoff import warmup
from tests.test_edge_handoff import Steps
from tests.test_edge_handoff import handoff_lab as handoff_lab  # noqa: F401
from tests.test_edge_ownership import activate, prepare, result
from tests.test_edge_ownership import lab as lab  # noqa: F401
from tests.test_edge_shared_multi_node_selection import fleet as fleet  # noqa: F401
from tests.test_edge_shared_partitioned_storage import store as store  # noqa: F401
from tests.test_edge_shared_prepare_policy import (
    no_external as no_external,  # noqa: F401
)

NODES = ("jetson-a", "jetson-b", "jetson-c", "jetson-d")


def local_runner(env, root, node_id):
    """각 노드는 독립 journal과 같은 담당권 저장소를 사용한다."""
    peers = env.make(root / "peers")
    try:
        task = EdgeAutoHandoff(
            root / "automatic", peers.controller, peers.nodes, env.policy,
            config_id="distributed-test", local_node_id=node_id,
            clock=lambda: env.lab.clock.now, monotonic=lambda: env.monotonic,
            shared_mode=False,
        )
    finally:
        peers.close()
    env.created.append(task)
    task.control(task.root, "on")
    return task


@pytest.mark.parametrize("source,target", itertools.permutations(NODES, 2))
def test_all_twelve_directions_transfer_decision_authority(fleet, store, tmp_path, source, target):
    env = fleet
    original = env.lab.store
    env.lab.store = SharedOwnerStore(store, original.boot_id, original)
    try:
        first, _ = prepare(env.lab, source)
        activate(env.lab, first)
        for name in NODES:
            env.resources[name] = dict(cpu_percent=80, gpu_percent=80, memory_percent=30)
            env.lab.nodes[name]["report"]["service"]["status"] = "running" if name == source else "stopped"
        env.resources[source]["gpu_percent"] = 99
        env.resources[target] = dict(cpu_percent=10, gpu_percent=10, memory_percent=30)
        env.refresh()
        tasks = {name: local_runner(env, tmp_path / name, name) for name in NODES}
        for name, task in tasks.items():
            reason = "ownership_cooldown" if name == source else "not_local_owner"
            assert task.step(Steps())["reason"] == reason
        env.refresh(61)
        warmup(env, tasks[source])
        assert tasks[source].step(Steps())["status"] == "complete"
        assert env.lab.store.camera("camera_1")["active"]["node_id"] == target
        assert tasks[source].decision["outcome"]["previous_stop"] == "stopped"

        # 새 담당은 기존 과부하 창을 승계하지 않고 되넘김 대기부터 시작한다.
        env.resources[source] = dict(cpu_percent=10, gpu_percent=10, memory_percent=30)
        env.resources[target]["gpu_percent"] = 99
        env.refresh()
        assert tasks[target].step(Steps())["reason"] == "ownership_cooldown"
        env.refresh(61)
        assert tasks[source].step(Steps())["reason"] == "not_local_owner"
        warmup(env, tasks[target])
        assert tasks[target].step(Steps())["status"] == "complete"
        assert env.lab.store.camera("camera_1")["active"]["node_id"] == source
        for name in set(NODES) - {source, target}:
            assert tasks[name].step(Steps())["reason"] == "not_local_owner"
            assert tasks[name].db.execute("SELECT COUNT(*) FROM decisions").fetchone()[0] == 0
    finally:
        env.lab.store = original


def test_node_identity_is_bound_to_journal_and_must_be_configured(fleet, tmp_path):
    root = tmp_path / "identity"
    task = local_runner(fleet, root, "jetson-a")
    task.close()
    with pytest.raises(ValueError, match="another configuration"):
        local_runner(fleet, root, "jetson-b")
    with pytest.raises(ValueError, match="local node"):
        local_runner(fleet, tmp_path / "bad", "jetson-x")


def test_restart_does_not_skip_owner_cooldown(fleet, tmp_path):
    root = tmp_path / "restart"
    task = local_runner(fleet, root, "jetson-a")
    assert task.step(Steps())["reason"] == "ownership_cooldown"
    fleet.refresh(61)
    task.close()
    task = local_runner(fleet, root, "jetson-a")
    assert task.step(Steps())["reason"] == "ownership_cooldown"
    assert task.decision is None


def test_cli_accepts_local_identity():
    args = build_parser().parse_args([
        "auto", "--node-id", "jetson-d", "--config", "peers.json",
        "--policy", "policy.json", "--state-dir", "state",
    ])
    assert args.node_id == "jetson-d"


@pytest.mark.parametrize("previous_state", ["running", "stale", "restarted", "missing"])
def test_old_owner_resumes_inflight_cleanup_after_authority_moves(fleet, tmp_path, previous_state):
    env = fleet
    root = tmp_path / "resume"
    task = local_runner(env, root, "jetson-a")
    assert task.step(Steps())["reason"] == "ownership_cooldown"
    env.refresh(61)
    warmup(env, task)
    stop = Steps()

    def interrupt(node, method, path, payload, answer):
        if node is None and method == "POST" and path.endswith("/activate"):
            stop.remaining = 0

    env.after_request = interrupt
    assert task.step(stop)["status"] == "executing"
    assert env.lab.store.camera("camera_1")["active"]["node_id"] == "jetson-b"
    assert env.stops == []
    # 담당권 활성화만 끝난 상태에서 다음 인계를 시작하면 이전 A 실행이 남는다.
    successor = local_runner(env, tmp_path / "successor", "jetson-b")
    env.resources["jetson-b"]["gpu_percent"] = 99
    env.resources["jetson-c"] = dict(cpu_percent=10, gpu_percent=10, memory_percent=30)
    env.refresh()
    assert successor.step(Steps())["reason"] == "ownership_cooldown"
    env.refresh(61)
    old_entry = copy.deepcopy(env.lab.nodes["jetson-a"])
    if previous_state == "stale":
        env.lab.nodes["jetson-a"]["report"]["service"]["status"] = "stopped"
        env.lab.nodes["jetson-a"]["freshness"] = "offline"
    elif previous_state == "restarted":
        env.lab.nodes["jetson-a"]["report"]["service"].update(
            status="stopped", supervisor_boot_id="different-boot",
        )
    elif previous_state == "missing":
        del env.lab.nodes["jetson-a"]
    reason = "previous_execution_unknown" if previous_state in {"stale", "missing"} else "previous_execution_not_stopped"
    assert successor.step(Steps())["reason"] == reason
    assert successor.decision is None
    env.lab.nodes["jetson-a"] = old_entry
    task.close()
    env.after_request = None
    active = env.lab.store.camera("camera_1")["active"]
    assert env.lab.store.receive("jetson-b", result(env.lab, active, 3))["decision"] == "accepted"
    task = local_runner(env, root, "jetson-a")
    assert task.step(Steps())["status"] == "complete"
    assert [item[0] for item in env.stops] == ["jetson-a"]
    env.refresh()
    warmup(env, successor)
    assert successor.step(Steps())["status"] == "complete"
    assert env.lab.store.camera("camera_1")["active"]["node_id"] == "jetson-c"


def test_same_supervisor_replacement_and_missing_predecessor(fleet, tmp_path):
    task = local_runner(fleet, tmp_path / "same-node", "jetson-a")
    assert task.step(Steps())["reason"] == "ownership_cooldown"
    fleet.refresh(61)
    current = fleet.lab.store.result_progress("camera_1")
    previous = dict(current["active"], assignment_id="old-assignment", epoch=0)
    current["active"]["expected_id"] = previous["assignment_id"]
    entries = list(fleet.lab.nodes.values())
    assert task._candidate(current, entries)[1] == "previous_execution_unknown"
    current["previous_assignment"] = previous
    assert task._candidate(current, entries)[1] == "collecting_overload_samples"
    previous["supervisor_boot_id"] = "different-boot"
    assert task._candidate(current, entries)[1] == "previous_execution_not_stopped"
