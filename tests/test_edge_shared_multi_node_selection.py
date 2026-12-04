"""네 후보 선택과 기존 인계·공용 예약의 연결을 외부 실행 없이 검사한다."""

import copy
import uuid

import pytest

from src.services.edge_auto_handoff import validate_policy
from src.services.edge_shared_owner.owner_http_store import SharedOwnerStore
from tests.test_edge_auto_handoff import automatic as automatic  # noqa: F401
from tests.test_edge_auto_handoff import warmup
from tests.test_edge_handoff import Peer, Steps, source_ledger
from tests.test_edge_handoff import handoff_lab as handoff_lab  # noqa: F401
from tests.test_edge_ownership import activate, prepare
from tests.test_edge_ownership import lab as lab  # noqa: F401
from tests.test_edge_shared_partitioned_storage import store as store  # noqa: F401
from tests.test_edge_shared_prepare_policy import (
    no_external as no_external,  # noqa: F401
)


@pytest.fixture
def fleet(automatic):
    env = automatic
    for name in ("jetson-c", "jetson-d"):
        node = copy.deepcopy(env.lab.nodes["jetson-b"])
        node.update(node_id=name, boot_id=str(uuid.uuid4()))
        node["report"]["service"]["supervisor_boot_id"] = str(uuid.uuid4())
        env.lab.nodes[name] = node
        env.resources[name] = dict(cpu_percent=30, gpu_percent=30, memory_percent=30)
        env.policy["manifests"][name] = "lab-v1"
    make = env.make
    def make_peers(directory):
        task = make(directory)
        for name in ("jetson-c", "jetson-d"):
            task.nodes[name] = {"reader": Peer(env, name), "control": Peer(env, name)}
        return task
    env.make = make_peers
    env.refresh()
    return env


def decide(env, task):
    warmup(env, task)
    assert task.step(Steps(0))["status"] == "executing"
    return task.decision


@pytest.mark.parametrize("target", ["jetson-b", "jetson-c", "jetson-d"])
def test_selects_lowest_usage_target(fleet, target):
    env = fleet
    env.resources[target] = dict(cpu_percent=1, gpu_percent=2, memory_percent=3)
    env.refresh()
    task = env.make_auto()
    assert decide(env, task)["target_node"] == target


@pytest.mark.parametrize("unusable", ["missing", "stale", "gpu_unknown", "nan", "busy", "manifest"])
def test_bad_other_candidate_does_not_block_healthy_peer(fleet, unusable):
    env = fleet
    node = env.lab.nodes["jetson-d"]
    if unusable == "missing":
        del env.lab.nodes["jetson-d"]
    elif unusable == "stale":
        node["freshness"] = "stale"
    elif unusable == "manifest":
        node["report"]["service"]["manifest_id"] = "wrong"
    else:
        env.resources["jetson-d"]["gpu_percent"] = {
            "gpu_unknown": None, "nan": float("nan"), "busy": 99,
        }[unusable]
    env.refresh()
    task = env.make_auto()
    assert decide(env, task)["target_node"] == "jetson-b"


def test_ties_are_stable(fleet):
    env = fleet
    task = env.make_auto()
    warmup(env, task)
    env.resources["jetson-c"] = dict(env.resources["jetson-b"])
    env.refresh()
    # 같은 사용률이면 입력 순서가 달라도 노드 ID 순으로 고른다.
    task.policy["manifests"] = dict(reversed(list(task.policy["manifests"].items())))
    assert task.step(Steps(0))["status"] == "executing"
    assert task.decision["target_node"] == "jetson-b"


def test_switch_to_better_candidate_does_not_inherit_samples(fleet):
    env = fleet
    task = env.make_auto()
    warmup(env, task)
    env.resources["jetson-c"] = dict(cpu_percent=1, gpu_percent=1, memory_percent=1)
    env.refresh()
    assert task.step(Steps())["reason"] == "collecting_overload_samples"
    assert task.decision is None
    for _ in range(2):
        env.refresh(5)
        assert task.step(Steps())["reason"] == "collecting_overload_samples"
    env.refresh(5)
    assert task.step(Steps(0))["status"] == "executing"
    assert task.decision["target_node"] == "jetson-c"


def test_stale_source_blocks_even_if_all_targets_are_healthy(fleet):
    env = fleet
    env.lab.nodes["jetson-a"]["freshness"] = "stale"
    task = env.make_auto()
    assert task.step(Steps())["reason"] == "report_not_fresh"
    assert task.decision is None


def test_policy_rejects_five_nodes(fleet):
    policy = copy.deepcopy(fleet.policy)
    policy["manifests"]["fifth"] = "lab-v1"
    with pytest.raises(ValueError):
        validate_policy(policy)


def test_four_node_choice_uses_shared_reservation_then_observation_and_stop(fleet, store):
    env = fleet
    local = env.lab.store
    shared = SharedOwnerStore(store, local.boot_id, local)
    env.lab.store = shared
    try:
        first, _ = prepare(env.lab, "jetson-a")
        env.first, _ = activate(env.lab, first)
        env.resources["jetson-c"] = dict(cpu_percent=1, gpu_percent=1, memory_percent=1)
        env.refresh()
        task = env.make_auto()
        warmup(env, task)
        assert task.step(Steps())["status"] == "complete"
        owner = shared.camera("camera_1")["active"]
        assert owner["node_id"] == "jetson-c"
        assert shared.result_progress("camera_1")["latest_result"] is not None
        assert [item[0] for item in env.stops] == ["jetson-a"]
        assert local.camera("camera_1")["active"]["node_id"] == "jetson-a"
        assert task.decision["outcome"]["previous_stop"] == "stopped"
    finally:
        env.lab.store = local


@pytest.mark.parametrize("state,reason", [
    ("healthy", "collecting_recovery_samples"),
    ("stale", "report_not_fresh"),
    ("busy", "candidate_busy"),
])
def test_four_node_failback_only_uses_preferred(fleet, state, reason):
    env = fleet
    env.policy["failback"] = {"preferred_node": "jetson-a", "sustain_seconds": 30}
    task = env.make_auto()
    warmup(env, task)
    assert task.step(Steps())["status"] == "complete"
    # 실제 정상 복귀처럼 이전 담당의 촬영 경계를 증명해야 후보 선택 결과까지 확인할 수 있다.
    owner = env.lab.store.camera("camera_1")["active"]
    source_ledger(env.lab.store.failback_source_root, owner, lambda: env.lab.clock.now).close()
    env.resources["jetson-a"] = dict(cpu_percent=40, gpu_percent=40, memory_percent=40)
    env.resources["jetson-c"] = dict(cpu_percent=1, gpu_percent=1, memory_percent=1)
    if state == "stale":
        env.lab.nodes["jetson-a"]["freshness"] = "stale"
    elif state == "busy":
        env.resources["jetson-a"]["cpu_percent"] = 95
    env.refresh(61)
    assert task.step(Steps())["reason"] == reason
    if state == "healthy":
        for _ in range(5):
            env.refresh(5)
            task.step(Steps())
        env.refresh(5)
        assert task.step(Steps())["status"] == "complete"
        assert task.decision["target_node"] == "jetson-a"
    else:
        assert task.decision["target_node"] == "jetson-b"


def test_candidate_without_camera_endpoint_is_skipped(fleet):
    task = fleet.make_auto()
    task.nodes["jetson-b"] = {"cameras": {"other": {}}}
    assert decide(fleet, task)["target_node"] == "jetson-c"


def test_competing_shared_prepare_does_not_start_second_execution(fleet, store):
    env = fleet
    local = env.lab.store
    shared = SharedOwnerStore(store, local.boot_id, local)
    env.lab.store = shared
    try:
        first, _ = prepare(env.lab, "jetson-d")
        activate(env.lab, first)
        env.lab.nodes["jetson-d"]["report"]["service"]["status"] = "running"
        env.resources["jetson-d"]["cpu_percent"] = 95
        env.refresh()
        task = env.make_auto()
        warmup(env, task)
        execute = task._execute
        def competing(stop):
            prepare(env.lab, "jetson-c")
            env.calls.clear()
            return execute(stop)
        task._execute = competing
        assert task.step(Steps())["status"] == "failed"
        assert task.decision["source_node"] == "jetson-d"
        assert task.decision["target_node"] == "jetson-b"
        assert task.decision["outcome"]["last_error"] == "preparation_in_progress"
        assert all(key[1] == "GET" for key, _ in env.calls)
        assert shared.camera("camera_1")["pending"]["node_id"] == "jetson-c"
    finally:
        env.lab.store = local
