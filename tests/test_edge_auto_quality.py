"""실제 담당 저장소와 모형 계측으로 품질 조건·양방향·기존 채널 보호를 검사한다."""

import copy

import pytest

from src.services.edge_auto_handoff import EdgeAutoHandoff, validate_policy
from src.services.edge_orchestrator import RegistryError, _utc
from tests.test_edge_auto_handoff import automatic as automatic  # noqa: F401
from tests.test_edge_distributed_auto import local_runner
from tests.test_edge_handoff import Steps
from tests.test_edge_handoff import handoff_lab as handoff_lab  # noqa: F401
from tests.test_edge_ownership import activate, prepare
from tests.test_edge_ownership import lab as lab  # noqa: F401
from tests.test_edge_shared_shared_auto_runner import (
    shared_runner as shared_runner,  # noqa: F401
)


def measured(env, fps=5, sequence=None):
    service = env.lab.nodes[env.source]["report"]["service"]
    service["inference_observation"] = {
        "sequence": sequence if sequence is not None else env.lab.nodes[env.source]["last_sequence"],
        "sampled_at": _utc(env.lab.clock.now), "elapsed_seconds": 1.0, "frames": fps,
    }
    service["inference_fps"] = fps


@pytest.fixture
def quality(automatic):
    env = automatic
    env.source = "jetson-a"
    env.policy["minimum_inference_fps"] = 10
    measured(env)
    return env


def test_busy_but_healthy_does_not_move_and_low_fps_alone_does_not_move(quality):
    env = quality
    task = env.make_auto()
    measured(env, 15)
    assert task.step(Steps())["reason"] == "source_quality_healthy"
    env.resources[env.source]["cpu_percent"] = 10
    env.refresh(5)
    measured(env, 5)
    assert task.step(Steps())["reason"] == "no_resource_pressure"
    assert task.decision is None


@pytest.mark.parametrize("source,target", [("jetson-a", "jetson-b"), ("jetson-b", "jetson-a")])
def test_local_owner_transfers_on_sustained_quality_and_pressure(quality, tmp_path, source, target):
    env = quality
    env.source = source
    if source == "jetson-b":
        candidate, _ = prepare(env.lab, source)
        activate(env.lab, candidate)
    env.lab.nodes[source]["report"]["service"]["status"] = "running"
    env.lab.nodes[target]["report"]["service"]["status"] = "stopped"
    env.resources[source]["cpu_percent"] = 95
    env.resources[target]["cpu_percent"] = 10
    env.refresh()
    measured(env)
    task = local_runner(env, tmp_path / "local", source)
    assert task.step(Steps())["reason"] == "ownership_cooldown"
    env.refresh(61)
    for _ in range(3):
        measured(env)
        assert task.step(Steps())["reason"] == "collecting_overload_samples"
        env.refresh(5)
    measured(env)
    assert task.step(Steps())["status"] == "complete"
    assert env.lab.store.camera("camera_1")["active"]["node_id"] == target
    assert task.decision["quality_observations"][source]["camera_1"]["fps"] == 5
    assert task.decision["outcome"]["previous_stop"] == "stopped"


def test_stale_missing_repeated_and_regressed_measurements_do_not_move(quality):
    env = quality
    task = env.make_auto()
    assert task.step(Steps())["reason"] == "collecting_overload_samples"
    for _ in range(3):
        env.refresh(5)
        measured(env, sequence=1)
        assert task.step(Steps())["reason"] == "waiting_for_new_samples"
    env.refresh(5)
    assert task.step(Steps())["reason"] == "waiting_for_new_samples"
    env.refresh(1)
    assert task.step(Steps())["reason"] == "source_quality_unknown"
    measured(env, sequence=20)
    assert task.step(Steps())["reason"] == "collecting_overload_samples"
    env.refresh(1)
    measured(env, sequence=19)
    assert task.step(Steps())["reason"] == "observation_regressed"
    del env.lab.nodes[env.source]["report"]["service"]["inference_observation"]
    assert task.step(Steps())["reason"] == "source_quality_unknown"
    assert task.decision is None


@pytest.mark.parametrize("condition,reason", [
    ("low", "candidate_quality_low"),
    ("missing", "candidate_quality_unknown"),
    ("stale", "candidate_quality_unknown"),
    ("different_manifest", "candidate_quality_unknown"),
    ("stale_stopped", "candidate_quality_unknown"),
    ("healthy", "collecting_overload_samples"),
])
def test_candidate_existing_camera_is_protected(quality, condition, reason):
    env = quality
    node = env.lab.nodes["jetson-b"]
    other = copy.deepcopy(env.lab.nodes[env.source]["report"]["service"])
    other.update(camera_id="camera_2", status="running", inference_fps=15)
    other["inference_observation"]["frames"] = 15
    if condition == "low":
        other["inference_observation"]["frames"] = 5
    elif condition == "missing":
        del other["inference_observation"]
    elif condition == "stale":
        other["inference_observation"]["sampled_at"] = _utc(env.lab.clock.now - 6)
    elif condition == "stale_stopped":
        other.update(status="stopped", observed_at=_utc(env.lab.clock.now - 6))
    elif condition == "different_manifest":
        other["manifest_id"] = "different-budget"
    node["report"]["services"] = {"camera_1": node["report"]["service"], "camera_2": other}
    node["services_freshness"] = {"camera_1": "online", "camera_2": "online"}
    task = env.make_auto()
    assert task.step(Steps())["reason"] == reason
    assert task.decision is None


def test_recovery_resets_low_quality_duration(quality):
    env = quality
    task = env.make_auto()
    task.step(Steps())
    env.refresh(5)
    measured(env, 15)
    assert task.step(Steps())["reason"] == "source_quality_healthy"
    env.refresh(5)
    measured(env)
    assert task.step(Steps())["reason"] == "collecting_overload_samples"
    assert task.decision is None


@pytest.mark.parametrize("minimum", [0, -1, True, float("nan"), 10001])
def test_invalid_quality_floor_rejected(quality, minimum):
    quality.policy["minimum_inference_fps"] = minimum
    with pytest.raises((ValueError, RegistryError)):
        validate_policy(quality.policy)


@pytest.fixture(params=[("jetson-a", "jetson-b"), ("jetson-b", "jetson-a")])
def shared_quality(shared_runner, request, tmp_path):
    """실제 공용 저장 어댑터에 품질 정책과 노드별 판단 범위를 함께 연결한다."""
    env, previous, shared, mode = shared_runner
    source, target = request.param
    env.source = source
    if source == "jetson-b":
        assignment, _ = prepare(env.lab, source)
        activate(env.lab, assignment)
    for name in (source, target):
        env.lab.nodes[name]["report"]["service"]["status"] = "running" if name == source else "stopped"
        env.resources[name]["cpu_percent"] = 95 if name == source else 10
    env.policy["minimum_inference_fps"] = 12
    env.refresh()
    measured(env)
    task = EdgeAutoHandoff(
        tmp_path / "shared-quality", previous.controller, previous.nodes, env.policy,
        config_id="shared-quality", shared_mode=True, local_node_id=source,
        clock=lambda: env.lab.clock.now, monotonic=lambda: env.monotonic,
    )
    env.created.append(task)
    task.control(task.root, "on")
    return env, task, shared, mode, target


def test_shared_off_resets_quality_window_before_bidirectional_handoff(shared_quality):
    env, task, shared, mode, target = shared_quality
    assert task.step(Steps())["reason"] == "shared_mode_off"
    mode(True)
    assert task.step(Steps())["reason"] == "ownership_cooldown"
    env.refresh(61)
    for _ in range(3):
        measured(env)
        assert task.step(Steps())["reason"] == "collecting_overload_samples"
        env.refresh(5)
    mode(False)
    assert task.step(Steps())["reason"] == "shared_mode_off"
    assert task.decision is None
    assert shared.camera("camera_1")["active"]["node_id"] == env.source
    mode(True)
    # OFF 전에 쌓은 15초를 재사용하면 ON 직후 잘못 인계한다.
    for _ in range(3):
        measured(env)
        assert task.step(Steps())["reason"] == "collecting_overload_samples"
        env.refresh(5)
    measured(env)
    assert task.step(Steps())["status"] == "complete"
    assert shared.camera("camera_1")["active"]["node_id"] == target
    assert task.decision["outcome"]["previous_stop"] == "stopped"
    mode(False)
    assert task.step(Steps())["reason"] == "shared_mode_off"
    assert task.db.execute("SELECT COUNT(*) FROM decisions").fetchone()[0] == 1


def test_quality_guard_blocks_single_zero_and_low_candidate_in_shared_mode(shared_quality):
    env, task, shared, mode, target = shared_quality
    mode(True)
    assert task.step(Steps())["reason"] == "ownership_cooldown"
    env.refresh(61)
    measured(env, 0)
    assert task.step(Steps())["reason"] == "collecting_overload_samples"
    env.refresh(3)
    measured(env, 14)
    assert task.step(Steps())["reason"] == "source_quality_healthy"
    other = copy.deepcopy(env.lab.nodes[env.source]["report"]["service"])
    other.update(camera_id="camera_2", status="running", inference_fps=5)
    node = env.lab.nodes[target]
    node["report"]["services"] = {"camera_1": node["report"]["service"], "camera_2": other}
    node["services_freshness"] = {"camera_1": "online", "camera_2": "online"}
    for _ in range(5):
        env.refresh(5)
        measured(env, 5)
        other["observed_at"] = _utc(env.lab.clock.now)
        other["inference_observation"] = copy.deepcopy(env.lab.nodes[env.source]["report"]["service"]["inference_observation"])
        assert task.step(Steps())["reason"] == "candidate_quality_low"
    assert task.decision is None
    assert shared.camera("camera_1")["active"]["node_id"] == env.source
