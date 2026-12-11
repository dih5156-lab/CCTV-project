"""실제 SQLite 담당 원장·인계 기록으로 현장 최초 배정의 재실행 경계를 확인한다."""

from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.services.edge_handoff import EdgeHandoff
from tests.test_edge_handoff import Peer
from tests.test_edge_ownership import lab as lab


@pytest.fixture
def installation(lab, tmp_path, monkeypatch):
    deploy = Path(__file__).resolve().parents[1] / "deploy"
    monkeypatch.syspath_prepend(str(deploy / "field-setup"))
    monkeypatch.syspath_prepend(str(deploy / "jetson-acd"))
    import acceptance
    import field_assign
    import serve

    monkeypatch.setattr(acceptance, "BOOT_ID", lab.store.boot_id)
    monkeypatch.setattr(serve, "BOOT_ID", lab.store.boot_id)
    for node in lab.nodes.values():
        node["report"]["service"].update(manifest_id=field_assign.MANIFEST, status="stopped")
    env = SimpleNamespace(lab=lab, calls=[], stops=[], commands={}, deliver_result=True,
                          fail_start=False, drop_after=None, after_request=None)
    reader = Peer(env)
    nodes = {k: {"cameras": {"camera_1": {"reader": Peer(env, k), "control": Peer(env, k)}}}
             for k in lab.nodes}

    def assign(target="jetson-b", journal="work"):
        with closing(EdgeHandoff(tmp_path / journal, {"reader": reader, "control": reader}, nodes,
                                 config_id="site", clock=lambda: lab.clock.now)) as task:
            return field_assign.assign_camera(task, target, "camera_1")

    return env, assign


def writes(env):
    return [key for key, _ in env.calls if key[1] != "GET"]


def test_empty_then_idempotent_and_foreign_owner(installation):
    env, assign = installation
    first = assign()
    assert first["node_id"] == "jetson-b" and first["epoch"] == 1
    prepare = next(body for key, body in env.calls if key[2].endswith("/prepare"))
    assert (prepare["expected_assignment_id"], prepare["expected_epoch"]) == (None, 0)
    before = writes(env)
    assert assign() == assign(journal="read-only-adopt") == first
    with pytest.raises(ValueError, match="기존 담당"):
        assign("jetson-a", "different")
    assert writes(env) == before


@pytest.mark.parametrize("cut", ["prepare", "start", "activate"])
def test_restart_uses_own_pending_or_own_active(installation, cut):
    env, assign = installation

    def interrupt(node, method, path, body, answer):
        if (cut == "prepare" and method == "POST" and path.endswith("/prepare")
                or cut == "start" and node and method == "PUT" and body.get("desired_state") == "running"
                or cut == "activate" and not node and method == "POST" and path.endswith("/activate")):
            raise KeyboardInterrupt

    env.after_request = interrupt
    with pytest.raises(KeyboardInterrupt):
        assign()
    prior = env.lab.store.camera("camera_1")
    env.after_request = None
    if prior["pending"]:
        before = writes(env)
        with pytest.raises(ValueError, match="다른 작업"):
            assign(journal="other")
        assert writes(env) == before
    assert assign()["assignment_id"] == (prior["active"] or prior["pending"])["assignment_id"]
    assert not env.stops


def test_competing_prepare_after_outer_read_does_not_adopt_or_write(installation):
    env, assign = installation

    def competitor(node, method, path, body, answer):
        if method == "GET" and path.endswith("/progress"):
            env.after_request = None
            env.lab.store.prepare("camera_1", {
                "request_id": "other-prepare", "controller_boot_id": env.lab.store.boot_id,
                "node_id": "jetson-a", "manifest_id": "product-pose-helmet-v1",
                "supervisor_boot_id": env.lab.nodes["jetson-a"]["report"]["service"]["supervisor_boot_id"],
                "expected_assignment_id": None, "expected_epoch": 0,
            })

    env.after_request = competitor
    with pytest.raises(ValueError, match="동시 담당권"):
        assign()
    assert not writes(env)
    assert env.lab.store.camera("camera_1")["pending"]["node_id"] == "jetson-a"


@pytest.mark.parametrize("tamper", ["sha256", "event_sequence"])
def test_read_only_adoption_requires_digest_and_progress(installation, tamper):
    env, assign = installation
    assign()
    before = writes(env)

    def broken(node, method, path, body, answer):
        if method == "GET" and path.endswith("/progress"):
            answer["latest_result"][tamper] = "?" if tamper == "sha256" else answer["active"]["sequence_floor"]

    env.after_request = broken
    with pytest.raises(ValueError, match="추론 결과"):
        assign()
    assert writes(env) == before
