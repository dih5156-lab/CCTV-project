"""노드 장애 대피(node_down) 판정·GPU 구간 평균 보고의 경계를 검증한다."""

import importlib.util
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

import pytest

from src.services.edge_handoff import EdgeHandoff
from src.services.jetson_resources import JetsonResourceCollector

ACD_DIR = Path(__file__).resolve().parents[1] / "deploy" / "jetson-acd"


def _load_acd_module(name):
    inserted = str(ACD_DIR) not in sys.path
    if inserted:
        sys.path.insert(0, str(ACD_DIR))
    try:
        spec = importlib.util.spec_from_file_location(f"acd_{name}", ACD_DIR / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        if inserted:
            sys.path.remove(str(ACD_DIR))


def _iso(ts):
    return datetime.fromtimestamp(ts, timezone.utc).isoformat()


class _Refused:
    def request(self, *_args, **_kwargs):
        raise ConnectionRefusedError("down")


class _Nodes:
    def __init__(self, received_at):
        self.received_at = received_at

    def request(self, method, path, payload=None):
        assert (method, path) == ("GET", "/v1/nodes")
        return 200, {"nodes": [{"node_id": "jetson-a", "received_at": self.received_at}]}


def _handoff(allow, received_age, now=1_000_000.0):
    task = EdgeHandoff.__new__(EdgeHandoff)
    task.state = {"allow_down_previous": allow}
    task.controller = {"reader": _Nodes(_iso(now - received_age))}
    task.nodes = {"jetson-a": {"cameras": {"camera_100": {"reader": _Refused(), "control": _Refused()}}}}
    task.clock = lambda: now
    task.down_after = 3.0
    return task


ASSIGNMENT = {
    "node_id": "jetson-a", "camera_id": "camera_100", "assignment_id": "a-1", "epoch": 3,
    "manifest_id": "product-pose-helmet-v1", "supervisor_boot_id": "boot-a",
}


def test_node_down_only_when_evacuation_allowed_and_reports_silent():
    assert _handoff(True, 5.0)._stop_execution("stop_previous", ASSIGNMENT) == "node_down"
    # 보고가 아직 신선하면 일시 접속 실패일 수 있으므로 계속 재시도(예외)한다.
    with pytest.raises(ConnectionRefusedError):
        _handoff(True, 1.0)._stop_execution("stop_previous", ASSIGNMENT)
    # 일반 인계는 정지 확인 없이 완료하지 않는다.
    with pytest.raises(ConnectionRefusedError):
        _handoff(False, 30.0)._stop_execution("stop_previous", ASSIGNMENT)
    # 자기 후보 정리는 장애 판정으로 건너뛰지 않는다.
    with pytest.raises(ConnectionRefusedError):
        _handoff(True, 30.0)._stop_execution("stop_candidate", ASSIGNMENT)


def test_gpu_window_averages_fresh_subsamples_and_reports_null_when_sparse(tmp_path):
    now = [100.0]
    collector = JetsonResourceCollector(
        proc_root=tmp_path, sys_root=tmp_path, gpu_window_seconds=2.0, gpu_interval_seconds=0.1,
        clock=lambda: now[0],
    )
    collector._gpu_thread = object()  # 시험에서는 백그라운드 읽기 스레드를 띄우지 않는다.
    # 1채널 저클럭 패턴(0%↔96%)이 순간값 대신 구간 평균으로 보고되는지 확인한다.
    collector._gpu_samples.extend((100.0 - 0.1 * i, 96.0 if i % 4 == 0 else 0.0) for i in range(20))
    assert collector._gpu_average() == pytest.approx(24.0, abs=0.1)
    # 창 밖 과거값만 남으면 이전 값을 재사용하지 않고 null로 보고한다.
    now[0] = 110.0
    assert collector._gpu_average() is None
    with pytest.raises(ValueError):
        JetsonResourceCollector(gpu_window_seconds=-1)


def test_gpu_point_sample_stays_default(tmp_path):
    load = tmp_path / "devices/platform/17000000.gpu"
    load.mkdir(parents=True)
    (load / "load").write_text("963\n")
    collector = JetsonResourceCollector(proc_root=tmp_path, sys_root=tmp_path)
    assert collector.sample()["gpu_percent"] == 96.3 and collector._gpu_thread is None


class _StaticReader:
    def __init__(self, payload):
        self.payload = payload

    def request(self, *_args, **_kwargs):
        return 200, self.payload


def test_boot_replaced_distinguishes_restarted_supervisor_from_live_replacement():
    new_assignment = {
        **ASSIGNMENT,
        "assignment_id": "a-2",
        "epoch": 4,
        "supervisor_boot_id": "boot-a-new",
    }
    # 감독자가 재기동(boot_id 변경)되어 stopped 상태이면 boot_replaced를 반환한다.
    task = EdgeHandoff.__new__(EdgeHandoff)
    task.state = {"allow_restarted_previous": True, "assignment": new_assignment}
    task.nodes = {
        "jetson-a": {
            "cameras": {
                "camera_100": {
                    "reader": _StaticReader({
                        "node_id": "jetson-a",
                        "boot_id": "boot-a-new",
                        "service": {"camera_id": "camera_100", "status": "stopped", "supervisor_boot_id": "boot-a-new"},
                    }),
                    "control": _Refused(),
                }
            }
        }
    }
    assert task._stop_execution("stop_previous", ASSIGNMENT) == "boot_replaced"

    # 새 세대가 이미 같은 재기동 감독자 위에서 실행 중이어도 boot_replaced로 인정한다.
    task.nodes["jetson-a"]["cameras"]["camera_100"]["reader"] = _StaticReader({
        "node_id": "jetson-a",
        "boot_id": "boot-a-new",
        "service": {**new_assignment, "status": "running"},
    })
    assert task._stop_execution("stop_previous", ASSIGNMENT) == "boot_replaced"

    # 같은 boot_id의 살아 있는 감독자에서 다른 배정으로 바뀐 경우는 기존처럼 replaced(reconcile_required)를 유지한다.
    task.nodes["jetson-a"]["cameras"]["camera_100"]["reader"] = _StaticReader({
        "node_id": "jetson-a",
        "boot_id": "boot-a",
        "service": {**ASSIGNMENT, "assignment_id": "other-assign", "status": "running"},
    })
    assert task._stop_execution("stop_previous", ASSIGNMENT) == "replaced"


def test_same_node_restarted_recovery_prepares_new_epoch():
    class _ControllerReader:
        def request(self, _method, path, _payload=None):
            if path == "/v1/nodes":
                return 200, {
                    "nodes": [
                        {
                            "node_id": "jetson-a",
                            "freshness": "online",
                            "simulation": False,
                            "services_freshness": {"camera_100": "online"},
                            "report": {
                                "services": {
                                    "camera_100": {
                                        "camera_id": "camera_100",
                                        "manifest_id": "product-pose-helmet-v1",
                                        "supervisor_boot_id": "boot-a-new",
                                        "status": "stopped",
                                    }
                                }
                            },
                        }
                    ]
                }
            return 200, {
                "controller_boot_id": "ctrl-1",
                "active": ASSIGNMENT,
                "pending": None,
            }

    def _build_task(allow_restarted):
        task = EdgeHandoff.__new__(EdgeHandoff)
        task.state = {
            "intent": {"camera_id": "camera_100", "target_node": "jetson-a", "manifest_id": "product-pose-helmet-v1"},
            "expected_owner": None,
            "allow_restarted_previous": allow_restarted,
            "controller_boot_id": None,
            "previous": None,
            "target_boot_id": None,
            "assignment": None,
            "requests": {},
            "history": [],
            "status": "initializing",
            "last_error": None,
        }
        task.controller = {"reader": _ControllerReader()}
        task.nodes = {
            "jetson-a": {
                "cameras": {
                    "camera_100": {
                        "reader": _Refused(),
                        "control": _Refused(),
                    }
                }
            }
        }
        task.clock = lambda: 1000.0
        task._save = lambda: None
        return task

    # 자가복구 모드(allow_restarted_previous=True)는 같은 노드라도 재기동+stopped면 새 세대 prepare로 진행한다.
    recover = _build_task(True)
    assert recover._advance() is False
    assert recover.state["assignment"] is None
    assert recover.state["previous"] == ASSIGNMENT
    assert recover.state["target_boot_id"] == "boot-a-new"

    # 기본 모드(allow_restarted_previous=False)는 기존 계약을 그대로 유지한다.
    strict = _build_task(False)
    assert strict._advance() is False
    assert strict.state["assignment"] == ASSIGNMENT
    assert strict.state["previous"] is None


def test_select_stalled_local_cameras_for_recovery():
    auto_pole = _load_acd_module("auto_pole")
    entries = [
        {
            "node_id": "jetson-a",
            "freshness": "online",
            "report": {
                "simulation": False,
                "services": {
                    "camera_100": {"status": "running", "supervisor_boot_id": "boot-old"},
                    "camera_200": {"status": "stopped", "supervisor_boot_id": "boot-new"},
                    "camera_101": {"status": "stopped", "supervisor_boot_id": "boot-new"},
                    "camera_102": {"status": "stopped", "supervisor_boot_id": "boot-same"},
                },
            },
        }
    ]
    progress = {
        "camera_100": {"active": {"node_id": "jetson-a", "supervisor_boot_id": "boot-old"}, "pending": None},
        "camera_200": {"active": {"node_id": "jetson-a", "supervisor_boot_id": "boot-old"}, "pending": None},
        "camera_101": {"active": {"node_id": "jetson-a", "supervisor_boot_id": "boot-old"}, "pending": {"assignment_id": "p1"}},
        "camera_102": {"active": {"node_id": "jetson-a", "supervisor_boot_id": "boot-same"}, "pending": None},
    }
    tracker = {}
    # 15초 미만 일시 대기 구간에서는 자가복구를 발동하지 않는다.
    assert auto_pole.select_stalled_local_cameras_for_recovery(
        "jetson-a", entries, progress, stalled_after_seconds=15.0, now=100.0, observed_stalled=tracker
    ) == []
    assert auto_pole.select_stalled_local_cameras_for_recovery(
        "jetson-a", entries, progress, stalled_after_seconds=15.0, now=114.9, observed_stalled=tracker
    ) == []
    # 15초 이상 고립된 camera_200만 선별한다(running·pending·동일 boot_id 제외).
    assert auto_pole.select_stalled_local_cameras_for_recovery(
        "jetson-a", entries, progress, stalled_after_seconds=15.0, now=115.0, observed_stalled=tracker
    ) == ["camera_200"]
    # 카메라가 다시 실행되면 추적기를 즉시 비운다.
    entries[0]["report"]["services"]["camera_200"]["status"] = "running"
    assert auto_pole.select_stalled_local_cameras_for_recovery(
        "jetson-a", entries, progress, stalled_after_seconds=15.0, now=120.0, observed_stalled=tracker
    ) == []
    assert "camera_200" not in tracker


def test_serve_refresh_loop_retries_transient_errors_before_stopping():
    serve = _load_acd_module("serve")
    session = serve.Session.__new__(serve.Session)
    session.stop = threading.Event()
    session.refresh_error = None
    outcomes = [TimeoutError("blip-1"), TimeoutError("blip-2"), "ok", TimeoutError("hard-1"), TimeoutError("hard-2"), TimeoutError("hard-3")]
    calls = []

    def _fake_refresh():
        item = outcomes.pop(0)
        calls.append(item)
        if isinstance(item, Exception):
            raise item

    session.refresh = _fake_refresh
    session.refresh_loop(interval=0.001, retry_interval=0.001, max_failures=3)
    # 2회 일시 실패 후 성공하면 카운터가 초기화되고, 이후 연속 3회 실패 시에만 중단한다.
    assert len(calls) == 6
    assert session.stop.is_set() is True
    assert session.refresh_error == "TimeoutError"
