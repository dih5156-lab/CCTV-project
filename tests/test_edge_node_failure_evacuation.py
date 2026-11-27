"""노드 장애 대피(node_down) 판정·GPU 구간 평균 보고의 경계를 검증한다."""

from datetime import datetime, timezone

import pytest

from src.services.edge_handoff import EdgeHandoff
from src.services.jetson_resources import JetsonResourceCollector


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
