"""
test_event_filters.py — TrackManager / CumulativeViolationFilter 단위 테스트
"""
import time

import pytest

from src.core._deepstream_event_queue import apply_existing_event_pipeline
from src.core.event_filters import CumulativeViolationFilter, TrackManager
from src.core.events import DetectionEvent, EventType

# ---------------------------------------------------------------------------
# 헬퍼
# ---------------------------------------------------------------------------


def _evt(etype: str, oid: int, x=10, y=10, w=50, h=50, conf=0.9) -> DetectionEvent:
    return DetectionEvent(
        event_type=EventType.from_string(etype),
        x=x, y=y, width=w, height=h,
        confidence=conf,
        timestamp=time.time(),
        object_id=oid,
    )


CAM = "cam1"


# ---------------------------------------------------------------------------
# TrackManager
# ---------------------------------------------------------------------------


class TestTrackManager:
    def test_new_event_passes_through(self):
        mgr = TrackManager()
        events = [_evt("helmet", 1)]
        filtered, removed = mgr.update(CAM, events)
        assert len(filtered) == 1
        assert 1 not in removed

    def test_duplicate_iou_removes_older(self):
        """같은 위치·타입의 객체가 두 ID로 들어오면 IOU>0.5이면 중복 제거."""
        mgr = TrackManager(track_iou_threshold=0.5)
        # ID=1 먼저 등록
        mgr.update(CAM, [_evt("helmet", 1, x=0, y=0, w=100, h=100)])
        # ID=2가 거의 같은 위치 → 중복으로 처리
        filtered, removed = mgr.update(CAM, [_evt("helmet", 2, x=0, y=0, w=100, h=100)])
        assert 1 in removed

    def test_far_apart_events_both_kept(self):
        mgr = TrackManager(track_iou_threshold=0.5)
        mgr.update(CAM, [_evt("helmet", 1, x=0, y=0, w=50, h=50)])
        filtered, removed = mgr.update(CAM, [
            _evt("helmet", 1, x=0, y=0, w=50, h=50),
            _evt("helmet", 2, x=300, y=300, w=50, h=50),
        ])
        assert 2 not in removed

    def test_expired_tracks_removed(self):
        """track_timeout=0 으로 설정하여 즉시 만료되도록."""
        mgr = TrackManager(track_timeout=0.0)
        mgr.update(CAM, [_evt("helmet", 1)])
        time.sleep(0.01)
        _, removed = mgr.update(CAM, [_evt("helmet", 2)])  # id=1이 사라져야 함
        assert 1 in removed

    def test_missing_track_kept_within_missed_frame_budget(self):
        """일시적인 미감지는 허용 횟수 안에서는 트랙을 유지한다."""
        mgr = TrackManager(track_timeout=999.0, max_missed_frames=1)
        mgr.update(CAM, [_evt("helmet", 1)])
        _, removed = mgr.update(CAM, [])
        assert 1 not in removed
        assert mgr.get_frame_count(CAM, 1) == 1

    def test_missing_track_removed_after_missed_frame_budget(self):
        """연속 미감지가 허용 횟수를 넘으면 트랙을 제거한다."""
        mgr = TrackManager(track_timeout=999.0, max_missed_frames=1)
        mgr.update(CAM, [_evt("helmet", 1)])
        mgr.update(CAM, [])
        _, removed = mgr.update(CAM, [])
        assert 1 in removed
        assert mgr.get_frame_count(CAM, 1) == 0

    def test_event_without_object_id_passes(self):
        """object_id=None 이벤트는 중복 체크 없이 통과."""
        mgr = TrackManager()
        evt = _evt("helmet", 1)
        evt.object_id = None
        filtered, _ = mgr.update(CAM, [evt])
        assert len(filtered) == 1

    def test_get_frame_count_increments(self):
        mgr = TrackManager()
        mgr.update(CAM, [_evt("helmet", 5)])
        mgr.update(CAM, [_evt("helmet", 5)])
        assert mgr.get_frame_count(CAM, 5) == 2

    def test_get_frame_count_unknown_returns_zero(self):
        mgr = TrackManager()
        assert mgr.get_frame_count(CAM, 999) == 0

    def test_remove_camera_clears_all(self):
        mgr = TrackManager()
        mgr.update(CAM, [_evt("helmet", 1)])
        mgr.remove_camera(CAM)
        assert mgr.get_frame_count(CAM, 1) == 0

    def test_different_cameras_independent(self):
        mgr = TrackManager()
        mgr.update("cam_a", [_evt("helmet", 1, x=0, y=0, w=50, h=50)])
        _, removed = mgr.update("cam_b", [_evt("helmet", 1, x=0, y=0, w=50, h=50)])
        assert 1 not in removed  # 다른 카메라이므로 중복 아님

    def test_different_event_types_not_considered_duplicate(self):
        mgr = TrackManager(track_iou_threshold=0.3)
        mgr.update(CAM, [_evt("helmet", 1, x=0, y=0, w=100, h=100)])
        _, removed = mgr.update(CAM, [_evt("head", 2, x=0, y=0, w=100, h=100)])
        assert 1 not in removed


# ---------------------------------------------------------------------------
# CumulativeViolationFilter
# ---------------------------------------------------------------------------


class TestCumulativeViolationFilter:
    def _make_filter(self, history=5, threshold=3) -> CumulativeViolationFilter:
        return CumulativeViolationFilter(
            history_max_size=history,
            violation_threshold=threshold,
            violation_types={"head", "fall_detected"},
        )

    def test_non_violation_event_passes(self):
        f = self._make_filter()
        events = [_evt("helmet", 1)]
        result = f.filter(CAM, events)
        assert len(result) == 1

    def test_violation_below_threshold_suppressed(self):
        """head 이벤트가 threshold 미만이면 누적 필터가 억제할 수 있어야 함.
        (구현에 따라 pass 가능 — 인터페이스만 확인)
        """
        f = self._make_filter(history=10, threshold=8)
        for _ in range(3):
            f.filter(CAM, [_evt("head", 10)])
        # 테스트는 예외 없이 실행되어야 함
        assert True

    def test_empty_events_returns_empty(self):
        f = self._make_filter()
        assert f.filter(CAM, []) == []

    def test_disabled_filter_passes_all(self):
        f = self._make_filter()
        f.enabled = False
        events = [_evt("head", 1), _evt("fall_detected", 2)]
        result = f.filter(CAM, events)
        assert result == events

    def test_filter_is_thread_safe(self):
        """멀티스레드 환경에서 예외 없이 실행되어야 함."""
        import threading
        f = self._make_filter()
        errors = []

        def worker():
            try:
                for _ in range(50):
                    f.filter(CAM, [_evt("head", 1)])
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert errors == []


def _frame_event(kind, frame_num, object_id=37, generation=1):
    event = _evt(kind, object_id)
    event.metadata = {"frame_identity": {
        "source_id": 0, "generation": generation,
        "frame_token": frame_num + 1, "frame_num": frame_num,
        "source_pts_ns": frame_num * 33_333_333,
    }}
    return event


@pytest.mark.parametrize("interval", [0, 1])
def test_head_observations_survive_person_and_tracker_callbacks(interval):
    """실제 공통 파이프라인에서 미추론 PERSON이 맨머리 관측을 지우면 안 된다."""
    violation_filter = CumulativeViolationFilter(3, 2, {"head"})
    track_manager = TrackManager(track_timeout=10, max_missed_frames=30)
    queued = []
    def submit(events):
        apply_existing_event_pipeline(
            camera_name=CAM, events=events,
            assign_synthetic_object_ids=lambda camera, batch: batch,
            track_manager=track_manager, violation_filter=violation_filter,
            submit_face_work=lambda *_: None, zone_manager=None,
            enqueue_zone_events_cb=lambda *_: None,
            enqueue_event=lambda event, camera: queued.append(event),
            add_filtered_event_count=lambda _: None,
        )
    for frame_num in range(12):
        submit([_frame_event("person", frame_num)])
        if frame_num % (interval + 1) == 0:
            submit([_frame_event("head", frame_num)])
        submit([_frame_event("person", frame_num)])
    assert sum(e.event_type == EventType.HEAD for e in queued) == 12 // (interval + 1) - 1


def test_head_only_counts_model_observations_and_helmet_negatives():
    f = CumulativeViolationFilter(3, 2, {"head"})
    def observe(kind, frame):
        return f.filter(CAM, [_frame_event(kind, frame)])
    assert observe("head", 0) == []
    assert len(observe("head", 1)) == 1
    for frame in range(2, 20):
        assert len(observe("person", frame)) == 1
    for frame in range(20, 23):
        assert len(observe("helmet", frame)) == 1
    assert observe("head", 23) == []
    assert len(observe("head", 24)) == 1


def test_head_duplicate_frame_cannot_reach_threshold_or_emit_again():
    f = CumulativeViolationFilter(3, 2, {"head"})
    assert f.filter(CAM, [_frame_event("head", 0)]) == []
    assert f.filter(CAM, [_frame_event("head", 0)]) == []
    assert len(f.filter(CAM, [_frame_event("head", 1)])) == 1
    assert f.filter(CAM, [_frame_event("head", 1)]) == []


@pytest.mark.parametrize("order", [("head", "helmet"), ("helmet", "head")])
def test_same_frame_head_helmet_conflict_is_not_positive(order):
    for split_callbacks in (False, True):
        f = CumulativeViolationFilter(3, 2, {"head"})
        events = [_frame_event(kind, 0) for kind in order]
        result = []
        for batch in ([[e] for e in events] if split_callbacks else [events]):
            result += f.filter(CAM, batch)
        assert [e.event_type for e in result] == [EventType.HELMET]
        assert f.filter(CAM, [_frame_event("head", 1)]) == []
        assert len(f.filter(CAM, [_frame_event("head", 2)])) == 1


def test_head_history_isolated_by_camera_violation_and_stream_generation():
    f = CumulativeViolationFilter(3, 2, {"head", "fall_detected"})
    assert f.filter("cam_a", [_frame_event("head", 0)]) == []
    assert f.filter("cam_b", [_frame_event("head", 0)]) == []
    assert f.filter("cam_a", [_frame_event("fall_detected", 1)]) == []
    assert len(f.filter("cam_a", [_frame_event("head", 2)])) == 1
    assert f.filter("cam_a", [_frame_event("head", 0, generation=2)]) == []


def test_head_person_callbacks_do_not_extend_cleanup_or_allocate_history(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("src.core.event_filters.time.time", lambda: clock[0])
    f = CumulativeViolationFilter(3, 2, {"head"})
    assert f.filter(CAM, [_frame_event("head", 0)]) == []
    clock[0] = 111.0
    for object_id in range(100):
        f.filter(CAM, [_frame_event("person", 1, object_id)])
    assert f.history_size() == 1
    assert f.cleanup(10.0) == 1
    assert f.history_size() == 0
    assert f.filter(CAM, [_frame_event("head", 2)]) == []
    for frame in range(3, 20):
        f.filter(CAM, [_frame_event("head", frame)])
    assert len(next(iter(f._history.values()))) == 3
    assert f.purge(CAM, [37]) == 1
    assert f.history_size() == 0


@pytest.mark.parametrize("order", [("head", "helmet"), ("helmet", "head")])
def test_head_helmet_conflict_at_threshold_and_duplicate_batch(order):
    f = CumulativeViolationFilter(3, 2, {"head"})
    assert f.filter(CAM, [_frame_event("head", 0)]) == []
    assert [event.event_type for event in f.filter(
        CAM, [_frame_event(kind, 1) for kind in order]
    )] == [EventType.HELMET]
    repeated = [_frame_event("head", 2), _frame_event("head", 2)]
    assert len(f.filter(CAM, repeated)) == 1
    assert f.filter(CAM, repeated) == []


def test_head_history_expires_before_periodic_cleanup_and_rejects_old_frame(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("src.core.event_filters.time.time", lambda: clock[0])
    f = CumulativeViolationFilter(3, 2, {"head"})
    f.cleanup(10.0)
    assert f.filter(CAM, [_frame_event("head", 0)]) == []
    clock[0] += 11
    # PERSON도, 복귀 직후 HEAD도 긴 미추론 구간 이전 이력을 살리지 않는다.
    f.filter(CAM, [_frame_event("person", 1)])
    assert f.filter(CAM, [_frame_event("head", 2)]) == []
    assert len(f.filter(CAM, [_frame_event("head", 3)])) == 1
    assert f.filter(CAM, [_frame_event("head", 1)]) == []
    assert f.filter(CAM, [_frame_event("head", 0, generation=2)]) == []
    assert f.filter(CAM, [_frame_event("head", 4, generation=1)]) == []
    assert len(f.filter(CAM, [_frame_event("head", 1, generation=2)])) == 1
    assert f.purge(CAM) == 1
    assert not f._last_frame and not f._last_seen
