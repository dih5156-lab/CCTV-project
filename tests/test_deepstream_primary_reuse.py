"""실제 후보 메서드로 프레임 경계·빈 결과·재사용·보관 상한을 검증한다."""
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


class Frame:
    def __init__(self, number=1, source=0):
        self.source_id = source
        self.frame_num = number
        self.buf_pts = number * 33333333
        self.frame_user_meta_list = SimpleNamespace(next=None, data=SimpleNamespace(
            base_meta=SimpleNamespace(meta_type=1), user_meta_data=SimpleNamespace(unique_id=1)))


@pytest.fixture
def processor(monkeypatch):
    from src.core import deepstream_processor as module

    monkeypatch.setattr(module, "select_yolo_output", lambda tensor, pyds: SimpleNamespace(buffer=getattr(tensor, "pointer", 101)))
    monkeypatch.setattr(module, "pyds", SimpleNamespace(
        get_ptr=lambda value: value, NVDSINFER_TENSOR_OUTPUT_META=1,
        NvDsUserMeta=SimpleNamespace(cast=lambda value: value),
        NvDsInferTensorMeta=SimpleNamespace(cast=lambda value: value)))
    obj = object.__new__(module.DeepStreamProcessor)
    obj._primary_detection_lock = threading.Lock()
    obj._primary_detection_cache = {}
    obj._pose_gie_id = 1
    obj._detections_from_tensor = Mock(return_value=[])
    obj._filter_detections_for_camera = lambda value, camera: value
    obj._event_type_for_label = lambda label: label
    obj._increment_stat = Mock()
    return obj


def test_same_frame_computes_once_even_when_empty(processor):
    frame = Frame()
    tensor = frame.frame_user_meta_list.data.user_meta_data
    processor._inject_primary_person_object_meta(None, frame, "camera_100")
    assert processor._consume_primary_detections(tensor, frame) == []
    assert processor._detections_from_tensor.call_count == 1
    assert not processor._primary_detection_cache
    processor._consume_primary_detections(tensor, frame)
    assert processor._detections_from_tensor.call_count == 2


def test_other_frame_source_pts_or_model_cannot_reuse(processor):
    frame = Frame()
    tensor = frame.frame_user_meta_list.data.user_meta_data
    key = processor._primary_detection_key(tensor, frame)
    processor._primary_detection_cache[key] = [{"label": "helmet", "confidence": 0.9}]
    for field in ("source_id", "frame_num", "buf_pts"):
        previous = getattr(frame, field)
        setattr(frame, field, previous + 1)
        assert processor._consume_primary_detections(tensor, frame) == []
        setattr(frame, field, previous)
    assert processor._consume_primary_detections(SimpleNamespace(unique_id=2), frame) == []
    assert processor._consume_primary_detections(SimpleNamespace(unique_id=1, pointer=202), Frame()) == []
    assert processor._consume_primary_detections(tensor, Frame()) == [{"label": "helmet", "confidence": 0.9}]


def test_dropped_frames_do_not_grow_cache(processor):
    frames = [Frame(i) for i in range(80)]
    for frame in frames:
        processor._inject_primary_person_object_meta(None, frame, "camera_100")
    assert len(processor._primary_detection_cache) == 64
    assert all(key[2] >= 16 for key in processor._primary_detection_cache)


def test_camera_reset_discards_previous_input_results(processor):
    processor._primary_detection_cache[(101, 0, 1, 33333333, 1)] = []
    processor._context_worker = None
    processor._face_identity_cache = {}
    for name in ("track_manager", "violation_filter", "_debouncer", "_synthetic_id_assigner", "_context_event_store"):
        setattr(processor, name, Mock())
    processor._reset_camera_tracking_state("camera_100")
    assert not processor._primary_detection_cache
