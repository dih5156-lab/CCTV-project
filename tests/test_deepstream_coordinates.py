"""ROI, pose and events must describe the mux surface, including its padding."""

import threading
from copy import copy
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from src.core import deepstream_processor as ds
from src.core._deepstream_event_factory import (
    emit_tensor_events,
    object_meta_events_from_frame,
    process_batch_frames,
)
from src.core._preview_frame_store import FRAME_IDENTITY_MARKER
from src.core.event_debouncer import EventDebouncer
from src.core.events import EventType


@pytest.fixture
def coordinate_case(monkeypatch):
    monkeypatch.setenv("DS_STREAM_WIDTH", "1920")
    monkeypatch.setenv("DS_STREAM_HEIGHT", "1080")
    monkeypatch.setenv("DS_YOLO_INPUT_SIZE", "640")
    proc = object.__new__(ds.DeepStreamProcessor)
    proc._primary_detection_lock = threading.Lock()
    proc._primary_detection_cache = {}
    proc._pose_gie_id, proc._helmet_gie_id, proc._person_gie_id = 1, 2, 1
    proc._crop_pose_enabled = False
    proc._task_by_gie, proc._labels_by_gie = {}, {}
    proc._class_ids_by_gie, proc._confidence_by_gie = {}, {}
    proc._yolo_task, proc._yolo_labels = "pose", ["person"]
    proc._yolo_class_ids, proc._yolo_conf_threshold = {0}, 0.5
    proc._yolo_iou_threshold, proc._yolo_max_detections = 0.5, 10
    proc._yolo_postprocess_mode = "vectorized"
    proc._is_fall_pose = lambda *args: False
    proc._is_valid_person_pose = lambda *args: True
    proc._record_yolo_postprocess_timing = Mock()
    proc._filter_detections_for_camera = lambda detections, camera: detections
    # mux box (600,300,300,600), point (750,450), letterboxed to 640x640.
    output = np.zeros((56, 100), dtype=np.float32)
    output[:5, 0] = [250, 340, 100, 200, 0.9]
    output[5:, 0] = np.tile([250, 290, 0.9], 17)
    monkeypatch.setattr(ds, "select_yolo_output", lambda *args: NS(buffer=101))
    monkeypatch.setattr(ds, "layer_to_numpy", lambda *args: output)
    added = []
    fake_pyds = NS(
        NVDSINFER_TENSOR_OUTPUT_META=100,
        get_ptr=lambda value: value,
        NvDsUserMeta=NS(cast=lambda value: value),
        NvDsInferTensorMeta=NS(cast=lambda value: value),
        NvDsObjectMeta=NS(cast=lambda value: value),
        nvds_acquire_obj_meta_from_pool=lambda batch: NS(rect_params=NS()),
        nvds_add_obj_meta_to_frame=lambda frame, obj, parent: added.append(obj),
    )
    monkeypatch.setattr(ds, "pyds", fake_pyds)
    tensor = NS(unique_id=1)
    user = NS(base_meta=NS(meta_type=100), user_meta_data=tensor)
    frame = NS(source_frame_width=3840, source_frame_height=2160,
               source_id=0, frame_num=1, buf_pts=33333333, bInferDone=False,
               frame_user_meta_list=NS(data=user, next=None), obj_meta_list=None)
    return proc, frame, tensor, fake_pyds, added


def test_one_person_per_track_across_pose_and_object_metadata(coordinate_case):
    proc, frame, _, pyds, added = coordinate_case
    proc._feature_flags_for_camera = lambda _: {"use_pose": True, "use_appearance": True}
    proc._pphuman_sgie_enabled = True
    proc._decode_pphuman_for_obj = lambda obj: {"track": obj.object_id}
    proc._add_osd_overlays = lambda *_: None
    pyds.NvDsFrameMeta = NS(cast=lambda value: value)
    assert proc._inject_primary_person_object_meta(object(), frame, "cam") == 1
    primary = added[0]
    primary.object_id = 37
    second = copy(primary)
    second.object_id = 38
    second.rect_params = NS(left=0, top=0, width=30, height=40)
    frame.obj_meta_list = NS(data=primary, next=NS(data=second, next=None))
    # 다음 프레임에는 텐서 없이 같은 트랙의 객체 메타만 들어온다.
    following = copy(frame)
    following.frame_num += 1
    following.frame_user_meta_list = None
    following.obj_meta_list = NS(data=primary, next=None)
    batch = NS(frame_meta_list=NS(data=frame, next=NS(data=following, next=None)))
    emitted = []
    proc._apply_existing_event_pipeline = lambda camera, events: emitted.extend(events)
    process_batch_frames(
        batch_meta=batch, pyds_module=pyds, pad_to_camera={0: "cam"},
        frames_processed=0, tensor_probe_warned=False, cleanup_interval=0,
        cleanup_callback=lambda: None, emit_tensor_events_for_frame=proc._emit_tensor_events,
        object_meta_events_for_frame=proc._object_meta_events_from_frame,
        apply_existing_event_pipeline=proc._apply_existing_event_pipeline, tensor_warn_log=lambda _: None,
    )
    assert [(e.metadata["frame_num"], e.object_id) for e in emitted] == [(1, 37), (1, 38), (2, 37)]
    assert len(emitted[0].keypoints) == 17
    assert emitted[0].keypoints[0][:2] == pytest.approx([750, 450])
    assert emitted[0].metadata["appearance"] == {"track": 37}
    assert emitted[-1].keypoints is None


@pytest.mark.parametrize("source_size", [(3840, 2160), (1920, 1080), (1280, 960), (1080, 1920)])
def test_tensor_roi_and_events_share_mux_coordinates(coordinate_case, source_size):
    proc, frame, tensor, pyds, added = coordinate_case
    frame.source_frame_width, frame.source_frame_height = source_size
    detections = proc._detections_from_tensor(tensor, frame)
    assert detections[0]["box"] == (600, 300, 300, 600)
    assert detections[0]["keypoints"][0][:2] == pytest.approx([750, 450])
    assert proc._inject_primary_person_object_meta(object(), frame, "cam") == 1
    rect = added[0].rect_params
    assert (rect.left, rect.top, rect.width, rect.height) == (600, 300, 300, 600)
    added[0].object_id = 37
    frame.obj_meta_list = NS(data=added[0], next=None)
    def flags(camera):
        return {"use_appearance": True, "use_fall": True, "use_helmet": True}
    tracker_events = object_meta_events_from_frame(
        frame_meta=frame, camera_name="cam", pyds_module=pyds,
        pphuman_sgie_enabled=False, feature_flags_for_camera=flags,
        decode_pphuman_for_obj=lambda obj: {}, event_type_for_label=proc._event_type_for_label)
    captured = []
    emit_tensor_events(
        batch_meta=object(), frame_meta=frame, camera_name="cam", pyds_module=pyds,
        detections_from_tensor=proc._detections_from_tensor, add_osd_overlays=lambda *args: None,
        apply_existing_event_pipeline=lambda camera, events: captured.extend(events),
        feature_flags_for_camera=flags, event_type_for_label=proc._event_type_for_label,
        object_meta_events_for_frame=lambda *args: tracker_events)
    for event in tracker_events + captured:
        assert (event.metadata["frame_width"], event.metadata["frame_height"]) == (1920, 1080)
        assert event.object_id == 37
        assert (event.x, event.y, event.width, event.height) == (600, 300, 300, 600)


@pytest.mark.parametrize("crop_enabled", [False, True])
@pytest.mark.parametrize("box,expected", [
    ((-20, -10, 100, 100), (0, 0, 80, 90)),
    ((1900, 1000, 100, 100), (1900, 1000, 20, 80)),
    ((1920, 100, 100, 100), None),
    ((100, 1080, 100, 100), None),
    ((100, 100, 0, 100), None),
])
def test_native_roi_clips_edges_and_rejects_empty(coordinate_case, crop_enabled, box, expected):
    proc, frame, tensor, pyds, added = coordinate_case
    proc._crop_pose_enabled = crop_enabled
    proc._detections_from_tensor = lambda *args: [dict(label="person", box=box, confidence=0.9)]
    assert proc._inject_primary_person_object_meta(object(), frame, "cam") == int(expected is not None)
    assert len(added) == int(expected is not None)
    if expected is not None:
        rect = added[0].rect_params
        assert (rect.left, rect.top, rect.width, rect.height) == expected


def test_tensor_respects_nondefault_mux_size(coordinate_case, monkeypatch):
    proc, frame, tensor, _, _ = coordinate_case
    monkeypatch.setenv("DS_STREAM_WIDTH", "1280")
    monkeypatch.setenv("DS_STREAM_HEIGHT", "960")
    detection = proc._detections_from_tensor(tensor, frame)[0]
    assert detection["box"] == (400, 320, 200, 400)
    assert detection["keypoints"][0][:2] == pytest.approx([500, 420])


@pytest.mark.parametrize("source_size", [(3840, 2160), (640, 480)])
def test_crop_pose_restores_points_and_metadata_to_mux(coordinate_case, source_size, monkeypatch):
    proc, frame, _, _, _ = coordinate_case
    monkeypatch.setenv("DS_POSE_INPUT_SIZE", "640")
    frame.source_frame_width, frame.source_frame_height = source_size
    proc._crop_pose_results = 0
    proc._add_osd_overlays = Mock()
    captured = []
    proc._filter_events_for_camera = lambda events, camera: events
    proc._apply_existing_event_pipeline = lambda camera, events: captured.extend(events)
    frame.obj_meta_list = NS(data=NS(
        class_id=0, object_id=37,
        rect_params=NS(left=1500, top=400, width=300, height=600),
        obj_user_meta_list=frame.frame_user_meta_list), next=None)
    assert proc._emit_crop_pose_events(object(), frame, "cam") == 1
    event = captured[0]
    assert (event.x, event.y, event.width, event.height) == (1500, 400, 300, 600)
    assert event.keypoints[0][:2] == pytest.approx([1584.375, 671.875])
    assert (event.metadata["frame_width"], event.metadata["frame_height"]) == (1920, 1080)
    assert event.object_id == 37


@pytest.mark.parametrize("path", ["tensor", "object", "crop"])
def test_all_deepstream_paths_deliver_pts_to_fall_debouncer(
    coordinate_case, monkeypatch, debounce_clock, path
):
    """모델 연산만 대체하고 실제 메타 변환·공통 판정 경로의 영상시계를 확인한다."""
    proc, frame, _, pyds, _ = coordinate_case
    proc._debouncer = EventDebouncer(NS(events=NS(
        debounce_enabled=True, fall_sustained_seconds=2.,
        fall_gap_reset_seconds=5., fall_resend_cooldown=60.,
    )), lambda *_: None)
    proc._crop_pose_results = 0
    proc._filter_events_for_camera = lambda events, camera: events
    proc._add_osd_overlays = lambda *_: None
    detections = [dict(box=(100, 100, 120, 70), confidence=.9, class_id=0,
                       label="person", object_id=37, is_fall=True)]
    monkeypatch.setattr(ds, "detections_from_yolo_output", lambda *args, **kwargs: detections)
    frame.obj_meta_list = NS(data=NS(
        class_id=0, object_id=37, obj_label="fall_detected", confidence=.9,
        rect_params=NS(left=100, top=100, width=120, height=70),
        obj_user_meta_list=frame.frame_user_meta_list), next=None)
    decisions = []

    def consume(camera, events):
        for event in events:
            if event.event_type == EventType.FALL_DETECTED:
                assert event.timestamp > 1_000_000_000
                decisions.append(proc._should_enqueue_event(event, camera))

    proc._apply_existing_event_pipeline = consume
    for seconds in range(3):
        debounce_clock.now = 1_000_000 + seconds * 4
        frame.frame_num, frame.buf_pts = seconds * 30, seconds * 1_000_000_000
        frame.misc_frame_info = [FRAME_IDENTITY_MARKER, 1, seconds + 1]
        if path == "tensor":
            emit_tensor_events(
                batch_meta=object(), frame_meta=frame, camera_name="cam", pyds_module=pyds,
                detections_from_tensor=lambda *_: detections, add_osd_overlays=lambda *_: None,
                apply_existing_event_pipeline=consume,
                feature_flags_for_camera=lambda _: {"use_pose": True},
                event_type_for_label=proc._event_type_for_label,
            )
        elif path == "object":
            consume("cam", object_meta_events_from_frame(
                frame_meta=frame, camera_name="cam", pyds_module=pyds,
                pphuman_sgie_enabled=False, feature_flags_for_camera=lambda _: {"use_pose": True},
                decode_pphuman_for_obj=lambda _: {}, event_type_for_label=proc._event_type_for_label,
            ))
        else:
            proc._emit_crop_pose_events(object(), frame, "cam")
    assert decisions == [False, False, True]


@pytest.mark.parametrize("crop_enabled", [False, True])
def test_object_helmet_tensor_reaches_events_in_mux_coordinates(
    coordinate_case, monkeypatch, crop_enabled
):
    """객체 SGIE 안전모 출력은 부모 ROI로 복원하며 pose 텐서는 건드리지 않는다."""
    proc, frame, _, _, _ = coordinate_case
    proc._crop_pose_enabled = crop_enabled
    proc._helmet_enabled = True
    proc._pose_gie_id = 3 if crop_enabled else 1
    proc._task_by_gie = {2: "detect"}
    proc._labels_by_gie = {2: ["helmet", "head"]}
    proc._class_ids_by_gie = {2: {0, 1}}
    proc._feature_flags_for_camera = lambda _: {"use_helmet": True}
    proc._object_meta_events_from_frame = lambda *_: []
    proc._emit_crop_pose_events = Mock(return_value=0)
    proc._add_osd_overlays = Mock()
    captured = []
    proc._apply_existing_event_pipeline = lambda camera, events: captured.extend(events)
    frame.frame_user_meta_list = None
    frame.buf_pts = 2_000_000_000
    frame.misc_frame_info = [FRAME_IDENTITY_MARKER, 1, 9]
    tensors = [NS(unique_id=3), NS(unique_id=2), NS(unique_id=4)]
    users = None
    for tensor in reversed(tensors):
        users = NS(data=NS(base_meta=NS(meta_type=100), user_meta_data=tensor), next=users)
    frame.obj_meta_list = NS(data=NS(
        class_id=0, object_id=37,
        rect_params=NS(left=1500., top=400., width=300., height=600.),
        obj_user_meta_list=users), next=None)
    selected = []
    def select(tensor, _):
        selected.append(tensor.unique_id)
        return object()
    monkeypatch.setattr(ds, "select_yolo_output", select)
    # 300x600 ROI -> 320x320 letterbox. 맨머리 ROI box=(60,60,120,120).
    output = np.zeros((6, 100), dtype=np.float32)
    output[:, 0] = [144., 64., 64., 64., 0.05, 0.95]
    monkeypatch.setattr(ds, "layer_to_numpy", lambda *_: output)
    monkeypatch.setenv("DS_HELMET_INPUT_SIZE", "320")

    assert proc._emit_tensor_events(object(), frame, "cam") == 1
    assert selected == [2]
    assert len(captured) == 1
    event = captured[0]
    assert event.event_type == EventType.HEAD
    assert (event.x, event.y, event.width, event.height) == (1560, 460, 120, 120)
    assert event.object_id == 37
    assert (event.metadata["frame_width"], event.metadata["frame_height"]) == (1920, 1080)
    assert event.metadata["frame_identity"]["source_pts_ns"] == 2_000_000_000
    assert proc._emit_crop_pose_events.call_count == int(crop_enabled)


@pytest.mark.parametrize("box,expected", [
    ((0, 0, 100, 100), (1900, 1000, 20, 80)),
    ((30, 100, 50, 50), None),
])
@pytest.mark.parametrize("object_id", [37, -1, 0xFFFFFFFFFFFFFFFF])
def test_helmet_roi_clips_mux_edges_and_preserves_parent_id(
    coordinate_case, box, expected, object_id
):
    """부모 ROI 가장자리와 미할당 tracker ID가 외부 이벤트를 오염시키지 않는다."""
    proc, frame, tensor, _, _ = coordinate_case
    tensor.unique_id = 2
    proc._feature_flags_for_camera = lambda _: {"use_helmet": True}
    proc._detections_from_tensor = Mock(return_value=[dict(
        box=box, label="helmet", class_id=0, confidence=.9,
        gie_id=2, task="detect", frame_width=100, frame_height=200,
    )])
    captured = []
    proc._apply_existing_event_pipeline = lambda camera, events: captured.extend(events)
    proc._add_osd_overlays = Mock()
    frame.obj_meta_list = NS(data=NS(
        object_id=object_id, rect_params=NS(left=1900., top=1000., width=100., height=200.),
        obj_user_meta_list=frame.frame_user_meta_list), next=None)
    assert proc._emit_helmet_object_events(object(), frame, "cam") == int(expected is not None)
    proc._detections_from_tensor.assert_called_once_with(tensor, frame, roi_size=(100, 200))
    if expected is not None:
        event = captured[0]
        assert event.event_type == EventType.HELMET
        assert (event.x, event.y, event.width, event.height) == expected
        assert event.object_id == (37 if object_id == 37 else None)
        assert (event.metadata["frame_width"], event.metadata["frame_height"]) == (1920, 1080)
    else:
        assert not captured
        proc._add_osd_overlays.assert_not_called()


@pytest.mark.parametrize("enabled,gie_id,roi_width", [
    (False, 2, 100), (True, None, 100), (True, 4, 100), (True, 2, 0),
])
def test_helmet_skips_disabled_unknown_tensor_and_empty_roi(
    coordinate_case, enabled, gie_id, roi_width
):
    """꺼진 기능·다른 모델·빈 ROI를 안전모 결과로 해석하지 않는다."""
    proc, frame, tensor, _, _ = coordinate_case
    tensor.unique_id = gie_id
    proc._feature_flags_for_camera = lambda _: {"use_helmet": enabled}
    proc._detections_from_tensor = Mock()
    proc._apply_existing_event_pipeline = Mock()
    frame.obj_meta_list = NS(data=NS(
        rect_params=NS(left=0., top=0., width=roi_width, height=200.),
        obj_user_meta_list=frame.frame_user_meta_list), next=None)
    assert proc._emit_helmet_object_events(object(), frame, "cam") == 0
    proc._detections_from_tensor.assert_not_called()
    proc._apply_existing_event_pipeline.assert_not_called()
