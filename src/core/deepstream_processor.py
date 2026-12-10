"""Jetson의 DeepStream 입력·추론·이벤트 전달을 조정한다.

실행에는 DeepStream SDK, pyds, GStreamer의 파이썬 바인딩이 필요하다.
SDK가 없는 환경에서도 모듈은 가져올 수 있지만 프로세서 생성은 제한한다.

추론·추적·미리보기 구성은 설정에 따라 달라지므로 실제 연결은
`_build_pipeline()`과 `_deepstream_pipeline_builder`에서 확인한다.
배치 메타데이터는 공통 이벤트 후처리를 거치며, 발행 스레드는 선택된
영속 접수 경로 또는 기존 MQTT 경로로 전달한다.
"""

from __future__ import annotations

import errno
import importlib
import json
import logging
import os
import threading
import time
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from queue import Empty, Queue
from threading import Event
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple, Union

from ..config import AppConfig
from ..protocols.mqtt_publisher import MqttEventPublisher
from ..utils.face_recognition import FaceRecognitionEngine
from ..utils.zone_detection import ZoneEvent, ZoneManager
from . import _deepstream_element_config as ds_element_config
from . import _deepstream_env as ds_env
from ._context_event_store import ContextEventStore
from ._deepstream_context_worker import DeepStreamContextWorker
from ._deepstream_event_factory import (
    detections_to_events,
    emit_tensor_events,
    filter_detections_for_camera,
    filter_events_for_camera,
    object_meta_events_from_frame,
    process_batch_frames,
)
from ._deepstream_event_queue import (
    apply_existing_event_pipeline as ds_apply_existing_event_pipeline,
)
from ._deepstream_event_queue import enqueue_queue_item as ds_enqueue_queue_item
from ._deepstream_event_queue import enqueue_zone_events as ds_enqueue_zone_events
from ._deepstream_face_context import (
    remove_camera_face_cache,
    run_deepstream_face_recognition,
)
from ._deepstream_labels import (
    event_type_for_label,
    load_pphuman_label_map,
    load_yolo_labels,
    resolve_pphuman_sgie_backend_name,
)
from ._deepstream_model_flags import flags_to_detection_modes, normalize_model_flags
from ._deepstream_model_metrics import ModelInferenceMetrics
from ._deepstream_osd import add_osd_overlays as ds_add_osd_overlays
from ._deepstream_pipeline_builder import (
    add_pipeline_elements,
    configure_pipeline_elements_bundle,
    create_h264_encoder_elements,
    create_output_elements,
    create_pipeline_elements_bundle,
    create_preview_elements,
    link_deepstream_pipeline_path,
    register_pipeline_runtime_hooks,
    start_pipeline_runtime,
    stop_pipeline_runtime,
    validate_pipeline_prerequisites,
)
from ._deepstream_primary_metrics import PrimaryFrameMetrics
from ._deepstream_source_health import (
    build_camera_status_map,
    build_deepstream_stats_fields,
    build_source_entries,
    camera_id_from_message,
    execute_pipeline_restart,
    handle_bus_message,
    mark_restart_pending_if_allowed,
    mark_source_failed,
    start_pipeline_restart_thread,
)
from ._deepstream_source_health import (
    next_source_retry_delay as compute_next_source_retry_delay,
)
from ._deepstream_source_manager import (
    attach_camera_source_to_pipeline,
    attach_camera_sources_batch,
)
from ._deepstream_source_state import rebuild_pad_to_camera
from ._deepstream_tensor_utils import (
    layer_to_numpy,
    select_yolo_output,
    tensor_gie_id,
)
from ._deepstream_tensor_utils import (
    read_pphuman_obj_scores as tensor_read_pphuman_obj_scores,
)
from ._deepstream_topology import (
    any_camera_flag,
    feature_flags_for_camera,
    inference_topology_signature,
)
from ._event_context import (
    log_appearance_capability_hints as event_context_log_appearance_capability_hints,
)
from ._event_context import (
    refresh_appearance_conditions as event_context_refresh_appearance_conditions,
)
from ._event_publish import run_publish_loop
from ._face_snapshot import save_recognized_face_snapshot
from ._fall_aux_policy import aux_result_confirms_fall, should_confirm_fall_with_aux
from ._fall_shadow_review import (
    FallShadowReviewConfig,
    FallShadowReviewRecorder,
)
from ._h264_poc_fixer import H264PocFixer
from ._preview_frame_store import (
    PreviewFrameStore,
    process_preview_sample,
    read_frame_identity,
    read_single_preview_identity,
)
from ._synthetic_object_ids import SyntheticObjectIdAssigner, event_iou
from ._yolo_postprocess import (
    detections_from_yolo_output,
    map_yolo_box_to_frame,
    nms_detections,
    restore_crop_keypoints,
)
from .ai._appearance_analyzer import BAG_CLASSES, AppearanceAnalyzer
from .ai._appearance_pipeline import AppearancePipeline
from .ai._attribute_backends import decode_pphuman_scores
from .ai._fall_detector import FallDetector
from .ai._falldata_aux import FallDataAuxVerifier
from .base_processor import BaseProcessor, validate_managed_camera
from .event_debouncer import EventDebouncer
from .event_filters import CumulativeViolationFilter, TrackManager
from .events import DetectionEvent, EventType

logger = logging.getLogger(__name__)

_DS_CONFIG_DIR = Path(__file__).parent.parent.parent / "config" / "deepstream"
_INFER_CONFIG   = _DS_CONFIG_DIR / "config_infer_primary.txt"
_PERSON_INFER_CONFIG = _DS_CONFIG_DIR / "config_infer_person_primary.txt"
_POSE_SGIE_INFER_CONFIG = _DS_CONFIG_DIR / "config_infer_pose_sgie.txt"
_HELMET_INFER_CONFIG = _DS_CONFIG_DIR / "config_infer_helmet.txt"
_HELMET_SGIE_INFER_CONFIG = _DS_CONFIG_DIR / "config_infer_helmet_sgie.txt"
_PPHUMAN_SGIE_INFER_CONFIG = _DS_CONFIG_DIR / "config_infer_pa100k_sgie.txt"
_PPHUMAN_INFER_CONFIG = _DS_CONFIG_DIR / "config_infer_pphuman.txt"
_TRACKER_CONFIG = _DS_CONFIG_DIR / "config_tracker_iou.yml"
_STREAMMUX_CONFIG = _DS_CONFIG_DIR / "config_streammux.txt"
_LABELS_FILE    = _DS_CONFIG_DIR / "labels.txt"
_HELMET_LABELS_FILE = _DS_CONFIG_DIR / "labels_helmet.txt"
_TRACKER_LIB = "/opt/nvidia/deepstream/deepstream/lib/libnvds_nvmultiobjecttracker.so"

Gst: Any = None
GLib: Any = None
pyds: Any = None


def _has_deepstream_modules() -> bool:
    """네이티브 모듈을 import하지 않고 DeepStream Python 모듈 존재만 확인한다."""
    return (
        importlib.util.find_spec("gi") is not None
        and importlib.util.find_spec("pyds") is not None
    )


DEEPSTREAM_AVAILABLE: bool = _has_deepstream_modules()


def _ensure_deepstream_loaded() -> bool:
    """실제 DeepStream/GStreamer 사용 직전에 네이티브 모듈을 로드한다."""
    global DEEPSTREAM_AVAILABLE, GLib, Gst, pyds

    if Gst is not None and GLib is not None and pyds is not None:
        return True
    if not DEEPSTREAM_AVAILABLE:
        return False

    try:
        gi = importlib.import_module("gi")
        gi.require_version("Gst", "1.0")
        pyds = importlib.import_module("pyds")
        GLib = importlib.import_module("gi.repository.GLib")
        Gst = importlib.import_module("gi.repository.Gst")
    except (ImportError, ValueError, OSError) as exc:
        Gst = None
        GLib = None
        pyds = None
        DEEPSTREAM_AVAILABLE = False
        logger.debug(
            "DeepStream 환경을 로드할 수 없습니다 (%s). "
            "DeepStreamProcessor 는 이 환경에서 비활성화됩니다.", exc
        )
        return False

    DEEPSTREAM_AVAILABLE = True
    logger.debug("DeepStream Python bindings (pyds) 로드 성공")
    return True


class DeepStreamProcessor(BaseProcessor):
    """NVIDIA DeepStream SDK 기반 다중 카메라 처리 파이프라인.

    Jetson Orin (또는 Linux + dGPU) 에서만 동작합니다.
    VideoProcessor 와 동일한 BaseProcessor 인터페이스를 구현하므로
    runtime.py 의 팩토리 함수를 통해 투명하게 교체됩니다.

    사용 방법:
        USE_DEEPSTREAM=1 환경변수를 설정하면 runtime.py 에서
        VideoProcessor 대신 이 클래스를 자동으로 선택합니다.
    """

    edge_runtime_backend = "deepstream"

    def __init__(self, config: AppConfig) -> None:
        if not DEEPSTREAM_AVAILABLE:
            raise RuntimeError(
                "DeepStreamProcessor 는 NVIDIA DeepStream SDK 와 pyds 바인딩이 "
                "설치된 환경(Jetson / Linux+GPU)에서만 실행할 수 있습니다.\n"
                "현재 환경에서는 USE_DEEPSTREAM=0 을 설정하거나 "
                "VideoProcessor 를 사용하세요."
            )

        super().__init__(config)
        logging.getLogger("src.core.event_filters").setLevel(logging.WARNING)

        self._init_runtime_state(config)
        self._init_yolo_settings()
        self._init_event_filters(config)
        self._init_ai_context(config)
        self._init_pipeline_handles()
        self._init_event_publisher(config)

        logger.info("DeepStreamProcessor 초기화됨 (Jetson 모드)")
        logger.info(
            "DeepStream 이벤트 디바운싱: %s (간격: %.2f초)",
            config.events.debounce_enabled,
            config.events.debounce_seconds,
        )
        logger.info("설정 디렉터리: %s", _DS_CONFIG_DIR)
        primary_config = _PERSON_INFER_CONFIG if self._crop_pose_enabled else _INFER_CONFIG
        if not primary_config.exists():
            logger.warning(
                "nvinfer 설정 파일이 없습니다: %s\n"
                "config/deepstream/ 디렉터리의 템플릿을 참고하세요.",
                primary_config,
            )
        if self._crop_pose_enabled and not _POSE_SGIE_INFER_CONFIG.exists():
            logger.warning("Pose SGIE 설정 파일이 없습니다: %s", _POSE_SGIE_INFER_CONFIG)
        helmet_config = _HELMET_SGIE_INFER_CONFIG if self._crop_pose_enabled else _HELMET_INFER_CONFIG
        if self._helmet_enabled and not helmet_config.exists():
            logger.warning("helmet/head nvinfer 설정 파일이 없습니다: %s", helmet_config)

    def _init_runtime_state(self, config: AppConfig) -> None:
        """런타임 상태, preview, 통계 카운터를 초기화한다."""
        self.running: bool = False
        self.stop_event = Event()
        # 치명적 CUDA/추론 오류는 stop/start로 지우지 않고 새 프로세스에서만 해제한다.
        self.process_restart_reason = ""
        self._output_mode = os.environ.get("DS_OUTPUT_MODE", "fakesink").strip().lower()
        self._crop_pose_enabled = self._env_bool("DS_CROP_POSE_ENABLED", False)
        self._tensor_probe_warned = False
        self._primary_detection_cache = {}
        self._primary_detection_lock = threading.Lock()
        # 라이브 관제 1080p WebRTC 위 실시간 박스 오버레이용 최신 프레임 탐지(메모리 전용, GPU/디스크 비용 없음).
        self._live_detections: Dict[str, Dict[str, Any]] = {}
        self._live_detections_lock = threading.Lock()
        self._preview_enabled = self._env_bool("DS_PREVIEW_ENABLED", True)
        self._preview_camera_id: Optional[str] = None
        self._preview_max_fps = self._read_preview_max_fps()
        self._preview_store = PreviewFrameStore(self._preview_max_fps)
        self._pipeline_restart_lock = threading.Lock()
        self._restart_request_lock = threading.Lock()
        self._cameras_json_lock = threading.Lock()
        self._face_work_queue: Queue = Queue(maxsize=8)
        self._face_worker_thread: Optional[threading.Thread] = None
        self._falldata_aux_queue: Queue = Queue(
            maxsize=int(os.environ.get("FALLDATA_AUX_QUEUE_MAXSIZE", "4"))
        )
        self._falldata_aux_thread: Optional[threading.Thread] = None
        self._falldata_shadow_last_at: Dict[str, float] = {}
        self._falldata_shadow_interval_sec = max(
            float(os.environ.get("FALLDATA_AUX_SHADOW_WINDOW_INTERVAL_SEC", "30")),
            1.0,
        )
        self._built_topology: Tuple[bool, bool, bool] = (False, False, False)
        self._pipeline_restart_pending: bool = False
        self._pipeline_restart_min_interval_sec = float(
            os.environ.get("DS_PIPELINE_RESTART_MIN_INTERVAL_SEC", "5.0")
        )
        self._last_pipeline_restart_at = 0.0
        self._source_failure_backoff_sec = float(os.environ.get("DS_SOURCE_FAILURE_BACKOFF_SEC", "60"))
        self._source_backoff_until: Dict[str, float] = {}
        self._source_last_error: Dict[str, str] = {}
        # I20: 카메라 단절/오류가 전체 파이프라인 재시작으로 이어지는 빈도·소요시간 계측.
        self._source_error_identified = 0
        self._source_error_unidentified = 0
        self._source_eos_identified = 0
        self._source_eos_unidentified = 0
        self._source_unidentified_stop = 0
        self._pipeline_restart_requested = 0
        self._pipeline_restart_rejected = 0
        self._pipeline_restart_executed = 0
        self._pipeline_restart_failed = 0
        self._pipeline_restart_seconds = 0.0
        self._helmet_enabled = self._env_bool("DS_HELMET_ENABLED", True)
        self._pphuman_sgie_enabled = self._env_bool("DS_PPHUMAN_SGIE_ENABLED", True)
        self._face_enabled_default = self._env_bool("DS_FACE_ENABLED", False)
        self._appearance_enabled_default = self._env_bool(
            "DS_APPEARANCE_ENABLED",
            bool(config.appearance.enabled),
        )
        self._cameras: Dict[str, Dict] = {}
        self._camera_ai_flags: Dict[str, Dict[str, bool]] = {}
        self._pad_to_camera: Dict[int, str] = {}
        self._context_event_store = ContextEventStore(
            ttl_sec=float(os.environ.get("DS_CONTEXT_EVENT_TTL_SEC", "2.0")),
            maxlen=int(os.environ.get("DS_CONTEXT_EVENTS_MAXLEN", "256")),
        )
        self.event_queue: Queue = Queue(maxsize=config.events.queue_max_size * 3)
        self._debouncer = EventDebouncer(config, self._increment_stat)
        self._frames_processed = 0
        self._frames_dropped = 0
        self._primary_frame_metrics = PrimaryFrameMetrics()
        self._primary_metrics_errors = 0
        self._model_inference_metrics = ModelInferenceMetrics()
        self._model_metrics_errors = 0
        self._events_detected = 0
        self._events_sent = 0
        self._events_dropped = 0
        self._events_filtered = 0
        self._events_failed = 0
        self._crop_pose_results = 0
        self._primary_probe_frames = 0
        self._primary_tensor_meta_count = 0
        self._primary_person_rois = 0
        self._crop_pose_person_objects = 0
        self._crop_pose_tensor_meta_count = 0
        self._yolo_postprocess_calls = 0
        self._yolo_postprocess_total_seconds = 0.0
        self._yolo_postprocess_max_seconds = 0.0

    def _increment_stat(self, field_name: str, delta: int = 1) -> int:
        """지정한 통계 카운터 값을 증가시키고 최신 값을 반환한다."""
        attr_name = f"_{field_name}"
        current = getattr(self, attr_name, 0)
        new_val = current + delta
        setattr(self, attr_name, new_val)
        return new_val

    def _record_yolo_postprocess_timing(self, elapsed_seconds: float) -> None:
        """YOLO 후처리 지연을 누적해 운영 통계에 노출한다."""
        self._yolo_postprocess_calls += 1
        self._yolo_postprocess_total_seconds += elapsed_seconds
        self._yolo_postprocess_max_seconds = max(
            self._yolo_postprocess_max_seconds,
            elapsed_seconds,
        )

    def _yolo_postprocess_stats(self) -> Dict[str, Any]:
        calls = int(getattr(self, "_yolo_postprocess_calls", 0))
        total_seconds = float(getattr(self, "_yolo_postprocess_total_seconds", 0.0))
        max_seconds = float(getattr(self, "_yolo_postprocess_max_seconds", 0.0))
        average_ms = total_seconds * 1000.0 / calls if calls else 0.0
        return {
            "yolo_postprocess_mode": getattr(self, "_yolo_postprocess_mode", "unknown"),
            "yolo_postprocess_calls": calls,
            "yolo_postprocess_avg_ms": round(average_ms, 3),
            "yolo_postprocess_max_ms": round(max_seconds * 1000.0, 3),
        }

    def _init_yolo_settings(self) -> None:
        """DeepStream nvinfer tensor 후처리 설정을 초기화한다."""
        crop_pose_enabled = bool(getattr(self, "_crop_pose_enabled", False))
        self._pose_gie_id = int(
            os.environ.get("DS_POSE_GIE_ID", "2" if crop_pose_enabled else "1")
        )
        self._person_gie_id = int(os.environ.get("DS_PERSON_GIE_ID", "1"))
        self._helmet_gie_id = int(
            os.environ.get("DS_HELMET_GIE_ID", "3" if crop_pose_enabled else "2")
        )
        self._pphuman_gie_id = int(
            os.environ.get("DS_PPHUMAN_GIE_ID", "4" if crop_pose_enabled else "3")
        )
        self._yolo_task = os.environ.get("DS_YOLO_TASK", "detect").strip().lower()
        self._yolo_conf_threshold = float(os.environ.get("DS_YOLO_CONFIDENCE", "0.35"))
        self._yolo_iou_threshold = float(os.environ.get("DS_YOLO_IOU_THRESHOLD", "0.45"))
        self._yolo_max_detections = int(os.environ.get("DS_YOLO_MAX_DETECTIONS", "100"))
        self._yolo_postprocess_mode = os.environ.get(
            "DS_YOLO_POSTPROCESS_MODE", "vectorized"
        ).strip().lower()
        if self._yolo_postprocess_mode not in {"vectorized", "legacy"}:
            raise ValueError(
                "DS_YOLO_POSTPROCESS_MODE는 'vectorized' 또는 'legacy'여야 합니다: "
                f"{self._yolo_postprocess_mode}"
            )
        self._yolo_class_ids = self._parse_class_ids("DS_YOLO_CLASS_IDS", {0})
        self._yolo_labels = self._load_yolo_labels(_LABELS_FILE, "DS_YOLO_LABELS")
        self._task_by_gie = {
            self._pose_gie_id: "pose" if crop_pose_enabled else self._yolo_task,
            self._helmet_gie_id: "detect",
        }
        if crop_pose_enabled:
            self._task_by_gie[self._person_gie_id] = "detect"
        self._labels_by_gie = {
            self._pose_gie_id: self._yolo_labels,
            self._helmet_gie_id: self._load_yolo_labels(
                _HELMET_LABELS_FILE,
                "DS_HELMET_LABELS",
                fallback=["helmet", "head"],
            ),
        }
        if crop_pose_enabled:
            self._labels_by_gie[self._person_gie_id] = self._yolo_labels
        self._class_ids_by_gie = {
            self._pose_gie_id: self._yolo_class_ids,
            self._helmet_gie_id: self._parse_class_ids("DS_HELMET_CLASS_IDS", {0, 1}),
        }
        if crop_pose_enabled:
            self._class_ids_by_gie[self._person_gie_id] = {0}
        self._confidence_by_gie = {
            self._pose_gie_id: float(os.environ.get("DS_POSE_CONFIDENCE", str(self._yolo_conf_threshold))),
            self._helmet_gie_id: float(os.environ.get("DS_HELMET_CONFIDENCE", "0.65")),
        }
        if crop_pose_enabled:
            self._confidence_by_gie[self._person_gie_id] = float(
                os.environ.get("DS_PERSON_CONFIDENCE", str(self._yolo_conf_threshold))
            )

    def _init_event_filters(self, config: AppConfig) -> None:
        """기존 VideoProcessor 후처리 필터를 재사용하도록 초기화한다."""
        self._synthetic_track_iou = float(os.environ.get("DS_SYNTHETIC_TRACK_IOU", "0.30"))
        self._synthetic_track_timeout = self._read_float_setting(
            "DS_SYNTHETIC_TRACK_TIMEOUT",
            config.processing.track_timeout_seconds,
            1.00,
        )
        self._synthetic_id_assigner = SyntheticObjectIdAssigner(
            track_iou=self._synthetic_track_iou,
            track_timeout=self._synthetic_track_timeout,
        )
        self._fall_detector = FallDetector(
            float(os.environ.get("DS_FALL_HEIGHT_RATIO", config.detection.fall_height_ratio)),
            angle_horizontal=float(os.environ.get("DS_FALL_ANGLE_HORIZONTAL", "55")),
            angle_inverted=float(os.environ.get("DS_FALL_ANGLE_INVERTED", "125")),
            bbox_aspect_ratio=float(os.environ.get("DS_FALL_BBOX_ASPECT_RATIO", "1.35")),
            span_bbox_aspect_ratio=float(os.environ.get("DS_FALL_SPAN_BBOX_ASPECT_RATIO", "1.20")),
            span_ratio=float(os.environ.get("DS_FALL_KEYPOINT_SPAN_RATIO", "0.55")),
            score_threshold=float(os.environ.get("DS_FALL_SCORE_THRESHOLD", "3.0")),
            enable_folded_pose=self._env_bool("DS_FALL_ENABLE_FOLDED_POSE", False),
            folded_pose_max_span_ratio=float(
                os.environ.get("DS_FALL_FOLDED_POSE_MAX_SPAN_RATIO", "0.30")
            ),
            suppress_sitting_like_pose=self._env_bool(
                "DS_FALL_SUPPRESS_SITTING_LIKE_POSE",
                False,
            ),
            sitting_like_aspect_ratio=float(
                os.environ.get("DS_FALL_SITTING_LIKE_ASPECT_RATIO", "1.45")
            ),
            min_keypoint_confidence=float(os.environ.get("DS_FALL_MIN_KEYPOINT_CONFIDENCE", "0.25")),
            min_hip_confidence=float(os.environ.get("DS_FALL_MIN_HIP_CONFIDENCE", "0.25")),
            min_leg_confidence=float(os.environ.get("DS_FALL_MIN_LEG_CONFIDENCE", "0.35")),
        )
        self.track_manager = TrackManager(
            track_timeout=self._synthetic_track_timeout,
            track_iou_threshold=self._read_float_setting(
                "DS_TRACK_IOU_THRESHOLD",
                config.processing.track_iou_threshold,
                0.50,
            ),
            min_track_frames=self._read_int_setting(
                "DS_MIN_TRACK_FRAMES",
                config.processing.min_track_frames,
                3,
            ),
            max_missed_frames=self._read_int_setting(
                "DS_TRACK_MAX_MISSED_FRAMES",
                config.processing.track_max_missed_frames,
                30,
            ),
        )
        self.violation_filter = CumulativeViolationFilter(
            history_max_size=config.processing.detection_history_size,
            violation_threshold=config.processing.violation_threshold,
            violation_types={"head"},
            enabled=config.processing.cumulative_detection_enabled,
        )
        # 첫 주기 정리 전에도 기존 이력 만료 시간을 적용한다.
        self.violation_filter.cleanup(self._synthetic_track_timeout * 10)

    @staticmethod
    def _read_float_setting(env_name: str, config_value: Any, default: float) -> float:
        """환경변수/설정값/기본값 우선순위로 float 설정값을 읽는다."""
        return ds_env.read_float_setting(env_name, config_value, default)

    @staticmethod
    def _read_int_setting(env_name: str, config_value: Any, default: int) -> int:
        """환경변수/설정값/기본값 우선순위로 int 설정값을 읽는다."""
        return ds_env.read_int_setting(env_name, config_value, default)

    def _init_ai_context(self, config: AppConfig) -> None:
        """얼굴/외형/구역 후처리 컨텍스트를 초기화한다."""
        self._face_snapshot_enabled = self._env_bool("FACE_SNAPSHOT_ENABLED", False)
        self._face_snapshot_dir = Path(os.environ.get("FACE_SNAPSHOT_DIR", "data/face_snapshots"))
        self._face_snapshot_cooldown_sec = float(os.environ.get("FACE_SNAPSHOT_COOLDOWN_SEC", "30.0"))
        self._last_face_snapshot_at: Dict[Tuple[str, str], float] = {}
        face_device = os.environ.get("FACE_DEVICE", config.detection.device)
        if os.environ.get("FACE_RECOGNITION_BACKEND", "auto").strip().lower() in {
            "commercial_tensorrt",
            "yunet_sface_tensorrt",
        }:
            from .ai._commercial_face_service import create_face_recognition_engine

            self.face_recognizer = create_face_recognition_engine(device=face_device)
        else:
            self.face_recognizer = FaceRecognitionEngine(device=face_device)
        self._face_identity_cache: Dict[Tuple[str, int], Dict[str, Any]] = {}
        appearance_models_enabled = bool(config.appearance.enabled) or bool(
            getattr(self, "_appearance_enabled_default", False)
        )
        self._appearance = AppearanceAnalyzer(
            backend_name=config.appearance.backend,
            backend_model_path=(
                config.appearance.model_path if appearance_models_enabled else None
            ),
            backend_label_map_path=(
                config.appearance.label_map_path if appearance_models_enabled else None
            ),
            backend_runtime=config.appearance.runtime,
            backend_device=os.environ.get("APPEARANCE_DEVICE", "cpu"),
            backend_input_size=config.appearance.input_size,
            backend_score_threshold=config.appearance.score_threshold,
            bbox_expand_ratio=config.appearance.bbox_expand_ratio,
            color_model_path=(
                os.environ.get("APPEARANCE_COLOR_MODEL_PATH")
                if appearance_models_enabled
                else None
            ),
            color_label_map_path=(
                os.environ.get("APPEARANCE_COLOR_LABEL_MAP_PATH")
                if appearance_models_enabled
                else None
            ),
            color_input_size=int(os.environ.get("APPEARANCE_COLOR_INPUT_SIZE", "160")),
            color_score_threshold=float(os.environ.get("APPEARANCE_COLOR_SCORE_THRESHOLD", "0.75")),
        )
        self._appearance_pipeline = AppearancePipeline(
            self._appearance,
            Path(os.environ.get("APPEARANCE_CROP_DIR", "data/appearance_crops")),
            save_crops=self._env_bool("APPEARANCE_SAVE_CROPS", False),
        )
        self._appearance_db_path = Path(os.environ.get("APPEARANCES_DB", "/app/data/appearances.db"))
        self._appearance_conditions_mtime: Optional[float] = None
        self._appearance_conditions_checked_at = 0.0
        self._appearance_conditions_refresh_sec = float(
            os.environ.get("DS_APPEARANCE_CONDITION_REFRESH_SEC", "10.0")
        )
        self._appearance_capability_logged: set[str] = set()
        self._fall_shadow_review_log_path = Path(
            os.environ.get(
                "FALL_SHADOW_REVIEW_LOG_PATH",
                "/app/data/logs/fall_shadow_review.jsonl",
            )
        )
        self._fall_shadow_clip_dir = Path(
            os.environ.get("FALL_SHADOW_CLIP_DIR", "/app/data/fall_review_clips")
        )
        self._fall_shadow_save_clips = self._env_bool("FALL_SHADOW_SAVE_CLIPS", False)
        self._fall_shadow_near_miss_enabled = self._env_bool(
            "FALL_SHADOW_NEAR_MISS_LOG",
            False,
        )
        self._fall_shadow_near_miss_temporal_enabled = self._env_bool(
            "FALLDATA_AUX_TEMPORAL_NEAR_MISS_SHADOW_ENABLED",
            False,
        )
        self._fall_aux_near_miss_promote_enabled = self._env_bool(
            "FALLDATA_AUX_NEAR_MISS_PROMOTE_ENABLED",
            False,
        )
        self._fall_shadow_near_miss_cooldown_sec = float(
            os.environ.get("FALL_SHADOW_NEAR_MISS_COOLDOWN_SECONDS", "10.0")
        )
        self._fall_shadow_near_miss_last_at: Dict[Tuple[str, int], float] = {}
        self._falldata_aux = FallDataAuxVerifier()
        self._fall_aux_confirm_borderline = self._env_bool(
            "FALLDATA_AUX_CONFIRM_BORDERLINE",
            False,
        )
        raw_confirm_max_score = os.environ.get("FALLDATA_AUX_CONFIRM_MAX_FALL_SCORE", "").strip()
        self._fall_aux_confirm_max_fall_score = (
            float(raw_confirm_max_score) if raw_confirm_max_score else None
        )
        self._fall_aux_compare_veto_enabled = self._env_bool(
            "FALLDATA_AUX_COMPARE_VETO_ENABLED",
            False,
        )
        self._fall_aux_compare_veto_min_fall_score = float(
            os.environ.get("FALLDATA_AUX_COMPARE_VETO_MIN_FALL_SCORE", "0") or "0"
        )
        self._pphuman_label_map = self._load_pphuman_label_map(config.appearance.label_map_path)
        self._context_worker = DeepStreamContextWorker(
            queue=self._face_work_queue,
            feature_flags_for_camera=self._feature_flags_for_camera,
            remember_context_events=self._remember_context_events,
            collect_context_events=self._collect_context_events,
            run_face_recognition=self._run_face_recognition,
            log_appearance_capability_hints=self._log_appearance_capability_hints,
            refresh_appearance_conditions=self._refresh_appearance_conditions,
            appearance_pipeline=self._appearance_pipeline,
            enqueue_event=self._enqueue_event,
            record_stat=self._increment_stat,
            # 사용자 합의: 같은 인물의 얼굴·외형은 초당 2회, 신규 인물은 즉시 분석한다.
            min_interval_sec=float(os.environ.get("DS_CONTEXT_MIN_INTERVAL_SEC", "0.5")),
        )
        self.zone_manager: Optional[ZoneManager] = None
        if config.zone_detection:
            try:
                self.zone_manager = ZoneManager(config.zones_config)
            except Exception as exc:
                logger.warning("DeepStream ZoneManager 초기화 실패: %s", exc)

    def _init_pipeline_handles(self) -> None:
        """파이프라인/루프/스레드 핸들 멤버를 초기 상태로 만든다."""
        self._pipeline: Any = None
        self._main_loop: Any = None
        self._publish_thread: Optional[threading.Thread] = None
        self._main_loop_thread: Optional[threading.Thread] = None
        self._mqtt_publish: Optional[Callable[[str, dict], None]] = None

    def _init_event_publisher(self, config: AppConfig) -> None:
        """DeepStream 이벤트 전송용 MQTT 퍼블리셔를 초기화한다."""
        from .video_event_ingest import VideoEventIngest
        self._video_ingest = VideoEventIngest.from_env(backend="deepstream", topic_prefix=config.mqtt.topic_prefix)
        self.event_publisher = MqttEventPublisher(
            broker=config.mqtt.broker,
            port=config.mqtt.port,
            topic_prefix=config.mqtt.topic_prefix,
            client_id_prefix=f"{config.mqtt.client_id_prefix}-deepstream",
            qos=config.mqtt.qos,
            retain=config.mqtt.retain,
        )

    # ------------------------------------------------------------------
    # 외부 주입 메서드
    # ------------------------------------------------------------------

    def set_mqtt_publish_callback(
        self, callback: Callable[[str, dict], None]
    ) -> None:
        """MQTT 발행 콜백을 설정한다.

        Args:
            callback: fn(topic: str, payload: dict) 형태의 함수.
                      ActionBridge 또는 MqttPublisher 에서 wrap 하여 주입.
        """
        if os.environ.get("EDGE_RESULT_CONTEXT_DB"):
            raise ValueError("edge results cannot bypass the central ownership gate")
        self._mqtt_publish = callback
        logger.info("MQTT 발행 콜백 등록됨")

    # ------------------------------------------------------------------
    # 필수 인터페이스 구현
    # ------------------------------------------------------------------

    @property
    def cameras(self) -> Dict:
        """현재 등록된 카메라 설정 사본을 반환한다."""
        return dict(self._cameras)

    @staticmethod
    def _normalize_model_flags(flags: Dict[str, object]) -> Dict[str, bool]:
        """카메라 모델 플래그를 bool 기반 표준 형태로 정규화한다."""
        return normalize_model_flags(flags)

    @classmethod
    def _flags_to_detection_modes(cls, flags: Dict[str, object]) -> List[str]:
        """정규화 플래그를 카메라 detections 모드 목록으로 변환한다."""
        return flags_to_detection_modes(flags)

    def _parse_detections(
        self,
        detections: Optional[Union[List[str], Mapping[str, object]]],
    ) -> Dict[str, bool]:
        """입력 detections 값을 카메라별 기능 플래그로 해석한다."""
        if isinstance(detections, Mapping):
            return self._normalize_model_flags(dict(detections))

        if not detections:
            return {
                "use_helmet": getattr(self, "_helmet_enabled", True),
                "use_pose": True,
                "use_person": False,
                "use_face": getattr(self, "_face_enabled_default", False),
                "use_appearance": getattr(self, "_appearance_enabled_default", False),
            }

        modes = {str(item).lower() for item in detections}
        flags = {
            "use_helmet": "helmet" in modes,
            "use_pose": bool(modes & {"fall", "intrusion", "person", "pose"}),
            "use_person": "person_detector" in modes,
            "use_face": "face" in modes,
            "use_appearance": "appearance" in modes,
        }
        return self._normalize_model_flags(flags)

    def get_camera_model_settings(self, camera_id: str) -> Optional[Dict[str, bool]]:
        """카메라별 현재 모델 활성화 플래그를 반환한다."""
        flags = self._camera_ai_flags.get(camera_id)
        return dict(flags) if flags is not None else None

    def update_camera_model_settings(
        self,
        camera_id: str,
        model_settings: Dict,
        cameras_json_path: str = "cameras.json",
    ) -> Optional[Dict[str, bool]]:
        """카메라 모델 설정을 갱신하고 필요 시 파이프라인 재시작을 예약한다."""
        if camera_id not in self._cameras:
            return None

        normalized = self._normalize_model_flags(model_settings)
        self._camera_ai_flags[camera_id] = normalized
        self._cameras[camera_id]["detections"] = self._flags_to_detection_modes(normalized)

        if cameras_json_path:
            self._save_camera_model_settings(camera_id, normalized, cameras_json_path)

        logger.info("[%s] DeepStream 모델 설정 업데이트: %s", camera_id, normalized)

        if self.running:
            next_topology = self._inference_topology_signature()
            built = self._built_topology
            # 현재 파이프라인에 없는 요소가 새로 필요해진 경우에만 재시작.
            # 모델을 끌 때(요소가 이미 파이프라인에 있음)는 재시작하지 않고
            # _filter_detections_for_camera가 런타임에 즉시 필터링한다.
            needs_restart = any(
                need and not have
                for need, have in zip(next_topology, built)
            )
            if needs_restart:
                logger.info(
                    "[%s] 파이프라인 재시작 필요: 빌드 토폴로지=%s → 필요 토폴로지=%s",
                    camera_id, built, next_topology,
                )
                self._request_pipeline_restart("model_settings_changed")
            else:
                logger.info(
                    "[%s] 런타임 필터 적용 (파이프라인 재시작 없음): 토폴로지=%s",
                    camera_id, next_topology,
                )

        return dict(normalized)

    def _save_camera_model_settings(
        self,
        camera_id: str,
        model_settings: Dict[str, object],
        cameras_json_path: str,
    ) -> None:
        """카메라 모델 플래그를 cameras.json에 원자적으로 저장한다."""
        normalized = self._normalize_model_flags(model_settings)
        detections = self._flags_to_detection_modes(normalized)

        with self._cameras_json_lock:
            with open(cameras_json_path, "r", encoding="utf-8") as fp:
                cameras = json.load(fp)

            updated = False
            for camera in cameras:
                if camera.get("id") == camera_id:
                    camera["model_settings"] = normalized
                    camera["detections"] = detections
                    updated = True
                    break

            if not updated:
                raise KeyError(f"camera_id '{camera_id}' not found in cameras config")

            tmp_path = cameras_json_path + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as fp:
                json.dump(cameras, fp, ensure_ascii=False, indent=2)
            try:
                os.replace(tmp_path, cameras_json_path)
            except OSError as exc:
                if exc.errno != errno.EBUSY:
                    raise
                logger.warning(
                    "cameras.json 원자적 교체 실패(EBUSY) - bind mount 파일로 판단하여 직접 저장으로 재시도: %s",
                    cameras_json_path,
                )
                with open(cameras_json_path, "w", encoding="utf-8") as fp:
                    json.dump(cameras, fp, ensure_ascii=False, indent=2)
                    fp.write("\n")
                try:
                    os.unlink(tmp_path)
                except FileNotFoundError:
                    pass

    def _get_zones_lock(self) -> Any:
        """__new__ 기반 경량 테스트에서도 구역 갱신·검사 락을 지연 초기화한다."""
        lock = getattr(self, "_zones_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._zones_lock = lock
        return lock

    def apply_live_zones(
        self,
        camera_id: str,
        zones_data: Optional[List[Dict]],
    ) -> bool:
        """etcd/감독자에서 전달된 구역·인파 설정을 무중단으로 메모리 ZoneManager에 반영한다."""
        if camera_id not in getattr(self, "_cameras", {}):
            logger.warning("[%s] 미등록 카메라의 실시간 구역 반영 요청 무시", camera_id)
            return False
        from ..services.edge_ownership import scale_zones_for_frame

        frame_w, frame_h = ds_element_config.streammux_dimensions()
        scaled = scale_zones_for_frame(zones_data or [], frame_w, frame_h)
        with self._get_zones_lock():
            if self.zone_manager is None:
                try:
                    zones_cfg = getattr(getattr(self, "config", None), "zones_config", None)
                    self.zone_manager = ZoneManager(zones_cfg or "")
                    logger.info("[%s] DeepStream zone_manager 실시간 동기화 초기화", camera_id)
                except Exception as exc:
                    logger.warning("[%s] DeepStream zone_manager 초기화 실패: %s", camera_id, exc)
                    return False
            self.zone_manager.load_zones(camera_id, scaled)
            self._cameras[camera_id]["zones_data"] = scaled
        return True

    def update_zones(
        self,
        camera_id: str,
        zones_data: Optional[List[Dict]],
        cameras_json_path: str = "cameras.json",
    ) -> bool:
        """카메라 구역을 갱신하고 DeepStream 런타임에 즉시 반영한다."""
        if camera_id not in self._cameras:
            logger.warning("[%s] 등록되지 않은 카메라의 구역 업데이트 요청", camera_id)
            return False

        if self.zone_manager is None:
            try:
                self.zone_manager = ZoneManager(self.config.zones_config)
                logger.info("[%s] DeepStream zone_manager on-demand 초기화", camera_id)
            except Exception as exc:
                logger.warning("[%s] DeepStream zone_manager 초기화 실패: %s", camera_id, exc)
                return False

        try:
            normalized_zones = zones_data or []
            self.zone_manager.save_zones(camera_id, normalized_zones, cameras_json_path)
            self._cameras[camera_id]["zones_data"] = normalized_zones
            return True
        except Exception as exc:
            logger.error("[%s] DeepStream 구역 업데이트 실패: %s", camera_id, exc)
            return False

    def list_registered_faces(self) -> List[Dict[str, str]]:
        """등록된 얼굴 목록을 조회한다."""
        return self.face_recognizer.list_faces()

    def register_face(self, *args: Any, **kwargs: Any) -> Dict[str, str]:
        """얼굴을 등록한 뒤 갤러리를 즉시 다시 로드한다."""
        entry = self.face_recognizer.register_face(*args, **kwargs)
        self.reload_face_gallery()
        return entry

    def delete_face(self, face_id: str) -> bool:
        """지정 얼굴을 삭제하고 성공 시 갤러리를 다시 로드한다."""
        deleted = self.face_recognizer.delete_face(face_id)
        if deleted:
            self.reload_face_gallery()
        return deleted

    def reload_face_gallery(self) -> None:
        """얼굴 인식 갤러리 메모리를 강제로 새로고침한다."""
        try:
            self.face_recognizer.reload_gallery()
        except Exception as exc:
            logger.warning("DeepStream 얼굴 갤러리 리로드 실패: %s", exc)

    def add_camera(
        self,
        camera_id: str,
        source: Union[str, int],
        *,
        detections: Optional[Union[List[str], Mapping[str, object]]] = None,
        model_paths: Optional[Dict[str, str]] = None,
        zones_data: Optional[List[Dict]] = None,
    ) -> bool:
        """카메라 소스를 등록한다.

        구현 메모:
          - start() 전에 호출하면 nvstreammux 소스 패드에 정적으로 추가
          - start() 후에 호출하면 nvurisrcbin 을 동적으로 추가(STEP 1)
        """
        validate_managed_camera(camera_id)
        if camera_id in self._cameras:
            logger.warning("[%s] 이미 등록된 카메라입니다.", camera_id)
            return False

        self._cameras[camera_id] = {
            "source": source,
            "detections": detections or [],
            "model_paths": model_paths or {},
            "zones_data": zones_data or [],
            "src_element": None,   # Gst.Element — 동적 추가 시 저장
            "pad_id": None,        # nvstreammux 패드 번호
            "reconnect_attempts": 0,
        }
        self._camera_ai_flags[camera_id] = self._parse_detections(detections)
        logger.info("[%s] DeepStream 감지 항목: %s", camera_id, self._camera_ai_flags[camera_id])
        if zones_data:
            if self.zone_manager is None:
                try:
                    self.zone_manager = ZoneManager(self.config.zones_config)
                    logger.info("[%s] DeepStream zone_manager on-demand 초기화", camera_id)
                except Exception as exc:
                    logger.warning("[%s] DeepStream zone_manager 초기화 실패: %s", camera_id, exc)
            if self.zone_manager is not None:
                try:
                    self.zone_manager.load_zones(camera_id, zones_data)
                except Exception as exc:
                    logger.warning("[%s] DeepStream 구역 로딩 실패: %s", camera_id, exc)
        elif self.zone_manager is not None:
            try:
                self.zone_manager.load_zones(camera_id, None)
            except Exception as exc:
                logger.warning("[%s] DeepStream 구역 로딩 실패: %s", camera_id, exc)
        logger.info("[%s] 카메라 등록됨 (DeepStream): %s", camera_id, source)
        return True

    def remove_camera(self, camera_id: str) -> None:
        """카메라를 파이프라인에서 제거한다.

        구현 메모:
          - nvurisrcbin.set_state(NULL) → unrequest_pad → pipeline 에서 제거
        """
        self._cameras.pop(camera_id, None)
        self._camera_ai_flags.pop(camera_id, None)
        self._reset_camera_tracking_state(camera_id)
        logger.info("[%s] 카메라 제거됨 (DeepStream)", camera_id)

    def _reset_camera_tracking_state(self, camera_id: str) -> None:
        """입력 경계에서 해당 카메라의 인물·판정 상태만 비운다."""
        worker = getattr(self, "_context_worker", None)
        reset_context = worker.reset_camera(camera_id) if worker is not None else nullcontext()
        with reset_context:
            # 재연결 전의 계산을 새 프레임에 재사용하지 않는다. 다른 채널은 필요하면 다시 계산한다.
            with self._get_primary_detection_lock():
                self._primary_detection_cache.clear()
            with self._get_live_detections_lock():
                self._live_detections.pop(camera_id, None)
            self.track_manager.remove_camera(camera_id)
            self.violation_filter.purge(camera_id)
            self._debouncer.clear_camera(camera_id)
            self._synthetic_id_assigner.remove_camera(camera_id)
            fall_detector = getattr(self, "_fall_detector", None)
            if isinstance(fall_detector, FallDetector):
                fall_detector.clear_camera_history(camera_id)
            remove_camera_face_cache(self._face_identity_cache, camera_id)
            self._context_event_store.clear_camera(camera_id)
            preview_store = getattr(self, "_preview_store", None)
            if preview_store is not None:
                preview_store.clear_camera(camera_id)
            falldata_aux = getattr(self, "_falldata_aux", None)
            if falldata_aux is not None:
                falldata_aux.reset_pose_records(camera_id)

    def enqueue_camera_retry(
        self,
        camera_id: str,
        source: Union[str, int],
        delay_seconds: float = 30.0,
    ) -> None:
        """카메라 재연결을 지연 스레드로 예약한다.

        구현 메모:
          - GStreamar 버스 ERROR 메시지 → _on_bus_message() 에서 호출
          - threading.Timer(delay_seconds, add_camera, ...) 패턴 사용
        """
        logger.info(
            "[%s] %.0f초 후 재연결 예약 (DeepStream)", camera_id, delay_seconds
        )
        threading.Timer(
            delay_seconds, self._retry_camera, args=(camera_id, source)
        ).start()

    def _retry_camera(self, camera_id: str, source: Union[str, int]) -> None:
        """실제 재연결 실행 (Timer 콜백)."""
        if not self.running:
            return
        logger.info("[%s] 재연결 시도 중...", camera_id)
        self._source_backoff_until.pop(camera_id, None)
        self._source_last_error.pop(camera_id, None)
        if camera_id in self._cameras:
            self._cameras[camera_id]["source"] = source
        elif not self.add_camera(camera_id, source):
            return
        if not self._add_camera_to_pipeline(camera_id):
            self._pipeline_restart_pending = True
            self._restart_pipeline_async(f"camera_retry:{camera_id}:fallback_restart")

    def start(self) -> None:
        """파이프라인을 구성하고 공통 런타임과 낙상 보조 작업 스레드를 시작한다.

        시작 중 예외가 발생하면 stop()으로 정리한 뒤 예외를 다시 전달한다.
        """
        if getattr(self, "process_restart_reason", ""):
            raise RuntimeError("DeepStream process restart required after fatal inference error")
        # 비동기 소스 복구도 프로세스 종료 요청 이후에는 새 파이프라인을 열지 않는다.
        if getattr(self, "_shutdown_requested", False):
            return
        if self.running:
            return

        with self._get_primary_detection_lock():
            self._primary_detection_cache.clear()
        with self._get_live_detections_lock():
            self._live_detections.clear()
        self.running = True
        self.stop_event.clear()
        # 재시작 전 프레임을 새 파이프라인의 정상 처리 근거로 사용하지 않는다.
        self._last_frame_processed_at = None
        logger.info("DeepStreamProcessor.start() 호출됨")

        try:
            self._build_pipeline()
            if self._pipeline is None:
                raise RuntimeError("_build_pipeline() 이 pipeline을 설정하지 않았습니다.")

            (
                self._publish_thread,
                self._main_loop_thread,
                self._face_worker_thread,
            ) = start_pipeline_runtime(
                pipeline=self._pipeline,
                main_loop=self._main_loop,
                gst_module=Gst,
                publish_loop_target=self._publish_loop,
                face_worker_loop_target=self._face_worker_loop,
            )
            self._falldata_aux_thread = threading.Thread(
                target=self._falldata_aux_worker_loop,
                name="DeepStreamFallDataAuxWorker",
                # OpenCV 영상 쓰기 도중 인터프리터가 종료되면 native SIGABRT가 발생한다.
                # stop_event로 새 작업을 막고 진행 중인 작업의 정리를 기다린다.
                daemon=False,
            )
            self._falldata_aux_thread.start()
            logger.info("DeepStream 파이프라인 시작됨")

        except Exception as exc:
            if self.next_source_retry_delay() is not None and "지원 소스가 없습니다" in str(exc):
                logger.warning("DeepStream 파이프라인 대기: %s", exc)
            else:
                logger.exception("DeepStream 파이프라인 오류: %s", exc)
            self.stop()
            raise

    def stop(self) -> None:
        """DeepStream 파이프라인을 중지한다."""
        self.running = False
        self.stop_event.set()

        stop_pipeline_runtime(
            pipeline=self._pipeline,
            main_loop=self._main_loop,
            publish_thread=self._publish_thread,
            main_loop_thread=self._main_loop_thread,
            face_worker_thread=self._face_worker_thread,
            gst_module=Gst,
            join_timeout_sec=2.0,
        )
        if self._falldata_aux_thread and self._falldata_aux_thread.is_alive():
            # 2초 경과만으로 영상 쓰기/추론 스레드를 버리지 않는다.
            # 보조 추론의 기존 timeout은 유지하고 현재 작업이 끝난 뒤 자원을 회수한다.
            self._falldata_aux_thread.join()
        self._falldata_aux_thread = None
        falldata_aux = getattr(self, "_falldata_aux", None)
        if falldata_aux is not None:
            falldata_aux.close()
        self._pipeline = None
        with self._get_primary_detection_lock():
            self._primary_detection_cache.clear()
        with self._get_live_detections_lock():
            self._live_detections.clear()
        self.event_publisher.disconnect()
        logger.info("DeepStreamProcessor 중지됨")

    def get_stats(self) -> Dict:
        """처리 통계를 반환한다."""
        stats_fields = build_deepstream_stats_fields(
            cameras_count=len(self._cameras),
            frames_processed=self._frames_processed,
            frames_dropped=self._frames_dropped,
            events_detected=self._events_detected,
            events_sent=getattr(self, "_events_sent", 0),
            events_dropped=getattr(self, "_events_dropped", 0),
            events_filtered=self._events_filtered,
            events_failed=self._events_failed,
            output_mode=self._output_mode,
            preview_enabled=self._preview_enabled,
            preview_max_fps=getattr(self, "_preview_max_fps", 0.0),
            preview_ready=getattr(self, "_preview_store", None) is not None
            and self._preview_store.last_frame_at is not None,
        )
        stats_fields.update(self._yolo_postprocess_stats())
        # 벽시계 보정과 관계없이 마지막 후처리 프레임의 나이로 정지 상태를 판별한다.
        last_frame_at = getattr(self, "_last_frame_processed_at", None)
        stop_event = getattr(self, "stop_event", None)
        stats_fields["pipeline_running"] = bool(
            getattr(self, "running", False)
            and (stop_event is None or not stop_event.is_set())
        )
        stats_fields["last_frame_age_seconds"] = (
            max(0.0, time.monotonic() - last_frame_at) if last_frame_at is not None else None
        )
        primary_metrics = getattr(self, "_primary_frame_metrics", None)
        stats_fields["primary_camera_stats"] = (
            primary_metrics.snapshot() if primary_metrics is not None else {}
        )
        stats_fields["primary_metrics_errors"] = getattr(self, "_primary_metrics_errors", 0)
        model_metrics = getattr(self, "_model_inference_metrics", None)
        stats_fields["model_inference_stats"] = (
            model_metrics.snapshot() if model_metrics is not None else {}
        )
        stats_fields["model_metrics_errors"] = getattr(self, "_model_metrics_errors", 0)
        # I20: 카메라 단절/오류 → 전체 파이프라인 재시작 빈도·소요시간. per-camera 격리 여부와 무관하게
        # "전체가 몇 번, 얼마나 걸려 재시작됐는지"만 보여준다.
        for field_name in (
            "source_error_identified",
            "source_error_unidentified",
            "source_eos_identified",
            "source_eos_unidentified",
            "source_unidentified_stop",
            "source_stream_reset_events",
            "source_stream_reset_unidentified",
            "preview_identity_rejected",
            "preview_frames_stored",
            "context_identity_rejected",
            "context_match_expired",
            "context_match_evicted",
            "context_match_missed",
            # 기존 누락 총계를 유지하면서 CPU 도착 시점에 확인된 사유를 함께 노출한다.
            "context_match_missed_no_target",
            "context_match_missed_expired",
            "context_match_missed_evicted",
            "context_match_missed_unknown",
            "context_frames_matched",
            "context_queue_dropped",
            "context_frames_sampled",
            "context_people_sampled",
            "context_people_busy",
            "context_tasks_completed",
            "context_tasks_failed",
            "pipeline_restart_requested",
            "pipeline_restart_rejected",
            "pipeline_restart_executed",
            "pipeline_restart_failed",
            "pipeline_restart_seconds",
        ):
            stats_fields[field_name] = getattr(self, f"_{field_name}", 0)
        falldata_aux = getattr(self, "_falldata_aux", None)
        stats_fields["falldata_inline_stats"] = (
            falldata_aux.inline_metrics_snapshot() if falldata_aux is not None else {}
        )
        stats_fields["falldata_temporal_stats"] = (
            falldata_aux.temporal_metrics_snapshot() if falldata_aux is not None else {}
        )
        appearance = getattr(self, "_appearance", None)
        stats_fields["appearance_backend_stats"] = (
            appearance.backend_metrics_snapshot() if appearance is not None else {}
        )
        stats_fields["crop_pose_results"] = int(
            getattr(self, "_crop_pose_results", 0)
        )
        for field_name in (
            "primary_probe_frames",
            "primary_tensor_meta_count",
            "primary_person_rois",
            "crop_pose_person_objects",
            "crop_pose_tensor_meta_count",
        ):
            stats_fields[field_name] = int(getattr(self, f"_{field_name}", 0))
        return self._build_stats_payload(
            backend="deepstream",
            **stats_fields,
        )

    def get_camera_status(self) -> Dict[str, dict]:
        """카메라별 상태를 반환한다."""
        return build_camera_status_map(
            cameras=self._cameras,
            running=self.running,
            source_backoff_until=self._source_backoff_until,
            source_last_error=self._source_last_error,
            preview_last_frame_at=self._preview_store.last_frame_at,
            now_monotonic=time.monotonic(),
            build_status_entry=self._build_camera_status_entry,
        )

    def get_camera_frame(
        self,
        camera_id: str,
        *,
        annotated: bool = False,
        copy_frame: bool = True,
    ) -> Optional[Any]:
        """DeepStream OSD 이후 최신 preview 프레임을 반환한다.

        ``annotated``는 인터페이스 호환용 인자다. DeepStream preview branch가
        이미 nvdsosd 이후 프레임을 가져오므로 bbox/label이 포함된 상태다.
        내부 후처리는 ``copy_frame=False``로 같은 프레임을 읽어 전체 복사를 줄인다.
        """
        return self._preview_store.get_frame(
            camera_id,
            copy_frame=copy_frame,
        )

    def get_camera_preview(self, camera_id: str):
        """현재 파이프라인 세대의 영상/식별 정보 쌍만 제공한다."""
        packet = self._preview_store.get_frame_with_info(camera_id)
        if packet is None or not self._context_worker.is_current_frame(camera_id, packet[1]):
            return None
        return packet

    def _frame_capture_enabled(self) -> bool:
        """공개 preview 또는 CPU 후처리가 프레임을 요구하면 appsink를 유지한다."""
        if self._preview_enabled or self._face_enabled_default or self._appearance_enabled_default:
            return True
        return any(
            flags.get("use_face") or flags.get("use_appearance")
            for flags in self._camera_ai_flags.values()
        )

    def get_detection_snapshot(self) -> Dict[str, dict]:
        """카메라별 최신 탐지 스냅샷을 반환한다."""
        return self._snapshot_store.snapshot()

    # ------------------------------------------------------------------
    # 내부 파이프라인 구현 메서드 (스켈레톤)
    # ------------------------------------------------------------------

    def _make_element(self, factory: str, name: str) -> Any:
        """GStreamer 엘리먼트를 생성하고 실패 시 예외를 발생시킨다."""
        copy_hw = ""
        if factory == "nvvideoconvert":
            # Jetson surface-array의 CUDA 복사 오류 우회: 2=VIC. 빈 값은 SDK 기본값을 유지한다.
            copy_hw = os.environ.get("DS_NVVIDEOCONVERT_COPY_HW", "").strip()
            if copy_hw not in ("", "1", "2"):
                raise ValueError(
                    "DS_NVVIDEOCONVERT_COPY_HW must be empty, 1 (GPU), or 2 (VIC)"
                )
        element = Gst.ElementFactory.make(factory, name)
        if element is None:
            raise RuntimeError(f"GStreamer element 생성 실패: {factory} ({name})")
        if copy_hw:
            # 명시한 우회 설정을 지원하지 않으면 조용히 기본 복사 경로로 되돌리지 않는다.
            element.set_property("copy-hw", int(copy_hw))
            logger.info("%s surface copy-hw=%s", name, copy_hw)
        return element

    def _normalize_uri(self, source: Union[str, int]) -> str:
        """카메라 source 값을 DeepStream에서 사용할 URI 형태로 정규화한다."""
        if isinstance(source, int):
            raise ValueError("DeepStream nvurisrcbin은 현재 RTSP/HTTP/file URI만 지원합니다.")

        value = str(source)
        if "://" in value:
            return value

        path = Path(value).expanduser().resolve()
        return path.as_uri()

    def _on_source_pad_added(self, src: Any, pad: Any, sinkpad: Any) -> None:
        """동적 소스 패드를 streammux sink pad에 안전하게 링크한다."""
        if sinkpad.is_linked():
            return
        ret = pad.link(sinkpad)
        if ret != Gst.PadLinkReturn.OK:
            logger.error("DeepStream source pad link 실패: %s -> %s", src.get_name(), ret)

    def next_source_retry_delay(self) -> Optional[float]:
        """소스 backoff 종료까지 남은 최소 대기 시간을 반환한다."""
        return compute_next_source_retry_delay(
            self._source_backoff_until,
            now=time.monotonic(),
        )

    def _build_source_entries(self) -> List[Tuple[int, str, Dict, str]]:
        return build_source_entries(
            cameras=self._cameras,
            source_backoff_until=self._source_backoff_until,
            now=time.monotonic(),
            normalize_uri=self._normalize_uri,
        )

    def _mark_source_failed(self, camera_id: str, reason: str) -> None:
        mark_source_failed(
            cameras=self._cameras,
            source_backoff_until=self._source_backoff_until,
            source_last_error=self._source_last_error,
            source_failure_backoff_sec=self._source_failure_backoff_sec,
            camera_id=camera_id,
            reason=reason,
            now=time.monotonic(),
        )

    def _camera_id_from_message(self, message: Any, debug: object) -> Optional[str]:
        return camera_id_from_message(cameras=self._cameras, message=message, debug=debug)

    def _attach_camera_source_to_pipeline(
        self,
        camera_id: str,
        *,
        pad_id: Optional[int] = None,
        pipeline: Optional[Any] = None,
        streammux: Optional[Any] = None,
        detach_existing: bool = False,
    ) -> bool:
        pipeline = pipeline or self._pipeline
        streammux = streammux or (pipeline.get_by_name("streammux") if pipeline else None)
        if pipeline is None or streammux is None or camera_id not in self._cameras:
            return False
        attached = attach_camera_source_to_pipeline(
            camera_id=camera_id,
            info=self._cameras[camera_id],
            pad_to_camera=self._pad_to_camera,
            gst_module=Gst,
            pipeline=pipeline,
            streammux=streammux,
            pad_id=pad_id,
            make_element=self._make_element,
            normalize_uri=self._normalize_uri,
            on_source_pad_added=self._on_source_pad_added,
            next_pad_id=lambda: max(self._pad_to_camera.keys(), default=-1) + 1,
            detach_existing=detach_existing,
        )
        if attached and self._preview_camera_id is None:
            self._preview_camera_id = camera_id
        return attached

    def _add_camera_to_pipeline(self, camera_id: str) -> bool:
        if not self.running or self._pipeline is None or camera_id not in self._cameras:
            return False
        info = self._cameras[camera_id]
        existing_source = info.get("src_element") is not None
        built_source_count = getattr(
            self, "_built_source_count", len(getattr(self, "_pad_to_camera", {}))
        )
        if not existing_source and len(self._cameras) > built_source_count:
            return False
        return self._attach_camera_source_to_pipeline(
            camera_id,
            detach_existing=existing_source,
        )

    def _load_pphuman_label_map(self, label_map_path: Optional[str]) -> Dict[str, object]:
        """PP-Human 속성 디코딩용 라벨 맵을 로드한다."""
        return load_pphuman_label_map(label_map_path)

    def _put_event_dict(self, event_data: Dict[str, Any], camera_name: str) -> bool:
        return ds_enqueue_queue_item(
            event_queue=self.event_queue,
            queue_item=event_data,
            camera_name=camera_name,
            increment_stat=self._increment_stat,
            video_ingest=getattr(self, "_video_ingest", None),
        )

    def _resolve_pphuman_sgie_backend_name(self) -> str:
        return resolve_pphuman_sgie_backend_name(
            pphuman_infer_config=self._resolve_pphuman_infer_config(),
            pphuman_label_map=self._pphuman_label_map,
        )

    @staticmethod
    def _resolve_pphuman_infer_config() -> Path:
        return Path(
            os.environ.get("DS_PPHUMAN_INFER_CONFIG", str(_PPHUMAN_INFER_CONFIG))
        )

    def _fall_shadow_recorder(self) -> FallShadowReviewRecorder:
        config = FallShadowReviewConfig(
            review_log_path=Path(getattr(self, "_fall_shadow_review_log_path", "/app/data/logs/fall_shadow_review.jsonl")),
            clip_dir=Path(getattr(self, "_fall_shadow_clip_dir", "/app/data/fall_review_clips")),
            save_clips=bool(getattr(self, "_fall_shadow_save_clips", False)),
            near_miss_enabled=bool(getattr(self, "_fall_shadow_near_miss_enabled", False)),
            near_miss_cooldown_sec=float(getattr(self, "_fall_shadow_near_miss_cooldown_sec", 10.0)),
        )
        near_miss_last_at = getattr(self, "_fall_shadow_near_miss_last_at", None)
        if near_miss_last_at is None:
            near_miss_last_at = {}
            self._fall_shadow_near_miss_last_at = near_miss_last_at
        recorder = getattr(self, "_fall_shadow", None)
        if recorder is None:
            recorder = FallShadowReviewRecorder(
                config,
                falldata_aux=getattr(self, "_falldata_aux", None),
                near_miss_last_at=near_miss_last_at,
            )
            self._fall_shadow = recorder
        else:
            recorder.config = config
            recorder.falldata_aux = getattr(self, "_falldata_aux", None)
            recorder.near_miss_last_at = near_miss_last_at
        return recorder

    def _submit_falldata_aux_work(
        self, camera_name: str, filtered_events: List[DetectionEvent]
    ) -> Optional[DetectionEvent]:
        return self._fall_shadow_recorder().submit_aux_work(
            self._falldata_aux_queue, camera_name, filtered_events
        )

    def _write_fall_near_miss_review_records(
        self, camera_name: str, filtered_events: List[DetectionEvent]
    ) -> None:
        recorder = self._fall_shadow_recorder()
        if getattr(self, "_fall_shadow_near_miss_temporal_enabled", False):
            submitted_event = recorder.submit_near_miss_aux_work(
                self._falldata_aux_queue,
                camera_name,
                filtered_events,
                now_monotonic=time.monotonic(),
            )
            if submitted_event is not None:
                near_miss = (submitted_event.metadata or {}).get("fall_near_miss") or {}
                logger.info(
                    "[%s] near-miss temporal shadow submitted: type=%s frame=%s",
                    camera_name,
                    near_miss.get("type"),
                    (submitted_event.metadata or {}).get("frame_num"),
                )
        recorder.write_near_miss_records(
            camera_name, filtered_events, now_monotonic=time.monotonic()
        )

    def _write_fall_shadow_review_record(
        self,
        camera_name: str,
        event_payload: Dict[str, Any],
        result: Dict[str, Any],
        *,
        near_miss: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        return self._fall_shadow_recorder().write_record(
            camera_name, event_payload, result, near_miss=near_miss
        )

    def _write_fall_event_review_record(
        self, camera_name: str, event: DetectionEvent
    ) -> None:
        if event.event_type != EventType.FALL_DETECTED:
            return
        try:
            self._write_fall_shadow_review_record(
                camera_name,
                event.to_dict(),
                {
                    "status": "not_run",
                    "reason": "deepstream_event_only",
                    "confirmed": None,
                },
            )
        except Exception as exc:
            logger.warning("[%s] fall event review 기록 실패: %s", camera_name, exc)

    def _should_confirm_fall_with_aux_before_publish(self, event: DetectionEvent) -> bool:
        falldata_aux = getattr(self, "_falldata_aux", None)
        aux_mode = getattr(getattr(falldata_aux, "config", None), "mode", "confirm")
        if not isinstance(aux_mode, str):
            aux_mode = "confirm"
        return should_confirm_fall_with_aux(
            event,
            confirm_borderline=getattr(self, "_fall_aux_confirm_borderline", False),
            aux_enabled=(
                falldata_aux is not None
                and falldata_aux.enabled
                and aux_mode.strip().lower() == "confirm"
            ),
            max_fall_score=getattr(self, "_fall_aux_confirm_max_fall_score", None),
            detector_score_threshold=float(self._fall_detector.score_threshold),
        )

    def _enqueue_aux_confirmed_fall_event(
        self, camera_name: str, event_payload: Dict[str, Any], result: Dict[str, Any]
    ) -> bool:
        metadata = dict(event_payload.get("metadata") or {})
        if metadata.get("falldata_aux_shadow_window"):
            return False
        if result.get("runtime") == "deepstream_pose_inline":
            scope = result.get("pose_scope")
            falldata_aux = getattr(self, "_falldata_aux", None)
            if (
                not isinstance(scope, dict)
                or scope.get("camera_id") != camera_name
                or falldata_aux is None
                or not falldata_aux.is_pose_scope_current(scope)
            ):
                return False
        if not aux_result_confirms_fall(
            event_payload,
            result,
            compare_veto_enabled=getattr(self, "_fall_aux_compare_veto_enabled", False),
            compare_veto_min_fall_score=float(
                getattr(self, "_fall_aux_compare_veto_min_fall_score", 0.0)
            ),
        ):
            return False
        metadata.pop("falldata_aux_publish_pending", None)
        metadata["falldata_aux"] = result
        metadata["falldata_aux_confirmed"] = True
        queue_item = dict(event_payload)
        queue_item["metadata"] = metadata
        return self._put_event_dict(queue_item, camera_name)

    def _configure_streammux(self, streammux: Any, n_cams: int) -> None:
        """카메라 수에 맞춰 nvstreammux 속성을 설정한다."""
        ds_element_config.configure_streammux(streammux, n_cams)

    def _configure_infer_elements(
        self,
        nvinfer: Optional[Any],
        helmet_infer: Optional[Any],
        pphuman_infer: Optional[Any],
        n_cams: int,
        pose_infer: Optional[Any] = None,
    ) -> None:
        """Primary/Helmet/PP-Human 추론 엘리먼트 속성을 일괄 설정한다."""
        ds_element_config.configure_infer_elements(
            nvinfer=nvinfer,
            helmet_infer=helmet_infer,
            pphuman_infer=pphuman_infer,
            n_cams=n_cams,
            infer_config=_PERSON_INFER_CONFIG if self._crop_pose_enabled else _INFER_CONFIG,
            helmet_infer_config=(
                _HELMET_SGIE_INFER_CONFIG if self._crop_pose_enabled else _HELMET_INFER_CONFIG
            ),
            pphuman_infer_config=(
                _PPHUMAN_SGIE_INFER_CONFIG
                if self._crop_pose_enabled
                else self._resolve_pphuman_infer_config()
            ),
            env_int=self._env_int,
            set_property_optional=self._set_optional_property,
            pose_infer=pose_infer,
            pose_infer_config=_POSE_SGIE_INFER_CONFIG if self._crop_pose_enabled else None,
            primary_interval_env_name=(
                "DS_CROP_PERSON_INTERVAL"
                if self._crop_pose_enabled
                else "DS_PRIMARY_INTERVAL"
            ),
        )
        # 공통 설정의 상대 경로 대신 이 인스턴스의 명시 엔진을 로드한다. 다른 채널의 파일은 쓰지 않는다.
        for element, role in (
            (nvinfer, "person_model" if self._crop_pose_enabled else "pose_model"),
            (pose_infer, "pose_model"),
            (helmet_infer, "helmet_model"),
        ):
            if element is not None:
                model_path = self.config.models.explicit_engine_path(role)
                if model_path is not None:
                    element.set_property("model-engine-file", str(model_path))

    def _configure_tracker(self, tracker: Any) -> None:
        """nvtracker 라이브러리/설정 경로 및 공통 옵션을 적용한다."""
        ds_element_config.configure_tracker(
            tracker=tracker,
            tracker_lib=_TRACKER_LIB,
            tracker_config=_TRACKER_CONFIG,
        )

    @staticmethod
    def _configure_output_queue(output_queue: Any) -> None:
        """출력 큐의 누수/버퍼 정책을 설정해 지연을 제어한다."""
        ds_element_config.configure_output_queue(output_queue)

    @staticmethod
    def _link_or_raise(first: Any, second: Any, message: Optional[str] = None) -> None:
        """두 엘리먼트를 링크하고 실패 시 예외로 중단한다."""
        ds_element_config.link_or_raise(first, second, message)

    def _link_preview_branch(
        self,
        *,
        osd: Any,
        tee: Any,
        output_queue: Any,
        preview_elements: List[Any],
    ) -> Any:
        """OSD 이후 tee에서 preview 브랜치를 연결한다."""
        return ds_element_config.link_preview_branch(
            osd=osd,
            tee=tee,
            output_queue=output_queue,
            preview_elements=preview_elements,
            link=self._link_or_raise,
        )

    def _event_type_for_label(self, label: str) -> EventType:
        """라벨 문자열을 내부 EventType으로 변환한다."""
        return event_type_for_label(label)

    @staticmethod
    def _env_bool(name: str, default: bool = False) -> bool:
        """환경변수를 bool로 파싱한다."""
        return ds_env.env_bool(name, default)

    @staticmethod
    def _env_int(name: str, default: int = 0) -> int:
        """환경변수를 int로 파싱한다."""
        return ds_env.env_int(name, default)

    @staticmethod
    def _set_optional_property(element: Any, name: str, value: Any) -> None:
        """지원되는 경우에만 GStreamer 속성을 설정한다."""
        ds_element_config.set_optional_property(element, name, value)

    @staticmethod
    def _read_preview_max_fps() -> float:
        """DeepStream preview 샘플링 FPS를 읽는다.

        별도 값이 없으면 MJPEG 스트림 FPS와 맞춰 브라우저 화면이 불필요하게
        낮은 FPS로 제한되지 않도록 한다.
        """
        return ds_env.read_preview_max_fps()

    @staticmethod
    def _parse_class_ids(name: str, default: Optional[set[int]] = None) -> set[int]:
        """클래스 ID 환경변수를 정수 집합으로 파싱한다."""
        return ds_env.parse_class_ids(name, default)

    def _load_yolo_labels(
        self,
        labels_file: Path,
        env_name: str,
        fallback: Optional[List[str]] = None,
    ) -> List[str]:
        """라벨 파일/환경변수/기본값 순으로 YOLO 라벨 목록을 구성한다."""
        return load_yolo_labels(labels_file, env_name, fallback)

    def _decode_pphuman_for_obj(self, obj_meta: Any) -> Dict[str, Any]:
        """obj_meta에서 PP-Human 26-score를 읽어 appearance 속성 dict로 반환한다."""
        scores = tensor_read_pphuman_obj_scores(
            obj_meta,
            pyds_module=pyds,
            pphuman_gie_id=self._pphuman_gie_id,
            default_gie_id=self._pose_gie_id,
        )
        if not scores:
            return {}
        try:
            return decode_pphuman_scores(scores, self._pphuman_label_map)
        except Exception as exc:
            logger.debug("PP-Human SGIE score 디코딩 실패: %s", exc)
            return {}

    def _map_yolo_box_to_frame(
        self, box: Any, frame_width: int, frame_height: int
    ) -> Tuple[int, int, int, int]:
        """모델 입력 좌표계 bbox를 원본 프레임 좌표계로 변환한다."""
        return map_yolo_box_to_frame(
            box,
            frame_width,
            frame_height,
            input_size=float(os.environ.get("DS_YOLO_INPUT_SIZE", "640")),
        )

    def _is_fall_pose(
        self,
        keypoints: List[List[float]],
        width: int,
        height: int,
        bbox_y: int = 0,
    ) -> Dict[str, Any]:
        """키포인트와 bbox 크기를 이용해 낙상 자세 여부를 판정한다."""
        import numpy as np

        if not keypoints:
            return {"is_fall": False, "score": 0.0, "reasons": ["missing_keypoints"]}
        try:
            kpts = np.asarray(keypoints, dtype=np.float32)
            score = self._fall_detector._score_fall(
                kpts, width, height, bbox_y=bbox_y
            )
            is_fall = score.score >= self._fall_detector.score_threshold
            near_miss = None
            folded_score = self._fall_detector.folded_floor_pose_score(kpts, height)
            if not is_fall:
                if folded_score is not None:
                    near_miss = {
                        "type": "folded_floor_pose",
                        "score": score.score,
                        "reasons": [f"folded_floor_pose:{folded_score:.2f}"],
                    }
                elif score.score > 0.0:
                    near_miss = {
                        "type": "low_score_pose",
                        "score": score.score,
                        "reasons": list(score.reasons),
                    }
            return {
                "is_fall": is_fall,
                "score": score.score,
                "reasons": list(score.reasons),
                "near_miss": near_miss,
            }
        except Exception as exc:
            logger.debug("DeepStream pose 낙상 판단 실패: %s", exc)
            return {"is_fall": False, "score": 0.0, "reasons": ["error"]}

    def _is_valid_person_pose(
        self, keypoints: List[List[float]]
    ) -> bool:
        """키포인트가 유효한 사람 자세인지 검증한다."""
        import numpy as np

        if not keypoints:
            return True
        try:
            return self._fall_detector._check_person(
                np.asarray(keypoints, dtype=np.float32),
                enforce_vertical_order=False,
            )
        except Exception as exc:
            logger.debug("DeepStream pose 사람 검증 실패: %s", exc)
            return True

    def _nms(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """탐지 결과에 Non-Maximum Suppression을 적용한다."""
        return nms_detections(
            detections,
            iou_threshold=self._yolo_iou_threshold,
            max_detections=self._yolo_max_detections,
        )

    @staticmethod
    def _event_iou(first: DetectionEvent, second: DetectionEvent) -> float:
        """두 이벤트 bbox의 IoU를 계산한다."""
        return event_iou(first, second)

    def _assign_synthetic_object_ids(
        self, camera_name: str, events: List[DetectionEvent]
    ) -> List[DetectionEvent]:
        """Raw tensor 결과에 기존 후처리용 stable object_id를 붙인다."""
        return self._synthetic_id_assigner.assign(camera_name, events)

    def _enqueue_queue_item(self, queue_item: Any, camera_name: str) -> bool:
        return ds_enqueue_queue_item(
            event_queue=self.event_queue,
            queue_item=queue_item,
            camera_name=camera_name,
            increment_stat=self._increment_stat,
            video_ingest=getattr(self, "_video_ingest", None),
        )

    def _enqueue_zone_events(
        self, camera_name: str, zone_events: List[ZoneEvent]
    ) -> None:
        ds_enqueue_zone_events(
            camera_name=camera_name,
            zone_events=zone_events,
            enqueue_event_dict=self._enqueue_queue_item,
        )

    def _refresh_appearance_conditions(self) -> None:
        (
            self._appearance_conditions_checked_at,
            self._appearance_conditions_mtime,
        ) = event_context_refresh_appearance_conditions(
            appearance_enabled_default=self._appearance_enabled_default,
            camera_ai_flags=self._camera_ai_flags,
            appearance=self._appearance,
            appearance_db_path=self._appearance_db_path,
            current_mtime=self._appearance_conditions_mtime,
            checked_at=self._appearance_conditions_checked_at,
            refresh_sec=self._appearance_conditions_refresh_sec,
            now_monotonic=time.monotonic(),
        )

    def _feature_flags_for_camera(self, camera_name: str) -> Dict[str, bool]:
        return feature_flags_for_camera(
            camera_ai_flags=getattr(self, "_camera_ai_flags", {}),
            camera_name=camera_name,
            helmet_enabled=getattr(self, "_helmet_enabled", True),
            face_enabled_default=getattr(self, "_face_enabled_default", False),
            appearance_enabled_default=getattr(self, "_appearance_enabled_default", False),
        )

    def _any_camera_flag(self, *flag_names: str) -> bool:
        return any_camera_flag(self._camera_ai_flags, *flag_names)

    def _inference_topology_signature(self) -> Tuple[bool, bool, bool]:
        return inference_topology_signature(
            camera_ai_flags=self._camera_ai_flags,
            helmet_enabled=self._helmet_enabled,
            pphuman_sgie_enabled=self._pphuman_sgie_enabled,
            helmet_config_exists=_HELMET_INFER_CONFIG.exists(),
            pphuman_config_exists=self._resolve_pphuman_infer_config().exists(),
        )

    def _set_pipeline_restart_pending(self, pending: bool) -> None:
        self._pipeline_restart_pending = pending

    def _set_last_pipeline_restart_at(self, timestamp: float) -> None:
        self._last_pipeline_restart_at = timestamp

    def _request_pipeline_restart(self, reason: str) -> bool:
        """중복/폭주를 막으면서 DeepStream 파이프라인 재시작을 예약한다."""
        self._increment_stat("pipeline_restart_requested")
        now = time.monotonic()
        with self._restart_request_lock:
            if not mark_restart_pending_if_allowed(
                running=self.running,
                restart_pending=self._pipeline_restart_pending,
                now=now,
                last_restart_at=self._last_pipeline_restart_at,
                min_interval_sec=self._pipeline_restart_min_interval_sec,
                reason=reason,
                set_pending_cb=self._set_pipeline_restart_pending,
            ):
                self._increment_stat("pipeline_restart_rejected")
                return False

        self._restart_pipeline_async(reason)
        return True

    def _restart_pipeline_async(self, reason: str) -> None:
        """재시작 작업 스레드를 시작한다.

        원칙적으로 _request_pipeline_restart()를 통해서만 호출되어야 한다.
        향후 직접 호출이 추가되더라도 게이트를 우회하지 않도록 보호한다.
        """
        with self._restart_request_lock:
            pending = self._pipeline_restart_pending

        start_pipeline_restart_thread(
            pending=pending,
            reason=reason,
            request_pipeline_restart_cb=self._request_pipeline_restart,
            restart_pipeline_cb=self._restart_pipeline,
        )

    def _restart_pipeline(self, reason: str) -> None:
        with self._pipeline_restart_lock:
            started = time.monotonic()
            succeeded = False
            try:
                succeeded = execute_pipeline_restart(
                    reason=reason,
                    stop_cb=self.stop,
                    start_cb=self.start,
                    monotonic_now=time.monotonic,
                    set_last_restart_at_cb=self._set_last_pipeline_restart_at,
                )
            finally:
                elapsed = max(0.0, time.monotonic() - started)
                self._pipeline_restart_seconds = (
                    float(getattr(self, "_pipeline_restart_seconds", 0.0)) + elapsed
                )
                # stop/start 성공만 집계한다. 실제 영상 수신 재개는 별도 검증한다.
                self._increment_stat(
                    "pipeline_restart_executed"
                    if succeeded and self.running
                    else "pipeline_restart_failed"
                )
                with self._restart_request_lock:
                    self._set_pipeline_restart_pending(False)

    def _log_appearance_capability_hints(
        self,
        camera_name: str,
        flags: Dict[str, bool],
    ) -> None:
        """카메라별 외형 분석 활성 상태와 제약 정보를 로그로 남긴다."""
        event_context_log_appearance_capability_hints(
            logged_cameras=self._appearance_capability_logged,
            camera_name=camera_name,
            flags=flags,
            backend_name=self._appearance.backend_name,
            pphuman_sgie_enabled=self._pphuman_sgie_enabled,
            pphuman_config_exists=self._resolve_pphuman_infer_config().exists(),
            yolo_labels=self._yolo_labels,
            bag_classes=set(BAG_CLASSES),
            face_recognizer_enabled=bool(self.face_recognizer.enabled),
            helmet_enabled=self._helmet_enabled,
        )

    def _remember_context_events(self, camera_name: str, events: List[DetectionEvent]) -> None:
        """카메라별 최근 이벤트를 컨텍스트 저장소에 기록한다."""
        self._context_event_store.remember(camera_name, events)

    def _collect_context_events(
        self,
        camera_name: str,
        current_events: List[DetectionEvent],
    ) -> List[DetectionEvent]:
        """현재 이벤트에 병합할 과거 컨텍스트 이벤트를 수집한다."""
        return self._context_event_store.collect(camera_name, current_events)

    def _run_face_recognition(
        self,
        frame: Any,
        person_events: List[DetectionEvent],
        camera_name: str,
        *,
        commit_guard=None,
    ) -> List[DetectionEvent]:
        """프레임 내 사람 이벤트에 얼굴 인식 결과를 결합한다."""
        return run_deepstream_face_recognition(
            frame=frame,
            person_events=person_events,
            camera_name=camera_name,
            recognizer=self.face_recognizer,
            cache=self._face_identity_cache,
            timestamp_factory=time.time,
            snapshot_saver=self._save_recognized_face_snapshot,
            commit_guard=commit_guard,
        )

    def _save_recognized_face_snapshot(
        self,
        frame: Any,
        camera_name: str,
        face_name: str,
        face_bbox: Dict[str, int],
        confidence: float,
        now: float,
    ) -> Optional[str]:
        """등록 얼굴 인식 시 현재 프레임을 증거용 스냅샷으로 저장한다."""
        try:
            path = save_recognized_face_snapshot(
                frame=frame,
                camera_name=camera_name,
                face_name=face_name,
                face_bbox=face_bbox,
                confidence=confidence,
                now=now,
                enabled=self._face_snapshot_enabled,
                snapshot_dir=self._face_snapshot_dir,
                cooldown_sec=self._face_snapshot_cooldown_sec,
                last_saved_at=self._last_face_snapshot_at,
            )
            if path:
                logger.info("[%s] 등록 얼굴 스냅샷 저장: %s", camera_name, path)
            return path
        except Exception as exc:
            logger.debug("[%s] 등록 얼굴 스냅샷 저장 실패: %s", camera_name, exc)
            return None

    def _apply_existing_event_pipeline(
        self, camera_name: str, events: List[DetectionEvent], *, skip_zones: bool = False
    ) -> List[DetectionEvent]:
        """기존 트래킹/필터/구역/얼굴 후처리 파이프라인을 적용한다."""
        return ds_apply_existing_event_pipeline(
            camera_name=camera_name,
            events=events,
            assign_synthetic_object_ids=self._assign_synthetic_object_ids,
            track_manager=self.track_manager,
            violation_filter=self.violation_filter,
            submit_face_work=self._submit_face_work,
            zone_manager=self.zone_manager,
            enqueue_zone_events_cb=self._enqueue_zone_events,
            enqueue_event=self._enqueue_event_or_defer_fall_aux,
            add_filtered_event_count=lambda delta: self._increment_stat(
                "events_filtered", delta
            ),
            observe_prepared_events=self._observe_prepared_pose_events,
            skip_zones=skip_zones,
        )

    def _evaluate_frame_zones(
        self,
        camera_name: str,
        events: List[DetectionEvent],
        *,
        infer_done: bool = True,
    ) -> Dict[str, int]:
        """프레임당 정확히 1회만 ZoneManager를 호출해 pose+helmet 이중 호출로 인한 상태 리셋을 막는다."""
        if not infer_done and not events:
            with self._get_zones_lock():
                zm = getattr(self, "zone_manager", None)
                return dict(zm.get_crowd_counts(camera_name)) if zm is not None else {}
        zone_events: List[ZoneEvent] = []
        counts: Dict[str, int] = {}
        with self._get_zones_lock():
            zm = getattr(self, "zone_manager", None)
            if zm is not None:
                try:
                    zone_events = zm.check_zones(camera_name, events)
                    counts = dict(zm.get_crowd_counts(camera_name))
                except Exception as exc:
                    logger.warning("[%s] DeepStream 프레임 구역 감지 오류: %s", camera_name, exc)
        if zone_events:
            self._enqueue_zone_events(camera_name, zone_events)
        return counts

    def _observe_prepared_pose_events(
        self, camera_name: str, events: List[DetectionEvent]
    ) -> None:
        # 실제 관측의 시간·ID가 확정된 뒤 자세 변화를 보완하고 기존 지속2초 경로를 탄다.
        fall_detector = getattr(self, "_fall_detector", None)
        if isinstance(fall_detector, FallDetector):
            existing_falls = {
                (event.x, event.y, event.width, event.height)
                for event in events if event.event_type == EventType.FALL_DETECTED
            }
            for event in tuple(events):
                if event.event_type != EventType.PERSON or event.keypoints is None:
                    continue
                transition = fall_detector.observe_floor_transition(camera_name, event)
                box = (event.x, event.y, event.width, event.height)
                if not transition or box in existing_falls or fall_detector.score_threshold > 3.0:
                    continue
                metadata = dict(event.metadata or {})
                metadata.pop("fall_near_miss", None)
                metadata.update(
                    derived_from="pose_transition", fall_score=3.0,
                    fall_reasons=["standing_to_floor"], fall_detail_status="unclassified",
                )
                events.append(replace(event, event_type=EventType.FALL_DETECTED, metadata=metadata))
                existing_falls.add(box)
        falldata_aux = getattr(self, "_falldata_aux", None)
        if falldata_aux is not None:
            falldata_aux.add_pose_events(camera_name, events)
        self._write_fall_near_miss_review_records(camera_name, events)

    def _cleanup_event_filters(self) -> None:
        """디바운서와 위반 누적 필터의 오래된 상태를 정리한다."""
        self._debouncer.cleanup()
        self.violation_filter.cleanup(self._synthetic_track_timeout * 10)

    def _log_tensor_probe_waiting(self, camera_name: str) -> None:
        """텐서 메타는 있으나 유효 객체가 없을 때 상태를 로그로 기록한다."""
        logger.info(
            "[%s] DeepStream tensor meta는 수신 중이나 필터 조건을 통과한 객체가 아직 없습니다.",
            camera_name,
        )

    def _submit_face_work(self, camera_name: str, filtered_events: List[DetectionEvent]) -> None:
        """얼굴/외형 후처리 작업을 백그라운드 워커 큐에 전달한다."""
        self._context_worker.submit(camera_name, filtered_events)

    def _face_worker_loop(self) -> None:
        """얼굴/외형 컨텍스트 워커 루프를 실행한다."""
        self._context_worker.run_loop(self.stop_event)

    def _falldata_aux_worker_loop(self) -> None:
        """보조 결과를 기록하고 발행 대기 후보에만 확인/실패 정책을 적용한다."""
        logger.info("falldata aux 비동기 워커 시작")
        while not self.stop_event.is_set():
            try:
                camera_name, event_payload = self._falldata_aux_queue.get(timeout=0.1)
            except Empty:
                continue
            try:
                result, _ = self._fall_shadow_recorder().verify_and_write_aux_record(
                    camera_name,
                    event_payload,
                )
                # 이미 발행한 shadow 경보는 모델 확정·오류 결과로 다시 발행하지 않는다.
                # 작업 제출 시 표식을 사용해 대기 중 모드가 바뀌어도 기록 전용을 유지한다.
                if (event_payload.get("metadata") or {}).get("falldata_aux_shadow_only"):
                    continue
                if (event_payload.get("metadata") or {}).get(
                    "falldata_aux_near_miss_shadow"
                ):
                    logger.info(
                        "[%s] near-miss temporal shadow result: confirmed=%s probability=%s",
                        camera_name,
                        result.get("confirmed"),
                        result.get("temporal_compare_model", {}).get("fall_probability"),
                    )
                    if self._fall_aux_near_miss_promote_enabled:
                        promoted = dict(event_payload)
                        promoted["event_type"] = "fall_detected"
                        promoted["severity"] = "critical"
                        promoted_metadata = dict(promoted.get("metadata") or {})
                        promoted_metadata.pop("falldata_aux_near_miss_shadow", None)
                        promoted_metadata["falldata_aux_near_miss_promoted"] = True
                        promoted_metadata["falldata_aux"] = result
                        promoted["metadata"] = promoted_metadata
                        if self._enqueue_aux_confirmed_fall_event(
                            camera_name, promoted, result
                        ):
                            logger.info(
                                "[%s] near-miss temporal 결과를 낙상 이벤트로 승격",
                                camera_name,
                            )
                    continue
                if self._enqueue_aux_confirmed_fall_event(camera_name, event_payload, result):
                    continue
                if self._should_fail_open_falldata_aux_result(result):
                    self._enqueue_aux_fallback_fall_event(camera_name, event_payload, result)
            except Exception as exc:
                logger.warning("[%s] falldata aux 워커 처리 실패: %s", camera_name, exc)

    def _should_fail_open_falldata_aux_result(self, result: Dict[str, Any]) -> bool:
        falldata_aux = getattr(self, "_falldata_aux", None)
        if falldata_aux is None:
            return False
        return falldata_aux._should_fail_open(result)

    def _enqueue_aux_fallback_fall_event(
        self,
        camera_name: str,
        event_payload: Dict[str, Any],
        result: Dict[str, Any],
    ) -> bool:
        metadata = dict(event_payload.get("metadata") or {})
        if metadata.get("falldata_aux_shadow_window"):
            return False
        metadata.pop("falldata_aux_publish_pending", None)
        metadata["falldata_aux"] = result
        metadata["falldata_aux_confirm_fallback"] = result.get("status")
        queue_item = dict(event_payload)
        queue_item["metadata"] = metadata
        logger.warning(
            "[%s] falldata aux 사용 불가로 borderline 낙상 후보 fail-open 발행: %s",
            camera_name,
            result.get("status"),
        )
        return self._put_event_dict(queue_item, camera_name)

    def _enqueue_event_or_defer_fall_aux(
        self,
        event: DetectionEvent,
        camera_name: str,
    ) -> bool:
        if not self._should_confirm_fall_with_aux_before_publish(event):
            enqueued = self._enqueue_event(event, camera_name)
            falldata_aux = getattr(self, "_falldata_aux", None)
            aux_mode = getattr(getattr(falldata_aux, "config", None), "mode", "")
            if (
                enqueued
                and event.event_type == EventType.FALL_DETECTED
                and falldata_aux is not None
                and falldata_aux.enabled
                and str(aux_mode).strip().lower() == "shadow"
            ):
                # 원 경보의 중복 억제·큐 적재가 성공한 뒤 비교만 비동기로 요청한다.
                # 이미 발행 큐에 전달한 원본 메타데이터는 변경하지 않는다.
                shadow_event = replace(event, metadata={
                    **(event.metadata or {}), "falldata_aux_shadow_only": True,
                })
                self._submit_falldata_aux_work(camera_name, [shadow_event])
            return enqueued
        if not self._should_enqueue_event(event, camera_name):
            return False

        # 비동기 aux 대기 중 담당자가 바뀌어도 최초 접수의 실행·sequence를 보존한다.
        video_ingest = getattr(self, "_video_ingest", None)
        if video_ingest is not None and video_ingest.stamp(event, camera_name) is False:
            return False
        metadata = dict(event.metadata or {})
        metadata["falldata_aux_publish_pending"] = True
        event.metadata = metadata
        submitted = self._submit_falldata_aux_work(camera_name, [event])
        if submitted is not None:
            logger.info(
                "[%s] borderline fall 후보 aux 확인 대기: object_id=%s score=%s",
                camera_name,
                event.object_id,
                metadata.get("fall_score"),
            )
            return False

        # 제출 실패 후보는 앞에서 이미 허용됐으므로 중복 억제를 다시 검사하지 않는다.
        metadata.pop("falldata_aux_publish_pending", None)
        metadata["falldata_aux_confirm_fallback"] = "submit_failed"
        event.metadata = metadata
        logger.warning("[%s] falldata aux 제출 실패 - borderline 후보 fail-open 발행", camera_name)
        return self._enqueue_accepted_event(event, camera_name)

    def _should_enqueue_event(self, event: DetectionEvent, camera_name: str) -> bool:
        """동일 이벤트가 프레임마다 MQTT로 발행되지 않도록 제한한다."""
        metadata = event.metadata or {}
        camera_id = str(metadata.get("camera_id") or camera_name)
        object_id = int(event.object_id) if event.object_id is not None else 0
        # ID 변경 시 bbox로 낙상 누적 시간·재알림 억제를 이어가도록 원본 이벤트도 전달한다.
        return self._debouncer.should_send(
            camera_id, event.event_type.value, object_id, event=event
        )

    def _enqueue_event(self, event: DetectionEvent, camera_name: str) -> bool:
        """디바운싱 검증 후 이벤트를 내부 큐에 적재한다."""
        if not self._should_enqueue_event(event, camera_name):
            return False
        return self._enqueue_accepted_event(event, camera_name)

    def _enqueue_accepted_event(self, event: DetectionEvent, camera_name: str) -> bool:
        """중복 억제를 통과한 이벤트의 큐 적재와 리뷰 기록을 처리한다."""
        # 일반 발행과 aux 제출 실패가 같은 적재·기록 절차를 사용하도록 분리한다.
        enqueued = self._enqueue_queue_item(event, camera_name)
        if enqueued:
            self._write_fall_event_review_record(camera_name, event)
        return enqueued

    def _add_osd_overlays(
        self,
        batch_meta: Any,
        frame_meta: Any,
        detections: List[Dict[str, Any]],
    ) -> None:
        """탐지 결과를 OSD 오버레이로 프레임 메타에 반영한다."""
        ds_add_osd_overlays(
            pyds_module=pyds,
            batch_meta=batch_meta,
            frame_meta=frame_meta,
            detections=detections,
            min_keypoint_confidence=float(
                os.environ.get("DS_OSD_KEYPOINT_CONFIDENCE", "0.35")
            ),
        )

    def _detections_from_tensor(
        self, tensor_meta: Any, frame_meta: Any,
        *, roi_size: Optional[Tuple[int, int]] = None,
    ) -> List[Dict[str, Any]]:
        """nvinfer 텐서 메타를 후처리해 공통 탐지 dict 목록으로 변환한다."""

        gie_id = tensor_gie_id(tensor_meta, self._pose_gie_id)
        task = self._task_by_gie.get(gie_id, self._yolo_task)
        labels = self._labels_by_gie.get(gie_id, self._yolo_labels)
        class_ids_filter = self._class_ids_by_gie.get(gie_id, self._yolo_class_ids)
        confidence_threshold = self._confidence_by_gie.get(gie_id, self._yolo_conf_threshold)

        layer = select_yolo_output(tensor_meta, pyds)
        if layer is None:
            return []
        output = layer_to_numpy(layer, pyds)
        if output is None:
            return []

        # 객체 SGIE는 부모 ROI, 프레임 PGIE는 padding을 포함한 mux surface로 복원한다.
        frame_width, frame_height = roi_size or ds_element_config.streammux_dimensions()

        postprocess_started_at = time.perf_counter()
        input_size_env = (
            "DS_HELMET_INPUT_SIZE"
            if gie_id == self._helmet_gie_id
            else "DS_YOLO_INPUT_SIZE"
        )
        input_size = float(
            os.environ.get(
                input_size_env,
                "320" if gie_id == self._helmet_gie_id else "640",
            )
        )
        detections = detections_from_yolo_output(
            output,
            task=task,
            gie_id=gie_id,
            labels=labels,
            frame_width=frame_width,
            frame_height=frame_height,
            confidence_threshold=confidence_threshold,
            class_ids_filter=class_ids_filter,
            input_size=input_size,
            iou_threshold=self._yolo_iou_threshold,
            max_detections=self._yolo_max_detections,
            fall_checker=self._is_fall_pose,
            person_pose_validator=self._is_valid_person_pose,
            postprocess_mode=self._yolo_postprocess_mode,
        )
        self._record_yolo_postprocess_timing(time.perf_counter() - postprocess_started_at)
        return detections

    @staticmethod
    def _pphuman_roi_for_detection(
        detection: Mapping[str, Any], frame_meta: Any
    ) -> Tuple[int, int, int, int]:
        x, y, width, height = [int(value) for value in detection.get("box", (0, 0, 0, 0))]
        frame_width, frame_height = ds_element_config.streammux_dimensions()
        max_width = int(frame_width * float(os.environ.get("DS_PPHUMAN_MAX_ROI_WIDTH_RATIO", "0.65")))
        max_height = int(frame_height * float(os.environ.get("DS_PPHUMAN_MAX_ROI_HEIGHT_RATIO", "1.0")))
        # 사람 전용 검출의 관절 None은 정상 입력이므로 원 bbox를 SGIE에 전달한다.
        points = detection.get("keypoints")
        keypoints = [] if points is None else [
            point for point in points if len(point) >= 3 and point[2] > 0
        ]
        if frame_width and width > max_width and keypoints:
            xs = [int(point[0]) for point in keypoints]
            margin = max(10, int((max(xs) - min(xs)) * 0.35))
            x = max(0, min(xs) - margin)
            width = min(frame_width - x, max(xs) - min(xs) + margin * 2)
        if frame_height and height > max_height:
            height = max_height
        return x, y, width, height

    def _primary_detection_key(self, tensor_meta: Any, frame_meta: Any) -> Optional[tuple]:
        # pyds 래퍼는 단계마다 새로 생기므로 실제 텐서 버퍼와 프레임 식별값을 함께 대조한다.
        layer = select_yolo_output(tensor_meta, pyds)
        if layer is None:
            return None
        return (int(pyds.get_ptr(layer.buffer)), int(frame_meta.source_id), int(frame_meta.frame_num),
                int(frame_meta.buf_pts), tensor_gie_id(tensor_meta, self._pose_gie_id))


    def _get_primary_detection_lock(self) -> Any:
        """__new__ 기반 경량 테스트에서도 캐시 락과 딕셔너리를 지연 초기화해 안전하게 반환한다."""
        lock = getattr(self, "_primary_detection_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._primary_detection_lock = lock
        if not hasattr(self, "_primary_detection_cache"):
            self._primary_detection_cache = {}
        return lock

    def _consume_primary_detections(self, tensor_meta: Any, frame_meta: Any) -> List[Dict[str, Any]]:
        key = self._primary_detection_key(tensor_meta, frame_meta)
        with self._get_primary_detection_lock():
            cached = self._primary_detection_cache.pop(key, None)
        if cached is not None:
            self._increment_stat("primary_postprocess_reused")
            return cached
        return self._detections_from_tensor(tensor_meta, frame_meta)


    def _inject_primary_person_object_meta(
        self, batch_meta: Any, frame_meta: Any, camera_name: str
    ) -> int:
        injected = 0
        crop_enabled = bool(getattr(self, "_crop_pose_enabled", False))
        primary_gie_id = self._person_gie_id if crop_enabled else self._pose_gie_id
        user_meta_list = frame_meta.frame_user_meta_list
        while user_meta_list is not None:
            user_meta = pyds.NvDsUserMeta.cast(user_meta_list.data)
            if user_meta.base_meta.meta_type == pyds.NVDSINFER_TENSOR_OUTPUT_META:
                tensor_meta = pyds.NvDsInferTensorMeta.cast(user_meta.user_meta_data)
                if tensor_gie_id(tensor_meta, primary_gie_id) == primary_gie_id:
                    # Raw tensor(network-type=100)는 tracker의 탐지 완료 표시를 직접 연결한다.
                    frame_meta.bInferDone = True
                    self._increment_stat("primary_tensor_meta_count")
                    detections = self._detections_from_tensor(tensor_meta, frame_meta)
                    # tracker/SGIE 뒤에서도 같은 텐서를 다시 해석하므로 계산한 Python 결과만 잠시 보관한다.
                    key = self._primary_detection_key(tensor_meta, frame_meta)
                    if key is not None:
                        with self._get_primary_detection_lock():
                            self._primary_detection_cache[key] = detections
                            while len(self._primary_detection_cache) > 64:
                                self._primary_detection_cache.pop(next(iter(self._primary_detection_cache)))
                    detections = self._filter_detections_for_camera(detections, camera_name)
                    for detection in detections:
                        if self._event_type_for_label(str(detection.get("label", ""))) != EventType.PERSON:
                            continue
                        x, y, width, height = (
                            detection["box"] if crop_enabled
                            else self._pphuman_roi_for_detection(detection, frame_meta)
                        )
                        frame_width, frame_height = ds_element_config.streammux_dimensions()
                        right = min(frame_width, x + width)
                        bottom = min(frame_height, y + height)
                        x, y = max(0, x), max(0, y)
                        width, height = right - x, bottom - y
                        if width <= 0 or height <= 0:
                            continue
                        obj_meta = pyds.nvds_acquire_obj_meta_from_pool(batch_meta)
                        obj_meta.unique_component_id = primary_gie_id
                        obj_meta.object_id = 0xFFFFFFFFFFFFFFFF
                        obj_meta.class_id = int(detection.get("class_id", 0))
                        obj_meta.obj_label = str(detection.get("label") or "person")
                        obj_meta.confidence = float(detection.get("confidence", 0.0))
                        obj_meta.rect_params.left = float(x)
                        obj_meta.rect_params.top = float(y)
                        obj_meta.rect_params.width = float(width)
                        obj_meta.rect_params.height = float(height)
                        pyds.nvds_add_obj_meta_to_frame(frame_meta, obj_meta, None)
                        if (
                            os.environ.get("DS_CROP_POSE_DIAGNOSTICS", "0") == "1"
                            and int(getattr(self, "_primary_roi_diagnostic_count", 0)) < 3
                        ):
                            self._primary_roi_diagnostic_count = int(
                                getattr(self, "_primary_roi_diagnostic_count", 0)
                            ) + 1
                            logger.info(
                                "crop-pose ROI diagnostic: frame=%s box=%.1f,%.1f,%.1f,%.1f confidence=%.3f",
                                getattr(frame_meta, "frame_num", None),
                                float(x), float(y), float(width), float(height),
                                float(obj_meta.confidence),
                            )
                        injected += 1
            user_meta_list = getattr(user_meta_list, "next", None)
        return injected

    def _filter_detections_for_camera(
        self,
        detections: List[Dict[str, Any]],
        camera_name: str,
    ) -> List[Dict[str, Any]]:
        """카메라 기능 플래그에 따라 탐지 dict를 필터링한다."""
        return filter_detections_for_camera(
            detections,
            camera_name=camera_name,
            feature_flags_for_camera=self._feature_flags_for_camera,
            event_type_for_label=self._event_type_for_label,
        )

    def _filter_events_for_camera(
        self,
        events: List[DetectionEvent],
        camera_name: str,
    ) -> List[DetectionEvent]:
        """카메라별 기능 설정에 맞지 않는 이벤트를 제거한다."""
        return filter_events_for_camera(
            events,
            camera_name=camera_name,
            feature_flags_for_camera=self._feature_flags_for_camera,
        )

    def _get_live_detections_lock(self) -> Any:
        """__new__ 기반 경량 테스트에서도 라이브 탐지 캐시 락을 지연 초기화해 안전하게 반환한다."""
        lock = getattr(self, "_live_detections_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._live_detections_lock = lock
        if not hasattr(self, "_live_detections"):
            self._live_detections = {}
        return lock

    @staticmethod
    def _bbox_iou(
        box_a: Union[Tuple[float, float, float, float], List[float]],
        box_b: Union[Tuple[float, float, float, float], List[float]],
    ) -> float:
        """[x, y, w, h] 형식 두 박스의 IoU를 계산해 동일 위치 중복 박스를 판별한다."""
        ax1, ay1, aw, ah = float(box_a[0]), float(box_a[1]), float(box_a[2]), float(box_a[3])
        bx1, by1, bw, bh = float(box_b[0]), float(box_b[1]), float(box_b[2]), float(box_b[3])
        if aw <= 0.0 or ah <= 0.0 or bw <= 0.0 or bh <= 0.0:
            return 0.0
        ax2, ay2 = ax1 + aw, ay1 + ah
        bx2, by2 = bx1 + bw, by1 + bh
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0.0:
            return 0.0
        union = aw * ah + bw * bh - inter
        return inter / union if union > 0.0 else 0.0

    def _record_live_detections(
        self,
        camera_name: str,
        events: List[DetectionEvent],
        *,
        infer_done: bool = True,
        zone_counts: Optional[Dict[str, int]] = None,
    ) -> None:
        """현재 추론 프레임의 정규화 bbox·라벨을 메모리 캐시에 갱신한다."""
        # interval>0 건너뛰기 프레임에서 빈 목록으로 덮어쓰면 라이브 박스가 깜빡이므로 추론 완료 프레임만 비운다.
        if not infer_done and not events:
            return
        frame_width, frame_height = ds_element_config.streammux_dimensions()
        fw = float(max(1, frame_width))
        fh = float(max(1, frame_height))
        priority = {"fall_detected": 0, "head": 1, "helmet": 2, "person": 3}
        fall_ids = {
            ev.object_id
            for ev in events
            if ev.event_type == EventType.FALL_DETECTED and ev.object_id is not None
        }
        candidates: List[Dict[str, Any]] = []
        for ev in events:
            # 같은 추적 인물에 낙상과 일반 사람 박스가 동시에 생기면 낙상 표시만 남겨 중복을 줄인다.
            if ev.event_type == EventType.PERSON and ev.object_id is not None and ev.object_id in fall_ids:
                continue
            bx = max(0.0, min(1.0, float(ev.x) / fw))
            by = max(0.0, min(1.0, float(ev.y) / fh))
            bw = max(0.0, min(1.0 - bx, float(ev.width) / fw))
            bh = max(0.0, min(1.0 - by, float(ev.height) / fh))
            if bw <= 0.0 or bh <= 0.0:
                continue
            label = ev.event_type.value
            conf = max(0.0, min(1.0, float(ev.confidence)))
            candidates.append({
                "label": label,
                "confidence": round(conf, 3),
                "box": [round(bx, 4), round(by, 4), round(bw, 4), round(bh, 4)],
                "object_id": ev.object_id,
            })

        # 방안 B: 비낙상 인물은 전신(person) 1개와 머리(head/helmet) 최대 1개를 분리 유지하되,
        # 같은 object_id 또는 고중첩(IoU>=0.55) 내 동일 역할(body/head) 중복 박스는 최고 신뢰도 1개만 남긴다.
        candidates.sort(
            key=lambda item: (
                0 if item["label"] == "fall_detected" else 1,
                -item["confidence"],
                priority.get(item["label"], 4),
            )
        )
        items: List[Dict[str, Any]] = []
        seen_role_by_id: set = set()
        kept_by_role: Dict[str, List[List[float]]] = {"body": [], "head": []}
        for item in candidates:
            lbl = item["label"]
            role = "body" if lbl in ("fall_detected", "person") else ("head" if lbl in ("head", "helmet") else None)
            if role is not None:
                oid = item["object_id"]
                if oid is not None and (role, oid) in seen_role_by_id:
                    continue
                if any(self._bbox_iou(item["box"], prev_box) >= 0.55 for prev_box in kept_by_role[role]):
                    continue
                if oid is not None:
                    seen_role_by_id.add((role, oid))
                kept_by_role[role].append(item["box"])
            items.append(item)

        items.sort(key=lambda item: (priority.get(item["label"], 4), -item["confidence"]))
        if len(items) > 32:
            items = items[:32]
        snapshot = {
            "camera_id": camera_name,
            "observed_at": time.time(),
            "frame_width": int(frame_width),
            "frame_height": int(frame_height),
            "detections": items,
            "zone_counts": dict(zone_counts or {}),
        }
        with self._get_live_detections_lock():
            self._live_detections[camera_name] = snapshot

    def _update_live_zone_counts(
        self,
        camera_name: str,
        zone_counts: Dict[str, int],
    ) -> None:
        """프레임 최종 구역 평가에서 계산된 인파 카운트를 라이브 탐지 스냅샷에 원자 반영한다."""
        counts = dict(zone_counts or {})
        with self._get_live_detections_lock():
            entry = self._live_detections.get(camera_name)
            if entry is not None:
                entry["zone_counts"] = counts
            elif counts:
                frame_width, frame_height = ds_element_config.streammux_dimensions()
                self._live_detections[camera_name] = {
                    "camera_id": camera_name,
                    "observed_at": time.time(),
                    "frame_width": int(frame_width),
                    "frame_height": int(frame_height),
                    "detections": [],
                    "zone_counts": counts,
                }

    def get_live_detections(self, camera_id: Optional[str] = None) -> Dict[str, Any]:
        """루프백 /detections 조회용 최신 프레임 탐지 스냅샷을 반환한다."""
        with self._get_live_detections_lock():
            if camera_id is not None:
                entry = self._live_detections.get(camera_id)
                cameras = {camera_id: dict(entry)} if entry is not None else {}
            else:
                cameras = {cam: dict(entry) for cam, entry in self._live_detections.items()}
        return {"cameras": cameras, "server_time": time.time()}

    def _emit_tensor_events(
        self, batch_meta: Any, frame_meta: Any, camera_name: str,
        emit: Optional[Callable[[str, List[DetectionEvent]], None]] = None,
    ) -> int:
        """텐서 메타 기반 이벤트 생성/후처리를 수행하고 처리 건수를 반환한다."""
        # 배치 처리 시 기본·보조 모델 출력을 같은 프레임에서 먼저 대조한다.
        raw_emit = self._apply_existing_event_pipeline if emit is None else emit
        # 테스트 등에서 인스턴스의 _apply_existing_event_pipeline을 2인자 콜백으로 대체한 경우에는
        # skip_zones 키워드 인자를 강제하지 않고 기존 콜백 계약을 그대로 존중한다.
        use_unified_zones = (
            emit is None
            and getattr(self._apply_existing_event_pipeline, "__func__", None)
            is DeepStreamProcessor._apply_existing_event_pipeline
        )
        frame_events: List[DetectionEvent] = []
        zone_inputs: List[DetectionEvent] = []

        def _collect_emit(cam: str, evs: List[DetectionEvent]) -> None:
            if evs:
                frame_events.extend(evs)
            if use_unified_zones:
                filtered = self._apply_existing_event_pipeline(cam, evs, skip_zones=True)
                if filtered:
                    zone_inputs.extend(filtered)
            else:
                raw_emit(cam, evs)

        detected = emit_tensor_events(
            batch_meta=batch_meta,
            frame_meta=frame_meta,
            camera_name=camera_name,
            pyds_module=pyds,
            detections_from_tensor=self._consume_primary_detections,
            add_osd_overlays=self._add_osd_overlays,
            apply_existing_event_pipeline=_collect_emit,
            feature_flags_for_camera=self._feature_flags_for_camera,
            event_type_for_label=self._event_type_for_label,
            object_meta_events_for_frame=self._object_meta_events_from_frame,
        )
        if self._crop_pose_enabled:
            detected += self._emit_crop_pose_events(batch_meta, frame_meta, camera_name, _collect_emit)
        detected += self._emit_helmet_object_events(batch_meta, frame_meta, camera_name, _collect_emit)
        infer_done = bool(getattr(frame_meta, "bInferDone", True))
        zone_counts = (
            self._evaluate_frame_zones(camera_name, zone_inputs, infer_done=infer_done)
            if use_unified_zones
            else {}
        )
        self._record_live_detections(
            camera_name,
            frame_events,
            infer_done=infer_done,
            zone_counts=zone_counts,
        )
        return detected

    def _emit_helmet_object_events(
        self, batch_meta: Any, frame_meta: Any, camera_name: str,
        emit: Optional[Callable[[str, List[DetectionEvent]], None]] = None,
    ) -> int:
        """안전모 객체 SGIE 출력을 부모 ROI에서 mux 좌표로 복원해 전달한다."""
        if not self._feature_flags_for_camera(camera_name).get("use_helmet"):
            return 0
        raw_candidates: List[Dict[str, Any]] = []
        frame_width, frame_height = ds_element_config.streammux_dimensions()
        max_upright_cy = float(os.environ.get("DS_HELMET_MAX_UPRIGHT_CENTER_Y", "0.55"))
        l_obj = getattr(frame_meta, "obj_meta_list", None)
        while l_obj is not None:
            try:
                obj_meta = pyds.NvDsObjectMeta.cast(l_obj.data)
            except StopIteration:
                break
            rect = obj_meta.rect_params
            roi_w, roi_h = int(round(float(rect.width))), int(round(float(rect.height)))
            roi_size = (roi_w, roi_h)
            is_upright_roi = roi_h >= roi_w * 1.2
            best_for_roi: Optional[Dict[str, Any]] = None
            l_user = getattr(obj_meta, "obj_user_meta_list", None)
            while l_user is not None and min(roi_size) > 0:
                try:
                    user_meta = pyds.NvDsUserMeta.cast(l_user.data)
                except StopIteration:
                    break
                if user_meta.base_meta.meta_type == pyds.NVDSINFER_TENSOR_OUTPUT_META:
                    tensor = pyds.NvDsInferTensorMeta.cast(user_meta.user_meta_data)
                    # 명시적인 helmet GIE만 처리해 pose·속성 텐서를 중복 해석하지 않는다.
                    if tensor_gie_id(tensor, -1) == self._helmet_gie_id:
                        for detection in self._detections_from_tensor(
                            tensor, frame_meta, roi_size=roi_size
                        ):
                            rx, ry, width, height = detection["box"]
                            # 직립 인물 ROI에서는 하단(허리·손·다리) 오탐을 제외하고, 가로형(숙임·낙상) ROI는 전체를 허용한다.
                            if is_upright_roi and (float(ry) + float(height) * 0.5) > float(roi_h) * max_upright_cy:
                                continue
                            x = rx + int(round(float(rect.left)))
                            y = ry + int(round(float(rect.top)))
                            right, bottom = min(frame_width, x + width), min(frame_height, y + height)
                            x, y = max(0, x), max(0, y)
                            if right <= x or bottom <= y:
                                continue
                            object_id = int(getattr(obj_meta, "object_id", -1))
                            candidate = dict(detection)
                            candidate.update(
                                box=(x, y, right - x, bottom - y),
                                frame_width=frame_width, frame_height=frame_height,
                                object_id=(None if object_id < 0 or object_id == 0xFFFFFFFFFFFFFFFF
                                           else object_id),
                            )
                            # 사람 1명의 ROI에서는 최고 신뢰도 안전모/머리 검출 1개만 채택해 중복 박스를 막는다.
                            if best_for_roi is None or float(candidate.get("confidence", 0.0)) > float(
                                best_for_roi.get("confidence", 0.0)
                            ):
                                best_for_roi = candidate
                try:
                    l_user = l_user.next
                except StopIteration:
                    break
            if best_for_roi is not None:
                raw_candidates.append(best_for_roi)
            try:
                l_obj = l_obj.next
            except StopIteration:
                break

        # 인접·중첩 인물 ROI에서 같은 물리적 머리가 중복 복원되지 않도록 object_id 및 IoU 기준으로 정리한다.
        raw_candidates.sort(key=lambda d: -float(d.get("confidence", 0.0)))
        detections: List[Dict[str, Any]] = []
        seen_ids: set = set()
        for cand in raw_candidates:
            oid = cand.get("object_id")
            if oid is not None and oid in seen_ids:
                continue
            if any(self._bbox_iou(cand["box"], prev["box"]) >= 0.55 for prev in detections):
                continue
            if oid is not None:
                seen_ids.add(oid)
            detections.append(cand)
        detections = self._filter_detections_for_camera(detections, camera_name)
        events = detections_to_events(
            detections, camera_name=camera_name,
            source_id=int(frame_meta.source_id), frame_num=int(frame_meta.frame_num),
            timestamp_factory=time.time, frame_width=frame_width, frame_height=frame_height,
            event_type_for_label=self._event_type_for_label,
        )
        if events:
            for event in events:
                event.metadata["frame_identity"] = read_frame_identity(frame_meta, camera_name)
            self._add_osd_overlays(batch_meta, frame_meta, detections)
            if emit is None:
                emit = self._apply_existing_event_pipeline
            emit(camera_name, events)
        return len(events)

    def _emit_crop_pose_events(
        self, batch_meta: Any, frame_meta: Any, camera_name: str,
        emit: Optional[Callable[[str, List[DetectionEvent]], None]] = None,
    ) -> int:
        """사람 객체의 SGIE tensor에서 pose를 복원해 낙상 이벤트를 만든다.

        Secondary GIE tensor는 일반적으로 frame_user_meta_list가 아니라
        부모 사람 객체의 obj_user_meta_list에 저장된다. ROI 크기로 YOLO
        letterbox 좌표를 먼저 복원한 뒤 부모 ROI 원점을 더해 mux 좌표로
        변환한다.
        """
        events: List[DetectionEvent] = []
        frame_width, frame_height = ds_element_config.streammux_dimensions()
        l_obj = getattr(frame_meta, "obj_meta_list", None)
        diagnostic = (
            os.environ.get("DS_CROP_POSE_DIAGNOSTICS", "0") == "1"
            and int(getattr(self, "_crop_pose_diagnostic_frames", 0)) < 3
            and l_obj is not None
        )
        if diagnostic:
            self._crop_pose_diagnostic_frames = getattr(self, "_crop_pose_diagnostic_frames", 0) + 1
        while l_obj is not None:
            try:
                obj_meta = pyds.NvDsObjectMeta.cast(l_obj.data)
            except StopIteration:
                break
            if int(getattr(obj_meta, "class_id", -1)) == 0:
                self._increment_stat("crop_pose_person_objects")
                rect = obj_meta.rect_params
                roi_width = max(1, int(round(float(rect.width))))
                roi_height = max(1, int(round(float(rect.height))))
                l_user = getattr(obj_meta, "obj_user_meta_list", None)
                if diagnostic:
                    logger.info("crop-pose diagnostic: frame=%s component=%s class=%s roi=%sx%s user_meta=%s",
                                frame_meta.frame_num, getattr(obj_meta, "unique_component_id", None),
                                obj_meta.class_id, roi_width, roi_height, l_user is not None)
                while l_user is not None:
                    try:
                        user_meta = pyds.NvDsUserMeta.cast(l_user.data)
                    except StopIteration:
                        break
                    if user_meta.base_meta.meta_type == pyds.NVDSINFER_TENSOR_OUTPUT_META:
                        tensor_meta = pyds.NvDsInferTensorMeta.cast(user_meta.user_meta_data)
                        gie_id = tensor_gie_id(tensor_meta, self._pose_gie_id)
                        if diagnostic:
                            logger.info("crop-pose diagnostic: tensor_gie=%s layers=%s", gie_id,
                                        getattr(tensor_meta, "num_output_layers", None))
                        has_explicit_gie_id = any(
                            getattr(tensor_meta, attr_name, None) is not None
                            for attr_name in ("unique_id", "gie_unique_id")
                        )
                        if gie_id == self._pose_gie_id:
                            self._increment_stat("crop_pose_tensor_meta_count")
                            detections: List[Dict[str, Any]] = []
                            layer = select_yolo_output(tensor_meta, pyds)
                            output = layer_to_numpy(layer, pyds) if layer is not None else None
                            if diagnostic:
                                max_confidence = None
                                if output is not None and getattr(output, "ndim", 0) == 2:
                                    confidence_values = (
                                        output[4]
                                        if output.shape[0] < output.shape[1]
                                        else output[:, 4]
                                    )
                                    if getattr(confidence_values, "size", 0):
                                        max_confidence = float(confidence_values.max())
                                logger.info(
                                    "crop-pose diagnostic: output_shape=%s max_confidence=%s threshold=%.3f",
                                    getattr(output, "shape", None),
                                    max_confidence,
                                    self._confidence_by_gie.get(
                                        self._pose_gie_id, self._yolo_conf_threshold
                                    ),
                                )
                            if output is not None:
                                detections = detections_from_yolo_output(
                                    output,
                                    task="pose",
                                    gie_id=self._pose_gie_id,
                                    labels=self._yolo_labels,
                                    frame_width=roi_width,
                                    frame_height=roi_height,
                                    confidence_threshold=self._confidence_by_gie.get(
                                        self._pose_gie_id, self._yolo_conf_threshold
                                    ),
                                    class_ids_filter={0},
                                    input_size=float(os.environ.get("DS_POSE_INPUT_SIZE", "640")),
                                    iou_threshold=self._yolo_iou_threshold,
                                    max_detections=1,
                                    fall_checker=self._is_fall_pose,
                                    person_pose_validator=self._is_valid_person_pose,
                                    postprocess_mode=self._yolo_postprocess_mode,
                                )
                                if detections:
                                    self._crop_pose_results += 1
                                    detection = detections[0]
                                    keypoints = restore_crop_keypoints(
                                        detection.get("keypoints"),
                                        (
                                            int(round(float(rect.left))),
                                            int(round(float(rect.top))),
                                            int(round(float(rect.left + rect.width))),
                                            int(round(float(rect.top + rect.height))),
                                        ),
                                        frame_width=frame_width,
                                        frame_height=frame_height,
                                    )
                                    detection = dict(detection)
                                    detection["box"] = (
                                        int(round(float(rect.left))),
                                        int(round(float(rect.top))),
                                        roi_width,
                                        roi_height,
                                    )
                                    detection["keypoints"] = keypoints
                                    detection["object_id"] = int(getattr(obj_meta, "object_id", -1))
                                    if detection["object_id"] < 0 or detection["object_id"] == 0xFFFFFFFFFFFFFFFF:
                                        detection["object_id"] = None
                                    events.extend(
                                        detections_to_events(
                                            [detection],
                                            camera_name=camera_name,
                                            source_id=int(frame_meta.source_id),
                                            frame_num=int(frame_meta.frame_num),
                                            timestamp_factory=time.time,
                                            frame_width=frame_width,
                                            frame_height=frame_height,
                                            event_type_for_label=self._event_type_for_label,
                                        )
                                    )
                            if has_explicit_gie_id or detections:
                                break
                    try:
                        l_user = l_user.next
                    except StopIteration:
                        break
            try:
                l_obj = l_obj.next
            except StopIteration:
                break
        events = self._filter_events_for_camera(events, camera_name)
        if events:
            for event in events:
                event.metadata["frame_identity"] = read_frame_identity(frame_meta, camera_name)
            self._add_osd_overlays(
                batch_meta,
                frame_meta,
                [
                    {
                        "box": (event.x, event.y, event.width, event.height),
                        "label": event.class_name,
                        "confidence": event.confidence,
                        "keypoints": event.keypoints,
                        "is_fall": event.event_type == EventType.FALL_DETECTED,
                        "fall_score": (event.metadata or {}).get("fall_score"),
                    }
                    for event in events
                ],
            )
            if emit is None:
                emit = self._apply_existing_event_pipeline
            emit(camera_name, events)
        return sum(1 for event in events if event.event_type != EventType.FALL_DETECTED)

    def _object_meta_events_from_frame(
        self,
        frame_meta: Any,
        camera_name: str,
    ) -> List[DetectionEvent]:
        """object_meta를 읽어 DetectionEvent 목록으로 변환한다."""
        return object_meta_events_from_frame(
            frame_meta=frame_meta,
            camera_name=camera_name,
            pyds_module=pyds,
            pphuman_sgie_enabled=self._pphuman_sgie_enabled,
            feature_flags_for_camera=self._feature_flags_for_camera,
            decode_pphuman_for_obj=self._decode_pphuman_for_obj,
            event_type_for_label=self._event_type_for_label,
        )

    def _create_output_elements(self) -> List[Any]:
        """출력 모드에 맞는 sink 브랜치 엘리먼트 집합을 생성한다."""
        return create_output_elements(
            output_mode=self._output_mode,
            make_element=self._make_element,
            set_optional_property=self._set_optional_property,
            env_int=self._env_int,
            gst_module=Gst,
            create_h264_encoder_elements_fn=self._create_h264_encoder_elements,
            poc_fixer_factory=H264PocFixer,
        )

    def _create_h264_encoder_elements(self) -> List[Any]:
        """H.264 인코딩 브랜치 엘리먼트를 생성한다."""
        return create_h264_encoder_elements(
            make_element=self._make_element,
            env_int=self._env_int,
            set_optional_property=self._set_optional_property,
            gst_module=Gst,
        )

    def _create_preview_elements(self) -> List[Any]:
        """미리보기용 샘플 추출 브랜치 엘리먼트를 생성한다."""
        return create_preview_elements(
            make_element=self._make_element,
            env_int=self._env_int,
            gst_module=Gst,
            on_preview_sample=self._on_preview_sample,
        )

    def _on_preview_sample(self, sink: Any) -> Any:
        """native 카메라/프레임 식별자가 확인된 샘플만 저장한다."""
        return process_preview_sample(
            sink=sink,
            preview_store=self._preview_store,
            preview_camera_id=getattr(self, "_preview_camera_id", None),
            cameras=getattr(self, "_cameras", {}),
            gst_module=Gst,
            read_frame_identity=lambda buffer: read_single_preview_identity(
                buffer, pyds_module=pyds, pad_to_camera=self._pad_to_camera
            ),
            on_frame_stored=self._on_preview_frame_stored,
            record_stat=self._increment_stat,
        )

    def _on_preview_frame_stored(self, camera_id: str, frame: Any, identity: Optional[dict] = None) -> None:
        if identity is not None:
            self._context_worker.accept_frame(camera_id, frame, identity)
        # 영상 clip 버퍼는 아직 camera별 저장소가 아니므로 단일 입력만 허용한다.
        if len(self._cameras) != 1:
            return
        try:
            self._falldata_aux.add_frame(frame)
            if self._env_bool("FALLDATA_AUX_SHADOW_ALL_WINDOWS", False):
                now = time.monotonic()
                last_at = self._falldata_shadow_last_at.get(camera_id, 0.0)
                if now - last_at >= self._falldata_shadow_interval_sec:
                    if self._fall_shadow_recorder().submit_shadow_window(
                        self._falldata_aux_queue, camera_id
                    ):
                        self._falldata_shadow_last_at[camera_id] = now
        except Exception as exc:
            logger.debug("falldata aux preview frame 추가 실패: %s", exc)

    def _build_pipeline(self) -> None:
        """GStreamer 파이프라인을 조립한다.

        파이프라인 구조:
            [카메라별] nvurisrcbin → nvstreammux
                                     ↓
                                   pose nvinfer (TensorRT, _INFER_CONFIG)
                                     ↓
                                   PP-Human SGIE (_PPHUMAN_INFER_CONFIG, optional)
                                     ↓
                                   helmet/head nvinfer (_HELMET_INFER_CONFIG)
                                     ↓
                                   nvtracker (_TRACKER_CONFIG)
                                     ↓
                             nvdsosd → fakesink
                             (pad probe → _on_pad_probe)

        [다중 카메라 핵심]
          batch-size 는 카메라 수에 따라 동적으로 설정해야 합니다:
            n_cams = len(self._cameras)
            streammux.set_property("batch-size", n_cams)
            nvinfer.set_property("batch-size", n_cams)

          nvurisrcbin 은 카메라마다 하나씩 생성:
            for pad_id, (cam_id, info) in enumerate(self._cameras.items()):
                src = Gst.ElementFactory.make("nvurisrcbin", f"src-{cam_id}")
                src.set_property("uri", info["source"])  # rtsp://... or file://...
                pipeline.add(src)
                # nvstreammux 에 sink pad 요청 → 연결
                sinkpad = streammux.get_request_pad(f"sink_{pad_id}")
                srcpad  = src.get_static_pad("src")
                srcpad.link(sinkpad)
                self._cameras[cam_id]["pad_id"] = pad_id

          카메라별 pad probe 부착 (카메라 ID 구분용):
            srcpad = nvinfer.get_static_pad("src")
            srcpad.add_probe(Gst.PadProbeType.BUFFER, self._on_pad_probe, None)
            # (pad probe 내부에서 frame_meta.source_id → pad_id → camera_id 역매핑)

        구현 체크리스트:
          [ ] Gst.init(None) 호출 (start() 에서도 가능)
          [ ] Gst.Pipeline.new("cctv-deepstream") 생성
          [ ] nvstreammux 생성 및 batch-size = len(cameras) 설정
          [ ] 카메라별 nvurisrcbin 생성 (uri = rtsp://... or file://...)
          [ ] nvinfer 생성 — config-file-path = str(_INFER_CONFIG)
          [ ] helmet nvinfer 생성 — config-file-path = str(_HELMET_INFER_CONFIG)
          [ ] nvtracker 생성 — ll-config-file = str(_TRACKER_CONFIG)
          [ ] nvdsosd 생성
          [ ] fakesink 생성 (또는 실제 출력용 sink)
          [ ] 엘리먼트 파이프라인에 추가 후 link()
          [ ] nvinfer 출력 src_pad 에 _on_pad_probe probe 부착
          [ ] GLib.MainLoop 생성 및 self._main_loop 에 저장
          [ ] 버스 메시지 핸들러 등록: bus.add_signal_watch() + connect("message", _on_bus_message)
        """
        validate_pipeline_prerequisites(
            deepstream_loaded=_ensure_deepstream_loaded(),
            has_cameras=bool(self._cameras),
            infer_config_exists=(
                _PERSON_INFER_CONFIG.exists()
                if self._crop_pose_enabled
                else _INFER_CONFIG.exists()
            ),
            infer_config_path=(
                _PERSON_INFER_CONFIG if self._crop_pose_enabled else _INFER_CONFIG
            ),
        )
        primary_enabled, helmet_enabled, pphuman_enabled = self._inference_topology_signature()

        Gst.init(None)

        pipeline = Gst.Pipeline.new("cctv-deepstream")
        if pipeline is None:
            raise RuntimeError("Gst.Pipeline 생성 실패")

        source_entries = build_source_entries(
            cameras=self._cameras,
            source_backoff_until=self._source_backoff_until,
            now=time.monotonic(),
            normalize_uri=self._normalize_uri,
        )
        if not source_entries:
            raise RuntimeError("DeepStream 파이프라인을 만들 지원 소스가 없습니다.")
        self._preview_camera_id = source_entries[0][1]
        for camera_id in self._cameras:
            self._reset_camera_tracking_state(camera_id)
        self._primary_frame_metrics.reset(self._cameras)

        n_cams = len(source_entries)
        output_elements = self._create_output_elements()
        frame_capture_enabled = self._frame_capture_enabled()
        preview_elements = self._create_preview_elements() if frame_capture_enabled else []

        elements = create_pipeline_elements_bundle(
            make_element=self._make_element,
            preview_enabled=frame_capture_enabled,
            primary_enabled=primary_enabled,
            helmet_enabled=helmet_enabled,
            pphuman_enabled=pphuman_enabled,
            pose_enabled=self._crop_pose_enabled,
            # Primary tensor probe가 추가한 Person ROI는 nvtracker에서 제거될 수
            # 있으므로 crop-Pose 경로는 기존 synthetic IoU ID를 사용한다.
            tracker_enabled=not self._crop_pose_enabled,
            output_elements=output_elements,
            preview_elements=preview_elements,
        )

        configure_pipeline_elements_bundle(
            elements=elements,
            n_cams=n_cams,
            configure_streammux=self._configure_streammux,
            configure_infer_elements=self._configure_infer_elements,
            configure_tracker=self._configure_tracker,
            configure_output_queue=self._configure_output_queue,
        )
        add_pipeline_elements(pipeline, elements)

        self._model_inference_metrics.reset(
            self._cameras,
            {
                "primary": elements.nvinfer,
                "pose": elements.pose_infer,
                "attributes": elements.pphuman_infer,
                "helmet": elements.helmet_infer,
            },
        )

        probe_element = link_deepstream_pipeline_path(
            elements,
            link_or_raise=self._link_or_raise,
            gst_module=Gst,
            primary_probe_callback=self._on_primary_tensor_probe,
            primary_metrics_callback=self._on_primary_metrics_probe,
            link_preview_branch=self._link_preview_branch,
            pphuman_gie_id=self._pphuman_gie_id,
            pphuman_infer_config=self._resolve_pphuman_infer_config(),
            pose_gie_id=int(os.environ.get("DS_POSE_GIE_ID", "2")),
            pose_infer_config=_POSE_SGIE_INFER_CONFIG if self._crop_pose_enabled else None,
        )

        attach_camera_sources_batch(
            source_entries=source_entries,
            pad_to_camera=self._pad_to_camera,
            gst_module=Gst,
            pipeline=pipeline,
            streammux=elements.streammux,
            make_element=self._make_element,
            normalize_uri=self._normalize_uri,
            on_source_pad_added=self._on_source_pad_added,
        )

        register_pipeline_runtime_hooks(
            probe_element=probe_element,
            pipeline=pipeline,
            gst_module=Gst,
            on_pad_probe=self._on_pad_probe,
            on_bus_message=self._on_bus_message,
            on_stream_event=self._on_stream_event,
        )

        self._pipeline = pipeline
        self._main_loop = GLib.MainLoop()
        # 실제 빌드된 파이프라인 토폴로지 기록
        self._built_topology = elements.topology()
        # pad_id → camera_id 역매핑 캐시 갱신 (매 프레임 재생성 방지)
        self._pad_to_camera = rebuild_pad_to_camera(self._cameras)
        logger.info(
            "DeepStream 파이프라인 토폴로지: primary=%s, helmet=%s, pphuman=%s",
            *self._built_topology,
        )

    def _stop_runtime_loop(self) -> None:
        """버스 오류/EOS 수신 시 메인 루프와 런타임 종료 플래그를 정리한다.

        카메라를 식별하지 못해 재시도 없이 전체가 멈추는 경우만 호출된다(I20).
        """
        self._increment_stat("source_unidentified_stop")
        self.stop_event.set()
        if self._main_loop is not None:
            self._main_loop.quit()

    def _on_bus_message(self, bus: Any, message: Any) -> bool:
        """버스 메시지의 로그·소스 복구·종료 처리를 공통 핸들러에 위임한다.

        재시작·종료·통계 콜백을 전달하고 공통 핸들러의 반환값을 유지한다.
        """
        return handle_bus_message(
            cameras=self._cameras,
            source_backoff_until=self._source_backoff_until,
            source_last_error=self._source_last_error,
            source_failure_backoff_sec=self._source_failure_backoff_sec,
            message=message,
            gst_module=Gst,
            monotonic_now=time.monotonic,
            request_pipeline_restart_cb=self._request_pipeline_restart,
            stop_runtime_cb=self._stop_runtime_loop,
            record_stat_cb=self._increment_stat,
            require_process_restart_cb=self._require_process_restart,
        )

    def _require_process_restart(self, reason: str) -> None:
        # 최초 치명적 사유를 유지해 뒤따르는 소스 오류가 원인을 덮지 않게 한다.
        if not getattr(self, "process_restart_reason", ""):
            self.process_restart_reason = reason
            logger.critical("DeepStream 프로세스 재실행 필요: %s", reason)

    def _on_stream_event(self, pad: Any, info: Any, user_data: Any) -> Any:
        """직렬화된 native reset을 다음 출력 프레임보다 먼저 처리한다."""
        event = info.get_event()
        # DeepStream gst-nvevent.h: GST_EVENT_MAKE_TYPE(404, downstream |
        # serialized | sticky | sticky_multi). GObject enum에는 등록되지 않는다.
        if event is None or int(event.type) != ((404 << 8) | 30):
            return Gst.PadProbeReturn.OK
        self._increment_stat("source_stream_reset_events")
        structure = event.get_structure()
        valid, source_id = structure.get_uint("source-id") if structure else (False, 0)
        camera_id = self._pad_to_camera.get(source_id) if valid else None
        if camera_id is None:
            self._increment_stat("source_stream_reset_unidentified")
            logger.warning("DeepStream stream reset 카메라 식별 실패: source_id=%s", source_id)
            return Gst.PadProbeReturn.OK
        self._reset_camera_tracking_state(camera_id)
        logger.info("[%s] native stream reset: 추적·Pose 상태 초기화", camera_id)
        return Gst.PadProbeReturn.OK

    def _on_primary_metrics_probe(self, pad: Any, info: Any, user_data: Any) -> Any:
        """후속 SGIE가 메타를 변경하기 전에 주 추론 여부를 관측한다."""
        try:
            buffer = info.get_buffer()
            if buffer is not None:
                batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(buffer))
                if batch_meta is not None:
                    self._primary_frame_metrics.record_batch(
                        batch_meta,
                        pyds_module=pyds,
                        pad_to_camera=self._pad_to_camera,
                        primary_element=pad.get_parent_element(),
                    )
        except Exception as exc:
            self._increment_stat("primary_metrics_errors")
            logger.debug("Primary FPS 계측 실패: %s", exc)
        return Gst.PadProbeReturn.OK

    def _on_primary_tensor_probe(
        self, pad: Any, info: Any, user_data: Any
    ) -> Any:  # Gst.PadProbeReturn
        """Primary Person/Pose tensor를 tracker/SGIE용 객체 메타로 등록한다."""
        buffer = info.get_buffer()
        if buffer is None:
            return Gst.PadProbeReturn.OK
        batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(buffer))
        if batch_meta is None:
            return Gst.PadProbeReturn.OK
        node = batch_meta.frame_meta_list
        while node is not None:
            try:
                frame_meta = pyds.NvDsFrameMeta.cast(node.data)
                camera_name = self._pad_to_camera.get(frame_meta.source_id, "unknown")
                self._increment_stat("primary_probe_frames")
                injected = self._inject_primary_person_object_meta(
                    batch_meta, frame_meta, camera_name
                )
                self._increment_stat("primary_person_rois", injected)
                if (
                    os.environ.get("DS_CROP_POSE_DIAGNOSTICS", "0") == "1"
                    and int(getattr(self, "_primary_probe_diagnostic_frames", 0)) < 3
                ):
                    self._primary_probe_diagnostic_frames = int(
                        getattr(self, "_primary_probe_diagnostic_frames", 0)
                    ) + 1
                    logger.info(
                        "crop-pose primary diagnostic: frame=%s tensor_meta=%s injected_rois=%s",
                        getattr(frame_meta, "frame_num", None),
                        getattr(frame_meta, "frame_user_meta_list", None) is not None,
                        injected,
                    )
                node = node.next
            except StopIteration:
                break
        return Gst.PadProbeReturn.OK

    def _on_pad_probe(
        self, pad: Any, info: Any, camera_id: str
    ) -> Any:  # Gst.PadProbeReturn
        """배치 메타데이터를 계측하고 카메라별 이벤트 후처리로 전달한다.

        콜백 인자 camera_id 대신 각 프레임의 source_id와 _pad_to_camera로
        카메라를 구분해야 다중 입력 배치의 이벤트가 섞이지 않는다.
        """
        buffer = info.get_buffer()
        if buffer is None:
            return Gst.PadProbeReturn.OK

        batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(buffer))
        if batch_meta is None:
            return Gst.PadProbeReturn.OK

        model_metrics = getattr(self, "_model_inference_metrics", None)
        if model_metrics is not None:
            try:
                model_metrics.record_batch(
                    batch_meta, pyds_module=pyds, pad_to_camera=self._pad_to_camera
                )
            except Exception as exc:
                self._increment_stat("model_metrics_errors")
                logger.debug("GIE 출력 메타 계측 실패: %s", exc)

        previous_frames = self._frames_processed
        # 배치 프레임에서 pose·helmet·object_meta 그룹을 모두 병합·필터링한 뒤 finish_frame 시점에
        # ZoneManager를 프레임당 정확히 1회만 호출해 이중 호출에 의한 진입/이탈 폭주와 인파 카운트 초기화를 막는다.
        frame_zone_inputs: Dict[str, List[DetectionEvent]] = {}
        frame_infer_done: Dict[str, bool] = {}

        def _prepare_frame_with_zones(frame_meta: Any, camera_name: str) -> None:
            frame_zone_inputs[camera_name] = []
            frame_infer_done[camera_name] = bool(getattr(frame_meta, "bInferDone", True))
            self._context_worker.stamp_frame(frame_meta, camera_name)

        def _apply_pipeline_defer_zones(camera_name: str, events: List[DetectionEvent]) -> None:
            filtered = self._apply_existing_event_pipeline(camera_name, events, skip_zones=True)
            if filtered:
                frame_zone_inputs.setdefault(camera_name, []).extend(filtered)

        def _finish_frame_with_zones(frame_meta: Any, camera_name: str) -> None:
            try:
                inputs = frame_zone_inputs.pop(camera_name, [])
                infer_done = frame_infer_done.pop(camera_name, bool(getattr(frame_meta, "bInferDone", True)))
                counts = self._evaluate_frame_zones(camera_name, inputs, infer_done=infer_done)
                self._update_live_zone_counts(camera_name, counts)
            finally:
                self._context_worker.finish_frame(frame_meta, camera_name)

        self._frames_processed, self._tensor_probe_warned = process_batch_frames(
            batch_meta=batch_meta,
            pyds_module=pyds,
            pad_to_camera=self._pad_to_camera,
            frames_processed=self._frames_processed,
            tensor_probe_warned=self._tensor_probe_warned,
            cleanup_interval=1000,
            cleanup_callback=self._cleanup_event_filters,
            emit_tensor_events_for_frame=self._emit_tensor_events,
            object_meta_events_for_frame=self._object_meta_events_from_frame,
            apply_existing_event_pipeline=_apply_pipeline_defer_zones,
            tensor_warn_log=self._log_tensor_probe_waiting,
            prepare_frame=_prepare_frame_with_zones,
            finish_frame=_finish_frame_with_zones,
        )
        if self._frames_processed > previous_frames:
            # 프레임이 실제 처리된 경우만 갱신하며 API 응답/빈 배치로는 갱신하지 않는다.
            self._last_frame_processed_at = time.monotonic()

        return Gst.PadProbeReturn.OK

    def _publish_loop(self) -> None:
        """이벤트 큐를 소비하며 공통 발행 루프의 종료·저장 정책을 적용한다.

        영속 접수를 사용할 때는 큐의 접수 참조를 전달해 저장된 원본을 발행한다.
        """
        logger.info("MQTT 발행 스레드 시작")
        run_publish_loop(
            is_running=lambda: self.running,
            stop_event=self.stop_event,
            event_queue=self.event_queue,
            topic_prefix=self.config.mqtt.topic_prefix,
            mqtt_publish=self._mqtt_publish,
            event_publisher=self.event_publisher,
            increment_stat=self._increment_stat,
            video_ingest=getattr(self, "_video_ingest", None),
        )
        logger.info("MQTT 발행 스레드 종료")

    def print_stats(self) -> None:
        """현재 누적 처리 통계를 로그 한 줄로 출력한다."""
        stats = self.get_stats()
        logger.info(
            "DeepStream stats: frames=%s frame_dropped=%s "
            "events_detected=%s sent=%s filtered=%s event_dropped=%s failed=%s cameras=%s "
            "yolo_postprocess=%s avg_ms=%.3f max_ms=%.3f calls=%s "
            "crop_path=%s/%s/%s/%s/%s/%s",
            stats["frames_processed"],
            stats["frames_dropped"],
            stats["events_detected"],
            stats["events_sent"],
            stats["events_filtered"],
            stats["events_dropped"],
            stats["events_failed"],
            stats["cameras"],
            stats["yolo_postprocess_mode"],
            stats["yolo_postprocess_avg_ms"],
            stats["yolo_postprocess_max_ms"],
            stats["yolo_postprocess_calls"],
            stats.get("primary_probe_frames", 0),
            stats.get("primary_tensor_meta_count", 0),
            stats.get("primary_person_rois", 0),
            stats.get("crop_pose_person_objects", 0),
            stats.get("crop_pose_tensor_meta_count", 0),
            stats.get("crop_pose_results", 0),
        )

    def release_all_cameras(self) -> None:
        """호환 인터페이스용으로 전체 카메라 처리를 중지한다."""
        self.stop()
