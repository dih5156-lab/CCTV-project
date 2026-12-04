"""감지 이벤트 추적 및 누적 필터링 공통 헬퍼 모듈."""

import logging
import math
import time
from collections import deque
from numbers import Real
from threading import Lock
from typing import Dict, Iterable, List, Optional, Set, Tuple

from ..utils.geometry import calculate_iou
from .events import DetectionEvent

logger = logging.getLogger(__name__)

_DIRECTION_HISTORY_SIZE = 5       # 방향 계산에 사용하는 최대 프레임 수
_DIRECTION_SPEED_THRESHOLD = 2.0  # px/frame 이하이면 「정지」로 판단

__all__ = ["TrackManager", "CumulativeViolationFilter"]


def _float_or_default(value: object, default: float) -> float:
    if isinstance(value, Real):
        parsed = float(value)
        if math.isfinite(parsed):
            return parsed
    return default


def _int_or_default(value: object, default: int) -> int:
    if isinstance(value, Real):
        return int(float(value))
    return default


class TrackManager:
    """IOU 기반 중복 제거를 위한 스레드 안전 추적 레지스트리."""

    def __init__(
        self,
        track_timeout: float = 0.5,
        track_iou_threshold: float = 0.5,
        min_track_frames: int = 2,
        max_missed_frames: int = 1,
    ) -> None:
        self.track_timeout = _float_or_default(track_timeout, 0.5)
        self.track_iou_threshold = _float_or_default(track_iou_threshold, 0.5)
        self.min_track_frames = _int_or_default(min_track_frames, 2)
        self.max_missed_frames = max(0, _int_or_default(max_missed_frames, 1))
        self._tracks: Dict[str, Dict[int, Tuple[float, DetectionEvent, int, int]]] = {}
        # (camera_id, object_id) → deque of (timestamp, cx, cy)
        self._pos_history: Dict[str, Dict[int, deque]] = {}
        self._lock = Lock()

    def update(self, camera_id: str, events: List[DetectionEvent]) -> Tuple[List[DetectionEvent], Set[int]]:
        """카메라의 활성 트랙을 갱신하고 만료되거나 중복된 ID를 제거한다."""
        filtered: List[DetectionEvent] = []
        removed_ids: Set[int] = set()
        now = time.time()

        with self._lock:
            tracks = self._tracks.setdefault(camera_id, {})
            current_ids = set()

            for event in events:
                if event.object_id is None:
                    filtered.append(event)
                    continue

                track_id = event.object_id
                current_ids.add(track_id)
                _, _, existing_count, _ = tracks.get(track_id, (now, event, 0, 0))
                frame_count = existing_count + 1

                duplicates: List[int] = []
                for existing_id, (_, existing_event, _, _) in list(tracks.items()):
                    if existing_id == track_id or existing_event.event_type != event.event_type:
                        continue
                    if calculate_iou(event, existing_event) > self.track_iou_threshold:
                        duplicates.append(existing_id)

                for old_id in duplicates:
                    tracks.pop(old_id, None)
                    removed_ids.add(old_id)
                    self._pos_history.get(camera_id, {}).pop(old_id, None)

                tracks[track_id] = (now, event, frame_count, 0)

                # 위치 히스토리 갱신 및 이동 방향 enrichment
                cx = event.x + event.width // 2
                cy = event.y + event.height // 2
                cam_hist = self._pos_history.setdefault(camera_id, {})
                if track_id not in cam_hist:
                    cam_hist[track_id] = deque(maxlen=_DIRECTION_HISTORY_SIZE)
                cam_hist[track_id].append((now, cx, cy))
                if len(cam_hist[track_id]) >= 2:
                    direction, speed = self._calc_direction(cam_hist[track_id])
                    if event.metadata is None:
                        event.metadata = {}
                    event.metadata["direction"] = direction
                    event.metadata["direction_speed_px"] = speed

                filtered.append(event)

            expired: List[int] = []
            for track_id, (last_seen, event, frame_count, missed_count) in list(tracks.items()):
                if track_id in current_ids:
                    continue
                next_missed_count = missed_count + 1
                if (
                    now - last_seen > self.track_timeout
                    or next_missed_count > self.max_missed_frames
                ):
                    expired.append(track_id)
                    continue
                tracks[track_id] = (last_seen, event, frame_count, next_missed_count)

            for track_id in expired:
                tracks.pop(track_id, None)
                removed_ids.add(track_id)
                self._pos_history.get(camera_id, {}).pop(track_id, None)

        return filtered, removed_ids

    def get_frame_count(self, camera_id: str, object_id: int) -> int:
        with self._lock:
            camera_tracks = self._tracks.get(camera_id, {})
            track_info = camera_tracks.get(object_id)
            return track_info[2] if track_info else 0

    def get_direction(self, camera_id: str, object_id: int) -> Tuple[str, float]:
        """(방향 레이블, 속도 px/frame) 반환. 히스토리 부족 시 ('stationary', 0.0)."""
        with self._lock:
            hist = self._pos_history.get(camera_id, {}).get(object_id)
            if not hist or len(hist) < 2:
                return "stationary", 0.0
            return self._calc_direction(hist)

    @staticmethod
    def _calc_direction(hist: deque) -> Tuple[str, float]:
        """deque[(ts, cx, cy)] 에서 방향과 속도를 계산한다."""
        points = list(hist)
        x0, y0 = points[0][1], points[0][2]
        x1, y1 = points[-1][1], points[-1][2]
        dx = x1 - x0
        dy = y1 - y0
        n = len(points) - 1
        speed = round(math.hypot(dx, dy) / n, 2)
        if speed < _DIRECTION_SPEED_THRESHOLD:
            return "stationary", speed
        if abs(dx) >= abs(dy):
            return ("right" if dx > 0 else "left"), speed
        return ("down" if dy > 0 else "up"), speed

    def remove_camera(self, camera_id: str) -> None:
        with self._lock:
            self._tracks.pop(camera_id, None)
            self._pos_history.pop(camera_id, None)


class CumulativeViolationFilter:
    """산발적 위반 이벤트를 억제하는 슬라이딩 윈도우 필터."""

    def __init__(
        self,
        history_max_size: int,
        violation_threshold: int,
        violation_types: Optional[Set[str]] = None,
        enabled: bool = True,
    ) -> None:
        self.history_max_size = history_max_size
        self.violation_threshold = violation_threshold
        self.violation_types: Set[str] = (
            violation_types if violation_types is not None else {"head", "fall_detected"}
        )
        self.enabled = enabled
        self._history: Dict[Tuple[str, int, str], deque] = {}
        self._last_seen: Dict[Tuple[str, int, str], float] = {}
        self._last_frame: Dict[Tuple[str, int, str], Tuple[int, int, int]] = {}
        self._history_timeout: Optional[float] = None
        self._lock = Lock()

    def filter(self, camera_id: str, events: List[DetectionEvent]) -> List[DetectionEvent]:
        if not self.enabled or not events:
            return events

        filtered: List[DetectionEvent] = []
        observations: Dict[int, List[DetectionEvent]] = {}
        for event in events:
            if event.object_id is not None:
                observations.setdefault(event.object_id, []).append(event)
        violation_summary: Dict[Tuple[str, int, str], Tuple[int, int]] = {}
        now = time.time()

        with self._lock:
            for object_id, observed_events in observations.items():
                kinds = {event.event_type.value for event in observed_events}
                for violation_type in self.violation_types:
                    # PERSON/tracker 콜백은 안전모 미추론이다. HELMET만 HEAD의 음성 관측이다.
                    if violation_type == "head":
                        relevant = [event for event in observed_events
                                    if event.event_type.value in {"head", "helmet"}]
                        if not relevant:
                            continue
                        positive = "head" in kinds and "helmet" not in kinds
                    else:
                        relevant = observed_events
                        positive = violation_type in kinds
                    key = self._history_key(camera_id, object_id, violation_type)
                    frame = self._frame_key(relevant[0])
                    previous_frame = self._last_frame.get(key)
                    if self._history_timeout is not None and (
                        now - self._last_seen.get(key, now) > self._history_timeout
                    ):
                        self._history.pop(key, None)
                        self._last_frame.pop(key, None)
                        previous_frame = None
                    history = self._history.setdefault(key, deque(maxlen=self.history_max_size))
                    if frame is not None and previous_frame is not None:
                        if frame[0] == previous_frame[0] and frame[1] < previous_frame[1]:
                            continue
                        if frame[:2] == previous_frame[:2] and frame[2] <= previous_frame[2]:
                            # 같은 프레임은 한 번만 센다. 뒤늦은 HELMET은 음성으로 합친다.
                            if frame == previous_frame and history:
                                history[-1] = history[-1] and positive
                            continue
                        if frame[:2] != previous_frame[:2]:
                            history.clear()
                    history.append(positive)
                    self._last_seen[key] = now
                    if frame is None:
                        self._last_frame.pop(key, None)
                    else:
                        self._last_frame[key] = frame
                    if positive:
                        violation_summary[key] = (sum(history), len(history))

        emitted_keys = set()
        for event in events:
            if event.event_type.value not in self.violation_types or event.object_id is None:
                filtered.append(event)
                continue

            key = self._history_key(camera_id, event.object_id, event.event_type.value)
            violation_count, history_size = violation_summary.get(key, (0, 0))
            if violation_count >= self.violation_threshold and key not in emitted_keys:
                filtered.append(event)
                emitted_keys.add(key)
                logger.info(
                    "[%s] 객체 %s: 누적 판정 결과 위반 (%s/%s) -> %s",
                    camera_id,
                    event.object_id,
                    violation_count,
                    history_size,
                    event.event_type.value,
                )
            else:
                logger.debug(
                    "[%s] 객체 %s: 누적 판정 진행 중 (%s/%s) - 아직 경고 아님",
                    camera_id,
                    event.object_id,
                    violation_count,
                    history_size,
                )

        return filtered

    def purge(self, camera_id: str, object_ids: Optional[Iterable[int]] = None) -> int:
        with self._lock:
            keys = self._keys_for_purge(camera_id, object_ids)
            if not keys:
                return 0

            for key in keys:
                self._history.pop(key, None)
                self._last_seen.pop(key, None)
                self._last_frame.pop(key, None)

        return len(keys)

    def cleanup(self, timeout_seconds: float) -> int:
        cutoff = time.time() - timeout_seconds
        removed = 0
        with self._lock:
            # 기존 cleanup 주기 사이에도 긴 미추론 이후 첫 관측에 오래된 이력을 더하지 않는다.
            self._history_timeout = timeout_seconds
            for key, last_seen in list(self._last_seen.items()):
                if last_seen < cutoff:
                    self._last_seen.pop(key, None)
                    self._history.pop(key, None)
                    self._last_frame.pop(key, None)
                    removed += 1
        return removed

    def history_size(self) -> int:
        with self._lock:
            return len(self._history)

    @staticmethod
    def _history_key(camera_id: str, object_id: int, violation_type: str) -> Tuple[str, int, str]:
        return camera_id, object_id, violation_type

    @staticmethod
    def _frame_key(event: DetectionEvent) -> Optional[Tuple[int, int, int]]:
        identity = (event.metadata or {}).get("frame_identity")
        if not isinstance(identity, dict):
            return None
        values = tuple(identity.get(name) for name in ("source_id", "generation", "frame_token"))
        if any(type(value) is not int or value < 0 for value in values):
            return None
        return values

    def _keys_for_purge(
        self,
        camera_id: str,
        object_ids: Optional[Iterable[int]],
    ) -> List[Tuple[str, int, str]]:
        if object_ids is None:
            return [key for key in list(self._history.keys()) if key[0] == camera_id]

        obj_set = {obj_id for obj_id in object_ids if obj_id is not None}
        if not obj_set:
            return []
        return [
            key
            for key in list(self._history.keys())
            if key[0] == camera_id and key[1] in obj_set
        ]
