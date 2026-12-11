"""GET/POST /api/v1/sensor-readings - TLV/AIoT 센서 로그 조회와 시연 입력."""

from __future__ import annotations

import asyncio
import fcntl
import json
import logging
import os
from collections import deque
from pathlib import Path
from typing import Any, Optional

import httpx
from fastapi import APIRouter, Body, Depends, Query, Request, status
from pydantic import BaseModel, Field

from ...canonical_event import get_payload_event_id
from ...services.sensor_classifier import (
    classify_sensor_payload as _classify_sensor_payload,
)
from ...services.sensor_classifier import (
    extract_sensor_data as _extract_data,
)
from ...time_utils import coerce_timestamp_seconds, now_kst_iso
from ..dependencies._settings import (
    ACTION_LAYER_URL as _ACTION_LAYER_URL,
)
from ..dependencies._settings import (
    ALERT_API_URL as _ALERT_API_URL,
)
from ..dependencies._settings import (
    INTERNAL_SERVICE_TOKEN as _INTERNAL_TOKEN,
)
from ..dependencies._settings import (
    SENSOR_DEVICE_MAP_PATH as _SENSOR_DEVICE_MAP,
)
from ..dependencies._settings import (
    SENSOR_LOG_PATH as _SENSOR_LOG,
)
from ..dependencies.auth import verify_api_key
from ..dependencies.rate_limit import limiter
from ..schemas.common import BaseResponse, PaginatedResponse, success_response

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/sensor-readings", tags=["sensor-readings"])

_INTERNAL_HEADERS: dict[str, str] = (
    {"X-Internal-Token": _INTERNAL_TOKEN} if _INTERNAL_TOKEN else {}
)

# 요청마다 새 TCP 연결을 만들지 않도록 모듈 레벨 공유 클라이언트를 사용한다.
_shared_sensor_client: httpx.AsyncClient | None = None


def _get_sensor_client() -> httpx.AsyncClient:
    global _shared_sensor_client
    if _shared_sensor_client is None or _shared_sensor_client.is_closed:
        _shared_sensor_client = httpx.AsyncClient(
            timeout=5.0,
            headers=_INTERNAL_HEADERS,
            limits=httpx.Limits(
                max_connections=10,
                max_keepalive_connections=5,
                keepalive_expiry=30.0,
            ),
        )
    return _shared_sensor_client


async def close_sensor_client() -> None:
    """Public API 종료 시 센서 중계 HTTP 클라이언트를 닫는다."""
    global _shared_sensor_client
    if _shared_sensor_client is not None and not _shared_sensor_client.is_closed:
        await _shared_sensor_client.aclose()
    _shared_sensor_client = None


class SensorReadingOut(BaseModel):
    """시연 대시보드에서 보여줄 TLV/센서 로그 1건."""

    received_at: Optional[str] = None
    timestamp: float = 0.0
    device_id: Optional[str] = None
    device_name: Optional[str] = None
    dev_eui: Optional[str] = None
    table: Optional[str] = None
    data: dict[str, Any] = Field(default_factory=dict)
    payload: dict[str, Any] = Field(default_factory=dict)
    status: str = "normal"
    severity: str = "normal"
    event_type: Optional[str] = None
    reason: Optional[str] = None


class SensorReadingAccepted(BaseModel):
    accepted: bool = True
    device_id: Optional[str] = None
    table: Optional[str] = None
    status: str = "normal"
    severity: str = "normal"
    event_type: Optional[str] = None
    action_dispatched: bool = False


def _payload_from_entry(entry: dict[str, Any]) -> dict[str, Any]:
    payload = entry.get("payload", entry)
    return payload if isinstance(payload, dict) else {}


# 장비 이름 매핑은 프로세스 기동 중에 바뀌지 않으므로 한 번만 읽고 캐시한다.
_device_name_map_cache: dict[str, str] | None = None


def _load_device_name_map() -> dict[str, str]:
    """장비 ID/DevEUI를 시연용 표시 이름으로 변환하는 매핑을 읽는다."""
    global _device_name_map_cache
    if _device_name_map_cache is not None:
        return _device_name_map_cache
    if not _SENSOR_DEVICE_MAP.exists():
        _device_name_map_cache = {}
        return _device_name_map_cache
    try:
        raw = json.loads(_SENSOR_DEVICE_MAP.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("센서 장비명 매핑 읽기 실패: %s", exc)
        return {}

    entries = raw.get("devices", raw) if isinstance(raw, dict) else raw
    mapping: dict[str, str] = {}
    if isinstance(entries, list):
        for item in entries:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or item.get("device_name") or "").strip()
            if not name:
                continue
            for key in ("device_id", "dev_eui", "id"):
                value = str(item.get(key) or "").strip()
                if value:
                    mapping[value] = name
                    mapping[value.lower()] = name
    elif isinstance(entries, dict):
        for key, value in entries.items():
            name = str(value or "").strip()
            if key and name:
                mapping[str(key)] = name
                mapping[str(key).lower()] = name
    _device_name_map_cache = mapping
    return mapping


def _lookup_device_name(device_id: Optional[str], dev_eui: Optional[str]) -> Optional[str]:
    mapping = _load_device_name_map()
    for value in (device_id, dev_eui):
        if not value:
            continue
        text = str(value)
        name = mapping.get(text) or mapping.get(text.lower())
        if name:
            return name
    return None


def _payload_device_info(payload: dict[str, Any]) -> dict[str, Any]:
    device_info = payload.get("device")
    return device_info if isinstance(device_info, dict) else {}


def _payload_table(payload: dict[str, Any], data: dict[str, Any]) -> Optional[str]:
    value = (
        payload.get("table")
        or payload.get("tableName")
        or data.get("tableName")
        or payload.get("type")
    )
    return str(value) if value else None


def _payload_dev_eui(payload: dict[str, Any], device_info: dict[str, Any]) -> Optional[str]:
    value = (
        payload.get("dev_eui")
        or device_info.get("dev_eui")
        or payload.get("deviceEui")
        or payload.get("devEui")
    )
    return str(value) if value else None


def _payload_device_id(
    payload: dict[str, Any],
    device_info: dict[str, Any],
    dev_eui: Optional[str],
) -> Optional[str]:
    value = (
        payload.get("device_id")
        or device_info.get("device_id")
        or device_info.get("camera_id")
        or dev_eui
    )
    return str(value) if value else None


def _normalize_entry(entry: dict[str, Any]) -> SensorReadingOut:
    payload = _payload_from_entry(entry)
    data = _extract_data(payload)
    risk = _classify_sensor_payload(payload)
    device_info = _payload_device_info(payload)
    table = _payload_table(payload, data)
    received_at = entry.get("receivedAt") or entry.get("received_at") or payload.get("received_at")
    dev_eui = _payload_dev_eui(payload, device_info)
    device_id = _payload_device_id(payload, device_info, dev_eui)
    return SensorReadingOut(
        received_at=str(received_at) if received_at else None,
        timestamp=coerce_timestamp_seconds(
            payload.get("received_at") or payload.get("timestamp") or payload.get("occurred_at"),
            received_at,
        ),
        device_id=device_id,
        device_name=_lookup_device_name(
            device_id,
            dev_eui,
        ),
        dev_eui=dev_eui,
        table=table,
        data=data,
        payload=payload,
        status=risk["status"] or "normal",
        severity=risk["severity"] or "normal",
        event_type=risk["event_type"],
        reason=risk["reason"],
    )


# sensor_readings.jsonl fallback 저장 시 동시 쓰기 손상과 무제한 비대화를 막기 위한 회전 상한
_MAX_SENSOR_LOG_BYTES = 5 * 1024 * 1024
_MAX_SENSOR_LOG_BACKUPS = 3


def _sensor_lock_path(log_path: Path) -> Path:
    return log_path.with_name(f".{log_path.name}.lock")


def _rotate_sensor_log_locked(log_path: Path) -> None:
    """별도 잠금 파일(LOCK_EX) 보호 아래 sensor_readings.jsonl을 번호별 백업으로 회전한다."""
    oldest = Path(f"{log_path}.{_MAX_SENSOR_LOG_BACKUPS}")
    if oldest.exists():
        oldest.unlink(missing_ok=True)
    for idx in range(_MAX_SENSOR_LOG_BACKUPS - 1, 0, -1):
        src = Path(f"{log_path}.{idx}")
        if src.exists():
            os.replace(src, Path(f"{log_path}.{idx + 1}"))
    if log_path.exists():
        os.replace(log_path, Path(f"{log_path}.1"))


def _append_fallback(payload: dict[str, Any]) -> None:
    """내부 Alert API 중계 실패 시 별도 잠금 파일과 회전 상한을 적용해 로컬 JSONL에 보존한다."""
    try:
        _SENSOR_LOG.parent.mkdir(parents=True, exist_ok=True)
        entry = {"receivedAt": now_kst_iso(), "payload": payload}
        raw_line = (json.dumps(entry, ensure_ascii=False) + "\n").encode("utf-8")
        lock_fd = os.open(_sensor_lock_path(_SENSOR_LOG), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            if _SENSOR_LOG.is_file() and _SENSOR_LOG.stat().st_size + len(raw_line) > _MAX_SENSOR_LOG_BYTES:
                _rotate_sensor_log_locked(_SENSOR_LOG)
            fd = os.open(_SENSOR_LOG, os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o600)
            try:
                os.chmod(_SENSOR_LOG, 0o600)
                os.write(fd, raw_line)
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)
    except OSError as exc:
        logger.error("센서 로그 fallback 저장 실패: %s", exc)


def _normalize_filter_text(value: Optional[str]) -> Optional[str]:
    text = str(value or "").strip().lower()
    return text or None


def _matches_device_filter(item: SensorReadingOut, device_id: Optional[str]) -> bool:
    needle = _normalize_filter_text(device_id)
    if not needle:
        return True
    candidates = [
        _normalize_filter_text(item.device_id),
        _normalize_filter_text(item.dev_eui),
        _normalize_filter_text(item.device_name),
    ]
    return any(candidate == needle for candidate in candidates if candidate)


def _matches_table_filter(item: SensorReadingOut, table: Optional[str]) -> bool:
    needle = _normalize_filter_text(table)
    if not needle:
        return True
    current = _normalize_filter_text(item.table)
    if not current:
        return False
    table_aliases = {current}
    if current.startswith("t"):
        table_aliases.add(current[1:])
    elif current.isdigit():
        table_aliases.add(f"t{current}")
    return needle in table_aliases


def _read_sensor_log(
    limit: int,
    offset: int,
    device_id: Optional[str],
    table: Optional[str],
) -> tuple[list[SensorReadingOut], int]:
    """회전 직후에도 최근 로그가 끊기지 않도록 공유 잠금 아래 최신 파일과 회전 백업을 함께 읽는다."""
    _TAIL_MAX = max(5000, (limit + offset) * 10)
    newest_first_lines: list[str] = []
    lock_fd: Optional[int] = None
    try:
        if _SENSOR_LOG.parent.is_dir():
            lock_fd = os.open(_sensor_lock_path(_SENSOR_LOG), os.O_CREAT | os.O_RDWR, 0o600)
            fcntl.flock(lock_fd, fcntl.LOCK_SH)
        candidates = [_SENSOR_LOG, *(Path(f"{_SENSOR_LOG}.{i}") for i in range(1, _MAX_SENSOR_LOG_BACKUPS + 1))]
        for candidate in candidates:
            if not candidate.is_file():
                continue
            remaining = _TAIL_MAX - len(newest_first_lines)
            if remaining <= 0:
                break
            with candidate.open("r", encoding="utf-8", errors="replace") as fh:
                chunk = list(deque(fh, maxlen=remaining))
            newest_first_lines.extend(reversed(chunk))
    except OSError as exc:
        logger.error("센서 로그 읽기 실패: %s", exc)
        return [], 0
    finally:
        if lock_fd is not None:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
            finally:
                os.close(lock_fd)

    items: list[SensorReadingOut] = []
    for raw_line in newest_first_lines:
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        try:
            item = _normalize_entry(json.loads(raw_line))
        except json.JSONDecodeError:
            continue
        if not _matches_device_filter(item, device_id):
            continue
        if not _matches_table_filter(item, table):
            continue
        items.append(item)
    return items, len(items)


@router.get(
    "",
    response_model=PaginatedResponse[SensorReadingOut],
    summary="TLV/센서 수신 로그 조회",
    description="cctv-alert-api가 저장한 sensor_readings.jsonl을 최신순으로 반환합니다.",
)
@limiter.limit("60/minute")
async def list_sensor_readings(
    request: Request,
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    device_id: Optional[str] = Query(default=None),
    table: Optional[str] = Query(default=None),
    _: None = Depends(verify_api_key),
) -> PaginatedResponse[SensorReadingOut]:
    if not _SENSOR_LOG.exists():
        return PaginatedResponse(items=[], total=0, limit=limit, offset=offset)

    items, total = await asyncio.to_thread(
        _read_sensor_log,
        limit,
        offset,
        device_id,
        table,
    )
    return PaginatedResponse(items=items[offset : offset + limit], total=total, limit=limit, offset=offset)


@router.post(
    "",
    response_model=BaseResponse[SensorReadingAccepted],
    status_code=status.HTTP_202_ACCEPTED,
    summary="TLV/센서 로그 시연 입력",
    description="시연용 센서 payload를 내부 cctv-alert-api의 /api/sensor-readings로 중계합니다.",
)
@limiter.limit("30/minute")
async def receive_sensor_reading(
    request: Request,
    payload: dict[str, Any] = Body(...),
    _: None = Depends(verify_api_key),
) -> BaseResponse[SensorReadingAccepted]:
    client = _get_sensor_client()
    target = f"{_ALERT_API_URL.rstrip('/')}/api/sensor-readings"
    try:
        response = await client.post(target, json=payload)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        logger.warning("내부 sensor reading 중계 실패 (%s) -> fallback 저장", exc)
        _append_fallback(payload)

    data = _extract_data(payload)
    risk = _classify_sensor_payload(payload)
    action_dispatched = False
    if risk["status"] == "alert" and risk["event_type"]:
        device_id = payload.get("device_id") or payload.get("dev_eui") or "sensor"
        action_payload = {
            "camera_id": str(device_id),
            "type": risk["event_type"],
            "severity": risk["severity"] or "warning",
            "confidence": 1.0,
            "metadata": {
                "source": "sensor_readings",
                "table": payload.get("table") or payload.get("tableName") or data.get("tableName"),
                "reason": risk["reason"],
                "data": data,
            },
        }
        # 현재 시각으로 ID/기한을 새로 만들지 않는다. 원본 ID·시각 모두 없으면 영속 REST가 거부한다.
        timestamp = coerce_timestamp_seconds(payload.get("occurred_at") or payload.get("timestamp") or payload.get("received_at"))
        if timestamp > 0:
            action_payload["timestamp"] = timestamp
        event_id = payload.get("event_id")
        if isinstance(event_id, str) and event_id.strip():
            action_payload["event_id"] = event_id
        elif timestamp > 0:
            action_payload["event_id"] = get_payload_event_id(action_payload)
        action_target = f"{_ACTION_LAYER_URL.rstrip('/')}/events"
        try:
            action_response = await client.post(action_target, json=action_payload)
            action_dispatched = action_response.status_code in (200, 202)
            if not action_dispatched:
                logger.warning("센서 위험 이벤트 action layer 전달 실패 (status=%s)", action_response.status_code)
        except httpx.HTTPError as exc:
            logger.warning("센서 위험 이벤트 action layer 전달 실패 (%s)", exc)

    return success_response(
        SensorReadingAccepted(
            accepted=True,
            device_id=payload.get("device_id") or payload.get("dev_eui"),
            table=payload.get("table") or payload.get("tableName") or data.get("tableName"),
            status=risk["status"] or "normal",
            severity=risk["severity"] or "normal",
            event_type=risk["event_type"],
            action_dispatched=action_dispatched,
        )
    )
