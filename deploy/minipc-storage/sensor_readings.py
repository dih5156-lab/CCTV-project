"""미니PC 단독 관제용 센서 수신·TLV 파싱·분류·조회 저장소.

외부 DB(PostgreSQL)·EdgeX 없이 표준 라이브러리와 기존 `parser-python/tlv` 디코더만으로
이미 파싱된 JSON과 Raw Base64 TLV 업링크(LoRa/TTS/NsPark)를 모두 수신해
로컬 JSONL에 영속 기록하고 기존 `센서 수신 로그` 화면 스키마로 조회한다.
"""

from __future__ import annotations

import base64
import fcntl
import json
import os
import re
import threading
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from tlv.parser import Parser

KST = timezone(timedelta(hours=9))
MAX_SENSOR_BODY_BYTES = 65536
MAX_LOG_BYTES = 10 * 1024 * 1024  # 10 MiB 상한 초과 시 최신 기록만 남겨 디스크 고갈을 막는다.
TRIM_KEEP_LINES = 20000
MAX_QUERY_LIMIT = 500
_HEX_RE = re.compile(r"^[0-9a-fA-F]{16,}$")

_TLV_PARSER = Parser()


def now_kst_iso() -> str:
    return datetime.now(KST).isoformat(timespec="seconds")


def _as_float(value: Any) -> float | None:
    if value in (None, "") or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if num != num or num in (float("inf"), float("-inf")):
        return None
    return num


def _coerce_timestamp_seconds(primary: Any, fallback: Any = None) -> float:
    for candidate in (primary, fallback):
        if candidate in (None, ""):
            continue
        if isinstance(candidate, (int, float)) and not isinstance(candidate, bool):
            val = float(candidate)
            # 자바스크립트 Date.now() 밀리초 타임스탬프를 초 단위로 정규화한다.
            return val / 1000.0 if val > 1e12 else val
        if isinstance(candidate, str):
            text = candidate.strip()
            if not text:
                continue
            try:
                num = float(text)
                return num / 1000.0 if num > 1e12 else num
            except ValueError:
                pass
            try:
                dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=KST)
                return dt.timestamp()
            except ValueError:
                continue
    return time.time()


def extract_sensor_data(payload: dict[str, Any]) -> dict[str, Any]:
    """지원하는 payload 형식에서 디코딩된 센서 측정값 딕셔너리를 추출한다."""
    for key in ("data", "decoded"):
        value = payload.get(key)
        if isinstance(value, dict):
            return dict(value)
    # 최상위에 온도/습도/기울기 필드가 바로 실려 온 단순 JSON도 수용한다.
    direct_keys = (
        "temperature",
        "temperature_c",
        "temp",
        "humidity",
        "humidity_pct",
        "angle_x",
        "angle_x_deg",
        "angle_y",
        "angle_y_deg",
        "tilt_x",
        "tilt_y",
        "x_angle",
        "y_angle",
        "fire_alarm",
        "event_code",
        "code",
        "battery",
        "battery_level",
        "battery_level_pct",
    )
    direct = {k: payload[k] for k in direct_keys if k in payload and payload[k] is not None}
    return direct


def classify_sensor_payload(payload: dict[str, Any], data: dict[str, Any] | None = None) -> dict[str, str | None]:
    """기존 src/services/sensor_classifier.py와 동일한 기준으로 위험 상태를 판정한다."""
    readings = data if data is not None else extract_sensor_data(payload)
    event_type = str(payload.get("type") or payload.get("event_type") or "").strip()
    severity = str(payload.get("severity") or "").strip().lower()
    if event_type:
        normalized_severity = "warning" if severity == "warn" else (severity or "normal")
        return {
            "status": "alert" if severity in {"critical", "warning", "warn"} else "normal",
            "severity": normalized_severity,
            "event_type": event_type,
            "reason": str(payload.get("reason") or event_type),
        }

    # 기존 sensor_classifier 키와 parser-python TLV 출력 키(*_c, *_deg, fire_alarm)를 모두 수용한다.
    fire_alarm = readings.get("fire_alarm")
    if fire_alarm is True or str(fire_alarm).strip().lower() == "true":
        return {
            "status": "alert",
            "severity": "critical",
            "event_type": "fire_alarm",
            "reason": "fire_alarm=true",
        }

    temperature = None
    for key in ("temperature", "temperature_c", "temp"):
        if key in readings and readings[key] not in (None, ""):
            temperature = _as_float(readings[key])
            if temperature is not None:
                break
    angle_x = abs(
        _as_float(
            readings.get("angle_x")
            if "angle_x" in readings
            else (readings.get("angle_x_deg") or readings.get("tilt_x") or readings.get("x_angle"))
        )
        or 0.0
    )
    angle_y = abs(
        _as_float(
            readings.get("angle_y")
            if "angle_y" in readings
            else (readings.get("angle_y_deg") or readings.get("tilt_y") or readings.get("y_angle"))
        )
        or 0.0
    )
    event_code = _as_float(readings.get("event_code") if "event_code" in readings else readings.get("code"))

    if temperature is not None and temperature >= 50.0:
        sev = "critical" if temperature >= 70.0 else "warning"
        threshold = "70" if sev == "critical" else "50"
        return {
            "status": "alert",
            "severity": sev,
            "event_type": "temperature_alert",
            "reason": f"temperature={temperature:g} >= {threshold}",
        }
    if max(angle_x, angle_y) >= 30.0:
        return {
            "status": "alert",
            "severity": "warning",
            "event_type": "tilt_alert",
            "reason": f"tilt={max(angle_x, angle_y):g} >= 30",
        }
    if event_code is not None and event_code != 0:
        return {
            "status": "alert",
            "severity": "warning",
            "event_type": "sensor_event",
            "reason": f"event_code={event_code:g}",
        }
    return {"status": "normal", "severity": "normal", "event_type": None, "reason": None}


def _extract_raw_tlv_bytes(payload: dict[str, Any]) -> bytes | None:
    """LoRa/TTS/NsPark/일반 업링크 JSON에서 Base64 또는 Hex TLV 원시 바이트를 추출한다."""
    candidates: list[Any] = []
    uplink = payload.get("uplink_message")
    if isinstance(uplink, dict):
        candidates.append(uplink.get("frm_payload"))
    for key in ("frm_payload", "payload_base64", "raw_tlv_base64", "raw_payload"):
        candidates.append(payload.get(key))
    # ChirpStack/NsPark 구형 형식은 data 필드에 Base64 문자열이 직접 들어온다.
    if isinstance(payload.get("data"), str):
        candidates.append(payload.get("data"))
    if isinstance(payload.get("payload_hex"), str):
        raw_hex = payload["payload_hex"].strip()
        if _HEX_RE.fullmatch(raw_hex) and len(raw_hex) % 2 == 0:
            return bytes.fromhex(raw_hex)

    for candidate in candidates:
        if not isinstance(candidate, str):
            continue
        text = candidate.strip()
        if not text or len(text) > 16384:
            continue
        try:
            decoded = base64.b64decode(text, validate=True)
        except Exception:
            continue
        if len(decoded) >= 4:
            return decoded
    return None


def _decode_tlv_bytes(buf: bytes, start_index: int | None = None) -> tuple[str | None, dict[str, Any]] | None:
    """기존 parser-python/tlv/parser.py로 LwM2M TLV 바이트를 디코딩한다.

    LoRa 표준 8바이트 헤더(start_index=8)를 우선 시도하고, 실패 시 0바이트 시작도 보조 확인한다.
    """
    indices = [start_index] if isinstance(start_index, int) and start_index >= 0 else [8, 0]
    for idx in indices:
        if len(buf) <= idx:
            continue
        try:
            result = _TLV_PARSER.decode_lwm2m_tlv(buf, idx)
        except Exception:
            continue
        if result is not None and isinstance(result.data, dict):
            cleaned = {k: v for k, v in result.data.items() if k != "tableName"}
            return str(result.table_name or ""), cleaned
    return None


def _extract_identifiers(payload: dict[str, Any]) -> tuple[str | None, str | None]:
    """TTS/NsPark/ChirpStack/단순 JSON의 device_id와 dev_eui를 일관되게 추출한다."""
    device_info = payload.get("device") if isinstance(payload.get("device"), dict) else {}
    end_ids = payload.get("end_device_ids") if isinstance(payload.get("end_device_ids"), dict) else {}
    chirp_info = payload.get("deviceInfo") if isinstance(payload.get("deviceInfo"), dict) else {}

    dev_eui = (
        payload.get("dev_eui")
        or device_info.get("dev_eui")
        or end_ids.get("dev_eui")
        or chirp_info.get("devEui")
        or payload.get("deviceEui")
        or payload.get("devEui")
        or payload.get("devEUI")
    )
    dev_eui_str = str(dev_eui).strip() if dev_eui not in (None, "") else None

    device_id = (
        payload.get("device_id")
        or device_info.get("device_id")
        or end_ids.get("device_id")
        or chirp_info.get("deviceName")
        or device_info.get("camera_id")
        or dev_eui_str
    )
    device_id_str = str(device_id).strip() if device_id not in (None, "") else None
    return device_id_str, dev_eui_str


def decode_incoming_payload(raw_payload: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """수신된 JSON(또는 Raw TLV 업링크)을 표준 센서 payload로 정규화한다."""
    if not isinstance(raw_payload, dict):
        raise ValueError("sensor payload must be a JSON object")
    payload = dict(raw_payload)
    data = extract_sensor_data(payload)
    decoded_from_tlv = False

    if not data:
        raw_bytes = _extract_raw_tlv_bytes(payload)
        if raw_bytes is not None:
            raw_start = payload.get("tlv_start_index")
            start_idx = raw_start if isinstance(raw_start, int) and not isinstance(raw_start, bool) else None
            decoded = _decode_tlv_bytes(raw_bytes, start_idx)
            if decoded is not None:
                table_name, tlv_data = decoded
                decoded_from_tlv = True
                payload["data"] = tlv_data
                if table_name and not payload.get("table"):
                    payload["table"] = table_name

    device_id, dev_eui = _extract_identifiers(payload)
    if device_id and not payload.get("device_id"):
        payload["device_id"] = device_id
    if dev_eui and not payload.get("dev_eui"):
        payload["dev_eui"] = dev_eui
    return payload, decoded_from_tlv


def _normalize_filter_text(value: str | None) -> str | None:
    text = str(value or "").strip().lower()
    return text or None


def _matches_table_filter(current_table: str | None, needle: str | None) -> bool:
    if not needle:
        return True
    current = _normalize_filter_text(current_table)
    if not current:
        return False
    aliases = {current}
    if current.startswith("t"):
        aliases.add(current[1:])
    elif current.isdigit():
        aliases.add(f"t{current}")
    return needle in aliases


class SensorReadingStore:
    """미니PC 로컬 JSONL 기반 센서 수신·분류·조회 저장소."""

    def __init__(self, log_path: Path, device_map_path: Path | None = None) -> None:
        self.log_path = Path(log_path)
        self.device_map_path = Path(device_map_path) if device_map_path else None
        self._lock = threading.Lock()
        self._device_map_mtime: float = -1.0
        self._device_map: dict[str, str] = {}

    def _lookup_device_name(self, device_id: str | None, dev_eui: str | None) -> str | None:
        if self.device_map_path is not None:
            try:
                st = self.device_map_path.stat()
                if st.st_mtime != self._device_map_mtime:
                    raw = json.loads(self.device_map_path.read_text(encoding="utf-8"))
                    entries = raw.get("devices", raw) if isinstance(raw, dict) else raw
                    mapping: dict[str, str] = {}
                    if isinstance(entries, list):
                        for item in entries:
                            if not isinstance(item, dict):
                                continue
                            name = str(item.get("name") or item.get("device_name") or "").strip()
                            if not name:
                                continue
                            for k in ("device_id", "dev_eui", "id"):
                                v = str(item.get(k) or "").strip()
                                if v:
                                    mapping[v] = name
                                    mapping[v.lower()] = name
                    elif isinstance(entries, dict):
                        for k, v in entries.items():
                            name = str(v or "").strip()
                            if k and name:
                                mapping[str(k)] = name
                                mapping[str(k).lower()] = name
                    self._device_map = mapping
                    self._device_map_mtime = st.st_mtime
            except (OSError, ValueError):
                pass
        for value in (device_id, dev_eui):
            if not value:
                continue
            name = self._device_map.get(value) or self._device_map.get(value.lower())
            if name:
                return name
        return None

    def normalize_entry(self, entry: dict[str, Any]) -> dict[str, Any]:
        payload = entry.get("payload") if isinstance(entry.get("payload"), dict) else entry
        if not isinstance(payload, dict):
            payload = {}
        data = extract_sensor_data(payload)
        risk = classify_sensor_payload(payload, data)
        device_id, dev_eui = _extract_identifiers(payload)
        raw_table = (
            payload.get("table")
            or payload.get("tableName")
            or data.get("tableName")
            or payload.get("type")
        )
        table = str(raw_table).strip() if raw_table not in (None, "") else None
        received_at = entry.get("receivedAt") or entry.get("received_at") or payload.get("received_at")
        ts = _coerce_timestamp_seconds(
            payload.get("received_at") or payload.get("timestamp") or payload.get("occurred_at"),
            received_at,
        )
        return {
            "received_at": str(received_at) if received_at else now_kst_iso(),
            "timestamp": ts,
            "device_id": device_id,
            "device_name": self._lookup_device_name(device_id, dev_eui),
            "dev_eui": dev_eui,
            "table": table,
            "data": data,
            "payload": payload,
            "status": risk["status"] or "normal",
            "severity": risk["severity"] or "normal",
            "event_type": risk["event_type"],
            "reason": risk["reason"],
        }

    def record(self, raw_payload: dict[str, Any]) -> dict[str, Any]:
        payload, decoded_from_tlv = decode_incoming_payload(raw_payload)
        entry = {"receivedAt": now_kst_iso(), "payload": payload}
        item = self.normalize_entry(entry)
        line = (json.dumps(entry, ensure_ascii=False) + "\n").encode("utf-8")

        with self._lock:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(self.log_path, os.O_CREAT | os.O_RDWR | os.O_APPEND, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                os.write(fd, line)
                os.fsync(fd)
                size = os.fstat(fd).st_size
                if size > MAX_LOG_BYTES:
                    self._trim_locked(fd)
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)

        return {
            "success": True,
            "data": {
                "accepted": True,
                "device_id": item["device_id"],
                "device_name": item["device_name"],
                "dev_eui": item["dev_eui"],
                "table": item["table"],
                "data": item["data"],
                "status": item["status"],
                "severity": item["severity"],
                "event_type": item["event_type"],
                "reason": item["reason"],
                "decoded_from_tlv": decoded_from_tlv,
                "action_dispatched": False,
            },
            "timestamp": now_kst_iso(),
        }

    def _trim_locked(self, fd: int) -> None:
        # 파일 크기가 상한을 넘으면 최신 TRIM_KEEP_LINES건만 임시 파일로 원자 교체한다.
        os.lseek(fd, 0, os.SEEK_SET)
        with os.fdopen(os.dup(fd), "rb") as fh:
            tail = deque(fh, maxlen=TRIM_KEEP_LINES)
        tmp = self.log_path.with_name(f".{self.log_path.name}.trim-{os.getpid()}")
        tfd = os.open(tmp, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
        try:
            for row in tail:
                os.write(tfd, row)
            os.fsync(tfd)
        finally:
            os.close(tfd)
        os.replace(tmp, self.log_path)

    def query(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        device_id: str | None = None,
        table: str | None = None,
    ) -> dict[str, Any]:
        safe_limit = max(1, min(int(limit), MAX_QUERY_LIMIT))
        safe_offset = max(0, int(offset))
        dev_needle = _normalize_filter_text(device_id)
        table_needle = _normalize_filter_text(table)
        tail_max = max(5000, (safe_limit + safe_offset) * 10)

        lines: list[str] = []
        with self._lock:
            if self.log_path.is_file():
                try:
                    with self.log_path.open("r", encoding="utf-8", errors="replace") as fh:
                        lines = list(deque(fh, maxlen=tail_max))
                except OSError:
                    lines = []

        matched: list[dict[str, Any]] = []
        for raw_line in reversed(lines):
            text = raw_line.strip()
            if not text:
                continue
            try:
                parsed = json.loads(text)
            except ValueError:
                continue
            if not isinstance(parsed, dict):
                continue
            item = self.normalize_entry(parsed)
            if dev_needle:
                candidates = (
                    _normalize_filter_text(item["device_id"]),
                    _normalize_filter_text(item["dev_eui"]),
                    _normalize_filter_text(item["device_name"]),
                )
                if dev_needle not in candidates:
                    continue
            if not _matches_table_filter(item["table"], table_needle):
                continue
            matched.append(item)

        total = len(matched)
        page = matched[safe_offset : safe_offset + safe_limit]
        return {
            "success": True,
            "items": page,
            "total": total,
            "limit": safe_limit,
            "offset": safe_offset,
            "timestamp": now_kst_iso(),
        }
