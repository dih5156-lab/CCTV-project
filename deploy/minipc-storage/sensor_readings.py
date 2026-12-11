"""미니PC 단독 관제용 센서 수신·TLV 파싱·분류·조회 저장소.

외부 DB(PostgreSQL)·EdgeX 없이 표준 라이브러리와 기존 `parser-python/tlv` 디코더만으로
이미 파싱된 JSON과 Raw Base64 TLV 업링크(dcaLPWAN/LoRa/TTS/NsPark)를 모두 수신한다.
미해석 원시 프레임(0x888F 40바이트 고정 프레임 등)도 드롭하지 않고 원문 메타데이터와 함께 보존하며,
별도 잠금 파일(flock)과 크기·보관기한 기반 파일 회전으로 로컬 JSONL을 보호한다.
"""

from __future__ import annotations

import base64
import fcntl
import json
import math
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
MAX_LOG_BYTES = 5 * 1024 * 1024  # 단일 파일 상한 초과 시 번호별 백업(.1..N)으로 회전한다.
MAX_LOG_BACKUPS = 3
DEFAULT_RETENTION_DAYS = 30
MAX_QUERY_LIMIT = 500
_HEX_RE = re.compile(r"^[0-9a-fA-F]{8,}$")

_DIRECT_SENSOR_KEYS = (
    "temperature",
    "temperature_c",
    "temp",
    "humidity",
    "humidity_pct",
    "angle_x",
    "angle_x_deg",
    "angle_y",
    "angle_y_deg",
    "tilt_deg",
    "tilt_x",
    "tilt_y",
    "x_angle",
    "y_angle",
    "acc_x_g",
    "acc_y_g",
    "acc_z_g",
    "acc_x",
    "acc_y",
    "acc_z",
    "gyro_x_dps",
    "gyro_y_dps",
    "gyro_z_dps",
    "co_ppm",
    "co",
    "o2_pct",
    "o2",
    "fire_alarm",
    "event_code",
    "code",
    "battery",
    "battery_level",
    "battery_level_pct",
)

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
    return num if math.isfinite(num) else None


def _as_int(value: Any) -> int | None:
    if value in (None, "") or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        if re.fullmatch(r"[+-]?[0-9]+", text):
            return int(text)
    return None


def _first_float(
    data: dict[str, Any],
    keys: tuple[str, ...],
    *,
    max_abs: float | None = None,
) -> float | None:
    """0.0 측정값이 falsy 처리로 누락되지 않도록 순서대로 첫 유효 실수를 반환한다."""
    for key in keys:
        if key not in data:
            continue
        parsed = _as_float(data.get(key))
        if parsed is None:
            continue
        if max_abs is not None and abs(parsed) > max_abs:
            continue
        return parsed
    return None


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
    # 최상위에 온도/습도/기울기/가속도 필드가 바로 실려 온 단순 JSON도 수용한다.
    return {k: payload[k] for k in _DIRECT_SENSOR_KEYS if k in payload and payload[k] is not None}


def _detect_vibration_risk(readings: dict[str, Any]) -> dict[str, str | None] | None:
    """sensor_detection.py 기준과 동일하게 3축 가속도 벡터 크기의 1g 대비 편차를 판정한다."""
    axes: list[float] = []
    for axis in ("x", "y", "z"):
        val = _first_float(readings, (f"acc_{axis}_g", f"acc_{axis}"), max_abs=32.0)
        if val is None:
            return None
        axes.append(val)
    magnitude_g = math.sqrt(sum(v * v for v in axes))
    delta_g = abs(magnitude_g - 1.0)
    if delta_g >= 0.5:
        sev = "critical" if delta_g >= 1.0 else "warning"
        threshold = "1" if sev == "critical" else "0.5"
        return {
            "status": "alert",
            "severity": sev,
            "event_type": "vibration_alert",
            "reason": f"vibration_delta_g={delta_g:.4g} >= {threshold}",
        }
    return None


def classify_sensor_payload(payload: dict[str, Any], data: dict[str, Any] | None = None) -> dict[str, str | None]:
    """src/services/sensor_classifier.py 및 sensor_detection.py와 동일한 기준으로 위험 상태를 판정한다."""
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

    # 기존 tlv/ 파서가 해석하지 못한 프레임(예: 0x888F 40바이트)은 정상으로 위장하지 않고 unparsed로 남긴다.
    if str(payload.get("parse_status") or "").strip().lower() == "unparsed":
        return {
            "status": "unparsed",
            "severity": "normal",
            "event_type": None,
            "reason": str(payload.get("parse_error") or "unparsed_raw_payload"),
        }

    candidates: list[dict[str, str | None]] = []

    fire_alarm = readings.get("fire_alarm")
    if fire_alarm is True or (isinstance(fire_alarm, str) and fire_alarm.strip().lower() == "true"):
        candidates.append(
            {
                "status": "alert",
                "severity": "critical",
                "event_type": "fire_alarm",
                "reason": "fire_alarm=true",
            }
        )

    # 산업안전보건기준에 관한 규칙 제618조(적정공기: O2 18%~23.5%, CO 30ppm 미만) 및 고용노동부 STEL(CO 200ppm) 기준 적용
    o2_pct = _first_float(readings, ("o2_pct", "o2"))
    if o2_pct is not None and 0.0 <= o2_pct <= 100.0:
        if o2_pct < 18.0:
            candidates.append(
                {"status": "alert", "severity": "critical", "event_type": "o2_alert", "reason": f"o2_pct={o2_pct:g} < 18"}
            )
        elif o2_pct >= 23.5:
            candidates.append(
                {"status": "alert", "severity": "critical", "event_type": "o2_alert", "reason": f"o2_pct={o2_pct:g} >= 23.5"}
            )
        elif o2_pct < 19.5:
            candidates.append(
                {"status": "alert", "severity": "warning", "event_type": "o2_alert", "reason": f"o2_pct={o2_pct:g} < 19.5"}
            )

    co_ppm = _first_float(readings, ("co_ppm", "co"))
    if co_ppm is not None and 0.0 <= co_ppm <= 10000.0 and co_ppm >= 30.0:
        co_sev = "critical" if co_ppm >= 200.0 else "warning"
        co_threshold = "200" if co_sev == "critical" else "30"
        candidates.append(
            {
                "status": "alert",
                "severity": co_sev,
                "event_type": "co_alert",
                "reason": f"co_ppm={co_ppm:g} >= {co_threshold}",
            }
        )

    _ = _first_float(readings, ("humidity", "humidity_pct"))
    temperature = _first_float(readings, ("temperature", "temperature_c", "temp"))
    if temperature is not None and temperature >= 50.0:
        sev = "critical" if temperature >= 70.0 else "warning"
        threshold = "70" if sev == "critical" else "50"
        candidates.append(
            {
                "status": "alert",
                "severity": sev,
                "event_type": "temperature_alert",
                "reason": f"temperature={temperature:g} >= {threshold}",
            }
        )

    angle_x = _first_float(readings, ("angle_x", "angle_x_deg", "tilt_x", "x_angle"), max_abs=180.0)
    angle_y = _first_float(readings, ("angle_y", "angle_y_deg", "tilt_y", "y_angle"), max_abs=180.0)
    tilt_deg = _first_float(readings, ("tilt_deg",), max_abs=180.0)
    if angle_x is not None or angle_y is not None or tilt_deg is not None:
        peak_tilt = max(abs(angle_x or 0.0), abs(angle_y or 0.0), abs(tilt_deg or 0.0))
        if peak_tilt >= 30.0:
            tilt_sev = "critical" if peak_tilt >= 45.0 else "warning"
            tilt_threshold = "45" if tilt_sev == "critical" else "30"
            candidates.append(
                {
                    "status": "alert",
                    "severity": tilt_sev,
                    "event_type": "tilt_alert",
                    "reason": f"tilt={peak_tilt:g} >= {tilt_threshold}",
                }
            )

    vib_risk = _detect_vibration_risk(readings)
    if vib_risk is not None:
        candidates.append(vib_risk)

    event_code = _first_float(readings, ("event_code", "code"))
    if event_code is not None and event_code != 0:
        candidates.append(
            {
                "status": "alert",
                "severity": "warning",
                "event_type": "sensor_event",
                "reason": f"event_code={event_code:g}",
            }
        )

    for candidate in candidates:
        if candidate["severity"] == "critical":
            return candidate
    if candidates:
        return candidates[0]
    return {"status": "normal", "severity": "normal", "event_type": None, "reason": None}


def _extract_raw_tlv_bytes(payload: dict[str, Any]) -> bytes | None:
    """dcaLPWAN/LoRa/TTS/NsPark/일반 업링크 JSON에서 Base64 또는 Hex 원시 바이트를 추출한다."""
    candidates: list[Any] = []
    uplink = payload.get("uplink_message")
    if isinstance(uplink, dict):
        candidates.append(uplink.get("frm_payload"))
    # dcaLPWAN 실물 게이트웨이 업링크는 최상위 payload 필드에 Base64 문자열을 싣는다.
    if isinstance(payload.get("payload"), str):
        candidates.append(payload.get("payload"))
    for key in ("frm_payload", "payload_base64", "raw_tlv_base64", "raw_payload"):
        candidates.append(payload.get(key))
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


def _decode_tlv_bytes(
    buf: bytes, start_index: int | None = None
) -> tuple[tuple[str | None, dict[str, Any]] | None, str | None]:
    """기존 parser-python/tlv/parser.py로 LwM2M TLV 바이트를 디코딩한다.

    실패 시 마지막 파서 오류 사유를 함께 반환해 미해석(unparsed) 로그에 추적 근거를 남긴다.
    """
    indices = [start_index] if isinstance(start_index, int) and start_index >= 0 else [8, 0]
    last_error: str | None = None
    for idx in indices:
        if len(buf) <= idx:
            continue
        try:
            result = _TLV_PARSER.decode_lwm2m_tlv(buf, idx)
        except Exception as exc:
            if last_error is None:
                last_error = str(exc)
            continue
        if result is not None and isinstance(result.data, dict):
            cleaned = {k: v for k, v in result.data.items() if k != "tableName"}
            return (str(result.table_name or ""), cleaned), None
    return None, last_error


def _extract_identifiers(payload: dict[str, Any]) -> tuple[str | None, str | None]:
    """dcaLPWAN/TTS/NsPark/ChirpStack/단순 JSON의 device_id와 dev_eui를 일관되게 추출한다."""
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


def _extract_uplink_counters(payload: dict[str, Any]) -> tuple[int | None, int | None]:
    """업링크 봉투에서 f_port와 f_cnt(0 포함)를 추출한다."""
    uplink_msg = payload.get("uplink_message") if isinstance(payload.get("uplink_message"), dict) else {}
    uplink_meta = payload.get("uplink") if isinstance(payload.get("uplink"), dict) else {}
    device_info = payload.get("device") if isinstance(payload.get("device"), dict) else {}

    f_port = None
    for container in (payload, uplink_msg, uplink_meta, device_info):
        for key in ("f_port", "fPort"):
            parsed = _as_int(container.get(key))
            if parsed is not None:
                f_port = parsed
                break
        if f_port is not None:
            break

    f_cnt = None
    for container in (payload, uplink_msg, uplink_meta, device_info):
        for key in ("f_cnt", "f_cnt_up", "fCnt"):
            parsed = _as_int(container.get(key))
            if parsed is not None:
                f_cnt = parsed
                break
        if f_cnt is not None:
            break

    return f_port, f_cnt


def decode_incoming_payload(raw_payload: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """수신된 JSON(또는 Raw TLV 업링크)을 표준 센서 payload로 정규화한다.

    기존 tlv/에서 해석되지 않는 바이너리 프레임(예: 0x888F 40바이트)은 조용히 버리지 않고
    dev_eui, f_port, f_cnt, raw_hex 원문 메타데이터와 unparsed 상태로 기록한다.
    """
    if not isinstance(raw_payload, dict):
        raise ValueError("sensor payload must be a JSON object")
    payload = dict(raw_payload)
    device_id, dev_eui = _extract_identifiers(payload)
    if device_id and not payload.get("device_id"):
        payload["device_id"] = device_id
    if dev_eui and not payload.get("dev_eui"):
        payload["dev_eui"] = dev_eui

    data = extract_sensor_data(payload)
    decoded_from_tlv = False

    if not data:
        raw_bytes = _extract_raw_tlv_bytes(payload)
        if raw_bytes is not None:
            raw_start = payload.get("tlv_start_index")
            start_idx = raw_start if isinstance(raw_start, int) and not isinstance(raw_start, bool) else None
            decoded, parse_err = _decode_tlv_bytes(raw_bytes, start_idx)
            if decoded is not None:
                table_name, tlv_data = decoded
                decoded_from_tlv = True
                payload["data"] = tlv_data
                if table_name and not payload.get("table"):
                    payload["table"] = table_name
            else:
                f_port, f_cnt = _extract_uplink_counters(payload)
                raw_hex = raw_bytes.hex()
                payload["data"] = {
                    "dev_eui": dev_eui,
                    "f_port": f_port,
                    "f_cnt": f_cnt,
                    "raw_hex": raw_hex,
                }
                payload["parse_status"] = "unparsed"
                payload["parse_error"] = (
                    f"tlv_parse_failed: {parse_err}" if parse_err else "tlv_parse_failed"
                )
                if not payload.get("table"):
                    payload["table"] = "unparsed"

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
    if current.startswith("t") and current[1:].isdigit():
        aliases.add(current[1:])
    elif current.isdigit():
        aliases.add(f"t{current}")
    return needle in aliases


class SensorReadingStore:
    """미니PC 로컬 JSONL 기반 센서 수신·분류·조회 저장소 (별도 flock 잠금 및 크기·기한 회전 적용)."""

    def __init__(
        self,
        log_path: Path,
        device_map_path: Path | None = None,
        *,
        max_bytes: int = MAX_LOG_BYTES,
        backup_count: int = MAX_LOG_BACKUPS,
        retention_days: int = DEFAULT_RETENTION_DAYS,
    ) -> None:
        self.log_path = Path(log_path)
        # 파일 회전(os.replace) 중에도 inode가 바뀌지 않도록 별도 잠금 파일을 사용한다.
        self.lock_path = self.log_path.with_name(f".{self.log_path.name}.lock")
        self.device_map_path = Path(device_map_path) if device_map_path else None
        self.max_bytes = max(256, int(max_bytes))
        self.backup_count = max(0, min(int(backup_count), 20))
        self.retention_days = max(1, int(retention_days))
        self._lock = threading.Lock()
        self._device_map_mtime: float = -1.0
        self._device_map: dict[str, str] = {}

    def _backup_path(self, index: int) -> Path:
        return Path(f"{self.log_path}.{index}")

    def _prune_expired_backups_locked(self) -> None:
        cutoff = time.time() - (self.retention_days * 86400)
        for idx in range(1, self.backup_count + 1):
            candidate = self._backup_path(idx)
            try:
                if candidate.is_file() and candidate.stat().st_mtime < cutoff:
                    candidate.unlink(missing_ok=True)
            except OSError:
                continue

    def _rotate_locked(self) -> None:
        """단일 JSONL 크기가 max_bytes를 넘으면 .1..backup_count로 원자 회전해 보관 상한을 지킨다."""
        if self.backup_count <= 0:
            self.log_path.unlink(missing_ok=True)
            return
        oldest = self._backup_path(self.backup_count)
        if oldest.exists():
            oldest.unlink(missing_ok=True)
        for idx in range(self.backup_count - 1, 0, -1):
            src = self._backup_path(idx)
            if src.exists():
                os.replace(src, self._backup_path(idx + 1))
        if self.log_path.exists():
            os.replace(self.log_path, self._backup_path(1))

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
            or ("unparsed" if risk["status"] == "unparsed" else None)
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
            lock_fd = os.open(self.lock_path, os.O_CREAT | os.O_RDWR, 0o600)
            try:
                os.chmod(self.lock_path, 0o600)
                fcntl.flock(lock_fd, fcntl.LOCK_EX)
                self._prune_expired_backups_locked()
                if self.log_path.is_file():
                    current_size = self.log_path.stat().st_size
                    if current_size > 0 and current_size + len(line) > self.max_bytes:
                        self._rotate_locked()
                fd = os.open(self.log_path, os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o600)
                try:
                    os.chmod(self.log_path, 0o600)
                    os.write(fd, line)
                    os.fsync(fd)
                finally:
                    os.close(fd)
            finally:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
                os.close(lock_fd)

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

        newest_first_lines: list[str] = []
        with self._lock:
            if self.log_path.parent.is_dir():
                lock_fd = os.open(self.lock_path, os.O_CREAT | os.O_RDWR, 0o600)
                try:
                    fcntl.flock(lock_fd, fcntl.LOCK_SH)
                    candidates = [
                        self.log_path,
                        *(self._backup_path(i) for i in range(1, self.backup_count + 1)),
                    ]
                    for candidate in candidates:
                        if not candidate.is_file():
                            continue
                        remaining = tail_max - len(newest_first_lines)
                        if remaining <= 0:
                            break
                        try:
                            with candidate.open("r", encoding="utf-8", errors="replace") as fh:
                                chunk = list(deque(fh, maxlen=remaining))
                            newest_first_lines.extend(reversed(chunk))
                        except OSError:
                            continue
                finally:
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
                    os.close(lock_fd)

        matched: list[dict[str, Any]] = []
        for raw_line in newest_first_lines:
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
                candidates_dev = (
                    _normalize_filter_text(item["device_id"]),
                    _normalize_filter_text(item["dev_eui"]),
                    _normalize_filter_text(item["device_name"]),
                )
                if dev_needle not in candidates_dev:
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
