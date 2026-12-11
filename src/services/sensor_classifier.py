"""센서 payload 분류 보조 함수.

Public API와 센서 브리지에서 공통으로 쓰기 쉬운 순수 함수만 둔다.
parser-python TLV 출력 키(*_c, *_pct, *_deg, *_g)와 sensor_detection.py 임계치를 함께 정합화한다.
"""

from __future__ import annotations

from math import isfinite, sqrt
from typing import Any, Optional

# 최상위에 측정값이 평탄하게 실린 JSON 입력도 수용하기 위한 허용 키 목록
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


def as_float(value: Any) -> Optional[float]:
    """입력값을 유한 실수로 변환하고, bool·NaN·Inf·빈 값은 None을 반환한다."""
    if value in (None, "") or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if isfinite(number) else None


def _first_float(
    data: dict[str, Any],
    keys: tuple[str, ...],
    *,
    max_abs: Optional[float] = None,
) -> Optional[float]:
    """0.0을 누락으로 오인하지 않도록 첫 번째 유효 실수 필드를 순서대로 조회한다."""
    for key in keys:
        if key not in data:
            continue
        parsed = as_float(data.get(key))
        if parsed is None:
            continue
        if max_abs is not None and abs(parsed) > max_abs:
            continue
        return parsed
    return None


def extract_sensor_data(payload: dict[str, Any]) -> dict[str, Any]:
    """지원하는 payload 형식에서 디코딩된 센서 데이터를 추출한다."""
    data = payload.get("data")
    if isinstance(data, dict):
        return data
    decoded = payload.get("decoded")
    if isinstance(decoded, dict):
        return decoded
    return {
        key: payload[key]
        for key in _DIRECT_SENSOR_KEYS
        if key in payload and payload[key] is not None
    }


def _risk(
    status: str,
    severity: str,
    event_type: Optional[str],
    reason: Optional[str],
) -> dict[str, Optional[str]]:
    return {
        "status": status,
        "severity": severity,
        "event_type": event_type,
        "reason": reason,
    }


def _detect_vibration_risk(data: dict[str, Any]) -> Optional[dict[str, Optional[str]]]:
    """sensor_detection.py 기준과 동일하게 3축 가속도 벡터 크기의 1g 대비 편차를 판정한다.

    3축 중 하나라도 없거나 비정상 범위(|acc| > 32g)면 오탐 방지를 위해 판정하지 않는다.
    """
    axes: list[float] = []
    for axis in ("x", "y", "z"):
        val = _first_float(data, (f"acc_{axis}_g", f"acc_{axis}"), max_abs=32.0)
        if val is None:
            return None
        axes.append(val)
    magnitude_g = sqrt(sum(v * v for v in axes))
    delta_g = abs(magnitude_g - 1.0)
    if delta_g >= 0.5:
        severity = "critical" if delta_g >= 1.0 else "warning"
        threshold = "1" if severity == "critical" else "0.5"
        return _risk(
            "alert",
            severity,
            "vibration_alert",
            f"vibration_delta_g={delta_g:.4g} >= {threshold}",
        )
    return None


def classify_sensor_payload(payload: dict[str, Any]) -> dict[str, Optional[str]]:
    """TLV·AIoT 센서 값을 대시보드와 Action Layer용 위험 상태로 정규화한다."""
    data = extract_sensor_data(payload)
    event_type = str(payload.get("type") or payload.get("event_type") or "").strip()
    severity = str(payload.get("severity") or "").strip().lower()
    if event_type:
        normalized_severity = "warning" if severity == "warn" else (severity or "normal")
        return _risk(
            "alert" if severity in {"critical", "warning", "warn"} else "normal",
            normalized_severity,
            event_type,
            str(payload.get("reason") or event_type),
        )

    # 미해석 원시 프레임(예: 0x888F 40바이트 고정 포맷)은 정상으로 위장하지 않고 unparsed로 구분한다.
    if str(payload.get("parse_status") or "").strip().lower() == "unparsed":
        return _risk(
            "unparsed",
            "normal",
            None,
            str(payload.get("parse_error") or "unparsed_raw_payload"),
        )

    candidates: list[dict[str, Optional[str]]] = []

    fire_alarm = data.get("fire_alarm")
    if fire_alarm is True or (isinstance(fire_alarm, str) and fire_alarm.strip().lower() == "true"):
        candidates.append(_risk("alert", "critical", "fire_alarm", "fire_alarm=true"))

    # 산업안전보건기준에 관한 규칙 제618조(적정공기: O2 18% 이상 23.5% 미만, CO 30ppm 미만) 및
    # 고용노동부 노출기준(CO STEL 200ppm)·KOSHA/OSHA 산소 주의선(19.5%)을 적용한다.
    o2_pct = _first_float(data, ("o2_pct", "o2"))
    if o2_pct is not None and 0.0 <= o2_pct <= 100.0:
        if o2_pct < 18.0:
            candidates.append(_risk("alert", "critical", "o2_alert", f"o2_pct={o2_pct:g} < 18"))
        elif o2_pct >= 23.5:
            candidates.append(_risk("alert", "critical", "o2_alert", f"o2_pct={o2_pct:g} >= 23.5"))
        elif o2_pct < 19.5:
            candidates.append(_risk("alert", "warning", "o2_alert", f"o2_pct={o2_pct:g} < 19.5"))

    co_ppm = _first_float(data, ("co_ppm", "co"))
    if co_ppm is not None and 0.0 <= co_ppm <= 10000.0 and co_ppm >= 30.0:
        co_sev = "critical" if co_ppm >= 200.0 else "warning"
        co_threshold = "200" if co_sev == "critical" else "30"
        candidates.append(
            _risk("alert", co_sev, "co_alert", f"co_ppm={co_ppm:g} >= {co_threshold}")
        )

    # parser-python TLV 키(temperature_c, humidity_pct, angle_*_deg, tilt_deg)와 기존 키를 모두 지원한다.
    _ = _first_float(data, ("humidity", "humidity_pct"))
    temperature = _first_float(data, ("temperature", "temperature_c", "temp"))
    if temperature is not None and temperature >= 50.0:
        temp_sev = "critical" if temperature >= 70.0 else "warning"
        threshold = "70" if temp_sev == "critical" else "50"
        candidates.append(
            _risk(
                "alert",
                temp_sev,
                "temperature_alert",
                f"temperature={temperature:g} >= {threshold}",
            )
        )

    angle_x = _first_float(data, ("angle_x", "angle_x_deg", "tilt_x", "x_angle"), max_abs=180.0)
    angle_y = _first_float(data, ("angle_y", "angle_y_deg", "tilt_y", "y_angle"), max_abs=180.0)
    tilt_deg = _first_float(data, ("tilt_deg",), max_abs=180.0)
    if angle_x is not None or angle_y is not None or tilt_deg is not None:
        peak_tilt = max(abs(angle_x or 0.0), abs(angle_y or 0.0), abs(tilt_deg or 0.0))
        if peak_tilt >= 30.0:
            tilt_sev = "critical" if peak_tilt >= 45.0 else "warning"
            tilt_threshold = "45" if tilt_sev == "critical" else "30"
            candidates.append(
                _risk(
                    "alert",
                    tilt_sev,
                    "tilt_alert",
                    f"tilt={peak_tilt:g} >= {tilt_threshold}",
                )
            )

    vib_risk = _detect_vibration_risk(data)
    if vib_risk is not None:
        candidates.append(vib_risk)

    event_code = _first_float(data, ("event_code", "code"))
    if event_code is not None and event_code != 0:
        candidates.append(
            _risk("alert", "warning", "sensor_event", f"event_code={event_code:g}")
        )

    # 복합 패킷(t34957/t34958)에서 warning 항목이 critical 항목을 가리지 않도록 최고 위험도를 우선 반환한다.
    for candidate in candidates:
        if candidate["severity"] == "critical":
            return candidate
    if candidates:
        return candidates[0]
    return _risk("normal", "normal", None, None)
