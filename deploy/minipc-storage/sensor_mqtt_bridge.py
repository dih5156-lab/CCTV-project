#!/usr/bin/env python3
"""미니PC 단독 관제용 오프라인 paho-mqtt wheel 기반 MQTT → 센서 API 브리지.

자체 소켓 MQTT 구현이나 python-dotenv 없이, 번들에 동봉된 순수 Python 오프라인 wheel
(`vendor/paho_mqtt-2.1.0-py3-none-any.whl`)의 검증된 `paho.mqtt.client`를 사용해
dcaLPWAN(`+/+/up`)·TTS(`v3/#`)·파서(`aiot/sensors/#`) 메시지를 구독하고
로컬 미니PC `http://127.0.0.1:8090/api/v1/sensor-readings`로 전달한다.
"""

from __future__ import annotations

import argparse
import base64
import importlib
import json
import logging
import os
import re
import signal
import stat
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger("minipc-sensor-mqtt")

BUNDLED_PAHO_WHEEL = Path(__file__).resolve().parent / "vendor" / "paho_mqtt-2.1.0-py3-none-any.whl"
_EUI16_RE = re.compile(r"^[0-9a-fA-F]{16}$")
# 로컬 미니PC API 호출 시 환경변수 HTTP_PROXY로 루프백 요청·토큰이 우회 유출되지 않도록 프록시를 비활성화한다.
_DIRECT_HTTP_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

ENV_KEYS = frozenset({
    "MQTT_HOST",
    "MQTT_PORT",
    "MQTT_TOPICS",
    "MQTT_USERNAME",
    "MQTT_PASSWORD",
    "MQTT_CA_FILE",
    "MQTT_CLIENT_ID",
    "MQTT_KEEPALIVE",
    "ARCHIVE_API_URL",
    "ARCHIVE_TOKEN_FILE",
})


def load_paho_mqtt(*, prefer_bundled: bool = False) -> Any:
    """설치된 paho-mqtt 또는 동봉된 오프라인 wheel에서 paho.mqtt.client 모듈을 로드한다."""
    if not prefer_bundled:
        try:
            return importlib.import_module("paho.mqtt.client")
        except ModuleNotFoundError:
            pass

    if not BUNDLED_PAHO_WHEEL.is_file() or BUNDLED_PAHO_WHEEL.is_symlink():
        raise RuntimeError(f"bundled offline paho-mqtt wheel not found: {BUNDLED_PAHO_WHEEL}")

    wheel_str = str(BUNDLED_PAHO_WHEEL)
    if prefer_bundled:
        for mod_name in [k for k in sys.modules if k == "paho" or k.startswith("paho.")]:
            sys.modules.pop(mod_name, None)
    if wheel_str in sys.path:
        sys.path.remove(wheel_str)
    sys.path.insert(0, wheel_str)
    return importlib.import_module("paho.mqtt.client")


def _extract_topic_metadata(topic: str) -> tuple[str | None, str | None, str | None]:
    """토픽 패턴({app_eui}/{dev_eui}/up, v3/.../devices/<id>/up, aiot/sensors/<id>/<table>)에서 식별자를 추출한다."""
    parts = [p for p in topic.strip("/").split("/") if p]
    if len(parts) >= 4 and parts[0] == "v3" and "devices" in parts:
        idx = parts.index("devices")
        if idx + 1 < len(parts):
            dev_id = parts[idx + 1]
            candidate_eui = dev_id[4:] if dev_id.lower().startswith("eui-") else dev_id
            dev_eui = candidate_eui.lower() if _EUI16_RE.fullmatch(candidate_eui) else None
            return dev_id, dev_eui, None
    if len(parts) >= 3 and parts[0] == "aiot" and parts[1] == "sensors":
        dev_id = parts[2]
        dev_eui = dev_id.lower() if _EUI16_RE.fullmatch(dev_id) else None
        return dev_id, dev_eui, (parts[3] if len(parts) >= 4 else None)
    if len(parts) >= 2 and parts[-1] in {"up", "uplink", "telemetry", "reading"}:
        dev_id = parts[-2]
        dev_eui = dev_id.lower() if _EUI16_RE.fullmatch(dev_id) else None
        return dev_id, dev_eui, None
    return None, None, None


def mqtt_message_to_sensor_payload(topic: str, payload_bytes: bytes) -> dict[str, Any]:
    """MQTT 수신 바이트(파싱된 JSON 또는 Raw TLV)를 /api/v1/sensor-readings 요청 본문으로 변환한다."""
    topic_dev, topic_eui, topic_table = _extract_topic_metadata(topic)
    parsed: Any = None
    try:
        parsed = json.loads(payload_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        parsed = None

    if isinstance(parsed, dict):
        result = dict(parsed)
        result.setdefault("mqtt_topic", topic)
        if topic_dev and not any(
            result.get(k) for k in ("device_id", "dev_eui", "devEui", "devEUI", "end_device_ids", "deviceInfo")
        ):
            result["device_id"] = topic_dev
        # dcaLPWAN 업링크에서 토픽({app_eui}/{dev_eui}/up)에만 dev_eui가 있을 때도 원문 추적을 위해 보강한다.
        if topic_eui and not any(result.get(k) for k in ("dev_eui", "devEui", "devEUI")):
            result["dev_eui"] = topic_eui
        if topic_table and not any(result.get(k) for k in ("table", "tableName")):
            result["table"] = topic_table
        return result

    body: dict[str, Any] = {
        "device_id": topic_dev or "mqtt-sensor",
        "table": topic_table,
        "raw_tlv_base64": base64.b64encode(payload_bytes).decode("ascii"),
        "mqtt_topic": topic,
    }
    if topic_eui:
        body["dev_eui"] = topic_eui
    return body


def post_sensor_reading(api_url: str, token: str, payload: dict[str, Any], timeout: float = 5.0) -> dict[str, Any]:
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        api_url,
        data=raw,
        method="POST",
        headers={
            "Content-Type": "application/json; charset=utf-8",
            "Authorization": f"Bearer {token}",
        },
    )
    with _DIRECT_HTTP_OPENER.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _create_paho_client(mqtt: Any, client_id: str) -> Any:
    try:
        return mqtt.Client(
            mqtt.CallbackAPIVersion.VERSION2,
            client_id=client_id,
            protocol=mqtt.MQTTv311,
        )
    except AttributeError:
        return mqtt.Client(client_id=client_id, protocol=mqtt.MQTTv311)


def _reason_code_int(reason_code: Any) -> int:
    val = getattr(reason_code, "value", reason_code)
    try:
        return int(val)
    except (TypeError, ValueError):
        return 1


def resolve_subscription_topics(topics: list[str], username: str = "") -> list[str]:
    """브로커 계정(App EUI/ID)에 맞춰 구독 토픽 필터를 정규화한다.

    The Things Stack / dcaLPWAN 내장 MQTT 서버(예: 192.168.88.33:1883)는 선행 '+' 와일드카드('+/+/up')에
    SUBACK은 성공으로 응답하지만 실제 업링크는 '{app_id}/+/up' 구독에만 전달하므로, 16자리 hex App ID
    계정일 때 '+/+/up'을 '{username}/+/up'으로 치환하고 '{app_id}'/'{username}' 템플릿도 함께 치환한다.
    """
    user = username.strip()
    is_eui_account = bool(user and _EUI16_RE.fullmatch(user))
    resolved: list[str] = []
    for raw in topics:
        topic = raw.strip()
        if not topic:
            continue
        if "{app_id}" in topic or "{username}" in topic:
            if not user:
                continue
            topic = topic.replace("{app_id}", user).replace("{username}", user)
        elif topic == "+/+/up" and is_eui_account:
            topic = f"{user}/+/up"
        if topic not in resolved:
            resolved.append(topic)
    return resolved


def parse_mqtt_usernames(raw_username: str) -> list[str]:
    """쉼표로 구분된 다중 MQTT 앱 계정(예: LAB_MQTT_ID,NS_PARK_MQTT_ID) 목록을 파싱한다."""
    users = [u.strip() for u in raw_username.split(",") if u.strip()]
    return users if users else [""]


def run_mqtt_session(
    *,
    host: str,
    port: int,
    topics: list[str],
    on_message: Callable[[str, bytes], None],
    username: str = "",
    password: str = "",
    ca_file: Path | None = None,
    client_id: str = "minipc-sensor-bridge",
    keepalive: int = 30,
    stop_event: Any = None,
    max_messages: int | None = None,
) -> int:
    """paho-mqtt 클라이언트로 단일 MQTT v3.1.1 세션을 구동하고 QoS 1 수동 ACK로 유실을 방지한다."""
    resolved_topics = resolve_subscription_topics(topics, username)
    if not resolved_topics:
        raise ValueError("at least one subscription topic required")
    mqtt = load_paho_mqtt()
    client = _create_paho_client(mqtt, client_id)
    # 로컬 API 저장 성공 후에만 QoS 1 PUBACK을 보내 일시 장애 시 브로커 메시지가 증발하지 않게 한다.
    has_manual_ack = hasattr(client, "manual_ack_set") and hasattr(client, "ack")
    if has_manual_ack:
        client.manual_ack_set(True)

    if username:
        client.username_pw_set(username, password)
    if ca_file is not None:
        client.tls_set(ca_certs=str(ca_file))

    connected = False
    connect_error: list[RuntimeError] = []
    disconnected = False
    delivered = 0

    def _on_connect(cli: Any, _userdata: Any, _flags: Any, reason_code: Any, *_extra: Any) -> None:
        nonlocal connected
        rc = _reason_code_int(reason_code)
        if rc != 0:
            connect_error.append(RuntimeError(f"MQTT CONNACK rejected (rc={rc})"))
            return
        connected = True
        cli.subscribe([(t, 1) for t in resolved_topics])
        logger.info(
            "MQTT 브로커 연결 완료: %s:%d user=%s topics=%s",
            host,
            port,
            username or "-",
            ",".join(resolved_topics),
        )

    def _on_disconnect(_cli: Any, _userdata: Any, *_args: Any) -> None:
        nonlocal disconnected
        disconnected = True

    def _on_message(cli: Any, _userdata: Any, msg: Any) -> None:
        nonlocal delivered
        try:
            on_message(msg.topic, bytes(msg.payload))
        except Exception as exc:
            logger.warning("센서 메시지 전달 실패 (topic=%s): %s", msg.topic, exc)
            return
        if has_manual_ack and getattr(msg, "qos", 0) >= 1:
            cli.ack(msg.mid, msg.qos)
        delivered += 1

    client.on_connect = _on_connect
    client.on_disconnect = _on_disconnect
    client.on_message = _on_message

    safe_keepalive = max(5, min(int(keepalive), 3600))
    client.connect(host, int(port), keepalive=safe_keepalive)
    try:
        deadline = time.monotonic() + 10.0
        while not connected and not connect_error and not disconnected:
            if stop_event is not None and stop_event.is_set():
                break
            if time.monotonic() >= deadline:
                raise TimeoutError("MQTT CONNACK timeout")
            rc = client.loop(timeout=0.2)
            if rc != mqtt.MQTT_ERR_SUCCESS:
                raise RuntimeError(f"MQTT handshake failed (rc={rc})")
        if connect_error:
            raise connect_error[0]

        while not (stop_event is not None and stop_event.is_set()):
            if max_messages is not None and delivered >= max_messages:
                # 대기 중인 QoS 1 PUBACK 패킷이 소켓으로 완전히 송출되도록 loop_write를 먼저 수행한다.
                client.loop_write()
                break
            if disconnected:
                raise RuntimeError("MQTT broker disconnected")
            rc = client.loop(timeout=0.5)
            if rc != mqtt.MQTT_ERR_SUCCESS:
                if max_messages is not None and delivered >= max_messages:
                    break
                raise RuntimeError(f"MQTT loop error (rc={rc})")
        return delivered
    finally:
        try:
            client.loop_write()
            client.disconnect()
            client.loop_write()
        except Exception:
            pass


def _load_env_file(path: Path) -> dict[str, str]:
    """python-dotenv 없이 0600 소유자 전용 env 파일만 안전하게 파싱한다."""
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("private owned env file (0600) required")
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if "=" not in stripped:
            raise ValueError("invalid env line")
        key, val = stripped.split("=", 1)
        key, val = key.strip(), val.strip().strip('"').strip("'")
        if key not in ENV_KEYS:
            raise ValueError(f"unsupported env key: {key}")
        values[key] = val
    return values


def _read_token_file(path: Path) -> str:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("private owned token file (0600) required")
    token = path.read_text(encoding="ascii").strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{32,256}", token):
        raise ValueError("invalid bearer token")
    return token


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, required=True, help="0600 권한 sensor-mqtt.env 경로")
    args = parser.parse_args(argv)

    env = _load_env_file(args.env_file)
    host = env.get("MQTT_HOST", "").strip()
    port = int(env.get("MQTT_PORT", "1883"))
    topics = [t.strip() for t in env.get("MQTT_TOPICS", "+/+/up,v3/#,aiot/sensors/#").split(",") if t.strip()]
    api_url = env.get("ARCHIVE_API_URL", "http://127.0.0.1:8090/api/v1/sensor-readings").strip()
    token_file = Path(env["ARCHIVE_TOKEN_FILE"])
    ca_file = Path(env["MQTT_CA_FILE"]) if env.get("MQTT_CA_FILE") else None
    keepalive = int(env.get("MQTT_KEEPALIVE", "30"))
    client_id = env.get("MQTT_CLIENT_ID") or f"minipc-sensor-{os.getpid()}"
    if not host or not 1 <= port <= 65535 or not topics:
        raise ValueError("MQTT_HOST, MQTT_PORT, MQTT_TOPICS required")

    token = _read_token_file(token_file)
    stop = threading.Event()

    def _handle_stop(_sig: int, _frame: Any) -> None:
        stop.set()

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    def _forward(topic: str, payload_bytes: bytes) -> None:
        body = mqtt_message_to_sensor_payload(topic, payload_bytes)
        post_sensor_reading(api_url, token, body)

    usernames = parse_mqtt_usernames(env.get("MQTT_USERNAME", ""))
    password = env.get("MQTT_PASSWORD", "")

    def _worker_loop(account_user: str, session_client_id: str) -> None:
        backoff = 1.0
        while not stop.is_set():
            try:
                run_mqtt_session(
                    host=host,
                    port=port,
                    topics=topics,
                    on_message=_forward,
                    username=account_user,
                    password=password,
                    ca_file=ca_file,
                    client_id=session_client_id,
                    keepalive=keepalive,
                    stop_event=stop,
                )
                backoff = 1.0
            except Exception as exc:
                if stop.is_set():
                    break
                logger.warning("MQTT 연결 중단(user=%s, %s) — %.1f초 후 재연결", account_user or "-", exc, backoff)
                stop.wait(backoff)
                backoff = min(backoff * 2.0, 30.0)

    if len(usernames) == 1:
        _worker_loop(usernames[0], client_id)
        return 0

    # 하나의 브로커에 여러 LoRa 앱 계정(예: LAB + NS_PARK)이 격리된 경우 각 계정을 고유 client_id로 병렬 구독한다.
    threads: list[threading.Thread] = []
    for idx, account_user in enumerate(usernames):
        suffix = re.sub(r"[^A-Za-z0-9_-]", "", account_user)[:16] or str(idx)
        t = threading.Thread(
            target=_worker_loop,
            args=(account_user, f"{client_id}-{suffix}"),
            name=f"mqtt-sub-{suffix}",
            daemon=True,
        )
        t.start()
        threads.append(t)

    while not stop.is_set() and any(t.is_alive() for t in threads):
        stop.wait(0.5)
    for t in threads:
        t.join(timeout=2.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
