#!/usr/bin/env python3
"""미니PC 단독 관제용 무의존(표준 라이브러리 전용) MQTT v3.1.1 → 센서 API 브리지.

오프라인 현장 미니PC에 paho-mqtt를 별도 설치하지 않고도 백엔드 Docker 또는 로컬 MQTT 브로커에서
발행되는 센서 메시지(파싱된 JSON 또는 Raw Base64/바이너리 TLV)를 구독해
로컬 미니PC `http://127.0.0.1:8090/api/v1/sensor-readings`로 전달한다.
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import re
import select
import signal
import socket
import ssl
import stat
import struct
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger("minipc-sensor-mqtt")

MAX_PACKET_BYTES = 131072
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


def _encode_remaining_length(length: int) -> bytes:
    out = bytearray()
    n = length
    while True:
        byte = n % 128
        n //= 128
        if n > 0:
            byte |= 0x80
        out.append(byte)
        if n == 0:
            break
    return bytes(out)


def _encode_utf8(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("!H", len(raw)) + raw


def build_connect_packet(
    client_id: str,
    *,
    keepalive: int = 30,
    username: str = "",
    password: str = "",
) -> bytes:
    flags = 0x02  # Clean Session
    payload = bytearray(_encode_utf8(client_id))
    if username:
        flags |= 0x80
        payload.extend(_encode_utf8(username))
    if password:
        flags |= 0x40
        payload.extend(_encode_utf8(password))
    var_header = _encode_utf8("MQTT") + struct.pack("!BBH", 4, flags, max(5, min(keepalive, 3600)))
    body = var_header + bytes(payload)
    return b"\x10" + _encode_remaining_length(len(body)) + body


def build_subscribe_packet(packet_id: int, topics: list[str], qos: int = 1) -> bytes:
    body = bytearray(struct.pack("!H", packet_id & 0xFFFF))
    for topic in topics:
        body.extend(_encode_utf8(topic))
        body.append(qos & 0x03)
    return b"\x82" + _encode_remaining_length(len(body)) + bytes(body)


def build_puback_packet(packet_id: int) -> bytes:
    return struct.pack("!BBH", 0x40, 2, packet_id & 0xFFFF)


def _recv_exact(sock: socket.socket, count: int) -> bytes:
    buf = bytearray()
    while len(buf) < count:
        chunk = sock.recv(count - len(buf))
        if not chunk:
            raise EOFError("MQTT broker closed connection")
        buf.extend(chunk)
    return bytes(buf)


def read_packet(sock: socket.socket) -> tuple[int, bytes]:
    first = _recv_exact(sock, 1)[0]
    multiplier = 1
    remaining = 0
    for _ in range(4):
        encoded = _recv_exact(sock, 1)[0]
        remaining += (encoded & 0x7F) * multiplier
        if (encoded & 0x80) == 0:
            break
        multiplier *= 128
    else:
        raise ValueError("malformed MQTT remaining length")
    if remaining > MAX_PACKET_BYTES:
        raise ValueError("MQTT packet exceeds maximum allowed size")
    body = _recv_exact(sock, remaining) if remaining > 0 else b""
    return first, body


def parse_publish(header_byte: int, body: bytes) -> tuple[str, int, int | None, bytes]:
    qos = (header_byte >> 1) & 0x03
    if len(body) < 2:
        raise ValueError("truncated MQTT PUBLISH")
    topic_len = struct.unpack("!H", body[:2])[0]
    pos = 2 + topic_len
    if pos > len(body):
        raise ValueError("truncated MQTT PUBLISH topic")
    topic = body[2:pos].decode("utf-8", errors="replace")
    packet_id = None
    if qos > 0:
        if pos + 2 > len(body):
            raise ValueError("truncated MQTT PUBLISH packet id")
        packet_id = struct.unpack("!H", body[pos : pos + 2])[0]
        pos += 2
    return topic, qos, packet_id, body[pos:]


def _extract_topic_metadata(topic: str) -> tuple[str | None, str | None]:
    """표준 토픽 패턴(v3/app/devices/<id>/up, aiot/sensors/<id>/<table>)에서 장비·테이블을 보완한다."""
    parts = [p for p in topic.strip("/").split("/") if p]
    if len(parts) >= 4 and parts[0] == "v3" and "devices" in parts:
        idx = parts.index("devices")
        if idx + 1 < len(parts):
            return parts[idx + 1], None
    if len(parts) >= 3 and parts[0] == "aiot" and parts[1] == "sensors":
        return parts[2], (parts[3] if len(parts) >= 4 else None)
    if len(parts) >= 2 and parts[-1] in {"up", "uplink", "telemetry", "reading"}:
        return parts[-2], None
    return None, None


def mqtt_message_to_sensor_payload(topic: str, payload_bytes: bytes) -> dict[str, Any]:
    """MQTT 수신 바이트(파싱된 JSON 또는 Raw TLV)를 /api/v1/sensor-readings 요청 본문으로 변환한다."""
    topic_dev, topic_table = _extract_topic_metadata(topic)
    parsed: Any = None
    try:
        parsed = json.loads(payload_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        parsed = None

    if isinstance(parsed, dict):
        result = dict(parsed)
        result.setdefault("mqtt_topic", topic)
        if topic_dev and not any(result.get(k) for k in ("device_id", "dev_eui", "devEui", "devEUI", "end_device_ids", "deviceInfo")):
            result["device_id"] = topic_dev
        if topic_table and not any(result.get(k) for k in ("table", "tableName")):
            result["table"] = topic_table
        return result

    return {
        "device_id": topic_dev or "mqtt-sensor",
        "table": topic_table,
        "raw_tlv_base64": base64.b64encode(payload_bytes).decode("ascii"),
        "mqtt_topic": topic,
    }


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
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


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
    """단일 MQTT v3.1.1 세션을 연결해 메시지를 구독·전달한다."""
    sock = socket.create_connection((host, port), timeout=10.0)
    try:
        if ca_file is not None:
            ctx = ssl.create_default_context(cafile=str(ca_file))
            sock = ctx.wrap_socket(sock, server_hostname=host)
        sock.settimeout(10.0)
        sock.sendall(build_connect_packet(client_id, keepalive=keepalive, username=username, password=password))
        hdr, body = read_packet(sock)
        if (hdr & 0xF0) != 0x20 or len(body) != 2 or body[1] != 0:
            code = body[1] if len(body) >= 2 else -1
            raise RuntimeError(f"MQTT CONNACK rejected (rc={code})")

        sock.sendall(build_subscribe_packet(1, topics, qos=1))
        sub_hdr, _ = read_packet(sock)
        if (sub_hdr & 0xF0) != 0x90:
            raise RuntimeError("MQTT SUBACK expected")

        logger.info("MQTT 브로커 연결 완료: %s:%d topics=%s", host, port, ",".join(topics))
        last_tx = time.monotonic()
        delivered = 0
        while not (stop_event is not None and stop_event.is_set()):
            now = time.monotonic()
            if now - last_tx >= max(5.0, keepalive * 0.7):
                sock.sendall(b"\xc0\x00")  # PINGREQ
                last_tx = now
            readable, _, _ = select.select([sock], [], [], 1.0)
            if not readable:
                continue
            hdr, body = read_packet(sock)
            pkt_type = hdr & 0xF0
            if pkt_type == 0x30:  # PUBLISH
                topic, qos, pkt_id, payload_bytes = parse_publish(hdr, body)
                if qos == 1 and pkt_id is not None:
                    sock.sendall(build_puback_packet(pkt_id))
                    last_tx = time.monotonic()
                try:
                    on_message(topic, payload_bytes)
                except Exception as exc:
                    logger.warning("센서 메시지 전달 실패 (topic=%s): %s", topic, exc)
                delivered += 1
                if max_messages is not None and delivered >= max_messages:
                    break
            elif pkt_type == 0xD0:  # PINGRESP
                continue
        try:
            sock.sendall(b"\xe0\x00")  # DISCONNECT
        except OSError:
            pass
        return delivered
    finally:
        try:
            sock.close()
        except OSError:
            pass


def _load_env_file(path: Path) -> dict[str, str]:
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
    topics = [t.strip() for t in env.get("MQTT_TOPICS", "#").split(",") if t.strip()]
    api_url = env.get("ARCHIVE_API_URL", "http://127.0.0.1:8090/api/v1/sensor-readings").strip()
    token_file = Path(env["ARCHIVE_TOKEN_FILE"])
    ca_file = Path(env["MQTT_CA_FILE"]) if env.get("MQTT_CA_FILE") else None
    keepalive = int(env.get("MQTT_KEEPALIVE", "30"))
    client_id = env.get("MQTT_CLIENT_ID") or f"minipc-sensor-{os.getpid()}"
    if not host or not 1 <= port <= 65535 or not topics:
        raise ValueError("MQTT_HOST, MQTT_PORT, MQTT_TOPICS required")

    token = _read_token_file(token_file)

    import threading

    stop = threading.Event()

    def _handle_stop(_sig: int, _frame: Any) -> None:
        stop.set()

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    def _forward(topic: str, payload_bytes: bytes) -> None:
        body = mqtt_message_to_sensor_payload(topic, payload_bytes)
        post_sensor_reading(api_url, token, body)

    backoff = 1.0
    while not stop.is_set():
        try:
            run_mqtt_session(
                host=host,
                port=port,
                topics=topics,
                on_message=_forward,
                username=env.get("MQTT_USERNAME", ""),
                password=env.get("MQTT_PASSWORD", ""),
                ca_file=ca_file,
                client_id=client_id,
                keepalive=keepalive,
                stop_event=stop,
            )
            backoff = 1.0
        except Exception as exc:
            if stop.is_set():
                break
            logger.warning("MQTT 연결 중단(%s) — %.1f초 후 재연결", exc, backoff)
            stop.wait(backoff)
            backoff = min(backoff * 2.0, 30.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
