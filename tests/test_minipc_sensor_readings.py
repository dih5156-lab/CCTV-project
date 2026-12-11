"""미니PC 단독 관제 센서 수신 API·TLV 파서 재활용·MQTT v3.1.1 브리지 회귀 테스트."""

from __future__ import annotations

import ast
import base64
import csv
import hashlib
import io
import json
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.request
import zipfile
from pathlib import Path
from wsgiref.simple_server import make_server

REPO_ROOT = Path(__file__).resolve().parents[1]
MINIPC_DIR = REPO_ROOT / "deploy/minipc-storage"
if str(MINIPC_DIR) not in sys.path:
    sys.path.insert(0, str(MINIPC_DIR))

import archive_api  # noqa: E402
import deploy_minipc_console  # noqa: E402
import sensor_mqtt_bridge  # noqa: E402

# parser-python/tests/test_tlv_parser.py 와 동일한 실물 LwM2M TLV 바이너리 픽스처
TLV_HEX_TEMP_HUMID = "0065761000888a00c40041a80000c40142a00000e4668100000078e4158e68c0c24f"
TLV_HEX_COMBO_TILT = "0008911000888d00c40041d85800c40142b0d627c4023fcd9413e4158e68c0c192"
# 2026-12-09 실물 게이트웨이(dca-gateway-2, FPort 2, FCnt 33) 0x888F(t34959) 40바이트 프레임
LIVE_0X888F_HEX = "888f000a082a00000000096700000009000003ee0000002b00000253000004d2000001a40000a2dc"
LIVE_0X888F_B64 = base64.b64encode(bytes.fromhex(LIVE_0X888F_HEX)).decode("ascii")
# 미정의 테이블 또는 CRC 손상 프레임의 unparsed 보존 검증용 픽스처
CORRUPTED_0X888F_HEX = LIVE_0X888F_HEX[:-2] + "00"
CORRUPTED_0X888F_B64 = base64.b64encode(bytes.fromhex(CORRUPTED_0X888F_HEX)).decode("ascii")
TEST_TOKEN = "s" * 48
WRITE_TOKEN = "w" * 48


def _wsgi_call(app, method: str, path: str, query: str = "", body: bytes = b"", auth: str | None = None):
    environ = {
        "REQUEST_METHOD": method,
        "PATH_INFO": path,
        "QUERY_STRING": query,
        "CONTENT_LENGTH": str(len(body)),
        "wsgi.input": io.BytesIO(body),
        "REMOTE_ADDR": "127.0.0.1",
    }
    if auth is not None:
        environ["HTTP_AUTHORIZATION"] = auth
    captured: dict[str, object] = {}

    def start_response(status, headers):
        captured["status"] = int(status.split(" ", 1)[0])
        captured["headers"] = dict(headers)

    chunks = list(app(environ, start_response))
    return captured["status"], json.loads(b"".join(chunks).decode("utf-8"))


def _encode_mqtt_length(length: int) -> bytes:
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


def _recv_exact(sock: socket.socket, count: int) -> bytes:
    buf = bytearray()
    while len(buf) < count:
        chunk = sock.recv(count - len(buf))
        if not chunk:
            raise EOFError("closed")
        buf.extend(chunk)
    return bytes(buf)


def _read_mqtt_packet(sock: socket.socket) -> tuple[int, bytes]:
    first = _recv_exact(sock, 1)[0]
    mult = 1
    rem = 0
    for _ in range(4):
        b = _recv_exact(sock, 1)[0]
        rem += (b & 0x7F) * mult
        if (b & 0x80) == 0:
            break
        mult *= 128
    body = _recv_exact(sock, rem) if rem > 0 else b""
    return first, body


def _build_mqtt_publish(topic: str, payload: bytes, *, qos: int = 0, packet_id: int = 1) -> bytes:
    header = 0x30 | ((qos & 0x03) << 1)
    t_bytes = topic.encode("utf-8")
    body = struct.pack("!H", len(t_bytes)) + t_bytes
    if qos > 0:
        body += struct.pack("!H", packet_id)
    body += payload
    return bytes([header]) + _encode_mqtt_length(len(body)) + body


class MiniPCSensorReadingsTest(unittest.TestCase):
    def test_reused_tlv_files_match_parser_python_verbatim(self):
        # 미니PC 번들에 포함된 tlv/ 모듈이 parser-python/tlv/ 원본과 드리프트 없이 동일한지 확인한다.
        src_dir = REPO_ROOT / "parser-python/tlv"
        dst_dir = MINIPC_DIR / "tlv"
        for name in ("__init__.py", "parser.py", "transformer_v0.py", "transformer_v1.py"):
            self.assertEqual(
                (dst_dir / name).read_bytes(),
                (src_dir / name).read_bytes(),
                f"tlv/{name} diverged from parser-python/tlv/{name}",
            )

    def test_sensor_api_json_and_raw_tlv_roundtrip_and_filtering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "archive"
            root.mkdir()
            dev_map = Path(tmp) / "sensor-devices.json"
            dev_map.write_text(
                json.dumps({"devices": [{"device_id": "pole-a-th-01", "dev_eui": "0011223344556677", "name": "A폴 온습도계"}]}),
                encoding="utf-8",
            )
            app = archive_api.ArchiveAPI(
                root,
                TEST_TOKEN,
                sensor_log_file=Path(tmp) / "sensor-readings.jsonl",
                sensor_device_map=dev_map,
            )
            auth = f"Bearer {TEST_TOKEN}"

            # 1) 인증 없는 요청 차단
            st, _ = _wsgi_call(app, "GET", "/api/v1/sensor-readings")
            self.assertEqual(st, 401)

            # 2) 이미 파싱된 JSON(정상 + 고온 경고) 저장
            st, res1 = _wsgi_call(
                app,
                "POST",
                "/api/v1/sensor-readings",
                body=json.dumps(
                    {
                        "device_id": "pole-a-th-01",
                        "table": "t34954",
                        "data": {"temperature": 26.2, "humidity": 52.0, "event_code": 0},
                    }
                ).encode("utf-8"),
                auth=auth,
            )
            self.assertEqual(st, 200)
            self.assertTrue(res1["data"]["accepted"])
            self.assertEqual(res1["data"]["status"], "normal")
            self.assertEqual(res1["data"]["device_name"], "A폴 온습도계")
            self.assertFalse(res1["data"]["decoded_from_tlv"])

            # 3) Raw Base64 TLV (TTS LoRa 업링크 형식, Table 34957 경사 88.4도 → tilt_alert)
            b64_combo = base64.b64encode(bytes.fromhex(TLV_HEX_COMBO_TILT)).decode("ascii")
            st, res2 = _wsgi_call(
                app,
                "POST",
                "/api/v1/sensor-readings",
                body=json.dumps(
                    {
                        "end_device_ids": {"device_id": "pole-a-tilt-01", "dev_eui": "aabbccddeeff0011"},
                        "uplink_message": {"frm_payload": b64_combo},
                    }
                ).encode("utf-8"),
                auth=auth,
            )
            self.assertEqual(st, 200)
            self.assertTrue(res2["data"]["decoded_from_tlv"])
            self.assertEqual(res2["data"]["table"], "t34957")
            self.assertEqual(res2["data"]["status"], "alert")
            self.assertEqual(res2["data"]["severity"], "critical")
            self.assertEqual(res2["data"]["event_type"], "tilt_alert")
            self.assertAlmostEqual(res2["data"]["data"]["temperature_c"], 27.04296875, places=3)
            self.assertGreater(res2["data"]["data"]["angle_x_deg"], 80.0)

            # 4) 최신순 조회 + 테이블 별칭(34957 == t34957) 및 장비 필터링
            st, listed = _wsgi_call(app, "GET", "/api/v1/sensor-readings", query="limit=10", auth=auth)
            self.assertEqual(st, 200)
            self.assertEqual(listed["total"], 2)
            self.assertEqual(listed["items"][0]["device_id"], "pole-a-tilt-01")
            self.assertEqual(listed["items"][1]["device_id"], "pole-a-th-01")

            st, by_table = _wsgi_call(app, "GET", "/api/v1/sensor-readings", query="table=34957", auth=auth)
            self.assertEqual(st, 200)
            self.assertEqual(by_table["total"], 1)
            self.assertEqual(by_table["items"][0]["table"], "t34957")

            st, by_name = _wsgi_call(app, "GET", "/api/v1/sensor-readings", query="device_id=A%ED%8F%B4%20%EC%98%A8%EC%8A%B5%EB%8F%84%EA%B3%84", auth=auth)
            self.assertEqual(st, 200)
            self.assertEqual(by_name["total"], 1)
            self.assertEqual(by_name["items"][0]["device_id"], "pole-a-th-01")

            st, by_eui = _wsgi_call(app, "GET", "/api/v1/sensor-readings", query="device_id=aabbccddeeff0011", auth=auth)
            self.assertEqual(st, 200)
            self.assertEqual(by_eui["total"], 1)
            self.assertEqual(by_eui["items"][0]["device_id"], "pole-a-tilt-01")

    def test_t34959_decoding_gas_tilt_alerts_and_unparsed_crc_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "archive"
            root.mkdir()
            app = archive_api.ArchiveAPI(
                root,
                TEST_TOKEN,
                sensor_log_file=Path(tmp) / "sensor-readings.jsonl",
            )
            auth = f"Bearer {TEST_TOKEN}"

            # 1) 실물 dcaLPWAN 0x888F(t34959, FCnt 33) 프레임 정상 디코딩 검증
            st, res_ok = _wsgi_call(
                app,
                "POST",
                "/api/v1/sensor-readings",
                body=json.dumps(
                    {
                        "app_eui": "a000000000000001",
                        "dev_eui": "0080e11505c9e579",
                        "f_port": 2,
                        "f_cnt_up": 33,
                        "payload": LIVE_0X888F_B64,
                    }
                ).encode("utf-8"),
                auth=auth,
            )
            self.assertEqual(st, 200)
            self.assertTrue(res_ok["data"]["decoded_from_tlv"])
            self.assertEqual(res_ok["data"]["table"], "t34959")
            self.assertEqual(res_ok["data"]["status"], "normal")
            self.assertAlmostEqual(res_ok["data"]["data"]["co_ppm"], 1.0)
            self.assertAlmostEqual(res_ok["data"]["data"]["o2_pct"], 20.9)
            self.assertAlmostEqual(res_ok["data"]["data"]["temperature_c"], 24.07)
            self.assertAlmostEqual(res_ok["data"]["data"]["tilt_deg"], 2.5, places=1)

            # 2) 산소 결핍(17.5% < 18%) 및 CO 경고(45ppm) 위험 판정 검증
            st, res_gas = _wsgi_call(
                app,
                "POST",
                "/api/v1/sensor-readings",
                body=json.dumps(
                    {
                        "device_id": "pole-gas-01",
                        "table": "t34959",
                        "data": {"co_ppm": 45.0, "o2_pct": 17.5, "temperature_c": 24.0},
                    }
                ).encode("utf-8"),
                auth=auth,
            )
            self.assertEqual(st, 200)
            self.assertEqual(res_gas["data"]["status"], "alert")
            self.assertEqual(res_gas["data"]["severity"], "critical")
            self.assertEqual(res_gas["data"]["event_type"], "o2_alert")

            # 3) CRC16이 깨진 0x888F 프레임은 오경보를 내지 않고 unparsed 원문 메타데이터로 보존된다.
            st, res_bad = _wsgi_call(
                app,
                "POST",
                "/api/v1/sensor-readings",
                body=json.dumps(
                    {
                        "app_eui": "a000000000000001",
                        "dev_eui": "0080e11505c9e579",
                        "f_port": 2,
                        "f_cnt_up": 34,
                        "payload": CORRUPTED_0X888F_B64,
                    }
                ).encode("utf-8"),
                auth=auth,
            )
            self.assertEqual(st, 200)
            self.assertFalse(res_bad["data"]["decoded_from_tlv"])
            self.assertEqual(res_bad["data"]["status"], "unparsed")
            self.assertEqual(res_bad["data"]["dev_eui"], "0080e11505c9e579")
            self.assertEqual(res_bad["data"]["data"]["f_port"], 2)
            self.assertEqual(res_bad["data"]["data"]["f_cnt"], 34)
            self.assertEqual(res_bad["data"]["data"]["raw_hex"], CORRUPTED_0X888F_HEX)

            st, listed = _wsgi_call(app, "GET", "/api/v1/sensor-readings", query="table=unparsed", auth=auth)
            self.assertEqual(st, 200)
            self.assertEqual(listed["total"], 1)
            self.assertEqual(listed["items"][0]["data"]["raw_hex"], CORRUPTED_0X888F_HEX)

    def test_vibration_and_rotation_retention_and_write_token_separation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "archive"
            root.mkdir()
            log_file = Path(tmp) / "sensor-readings.jsonl"
            app = archive_api.ArchiveAPI(
                root,
                TEST_TOKEN,
                sensor_log_file=log_file,
                sensor_write_token=WRITE_TOKEN,
                sensor_max_bytes=600,
                sensor_backup_count=2,
            )
            read_auth = f"Bearer {TEST_TOKEN}"
            write_auth = f"Bearer {WRITE_TOKEN}"

            # 읽기 전용 토큰으로는 POST 거부(403), 미인증 요청은 401
            st, _ = _wsgi_call(
                app,
                "POST",
                "/api/v1/sensor-readings",
                body=json.dumps({"device_id": "d1", "data": {"temperature_c": 25.0}}).encode("utf-8"),
                auth=read_auth,
            )
            self.assertEqual(st, 403)

            # 쓰기 토큰으로 진동 critical 포함 다수 레코드를 기록해 파일 회전(.1, .2) 발생 검증
            for idx in range(8):
                acc_z = 2.2 if idx == 7 else 1.0
                st, res = _wsgi_call(
                    app,
                    "POST",
                    "/api/v1/sensor-readings",
                    body=json.dumps(
                        {
                            "device_id": f"imu-{idx:02d}",
                            "table": "t34958",
                            "data": {"acc_x_g": 0.0, "acc_y_g": 0.0, "acc_z_g": acc_z, "humidity_pct": 55.0},
                        }
                    ).encode("utf-8"),
                    auth=write_auth,
                )
                self.assertEqual(st, 200)
                if idx == 7:
                    self.assertEqual(res["data"]["status"], "alert")
                    self.assertEqual(res["data"]["severity"], "critical")
                    self.assertEqual(res["data"]["event_type"], "vibration_alert")

            self.assertTrue(log_file.is_file())
            self.assertTrue(Path(f"{log_file}.1").is_file())
            self.assertFalse(Path(f"{log_file}.3").exists())
            self.assertEqual(log_file.stat().st_mode & 0o777, 0o600)

            # 회전 직후에도 최신 파일 + 백업(.1, .2)을 함께 읽어 최근 로그가 끊기지 않고 조회된다.
            st, listed = _wsgi_call(app, "GET", "/api/v1/sensor-readings", query="limit=20", auth=read_auth)
            self.assertEqual(st, 200)
            self.assertGreaterEqual(listed["total"], 3)
            self.assertEqual(listed["items"][0]["device_id"], "imu-07")
            self.assertEqual(listed["items"][0]["event_type"], "vibration_alert")

    def test_mqtt_bridge_end_to_end_with_local_mock_broker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "archive"
            root.mkdir()
            app = archive_api.ArchiveAPI(
                root,
                TEST_TOKEN,
                sensor_log_file=Path(tmp) / "sensor-readings.jsonl",
            )
            wsgi_server = make_server("127.0.0.1", 0, app)
            api_port = wsgi_server.server_port
            api_thread = threading.Thread(target=wsgi_server.serve_forever, daemon=True)
            api_thread.start()

            broker_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            broker_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            broker_sock.bind(("127.0.0.1", 0))
            broker_sock.listen(1)
            broker_port = broker_sock.getsockname()[1]
            received_puback: list[int] = []

            def run_broker():
                conn, _ = broker_sock.accept()
                try:
                    conn.settimeout(5.0)
                    hdr, _ = _read_mqtt_packet(conn)
                    assert (hdr & 0xF0) == 0x10  # CONNECT
                    conn.sendall(b"\x20\x02\x00\x00")  # CONNACK OK
                    sub_hdr, sub_body = _read_mqtt_packet(conn)
                    assert (sub_hdr & 0xF0) == 0x80  # SUBSCRIBE
                    pkt_id = struct.unpack("!H", sub_body[:2])[0]
                    # 3개 토픽 구독에 대한 SUBACK (QoS 1 승인 3바이트)
                    suback_payload = struct.pack("!HBBB", pkt_id, 0x01, 0x01, 0x01)
                    conn.sendall(b"\x90" + _encode_mqtt_length(len(suback_payload)) + suback_payload)

                    # 1) 파싱된 JSON (temperature_c 단위 키, QoS 1 → 수신 완료 후 PUBACK 검증)
                    msg1 = json.dumps({"temperature_c": 71.5, "humidity_pct": 40.0}).encode("utf-8")
                    conn.sendall(_build_mqtt_publish("aiot/sensors/pole-a-01/t34954", msg1, qos=1, packet_id=7))
                    ack_hdr, ack_body = _read_mqtt_packet(conn)
                    assert (ack_hdr & 0xF0) == 0x40  # PUBACK
                    received_puback.append(struct.unpack("!H", ack_body)[0])

                    # 2) Raw 바이너리 TLV (QoS 0, Table 34954 온도 21도·습도 80%)
                    raw_tlv = bytes.fromhex(TLV_HEX_TEMP_HUMID)
                    conn.sendall(_build_mqtt_publish("v3/smartpole/devices/lora-th-02/up", raw_tlv, qos=0))

                    # 3) 실물 dcaLPWAN 0x888F(t34959, FCnt 33) 40바이트 프레임 (QoS 1 → t34959 정상 디코딩 + PUBACK 검증)
                    msg3 = json.dumps(
                        {"f_port": 2, "f_cnt_up": 33, "payload": LIVE_0X888F_B64}
                    ).encode("utf-8")
                    conn.sendall(
                        _build_mqtt_publish("a000000000000001/0080e11505c9e579/up", msg3, qos=1, packet_id=8)
                    )
                    ack_hdr2, ack_body2 = _read_mqtt_packet(conn)
                    assert (ack_hdr2 & 0xF0) == 0x40
                    received_puback.append(struct.unpack("!H", ack_body2)[0])

                    # DISCONNECT 대기
                    try:
                        _read_mqtt_packet(conn)
                    except EOFError:
                        pass
                finally:
                    conn.close()
                    broker_sock.close()

            broker_thread = threading.Thread(target=run_broker, daemon=True)
            broker_thread.start()
            try:
                api_url = f"http://127.0.0.1:{api_port}/api/v1/sensor-readings"
                delivered = sensor_mqtt_bridge.run_mqtt_session(
                    host="127.0.0.1",
                    port=broker_port,
                    topics=["+/+/up", "aiot/sensors/#", "v3/#"],
                    on_message=lambda topic, raw: sensor_mqtt_bridge.post_sensor_reading(
                        api_url,
                        TEST_TOKEN,
                        sensor_mqtt_bridge.mqtt_message_to_sensor_payload(topic, raw),
                    ),
                    max_messages=3,
                )
                self.assertEqual(delivered, 3)
                # 클라이언트가 종료돼도 모의 브로커의 마지막 PUBACK 기록은 늦을 수 있다.
                broker_thread.join(timeout=5)
                self.assertFalse(broker_thread.is_alive(), "모의 MQTT 브로커가 종료되지 않았습니다")
                self.assertEqual(received_puback, [7, 8])

                req = urllib.request.Request(api_url, headers={"Authorization": f"Bearer {TEST_TOKEN}"})
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open(req, timeout=5) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["total"], 3)
                # 최신순: 0080e11505c9e579 (t34959 디코딩), lora-th-02 (t34954 디코딩), pole-a-01 (고온 critical)
                self.assertEqual(body["items"][0]["dev_eui"], "0080e11505c9e579")
                self.assertEqual(body["items"][0]["table"], "t34959")
                self.assertEqual(body["items"][0]["status"], "normal")
                self.assertAlmostEqual(body["items"][0]["data"]["co_ppm"], 1.0)
                self.assertAlmostEqual(body["items"][0]["data"]["o2_pct"], 20.9)
                self.assertAlmostEqual(body["items"][0]["data"]["temperature_c"], 24.07)
                self.assertEqual(body["items"][1]["device_id"], "lora-th-02")
                self.assertEqual(body["items"][1]["table"], "t34954")
                self.assertAlmostEqual(body["items"][1]["data"]["temperature_c"], 21.0)
                self.assertAlmostEqual(body["items"][1]["data"]["humidity_pct"], 80.0)
                self.assertEqual(body["items"][2]["device_id"], "pole-a-01")
                self.assertEqual(body["items"][2]["severity"], "critical")
                self.assertEqual(body["items"][2]["event_type"], "temperature_alert")
            finally:
                broker_thread.join(timeout=5)
                wsgi_server.shutdown()
                wsgi_server.server_close()

    def test_bridge_uses_bundled_offline_paho_mqtt_wheel_without_dotenv(self):
        bridge_src = (MINIPC_DIR / "sensor_mqtt_bridge.py").read_text(encoding="utf-8")
        imported = {
            alias.name
            for node in ast.walk(ast.parse(bridge_src))
            if isinstance(node, ast.Import)
            for alias in node.names
        } | {
            node.module or ""
            for node in ast.walk(ast.parse(bridge_src))
            if isinstance(node, ast.ImportFrom)
        }
        self.assertFalse(any("dotenv" in mod for mod in imported))
        self.assertFalse(hasattr(sensor_mqtt_bridge, "build_connect_packet"))

        whl_rel = "vendor/paho_mqtt-2.1.0-py3-none-any.whl"
        whl_path = MINIPC_DIR / whl_rel
        self.assertTrue(whl_path.is_file())
        self.assertIn(whl_rel, deploy_minipc_console.RELEASE_FILES)

        # PEP 427 RECORD 무결성 검증
        with zipfile.ZipFile(whl_path, "r") as zf:
            rec_rows = list(
                csv.reader(zf.read("paho_mqtt-2.1.0.dist-info/RECORD").decode("utf-8").splitlines())
            )
            checked = 0
            for rel, digest_spec, size_str in rec_rows:
                if rel == "paho_mqtt-2.1.0.dist-info/RECORD":
                    continue
                algo, expected_b64 = digest_spec.split("=", 1)
                raw = zf.read(rel)
                actual_b64 = (
                    base64.urlsafe_b64encode(hashlib.new(algo, raw).digest()).rstrip(b"=").decode("ascii")
                )
                self.assertEqual(actual_b64, expected_b64)
                self.assertEqual(len(raw), int(size_str))
                checked += 1
            self.assertGreaterEqual(checked, 15)

        # 사용자 site-packages가 차단된 격리 모드(python3 -I)에서도 번들 wheel로 paho-mqtt를 로드하는지 확인한다.
        proc = subprocess.run(
            [
                sys.executable,
                "-I",
                "-c",
                (
                    f"import sys; sys.path.insert(0, {str(MINIPC_DIR)!r}); "
                    "import sensor_mqtt_bridge as b; "
                    "m = b.load_paho_mqtt(prefer_bundled=True); "
                    "assert '.whl' in m.__file__, m.__file__"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_standalone_html_enables_sensors_tab_and_bundle_includes_sensor_files(self):
        html = (MINIPC_DIR / "public-demo.html").read_text(encoding="utf-8")
        self.assertIn('(standaloneEnabled && (name === "overview" || name === "settings" || name === "sensors" || name === "cameras"))', html)
        self.assertIn('button.dataset.tab === "sensors"', html)
        self.assertIn("sensor_readings.py", deploy_minipc_console.RELEASE_FILES)
        self.assertIn("sensor_mqtt_bridge.py", deploy_minipc_console.RELEASE_FILES)
        self.assertIn("tlv/parser.py", deploy_minipc_console.RELEASE_FILES)

        with tempfile.TemporaryDirectory() as tmp:
            src_dir = Path(tmp) / "src"
            for rel in deploy_minipc_console.RELEASE_FILES:
                dst = src_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                real_src = MINIPC_DIR / rel
                if real_src.is_file():
                    dst.write_bytes(real_src.read_bytes())
                else:
                    dst.write_bytes(b"fixture\n")
            bundle = Path(tmp) / "console.tar.gz"
            manifest = deploy_minipc_console.create_bundle(src_dir, bundle, "four-pole-web-test-sensor")
            self.assertIn("sensor_readings.py", manifest["files"])
            self.assertIn("tlv/parser.py", manifest["files"])
            extracted = Path(tmp) / "extract"
            extracted.mkdir()
            verified = deploy_minipc_console._safe_extract_verified(bundle, extracted)
            self.assertEqual(verified["release_id"], "four-pole-web-test-sensor")
            self.assertTrue((extracted / "tlv/parser.py").is_file())

    def test_archive_summary_recent_alerts_pins_primary_key_index(self) -> None:
        # 다수 위험 유형 조회 시에도 SQLite AUTOMATIC COVERING INDEX 생성으로 WSGI 스레드가 고갈되지 않아야 한다.
        src = (MINIPC_DIR / "archive_api.py").read_text(encoding="utf-8")
        self.assertIn(
            "FROM batches CROSS JOIN events INDEXED BY sqlite_autoindex_events_1 USING(batch) WHERE events.kind IN",
            src,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "CCTV-Data"
            (root / ".receipts").mkdir(parents=True)
            archive_api.warm_search_index(root)
            summary = archive_api.archive_summary(root)
            self.assertTrue(summary["success"])
            self.assertEqual(summary["recent_alerts"], [])

    def test_mqtt_topic_resolution_and_multi_account_parsing(self) -> None:
        # 16자리 hex LoRa 앱 계정은 TTS/dcaLPWAN 내장 MQTT 호환을 위해 '+/+/up'이 '{app_id}/+/up'으로 치환돼야 한다.
        self.assertEqual(
            sensor_mqtt_bridge.resolve_subscription_topics(["+/+/up"], "a000000000000001"),
            ["a000000000000001/+/up"],
        )
        self.assertEqual(
            sensor_mqtt_bridge.resolve_subscription_topics(["{app_id}/+/up"], "116de0a1425200d7"),
            ["116de0a1425200d7/+/up"],
        )
        self.assertEqual(
            sensor_mqtt_bridge.resolve_subscription_topics(["+/+/up"], "keti"),
            ["+/+/up"],
        )
        self.assertEqual(
            sensor_mqtt_bridge.resolve_subscription_topics(["+/+/up"], ""),
            ["+/+/up"],
        )
        self.assertEqual(
            sensor_mqtt_bridge.parse_mqtt_usernames("a000000000000001, 116de0a1425200d7"),
            ["a000000000000001", "116de0a1425200d7"],
        )
        self.assertEqual(sensor_mqtt_bridge.parse_mqtt_usernames(""), [""])


if __name__ == "__main__":
    unittest.main()
