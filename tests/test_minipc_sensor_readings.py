"""미니PC 단독 관제 센서 수신 API·TLV 파서 재활용·MQTT v3.1.1 브리지 회귀 테스트."""

from __future__ import annotations

import base64
import io
import json
import socket
import struct
import sys
import tempfile
import threading
import unittest
import urllib.request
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
TEST_TOKEN = "s" * 48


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


def _build_mqtt_publish(topic: str, payload: bytes, *, qos: int = 0, packet_id: int = 1) -> bytes:
    header = 0x30 | ((qos & 0x03) << 1)
    t_bytes = topic.encode("utf-8")
    body = struct.pack("!H", len(t_bytes)) + t_bytes
    if qos > 0:
        body += struct.pack("!H", packet_id)
    body += payload
    return bytes([header]) + sensor_mqtt_bridge._encode_remaining_length(len(body)) + body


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
                    hdr, _ = sensor_mqtt_bridge.read_packet(conn)
                    assert (hdr & 0xF0) == 0x10  # CONNECT
                    conn.sendall(b"\x20\x02\x00\x00")  # CONNACK OK
                    sub_hdr, sub_body = sensor_mqtt_bridge.read_packet(conn)
                    assert (sub_hdr & 0xF0) == 0x80  # SUBSCRIBE
                    pkt_id = struct.unpack("!H", sub_body[:2])[0]
                    conn.sendall(struct.pack("!BBHB", 0x90, 3, pkt_id, 0x01))  # SUBACK

                    # 1) 파싱된 JSON (QoS 1 → PUBACK 검증)
                    msg1 = json.dumps({"temperature": 71.5, "humidity": 40.0}).encode("utf-8")
                    conn.sendall(_build_mqtt_publish("aiot/sensors/pole-a-01/t34954", msg1, qos=1, packet_id=7))
                    ack_hdr, ack_body = sensor_mqtt_bridge.read_packet(conn)
                    assert (ack_hdr & 0xF0) == 0x40  # PUBACK
                    received_puback.append(struct.unpack("!H", ack_body)[0])

                    # 2) Raw 바이너리 TLV (QoS 0, Table 34954 온도 21도·습도 80%)
                    raw_tlv = bytes.fromhex(TLV_HEX_TEMP_HUMID)
                    conn.sendall(_build_mqtt_publish("v3/smartpole/devices/lora-th-02/up", raw_tlv, qos=0))
                    # DISCONNECT 대기
                    try:
                        sensor_mqtt_bridge.read_packet(conn)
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
                    topics=["aiot/sensors/#", "v3/#"],
                    on_message=lambda topic, raw: sensor_mqtt_bridge.post_sensor_reading(
                        api_url,
                        TEST_TOKEN,
                        sensor_mqtt_bridge.mqtt_message_to_sensor_payload(topic, raw),
                    ),
                    max_messages=2,
                )
                self.assertEqual(delivered, 2)
                self.assertEqual(received_puback, [7])

                req = urllib.request.Request(api_url, headers={"Authorization": f"Bearer {TEST_TOKEN}"})
                with urllib.request.urlopen(req, timeout=5) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["total"], 2)
                # 최신순: lora-th-02 (TLV 파싱), pole-a-01 (고온 critical)
                self.assertEqual(body["items"][0]["device_id"], "lora-th-02")
                self.assertEqual(body["items"][0]["table"], "t34954")
                self.assertAlmostEqual(body["items"][0]["data"]["temperature_c"], 21.0)
                self.assertAlmostEqual(body["items"][0]["data"]["humidity_pct"], 80.0)
                self.assertEqual(body["items"][1]["device_id"], "pole-a-01")
                self.assertEqual(body["items"][1]["severity"], "critical")
                self.assertEqual(body["items"][1]["event_type"], "temperature_alert")
            finally:
                broker_thread.join(timeout=5)
                wsgi_server.shutdown()
                wsgi_server.server_close()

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


if __name__ == "__main__":
    unittest.main()
