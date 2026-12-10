"""라이브 1080p WebRTC 실시간 객체감시(bbox 오버레이) 파이프라인 및 보관함/프록시 회귀 시험."""

from __future__ import annotations

import io
import json
import socket
import ssl
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.request import ProxyHandler, build_opener

from src.core.deepstream_processor import DeepStreamProcessor
from src.core.events import DetectionEvent, EventType
from src.services.edge_controller_api import (
    LiveDetectionCache,
    create_controller_server,
)
from src.services.edge_node_agent import MultiControllerNodeAgent, RegistryClient
from src.services.edge_orchestrator import NodeRegistry, RegistryError
from src.services.edge_ownership import EdgeOwnershipStore
from src.services.processor_metrics import start_processor_metrics_server

MINIPC_DIR = Path(__file__).resolve().parents[1] / "deploy/minipc-storage"
if str(MINIPC_DIR) not in sys.path:
    sys.path.insert(0, str(MINIPC_DIR))

import archive_api  # noqa: E402
import tls_reverse_proxy  # noqa: E402


class TestDeepStreamLiveDetections(unittest.TestCase):
    def test_record_normalize_dedup_and_clear(self):
        proc = DeepStreamProcessor.__new__(DeepStreamProcessor)
        ev_person = DetectionEvent(
            event_type=EventType.PERSON,
            x=192,
            y=108,
            width=384,
            height=540,
            confidence=0.86,
            timestamp=100.0,
            object_id=7,
        )
        ev_fall = DetectionEvent(
            event_type=EventType.FALL_DETECTED,
            x=192,
            y=216,
            width=384,
            height=432,
            confidence=0.93,
            timestamp=100.0,
            object_id=7,
        )
        ev_head = DetectionEvent(
            event_type=EventType.HEAD,
            x=240,
            y=108,
            width=96,
            height=108,
            confidence=0.77,
            timestamp=100.0,
            object_id=7,
        )
        proc._record_live_detections("camera_100", [ev_person, ev_fall, ev_head], infer_done=True)
        snap = proc.get_live_detections("camera_100")
        cam = snap["cameras"]["camera_100"]
        labels = [item["label"] for item in cam["detections"]]
        # 같은 object_id의 person은 fall_detected에 통합되고 우선순위(fall_detected -> head)로 정렬된다.
        self.assertEqual(labels, ["fall_detected", "head"])
        self.assertEqual(cam["detections"][0]["box"], [0.1, 0.2, 0.2, 0.4])

        # interval 건너뛰기 프레임(infer_done=False)에서는 기존 박스를 비우지 않아 깜빡임을 막는다.
        proc._record_live_detections("camera_100", [], infer_done=False)
        self.assertEqual(len(proc.get_live_detections("camera_100")["cameras"]["camera_100"]["detections"]), 2)

        # 실제 추론 프레임(infer_done=True)에 객체가 없으면 즉시 빈 목록으로 지운다.
        proc._record_live_detections("camera_100", [], infer_done=True)
        self.assertEqual(proc.get_live_detections("camera_100")["cameras"]["camera_100"]["detections"], [])

    def test_metrics_server_serves_metrics_and_detections(self):
        proc = DeepStreamProcessor.__new__(DeepStreamProcessor)
        proc.get_stats = lambda: {"frames_processed": 12}
        proc._record_live_detections(
            "camera_101",
            [
                DetectionEvent(
                    event_type=EventType.HELMET,
                    x=960,
                    y=540,
                    width=192,
                    height=108,
                    confidence=0.91,
                    timestamp=100.0,
                    object_id=3,
                )
            ],
            infer_done=True,
        )
        with patch.dict("os.environ", {"METRICS_HOST": "127.0.0.1"}):
            server, thread = start_processor_metrics_server(proc, 0)
        try:
            host, port = server.server_address[:2]
            # 사내/샌드박스 HTTP_PROXY 환경변수가 로컬 루프백 검증을 가로채지 않도록 프록시를 비활성화한다.
            opener = build_opener(ProxyHandler({}))
            with opener.open(f"http://{host}:{port}/metrics", timeout=5) as resp:
                self.assertIn(b"cctv_processor_frames_processed_total 12.0", resp.read())
            with opener.open(f"http://{host}:{port}/detections", timeout=5) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["cameras"]["camera_101"]["detections"][0]["label"], "helmet")
                self.assertEqual(body["cameras"]["camera_101"]["detections"][0]["box"], [0.5, 0.5, 0.1, 0.1])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


class TestControllerLiveDetectionCache(unittest.TestCase):
    def test_owner_verified_snapshot_and_ttl(self):
        now = [100.0]
        cache = LiveDetectionCache(ttl_seconds=3.0, clock=lambda: now[0])
        active = {
            "node_id": "jetson-a",
            "camera_id": "camera_100",
            "assignment_id": "assign-1",
            "epoch": 5,
            "session_id": "sess-1",
            "supervisor_boot_id": "boot-a",
        }
        # SharedOwnerStore처럼 view()가 503이고 camera()만 제공하는 저장소에서도 동작해야 한다.
        ownership = SimpleNamespace(camera=lambda cid: {"active": active if cid == "camera_100" else None})

        # 잘못된 좌표는 400으로 거부한다.
        with self.assertRaises(RegistryError):
            cache.update(
                "jetson-a",
                {
                    "cameras": {
                        "camera_100": {
                            **active,
                            "observed_at": "2026-12-09T06:00:00+00:00",
                            "detections": [{"label": "person", "confidence": 0.9, "box": [-0.1, 0.1, 0.2, 0.2]}],
                        }
                    }
                },
            )

        res = cache.update(
            "jetson-a",
            {
                "cameras": {
                    "camera_100": {
                        **active,
                        "observed_at": "2026-12-09T06:00:00+00:00",
                        "frame_width": 1920,
                        "frame_height": 1080,
                        "detections": [{"label": "person", "confidence": 0.88, "box": [0.1, 0.2, 0.3, 0.4], "object_id": 1}],
                    }
                }
            },
        )
        self.assertEqual(res, {"status": "ok", "accepted": 1})
        snap = cache.snapshot(ownership)
        self.assertIn("camera_100", snap["cameras"])
        self.assertEqual(snap["cameras"]["camera_100"]["detections"][0]["label"], "person")

        # 담당 세대가 바뀌면 이전 세대 박스는 노출하지 않는다.
        active["epoch"] = 6
        self.assertEqual(cache.snapshot(ownership)["cameras"], {})

        # TTL 3초가 지나면 만료 정리된다.
        active["epoch"] = 5
        now[0] = 104.0
        self.assertEqual(cache.snapshot(ownership)["cameras"], {})

    def test_controller_http_endpoints_and_404_tolerant_agent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            registry = NodeRegistry(
                root / "nodes.sqlite3",
                allow_real_resources=True,
                allow_remote_nodes=False,
                allow_real_services=True,
            )
            ownership = EdgeOwnershipStore(root / "ownership", registry)
            node_tok = "n" * 40
            reader_tok = "r" * 40
            control_tok = "c" * 40
            consumer_tok = "u" * 40
            server = create_controller_server(
                registry,
                ownership,
                {"jetson-a": node_tok},
                reader_tok,
                control_tok,
                consumer_tok,
                host="127.0.0.1",
                port=0,
            )
            thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
            thread.start()
            try:
                port = server.server_port
                node_client = RegistryClient(f"http://127.0.0.1:{port}", node_tok)
                reader_client = RegistryClient(f"http://127.0.0.1:{port}", reader_tok)
                code, body = node_client.request(
                    "POST",
                    "/v1/nodes/jetson-a/detections",
                    {
                        "cameras": {
                            "camera_100": {
                                "node_id": "jetson-a",
                                "camera_id": "camera_100",
                                "assignment_id": "assign-1",
                                "epoch": 1,
                                "session_id": "sess-1",
                                "supervisor_boot_id": "boot-1",
                                "observed_at": "2026-12-09T06:00:00+00:00",
                                "frame_width": 1920,
                                "frame_height": 1080,
                                "detections": [{"label": "person", "confidence": 0.85, "box": [0.1, 0.1, 0.2, 0.3], "object_id": 2}],
                            }
                        }
                    },
                )
                self.assertEqual(code, 200)
                self.assertEqual(body["accepted"], 1)

                # 담당권이 아직 없으므로 GET /v1/detections는 빈 cameras를 반환한다.
                code, snap = reader_client.request("GET", "/v1/detections")
                self.assertEqual(code, 200)
                self.assertEqual(snap["cameras"], {})

                # 구버전 제어기(404)로 전송해도 MultiControllerNodeAgent는 예외 없이 계속 동작한다.
                class _OldControllerClient:
                    def request(self, method, path, payload=None):
                        return 404, {"error": "not_found"}

                source = SimpleNamespace(
                    node_id="jetson-a",
                    interval=0.5,
                    boot_id="boot-1",
                    simulation=False,
                    node_ip="127.0.0.1",
                    capabilities=[],
                    collect_live_detections=lambda: {
                        "cameras": {
                            "camera_100": {
                                "node_id": "jetson-a",
                                "camera_id": "camera_100",
                                "assignment_id": "assign-1",
                                "epoch": 1,
                                "session_id": "sess-1",
                                "supervisor_boot_id": "boot-1",
                                "observed_at": "2026-12-09T06:00:00+00:00",
                                "detections": [],
                            }
                        }
                    },
                )
                multi = MultiControllerNodeAgent(source, {"ctrl-a": node_client, "ctrl-old": _OldControllerClient()})
                multi.push_live_detections_once()
                self.assertGreaterEqual(server.live_detections.owner_ttl_seconds, 1.5)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)
                ownership.close()

    def test_offline_peer_controllers_do_not_stall_online_live_detection_pushes(self):
        # 반출·장애로 오프라인인 피어 제어기(예: 0.6~1.0초 connect timeout)가 있어도
        # 온라인 제어기로 가는 실시간 OSD 박스 푸시가 블로킹되거나 스레드가 누적되지 않아야 한다.
        online_calls = []
        offline_calls = {"ctrl-b": 0, "ctrl-d": 0}
        lock = threading.Lock()

        class _FastOnlineClient:
            def request(self, method, path, payload=None):
                with lock:
                    online_calls.append((method, path, payload))
                return 200, {"status": "ok", "accepted": 1}

        class _SlowOfflineClient:
            def __init__(self, name):
                self.name = name

            def request(self, method, path, payload=None):
                with lock:
                    offline_calls[self.name] += 1
                time.sleep(0.5)
                raise TimeoutError("timed out")

        seq = [0]

        def _collect():
            seq[0] += 1
            return {
                "cameras": {
                    "camera_100": {
                        "node_id": "jetson-a",
                        "camera_id": "camera_100",
                        "assignment_id": "assign-1",
                        "epoch": seq[0],
                        "session_id": "sess-1",
                        "supervisor_boot_id": "boot-1",
                        "observed_at": "2026-12-09T06:00:00+00:00",
                        "detections": [],
                    }
                }
            }

        source = SimpleNamespace(
            node_id="jetson-a",
            interval=0.5,
            boot_id="boot-1",
            simulation=False,
            node_ip="127.0.0.1",
            capabilities=[],
            collect_live_detections=_collect,
        )
        multi = MultiControllerNodeAgent(
            source,
            {
                "ctrl-a": _FastOnlineClient(),
                "ctrl-b": _SlowOfflineClient("ctrl-b"),
                "ctrl-d": _SlowOfflineClient("ctrl-d"),
            },
        )
        try:
            started = time.monotonic()
            for _ in range(5):
                multi.push_live_detections_once(wait_timeout=0.05)
            elapsed = time.monotonic() - started
            self.assertLess(elapsed, 0.25)
            self.assertEqual(len(online_calls), 5)
            with lock:
                self.assertEqual(offline_calls["ctrl-b"], 1)
                self.assertEqual(offline_calls["ctrl-d"], 1)
        finally:
            close_fn = getattr(multi, "_close_detection_executor", None)
            if callable(close_fn):
                close_fn()


class TestArchiveScaleAndProxyDisconnect(unittest.TestCase):
    def test_archive_budget_and_background_fresh_window(self):
        self.assertGreaterEqual(archive_api.MAX_INDEX_ENTRIES, 300000)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "archive"
            (root / ".receipts").mkdir(parents=True)
            stop, worker = archive_api.start_background_indexer(root, interval=15.0)
            try:
                db_key = str((root.with_name(root.name + "-Search") / "events-v2.sqlite3").resolve())
                self.assertEqual(archive_api._BACKGROUND_INDEX_INTERVAL.get(db_key), 15.0)
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline and db_key not in archive_api._BACKGROUND_WARMED_AT:
                    time.sleep(0.05)
                self.assertIn(db_key, archive_api._BACKGROUND_WARMED_AT)
            finally:
                stop.set()
                if worker is not None:
                    worker.join(timeout=3)

    def test_tls_proxy_suppresses_client_eof_traceback(self):
        srv = tls_reverse_proxy.BoundedTLSHTTPServer.__new__(tls_reverse_proxy.BoundedTLSHTTPServer)
        buf = io.StringIO()
        with patch("sys.stderr", buf):
            try:
                raise ssl.SSLEOFError(8, "EOF occurred in violation of protocol")
            except ssl.SSLEOFError:
                srv.handle_error(None, ("127.0.0.1", 12345))
        self.assertEqual(buf.getvalue(), "")

        # _send_json_error도 닫힌 소켓에서 예외를 전파하지 않는다.
        handler = tls_reverse_proxy.ReverseProxyHandler.__new__(tls_reverse_proxy.ReverseProxyHandler)
        handler.command = "GET"
        handler.request_version = "HTTP/1.1"
        handler.close_connection = False
        handler.send_response = lambda *a, **kw: None
        handler.send_header = lambda *a, **kw: None
        handler.end_headers = lambda: None
        handler.wfile = SimpleNamespace(write=lambda _b: (_ for _ in ()).throw(BrokenPipeError()))
        handler._send_json_error(502, "upstream_unavailable")
        self.assertTrue(handler.close_connection)
        # 불필요한 소켓 경고 방지용 import 참조 확인
        self.assertTrue(hasattr(socket, "AF_INET"))

    def test_standalone_console_css_rules_match_unified_layout(self):
        # 현장 단독 모드에서 개요·설정 탭 숨김, 라이브 경고창 1열 붕괴, 중복 로그인 바 노출 회귀를 차단한다.
        html_path = Path(__file__).resolve().parents[1] / "deploy/minipc-storage/public-demo.html"
        html = html_path.read_text(encoding="utf-8")
        self.assertIn(
            '.archive-only:is([data-edge-gateway="enabled"], [data-standalone-console="enabled"]) '
            '#tab-live .monitoring-layout { grid-template-columns: 280px minmax(0, 1fr);',
            html,
        )
        self.assertIn(
            '.archive-only:is([data-edge-gateway="enabled"], [data-standalone-console="enabled"]) '
            '.tab.active:not(#tab-archive):not(#tab-live) { display: grid;',
            html,
        )
        self.assertIn(
            'body.archive-only:is([data-edge-gateway="enabled"], [data-standalone-console="enabled"]) '
            '[data-live-login]',
            html,
        )
        self.assertIn(
            '.archive-only:not([data-edge-gateway="enabled"]):not([data-standalone-console="enabled"]) '
            '.nav button.active { order: -1;',
            html,
        )


if __name__ == "__main__":
    unittest.main()
