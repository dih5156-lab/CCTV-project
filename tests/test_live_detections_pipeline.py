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

    def test_helmet_sgie_selects_single_upper_roi_head_and_keeps_plan_b_boxes(self):
        import src.core.deepstream_processor as ds_mod

        proc = DeepStreamProcessor.__new__(DeepStreamProcessor)
        proc._helmet_gie_id = 2
        proc._feature_flags_for_camera = lambda _cam: {"use_helmet": True}
        proc._filter_detections_for_camera = lambda dets, _cam: list(dets)
        proc._event_type_for_label = lambda lbl: EventType.HEAD if lbl == "head" else EventType.HELMET
        proc._add_osd_overlays = lambda *_a, **_kw: None

        tensor_upright = SimpleNamespace(unique_id=2)
        tensor_horizontal = SimpleNamespace(unique_id=2)

        def _fake_from_tensor(tensor, _frame, roi_size=None):
            if tensor is tensor_upright:
                # 직립 인물 ROI(300x600): 하단 손/몸통 고신뢰 오탐(cy=0.775) + 상단 중복 오탐(0.66) + 실제 머리(0.82)
                return [
                    {"box": (40, 420, 80, 90), "label": "head", "class_id": 1, "confidence": 0.89},
                    {"box": (70, 30, 110, 120), "label": "head", "class_id": 1, "confidence": 0.82},
                    {"box": (180, 50, 50, 60), "label": "head", "class_id": 1, "confidence": 0.66},
                ]
            # 숙이거나 넘어진 가로형 ROI(480x280): 하단 y에 위치한 실제 머리(0.78)는 유지하고 보조 중복(0.71)만 제거
            return [
                {"box": (320, 160, 90, 90), "label": "helmet", "class_id": 0, "confidence": 0.78},
                {"box": (10, 150, 70, 70), "label": "head", "class_id": 1, "confidence": 0.71},
            ]

        proc._detections_from_tensor = _fake_from_tensor
        obj1 = SimpleNamespace(
            object_id=101,
            rect_params=SimpleNamespace(left=340.0, top=405.0, width=300.0, height=600.0),
            obj_user_meta_list=SimpleNamespace(
                data=SimpleNamespace(base_meta=SimpleNamespace(meta_type=100), user_meta_data=tensor_upright),
                next=None,
            ),
        )
        obj2 = SimpleNamespace(
            object_id=102,
            rect_params=SimpleNamespace(left=900.0, top=500.0, width=480.0, height=280.0),
            obj_user_meta_list=SimpleNamespace(
                data=SimpleNamespace(base_meta=SimpleNamespace(meta_type=100), user_meta_data=tensor_horizontal),
                next=None,
            ),
        )
        frame = SimpleNamespace(
            source_id=0,
            frame_num=12,
            buf_pts=1_000_000,
            obj_meta_list=SimpleNamespace(data=obj1, next=SimpleNamespace(data=obj2, next=None)),
        )
        fake_pyds = SimpleNamespace(
            NVDSINFER_TENSOR_OUTPUT_META=100,
            NvDsObjectMeta=SimpleNamespace(cast=lambda x: x),
            NvDsUserMeta=SimpleNamespace(cast=lambda x: x),
            NvDsInferTensorMeta=SimpleNamespace(cast=lambda x: x),
        )
        emitted = []
        with patch.object(ds_mod, "pyds", fake_pyds):
            count = proc._emit_helmet_object_events(
                object(), frame, "camera_100", emit=lambda _cam, evs: emitted.extend(evs)
            )
        self.assertEqual(count, 2)
        self.assertEqual(len(emitted), 2)
        by_id = {ev.object_id: ev for ev in emitted}
        self.assertEqual(by_id[101].event_type, EventType.HEAD)
        self.assertEqual((by_id[101].x, by_id[101].y, by_id[101].width, by_id[101].height), (410, 435, 110, 120))
        self.assertEqual(by_id[102].event_type, EventType.HELMET)
        self.assertEqual((by_id[102].x, by_id[102].y, by_id[102].width, by_id[102].height), (1220, 660, 90, 90))

        # 방안 B: 비낙상 인물은 전신(person) 1개 + 머리(head/helmet) 최대 1개를 분리 유지하되 동일 역할 중복은 제거한다.
        live_inputs = [
            DetectionEvent(EventType.PERSON, 340, 405, 300, 600, 0.92, 100.0, object_id=101),
            DetectionEvent(EventType.PERSON, 342, 406, 298, 598, 0.61, 100.0, object_id=101),
            by_id[101],
            DetectionEvent(EventType.HEAD, 520, 455, 50, 60, 0.66, 100.0, object_id=101),
            DetectionEvent(EventType.PERSON, 900, 500, 480, 280, 0.85, 100.0, object_id=102),
            by_id[102],
        ]
        proc._record_live_detections("camera_100", live_inputs, infer_done=True)
        dets = proc.get_live_detections("camera_100")["cameras"]["camera_100"]["detections"]
        self.assertEqual(
            [(d["label"], d["object_id"], d["confidence"]) for d in dets],
            [
                ("head", 101, 0.82),
                ("helmet", 102, 0.78),
                ("person", 101, 0.92),
                ("person", 102, 0.85),
            ],
        )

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

    def test_background_indexed_history_page_never_blocks_on_sync_lock_and_backfills_incidents(self):
        import hashlib
        import sqlite3

        def _store_batch(
            root: Path, batch_id: str, events: list[dict], *, origin: str = "site-a", camera_id: str = "camera_100"
        ) -> None:
            data = "".join(json.dumps(ev) + "\n" for ev in events).encode("utf-8")
            manifest = {
                "version": 1,
                "batch_id": batch_id,
                "image_references": {},
                "camera_origin": {"origin_id": origin, "camera_id": camera_id},
                "files": [{"path": "detections.jsonl", "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}],
            }
            raw = json.dumps(manifest).encode("utf-8")
            digest = hashlib.sha256(raw).hexdigest()
            archive_api.receive.receive("Status", batch_id, digest, root)
            inc = root / ".incoming" / batch_id
            (inc / "manifest.json").write_bytes(raw)
            (inc / "detections.jsonl").write_bytes(data)
            archive_api.receive.receive("Commit", batch_id, digest, root)

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            root = home / "CCTV-Data"
            with patch.object(archive_api.receive.Path, "home", return_value=home):
                _store_batch(
                    root,
                    f"{1:032x}",
                    [
                        {
                            "payload": {
                                "kind": "event",
                                "edge": {"node_id": "jetson-a", "camera_id": "camera_100"},
                                "event": {"camera_id": "camera_100", "event_id": "ev-1", "type": "head", "confidence": 0.81},
                            }
                        }
                    ],
                )
                time.sleep(0.01)
                _store_batch(
                    root,
                    f"{2:032x}",
                    [
                        {
                            "payload": {
                                "topic": "cctv/rules/intrusion/filtered",
                                "event": {"camera_id": "camera_100", "event_id": "ev-1", "type": "head", "confidence": 0.81},
                            }
                        },
                        {
                            "payload": {
                                "kind": "event",
                                "edge": {"node_id": "jetson-a", "camera_id": "camera_100"},
                                "event": {"camera_id": "camera_100", "event_id": "ev-2", "type": "fall_detected", "confidence": 0.93},
                            }
                        },
                    ],
                )

                search_db = home / "CCTV-Data-Search" / "events-v2.sqlite3"
                self.assertTrue(archive_api.warm_search_index(root))
                self.assertTrue(search_db.is_file())

                # 구형 DB(incidents 요약 테이블 없음)에서 업그레이드될 때 원본 재파싱 없이 자동 백필되어야 한다.
                with sqlite3.connect(search_db) as conn:
                    conn.execute("DROP TABLE IF EXISTS incidents")
                self.assertTrue(archive_api.warm_search_index(root))
                with sqlite3.connect(search_db) as conn:
                    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                    self.assertIn("incidents", tables)

                stop, worker = archive_api.start_background_indexer(root, interval=15.0)
                try:
                    db_key = str(search_db.resolve())
                    # warmed_at이 만료된 상태이고 백그라운드 색인기가 _index_sync_lock을 점유 중이어도
                    # 조회 스레드는 락 대기 없이 WAL 읽기 스냅샷으로 즉시 응답해야 한다.
                    archive_api._BACKGROUND_WARMED_AT[db_key] = 0.0
                    sync_lock = archive_api._index_sync_lock(search_db)
                    results = {}
                    errors = []

                    def _run_queries():
                        try:
                            results["inc"] = archive_api.history_page(
                                archive_api.Reader(root),
                                {"history": True, "incidents": True, "limit": 50, "offset": 0},
                            )
                            results["flt"] = archive_api.history_page(
                                archive_api.Reader(root),
                                {"history": True, "incidents": True, "event_type": "head", "limit": 50, "offset": 0},
                            )
                            results["hist"] = archive_api.history_page(
                                archive_api.Reader(root),
                                {"history": True, "limit": 25, "offset": 0},
                            )
                        except BaseException as exc:  # noqa: BLE001
                            errors.append(exc)

                    with sync_lock, patch.object(
                        archive_api, "_sync_search_index", side_effect=AssertionError("HTTP query blocked on sync")
                    ), patch.object(
                        archive_api.os, "fsync", side_effect=AssertionError("read-only query called os.fsync")
                    ):
                        t0 = time.monotonic()
                        q_thread = threading.Thread(target=_run_queries, daemon=True)
                        q_thread.start()
                        q_thread.join(timeout=1.5)
                        elapsed = time.monotonic() - t0

                    self.assertFalse(q_thread.is_alive(), "history_page가 _index_sync_lock에서 블로킹됨")
                    if errors:
                        raise errors[0]
                    items_inc, total_inc = results["inc"]
                    items_flt, total_flt = results["flt"]
                    items_hist, total_hist = results["hist"]

                    self.assertLess(elapsed, 0.5)
                    self.assertEqual(total_inc, 2)
                    self.assertEqual([it["event_id"] for it in items_inc], ["ev-2", "ev-1"])
                    self.assertEqual(items_inc[1]["incident"]["record_count"], 2)
                    self.assertEqual((total_flt, [it["event_id"] for it in items_flt]), (1, ["ev-1"]))
                    self.assertEqual(total_hist, 3)
                    self.assertEqual(len(items_hist), 3)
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
