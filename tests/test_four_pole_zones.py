"""4폴 위험구역·인파분석 종단간 연동(MiniPC ↔ etcd ↔ Jetson DeepStream) 회귀 시험."""

from __future__ import annotations

import http.client
import io
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.core.deepstream_processor import DeepStreamProcessor
from src.core.events import DetectionEvent, EventType
from src.services.edge_controller_api import (
    LiveDetectionCache,
    create_controller_server,
)
from src.services.edge_node_agent import (
    JetsonNodeAgent,
    MultiControllerNodeAgent,
    RegistryClient,
)
from src.services.edge_orchestrator import NodeRegistry, RegistryError
from src.services.edge_ownership import (
    EdgeOwnershipStore,
    scale_zones_for_frame,
    validate_camera_zones,
)
from src.services.edge_service import EdgeServiceHandler
from src.services.edge_shared_owner.owner_http_store import SharedOwnerStore
from src.services.edge_shared_owner.partitioned_storage import PartitionedStore
from src.services.processor_metrics import start_processor_metrics_server
from src.utils.zone_detection import ZoneManager

MINIPC_DIR = Path(__file__).resolve().parents[1] / "deploy/minipc-storage"
if str(MINIPC_DIR) not in sys.path:
    sys.path.insert(0, str(MINIPC_DIR))

import archive_api  # noqa: E402

SAMPLE_ZONES = [
    {
        "id": "zone_1",
        "name": "출입금지 구역",
        "type": "polygon",
        "mode": "danger",
        "polygon": [[100, 100], [500, 100], [500, 500], [100, 500]],
        "frame_width": 1280,
        "frame_height": 720,
    },
    {
        "id": "zone_2",
        "name": "광장 인파",
        "type": "polygon",
        "mode": "crowd_count",
        "polygon": [[600, 100], [1200, 100], [1200, 700], [600, 700]],
        "count_classes": ["person"],
        "count_threshold": 2,
        "alert_cooldown": 5.0,
        "frame_width": 1280,
        "frame_height": 720,
    },
]


class _FakePartitionedStoreBackend:
    """PartitionedStore.zones_config 단위 검증용 인메모리 etcd 모형."""

    def __init__(self, boot_id: str) -> None:
        self.boot_id = boot_id
        self.rev = 1
        self.data = {
            "control": (
                {"controller_boot_id": boot_id, "state": {"controller_boot_id": boot_id}},
                1,
            )
        }

    def read(self, key: str):
        return self.data.get(key, (None, 0))

    def _commit(self, checks, writes):
        for key, expected_rev in checks.items():
            _, current_rev = self.read(key)
            if current_rev != expected_rev:
                return None
        self.rev += 1
        for key, value in writes.items():
            self.data[key] = (value, self.rev)
        return self.rev


class TestZoneValidationAndStorage(unittest.TestCase):
    def test_validate_and_scale_zones(self):
        cleaned = validate_camera_zones(SAMPLE_ZONES)
        self.assertEqual(len(cleaned), 2)
        self.assertEqual(cleaned[1]["count_threshold"], 2)
        self.assertEqual(cleaned[0]["frame_width"], 1280)

        # 1280x720 편집 좌표를 1920x1080 DeepStream streammux 좌표로 정확히 비례 변환해야 한다.
        scaled = scale_zones_for_frame(cleaned, 1920, 1080)
        self.assertEqual(scaled[0]["polygon"], [[150, 150], [750, 150], [750, 750], [150, 750]])
        self.assertEqual(scaled[0]["frame_width"], 1920)
        self.assertEqual(scaled[0]["frame_height"], 1080)

        # 점 2개 이하, 잘못된 모드, 중복 ID는 모두 400으로 거부해야 한다.
        with self.assertRaises(RegistryError):
            validate_camera_zones([{"id": "z1", "mode": "danger", "polygon": [[0, 0], [10, 10]]}])
        with self.assertRaises(RegistryError):
            validate_camera_zones([{"id": "z1", "mode": "invalid_mode", "polygon": [[0, 0], [10, 0], [10, 10]]}])
        with self.assertRaises(RegistryError):
            validate_camera_zones([
                {"id": "z1", "mode": "danger", "polygon": [[0, 0], [10, 0], [10, 10]]},
                {"id": "z1", "mode": "danger", "polygon": [[0, 0], [20, 0], [20, 20]]},
            ])

    def test_sqlite_and_partitioned_store_zones_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            registry = NodeRegistry(
                root / "nodes.sqlite3",
                allow_real_resources=True,
                allow_remote_nodes=False,
                allow_real_services=True,
            )
            store = EdgeOwnershipStore(root / "ownership", registry)
            try:
                empty = store.zones_config("camera_100")
                self.assertEqual(empty["zones"], [])
                self.assertEqual(empty["version"], 0)

                saved = store.zones_config("camera_100", SAMPLE_ZONES)
                self.assertEqual(saved["version"], 1)
                self.assertEqual(len(saved["zones"]), 2)

                all_zones = store.zones_config()
                self.assertIn("camera_100", all_zones["cameras"])

                cleared = store.zones_config("camera_100", [])
                self.assertEqual(cleared["version"], 2)
                self.assertEqual(cleared["zones"], [])
            finally:
                store.close()

        # etcd PartitionedStore CAS 및 SharedOwnerStore 위임 경로도 동일 계약을 지켜야 한다.
        ps = PartitionedStore.__new__(PartitionedStore)
        fake = _FakePartitionedStoreBackend("boot-a")
        ps.read = fake.read
        ps._commit = fake._commit
        ps.clock = lambda: 1700000000.0

        res = ps.zones_config("boot-a", "camera_200", SAMPLE_ZONES)
        self.assertEqual(res["version"], 1)
        self.assertEqual(len(res["zones"]), 2)
        all_docs = ps.zones_config("boot-a")
        self.assertEqual(all_docs["cameras"]["camera_200"]["version"], 1)

        # 만료된 controller_boot_id는 409로 거부한다.
        with self.assertRaises(RegistryError) as ctx:
            ps.zones_config("stale-boot", "camera_200")
        self.assertEqual(ctx.exception.status, 409)

        owner = SharedOwnerStore.__new__(SharedOwnerStore)
        owner.boot_id = "boot-a"
        owner.store = ps
        owner._control = lambda: None
        owner._call = lambda fn, *a, **kw: fn(*a, **kw)
        self.assertEqual(owner.zones_config("camera_200")["version"], 1)


class TestControllerAndDeepStreamUnifiedZones(unittest.TestCase):
    def test_controller_zone_routes_auth_and_zone_counts_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            registry = NodeRegistry(
                root / "nodes.sqlite3",
                allow_real_resources=True,
                allow_remote_nodes=False,
                allow_real_services=True,
            )
            ownership = EdgeOwnershipStore(root / "ownership", registry)
            node_a_tok = "a" * 40
            node_b_tok = "b" * 40
            reader_tok = "r" * 40
            control_tok = "c" * 40
            auto_tok = "m" * 40
            consumer_tok = "u" * 40
            server = create_controller_server(
                registry,
                ownership,
                {"jetson-a": node_a_tok, "jetson-b": node_b_tok},
                reader_tok,
                control_tok,
                consumer_tok,
                automatic_mode_token=auto_tok,
                host="127.0.0.1",
                port=0,
            )
            thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
            thread.start()
            try:
                port = server.server_port
                reader_c = RegistryClient(f"http://127.0.0.1:{port}", reader_tok)
                auto_c = RegistryClient(f"http://127.0.0.1:{port}", auto_tok)
                node_a_c = RegistryClient(f"http://127.0.0.1:{port}", node_a_tok)
                node_b_c = RegistryClient(f"http://127.0.0.1:{port}", node_b_tok)

                # reader 토큰으로는 구역 수정 불가(401).
                code, _ = reader_c.request("POST", "/v1/zones/camera_100", {"zones": SAMPLE_ZONES})
                self.assertEqual(code, 401)

                # automatic_mode 운영자 토큰으로 구역 저장 성공.
                code, saved = auto_c.request("POST", "/v1/zones/camera_100", {"zones": SAMPLE_ZONES})
                self.assertEqual(code, 200)
                self.assertEqual(saved["version"], 1)

                # reader 토큰은 /v1/zones 조회 가능.
                code, snap = reader_c.request("GET", "/v1/zones")
                self.assertEqual(code, 200)
                self.assertEqual(len(snap["cameras"]["camera_100"]["zones"]), 2)

                # 노드 에이전트는 자기 노드 토큰으로 /v1/nodes/<node_id>/zones 조회 가능, 타 노드 경로는 401.
                code, node_snap = node_a_c.request("GET", "/v1/nodes/jetson-a/zones")
                self.assertEqual(code, 200)
                self.assertEqual(node_snap["cameras"]["camera_100"]["version"], 1)
                code, _ = node_b_c.request("GET", "/v1/nodes/jetson-a/zones")
                self.assertEqual(code, 401)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)
                ownership.close()

        # LiveDetectionCache는 zone_counts를 검증해 스냅샷에 그대로 통과시켜야 한다.
        cache = LiveDetectionCache(ttl_seconds=5.0)
        active = {
            "node_id": "jetson-a",
            "camera_id": "camera_100",
            "assignment_id": "assign-1",
            "epoch": 2,
            "session_id": "sess-1",
            "supervisor_boot_id": "boot-a",
        }
        own = SimpleNamespace(camera=lambda cid: {"active": active if cid == "camera_100" else None})
        cache.update(
            "jetson-a",
            {
                "cameras": {
                    "camera_100": {
                        **active,
                        "observed_at": "2026-12-09T08:00:00+00:00",
                        "frame_width": 1920,
                        "frame_height": 1080,
                        "detections": [{"label": "person", "confidence": 0.9, "box": [0.5, 0.4, 0.1, 0.3], "object_id": 1}],
                        "zone_counts": {"zone_2": 3},
                    }
                }
            },
        )
        snap = cache.snapshot(own)
        self.assertEqual(snap["cameras"]["camera_100"]["zone_counts"], {"zone_2": 3})

    def test_deepstream_apply_live_zones_and_single_pass_pose_plus_helmet(self):
        proc = DeepStreamProcessor.__new__(DeepStreamProcessor)
        proc._cameras = {"camera_100": {"zones_data": []}}
        proc.config = SimpleNamespace(zones_config=None)
        proc.zone_manager = None
        proc._crop_pose_enabled = False
        proc.track_manager = SimpleNamespace(update=lambda cam, evs: (evs, []))
        proc.violation_filter = SimpleNamespace(filter=lambda cam, evs: evs)
        proc._assign_synthetic_object_ids = lambda cam, evs: evs
        proc._submit_face_work = lambda cam, evs: None
        proc._observe_prepared_pose_events = lambda cam, evs: None
        proc._increment_stat = lambda key, delta=1: None
        proc._feature_flags_for_camera = lambda cam: {"use_person": True, "use_helmet": True, "use_pose": True}
        proc._event_type_for_label = lambda lbl: EventType.PERSON
        proc._detections_from_tensor = lambda *a, **kw: []
        proc._add_osd_overlays = lambda *a, **kw: None
        proc._object_meta_events_from_frame = lambda *a, **kw: []

        enqueued_zone_events = []
        enqueued_regular_events = []
        proc._enqueue_zone_events = lambda cam, zevs: enqueued_zone_events.extend(zevs)
        proc._enqueue_event_or_defer_fall_aux = lambda cam, ev: enqueued_regular_events.append(ev)

        # 1280x720 편집 구역을 실시간 반영하면 1920x1080 streammux 좌표로 자동 스케일링되어야 한다.
        self.assertTrue(proc.apply_live_zones("camera_100", SAMPLE_ZONES))
        self.assertIsInstance(proc.zone_manager, ZoneManager)
        self.assertEqual(
            proc._cameras["camera_100"]["zones_data"][0]["polygon"],
            [[150, 150], [750, 150], [750, 750], [150, 750]],
        )

        # 같은 프레임에서 pose(person 2명)와 helmet(head 1건)이 연속 emit되어도
        # check_zones는 프레임당 정확히 1회만 호출되어 crowd_counts가 0으로 초기화되지 않아야 한다.
        p1_danger = DetectionEvent(EventType.PERSON, x=300, y=300, width=100, height=200, confidence=0.9, timestamp=10.0, object_id=1)
        p2_crowd = DetectionEvent(EventType.PERSON, x=1100, y=300, width=100, height=200, confidence=0.9, timestamp=10.0, object_id=2)
        p3_crowd = DetectionEvent(EventType.PERSON, x=1300, y=350, width=100, height=200, confidence=0.9, timestamp=10.0, object_id=3)
        head_ev = DetectionEvent(EventType.HEAD, x=1110, y=300, width=50, height=50, confidence=0.85, timestamp=10.0, object_id=2)

        def fake_emit_tensor(**kwargs):
            kwargs["apply_existing_event_pipeline"]("camera_100", [p1_danger, p2_crowd, p3_crowd])
            return 3

        def fake_emit_helmet(batch_meta, frame_meta, camera_name, emit):
            emit(camera_name, [head_ev])
            return 1

        proc._emit_helmet_object_events = fake_emit_helmet
        check_calls = []
        orig_check = proc.zone_manager.check_zones

        def counting_check(cam, evs):
            check_calls.append(len(evs))
            return orig_check(cam, evs)

        proc.zone_manager.check_zones = counting_check

        with patch("src.core.deepstream_processor.emit_tensor_events", side_effect=fake_emit_tensor):
            detected = proc._emit_tensor_events(None, SimpleNamespace(bInferDone=True), "camera_100")

        self.assertEqual(detected, 4)
        self.assertEqual(len(check_calls), 1)
        event_types = {ze.event_type for ze in enqueued_zone_events}
        self.assertIn("zone_entered", event_types)
        self.assertIn("crowd_warning", event_types)
        # 라이브 탐지 스냅샷에 정확한 인파 수(2명)가 실려야 한다.
        snap = proc.get_live_detections("camera_100")
        self.assertEqual(snap["cameras"]["camera_100"]["zone_counts"], {"zone_2": 2})

        # processor_metrics POST /zones도 apply_live_zones를 무중단 호출해야 한다.
        proc.get_stats = lambda: {"frames_processed": 5}
        with patch.dict("os.environ", {"METRICS_HOST": "127.0.0.1"}):
            server, thread = start_processor_metrics_server(proc, 0)
        try:
            host, port = server.server_address[:2]
            raw = json.dumps({"camera_id": "camera_100", "zones": []}).encode("utf-8")
            conn = http.client.HTTPConnection(host, port, timeout=5)
            try:
                conn.request("POST", "/zones", body=raw, headers={"Content-Type": "application/json", "Content-Length": str(len(raw))})
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(body["ok"])
                self.assertEqual(body["zone_count"], 0)
            finally:
                conn.close()
            self.assertEqual(proc._cameras["camera_100"]["zones_data"], [])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_buffer_probe_batch_path_evaluates_zones_once_without_storm(self):
        """실제 DeepStream process_batch_frames 경로(비None emit)에서도 프레임당 1회만 구역을 평가해야 한다."""
        from src.core._deepstream_event_factory import process_batch_frames

        proc = DeepStreamProcessor.__new__(DeepStreamProcessor)
        proc._cameras = {"camera_200": {"zones_data": []}}
        proc.config = SimpleNamespace(zones_config=None)
        proc.zone_manager = None
        proc._crop_pose_enabled = False
        proc.track_manager = SimpleNamespace(update=lambda cam, evs: (evs, []))
        proc.violation_filter = SimpleNamespace(filter=lambda cam, evs: evs)
        proc._assign_synthetic_object_ids = lambda cam, evs: evs
        proc._submit_face_work = lambda cam, evs: None
        proc._observe_prepared_pose_events = lambda cam, evs: None
        proc._increment_stat = lambda key, delta=1: None
        proc._feature_flags_for_camera = lambda cam: {"use_person": True, "use_helmet": True, "use_pose": True}
        proc._event_type_for_label = lambda lbl: EventType.PERSON
        proc._detections_from_tensor = lambda *a, **kw: []
        proc._add_osd_overlays = lambda *a, **kw: None
        proc._object_meta_events_from_frame = lambda *a, **kw: []

        enqueued_zones = []
        proc._enqueue_zone_events = lambda cam, zevs: enqueued_zones.extend(zevs)
        proc._enqueue_event_or_defer_fall_aux = lambda cam, ev: True
        self.assertTrue(proc.apply_live_zones("camera_200", SAMPLE_ZONES))

        p1 = DetectionEvent(EventType.PERSON, x=300, y=300, width=100, height=200, confidence=0.9, timestamp=10.0, object_id=1)
        p2 = DetectionEvent(EventType.PERSON, x=1100, y=300, width=100, height=200, confidence=0.9, timestamp=10.0, object_id=2)
        p3 = DetectionEvent(EventType.PERSON, x=1300, y=350, width=100, height=200, confidence=0.9, timestamp=10.0, object_id=3)
        h1 = DetectionEvent(EventType.HEAD, x=1110, y=300, width=50, height=50, confidence=0.85, timestamp=10.0, object_id=2)

        def fake_emit_tensor(**kwargs):
            kwargs["apply_existing_event_pipeline"]("camera_200", [p1, p2, p3])
            return 3

        proc._emit_helmet_object_events = lambda bm, fm, cam, emit: (emit(cam, [h1]), 1)[1]
        check_calls = []
        orig_check = proc.zone_manager.check_zones
        proc.zone_manager.check_zones = lambda cam, evs: (check_calls.append(len(evs)), orig_check(cam, evs))[1]

        frame_zone_inputs = {}
        frame_infer_done = {}

        def _prep(fm, cam):
            frame_zone_inputs[cam] = []
            frame_infer_done[cam] = bool(getattr(fm, "bInferDone", True))

        def _apply(cam, evs):
            filtered = proc._apply_existing_event_pipeline(cam, evs, skip_zones=True)
            if filtered:
                frame_zone_inputs.setdefault(cam, []).extend(filtered)

        def _finish(fm, cam):
            counts = proc._evaluate_frame_zones(cam, frame_zone_inputs.pop(cam, []), infer_done=frame_infer_done.pop(cam, True))
            proc._update_live_zone_counts(cam, counts)

        fake_pyds = SimpleNamespace(NvDsFrameMeta=SimpleNamespace(cast=lambda data: data))
        for frame_num in (1, 2):
            fmeta = SimpleNamespace(source_id=0, frame_num=frame_num, bInferDone=True)
            node = SimpleNamespace(data=fmeta, next=None)
            bmeta = SimpleNamespace(frame_meta_list=node)
            with patch("src.core.deepstream_processor.emit_tensor_events", side_effect=fake_emit_tensor):
                process_batch_frames(
                    batch_meta=bmeta,
                    pyds_module=fake_pyds,
                    pad_to_camera={0: "camera_200"},
                    frames_processed=frame_num - 1,
                    tensor_probe_warned=False,
                    cleanup_interval=1000,
                    cleanup_callback=lambda: None,
                    emit_tensor_events_for_frame=proc._emit_tensor_events,
                    object_meta_events_for_frame=lambda fm, cam: [],
                    apply_existing_event_pipeline=_apply,
                    tensor_warn_log=lambda cam: None,
                    prepare_frame=_prep,
                    finish_frame=_finish,
                )

        # 2개 프레임에서 check_zones는 정확히 2회만 호출되고 zone_entered가 재폭주하지 않아야 한다.
        self.assertEqual(len(check_calls), 2)
        entered = [ze for ze in enqueued_zones if ze.event_type == "zone_entered"]
        exited = [ze for ze in enqueued_zones if ze.event_type == "zone_exited"]
        self.assertEqual(len(entered), 1)
        self.assertEqual(len(exited), 0)
        self.assertEqual(proc.get_live_detections("camera_200")["cameras"]["camera_200"]["zone_counts"], {"zone_2": 2})


class TestAgentFailoverResyncAndMiniPCStandaloneZones(unittest.TestCase):
    def test_node_agent_syncs_and_resyncs_on_failover_session_change(self):
        posted = []

        class _FakeServiceClient:
            def request(self, method, path, payload=None):
                posted.append((method, path, payload))
                return 200, {"ok": True, "camera_id": payload["camera_id"], "version": payload["version"]}

        agent = JetsonNodeAgent(
            None,
            "jetson-c",
            node_ip="127.0.0.1",
            service_clients={"camera_100": _FakeServiceClient()},
        )
        with agent._running_lock:
            agent._running_cameras = {"camera_100"}
            agent._running_sessions = {"camera_100": "sess-1"}

        zones_map = {"camera_100": {"zones": SAMPLE_ZONES, "version": 1}}
        self.assertEqual(agent.sync_zones_to_services(zones_map), 1)
        self.assertEqual(len(posted), 1)
        # 동일 (version, session_id)는 중복 전송하지 않는다.
        self.assertEqual(agent.sync_zones_to_services(zones_map), 0)
        self.assertEqual(len(posted), 1)

        # 대피·재시작으로 새 session_id가 생기면 동일 버전 구역이라도 자동 재주입한다.
        with agent._running_lock:
            agent._running_sessions = {"camera_100": "sess-2"}
        self.assertEqual(agent.sync_zones_to_services(zones_map), 1)
        self.assertEqual(len(posted), 2)

        # MultiControllerNodeAgent는 구버전 제어기(404)를 건너뛰고 신버전 제어기(/v1/nodes/<id>/zones)에서 동기화한다.
        class _OldCtrl:
            def request(self, method, path, payload=None):
                return 404, {"error": "not_found"}

        class _NewCtrl:
            def request(self, method, path, payload=None):
                assert path == "/v1/nodes/jetson-c/zones"
                return 200, {"cameras": {"camera_100": {"zones": SAMPLE_ZONES, "version": 2}}}

        multi = MultiControllerNodeAgent(agent, {"ctrl-old": _OldCtrl(), "ctrl-new": _NewCtrl()})
        self.assertEqual(multi.sync_zones_once(), 1)
        self.assertEqual(posted[-1][2]["version"], 2)

    def test_edge_service_node_zones_rejects_remote_reader_token(self):
        # 원격 IP의 reader 토큰은 401로 차단하고, 동일 호스트 loopback reader 토큰만 허용해야 한다.
        calls = []
        sup = SimpleNamespace(
            node_id="jetson-a",
            apply_zones=lambda body: (calls.append(body), {"ok": True})[1],
        )

        def invoke(peer_ip: str, token: str):
            handler = EdgeServiceHandler.__new__(EdgeServiceHandler)
            handler.path = "/v1/node/zones"
            handler.client_address = (peer_ip, 54321)
            handler.connection = SimpleNamespace(getsockname=lambda: ("192.168.88.147", 8790))
            handler.headers = {"Authorization": f"Bearer {token}", "Content-Length": "2"}
            handler.server = SimpleNamespace(
                supervisor=sup,
                server_address=("0.0.0.0", 8790),
                reader_token="reader-secret",
                node_tokens={"jetson-a": "control-secret"},
            )
            handler._body = lambda: {"camera_id": "camera_100", "zones": []}
            status_box = []
            handler._respond = lambda code, body: status_box.append((code, body))
            handler._dispatch("POST")
            return status_box[0]

        code_remote, _ = invoke("192.168.88.121", "reader-secret")
        self.assertEqual(code_remote, 401)
        code_local, body_local = invoke("192.168.88.147", "reader-secret")
        self.assertEqual(code_local, 200)
        self.assertTrue(body_local["ok"])
        code_ctrl, _ = invoke("192.168.88.121", "control-secret")
        self.assertEqual(code_ctrl, 200)
        self.assertEqual(len(calls), 2)

    def test_minipc_standalone_zone_api_local_and_cluster_sync(self):
        self.assertIn("zone_entered", archive_api.ALERT_EVENT_TYPES)
        self.assertIn("crowd_warning", archive_api.ALERT_EVENT_TYPES)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "archive"
            root.mkdir()
            secrets_dir = Path(tmp) / "secrets"
            secrets_dir.mkdir()
            reader_token = "t" * 40
            pushed = []

            fake_auto = SimpleNamespace(
                write_zones=lambda cam, zs: (pushed.append((cam, zs)), (True, {"version": 7}))[1]
            )
            fake_nodes = SimpleNamespace(
                read_zones=lambda cam=None: (None, False)
            )
            app = archive_api.ArchiveAPI(
                root,
                reader_token,
                camera_locations_file=secrets_dir / "camera-locations.json",
            )
            app.automatic = fake_auto
            app.nodes = fake_nodes

            def call_wsgi(method: str, path: str, body=None, token=reader_token):
                raw = json.dumps(body).encode("utf-8") if body is not None else b""
                env = {
                    "REQUEST_METHOD": method,
                    "PATH_INFO": path,
                    "QUERY_STRING": "",
                    "CONTENT_LENGTH": str(len(raw)),
                    "HTTP_AUTHORIZATION": f"Bearer {token}",
                    "wsgi.input": io.BytesIO(raw),
                }
                captured = {}

                def start_response(status, headers):
                    captured["status"] = int(status.split()[0])

                resp_bytes = b"".join(app(env, start_response))
                return captured["status"], json.loads(resp_bytes.decode("utf-8"))

            status, res = call_wsgi("POST", "/zone-api/cameras/camera_100/zones", {"zones": SAMPLE_ZONES})
            self.assertEqual(status, 200)
            self.assertTrue(res["cluster_synced"])
            self.assertEqual(res["version"], 7)
            self.assertEqual(len(pushed), 1)

            status, got = call_wsgi("GET", "/zone-api/cameras/camera_100/zones")
            self.assertEqual(status, 200)
            self.assertEqual(len(got["zones"]), 2)

            status, live_zones = call_wsgi("GET", "/api/v1/live/zones")
            self.assertEqual(status, 200)
            self.assertIn("camera_100", live_zones["cameras"])

            # 잘못된 토큰은 401 반환.
            status, _ = call_wsgi("GET", "/zone-api/cameras/camera_100/zones", token="x" * 40)
            self.assertEqual(status, 401)

    def test_zone_write_auth_validation_parity_and_split_brain_protection(self):
        # 1) 비유한 좌표(NaN/Inf)와 허용되지 않는 클래스명은 MiniPC 단계에서 400으로 거부해야 한다.
        with self.assertRaises(archive_api.APIError):
            archive_api.ArchiveAPI._validate_zones_list([
                {"id": "z1", "mode": "danger", "polygon": [[float("nan"), 0], [10, 0], [10, 10]]}
            ])
        with self.assertRaises(archive_api.APIError):
            archive_api.ArchiveAPI._validate_zones_list([
                {
                    "id": "z2",
                    "mode": "crowd_count",
                    "polygon": [[0, 0], [10, 0], [10, 10]],
                    "count_classes": ["bad class!"],
                    "count_threshold": 2,
                }
            ])

        # 2) 운영자 토큰이 분리된 구성에서는 비신뢰 CIDR의 reader 토큰 쓰기를 401로 차단하고,
        #    운영자 토큰 또는 신뢰 관제PC CIDR(operator_auto_cidrs)에서만 쓰기를 허용한다.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "archive"
            root.mkdir()
            secrets_dir = Path(tmp) / "secrets"
            secrets_dir.mkdir()
            reader_token = "r" * 40
            operator_token = "o" * 40
            write_state = {"ok": True, "version": 5}

            fake_auto = SimpleNamespace(
                authorization=("Bearer " + operator_token).encode("ascii"),
                write_zones=lambda cam, zs: (
                    (True, {"version": write_state["version"]})
                    if write_state["ok"]
                    else (False, "controller_unavailable")
                ),
            )
            remote_state = {"cameras": {}}
            fake_nodes = SimpleNamespace(
                read_zones=lambda cam=None: ({"cameras": dict(remote_state["cameras"])}, True)
            )
            app = archive_api.ArchiveAPI(
                root,
                reader_token,
                camera_locations_file=secrets_dir / "camera-locations.json",
                operator_auto_cidrs="192.168.50.10/32",
            )
            app.automatic = fake_auto
            app.nodes = fake_nodes

            def call_wsgi(method: str, path: str, body=None, token=reader_token, remote_ip="192.168.50.99"):
                raw = json.dumps(body).encode("utf-8") if body is not None else b""
                env = {
                    "REQUEST_METHOD": method,
                    "PATH_INFO": path,
                    "QUERY_STRING": "",
                    "CONTENT_LENGTH": str(len(raw)),
                    "REMOTE_ADDR": "127.0.0.1",
                    "HTTP_X_FORWARDED_FOR": remote_ip,
                    "HTTP_AUTHORIZATION": f"Bearer {token}",
                    "wsgi.input": io.BytesIO(raw),
                }
                captured = {}

                def start_response(status, headers):
                    captured["status"] = int(status.split()[0])

                resp_bytes = b"".join(app(env, start_response))
                return captured["status"], json.loads(resp_bytes.decode("utf-8"))

            # 비신뢰 IP + reader 토큰은 조회는 가능하지만 구역 쓰기는 401 차단.
            status, _ = call_wsgi("GET", "/zone-api/cameras/camera_100/zones", token=reader_token)
            self.assertEqual(status, 200)
            status, _ = call_wsgi("POST", "/zone-api/cameras/camera_100/zones", {"zones": SAMPLE_ZONES}, token=reader_token)
            self.assertEqual(status, 401)

            # 신뢰 관제PC CIDR(192.168.50.10) + reader 토큰은 허용.
            status, res = call_wsgi(
                "POST",
                "/zone-api/cameras/camera_100/zones",
                {"zones": SAMPLE_ZONES},
                token=reader_token,
                remote_ip="192.168.50.10",
            )
            self.assertEqual(status, 200)
            self.assertTrue(res["cluster_synced"])

            # 비신뢰 IP라도 명시적 운영자 토큰이면 허용 + 클러스터 쓰기 실패 시 로컬 미동기화 편집이 구버전 원격에 덮이지 않아야 함.
            remote_state["cameras"]["camera_100"] = {"zones": [SAMPLE_ZONES[0]], "version": 5}
            write_state["ok"] = False
            status, unsynced = call_wsgi(
                "POST",
                "/zone-api/cameras/camera_100/zones",
                {"zones": SAMPLE_ZONES},
                token=operator_token,
            )
            self.assertEqual(status, 200)
            self.assertFalse(unsynced["cluster_synced"])
            self.assertTrue(unsynced["pending_cluster_sync"])

            status, got = call_wsgi("GET", "/zone-api/cameras/camera_100/zones", token=reader_token)
            self.assertEqual(status, 200)
            self.assertEqual(len(got["zones"]), 2)
            self.assertFalse(got["cluster_synced"])

            # 원격 버전이 로컬보다 높게 갱신되면(타 운영자 저장) 원격 값을 수용한다.
            remote_state["cameras"]["camera_100"] = {"zones": [SAMPLE_ZONES[0]], "version": 9}
            status, got_newer = call_wsgi("GET", "/zone-api/cameras/camera_100/zones", token=reader_token)
            self.assertEqual(status, 200)
            self.assertEqual(len(got_newer["zones"]), 1)
            self.assertEqual(got_newer["version"], 9)
            self.assertTrue(got_newer["cluster_synced"])

    def test_sync_zones_once_backs_off_offline_and_404_peers(self):
        # 오프라인·구버전(404) 제어기는 백오프해 후속 sync_zones_once 호출에서 즉시 건너뛰어야 한다.
        calls = {"dead": 0, "ok": 0}

        class _DeadCtrl:
            def request(self, method, path, payload=None):
                calls["dead"] += 1
                raise TimeoutError("timed out")

        class _OkCtrl:
            def request(self, method, path, payload=None):
                calls["ok"] += 1
                return 200, {"cameras": {"camera_100": {"zones": SAMPLE_ZONES, "version": 3}}}

        synced_versions = []
        source = SimpleNamespace(
            node_id="jetson-a",
            interval=0.5,
            boot_id="boot-1",
            simulation=False,
            node_ip="127.0.0.1",
            capabilities=[],
            sync_zones_to_services=lambda cams: (synced_versions.append(cams["camera_100"]["version"]), 1)[1],
        )
        multi = MultiControllerNodeAgent(source, {"ctrl-dead": _DeadCtrl(), "ctrl-ok": _OkCtrl()})
        self.assertEqual(multi.sync_zones_once(failure_backoff=30.0), 1)
        self.assertEqual(multi.sync_zones_once(failure_backoff=30.0), 1)
        self.assertEqual(calls["dead"], 1)
        self.assertEqual(calls["ok"], 2)
        self.assertEqual(synced_versions, [3, 3])


if __name__ == "__main__":
    unittest.main()
