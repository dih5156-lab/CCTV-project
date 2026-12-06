"""제어 평면 전용 etcd(고정 키)와 Jetson→미니PC 직접 저장 데이터 평면 분리 검증."""

from __future__ import annotations

import base64
import importlib.util
import json
import shutil
import sqlite3
import threading
import uuid
from pathlib import Path

from src.services.edge_orchestrator import _utc
from src.services.edge_result_context import EdgeResultContext
from src.services.edge_result_delivery import deliver_control_plane_progress
from src.services.edge_shared_owner.partitioned_storage import PREFIX, PartitionedStore

ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sync_sender = _load_module("sync_minipc_storage_direct_test", ROOT / "scripts/ops/sync_minipc_storage.py")
minipc_receiver = _load_module("minipc_receive_direct_test", ROOT / "deploy/minipc-storage/receive.py")


class InMemoryEtcdGateway:
    """etcd v3 range/txn 모형: 생성된 모든 키 목록과 쓰기 트랜잭션 횟수를 추적한다."""

    def __init__(self, cluster_id="17079394870511146555"):
        self.rev = 1
        self.cluster = cluster_id
        self.data: dict[str, tuple[str, int]] = {}
        self.txn_writes = 0

    def header(self):
        return {"cluster_id": self.cluster, "revision": str(self.rev)}

    def keys(self) -> list[str]:
        return sorted(base64.b64decode(k).decode("utf-8") for k in self.data)

    def _read(self, key_b64):
        value = self.data.get(key_b64)
        return {
            "header": self.header(),
            "kvs": [] if value is None else [{"key": key_b64, "value": value[0], "mod_revision": str(value[1])}],
        }

    def request(self, method, path, payload):
        assert method == "POST"
        if path == "/v3/kv/range":
            assert payload.get("serializable") is False
            return 200, self._read(payload["key"])
        assert path == "/v3/kv/txn"
        ok = True
        for cmp_op in payload["compare"]:
            value = self.data.get(cmp_op["key"])
            if cmp_op["target"] == "MOD":
                ok = ok and ((value[1] if value else 0) == int(cmp_op["mod_revision"]))
            else:
                ok = ok and (value is None)
        responses = []
        if ok:
            self.rev += 1
            self.txn_writes += 1
            for op in payload["success"]:
                put = op["request_put"]
                self.data[put["key"]] = (put["value"], self.rev)
                responses.append({"response_put": {"header": self.header()}})
        return 200, {"header": self.header(), "succeeded": ok, "responses": responses}


class LocalLoopbackMiniPCRemote:
    """실제 deploy/minipc-storage/receive.py를 로컬 격리 디렉터리에 연결하는 송신 어댑터."""

    def __init__(self, remote_root: Path):
        self.remote_root = remote_root
        self.upload_calls = 0

    def receiver(self, action, batch_id, manifest_hash):
        return minipc_receiver.receive(action, batch_id, manifest_hash, self.remote_root)

    def upload(self, pending: Path, manifest: dict):
        self.upload_calls += 1
        dest = self.remote_root / ".incoming" / manifest["batch_id"]
        dest.mkdir(parents=True, exist_ok=True)
        for item in manifest["files"]:
            target = dest / item["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(pending / item["path"], target)
        shutil.copy2(pending / "manifest.json", dest / "manifest.json")


class _Clock:
    def __init__(self, start=1_796_260_000.0):
        self.now = float(start)

    def __call__(self):
        return self.now

    def advance(self, seconds: float):
        self.now += seconds


class InMemoryRegistry:
    """PartitionedStore가 읽는 최소 노드/서비스 보고 저장소 모형."""

    def __init__(self):
        self._nodes: dict[str, dict] = {}

    def put_service(
        self,
        *,
        node_id: str,
        camera_id: str,
        boot_id: str,
        assignment_id: str | None = None,
        epoch: int = 0,
        session_id: str | None = None,
        activation_id: str | None = None,
        sequence_floor: int | None = None,
        ready: bool = True,
        now: float,
    ):
        node = self._nodes.setdefault(
            node_id,
            {
                "node_id": node_id,
                "simulation": False,
                "freshness": "online",
                "received_at": _utc(now),
                "report": {"services": {}},
                "services_freshness": {},
            },
        )
        node["received_at"] = _utc(now)
        node["services_freshness"][camera_id] = "online"
        node["report"]["services"][camera_id] = {
            "service_id": f"svc-{camera_id}",
            "camera_id": camera_id,
            "manifest_id": "product-pose-helmet-v1",
            "supervisor_boot_id": boot_id,
            "backend": "deepstream",
            "models_verified": True,
            "ready": ready,
            "state": "running" if ready else "stopped",
            "assignment_id": assignment_id,
            "epoch": epoch,
            "session_id": session_id,
            "observed_at": _utc(now),
            "activation": (
                {"activation_id": activation_id, "sequence_floor": sequence_floor}
                if activation_id is not None
                else None
            ),
        }

    def list_nodes(self):
        return list(self._nodes.values())


def _register_node_and_service(
    registry: InMemoryRegistry,
    *,
    node_id: str,
    camera_id: str,
    boot_id: str,
    assignment_id: str | None = None,
    epoch: int = 0,
    session_id: str | None = None,
    activation_id: str | None = None,
    sequence_floor: int | None = None,
    ready: bool = True,
    now: float,
):
    registry.put_service(
        node_id=node_id,
        camera_id=camera_id,
        boot_id=boot_id,
        assignment_id=assignment_id,
        epoch=epoch,
        session_id=session_id,
        activation_id=activation_id,
        sequence_floor=sequence_floor,
        ready=ready,
        now=now,
    )


def _envelope(
    *,
    kind: str,
    node_id: str,
    camera_id: str,
    assignment_id: str,
    epoch: int,
    boot_id: str,
    session_id: str,
    activation_id: str | None,
    seq: int,
    now: float,
    event_id: str | None = None,
):
    eid = event_id or str(uuid.uuid4())
    event = (
        {"event_id": eid, "camera_id": camera_id, "frames_inferred": 30}
        if kind == "observation"
        else {"event_id": eid, "camera_id": camera_id, "label": "person", "confidence": 0.91}
    )
    return {
        "kind": kind,
        "event": event,
        "edge": {
            "node_id": node_id,
            "camera_id": camera_id,
            "assignment_id": assignment_id,
            "epoch": epoch,
            "supervisor_boot_id": boot_id,
            "session_id": session_id,
            "activation_id": activation_id,
            "event_sequence": seq,
            "captured_at": _utc(now),
            "expires_at": _utc(now + 30),
        },
    }


def _bootstrap_camera(
    store: PartitionedStore,
    registry: InMemoryRegistry,
    clock: _Clock,
    *,
    controller_boot: str,
    node_id: str,
    camera_id: str,
    node_boot: str,
    session_id: str,
    expected_assignment_id: str | None = None,
    expected_epoch: int = 0,
):
    _register_node_and_service(
        registry, node_id=node_id, camera_id=camera_id, boot_id=node_boot, ready=True, now=clock()
    )
    prep = store.execute(
        "prepare",
        camera_id,
        {
            "request_id": f"prep-{camera_id}-{expected_epoch + 1}",
            "controller_boot_id": controller_boot,
            "node_id": node_id,
            "supervisor_boot_id": node_boot,
            "manifest_id": "product-pose-helmet-v1",
            "expected_assignment_id": expected_assignment_id,
            "expected_epoch": expected_epoch,
        },
        request_id=f"prep-{camera_id}-{expected_epoch + 1}",
        controller_boot_id=controller_boot,
    )["response"]
    aid = prep["assignment_id"]
    epoch = prep["epoch"]
    act_id = prep["activation_id"]

    # 준비 단계 첫 관측 표본으로 sample_id/sample_at 확보
    _register_node_and_service(
        registry,
        node_id=node_id,
        camera_id=camera_id,
        boot_id=node_boot,
        assignment_id=aid,
        epoch=epoch,
        session_id=session_id,
        activation_id=None,
        ready=True,
        now=clock(),
    )
    prep_obs = _envelope(
        kind="observation",
        node_id=node_id,
        camera_id=camera_id,
        assignment_id=aid,
        epoch=epoch,
        boot_id=node_boot,
        session_id=session_id,
        activation_id=None,
        seq=1,
        now=clock(),
    )
    obs_res = store.execute(
        "receive",
        node_id,
        prep_obs,
        request_id=f"obs-prep-{aid}",
        controller_boot_id=controller_boot,
    )
    assert obs_res["response"]["decision"] == "observed"

    # 활성화 경계 설정 및 activate
    _register_node_and_service(
        registry,
        node_id=node_id,
        camera_id=camera_id,
        boot_id=node_boot,
        assignment_id=aid,
        epoch=epoch,
        session_id=session_id,
        activation_id=act_id,
        sequence_floor=1,
        ready=True,
        now=clock(),
    )
    act = store.execute(
        "activate",
        aid,
        {
            "request_id": f"act-{aid}",
            "controller_boot_id": controller_boot,
            "session_id": session_id,
            "activation_id": act_id,
            "sequence_floor": 1,
        },
        request_id=f"act-{aid}",
        controller_boot_id=controller_boot,
    )["response"]
    assert act["state"] == "active"
    return act


def test_control_plane_only_etcd_keeps_key_count_constant_across_16_cameras(tmp_path):
    """16채널 대량 관측·사건 유입에도 etcd에 results/requests(receive)/sequences 키가 0개이며 키 수가 고정된다."""
    clock = _Clock()
    registry = InMemoryRegistry()
    gateway = InMemoryEtcdGateway()
    store = PartitionedStore(
        gateway,
        gateway.cluster,
        registry,
        clock=clock,
        control_plane_only=True,
        progress_min_interval=3.0,
    )
    controller_boot = str(uuid.uuid4())
    store.initialize_empty(controller_boot, clock() - 10)

    cameras = [f"cam_{i:02d}" for i in range(1, 17)]
    active = {}
    for idx, cam in enumerate(cameras):
        node_id = f"jetson-{chr(97 + (idx % 4))}"
        node_boot = str(uuid.uuid4())
        session_id = str(uuid.uuid4())
        act = _bootstrap_camera(
            store,
            registry,
            clock,
            controller_boot=controller_boot,
            node_id=node_id,
            camera_id=cam,
            node_boot=node_boot,
            session_id=session_id,
        )
        active[cam] = (node_id, node_boot, session_id, act)

    keys_after_activate = set(gateway.keys())
    # 활성화 직후에도 results/·sequences/ 키는 0개여야 한다.
    assert not any(k.startswith(PREFIX + "results/") for k in keys_after_activate)
    assert not any(k.startswith(PREFIX + "sequences/") for k in keys_after_activate)

    # 16채널 각각 15회 관측 + 5회 사건 = 320건 유입 시뮬레이션 (0.5초 간격)
    txns_before_burst = gateway.txn_writes
    seq_by_cam = {cam: 1 for cam in cameras}
    for tick in range(20):
        clock.advance(0.5)
        for cam in cameras:
            node_id, node_boot, session_id, act = active[cam]
            seq_by_cam[cam] += 1
            kind = "event" if tick % 4 == 3 else "observation"
            payload = _envelope(
                kind=kind,
                node_id=node_id,
                camera_id=cam,
                assignment_id=act["assignment_id"],
                epoch=act["epoch"],
                boot_id=node_boot,
                session_id=session_id,
                activation_id=act["activation_id"],
                seq=seq_by_cam[cam],
                now=clock(),
            )
            outcome = store.execute(
                "receive",
                node_id,
                payload,
                request_id=f"req-{cam}-{seq_by_cam[cam]}",
                controller_boot_id=controller_boot,
            )
            assert outcome["status"] == "RECORDED"
            assert outcome["response"]["decision"] == ("accepted" if kind == "event" else "observed")

    final_keys = set(gateway.keys())
    # 핵심 불변식: 320건 유입 후에도 results/·sequences/ 키는 단 1개도 생기지 않는다.
    assert not any(k.startswith(PREFIX + "results/") for k in final_keys)
    assert not any(k.startswith(PREFIX + "sequences/") for k in final_keys)
    # receive에 의한 requests/ 키도 0개(prepare/activate 32건만 존재).
    receive_req_keys = [k for k in final_keys if k.startswith(PREFIX + "requests/req-")]
    assert receive_req_keys == []
    # progress/<assignment_id>는 카메라당 정확히 1개씩만 존재(총 16개).
    progress_keys = [k for k in final_keys if k.startswith(PREFIX + "progress/")]
    assert len(progress_keys) == 16
    # 3초 스로틀 덕분에 320건 전체가 etcd 쓰기로 이어지지 않고 크게 절감된다.
    assert gateway.txn_writes - txns_before_burst < 200

    # 모든 16채널의 /progress가 results/ 키 없이도 latest_result와 latest_accepted_result를 정상 반환한다.
    for cam in cameras:
        prog = store.progress(cam)
        assert prog["accepting_results"] is True
        assert prog["latest_result"] is not None
        assert prog["latest_accepted_result"] is not None
        assert prog["latest_accepted_result"]["decision"] == "accepted"
        assert prog["latest_accepted_result"]["reason"] == "current_owner"
        assert prog["latest_accepted_result"]["kind"] == "event"


def test_control_plane_handoff_fencing_rejects_old_owner_without_etcd_writes(tmp_path):
    """인계 A→B 후 구 담당 A의 늦은 사건은 etcd 쓰기 0건으로 거부되고 새 담당 B의 인계 증명은 통과한다."""
    clock = _Clock()
    registry = InMemoryRegistry()
    gateway = InMemoryEtcdGateway()
    store = PartitionedStore(gateway, gateway.cluster, registry, clock=clock, control_plane_only=True)
    controller_boot = str(uuid.uuid4())
    store.initialize_empty(controller_boot, clock() - 10)

    boot_a, sess_a = str(uuid.uuid4()), str(uuid.uuid4())
    act_a = _bootstrap_camera(
        store, registry, clock,
        controller_boot=controller_boot, node_id="jetson-a", camera_id="camera_100",
        node_boot=boot_a, session_id=sess_a,
    )
    clock.advance(1.0)
    boot_b, sess_b = str(uuid.uuid4()), str(uuid.uuid4())
    act_b = _bootstrap_camera(
        store, registry, clock,
        controller_boot=controller_boot, node_id="jetson-b", camera_id="camera_100",
        node_boot=boot_b, session_id=sess_b,
        expected_assignment_id=act_a["assignment_id"], expected_epoch=act_a["epoch"],
    )
    assert act_b["epoch"] == 2

    # 구 담당 A가 인계 뒤 늦은 사건을 보내도 etcd 쓰기 없이 거절된다.
    writes_before = gateway.txn_writes
    stale_ev = _envelope(
        kind="event", node_id="jetson-a", camera_id="camera_100",
        assignment_id=act_a["assignment_id"], epoch=act_a["epoch"],
        boot_id=boot_a, session_id=sess_a, activation_id=act_a["activation_id"],
        seq=5, now=clock(),
    )
    stale_res = store.execute("receive", "jetson-a", stale_ev, request_id="stale-a", controller_boot_id=controller_boot)
    assert stale_res["response"]["decision"] == "rejected"
    assert stale_res["response"]["reason"] == "not_current_owner"
    assert gateway.txn_writes == writes_before

    # 새 담당 B의 활성화 뒤 첫 사건이 인계 증명(latest_accepted_result)을 갱신한다.
    clock.advance(1.0)
    fresh_ev = _envelope(
        kind="event", node_id="jetson-b", camera_id="camera_100",
        assignment_id=act_b["assignment_id"], epoch=act_b["epoch"],
        boot_id=boot_b, session_id=sess_b, activation_id=act_b["activation_id"],
        seq=2, now=clock(),
    )
    fresh_res = store.execute("receive", "jetson-b", fresh_ev, request_id="fresh-b", controller_boot_id=controller_boot)
    assert fresh_res["response"]["decision"] == "accepted"
    prog = store.progress("camera_100")
    assert prog["active"]["node_id"] == "jetson-b"
    assert prog["latest_accepted_result"]["event_id"] == fresh_ev["event"]["event_id"]
    assert not any(k.startswith(PREFIX + "results/") for k in gateway.keys())


def test_direct_minipc_storage_delivers_activated_events_without_etcd_and_fences_preparing(tmp_path, monkeypatch):
    """etcd 영수증 없이도 활성 사건은 미니PC에 직접 저장·커밋되고, 준비 사건과 관측은 차단된다."""
    # receive.py는 Path.home()/CCTV-Data만 허용하므로 임시 HOME에 격리한다.
    fake_home = tmp_path / "home"
    fake_home.mkdir(mode=0o700)
    remote_root = fake_home / "CCTV-Data"
    remote_root.mkdir(mode=0o700)
    monkeypatch.setenv("HOME", str(fake_home))

    clock = _Clock()
    ctx_dir = tmp_path / "service-camera_100"
    ctx_dir.mkdir(mode=0o700)
    ctx_db = ctx_dir / "results-context.sqlite3"
    ctx = EdgeResultContext(ctx_db, create=True, clock=clock)
    try:
        aid = str(uuid.uuid4())
        boot = str(uuid.uuid4())
        sid = str(uuid.uuid4())
        act_id = str(uuid.uuid4())
        ctx.begin({
            "node_id": "jetson-a",
            "camera_id": "camera_100",
            "assignment_id": aid,
            "epoch": 1,
            "supervisor_boot_id": boot,
            "session_id": sid,
        })
        # 활성화 전 준비 단계 사건(seq=1)과 관측(seq=2) → 미니PC 직송 대상에서 제외되어야 한다.
        pre_ev = ctx.capture(sid)
        ctx.enqueue({
            "kind": "event",
            "event": {"event_id": pre_ev["event_id"], "camera_id": "camera_100", "label": "person"},
            "edge": pre_ev["edge"],
        })
        pre_obs = ctx.capture(sid)
        ctx.enqueue({
            "kind": "observation",
            "event": {"event_id": pre_obs["event_id"], "camera_id": "camera_100", "frames_inferred": 15},
            "edge": pre_obs["edge"],
        })

        # 활성화(sequence_floor=2) 이후 사건 2건(seq=3, 4)과 관측 1건(seq=5) 기록 — 모두 state='pending' (etcd 미경유!)
        ctx.activate(sid, {"command_id": f"act-{sid}", "expected_activation_id": None, "activation_id": act_id})
        # 직송 독립 시험은 중앙이 같은 세션을 관측한 실제 응답 형식을 주입한다.
        active_obs = ctx.capture(sid)
        ctx.enqueue({"kind": "observation", "edge": active_obs["edge"],
                     "event": {"event_id": active_obs["event_id"], "camera_id": "camera_100", "frames_inferred": 16}})
        ack_item = next(p for p in ctx.pending() if p["event_id"] == active_obs["event_id"])
        identity = ("assignment_id", "activation_id", "epoch", "supervisor_boot_id", "session_id", "node_id", "camera_id")
        ctx.confirm({"stored": True, "decision": "observed", "reason": "preparation_sample",
                     "event_id": ack_item["event_id"], "sha256": ack_item["sha256"],
                     "direct_owner": {k: active_obs["edge"][k] for k in identity}})
        sent_ids = []
        for idx in range(2):
            cap = ctx.capture(sid)
            sent_ids.append(cap["event_id"])
            ctx.enqueue({
                "kind": "event",
                "event": {"event_id": cap["event_id"], "camera_id": "camera_100", "label": "helmet", "idx": idx},
                "edge": cap["edge"],
            })
        post_obs = ctx.capture(sid)
        ctx.enqueue({
            "kind": "observation",
            "event": {"event_id": post_obs["event_id"], "camera_id": "camera_100", "frames_inferred": 30},
            "edge": post_obs["edge"],
        })

        # 송신 설정 구성 (direct_outbox=True)
        dummy_key = tmp_path / "key"
        dummy_key.write_text("k")
        dummy_key.chmod(0o600)
        state_dir = tmp_path / "minipc-state"
        state_dir.mkdir(mode=0o700)
        scope = {"database": str(ctx_db), "node_id": "jetson-a", "session_id": sid, "camera_id": "camera_100"}
        config = {
            "direct_outbox": True,
            "sources": {},
            "path_mappings": {},
            "image_roots": [],
            "product_outbox": scope,
            "camera_destinations": {
                "camera_100": {
                    "origin_id": "pole-a",
                    "remote_platform": "linux",
                    "ssh_target": "store@minipc",
                    "remote_root": str(remote_root),
                    "receiver_path": "/home/store/CCTV-Storage/receive.py",
                    "identity_file": str(dummy_key),
                    "known_hosts": str(dummy_key),
                }
            },
        }
        _, binding = sync_sender.route_product(config)
        _, identity = sync_sender.read_product_outbox(ctx_db, scope=scope, direct_outbox=True)
        sync_sender.write_json(
            state_dir / "cursor.json",
            {
                "detections": {**identity, "seen": {}, "after_rowid": 0, "sweep_end": 0, "audit_offset": 0},
                "_destination": binding,
            },
        )
        remote = LocalLoopbackMiniPCRemote(remote_root)

        res1 = sync_sender.deliver(config, state_dir, remote=remote)
        assert res1["status"] == "stored"
        assert remote.upload_calls == 1

        # 미니PC 저장 원본 확인: 활성화 후 검출 사건 2건만 정확히 저장되어야 한다(준비 사건·관측 0건).
        stored_dir = remote_root / res1["relative_path"]
        lines = [json.loads(line) for line in (stored_dir / "detections.jsonl").read_text().splitlines()]
        assert [row["product_receipt"]["event_id"] for row in lines] == sent_ids
        assert all(row["product_receipt"]["reason"] == "direct_owner_storage" for row in lines)
        assert all(row["payload"]["kind"] == "event" for row in lines)

        # 로컬 node_outbox 확인: 미니PC 저장 영수증을 받은 2건만 storage_batch_id와 함께 committed 확정!
        rows = {
            r[0]: (r[1], json.loads(r[2]) if r[2] else None)
            for r in ctx.db.execute("SELECT event_id, state, receipt FROM node_outbox")
        }
        for eid in sent_ids:
            state, rec = rows[eid]
            assert state == "committed"
            assert rec["storage_batch_id"] == res1["batch_id"]
            assert rec["reason"] == "direct_owner_storage"
        # 준비 사건과 관측은 여전히 committed되지 않았고 미니PC에도 저장되지 않았다.
        assert rows[pre_ev["event_id"]][0] == "pending"
        assert rows[pre_obs["event_id"]][0] == "pending"
        assert rows[post_obs["event_id"]][0] == "pending"

        # 재실행 시 중복 업로드 0건(idle).
        res2 = sync_sender.deliver(config, state_dir, remote=remote)
        assert res2["status"] == "idle"
        assert remote.upload_calls == 1

        # 종료 세션 대조: 활성 사건이 모두 미니PC에 저장됐으므로 closed_service_work는 완료(verified=True)로 판정한다.
        ctx.end(sid)
        with sqlite3.connect(ctx_db.resolve().as_uri() + "?mode=ro", uri=True) as ro:
            # state_dir 구조(<parent>/<session_id>/archived.sqlite3)에 맞춰 확인
            sess_root = tmp_path / "sess-state"
            (sess_root / sid).mkdir(parents=True)
            shutil.copy2(state_dir / "archived.sqlite3", sess_root / sid / "archived.sqlite3")
            needed, verified = sync_sender.closed_service_work(ro, sess_root, direct_outbox=True)
            assert needed == set()
            assert verified is True
    finally:
        ctx.close()


def test_end_to_end_control_plane_progress_and_direct_minipc_storage(tmp_path, monkeypatch):
    """전체 통합 흐름: 관측+인계 증명 1건은 제어 평면 고정 키로, 사건 30건은 미니PC 직송으로 분리 처리된다."""
    fake_home = tmp_path / "home"
    fake_home.mkdir(mode=0o700)
    remote_root = fake_home / "CCTV-Data"
    remote_root.mkdir(mode=0o700)
    monkeypatch.setenv("HOME", str(fake_home))

    clock = _Clock()
    registry = InMemoryRegistry()
    gateway = InMemoryEtcdGateway()
    store = PartitionedStore(
        gateway, gateway.cluster, registry, clock=clock, control_plane_only=True, progress_min_interval=2.0
    )
    controller_boot = str(uuid.uuid4())
    store.initialize_empty(controller_boot, clock() - 10)

    node_boot = str(uuid.uuid4())
    sid = str(uuid.uuid4())
    act = _bootstrap_camera(
        store, registry, clock,
        controller_boot=controller_boot, node_id="jetson-a", camera_id="camera_100",
        node_boot=node_boot, session_id=sid,
    )

    # Controller HTTP 어댑터 (POST /v1/nodes/<node>/results -> PartitionedStore.execute('receive'))
    class _ControllerClient:
        def __init__(self):
            self.posts = 0

        def request(self, method, path, body=None):
            assert method == "POST" and path == "/v1/nodes/jetson-a/results"
            self.posts += 1
            out = store.execute(
                "receive", "jetson-a", body,
                request_id=f"http-{self.posts}", controller_boot_id=controller_boot,
            )
            return 200, out["response"]

    ctrl_client = _ControllerClient()
    ctx_dir = tmp_path / "service-camera_100"
    ctx_dir.mkdir(mode=0o700)
    ctx_db = ctx_dir / "results-context.sqlite3"
    ctx = EdgeResultContext(ctx_db, create=True, clock=clock)
    try:
        ctx.begin({
            "node_id": "jetson-a",
            "camera_id": "camera_100",
            "assignment_id": act["assignment_id"],
            "epoch": act["epoch"],
            "supervisor_boot_id": node_boot,
            "session_id": sid,
        })
        # sequence_floor=1에 맞춘 준비 표본 1건 뒤 활성화
        cap0 = ctx.capture(sid)
        ctx.enqueue({
            "kind": "observation",
            "event": {"event_id": cap0["event_id"], "camera_id": "camera_100", "frames_inferred": 10},
            "edge": cap0["edge"],
        })
        ctx.activate(
            sid,
            {"command_id": f"act-{sid}", "expected_activation_id": None, "activation_id": act["activation_id"]},
        )

        # 중앙 승격이 이미 끝났어도 수신 증빙 전까지는 직송하지 않는다.
        owner_obs = ctx.capture(sid)
        ctx.enqueue({"kind": "observation", "edge": owner_obs["edge"], "event": {
            "event_id": owner_obs["event_id"], "camera_id": "camera_100", "frames_inferred": 12,
        }})
        first = deliver_control_plane_progress(ctx, "jetson-a", ctrl_client, threading.Event())
        assert first["observations_confirmed"] == 2
        # 관측 10건 + 검출 사건 30건 발생
        event_ids = []
        for i in range(40):
            clock.advance(0.1)
            cap = ctx.capture(sid)
            if i % 4 == 0:
                ctx.enqueue({
                    "kind": "observation",
                    "event": {"event_id": cap["event_id"], "camera_id": "camera_100", "frames_inferred": 24},
                    "edge": cap["edge"],
                })
            else:
                event_ids.append(cap["event_id"])
                ctx.enqueue({
                    "kind": "event",
                    "event": {"event_id": cap["event_id"], "camera_id": "camera_100", "label": "fall", "n": i},
                    "edge": cap["edge"],
                })
        assert len(event_ids) == 30

        # 1) 제어 평면 진행 보고 실행: 관측 11건 확정 + 인계 증명용 사건 정확히 1건만 중앙 progress 보고
        proven = set()
        stop = threading.Event()
        stats = deliver_control_plane_progress(ctx, "jetson-a", ctrl_client, stop, proven_activations=proven)
        assert stats["observations_confirmed"] == 10
        assert stats["handoff_proofs_reported"] == 1
        assert stats["events_deferred_to_minipc"] == 30
        # 30건 사건 중 29건은 제어기에 아예 전송되지 않았고, 30건 모두 아직 미니PC 저장 전이므로 pending 유지!
        assert ctrl_client.posts == 13
        pending_events = ctx.db.execute(
            "SELECT count(*) FROM node_outbox WHERE state='pending' AND json_extract(body,'$.kind')='event'"
        ).fetchone()[0]
        assert pending_events == 30

        # 중앙 progress는 results/ 키 0개 상태로도 latest_accepted_result를 정상 제공한다.
        prog = store.progress("camera_100")
        assert prog["latest_accepted_result"]["event_id"] == event_ids[0]
        assert not any(k.startswith(PREFIX + "results/") for k in gateway.keys())
        assert not any(k.startswith(PREFIX + "sequences/") for k in gateway.keys())

        # 2) 미니PC 직송 실행: 30건 전부 미니PC에 직접 저장되고 node_outbox가 committed로 확정된다.
        dummy_key = tmp_path / "key"
        dummy_key.write_text("k")
        dummy_key.chmod(0o600)
        state_dir = tmp_path / "minipc-state"
        state_dir.mkdir(mode=0o700)
        scope = {"database": str(ctx_db), "node_id": "jetson-a", "session_id": sid, "camera_id": "camera_100"}
        config = {
            "direct_outbox": True,
            "sources": {},
            "path_mappings": {},
            "image_roots": [],
            "product_outbox": scope,
            "camera_destinations": {
                "camera_100": {
                    "origin_id": "pole-a",
                    "remote_platform": "linux",
                    "ssh_target": "store@minipc",
                    "remote_root": str(remote_root),
                    "receiver_path": "/home/store/CCTV-Storage/receive.py",
                    "identity_file": str(dummy_key),
                    "known_hosts": str(dummy_key),
                }
            },
        }
        _, binding = sync_sender.route_product(config)
        _, identity = sync_sender.read_product_outbox(ctx_db, scope=scope, direct_outbox=True)
        sync_sender.write_json(
            state_dir / "cursor.json",
            {
                "detections": {**identity, "seen": {}, "after_rowid": 0, "sweep_end": 0, "audit_offset": 0},
                "_destination": binding,
            },
        )
        remote = LocalLoopbackMiniPCRemote(remote_root)
        deliver_res = sync_sender.deliver(config, state_dir, remote=remote)
        assert deliver_res["status"] == "stored"

        stored_lines = [
            json.loads(line)
            for line in (remote_root / deliver_res["relative_path"] / "detections.jsonl").read_text().splitlines()
        ]
        assert [row["product_receipt"]["event_id"] for row in stored_lines] == event_ids
        remaining_pending = ctx.db.execute("SELECT count(*) FROM node_outbox WHERE state='pending'").fetchone()[0]
        assert remaining_pending == 0
    finally:
        ctx.close()
