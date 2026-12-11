"""원장·담당 참조·24시간 경계를 같은 revision의 조회로 검증한다."""

import base64
import hashlib
import json
import sqlite3
from uuid import uuid4

import pytest

from scripts.ops.preview_storage_retention import DAY, preview
from src.services.edge_shared_owner.partitioned_storage import PREFIX


class RangePeer:
    def __init__(self, rows):
        self.rows = rows
        self.calls = []

    def request(self, method, path, query):
        assert (method, path) == ("POST", "/v3/kv/range")
        assert query["serializable"] is False
        self.calls.append(query.get("revision"))
        key = base64.b64decode(query["key"]).decode().removeprefix(PREFIX)
        answer = {"header": {"cluster_id": "123", "revision": "19"}}
        if key in self.rows:
            value = json.dumps(self.rows[key]).encode()
            answer["kvs"] = [{"key": query["key"], "value": base64.b64encode(value).decode(), "mod_revision": "10"}]
        return 200, answer


@pytest.fixture
def case(tmp_path):
    aid, sid, boot = (str(uuid4()) for _ in range(3))
    scope = {"node_id": "jetson-d", "session_id": sid, "camera_id": "camera_200"}
    edge = dict(scope, assignment_id=aid)
    body = json.dumps({"kind": "event", "event": {"event_id": "saved"}, "edge": edge})
    sha = hashlib.sha256(body.encode()).hexdigest()
    row = dict(edge, event_id="saved", kind="event", decision="accepted", body=body, sha256=sha, delivery_state="delivered")
    assignment = dict(edge, state="retired", expected_id=None)
    control = {"controller_boot_id": boot, "state": {"controller_boot_id": boot, "assignments": {},
               "cameras": {"camera_200": {"active_id": None, "pending_id": None}}}}
    rows = {"control": control, "results/saved": row, "assignments/" + aid: assignment}
    dest = {"origin_id": "pole", "camera_id": "camera_200", "ssh_target": "user@host", "remote_root": "/data"}
    cursor = {"_destination": dest, "detections": {"scope": scope, "seen": {"old": sha}, "ledger_id": "test"}}
    (tmp_path / "cursor.json").write_text(json.dumps(cursor))
    with sqlite3.connect(tmp_path / "archived.sqlite3") as db:
        db.executescript("""CREATE TABLE archived(event_id,sha); CREATE TABLE identity(id,value);
        INSERT INTO identity VALUES(1,'test');
        CREATE TABLE storage_acks(event_id,sha,origin_id,target,remote_root,batch_id,manifest_sha256,confirmed_at);""")
        db.execute("INSERT INTO archived VALUES('saved',?)", (sha,))
        db.execute("INSERT INTO storage_acks VALUES('saved',?,'pole','user@host','/data',?,?,1)",
                   (sha, "a" * 32, "a" * 64))
    peer = RangePeer(rows)
    config = {"controller_boot_id": boot, "cluster_id": "123"}
    return tmp_path, peer, config, aid


def test_first_observation_starts_clock_even_for_old_receipt(case):
    folder, peer, cfg, _ = case
    first = preview([folder], peer, cfg, clock=lambda: 100000)
    assert peer.calls[0] is None and set(peer.calls[1:]) == {"19"}
    assert first["counts"] == {"saved_records": 2, "unknown_confirmation_time": 1, "waiting_24h": 1}
    before = preview([folder], peer, cfg, first, clock=lambda: 100000 + DAY - 1)
    assert before["counts"]["waiting_24h"] == 1
    after = preview([folder], peer, cfg, before, clock=lambda: 100000 + DAY)
    assert after["counts"]["eligible"] == 1
    with pytest.raises(ValueError, match="시간"):
        preview([folder], peer, cfg, after, clock=lambda: 100000)


def test_changed_reference_requires_a_fresh_observation(case):
    folder, peer, cfg, aid = case
    first = preview([folder], peer, cfg, clock=lambda: 1000)
    peer.rows["progress/" + aid] = {"event_id": "saved"}
    pinned = preview([folder], peer, cfg, first, clock=lambda: 1000 + DAY)
    peer.rows["progress/" + aid] = {"event_id": "newer"}
    cleared = preview([folder], peer, cfg, pinned, clock=lambda: 1001 + DAY)
    assert cleared["counts"]["waiting_24h"] == 1
    assert list(cleared["observed"].values()) == [1001 + DAY]
    with pytest.raises(ValueError, match="revision"):
        preview([folder], peer, cfg, dict(cleared, revision=20), clock=lambda: 1002 + DAY)


@pytest.mark.parametrize("condition,reason", [
    ("progress", "referenced"), ("expected", "referenced"), ("active", "referenced"),
    ("missing", "unverified_assignment"), ("unconsumed", "central_delivery_unresolved"),
    ("hash", "evidence_mismatch"), ("destination", "evidence_mismatch"),
])
def test_blocked_evidence_never_ages(case, condition, reason):
    folder, peer, cfg, aid = case
    first = preview([folder], peer, cfg, clock=lambda: 1000)
    rows = peer.rows
    state = rows["control"]["state"]
    if condition == "progress":
        rows["progress/" + aid] = {"event_id": "saved"}
    elif condition == "active":
        state["assignments"][aid] = dict(rows["assignments/" + aid], state="active")
        state["cameras"]["camera_200"]["active_id"] = aid
    elif condition == "expected":
        other = str(uuid4())
        state["assignments"][other] = {"assignment_id": other, "state": "preparing", "expected_id": aid}
        state["cameras"]["camera_200"]["pending_id"] = other
    elif condition == "missing":
        del rows["assignments/" + aid]
    elif condition == "unconsumed":
        rows["results/saved"]["delivery_state"] = "pending"
    elif condition == "hash":
        rows["results/saved"]["body"] += " "
    else:
        path = folder / "cursor.json"
        cursor = json.loads(path.read_text())
        cursor["_destination"]["origin_id"] = "other"
        path.write_text(json.dumps(cursor))
    after = preview([folder], peer, cfg, first, clock=lambda: 1000 + DAY)
    assert after["counts"][reason] == 1
    assert after["observed"] == {}


def test_poc_receipt_complete_accepts_pending_central_delivery(case):
    # PoC 완료 기준(2026-11-30): 외부 관제 소비 전이라도 미니PC 영수증이 검증되면 24시간 뒤 정리 후보로 집계된다.
    folder, peer, cfg, _ = case
    peer.rows["results/saved"]["delivery_state"] = "pending"
    first = preview([folder], peer, cfg, clock=lambda: 100000, poc_receipt_complete=True)
    assert first["counts"]["waiting_24h"] == 1
    after = preview([folder], peer, cfg, first, clock=lambda: 100000 + DAY, poc_receipt_complete=True)
    assert after["counts"]["eligible"] == 1


@pytest.fixture
def direct_case(tmp_path):
    """제어 평면 전용(etcd results/<id> 없음) + 발신 원장·미니PC 원본 직송 사건 픽스처를 구성한다."""
    aid, sid, boot = (str(uuid4()) for _ in range(3))
    eid = "direct-evt-1"
    scope_base = {"node_id": "jetson-d", "session_id": sid, "camera_id": "camera_200"}
    edge = dict(scope_base, assignment_id=aid, epoch=1, activation_id=str(uuid4()), event_sequence=3)
    body = json.dumps({"kind": "event", "event": {"event_id": eid, "camera_id": "camera_200"}, "edge": edge},
                      sort_keys=True, separators=(",", ":"))
    sha = hashlib.sha256(body.encode()).hexdigest()
    batch = "b" * 32
    relpath = f"2026/12/03/15/{batch}"

    # 미니PC 원본 보관 구조(.receipts/<batch>.json, manifest.json, detections.jsonl) 생성
    minipc_root = tmp_path / "CCTV-Data"
    stored_dir = minipc_root / relpath
    stored_dir.mkdir(parents=True)
    receipt_payload = {
        "stored": True,
        "event_id": eid,
        "sha256": sha,
        "decision": "accepted",
        "reason": "direct_owner_storage",
        "delivery_mode": "direct_minipc",
        "camera_id": "camera_200",
        "node_id": "jetson-d",
        "assignment_id": aid,
        "session_id": sid,
        "storage_batch_id": batch,
        "storage_relative_path": relpath,
    }
    prefix = json.dumps({"source": "node_outbox", "product_receipt": receipt_payload, "receivedAt": 1000.0},
                        ensure_ascii=False, allow_nan=False)
    det_bytes = (prefix[:-1] + ', "payload":' + body + "}\n").encode("utf-8")
    (stored_dir / "detections.jsonl").write_bytes(det_bytes)
    manifest_bytes = json.dumps({
        "version": 1,
        "batch_id": batch,
        "files": [{"path": "detections.jsonl", "bytes": len(det_bytes),
                   "sha256": hashlib.sha256(det_bytes).hexdigest()}],
    }).encode("utf-8")
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    (stored_dir / "manifest.json").write_bytes(manifest_bytes)
    receipt_payload["storage_manifest_sha256"] = manifest_sha
    receipts_dir = minipc_root / ".receipts"
    receipts_dir.mkdir(parents=True)
    (receipts_dir / f"{batch}.json").write_text(json.dumps({
        "status": "stored",
        "batch_id": batch,
        "manifest_sha256": manifest_sha,
        "relative_path": relpath,
        "stored_at": 1000.0,
    }))

    # 발신 원장(EdgeResultContext SQLite) 생성
    outbox_db = tmp_path / "results-context.sqlite3"
    with sqlite3.connect(outbox_db) as db:
        db.execute("PRAGMA application_id = 1162102613")
        db.execute("CREATE TABLE node_outbox(event_id TEXT PRIMARY KEY, sha256 TEXT, state TEXT, body TEXT, receipt TEXT)")
        db.execute(
            "INSERT INTO node_outbox VALUES(?,?,?,?,?)",
            (eid, sha, "committed", body, json.dumps(receipt_payload)),
        )

    # 세션 상태 디렉터리(cursor.json + archived.sqlite3) 생성
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    scope = dict(scope_base, database=str(outbox_db))
    dest = {"origin_id": "pole", "camera_id": "camera_200", "ssh_target": "user@host", "remote_root": "/data"}
    cursor = {"_destination": dest, "detections": {"scope": scope, "seen": {}, "ledger_id": "direct-ledger"}}
    (session_dir / "cursor.json").write_text(json.dumps(cursor))
    with sqlite3.connect(session_dir / "archived.sqlite3") as db:
        db.executescript("""CREATE TABLE archived(event_id,sha); CREATE TABLE identity(id,value);
        INSERT INTO identity VALUES(1,'direct-ledger');
        CREATE TABLE storage_acks(event_id,sha,origin_id,target,remote_root,batch_id,manifest_sha256,confirmed_at);""")
        db.execute("INSERT INTO archived VALUES(?,?)", (eid, sha))
        db.execute("INSERT INTO storage_acks VALUES(?,?,'pole','user@host','/data',?,?,1)",
                   (eid, sha, batch, manifest_sha))

    # etcd 제어 평면(results/<eid> 키 없음) 구성
    assignment = dict(scope_base, assignment_id=aid, state="retired", expected_id=None)
    control = {"controller_boot_id": boot, "state": {"controller_boot_id": boot, "assignments": {},
               "cameras": {"camera_200": {"active_id": None, "pending_id": None}}}}
    peer = RangePeer({"control": control, "assignments/" + aid: assignment})
    config = {"controller_boot_id": boot, "cluster_id": "123"}
    return session_dir, peer, config, aid, outbox_db, minipc_root, batch, relpath, eid


def test_direct_mode_accepts_verified_direct_event_without_etcd_result(direct_case):
    # 정상 직송: etcd results/<id> 없이도 발신 원장·영수증·미니PC 원본이 일치하면 24시간 후 정리 후보가 된다.
    folder, peer, cfg, _, _, minipc_root, _, _, _ = direct_case
    first = preview([folder], peer, cfg, clock=lambda: 100000, control_plane_only=True, minipc_root=minipc_root)
    assert first["control_plane_only"] is True
    assert first["counts"] == {"saved_records": 1, "unknown_confirmation_time": 0, "waiting_24h": 1}
    after = preview([folder], peer, cfg, first, clock=lambda: 100000 + DAY,
                    control_plane_only=True, minipc_root=minipc_root)
    assert after["counts"]["eligible"] == 1


def test_direct_mode_blocks_missing_receipts(direct_case):
    # 영수증 누락: storage_acks 누락, 발신 원장 미확정(pending), 미니PC 영수증 파일 누락 모두 정리 후보에서 제외한다.
    folder, peer, cfg, _, outbox_db, minipc_root, batch, _, eid = direct_case

    # 1) 미니PC 영수증 파일 누락
    receipt_file = minipc_root / ".receipts" / f"{batch}.json"
    saved_receipt = receipt_file.read_bytes()
    receipt_file.unlink()
    missing_remote = preview([folder], peer, cfg, clock=lambda: 100000,
                             control_plane_only=True, minipc_root=minipc_root)
    assert missing_remote["counts"]["evidence_mismatch"] == 1
    assert missing_remote["observed"] == {}
    receipt_file.write_bytes(saved_receipt)

    # 2) 발신 원장 영수증 누락(pending)
    with sqlite3.connect(outbox_db) as db:
        db.execute("UPDATE node_outbox SET state='pending', receipt=NULL WHERE event_id=?", (eid,))
    missing_outbox = preview([folder], peer, cfg, clock=lambda: 100000, control_plane_only=True)
    assert missing_outbox["counts"]["evidence_mismatch"] == 1
    assert missing_outbox["observed"] == {}

    # 3) storage_acks 누락
    with sqlite3.connect(folder / "archived.sqlite3") as db:
        db.execute("DELETE FROM storage_acks")
    missing_ack = preview([folder], peer, cfg, clock=lambda: 100000, control_plane_only=True)
    assert missing_ack["counts"]["unknown_confirmation_time"] == 1
    assert "waiting_24h" not in missing_ack["counts"]
    assert missing_ack["observed"] == {}


def test_direct_mode_blocks_same_id_hash_mismatch(direct_case):
    # 동일 ID의 해시 불일치: 발신 원장 본문 변조와 미니PC 원본 파일 변조 모두 evidence_mismatch로 차단한다.
    folder, peer, cfg, _, outbox_db, minipc_root, _, relpath, eid = direct_case

    # 1) 미니PC 원본 detections.jsonl 변조
    det_path = minipc_root / relpath / "detections.jsonl"
    original_det = det_path.read_bytes()
    det_path.write_bytes(original_det + b" ")
    tampered_remote = preview([folder], peer, cfg, clock=lambda: 100000,
                              control_plane_only=True, minipc_root=minipc_root)
    assert tampered_remote["counts"]["evidence_mismatch"] == 1
    assert tampered_remote["observed"] == {}
    det_path.write_bytes(original_det)

    # 2) 발신 원장 body 변조(동일 event_id, 해시 불일치)
    with sqlite3.connect(outbox_db) as db:
        db.execute("UPDATE node_outbox SET body = body || ' ' WHERE event_id=?", (eid,))
    tampered_outbox = preview([folder], peer, cfg, clock=lambda: 100000, control_plane_only=True)
    assert tampered_outbox["counts"]["evidence_mismatch"] == 1
    assert tampered_outbox["observed"] == {}


def test_legacy_mode_keeps_requiring_etcd_result_for_direct_and_legacy_events(case, direct_case):
    # 기존 모드 사건은 기존 etcd results/<id> 대조를 유지하며, 기존 모드에서는 직송 전용 사건을 통과시키지 않는다.
    legacy_folder, legacy_peer, legacy_cfg, _ = case
    legacy_first = preview([legacy_folder], legacy_peer, legacy_cfg, clock=lambda: 100000, control_plane_only=False)
    assert legacy_first["control_plane_only"] is False
    assert legacy_first["counts"]["waiting_24h"] == 1

    direct_folder, direct_peer, direct_cfg, _, _, _, _, _, _ = direct_case
    rejected = preview([direct_folder], direct_peer, direct_cfg, clock=lambda: 100000, control_plane_only=False)
    assert rejected["counts"]["evidence_mismatch"] == 1
    assert rejected["observed"] == {}
