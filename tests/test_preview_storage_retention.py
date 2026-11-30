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
