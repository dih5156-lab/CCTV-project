"""지정 미니PC의 저장 확인과 담당권 참조 종료를 대조하는 읽기 전용 보관 점검."""

import argparse
import hashlib
import json
import math
import os
import re
import sqlite3
import stat
import time
from collections import Counter
from contextlib import closing, nullcontext
from functools import lru_cache
from pathlib import Path

from src.services.edge_orchestrator import _identifier
from src.services.edge_service import _private_json
from src.services.edge_shared_owner.control_history_policy import pinned_assignment_ids
from src.services.edge_shared_owner.etcd_owner_cas import revision
from src.services.edge_shared_owner.etcd_transport import EtcdTLS
from src.services.edge_shared_owner.partitioned_storage import (
    PartitionedStore,
    _default_control_plane_only,
)

DAY = 86400
OUTBOX_APPLICATION_ID = 1162102613


class Snapshot:
    """모든 제어·결과 키를 첫 선형 읽기와 같은 revision에서만 읽는다."""

    def __init__(self, peer):
        self.peer = peer
        self.rev = None

    def request(self, method, path, body):
        if (method, path) != ("POST", "/v3/kv/range"):
            raise ValueError("조회 전용")
        if self.rev is not None:
            body = dict(body, revision=str(self.rev))
        status, data = self.peer.request(method, path, body)
        if status == 200:
            head = revision(data["header"]["revision"])
            if self.rev is None:
                self.rev = head
            if head < self.rev:
                raise ValueError("스냅샷 revision 역행")
        return status, data


def local_events(folder):
    cursor_path = folder / "cursor.json"
    raw = cursor_path.read_bytes()
    cursor = json.loads(raw)
    det = cursor["detections"]
    saved = dict(det["seen"])
    acks = []
    ledger = folder / "archived.sqlite3"
    if ledger.exists() or det.get("ledger_id"):
        with closing(sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            db.execute("BEGIN")
            if det.get("ledger_id") and db.execute("SELECT value FROM identity WHERE id=1").fetchone() != (det["ledger_id"],):
                raise ValueError("송신 원장 식별자 불일치")
            for eid, sha in db.execute("SELECT event_id,sha FROM archived"):
                if saved.setdefault(eid, sha) != sha:
                    raise ValueError("커서와 원장의 원문 해시 불일치")
            if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='storage_acks'").fetchone():
                acks = db.execute("SELECT event_id,sha,origin_id,target,remote_root,batch_id,"
                                  "manifest_sha256,confirmed_at FROM storage_acks").fetchall()
    if cursor_path.read_bytes() != raw:
        raise ValueError("조회 도중 커서 변경, 다시 조회 필요")
    return det["scope"], cursor.get("_destination"), saved, acks


def _open_outbox(scope):
    """직송 모드 대조용으로 발신 원장(EdgeResultContext SQLite)을 읽기 전용으로 연다."""
    db_path = scope.get("database")
    if not isinstance(db_path, str) or not db_path:
        return nullcontext(None)
    path = Path(db_path)
    if not path.is_file():
        return nullcontext(None)
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    if db.execute("PRAGMA application_id").fetchone()[0] != OUTBOX_APPLICATION_ID:
        db.close()
        return nullcontext(None)
    return closing(db)


def _direct_outbox_evidence(outbox_db, eid, sha, identity, batch, manifest):
    """직송 모드에서 발신 원장의 ID·해시·미니PC 저장 영수증을 대조하고 배정 ID와 상대 경로를 돌려준다."""
    if outbox_db is None:
        return None
    row = outbox_db.execute(
        "SELECT sha256, state, body, receipt FROM node_outbox WHERE event_id=?",
        (eid,),
    ).fetchone()
    if row is None:
        return None
    outbox_sha, outbox_state, body_text, receipt_text = row
    if (
        outbox_state != "committed"
        or outbox_sha != sha
        or not isinstance(body_text, str)
        or not isinstance(receipt_text, str)
        or hashlib.sha256(body_text.encode()).hexdigest() != sha
    ):
        return None
    try:
        body = json.loads(body_text)
        receipt = json.loads(receipt_text)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(body, dict) or not isinstance(receipt, dict):
        return None
    edge = body.get("edge")
    event = body.get("event")
    if (
        body.get("kind") != "event"
        or not isinstance(edge, dict)
        or not isinstance(event, dict)
        or event.get("event_id") != eid
        or (edge.get("node_id"), edge.get("camera_id"), edge.get("session_id")) != identity
    ):
        return None
    aid = edge.get("assignment_id")
    if not isinstance(aid, str) or not aid:
        return None
    if (
        receipt.get("stored") is not True
        or receipt.get("decision") != "accepted"
        or receipt.get("delivery_mode") != "direct_minipc"
        or receipt.get("event_id") != eid
        or receipt.get("sha256") != sha
        or receipt.get("storage_batch_id") != batch
        or receipt.get("storage_manifest_sha256") != manifest
        or any(receipt.get(k) != edge.get(k) for k in ("node_id", "camera_id", "session_id", "assignment_id"))
    ):
        return None
    relpath = receipt.get("storage_relative_path")
    if relpath is not None and not isinstance(relpath, str):
        return None
    return aid, relpath


def _verify_minipc_archive_batch(minipc_root, batch, manifest, expected_relpath):
    """미니PC 보관 루트가 제공된 경우 영수증·매니페스트·detections.jsonl 원본 해시까지 직접 대조한다."""
    root = Path(minipc_root).resolve()
    receipt_path = root / ".receipts" / f"{batch}.json"
    if not receipt_path.is_file():
        return None
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    relpath = receipt.get("relative_path")
    if (
        not isinstance(receipt, dict)
        or receipt.get("status") != "stored"
        or receipt.get("batch_id") != batch
        or receipt.get("manifest_sha256") != manifest
        or not isinstance(relpath, str)
        or not relpath
        or (expected_relpath and relpath != expected_relpath)
    ):
        return None
    stored_dir = (root / relpath).resolve()
    if root not in stored_dir.parents:
        return None
    manifest_path = stored_dir / "manifest.json"
    if not manifest_path.is_file():
        return None
    manifest_bytes = manifest_path.read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != manifest:
        return None
    try:
        manifest_data = json.loads(manifest_bytes)
    except json.JSONDecodeError:
        return None
    det_entry = next(
        (item for item in manifest_data.get("files", ()) if item.get("path") == "detections.jsonl"),
        None,
    )
    det_path = stored_dir / "detections.jsonl"
    if det_entry is None or not det_path.is_file():
        return None
    det_bytes = det_path.read_bytes()
    if (
        len(det_bytes) != det_entry.get("bytes")
        or hashlib.sha256(det_bytes).hexdigest() != det_entry.get("sha256")
    ):
        return None
    verified = {}
    for raw_line in det_bytes.decode("utf-8").splitlines():
        if ', "payload":' not in raw_line or not raw_line.endswith("}"):
            return None
        try:
            row = json.loads(raw_line)
        except json.JSONDecodeError:
            return None
        pr = row.get("product_receipt")
        if not isinstance(pr, dict):
            return None
        eid = pr.get("event_id")
        sha = pr.get("sha256")
        raw_payload = raw_line.split(', "payload":', 1)[1][:-1]
        if (
            not isinstance(eid, str)
            or not isinstance(sha, str)
            or hashlib.sha256(raw_payload.encode()).hexdigest() != sha
        ):
            return None
        verified[eid] = sha
    return verified


def preview(
    folders,
    peer,
    config,
    previous=None,
    clock=time.time,
    *,
    poc_receipt_complete=False,
    control_plane_only=None,
    minipc_root=None,
):
    # 현재 저장 모드(제어 평면 전용 직송 vs 기존 etcd 결과 저장)에 따라 대조 증거를 선택한다.
    if control_plane_only is None:
        direct_mode = (
            bool(config["control_plane_only"])
            if "control_plane_only" in config
            else _default_control_plane_only()
        )
    else:
        direct_mode = bool(control_plane_only)
    verify_archive_batch = lru_cache(maxsize=256)(_verify_minipc_archive_batch)
    snapshot = Snapshot(peer)
    store = PartitionedStore(snapshot, config["cluster_id"], None, clock=clock)
    control, _ = store.read("control")
    boot = config["controller_boot_id"]
    if not control or control.get("controller_boot_id") != boot or control["state"]["controller_boot_id"] != boot:
        raise ValueError("제어기 세대 불일치")
    state = control["state"]
    pinned = pinned_assignment_ids(state)
    for camera in state["cameras"].values():
        for aid in (camera["active_id"], camera["pending_id"]):
            if aid:
                prior = state["assignments"][aid]["expected_id"]
                if prior:
                    pinned.add(prior)
    read_shared = lru_cache(maxsize=512)(store.read)
    observed = {}
    counts = Counter()
    seen_scopes = set()
    now = clock()
    if previous is None:
        previous = {}
    elif (previous["cluster_id"] != config["cluster_id"] or previous["boot_id"] != boot
          or not 0 < previous["revision"] <= snapshot.rev or not 0 < previous["checked_at"] <= now):
        raise ValueError("이전 관측과 클러스터·시간·revision 대조 실패")
    for folder in folders:
        scope, destination, saved, acks = local_events(folder)
        identity = (scope["node_id"], scope["camera_id"], scope["session_id"])
        if identity in seen_scopes:
            raise ValueError("같은 세션 경로 중복")
        seen_scopes.add(identity)
        counts["saved_records"] += len(saved)
        counts["unknown_confirmation_time"] += len(saved.keys() - {a[0] for a in acks})
        outbox_ctx = _open_outbox(scope) if direct_mode else nullcontext(None)
        with outbox_ctx as outbox_db:
            for eid, sha, origin, target, root, batch, manifest, ack_at in acks:
                if (not destination or destination["camera_id"] != scope["camera_id"]
                        or (origin, target, root) != (destination["origin_id"], destination["ssh_target"], destination["remote_root"])
                        or saved.get(eid) != sha or not re.fullmatch("[0-9a-f]{32}", batch)
                        or not re.fullmatch("[0-9a-f]{64}", manifest) or not math.isfinite(ack_at) or not 0 < ack_at <= now):
                    counts["evidence_mismatch"] += 1
                    continue
                _identifier(eid)
                if direct_mode:
                    # 직송 모드는 etcd results/<id>를 만들지 않으므로 발신 원장·저장 영수증(및 선택적 미니PC 원본)을 대조한다.
                    evidence = _direct_outbox_evidence(outbox_db, eid, sha, identity, batch, manifest)
                    if evidence is None or scope["camera_id"] not in state["cameras"]:
                        counts["evidence_mismatch"] += 1
                        continue
                    aid, relpath = evidence
                    if minipc_root is not None:
                        archived_events = verify_archive_batch(str(minipc_root), batch, manifest, relpath)
                        if not archived_events or archived_events.get(eid) != sha:
                            counts["evidence_mismatch"] += 1
                            continue
                    result_rev = "direct_minipc"
                else:
                    row, result_rev = store.read("results/" + eid)
                    if (not row or row["event_id"] != eid or row["decision"] != "accepted" or row["kind"] != "event"
                            or (row["node_id"], row["camera_id"], row["session_id"]) != identity
                            or row["sha256"] != sha or hashlib.sha256(row["body"].encode()).hexdigest() != sha):
                        counts["evidence_mismatch"] += 1
                        continue
                    body = json.loads(row["body"])
                    edge = body["edge"]
                    if (body["event"]["event_id"] != eid or body["kind"] != "event"
                            or any(edge[k] != row[k] for k in ("node_id", "camera_id", "session_id", "assignment_id"))
                            or scope["camera_id"] not in state["cameras"]):
                        counts["evidence_mismatch"] += 1
                        continue
                    # PoC 완료 기준 통일(2026-11-30): 외부 관제 연동 전에는 미니PC 저장 영수증 확인으로 완료 인정.
                    if not poc_receipt_complete and row["delivery_state"] not in ("delivered", "discarded"):
                        counts["central_delivery_unresolved"] += 1
                        continue
                    aid = row["assignment_id"]
                if aid in pinned:
                    counts["referenced"] += 1
                    continue
                assignment = state["assignments"].get(aid) or read_shared("assignments/" + aid)[0]
                if (not assignment or assignment["assignment_id"] != aid or assignment["state"] not in ("retired", "aborted")
                        or (assignment["node_id"], assignment["camera_id"], assignment["session_id"]) != identity):
                    counts["unverified_assignment"] += 1
                    continue
                pointer, pointer_rev = read_shared("progress/" + aid)
                if pointer and pointer["event_id"] == eid:
                    counts["referenced"] += 1
                    continue
                # 종료 시각이 없는 배정은 두 근거를 처음 함께 본 때부터 센다. 과거 날짜로 소급하지 않는다.
                key = hashlib.sha256(json.dumps([identity, eid, aid, sha, result_rev, pointer_rev, origin, target, root,
                                                 batch, manifest, ack_at]).encode()).hexdigest()
                first = previous.get("observed", {}).get(key)
                if first is None:
                    first = now
                elif not ack_at <= first <= previous["checked_at"]:
                    raise ValueError("최초 확인 시각 불일치")
                observed[key] = first
                counts["eligible" if now - first >= DAY else "waiting_24h"] += 1
    return {"cluster_id": config["cluster_id"], "boot_id": boot, "revision": snapshot.rev,
            "checked_at": now, "sessions": len(seen_scopes), "control_plane_only": direct_mode,
            "counts": dict(counts), "observed": observed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner-config", type=Path, required=True)
    parser.add_argument("--previous", type=Path, help="직전 점검에서 생성한 신뢰된 로컬 관측 파일")
    parser.add_argument("--report", type=Path, required=True, help="관측을 보존할 새 파일")
    parser.add_argument(
        "--poc-receipt-complete",
        action="store_true",
        help="PoC 기준: 외부 관제 소비 대기 없이 원소속 미니PC 저장 영수증을 최종 완료로 인정",
    )
    parser.add_argument(
        "--control-plane-only",
        action="store_true",
        default=None,
        help="제어 평면 전용 etcd·미니PC 직송 모드 기준으로 발신 원장과 저장 영수증을 대조",
    )
    parser.add_argument(
        "--minipc-root",
        type=Path,
        help="선택: 직송 모드에서 미니PC 보관 원본(영수증·매니페스트·detections.jsonl)까지 함께 대조할 루트 경로",
    )
    parser.add_argument("sessions", nargs="+", type=Path, help="cursor.json이 있는 세션 디렉터리")
    args = parser.parse_args()
    config = _private_json(args.owner_config)
    with closing(EtcdTLS(config["endpoints"], ca_file=config["ca_file"], token_file=config["token_file"],
                         cluster_id=config["cluster_id"])) as peer:
        peer.context.load_cert_chain(config["cert_file"], config["key_file"])
        previous = None
        if args.previous:
            # 장비별 관측 파일은 사건 수에 따라 인증 설정 파일의 64KiB 상한보다 커질 수 있다.
            with os.fdopen(os.open(args.previous, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)) as stream:
                info = os.fstat(stream.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
                    raise ValueError("사용자 전용 관측 파일 필요")
                previous = json.load(stream)
        report = preview(
            args.sessions,
            peer,
            config,
            previous,
            poc_receipt_complete=args.poc_receipt_complete,
            control_plane_only=args.control_plane_only,
            minipc_root=args.minipc_root,
        )
    # 새 파일에만 쓰므로 기존 원장·이전 관측 파일을 인자로 넘겨도 덮어쓰지 않는다.
    with os.fdopen(os.open(args.report, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as stream:
        json.dump(report, stream, allow_nan=False)
    print(json.dumps({k: v for k, v in report.items() if k != "observed"}))


if __name__ == "__main__":
    main()
