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
from contextlib import closing
from functools import lru_cache
from pathlib import Path

from src.services.edge_orchestrator import _identifier
from src.services.edge_service import _private_json
from src.services.edge_shared_owner.control_history_policy import pinned_assignment_ids
from src.services.edge_shared_owner.etcd_owner_cas import revision
from src.services.edge_shared_owner.etcd_transport import EtcdTLS
from src.services.edge_shared_owner.partitioned_storage import PartitionedStore

DAY = 86400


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


def preview(folders, peer, config, previous=None, clock=time.time, *, poc_receipt_complete=False):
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
        for eid, sha, origin, target, root, batch, manifest, ack_at in acks:
            if (not destination or destination["camera_id"] != scope["camera_id"]
                    or (origin, target, root) != (destination["origin_id"], destination["ssh_target"], destination["remote_root"])
                    or saved.get(eid) != sha or not re.fullmatch("[0-9a-f]{32}", batch)
                    or not re.fullmatch("[0-9a-f]{64}", manifest) or not math.isfinite(ack_at) or not 0 < ack_at <= now):
                counts["evidence_mismatch"] += 1
                continue
            _identifier(eid)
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
            "checked_at": now, "sessions": len(seen_scopes), "counts": dict(counts), "observed": observed}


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
        report = preview(args.sessions, peer, config, previous, poc_receipt_complete=args.poc_receipt_complete)
    # 새 파일에만 쓰므로 기존 원장·이전 관측 파일을 인자로 넘겨도 덮어쓰지 않는다.
    with os.fdopen(os.open(args.report, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as stream:
        json.dump(report, stream, allow_nan=False)
    print(json.dumps({k: v for k, v in report.items() if k != "observed"}))


if __name__ == "__main__":
    main()
