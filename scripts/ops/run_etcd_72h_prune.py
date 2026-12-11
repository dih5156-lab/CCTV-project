#!/usr/bin/env python3
"""대용량 etcd(수백만 키)에서 72시간 경과 묶음만 청크별 보관·검증·정리·compaction·순차 defrag한다.

기존 `archive_owner_history.py`와 `prune_owner_history.py`의 안전 계약(고정 revision, 미니PC 영속 보관
Status 재조회, 32키 단일 키 CAS 삭제, automatic-mode OFF, 보호 키 보존)을 그대로 유지하면서
72시간 경과분만 스트리밍 선별해 메모리·보관 크기를 제한한다.
"""

from __future__ import annotations

import argparse
import base64
import http.client
import importlib.util
import json
import os
import sys
import time
import uuid
from pathlib import Path
from urllib.parse import urlsplit

from scripts.ops import archive_owner_history as archive
from scripts.ops import prune_owner_history as prune
from scripts.ops import sync_minipc_storage as sender
from src.services.edge_orchestrator import _sample_time
from src.services.edge_shared_owner.partitioned_storage import (
    PartitionedStore,
    sequence_key,
)

# 청크당 최대 5,000묶음(약 15,000키)으로 나누어 archive_owner_history/compact 상한과 메모리를 안전하게 유지한다.
DEFAULT_CHUNK_BUNDLES = 5000
COMPACT_EVERY_TXNS = 300


class _AdminPeer:
    """admin-client 묶음의 TLS·인증으로 고정 엔드포인트와 재사용 연결을 유지한다."""

    def __init__(self, endpoint: str, context, token: str, *, allow_writes: bool = False, timeout: int = 30):
        self.endpoint = endpoint
        self.context = context
        self.token = token
        self.allow_writes = allow_writes
        self.timeout = timeout
        self._connect()

    def _connect(self):
        target = urlsplit(self.endpoint)
        self.connection = http.client.HTTPSConnection(
            target.hostname, target.port, context=self.context, timeout=self.timeout
        )

    def close(self):
        try:
            self.connection.close()
        except OSError:
            pass

    def _post(self, path: str, body: dict, *, max_bytes: int = 16 * 1024 * 1024):
        payload = json.dumps(body)
        headers = {"Content-Type": "application/json", "Authorization": self.token}
        for attempt in range(2):
            try:
                self.connection.request("POST", path, payload, headers)
                resp = self.connection.getresponse()
                raw = resp.read(max_bytes + 1)
                if len(raw) > max_bytes:
                    raise ValueError(f"response too large on {path}")
                return resp.status, json.loads(raw)
            except (http.client.HTTPException, OSError):
                self.close()
                # 읽기 전용 조회만 재연결 재시도한다. 쓰기(/txn) 응답 유실은 절대 자동 재시도하지 않는다.
                if attempt == 0 and path == "/v3/kv/range":
                    self._connect()
                    continue
                raise

    def request(self, method: str, path: str, body: dict):
        if method != "POST":
            raise ValueError("POST only")
        if not self.allow_writes and path != "/v3/kv/range":
            raise ValueError(f"read-only peer blocked {path}")
        return self._post(path, body)

    def call_ok(self, path: str, body: dict, *, max_bytes: int = 16 * 1024 * 1024) -> dict:
        status, data = self._post(path, body, max_bytes=max_bytes)
        if status != 200:
            raise ValueError(f"etcd {path} HTTP {status}: {data}")
        return data


def _hex_segments(prefix: bytes) -> list[tuple[bytes, bytes]]:
    end = prefix[:-1] + b"0"
    points = [prefix, *(prefix + f"{i:02x}".encode() for i in range(256)), prefix + b"g", end]
    return list(zip(points, points[1:]))


def _stream_prefix(call, cluster_id: str, revision: int, group: str, *, page_limit: int = 256):
    """단일 고정 revision에서 사전순 256분할 스트리밍으로 키-값을 누락·중복 없이 순회한다."""
    prefix = (archive.PREFIX + group + "/").encode()
    for seg_start, seg_end in _hex_segments(prefix):
        start = seg_start
        while True:
            answer = call(
                "/v3/kv/range",
                {
                    "serializable": False,
                    "revision": str(revision),
                    "key": archive.encoded(start),
                    "range_end": archive.encoded(seg_end),
                    "limit": str(page_limit),
                    "sort_order": "ASCEND",
                    "sort_target": "KEY",
                },
            )
            header = answer["header"]
            if str(header["cluster_id"]) != cluster_id or int(header["revision"]) < revision:
                raise ValueError("cluster or snapshot revision mismatch during stream")
            rows = answer.get("kvs", [])
            for row in rows:
                key_bytes = base64.b64decode(row["key"], validate=True)
                if not start <= key_bytes < seg_end or not key_bytes.startswith(prefix):
                    raise ValueError("stream key out of segment bounds")
                mod = int(row["mod_revision"])
                if not 0 < mod <= revision:
                    raise ValueError("stream mod_revision out of bounds")
                yield key_bytes.decode(), row, mod
                start = key_bytes + b"\0"
            if not answer.get("more", False):
                break
            if not rows:
                raise ValueError("empty continued page")


def _write_archive_chunk(directory: Path, cluster_id: str, revision: int, rows_by_group: dict[str, list[tuple[str, dict, int]]]) -> dict:
    """선별된 3그룹 묶음을 표준 archive_owner_history 형식(catalog.json + 2MiB 배치)으로 저장한다."""
    directory.mkdir(mode=0o700, parents=True)
    batches, buffer = [], bytearray()
    groups = {g: 0 for g in archive.GROUPS}
    records = total_bytes = 0

    def flush():
        if not buffer:
            return
        batch_id = uuid.uuid4().hex
        folder = directory / batch_id
        folder.mkdir(mode=0o700)
        content = bytes(buffer)
        manifest = {
            "version": 1,
            "batch_id": batch_id,
            "source_cluster_id": cluster_id,
            "source_revision": str(revision),
            "files": [{"path": "owner-records.jsonl", "bytes": len(content), "sha256": archive.digest(content)}],
        }
        raw = archive.wire(manifest)
        archive.save(folder / "owner-records.jsonl", content)
        archive.save(folder / "manifest.json", raw)
        batches.append({"batch_id": batch_id, "manifest_sha256": archive.digest(raw)})
        buffer.clear()

    for group in archive.GROUPS:
        for _, row, mod in sorted(rows_by_group[group], key=lambda item: item[0]):
            val_bytes = base64.b64decode(row["value"], validate=True)
            rec = {
                "cluster_id": cluster_id,
                "snapshot_revision": str(revision),
                "key": row["key"],
                "value": row["value"],
                "mod_revision": str(mod),
            }
            raw = archive.wire(rec)
            if len(buffer) + len(raw) > archive.MAX_BATCH:
                flush()
            buffer.extend(raw)
            groups[group] += 1
            records += 1
            total_bytes += len(val_bytes)
    flush()
    catalog = {
        "version": 1,
        "cluster_id": cluster_id,
        "revision": str(revision),
        "groups": groups,
        "records": records,
        "value_bytes": total_bytes,
        "batches": batches,
        "scope": "filtered >72h history archive chunk for prune_owner_history",
    }
    archive.save(directory / "catalog.json", archive.wire(catalog))
    return catalog


def export_eligible_chunks(
    peer,
    cluster_id: str,
    output_dir: Path,
    *,
    cutoff: float,
    minipc_stored_ids: set[str],
    chunk_bundles: int = DEFAULT_CHUNK_BUNDLES,
    clock=time.time,
) -> dict:
    """고정 revision에서 72시간 경과·비보호·저장확인 완료 3키 묶음만 청크로 내보낸다(읽기 전용)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(mode=0o700, parents=True)

    def call(path, body):
        status, data = peer.request("POST", path, body)
        if status != 200:
            raise ValueError(f"etcd {path} HTTP {status}")
        return data

    head = call("/v3/kv/range", {"key": archive.encoded((archive.PREFIX + "control").encode()), "serializable": False})
    header = head["header"]
    if str(header["cluster_id"]) != cluster_id or not head.get("kvs"):
        raise ValueError("cluster mismatch or missing control")
    revision = int(header["revision"])

    store = PartitionedStore(peer, cluster_id, None, clock=clock, compact_observations=False)
    control, _ = store.read("control")
    protected_aids, protected_events = prune._protected(store, control, set())
    checked_progress_aids: set[str] = set()

    def ensure_progress_protected(aid: str):
        if aid in protected_aids or aid in checked_progress_aids:
            return
        checked_progress_aids.add(aid)
        pointer, _ = store.read("progress/" + aid)
        if type(pointer) is dict:
            for marker in (pointer, pointer.get("accepted")):
                if type(marker) is dict and marker.get("event_id"):
                    protected_events.add(marker["event_id"])

    # 1단계: requests/ 스트리밍 — 72시간 미만 요청은 즉시 버려 메모리 사용량을 최소화한다.
    old_requests: dict[str, list[tuple[str, dict, int, dict]]] = {}
    unlinkable: set[str] = set()
    req_scanned = req_kept = 0
    for full_key, row, mod in _stream_prefix(call, cluster_id, revision, "requests"):
        req_scanned += 1
        suffix = full_key.removeprefix(archive.PREFIX)
        val = json.loads(base64.b64decode(row["value"], validate=True))
        if type(val) is not dict:
            continue
        resp = val.get("response")
        eid = resp.get("event_id") if type(resp) is dict else None
        if not isinstance(eid, str):
            continue
        if not prune._receive_request(val):
            unlinkable.add(eid)
            continue
        stamp = resp.get("received_at")
        if not isinstance(stamp, str):
            continue
        try:
            ts = _sample_time(stamp)
        except Exception:
            continue
        if ts < cutoff:
            old_requests.setdefault(eid, []).append((suffix, row, mod, val))
            req_kept += 1

    # 2단계: results/ 스트리밍 — 72시간 경과 요청과 연결된 비보호·저장확인 완료 결과만 선별한다.
    eligible_results: dict[str, tuple[str, dict, int, str]] = {}
    wanted_sequences: dict[str, str] = {}
    res_scanned = 0
    skipped = dict.fromkeys(("recent_or_unlinked", "protected", "minipc_unconfirmed", "unrecognized"), 0)
    for full_key, row, mod in _stream_prefix(call, cluster_id, revision, "results"):
        res_scanned += 1
        suffix = full_key.removeprefix(archive.PREFIX)
        eid = suffix[len("results/"):]
        reqs = old_requests.get(eid)
        if not reqs or eid in unlinkable:
            skipped["recent_or_unlinked"] += 1
            continue
        val = json.loads(base64.b64decode(row["value"], validate=True))
        if type(val) is not dict or not isinstance(val.get("assignment_id"), str):
            skipped["unrecognized"] += 1
            continue
        compact_row = "receipt_key" in val
        try:
            seq_suffix = sequence_key(val)
        except Exception:
            skipped["unrecognized"] += 1
            continue
        if not compact_row:
            ts = val.get("received_at")
            if val.get("event_id") != eid or type(ts) not in (int, float) or float(ts) >= cutoff:
                skipped["recent_or_unlinked"] += 1
                continue
        else:
            # 축약 행은 관측(observed)만 허용한다.
            if not any(r[0] == val["receipt_key"] and r[3].get("response", {}).get("decision") == "observed" for r in reqs):
                skipped["unrecognized"] += 1
                continue
        aid = val["assignment_id"]
        ensure_progress_protected(aid)
        if aid in protected_aids or eid in protected_events:
            skipped["protected"] += 1
            continue
        if not compact_row and val.get("decision") == "accepted" and val.get("kind") == "event":
            if eid not in minipc_stored_ids:
                skipped["minipc_unconfirmed"] += 1
                continue
        if len(reqs) + 2 > prune.MAX_TXN_KEYS:
            skipped["unrecognized"] += 1
            continue
        eligible_results[eid] = (suffix, row, mod, seq_suffix)
        wanted_sequences[seq_suffix] = eid

    # 3단계: sequences/ 스트리밍 — 선별된 결과의 순번 키 일치본만 수집한다.
    eligible_sequences: dict[str, tuple[str, dict, int]] = {}
    seq_scanned = 0
    for full_key, row, mod in _stream_prefix(call, cluster_id, revision, "sequences"):
        seq_scanned += 1
        suffix = full_key.removeprefix(archive.PREFIX)
        eid = wanted_sequences.get(suffix)
        if eid is None:
            continue
        val = json.loads(base64.b64decode(row["value"], validate=True))
        if val == {"event_id": eid}:
            eligible_sequences[eid] = (suffix, row, mod)

    complete_eids = sorted(eid for eid in eligible_results if eid in eligible_sequences)
    chunks = []
    for idx in range(0, len(complete_eids), chunk_bundles):
        slice_eids = complete_eids[idx:idx + chunk_bundles]
        rows_by_group = {"results": [], "requests": [], "sequences": []}
        for eid in slice_eids:
            r_suf, r_row, r_mod, _ = eligible_results[eid]
            s_suf, s_row, s_mod = eligible_sequences[eid]
            rows_by_group["results"].append((r_suf, r_row, r_mod))
            rows_by_group["sequences"].append((s_suf, s_row, s_mod))
            for q_suf, q_row, q_mod, _ in old_requests[eid]:
                rows_by_group["requests"].append((q_suf, q_row, q_mod))
        chunk_name = f"chunk-{len(chunks):03d}"
        cat = _write_archive_chunk(output_dir / chunk_name, cluster_id, revision, rows_by_group)
        chunks.append({
            "name": chunk_name,
            "bundles": len(slice_eids),
            "records": cat["records"],
            "batches": len(cat["batches"]),
            "value_bytes": cat["value_bytes"],
        })

    summary = {
        "cluster_id": cluster_id,
        "snapshot_revision": revision,
        "cutoff": cutoff,
        "scanned": {"requests": req_scanned, "results": res_scanned, "sequences": seq_scanned},
        "requests_older_72h": req_kept,
        "eligible_bundles": len(complete_eids),
        "skipped": skipped,
        "chunks": chunks,
    }
    archive.save(output_dir / "export-summary.json", archive.wire(summary))
    return summary


def _fast_upload(remote, folder: Path, manifest: dict) -> None:
    """유선 LAN 대량 아카이브 보관 시 sync_minipc_storage.Remote의 1Mbps 제한(-l 1024) 없이 동일 SFTP 규약으로 올린다."""
    batch_id = manifest["batch_id"]
    destination = remote.config["remote_root"] + "/.incoming/" + batch_id
    lines = [f'put "{folder / item["path"]}" "{destination}/{item["path"]}"' for item in manifest["files"]]
    lines.append(f'put "{folder / "manifest.json"}" "{destination}/manifest.json"')
    remote.run(["sftp", *remote.options, "-b", "-", remote.target], ("\n".join(lines) + "\n").encode())


def upload_chunk_to_minipc(chunk_dir: Path, remote) -> dict:
    """청크의 모든 2MiB 배치를 미니PC CCTV-Owner-Archive로 전송하고 Status 재조회로 검증한다."""
    catalog = json.loads((chunk_dir / "catalog.json").read_bytes())
    receipts_dir = chunk_dir / "receipts"
    receipts_dir.mkdir(mode=0o700, exist_ok=True)
    uploaded = already = 0
    for batch in catalog["batches"]:
        bid, msha = batch["batch_id"], batch["manifest_sha256"]
        folder = chunk_dir / bid
        manifest = json.loads((folder / "manifest.json").read_bytes())
        receipt = remote.receiver("Status", bid, msha)
        if receipt.get("status") != "stored":
            _fast_upload(remote, folder, manifest)
            receipt = remote.receiver("Commit", bid, msha)
            uploaded += 1
        else:
            already += 1
        archive.verify_receipt(folder, receipt, batch)
        (receipts_dir / f"{bid}.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
    return {"chunk": chunk_dir.name, "batches": len(catalog["batches"]), "uploaded": uploaded, "already_stored": already}


def _wait_compaction_settle(
    endpoints: list[str],
    context,
    auth_for,
    *,
    poll_interval: float = 5.0,
    max_wait: float = 300.0,
    sleep=time.sleep,
    monotonic=time.monotonic,
) -> dict[str, int]:
    """비동기 MVCC compaction이 모든 멤버의 bbolt(dbSizeInUse)에 반영될 때까지 안정화를 기다린다.

    일부 팔로워의 압축이 끝나기 전에 defrag를 먼저 시작하면 공간 회수가 누락되므로,
    전 멤버의 dbSizeInUse가 연속 2회 변동 없고 멤버 간 격차가 5% 이내일 때 defrag로 넘어간다.
    """
    deadline = monotonic() + max_wait
    previous: dict[str, int] | None = None
    stable_ticks = 0
    latest: dict[str, int] = {}
    while True:
        current: dict[str, int] = {}
        for ep in endpoints:
            peer = _AdminPeer(ep, context, auth_for(ep), allow_writes=False, timeout=30)
            try:
                st = peer.call_ok("/v3/maintenance/status", {})
                current[ep] = int(st.get("dbSizeInUse") or st["dbSize"])
            finally:
                peer.close()
        latest = current
        vals = list(current.values())
        spread_ok = bool(vals) and max(vals) <= max(1, min(vals)) * 1.05
        if previous == current and spread_ok:
            stable_ticks += 1
            if stable_ticks >= 2:
                return latest
        else:
            stable_ticks = 0
        previous = current
        remaining = deadline - monotonic()
        if remaining <= 0:
            return latest
        sleep(min(poll_interval, remaining))


def compact_and_defrag(endpoints: list[str], context, auth_for, *, target_revision: int, settle_timeout: float = 300.0) -> dict:
    """MVCC compaction 후 전 멤버 압축 안정화를 확인하고 팔로워 우선 순차 defrag를 실행한다.

    etcd 단순 토큰은 발급 멤버에만 유효하므로 각 엔드포인트마다 직접 인증 토큰을 발급받아 호출한다.
    """
    leader_id = None
    before = {}
    for ep in endpoints:
        peer = _AdminPeer(ep, context, auth_for(ep), allow_writes=True, timeout=180)
        try:
            st = peer.call_ok("/v3/maintenance/status", {})
            before[ep] = {
                "member_id": st["header"]["member_id"],
                "leader": st["leader"],
                "dbSize": int(st["dbSize"]),
                "dbSizeInUse": int(st.get("dbSizeInUse", 0)),
                "revision": int(st["header"]["revision"]),
            }
            leader_id = st["leader"]
        finally:
            peer.close()

    # MVCC compaction은 리더에 비동기(physical=False)로 요청해 대용량 압축 시 HTTP 타임아웃을 피한다.
    # 이미 압축된 revision이면 그대로 안정화 대기 후 defrag 단계로 진행한다.
    leader_ep = next((ep for ep in endpoints if before[ep]["member_id"] == leader_id), endpoints[0])
    compactor = _AdminPeer(leader_ep, context, auth_for(leader_ep), allow_writes=True, timeout=180)
    try:
        st, data = compactor._post("/v3/kv/compaction", {"revision": str(target_revision), "physical": False})
        if st != 200 and "has been compacted" not in json.dumps(data):
            raise ValueError(f"etcd /v3/kv/compaction HTTP {st}: {data}")
    finally:
        compactor.close()
    settled_in_use = _wait_compaction_settle(endpoints, context, auth_for, max_wait=settle_timeout)

    # 팔로워 먼저, 리더 마지막 순서로 순차 defrag해 과반(2/3) 가용성을 유지한다.
    ordered = sorted(endpoints, key=lambda ep: 1 if before[ep]["member_id"] == leader_id else 0)
    after = {}
    for ep in ordered:
        peer = _AdminPeer(ep, context, auth_for(ep), allow_writes=True, timeout=600)
        try:
            t0 = time.monotonic()
            peer.call_ok("/v3/maintenance/defragment", {})
            elapsed = round(time.monotonic() - t0, 2)
            # 대용량 defrag가 5분 넘게 걸릴 수 있어 사후 조회 전 토큰을 새로 받는다.
            peer.token = auth_for(ep)
            st = peer.call_ok("/v3/maintenance/status", {})
            al = peer.call_ok("/v3/maintenance/alarm", {"action": "GET"})
            # 각 멤버 defrag 직후 선형 읽기로 정상 합류와 무경보를 확인한 뒤 다음 멤버로 넘어간다.
            peer.call_ok("/v3/kv/range", {"key": archive.encoded((archive.PREFIX + "control").encode()), "serializable": False})
            after[ep] = {
                "role": "leader" if before[ep]["member_id"] == leader_id else "follower",
                "defrag_seconds": elapsed,
                "dbSize_before": before[ep]["dbSize"],
                "dbSize_after": int(st["dbSize"]),
                "dbSizeInUse_after": int(st.get("dbSizeInUse", 0)),
                "reclaimed_bytes": before[ep]["dbSize"] - int(st["dbSize"]),
                "alarms": al.get("alarms", []),
            }
            if after[ep]["alarms"]:
                raise RuntimeError(f"alarm after defrag on {ep}: {after[ep]['alarms']}")
        finally:
            peer.close()
    return {
        "compacted_revision": target_revision,
        "settled_db_size_in_use": settled_in_use,
        "defrag_order": ordered,
        "members": after,
    }


def _load_admin_client(kit_dir: Path):
    root = kit_dir.resolve(strict=True)
    sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location("etcd_prune_admin_client", root / "client.py")
    client = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(client)
    config, context = client.settings(root)
    client.private(root / "credentials.json")
    creds = json.loads((root / "credentials.json").read_text())
    pin = json.loads((root / "cluster.json").read_text())

    def auth_for(endpoint=None):
        ep = endpoint or config["endpoints"][0]
        return client.api(
            ep, context, "/v3/auth/authenticate", {"name": config["user"], "password": creds[config["user"]]}
        )["token"]

    return config, context, str(pin["cluster_id"]), auth_for(), auth_for


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--admin-kit", type=Path, required=True, help="admin-client 디렉터리")
    parser.add_argument("--work-dir", type=Path, required=True, help="청크 보관·계획 작업 디렉터리")
    parser.add_argument("--minipc-stored", type=Path, required=True, help="미니PC CCTV-Data 저장 사건 ID JSON 목록")
    parser.add_argument("--minipc-config", type=Path, required=True, help="CCTV-Owner-Archive용 Remote 설정 JSON")
    parser.add_argument("--chunk-bundles", type=int, default=DEFAULT_CHUNK_BUNDLES)
    parser.add_argument(
        "--retention-hours",
        type=int,
        default=24,
        help="미니PC 저장 확인 후 etcd 보관 시간(기본 24, 최소 24; 미확인 사건은 72시간 단절 버퍼로 보호)",
    )
    parser.add_argument("--stage", choices=("export", "upload", "apply", "reclaim"), required=True)
    parser.add_argument("--compatible-readers", action="store_true", help="4노드 혼합 읽기 배포 확인 시 지정")
    args = parser.parse_args()
    if args.retention_hours < 24:
        parser.error("--retention-hours는 24 이상이어야 합니다")
    retention_seconds = args.retention_hours * 3600

    os.umask(0o077)
    config, context, cluster_id, token, refresh_auth = _load_admin_client(args.admin_kit)
    stored_ids = set(json.loads(args.minipc_stored.read_text()))

    if args.stage == "export":
        peer = _AdminPeer(config["endpoints"][0], context, token, allow_writes=False, timeout=30)
        try:
            summary = export_eligible_chunks(
                peer,
                cluster_id,
                args.work_dir,
                cutoff=time.time() - retention_seconds,
                minipc_stored_ids=stored_ids,
                chunk_bundles=args.chunk_bundles,
            )
            summary["retention_seconds"] = retention_seconds
            (args.work_dir / "export-summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
            )
        finally:
            peer.close()
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    remote_cfg = json.loads(args.minipc_config.read_text())
    remote = sender.Remote(remote_cfg)
    export_summary = json.loads((args.work_dir / "export-summary.json").read_text())

    if args.stage == "upload":
        results = [upload_chunk_to_minipc(args.work_dir / ch["name"], remote) for ch in export_summary["chunks"]]
        print(json.dumps({"uploaded_chunks": len(results), "details": results}, ensure_ascii=False, indent=2))
        return 0

    if args.stage == "apply":
        if not args.compatible_readers:
            raise ValueError("--compatible-readers required for apply")
        peer = _AdminPeer(config["endpoints"][0], context, token, allow_writes=True, timeout=30)
        try:
            store = PartitionedStore(peer, cluster_id, None, clock=time.time, compact_observations=False)
            cutoff = float(export_summary["cutoff"])
            saved_retention = int(export_summary.get("retention_seconds", retention_seconds))
            minipc_cb = lambda eid, row: eid in stored_ids  # noqa: E731
            txn_counter = 0

            def live_receipt(batch):
                return remote.receiver("Status", batch["batch_id"], batch["manifest_sha256"])

            def after_chunk(rev):
                nonlocal txn_counter
                txn_counter += 1
                if txn_counter % COMPACT_EVERY_TXNS == 0:
                    peer.token = refresh_auth()
                    peer.call_ok("/v3/kv/compaction", {"revision": str(rev), "physical": False})

            outcomes = []
            for ch in export_summary["chunks"]:
                cdir = args.work_dir / ch["name"]
                done_marker = cdir / "pruned.json"
                if done_marker.is_file():
                    prev = json.loads(done_marker.read_text())
                    outcomes.append(prev)
                    print(json.dumps({"chunk": ch["name"], "resumed_skip": True, **prev}), flush=True)
                    continue
                # 장시간 청크 적용 중 etcd 인증 토큰 만료(기본 5분)를 막기 위해 청크마다 토큰을 갱신한다.
                peer.token = refresh_auth()
                plan = prune.build_plan(
                    cdir, live_receipt, store, cutoff=cutoff, minipc_stored=minipc_cb,
                    retention_seconds=saved_retention,
                )
                res = prune.apply_plan(
                    store,
                    cdir,
                    live_receipt,
                    plan,
                    compatible_readers=True,
                    minipc_stored=minipc_cb,
                    after_chunk=after_chunk,
                )
                entry = {"chunk": ch["name"], **res}
                done_marker.write_text(json.dumps(entry, ensure_ascii=False, indent=2) + "\n")
                outcomes.append(entry)
                print(json.dumps(entry), flush=True)
            total_keys = sum(o["deleted_keys"] for o in outcomes)
            total_bundles = sum(o["deleted_bundles"] for o in outcomes)
            print(json.dumps({"status": "APPLIED", "deleted_bundles": total_bundles, "deleted_keys": total_keys}, indent=2))
        finally:
            peer.close()
        return 0

    if args.stage == "reclaim":
        # 현재 최신 revision으로 MVCC compaction + 팔로워 우선 순차 defrag 실행
        peer = _AdminPeer(config["endpoints"][0], context, refresh_auth(), allow_writes=False, timeout=30)
        try:
            st = peer.call_ok("/v3/maintenance/status", {})
            head_rev = int(st["header"]["revision"])
        finally:
            peer.close()
        result = compact_and_defrag(config["endpoints"], context, refresh_auth, target_revision=head_rev)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
