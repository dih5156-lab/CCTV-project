#!/usr/bin/env python3
"""보관 완료 파일만 읽는 미니PC POC 조회 API. 외부 공개는 TLS 프록시 뒤에서만 한다."""

from __future__ import annotations

import argparse
import base64
import fcntl
import hashlib
import hmac
import ipaddress
import json
import logging
import math
import os
import re
import shutil
import sqlite3
import ssl
import stat
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
from http import HTTPStatus
from http.client import HTTPSConnection
from itertools import groupby
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from wsgiref.simple_server import WSGIRequestHandler, make_server

import receive
from node_status import identifier, project_nodes, project_ownership

PREFIX = "/api/v1/archive/events"
# 실장비 다채널 스냅샷/크롭 포함 최근 100배치(~40~80MiB) 및 연속 운전 영수증 누적을 수용하되 상한은 유지한다.
MAX_QUERY_BYTES = 256 * 1024 * 1024
# 관제 단일 HTML 껍데기는 256KiB를 넘을 수 있어 JSON 영수증 상한(receive.MAX_JSON)과 분리한다.
MAX_CONSOLE_HTML = 512 * 1024
MAX_INDEX_ENTRIES = 100000
MAX_ROWS = 10000
RULE_TOPICS = {"cctv/rules/intrusion/filtered": "intrusion_confidence_filter",
              "cctv/rules/intrusion/critical": "intrusion_high_confidence_routing"}
IMAGE_KEYS = {"snapshot_path", "crop_path", "image_path", "snapshot_url", "image_url"}
RECORD = re.compile(r"([a-f0-9]{32}):([1-9][0-9]{0,9})")
IMAGE = re.compile(r"[a-f0-9]{64}\.(jpg|jpeg|png)")
NODES_PATH = "/api/v1/system/nodes"
ARCHIVE_SUMMARY_PATH = "/api/v1/archive/summary"
STORAGE_HEALTH_PATH = "/api/v1/system/storage-health"
MODE_PATH = "/v1/orchestration/automatic-mode"
KST = timezone(timedelta(hours=9))
ALERT_EVENT_TYPES = ("fall_detected", "head")
STATIC = {"/node-status.mjs": ("node-status.mjs", "text/javascript; charset=utf-8"),"/automatic-mode.mjs": ("automatic-mode.mjs", "text/javascript; charset=utf-8"),
          "/automatic-console.mjs": ("automatic-console.mjs", "text/javascript; charset=utf-8"),"/archive": ("archive.html", "text/html; charset=utf-8"),
          "/archive.js": ("archive.js", "text/javascript; charset=utf-8"),
          "/archive.css": ("archive.css", "text/css; charset=utf-8")}


class APIError(Exception):
    def __init__(self, status, code):
        self.status, self.code = status, code
        super().__init__(code)


def checked(condition):
    if not condition:
        raise APIError(409, "ARCHIVE_INCONSISTENT")


def parse_json(data):
    def invalid_constant(value):
        raise ValueError("non-finite JSON")
    return json.loads(data, object_pairs_hook=receive.unique_object, parse_constant=invalid_constant)


class Reader:
    """요청별 읽기 예산을 공유해 손상되거나 비대해진 archive를 무제한 읽지 않는다."""

    def __init__(self, root):
        self.root = Path(root)
        self.remaining = MAX_QUERY_BYTES

    def read(self, path, limit):
        receive.plain_path(path)
        if path.stat().st_size > self.remaining:
            raise APIError(503, "QUERY_BUDGET_EXCEEDED")
        data = receive.read_file(path, limit)
        self.remaining -= len(data)
        return data

    @contextmanager
    def locked(self):
        receive.plain_path(self.root)
        checked(self.root.is_absolute() and self.root.is_dir())
        # 수신기와 같은 잠금을 공유한다. 조회는 복구·receipt 갱신을 하지 않는다.
        path = self.root / ".archive.lock"
        receive.plain_path(path)
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as lock:
            info = os.fstat(lock.fileno())
            checked(stat.S_ISREG(info.st_mode) and info.st_nlink == 1)
            # 수신기의 짧은 저장 구간은 기다리되 장기 잠금이 조회 작업자를 묶지 않게 한다.
            deadline = time.monotonic() + 0.5
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise
                    time.sleep(min(0.025, remaining))
            yield

    def receipt(self, batch):
        value = parse_json(self.read(self.root / ".receipts" / (batch + ".json"), receive.MAX_JSON))
        checked(isinstance(value, dict))
        digest = value.get("manifest_sha256")
        checked(isinstance(digest, str) and re.fullmatch(r"[a-f0-9]{64}", digest))
        receive.receipt_path(value, batch, digest)
        return value

    def recent(self):
        directory = self.root / ".receipts"
        receive.plain_path(directory)
        candidates = []
        with os.scandir(directory) as entries:
            for count, entry in enumerate(entries, 1):
                if count > MAX_INDEX_ENTRIES:
                    raise APIError(503, "QUERY_BUDGET_EXCEEDED")
                if entry.name.startswith(".write-"):
                    continue
                checked(re.fullmatch(r"[a-f0-9]{32}\.json", entry.name))
                candidates.append((entry.stat(follow_symlinks=False).st_mtime_ns, entry.name[:-5]))
        # 수천 개 누적 후에도 전체 JSON을 매번 열지 않도록 최신 mtime 후보군만 읽어 stored_at 순서를 확정한다.
        candidates.sort(key=lambda item: (-item[0], item[1]))
        receipts = []
        for _, batch_id in candidates[:256]:
            receipt = self.receipt(batch_id)
            if receipt["status"] == "stored":
                receipts.append(receipt)
        receipts.sort(key=lambda item: (-datetime.fromisoformat(item["stored_at"]).timestamp(), item["batch_id"]))
        return receipts[:100], len(receipts) > 100 or len(candidates) > 256

    def batch(self, receipt, *, load_images=True):
        try:
            return self._batch(receipt, load_images=load_images)
        except FileNotFoundError:
            raise APIError(409, "ARCHIVE_INCONSISTENT") from None

    def _batch(self, receipt, *, load_images=True):
        batch = receipt["batch_id"]
        directory = self.root / receive.receipt_path(receipt, batch, receipt["manifest_sha256"])
        checked(receipt["status"] == "stored")
        saved = parse_json(self.read(directory / "receipt.json", receive.MAX_JSON))
        checked(saved == receipt)
        raw = self.read(directory / "manifest.json", receive.MAX_JSON)
        checked(hashlib.sha256(raw).hexdigest() == receipt["manifest_sha256"])
        manifest = parse_json(raw)
        checked(isinstance(manifest, dict) and type(manifest.get("version")) is int and manifest["version"] == 1)
        checked(manifest.get("batch_id") == batch and manifest.get("files") == receipt.get("files"))
        files = manifest.get("files")
        checked(isinstance(files, list) and 1 <= len(files) <= 32)
        contents, total = {}, 0
        for item in files:
            checked(isinstance(item, dict) and set(item) == {"path", "bytes", "sha256"})
            name, size, digest = item["path"], item["bytes"], item["sha256"]
            checked(isinstance(name, str) and receive.FILE_NAME.fullmatch(name) and name not in contents)
            checked(type(size) is int and 0 < size <= receive.MAX_BATCH)
            checked(isinstance(digest, str) and re.fullmatch(r"[a-f0-9]{64}", digest))
            total += size
            checked(total <= receive.MAX_BATCH)
            # 목록 조회에서는 manifest SHA256이 검증된 이미지 메타·파일 크기만 확인해 100배치 JPEG 전체 디스크 읽기를 피한다.
            if not load_images and name.startswith("images/"):
                file_path = directory / name
                receive.plain_path(file_path)
                checked(file_path.stat().st_size == size)
                contents[name] = (digest, size)
            else:
                data = self.read(directory / name, receive.MAX_BATCH)
                checked(len(data) == size and hashlib.sha256(data).hexdigest() == digest)
                contents[name] = data
        checked(isinstance(manifest.get("image_references", {}), dict))
        return manifest, contents


def first_value(mapping, keys):
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def optional_string(value):
    checked(value is None or (isinstance(value, str) and len(value) <= 4096))
    return value


def iso_time(value):
    # 없는 시각을 현재 시각/보관 시각으로 채우거나 단위·timezone을 추정하지 않는다.
    try:
        if type(value) in (int, float) and math.isfinite(value):
            return datetime.fromtimestamp(value, timezone.utc).isoformat()
        if isinstance(value, str):
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            return parsed.isoformat() if parsed.utcoffset() is not None else None
    except (ValueError, OverflowError, OSError):
        pass
    return None


def image_references(entry):
    # 송신기의 IMAGE_KEYS 계약을 사용하되 악성 중첩 구조의 탐색량을 제한한다.
    pending, count = [(entry, 0)], 0
    while pending:
        value, depth = pending.pop()
        count += 1
        checked(depth <= 64 and count <= 20000)
        if isinstance(value, dict):
            for key, item in value.items():
                if key in IMAGE_KEYS and isinstance(item, str) and item:
                    yield item
                else:
                    pending.append((item, depth + 1))
        elif isinstance(value, list):
            pending.extend((item, depth + 1) for item in value)


def event_item(entry, line, receipt, manifest, contents, *, source_file_sha256=None):
    checked(isinstance(entry, dict))
    payload = entry.get("payload", entry)
    checked(isinstance(payload, dict))
    topic = payload.get("topic")
    edge = {}
    if "topic" in payload and isinstance(payload.get("event"), dict):
        payload = payload["event"]
    if "kind" in payload and "edge" in payload:
        # 제품 실행 봉투만 벗겨 읽는다. 관측 표본·담당권 정보를 탐지 사건으로 승격하지 않는다.
        checked(set(payload) == {"kind", "event", "edge"} and payload["kind"] == "event")
        result, edge = payload["event"], payload["edge"]
        checked(isinstance(result, dict) and isinstance(edge, dict))
        checked(isinstance(result.get("event_id"), str) and bool(result["event_id"]))
        checked(isinstance(result.get("camera_id"), str) and bool(result["camera_id"])
                and result["camera_id"] == edge.get("camera_id"))
        payload = result
    event, device, raw = (payload.get(key, {}) for key in ("event", "device", "raw"))
    checked(all(isinstance(value, dict) for value in (event, device, raw)))
    camera = first_value(payload, ("camera_id", "cameraId"))
    if camera is None:
        camera = first_value(device, ("camera_id", "cameraId"))
    device_camera = first_value(device, ("camera_id", "cameraId"))
    checked(device_camera is None or camera == device_camera)
    kind = first_value(event, ("event_type", "eventType", "type"))
    if kind is None:
        kind = first_value(payload, ("type", "event_type", "eventType"))
    binding = manifest.get("camera_origin") or {}
    checked(isinstance(binding, dict))
    origin = optional_string(binding.get("origin_id"))
    if origin:
        checked(binding.get("camera_id") == camera)
    # 과거 자료는 확인 가능한 토픽·제품 봉투만 사용한다. ID나 bbox 유무로 역할을 추정하지 않는다.
    marker = payload.get("record_kind")
    rule_id = RULE_TOPICS.get(topic) if isinstance(topic, str) else None
    if rule_id is None and marker == "rule_result" and payload.get("rule_id") in RULE_TOPICS.values():
        rule_id = payload["rule_id"]
    direct = isinstance(topic, str) and topic == f"cctv/ai/events/{camera}/{kind}"
    if rule_id:
        role = "rule_result"
    elif marker in (None, "detection") and (edge or direct or marker == "detection"):
        role = "detection"
    else:
        role = "unknown"
    object_id = payload.get("object_id", raw.get("object_id"))
    checked(object_id is None or type(object_id) is int or (isinstance(object_id, str) and re.fullmatch(r"[0-9]{1,20}", object_id)))
    checked(object_id is None or 0 <= int(object_id) <= 2**64 - 1)
    occurred = first_value(payload, ("timestamp", "occurred_at"))
    received = entry.get("receivedAt")
    checked(occurred is None or type(occurred) in (int, float, str))
    checked(received is None or type(received) in (int, float, str))
    record_id = f'{receipt["batch_id"]}:{line}'
    images = []
    for reference in sorted(set(image_references(entry))):
        path = manifest.get("image_references", {}).get(reference)
        checked(isinstance(path, str) and path.startswith("images/") and IMAGE.fullmatch(path[7:]) and path in contents)
        entry_val = contents[path]
        if isinstance(entry_val, tuple):
            img_digest, img_size = entry_val
        else:
            img_digest, img_size = hashlib.sha256(entry_val).hexdigest(), len(entry_val)
        checked(img_digest == path[7:].split(".")[0])
        if any(image["image_name"] == path[7:] for image in images):
            continue
        images.append({"image_name": path[7:], "sha256": img_digest, "bytes": img_size,
                       "url": f"{PREFIX}/{record_id}/images/{path[7:]}"})
    confidence = event.get("confidence", payload.get("confidence"))
    if type(confidence) not in (int, float) or not 0 <= confidence <= 1:
        confidence = None
    # 묶음당 동일한 detections.jsonl 해시를 행마다 반복 계산하지 않도록 호출자가 미리 계산한 값을 재사용한다.
    file_digest = (
        source_file_sha256
        if source_file_sha256 is not None
        else hashlib.sha256(contents["detections.jsonl"]).hexdigest()
    )
    return {"confidence": confidence, "origin_id": origin, "processing_node": optional_string(edge.get("node_id")),
            "record_kind": role, "rule_id": rule_id, "record_id": record_id, "batch_id": receipt["batch_id"],
            "event_id": optional_string(payload.get("event_id")), "camera_id": optional_string(camera),
            "event_type": optional_string(kind), "object_id": None if object_id is None else str(object_id),
            "occurred_at": iso_time(occurred), "received_at": iso_time(received), "stored_at": receipt["stored_at"],
            "storage_status": "stored", "delivery_status": "unknown", "images": images,
            "source_timestamp": occurred, "source_received_at": received,
            "manifest_sha256": receipt["manifest_sha256"],
            "source_file_sha256": file_digest, "line_number": line}


def batch_items(receipt, manifest, contents, *, index_fields=False):
    data = contents.get("detections.jsonl", b"")
    checked(not data or data.endswith(b"\n"))
    # 묶음 전체 detections.jsonl의 SHA256은 1회만 계산해 색인 시 O(N^2) 해싱 지연을 없앤다.
    source_sha = hashlib.sha256(data).hexdigest() if "detections.jsonl" in contents else None
    for line, raw in enumerate(data.splitlines(), 1):
        if line > MAX_ROWS:
            raise APIError(503, "QUERY_BUDGET_EXCEEDED")
        try:
            entry = parse_json(raw)
            item = event_item(entry, line, receipt, manifest, contents, source_file_sha256=source_sha)
            if index_fields:
                identity = [item["origin_id"], item["camera_id"], item["event_id"]]
                item["incident"] = (json.dumps(identity, ensure_ascii=True) if all(identity)
                                    and item["record_kind"] != "unknown" else item["record_id"])
                # 수신시각·영수증은 전달 때마다 달라지므로 검출 본문만 충돌 대조에 사용한다.
                source = entry.get("payload", entry)
                if "topic" in source and isinstance(source.get("event"), dict):
                    source = source["event"]
                if source.get("kind") == "event" and "edge" in source:
                    source = source["event"]
                item["digest"] = hashlib.sha256(json.dumps(source, ensure_ascii=False, sort_keys=True,
                                                           separators=(",", ":"), allow_nan=False).encode()).hexdigest()
            yield item
        except (APIError, ValueError, TypeError, KeyError, RecursionError):
            logging.getLogger(__name__).warning("archive row rejected: batch=%s line=%d", receipt["batch_id"], line)
            raise


_INDEX_SYNC_LOCKS_GUARD = threading.Lock()
_INDEX_SYNC_LOCKS = {}
_BACKGROUND_WARMED_AT = {}
_SUMMARY_CACHE = {}
_SUMMARY_CACHE_GUARD = threading.Lock()
_REQUIRED_INDEX_OBJECTS = frozenset({
    "batches", "events", "event_camera", "event_identity", "batch_day", "batch_stamp", "event_kind_batch",
})
_INDEX_COMMIT_CHUNK = 16


def _index_sync_lock(path):
    key = str(path.resolve())
    with _INDEX_SYNC_LOCKS_GUARD:
        lock = _INDEX_SYNC_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _INDEX_SYNC_LOCKS[key] = lock
        return lock


def _ensure_search_schema(db):
    # 최초 WAL 전환과 스키마/인덱스 생성은 _index_sync_lock 안에서 한 번만 수행해 동시 초기 기동 경합을 막는다.
    if db.execute("PRAGMA journal_mode").fetchone()[0].lower() != "wal":
        db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=NORMAL")
    # 이미 스키마와 인덱스가 준비된 경우 불필요한 DDL 쓰기 잠금을 잡지 않는다.
    existing = {
        name for (name,) in db.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table', 'index')"
        ).fetchall()
    }
    if _REQUIRED_INDEX_OBJECTS.issubset(existing):
        return
    db.execute("BEGIN IMMEDIATE")
    try:
        db.execute("CREATE TABLE IF NOT EXISTS batches (batch TEXT PRIMARY KEY, inode INTEGER, modified INTEGER, day TEXT, stamp REAL, indexed INTEGER)")
        db.execute("CREATE TABLE IF NOT EXISTS events (batch TEXT, line INTEGER, camera TEXT, kind TEXT, incident TEXT, role TEXT, digest TEXT, rule_id TEXT, origin TEXT, node TEXT, PRIMARY KEY(batch,line))")
        db.execute("CREATE INDEX IF NOT EXISTS event_camera ON events(camera,kind,batch)")
        db.execute("CREATE INDEX IF NOT EXISTS event_identity ON events(incident)")
        # 날짜 범위 조건에서 후보 사건을 먼저 좁힐 수 있도록 저장일 인덱스를 둔다.
        db.execute("CREATE INDEX IF NOT EXISTS batch_day ON batches(day,batch)")
        # 최신순 조회·위험 알림·시간별 집계가 25만 건 전체 정렬을 피하도록 저장시각·유형 인덱스를 둔다.
        db.execute("CREATE INDEX IF NOT EXISTS batch_stamp ON batches(stamp DESC,batch)")
        db.execute("CREATE INDEX IF NOT EXISTS event_kind_batch ON events(kind,batch)")
        db.execute("COMMIT")
    except Exception:
        if db.in_transaction:
            db.execute("ROLLBACK")
        raise


def _sync_search_index(db, root, index_where, index_args):
    """영수증 검증과 미색인 묶음 파싱은 쓰기 잠금 밖에서 수행하고, 반영할 변경만 짧게 커밋한다."""
    known = {b: (ino, ns) for b, ino, ns in db.execute("SELECT batch,inode,modified FROM batches")}
    receipts = root / ".receipts"
    receive.plain_path(receipts)
    changed = []
    with os.scandir(receipts) as entries:
        for entry in entries:
            if entry.name.startswith(".write-"):
                continue
            checked(re.fullmatch(r"[0-9a-f]{32}\.json", entry.name))
            batch = entry.name[:-5]
            info = entry.stat(follow_symlinks=False)
            checked(stat.S_ISREG(info.st_mode) and info.st_nlink == 1)
            if known.pop(batch, None) == (info.st_ino, info.st_mtime_ns):
                continue
            receipt = Reader(root).receipt(batch)
            if receipt["status"] == "stored":
                saved = datetime.fromisoformat(receipt["stored_at"])
                changed.append((batch, info.st_ino, info.st_mtime_ns, saved.date().isoformat(), saved.timestamp()))
            else:
                changed.append((batch, None, None, None, None))
    removed = list(known)
    if changed or removed:
        db.execute("BEGIN IMMEDIATE")
        try:
            for batch, ino, ns, day, stamp in changed:
                db.execute("DELETE FROM events WHERE batch=?", (batch,))
                if ino is not None:
                    db.execute("INSERT OR REPLACE INTO batches VALUES(?,?,?,?,?,0)", (batch, ino, ns, day, stamp))
                else:
                    db.execute("DELETE FROM batches WHERE batch=?", (batch,))
            for batch in removed:
                db.execute("DELETE FROM events WHERE batch=?", (batch,))
                db.execute("DELETE FROM batches WHERE batch=?", (batch,))
            db.execute("COMMIT")
        except Exception:
            if db.in_transaction:
                db.execute("ROLLBACK")
            raise

    unindexed = [row[0] for row in db.execute(
        "SELECT batch FROM batches WHERE indexed=0 AND " + index_where, index_args
    ).fetchall()]
    if not unindexed:
        return
    # 파일 읽기·SHA256 검증·파싱을 쓰기 잠금 밖에서 묶어 처리해 동시 조회의 503(database is locked)을 막는다.
    for start in range(0, len(unindexed), _INDEX_COMMIT_CHUNK):
        chunk = unindexed[start:start + _INDEX_COMMIT_CHUNK]
        prepared = []
        for batch in chunk:
            source = Reader(root)
            receipt = source.receipt(batch)
            manifest, contents = source.batch(receipt, load_images=False)
            rows = [
                (batch, row["line_number"], row["camera_id"], row["event_type"], row["incident"],
                 row["record_kind"], row["digest"], row["rule_id"], row["origin_id"], row["processing_node"])
                for row in batch_items(receipt, manifest, contents, index_fields=True)
            ]
            prepared.append((batch, rows))
        db.execute("BEGIN IMMEDIATE")
        try:
            for batch, rows in prepared:
                db.execute("DELETE FROM events WHERE batch=?", (batch,))
                if rows:
                    db.executemany("INSERT INTO events VALUES(?,?,?,?,?,?,?,?,?,?)", rows)
                db.execute("UPDATE batches SET indexed=1 WHERE batch=?", (batch,))
            db.execute("COMMIT")
        except Exception:
            if db.in_transaction:
                db.execute("ROLLBACK")
            raise


def _recent_incidents_fast(db, limit, offset):
    """batch_stamp 내림차순 인덱스로 최신 후보만 좁혀 전체 window 정렬(14초+)을 피한다."""
    need = offset + limit
    total = int(db.execute("SELECT count(DISTINCT incident) FROM events").fetchone()[0] or 0)
    if total == 0 or offset >= total:
        return [], total
    window = min(max(need * 8, 250), 20000)
    # CROSS JOIN으로 batch_stamp 커버링 인덱스를 강제해 temp B-tree 전체 정렬 없이 최신 후보만 읽는다.
    recent_rows = db.execute(
        "SELECT events.incident, batches.stamp FROM batches CROSS JOIN events USING(batch) "
        "ORDER BY batches.stamp DESC, batches.batch LIMIT ?",
        (window,),
    ).fetchall()
    if not recent_rows:
        return [], total
    scanned_all = len(recent_rows) < window
    t_cut = recent_rows[-1][1]
    cand_incidents = list(dict.fromkeys(row[0] for row in recent_rows))
    placeholders = ",".join("?" for _ in cand_incidents)
    ranked_rows = db.execute(
        f"WITH ranked AS ("
        f" SELECT events.batch, events.line, events.incident, batches.stamp,"
        f" row_number() OVER (PARTITION BY events.incident ORDER BY"
        f" CASE events.role WHEN 'detection' THEN 0 ELSE 1 END, batches.stamp, events.batch, events.line) AS position"
        f" FROM events JOIN batches USING(batch) WHERE events.incident IN ({placeholders})"
        f") SELECT batch, line, incident, stamp FROM ranked WHERE position=1"
        f" ORDER BY stamp DESC, batch, line",
        cand_incidents,
    ).fetchall()
    # 미스캔 행은 모두 stamp <= t_cut이므로 대표 시각 > t_cut인 사건이 need건 이상이면 전체 정렬과 수학적으로 동일하다.
    guaranteed = ranked_rows if scanned_all else [row for row in ranked_rows if row[3] > t_cut]
    if len(guaranteed) < need and not scanned_all:
        return None, total
    page = ranked_rows[offset:offset + limit]
    return [(batch, line, incident) for batch, line, incident, _ in page], total


def history_page(reader, options):
    """원본 외부의 재구축 가능한 색인으로 후보를 찾고 반환할 행은 원본과 다시 대조한다."""
    directory = reader.root.with_name(reader.root.name + "-Search")
    directory.mkdir(mode=0o700, exist_ok=True)
    receive.plain_path(directory)
    info = directory.stat()
    checked(info.st_uid == os.getuid() and not info.st_mode & 0o077)
    summaries = {}
    path = directory / "events-v2.sqlite3"
    if path.exists():
        receive.plain_path(path)
        checked(path.is_file() and path.stat().st_nlink == 1)
    try:
        # 재구축 가능한 검색 색인 DB는 WAL+짧은 쓰기 커밋으로 읽기·쓰기 경합(503)을 분리한다.
        with closing(sqlite3.connect(path, timeout=15, isolation_level=None)) as db:
            db.execute("PRAGMA busy_timeout=15000")

            dates, args = [], []
            for field, clause in (("stored_from", "day >= ?"), ("stored_to", "day <= ?")):
                if options.get(field):
                    dates.append(clause)
                    args.append(options[field])
            where = " AND ".join(dates) or "1"
            # 백그라운드 색인기가 직전 10초 안에 증분 반영을 끝냈다면 1.5만 영수증 반복 scandir을 건너뛴다.
            index_where, index_args = ("1", []) if options.get("incidents") else (where, args)
            warmed_at = _BACKGROUND_WARMED_AT.get(str(path.resolve()), 0.0)
            if not path.exists() or (time.monotonic() - warmed_at) > 10.0:
                with _index_sync_lock(path):
                    _ensure_search_schema(db)
                    _sync_search_index(db, reader.root, index_where, index_args)

            for field, clause in (("camera_id", "camera=?"), ("event_type", "kind=?")):
                if options.get(field):
                    where += " AND " + clause
                    args.append(options[field])

            # 조회 단계는 쓰기 잠금 없는 WAL 읽기 스냅샷으로 실행한다.
            if options.get("incidents"):
                fast_hits = None
                if where == "1":
                    fast_hits, total = _recent_incidents_fast(db, options["limit"], options["offset"])
                if fast_hits is not None:
                    hits = fast_hits
                else:
                    # 대표 행(position=1)이 where를 만족하려면 해당 사건에 where를 만족하는 행이 최소 1개 존재한다.
                    # 후보 사건을 먼저 좁힌 뒤 그 사건의 전체 기간·역할 행으로 순위를 매겨 날짜 경계 묶음을 그대로 보존한다.
                    if where != "1":
                        ranked = (
                            "WITH candidates AS ("
                            " SELECT DISTINCT events.incident FROM batches JOIN events USING(batch) WHERE " + where +
                            "), ranked AS ("
                            " SELECT events.*, batches.stamp, batches.day,"
                            " row_number() OVER (PARTITION BY events.incident ORDER BY"
                            " CASE events.role WHEN 'detection' THEN 0 ELSE 1 END, batches.stamp, events.batch, events.line) AS position"
                            " FROM candidates JOIN events USING(incident) JOIN batches USING(batch))"
                        )
                        ranked_args = [*args, *args]
                    else:
                        ranked = """WITH ranked AS (
                            SELECT events.*, stamp, day,
                                   row_number() OVER (PARTITION BY incident ORDER BY
                                       CASE role WHEN 'detection' THEN 0 ELSE 1 END,stamp,batch,line) AS position
                            FROM events JOIN batches USING(batch))
                        """
                        ranked_args = list(args)
                    primary = " FROM ranked WHERE position=1 AND " + where
                    rows = db.execute(
                        ranked + "SELECT batch,line,incident,count(*) OVER () AS total_count" + primary +
                        " ORDER BY stamp DESC,batch,line LIMIT ? OFFSET ?",
                        [*ranked_args, options["limit"], options["offset"]],
                    ).fetchall()
                    if rows:
                        total = rows[0][3]
                    elif options["offset"] == 0:
                        total = 0
                    else:
                        total = db.execute(ranked + "SELECT count(*)" + primary, ranked_args).fetchone()[0]
                    hits = [(batch, line, incident) for batch, line, incident, _ in rows]
                for batch, line, incident in hits:
                    records, variants, rules = db.execute(
                        """SELECT count(*), count(DISTINCT CASE WHEN role='detection' THEN digest END),
                                  group_concat(DISTINCT rule_id) FROM events WHERE incident=?""",
                        (incident,)).fetchone()
                    # 상세에서 서로 다른 원본·규칙을 직접 열 수 있게 실제 보관 기록을 연결한다.
                    related = []
                    if records > 1:
                        related = [dict(record_id=ref, record_kind=role, rule_id=rule) for ref, role, rule in db.execute(
                            """SELECT min(batch || ':' || line),role,rule_id FROM events
                               WHERE incident=? GROUP BY role,rule_id,digest ORDER BY role,rule_id,min(batch || ':' || line)
                               LIMIT 10""", (incident,))]
                    summaries[(batch, line)] = {"related": related, "record_count": records, "conflict": variants > 1,
                                                "rules": sorted(rules.split(",")) if rules else []}
                hits = [(batch, line) for batch, line, _ in hits]
            else:
                source_sql = " FROM batches JOIN events USING(batch) WHERE " + where
                total = db.execute("SELECT count(*)" + source_sql, args).fetchone()[0]
                hits = db.execute("SELECT batch,line" + source_sql + " ORDER BY stamp DESC,batch,line LIMIT ? OFFSET ?",
                                  [*args, options["limit"], options["offset"]]).fetchall()
    except sqlite3.Error as error:
        raise APIError(503, "SEARCH_INDEX_UNAVAILABLE") from error
    items = []
    for batch, group in groupby(hits, key=lambda hit: hit[0]):
        receipt = reader.receipt(batch)
        manifest, contents = reader.batch(receipt, load_images=False)
        lines = {hit[1] for hit in group}
        for item in batch_items(receipt, manifest, contents):
            if item["line_number"] in lines:
                checked(all(not options.get(k) or item[k] == options[k] for k in ("camera_id", "event_type")))
                if options.get("incidents"):
                    item["incident"] = summaries[(batch, item["line_number"])]
                items.append(item)
    checked(len(items) == len(hits))
    return items, total


def warm_search_index(root):
    """신규 저장 묶음을 백그라운드에서 미리 색인해 오랜만의 history=1 조회 지연을 없앤다."""
    root = Path(root)
    directory = root.with_name(root.name + "-Search")
    directory.mkdir(mode=0o700, exist_ok=True)
    receive.plain_path(directory)
    info = directory.stat()
    checked(info.st_uid == os.getuid() and not info.st_mode & 0o077)
    path = directory / "events-v2.sqlite3"
    if path.exists():
        receive.plain_path(path)
        checked(path.is_file() and path.stat().st_nlink == 1)
    lock = _index_sync_lock(path)
    # 실시간 사용자 조회가 이미 색인 중이면 경합하지 않고 다음 주기에 이어서 처리한다.
    if not lock.acquire(blocking=False):
        return False
    try:
        with closing(sqlite3.connect(path, timeout=15, isolation_level=None)) as db:
            db.execute("PRAGMA busy_timeout=15000")
            _ensure_search_schema(db)
            _sync_search_index(db, root, "1", [])
        return True
    finally:
        lock.release()


def start_background_indexer(root, *, interval=30.0):
    """서버 실행 중에만 주기적으로 미색인 묶음을 증분 반영하는 데몬 스레드를 시작한다."""
    stop = threading.Event()
    if interval <= 0:
        return stop, None

    db_key = str((Path(root).with_name(Path(root).name + "-Search") / "events-v2.sqlite3").resolve())

    def _loop():
        # 기동 직후 1회 예열한 뒤 지정 주기마다 증분 색인을 이어가고 완료 시각을 기록한다.
        while not stop.is_set():
            try:
                if warm_search_index(root):
                    _BACKGROUND_WARMED_AT[db_key] = time.monotonic()
            except (APIError, OSError, ValueError, sqlite3.Error) as error:
                logging.getLogger(__name__).warning("background search index skipped: %s", type(error).__name__)
            stop.wait(interval)

    worker = threading.Thread(target=_loop, name="archive-search-indexer", daemon=True)
    worker.start()
    return stop, worker


def _search_db_path(root):
    """검색 색인 SQLite 경로를 검증해 반환한다."""
    root = Path(root)
    directory = root.with_name(root.name + "-Search")
    if not directory.exists():
        return None
    receive.plain_path(directory)
    info = directory.stat()
    checked(info.st_uid == os.getuid() and not info.st_mode & 0o077)
    path = directory / "events-v2.sqlite3"
    if not path.exists():
        return None
    receive.plain_path(path)
    checked(path.is_file() and path.stat().st_nlink == 1)
    return path


def _receipt_count_fast(root):
    """색인 생성 전 보관 묶음 개수를 영수증 디렉터리에서 빠르게 집계한다."""
    receipts = Path(root) / ".receipts"
    if not receipts.is_dir():
        return 0
    receive.plain_path(receipts)
    count = 0
    with os.scandir(receipts) as entries:
        for entry in entries:
            if not entry.name.startswith(".write-") and entry.name.endswith(".json"):
                count += 1
    return count


def _read_release_id(asset_dir):
    """배포 번들의 release-manifest.json에서 현재 릴리스 식별자만 안전하게 읽는다."""
    if asset_dir is None:
        return None
    manifest = Path(asset_dir) / "release-manifest.json"
    try:
        if not manifest.is_file():
            return None
        data = parse_json(receive.read_file(manifest, 65536))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    value = data.get("release") or data.get("release_id")
    return value.strip()[:64] if isinstance(value, str) and value.strip() else None


def archive_summary(root):
    """WAL 검색 색인에서 오늘(KST) 시간대별 위험단계 통계와 최근 위험 알림을 쓰기 잠금 없이 반환한다."""
    root = Path(root)
    now_kst = datetime.now(KST)
    today_kst = now_kst.date().isoformat()
    today_start_ts = datetime(now_kst.year, now_kst.month, now_kst.day, tzinfo=KST).timestamp()
    # UTC 기준 day 인덱스 전처리를 위해 전날부터 좁히고 실제 KST 자정 이후는 stamp로 정확히 거른다.
    day_floor = (now_kst.date() - timedelta(days=1)).isoformat()

    path = _search_db_path(root)
    if path is None and _receipt_count_fast(root) > 0:
        warm_search_index(root)
        path = _search_db_path(root)

    cache_key = None
    db_mtime_ns = None
    if path is not None:
        try:
            db_mtime_ns = path.stat().st_mtime_ns
            # WAL 모드 커밋은 -wal 파일의 mtime을 먼저 갱신하므로 함께 감시해 변경 즉시 캐시를 무효화한다.
            wal_path = Path(str(path) + "-wal")
            if wal_path.exists():
                db_mtime_ns = max(db_mtime_ns, wal_path.stat().st_mtime_ns)
        except OSError:
            db_mtime_ns = None
        cache_key = str(path.resolve())
        with _SUMMARY_CACHE_GUARD:
            cached = _SUMMARY_CACHE.get(cache_key)
            if (
                cached is not None
                and cached["today_kst"] == today_kst
                and cached["mtime_ns"] == db_mtime_ns
                and (time.monotonic() - cached["cached_at"]) < 3.0
            ):
                return dict(cached["payload"], timestamp=timestamp())

    today_by_type = {}
    today_by_camera = {}
    hourly_map = {h: {"critical": 0, "warning": 0, "normal": 0, "total": 0} for h in range(24)}
    cameras = []
    recent_alerts = []
    total_indexed_batches = 0
    total_indexed_events = 0
    latest_stored_at = None

    if path is not None:
        try:
            with closing(sqlite3.connect(path, timeout=5, isolation_level=None)) as db:
                db.execute("PRAGMA busy_timeout=5000")
                existing = {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                if {"batches", "events"}.issubset(existing):
                    # CROSS JOIN으로 batch_stamp 범위 검색(stamp >= 자정)을 강제해 전체 25만 건 스캔을 피하고
                    # 시간별·유형별 집계를 단일 쿼리로 함께 산출한다.
                    for hr, kind, count in db.execute(
                        "SELECT CAST((batches.stamp + 32400) / 3600 AS INTEGER) % 24 AS hr, events.kind, count(*) "
                        "FROM batches CROSS JOIN events USING(batch) "
                        "WHERE batches.day >= ? AND batches.stamp >= ? "
                        "GROUP BY hr, events.kind",
                        (day_floor, today_start_ts),
                    ):
                        kind_key = str(kind)
                        cnt = int(count)
                        today_by_type[kind_key] = today_by_type.get(kind_key, 0) + cnt
                        bucket = hourly_map.get(int(hr) % 24)
                        if bucket is None:
                            continue
                        bucket["total"] += cnt
                        if kind_key == "fall_detected":
                            bucket["critical"] += cnt
                        elif kind_key == "head":
                            bucket["warning"] += cnt
                        else:
                            bucket["normal"] += cnt
                    for cam, count in db.execute(
                        "SELECT events.camera, count(*) FROM batches CROSS JOIN events USING(batch) "
                        "WHERE batches.day >= ? AND batches.stamp >= ? GROUP BY events.camera "
                        "ORDER BY count(*) DESC, events.camera",
                        (day_floor, today_start_ts),
                    ):
                        today_by_camera[str(cam)] = int(count)
                    cameras = [str(row[0]) for row in db.execute(
                        "SELECT DISTINCT camera FROM events ORDER BY camera LIMIT 64"
                    )]
                    placeholders = ",".join("?" for _ in ALERT_EVENT_TYPES)
                    for record_id, cam, kind, stamp, day in db.execute(
                        f"SELECT events.batch || ':' || events.line, events.camera, events.kind, batches.stamp, batches.day "
                        f"FROM batches CROSS JOIN events USING(batch) WHERE events.kind IN ({placeholders}) "
                        f"ORDER BY batches.stamp DESC, batches.batch DESC, events.line DESC LIMIT 10",
                        ALERT_EVENT_TYPES,
                    ):
                        recent_alerts.append({
                            "record_id": str(record_id),
                            "camera_id": str(cam),
                            "event_type": str(kind),
                            "stored_at": datetime.fromtimestamp(float(stamp), tz=timezone.utc).isoformat(),
                            "day": str(day),
                        })
                    batch_row = db.execute("SELECT count(*), max(stamp) FROM batches").fetchone()
                    total_indexed_batches = int(batch_row[0] or 0)
                    if batch_row[1] is not None:
                        latest_stored_at = datetime.fromtimestamp(float(batch_row[1]), tz=timezone.utc).isoformat()
                    total_indexed_events = int(db.execute("SELECT count(*) FROM events").fetchone()[0] or 0)
        except sqlite3.Error as error:
            raise APIError(503, "SEARCH_INDEX_UNAVAILABLE") from error

    today_total = sum(today_by_type.values())
    today_critical = sum(today_by_type.get(kind, 0) for kind in ALERT_EVENT_TYPES)
    today_fall = int(today_by_type.get("fall_detected", 0))
    today_warning = int(today_by_type.get("head", 0))
    today_normal = max(0, today_total - today_fall - today_warning)
    max_hour = max(now_kst.hour, max((h for h, b in hourly_map.items() if b["total"] > 0), default=0))
    hourly_today = [
        {"hour": f"{h:02d}", **hourly_map[h]}
        for h in range(max_hour + 1)
    ]
    payload = {
        "success": True,
        "today_kst": today_kst,
        "today_total": today_total,
        "today_critical": today_critical,
        "today_fall": today_fall,
        "today_warning": today_warning,
        "today_normal": today_normal,
        "today_by_type": today_by_type,
        "today_by_camera": today_by_camera,
        "hourly_today": hourly_today,
        "cameras": cameras,
        "recent_alerts": recent_alerts,
        "total_indexed_events": total_indexed_events,
        "total_indexed_batches": total_indexed_batches,
        "latest_stored_at": latest_stored_at,
        "timestamp": timestamp(),
    }
    if cache_key is not None and db_mtime_ns is not None:
        with _SUMMARY_CACHE_GUARD:
            _SUMMARY_CACHE[cache_key] = {
                "today_kst": today_kst,
                "mtime_ns": db_mtime_ns,
                "cached_at": time.monotonic(),
                "payload": payload,
            }
    return payload


def storage_health(root, asset_dir=None):
    """미니PC 저장소 용량, 색인 규모, 30일 보관 정책 및 현재 릴리스 식별자를 반환한다."""
    root = Path(root)
    receive.plain_path(root)
    checked(root.is_absolute() and root.is_dir())
    usage = shutil.disk_usage(root)
    used_pct = round((usage.used / usage.total) * 100.0, 1) if usage.total > 0 else 0.0

    stored_batches = 0
    indexed_events = 0
    latest_stored_at = None
    path = _search_db_path(root)
    if path is not None:
        try:
            with closing(sqlite3.connect(path, timeout=5, isolation_level=None)) as db:
                db.execute("PRAGMA busy_timeout=5000")
                existing = {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                if {"batches", "events"}.issubset(existing):
                    batch_row = db.execute("SELECT count(*), max(stamp) FROM batches").fetchone()
                    stored_batches = int(batch_row[0] or 0)
                    if batch_row[1] is not None:
                        latest_stored_at = datetime.fromtimestamp(float(batch_row[1]), tz=timezone.utc).isoformat()
                    indexed_events = int(db.execute("SELECT count(*) FROM events").fetchone()[0] or 0)
        except sqlite3.Error:
            stored_batches = _receipt_count_fast(root)
    else:
        stored_batches = _receipt_count_fast(root)

    try:
        retention_days = int(os.environ.get("ARCHIVE_RETENTION_DAYS", "30"))
        if not 1 <= retention_days <= 3650:
            retention_days = 30
    except ValueError:
        retention_days = 30

    return {
        "success": True,
        "disk_total_bytes": int(usage.total),
        "disk_used_bytes": int(usage.used),
        "disk_free_bytes": int(usage.free),
        "disk_used_pct": used_pct,
        "stored_batches": stored_batches,
        "indexed_events": indexed_events,
        "latest_stored_at": latest_stored_at,
        "retention_days": retention_days,
        "release_id": _read_release_id(asset_dir),
        "timestamp": timestamp(),
    }


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def parameters(query):
    if len(query) > 2048:
        raise APIError(400, "INVALID_REQUEST")
    try:
        values = parse_qs(query, keep_blank_values=True, max_num_fields=8, errors="strict")
    except ValueError:
        raise APIError(400, "INVALID_REQUEST") from None
    if set(values) - {"limit", "offset", "camera_id", "event_type", "history", "stored_from", "stored_to", "view"} or any(len(v) != 1 for v in values.values()):
        raise APIError(400, "INVALID_REQUEST")
    result = {}
    if "view" in values:
        if values["view"] != ["incidents"]:
            raise APIError(400, "INVALID_REQUEST")
        result["incidents"] = True
    if "history" in values and values["history"] != ["1"]:
        raise APIError(400, "INVALID_REQUEST")
    for key in ("stored_from", "stored_to"):
        if key in values:
            value = values[key][0]
            try:
                if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
                    raise ValueError()
                datetime.fromisoformat(value)
            except ValueError:
                raise APIError(400, "INVALID_REQUEST") from None
            result[key] = value
    if result.get("stored_from", "") > result.get("stored_to", "9999-12-31"):
        raise APIError(400, "INVALID_REQUEST")
    if result or "history" in values:
        result["history"] = True
    for key, default, lower, upper in (("limit", "50", 1, 100), ("offset", "0", 0, 2147483647 if result.get("history") else 1000)):
        value = values.get(key, [default])[0]
        if not re.fullmatch(r"[0-9]{1,10}", value) or not lower <= int(value) <= upper:
            raise APIError(400, "INVALID_REQUEST")
        result[key] = int(value)
    for key in ("camera_id", "event_type"):
        value = values.get(key, [None])[0]
        if value is not None and (not 1 <= len(value) <= 128 or any(ord(c) < 32 for c in value)):
            raise APIError(400, "INVALID_REQUEST")
        result[key] = value
    return result


def private_token(path):
    """심볼릭 링크·공개 권한·다른 소유자의 인증 파일을 거부한다."""
    path = Path(path)
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("private token file required")
    token = receive.read_file(path, 257).decode("ascii").strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{32,128}", token):
        raise ValueError("invalid token")
    return token


ENV_KEYS = frozenset({
    "ARCHIVE_ROOT",
    "ARCHIVE_TOKEN",
    "ARCHIVE_TOKEN_FILE",
    "ARCHIVE_PORT",
    "ARCHIVE_CONSOLE_FILE",
    "ARCHIVE_AUTOMATIC_CONFIG",
    "ARCHIVE_NODES_CONFIG",
    "ARCHIVE_INDEX_INTERVAL",
    "ARCHIVE_OPERATOR_AUTO_CIDRS",
})


def load_env_file(path):
    """서버 기동용 0600 .env만 읽고 셸 치환·공개 권한·중복/미지 키는 거부한다."""
    env_path = Path(path)
    info = env_path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("private owned env file required")
    raw = receive.read_file(env_path, 4096).decode("utf-8")
    values = {}
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[7:].strip()
        if "=" not in stripped:
            raise ValueError("invalid env line")
        key, value = stripped.split("=", 1)
        key, value = key.strip(), value.strip()
        if key not in ENV_KEYS or key in values:
            raise ValueError("unknown or duplicate env key")
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if not value or any(ord(c) < 32 for c in value) or "$" in value or "`" in value:
            raise ValueError("invalid env value")
        values[key] = value
    if "ARCHIVE_TOKEN" in values and "ARCHIVE_TOKEN_FILE" in values:
        raise ValueError("ambiguous token env configuration")
    return values


def _parse_fixed_https_origin(value):
    origin = urlsplit(value)
    if origin.scheme != "https" or not origin.hostname or origin.username or origin.password or origin.path or origin.query or origin.fragment:
        raise ValueError("fixed HTTPS origin required")
    return origin.hostname, origin.port or 443


def _parse_backends(config, *, forbidden_tokens):
    """기본 제어기와 선택적 페일오버 제어기(fallback_backends) 목록을 검증해 반환한다."""
    # 각 폴의 미니PC가 자폴 Jetson을 1순위로 두되, 해당 Jetson 장애 시 타 폴 제어기로 자동 우회한다.
    entries = [{"backend_origin": config["backend_origin"], "backend_token_file": config["backend_token_file"]}]
    fallbacks = config.get("fallback_backends", [])
    if not isinstance(fallbacks, list) or len(fallbacks) > 7:
        raise ValueError("fallback_backends must be a list of up to 7 entries")
    for item in fallbacks:
        if not isinstance(item, dict) or set(item) != {"backend_origin", "backend_token_file"}:
            raise ValueError("invalid fallback backend entry")
        entries.append(item)
    backends, seen_endpoints = [], set()
    for item in entries:
        host, port = _parse_fixed_https_origin(item["backend_origin"])
        if (host, port) in seen_endpoints:
            raise ValueError("duplicate backend origin")
        seen_endpoints.add((host, port))
        token = private_token(item["backend_token_file"])
        if token in forbidden_tokens:
            raise ValueError("separate backend token required")
        backends.append((host, port, token))
    return backends


class AutomaticModeProxy:
    """고정 HTTPS 모드 경로만 전달하며 리다이렉트와 시스템 프록시는 사용하지 않는다."""
    def __init__(self, config_file, reader_token):
        config_path = Path(config_file)
        info = config_path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("private proxy configuration required")
        config = receive.read_json(config_path)
        if set(config) - {"fallback_backends"} != {"backend_origin", "ca_file", "backend_token_file", "operator_token_file"}:
            raise ValueError("invalid automatic proxy configuration")
        self.context = ssl.create_default_context(cafile=config["ca_file"])
        operator = private_token(config["operator_token_file"])
        if operator == reader_token:
            raise ValueError("reader, operator and backend roles must differ")
        self.backends = _parse_backends(config, forbidden_tokens={reader_token, operator})
        self.host, self.port, self.backend_token = self.backends[0]
        self.authorization = ("Bearer " + operator).encode("ascii")

    def request(self, environ, *, allow_trusted=False):
        raw_auth = environ.get("HTTP_AUTHORIZATION", "")
        method = environ.get("REQUEST_METHOD")
        if raw_auth:
            authorization = raw_auth.encode("utf-8")
            if len(authorization) > 135 or not hmac.compare_digest(authorization, self.authorization):
                raise APIError(401, "UNAUTHORIZED")
        elif allow_trusted:
            # 지정 관제PC CIDR 자동 인증에서는 POST 시 브라우저 확인 헤더가 있을 때만 쓰기를 허용한다.
            if method == "POST" and environ.get("HTTP_X_OPERATOR_CONFIRM") != "confirmed":
                raise APIError(401, "UNAUTHORIZED")
        else:
            raise APIError(401, "UNAUTHORIZED")
        if method not in {"GET", "POST"}:
            raise APIError(405, "METHOD_NOT_ALLOWED")
        if environ.get("QUERY_STRING") or environ.get("HTTP_SEC_FETCH_SITE") not in (None, "same-origin", "none"):
            raise APIError(400, "INVALID_REQUEST")
        body = None
        if method == "POST":
            if environ.get("CONTENT_TYPE", "").split(";")[0].strip().lower() != "application/json":
                raise APIError(400, "INVALID_REQUEST")
            length = environ.get("CONTENT_LENGTH", "")
            if not re.fullmatch(r"[0-9]{1,4}", length) or not 1 <= int(length) <= 1024:
                raise APIError(400, "INVALID_REQUEST")
            raw = environ["wsgi.input"].read(int(length))
            try:
                data = json.loads(raw, object_pairs_hook=receive.unique_object)
                if len(raw) != int(length) or not isinstance(data, dict) or set(data) != {"request_id", "controller_boot_id", "enabled", "expected_revision"}:
                    raise ValueError()
                for key in ("request_id", "controller_boot_id"):
                    if str(uuid.UUID(data[key])) != data[key]:
                        raise ValueError()
                if type(data["enabled"]) is not bool or not isinstance(data["expected_revision"], str) or not re.fullmatch(r"0|[1-9][0-9]{0,18}", data["expected_revision"]):
                    raise ValueError()
            except (ValueError, TypeError, AttributeError):
                raise APIError(400, "INVALID_REQUEST") from None
            body = json.dumps(data, allow_nan=False).encode()
        expected_request_id = json.loads(body)["request_id"] if method == "POST" else None
        last_error = APIError(503, "MODE_STATUS_UNKNOWN")
        # POST는 etcd request_id+expected_revision CAS로 멱등하므로 연결 오류/5xx 시 다음 정상 제어기로 안전하게 우회한다.
        for host, port, backend_token in self.backends:
            connection = HTTPSConnection(host, port, timeout=5, context=self.context)
            try:
                connection.request(method, MODE_PATH, body=body, headers={"Authorization": "Bearer " + backend_token, "Content-Type": "application/json"})
                response = connection.getresponse()
                if response.status != 200:
                    if response.status in {400, 401, 403, 409, 422}:
                        raise APIError(response.status, "MODE_REQUEST_FAILED")
                    last_error = APIError(503, "MODE_REQUEST_FAILED")
                    continue
                raw = response.read(16385)
                if len(raw) > 16384:
                    raise ValueError()
                data = json.loads(raw, object_pairs_hook=receive.unique_object)
                if not isinstance(data, dict) or type(data.get("enabled")) is not bool or not isinstance(data.get("revision"), str) or not re.fullmatch(r"0|[1-9][0-9]{0,18}", data["revision"]):
                    raise ValueError()
                if str(uuid.UUID(data["controller_boot_id"])) != data["controller_boot_id"]:
                    raise ValueError()
                result = {key: data[key] for key in ("enabled", "revision", "controller_boot_id")}
                if method == "POST":
                    if data.get("acknowledged_request_id") != expected_request_id:
                        raise ValueError()
                    result["acknowledged_request_id"] = data["acknowledged_request_id"]
                result.update(execution_state="not_checked", existing_workloads="unchanged", scope="shared automatic reservations")
                return result
            except APIError:
                raise
            except Exception:
                last_error = APIError(503, "MODE_STATUS_UNKNOWN")
            finally:
                connection.close()
        raise last_error


class NodeStatusProxy:
    """별도 읽기 토큰으로 고정 노드 보고만 조회하며 비밀·주소·모델 경로는 투영하지 않는다."""
    def __init__(self, config_file, reader_token):
        path = Path(config_file)
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("private node configuration required")
        config = receive.read_json(path)
        if set(config) - {"camera_origins", "fallback_backends"} != {"backend_origin", "ca_file", "backend_token_file", "expected_nodes"}:
            raise ValueError("invalid node configuration")
        self.context = ssl.create_default_context(cafile=config["ca_file"])
        self.backends = _parse_backends(config, forbidden_tokens={reader_token})
        self.host, self.port, self.backend_token = self.backends[0]
        nodes = config["expected_nodes"]
        if not isinstance(nodes, list) or not 1 <= len(nodes) <= 64 or any(not isinstance(n, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", n) for n in nodes) or len(set(nodes)) != len(nodes):
            raise ValueError("unique expected node IDs required")
        self.expected_nodes = nodes
        self.camera_origins = config.get("camera_origins", {})
        if not isinstance(self.camera_origins, dict) or len(self.camera_origins) > 4:
            raise ValueError("up to four camera origins required")
        for camera, origin_node in self.camera_origins.items():
            identifier(camera)
            if origin_node is not None and origin_node not in nodes:
                raise ValueError("origin node must be expected")

    def _read_path_on(self, backend, path):
        host, port, backend_token = backend
        connection = HTTPSConnection(host, port, timeout=5, context=self.context)
        try:
            connection.request("GET", path, headers={"Authorization": "Bearer " + backend_token})
            response = connection.getresponse()
            if response.status != 200:
                raise ValueError("status lookup failed")
            raw = response.read(1048577)
            if len(raw) > 1048576:
                raise ValueError("status response too large")
            return parse_json(raw)
        finally:
            connection.close()

    def _read_path(self, path, *, preferred=None):
        order = [preferred, *(b for b in self.backends if b != preferred)] if preferred is not None else list(self.backends)
        last_exc = None
        for backend in order:
            try:
                return self._read_path_on(backend, path), backend
            except Exception as exc:
                last_exc = exc
        raise last_exc or ValueError("status lookup failed")

    def read(self):
        started = time.monotonic()
        try:
            progress = {}
            # 1순위 제어기 장애 시 /v1/nodes 조회에서 정상 제어기를 한 번 선택한 뒤 같은 제어기로 카메라 진행을 병렬 조회한다.
            payload, active_backend = self._read_path("/v1/nodes")
            if self.camera_origins:
                # 최대 4카메라를 고정 경로로만 병렬 조회해 지연 누적과 임의 URL 접근을 막는다.
                with ThreadPoolExecutor(max_workers=len(self.camera_origins)) as pool:
                    pending = {camera: pool.submit(self._read_path, f"/v1/cameras/{camera}/progress", preferred=active_backend)
                               for camera in self.camera_origins}
                    for camera, future in pending.items():
                        try:
                            progress[camera], _ = future.result()
                        except Exception:
                            progress[camera] = None
            # 원격 대기 후 시각으로 다시 검사해 대기 중 만료된 FPS를 살리지 않는다.
            processing_seconds = time.monotonic() - started
            now = datetime.now(timezone.utc)
            result = project_nodes(payload, self.expected_nodes, now=now)
            result["ownerships"] = []
            for camera, origin in self.camera_origins.items():
                row, lifetime = project_ownership(camera, origin, progress[camera], payload, result, now=now)
                result["ownerships"].append(row)
                result["expires_in_seconds"] = min(result["expires_in_seconds"], lifetime)
            # 대기 후 계산한 수명에서 브라우저가 서버 대기를 다시 빼지 않도록 경과만 전달한다.
            result["processing_seconds"] = processing_seconds
            result["scope"] = "node reports and optional ownership observations; not handoff completion or historical trends"
            return result
        except Exception:
            # 상위 오류 본문에 인증값이 포함될 수 있어 고정 오류만 반환한다.
            raise APIError(503, "NODE_STATUS_UNKNOWN") from None


class ArchiveAPI:
    def __init__(self, root, token, console_file=None, automatic_config=None, nodes_config=None, operator_auto_cidrs=None):
        self.root = Path(root)
        if not self.root.is_absolute() or ".." in self.root.parts:
            raise ValueError("absolute archive root required")
        if not isinstance(token, str) or not re.fullmatch(r"[A-Za-z0-9_-]{32,256}", token):
            raise ValueError("private random token required")
        self.authorization = ("Bearer " + token).encode("ascii")
        # 명시적으로 지정한 관제PC CIDR에서만 수동 운영자 토큰 입력 대신 확인 창 전환을 허용한다(기본 비활성).
        self.operator_auto_networks = tuple(
            ipaddress.ip_network(item.strip(), strict=False)
            for item in (operator_auto_cidrs or "").split(",")
            if item.strip()
        )
        self.automatic = AutomaticModeProxy(automatic_config, token) if automatic_config else None
        self.nodes = NodeStatusProxy(nodes_config, token) if nodes_config else None
        self.console = None
        if console_file is not None:
            # 명시한 화면만 시작 시 고정하고 원본 운영 HTML은 덮어쓰지 않는다.
            text = receive.read_file(Path(console_file), MAX_CONSOLE_HTML).decode("utf-8")
            scripts = re.findall(r"<script>(.*?)</script>", text, re.DOTALL)
            if text.count("<body>") != 1 or len(scripts) != 1 or "initializeArchiveConsole" not in scripts[0]:
                raise ValueError("archive console candidate required")
            digest = base64.b64encode(hashlib.sha256(scripts[0].encode()).digest()).decode("ascii")
            self.console = text.replace("<body>", '<body class="archive-only"' + (' data-node-status="enabled"' if self.nodes else '') + '>', 1).encode(), digest

    def query(self, path, query):
        reader = Reader(self.root)
        if path == PREFIX:
            options = parameters(query)
            if options.get("history"):
                items, total = history_page(reader, options)
                selected = [{k: v for k, v in item.items() if k not in {
                    "source_timestamp", "source_received_at", "manifest_sha256", "source_file_sha256", "line_number"
                }} for item in items]
                return {"success": True, "items": selected, "total": total, "limit": options["limit"],
                        "offset": options["offset"], "scope": {"kind": "incidents" if options.get("incidents") else "stored_period", "truncated": False},
                        "timestamp": timestamp()}, "application/json"
            with reader.locked():
                receipts, truncated = reader.recent()
                items, rows = [], 0
                for receipt in receipts:
                    manifest, contents = reader.batch(receipt, load_images=False)
                    for item in batch_items(receipt, manifest, contents):
                        rows += 1
                        if rows > MAX_ROWS:
                            raise APIError(503, "QUERY_BUDGET_EXCEEDED")
                        if all(options[key] is None or options[key] == item[key] for key in ("camera_id", "event_type")):
                            items.append(item)
                selected = items[options["offset"]:options["offset"] + options["limit"]]
                # 상세의 원시 시각/해시는 목록에 반복하지 않는다.
                selected = [{k: v for k, v in item.items() if k not in {
                    "source_timestamp", "source_received_at", "manifest_sha256", "source_file_sha256", "line_number"
                }} for item in selected]
                return {"success": True, "items": selected, "total": len(items), "limit": options["limit"],
                        "offset": options["offset"], "scope": {"kind": "recent_batches", "max_batches": 100,
                        "truncated": truncated}, "timestamp": timestamp()}, "application/json"
        if not path.startswith(PREFIX + "/"):
            raise APIError(404, "NOT_FOUND")
        parts = path[len(PREFIX) + 1:].split("/")
        match = RECORD.fullmatch(parts[0])
        if not match or query or not (len(parts) == 1 or (len(parts) == 3 and parts[1] == "images" and IMAGE.fullmatch(parts[2]))):
            raise APIError(400, "INVALID_REQUEST")
        with reader.locked():
            try:
                receipt = reader.receipt(match[1])
            except FileNotFoundError:
                raise APIError(404, "NOT_FOUND") from None
            if receipt["status"] != "stored":
                raise APIError(404, "NOT_FOUND")
            manifest, contents = reader.batch(receipt)
            item = next((item for item in batch_items(receipt, manifest, contents) if item["line_number"] == int(match[2])), None)
            if item is None:
                raise APIError(404, "NOT_FOUND")
            if len(parts) == 1:
                return {"success": True, "data": item, "timestamp": timestamp()}, "application/json"
            if not any(image["image_name"] == parts[2] for image in item["images"]):
                raise APIError(404, "NOT_FOUND")
            data = contents["images/" + parts[2]]
            png = parts[2].endswith(".png")
            checked(data.startswith(b"\x89PNG\r\n\x1a\n") if png else data.startswith(b"\xff\xd8\xff") and data.endswith(b"\xff\xd9"))
            return data, "image/png" if png else "image/jpeg"

    def _operator_auto_allowed(self, environ):
        if not self.operator_auto_networks:
            return False
        if environ.get("HTTP_SEC_FETCH_SITE") not in (None, "same-origin", "none"):
            return False
        remote = environ.get("REMOTE_ADDR", "")
        candidate = remote
        if remote in ("127.0.0.1", "::1"):
            forwarded = environ.get("HTTP_X_FORWARDED_FOR", "")
            candidate = forwarded.split(",")[-1].strip() if forwarded else remote
        try:
            address = ipaddress.ip_address(candidate)
        except ValueError:
            return False
        address = getattr(address, "ipv4_mapped", None) or address
        return any(address in network for network in self.operator_auto_networks)

    def __call__(self, environ, start_response):
        status, content_type = 200, "application/json"
        try:
            path, query = environ.get("PATH_INFO", ""), environ.get("QUERY_STRING", "")
            if len(path) > 512:
                raise APIError(400, "INVALID_REQUEST")
            # 화면 껍데기만 공개한다. 실제 사건/이미지는 기존 인증을 반드시 거친다.
            if path == MODE_PATH:
                if self.automatic is None:
                    raise APIError(503, "MODE_NOT_CONFIGURED")
                result = self.automatic.request(environ, allow_trusted=self._operator_auto_allowed(environ))
            elif path == "/console" and self.console and environ.get("REQUEST_METHOD") == "GET" and not query:
                html_bytes = self.console[0]
                if self.automatic and self._operator_auto_allowed(environ):
                    html_bytes = html_bytes.replace(b'<body class="archive-only"', b'<body class="archive-only" data-operator-auto="enabled"', 1)
                result, content_type = html_bytes, "text/html; charset=utf-8"
            elif path in STATIC and environ.get("REQUEST_METHOD") == "GET" and not query:
                filename, content_type = STATIC[path]
                result = receive.read_file(Path(__file__).parent / filename, receive.MAX_JSON)
            else:
                authorization = environ.get("HTTP_AUTHORIZATION", "").encode("utf-8")
                if len(authorization) > 263 or not hmac.compare_digest(authorization, self.authorization):
                    raise APIError(401, "UNAUTHORIZED")
                if environ.get("REQUEST_METHOD") != "GET":
                    raise APIError(405, "METHOD_NOT_ALLOWED")
                if path == NODES_PATH:
                    if query or environ.get("HTTP_SEC_FETCH_SITE") not in (None, "same-origin", "none"):
                        raise APIError(400, "INVALID_REQUEST")
                    if self.nodes is None:
                        raise APIError(503, "NODES_NOT_CONFIGURED")
                    result = self.nodes.read()
                elif path == ARCHIVE_SUMMARY_PATH:
                    if query or environ.get("HTTP_SEC_FETCH_SITE") not in (None, "same-origin", "none"):
                        raise APIError(400, "INVALID_REQUEST")
                    result = archive_summary(self.root)
                elif path == STORAGE_HEALTH_PATH:
                    if query or environ.get("HTTP_SEC_FETCH_SITE") not in (None, "same-origin", "none"):
                        raise APIError(400, "INVALID_REQUEST")
                    result = storage_health(self.root, Path(__file__).parent)
                else:
                    result, content_type = self.query(path, query)
            body = result if isinstance(result, bytes) else json.dumps(result, ensure_ascii=True, allow_nan=False).encode()
            if len(body) > receive.MAX_BATCH:
                raise APIError(503, "QUERY_BUDGET_EXCEEDED")
        except APIError as error:
            status, code = error.status, error.code
        except BlockingIOError:
            status, code = 503, "STORAGE_UNAVAILABLE"
        except (ValueError, KeyError, TypeError, OverflowError, RecursionError):
            status, code = 409, "ARCHIVE_INCONSISTENT"
        except OSError:
            status, code = 503, "STORAGE_UNAVAILABLE"
        except Exception:
            status, code = 500, "INTERNAL_ERROR"
        if status != 200:
            content_type = "application/json"
            body = json.dumps({"success": False, "error": {"code": code, "message": HTTPStatus(status).phrase}}).encode()
        frame_options = "DENY"
        policy = "default-src 'none'; script-src 'self'; style-src 'self'; img-src blob:; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'"
        if status == 200 and self.console and path == "/console":
            # 관제 껍데기는 외부 API에 접속하지 않고 같은 출처의 보관 화면만 연다.
            policy = (f"default-src 'none'; script-src 'self' 'sha256-{self.console[1]}'; "
                      "style-src 'unsafe-inline'; frame-src 'self'; connect-src 'self'; "
                      "base-uri 'none'; frame-ancestors 'none'; form-action 'none'")
        elif status == 200 and self.console and path == "/archive":
            frame_options = "SAMEORIGIN"
            policy = policy.replace("frame-ancestors 'none'", "frame-ancestors 'self'")
        headers = [("Content-Type", content_type), ("Content-Length", str(len(body))),
                   ("Cache-Control", "private, no-store"), ("X-Content-Type-Options", "nosniff"),
                   ("Referrer-Policy", "no-referrer"), ("X-Frame-Options", frame_options),
                   ("Content-Security-Policy", policy)]
        if status == 401:
            headers.append(("WWW-Authenticate", "Bearer"))
        if status == 405:
            headers.append(("Allow", "GET, POST" if path == MODE_PATH else "GET"))
        start_response(f"{status} {HTTPStatus(status).phrase}", headers)
        return [body]


class LocalHandler(WSGIRequestHandler):
    def setup(self):
        self.request.settimeout(10)
        super().setup()

    def handle(self):
        try:
            super().handle()
        except TimeoutError:
            # 요청 전 유휴 연결은 기존 10초 제한으로 닫고 다른 오류는 숨기지 않는다.
            self.close_connection = True

    def log_message(self, format, *args):
        # 요청 URL/토큰/사건 식별자를 기본 access log에 복사하지 않는다.
        pass


def _read_cli_token_file(path):
    info = Path(path).lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("private owned token file required")
    return receive.read_file(Path(path), 257).decode("ascii").strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, help="소유자 전용(0600) 서버 환경 파일")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--token-file", type=Path)
    parser.add_argument("--port", type=int)
    parser.add_argument("--console-file", type=Path, help="기존 관제 화면의 보관 연결 후보 HTML")
    parser.add_argument("--automatic-config", type=Path, help="별도 운영자/자동모드 프록시 설정")
    parser.add_argument("--nodes-config", type=Path, help="노드 상태 전용 읽기 프록시 설정")
    args = parser.parse_args()
    try:
        env = load_env_file(args.env_file) if args.env_file is not None else {}
        root = args.root or (Path(env["ARCHIVE_ROOT"]) if "ARCHIVE_ROOT" in env else None)
        port = args.port if args.port is not None else int(env.get("ARCHIVE_PORT", "8088"))
        console_file = args.console_file or (Path(env["ARCHIVE_CONSOLE_FILE"]) if "ARCHIVE_CONSOLE_FILE" in env else None)
        automatic_config = args.automatic_config or (Path(env["ARCHIVE_AUTOMATIC_CONFIG"]) if "ARCHIVE_AUTOMATIC_CONFIG" in env else None)
        nodes_config = args.nodes_config or (Path(env["ARCHIVE_NODES_CONFIG"]) if "ARCHIVE_NODES_CONFIG" in env else None)
        if root is None or not 1024 <= port <= 65535:
            raise ValueError("archive root and unprivileged port required")
        if args.token_file is not None:
            token = _read_cli_token_file(args.token_file)
        elif "ARCHIVE_TOKEN_FILE" in env:
            token = _read_cli_token_file(Path(env["ARCHIVE_TOKEN_FILE"]))
        elif "ARCHIVE_TOKEN" in env:
            token = env["ARCHIVE_TOKEN"]
        else:
            raise ValueError("private token required")
    except (OSError, ValueError, UnicodeDecodeError):
        parser.error("private owned token/env file, archive root, and unprivileged port required")
    app = ArchiveAPI(root, token, console_file, automatic_config, nodes_config, env.get("ARCHIVE_OPERATOR_AUTO_CIDRS"))
    index_interval = float(env.get("ARCHIVE_INDEX_INTERVAL", "30"))
    stop_indexer, indexer = start_background_indexer(root, interval=index_interval)
    try:
        # shortcut: 단일 로컬 POC용 WSGI 서버. 외부 서비스 시 TLS/접속 제한 프록시를 먼저 배치한다.
        with make_server("127.0.0.1", port, app, handler_class=LocalHandler) as server:
            server.serve_forever()
    finally:
        stop_indexer.set()
        if indexer is not None:
            indexer.join(timeout=2)


if __name__ == "__main__":
    main()
