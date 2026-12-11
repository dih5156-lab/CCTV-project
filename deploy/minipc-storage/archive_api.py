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
from socketserver import ThreadingMixIn
from urllib.parse import parse_qs, urlsplit
from wsgiref.simple_server import WSGIRequestHandler, WSGIServer, make_server

import receive
from edge_gateway import MAX_UPSTREAM_RESPONSE, EdgeGatewayProxy, is_edge_gateway_path
from live_streams import LiveStreamProxy
from node_status import identifier, project_nodes, project_ownership
from sensor_readings import (
    DEFAULT_RETENTION_DAYS,
    MAX_LOG_BACKUPS,
    MAX_LOG_BYTES,
    MAX_SENSOR_BODY_BYTES,
    SensorReadingStore,
)

PREFIX = "/api/v1/archive/events"
# 실장비 다채널 스냅샷/크롭 포함 최근 100배치(~40~80MiB) 및 연속 운전 영수증 누적을 수용하되 상한은 유지한다.
MAX_QUERY_BYTES = 256 * 1024 * 1024
# 관제 단일 HTML 껍데기는 256KiB를 넘을 수 있어 JSON 영수증 상한(receive.MAX_JSON)과 분리한다.
MAX_CONSOLE_HTML = 512 * 1024
# 30일 보관(일 ~6,000배치 기준 약 18만 건)까지 비색인 조회가 예산 초과로 막히지 않도록 상한을 30만으로 둔다.
MAX_INDEX_ENTRIES = 300000
MAX_ROWS = 10000
RULE_TOPICS = {"cctv/rules/intrusion/filtered": "intrusion_confidence_filter",
              "cctv/rules/intrusion/critical": "intrusion_high_confidence_routing"}
IMAGE_KEYS = {"snapshot_path", "crop_path", "image_path", "snapshot_url", "image_url"}
RECORD = re.compile(r"([a-f0-9]{32}):([1-9][0-9]{0,9})")
IMAGE = re.compile(r"[a-f0-9]{64}\.(jpg|jpeg|png)")
NODES_PATH = "/api/v1/system/nodes"
ARCHIVE_SUMMARY_PATH = "/api/v1/archive/summary"
ARCHIVE_INFLOW_PATH = "/api/v1/archive/inflow"
INFLOW_PAGE_SIZE = 50
# 목록과 상세가 같은 보관 시각 범위와 색인 상한을 사용해야 조회 중 새 기록이 들어와도 일치한다.
_INFLOW_SOURCE = (
    # v2 기본키(batch,line)로만 조회해, 각 배치에서 event_camera의 같은 카메라 전체를 다시 읽는 계획을 막는다.
    " FROM batches CROSS JOIN events INDEXED BY sqlite_autoindex_events_1 USING(batch)"
    " WHERE batches.stamp > ? AND batches.stamp <= ? AND events.rowid <= ?"
)
STORAGE_HEALTH_PATH = "/api/v1/system/storage-health"
HARDWARE_SPECS_PATH = "/api/v1/system/hardware-specs"
SENSOR_READINGS_PATH = "/api/v1/sensor-readings"
KST = timezone(timedelta(hours=9))
ALERT_EVENT_TYPES = (
    "fall_detected",
    "head",
    "zone_entered",
    "zone_dwelling",
    "zone_object_detected",
    "crowd_warning",
)
LIVE_CAMERAS_PATH = "/api/v1/live/cameras"
LIVE_DETECTIONS_PATH = "/api/v1/live/detections"
LIVE_ZONES_PATH = "/api/v1/live/zones"
CAMERA_LOCATIONS_PATH = "/api/v1/live/camera-locations"
ZONE_CAMERA_RE = re.compile(r"/zone-api/cameras/([A-Za-z0-9][A-Za-z0-9_.-]{0,63})/zones\Z")
LIVE_PREVIEW_RE = re.compile(r"/api/v1/live/cameras/([A-Za-z0-9][A-Za-z0-9_.-]{0,63})/inference-preview\Z")
CAMERA_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\Z")
DEVICE_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,31}\Z")
# Jetson edge_ownership.validate_camera_zones와 동일한 클래스명 규칙으로 사전 불일치(HTTP 400)를 차단한다.
ZONE_CLASS_RE = re.compile(r"[a-z0-9_.-]{1,32}\Z")
MODE_PATH = "/v1/orchestration/automatic-mode"
AUTO_SESSION_PATH = "/api/v1/console/session"
# 글꼴과 스타일은 고정된 두 경로로만 제공하며 조회 데이터의 인증은 유지한다.
STATIC = {
    "/sawwave-ci.png": ("sawwave-ci.png", "image/png"),

    "/console-design.css": ("console-design.css", "text/css; charset=utf-8"),
    "/fonts/PretendardVariable.woff2": ("fonts/PretendardVariable.woff2", "font/woff2"),
    "/node-status.mjs": ("node-status.mjs", "text/javascript; charset=utf-8"),
    "/live-console.mjs": ("live-console.mjs", "text/javascript; charset=utf-8"),
    "/edge-console.mjs": ("edge-console.mjs", "text/javascript; charset=utf-8"),
    "/automatic-mode.mjs": ("automatic-mode.mjs", "text/javascript; charset=utf-8"),
    "/automatic-console.mjs": ("automatic-console.mjs", "text/javascript; charset=utf-8"),
    "/archive": ("archive.html", "text/html; charset=utf-8"),
    "/archive.js": ("archive.js", "text/javascript; charset=utf-8"),
    "/archive.css": ("archive.css", "text/css; charset=utf-8"),
    "/favicon.svg": ("favicon.svg", "image/svg+xml"),
    "/favicon.ico": ("favicon.svg", "image/svg+xml"),
}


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


def _read_verified_readonly_file(path, limit):
    """커밋 시점에 이미 fsync된 보관 파일을 무결성·심볼릭링크·변경 검증만 거쳐 읽기 전용으로 읽는다.

    receive.read_file은 업로드 확정 전 디스크 플러시(os.fsync)를 포함하므로,
    목록 조회(50건×4파일)에서 반복 호출하면 불필요한 SSD 쓰기 배리어로 수 초가 지연된다.
    """
    receive.plain_path(path)
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise ValueError("single-link regular file required")
        if before.st_size > limit:
            raise ValueError("file exceeds limit")
        data = stream.read(limit + 1)
        after = os.fstat(stream.fileno())
        if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
            after.st_size,
            after.st_mtime_ns,
            after.st_ctime_ns,
        ) or len(data) != before.st_size:
            raise ValueError("file changed during validation")
    return data


class Reader:
    """요청별 읽기 예산을 공유해 손상되거나 비대해진 archive를 무제한 읽지 않는다."""

    def __init__(self, root):
        self.root = Path(root)
        self.remaining = MAX_QUERY_BYTES

    def read(self, path, limit):
        receive.plain_path(path)
        if path.stat().st_size > self.remaining:
            raise APIError(503, "QUERY_BUDGET_EXCEEDED")
        data = _read_verified_readonly_file(path, limit)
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
_BACKGROUND_INDEX_INTERVAL = {}
_KNOWN_BATCHES_CACHE = {}
_LAST_RECEIPTS_STAMP = {}
_SUMMARY_CACHE = {}
_SUMMARY_CACHE_GUARD = threading.Lock()
_REQUIRED_INDEX_OBJECTS = frozenset({
    "batches",
    "events",
    "incidents",
    "event_camera",
    "event_identity",
    "batch_day",
    "batch_stamp",
    "event_kind_batch",
    "incident_stamp",
    "incident_day_stamp",
    "incident_camera_stamp",
    "incident_kind_stamp",
})
_INDEX_COMMIT_CHUNK = 16
_INCIDENT_REFRESH_CHUNK = 400


def _index_sync_lock(path):
    key = str(path.resolve())
    with _INDEX_SYNC_LOCKS_GUARD:
        lock = _INDEX_SYNC_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _INDEX_SYNC_LOCKS[key] = lock
        return lock


def _refresh_incidents(db, affected_incidents):
    """변경된 사건 키만 대표 행(position=1)을 재계산해 incidents 요약 색인을 원자적으로 갱신한다."""
    items = [inc for inc in affected_incidents if inc is not None]
    for idx in range(0, len(items), _INCIDENT_REFRESH_CHUNK):
        part = items[idx:idx + _INCIDENT_REFRESH_CHUNK]
        placeholders = ",".join("?" for _ in part)
        db.execute(f"DELETE FROM incidents WHERE incident IN ({placeholders})", part)
        db.execute(
            f"INSERT INTO incidents (incident, batch, line, stamp, day, camera, kind) "
            f"SELECT incident, batch, line, stamp, day, camera, kind FROM ("
            f" SELECT events.incident, events.batch, events.line, batches.stamp, batches.day,"
            f" events.camera, events.kind,"
            f" row_number() OVER (PARTITION BY events.incident ORDER BY"
            f" CASE events.role WHEN 'detection' THEN 0 ELSE 1 END, batches.stamp, events.batch, events.line) AS position"
            f" FROM events JOIN batches USING(batch) WHERE events.incident IN ({placeholders})"
            f") WHERE position = 1",
            part,
        )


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
    had_incidents = "incidents" in existing
    db.execute("BEGIN IMMEDIATE")
    try:
        db.execute("CREATE TABLE IF NOT EXISTS batches (batch TEXT PRIMARY KEY, inode INTEGER, modified INTEGER, day TEXT, stamp REAL, indexed INTEGER)")
        db.execute("CREATE TABLE IF NOT EXISTS events (batch TEXT, line INTEGER, camera TEXT, kind TEXT, incident TEXT, role TEXT, digest TEXT, rule_id TEXT, origin TEXT, node TEXT, PRIMARY KEY(batch,line))")
        db.execute("CREATE TABLE IF NOT EXISTS incidents (incident TEXT PRIMARY KEY, batch TEXT, line INTEGER, stamp REAL, day TEXT, camera TEXT, kind TEXT)")
        db.execute("CREATE INDEX IF NOT EXISTS event_camera ON events(camera,kind,batch)")
        db.execute("CREATE INDEX IF NOT EXISTS event_identity ON events(incident)")
        # 날짜 범위 조건에서 후보 사건을 먼저 좁힐 수 있도록 저장일 인덱스를 둔다.
        db.execute("CREATE INDEX IF NOT EXISTS batch_day ON batches(day,batch)")
        # 최신순 조회·위험 알림·시간별 집계가 25만 건 전체 정렬을 피하도록 저장시각·유형 인덱스를 둔다.
        db.execute("CREATE INDEX IF NOT EXISTS batch_stamp ON batches(stamp DESC,batch)")
        db.execute("CREATE INDEX IF NOT EXISTS event_kind_batch ON events(kind,batch)")
        # 기존 v2 DB에서 업그레이드될 때 원본 JSONL 재파싱 없이 SQLite 내부에서 사건 대표 행을 1회 백필한 뒤 보조 인덱스를 만든다.
        # 랜덤 UUID 인덱스(event_identity) 대신 기본키(batch,line) 순차 스캔 2패스(detection 우선 -> 기타)를 사용해 디스크 캐시 스래싱을 막는다.
        if not had_incidents and db.execute("SELECT 1 FROM events LIMIT 1").fetchone() is not None:
            db.execute("PRAGMA temp_store=MEMORY")
            db.execute("PRAGMA cache_size=-131072")
            for role_clause in ("events.role = 'detection'", "coalesce(events.role, '') != 'detection'"):
                db.execute(
                    "INSERT OR IGNORE INTO incidents (incident, batch, line, stamp, day, camera, kind) "
                    "SELECT events.incident, events.batch, events.line, batches.stamp, batches.day, "
                    "events.camera, events.kind "
                    "FROM batches CROSS JOIN events INDEXED BY sqlite_autoindex_events_1 USING(batch) "
                    "WHERE " + role_clause + " "
                    "ORDER BY batches.stamp ASC, batches.batch ASC, events.line ASC"
                )
        db.execute("CREATE INDEX IF NOT EXISTS incident_stamp ON incidents(stamp DESC,batch,line)")
        db.execute("CREATE INDEX IF NOT EXISTS incident_day_stamp ON incidents(day,stamp DESC,batch,line)")
        db.execute("CREATE INDEX IF NOT EXISTS incident_camera_stamp ON incidents(camera,stamp DESC,batch,line)")
        db.execute("CREATE INDEX IF NOT EXISTS incident_kind_stamp ON incidents(kind,stamp DESC,batch,line)")
        db.execute("COMMIT")
    except Exception:
        if db.in_transaction:
            db.execute("ROLLBACK")
        raise


def _sync_search_index(db, root, index_where, index_args, *, background=False):
    """영수증 검증과 미색인 묶음 파싱은 쓰기 잠금 밖에서 수행하고, 반영할 변경만 짧게 커밋한다."""
    receipts = root / ".receipts"
    receive.plain_path(receipts)
    db_path = root.with_name(root.name + "-Search") / "events-v2.sqlite3"
    db_key = str(db_path.resolve())
    dir_info = receipts.stat()
    dir_stamp = (dir_info.st_ino, dir_info.st_mtime_ns)
    last_stamp = _LAST_RECEIPTS_STAMP.get(db_key)
    # 백그라운드 주기 실행에서 영수증 디렉터리 변경이 없고 미색인 묶음도 없으면 6만 개 반복 scandir을 건너뛴다.
    if (
        background
        and index_where == "1"
        and last_stamp is not None
        and last_stamp[0] == dir_stamp
        and (time.monotonic() - last_stamp[1]) < 120.0
        and db.execute("SELECT 1 FROM batches WHERE indexed=0 LIMIT 1").fetchone() is None
    ):
        _BACKGROUND_WARMED_AT[db_key] = time.monotonic()
        return

    db_ino = db_path.stat().st_ino if db_path.exists() else None
    db_batch_count = int(db.execute("SELECT count(*) FROM batches").fetchone()[0] or 0)
    cached = _KNOWN_BATCHES_CACHE.get(db_key)
    if cached is not None and cached["db_ino"] == db_ino and len(cached["known"]) == db_batch_count:
        known_map = cached["known"]
    else:
        known_map = {b: (ino, ns) for b, ino, ns in db.execute("SELECT batch,inode,modified FROM batches")}

    seen = set()
    changed = []
    with os.scandir(receipts) as entries:
        for entry in entries:
            if entry.name.startswith(".write-"):
                continue
            checked(re.fullmatch(r"[0-9a-f]{32}\.json", entry.name))
            batch = entry.name[:-5]
            info = entry.stat(follow_symlinks=False)
            checked(stat.S_ISREG(info.st_mode) and info.st_nlink == 1)
            seen.add(batch)
            if known_map.get(batch) == (info.st_ino, info.st_mtime_ns):
                continue
            receipt = Reader(root).receipt(batch)
            if receipt["status"] == "stored":
                saved = datetime.fromisoformat(receipt["stored_at"])
                changed.append((batch, info.st_ino, info.st_mtime_ns, saved.date().isoformat(), saved.timestamp()))
            else:
                changed.append((batch, None, None, None, None))
    removed = [b for b in known_map if b not in seen]
    if changed or removed:
        db.execute("BEGIN IMMEDIATE")
        try:
            affected = set()
            for batch, *_ in changed:
                affected.update(r[0] for r in db.execute("SELECT DISTINCT incident FROM events WHERE batch=?", (batch,)))
            for batch in removed:
                affected.update(r[0] for r in db.execute("SELECT DISTINCT incident FROM events WHERE batch=?", (batch,)))
            for batch, ino, ns, day, stamp in changed:
                db.execute("DELETE FROM events WHERE batch=?", (batch,))
                if ino is not None:
                    db.execute("INSERT OR REPLACE INTO batches VALUES(?,?,?,?,?,0)", (batch, ino, ns, day, stamp))
                else:
                    db.execute("DELETE FROM batches WHERE batch=?", (batch,))
            for batch in removed:
                db.execute("DELETE FROM events WHERE batch=?", (batch,))
                db.execute("DELETE FROM batches WHERE batch=?", (batch,))
            _refresh_incidents(db, affected)
            db.execute("COMMIT")
        except Exception:
            if db.in_transaction:
                db.execute("ROLLBACK")
            raise
        for batch, ino, ns, _, _ in changed:
            if ino is not None:
                known_map[batch] = (ino, ns)
            else:
                known_map.pop(batch, None)
        for batch in removed:
            known_map.pop(batch, None)

    _KNOWN_BATCHES_CACHE[db_key] = {
        "db_ino": db_path.stat().st_ino if db_path.exists() else None,
        "known": known_map,
    }

    unindexed = [row[0] for row in db.execute(
        "SELECT batch FROM batches WHERE indexed=0 AND " + index_where, index_args
    ).fetchall()]
    if not unindexed:
        if index_where == "1":
            _LAST_RECEIPTS_STAMP[db_key] = (dir_stamp, time.monotonic())
            _BACKGROUND_WARMED_AT[db_key] = time.monotonic()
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
            affected = set()
            for batch, rows in prepared:
                affected.update(r[0] for r in db.execute("SELECT DISTINCT incident FROM events WHERE batch=?", (batch,)))
                db.execute("DELETE FROM events WHERE batch=?", (batch,))
                if rows:
                    db.executemany("INSERT INTO events VALUES(?,?,?,?,?,?,?,?,?,?)", rows)
                    affected.update(r[4] for r in rows)
                db.execute("UPDATE batches SET indexed=1 WHERE batch=?", (batch,))
            _refresh_incidents(db, affected)
            db.execute("COMMIT")
        except Exception:
            if db.in_transaction:
                db.execute("ROLLBACK")
            raise
    if index_where == "1":
        _LAST_RECEIPTS_STAMP[db_key] = (dir_stamp, time.monotonic())
        _BACKGROUND_WARMED_AT[db_key] = time.monotonic()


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
        dates, args = [], []
        for field, clause in (("stored_from", "day >= ?"), ("stored_to", "day <= ?")):
            if options.get(field):
                dates.append(clause)
                args.append(options[field])
        where = " AND ".join(dates) or "1"
        index_where, index_args = ("1", []) if options.get("incidents") else (where, list(args))
        db_key = str(path.resolve())
        bg_active = _BACKGROUND_INDEX_INTERVAL.get(db_key, 0.0) > 0.0

        # 백그라운드 색인기가 활성화된 운영 환경에서 색인 DB가 이미 준비되어 있으면
        # HTTP 조회 스레드는 _index_sync_lock 대기나 6만 개 영수증 scandir 없이 WAL 읽기 전용 스냅샷만 조회한다.
        # 단위 시험처럼 백그라운드 색인기가 없는 환경에서는 기존 동기 색인을 그대로 수행한다.
        use_ro_snapshot = False
        if bg_active and path.is_file():
            with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=5, isolation_level=None)) as probe_db:
                probe_tables = {name for (name,) in probe_db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                use_ro_snapshot = {"batches", "events"}.issubset(probe_tables)

        conn_target = path.as_uri() + "?mode=ro" if use_ro_snapshot else path
        with closing(sqlite3.connect(conn_target, uri=use_ro_snapshot, timeout=15, isolation_level=None)) as db:
            db.execute("PRAGMA busy_timeout=15000")
            if not use_ro_snapshot:
                with _index_sync_lock(path):
                    if bg_active and path.is_file():
                        cur_tables = {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                        need_sync = not {"batches", "events"}.issubset(cur_tables)
                    else:
                        need_sync = True
                    if need_sync:
                        _ensure_search_schema(db)
                        _sync_search_index(db, reader.root, index_where, index_args)

            existing_tables = {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            for field, clause in (("camera_id", "camera=?"), ("event_type", "kind=?")):
                if options.get(field):
                    where += " AND " + clause
                    args.append(options[field])

            # 조회 단계는 쓰기 잠금 없는 WAL 읽기 스냅샷으로 실행한다.
            if options.get("incidents"):
                if "incidents" in existing_tables:
                    total = int(db.execute("SELECT count(*) FROM incidents WHERE " + where, args).fetchone()[0] or 0)
                    if total == 0 or options["offset"] >= total:
                        hits = []
                    else:
                        use_stamp_index = False
                        if (
                            where != "1"
                            and not options.get("camera_id")
                            and not options.get("event_type")
                            and total > 2000
                            and (options["offset"] + options["limit"]) <= 500
                        ):
                            max_day_row = db.execute("SELECT max(day) FROM batches").fetchone()
                            max_day = max_day_row[0] if max_day_row else None
                            if not options.get("stored_to") or (max_day is not None and options["stored_to"] >= max_day):
                                use_stamp_index = True
                        hint = " INDEXED BY incident_stamp" if use_stamp_index else ""
                        hits = db.execute(
                            "SELECT batch, line, incident FROM incidents" + hint + " WHERE " + where
                            + " ORDER BY stamp DESC, batch, line LIMIT ? OFFSET ?",
                            [*args, options["limit"], options["offset"]],
                        ).fetchall()
                else:
                    fast_hits = None
                    if where == "1":
                        fast_hits, total = _recent_incidents_fast(db, options["limit"], options["offset"])
                    if fast_hits is not None:
                        hits = fast_hits
                    else:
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
                if where == "1":
                    total = int(db.execute("SELECT count(*) FROM events").fetchone()[0] or 0)
                else:
                    total = int(db.execute("SELECT count(*) FROM batches JOIN events USING(batch) WHERE " + where, args).fetchone()[0] or 0)
                if total == 0 or options["offset"] >= total:
                    hits = []
                elif total <= 2000:
                    hits = db.execute(
                        "SELECT batches.batch, events.line FROM batches JOIN events USING(batch) WHERE " + where
                        + " ORDER BY batches.stamp DESC, batches.batch, events.line LIMIT ? OFFSET ?",
                        [*args, options["limit"], options["offset"]],
                    ).fetchall()
                else:
                    # 대량 결과에서는 batch_stamp 내림차순 + events 기본키 조회를 강제해 75만 건 임시 B-tree 정렬을 막는다.
                    hits = db.execute(
                        "SELECT batches.batch, events.line "
                        "FROM batches CROSS JOIN events INDEXED BY sqlite_autoindex_events_1 USING(batch) WHERE " + where
                        + " ORDER BY batches.stamp DESC, batches.batch, events.line LIMIT ? OFFSET ?",
                        [*args, options["limit"], options["offset"]],
                    ).fetchall()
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
            _sync_search_index(db, root, "1", [], background=True)
        _BACKGROUND_WARMED_AT[str(path.resolve())] = time.monotonic()
        return True
    finally:
        lock.release()


def start_background_indexer(root, *, interval=30.0):
    """서버 실행 중에만 주기적으로 미색인 묶음을 증분 반영하는 데몬 스레드를 시작한다."""
    stop = threading.Event()
    if interval <= 0:
        return stop, None

    db_key = str((Path(root).with_name(Path(root).name + "-Search") / "events-v2.sqlite3").resolve())
    _BACKGROUND_INDEX_INTERVAL[db_key] = float(interval)

    def _loop():
        # 기동 직후 1회 예열한 뒤 지정 주기마다 증분 색인을 이어가고, 종료 시 등록 상태를 정리한다.
        try:
            while not stop.is_set():
                try:
                    if warm_search_index(root):
                        _BACKGROUND_WARMED_AT[db_key] = time.monotonic()
                except (APIError, OSError, ValueError, sqlite3.Error) as error:
                    logging.getLogger(__name__).warning("background search index skipped: %s", type(error).__name__)
                stop.wait(interval)
        finally:
            _BACKGROUND_INDEX_INTERVAL.pop(db_key, None)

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


def _inflow_bounds(end_ms, watermark):
    return ((end_ms - 3600000) / 1000, end_ms / 1000, watermark)


def inflow_page(root, query):
    """요약 시점의 보관 기록을 카메라별로 조회하고 현재 페이지의 신뢰도만 원본에서 읽는다."""
    try:
        if len(query) > 2048:
            raise ValueError
        params = parse_qs(query, keep_blank_values=True, strict_parsing=True, max_num_fields=4,
                          encoding="utf-8", errors="strict")
        if set(params) != {"camera_id", "end_ms", "watermark", "offset"} or any(len(v) != 1 for v in params.values()):
            raise ValueError
        camera = params["camera_id"][0]
        if not 1 <= len(camera) <= 128 or any(ord(c) < 32 or ord(c) == 127 for c in camera):
            raise ValueError
        numbers = [params[k][0] for k in ("end_ms", "watermark", "offset")]
        if any(not re.fullmatch(r"[0-9]{1,19}", n) for n in numbers):
            raise ValueError
        end_ms, watermark, offset = map(int, numbers)
        if not 0 < end_ms <= int(time.time() * 1000) + 60000 or watermark > 2**63 - 1 or offset > 2**31 - 1:
            raise ValueError
    except ValueError:
        raise APIError(400, "INVALID_REQUEST") from None

    result = {"total": 0, "items": [], "offset": offset, "limit": INFLOW_PAGE_SIZE}
    path = _search_db_path(root)
    if path is None:
        if watermark == 0 and (Path(root) / ".receipts").is_dir() and _receipt_count_fast(root) == 0:
            return result
        raise APIError(503, "SEARCH_INDEX_UNAVAILABLE")
    source = _INFLOW_SOURCE + " AND events.camera = ?"
    args = (*_inflow_bounds(end_ms, watermark), camera)
    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=5, isolation_level=None)) as db:
            db.execute("BEGIN")
            result["total"] = db.execute("SELECT count(*)" + source, args).fetchone()[0]
            if offset >= result["total"]:
                return result
            hits = db.execute(
                "SELECT batches.batch, events.line, events.kind, batches.stamp" + source
                + " ORDER BY batches.stamp DESC, batches.batch, events.line LIMIT ? OFFSET ?",
                (*args, INFLOW_PAGE_SIZE, offset),
            ).fetchall()
    except sqlite3.Error as error:
        raise APIError(503, "SEARCH_INDEX_UNAVAILABLE") from error

    # 영수증과 내용 검증은 기존 요청별 읽기 예산을 공유하고 영상 파일은 읽지 않는다.
    reader = Reader(root)
    for batch, group in groupby(hits, key=lambda row: row[0]):
        checked(isinstance(batch, str) and re.fullmatch(r"[a-f0-9]{32}", batch))
        receipt = reader.receipt(batch)
        checked(receipt["status"] == "stored")
        lines = {line: (kind, stamp) for _, line, kind, stamp in group}
        stamp = datetime.fromisoformat(receipt["stored_at"]).timestamp()
        manifest, contents = reader.batch(receipt, load_images=False)
        for item in batch_items(receipt, manifest, contents):
            if item["line_number"] in lines:
                checked(item["camera_id"] == camera and lines[item["line_number"]] == (item["event_type"], stamp))
                result["items"].append({k: item[k] for k in ("record_id", "stored_at", "event_type", "confidence")})
    checked(len(result["items"]) == len(hits))
    return result


def archive_summary(root):
    """WAL 검색 색인에서 오늘(KST) 시간대별 위험단계 통계와 최근 위험 알림을 쓰기 잠금 없이 반환한다."""
    root = Path(root)
    now_kst = datetime.now(KST)
    today_kst = now_kst.date().isoformat()
    today_start_ts = datetime(now_kst.year, now_kst.month, now_kst.day, tzinfo=KST).timestamp()
    # UTC 기준 day 인덱스 전처리를 위해 전날부터 좁히고 실제 KST 자정 이후는 stamp로 정확히 거른다.
    day_floor = (now_kst.date() - timedelta(days=1)).isoformat()

    path = _search_db_path(root)
    empty_archive = False
    if path is None:
        if _receipt_count_fast(root) > 0:
            warm_search_index(root)
            path = _search_db_path(root)
        else:
            # 보관 디렉터리 자체가 사라진 경우에는 정상적인 0건으로 표시하지 않는다.
            empty_archive = (root / ".receipts").is_dir()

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
    end_ms = int(now_kst.timestamp() * 1000)
    recent_inflow = {"end_ms": end_ms, "watermark": 0, "counts": {}} if empty_archive else None

    if path is not None:
        try:
            with closing(sqlite3.connect(path, timeout=5, isolation_level=None)) as db:
                db.execute("PRAGMA busy_timeout=5000")
                db.execute("BEGIN")
                existing = {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                if {"batches", "events"}.issubset(existing):
                    # 같은 WAL 읽기 트랜잭션에서 상한을 고정해 뒤늦게 색인된 과거 기록도 상세에 섞이지 않게 한다.
                    watermark = db.execute("SELECT coalesce(max(rowid), 0) FROM events").fetchone()[0]
                    counts = dict(db.execute(
                        "SELECT events.camera, count(*)" + _INFLOW_SOURCE
                        + " AND events.camera IS NOT NULL AND events.camera <> '' GROUP BY events.camera",
                        _inflow_bounds(end_ms, watermark),
                    ))
                    recent_inflow = {"end_ms": end_ms, "watermark": watermark, "counts": counts}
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
                    # ALERT_EVENT_TYPES 항목이 늘어나도 대용량 events 테이블 전체에 임시 AUTOMATIC COVERING INDEX를
                    # 매번 생성하지 않도록 v2 기본키(batch,line) 인덱스를 강제해 스레드 풀 고갈과 센서 POST 지연을 막는다.
                    for record_id, cam, kind, stamp, day in db.execute(
                        f"SELECT events.batch || ':' || events.line, events.camera, events.kind, batches.stamp, batches.day "
                        f"FROM batches CROSS JOIN events INDEXED BY sqlite_autoindex_events_1 USING(batch) WHERE events.kind IN ({placeholders}) "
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
        "recent_inflow": recent_inflow,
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
    "ARCHIVE_LIVE_CONFIG",
    "ARCHIVE_EDGE_GATEWAY_CONFIG",
    "ARCHIVE_AUTO_SESSION_CIDRS",
    "ARCHIVE_OPERATOR_AUTO_CIDRS",
    "ARCHIVE_CAMERA_LOCATIONS_FILE",
    "ARCHIVE_INDEX_INTERVAL",
    "ARCHIVE_SENSOR_LOG_FILE",
    "ARCHIVE_SENSOR_DEVICE_MAP",
    "ARCHIVE_SENSOR_WRITE_TOKEN_FILE",
    "ARCHIVE_SENSOR_MAX_BYTES",
    "ARCHIVE_SENSOR_BACKUP_COUNT",
    "ARCHIVE_SENSOR_RETENTION_DAYS",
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
        self.reader_authorization = ("Bearer " + reader_token).encode("ascii")
        self.authorization = ("Bearer " + operator).encode("ascii")

    def request(self, environ, *, allow_trusted=False):
        raw_auth = environ.get("HTTP_AUTHORIZATION", "")
        method = environ.get("REQUEST_METHOD")
        if raw_auth:
            authorization = raw_auth.encode("utf-8")
            # 조회 세션은 상태 GET에만 사용하고 변경은 기존 운영자 권한으로 제한한다.
            if len(authorization) > 263 or not (
                hmac.compare_digest(authorization, self.authorization)
                or (method == "GET" and hmac.compare_digest(authorization, self.reader_authorization))
            ):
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

    def write_zones(self, camera_id, zones):
        """4폴 페일오버 제어기(etcd 공용 저장소)에 카메라 구역·인파 설정을 전파한다."""
        body = json.dumps({"zones": zones}, ensure_ascii=False, allow_nan=False).encode("utf-8")
        last_reason = "controller_unavailable"
        preferred = getattr(self, "_preferred_backend", None)
        order = [preferred, *(b for b in self.backends if b != preferred)] if preferred in self.backends else list(self.backends)
        for backend in order:
            host, port, backend_token = backend
            connection = HTTPSConnection(host, port, timeout=2.0, context=self.context)
            try:
                connection.request(
                    "POST",
                    f"/v1/zones/{camera_id}",
                    body=body,
                    headers={
                        "Authorization": "Bearer " + backend_token,
                        "Content-Type": "application/json",
                    },
                )
                response = connection.getresponse()
                raw = response.read(65537)
                if response.status == 200 and len(raw) <= 65536:
                    self._preferred_backend = backend
                    return True, parse_json(raw)
                last_reason = f"http_{response.status}"
                if response.status in (400, 401, 403):
                    return False, last_reason
            except Exception:
                last_reason = "controller_unavailable"
            finally:
                connection.close()
        return False, last_reason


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
        self._preferred_backend = None
        self._zones_backoff_until = 0.0
        if not isinstance(self.camera_origins, dict) or len(self.camera_origins) > 4:
            raise ValueError("up to four camera origins required")
        for camera, origin_node in self.camera_origins.items():
            identifier(camera)
            if origin_node is not None and origin_node not in nodes:
                raise ValueError("origin node must be expected")

    def _read_path_on(self, backend, path, *, timeout=5):
        host, port, backend_token = backend
        connection = HTTPSConnection(host, port, timeout=timeout, context=self.context)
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

    def _read_path(self, path, *, preferred=None, timeout=5):
        order = [preferred, *(b for b in self.backends if b != preferred)] if preferred is not None else list(self.backends)
        last_exc = None
        for backend in order:
            try:
                return self._read_path_on(backend, path, timeout=timeout), backend
            except Exception as exc:
                last_exc = exc
        raise last_exc or ValueError("status lookup failed")

    def read_detections(self):
        """제어기 메모리 캐시에서 현재 활성 담당권이 검증된 라이브 탐지 박스를 조회한다."""
        try:
            payload, active_backend = self._read_path(
                "/v1/detections",
                preferred=self._preferred_backend,
                timeout=1.5,
            )
            self._preferred_backend = active_backend
            cameras = payload.get("cameras") if isinstance(payload, dict) else None
            if not isinstance(cameras, dict):
                raise ValueError("invalid detections payload")
            return {
                "cameras": cameras,
                "supported": True,
                "queried_at": payload.get("queried_at") or timestamp(),
            }
        except Exception:
            # 구버전 제어기(404) 또는 일시 단절 시 라이브 영상 자체를 끊지 않고 빈 오버레이로 안전 저하한다.
            return {"cameras": {}, "supported": False, "queried_at": timestamp()}

    def read_zones(self, camera_id=None, *, force=False):
        """제어기 공용 etcd 구역 설정을 조회한다(구버전 제어기 404 또는 단절 시 15초 백오프로 안전 저하)."""
        now = time.monotonic()
        if not force and now < getattr(self, "_zones_backoff_until", 0.0):
            return None, False
        path = f"/v1/zones/{camera_id}" if camera_id else "/v1/zones"
        try:
            payload, active_backend = self._read_path(path, preferred=self._preferred_backend, timeout=1.5)
            self._preferred_backend = active_backend
            self._zones_backoff_until = 0.0
            if not isinstance(payload, dict):
                raise ValueError("invalid zones payload")
            return payload, True
        except Exception:
            self._zones_backoff_until = time.monotonic() + 15.0
            return None, False

    def read(self):
        started = time.monotonic()
        try:
            progress = {}
            payload, active_backend = self._read_path("/v1/nodes")
            if self.camera_origins:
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


def _resolve_owned_release_file(path):
    """원자적 릴리스 전환용 상위 디렉터리 심볼릭 링크는 허용하되 대상 파일 링크와 타 계정 링크는 거부한다."""
    target = Path(path)
    if stat.S_ISLNK(target.lstat().st_mode):
        raise ValueError("symlink file rejected")
    for part in (*reversed(target.parents), target):
        info = part.lstat()
        if stat.S_ISLNK(info.st_mode) and info.st_uid not in {os.getuid(), 0}:
            raise ValueError("untrusted symlink rejected")
    resolved = target.parent.resolve(strict=True) / target.name
    receive.plain_path(resolved)
    return resolved


class ArchiveAPI:
    def __init__(
        self,
        root,
        token,
        console_file=None,
        automatic_config=None,
        nodes_config=None,
        live_config=None,
        edge_gateway_config=None,
        auto_session_cidrs=None,
        camera_locations_file=None,
        operator_auto_cidrs=None,
        sensor_log_file=None,
        sensor_device_map=None,
        sensor_write_token=None,
        sensor_max_bytes=None,
        sensor_backup_count=None,
        sensor_retention_days=None,
    ):
        self.root = Path(root)
        if not self.root.is_absolute() or ".." in self.root.parts:
            raise ValueError("absolute archive root required")
        if not isinstance(token, str) or not re.fullmatch(r"[A-Za-z0-9_-]{32,256}", token):
            raise ValueError("private random token required")
        self.authorization = ("Bearer " + token).encode("ascii")
        self._reader_token = token
        # 선택적 센서 전용 쓰기 토큰이 설정되면 조회 세션(reader) 토큰으로 센서 로그를 위조 POST할 수 없도록 권한을 분리한다.
        if sensor_write_token is not None:
            if (
                not isinstance(sensor_write_token, str)
                or not re.fullmatch(r"[A-Za-z0-9_-]{32,256}", sensor_write_token)
                or sensor_write_token == token
            ):
                raise ValueError("separate private random sensor write token required")
            self.sensor_write_authorization = ("Bearer " + sensor_write_token).encode("ascii")
        else:
            self.sensor_write_authorization = None
        # 사용자 요청(2026-11-20): 허용한 관제 LAN 대역에서는 토큰 입력 없이 조회 세션을 자동 발급한다.
        # 미설정이면 기존처럼 수동 입력만 허용하며, 루프백 앞단 TLS 프록시가 붙인 마지막 X-Forwarded-For만 신뢰한다.
        self.auto_session_networks = tuple(
            ipaddress.ip_network(item.strip(), strict=False)
            for item in (auto_session_cidrs or "").split(",")
            if item.strip()
        )
        # 명시적으로 지정한 관제PC CIDR에서만 운영자 토큰 대신 확인 창으로 자동 인계 ON/OFF 전환을 허용한다(기본 비활성).
        self.operator_auto_networks = tuple(
            ipaddress.ip_network(item.strip(), strict=False)
            for item in (operator_auto_cidrs or "").split(",")
            if item.strip()
        )
        # 릴리스 심볼릭 링크 교체 후에도 사용자가 입력한 카메라 이름·상세위치를 보존한다.
        if camera_locations_file:
            self.camera_locations_file = Path(camera_locations_file)
        else:
            secrets_dir = Path.home() / "CCTV-Console-Secrets"
            self.camera_locations_file = (
                secrets_dir / "camera-locations.json"
                if secrets_dir.is_dir()
                else self.root / ".camera-locations.json"
            )
        self._locations_lock = threading.Lock()
        self.hardware_specs_file = self.camera_locations_file.parent / "hardware-specs.json"
        self._hardware_lock = threading.Lock()
        self.camera_zones_file = self.camera_locations_file.parent / "camera-zones.json"
        self._zones_lock = threading.Lock()
        # 현장 단독 모드에서 외부 DB 없이 TLV·JSON 센서 로그를 보관·조회한다.
        default_sensor_log = self.root.with_name(self.root.name + "-Search") / "sensor-readings.jsonl"
        default_device_map = self.camera_locations_file.parent / "sensor-devices.json"
        self.sensor_store = SensorReadingStore(
            Path(sensor_log_file) if sensor_log_file else default_sensor_log,
            Path(sensor_device_map) if sensor_device_map else default_device_map,
            max_bytes=int(sensor_max_bytes) if sensor_max_bytes is not None else MAX_LOG_BYTES,
            backup_count=int(sensor_backup_count) if sensor_backup_count is not None else MAX_LOG_BACKUPS,
            retention_days=int(sensor_retention_days) if sensor_retention_days is not None else DEFAULT_RETENTION_DAYS,
        )
        self.asset_dir = _resolve_owned_release_file(Path(__file__)).parent
        self.automatic = AutomaticModeProxy(automatic_config, token) if automatic_config else None
        self.nodes = NodeStatusProxy(nodes_config, token) if nodes_config else None
        self.live = LiveStreamProxy(live_config, token) if live_config else None
        self.edge_gateway = (
            EdgeGatewayProxy(edge_gateway_config, token, self.live.cameras if self.live else None)
            if edge_gateway_config
            else None
        )
        self.console = None
        if console_file is not None:
            # 명시한 화면만 시작 시 고정하고 원본 운영 HTML은 덮어쓰지 않는다.
            resolved_console = _resolve_owned_release_file(Path(console_file))
            text = receive.read_file(resolved_console, MAX_CONSOLE_HTML).decode("utf-8")
            scripts = re.findall(r"<script>(.*?)</script>", text, re.DOTALL)
            if text.count("<body>") != 1 or len(scripts) != 1 or "initializeArchiveConsole" not in scripts[0]:
                raise ValueError("archive console candidate required")
            digest = base64.b64encode(hashlib.sha256(scripts[0].encode()).digest()).decode("ascii")
            # 노드 조회·실시간 4채널 라이브·공용 자동모드·엣지 운영 게이트웨이 설정 여부를 body 속성으로 구분한다.
            # 엣지 게이트웨이(.176)가 비활성인 현장 단독 미니PC는 5개 핵심 탭(개요·라이브·보관·시스템·설정) 모드로 기동한다.
            standalone_console = (self.edge_gateway is None) and bool(self.live or self.nodes or self.automatic)
            attrs = (
                (' data-node-status="enabled"' if self.nodes else "")
                + (' data-live-streams="enabled"' if self.live else "")
                + (' data-automatic-mode="enabled"' if self.automatic else "")
                + (' data-edge-gateway="enabled"' if self.edge_gateway else "")
                + (' data-standalone-console="enabled"' if standalone_console else "")
            )
            self.console = text.replace("<body>", f'<body class="archive-only"{attrs}>', 1).encode(), digest

    def _client_in_networks(self, environ, networks):
        if not networks:
            return False
        if environ.get("HTTP_SEC_FETCH_SITE") not in (None, "same-origin", "none"):
            return False
        remote = environ.get("REMOTE_ADDR", "")
        candidate = remote
        # 루프백 바인딩이라 앞단 TLS 프록시만 접근하며, 프록시가 마지막에 덧붙인 실제 접속 IP만 사용한다.
        if remote in ("127.0.0.1", "::1"):
            forwarded = environ.get("HTTP_X_FORWARDED_FOR", "")
            candidate = forwarded.split(",")[-1].strip() if forwarded else remote
        try:
            address = ipaddress.ip_address(candidate)
        except ValueError:
            return False
        address = getattr(address, "ipv4_mapped", None) or address
        return any(address in network for network in networks)

    def _auto_session_allowed(self, environ):
        return self._client_in_networks(environ, self.auto_session_networks)

    def _operator_auto_allowed(self, environ):
        return self._client_in_networks(environ, self.operator_auto_networks)

    def _load_camera_locations(self):
        with self._locations_lock:
            if not self.camera_locations_file.is_file():
                return {}
            try:
                raw = json.loads(self.camera_locations_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return {}
            if not isinstance(raw, dict):
                return {}
            cleaned = {}
            for cid, entry in raw.items():
                if not isinstance(cid, str) or not CAMERA_ID_RE.fullmatch(cid) or not isinstance(entry, dict):
                    continue
                name = str(entry.get("name") or "").strip()[:64]
                loc = str(entry.get("location") or "").strip()[:96]
                res = str(entry.get("resolution") or "").strip()[:32]
                ip_label = str(entry.get("ip_label") or "").strip()[:64]
                note = str(entry.get("note") or "").strip()[:128]
                fps = entry.get("target_fps")
                cleaned[cid] = {
                    "name": name,
                    "location": loc,
                    "resolution": res,
                    "target_fps": int(fps) if isinstance(fps, int) and 1 <= fps <= 60 else None,
                    "ip_label": ip_label,
                    "note": note,
                }
            return cleaned

    def _save_camera_location(self, environ):
        raw_len = str(environ.get("CONTENT_LENGTH") or "0").strip()
        if not re.fullmatch(r"[0-9]{1,5}", raw_len):
            raise APIError(400, "INVALID_REQUEST")
        length = int(raw_len)
        if length <= 0 or length > 4096:
            raise APIError(400, "INVALID_REQUEST")
        wsgi_input = environ.get("wsgi.input")
        raw = wsgi_input.read(length) if hasattr(wsgi_input, "read") else b""
        try:
            payload = parse_json(raw)
        except ValueError:
            raise APIError(400, "INVALID_REQUEST") from None
        if not isinstance(payload, dict):
            raise APIError(400, "INVALID_REQUEST")
        cam_id = str(payload.get("camera_id") or "").strip()
        if not CAMERA_ID_RE.fullmatch(cam_id):
            raise APIError(400, "INVALID_REQUEST")
        name = str(payload.get("name") or "").strip()
        location = str(payload.get("location") or "").strip()
        resolution = str(payload.get("resolution") or "").strip()
        ip_label = str(payload.get("ip_label") or "").strip()
        note = str(payload.get("note") or "").strip()
        raw_fps = payload.get("target_fps")
        target_fps = None
        if raw_fps not in (None, ""):
            try:
                target_fps = int(raw_fps)
            except (TypeError, ValueError):
                raise APIError(400, "INVALID_REQUEST") from None
            if not 1 <= target_fps <= 60:
                raise APIError(400, "INVALID_REQUEST")
        if len(name) > 64 or len(location) > 96 or len(resolution) > 32 or len(ip_label) > 64 or len(note) > 128:
            raise APIError(400, "INVALID_REQUEST")
        if any(ord(ch) < 32 for ch in name + location + resolution + ip_label + note):
            raise APIError(400, "INVALID_REQUEST")

        with self._locations_lock:
            current = {}
            if self.camera_locations_file.is_file():
                try:
                    loaded = json.loads(self.camera_locations_file.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        current = dict(loaded)
                except (OSError, ValueError):
                    current = {}
            prev = current.get(cam_id) if isinstance(current.get(cam_id), dict) else {}
            current[cam_id] = {
                "name": name,
                "location": location,
                "resolution": resolution if "resolution" in payload else str(prev.get("resolution") or ""),
                "target_fps": target_fps if "target_fps" in payload else prev.get("target_fps"),
                "ip_label": ip_label if "ip_label" in payload else str(prev.get("ip_label") or ""),
                "note": note if "note" in payload else str(prev.get("note") or ""),
            }
            self.camera_locations_file.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.camera_locations_file.with_suffix(".tmp")
            fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(current, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
            os.replace(tmp_path, self.camera_locations_file)
            os.chmod(self.camera_locations_file, 0o600)
        return {"status": "ok", "camera_id": cam_id, **current[cam_id], "locations": current}

    # 미니PC 및 Jetson(A~D) 장비 제원값을 릴리스 교체와 무관하게 영구 저장·조회한다.
    def _load_hardware_specs(self):
        with self._hardware_lock:
            if not self.hardware_specs_file.is_file():
                return {}
            try:
                raw = json.loads(self.hardware_specs_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return {}
            if not isinstance(raw, dict):
                return {}
            cleaned = {}
            for dev_id, entry in raw.items():
                if not isinstance(dev_id, str) or not DEVICE_ID_RE.fullmatch(dev_id) or not isinstance(entry, dict):
                    continue
                cleaned[dev_id] = {
                    "name": str(entry.get("name") or "").strip()[:64],
                    "device_type": str(entry.get("device_type") or "").strip()[:32],
                    "model": str(entry.get("model") or "").strip()[:64],
                    "ip": str(entry.get("ip") or "").strip()[:64],
                    "cpu_ram": str(entry.get("cpu_ram") or "").strip()[:64],
                    "storage": str(entry.get("storage") or "").strip()[:64],
                    "location": str(entry.get("location") or "").strip()[:96],
                    "note": str(entry.get("note") or "").strip()[:128],
                }
            return cleaned

    def _save_hardware_spec(self, environ):
        raw_len = str(environ.get("CONTENT_LENGTH") or "0").strip()
        if not re.fullmatch(r"[0-9]{1,5}", raw_len):
            raise APIError(400, "INVALID_REQUEST")
        length = int(raw_len)
        if length <= 0 or length > 4096:
            raise APIError(400, "INVALID_REQUEST")
        wsgi_input = environ.get("wsgi.input")
        raw = wsgi_input.read(length) if hasattr(wsgi_input, "read") else b""
        try:
            payload = parse_json(raw)
        except ValueError:
            raise APIError(400, "INVALID_REQUEST") from None
        if not isinstance(payload, dict):
            raise APIError(400, "INVALID_REQUEST")
        dev_id = str(payload.get("device_id") or "").strip()
        if not DEVICE_ID_RE.fullmatch(dev_id):
            raise APIError(400, "INVALID_REQUEST")
        limits = {
            "name": 64,
            "device_type": 32,
            "model": 64,
            "ip": 64,
            "cpu_ram": 64,
            "storage": 64,
            "location": 96,
            "note": 128,
        }
        entry = {}
        for field, max_len in limits.items():
            val = str(payload.get(field) or "").strip()
            if len(val) > max_len or any(ord(ch) < 32 for ch in val):
                raise APIError(400, "INVALID_REQUEST")
            entry[field] = val
        with self._hardware_lock:
            current = {}
            if self.hardware_specs_file.is_file():
                try:
                    loaded = json.loads(self.hardware_specs_file.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        current = dict(loaded)
                except (OSError, ValueError):
                    current = {}
            current[dev_id] = entry
            self.hardware_specs_file.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.hardware_specs_file.with_suffix(".tmp")
            fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(current, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
            os.replace(tmp_path, self.hardware_specs_file)
            os.chmod(self.hardware_specs_file, 0o600)
        return {"status": "ok", "device_id": dev_id, **entry, "devices": current}

    @staticmethod
    def _validate_zones_list(zones):
        """단독 미니PC 구역 저장 및 Jetson 클러스터 전달 전 다각형·인파 임계값을 검증한다."""
        if not isinstance(zones, list) or len(zones) > 16:
            raise APIError(400, "INVALID_REQUEST")
        cleaned, seen = [], set()
        for raw in zones:
            if not isinstance(raw, dict):
                raise APIError(400, "INVALID_REQUEST")
            zid = str(raw.get("id") or "").strip()
            if not CAMERA_ID_RE.fullmatch(zid) or zid in seen:
                raise APIError(400, "INVALID_REQUEST")
            seen.add(zid)
            name = str(raw.get("name") or zid).strip()[:64]
            if not name or any(ord(ch) < 32 for ch in name):
                raise APIError(400, "INVALID_REQUEST")
            mode = str(raw.get("mode") or "danger").strip()
            if mode not in {"danger", "object_watch", "crowd_count"}:
                raise APIError(400, "INVALID_REQUEST")
            fw = raw.get("frame_width", 1920)
            fh = raw.get("frame_height", 1080)
            if (
                type(fw) not in (int, float)
                or type(fh) not in (int, float)
                or not math.isfinite(float(fw))
                or not math.isfinite(float(fh))
                or not 64 <= float(fw) <= 7680
                or not 64 <= float(fh) <= 4320
            ):
                raise APIError(400, "INVALID_REQUEST")
            fw_i, fh_i = int(round(float(fw))), int(round(float(fh)))
            poly = raw.get("polygon")
            if not isinstance(poly, list) or not 3 <= len(poly) <= 32:
                raise APIError(400, "INVALID_REQUEST")
            pts = []
            for pt in poly:
                if not isinstance(pt, (list, tuple)) or len(pt) != 2:
                    raise APIError(400, "INVALID_REQUEST")
                px, py = pt[0], pt[1]
                if (
                    type(px) not in (int, float)
                    or type(py) not in (int, float)
                    or not math.isfinite(float(px))
                    or not math.isfinite(float(py))
                ):
                    raise APIError(400, "INVALID_REQUEST")
                pts.append([
                    int(round(max(0.0, min(float(fw_i), float(px))))),
                    int(round(max(0.0, min(float(fh_i), float(py))))),
                ])
            entry = {
                "id": zid,
                "name": name,
                "type": "polygon",
                "mode": mode,
                "polygon": pts,
                "frame_width": fw_i,
                "frame_height": fh_i,
            }
            if mode == "object_watch":
                raw_w = raw.get("watch_classes", ["person"])
                if not isinstance(raw_w, list) or not 1 <= len(raw_w) <= 16:
                    raise APIError(400, "INVALID_REQUEST")
                watch_classes = []
                for item in raw_w:
                    cls = str(item).strip().lower()
                    if not isinstance(item, str) or not ZONE_CLASS_RE.fullmatch(cls):
                        raise APIError(400, "INVALID_REQUEST")
                    if cls not in watch_classes:
                        watch_classes.append(cls)
                entry["watch_classes"] = watch_classes
            elif mode == "crowd_count":
                raw_c = raw.get("count_classes", ["person"])
                if not isinstance(raw_c, list) or not 1 <= len(raw_c) <= 16:
                    raise APIError(400, "INVALID_REQUEST")
                thr = raw.get("count_threshold", 5)
                if type(thr) is not int or not 1 <= thr <= 500:
                    raise APIError(400, "INVALID_REQUEST")
                count_classes = []
                for item in raw_c:
                    cls = str(item).strip().lower()
                    if not isinstance(item, str) or not ZONE_CLASS_RE.fullmatch(cls):
                        raise APIError(400, "INVALID_REQUEST")
                    if cls not in count_classes:
                        count_classes.append(cls)
                entry["count_classes"] = count_classes
                entry["count_threshold"] = thr
            cd = raw.get("alert_cooldown", 30.0)
            if type(cd) not in (int, float) or not math.isfinite(float(cd)) or not 1.0 <= float(cd) <= 3600.0:
                raise APIError(400, "INVALID_REQUEST")
            entry["alert_cooldown"] = round(float(cd), 2)
            cleaned.append(entry)
        return cleaned

    def _load_local_zones(self):
        with self._zones_lock:
            if not self.camera_zones_file.is_file():
                return {}
            try:
                raw = json.loads(self.camera_zones_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return {}
            cameras = raw.get("cameras") if isinstance(raw, dict) else None
            return dict(cameras) if isinstance(cameras, dict) else {}

    def _save_local_zones(self, camera_id, zones, version=None, *, pending_cluster_sync=False):
        with self._zones_lock:
            current = {}
            if self.camera_zones_file.is_file():
                try:
                    loaded = json.loads(self.camera_zones_file.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict) and isinstance(loaded.get("cameras"), dict):
                        current = dict(loaded["cameras"])
                except (OSError, ValueError):
                    current = {}
            prev = current.get(camera_id) if isinstance(current.get(camera_id), dict) else {}
            next_ver = int(version) if version is not None else int(prev.get("version") or 0) + 1
            entry = {"zones": zones, "version": next_ver, "updated_at": timestamp()}
            if pending_cluster_sync:
                # 클러스터 쓰기 실패로 로컬에만 반영된 변경은 후속 조회에서 구버전 원격 값이 조용히 덮어쓰지 못하게 표식한다.
                entry["pending_cluster_sync"] = True
            current[camera_id] = entry
            self.camera_zones_file.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.camera_zones_file.with_suffix(".tmp")
            fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump({"cameras": current}, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
            os.replace(tmp_path, self.camera_zones_file)
            os.chmod(self.camera_zones_file, 0o600)
            return entry

    def _read_merged_zones(self):
        local = self._load_local_zones()
        cluster_synced = False
        merged = dict(local)
        if self.nodes is not None:
            remote, ok = self.nodes.read_zones()
            if ok and isinstance(remote, dict) and isinstance(remote.get("cameras"), dict):
                cluster_synced = True
                for cam_id, r_entry in remote["cameras"].items():
                    if isinstance(r_entry, dict) and isinstance(r_entry.get("zones"), list):
                        local_entry = merged.get(cam_id)
                        remote_ver = int(r_entry.get("version") or 0)
                        if isinstance(local_entry, dict) and local_entry.get("pending_cluster_sync"):
                            # 미동기화 로컬 편집은 원격 버전이 실제로 더 높아진 경우에만 양보해 스플릿 브레인 유실을 막는다.
                            local_ver = int(local_entry.get("version") or 0)
                            if remote_ver > local_ver:
                                merged[cam_id] = r_entry
                            else:
                                cluster_synced = False
                        elif remote_ver > 0 or cam_id not in merged:
                            merged[cam_id] = r_entry
        return merged, cluster_synced

    def _authorize_zone_request(self, method, environ):
        """구역 조회는 reader/운영자 토큰을 허용하고, 클러스터 전역 구역 쓰기는 운영자 권한으로 제한한다."""
        authorization = environ.get("HTTP_AUTHORIZATION", "").encode("utf-8")
        if len(authorization) > 263:
            raise APIError(401, "UNAUTHORIZED")
        operator_auth = getattr(self.automatic, "authorization", None)
        has_operator_role = isinstance(operator_auth, (bytes, bytearray))
        is_reader = hmac.compare_digest(authorization, self.authorization)
        is_operator = has_operator_role and hmac.compare_digest(authorization, operator_auth)
        if method == "GET":
            if not (is_reader or is_operator):
                raise APIError(401, "UNAUTHORIZED")
            return
        if method == "POST":
            if has_operator_role:
                # 자동 모드 운영자 토큰이 분리된 배포에서는 운영자 토큰 또는 신뢰 관제PC CIDR(operator_auto)만 쓰기를 허용한다.
                if is_operator or (is_reader and self._operator_auto_allowed(environ)):
                    return
                raise APIError(401, "UNAUTHORIZED")
            if not is_reader:
                raise APIError(401, "UNAUTHORIZED")
            return
        if not (is_reader or is_operator):
            raise APIError(401, "UNAUTHORIZED")

    def _handle_camera_zones(self, camera_id, method, environ):
        if environ.get("HTTP_SEC_FETCH_SITE") not in (None, "same-origin", "none"):
            raise APIError(400, "INVALID_REQUEST")
        if method == "GET":
            merged, cluster_synced = self._read_merged_zones()
            entry = merged.get(camera_id) if isinstance(merged.get(camera_id), dict) else {}
            return {
                "camera_id": camera_id,
                "zones": list(entry.get("zones") or []),
                "version": int(entry.get("version") or 0),
                "updated_at": entry.get("updated_at"),
                "cluster_synced": cluster_synced,
            }
        if method == "POST":
            raw_len = str(environ.get("CONTENT_LENGTH") or "0").strip()
            if not re.fullmatch(r"[0-9]{1,6}", raw_len):
                raise APIError(400, "INVALID_REQUEST")
            length = int(raw_len)
            if length <= 0 or length > 65536:
                raise APIError(413 if length > 65536 else 400, "INVALID_REQUEST")
            wsgi_input = environ.get("wsgi.input")
            raw = wsgi_input.read(length) if hasattr(wsgi_input, "read") else b""
            try:
                payload = parse_json(raw)
            except ValueError:
                raise APIError(400, "INVALID_REQUEST") from None
            if not isinstance(payload, dict) or "zones" not in payload:
                raise APIError(400, "INVALID_REQUEST")
            cleaned = self._validate_zones_list(payload["zones"])
            cluster_synced = False
            cluster_version = None
            cluster_error = None
            if self.automatic is not None:
                ok, resp = self.automatic.write_zones(camera_id, cleaned)
                if ok and isinstance(resp, dict):
                    cluster_synced = True
                    cluster_version = resp.get("version")
                    if self.nodes is not None and hasattr(self.nodes, "_zones_backoff_until"):
                        self.nodes._zones_backoff_until = 0.0
                else:
                    cluster_error = str(resp)
            saved = self._save_local_zones(
                camera_id,
                cleaned,
                version=cluster_version,
                pending_cluster_sync=bool(self.automatic is not None and not cluster_synced),
            )
            return {
                "status": "ok",
                "camera_id": camera_id,
                "zones": saved["zones"],
                "version": saved["version"],
                "updated_at": saved["updated_at"],
                "cluster_synced": cluster_synced,
                **({"pending_cluster_sync": True} if saved.get("pending_cluster_sync") else {}),
                **({"cluster_sync_note": cluster_error} if cluster_error else {}),
            }
        raise APIError(405, "METHOD_NOT_ALLOWED")

    def _handle_sensor_readings(self, environ, method, query):
        """단독 미니PC의 센서 수신(POST)·조회(GET)를 기존 Public API 계약과 동일하게 처리한다."""
        if environ.get("HTTP_SEC_FETCH_SITE") not in (None, "same-origin", "none"):
            raise APIError(400, "INVALID_REQUEST")
        if method == "GET":
            params = parse_qs(query, keep_blank_values=False)
            allowed = {"limit", "offset", "device_id", "table"}
            if not set(params).issubset(allowed) or any(len(v) != 1 for v in params.values()):
                raise APIError(400, "INVALID_REQUEST")
            try:
                limit = int(params["limit"][0]) if "limit" in params else 50
                offset = int(params["offset"][0]) if "offset" in params else 0
            except ValueError:
                raise APIError(400, "INVALID_REQUEST") from None
            if not 1 <= limit <= 500 or not 0 <= offset <= 50000:
                raise APIError(400, "INVALID_REQUEST")
            device_id = params["device_id"][0].strip() if "device_id" in params else None
            table = params["table"][0].strip() if "table" in params else None
            if (device_id and len(device_id) > 128) or (table and len(table) > 64):
                raise APIError(400, "INVALID_REQUEST")
            return self.sensor_store.query(limit=limit, offset=offset, device_id=device_id, table=table)
        if method == "POST":
            if query:
                raise APIError(400, "INVALID_REQUEST")
            raw_len = str(environ.get("CONTENT_LENGTH") or "0").strip()
            if not re.fullmatch(r"[0-9]{1,6}", raw_len):
                raise APIError(400, "INVALID_REQUEST")
            length = int(raw_len)
            if length <= 0 or length > MAX_SENSOR_BODY_BYTES:
                raise APIError(413 if length > MAX_SENSOR_BODY_BYTES else 400, "INVALID_REQUEST")
            wsgi_input = environ.get("wsgi.input")
            raw = wsgi_input.read(length) if hasattr(wsgi_input, "read") else b""
            try:
                payload = parse_json(raw)
            except ValueError:
                raise APIError(400, "INVALID_REQUEST") from None
            if not isinstance(payload, dict):
                raise APIError(400, "INVALID_REQUEST")
            try:
                return self.sensor_store.record(payload)
            except ValueError:
                raise APIError(400, "INVALID_REQUEST") from None
        raise APIError(405, "METHOD_NOT_ALLOWED")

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

    def __call__(self, environ, start_response):
        status, content_type = 200, "application/json"
        edge_passthrough = False
        try:
            path, query = environ.get("PATH_INFO", ""), environ.get("QUERY_STRING", "")
            if len(path) > 512:
                raise APIError(400, "INVALID_REQUEST")
            # 화면 껍데기만 공개한다. 실제 사건/이미지는 기존 인증을 반드시 거친다.
            if path == MODE_PATH:
                if self.automatic is None:
                    raise APIError(503, "MODE_NOT_CONFIGURED")
                result = self.automatic.request(environ, allow_trusted=self._operator_auto_allowed(environ))
            elif self.edge_gateway is None and ZONE_CAMERA_RE.fullmatch(path):
                # 현장 단독 모드에서는 .176 게이트웨이 없이 미니PC 로컬 저장 + 4폴 Jetson etcd 동기화로 /zone-api를 처리한다.
                method = environ.get("REQUEST_METHOD", "")
                self._authorize_zone_request(method, environ)
                if query:
                    raise APIError(400, "INVALID_REQUEST")
                cam_id = ZONE_CAMERA_RE.fullmatch(path)[1]
                result = self._handle_camera_zones(cam_id, method, environ)
            elif is_edge_gateway_path(path):
                if self.edge_gateway is None:
                    raise APIError(503, "EDGE_GATEWAY_NOT_CONFIGURED")
                try:
                    status, content_type, result = self.edge_gateway.request(environ)
                    edge_passthrough = True
                except PermissionError:
                    raise APIError(401, "UNAUTHORIZED") from None
                except LookupError:
                    raise APIError(405, "METHOD_NOT_ALLOWED") from None
                except OverflowError as exc:
                    if "PAYLOAD" in str(exc):
                        raise APIError(413, "PAYLOAD_TOO_LARGE") from None
                    raise APIError(503, "QUERY_BUDGET_EXCEEDED") from None
                except ValueError:
                    raise APIError(400, "INVALID_REQUEST") from None
                except OSError:
                    raise APIError(503, "EDGE_GATEWAY_UNAVAILABLE") from None
            elif path == "/console" and self.console and environ.get("REQUEST_METHOD") == "GET" and not query:
                html_bytes = self.console[0]
                if self.automatic and self._operator_auto_allowed(environ):
                    html_bytes = html_bytes.replace(b'<body class="archive-only"', b'<body class="archive-only" data-operator-auto="enabled"', 1)
                result, content_type = html_bytes, "text/html; charset=utf-8"
            elif path == AUTO_SESSION_PATH and environ.get("REQUEST_METHOD") == "GET" and not query:
                if not self._auto_session_allowed(environ):
                    raise APIError(403, "AUTO_SESSION_DISABLED")
                result = {
                    "success": True,
                    "token": self._reader_token,
                    "operator_auto": bool(self.automatic and self._operator_auto_allowed(environ)),
                }
            elif path in STATIC and environ.get("REQUEST_METHOD") == "GET" and not query:
                filename, content_type = STATIC[path]
                # 글꼴에만 별도 상한을 적용하고 기존 릴리스 경로·JSON 제한은 유지한다.
                limit = 3 * 1024 * 1024 if path == "/fonts/PretendardVariable.woff2" else receive.MAX_JSON
                result = receive.read_file(self.asset_dir / filename, limit)
            elif path == SENSOR_READINGS_PATH:
                authorization = environ.get("HTTP_AUTHORIZATION", "").encode("utf-8")
                if len(authorization) > 263:
                    raise APIError(401, "UNAUTHORIZED")
                method = environ.get("REQUEST_METHOD", "")
                reader_ok = hmac.compare_digest(authorization, self.authorization)
                writer_ok = (
                    self.sensor_write_authorization is not None
                    and hmac.compare_digest(authorization, self.sensor_write_authorization)
                )
                if not (reader_ok or writer_ok):
                    raise APIError(401, "UNAUTHORIZED")
                if method == "POST" and self.sensor_write_authorization is not None and not writer_ok:
                    raise APIError(403, "FORBIDDEN")
                result = self._handle_sensor_readings(environ, method, query)
            else:
                authorization = environ.get("HTTP_AUTHORIZATION", "").encode("utf-8")
                if len(authorization) > 263 or not hmac.compare_digest(authorization, self.authorization):
                    raise APIError(401, "UNAUTHORIZED")
                method = environ.get("REQUEST_METHOD", "")
                if path == CAMERA_LOCATIONS_PATH:
                    if query or environ.get("HTTP_SEC_FETCH_SITE") not in (None, "same-origin", "none"):
                        raise APIError(400, "INVALID_REQUEST")
                    if method == "GET":
                        result = {"locations": self._load_camera_locations()}
                    elif method == "POST":
                        result = self._save_camera_location(environ)
                    else:
                        raise APIError(405, "METHOD_NOT_ALLOWED")
                elif path == HARDWARE_SPECS_PATH:
                    if query or environ.get("HTTP_SEC_FETCH_SITE") not in (None, "same-origin", "none"):
                        raise APIError(400, "INVALID_REQUEST")
                    if method == "GET":
                        result = {"devices": self._load_hardware_specs()}
                    elif method == "POST":
                        result = self._save_hardware_spec(environ)
                    else:
                        raise APIError(405, "METHOD_NOT_ALLOWED")
                elif method != "GET":
                    raise APIError(405, "METHOD_NOT_ALLOWED")
                else:
                    live_preview = LIVE_PREVIEW_RE.fullmatch(path)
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
                    elif path == ARCHIVE_INFLOW_PATH:
                        if environ.get("HTTP_SEC_FETCH_SITE") not in (None, "same-origin", "none"):
                            raise APIError(400, "INVALID_REQUEST")
                        result = inflow_page(self.root, query)
                    elif path == STORAGE_HEALTH_PATH:
                        if query or environ.get("HTTP_SEC_FETCH_SITE") not in (None, "same-origin", "none"):
                            raise APIError(400, "INVALID_REQUEST")
                        result = storage_health(self.root, self.asset_dir)
                    elif path == LIVE_DETECTIONS_PATH:
                        if query or environ.get("HTTP_SEC_FETCH_SITE") not in (None, "same-origin", "none"):
                            raise APIError(400, "INVALID_REQUEST")
                        if self.nodes is None:
                            result = {"cameras": {}, "supported": False, "queried_at": timestamp()}
                        else:
                            result = self.nodes.read_detections()
                    elif path == LIVE_ZONES_PATH:
                        if query or environ.get("HTTP_SEC_FETCH_SITE") not in (None, "same-origin", "none"):
                            raise APIError(400, "INVALID_REQUEST")
                        merged, cluster_synced = self._read_merged_zones()
                        result = {
                            "cameras": merged,
                            "cluster_synced": cluster_synced,
                            "queried_at": timestamp(),
                        }
                    elif path == LIVE_CAMERAS_PATH or live_preview:
                        if query or environ.get("HTTP_SEC_FETCH_SITE") not in (None, "same-origin", "none"):
                            raise APIError(400, "INVALID_REQUEST")
                        if self.live is None:
                            raise APIError(503, "LIVE_NOT_CONFIGURED")
                        if path == LIVE_CAMERAS_PATH:
                            result = self.live.list_cameras()
                            saved_locs = self._load_camera_locations()
                            if saved_locs and isinstance(result.get("cameras"), list):
                                merged = []
                                for cam in result["cameras"]:
                                    item = dict(cam)
                                    override = saved_locs.get(str(item.get("camera_id") or ""))
                                    if override:
                                        if override.get("name"):
                                            item["name"] = override["name"]
                                        item["location"] = override.get("location", "")
                                        for spec_key in ("resolution", "target_fps", "ip_label", "note"):
                                            if override.get(spec_key) not in (None, ""):
                                                item[spec_key] = override[spec_key]
                                    else:
                                        item.setdefault("location", "")
                                    merged.append(item)
                                result = {**result, "cameras": merged}
                        else:
                            try:
                                result = self.live.read_inference_preview(live_preview[1])
                            except KeyError:
                                raise APIError(404, "NOT_FOUND") from None
                            except Exception:
                                raise APIError(503, "LIVE_PREVIEW_UNAVAILABLE") from None
                    else:
                        result, content_type = self.query(path, query)
            body = result if isinstance(result, bytes) else json.dumps(result, ensure_ascii=True, allow_nan=False).encode()
            max_response = MAX_UPSTREAM_RESPONSE if edge_passthrough else receive.MAX_BATCH
            if len(body) > max_response:
                edge_passthrough = False
                raise APIError(503, "QUERY_BUDGET_EXCEEDED")
        except APIError as error:
            edge_passthrough = False
            status, code = error.status, error.code
        except BlockingIOError:
            edge_passthrough = False
            status, code = 503, "STORAGE_UNAVAILABLE"
        except (ValueError, KeyError, TypeError, OverflowError, RecursionError):
            edge_passthrough = False
            status, code = 409, "ARCHIVE_INCONSISTENT"
        except OSError:
            edge_passthrough = False
            status, code = 503, "STORAGE_UNAVAILABLE"
        except Exception:
            edge_passthrough = False
            status, code = 500, "INTERNAL_ERROR"
        if status != 200 and not edge_passthrough:
            content_type = "application/json"
            body = json.dumps({"success": False, "error": {"code": code, "message": HTTPStatus(status).phrase}}).encode()
        frame_options = "DENY"
        # 정적 파비콘은 동일 출처 아이콘만 허용하고 보관 이미지는 인증 fetch 후 생성한 blob URL만 표시한다.
        policy = "default-src 'none'; script-src 'self'; style-src 'self'; font-src 'self'; img-src 'self' blob:; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'"
        if status == 200 and self.console and path == "/console":
            # 관제 껍데기는 외부 API에 접속하지 않고 같은 출처의 보관·라이브·시스템 경로와 검증된 blob 이미지만 표시한다.
            policy = (f"default-src 'none'; script-src 'self' 'sha256-{self.console[1]}'; "
                      "style-src 'self' 'unsafe-inline'; font-src 'self'; img-src 'self' blob:; frame-src 'self'; connect-src 'self'; "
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


class ThreadingWSGIServer(ThreadingMixIn, WSGIServer):
    """브라우저 유휴 선연결이나 노드 조회 대기가 다른 요청을 막지 않도록 상한 스레드로 동시 처리한다."""

    daemon_threads = True
    request_queue_size = 32
    max_concurrent_requests = 32

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._slots = threading.BoundedSemaphore(self.max_concurrent_requests)

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._slots.release()

    def process_request(self, request, client_address):
        if not self._slots.acquire(timeout=2):
            self.close_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self._slots.release()
            raise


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
    parser.add_argument("--live-config", type=Path, help="4채널 실시간 라이브 및 추론 프리뷰 읽기 설정")
    parser.add_argument("--edge-gateway-config", type=Path, help="페어링된 Jetson 운영 게이트웨이 프록시 설정")
    args = parser.parse_args()
    try:
        env = load_env_file(args.env_file) if args.env_file is not None else {}
        root = args.root or (Path(env["ARCHIVE_ROOT"]) if "ARCHIVE_ROOT" in env else None)
        port = args.port if args.port is not None else int(env.get("ARCHIVE_PORT", "8088"))
        console_file = args.console_file or (Path(env["ARCHIVE_CONSOLE_FILE"]) if "ARCHIVE_CONSOLE_FILE" in env else None)
        automatic_config = args.automatic_config or (Path(env["ARCHIVE_AUTOMATIC_CONFIG"]) if "ARCHIVE_AUTOMATIC_CONFIG" in env else None)
        nodes_config = args.nodes_config or (Path(env["ARCHIVE_NODES_CONFIG"]) if "ARCHIVE_NODES_CONFIG" in env else None)
        live_config = args.live_config or (Path(env["ARCHIVE_LIVE_CONFIG"]) if "ARCHIVE_LIVE_CONFIG" in env else None)
        edge_gateway_config = args.edge_gateway_config or (
            Path(env["ARCHIVE_EDGE_GATEWAY_CONFIG"]) if "ARCHIVE_EDGE_GATEWAY_CONFIG" in env else None
        )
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
        sensor_write_token = (
            _read_cli_token_file(Path(env["ARCHIVE_SENSOR_WRITE_TOKEN_FILE"]))
            if "ARCHIVE_SENSOR_WRITE_TOKEN_FILE" in env
            else None
        )
        sensor_max_bytes = int(env["ARCHIVE_SENSOR_MAX_BYTES"]) if "ARCHIVE_SENSOR_MAX_BYTES" in env else None
        sensor_backup_count = int(env["ARCHIVE_SENSOR_BACKUP_COUNT"]) if "ARCHIVE_SENSOR_BACKUP_COUNT" in env else None
        sensor_retention_days = int(env["ARCHIVE_SENSOR_RETENTION_DAYS"]) if "ARCHIVE_SENSOR_RETENTION_DAYS" in env else None
    except (OSError, ValueError, UnicodeDecodeError):
        parser.error("private owned token/env file, archive root, and unprivileged port required")
    app = ArchiveAPI(
        root,
        token,
        console_file,
        automatic_config,
        nodes_config,
        live_config,
        edge_gateway_config,
        env.get("ARCHIVE_AUTO_SESSION_CIDRS"),
        env.get("ARCHIVE_CAMERA_LOCATIONS_FILE"),
        env.get("ARCHIVE_OPERATOR_AUTO_CIDRS"),
        env.get("ARCHIVE_SENSOR_LOG_FILE"),
        env.get("ARCHIVE_SENSOR_DEVICE_MAP"),
        sensor_write_token,
        sensor_max_bytes,
        sensor_backup_count,
        sensor_retention_days,
    )
    index_interval = float(env.get("ARCHIVE_INDEX_INTERVAL", "15"))
    stop_indexer, indexer = start_background_indexer(root, interval=index_interval)
    try:
        # 루프백 바인딩은 유지하고 동시 요청은 상한 스레드 서버로 처리하며, LAN 노출은 앞단 TLS 리버스 프록시가 담당한다.
        with make_server(
            "127.0.0.1", port, app, server_class=ThreadingWSGIServer, handler_class=LocalHandler
        ) as server:
            server.serve_forever()
    finally:
        stop_indexer.set()
        if indexer is not None:
            indexer.join(timeout=2)


if __name__ == "__main__":
    main()
