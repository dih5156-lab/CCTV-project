#!/usr/bin/env python3
"""기존 JSONL과 참조 이미지를 미니PC에 저장하고 확인된 커서만 이동한다."""

from __future__ import annotations

import argparse
import base64
import fcntl
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import sqlite3
import stat
import subprocess
import tempfile
import threading
import time
import uuid
from contextlib import closing
from datetime import datetime, timedelta
from functools import partial
from pathlib import Path

MAX_BATCH = 2 * 1024 * 1024
MAX_LOG = 256 * 1024
MIN_FREE = 2 * 1024**3
IMAGE_KEYS = {"snapshot_path", "crop_path", "image_path", "snapshot_url", "image_url"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sync_dir(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def write_json(path, value):
    # 전원/프로세스 중단 때 기존 커서나 ACK를 반쪽 JSON으로 덮지 않는다.
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=".write-")
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write((json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode())
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        sync_dir(path.parent)
    finally:
        Path(temporary).unlink(missing_ok=True)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def plain_open(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    if not stat.S_ISREG(os.fstat(descriptor).st_mode):
        os.close(descriptor)
        raise ValueError("source must be a regular file")
    return os.fdopen(descriptor, "rb")


def marker(stream, offset):
    info = os.fstat(stream.fileno())
    stream.seek(0)
    prefix = stream.read(min(64, info.st_size))
    stream.seek(max(0, offset - 128))
    anchor = stream.read(min(offset, 128))
    return {"offset": offset, "inode": info.st_ino, "device": info.st_dev,
            "prefix": prefix.hex(), "anchor": anchor.hex()}


def matches(stream, cursor):
    info = os.fstat(stream.fileno())
    if info.st_size < cursor["offset"]:
        return False
    stream.seek(0)
    if stream.read(len(bytes.fromhex(cursor["prefix"]))).hex() != cursor["prefix"]:
        return False
    stream.seek(max(0, cursor["offset"] - 128))
    if stream.read(min(cursor["offset"], 128)).hex() != cursor["anchor"]:
        return False
    return bool(cursor["prefix"]) or (info.st_ino, info.st_dev) == (cursor["inode"], cursor["device"])


def initial_cursor(path, tail=False):
    with plain_open(path) as stream:
        size = os.fstat(stream.fileno()).st_size
        stream.seek(max(0, size - MAX_LOG))
        data = stream.read(MAX_LOG)
        end = data.rfind(b"\n") + 1
        if size and not end:
            raise ValueError("no complete JSONL line within initialization limit")
        offset = max(0, size - MAX_LOG) + end
        if tail and end:
            previous = data.rfind(b"\n", 0, end - 1)
            if size > MAX_LOG and previous < 0:
                raise ValueError("last JSONL line exceeds initialization boundary")
            offset = max(0, size - MAX_LOG) + previous + 1
        return marker(stream, offset)


def read_increment(path, cursor, max_lines=200):
    # 기존 copytruncate/.1~.5 로테이션도 앵커로 찾으며, 누락은 성공으로 건너뛰지 않는다.
    candidates = [path] + [Path(str(path) + f".{i}") for i in range(1, 6)]
    for index, candidate in enumerate(candidates):
        if not candidate.exists():
            continue
        with plain_open(candidate) as stream:
            if not matches(stream, cursor):
                continue
            stream.seek(cursor["offset"])
            raw = stream.read(MAX_LOG)
            lines = raw.splitlines(keepends=True)
            complete = []
            for line in lines[:max_lines]:
                if not line.endswith(b"\n"):
                    break
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError("JSONL record must be an object")
                complete.append(line)
            data = b"".join(complete)
            if raw and not data and len(raw) >= MAX_LOG:
                raise ValueError("JSONL line exceeds bounded read limit")
            offset = cursor["offset"] + len(data)
            stream.seek(cursor["offset"])
            if stream.read(len(data)) != data or not matches(stream, cursor):
                raise ValueError("source changed while collecting")
            following = marker(stream, offset)
            if not matches(stream, following):
                raise ValueError("source changed while collecting")
            if index and offset == os.fstat(stream.fileno()).st_size:
                # 남은 회전본을 오래된 순서대로 읽은 뒤 현재 파일로 이동한다.
                next_path = candidates[index - 1]
                with plain_open(next_path) as next_stream:
                    following = marker(next_stream, 0)
            return data, following
    raise ValueError(f"source cursor missing after rotation: {path.name}")


def read_appearances(path, cursor=None, *, latest=False, max_rows=100):
    # 기존 writer/스키마는 건드리지 않고 PK 증분만 짧은 읽기 전용 연결로 가져온다.
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("appearance database must be a regular file")
    identity = {"inode": info.st_ino, "device": info.st_dev}
    if cursor is not None and any(cursor[key] != value for key, value in identity.items()):
        raise ValueError("appearance database identity changed")
    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=0.1)
    try:
        deadline = time.monotonic() + 0.1
        connection.set_progress_handler(lambda: time.monotonic() > deadline, 1000)
        connection.execute("PRAGMA query_only=ON")
        connection.row_factory = sqlite3.Row
        highest = connection.execute("SELECT id FROM appearance_log ORDER BY id DESC LIMIT 1").fetchone()
        maximum = int(highest["id"]) if highest else 0
        if cursor is None:
            result = {**identity, "last_id": max(0, maximum - 1) if latest else maximum}
        else:
            if maximum < cursor["last_id"]:
                raise ValueError("appearance database cursor regressed")
            rows = connection.execute(
                "SELECT * FROM appearance_log WHERE id > ? ORDER BY id LIMIT ?",
                (cursor["last_id"], max_rows),
            ).fetchall()
            data = b"".join((json.dumps({"source": "appearance_log", "payload": dict(row)},
                                      ensure_ascii=False, allow_nan=False) + "\n").encode() for row in rows)
            following = {**identity, "last_id": int(rows[-1]["id"]) if rows else cursor["last_id"]}
            result = data, following
    finally:
        connection.close()
    after = path.lstat()
    if (after.st_dev, after.st_ino) != (info.st_dev, info.st_ino):
        raise ValueError("appearance database changed during read")
    return result


def _default_direct_outbox(config):
    """설정에 direct_outbox가 명시되지 않았을 때 환경변수 또는 공용 control_plane_only.json 설정을 따른다."""
    if "direct_outbox" in config:
        return bool(config["direct_outbox"])
    env_val = os.environ.get("CCTV_DIRECT_MINIPC_STORAGE")
    if env_val is not None:
        return env_val == "1"
    flag_path = Path(__file__).resolve().parents[2] / "config" / "control_plane_only.json"
    if not flag_path.is_file():
        return False
    data = json.loads(flag_path.read_text(encoding="utf-8"))
    return isinstance(data, dict) and data.get("enabled") is True and data.get("direct_outbox", True) is True


def _direct_receipt(edge, event_id, body_hash):
    """etcd를 거치지 않고 활성 세션의 검출 사건을 미니PC로 직접 전송할 때 생성하는 결정적 영수증."""
    return {
        "stored": True,
        "event_id": event_id,
        "sha256": body_hash,
        "decision": "accepted",
        "reason": "direct_owner_storage",
        "delivery_mode": "direct_minipc",
        "camera_id": edge["camera_id"],
        "node_id": edge["node_id"],
        "assignment_id": edge["assignment_id"],
        "epoch": edge["epoch"],
        "session_id": edge["session_id"],
        "activation_id": edge["activation_id"],
        "event_sequence": edge["event_sequence"],
        "received_at": edge["captured_at"],
    }


def direct_owner_boundary(connection, scope):
    """중앙이 같은 실행을 확인한 후 기록된 로컬 발급 순번만 직송 경계로 쓴다."""
    row = connection.execute(
        "SELECT s.activation_id, c.response, s.sequence_floor, s.next_sequence FROM sessions s "
        "JOIN commands c ON c.command_id='direct-owner:'||s.session_id||':'||s.activation_id "
        "AND c.body=s.identity WHERE s.session_id=? AND json_extract(s.identity,'$.camera_id')=? "
        "AND json_extract(s.identity,'$.node_id')=?",
        (scope["session_id"], scope["camera_id"], scope["node_id"]),
    ).fetchone()
    if not row:
        return None, None
    if not isinstance(row[1], str) or not row[1].isascii() or not row[1].isdecimal():
        raise ValueError("invalid central ownership boundary")
    floor = int(row[1])
    if type(row[2]) is not int or not row[2] <= floor <= row[3]:
        raise ValueError("invalid central ownership boundary")
    return row[0], floor


def read_product_outbox(path, cursor=None, max_rows=100, *, scope, ledger=None,
                        direct_outbox=False, prioritize_recent=False):
    """유한 제품 세션의 수락된 사건만 원문·저장 영수증과 함께 읽는다."""
    if set(scope) != {"database", "node_id", "session_id", "camera_id"}:
        raise ValueError("product outbox scope requires database/node/session/camera")
    if any(not isinstance(value, str) or not value for value in scope.values()):
        raise ValueError("invalid product outbox scope")
    uuid.UUID(scope["session_id"])
    if type(max_rows) is not int or not 1 <= max_rows <= 100:
        raise ValueError("product batch rows must be within [1,100]")
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("product database must be a regular file")
    identity = {"inode": info.st_ino, "device": info.st_dev, "scope": scope}
    if cursor is not None and any(cursor.get(key) != value for key, value in identity.items()):
        raise ValueError("product database identity/scope changed")
    seen = dict(cursor["seen"]) if cursor is not None else {}
    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=0.1)
    try:
        deadline = time.monotonic() + 0.5
        connection.set_progress_handler(lambda: time.monotonic() > deadline, 1000)
        connection.execute("PRAGMA query_only=ON")
        connection.execute("BEGIN")
        if connection.execute("PRAGMA application_id").fetchone()[0] != 1162102613:
            raise ValueError("not an edge result context database")
        session_activation_id = None
        session_sequence_floor = None
        if direct_outbox:
            session_activation_id, session_sequence_floor = direct_owner_boundary(connection, scope)
        # 한 번에 한 페이지만 순회하고 고정 상한에 닿으면 처음으로 돌아가 늦게 확정된 행도 수집한다.
        position = (cursor or {}).get("after_rowid", 0)
        latest = connection.execute("SELECT coalesce(max(rowid),0) FROM node_outbox").fetchone()[0]
        ceiling = (cursor or {}).get("sweep_end", 0) or latest
        history_window = None
        # 최근 512행의 미보관 승인·직송 대상 사건을 먼저 찾되 다음 회차는 기존 순회로 복귀해 과거·지연 승인도 회수한다.
        if prioritize_recent and not (cursor or {}).get("history_due") and latest > min(position + 512, ceiling):
            if direct_outbox and session_activation_id is not None and session_sequence_floor is not None:
                candidates = connection.execute(
                    "SELECT rowid,event_id FROM node_outbox WHERE rowid>? AND rowid<=? "
                    "AND length(CAST(body AS BLOB))<=? AND json_extract(body,'$.kind')='event' "
                    "AND json_extract(body,'$.edge.session_id')=? AND json_extract(body,'$.edge.node_id')=? "
                    "AND json_extract(body,'$.edge.camera_id')=? "
                    "AND ((state='committed' AND length(CAST(receipt AS BLOB))<=? "
                    "AND json_extract(receipt,'$.decision')='accepted') "
                    "OR (state='pending' AND json_extract(body,'$.edge.activation_id')=? "
                    "AND typeof(json_extract(body,'$.edge.event_sequence'))='integer' "
                    "AND json_extract(body,'$.edge.event_sequence')>?)) ORDER BY rowid",
                    (latest - 512, latest, MAX_LOG, scope["session_id"], scope["node_id"], scope["camera_id"],
                     MAX_LOG, session_activation_id, session_sequence_floor))
            else:
                candidates = connection.execute(
                    "SELECT rowid,event_id FROM node_outbox WHERE rowid>? AND rowid<=? AND state='committed' "
                    "AND length(CAST(receipt AS BLOB))<=? AND length(CAST(body AS BLOB))<=? "
                    "AND json_extract(receipt,'$.decision')='accepted' AND json_extract(body,'$.kind')='event' "
                    "AND json_extract(body,'$.edge.session_id')=? AND json_extract(body,'$.edge.node_id')=? "
                    "AND json_extract(body,'$.edge.camera_id')=? ORDER BY rowid",
                    (latest - 512, latest, MAX_LOG, MAX_LOG,
                     scope["session_id"], scope["node_id"], scope["camera_id"]))
            for recent_row, event_id in candidates:
                archived = (ledger.execute("SELECT 1 FROM archived WHERE event_id=?", (event_id,)).fetchone()
                            if ledger is not None else event_id in seen)
                if not archived:
                    history_window = position, ceiling
                    position, ceiling = recent_row - 1, latest
                    break
        # 보관한 원본의 소실도 PK로 순환 검사한다. 미전송 원장은 읽기 전용이다.
        audit = (cursor or {}).get("audit_offset", 0)
        if ledger is None:
            keys = list(seen)
            audited = [(key, seen[key]) for key in keys[audit:audit + 64]]
            next_audit = audit + len(audited) if audit + len(audited) < len(keys) else 0
        else:
            page = ledger.execute("SELECT rowid,event_id,sha FROM archived WHERE rowid>? "
                                  "ORDER BY rowid LIMIT 64", (audit,)).fetchall()
            audited = [(key, sha) for _, key, sha in page]
            next_audit = page[-1][0] if len(page) == 64 else 0
            seen = {}
        allowed_audit_states = ("pending", "committed") if direct_outbox else ("committed",)
        for key, sha in audited:
            old = connection.execute("SELECT sha256,state FROM node_outbox WHERE event_id=?", (key,)).fetchone()
            if old is None:
                raise ValueError("previously archived product event missing")
            if old[0] != sha or old[1] not in allowed_audit_states:
                raise ValueError("previously archived product event changed")
        state_clause = "state IN ('pending','committed')" if direct_outbox else "state='committed'"
        rows = connection.execute(
            "SELECT rowid,event_id,sha256,state,"
            f"CASE WHEN {state_clause} AND length(CAST(body AS BLOB))<=? THEN body END,"
            "CASE WHEN state='committed' AND length(CAST(receipt AS BLOB))<=? THEN receipt END "
            "FROM node_outbox WHERE rowid>? AND rowid<=? ORDER BY rowid LIMIT 512",
            (MAX_LOG, MAX_LOG, position, ceiling))
        data, output_bytes, read_bytes = [], 0, 0
        for rowid, event_id, body_hash, state, body, receipt_text in rows:
            previous_hash = seen.get(event_id)
            if ledger is not None and state in allowed_audit_states:
                old = ledger.execute("SELECT sha FROM archived WHERE event_id=?", (event_id,)).fetchone()
                previous_hash = old[0] if old else None
            if state not in allowed_audit_states:
                if previous_hash is not None:
                    raise ValueError("previously archived product event changed")
                position = rowid
                continue
            if body is None or (state == "committed" and receipt_text is None):
                raise ValueError("missing or oversized product record")
            read_bytes += len(body.encode()) + (len(receipt_text.encode()) if receipt_text else 0)
            if read_bytes > 8 * 1024 * 1024:
                break
            payload = json.loads(body)
            if not isinstance(payload, dict) or digest(body.encode()) != body_hash:
                raise ValueError("product receipt/body mismatch")
            edge, event = payload.get("edge"), payload.get("event")
            if (set(payload) != {"kind", "event", "edge"} or not isinstance(edge, dict)
                    or not isinstance(event, dict) or event.get("event_id") != event_id
                    or event.get("camera_id") != edge.get("camera_id")):
                raise ValueError("product envelope identity mismatch")
            if state == "committed":
                receipt = json.loads(receipt_text or "null")
                if (not isinstance(receipt, dict)
                        or receipt.get("stored") is not True
                        or receipt.get("event_id") != event_id or receipt.get("sha256") != body_hash
                        or receipt.get("decision") not in {"accepted", "observed", "rejected"}):
                    raise ValueError("product receipt/body mismatch")
                eligible = (all(edge.get(key) == scope[key] for key in ("node_id", "session_id", "camera_id"))
                            and payload["kind"] == "event" and receipt["decision"] == "accepted")
                if eligible and receipt.get("reason") == "direct_owner_storage" and previous_hash is None:
                    # 구버전의 로컬 직송 영수증만으로 새 목적지에 미확정 후보를 다시 공개하지 않는다.
                    eligible = (session_activation_id is not None and edge.get("activation_id") == session_activation_id
                                and type(edge.get("event_sequence")) is int and edge["event_sequence"] > session_sequence_floor)
            else:
                # 준비 단계(activation_id 없음 또는 sequence_floor 이하) 사건과 일반 관측은 미니PC 직송에서 제외한다.
                activated_event = (
                    payload["kind"] == "event"
                    and session_activation_id is not None
                    and session_sequence_floor is not None
                    and edge.get("activation_id") == session_activation_id
                    and type(edge.get("event_sequence")) is int
                    and edge["event_sequence"] > session_sequence_floor
                )
                eligible = (all(edge.get(key) == scope[key] for key in ("node_id", "session_id", "camera_id"))
                            and activated_event)
                receipt = _direct_receipt(edge, event_id, body_hash) if eligible else None
            if previous_hash is not None and not eligible:
                raise ValueError("previously archived product receipt/scope changed")
            if previous_hash is not None and previous_hash != body_hash:
                raise ValueError("previously archived product event changed")
            if not eligible or previous_hash is not None:
                position = rowid
                continue
            # 재직렬화로 제품 해시가 달라지지 않도록 봉투 원문을 그대로 삽입한다.
            prefix = json.dumps({"source": "node_outbox", "product_receipt": receipt,
                                 "receivedAt": receipt.get("received_at")}, ensure_ascii=False, allow_nan=False)
            line = (prefix[:-1] + ', "payload":' + body + '}\n').encode()
            if len(line) > MAX_LOG:
                raise ValueError("product record exceeds bounded read limit")
            if len(data) >= max_rows or output_bytes + len(line) > MAX_LOG:
                break
            position = rowid
            data.append(line)
            output_bytes += len(line)
            seen[event_id] = body_hash
        if position >= ceiling or not connection.execute(
                "SELECT 1 FROM node_outbox WHERE rowid>? AND rowid<=? LIMIT 1", (position, ceiling)).fetchone():
            position = ceiling = 0
    finally:
        connection.close()
    after = path.lstat()
    if (after.st_dev, after.st_ino) != (info.st_dev, info.st_ino):
        raise ValueError("product database changed during read")
    following = {**identity, "seen": seen, "after_rowid": position,
                 "sweep_end": ceiling, "audit_offset": next_audit}
    # 최근 우선 전송을 수행한 회차에서는 이전 순회 위치를 보존하고 다음 회차에 과거 순회를 강제한다.
    if history_window is not None:
        following["after_rowid"], following["sweep_end"] = history_window
        following["history_due"] = True
    return b"".join(data), following


def read_product_page(path, cursor, max_rows=100, *, scope, state_dir,
                      direct_outbox=False, prioritize_recent=False):
    # 원격 영수증을 확인한 커서만 로컬 원장으로 흡수한다. 미확인 묶음의 다음 커서는 재시도까지 pending에 남는다.
    ledger_file = state_dir / "archived.sqlite3"
    expected = cursor.get("ledger_id")
    if expected and not ledger_file.is_file():
        raise ValueError("archive ledger missing; preserve cursor")
    with closing(sqlite3.connect(ledger_file, timeout=1)) as ledger, ledger:
        ledger.execute("CREATE TABLE IF NOT EXISTS archived(event_id TEXT PRIMARY KEY,sha TEXT NOT NULL)")
        ledger.execute("CREATE TABLE IF NOT EXISTS identity(id INTEGER PRIMARY KEY, value TEXT NOT NULL)")
        row = ledger.execute("SELECT value FROM identity WHERE id=1").fetchone()
        if expected and (not row or row[0] != expected):
            raise ValueError("archive ledger identity changed")
        if not row:
            ledger.execute("INSERT INTO identity VALUES(1,?)", (str(uuid.uuid4()),))
        ledger_id = ledger.execute("SELECT value FROM identity WHERE id=1").fetchone()[0]
        for event_id, sha in cursor["seen"].items():
            old = ledger.execute("SELECT sha FROM archived WHERE event_id=?", (event_id,)).fetchone()
            if old and old[0] != sha:
                raise ValueError("archive ledger hash mismatch")
            if not old:
                ledger.execute("INSERT INTO archived VALUES(?,?)", (event_id, sha))
        data, following = read_product_outbox(
            path, cursor, max_rows, scope=scope, ledger=ledger,
            direct_outbox=direct_outbox, prioritize_recent=prioritize_recent
        )
        return data, {**following, "ledger_id": ledger_id}


def image_references(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if key in IMAGE_KEYS and isinstance(item, str) and item:
                yield item
            else:
                yield from image_references(item)
    elif isinstance(value, list):
        for item in value:
            yield from image_references(item)


def resolve_image(reference, config):
    if "://" in reference:
        raise ValueError("external image URLs are not fetched")
    mapped = reference
    for source, destination in config["path_mappings"].items():
        if reference.startswith(source):
            mapped = str(Path(destination) / reference[len(source):])
            break
    candidate = Path(mapped)
    if not candidate.is_absolute():
        raise ValueError("image reference has no approved mapping")
    candidate = candidate.resolve(strict=True)
    roots = [Path(root).resolve(strict=True) for root in config["image_roots"]]
    if not any(candidate.is_relative_to(root) for root in roots):
        raise ValueError("image reference is outside approved roots")
    if candidate.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        raise ValueError("unsupported image type")
    return candidate


def load_image(path):
    with plain_open(path) as stream:
        before = os.fstat(stream.fileno())
        data = stream.read(MAX_BATCH + 1)
        after = os.fstat(stream.fileno())
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("image is still changing")
    if len(data) > MAX_BATCH or not data:
        raise ValueError("image exceeds batch limit or is empty")
    if path.suffix.lower() in {".jpg", ".jpeg"}:
        if not (data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9")):
            raise ValueError("JPEG is not complete")
    elif not (data.startswith(b"\x89PNG\r\n\x1a\n") and data.endswith(b"IEND\xaeB`\x82")):
        raise ValueError("PNG is not complete")
    return data


def route_product(config):
    """처리 Jetson이 바뀌어도 카메라에 지정한 미니PC를 선택한다."""
    routes = config.get("camera_destinations")
    if routes is None:
        return config, None
    scope = config.get("product_outbox")
    if (not isinstance(routes, dict) or not isinstance(scope, dict)
            or config.get("sources") or config.get("appearance_database")):
        raise ValueError("camera destinations require product outbox only")
    camera = scope.get("camera_id")
    if not isinstance(camera, str) or not camera:
        raise ValueError("camera ID required for destination")
    route = routes.get(camera)
    fields = {"origin_id", "remote_platform", "ssh_target", "remote_root", "receiver_path",
              "identity_file", "known_hosts"}
    if not isinstance(route, dict) or set(route) != fields:
        raise ValueError("explicit camera destination required; no fallback")
    if any(not isinstance(value, str) or not value for value in route.values()):
        raise ValueError("invalid camera destination")
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", route["origin_id"]):
        raise ValueError("invalid origin ID")
    selected = {**config, **{k: v for k, v in route.items() if k != "origin_id"}}
    Remote(selected)
    binding = {"camera_id": camera, **route}
    return selected, binding


def read_selected_product(path, cursor, *, scope, state_dir, event_id, direct_outbox=False):
    # 한 행만 기존 승인·원문 검사를 거친다. 일반 순회 위치와 구버전 송신기의 누적 중복 방지 기록은 보존한다.
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        row = db.execute("SELECT rowid FROM node_outbox WHERE event_id=?", (event_id,)).fetchone()
    if row is None:
        raise ValueError("selected product event missing")
    window = dict(cursor, after_rowid=row[0] - 1, sweep_end=row[0])
    data, following = read_product_page(
        path, window, 1, scope=scope, state_dir=state_dir, direct_outbox=direct_outbox
    )
    if not data:
        return b"", cursor
    if json.loads(data)["product_receipt"]["event_id"] != event_id:
        raise ValueError("selected product event changed")
    return data, {**cursor, "ledger_id": following["ledger_id"], "seen": {**cursor["seen"], **following["seen"]}}


def collect(config, state_dir, *, event_id=None):
    config, binding = route_product(config)
    pending = state_dir / "pending"
    state = read_json(state_dir / "cursor.json")
    if event_id is not None and (binding is None or config.get("remote_platform") != "linux"):
        raise ValueError("single event requires a Linux camera destination")
    # ACK 유실 중 설정이 바뀌어도 같은 묶음을 다른 미니PC로 재전송하지 않는다.
    if state.get("_destination") != binding:
        raise ValueError("camera destination changed; preserve cursor and pending")
    if pending.exists():
        manifest = read_json(pending / "manifest.json")
        if event_id is not None and manifest.get("selected_event_id") != event_id:
            raise ValueError("another pending batch; preserve it")
        if manifest.get("source_cursors", {}).get("_destination") != binding:
            raise ValueError("pending camera destination mismatch")
        return pending
    next_state = dict(state)
    files = {}
    references = {}
    sources = list(config.get("sources", {}).items())
    if config.get("product_outbox"):
        if "detections" in config.get("sources", {}):
            raise ValueError("product outbox and detections JSONL cannot share a cursor")
        sources.append(("detections", config["product_outbox"]["database"]))
    if config.get("appearance_database"):
        sources.append(("appearances", config["appearance_database"]))
    first = state.get("_next_source", 0) % len(sources)
    # 큰 이미지/다량 기록은 다음 묶음으로 넘기고 입력별 차례를 번갈아 준다.
    for name, source in sources[first:] + sources[:first]:
        reader = read_appearances if name == "appearances" else read_increment
        if name == "detections" and config.get("product_outbox"):
            reader = partial(
                read_product_page,
                scope=config["product_outbox"],
                state_dir=state_dir,
                direct_outbox=_default_direct_outbox(config),
                prioritize_recent=True,
            )
        if event_id is None:
            data, following = reader(Path(source), state[name])
        else:
            data, following = read_selected_product(
                Path(source),
                state[name],
                scope=config["product_outbox"],
                state_dir=state_dir,
                event_id=event_id,
                direct_outbox=_default_direct_outbox(config),
            )
        accepted = []
        for line in data.splitlines(keepends=True):
            extra_files = {}
            extra_refs = {}
            for reference in image_references(json.loads(line)):
                if reference in references or reference in extra_refs:
                    continue
                image_path = resolve_image(reference, config)
                image_data = load_image(image_path)
                image_name = "images/" + digest(image_data) + image_path.suffix.lower()
                extra_files[image_name] = image_data
                extra_refs[reference] = image_name
            proposed = {**files, **extra_files, name + ".jsonl": b"".join(accepted) + line}
            if sum(map(len, proposed.values())) > MAX_BATCH or len(proposed) > 32:
                if not files:
                    raise ValueError("one record and its images exceed the batch limit")
                break
            accepted.append(line)
            files = proposed
            references.update(extra_refs)
        if len(accepted) != len(data.splitlines()):
            if accepted:
                if name == "appearances":
                    checked, following = reader(Path(source), state[name], max_rows=len(accepted))
                else:
                    checked, following = reader(Path(source), state[name], len(accepted))
                if checked != b"".join(accepted):
                    raise ValueError("source changed while limiting batch")
            else:
                following = state[name]
        next_state[name] = following
    if files:
        next_state["_next_source"] = (first + 1) % len(sources)
    if not files:
        if next_state != state:
            write_json(state_dir / "cursor.json", next_state)
        return None
    if sum(map(len, files.values())) > MAX_BATCH or len(files) > 32:
        raise ValueError("batch exceeds 2 MiB or 32 files; cursor preserved")
    if shutil.disk_usage(state_dir).free < MIN_FREE + sum(map(len, files.values())):
        raise ValueError("local free space below 2 GiB; source preserved")
    staging = Path(tempfile.mkdtemp(prefix=".collect-", dir=state_dir))
    try:
        manifest = {"version": 1, "batch_id": uuid.uuid4().hex,
                    "source_cursors": state, "next_cursors": next_state,
                    "image_references": references, "files": []}
        if config.get("product_outbox") and config.get("remote_platform") == "linux":
            manifest["local_product_checkpoint"] = True
        if event_id is not None:
            manifest["selected_event_id"] = event_id
        if binding is not None:
            manifest["camera_origin"] = {k: binding[k] for k in ("camera_id", "origin_id")}
        for name, data in files.items():
            path = staging / name
            path.parent.mkdir(exist_ok=True)
            with path.open("xb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            manifest["files"].append({"path": name, "bytes": len(data), "sha256": digest(data)})
        if (staging / "images").exists():
            sync_dir(staging / "images")
        write_json(staging / "manifest.json", manifest)
        os.replace(staging, pending)
        sync_dir(state_dir)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return pending


def diagnostic(data):
    for encoding in ("utf-8-sig", "cp949"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            pass
    return data.decode("utf-8", errors="backslashreplace")


class Remote:
    def __init__(self, config):
        self.config = config
        # 기존 Windows 준비본은 유지하고 명시한 Ubuntu 설정만 새 수신기로 보낸다.
        self.platform = config.get("remote_platform", "windows")
        if self.platform not in {"windows", "linux"}:
            raise ValueError("unsupported remote platform")
        self.target = config["ssh_target"]
        if not re.fullmatch(r"[A-Za-z0-9_.-]+@[A-Za-z0-9.-]+", self.target):
            raise ValueError("invalid SSH target")
        for name in ("remote_root", "receiver_path"):
            if self.platform == "linux":
                if not re.fullmatch(r"/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*", config[name]) or any(part in {".", ".."} for part in config[name].split("/")):
                    raise ValueError("invalid Linux destination")
            elif not re.fullmatch(r"[A-Za-z]:/[A-Za-z0-9_./-]+", config[name]) or ".." in config[name].split("/"):
                raise ValueError("invalid Windows destination")
        self.options = ["-F", "/dev/null", "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes",
                        "-o", "StrictHostKeyChecking=yes", "-o", "HostKeyAlgorithms=ssh-ed25519",
                        "-o", "GlobalKnownHostsFile=/dev/null",
                        "-o", "UserKnownHostsFile=" + config["known_hosts"],
                        "-o", "ConnectTimeout=5", "-o", "ConnectionAttempts=1",
                        "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=1",
                        "-o", "ClearAllForwardings=yes", "-i", config["identity_file"]]

    def run(self, command, input_bytes=None):
        result = subprocess.run(command, input=input_bytes, capture_output=True, timeout=35)
        # Windows 진단 stderr의 코드페이지와 SSH 종료 판정을 분리한다.
        if result.returncode:
            raise RuntimeError(f"SSH/SFTP exit {result.returncode}: {diagnostic(result.stderr)[-800:]}")
        return result.stdout

    def receiver(self, action, batch_id, manifest_hash):
        # 로컬 pending 변조도 원격 명령/경로 문자열로 확장되기 전에 거부한다.
        if action not in {"Status", "Commit"} or not re.fullmatch(r"[a-f0-9]{32}", batch_id) or not re.fullmatch(r"[a-f0-9]{64}", manifest_hash):
            raise ValueError("invalid remote batch identity")
        if self.platform == "linux":
            command = shlex.join([
                "/usr/bin/python3", "-B", self.config["receiver_path"],
                "--action", action, "--batch-id", batch_id,
                "--manifest-hash", manifest_hash, "--root", self.config["remote_root"],
            ])
            output = self.run(["ssh", *self.options, self.target, command])
            return json.loads(base64.b64decode(output.strip(), validate=True).decode("utf-8"))
        command = (f"& '{self.config['receiver_path']}' -Action {action} "
                   f"-BatchId '{batch_id}' -ManifestHash '{manifest_hash}' "
                   f"-Root '{self.config['remote_root']}'")
        encoded = base64.b64encode(command.encode("utf-16le")).decode("ascii")
        # 수신기 실행에만 정책을 적용하며 Windows 영구 설정이나 그룹 정책은 바꾸지 않는다.
        output = self.run(["ssh", *self.options, self.target,
                           "powershell.exe -NoLogo -NoProfile -NonInteractive "
                           "-ExecutionPolicy RemoteSigned -EncodedCommand " + encoded])
        return json.loads(base64.b64decode(output.strip(), validate=True).decode("utf-8"))

    def upload(self, pending, manifest):
        if not isinstance(manifest.get("batch_id"), str) or not re.fullmatch(r"[a-f0-9]{32}", manifest["batch_id"]):
            raise ValueError("invalid upload batch identity")
        prefix = "" if self.platform == "linux" else "/"
        destination = prefix + self.config["remote_root"] + "/.incoming/" + manifest["batch_id"]
        lines = []
        if any(item["path"].startswith("images/") for item in manifest["files"]):
            lines.append(f'-mkdir "{destination}/images"')
        for name in [item["path"] for item in manifest["files"]] + ["manifest.json"]:
            local_path = str(pending / name)
            if any(character in local_path for character in '\n\r"\\*?[]'):
                raise ValueError("unsafe SFTP local path")
            lines.append(f'put "{local_path}" "{destination}/{name}"')
        self.run(["sftp", *self.options, "-l", "1024", "-b", "-", self.target],
                 ("\n".join(lines) + "\n").encode())


def record_storage_acks(state_dir, pending, receipt, destination):
    """지정 미니PC의 영수증을 확인하고 커서를 확정한 사건만 기록한다."""
    confirmed_at = time.time()
    ledger_file = state_dir / "archived.sqlite3"
    with closing(sqlite3.connect(ledger_file, timeout=1)) as ledger, ledger:
        ledger.execute("""CREATE TABLE IF NOT EXISTS storage_acks(
            event_id TEXT PRIMARY KEY, sha TEXT NOT NULL, origin_id TEXT NOT NULL,
            target TEXT NOT NULL, remote_root TEXT NOT NULL, batch_id TEXT NOT NULL,
            manifest_sha256 TEXT NOT NULL, confirmed_at REAL NOT NULL)""")
        # 누적 커서에는 옛 사건도 있다. 이번에 수신한 파일에 실린 사건만 보관 근거가 된다.
        for line in (pending / "detections.jsonl").read_bytes().splitlines():
            accepted = json.loads(line)["product_receipt"]
            facts = (accepted["event_id"], accepted["sha256"], destination["origin_id"],
                     destination["ssh_target"], destination["remote_root"], receipt["batch_id"],
                     receipt["manifest_sha256"])
            old = ledger.execute(
                "SELECT event_id,sha,origin_id,target,remote_root,batch_id,manifest_sha256 "
                "FROM storage_acks WHERE event_id=?", facts[:1]).fetchone()
            if old is None:
                ledger.execute("INSERT INTO storage_acks VALUES(?,?,?,?,?,?,?,?)", (*facts, confirmed_at))
            elif old != facts:
                raise ValueError("stored event acknowledgement conflicts with prior receipt")


def confirm_direct_outbox_receipts(database_path, pending, storage_receipt):
    """직접 저장 모드에서 미니PC 저장 영수증을 받은 pending 사건만 로컬 node_outbox에 committed로 확정한다."""
    detections = pending / "detections.jsonl"
    if not detections.is_file():
        return 0
    updates = []
    for line in detections.read_bytes().splitlines():
        accepted = dict(json.loads(line)["product_receipt"])
        accepted["storage_batch_id"] = storage_receipt["batch_id"]
        accepted["storage_manifest_sha256"] = storage_receipt["manifest_sha256"]
        accepted["storage_stored_at"] = storage_receipt["stored_at"]
        accepted["storage_relative_path"] = storage_receipt["relative_path"]
        encoded = json.dumps(accepted, sort_keys=True, separators=(",", ":"), allow_nan=False)
        updates.append((encoded, accepted["event_id"], accepted["sha256"]))
    if not updates:
        return 0
    with closing(sqlite3.connect(Path(database_path).resolve().as_uri() + "?mode=rw", uri=True, timeout=2)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("PRAGMA application_id").fetchone()[0] != 1162102613:
            raise ValueError("not an edge result context database")
        confirmed = 0
        for encoded, event_id, sha in updates:
            cur = db.execute(
                "UPDATE node_outbox SET state='committed', receipt=?, last_error=NULL "
                "WHERE event_id=? AND sha256=? AND state='pending'",
                (encoded, event_id, sha),
            )
            confirmed += cur.rowcount
        return confirmed


def pending_owner_verified(pending, scope):
    """재기동으로 남은 전송 묶음에도 현재와 같은 직송 경계를 적용한다."""
    records = pending / "detections.jsonl"
    if not records.is_file():
        return True
    with closing(sqlite3.connect(Path(scope["database"]).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        boundary = None
        for line in records.read_bytes().splitlines():
            record = json.loads(line)
            receipt, payload = record["product_receipt"], record["payload"]
            if receipt.get("reason") != "direct_owner_storage":
                continue
            if boundary is None:
                boundary = direct_owner_boundary(db, scope)
            activation, floor = boundary
            edge = payload["edge"]
            if (activation is None or edge.get("activation_id") != activation
                    or any(edge.get(k) != scope[k] for k in ("session_id", "camera_id", "node_id"))
                    or type(edge.get("event_sequence")) is not int or edge["event_sequence"] <= floor):
                return False
    return True


def deliver(config, state_dir, remote=None, *, event_id=None):
    config, destination = route_product(config)
    pending = collect(config, state_dir, event_id=event_id)
    if pending is None:
        if event_id is None and config.get("product_outbox") and read_json(state_dir / "cursor.json")["detections"].get("after_rowid"):
            return {"status": "scanning"}
        return {"status": "idle"}
    manifest_bytes = (pending / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    manifest_hash = digest(manifest_bytes)
    if event_id is not None:
        lines = (pending / "detections.jsonl").read_bytes().splitlines()
        if len(lines) != 1 or json.loads(lines[0])["product_receipt"]["event_id"] != event_id:
            raise ValueError("pending content does not match selected event")
    for item in manifest["files"]:
        if not re.fullmatch(r"(detections|sensors|appearances)\.jsonl|images/[a-f0-9]{64}\.(jpg|jpeg|png)", item["path"]):
            raise ValueError("unsafe pending filename")
        data = (pending / item["path"]).read_bytes()
        if len(data) != item["bytes"] or digest(data) != item["sha256"]:
            raise ValueError("local pending content changed; cursor preserved")
    transfer = pending
    if config.get("product_outbox") and config.get("remote_platform") == "linux" and (
            manifest.get("local_product_checkpoint") or len(manifest_bytes) > 256 * 1024):
        # 누적 커서는 Jetson에 보존한다. 기존 초과 묶음도 같은 ID·파일 SHA로 재시도한다.
        transfer = pending / ".wire"
        transfer.mkdir(mode=0o700, exist_ok=True)
        wire = {key: value for key, value in manifest.items()
                if key not in {"source_cursors", "next_cursors", "local_product_checkpoint", "selected_event_id"}}
        for item in manifest["files"]:
            target = transfer / item["path"]
            target.parent.mkdir(exist_ok=True)
            if not target.exists():
                os.link(pending / item["path"], target)
            elif not os.path.samefile(target, pending / item["path"]):
                raise ValueError("wire file identity changed")
        write_json(transfer / "manifest.json", wire)
        wire_bytes = (transfer / "manifest.json").read_bytes()
        if len(wire_bytes) > 256 * 1024:
            raise ValueError("wire manifest exceeds receiver limit")
        manifest_hash = digest(wire_bytes)
    remote = remote or Remote(config)
    # 원격 오류 본문에는 접속 정보가 있을 수 있어 단계와 묶음 ID만 상태 파일에 남긴다.
    phase = "Status"
    try:
        receipt = remote.receiver("Status", manifest["batch_id"], manifest_hash)
        if receipt["status"] != "stored":
            if config.get("product_outbox"):
                # 이미 저장된 묶음의 ACK는 복구하되 아직 안 나간 구버전 pending은 새 업로드 직전 검증한다.
                phase = "OwnerBoundary"
                if not pending_owner_verified(pending, config["product_outbox"]):
                    # 커서를 진행하지 않으므로 혼합 묶음의 정상 행은 다음 수집에서 다시 선택된다.
                    held = state_dir / ("review-pending-" + manifest["batch_id"])
                    os.rename(pending, held)
                    sync_dir(state_dir)
                    return {"status": "held_for_owner_boundary", "batch_id": manifest["batch_id"]}
            phase = "Upload"
            remote.upload(transfer, read_json(transfer / "manifest.json"))
            phase = "Commit"
            receipt = remote.receiver("Commit", manifest["batch_id"], manifest_hash)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        error.delivery_phase = phase
        error.batch_id = manifest["batch_id"]
        raise
    if (receipt.get("status") != "stored" or receipt.get("batch_id") != manifest["batch_id"]
            or receipt.get("manifest_sha256") != manifest_hash
            or receipt.get("files") != manifest["files"]):
        raise ValueError("remote receipt does not match batch")
    if not re.fullmatch(r"\d{4}/\d{2}/\d{2}/\d{2}/\d{6}_\d{3}_" + manifest["batch_id"], receipt.get("relative_path", "")):
        raise ValueError("invalid stored date/time path")
    stored_at = datetime.fromisoformat(receipt["stored_at"])
    expected_path = stored_at.strftime("%Y/%m/%d/%H/%H%M%S_") + f"{stored_at.microsecond // 1000:03d}_" + manifest["batch_id"]
    if stored_at.utcoffset() != timedelta(hours=9) or expected_path != receipt["relative_path"]:
        raise ValueError("receipt timestamp and storage path differ")
    write_json(state_dir / "last_receipt.json", receipt)
    write_json(state_dir / "cursor.json", manifest["next_cursors"])
    if destination is not None:
        # 여기서 중단돼도 pending과 미니PC 영수증으로 같은 배치를 이어가며 확인 시각을 보존한다.
        record_storage_acks(state_dir, pending, receipt, destination)
    if _default_direct_outbox(config) and config.get("product_outbox"):
        # 미니PC 저장 영수증이 확인된 뒤에만 로컬 pending 사건을 committed로 확정한다.
        confirm_direct_outbox_receipts(config["product_outbox"]["database"], pending, receipt)
    # 커서 확정 후 pending을 원자적으로 떼어내므로 삭제 중 중단돼도 재전송하지 않는다.
    delivered = state_dir / (".delivered-" + manifest["batch_id"])
    os.replace(pending, delivered)
    sync_dir(state_dir)
    shutil.rmtree(delivered)
    return {"status": "stored", "batch_id": manifest["batch_id"], "files": len(manifest["files"]),
            "bytes": sum(item["bytes"] for item in manifest["files"]),
            "stored_at": receipt["stored_at"], "relative_path": receipt["relative_path"]}


def closed_service_work(db, state_dir, *, direct_outbox=False):
    """종료 서비스에서 저장 영수증이 없는 승인 사건과 전송 중 묶음을 찾는다."""
    waiting = None if direct_outbox else db.execute("SELECT 1 FROM node_outbox WHERE state='pending' LIMIT 1").fetchone()
    remaining = {}
    for sid, eid, sha in db.execute(
        "SELECT json_extract(body,'$.edge.session_id'),event_id,sha256 FROM node_outbox "
        "WHERE state='committed' AND json_extract(body,'$.kind')='event' "
        "AND json_extract(receipt,'$.decision')='accepted'"
    ):
        remaining.setdefault(sid, set()).add((eid, sha))
    if direct_outbox:
        # 직접 저장 모드에서는 활성화 경계를 넘긴 pending 검출 사건도 미니PC 마감 대상에 포함한다.
        for sid, eid, sha in db.execute(
            "SELECT s.session_id, o.event_id, o.sha256 "
            "FROM node_outbox o JOIN sessions s ON s.session_id = json_extract(o.body,'$.edge.session_id') "
            "WHERE o.state='pending' AND json_extract(o.body,'$.kind')='event' "
            "AND s.activation_id IS NOT NULL AND s.sequence_floor IS NOT NULL "
            "AND json_extract(o.body,'$.edge.activation_id') = s.activation_id "
            "AND json_extract(o.body,'$.edge.event_sequence') > s.sequence_floor"
        ):
            remaining.setdefault(sid, set()).add((eid, sha))
    for ledger in state_dir.glob("*/archived.sqlite3"):
        sid = ledger.parent.name
        if sid not in remaining:
            continue
        with closing(sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro", uri=True)) as ack:
            if ack.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='storage_acks'").fetchone():
                remaining[sid].difference_update(ack.execute("SELECT event_id,sha FROM storage_acks"))
    needed = {sid for sid, ids in remaining.items() if ids}
    needed.update(folder.parent.name for folder in state_dir.glob("*/pending"))
    needed.update(folder.parent.name for folder in state_dir.glob("*/review-pending-*"))
    return needed, not needed and waiting is None


def sync_sessions(config, state_dir, database, node_id, *, closed_service=False):
    """현재·종료 세션의 확정 사건을 각각의 영속 커서로 전달한다."""
    if (not isinstance(config.get("camera_destinations"), dict)
            or not config["camera_destinations"] or config.get("product_outbox")
            or config.get("sources") or config.get("appearance_database")):
        raise ValueError("service sender requires camera destinations without fixed sources")
    if not isinstance(node_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", node_id):
        raise ValueError("invalid service node ID")
    database = database.resolve()
    with plain_open(database) as stream:
        info = os.fstat(stream.fileno())
    source = {"database": str(database), "node_id": node_id,
              "device": info.st_dev, "inode": info.st_ino}
    source_path = state_dir / "service-source.json"
    if source_path.exists() and read_json(source_path) != source:
        raise ValueError("service database changed; preserve previous session state")
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=0.1)) as db:
        deadline = time.monotonic() + 0.5
        db.set_progress_handler(lambda: time.monotonic() > deadline, 1000)
        db.execute("PRAGMA query_only=ON")
        if db.execute("PRAGMA application_id").fetchone()[0] != 1162102613:
            raise ValueError("not an edge result context database")
        active_row = db.execute("SELECT session_id FROM current WHERE id=1").fetchone()
        active_session = active_row[0] if active_row else None
        all_rows = db.execute("SELECT session_id,identity FROM sessions ORDER BY rowid").fetchall()
        # 송신·확정이 끝난 종료 세션은 표식으로 건너뛰어 장기 운용에서도 활성·미완료 세션 상한(64개)만 유지한다.
        needed = None
        verified = False
        direct_outbox = _default_direct_outbox(config)
        if closed_service:
            # 종료 원장 전수 대조는 다음 기동의 별도 작업에서만 수행한다.
            db.set_progress_handler(None, 0)
            needed, verified = closed_service_work(db, state_dir, direct_outbox=direct_outbox)
        rows = []
        skipped_drained = 0
        for session_id, body in all_rows:
            folder = state_dir / session_id
            if needed is not None and session_id not in needed:
                continue
            if (needed is None and session_id != active_session
                    and (folder / "session-drained.json").is_file()
                    and not (folder / "pending").exists()):
                skipped_drained += 1
                continue
            rows.append((session_id, body))
        if len(rows) > 64:
            raise ValueError("service sender exceeds 64 sessions; source preserved")
        has_closed = any(sid != active_session for sid, _ in rows)
        pending_sessions = set()
        if has_closed:
            if direct_outbox:
                pending_sessions = {
                    row[0]
                    for row in db.execute(
                        "SELECT DISTINCT s.session_id "
                        "FROM node_outbox o JOIN sessions s ON s.session_id = json_extract(o.body,'$.edge.session_id') "
                        "WHERE o.state='pending' AND json_extract(o.body,'$.kind')='event' "
                        "AND s.activation_id IS NOT NULL AND s.sequence_floor IS NOT NULL "
                        "AND json_extract(o.body,'$.edge.activation_id') = s.activation_id "
                        "AND json_extract(o.body,'$.edge.event_sequence') > s.sequence_floor"
                    )
                    if row[0]
                }
            else:
                pending_sessions = {
                    row[0]
                    for row in db.execute(
                        "SELECT DISTINCT json_extract(body,'$.edge.session_id') "
                        "FROM node_outbox WHERE state='pending'"
                    )
                    if row[0]
                }
    scopes = []
    for session_id, body in rows:
        if str(uuid.UUID(session_id)) != session_id or len(body) > 4096:
            raise ValueError("invalid result session identity")
        identity = json.loads(body)
        if not isinstance(identity, dict) or identity.get("session_id") != session_id or identity.get("node_id") != node_id:
            raise ValueError("result session node/identity mismatch")
        scopes.append({**source, "session_id": session_id, "camera_id": identity.get("camera_id")})
    if not source_path.exists():
        write_json(source_path, source)
    outcomes = []
    for scope in scopes:
        session_id = scope["session_id"]
        scope = {k: scope[k] for k in ("database", "node_id", "session_id", "camera_id")}
        stage = "destination"
        try:
            selected, binding = route_product({**config, "product_outbox": scope})
            stage = "cursor"
            folder = state_dir / session_id
            folder.mkdir(mode=0o700, exist_ok=True)
            with (folder / "lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if not (folder / "cursor.json").exists():
                    if (folder / "pending").exists():
                        raise ValueError("pending without cursor; preserve state")
                    _, identity = read_product_outbox(database, scope=scope)
                    write_json(folder / "cursor.json", {"detections": {**identity, "seen": {}, "after_rowid": 0, "sweep_end": 0, "audit_offset": 0},
                                                       "_destination": binding})
                stage = "delivery"
                result = deliver(selected, folder)
                # 종료 세션에 중앙 미확정 대기(pending)와 미전송 묶음이 모두 없을 때만 완료 표식을 남긴다.
                if (result["status"] == "idle" and session_id != active_session
                        and session_id not in pending_sessions and not (folder / "pending").exists()):
                    # 순회 위치 뒤에서 승인·직송 대상이 된 사건이 있으면 원장 대조가 끝날 때까지 마감을 미룬다.
                    if needed is None:
                        with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=0.1)) as db:
                            needed, _ = closed_service_work(db, state_dir, direct_outbox=direct_outbox)
                    if session_id in needed:
                        result = {"status": "waiting_for_storage_receipt"}
                    else:
                        write_json(folder / "session-drained.json", {
                            "session_id": session_id,
                            "drained_at": time.time(),
                            "database": str(database),
                        })
            outcomes.append({"session_id": session_id, **result})
        except (OSError, ValueError, RuntimeError, sqlite3.Error, subprocess.SubprocessError) as error:
            # 한 미니PC의 장애가 다른 세션을 막지 않으며 원문·pending은 다음 실행까지 남긴다.
            outcome = {"session_id": session_id, "status": "retry_required", "error_type": type(error).__name__,
                       "stage": getattr(error, "delivery_phase", stage)}
            if hasattr(error, "batch_id"):
                outcome["batch_id"] = error.batch_id
            outcomes.append(outcome)
    result = {"status": "retry_required" if any(o["status"] == "retry_required" for o in outcomes) else "checked",
              "checked_at": time.time(), "skipped_drained": skipped_drained, "sessions": outcomes}
    if closed_service:
        result["ledger_verified"] = verified
    write_json(state_dir / "service-status.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--initialize", choices=["end", "latest", "product"])
    parser.add_argument("--service-context", type=Path)
    parser.add_argument("--node-id")
    parser.add_argument("--closed-service", action="store_true", help="종료 원장 영수증을 대조해 남은 세션만 송신")
    parser.add_argument("--direct-outbox", action="store_true", help="etcd 경유 없이 활성 세션 사건을 미니PC로 직접 송신·확정")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--event-id", help="카메라별 제품 설정으로 지정한 승인 사건 한 건만 송신")
    args = parser.parse_args()
    if args.closed_service and (not args.service_context or args.watch):
        parser.error("--closed-service requires a single service-context pass")
    config = read_json(args.config)
    if args.direct_outbox:
        config["direct_outbox"] = True
    if args.event_id is not None and (args.initialize or args.service_context or args.watch):
        raise ValueError("single event requires one product session")
    if args.service_context:
        if args.initialize or not args.node_id:
            raise ValueError("service context requires node ID and no manual initialization")
        state_dir = Path(config["state_dir"])
        os.umask(0o077)
        state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        stop = threading.Event()
        previous = {sig: signal.signal(sig, lambda *_: stop.set()) for sig in (signal.SIGTERM, signal.SIGINT)}
        try:
            with (state_dir / "lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                while not stop.is_set():
                    result = sync_sessions(config, state_dir, args.service_context, args.node_id,
                                           closed_service=args.closed_service)
                    print(json.dumps(result), flush=True)
                    if not args.watch:
                        if result["status"] == "retry_required":
                            raise SystemExit(1)
                        break
                    if stop.wait(5):
                        break
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
        return
    if args.watch or args.node_id:
        raise ValueError("watch/node ID require service context")
    config, binding = route_product(config)
    if args.initialize == "product" and not config.get("product_outbox"):
        raise ValueError("product initialization requires product_outbox")
    if (not config.get("sources") and not config.get("product_outbox")) or any(
            name not in {"detections", "sensors"} for name in config.get("sources", {})):
        raise ValueError("sources must contain detections and/or sensors JSONL paths")
    if config.get("product_outbox") and "detections" in config.get("sources", {}):
        raise ValueError("product outbox and detections JSONL cannot share a cursor")
    state_dir = Path(config["state_dir"])
    state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.umask(0o077)
    with (state_dir / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.initialize:
            if (state_dir / "cursor.json").exists() or (state_dir / "pending").exists():
                raise ValueError("existing cursor must not be reinitialized")
            cursors = {name: initial_cursor(Path(path), args.initialize == "latest")
                       for name, path in config.get("sources", {}).items()}
            if config.get("product_outbox"):
                if args.initialize != "product":
                    raise ValueError("product outbox requires --initialize product")
                scope = config["product_outbox"]
                _, identity = read_product_outbox(Path(scope["database"]), scope=scope)
                cursors["detections"] = {**identity, "seen": {}, "after_rowid": 0, "sweep_end": 0, "audit_offset": 0}
            if config.get("appearance_database"):
                cursors["appearances"] = read_appearances(
                    Path(config["appearance_database"]), latest=args.initialize == "latest")
            if binding is not None:
                cursors["_destination"] = binding
            write_json(state_dir / "cursor.json", cursors)
            print(json.dumps({"status": "initialized", "start": args.initialize}))
        else:
            print(json.dumps(deliver(config, state_dir, event_id=args.event_id), ensure_ascii=False))


if __name__ == "__main__":
    main()
