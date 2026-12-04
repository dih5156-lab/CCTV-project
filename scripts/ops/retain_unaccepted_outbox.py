#!/usr/bin/env python3
"""종료된 결과 DB의 중앙 미저장 옛 담당권/세대 대기를 원문 보존 묶음과 held 상태로 마감한다."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import stat
import time
from contextlib import closing
from pathlib import Path

from src.services.edge_node_agent import RegistryClient
from src.services.edge_orchestrator import RegistryError, _fields, _identifier
from src.services.edge_ownership import _encode, _uuid
from src.services.edge_result_context import EdgeResultContext
from src.services.edge_result_delivery import (
    acquire_delivery_lock,
    classify_unaccepted_retention,
)
from src.services.edge_service import _private_json

_APPLICATION_ID = 1162102613
_MAX_OUTBOX_ROWS = 4096


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _wire(value) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode("utf-8")


def _save(path: Path, data: bytes) -> None:
    # 전원·프로세스 중단 시 반쪽 보존 파일이 완료본으로 보이지 않도록 fsync한다.
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    descriptor = os.open(path.parent, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def store_adapters(store):
    """로컬/공용 소유권 저장소 객체에서 읽기 전용 영수증·카메라 담당 조회 콜백을 만든다."""

    def lookup_receipt(node_id, event_id):
        try:
            return store.receipt(node_id, event_id)
        except RegistryError as error:
            if error.status == 404:
                return None
            raise

    def lookup_camera(camera_id):
        if hasattr(store, "camera"):
            return store.camera(camera_id)
        return store.progress(camera_id)

    return lookup_receipt, lookup_camera


def http_controller_adapters(reader_client, node_client, expected_node_id):
    """제어기 HTTPS API(reader·node 역할)에서 읽기 전용 조회 콜백을 만든다."""
    expected_node_id = _identifier(expected_node_id)

    def lookup_receipt(node_id, event_id):
        if node_id != expected_node_id:
            raise ValueError("unexpected node_id for receipt lookup")
        code, body = node_client.request(
            "GET", f"/v1/nodes/{node_id}/receipts/{_identifier(event_id)}"
        )
        if code == 200:
            return body
        if code == 404:
            return None
        raise RuntimeError(f"central receipt lookup failed: HTTP {code}")

    def lookup_camera(camera_id):
        code, body = reader_client.request(
            "GET", f"/v1/cameras/{_identifier(camera_id)}/progress"
        )
        if code != 200 or not isinstance(body, dict):
            raise RuntimeError(f"central camera progress lookup failed: HTTP {code}")
        return body

    return lookup_receipt, lookup_camera


def build_retention_archive(
    database,
    node_id,
    output_dir,
    *,
    lookup_receipt,
    lookup_camera,
    expected_boot_id,
    now=None,
):
    """종료된 결과 DB를 읽기 전용으로 대조해 중앙 미저장 옛 세대 원문 보존 묶음을 만든다."""
    node_id = _identifier(node_id)
    _uuid(expected_boot_id)
    checked_now = time.time() if now is None else now
    database = Path(database).resolve(strict=True)
    info = database.lstat()
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_uid != os.getuid()
        or info.st_mode & 0o077
    ):
        raise ValueError("result context must be an owner-only regular file")

    output_dir = Path(output_dir)
    output_dir.mkdir(mode=0o700)

    central_stored = []
    records = []
    cameras = {}
    with closing(
        sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=2)
    ) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        if db.execute("PRAGMA application_id").fetchone()[0] != _APPLICATION_ID:
            raise ValueError("not an edge result context database")
        active = db.execute("SELECT session_id FROM current WHERE id=1").fetchone()
        if active and active["session_id"] is not None:
            raise ValueError("active result session must end before retention")
        count = db.execute(
            f"SELECT count(*) FROM (SELECT 1 FROM node_outbox LIMIT {_MAX_OUTBOX_ROWS + 1})"
        ).fetchone()[0]
        if count > _MAX_OUTBOX_ROWS:
            raise ValueError("node_outbox exceeds bounded retention limit")
        rows = db.execute(
            """SELECT o.event_id, o.body, o.sha256, o.last_error, o.last_attempt, c.edge AS capture_edge
            FROM node_outbox o
            LEFT JOIN captures c ON c.event_id = o.event_id
            WHERE o.state='pending'
            ORDER BY o.rowid"""
        ).fetchall()

    for row in rows:
        event_id = _identifier(row["event_id"])
        body = row["body"]
        body_sha = row["sha256"]
        if not isinstance(body, str) or _digest(body.encode("utf-8")) != body_sha:
            raise ValueError("outbox body/sha256 mismatch")
        payload = json.loads(body)
        if (
            row["capture_edge"] is None
            or _encode(payload.get("edge")) != row["capture_edge"]
        ):
            raise ValueError("capture/outbox edge mismatch")
        receipt = lookup_receipt(node_id, event_id)
        if receipt is not None:
            if (
                not isinstance(receipt, dict)
                or receipt.get("stored") is not True
                or receipt.get("event_id") != event_id
                or receipt.get("sha256") != body_sha
            ):
                raise ValueError("central receipt mismatch during archive build")
            central_stored.append(receipt)
            continue
        camera_id = _identifier(payload["edge"]["camera_id"])
        if camera_id not in cameras:
            cameras[camera_id] = lookup_camera(camera_id)
        retention = classify_unaccepted_retention(
            node_id,
            {"event_id": event_id, "sha256": body_sha, "payload": payload},
            cameras[camera_id],
            expected_boot_id=expected_boot_id,
            now=checked_now,
        )
        records.append(
            {
                "event_id": event_id,
                "sha256": body_sha,
                "body": body,
                "last_error": row["last_error"],
                "last_attempt": row["last_attempt"],
                "retention": retention,
            }
        )

    jsonl_bytes = b"".join(_wire(record) for record in records)
    _save(output_dir / "unaccepted-records.jsonl", jsonl_bytes)
    manifest = {
        "version": 1,
        "node_id": node_id,
        "controller_boot_id": expected_boot_id,
        "source": {
            "database": str(database),
            "device": info.st_dev,
            "inode": info.st_ino,
        },
        "central_stored_count": len(central_stored),
        "central_stored": central_stored,
        "unaccepted_count": len(records),
        "files": [
            {
                "path": "unaccepted-records.jsonl",
                "bytes": len(jsonl_bytes),
                "sha256": _digest(jsonl_bytes),
            }
        ],
        "scope": "read-only archive of retired unaccepted local outbox; no republish or deletion",
    }
    _save(output_dir / "manifest.json", _wire(manifest))
    return manifest


def verify_retention_archive(archive_dir):
    """디스크에 보존된 manifest와 원문 JSONL의 해시·내용 일치를 검증한다."""
    archive_dir = Path(archive_dir)
    manifest = json.loads((archive_dir / "manifest.json").read_bytes())
    if (
        not isinstance(manifest, dict)
        or manifest.get("version") != 1
        or len(manifest.get("files", [])) != 1
        or manifest["files"][0].get("path") != "unaccepted-records.jsonl"
    ):
        raise ValueError("invalid retention archive manifest")
    _identifier(manifest["node_id"])
    _uuid(manifest["controller_boot_id"])
    file_spec = manifest["files"][0]
    raw = (archive_dir / file_spec["path"]).read_bytes()
    if len(raw) != file_spec["bytes"] or _digest(raw) != file_spec["sha256"]:
        raise ValueError("retention archive file hash mismatch")
    records = []
    seen = set()
    for line in raw.splitlines():
        record = json.loads(line)
        _fields(
            record,
            {"event_id", "sha256", "body", "last_error", "last_attempt", "retention"},
        )
        event_id = _identifier(record["event_id"])
        if event_id in seen:
            raise ValueError("duplicate event_id in retention archive")
        seen.add(event_id)
        if (
            not isinstance(record["body"], str)
            or _digest(record["body"].encode("utf-8")) != record["sha256"]
            or record["retention"].get("event_id") != event_id
            or record["retention"].get("sha256") != record["sha256"]
            or record["retention"].get("stored") is not False
        ):
            raise ValueError("corrupted retention archive record")
        records.append(record)
    if (
        len(records) != manifest["unaccepted_count"]
        or len(manifest.get("central_stored", [])) != manifest["central_stored_count"]
    ):
        raise ValueError("retention archive count mismatch")
    return manifest, records


def apply_retention_archive(
    database, archive_dir, *, lookup_receipt, lookup_camera, now=None
):
    """검증된 보존 묶음과 현재 중앙 상태를 재대조해 기저장 건은 committed, 미저장 옛 세대 건은 held로 마감한다."""
    manifest, records = verify_retention_archive(archive_dir)
    database = Path(database).resolve(strict=True)
    info = database.lstat()
    source = manifest["source"]
    if (
        str(database) != source.get("database")
        or info.st_dev != source.get("device")
        or info.st_ino != source.get("inode")
    ):
        raise ValueError("source database identity changed since archive build")

    node_id = manifest["node_id"]
    expected_boot_id = manifest["controller_boot_id"]
    checked_now = time.time() if now is None else now
    fd = acquire_delivery_lock(database)
    try:
        context = EdgeResultContext(database, clock=lambda: checked_now)
        try:
            active = context.db.execute(
                "SELECT session_id FROM current WHERE id=1"
            ).fetchone()
            if active and active["session_id"] is not None:
                raise ValueError("active result session must end before retention")
            committed = held = resumed = 0
            for expected_receipt in manifest["central_stored"]:
                event_id = _identifier(expected_receipt["event_id"])
                live = lookup_receipt(node_id, event_id)
                if (
                    not isinstance(live, dict)
                    or live.get("stored") is not True
                    or live.get("event_id") != event_id
                    or live.get("sha256") != expected_receipt["sha256"]
                ):
                    raise ValueError("central stored receipt no longer matches")
                row = context.db.execute(
                    "SELECT state, receipt FROM node_outbox WHERE event_id=?",
                    (event_id,),
                ).fetchone()
                if row is None:
                    raise ValueError("archived outbox event missing from database")
                if row["state"] == "committed":
                    saved = json.loads(row["receipt"] or "null")
                    if saved != live:
                        raise ValueError("existing committed receipt mismatch")
                    resumed += 1
                else:
                    context.confirm(live)
                    committed += 1

            cameras = {}
            for record in records:
                event_id = record["event_id"]
                if lookup_receipt(node_id, event_id) is not None:
                    raise ValueError(
                        "central receipt appeared; rebuild retention archive"
                    )
                payload = json.loads(record["body"])
                camera_id = _identifier(payload["edge"]["camera_id"])
                if camera_id not in cameras:
                    cameras[camera_id] = lookup_camera(camera_id)
                live_retention = classify_unaccepted_retention(
                    node_id,
                    {
                        "event_id": event_id,
                        "sha256": record["sha256"],
                        "payload": payload,
                    },
                    cameras[camera_id],
                    expected_boot_id=expected_boot_id,
                    now=checked_now,
                )
                if live_retention["reason"] != record["retention"]["reason"]:
                    raise ValueError("retention classification changed; rebuild archive")
                row = context.db.execute(
                    "SELECT body, sha256, state FROM node_outbox WHERE event_id=?",
                    (event_id,),
                ).fetchone()
                if (
                    row is None
                    or row["body"] != record["body"]
                    or row["sha256"] != record["sha256"]
                ):
                    raise ValueError("local outbox original changed")
                if row["state"] == "held":
                    context.retain_unaccepted(event_id, record["retention"])
                    resumed += 1
                else:
                    context.retain_unaccepted(event_id, record["retention"])
                    held += 1
            return {"committed": committed, "held": held, "resumed": resumed}
        finally:
            context.close()
    finally:
        os.close(fd)


def _clients_from_config(path: Path):
    data = _private_json(path)
    _fields(
        data, {"controller_url", "controller_ca_file", "reader_token", "node_token"}
    )
    for key in ("reader_token", "node_token"):
        if not isinstance(data[key], str) or not re.fullmatch(
            r"[A-Za-z0-9_-]{32,128}", data[key]
        ):
            raise ValueError(f"invalid {key}")
    reader = RegistryClient(
        data["controller_url"],
        data["reader_token"],
        ca_file=data["controller_ca_file"],
    )
    node = RegistryClient(
        data["controller_url"],
        data["node_token"],
        ca_file=data["controller_ca_file"],
    )
    return reader, node


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--node-id", required=True)
    parser.add_argument("--controller-config", type=Path, required=True)
    parser.add_argument("--expected-boot-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    os.umask(0o077)
    reader, node = _clients_from_config(args.controller_config)
    lookup_receipt, lookup_camera = http_controller_adapters(
        reader, node, args.node_id
    )
    manifest = build_retention_archive(
        args.database,
        args.node_id,
        args.output,
        lookup_receipt=lookup_receipt,
        lookup_camera=lookup_camera,
        expected_boot_id=args.expected_boot_id,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
