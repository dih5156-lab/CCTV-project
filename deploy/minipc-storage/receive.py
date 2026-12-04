#!/usr/bin/env python3
"""Ubuntu 전용 계정의 CCTV-Data에 검증된 파일 묶음과 저장 영수증을 보존한다."""

from __future__ import annotations

import argparse
import base64
import fcntl
import hashlib
import json
import os
import re
import shutil
import stat
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

MAX_BATCH = 2 * 1024 * 1024
MAX_JSON = 256 * 1024
MIN_FREE = 2 * 1024**3
# 담당권 기록은 검색용 탐지 데이터와 섞지 않고 원문 보관 파일로 받는다.
FILE_NAME = re.compile(r"(detections|sensors|appearances|owner-records)\.jsonl|images/[a-f0-9]{64}\.(jpg|jpeg|png)")


def plain_path(path):
    # 허용 계정 안에서도 업로드된 링크를 따라 다른 경로에 쓰지 않는다.
    for part in (*reversed(path.parents), path):
        if stat.S_ISLNK(part.lstat().st_mode):
            raise ValueError("symlink rejected")


def sync_dir(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def make_dir(path):
    plain_path(path.parent)
    try:
        path.mkdir(mode=0o700)
        sync_dir(path.parent)
    except FileExistsError:
        pass
    plain_path(path)
    if not path.is_dir():
        raise ValueError("directory required")


def read_file(path, limit):
    plain_path(path)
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
            after.st_size, after.st_mtime_ns, after.st_ctime_ns
        ) or len(data) != before.st_size:
            raise ValueError("file changed during validation")
        os.fsync(stream.fileno())
    return data


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def read_json(path):
    return json.loads(read_file(path, MAX_JSON), object_pairs_hook=unique_object)


def write_json(path, value, temporary_dir=None):
    plain_path(path.parent)
    if path.exists() or path.is_symlink():
        read_file(path, MAX_JSON)
    temporary_dir = temporary_dir or path.parent
    plain_path(temporary_dir)
    descriptor, temporary = tempfile.mkstemp(prefix=".write-", dir=temporary_dir)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write((json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode())
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        sync_dir(path.parent)
        if temporary_dir != path.parent:
            sync_dir(temporary_dir)
    finally:
        Path(temporary).unlink(missing_ok=True)


def read_manifest(directory, batch_id, manifest_hash):
    raw = read_file(directory / "manifest.json", MAX_JSON)
    if hashlib.sha256(raw).hexdigest() != manifest_hash:
        raise ValueError("manifest hash mismatch")
    manifest = json.loads(raw, object_pairs_hook=unique_object)
    if not isinstance(manifest, dict) or type(manifest.get("version")) is not int or manifest["version"] != 1 or manifest.get("batch_id") != batch_id:
        raise ValueError("manifest identity mismatch")
    files = manifest.get("files")
    if not isinstance(files, list) or not 1 <= len(files) <= 32:
        raise ValueError("file count outside limit")
    names, total = set(), 0
    for item in files:
        if not isinstance(item, dict) or set(item) != {"path", "bytes", "sha256"}:
            raise ValueError("invalid file entry")
        name, size, digest = item["path"], item["bytes"], item["sha256"]
        if not isinstance(name, str) or not FILE_NAME.fullmatch(name) or name in names:
            raise ValueError("unsafe or duplicate file name")
        if type(size) is not int or not 0 < size <= MAX_BATCH or not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise ValueError("invalid size/hash")
        total += size
        if total > MAX_BATCH:
            raise ValueError("batch exceeds limit")
        data = read_file(directory / name, MAX_BATCH)
        if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("file size/hash mismatch")
        names.add(name)
    for entry in directory.iterdir():
        plain_path(entry)
        if entry.name == "images" and entry.is_dir():
            for image in entry.iterdir():
                if "images/" + image.name not in names:
                    raise ValueError("unexpected image entry")
            sync_dir(entry)
        elif entry.name not in names | {"manifest.json", "receipt.json"}:
            raise ValueError("unexpected file")
    sync_dir(directory)
    return manifest


def receipt_path(receipt, batch_id, manifest_hash):
    if not isinstance(receipt, dict) or receipt.get("batch_id") != batch_id or receipt.get("manifest_sha256") != manifest_hash:
        raise ValueError("conflicting batch identity")
    if receipt.get("status") not in {"preparing", "stored"}:
        raise ValueError("invalid receipt status")
    saved = datetime.fromisoformat(receipt["stored_at"])
    relative = saved.strftime("%Y/%m/%d/%H/%H%M%S_") + f"{saved.microsecond // 1000:03d}_{batch_id}"
    if saved.utcoffset() != timedelta(hours=9) or receipt.get("relative_path") != relative:
        raise ValueError("invalid stored date/time path")
    return relative


def finish(root, destination, receipt):
    # 최종 ACK는 archive와 batch 색인 영수증이 모두 영속화된 뒤에만 반환한다.
    stored = {**receipt, "status": "stored"}
    # 강제 종료의 임시 JSON은 archive 밖에 두어 다음 Status의 원문 검증을 막지 않는다.
    write_json(destination / "receipt.json", stored, root / ".receipts")
    write_json(root / ".receipts" / (receipt["batch_id"] + ".json"), stored)
    return stored


def receive(action, batch_id, manifest_hash, root):
    if action not in {"Status", "Commit"} or not re.fullmatch(r"[a-f0-9]{32}", batch_id) or not re.fullmatch(r"[a-f0-9]{64}", manifest_hash):
        raise ValueError("invalid action or batch identity")
    root = Path(root)
    # 제어 이력은 기존 웹 검색 자료와 분리해 구형 조회기의 파일 형식과 충돌하지 않는다.
    if root not in {Path.home() / "CCTV-Data", Path.home() / "CCTV-Owner-Archive"} or not root.is_absolute():
        raise ValueError("only home CCTV-Data or CCTV-Owner-Archive is allowed")
    make_dir(root)
    info = root.stat()
    if info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("storage root must be private and owned by receiver")
    for name in (".incoming", ".receipts"):
        make_dir(root / name)
    descriptor = os.open(root / ".archive.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    with os.fdopen(descriptor, "a") as lock:
        info = os.fstat(lock.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("invalid lock file")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        index = root / ".receipts" / (batch_id + ".json")
        receipt = None
        if index.exists() or index.is_symlink():
            receipt = read_json(index)
            destination = root / receipt_path(receipt, batch_id, manifest_hash)
            if destination.exists() or destination.is_symlink():
                manifest = read_manifest(destination, batch_id, manifest_hash)
                if receipt.get("files") != manifest["files"]:
                    raise ValueError("receipt files mismatch")
                sync_dir(root / ".incoming")
                sync_dir(destination.parent)
                return finish(root, destination, receipt)
            if receipt["status"] == "stored":
                raise ValueError("previously stored directory is missing")
        if shutil.disk_usage(root).free < MIN_FREE + MAX_BATCH:
            raise ValueError("less than 2 GiB free; original retained")
        incoming = root / ".incoming" / batch_id
        make_dir(incoming)
        if action == "Status":
            return {"status": "upload_required", "batch_id": batch_id, "manifest_sha256": manifest_hash}
        manifest = read_manifest(incoming, batch_id, manifest_hash)
        if receipt is None:
            saved = datetime.now(timezone(timedelta(hours=9)))
            relative = saved.strftime("%Y/%m/%d/%H/%H%M%S_") + f"{saved.microsecond // 1000:03d}_{batch_id}"
            receipt = {"status": "preparing", "batch_id": batch_id, "manifest_sha256": manifest_hash,
                       "stored_at": saved.isoformat(timespec="milliseconds"), "timezone": "Asia/Seoul",
                       "relative_path": relative, "files": manifest["files"]}
        elif receipt.get("files") != manifest["files"]:
            raise ValueError("receipt files mismatch")
        destination = root / receipt_path(receipt, batch_id, manifest_hash)
        current = root
        for part in Path(receipt["relative_path"]).parts[:-1]:
            current /= part
            make_dir(current)
        if destination.exists() or destination.is_symlink():
            raise ValueError("destination already exists")
        write_json(index, receipt)
        os.rename(incoming, destination)
        sync_dir(incoming.parent)
        sync_dir(destination.parent)
        return finish(root, destination, receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action", choices=("Status", "Commit"), required=True)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--manifest-hash", required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        receipt = receive(args.action, args.batch_id, args.manifest_hash, args.root)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"storage rejected: {error}", file=sys.stderr)
        return 1
    print(base64.b64encode(json.dumps(receipt, ensure_ascii=False).encode()).decode("ascii"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
