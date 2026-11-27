#!/usr/bin/env python3
"""미니PC 보관함에서 저장 영수증 기준 보관 기간이 지난 사건 묶음을 계획하거나 삭제한다.

기본은 계획만 출력한다. `--apply`일 때만 묶음 폴더와 `.receipts` 영수증을 지운다.
같은 폴더의 receive.py(수신기)와 검증·잠금 규약을 공유한다.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shutil
import stat
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

# 설치 위치(~/CCTV-Storage)에서 수신기와 같은 검증 함수를 그대로 쓴다.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import receive  # noqa: E402

RETENTION_DAYS = 30
KST = timezone(timedelta(hours=9))
BATCH = re.compile(r"[a-f0-9]{32}")


def allowed_roots():
    # 수신기가 쓰는 두 보관함만 정리 대상으로 허용한다.
    return {Path.home() / "CCTV-Data", Path.home() / "CCTV-Owner-Archive"}


def check_root(root):
    if root not in allowed_roots():
        raise ValueError("only home CCTV-Data or CCTV-Owner-Archive is allowed")
    receive.plain_path(root)
    info = root.stat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("storage root must be private and owned by receiver")


def expired(root, cutoff):
    """영수증만 읽어 후보를 고른다. 삭제 직전에는 잠금 안에서 다시 검증한다."""
    receipts = root / ".receipts"
    receive.plain_path(receipts)
    found, preparing = [], 0
    with os.scandir(receipts) as entries:
        names = sorted(entry.name for entry in entries)
    for name in names:
        # 수신기의 원자적 쓰기 임시 파일은 진행 중 작업이므로 건너뛴다.
        if name.startswith(".write-"):
            continue
        if not (name.endswith(".json") and BATCH.fullmatch(name[:-5])):
            raise ValueError(f"unexpected receipt entry: {name}")
        batch = name[:-5]
        receipt = receive.read_json(receipts / name)
        relative = receive.receipt_path(receipt, batch, receipt.get("manifest_sha256"))
        # preparing은 수신기가 옮기는 도중 멈춘 묶음이라 수신기 재시도에 맡긴다.
        if receipt["status"] != "stored":
            preparing += 1
            continue
        if datetime.fromisoformat(receipt["stored_at"]) >= cutoff:
            continue
        size = sum(item["bytes"] for item in receipt["files"])
        found.append({"batch_id": batch, "relative_path": relative, "stored_at": receipt["stored_at"],
                      "bytes": size, "receipt": receipt})
    return found, preparing


@contextmanager
def archive_lock(root, wait):
    # 수신기(LOCK_EX)·조회기(LOCK_SH)와 같은 .archive.lock을 배타로 잡는다. 새로 만들지 않는다.
    path = root / ".archive.lock"
    receive.plain_path(path)
    descriptor = os.open(path, os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, "a") as lock:
        info = os.fstat(lock.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("invalid lock file")
        deadline = time.monotonic() + wait
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise ValueError("archive lock busy") from None
                time.sleep(0.05)
        yield


def open_log(path):
    # 삭제 목록은 소유자만 읽는 0600 추가 전용 로그에 남긴다.
    receive.plain_path(path.parent)
    descriptor = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    info = os.fstat(descriptor)
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        os.close(descriptor)
        raise ValueError("prune log must be private regular file")
    return os.fdopen(descriptor, "a", encoding="utf-8")


def write_log(log, entry):
    log.write(json.dumps(entry, ensure_ascii=False) + "\n")
    log.flush()
    os.fsync(log.fileno())


def remove_empty_parents(root, directory):
    # 수신기 잠금 안에서만 호출해 수신기의 날짜 폴더 생성과 겹치지 않게 한다.
    while directory != root:
        try:
            directory.rmdir()
        except OSError:
            return
        receive.sync_dir(directory.parent)
        directory = directory.parent


def recover(root, log, now):
    """이전 실행이 이동 후 멈춘 .pruning 묶음을 끝까지 정리한다(잠금 안에서 호출)."""
    pruning = root / ".pruning"
    if not pruning.exists() and not pruning.is_symlink():
        return
    receive.plain_path(pruning)
    for staged in sorted(pruning.iterdir()):
        receive.plain_path(staged)
        if not BATCH.fullmatch(staged.name):
            raise ValueError(f"unexpected pruning entry: {staged.name}")
        index = root / ".receipts" / (staged.name + ".json")
        if index.exists():
            receipt = receive.read_json(index)
            relative = receive.receipt_path(receipt, staged.name, receipt.get("manifest_sha256"))
            # 영수증이 가리키는 원문이 없을 때만 지운다. 재송신으로 새로 저장된 묶음은 보존한다.
            if not (root / relative).exists():
                write_log(log, {"at": now.isoformat(), "root": str(root), "batch_id": staged.name,
                                "relative_path": relative, "action": "recover"})
                index.unlink()
                receive.sync_dir(index.parent)
        shutil.rmtree(staged)
    receive.sync_dir(pruning)


def prune_one(root, item, log, now, wait):
    batch, relative = item["batch_id"], item["relative_path"]
    index = root / ".receipts" / (batch + ".json")
    destination = root / relative
    staged = root / ".pruning" / batch
    with archive_lock(root, wait):
        # 계획 후 바뀐 영수증·원문은 지우지 않고 전체 실행을 중단한다.
        receipt = receive.read_json(index)
        if receipt != item["receipt"]:
            raise ValueError(f"receipt changed: {batch}")
        manifest = receive.read_manifest(destination, batch, receipt["manifest_sha256"])
        if manifest["files"] != receipt["files"] or receive.read_json(destination / "receipt.json") != receipt:
            raise ValueError(f"receipt files mismatch: {batch}")
        write_log(log, {"at": now.isoformat(), "root": str(root), "batch_id": batch, "relative_path": relative,
                        "stored_at": item["stored_at"], "bytes": item["bytes"],
                        "manifest_sha256": receipt["manifest_sha256"], "action": "delete"})
        receive.make_dir(root / ".pruning")
        # 원문을 먼저 .pruning으로 옮기고 영수증을 지운다. 중간 중단은 다음 실행의 recover가 마무리한다.
        os.rename(destination, staged)
        receive.sync_dir(destination.parent)
        receive.sync_dir(staged.parent)
        index.unlink()
        receive.sync_dir(index.parent)
        remove_empty_parents(root, destination.parent)
    # .pruning 안은 수신기·조회기가 보지 않으므로 큰 삭제는 잠금 밖에서 한다.
    shutil.rmtree(staged)


def prune(root, *, now=None, days=RETENTION_DAYS, apply=False, log_path=None, wait=30.0):
    root = Path(root)
    now = now or datetime.now(KST)
    cutoff = now - timedelta(days=days)
    check_root(root)
    result = {"root": str(root), "cutoff": cutoff.isoformat(), "applied": bool(apply)}
    if apply:
        with open_log(Path(log_path)) as log:
            with archive_lock(root, wait):
                recover(root, log, now)
            items, preparing = expired(root, cutoff)
            for item in items:
                prune_one(root, item, log, now, wait)
    else:
        items, preparing = expired(root, cutoff)
    result.update(batches=len(items), bytes=sum(item["bytes"] for item in items), preparing_skipped=preparing,
                  items=[{key: item[key] for key in ("batch_id", "stored_at", "bytes")} for item in items])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--days", type=int, default=RETENTION_DAYS, help="저장 후 보관 일수(기본 30)")
    parser.add_argument("--apply", action="store_true", help="계획 대신 실제 삭제")
    parser.add_argument("--owner-archive", action="store_true", help="CCTV-Owner-Archive(etcd 이력)도 같은 기준으로 정리")
    parser.add_argument("--log", type=Path, default=Path.home() / "CCTV-Storage" / "prune-archive.jsonl")
    parser.add_argument("--lock-wait", type=float, default=30.0, help="수신·조회 잠금 대기 초")
    args = parser.parse_args()
    if args.days < 1:
        parser.error("--days는 1 이상")
    os.umask(0o077)
    roots = [Path.home() / "CCTV-Data"]
    if args.owner_archive:
        roots.append(Path.home() / "CCTV-Owner-Archive")
    try:
        results = [prune(root, days=args.days, apply=args.apply, log_path=args.log, wait=args.lock_wait)
                   for root in roots]
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"prune stopped: {error}", file=sys.stderr)
        return 1
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
