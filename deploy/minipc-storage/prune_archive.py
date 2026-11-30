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

# 기본 보존 기준(2026-11-30 B안 확정): 일반 검출 14일, 위험·경고 사건 90일, etcd 백업 7일, 디스크 80% 상한.
RETENTION_DAYS = 30
DEFAULT_NORMAL_DAYS = 14
DEFAULT_ALERT_DAYS = 90
DEFAULT_ARCHIVE_DAYS = 7
DEFAULT_MAX_DISK_PERCENT = 80.0
DEFAULT_TARGET_DISK_PERCENT = 75.0
# 디스크 긴급 정리 시에도 최근 24시간 묶음은 삭제하지 않아 당일 조회·재대조 안전 여유를 보장한다.
DISK_PRESSURE_FLOOR_HOURS = 24
KST = timezone(timedelta(hours=9))
BATCH = re.compile(r"[a-f0-9]{32}")
ALERT_EVENT_TYPES = frozenset({
    "fall_detected",
    "head",
    "helmet_missing",
    "no_helmet",
    "fight",
    "violence",
    "fire",
    "smoke",
    "weapon",
    "intrusion",
    "zone_entered",
    "zone_dwelling",
    "crowd_warning",
})
ALERT_SEVERITIES = frozenset({"critical", "warning", "high", "danger", "alert"})


def _event_is_alert(record):
    """저장된 JSONL 1행이 위험·경고(90일 보관) 사건인지 판별한다."""
    if not isinstance(record, dict):
        return False
    payload = record.get("payload") if isinstance(record.get("payload"), dict) else {}
    event = record.get("event") if isinstance(record.get("event"), dict) else {}
    for source in (record, event, payload):
        kind = source.get("event_type") or source.get("eventType") or source.get("type")
        if isinstance(kind, str) and kind.strip().lower() in ALERT_EVENT_TYPES:
            return True
        severity = source.get("severity") or source.get("level")
        if isinstance(severity, str) and severity.strip().lower() in ALERT_SEVERITIES:
            return True
        if source.get("rule_triggered") is True or source.get("alert") is True:
            return True
        role = source.get("record_role") or source.get("role")
        if isinstance(role, str) and role.strip().lower() == "rule":
            return True
    return False


def _batch_tier(root, relative, receipt):
    """CCTV-Data 묶음에 위험·경고 사건이 1건이라도 있으면 alert(90일), 아니면 normal(14일)로 분류한다.

    JSONL을 읽거나 파싱할 수 없는 이상 묶음은 조기 삭제를 막기 위해 보수적으로 alert로 분류한다.
    """
    jsonl_files = [item["path"] for item in receipt.get("files", []) if str(item.get("path", "")).endswith(".jsonl")]
    if not jsonl_files:
        return "normal"
    base = root / relative
    for rel_file in jsonl_files:
        path = base / rel_file
        try:
            receive.plain_path(path)
            with path.open("r", encoding="utf-8") as stream:
                for line in stream:
                    text = line.strip()
                    if not text:
                        continue
                    if _event_is_alert(json.loads(text)):
                        return "alert"
        except (OSError, ValueError, TypeError):
            return "alert"
    return "normal"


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


def expired(root, cutoff, *, now=None, normal_cutoff=None, alert_cutoff=None,
            max_disk_percent=None, target_disk_percent=None, disk_usage_fn=shutil.disk_usage):
    """영수증을 읽어 기간 만료 묶음과 디스크 상한 초과 시 우선 정리 묶음을 선별한다.

    B안 차등 보관(normal 14일 / alert 90일)에서는 14~90일 구간 또는 디스크 상한 초과 시에만
    JSONL을 읽어 불필요한 I/O를 줄인다.
    """
    receipts = root / ".receipts"
    receive.plain_path(receipts)
    normal_cut = normal_cutoff if normal_cutoff is not None else cutoff
    alert_cut = alert_cutoff if alert_cutoff is not None else cutoff
    is_owner_archive = root.name == "CCTV-Owner-Archive"
    found, retained, preparing = [], [], 0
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
        stored_dt = datetime.fromisoformat(receipt["stored_at"])
        size = sum(item["bytes"] for item in receipt["files"])
        item = {"batch_id": batch, "relative_path": relative, "stored_at": receipt["stored_at"],
                "stored_dt": stored_dt, "bytes": size, "receipt": receipt}
        if is_owner_archive or normal_cut == alert_cut:
            if stored_dt < normal_cut:
                item.update(tier="archive" if is_owner_archive else "normal", reason="expired")
                found.append(item)
            else:
                retained.append(item)
            continue
        # 14일 미만은 기간 만료 대상이 아니므로 디스크 압박 시에만 분류한다.
        if stored_dt >= normal_cut:
            retained.append(item)
            continue
        # 90일 이상 경과 묶음은 일반·위험 여부와 무관하게 만료 대상이다.
        if stored_dt < alert_cut:
            item.update(tier="expired_any", reason="expired")
            found.append(item)
            continue
        tier = _batch_tier(root, relative, receipt)
        if tier == "normal":
            item.update(tier="normal", reason="expired")
            found.append(item)
        else:
            item["tier"] = "alert"
            retained.append(item)

    # 디스크 상한(기본 80%) 초과 시 목표치(기본 75%)까지 오래된 백업 또는 일반 검출 묶음을 추가 정리한다.
    if max_disk_percent is not None and retained:
        usage = disk_usage_fn(root)
        total = int(usage.total)
        used = int(usage.used)
        scheduled_bytes = sum(entry["bytes"] for entry in found)
        projected_used = max(0, used - scheduled_bytes)
        if total > 0 and (projected_used / total) * 100.0 > max_disk_percent:
            target_pct = target_disk_percent if target_disk_percent is not None else max(1.0, max_disk_percent - 5.0)
            target_bytes = int(total * (target_pct / 100.0))
            floor_dt = (now or datetime.now(KST)) - timedelta(hours=DISK_PRESSURE_FLOOR_HOURS)
            for item in sorted(retained, key=lambda entry: (entry["stored_dt"], entry["batch_id"])):
                if projected_used <= target_bytes:
                    break
                if item["stored_dt"] >= floor_dt:
                    continue
                if is_owner_archive:
                    tier = "archive"
                else:
                    tier = item.get("tier") or _batch_tier(root, item["relative_path"], item["receipt"])
                    # 90일 미만 위험·경고 사건은 디스크 긴급 정리에서도 보호한다.
                    if tier == "alert":
                        continue
                item.update(tier=tier, reason="disk_pressure")
                found.append(item)
                projected_used = max(0, projected_used - item["bytes"])

    for item in found:
        item.pop("stored_dt", None)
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
                        "tier": item.get("tier", "normal"), "reason": item.get("reason", "expired"),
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


def prune(root, *, now=None, days=None, normal_days=None, alert_days=None,
          max_disk_percent=None, target_disk_percent=None,
          apply=False, log_path=None, wait=30.0, disk_usage_fn=shutil.disk_usage):
    """단일 보관함에서 기간 만료 및 디스크 상한 초과 묶음을 계획하거나 삭제한다.

    normal_days/alert_days가 지정되지 않으면 기존 호환을 위해 days(기본 30일)를 일괄 적용한다.
    """
    root = Path(root)
    now = now or datetime.now(KST)
    if normal_days is None and alert_days is None:
        base_days = RETENTION_DAYS if days is None else days
        normal_days = base_days
        alert_days = base_days
    else:
        normal_days = DEFAULT_NORMAL_DAYS if normal_days is None else normal_days
        alert_days = max(normal_days, DEFAULT_ALERT_DAYS if alert_days is None else alert_days)
    normal_cutoff = now - timedelta(days=normal_days)
    alert_cutoff = now - timedelta(days=alert_days)
    check_root(root)
    result = {
        "root": str(root),
        "cutoff": normal_cutoff.isoformat(),
        "normal_cutoff": normal_cutoff.isoformat(),
        "alert_cutoff": alert_cutoff.isoformat(),
        "max_disk_percent": max_disk_percent,
        "applied": bool(apply),
    }
    select_kwargs = dict(
        now=now,
        normal_cutoff=normal_cutoff,
        alert_cutoff=alert_cutoff,
        max_disk_percent=max_disk_percent,
        target_disk_percent=target_disk_percent,
        disk_usage_fn=disk_usage_fn,
    )
    if apply:
        with open_log(Path(log_path)) as log:
            with archive_lock(root, wait):
                recover(root, log, now)
            items, preparing = expired(root, normal_cutoff, **select_kwargs)
            for item in items:
                prune_one(root, item, log, now, wait)
    else:
        items, preparing = expired(root, normal_cutoff, **select_kwargs)
    result.update(
        batches=len(items),
        bytes=sum(item["bytes"] for item in items),
        disk_pressure_batches=sum(1 for item in items if item.get("reason") == "disk_pressure"),
        preparing_skipped=preparing,
        items=[{key: item[key] for key in ("batch_id", "stored_at", "bytes", "tier", "reason")} for item in items],
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--days", type=int, default=None, help="일괄 보관 일수 지정 시 B안 차등 대신 단일 기준 적용")
    parser.add_argument("--normal-days", type=int, default=DEFAULT_NORMAL_DAYS, help="일반 검출 보관 일수(기본 14)")
    parser.add_argument("--alert-days", type=int, default=DEFAULT_ALERT_DAYS, help="위험·경고 사건 보관 일수(기본 90)")
    parser.add_argument("--archive-days", type=int, default=DEFAULT_ARCHIVE_DAYS, help="CCTV-Owner-Archive 보관 일수(기본 7)")
    parser.add_argument("--max-disk-percent", type=float, default=DEFAULT_MAX_DISK_PERCENT,
                        help="디스크 사용률 상한 %(초과 시 오래된 백업·일반 검출 우선 정리, 기본 80, 0이면 비활성)")
    parser.add_argument("--target-disk-percent", type=float, default=DEFAULT_TARGET_DISK_PERCENT,
                        help="디스크 상한 초과 시 정리 목표 %(기본 75)")
    parser.add_argument("--apply", action="store_true", help="계획 대신 실제 삭제")
    parser.add_argument("--owner-archive", action="store_true", help="CCTV-Owner-Archive(etcd 이력)도 함께 정리")
    parser.add_argument("--log", type=Path, default=Path.home() / "CCTV-Storage" / "prune-archive.jsonl")
    parser.add_argument("--lock-wait", type=float, default=30.0, help="수신·조회 잠금 대기 초")
    args = parser.parse_args()
    if args.days is not None and args.days < 1:
        parser.error("--days는 1 이상")
    if args.normal_days < 1 or args.alert_days < 1 or args.archive_days < 1:
        parser.error("보관 일수는 1 이상")
    if args.alert_days < args.normal_days:
        parser.error("--alert-days는 --normal-days 이상이어야 합니다")
    max_disk = None if args.max_disk_percent <= 0 else args.max_disk_percent
    if max_disk is not None and not (10.0 <= args.target_disk_percent < max_disk <= 99.0):
        parser.error("디스크 임계값은 10 <= target < max <= 99 범위여야 합니다")
    os.umask(0o077)
    # 디스크 상한 초과 시 단기 백업(CCTV-Owner-Archive)을 먼저 비운 뒤 CCTV-Data를 검사한다.
    jobs = []
    if args.owner_archive:
        owner_root = Path.home() / "CCTV-Owner-Archive"
        if owner_root.is_dir():
            owner_days = args.days if args.days is not None else args.archive_days
            jobs.append((owner_root, dict(days=owner_days, max_disk_percent=max_disk,
                                          target_disk_percent=args.target_disk_percent)))
    data_root = Path.home() / "CCTV-Data"
    if args.days is not None:
        jobs.append((data_root, dict(days=args.days, max_disk_percent=max_disk,
                                     target_disk_percent=args.target_disk_percent)))
    else:
        jobs.append((data_root, dict(normal_days=args.normal_days, alert_days=args.alert_days,
                                     max_disk_percent=max_disk, target_disk_percent=args.target_disk_percent)))
    try:
        results = [prune(root, apply=args.apply, log_path=args.log, wait=args.lock_wait, **opts)
                   for root, opts in jobs]
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"prune stopped: {error}", file=sys.stderr)
        return 1
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
