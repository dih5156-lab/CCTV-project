#!/usr/bin/env python3
"""Jetson 로컬 종료 세션 폴더(product-acd-jetson-*)를 72시간 경과 및 전량 영수증 확인 후 안전 정리한다.

기본은 드라이런(계획만 출력)이며 `--apply`일 때만 삭제하고 0600 감사 로그를 남긴다.
다음 5조건을 모두 만족하지 않는 세션은 절대 삭제하지 않는다:
1) `session.json`과 `cleanup.json`(`local_process_cleanup=true`) 존재
2) `service.lock`·`minipc-state/lock` 미점유(실행 중 프로세스 없음)
3) 모든 `service-*/results-context.sqlite3`에서 미확정(`state != 'committed'`) 행 0건
4) 모든 승인 사건(`kind='event'`, `decision='accepted'`)이 `minipc-state/*/archived.sqlite3`의
   `storage_acks`에 동일 SHA-256으로 확인됨
5) 폴더·DB·최종 영수증 시각이 모두 보관 기간(기본 72시간) 이상 경과
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import sqlite3
import stat
import sys
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

KST = timezone(timedelta(hours=9))
DEFAULT_RETENTION_HOURS = 72
MIN_RETENTION_HOURS = 24
DEFAULT_PREFIX = "product-acd-jetson-"


def _is_plain_dir(path: Path) -> bool:
    try:
        info = path.lstat()
    except OSError:
        return False
    return stat.S_ISDIR(info.st_mode) and not stat.S_ISLNK(info.st_mode)


def _lock_is_busy(lock_path: Path) -> bool:
    """실행 중인 서비스·송신기가 flock을 잡고 있으면 True를 반환한다."""
    if not lock_path.exists() or lock_path.is_symlink():
        return False
    try:
        fd = os.open(lock_path, os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return True
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    finally:
        os.close(fd)


def _dir_size_bytes(directory: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(directory, followlinks=False):
        for name in files:
            try:
                total += os.lstat(os.path.join(root, name)).st_size
            except OSError:
                pass
    return total


def _collect_storage_acks(service_dir: Path) -> tuple[dict[str, tuple[str, float]], float]:
    """minipc-state 하위의 모든 archived.sqlite3에서 미니PC 저장 영수증(storage_acks)을 수집한다."""
    acked: dict[str, tuple[str, float]] = {}
    latest_ack = 0.0
    state_root = service_dir / "minipc-state"
    if not _is_plain_dir(state_root):
        return acked, latest_ack
    for child in sorted(state_root.iterdir()):
        if not _is_plain_dir(child):
            continue
        ledger = child / "archived.sqlite3"
        if not ledger.is_file() or ledger.is_symlink():
            continue
        with closing(sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            db.execute("PRAGMA query_only=ON")
            has_table = db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='storage_acks'"
            ).fetchone()
            if not has_table:
                continue
            for event_id, sha, confirmed_at in db.execute(
                "SELECT event_id, sha, confirmed_at FROM storage_acks"
            ):
                if not isinstance(event_id, str) or not isinstance(sha, str):
                    raise ValueError(f"invalid storage_acks row in {ledger}")
                ts = float(confirmed_at or 0.0)
                prev = acked.get(event_id)
                if prev is not None and prev[0] != sha:
                    raise ValueError(f"conflicting sha in storage_acks: {event_id}")
                acked[event_id] = (sha, max(ts, prev[1] if prev else 0.0))
                if ts > latest_ack:
                    latest_ack = ts
    return acked, latest_ack


def _inspect_service_dir(service_dir: Path) -> tuple[str | None, float, int]:
    """단일 service-* 폴더의 미확정·미전송 여부와 최신 시각·승인 사건 수를 점검한다."""
    for lock_path in (service_dir / "service.lock", service_dir / "minipc-state" / "lock"):
        if _lock_is_busy(lock_path):
            return "active_lock", 0.0, 0
    db_path = service_dir / "results-context.sqlite3"
    if not db_path.exists():
        return None, service_dir.stat().st_mtime, 0
    if db_path.is_symlink() or not db_path.is_file():
        return "invalid_outbox_path", 0.0, 0

    latest_ts = db_path.stat().st_mtime
    wal_path = Path(str(db_path) + "-wal")
    if wal_path.is_file():
        latest_ts = max(latest_ts, wal_path.stat().st_mtime)

    try:
        with closing(sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            db.execute("PRAGMA query_only=ON")
            has_outbox = db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='node_outbox'"
            ).fetchone()
            if not has_outbox:
                return "unrecognized_outbox_schema", latest_ts, 0
            pending_count = int(
                db.execute("SELECT count(*) FROM node_outbox WHERE state != 'committed'").fetchone()[0]
            )
            if pending_count > 0:
                return f"pending_outbox:{pending_count}", latest_ts, 0
            accepted: list[tuple[str, str]] = []
            for event_id, sha, body_text, receipt_text in db.execute(
                "SELECT event_id, sha256, body, receipt FROM node_outbox WHERE state = 'committed'"
            ):
                body = json.loads(body_text) if body_text else {}
                receipt = json.loads(receipt_text) if receipt_text else {}
                if body.get("kind") == "event" and receipt.get("decision") == "accepted":
                    accepted.append((str(event_id), str(sha)))
    except (sqlite3.Error, ValueError, TypeError, OSError):
        return "outbox_read_error", latest_ts, 0

    if not accepted:
        return None, latest_ts, 0

    try:
        acked, latest_ack = _collect_storage_acks(service_dir)
    except (sqlite3.Error, ValueError, TypeError, OSError):
        return "archived_read_error", latest_ts, len(accepted)

    latest_ts = max(latest_ts, latest_ack)
    missing = 0
    for event_id, sha in accepted:
        entry = acked.get(event_id)
        if entry is None or entry[0] != sha:
            missing += 1
    if missing > 0:
        return f"unconfirmed_minipc_events:{missing}", latest_ts, len(accepted)
    return None, latest_ts, len(accepted)


def inspect_session(session_dir: Path, *, now: float, retention_seconds: float) -> dict:
    """단일 Jetson 세션 폴더의 삭제 가능 여부와 보호 사유를 판정한다."""
    result = {"path": str(session_dir), "name": session_dir.name, "eligible": False, "reason": None}
    if not _is_plain_dir(session_dir):
        result["reason"] = "not_directory"
        return result
    session_meta = session_dir / "session.json"
    cleanup_meta = session_dir / "cleanup.json"
    if not session_meta.is_file() or session_meta.is_symlink():
        result["reason"] = "missing_session_json"
        return result
    if not cleanup_meta.is_file() or cleanup_meta.is_symlink():
        result["reason"] = "no_cleanup_json"
        return result
    try:
        cleanup = json.loads(cleanup_meta.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        result["reason"] = "invalid_cleanup_json"
        return result
    if cleanup.get("local_process_cleanup") is not True:
        result["reason"] = "incomplete_cleanup"
        return result

    latest_ts = max(session_dir.stat().st_mtime, cleanup_meta.stat().st_mtime)
    accepted_total = 0
    for child in sorted(session_dir.iterdir()):
        if not child.name.startswith("service-") or not _is_plain_dir(child):
            continue
        skip_reason, svc_ts, svc_accepted = _inspect_service_dir(child)
        latest_ts = max(latest_ts, svc_ts)
        accepted_total += svc_accepted
        if skip_reason is not None:
            result.update(reason=skip_reason, latest_ts=latest_ts, accepted_events=accepted_total)
            return result

    age_seconds = max(0.0, now - latest_ts)
    result.update(latest_ts=latest_ts, age_hours=round(age_seconds / 3600.0, 2), accepted_events=accepted_total)
    if age_seconds < retention_seconds:
        result["reason"] = "within_retention"
        return result

    result.update(eligible=True, reason="eligible", bytes=_dir_size_bytes(session_dir))
    return result


def _append_log(log_path: Path, entry: dict) -> None:
    fd = os.open(log_path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as stream:
        stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def prune_sessions(
    root: Path,
    *,
    prefix: str = DEFAULT_PREFIX,
    retention_hours: int = DEFAULT_RETENTION_HOURS,
    apply: bool = False,
    log_path: Path | None = None,
    now: float | None = None,
) -> dict:
    """root 아래의 종료 세션 폴더를 전수 검사하고 조건 충족 항목만 계획·삭제한다."""
    if retention_hours < MIN_RETENTION_HOURS:
        raise ValueError(f"retention_hours must be >= {MIN_RETENTION_HOURS}")
    root = Path(root)
    if not _is_plain_dir(root):
        raise ValueError(f"invalid root directory: {root}")
    now_ts = time.time() if now is None else float(now)
    retention_seconds = retention_hours * 3600.0

    scanned = 0
    eligible: list[dict] = []
    skipped: list[dict] = []
    for entry in sorted(root.iterdir()):
        if not entry.name.startswith(prefix) or not _is_plain_dir(entry):
            continue
        scanned += 1
        verdict = inspect_session(entry, now=now_ts, retention_seconds=retention_seconds)
        if verdict["eligible"]:
            eligible.append(verdict)
        else:
            skipped.append({"name": verdict["name"], "reason": verdict["reason"]})

    deleted: list[dict] = []
    if apply:
        audit_path = Path(log_path) if log_path is not None else (root / "prune-jetson-sessions.jsonl")
        for item in eligible:
            target = Path(item["path"])
            # 삭제 직전 한 번 더 재검증해 그사이 재생성·잠금된 세션을 보호한다.
            recheck = inspect_session(target, now=now_ts, retention_seconds=retention_seconds)
            if not recheck["eligible"]:
                skipped.append({"name": item["name"], "reason": f"recheck:{recheck['reason']}"})
                continue
            _append_log(audit_path, {
                "at": datetime.fromtimestamp(now_ts, KST).isoformat(),
                "action": "delete_session",
                "path": str(target),
                "bytes": recheck["bytes"],
                "age_hours": recheck["age_hours"],
                "accepted_events": recheck["accepted_events"],
            })
            shutil.rmtree(target)
            deleted.append(recheck)

    return {
        "root": str(root),
        "prefix": prefix,
        "retention_hours": retention_hours,
        "applied": bool(apply),
        "scanned": scanned,
        "eligible_count": len(eligible),
        "deleted_count": len(deleted),
        "reclaimed_bytes": sum(item.get("bytes", 0) for item in (deleted if apply else eligible)),
        "eligible": eligible,
        "skipped_summary": skipped,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path.home(), help="세션 폴더가 위치한 상위 디렉터리(기본 $HOME)")
    parser.add_argument("--prefix", default=DEFAULT_PREFIX, help="대상 세션 폴더 접두사")
    parser.add_argument(
        "--retention-hours",
        type=int,
        default=DEFAULT_RETENTION_HOURS,
        help="전량 영수증 확인 후 종료 세션 보관 시간(기본 72, 최소 24)",
    )
    parser.add_argument("--log", type=Path, default=Path.home() / "prune-jetson-sessions.jsonl")
    parser.add_argument("--apply", action="store_true", help="드라이런 대신 실제 삭제")
    args = parser.parse_args()
    if args.retention_hours < MIN_RETENTION_HOURS:
        parser.error(f"--retention-hours는 {MIN_RETENTION_HOURS} 이상이어야 합니다")
    os.umask(0o077)
    try:
        report = prune_sessions(
            args.root,
            prefix=args.prefix,
            retention_hours=args.retention_hours,
            apply=args.apply,
            log_path=args.log,
        )
    except (OSError, ValueError) as error:
        print(f"prune_jetson_sessions stopped: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
