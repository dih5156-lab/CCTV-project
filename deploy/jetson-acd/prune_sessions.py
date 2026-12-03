#!/usr/bin/env python3
"""종료·전송 완료 후 72시간이 지난 Jetson 세션 폴더를 계획하거나 안전하게 정리한다.

기본은 계획(읽기 전용)만 출력한다. `--apply`일 때만 삭제 직전 요약 로그를 0600 파일에 남긴 뒤 삭제한다.
삭제 조건(모두 만족):
1. 현재 실행 중인 프로세스 명령줄에서 참조하지 않고 `service.lock`·`minipc-state/lock`도 미점유
2. `cleanup.json` 존재 및 `local_process_cleanup=true`(정상 종료 확인)
3. 폴더 데이터 파일·최종 저장 영수증 시각이 보관 기간(기본 72시간, 최소 24시간) 경과
4. `minipc-sealed.json`으로 마감(`--include-sealed` 명시 시)되었거나, 모든 `service-*`에
   `minipc-legacy-drained.json`이 있고 `node_outbox` 미확정(`state != 'committed'`) 0건 및
   모든 승인 사건이 `storage_acks`와 ID·SHA-256 일치함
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import seal_legacy_backlog as seal  # noqa: E402

RETENTION_HOURS = 72
MIN_RETENTION_HOURS = 24
KST = timezone(timedelta(hours=9))


_MARKER_FILES = frozenset({
    "minipc-sealed.json",
    "minipc-sealed-unsent.txt",
    "minipc-legacy-drained.json",
})


def _lock_is_busy(lock_path: Path) -> bool:
    """실행 중인 서비스·송신기가 flock을 점유 중이면 True를 반환한다."""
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


def _verify_service_outbox(service: Path) -> tuple[str | None, float]:
    """단일 service-*의 미확정 outbox·승인 사건 SHA-256 영수증 대조와 최신 영수증 시각을 점검한다."""
    db_path = service / "results-context.sqlite3"
    latest_ack = 0.0
    try:
        with closing(sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)) as db:
            db.execute("PRAGMA query_only=ON")
            columns = {row[1] for row in db.execute("PRAGMA table_info(node_outbox)")}
            if not columns:
                return "outbox_read_error", latest_ack
            # 실제 EdgeResultContext 스키마에서는 미확정(pending 등) 행이 1건이라도 있으면 보존한다.
            if "state" in columns:
                pending = int(
                    db.execute("SELECT count(*) FROM node_outbox WHERE state != 'committed'").fetchone()[0]
                )
                if pending > 0:
                    return "pending_outbox", latest_ack
            has_sha = "sha256" in columns
            select_sql = (
                "SELECT event_id, sha256, body, receipt FROM node_outbox"
                if has_sha
                else "SELECT event_id, NULL, body, receipt FROM node_outbox"
            )
            if "state" in columns:
                select_sql += " WHERE state = 'committed'"
            accepted: list[tuple[str, str | None]] = []
            for event_id, sha, body_text, receipt_text in db.execute(select_sql):
                body = json.loads(body_text) if body_text else {}
                receipt = json.loads(receipt_text) if receipt_text else {}
                if body.get("kind") == "event" and receipt.get("decision") == "accepted":
                    accepted.append((str(event_id), str(sha) if sha is not None else None))
    except (sqlite3.Error, ValueError, TypeError, OSError):
        return "outbox_read_error", latest_ack

    if not accepted:
        return None, latest_ack

    acked: dict[str, str | None] = {}
    state_root = service / "minipc-state"
    if state_root.is_dir() and not state_root.is_symlink():
        try:
            for archived in sorted(state_root.glob("*/archived.sqlite3")):
                if archived.is_symlink() or not archived.is_file():
                    continue
                with closing(sqlite3.connect(archived.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)) as db:
                    db.execute("PRAGMA query_only=ON")
                    ack_cols = {row[1] for row in db.execute("PRAGMA table_info(storage_acks)")}
                    if not ack_cols:
                        continue
                    has_ack_sha = "sha" in ack_cols
                    has_ack_ts = "confirmed_at" in ack_cols
                    query = (
                        f"SELECT event_id, {'sha' if has_ack_sha else 'NULL'}, "
                        f"{'confirmed_at' if has_ack_ts else '0'} FROM storage_acks"
                    )
                    for event_id, sha, confirmed_at in db.execute(query):
                        eid = str(event_id)
                        sha_val = str(sha) if sha is not None else None
                        if eid in acked and acked[eid] != sha_val:
                            return "archived_read_error", latest_ack
                        acked[eid] = sha_val
                        ts = float(confirmed_at or 0.0)
                        if ts > latest_ack:
                            latest_ack = ts
        except (sqlite3.Error, ValueError, TypeError, OSError):
            return "archived_read_error", latest_ack

    for event_id, expected_sha in accepted:
        if event_id not in acked:
            return "unsent_events_remaining", latest_ack
        # 원장과 storage_acks 모두 해시를 갖고 있으면 동일 SHA-256까지 일치해야 삭제를 허용한다.
        if expected_sha is not None and acked[event_id] != expected_sha:
            return "unsent_events_remaining", latest_ack
    return None, latest_ack


def _folder_stats(folder: Path) -> tuple[int, float]:
    """폴더 총 바이트와 실제 세션 마지막 활동 시각을 계산한다.

    봉인·완료 표식 파일 작성으로 디렉터리 mtime이 갱신되어도 과거 종료 세션의 경과 시간을 왜곡하지 않도록
    디렉터리 자체와 표식 파일의 mtime은 제외하고 `cleanup.json` 및 데이터 파일 기준으로 판정한다.
    """
    total_bytes = 0
    latest_mtime = (folder / "cleanup.json").lstat().st_mtime
    for root, dirs, files in os.walk(folder, followlinks=False):
        root_path = Path(root)
        for name in files:
            entry = root_path / name
            try:
                info = entry.lstat()
            except OSError:
                continue
            if stat.S_ISREG(info.st_mode):
                total_bytes += info.st_size
                if name not in _MARKER_FILES and info.st_mtime > latest_mtime:
                    latest_mtime = info.st_mtime
    return total_bytes, latest_mtime


def _open_log(path: Path):
    """삭제 요약을 소유자 전용 0600 추가 로그에 남긴다."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    info = os.fstat(descriptor)
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        os.close(descriptor)
        raise ValueError("prune log must be private regular file")
    return os.fdopen(descriptor, "a", encoding="utf-8")


def _check_folder(folder: Path, live: set[str], cutoff: float, include_sealed: bool) -> tuple[dict | None, str | None]:
    """단일 세션 폴더의 삭제 가능 여부와 건너뜀 사유를 판정한다."""
    if folder.is_symlink() or not folder.is_dir():
        return None, "not_directory"
    if any(str(folder) in arg for arg in live):
        return None, "running_process"
    for service in sorted(folder.glob("service-*")):
        if service.is_symlink() or not service.is_dir():
            continue
        if _lock_is_busy(service / "service.lock") or _lock_is_busy(service / "minipc-state" / "lock"):
            return None, "active_lock"
    cleanup = folder / "cleanup.json"
    if cleanup.is_symlink() or not cleanup.is_file():
        return None, "not_closed"
    try:
        cleanup_data = json.loads(cleanup.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, "incomplete_cleanup"
    # 정상 종료 기록(local_process_cleanup=true)이 확인된 세션만 정리 대상으로 허용한다.
    if not isinstance(cleanup_data, dict) or cleanup_data.get("local_process_cleanup") is not True:
        return None, "incomplete_cleanup"

    size_bytes, latest_mtime = _folder_stats(folder)
    if latest_mtime >= cutoff:
        return None, "within_retention"

    sealed_marker = folder / "minipc-sealed.json"
    sealed = sealed_marker.is_file() and not sealed_marker.is_symlink()
    if sealed and not include_sealed:
        return None, "sealed_preserved"

    cameras, unsent = seal.summarize(folder)
    if not sealed:
        services = [s for s in sorted(folder.glob("service-*")) if (s / "results-context.sqlite3").is_file()]
        if any(not (s / "minipc-legacy-drained.json").is_file() for s in services):
            return None, "not_drained"
        for service in services:
            reason, latest_ack = _verify_service_outbox(service)
            if latest_ack > latest_mtime:
                latest_mtime = latest_ack
            if reason is not None:
                return None, reason
        if latest_mtime >= cutoff:
            return None, "within_retention"
        if unsent:
            return None, "unsent_events_remaining"

    return {
        "session": folder.name,
        "path": str(folder),
        "bytes": size_bytes,
        "latest_mtime": datetime.fromtimestamp(latest_mtime, KST).isoformat(timespec="seconds"),
        "sealed": sealed,
        "unsent_count": len(unsent),
        "cameras": cameras,
    }, None


def prune_sessions(
    node: str,
    *,
    home: Path | None = None,
    hours: int = RETENTION_HOURS,
    now: float | None = None,
    include_sealed: bool = False,
    apply: bool = False,
    log_path: Path | None = None,
    live_paths: set[str] | None = None,
) -> dict:
    """조건을 모두 만족하는 종료 세션 폴더만 계획하거나 삭제한다."""
    if hours < MIN_RETENTION_HOURS:
        raise ValueError(f"hours must be >= {MIN_RETENTION_HOURS}")
    root_home = Path(home) if home is not None else Path.home()
    checked_now = time.time() if now is None else float(now)
    cutoff = checked_now - hours * 3600
    live = seal.running_paths() if live_paths is None else live_paths

    candidates = []
    skipped: dict[str, int] = {}
    for folder in sorted(root_home.glob(f"product-acd-{node}-*")):
        item, reason = _check_folder(folder, live, cutoff, include_sealed)
        if item is None:
            skipped[reason] = skipped.get(reason, 0) + 1
        else:
            candidates.append((folder, item))

    deleted = []
    if apply and candidates:
        target_log = Path(log_path) if log_path is not None else root_home / "jetson-session-prune.jsonl"
        with _open_log(target_log) as log:
            for folder, item in candidates:
                # 삭제 직전 실행 프로세스와 미전송 건을 한 번 더 확인해 경합 삭제를 막는다.
                live_now = seal.running_paths() if live_paths is None else live_paths
                rechecked, reason = _check_folder(folder, live_now, cutoff, include_sealed)
                if rechecked is None:
                    skipped[reason] = skipped.get(reason, 0) + 1
                    continue
                record = {
                    "at": datetime.fromtimestamp(checked_now, KST).isoformat(timespec="seconds"),
                    "node": node,
                    "action": "delete_session",
                    **rechecked,
                }
                log.write(json.dumps(record, ensure_ascii=False) + "\n")
                log.flush()
                os.fsync(log.fileno())
                shutil.rmtree(folder)
                deleted.append(rechecked)

    items = deleted if apply else [item for _, item in candidates]
    return {
        "mode": "apply" if apply else "plan",
        "node": node,
        "retention_hours": hours,
        "include_sealed": include_sealed,
        "cutoff": datetime.fromtimestamp(cutoff, KST).isoformat(timespec="seconds"),
        "sessions": len(items),
        "bytes": sum(item["bytes"] for item in items),
        "skipped": skipped,
        "items": items,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--node", required=True, help="jetson-a 등 이 장비의 노드명")
    parser.add_argument("--home", type=Path, default=Path.home(), help="세션 폴더가 위치한 홈 디렉터리(기본 $HOME)")
    parser.add_argument(
        "--hours",
        type=int,
        default=RETENTION_HOURS,
        help=f"종료 후 보존 시간(기본 {RETENTION_HOURS}, 최소 {MIN_RETENTION_HOURS})",
    )
    parser.add_argument("--include-sealed", action="store_true", help="시험 마감(minipc-sealed.json) 세션도 포함")
    parser.add_argument("--apply", action="store_true", help="계획 대신 실제 삭제")
    parser.add_argument("--log", type=Path, default=Path.home() / "jetson-session-prune.jsonl")
    args = parser.parse_args()
    if args.hours < MIN_RETENTION_HOURS:
        parser.error(f"--hours는 {MIN_RETENTION_HOURS} 이상이어야 합니다")
    os.umask(0o077)
    try:
        report = prune_sessions(
            args.node,
            home=args.home,
            hours=args.hours,
            include_sealed=args.include_sealed,
            apply=args.apply,
            log_path=args.log,
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"session prune stopped: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
