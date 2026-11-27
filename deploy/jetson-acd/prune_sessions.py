#!/usr/bin/env python3
"""종료·전송 완료 후 72시간이 지난 Jetson 세션 폴더를 계획하거나 안전하게 정리한다.

기본은 계획(읽기 전용)만 출력한다. `--apply`일 때만 삭제 직전 요약 로그를 0600 파일에 남긴 뒤 삭제한다.
삭제 조건(모두 만족):
1. 현재 실행 중인 프로세스 명령줄에서 참조하지 않음
2. `cleanup.json` 존재(정상 종료 기록)
3. 폴더·하위 파일의 최근 수정 시각이 보관 기간(기본 72시간) 경과
4. `minipc-sealed.json`으로 마감되었거나, 모든 `service-*`에 `minipc-legacy-drained.json`이 있고
   실제 원장 대조에서도 미저장 승인 사건이 0건임
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import seal_legacy_backlog as seal  # noqa: E402

RETENTION_HOURS = 72
KST = timezone(timedelta(hours=9))


_MARKER_FILES = frozenset({
    "minipc-sealed.json",
    "minipc-sealed-unsent.txt",
    "minipc-legacy-drained.json",
})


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
    cleanup = folder / "cleanup.json"
    if cleanup.is_symlink() or not cleanup.is_file():
        return None, "not_closed"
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
    if hours < 1:
        raise ValueError("hours must be >= 1")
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
    parser.add_argument("--hours", type=int, default=RETENTION_HOURS, help="종료 후 보존 시간(기본 72)")
    parser.add_argument("--include-sealed", action="store_true", help="시험 마감(minipc-sealed.json) 세션도 포함")
    parser.add_argument("--apply", action="store_true", help="계획 대신 실제 삭제")
    parser.add_argument("--log", type=Path, default=Path.home() / "jetson-session-prune.jsonl")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        report = prune_sessions(
            args.node,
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
