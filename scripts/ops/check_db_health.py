#!/usr/bin/env python3
"""4폴 DB 관리 기준(docs/ops/DB_MANAGEMENT.md §4)의 읽기 전용 상태·경고 점검기.

etcd 사용률/증가율, Jetson 미저장 승인 사건·세션 수·디스크 여유, 미니PC 디스크·최장 보관 일수를
읽기 전용으로 집계해 JSON 리포트를 출력한다. 운영 파일이나 DB를 수정하지 않는다.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

GIB = 1024**3
MIB = 1024**2
KST = timezone(timedelta(hours=9))

ETCD_DEFAULT_QUOTA_BYTES = 8 * GIB
ETCD_WARN_RATIO = 0.50
ETCD_ACTION_RATIO = 0.70
ETCD_CRITICAL_RATIO = 0.85
ETCD_GROWTH_WARN_MIB_PER_HOUR = 300.0

JETSON_SESSION_WARN_COUNT = 40
JETSON_MIN_FREE_BYTES = 10 * GIB
JETSON_UNSENT_WARN_SECONDS = 3600

MINIPC_MIN_FREE_BYTES = 10 * GIB
MINIPC_RETENTION_DAYS = 30

_LEVEL_RANK = {"OK": 0, "WARN": 1, "ACTION": 2, "CRITICAL": 3}


def _ro(path: Path):
    return closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=5))


def _worst_level(alerts: list[dict]) -> str:
    worst = "OK"
    for alert in alerts:
        level = alert["level"]
        if _LEVEL_RANK.get(level, 0) > _LEVEL_RANK[worst]:
            worst = level
    return worst


def evaluate_etcd_health(
    db_size_bytes: int,
    *,
    quota_bytes: int = ETCD_DEFAULT_QUOTA_BYTES,
    previous: dict | None = None,
    now: float | None = None,
) -> dict:
    """etcd 사용률(50%/70%/85%)과 시간당 증가율(300 MiB/h)을 판정한다."""
    if quota_bytes <= 0 or db_size_bytes < 0:
        raise ValueError("invalid etcd size or quota")
    checked_now = time.time() if now is None else float(now)
    ratio = db_size_bytes / quota_bytes
    alerts = []
    if ratio >= ETCD_CRITICAL_RATIO:
        alerts.append({
            "component": "etcd",
            "metric": "usage_ratio",
            "level": "CRITICAL",
            "value": round(ratio, 4),
            "threshold": ETCD_CRITICAL_RATIO,
            "action": "신규 자동 인계 중지 및 즉시 정리·compaction·defrag 필요",
        })
    elif ratio >= ETCD_ACTION_RATIO:
        alerts.append({
            "component": "etcd",
            "metric": "usage_ratio",
            "level": "ACTION",
            "value": round(ratio, 4),
            "threshold": ETCD_ACTION_RATIO,
            "action": "72시간 정리·compaction·defrag 즉시 실행",
        })
    elif ratio >= ETCD_WARN_RATIO:
        alerts.append({
            "component": "etcd",
            "metric": "usage_ratio",
            "level": "WARN",
            "value": round(ratio, 4),
            "threshold": ETCD_WARN_RATIO,
            "action": "etcd 정리 일정 점검",
        })

    growth_mib_per_hour = None
    if previous is not None:
        prev_bytes = previous.get("db_size_bytes")
        prev_at = previous.get("checked_at")
        if (
            type(prev_bytes) in (int, float)
            and type(prev_at) in (int, float)
            and checked_now > prev_at
        ):
            hours = (checked_now - prev_at) / 3600.0
            growth_mib_per_hour = ((db_size_bytes - prev_bytes) / MIB) / hours
            if growth_mib_per_hour > ETCD_GROWTH_WARN_MIB_PER_HOUR:
                alerts.append({
                    "component": "etcd",
                    "metric": "growth_mib_per_hour",
                    "level": "WARN",
                    "value": round(growth_mib_per_hour, 2),
                    "threshold": ETCD_GROWTH_WARN_MIB_PER_HOUR,
                    "action": "관측 주기·축약 설정 점검",
                })

    return {
        "component": "etcd",
        "status": _worst_level(alerts),
        "checked_at": checked_now,
        "db_size_bytes": db_size_bytes,
        "quota_bytes": quota_bytes,
        "usage_ratio": round(ratio, 4),
        "free_bytes": max(0, quota_bytes - db_size_bytes),
        "growth_mib_per_hour": None if growth_mib_per_hour is None else round(growth_mib_per_hour, 2),
        "alerts": alerts,
    }


def _count_session_unsent(folder: Path) -> int:
    unsent = 0
    for service in sorted(folder.glob("service-*")):
        database = service / "results-context.sqlite3"
        if not database.is_file() or database.is_symlink():
            continue
        acked = set()
        for archived in (service / "minipc-state").glob("*/archived.sqlite3"):
            try:
                with _ro(archived) as db:
                    if db.execute("SELECT 1 FROM sqlite_master WHERE name='storage_acks'").fetchone():
                        acked.update(row[0] for row in db.execute("SELECT event_id FROM storage_acks"))
            except sqlite3.Error:
                continue
        try:
            with _ro(database) as db:
                accepted = {
                    row[0]
                    for row in db.execute(
                        "SELECT event_id FROM node_outbox "
                        "WHERE json_extract(body,'$.kind')='event' "
                        "AND json_extract(receipt,'$.decision')='accepted'"
                    )
                }
        except sqlite3.Error:
            continue
        unsent += len(accepted - acked)
    return unsent


def inspect_jetson(
    node: str,
    *,
    home: Path | None = None,
    previous: dict | None = None,
    now: float | None = None,
    free_bytes: int | None = None,
) -> dict:
    """Jetson의 세션 폴더 수, 디스크 여유, 미봉인 미저장 승인 사건을 점검한다."""
    root_home = Path(home) if home is not None else Path.home()
    checked_now = time.time() if now is None else float(now)
    disk_free = shutil.disk_usage(root_home).free if free_bytes is None else int(free_bytes)

    folders = [f for f in sorted(root_home.glob(f"product-acd-{node}-*")) if f.is_dir() and not f.is_symlink()]
    sealed_sessions = 0
    unsealed_unsent = 0
    for folder in folders:
        if (folder / "minipc-sealed.json").is_file():
            sealed_sessions += 1
            continue
        unsealed_unsent += _count_session_unsent(folder)

    # 직전 점검에서도 미저장 승인 사건이 남아 있었다면 최초 감지 시각을 이어가 1시간 이상 지속 여부를 판정한다.
    unsent_since = None
    if unsealed_unsent > 0:
        prev_since = previous.get("unsent_since") if isinstance(previous, dict) else None
        unsent_since = float(prev_since) if type(prev_since) in (int, float) and prev_since <= checked_now else checked_now

    alerts = []
    if len(folders) >= JETSON_SESSION_WARN_COUNT:
        alerts.append({
            "component": f"jetson:{node}",
            "metric": "session_folders",
            "level": "WARN",
            "value": len(folders),
            "threshold": JETSON_SESSION_WARN_COUNT,
            "action": "prune_sessions.py로 72시간 경과 종료 세션 정리",
        })
    if disk_free < JETSON_MIN_FREE_BYTES:
        alerts.append({
            "component": f"jetson:{node}",
            "metric": "disk_free_bytes",
            "level": "WARN",
            "value": disk_free,
            "threshold": JETSON_MIN_FREE_BYTES,
            "action": "디스크 여유 10GiB 미만 — 세션 정리 실행",
        })
    if unsealed_unsent > 0 and unsent_since is not None and (checked_now - unsent_since) >= JETSON_UNSENT_WARN_SECONDS:
        alerts.append({
            "component": f"jetson:{node}",
            "metric": "unsealed_unsent_events",
            "level": "WARN",
            "value": unsealed_unsent,
            "threshold": 0,
            "duration_seconds": round(checked_now - unsent_since, 1),
            "action": "미저장 승인 사건 1시간 이상 지속 — 송신기·미니PC 연결 점검",
        })

    return {
        "component": f"jetson:{node}",
        "status": _worst_level(alerts),
        "checked_at": checked_now,
        "session_folders": len(folders),
        "sealed_sessions": sealed_sessions,
        "unsealed_unsent_events": unsealed_unsent,
        "unsent_since": unsent_since,
        "disk_free_bytes": disk_free,
        "alerts": alerts,
    }


def inspect_minipc(
    root: Path,
    *,
    retention_days: int = MINIPC_RETENTION_DAYS,
    now: float | None = None,
    free_bytes: int | None = None,
) -> dict:
    """미니PC 보관함의 디스크 여유, 저장 묶음 수, 30일 초과 묶음 수를 점검한다."""
    root = Path(root)
    checked_now = time.time() if now is None else float(now)
    disk_free = shutil.disk_usage(root).free if free_bytes is None else int(free_bytes)
    cutoff = datetime.fromtimestamp(checked_now, KST) - timedelta(days=retention_days)

    receipts_dir = root / ".receipts"
    stored_batches = 0
    expired_batches = 0
    oldest_stored_at = None
    if receipts_dir.is_dir():
        with os.scandir(receipts_dir) as entries:
            for entry in entries:
                if not entry.name.endswith(".json") or entry.name.startswith(".write-"):
                    continue
                try:
                    data = json.loads(Path(entry.path).read_bytes())
                except (OSError, ValueError):
                    continue
                if data.get("status") != "stored":
                    continue
                stored_batches += 1
                stamp = data.get("stored_at")
                if isinstance(stamp, str):
                    try:
                        parsed = datetime.fromisoformat(stamp)
                    except ValueError:
                        continue
                    if oldest_stored_at is None or parsed < oldest_stored_at:
                        oldest_stored_at = parsed
                    if parsed < cutoff:
                        expired_batches += 1

    alerts = []
    if disk_free < MINIPC_MIN_FREE_BYTES:
        alerts.append({
            "component": f"minipc:{root.name}",
            "metric": "disk_free_bytes",
            "level": "WARN",
            "value": disk_free,
            "threshold": MINIPC_MIN_FREE_BYTES,
            "action": "미니PC 디스크 여유 10GiB 미만 — 보관함 정리 확인",
        })
    if expired_batches > 0:
        alerts.append({
            "component": f"minipc:{root.name}",
            "metric": "expired_batches",
            "level": "WARN",
            "value": expired_batches,
            "threshold": 0,
            "action": f"{retention_days}일 경과 묶음 존재 — prune_archive.py 실행 확인",
        })

    return {
        "component": f"minipc:{root.name}",
        "status": _worst_level(alerts),
        "checked_at": checked_now,
        "root": str(root),
        "stored_batches": stored_batches,
        "expired_batches": expired_batches,
        "oldest_stored_at": None if oldest_stored_at is None else oldest_stored_at.isoformat(),
        "disk_free_bytes": disk_free,
        "alerts": alerts,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jetson-node", help="이 장비의 Jetson 노드명(예: jetson-a)")
    parser.add_argument("--jetson-home", type=Path, help="Jetson 홈 경로(기본 Path.home())")
    parser.add_argument("--minipc-root", type=Path, action="append", default=[], help="점검할 미니PC 보관함 경로")
    parser.add_argument("--etcd-db-size", type=int, help="etcd dbSize(bytes)")
    parser.add_argument("--etcd-quota", type=int, default=ETCD_DEFAULT_QUOTA_BYTES, help="etcd quota(bytes, 기본 8GiB)")
    parser.add_argument("--previous-report", type=Path, help="직전 점검 JSON(증가율·미저장 지속시간 계산용)")
    parser.add_argument("--no-fail", action="store_true", help="경고가 있어도 종료 코드 0 반환")
    args = parser.parse_args()

    previous_by_component = {}
    if args.previous_report and args.previous_report.is_file():
        prev_doc = json.loads(args.previous_report.read_text(encoding="utf-8"))
        for check in prev_doc.get("checks", []):
            if isinstance(check, dict) and check.get("component"):
                previous_by_component[check["component"]] = check

    checks = []
    if args.etcd_db_size is not None:
        checks.append(
            evaluate_etcd_health(
                args.etcd_db_size,
                quota_bytes=args.etcd_quota,
                previous=previous_by_component.get("etcd"),
            )
        )
    if args.jetson_node:
        checks.append(
            inspect_jetson(
                args.jetson_node,
                home=args.jetson_home,
                previous=previous_by_component.get(f"jetson:{args.jetson_node}"),
            )
        )
    for root in args.minipc_root:
        checks.append(inspect_minipc(root))

    alerts = [alert for check in checks for alert in check["alerts"]]
    overall = _worst_level(alerts)
    report = {
        "checked_at": time.time(),
        "status": overall,
        "alert_count": len(alerts),
        "checks": checks,
        "alerts": alerts,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.no_fail or overall == "OK":
        return 0
    return 2 if overall == "CRITICAL" else 1


if __name__ == "__main__":
    raise SystemExit(main())
