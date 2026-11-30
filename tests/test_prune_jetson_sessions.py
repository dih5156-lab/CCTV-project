"""Jetson 로컬 종료 세션 72시간 정리 도구(prune_jetson_sessions.py)의 5중 안전 보호 규칙을 검증한다."""

import fcntl
import json
import os
import sqlite3
from pathlib import Path

import pytest

from scripts.ops import prune_jetson_sessions as pruner


def _make_session(
    root: Path,
    name: str,
    *,
    mtime: float,
    cleanup: bool = True,
    outbox_rows: list[tuple[str, str, str, str, str]] | None = None,
    acks: list[tuple[str, str, float]] | None = None,
) -> Path:
    sdir = root / name
    sdir.mkdir(mode=0o700)
    (sdir / "session.json").write_text(json.dumps({"node_id": "jetson-b"}), encoding="utf-8")
    if cleanup:
        (sdir / "cleanup.json").write_text(json.dumps({"local_process_cleanup": True}), encoding="utf-8")
    svc = sdir / "service-camera_101"
    svc.mkdir(mode=0o700)
    (svc / "service.lock").write_bytes(b"")
    db_path = svc / "results-context.sqlite3"
    with sqlite3.connect(db_path) as db:
        db.execute(
            "CREATE TABLE node_outbox ("
            "event_id TEXT PRIMARY KEY, body TEXT NOT NULL, sha256 TEXT NOT NULL, "
            "state TEXT NOT NULL, receipt TEXT)"
        )
        for row in outbox_rows or []:
            db.execute("INSERT INTO node_outbox VALUES (?,?,?,?,?)", row)
    if acks is not None:
        st_dir = svc / "minipc-state" / "sess-uuid-1"
        st_dir.mkdir(parents=True, mode=0o700)
        with sqlite3.connect(st_dir / "archived.sqlite3") as adb:
            adb.execute(
                "CREATE TABLE storage_acks ("
                "event_id TEXT PRIMARY KEY, sha TEXT NOT NULL, confirmed_at REAL NOT NULL)"
            )
            for eid, sha, ts in acks:
                adb.execute("INSERT INTO storage_acks VALUES (?,?,?)", (eid, sha, ts))
    for path in [db_path, svc, sdir / "cleanup.json", sdir]:
        if path.exists():
            os.utime(path, (mtime, mtime))
    return sdir


def test_prune_jetson_sessions_enforces_all_safety_invariants(tmp_path):
    now = 1_800_000_000.0
    old_ts = now - 80 * 3600
    recent_ts = now - 20 * 3600
    ev_body = json.dumps({"kind": "event"})
    acc_rcpt = json.dumps({"decision": "accepted"})

    # 1) 삭제 적격: 80시간 경과 + cleanup 완료 + 승인 사건 1건이 동일 SHA로 storage_acks 확인됨
    ok_dir = _make_session(
        tmp_path, "product-acd-jetson-b-ok", mtime=old_ts,
        outbox_rows=[("e1", ev_body, "sha1", "committed", acc_rcpt)],
        acks=[("e1", "sha1", old_ts)],
    )
    # 2) 보호: 72시간 미만 최근 세션
    recent_dir = _make_session(tmp_path, "product-acd-jetson-b-recent", mtime=recent_ts)
    # 3) 보호: pending 행이 1건 남아 있음
    pending_dir = _make_session(
        tmp_path, "product-acd-jetson-b-pending", mtime=old_ts,
        outbox_rows=[("e2", ev_body, "sha2", "pending", "")],
    )
    # 4) 보호: committed 승인 사건이 storage_acks에 누락됨
    unacked_dir = _make_session(
        tmp_path, "product-acd-jetson-b-unacked", mtime=old_ts,
        outbox_rows=[("e3", ev_body, "sha3", "committed", acc_rcpt)],
        acks=[],
    )
    # 5) 보호: cleanup.json 없음 (비정상 종료 또는 실행 중)
    no_cleanup_dir = _make_session(tmp_path, "product-acd-jetson-b-running", mtime=old_ts, cleanup=False)
    # 6) 보호: 최근 영수증(20시간 전)이 찍혀 아직 72시간 미경과
    recent_ack_dir = _make_session(
        tmp_path, "product-acd-jetson-b-recentack", mtime=old_ts,
        outbox_rows=[("e4", ev_body, "sha4", "committed", acc_rcpt)],
        acks=[("e4", "sha4", recent_ts)],
    )
    # 7) 보호: flock 점유 중인 활성 세션
    locked_dir = _make_session(tmp_path, "product-acd-jetson-b-locked", mtime=old_ts)

    with (locked_dir / "service-camera_101" / "service.lock").open("r+") as lock_f:
        fcntl.flock(lock_f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # 드라이런 검증
        plan = pruner.prune_sessions(tmp_path, now=now, retention_hours=72, apply=False)
        assert plan["scanned"] == 7
        assert plan["eligible_count"] == 1
        assert plan["eligible"][0]["name"] == "product-acd-jetson-b-ok"
        assert ok_dir.exists()

        reasons = {item["name"]: item["reason"] for item in plan["skipped_summary"]}
        assert reasons["product-acd-jetson-b-recent"] == "within_retention"
        assert reasons["product-acd-jetson-b-pending"] == "pending_outbox:1"
        assert reasons["product-acd-jetson-b-unacked"] == "unconfirmed_minipc_events:1"
        assert reasons["product-acd-jetson-b-running"] == "no_cleanup_json"
        assert reasons["product-acd-jetson-b-recentack"] == "within_retention"
        assert reasons["product-acd-jetson-b-locked"] == "active_lock"

        # 실제 적용: ok_dir 1개만 삭제되고 나머지 6개는 모두 보존 + 0600 로그 기록
        log_path = tmp_path / "prune.jsonl"
        applied = pruner.prune_sessions(tmp_path, now=now, retention_hours=72, apply=True, log_path=log_path)
        assert applied["deleted_count"] == 1
        assert not ok_dir.exists()
        for keep in (recent_dir, pending_dir, unacked_dir, no_cleanup_dir, recent_ack_dir, locked_dir):
            assert keep.exists()
        assert (log_path.stat().st_mode & 0o777) == 0o600
        assert len(log_path.read_text(encoding="utf-8").splitlines()) == 1


def test_prune_jetson_sessions_rejects_retention_under_24h(tmp_path):
    with pytest.raises(ValueError):
        pruner.prune_sessions(tmp_path, retention_hours=12)
