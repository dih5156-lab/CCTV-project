"""72시간 주말 연속 관측 스크립트(run_72h_soak_monitor)의 경고 판정·보고서 집계를 검증한다."""

from scripts.ops import check_db_health as health
from scripts.ops import run_72h_soak_monitor as soak


def _sample(ts, *, db_bytes, prog_seq=100, alarms=None, db_locked=0, auto_on=True, http_status=200):
    return {
        "ts": ts,
        "at": "2026-11-27T10:00:00+09:00",
        "etcd": {
            "ok": True,
            "automatic_mode": auto_on,
            "members": [{"endpoint": "https://a:12379", "dbSize": db_bytes, "quota": 8 * health.GIB, "alarms": alarms or []}],
            "cameras": {"camera_100": {"node": "jetson-a", "epoch": 65, "pending_id": None, "prog_seq": prog_seq}},
        },
        "jetsons": {
            "jetson-a": {"ok": True, "orch": "active", "auto": "active", "db_locked": db_locked, "ssl_eof": 0, "disk_free_bytes": 15 * health.GIB, "session_folders": 10},
        },
        "minipc": {"ok": True, "disk_free_bytes": 30 * health.GIB, "http_status": http_status, "latency_ms": 120.0, "total_events": 200000},
    }


def test_evaluate_sample_detects_stall_alarm_lock_and_growth():
    s1 = _sample(1000.0, db_bytes=2 * health.GIB, prog_seq=100)
    assert soak.evaluate_sample(s1) == []

    # 같은 노드·세대에서 prog_seq 정체 + database_locked + etcd 경보 + 350MiB/h 증가를 모두 감지한다.
    s2 = _sample(
        4600.0,
        db_bytes=2 * health.GIB + 350 * health.MIB,
        prog_seq=100,
        alarms=[{"alarm": "NOSPACE"}],
        db_locked=2,
        auto_on=False,
    )
    alerts = soak.evaluate_sample(s2, s1)
    reasons = {a["reason"] for a in alerts}
    assert {"alarm_active", "growth_mib_per_hour", "automatic_mode_not_on", "progress_stalled", "database_locked"} <= reasons


def test_summarize_samples_and_markdown_report():
    s1 = _sample(1000.0, db_bytes=3 * health.GIB, prog_seq=100)
    s1["alerts"] = soak.evaluate_sample(s1)
    s2 = _sample(8200.0, db_bytes=3 * health.GIB + 200 * health.MIB, prog_seq=250)
    s2["alerts"] = soak.evaluate_sample(s2, s1)
    summary = soak.summarize_samples([s1, s2], baseline={"target_hours": 72.0})
    assert summary["verdict"] == "PASS"
    assert summary["duration_hours"] == 2.0
    assert summary["etcd_growth_mib_per_hour"] == 100.0
    assert summary["jetson_db_locked_total"] == 0
    md = soak.render_markdown_report(summary)
    assert "PASS" in md and "100.0" in md
