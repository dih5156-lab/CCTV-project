"""4폴 DB 관리 감시 기준(etcd 50/70/85%·증가율, Jetson 미저장/세션/디스크, 미니PC 30일)을 검증한다."""

import json
import sqlite3
from datetime import datetime, timedelta, timezone

from scripts.ops import check_db_health as health

KST = timezone(timedelta(hours=9))


def _make_jetson_session(home, name, *, sealed=False, unsent=0):
    folder = home / name
    service = folder / "service-camera_100"
    (service / "minipc-state" / "s1").mkdir(parents=True)
    db = sqlite3.connect(service / "results-context.sqlite3")
    db.execute("CREATE TABLE node_outbox (event_id TEXT, body TEXT, receipt TEXT)")
    ack = sqlite3.connect(service / "minipc-state" / "s1" / "archived.sqlite3")
    ack.execute("CREATE TABLE storage_acks (event_id TEXT)")
    for i in range(unsent + 1):
        eid = f"e{i}"
        db.execute(
            "INSERT INTO node_outbox VALUES (?,?,?)",
            (eid, json.dumps({"kind": "event"}), json.dumps({"decision": "accepted"})),
        )
        if i >= unsent:
            ack.execute("INSERT INTO storage_acks VALUES (?)", (eid,))
    db.commit(), ack.commit(), db.close(), ack.close()
    if sealed:
        (folder / "minipc-sealed.json").write_text("{}")
    return folder


def test_etcd_thresholds_and_growth_rate():
    quota = 8 * health.GIB
    assert health.evaluate_etcd_health(int(quota * 0.49), quota_bytes=quota)["status"] == "OK"
    assert health.evaluate_etcd_health(quota // 2, quota_bytes=quota)["status"] == "WARN"
    assert health.evaluate_etcd_health((quota * 7 + 9) // 10, quota_bytes=quota)["status"] == "ACTION"
    assert health.evaluate_etcd_health((quota * 85 + 99) // 100, quota_bytes=quota)["status"] == "CRITICAL"

    # 1시간 동안 350 MiB 증가하면 증가율 경고를 발생시킨다.
    prev = {"db_size_bytes": 1000 * health.MIB, "checked_at": 1000.0}
    res = health.evaluate_etcd_health(
        1350 * health.MIB, quota_bytes=quota, previous=prev, now=4600.0
    )
    assert res["status"] == "WARN"
    assert res["growth_mib_per_hour"] == 350.0
    assert any(a["metric"] == "growth_mib_per_hour" for a in res["alerts"])


def test_jetson_health_checks_sealed_exclusion_duration_disk_and_session_count(tmp_path):
    # 봉인된 시험 세션의 미저장 사건은 경고 대상에서 제외한다.
    _make_jetson_session(tmp_path, "product-acd-jetson-a-sealed", sealed=True, unsent=5)
    ok = health.inspect_jetson("jetson-a", home=tmp_path, now=10_000.0, free_bytes=20 * health.GIB)
    assert ok["status"] == "OK"
    assert ok["sealed_sessions"] == 1 and ok["unsealed_unsent_events"] == 0

    # 미봉인 미저장 사건이 처음 감지된 직후에는 경고하지 않고, 1시간 이상 지속 시 경고한다.
    _make_jetson_session(tmp_path, "product-acd-jetson-a-live", sealed=False, unsent=2)
    first = health.inspect_jetson("jetson-a", home=tmp_path, now=10_000.0, free_bytes=20 * health.GIB)
    assert first["status"] == "OK" and first["unsent_since"] == 10_000.0
    later = health.inspect_jetson(
        "jetson-a", home=tmp_path, previous=first, now=13_600.0, free_bytes=9 * health.GIB
    )
    metrics = {a["metric"] for a in later["alerts"]}
    assert later["status"] == "WARN"
    assert metrics == {"unsealed_unsent_events", "disk_free_bytes"}

    # 세션 폴더 40개 이상이면 경고한다.
    for i in range(40):
        (tmp_path / f"product-acd-jetson-a-s{i:02d}").mkdir()
    many = health.inspect_jetson("jetson-a", home=tmp_path, now=10_000.0, free_bytes=20 * health.GIB)
    assert any(a["metric"] == "session_folders" for a in many["alerts"])


def test_minipc_health_checks_disk_and_30_day_expired_batches(tmp_path):
    root = tmp_path / "CCTV-Data"
    receipts = root / ".receipts"
    receipts.mkdir(parents=True)
    now_dt = datetime(2026, 11, 27, 10, 0, 0, tzinfo=KST)
    fresh = now_dt - timedelta(days=10)
    expired = now_dt - timedelta(days=31)
    (receipts / ("a" * 32 + ".json")).write_text(
        json.dumps({"status": "stored", "stored_at": fresh.isoformat()})
    )
    ok = health.inspect_minipc(root, now=now_dt.timestamp(), free_bytes=20 * health.GIB)
    assert ok["status"] == "OK" and ok["stored_batches"] == 1 and ok["expired_batches"] == 0

    (receipts / ("b" * 32 + ".json")).write_text(
        json.dumps({"status": "stored", "stored_at": expired.isoformat()})
    )
    warn = health.inspect_minipc(root, now=now_dt.timestamp(), free_bytes=5 * health.GIB)
    assert warn["status"] == "WARN"
    assert warn["expired_batches"] == 1
    assert {a["metric"] for a in warn["alerts"]} == {"disk_free_bytes", "expired_batches"}
