"""종료 세션 이어 송신과 시험 미전송분 마감 표식이 서로 맞물리는지 확인한다."""

import fcntl
import importlib
import json
import os
import sqlite3
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

KIT = Path(__file__).resolve().parents[1] / "deploy/jetson-acd"


def _serve(monkeypatch):
    monkeypatch.syspath_prepend(str(KIT))
    for name in ("topology", "serve", "seal_legacy_backlog"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    return importlib.import_module("serve")


def _session_folder(
    home,
    name,
    *,
    closed=True,
    cleanup_ok=True,
    sealed=False,
    drained=False,
    unsent=1,
    pending_rows=0,
    tamper_ack_sha=False,
    recovery_enabled=True,
):
    folder = home / name
    service = folder / "service-camera_100"
    (service / "minipc-state" / "s1").mkdir(parents=True)
    if recovery_enabled:
        (folder / "minipc-recovery-enabled").touch(mode=0o600)
    (service / "minipc-storage.json").write_text("{}")
    db = sqlite3.connect(service / "results-context.sqlite3")
    db.execute("CREATE TABLE node_outbox (event_id TEXT, sha256 TEXT, state TEXT, body TEXT, receipt TEXT)")
    ack = sqlite3.connect(service / "minipc-state" / "s1" / "archived.sqlite3")
    ack.execute("CREATE TABLE storage_acks (event_id TEXT, sha TEXT, confirmed_at REAL)")
    for i in range(3):
        eid = f"e{i}"
        sha = f"{i:064x}"
        db.execute(
            "INSERT INTO node_outbox VALUES (?,?,?,?,?)",
            (eid, sha, "committed", json.dumps({"kind": "event"}), json.dumps({"decision": "accepted"})),
        )
        if i >= unsent:
            ack_sha = ("f" * 64) if (tamper_ack_sha and i == 2) else sha
            ack.execute("INSERT INTO storage_acks VALUES (?,?,?)", (eid, ack_sha, 1_700_000_000.0))
    for p in range(pending_rows):
        db.execute(
            "INSERT INTO node_outbox VALUES (?,?,?,?,?)",
            (f"p{p}", "0" * 64, "pending", json.dumps({"kind": "event"}), None),
        )
    db.commit(), ack.commit(), db.close(), ack.close()
    if closed:
        (folder / "cleanup.json").write_text(json.dumps({"local_process_cleanup": cleanup_ok}))
    if sealed:
        (folder / "minipc-sealed.json").write_text("{}")
    if drained:
        (service / "minipc-legacy-drained.json").write_text('{"ledger_verified": true}')
    return folder


def test_new_stack_continues_ended_sessions_until_idle(monkeypatch, tmp_path):
    serve = _serve(monkeypatch)
    current = tmp_path / "product-acd-jetson-a-now"
    current.mkdir()
    pending = _session_folder(tmp_path, "product-acd-jetson-a-old1")
    _session_folder(tmp_path, "product-acd-jetson-a-unmarked", recovery_enabled=False)
    _session_folder(tmp_path, "product-acd-jetson-a-sealed", sealed=True)
    _session_folder(tmp_path, "product-acd-jetson-a-done", drained=True)
    _session_folder(tmp_path, "product-acd-jetson-a-open", closed=False)
    _session_folder(tmp_path, "product-acd-jetson-b-other")
    session = object.__new__(serve.Session)
    session.home, session.root, session.node = tmp_path, current, "jetson-a"
    session.python, session.application = Path("/usr/bin/python3"), tmp_path / "app"
    session.stop = threading.Event()
    # 봉인·완료·미종료·다른 노드 세션은 이어 송신 대상이 아니다.
    assert [s.parent.name for s, _, _ in session.legacy_sessions()] == ["product-acd-jetson-a-old1"]
    session.recover_closed_receipts = lambda database: None
    statuses = iter(["stored"] * 16 + ["idle", "verified"])
    calls = []

    def fake_command(args, *, timeout=30):
        calls.append(args)
        status = next(statuses)
        body = {"status": "checked", "sessions": [], "ledger_verified": status == "verified"}
        return SimpleNamespace(stdout=(json.dumps(body) + "\n").encode())

    session.command = fake_command
    for _ in range(17):
        assert session.drain_legacy_once() == {"product-acd-jetson-a-old1/service-camera_100": "progress"}
    assert session.drain_legacy_once() == {"product-acd-jetson-a-old1/service-camera_100": "drained"}
    assert (pending / "service-camera_100/minipc-legacy-drained.json").stat().st_mode & 0o777 == 0o600
    # 완료 표식 뒤에는 다시 송신기를 띄우지 않는다.
    assert session.drain_legacy_once() == {} and len(calls) == 18


def test_closed_receipt_lookup_passes_unstored_ids_and_confirms_only_matching_node(monkeypatch, tmp_path):
    from src.services import edge_node_agent
    from src.services.edge_result_context import EdgeResultContext

    serve = _serve(monkeypatch)
    tmp_path.chmod(0o700)
    database = tmp_path / "results-context.sqlite3"
    (tmp_path / "node.token").write_text("local-fixture")
    (tmp_path / "node.token").chmod(0o600)
    context = EdgeResultContext(database, create=True)
    try:
        with context.db:
            for index in range(18):
                context.db.execute(
                    "INSERT INTO node_outbox(event_id,body,sha256) VALUES(?,?,?)",
                    (f"e{index}", json.dumps({"edge": {"node_id": "jetson-a"}}), "a" * 64),
                )
        seen = []

        def request(method, path):
            assert method == "GET" and path.startswith("/v1/nodes/jetson-a/receipts/")
            eid = path.rsplit("/", 1)[1]
            seen.append(eid)
            if eid == "e16":
                return 200, {"event_id": eid, "sha256": "a" * 64, "stored": True, "decision": "accepted"}
            return 404, {}

        monkeypatch.setattr(edge_node_agent, "RegistryClient", lambda *a, **kw: SimpleNamespace(request=request))
        session = object.__new__(serve.Session)
        session.ip, session.auth, session.node = "127.0.0.1", tmp_path, "jetson-a"
        session.stop, session.receipt_positions = threading.Event(), {}
        session.recover_closed_receipts(database)
        session.recover_closed_receipts(database)
        assert seen == [f"e{i}" for i in range(18)]
        assert [r[0] for r in context.db.execute("SELECT event_id FROM node_outbox WHERE state='committed'")] == ["e16"]
    finally:
        context.close()


def test_seal_tool_keeps_ledger_and_lists_unsent(monkeypatch, tmp_path, capsys):
    _serve(monkeypatch)
    seal = importlib.import_module("seal_legacy_backlog")
    folder = _session_folder(tmp_path, "product-acd-jetson-a-old1", unsent=2)
    before = (folder / "service-camera_100/results-context.sqlite3").read_bytes()
    monkeypatch.setattr(seal.Path, "home", staticmethod(lambda: tmp_path))
    monkeypatch.setattr(seal, "running_paths", lambda: set())
    monkeypatch.setattr(sys, "argv", ["seal", "--node", "jetson-a", "--before", "2999-01-01T00:00:00+09:00"])
    seal.main()
    assert json.loads(capsys.readouterr().out.splitlines()[0])["unsent_total"] == 2
    assert not (folder / "minipc-sealed.json").exists()
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--apply"])
    seal.main()
    marker = json.loads((folder / "minipc-sealed.json").read_text())
    assert marker["unsent_count"] == 2 and marker["cameras"]["camera_100"] == {"accepted": 3, "stored": 1, "unsent": 2}
    assert (folder / "minipc-sealed-unsent.txt").read_text() == "e0\ne1\n"
    assert (folder / "service-camera_100/results-context.sqlite3").read_bytes() == before


def test_prune_sessions_enforces_72h_drained_running_and_sealed_guards(monkeypatch, tmp_path):
    _serve(monkeypatch)
    monkeypatch.delitem(sys.modules, "prune_sessions", raising=False)
    pruner = importlib.import_module("prune_sessions")

    old_ts = 1_700_000_000.0
    now = old_ts + 73 * 3600

    def _age(folder, ts):
        for path in [folder, *folder.rglob("*")]:
            os.utime(path, (ts, ts))

    ready = _session_folder(tmp_path, "product-acd-jetson-a-ready", closed=True, drained=True, unsent=0)
    _age(ready, old_ts)
    recent = _session_folder(tmp_path, "product-acd-jetson-a-recent", closed=True, drained=True, unsent=0)
    _age(recent, now - 3600)
    running = _session_folder(tmp_path, "product-acd-jetson-a-run", closed=True, drained=True, unsent=0)
    _age(running, old_ts)
    unsent = _session_folder(tmp_path, "product-acd-jetson-a-unsent", closed=True, drained=True, unsent=1)
    _age(unsent, old_ts)
    sealed = _session_folder(tmp_path, "product-acd-jetson-a-sealed", closed=True, sealed=True, unsent=2)
    _age(sealed, old_ts)
    # 봉인 표식을 오늘 새로 써서 폴더·표식 mtime이 최신이어도 실제 세션 종료(cleanup.json) 기준으로 72시간을 판정한다.
    os.utime(sealed / "minipc-sealed.json", (now, now))
    os.utime(sealed, (now, now))
    undrained = _session_folder(tmp_path, "product-acd-jetson-a-undrained", closed=True, drained=False, unsent=0)
    _age(undrained, old_ts)

    live = {str(running)}
    log = tmp_path / "prune.jsonl"
    plan = pruner.prune_sessions("jetson-a", home=tmp_path, now=now, live_paths=live, log_path=log)
    assert [item["session"] for item in plan["items"]] == ["product-acd-jetson-a-ready"]
    assert plan["skipped"] == {
        "within_retention": 1,
        "running_process": 1,
        "unsent_events_remaining": 1,
        "sealed_preserved": 1,
        "not_drained": 1,
    }
    assert ready.exists() and not log.exists()

    applied = pruner.prune_sessions("jetson-a", home=tmp_path, now=now, live_paths=live, apply=True, log_path=log)
    assert applied["sessions"] == 1
    assert not ready.exists()
    assert sealed.exists() and unsent.exists() and running.exists() and recent.exists()
    assert (log.stat().st_mode & 0o777) == 0o600
    assert json.loads(log.read_text().strip())["session"] == "product-acd-jetson-a-ready"

    # --include-sealed를 명시할 때만 봉인된 시험 세션을 정리 대상으로 포함한다.
    with_sealed = pruner.prune_sessions(
        "jetson-a", home=tmp_path, now=now, include_sealed=True, live_paths=live, apply=True, log_path=log
    )
    assert [item["session"] for item in with_sealed["items"]] == ["product-acd-jetson-a-sealed"]
    assert not sealed.exists()


def test_prune_sessions_enforces_lock_cleanup_pending_sha_and_min_hours(monkeypatch, tmp_path):
    # 현장 kit/prune_sessions.py가 보존 정책의 5중 안전 조건(잠금·정상종료·미확정·SHA-256·최소 24h)을 모두 강제하는지 검증한다.
    _serve(monkeypatch)
    monkeypatch.delitem(sys.modules, "prune_sessions", raising=False)
    pruner = importlib.import_module("prune_sessions")

    old_ts = 1_700_000_000.0
    now = old_ts + 73 * 3600

    def _age(folder):
        for path in [folder, *folder.rglob("*")]:
            os.utime(path, (old_ts, old_ts))

    incomplete = _session_folder(tmp_path, "product-acd-jetson-a-badcleanup", cleanup_ok=False, drained=True, unsent=0)
    _age(incomplete)
    pending = _session_folder(tmp_path, "product-acd-jetson-a-pending", drained=True, unsent=0, pending_rows=1)
    _age(pending)
    bad_sha = _session_folder(tmp_path, "product-acd-jetson-a-badsha", drained=True, unsent=0, tamper_ack_sha=True)
    _age(bad_sha)
    locked = _session_folder(tmp_path, "product-acd-jetson-a-locked", drained=True, unsent=0)
    lock_file = locked / "service-camera_100" / "service.lock"
    lock_file.write_text("")
    _age(locked)

    with lock_file.open("r+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = pruner.prune_sessions("jetson-a", home=tmp_path, now=now, live_paths=set())
        assert plan["items"] == []
        assert plan["skipped"] == {
            "incomplete_cleanup": 1,
            "pending_outbox": 1,
            "unsent_events_remaining": 1,
            "active_lock": 1,
        }

    with pytest.raises(ValueError, match="24"):
        pruner.prune_sessions("jetson-a", home=tmp_path, hours=12, now=now, live_paths=set())
