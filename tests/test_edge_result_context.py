"""최초 접수 표본과 활성화 경계가 서로 다른 SQLite 연결에서도 직렬화되는지 검사한다."""

import sqlite3
import threading
import uuid

import pytest

from src.services.edge_orchestrator import RegistryError
from src.services.edge_result_context import EdgeResultContext, guard_failback_capture
from tests.test_edge_handoff import source_ledger


@pytest.fixture
def context(tmp_path):
    root = tmp_path / "private"
    root.mkdir(mode=0o700)
    store = EdgeResultContext(root / "context.sqlite3", create=True)
    identity = {
        "node_id": "jetson-b",
        "camera_id": "camera_1",
        "assignment_id": str(uuid.uuid4()),
        "epoch": 1,
        "supervisor_boot_id": str(uuid.uuid4()),
        "session_id": str(uuid.uuid4()),
    }
    store.begin(identity)
    try:
        yield store, identity
    finally:
        store.close()


def test_queued_snapshot_is_frozen_across_activation_and_reconciliation(context):
    control, identity = context
    producer = EdgeResultContext(control.path)
    session = identity["session_id"]
    try:
        queued = producer.capture(session)
        command = {
            "command_id": "activate-1",
            "activation_id": str(uuid.uuid4()),
            "expected_activation_id": None,
        }
        barrier = control.activate(session, command)
        assert barrier["sequence_floor"] == queued["edge"]["event_sequence"] == 1
        assert producer.snapshot(session) == barrier
        fresh = producer.capture(session)
        assert fresh["edge"]["event_sequence"] == 2
        assert fresh["edge"]["activation_id"] == command["activation_id"]
        assert queued["edge"]["activation_id"] is None
        assert control.activate(session, command) == barrier
        next_command = {
            "command_id": "reconcile-2",
            "activation_id": str(uuid.uuid4()),
            "expected_activation_id": command["activation_id"],
        }
        next_barrier = control.activate(session, next_command)
        assert next_barrier["sequence_floor"] == 2
        # 과거 명령 재시도의 ACK는 유지하지만 현재 토큰을 과거 값으로 되돌리지 않는다.
        assert control.activate(session, command) == barrier
        assert producer.snapshot(session) == next_barrier
        with pytest.raises(RegistryError, match="activation_changed"):
            control.activate(session, dict(command, command_id="late-old-start"))
    finally:
        producer.close()


def test_retired_session_cannot_capture_or_activate_and_sequence_survives_reconnect(
    context,
):
    store, identity = context
    session = identity["session_id"]
    first = store.capture(session)
    second = EdgeResultContext(store.path)
    try:
        assert second.capture(session)["edge"]["event_sequence"] == 2
        with pytest.raises(RegistryError, match="result_session_already_running"):
            store.begin(dict(identity, session_id=str(uuid.uuid4())))
        store.end(session)
        with pytest.raises(RegistryError, match="retired_result_session"):
            second.capture(session)
        store.begin(
            dict(
                identity,
                session_id=str(uuid.uuid4()),
                assignment_id=str(uuid.uuid4()),
                epoch=2,
            )
        )
        assert first["edge"]["session_id"] == session
        with pytest.raises(RegistryError, match="retired_result_session"):
            second.activate(
                session,
                {
                    "command_id": "late",
                    "activation_id": str(uuid.uuid4()),
                    "expected_activation_id": None,
                },
            )
    finally:
        second.close()


def test_parallel_producer_connections_have_unique_monotonic_sequences(context):
    store, identity = context
    producers = [EdgeResultContext(store.path), EdgeResultContext(store.path)]
    snapshots = []
    failures = []
    barrier = threading.Barrier(3)

    def capture(producer):
        try:
            barrier.wait()
            for _ in range(30):
                snapshots.append(producer.capture(identity["session_id"]))
        except Exception as error:
            failures.append(error)

    threads = [
        threading.Thread(target=capture, args=(producer,)) for producer in producers
    ]
    for thread in threads:
        thread.start()
    barrier.wait()
    for thread in threads:
        thread.join(timeout=10)
        assert not thread.is_alive()
    for producer in producers:
        producer.close()
    assert not failures
    assert sorted(item["edge"]["event_sequence"] for item in snapshots) == list(
        range(1, 61)
    )
    assert len({item["event_id"] for item in snapshots}) == 60


def test_no_snapshot_returned_before_commit_when_storage_fails(context):
    store, identity = context
    store.db.execute("PRAGMA query_only=ON")
    with pytest.raises(sqlite3.OperationalError):
        store.capture(identity["session_id"])
    store.db.execute("PRAGMA query_only=OFF")
    assert store.capture(identity["session_id"])["edge"]["event_sequence"] == 1


def test_reader_does_not_block_receipt_commit_and_next_capture(context):
    store, identity = context
    queued = store.enqueue(result_payload(store, identity))
    reader = sqlite3.connect(store.path)
    relay = EdgeResultContext(store.path)
    producer = EdgeResultContext(store.path)
    committing = threading.Event()
    failures = []
    relay.db.execute("PRAGMA busy_timeout=1000")
    producer.db.execute("PRAGMA busy_timeout=100")
    relay.db.set_trace_callback(
        lambda statement: committing.set() if statement == "COMMIT" else None
    )

    def confirm():
        try:
            relay.confirm(dict(queued, stored=True))
        except Exception as error:
            failures.append(error)

    thread = threading.Thread(target=confirm)
    try:
        # 느린 조회가 ACK 커밋을 붙잡아 다음 이벤트 접수까지 막는 경합을 재현한다.
        reader.execute("BEGIN")
        assert reader.execute("SELECT count(*) FROM node_outbox").fetchone()[0] == 1
        thread.start()
        assert committing.wait(2)
        captured = producer.capture(identity["session_id"])
        thread.join(timeout=2)
        assert not thread.is_alive()
        assert not failures
        assert captured["edge"]["event_sequence"] == 2
        assert store.pending() == []
    finally:
        reader.rollback()
        reader.close()
        if thread.ident is not None:
            thread.join(timeout=3)
        relay.close()
        producer.close()


@pytest.mark.parametrize("lifetime", [0, -1, float("nan"), float("inf"), 301, True])
def test_bad_lifetime_never_allocates_sequence(context, lifetime):
    store, identity = context
    with pytest.raises(ValueError):
        store.capture(identity["session_id"], lifetime=lifetime)
    assert store.capture(identity["session_id"])["edge"]["event_sequence"] == 1


def result_payload(store, identity, event_id=None):
    stamp = store.capture(identity["session_id"], event_id=event_id)
    return {
        "kind": "event",
        "edge": stamp["edge"],
        "event": {
            "event_id": stamp["event_id"],
            "camera_id": identity["camera_id"],
            "type": "person",
        },
    }


def test_preparation_upgrades_old_journal_without_changing_captures_or_outbox(context):
    store, identity = context
    payload = result_payload(store, identity, "before-upgrade")
    queued = store.enqueue(payload)
    store.close()
    with sqlite3.connect(store.path) as old:
        assert old.execute("PRAGMA journal_mode=DELETE").fetchone()[0] == "delete"
    old.close()
    reader = EdgeResultContext(store.path)
    assert reader.db.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
    reader.close()
    prepared = EdgeResultContext(store.path, create=True)
    producer = EdgeResultContext(store.path)
    try:
        assert producer.db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert producer.db.execute("PRAGMA synchronous").fetchone()[0] == 2
        assert producer.pending() == [{**queued, "payload": payload}]
        assert producer.capture(identity["session_id"], event_id="before-upgrade") == {
            "event_id": "before-upgrade", "edge": payload["edge"]
        }
        assert producer.capture(identity["session_id"])["edge"]["event_sequence"] == 2
        for suffix in ("-wal", "-shm"):
            assert store.path.with_name(store.path.name + suffix).stat().st_mode & 0o077 == 0
    finally:
        producer.close()
        prepared.close()


def test_busy_writer_still_fails_without_allocating_or_acknowledging(context):
    store, identity = context
    payload = result_payload(store, identity)
    queued = store.enqueue(payload)
    other = EdgeResultContext(store.path)
    other.db.execute("PRAGMA busy_timeout=20")
    try:
        store.db.execute("BEGIN IMMEDIATE")
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            other.capture(identity["session_id"])
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            other.confirm(dict(queued, stored=True))
        assert other.pending() == [{**queued, "payload": payload}]
        store.db.rollback()
        assert other.capture(identity["session_id"])["edge"]["event_sequence"] == 2
    finally:
        store.db.rollback()
        other.close()


def test_node_queue_needs_matching_central_storage_receipt(context):
    store, identity = context
    payload = result_payload(store, identity)
    queued = store.enqueue(payload)
    assert store.enqueue(payload) == queued
    assert len(store.pending()) == 1
    with pytest.raises(RegistryError, match="result_identity_conflict"):
        store.enqueue(dict(payload, event=dict(payload["event"], type="fall")))
    with pytest.raises(RegistryError, match="central_storage_receipt_required"):
        store.confirm(dict(queued, stored=False))
    with pytest.raises(RegistryError, match="central_receipt_mismatch"):
        store.confirm(dict(queued, stored=True, sha256="0" * 64))
    assert len(store.pending()) == 1
    store.confirm(
        dict(queued, stored=True, decision="rejected", reason="retired_assignment")
    )
    assert store.pending() == []
    assert (
        store.db.execute("SELECT state,receipt FROM node_outbox").fetchone()[0]
        == "committed"
    )


def test_queue_recovery_keeps_original_retired_capture_and_body(context):
    store, identity = context
    payload = result_payload(store, identity, "saved-original")
    assert (
        store.capture(identity["session_id"], event_id="saved-original")["edge"]
        == payload["edge"]
    )
    store.end()
    queued = store.enqueue(payload)
    reloaded = EdgeResultContext(store.path)
    try:
        assert reloaded.pending() == [{**queued, "payload": payload}]
        assert reloaded.enqueue(payload) == queued
        forged = dict(
            payload, edge=dict(payload["edge"], activation_id=str(uuid.uuid4()))
        )
        with pytest.raises(RegistryError, match="capture_identity_conflict"):
            reloaded.enqueue(forged)
        reloaded.db.execute("PRAGMA query_only=ON")
        with pytest.raises(sqlite3.OperationalError):
            reloaded.confirm(dict(queued, stored=True))
        assert len(reloaded.pending()) == 1
    finally:
        reloaded.close()


def test_pending_receipts_prioritizes_recent_in_flight_without_mutating_backlog(
    tmp_path,
):
    now = [100.0]
    root = tmp_path / "receipts"
    root.mkdir(mode=0o700)
    store = EdgeResultContext(root / "context.sqlite3", create=True, clock=lambda: now[0])
    identity = {
        "node_id": "jetson-a",
        "camera_id": "camera_101",
        "assignment_id": str(uuid.uuid4()),
        "epoch": 1,
        "supervisor_boot_id": str(uuid.uuid4()),
        "session_id": str(uuid.uuid4()),
    }
    store.begin(identity)
    try:
        # 과거 미저장 대기가 100건을 넘어도 종료 직전 발행 건이 먼저 대조 대상에 올라와야 한다.
        old_ids = []
        for index in range(120):
            payload = result_payload(store, identity, f"old-{index:03d}")
            store.enqueue(payload)
            store.record_error(f"old-{index:03d}", "waiting_for_central_receipt")
            old_ids.append(f"old-{index:03d}")
            now[0] += 0.01
        now[0] = 500.0
        unsent = result_payload(store, identity, "unsent-tail")
        store.enqueue(unsent)
        now[0] = 501.0
        latest = result_payload(store, identity, "latest-in-flight")
        store.enqueue(latest)
        store.record_error("latest-in-flight", "waiting_for_central_receipt")

        before = store.db.execute(
            "SELECT event_id, state, last_error, last_attempt FROM node_outbox ORDER BY rowid"
        ).fetchall()
        items = store.pending_receipts()
        after = store.db.execute(
            "SELECT event_id, state, last_error, last_attempt FROM node_outbox ORDER BY rowid"
        ).fetchall()

        assert len(items) == 122
        assert items[0]["event_id"] == "latest-in-flight"
        assert items[-1]["event_id"] == "unsent-tail"
        assert [tuple(r) for r in before] == [tuple(r) for r in after]
        for bad in (0, -1, 4097, True, "10"):
            with pytest.raises(ValueError, match="pending receipt limit"):
                store.pending_receipts(limit=bad)
    finally:
        store.close()


def test_retain_unaccepted_marks_held_preserving_original_and_rejecting_active_or_committed(
    context,
):
    store, identity = context
    unaccepted = result_payload(store, identity, "old-unaccepted")
    queued_old = store.enqueue(unaccepted)
    store.record_error("old-unaccepted", "waiting_for_central_receipt")
    committed_payload = result_payload(store, identity, "already-committed")
    queued_committed = store.enqueue(committed_payload)
    store.confirm(dict(queued_committed, stored=True, decision="accepted", reason="current_owner"))

    retention = {
        "stored": False,
        "retention": "central_absent_superseded",
        "event_id": "old-unaccepted",
        "sha256": queued_old["sha256"],
        "reason": "not_current_owner",
        "expired": True,
        "controller_boot_id": str(uuid.uuid4()),
        "checked_at": "2026-11-18T00:00:00.000000Z",
    }
    # 활성 세션이 아직 살아 있는 동안에는 미저장 보존 마감을 거부한다.
    with pytest.raises(RegistryError, match="active_result_session"):
        store.retain_unaccepted("old-unaccepted", retention)

    store.end(identity["session_id"])
    with pytest.raises(RegistryError, match="unaccepted_retention_requires_stored_false"):
        store.retain_unaccepted("old-unaccepted", dict(retention, stored=True))
    with pytest.raises(RegistryError, match="result_already_committed"):
        store.retain_unaccepted(
            "already-committed",
            dict(retention, event_id="already-committed", sha256=queued_committed["sha256"]),
        )

    before = store.db.execute(
        "SELECT body, sha256, last_error, last_attempt FROM node_outbox WHERE event_id='old-unaccepted'"
    ).fetchone()
    saved = store.retain_unaccepted("old-unaccepted", retention)
    assert saved == retention
    # 동일 보존 증적 재호출은 멱등이며 상충 사유는 거부한다.
    assert store.retain_unaccepted("old-unaccepted", retention) == retention
    with pytest.raises(RegistryError, match="retention_conflict"):
        store.retain_unaccepted("old-unaccepted", dict(retention, reason="expired"))

    after = store.db.execute(
        "SELECT state, body, sha256, last_error, last_attempt FROM node_outbox WHERE event_id='old-unaccepted'"
    ).fetchone()
    assert after["state"] == "held"
    assert tuple(after)[1:] == tuple(before)
    assert store.pending() == []
    assert store.pending_receipts() == []


@pytest.fixture
def failback_source(tmp_path, context):
    _, identity = context
    owner = dict(identity, activation_id=str(uuid.uuid4()), activated_at=100.0, sequence_floor=1)
    ledger = source_ledger(tmp_path, owner, lambda: 120.0)
    try:
        yield tmp_path, owner, ledger
    finally:
        ledger.close()


@pytest.mark.parametrize("reason", ["current_owner", "direct_owner_storage"])
def test_failback_checks_each_capture_and_serializes_final_cutover(failback_source, reason):
    root, owner, ledger = failback_source
    first = result_payload(ledger, owner)
    second = ledger.enqueue(result_payload(ledger, owner))
    ledger.confirm(dict(second, stored=True, decision="accepted", reason=reason))
    for enqueue in (False, True):
        if enqueue:
            ack = ledger.enqueue(first)
        with pytest.raises(RegistryError, match="source_receipt_pending"), guard_failback_capture(root, owner):
            pytest.fail("앞 순번이 미승인인 동안 전환됨")
    ledger.confirm(dict(ack, stored=True, decision="accepted", reason=reason))
    attempted, finished = threading.Event(), threading.Event()

    def incoming():
        another = EdgeResultContext(ledger.path)
        try:
            attempted.set()
            another.capture(owner["session_id"])
            finished.set()
        finally:
            another.close()

    with guard_failback_capture(root, owner, committed=lambda: False) as last:
        assert last == 3
        thread = threading.Thread(target=incoming)
        thread.start()
        assert attempted.wait(2) and not finished.wait(0.05)
    thread.join(2)
    assert finished.is_set()
    with pytest.raises(RegistryError, match="source_receipt_pending"), guard_failback_capture(root, owner):
        pytest.fail("전환 취소 후 새로 접수된 사건 누락")


@pytest.mark.parametrize("case,expected", [
    ("expired", "source_event_expired"), ("not_current_owner", "source_event_rejected"),
    ("sha", "source_receipt_mismatch"), ("body", "source_receipt_mismatch"),
    ("capture_gap", "source_capture_gap"), ("wrong_session", "source_execution_changed"),
])
def test_failback_refuses_unproven_source_events(failback_source, case, expected):
    root, owner, ledger = failback_source
    queued = ledger.enqueue(result_payload(ledger, owner))
    receipt = dict(queued, stored=True, decision="accepted", reason="current_owner",
                   received_at="1970-01-01T00:02:00+00:00")
    if case in ("expired", "not_current_owner"):
        receipt.update(decision="rejected", reason=case)
    ledger.confirm(receipt)
    with ledger.db:
        if case == "sha":
            ledger.db.execute("UPDATE node_outbox SET sha256=?", ("0"*64,))
        if case == "body":
            ledger.db.execute("UPDATE node_outbox SET body=json_set(body,'$.event.type','changed')")
        if case == "capture_gap":
            ledger.db.execute("DELETE FROM captures WHERE event_id=?", (queued["event_id"],))
    if case == "wrong_session":
        owner = dict(owner, session_id=str(uuid.uuid4()))
    with pytest.raises(RegistryError, match=expected), guard_failback_capture(root, owner):
        pytest.fail("미확인 원본을 전환 완료로 처리함")


def test_capture_between_scan_and_exclusive_lock_blocks_switch(failback_source, monkeypatch):
    import fcntl

    root, owner, ledger = failback_source
    queued = ledger.enqueue(result_payload(ledger, owner))
    ledger.confirm(dict(queued, stored=True, decision="accepted", reason="current_owner"))
    flock = fcntl.flock

    def interleave(fd, mode):
        if mode == fcntl.LOCK_EX:
            ledger.capture(owner["session_id"])
        return flock(fd, mode)

    monkeypatch.setattr(fcntl, "flock", interleave)
    with pytest.raises(RegistryError, match="source_receipt_pending"), guard_failback_capture(root, owner):
        pytest.fail("마지막 조회 직후에 도착한 사건 누락")


def test_old_capture_writer_blocks_only_normal_return(failback_source):
    root, owner, ledger = failback_source
    with ledger.db:
        ledger.db.execute("DELETE FROM commands WHERE command_id=?", ("capture-writer:" + owner["session_id"],))
    with pytest.raises(RegistryError, match="source_capture_writer_unverified"), guard_failback_capture(root, owner):
        pytest.fail("혼합 버전으로 전환함")
    assert ledger.capture(owner["session_id"])["edge"]["event_sequence"] == 2

def test_committed_source_receipt_stays_immutable_on_retry(failback_source):
    root, owner, ledger = failback_source
    queued = ledger.enqueue(result_payload(ledger, owner))
    accepted = dict(queued, stored=True, decision="accepted", reason="current_owner")
    ledger.confirm(accepted)
    ledger.confirm(accepted)
    with pytest.raises(RegistryError, match="central_receipt_conflict"):
        ledger.confirm(dict(accepted, decision="rejected", reason="not_current_owner"))
    with guard_failback_capture(root, owner) as last:
        assert last == 2

def test_closed_writer_replays_stamped_event_and_next_session_can_issue(failback_source, monkeypatch):
    root, owner, ledger = failback_source
    payload = result_payload(ledger, owner)
    ack = ledger.enqueue(payload)
    ledger.confirm(dict(ack, stored=True, decision="accepted", reason="current_owner"))
    session = owner["session_id"]
    # 운영 컨테이너는 SQLite·WAL·SHM을 읽기 전용으로, 잠금 파일만 쓰기 가능하게 연결한다.
    import sqlite3

    connect = sqlite3.connect

    def controller_read_only(path, *args, **kwargs):
        assert path.endswith("?mode=ro")
        return connect(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", controller_read_only)
        with guard_failback_capture(root, owner, durable=True) as last:
            assert last == 2
    assert ledger.path.with_suffix(".capture-lock").read_bytes() == b"!" + session.encode()
    assert ledger.capture(session) is None
    assert ledger.capture(session, event_id="late") is None
    assert ledger.capture(session, event_id=ack["event_id"])["edge"] == payload["edge"]
    assert ledger.db.execute("SELECT next_sequence FROM sessions WHERE session_id=?", (session,)).fetchone()[0] == last
    ledger.end(session)
    ident = {key: owner[key] for key in ("node_id", "camera_id", "epoch", "assignment_id", "supervisor_boot_id")}
    ident.update(epoch=owner["epoch"] + 1, session_id=str(uuid.uuid4()), assignment_id=str(uuid.uuid4()))
    ledger.begin(ident)
    assert ledger.capture(ident["session_id"])["edge"]["event_sequence"] == 1
