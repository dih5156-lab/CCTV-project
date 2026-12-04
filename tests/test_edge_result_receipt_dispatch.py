"""격리 원장에서 영수증 응답 중 도착한 검출의 첫 발행을 측정한다."""

import hashlib
import json
import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.services import edge_result_dds as dds
from src.services.edge_result_context import EdgeResultContext
from src.services.edge_result_transport import EdgeResultCollector
from tests.test_edge_ownership import lab as lab
from tests.test_edge_result_transport import (
    LocalController,
    activate_node,
    sample,
    settings,
    setup_node,
)
from tests.test_edge_service import private_json


@pytest.mark.parametrize("delay", [0.0, 2.0])
def test_arrival_during_receipt(lab, tmp_path, monkeypatch, delay):
    assignment, context, service = setup_node(lab, tmp_path)
    node = assignment["node_id"]
    session = service["session_id"]
    producer = EdgeResultContext(context.path, clock=context.clock)
    stop = threading.Event()
    endpoint = MagicMock()
    endpoint.message_type = SimpleNamespace
    published = []
    arrivals = {}
    sent_while_old_pending = []
    collector = dds.EdgeDdsCollector.__new__(dds.EdgeDdsCollector)
    collector.store, collector.node_ids = lab.store, set(lab.nodes)
    controller = LocalController(lab.store, node)
    request = controller.request

    def publish(message):
        event_id = json.loads(message.data)["event"]["event_id"]
        published.append((event_id, time.monotonic()))
        if len(published) == 2:
            # 응답이 늦는 조건에서는 기존 원문을 완료로 바꾸지 않고도 새 사건이 나가야 한다.
            row = context.db.execute(
                "SELECT state, receipt FROM node_outbox WHERE event_id=?", (published[0][0],)
            ).fetchone()
            sent_while_old_pending.append(tuple(row))
        collector.accept(node, message.data)

    def enqueue_new():
        payload = sample(producer, session)
        return payload["event"]["event_id"], time.monotonic()

    def slow_receipt(method, path):
        code, receipt = request(method, path)
        if not arrivals:
            # 다른 연결에서 등록을 마친 뒤에만 GET을 지연시켜 SQLite 쓰기 시간과 분리한다.
            new_id, arrived = pool.submit(enqueue_new).result(timeout=5)
            arrivals[new_id] = arrived
            time.sleep(delay)
            marks["reply"] = time.monotonic()
        return code, receipt

    def check():
        if time.monotonic() > limit:
            raise TimeoutError("격리 송신기 진행 중단")
        if arrivals and not context.pending():
            stop.set()

    endpoint.node.create_publisher.return_value.publish.side_effect = publish
    endpoint.check.side_effect = check
    controller.request = slow_receipt
    monkeypatch.setattr(dds, "_Endpoint", lambda *args: endpoint)
    monkeypatch.setattr(dds, "RegistryClient", lambda *args, **kwargs: controller)
    config = private_json(tmp_path / "relay.json", {
        "domain_id": 83, "controller_url": "https://127.0.0.1:18443",
        "controller_ca_file": str(tmp_path / "unused.crt"), "node_token": secrets.token_hex(16),
    })
    marks = {}
    try:
        activate_node(lab, assignment, context, service, EdgeResultCollector(
            lab.store, lab.nodes, {"mqtt": settings(), "client_id": "test"}
        ))
        first_id = sample(producer, session)["event"]["event_id"]
        limit = time.monotonic() + delay + 10
        with ThreadPoolExecutor(max_workers=1) as pool:
            dds.run_dds_relay(config, context, node, stop)
        [(new_id, arrived)] = arrivals.items()
        assert [eid for eid, _ in published] == [first_id, new_id]
        first_publish = published[-1][1]
        if delay:
            assert arrived <= first_publish < marks["reply"]
            assert first_publish - arrived < delay / 2
            assert sent_while_old_pending == [("pending", None)]
        for eid in (first_id, new_id):
            body, digest, state, raw = context.db.execute(
                "SELECT body,sha256,state,receipt FROM node_outbox WHERE event_id=?", (eid,)
            ).fetchone()
            receipt = json.loads(raw)
            assert state == "committed" and receipt["stored"] and receipt["decision"] == "accepted"
            assert receipt["event_id"] == eid
            assert receipt["sha256"] == digest == hashlib.sha256(body.encode()).hexdigest()
        print(f"GET 지연 {delay:.1f}초 / 등록→첫 발행 {first_publish-arrived:.3f}초 / "
              f"첫 발행 시각 - 이전 응답 시각 {first_publish-marks['reply']:+.3f}초")
    finally:
        producer.close()
        context.close()


def test_deliver_pending_blocks_republish_after_72h_cutoff_but_still_confirms_200(lab, tmp_path):
    from src.services.edge_result_delivery import (
        RETENTION_CUTOFF_ERROR,
        RETENTION_CUTOFF_SECONDS,
        deliver_pending,
    )

    _, context, service = setup_node(lab, tmp_path)
    controller = LocalController(lab.store, "jetson-a")
    sent = []
    try:
        ev_unattempted = sample(context, service["session_id"], kind="event")
        ev_retry_404 = sample(context, service["session_id"], kind="event")
        ev_stored_200 = sample(context, service["session_id"], kind="event")
        context.record_error(ev_retry_404["event"]["event_id"], "waiting_for_central_receipt")
        context.record_error(ev_stored_200["event"]["event_id"], "waiting_for_central_receipt")
        lab.store.receive("jetson-a", ev_stored_200)

        # 72시간 경과 후에는 미저장 건 재발행을 차단하고, 중앙 기저장 건(200)은 그대로 확정한다.
        lab.clock.now += RETENTION_CUTOFF_SECONDS + 1
        deliver_pending(
            context,
            "jetson-a",
            controller,
            lambda payload: sent.append(payload["event"]["event_id"]) or "waiting_for_central_receipt",
            threading.Event(),
        )
        assert sent == []
        rows = {
            r["event_id"]: (r["state"], r["last_error"])
            for r in context.db.execute("SELECT event_id, state, last_error FROM node_outbox")
        }
        assert rows[ev_stored_200["event"]["event_id"]] == ("committed", None)
        assert rows[ev_unattempted["event"]["event_id"]] == ("pending", RETENTION_CUTOFF_ERROR)
        assert rows[ev_retry_404["event"]["event_id"]] == ("pending", RETENTION_CUTOFF_ERROR)
    finally:
        context.close()
