"""DDS 경로의 신원·저장 경계와 MQTT/DDS 동시 송신 금지를 검사한다."""

import copy
import json
import os
import sqlite3
import threading
from unittest.mock import MagicMock

import pytest

from runners.run_edge_orchestration import build_parser
from src.services.edge_orchestrator import RegistryError
from src.services.edge_result_dds import (
    EdgeDdsCollector,
    _Endpoint,
    result_topic,
    run_dds_relay,
)
from src.services.edge_result_delivery import (
    acquire_delivery_lock,
    deliver_pending,
    reconcile_pending_receipts,
)
from tests.test_edge_ownership import lab as lab
from tests.test_edge_result_transport import LocalController, sample, setup_node
from tests.test_edge_service import private_json


def test_dds_storage_ack_preserves_original_and_rejects_topic_identity(lab, tmp_path):
    _, context, service = setup_node(lab, tmp_path)
    collector = EdgeDdsCollector.__new__(EdgeDdsCollector)
    collector.store, collector.node_ids = lab.store, set(lab.nodes)
    sent = []
    controller = LocalController(lab.store, "jetson-a")
    try:
        payload = sample(context, service["session_id"], kind="observation")
        event_id = payload["event"]["event_id"]

        def publish(value):
            sent.append(copy.deepcopy(value))
            return "waiting_for_central_receipt"

        deliver_pending(context, "jetson-a", controller, publish, threading.Event())
        assert len(context.pending()) == 1 and sent == [payload]
        collector.accept("jetson-b", json.dumps(payload))
        with pytest.raises(RegistryError, match="receipt_not_found"):
            lab.store.receipt("jetson-a", event_id)
        lab.store.db.execute("PRAGMA query_only=ON")
        with pytest.raises(sqlite3.OperationalError):
            collector.accept("jetson-a", json.dumps(payload))
        lab.store.db.execute("PRAGMA query_only=OFF")
        collector.accept("jetson-a", json.dumps(payload))
        receipt = lab.store.receipt("jetson-a", event_id)
        assert receipt["decision"] == "observed"
        original_request = controller.request
        controller.request = lambda *args: (200, dict(receipt, sha256="0" * 64))
        deliver_pending(context, "jetson-a", controller, publish, threading.Event())
        assert context.pending()
        controller.request = original_request
        deliver_pending(context, "jetson-a", controller, publish, threading.Event())
        assert context.pending() == []
        assert len(sent) == 1
        collector.accept("jetson-a", json.dumps(payload))
        assert lab.store.receipt("jetson-a", event_id) == receipt
    finally:
        context.close()


def test_delivery_drains_outage_backlog_in_bounded_batches(lab, tmp_path):
    _, context, service = setup_node(lab, tmp_path)
    controller = LocalController(lab.store, "jetson-a")
    sent = []
    stop = threading.Event()
    try:
        originals = [
            sample(context, service["session_id"], kind="observation")
            for _ in range(105)
        ]

        def publish(payload):
            sent.append(payload["event"]["event_id"])
            lab.store.receive("jetson-a", payload)
            return "waiting_for_central_receipt"

        # 정상 유입과 함께 복구할 여유를 확보하되 한 회차와 종료 응답은 제한한다.
        deliver_pending(context, "jetson-a", controller, publish, stop)
        assert len(sent) == 100
        stop.set()
        deliver_pending(context, "jetson-a", controller, publish, stop)
        assert len(sent) == 100
        stop.clear()
        for _ in range(3):
            deliver_pending(context, "jetson-a", controller, publish, stop)
        assert context.pending() == []
        assert set(sent) == {item["event"]["event_id"] for item in originals}
        assert len(sent) == len(originals)
    finally:
        context.close()


@pytest.mark.parametrize("raw", ["null", "[]", "{", "x" * 49153, '{"kind":NaN}'])
def test_dds_malformed_original_is_quarantined_without_receipt(lab, raw):
    collector = EdgeDdsCollector.__new__(EdgeDdsCollector)
    collector.store, collector.node_ids = lab.store, set(lab.nodes)
    collector.accept("jetson-a", raw)
    row = lab.store.db.execute("SELECT topic,total_bytes FROM rejected_mqtt").fetchone()
    assert row["topic"] == "dds:" + result_topic("jetson-a")
    assert row["total_bytes"] == len(raw.encode())


def test_delivery_lock_is_shared_by_transports_and_release_allows_restart(tmp_path):
    path = tmp_path / "results.sqlite3"
    fd = acquire_delivery_lock(path)
    try:
        with pytest.raises(BlockingIOError):
            acquire_delivery_lock(path)
    finally:
        os.close(fd)
    os.close(acquire_delivery_lock(path))
    lock = tmp_path / "results.sqlite3.delivery.lock"
    lock.unlink()
    lock.symlink_to(tmp_path / "other")
    with pytest.raises(OSError):
        acquire_delivery_lock(path)
    assert not (tmp_path / "other").exists()


def test_ros_node_encoding_preserves_distinct_existing_ids():
    assert len({result_topic(value) for value in ["a-b", "a_b", "a.b", "A-b"]}) == 4
    assert all(
        part.replace("_", "a").isalnum()
        for part in result_topic("jetson-a").split("/")[1:]
    )


@pytest.mark.parametrize(
    "setting,value",
    [
        ("ROS_SECURITY_ENABLE", "false"),
        ("ROS_SECURITY_STRATEGY", "Permissive"),
        ("ROS_SECURITY_KEYSTORE", ""),
        ("RMW_IMPLEMENTATION", "rmw_cyclonedds_cpp"),
    ],
)
def test_dds_cannot_disable_security_or_change_rmw(monkeypatch, setting, value):
    for key, expected in {
        "ROS_SECURITY_ENABLE": "true",
        "ROS_SECURITY_STRATEGY": "Enforce",
        "ROS_SECURITY_KEYSTORE": "/not-used",
        "RMW_IMPLEMENTATION": "rmw_fastrtps_cpp",
    }.items():
        monkeypatch.setenv(key, expected)
    monkeypatch.setenv(setting, value)
    with pytest.raises(ValueError, match="SROS2"):
        _Endpoint(73, "/soma/controller")


@pytest.mark.parametrize("domain", [-1, 233, True, "73"])
def test_dds_domain_must_be_explicit_integer(domain):
    with pytest.raises(ValueError, match="domain_id"):
        _Endpoint(domain, "/soma/controller")


def test_cli_refuses_dual_controller_transport():
    with pytest.raises(SystemExit) as error:
        build_parser().parse_args(
            [
                "controller",
                "--bind",
                "127.0.0.1",
                "--state-dir",
                "unused",
                "--credentials",
                "unused",
                "--cert",
                "unused",
                "--key",
                "unused",
                "--result-mqtt",
                "mqtt.json",
                "--result-dds",
                "dds.json",
            ]
        )
    assert error.value.code == 2


def test_sidecar_observation_runs_without_ros_and_recovers_storage_error(
    tmp_path, monkeypatch
):
    from runners import run_edge_orchestration as runner
    from src.services import edge_service

    owned, server = MagicMock(), MagicMock()
    owned.boot_id = "fixture-boot"
    owned.capture_observation.side_effect = [
        sqlite3.OperationalError("busy"),
        None,
        None,
    ]
    server.__enter__.return_value = server
    server.server_port = 12345
    stop = threading.Event()
    elapsed = [0]

    def handle_request():
        elapsed[0] += 1
        if elapsed[0] == 3:
            stop.set()

    server.handle_request.side_effect = handle_request
    monkeypatch.setattr(runner.time, "monotonic", lambda: elapsed[0])
    monkeypatch.setattr(edge_service, "ServiceManifest", MagicMock())
    monkeypatch.setattr(
        edge_service, "EdgeServiceSupervisor", MagicMock(return_value=owned)
    )
    monkeypatch.setattr(
        edge_service, "create_service_server", MagicMock(return_value=server)
    )
    credentials = private_json(
        tmp_path / "credentials.json",
        {"reader_token": "r" * 32, "control_token": "c" * 32},
    )
    args = build_parser().parse_args(
        [
            "service",
            "--node-id",
            "jetson-a",
            "--manifest",
            "unused.json",
            "--state-dir",
            str(tmp_path / "state"),
            "--credentials",
            str(credentials),
            "--enable-results",
            "--result-sidecar",
        ]
    )
    runner.run_service(args, stop)
    assert owned.capture_observation.call_count == 3
    assert owned.tick.call_count == 3
    owned.close.assert_called_once_with()


@pytest.mark.parametrize(
    "variable", ["ROS_SECURITY_ENCLAVE_OVERRIDE", "ROS_SECURITY_LOOKUP_DIRECTORY"]
)
def test_dds_rejects_global_security_path_override(monkeypatch, variable):
    for key, value in {
        "ROS_SECURITY_ENABLE": "true",
        "ROS_SECURITY_STRATEGY": "Enforce",
        "ROS_SECURITY_KEYSTORE": "/not-used",
        "RMW_IMPLEMENTATION": "rmw_fastrtps_cpp",
        variable: "/other",
    }.items():
        monkeypatch.setenv(key, value)
    with pytest.raises(ValueError, match="overrides"):
        _Endpoint(73, "/soma/controller")


@pytest.mark.parametrize("selected", [[], ["jetson-a", "jetson-a"], ["jetson-d"], "jetson-a", None, [{}]])
def test_collector_rejects_invalid_or_unissued_subscription(tmp_path, selected):
    path = tmp_path / "dds.json"
    private_json(path, {"domain_id": 83, "node_ids": selected})
    with pytest.raises(ValueError, match="authorized subset"):
        EdgeDdsCollector.from_file(path, object(), {"jetson-a", "jetson-c"})


@pytest.mark.parametrize("selected", [None, ["jetson-c"]])
def test_collector_subscribes_only_configured_authorized_nodes(tmp_path, monkeypatch, selected):
    endpoint = MagicMock()
    monkeypatch.setattr("src.services.edge_result_dds._Endpoint", lambda *args: endpoint)
    path = tmp_path / "dds.json"
    data = {"domain_id": 83}
    if selected is not None:
        data["node_ids"] = selected
    private_json(path, data)
    collector = EdgeDdsCollector.from_file(path, object(), {"jetson-a", "jetson-c"})
    expected = selected or ["jetson-a", "jetson-c"]
    assert collector.node_ids == set(expected)
    assert [call.args[1] for call in endpoint.node.create_subscription.call_args_list] == [
        result_topic(node) for node in expected]


def test_shutdown_reconciliation_confirms_late_central_receipt_without_republishing_backlog(
    lab, tmp_path
):
    assignment, context, service = setup_node(lab, tmp_path)
    collector = EdgeDdsCollector.__new__(EdgeDdsCollector)
    collector.store, collector.node_ids = lab.store, set(lab.nodes)
    # 활성화 완료 상태를 준비한다.
    first = sample(context, service["session_id"], kind="observation")
    collector.accept("jetson-a", json.dumps(first))
    context.confirm(lab.store.receipt("jetson-a", first["event"]["event_id"]))
    activation = context.activate(
        service["session_id"],
        {
            "command_id": "activate-a",
            "expected_activation_id": None,
            "activation_id": assignment["activation_id"],
        },
    )
    lab.store.activate(
        assignment["assignment_id"],
        {
            "request_id": "activate-a",
            "controller_boot_id": lab.store.boot_id,
            "session_id": service["session_id"],
            **activation,
        },
    )
    try:
        # 과거 중앙 미저장 대기 171건을 시뮬레이션한다.
        historical_ids = []
        for _ in range(171):
            old_item = sample(context, service["session_id"])
            old_id = old_item["event"]["event_id"]
            context.record_error(old_id, "waiting_for_central_receipt")
            historical_ids.append(old_id)
        before_historical = {
            row["event_id"]: (row["body"], row["sha256"], row["last_error"], row["last_attempt"])
            for row in context.db.execute(
                "SELECT event_id, body, sha256, last_error, last_attempt FROM node_outbox WHERE state='pending'"
            )
        }
        assert len(before_historical) == 171

        # 시간 경과 후 현재 세션의 마지막 이벤트 1건이 발행되고 직후 종료가 시작된다.
        lab.clock.now += 120.0
        latest = sample(context, service["session_id"])
        latest_id = latest["event"]["event_id"]
        context.record_error(latest_id, "waiting_for_central_receipt")

        queried = []
        base_controller = LocalController(lab.store, "jetson-a")
        fake_mono = [10.0]

        def delayed_sleep(seconds):
            fake_mono[0] += seconds
            # 첫 폴링 대기 중 비동기 DDS 수집기가 중앙 저장소에 커밋을 마친다.
            if latest_id in queried:
                collector.accept("jetson-a", json.dumps(latest))

        class TrackingController:
            def request(self, method, path):
                event_id = path.rsplit("/", 1)[1]
                queried.append(event_id)
                return base_controller.request(method, path)

        reconcile_pending_receipts(
            context,
            "jetson-a",
            TrackingController(),
            grace_timeout=2.0,
            poll_interval=0.2,
            monotonic=lambda: fake_mono[0],
            sleep=delayed_sleep,
        )

        # 마지막 1건은 committed(accepted)로 확정되고, 과거 171건은 각 1회 조회 후 원문·시각 불변으로 보존된다.
        latest_row = context.db.execute(
            "SELECT state, receipt FROM node_outbox WHERE event_id=?", (latest_id,)
        ).fetchone()
        assert latest_row["state"] == "committed"
        assert json.loads(latest_row["receipt"])["decision"] == "accepted"
        assert queried[:2] == [latest_id, latest_id]
        assert sum(1 for eid in queried if eid in before_historical) == 171

        after_historical = {
            row["event_id"]: (row["body"], row["sha256"], row["last_error"], row["last_attempt"])
            for row in context.db.execute(
                "SELECT event_id, body, sha256, last_error, last_attempt FROM node_outbox WHERE state='pending'"
            )
        }
        assert after_historical == before_historical
    finally:
        context.close()


def test_run_dds_relay_reconciles_in_flight_receipt_before_closing_endpoint(
    lab, tmp_path, monkeypatch
):
    _, context, service = setup_node(lab, tmp_path)
    collector = EdgeDdsCollector.__new__(EdgeDdsCollector)
    collector.store, collector.node_ids = lab.store, set(lab.nodes)
    payload = sample(context, service["session_id"], kind="observation")
    event_id = payload["event"]["event_id"]

    events = []
    stop = threading.Event()
    endpoint = MagicMock()
    endpoint.message_type = lambda data: MagicMock(data=data)

    def publish_dds(msg):
        events.append("published")
        # DDS 발행 직후 비동기로 중앙에 도착하고 동시에 종료 신호가 들어오는 경계를 재현한다.
        collector.accept("jetson-a", msg.data)
        stop.set()

    endpoint.node.create_publisher.return_value.publish.side_effect = publish_dds
    endpoint.close.side_effect = lambda: events.append("endpoint_closed")

    controller = LocalController(lab.store, "jetson-a")
    original_request = controller.request

    def tracked_request(method, path):
        code, body = original_request(method, path)
        if code == 200:
            events.append("receipt_confirmed")
        return code, body

    controller.request = tracked_request
    monkeypatch.setattr("src.services.edge_result_dds._Endpoint", lambda *args: endpoint)
    monkeypatch.setattr(
        "src.services.edge_result_dds.RegistryClient", lambda *args, **kwargs: controller
    )
    config = private_json(
        tmp_path / "relay.json",
        {
            "domain_id": 83,
            "controller_url": "https://127.0.0.1:18443",
            "controller_ca_file": str(tmp_path / "ca.crt"),
            "node_token": "t" * 32,
        },
    )
    try:
        run_dds_relay(config, context, "jetson-a", stop)
        assert context.pending() == []
        row = context.db.execute(
            "SELECT state FROM node_outbox WHERE event_id=?", (event_id,)
        ).fetchone()
        assert row["state"] == "committed"
        assert events == ["published", "receipt_confirmed", "endpoint_closed"]
        # 송신 잠금이 정상 해제되어 재획득 가능해야 한다.
        os.close(acquire_delivery_lock(context.path))
    finally:
        context.close()


def test_deliver_pending_skips_duplicate_republish_during_in_flight_grace_and_retries_after_expiry(
    lab, tmp_path
):
    _, context, service = setup_node(lab, tmp_path)
    collector = EdgeDdsCollector.__new__(EdgeDdsCollector)
    collector.store, collector.node_ids = lab.store, set(lab.nodes)
    controller = LocalController(lab.store, "jetson-a")
    sent = []
    stop = threading.Event()
    try:
        payload = sample(context, service["session_id"], kind="observation")
        event_id = payload["event"]["event_id"]

        def publish(value):
            sent.append(value["event"]["event_id"])
            return "waiting_for_central_receipt"

        deliver_pending(context, "jetson-a", controller, publish, stop)
        assert sent == [event_id]

        # 유예 창(1.5초) 안에는 영수증만 조회하고 중복 발행을 일으키지 않는다.
        for delta in (0.8, 0.5):
            lab.clock.now += delta
            deliver_pending(context, "jetson-a", controller, publish, stop)
            assert sent == [event_id]

        # 유예 창이 지나도 영수증이 없으면 재발행하고, 직후 영수증이 도착하면 다음 주기에 즉시 확정한다.
        lab.clock.now += 0.3
        deliver_pending(context, "jetson-a", controller, publish, stop)
        assert sent == [event_id, event_id]

        collector.accept("jetson-a", json.dumps(payload))
        lab.clock.now += 1.0
        deliver_pending(context, "jetson-a", controller, publish, stop)
        assert context.pending() == []
        assert sent == [event_id, event_id]
    finally:
        context.close()


def test_collector_parallel_camera_lanes_isolate_slow_camera_and_preserve_sequence_order(
    monkeypatch,
):
    endpoint = MagicMock()
    monkeypatch.setattr("src.services.edge_result_dds._Endpoint", lambda *args: endpoint)
    slow_entered = threading.Event()
    release_slow = threading.Event()
    neighbors_done = threading.Event()
    lock = threading.Lock()
    received_by_camera = {
        camera_id: []
        for camera_id in ("camera_100", "camera_101", "camera_102", "camera_200")
    }

    class FakeStore:
        @staticmethod
        def clock():
            return 1000.0

        @staticmethod
        def receive(node_id, payload):
            camera_id = payload["edge"]["camera_id"]
            seq = payload["edge"]["event_sequence"]
            if camera_id == "camera_100" and seq == 1:
                slow_entered.set()
                assert release_slow.wait(timeout=3.0)
            with lock:
                received_by_camera[camera_id].append(seq)
                if all(
                    len(received_by_camera[other]) == 3
                    for other in ("camera_101", "camera_102", "camera_200")
                ):
                    neighbors_done.set()

        @staticmethod
        def reject_mqtt(topic, payload, reason):
            raise AssertionError(f"unexpected reject: {topic} {reason}")

    monkeypatch.setattr(
        "src.services.edge_result_dds.validate_result",
        lambda node_id, payload, now: None,
    )
    collector = EdgeDdsCollector(FakeStore(), {"jetson-b"}, 83)
    collector.start()
    try:
        for seq in (1, 2, 3):
            for camera_id in ("camera_100", "camera_101", "camera_102", "camera_200"):
                collector._receive(
                    "jetson-b",
                    json.dumps(
                        {
                            "kind": "event",
                            "edge": {
                                "node_id": "jetson-b",
                                "camera_id": camera_id,
                                "event_sequence": seq,
                            },
                            "event": {"event_id": f"{camera_id}-{seq}"},
                        }
                    ),
                )
        assert slow_entered.wait(timeout=2.0)
        # camera_100 1번 항목이 블로킹 중이어도 나머지 3개 채널은 병렬로 모두 저장 완료되어야 한다.
        assert neighbors_done.wait(timeout=2.0)
        release_slow.set()
    finally:
        release_slow.set()
        collector.close()

    assert collector._stream_lanes == {
        ("jetson-b", "camera_100"): 0,
        ("jetson-b", "camera_101"): 1,
        ("jetson-b", "camera_102"): 2,
        ("jetson-b", "camera_200"): 3,
    }
    assert all(
        sequences == [1, 2, 3] for sequences in received_by_camera.values()
    )
    collector.check()


def test_deliver_pending_publishes_new_arrivals_ahead_of_slow_receipt_polling(
    lab, tmp_path
):
    _, context, service = setup_node(lab, tmp_path)
    base_controller = LocalController(lab.store, "jetson-a")
    trace = []
    stop = threading.Event()
    try:
        first = sample(context, service["session_id"], kind="event")
        first_id = first["event"]["event_id"]

        def publish(value):
            trace.append(("publish", value["event"]["event_id"]))
            return "waiting_for_central_receipt"

        class TracedController:
            @staticmethod
            def request(method, path):
                trace.append(("receipt", path.rsplit("/", 1)[1]))
                return base_controller.request(method, path)

        # 최초 발행 시에는 불필요한 404 영수증 조회를 하지 않는다.
        deliver_pending(context, "jetson-a", TracedController(), publish, stop)
        assert trace == [("publish", first_id)]

        # 기발행 항목이 영수증 대기 중일 때 새 항목이 들어오면 새 항목 발행이 영수증 폴링보다 먼저 수행된다.
        trace.clear()
        lab.clock.now += 0.5
        second = sample(context, service["session_id"], kind="observation")
        second_id = second["event"]["event_id"]
        deliver_pending(context, "jetson-a", TracedController(), publish, stop)
        assert trace == [("publish", second_id), ("receipt", first_id)]
    finally:
        context.close()


def test_dds_coalesces_only_identical_inflight_and_releases_after_failure(monkeypatch):
    monkeypatch.setattr("src.services.edge_result_dds._Endpoint", lambda *args: MagicMock())
    collector = EdgeDdsCollector(object(), {"jetson-a"}, 83)
    entered, release = threading.Event(), threading.Event()
    calls = []
    second, retried = threading.Event(), threading.Event()

    def accept(node_id, raw):
        calls.append((node_id, raw))
        if len(calls) == 1:
            entered.set()
            assert release.wait(3)
            raise sqlite3.OperationalError("busy")
        (second if len(calls) == 2 else retried).set()

    first = '{"edge":{"camera_id":"camera_100"},"event":{"event_id":"same"}}'
    changed = first.replace('"same"', '"same","extra":1')
    monkeypatch.setattr(collector, "accept", accept)
    collector.start()
    try:
        collector._receive("jetson-a", first)
        assert entered.wait(3)
        collector._receive("jetson-a", first)
        collector._receive("jetson-a", changed)
        release.set()
        assert second.wait(3)
        collector._receive("jetson-a", first)
        assert retried.wait(3)
    finally:
        release.set()
        collector.close()
    assert [raw for _, raw in calls] == [first, changed, first]


def test_dds_receipt_budget_refreshes_before_next_slow_lookup(lab, tmp_path, monkeypatch):
    _, context, service = setup_node(lab, tmp_path)
    stop = threading.Event()
    published, lookups = [], []
    ticks = [0.0]

    def publish(payload):
        published.append(payload["event"]["event_id"])
        return "waiting_for_central_receipt"

    class SlowController:
        def request(self, method, path):
            lookups.append(path)
            ticks[0] += 2
            return 404, {}

    monkeypatch.setattr("src.services.edge_result_delivery.time.monotonic", lambda: ticks[0])
    controller = SlowController()
    try:
        for _ in range(4):
            sample(context, service["session_id"], kind="event")
        deliver_pending(context, "jetson-a", controller, publish, stop)
        assert deliver_pending(context, "jetson-a", controller, publish, stop, receipt_budget=1)
        assert len(lookups) == 1
        new = sample(context, service["session_id"], kind="event")
        deliver_pending(context, "jetson-a", controller, publish, stop, receipt_budget=1)
        assert new["event"]["event_id"] in published and len(lookups) == 2
        assert len(context.pending()) == 5
    finally:
        context.close()
