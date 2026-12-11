"""소켓·실측·자식 실행 없이 실제 Registry의 네 목적지 보고와 장애 경계를 검증한다."""

import json
import socket
import subprocess
import threading
import time
from copy import deepcopy
from types import SimpleNamespace

import pytest

from runners import run_edge_orchestration as runner
from src.services.edge_node_agent import JetsonNodeAgent, MultiControllerNodeAgent
from src.services.edge_orchestrator import NodeRegistry, RegistryError


@pytest.fixture(autouse=True)
def no_external(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("실제 장비·소켓·자식 실행 금지")
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket.socket, "bind", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)


class Collector:
    def __init__(self):
        self.calls = 0

    def sample(self):
        self.calls += 1
        return {"cpu_percent": self.calls, "gpu_percent": 30, "memory_percent": 40,
                "network_rx_bytes_per_second": None, "network_tx_bytes_per_second": None}


class LocalClient:
    def __init__(self, registry):
        self.registry = registry
        self.calls = []
        self.failure = None
        self.lose_ack = False

    def request(self, method, path, payload):
        self.calls.append((path, deepcopy(payload)))
        if self.failure:
            return self.failure(method, path, payload)
        try:
            result = (self.registry.register(payload) if path.endswith("register")
                      else self.registry.report("jetson-a", payload))
        except RegistryError as error:
            return error.status, {"error": error.code}
        if self.lose_ack and path.endswith("reports"):
            self.lose_ack = False
            raise TimeoutError("ACK lost after commit")
        return 200, result


@pytest.fixture
def lab(tmp_path):
    now = [time.time()]
    # 느린 DB 준비를 미래 표본으로 오인하지 않고, 장애 시험의 20초 전진은 유지한다.
    clients = {name: LocalClient(NodeRegistry(tmp_path / (name + ".db"), clock=lambda: max(now[0], time.time()),
                allow_real_resources=True, allow_remote_nodes=True)) for name in "abcd"}
    collector = Collector()
    source = JetsonNodeAgent(None, "jetson-a", collector=collector, node_ip="192.168.88.147")
    agent = MultiControllerNodeAgent(source, clients)
    return SimpleNamespace(now=now, clients=clients, agent=agent, collector=collector)


def report(client):
    return client.registry.list_nodes()[0]


def test_four_registries_receive_same_sample_and_boot(lab):
    assert lab.agent.report_once(), lab.agent.delivery_status()
    assert lab.collector.calls == 1
    rows = [report(client) for client in lab.clients.values()]
    assert all(row["report"] == rows[0]["report"] for row in rows)
    assert all(row["boot_id"] == lab.agent.boot_id and row["freshness"] == "online" for row in rows)
    assert all(status == {"last_sequence": 1, "last_error": None}
               for status in lab.agent.delivery_status().values())


def test_offline_registration_does_not_stop_other_reports(lab):
    def offline(*args):
        raise TimeoutError("offline")
    lab.clients["b"].failure = offline
    assert not lab.agent.report_once()
    first_pending = deepcopy(lab.agent.reporters["b"].pending)
    assert not lab.agent.report_once()
    assert lab.agent.reporters["b"].pending == first_pending
    assert all(report(lab.clients[name])["last_sequence"] == 2 for name in "acd")
    assert lab.agent.delivery_status()["b"]["last_sequence"] == 0
    lab.clients["b"].failure = None
    lab.now[0] = max(lab.now[0], time.time()) + 20
    assert lab.agent.report_once()
    assert report(lab.clients["b"])["freshness"] == "stale"
    assert report(lab.clients["b"])["report"] == first_pending
    lab.now[0] = time.time()
    assert lab.agent.report_once()
    assert report(lab.clients["b"])["freshness"] == "online"
    assert report(lab.clients["b"])["last_sequence"] == 4


def test_lost_ack_keeps_original_and_does_not_refresh_receipt(lab):
    client = lab.clients["b"]
    client.lose_ack = True
    assert not lab.agent.report_once()
    before = report(client)
    lab.now[0] = max(lab.now[0], time.time()) + 20
    assert lab.agent.report_once()
    after = report(client)
    assert after["report"] == before["report"]
    assert after["received_at"] == before["received_at"]
    assert after["report_count"] == 1 and after["freshness"] == "stale"
    assert report(lab.clients["a"])["last_sequence"] == 2


def test_report_404_reregisters_only_affected_destination(lab):
    assert lab.agent.report_once()
    client = lab.clients["b"]
    client.failure = lambda *args: (404, {"error": "node_not_registered"})
    assert not lab.agent.report_once()
    pending = deepcopy(lab.agent.reporters["b"].pending)
    client.failure = None
    assert lab.agent.report_once()
    assert report(client)["report"] == pending
    assert sum(path.endswith("register") for path, _ in client.calls) == 2
    assert sum(path.endswith("register") for path, _ in lab.clients["a"].calls) == 1


@pytest.mark.parametrize("answer", [None, [], {"sequence": True}, {"sequence": "1"},
                                   {"sequence": 1.0}, {"sequence": 999}])
def test_malformed_ack_is_isolated(lab, answer):
    client = lab.clients["b"]
    client.failure = lambda method, path, payload: (
        (200, client.registry.register(payload)) if path.endswith("register") else (200, answer))
    assert not lab.agent.report_once()
    assert lab.agent.reporters["b"].pending is not None
    assert report(lab.clients["c"])["last_sequence"] == 1


@pytest.mark.parametrize("answer", [None, [], {"last_sequence": True}, {"last_sequence": -1}])
def test_malformed_registration_is_isolated(lab, answer):
    lab.clients["b"].failure = lambda *args: (200, answer)
    assert not lab.agent.report_once()
    assert not lab.agent.reporters["b"].registered
    assert report(lab.clients["d"])["last_sequence"] == 1


def test_pending_conflict_is_not_renumbered(lab):
    client = lab.clients["b"]
    client.failure = lambda method, path, payload: (
        (200, {"last_sequence": 99}) if path.endswith("register")
        else (409, {"error": "stale_or_conflicting_report"}))
    assert not lab.agent.report_once()
    assert not lab.agent.report_once()
    assert lab.agent.reporters["b"].pending["sequence"] == 1
    assert lab.agent.delivery_status()["b"]["last_sequence"] == 0
    assert report(lab.clients["a"])["last_sequence"] == 2


def test_parallel_delivery_not_serial(lab):
    barrier = threading.Barrier(4, timeout=2)
    for client in lab.clients.values():
        original = client.request
        def request(method, path, payload, original=original):
            if path.endswith("reports"):
                barrier.wait()
            return original(method, path, payload)
        client.request = request
    assert lab.agent.report_once()


def test_single_agent_compatibility_and_stop(lab):
    source = JetsonNodeAgent(lab.clients["a"], "jetson-a", collector=lab.collector)
    source.run(threading.Event(), report_limit=1)
    assert source.sequence == 1 and source.last_error is None
    stop = threading.Event()
    stop.set()
    before = lab.collector.calls
    lab.agent.run(stop)
    assert lab.collector.calls == before


def private_json(tmp_path, content):
    path = tmp_path / "controllers.json"
    path.write_text(json.dumps(content))
    path.chmod(0o600)
    return path


@pytest.fixture
def cli(tmp_path, monkeypatch):
    token = tmp_path / "token"
    token.write_text("x" * 32)
    token.chmod(0o600)
    config = {name: {"url": f"https://192.168.88.{i}:18443", "ca_file": "/unused.crt",
                     "token_file": str(token)} for i, name in enumerate("abcd", 10)}
    monkeypatch.setattr(runner.ssl.SSLContext, "load_verify_locations", lambda *a, **k: None)
    return config, private_json(tmp_path, config)


def test_cli_four_controllers_uses_bounded_verified_clients(cli):
    _, path = cli
    args = runner.build_parser().parse_args(["agent", "--node-id", "jetson-a", "--node-ip",
                                            "192.168.88.147", "--controllers-config", str(path)])
    clients, single = runner.reporting_clients(args)
    assert single is None and len(clients) == 4
    assert all(client.timeout == 1 and client.context.check_hostname for client in clients.values())
    args.controller = "https://192.168.88.147:18443"
    with pytest.raises(ValueError, match="mutually exclusive"):
        runner.reporting_clients(args)


@pytest.mark.parametrize("case", ["empty", "too_many", "duplicate", "http", "extra", "bad_type"])
def test_cli_invalid_configuration_before_request(cli, case):
    config, path = cli
    if case == "empty":
        config = {}
    elif case == "too_many":
        config["e"] = config["a"]
    elif case == "duplicate":
        config["b"]["url"] = config["a"]["url"] + "/"
    elif case == "http":
        config["a"]["url"] = "http://127.0.0.1:18443"
    elif case == "extra":
        config["a"]["password"] = "forbidden"
    else:
        config["a"]["token_file"] = None
    path.write_text(json.dumps(config))
    args = SimpleNamespace(controllers_config=path, controller=None, ca_file=None, token_file=None)
    with pytest.raises(ValueError):
        runner.reporting_clients(args)


def test_cli_actual_agent_branch_wires_group(cli, monkeypatch, capsys):
    _, path = cli
    def run(self, stop, report_limit):
        assert len(self.reporters) == 4 and report_limit == 1
    monkeypatch.setattr(MultiControllerNodeAgent, "run", run)
    runner.main(["agent", "--node-id", "jetson-a", "--node-ip", "192.168.88.147",
                 "--controllers-config", str(path), "--reports", "1"])
    result = json.loads(capsys.readouterr().out)
    assert set(result["controllers"]) == set("abcd")


def test_cli_single_settings_unchanged(cli):
    config, _ = cli
    item = config["a"]
    args = runner.build_parser().parse_args(["agent", "--node-id", "jetson-a", "--node-ip",
        "192.168.88.147", "--controller", item["url"], "--ca-file", item["ca_file"],
        "--token-file", item["token_file"]])
    clients, single = runner.reporting_clients(args)
    assert clients is None and single.host == "192.168.88.10"
