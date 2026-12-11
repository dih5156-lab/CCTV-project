"""실제 정책·API/DDS 경계를 모의 etcd에 연결하며 외부 실행을 금지한다."""

import json
import threading
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from runners.run_edge_orchestration import build_parser, run_controller
from src.services.edge_controller_api import EdgeControllerHandler
from src.services.edge_orchestrator import RegistryError
from src.services.edge_result_dds import EdgeDdsCollector
from src.services.edge_shared_owner.etcd_owner_cas import CommitUnknown
from src.services.edge_shared_owner.owner_http_store import SharedOwnerStore
from tests.test_edge_ownership import result
from tests.test_edge_shared_partitioned_storage import active  # noqa: F401
from tests.test_edge_shared_partitioned_storage import store as store
from tests.test_edge_shared_prepare_policy import lab as lab  # noqa: F401
from tests.test_edge_shared_prepare_policy import no_external as no_external
from tests.test_edge_shared_prepare_policy import payload


@pytest.fixture
def shared(store, lab):
    return SharedOwnerStore(store, lab.store.boot_id, lab.store)


def test_commands_dds_receipt_and_reopened_client_share_store(shared, store, lab):
    body = payload(lab)
    assignment = shared.prepare("camera_1", body)
    assert shared.prepare("camera_1", body) == assignment
    # 원문 fixture의 기존 활성화 절차를 다른 카메라 상태 없이 재사용한다.
    from tests.test_edge_ownership import observed
    service = observed(lab, assignment)
    observation = result(lab, assignment, 1, kind="observation", activation=False)
    assert shared.receive("jetson-b", observation)["decision"] == "observed"
    command = dict(request_id=str(uuid.uuid4()), controller_boot_id=shared.boot_id,
                   session_id=service["session_id"], activation_id=assignment["activation_id"],
                   sequence_floor=1)
    owner = shared.activate(assignment["assignment_id"], command)
    event = result(lab, owner, 2)
    collector = EdgeDdsCollector.__new__(EdgeDdsCollector)
    collector.store, collector.node_ids = shared, set(lab.nodes)
    collector.accept("jetson-b", json.dumps(event))
    receipt = shared.receipt("jetson-b", event["event"]["event_id"])
    assert receipt["decision"] == "accepted" and receipt["stored"] is True
    reopened = SharedOwnerStore(store, shared.boot_id, lab.store)
    assert reopened.receive("jetson-b", event) == receipt
    assert reopened.camera("camera_1")["active"]["assignment_id"] == owner["assignment_id"]
    assert reopened.result_progress("camera_1")["latest_result"] is not None
    # 로컬 감사 DB에는 담당권/정상 결과를 저장하지 않는다.
    assert lab.store.db.execute("SELECT COUNT(*) FROM assignments").fetchone()[0] == 0
    assert lab.store.db.execute("SELECT COUNT(*) FROM results").fetchone()[0] == 0


def test_dds_bad_identity_and_store_outage_are_audited(shared, store, lab, monkeypatch):
    owner = active(store, lab)
    event = result(lab, owner, 2)
    collector = EdgeDdsCollector.__new__(EdgeDdsCollector)
    collector.store, collector.node_ids = shared, set(lab.nodes)
    collector.accept("jetson-a", json.dumps(event))
    def broken(*args, **kwargs):
        raise OSError("secret-token-must-not-leak")
    monkeypatch.setattr(store, "execute", broken)
    collector.accept("jetson-b", json.dumps(event))
    rows = lab.store.db.execute("SELECT reason FROM rejected_mqtt").fetchall()
    assert len(rows) == 2 and "secret-token" not in str([tuple(r) for r in rows])
    assert lab.store.db.execute("SELECT COUNT(*) FROM results").fetchone()[0] == 0


def test_uncertain_commit_recovers_same_command_without_new_write(shared, store, lab):
    body = payload(lab)
    def lost(answer):
        raise TimeoutError("response lost after commit")
    store.peer.after = lost
    with pytest.raises(RegistryError, match="owner_commit_unconfirmed") as error:
        shared.prepare("camera_1", body)
    assert error.value.status == 503
    store.peer.after = None
    revision = store.peer.rev
    first = shared.prepare("camera_1", body)
    assert shared.prepare("camera_1", body) == first and store.peer.rev == revision


@pytest.mark.parametrize("committed", [False, True])
def test_storage_full_preserves_uncertainty_and_same_request_recovery(shared, store, lab, monkeypatch, committed):
    from src.services.edge_shared_owner.etcd_transport import EtcdNoSpace
    owner = active(store, lab)
    event = result(lab, owner, 2)
    request = store.peer.request
    def full(*args):
        raise EtcdNoSpace('etcd storage full')
    def reject(method, path, body):
        if path.endswith('/txn') and any('request_put' in op for op in body['success']):
            full()
        return request(method, path, body)
    if committed:
        store.peer.after = full
    else:
        monkeypatch.setattr(store.peer, 'request', reject)
    with pytest.raises(RegistryError, match='owner_storage_full_commit_unconfirmed') as error:
        shared.receive('jetson-b', event)
    assert error.value.status == 503
    if committed:
        assert shared.receipt('jetson-b', event['event']['event_id'])['stored']
    else:
        with pytest.raises(RegistryError) as missing:
            shared.receipt('jetson-b', event['event']['event_id'])
        assert missing.value.status == 404
    store.peer.after = None
    monkeypatch.setattr(store.peer, 'request', request)
    receipt = shared.receive('jetson-b', event)
    revision = store.peer.rev
    assert receipt['stored'] is True
    assert shared.receive('jetson-b', event) == receipt and store.peer.rev == revision


def test_storage_full_read_is_reported_without_internal_body(shared, store, monkeypatch):
    from src.services.edge_shared_owner.etcd_transport import EtcdNoSpace
    def full(*args):
        raise EtcdNoSpace('private-response-not-for-client')
    monkeypatch.setattr(store, 'read', full)
    with pytest.raises(RegistryError) as error:
        shared.camera('camera_1')
    assert error.value.status == 503 and error.value.code == 'owner_storage_full'
    assert 'private-response' not in str(error.value)


@pytest.mark.parametrize("change", ["sample", "abort"])
def test_activation_cas_collision_revalidates_same_request(shared, store, lab, monkeypatch, change):
    from tests.test_edge_ownership import observed

    assignment = shared.prepare("camera_1", payload(lab))
    identity = assignment["assignment_id"]
    service = observed(lab, assignment)
    shared.receive("jetson-b", result(lab, assignment, 1, kind="observation", activation=False))
    command = dict(request_id=str(uuid.uuid4()), controller_boot_id=shared.boot_id,
                   session_id=service["session_id"], activation_id=assignment["activation_id"],
                   sequence_floor=1)
    commit = store._commit

    def concurrent_commit(versions, values):
        monkeypatch.setattr(store, "_commit", commit)
        # 활성화 계획과 CAS 사이에 실제 표본 또는 후보 취소를 끼워 넣는다.
        if change == "sample":
            shared.receive("jetson-b", result(lab, assignment, 2, kind="observation", activation=False))
        else:
            shared.abort(identity, dict(request_id=str(uuid.uuid4()), controller_boot_id=shared.boot_id))
        return commit(versions, values)

    monkeypatch.setattr(store, "_commit", concurrent_commit)
    with pytest.raises(RegistryError, match="owner_cas_conflict") as error:
        shared.activate(identity, command)
    assert error.value.status == 503
    assert store.read("requests/" + command["request_id"])[0] is None
    if change == "sample":
        owner = shared.activate(identity, command)
        assert owner["assignment_id"] == identity and owner["state"] == "active"
        revision = store.peer.rev
        assert shared.activate(identity, command) == owner and store.peer.rev == revision
    else:
        with pytest.raises(RegistryError, match="assignment_not_prepared") as error:
            shared.activate(identity, command)
        assert error.value.status == 409
        assert shared.camera("camera_1")["active"] is None


@pytest.mark.parametrize("operation", ["prepare", "receive", "camera", "result_progress", "receipt"])
def test_shared_boot_cannot_follow_changed_generation(shared, store, lab, operation):
    control, revision = store.read("control")
    control["controller_boot_id"] = control["state"]["controller_boot_id"] = str(uuid.uuid4())
    assert store._commit({"control": revision}, {"control": control})
    calls = {
        "prepare": lambda: shared.prepare("camera_1", payload(lab)),
        "receive": lambda: shared.receive("jetson-b", {}),
        "camera": lambda: shared.camera("camera_1"),
        "result_progress": lambda: shared.result_progress("camera_1"),
        "receipt": lambda: shared.receipt("jetson-b", str(uuid.uuid4())),
    }
    revision = store.peer.rev
    with pytest.raises(RegistryError, match="stale_controller_boot"):
        calls[operation]()
    assert store.peer.rev == revision


def test_absent_control_is_not_bootstrapped(store, lab):
    store.peer.data.clear()
    with pytest.raises(RegistryError, match="bootstrap"):
        SharedOwnerStore(store, lab.store.boot_id, lab.store)
    assert not store.peer.data


def test_progress_rejects_generation_change_during_read(shared, store, monkeypatch):
    monkeypatch.setattr(store, "progress", lambda camera: {"controller_boot_id": str(uuid.uuid4())})
    with pytest.raises(RegistryError, match="stale_controller_boot"):
        shared.result_progress("camera_1")


@pytest.mark.parametrize("operation", ["pending", "consume", "view"])
def test_unsupported_routes_fail_closed(shared, operation):
    args = {"pending": (), "consume": ("id", "sha"), "view": ("camera_1",)}
    with pytest.raises(RegistryError) as error:
        getattr(shared, operation)(*args[operation])
    assert error.value.status == 503


def test_api_uses_same_store_and_retains_authorization(shared, store, lab):
    handler = EdgeControllerHandler.__new__(EdgeControllerHandler)
    handler.server = SimpleNamespace(ownership=shared, role_tokens={"control": "control-secret"})
    handler.path = "/v1/cameras/camera_1/prepare"
    response = []
    handler._respond = lambda status, body: response.append((status, body))
    handler._body = lambda: payload(lab)
    def denied(token):
        raise RegistryError(403, "forbidden")
    handler._authorize_token = denied
    before = len(store.peer.calls)
    handler._dispatch("POST")
    assert response == [(403, {"error": "forbidden"})] and len(store.peer.calls) == before
    handler._authorize_token = lambda token: None
    handler._dispatch("POST")
    assert response[-1][0] == 200 and response[-1][1]["state"] == "preparing"


@pytest.mark.parametrize("error", [OSError("private"), ValueError("private"), CommitUnknown("private")])
def test_api_storage_errors_are_bounded_503(shared, store, lab, monkeypatch, error):
    handler = EdgeControllerHandler.__new__(EdgeControllerHandler)
    handler.server = SimpleNamespace(ownership=shared, role_tokens={"control": "token"})
    handler.path = "/v1/cameras/camera_1/prepare"
    handler._authorize_token = lambda token: None
    handler._body = lambda: payload(lab)
    responses = []
    handler._respond = lambda status, body: responses.append((status, body))
    def failed(*args, **kwargs):
        raise error
    monkeypatch.setattr(store, "execute", failed)
    handler._dispatch("POST")
    assert responses[0][0] == 503 and "private" not in str(responses)


@pytest.mark.parametrize("options", [[], ["--enable-ownership", "--preview-config", "preview.json"],
                                     ["--enable-ownership", "--stale-after", "11"]])
def test_runner_invalid_shared_options_fail_before_file_or_server(options, tmp_path):
    parser = build_parser()
    args = parser.parse_args(["controller", "--bind", "127.0.0.1", "--state-dir", str(tmp_path),
                             "--credentials", "missing", "--cert", "missing", "--key", "missing",
                             "--owner-etcd", "missing", *options])
    with pytest.raises(ValueError, match="etcd"):
        run_controller(args, threading.Event())
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("use_shared", [False, True])
def test_runner_selects_explicit_backend_and_closes_same_collector_store(tmp_path, monkeypatch, use_shared):
    from runners import run_edge_orchestration as runner
    from src.services import edge_controller_api, edge_ownership, edge_result_dds
    credentials = tmp_path / "roles.json"
    credentials.write_text(json.dumps(dict(node_tokens={"jetson-b": "node-token"},
                                         reader_token="reader", control_token="control", consumer_token="consumer")))
    credentials.chmod(0o600)
    key = tmp_path / "key.pem"
    key.write_text("mock key")
    key.chmod(0o600)
    extra = ["--owner-etcd", str(tmp_path / "owner.json")] if use_shared else []
    args = build_parser().parse_args(["controller", "--bind", "127.0.0.1", "--state-dir", str(tmp_path / "state"),
        "--credentials", str(credentials), "--cert", str(key), "--key", str(key),
        "--enable-ownership", "--result-dds", "dds.json", *extra])
    backend = MagicMock(boot_id=str(uuid.uuid4()))
    shared_factory, local_factory = MagicMock(return_value=backend), MagicMock(return_value=backend)
    monkeypatch.setattr(SharedOwnerStore, "from_file", shared_factory)
    monkeypatch.setattr(edge_ownership, "EdgeOwnershipStore", local_factory)
    monkeypatch.setattr(runner.ssl, "SSLContext", MagicMock())
    collector = MagicMock()
    collector_factory = MagicMock(return_value=collector)
    monkeypatch.setattr(edge_result_dds.EdgeDdsCollector, "from_file", collector_factory)
    server = MagicMock()
    server.server_address = ("127.0.0.1", 8443)
    server.__enter__.return_value = server
    server_factory = MagicMock(return_value=server)
    monkeypatch.setattr(edge_controller_api, "create_controller_server", server_factory)
    stop = threading.Event()
    stop.set()
    run_controller(args, stop)
    assert shared_factory.call_count == int(use_shared)
    assert local_factory.call_count == int(not use_shared)
    assert server_factory.call_args.args[1] is backend
    assert collector_factory.call_args.args[1] is backend
    collector.start.assert_called_once()
    collector.close.assert_called_once()
    backend.close.assert_called_once()


@pytest.mark.parametrize("failure", [None, "public-key", "symlink-key", "uninitialized", "first-down"])
def test_configuration_mtls_private_key_and_initialization(tmp_path, store, lab, monkeypatch, failure):
    from src.services.edge_shared_owner import owner_http_store as module
    paths = {}
    for name in ("ca_file", "cert_file", "key_file", "token_file"):
        path = tmp_path / name
        path.write_text("mock")
        path.chmod(0o600)
        paths[name] = str(path)
    if failure == "public-key":
        Path(paths["key_file"]).chmod(0o644)
    elif failure == "symlink-key":
        path = Path(paths["key_file"])
        path.unlink()
        path.symlink_to(paths["cert_file"])
    elif failure == "uninitialized":
        store.peer.data.clear()
    config = tmp_path / "owner.json"
    endpoints = ["https://127.0.0.1:12379", "https://127.0.0.2:12379"]
    if failure == "first-down":
        control = store.read("control")
        monkeypatch.setattr(store, "read", MagicMock(side_effect=[ConnectionRefusedError(), control]))
    config.write_text(json.dumps(dict(endpoints=endpoints, cluster_id="123",
                                     controller_boot_id=lab.store.boot_id, **paths)))
    config.chmod(0o600)
    peer = MagicMock()
    monkeypatch.setattr(module, "EtcdTLS", MagicMock(return_value=peer))
    monkeypatch.setattr(module, "PartitionedStore", MagicMock(return_value=store))
    audit = MagicMock()
    monkeypatch.setattr(module, "EdgeOwnershipStore", MagicMock(return_value=audit))
    if failure and failure != "first-down":
        expected_error = RegistryError if failure == "uninitialized" else ValueError
        with pytest.raises(expected_error):
            SharedOwnerStore.from_file(config, lab.registry, tmp_path / "audit")
        if failure == "uninitialized":
            audit.close.assert_called_once()
        else:
            module.EtcdTLS.assert_not_called()
    else:
        owner = SharedOwnerStore.from_file(config, lab.registry, tmp_path / "audit")
        if failure == "first-down":
            assert store.read.call_count == 2
        peer.context.load_cert_chain.assert_called_once_with(paths["cert_file"], paths["key_file"])
        owner.close()
        audit.close.assert_called_once()


@pytest.mark.parametrize("corruption", [None, [], {"bad": "snapshot"}])
def test_live_control_missing_or_malformed_returns_503(shared, store, lab, corruption):
    from src.services.edge_shared_owner.etcd_owner_cas import encode
    from src.services.edge_shared_owner.partitioned_storage import PREFIX
    if corruption is None:
        del store.peer.data[encode(PREFIX + "control")]
    else:
        control, revision = store.read("control")
        control["state"] = (dict(corruption, controller_boot_id=shared.boot_id)
                            if isinstance(corruption, dict) else corruption)
        assert store._commit({"control": revision}, {"control": control})
    handler = EdgeControllerHandler.__new__(EdgeControllerHandler)
    handler.server = SimpleNamespace(ownership=shared)
    handler.path = "/v1/cameras/camera_1"
    handler._authorize = lambda: None
    responses = []
    handler._respond = lambda status, body: responses.append((status, body))
    handler._dispatch("GET")
    assert responses[0][0] == 503
