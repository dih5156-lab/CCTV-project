"""세 장비·네 채널 인계 주소와 인증 격리의 필수 조건을 확인한다."""

import base64
import http.client
import importlib
import json
import shutil
import ssl
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_four_pole_kit_uses_one_layout_for_every_processing_node(modules, tmp_path, monkeypatch):
    """별도 배포 묶음에서 입력·감독 주소·복귀·장애 감시·저장지가 같은 16개 ID를 사용한다."""
    from src.services.edge_auto_handoff import validate_policy

    old, _ = modules
    kit = tmp_path / "kit"
    shutil.copytree(Path(old.__file__).parent, kit, ignore=shutil.ignore_patterns("__pycache__"))
    fleet = json.loads((kit / "fleet.json").read_text())
    fleet["camera_layout"] = "four-pole"
    (kit / "fleet.json").write_text(json.dumps(fleet))
    monkeypatch.syspath_prepend(str(kit))
    for name in ("topology", "prepare_auth", "serve", "auto_pole", "prepare_runtime", "bind_owner"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    topology = importlib.import_module("topology")
    auto = importlib.import_module("auto_pole")
    runtime = importlib.import_module("prepare_runtime")
    serve = importlib.import_module("serve")
    origins = topology.CAMERA_ORIGINS
    policy = validate_policy(auto.default_daemon_policy())
    assert len(origins) == 16 and policy["failback"]["camera_origins"] == origins
    assert set(policy["camera_ids"]) == set(origins)
    assert topology.RUNTIME != old.RUNTIME and topology.TARGET != old.TARGET
    assert len({(ip, cam) for ip in topology.NODES for cam in topology.camera_peers(
        topology.NODES[ip]["last_reported_ip"], kit, ip)}) == 64
    urls = {cam: "rtsp://fixture:fixture@192.168.0.10:8554/" + cam for cam in origins}
    assert runtime.reader_sources({"sources": urls, "expires_at": 1200}, 1000) == urls
    original = tmp_path / "camera_200"
    copied, env, cameras = runtime.runtime_configuration(
        original, tmp_path / "d-4", {"argv": ["--cameras", str(original / "cameras.json")]},
        {"DS_ROTATE_180_CAMERAS": "camera_200"}, [{"id": "camera_200"}], urls["d-4"],
        channel_id="d-4", metrics_port=18785)
    assert cameras == [{"id": "d-4", "source": urls["d-4"]}]
    assert copied["camera_id"] == "d-4" and copied["metrics_url"].endswith(":18785/metrics")
    assert env["DS_ROTATE_180_CAMERAS"] == ""
    product_main = tmp_path / "product/application/main.py"
    product_main.parent.mkdir(parents=True)
    product_main.touch()
    for i, camera in enumerate(origins):
        template = runtime.MODEL_TEMPLATES[i % len(runtime.MODEL_TEMPLATES)]
        origin = tmp_path / template
        old_argv = ["/venv/python", "-B", str(origin / "application/main.py"), "--cameras", str(origin / "cameras.json")]
        data, _, _ = runtime.runtime_configuration(
            origin, tmp_path / camera, {"argv": old_argv}, {}, [{"id": template}], urls[camera],
            channel_id=camera, metrics_port=18770 + i, product_main=product_main)
        assert data["argv"][:3] == ["/venv/python", "-B", str(product_main)]
        assert old_argv[2] == str(origin / "application/main.py")
    old_argv[2] = "/old/unrelated/main.py"
    with pytest.raises(ValueError, match="제품 실행 스크립트"):
        runtime.runtime_configuration(origin, tmp_path / camera, {"argv": old_argv}, {}, [{"id": template}],
                                      urls[camera], product_main=product_main)
    progress = {cam: {"active": {"node_id": origin}} for cam, origin in origins.items()}
    entries = [{"node_id": n, "freshness": "online" if n != "jetson-d" else "stale"} for n in topology.NODES]
    class DownReader:
        def request(self, *_):
            raise OSError("offline")
    peers = {"jetson-d": {"cameras": {c: {"reader": DownReader()} for c in origins}}}
    assert auto.select_down_peer_for_evacuation("jetson-a", entries, progress, peers) == (
        "jetson-d", ["d-1", "d-2", "d-3", "d-4"])
    key = tmp_path / "fixture-key"
    key.write_text("fixture")
    key.chmod(0o600)
    routes = {node: {"origin_id": "pole-" + node[-1], "remote_platform": "linux",
                     "ssh_target": "store@minipc-" + node[-1], "identity_file": str(key),
                     "known_hosts": str(key), "remote_root": "/home/store/CCTV-Data",
                     "receiver_path": "/home/store/CCTV-Storage/receive.py"} for node in topology.NODES}
    sender_config = tmp_path / "storage.json"
    sender_config.write_text(json.dumps({"pole_destinations": routes}))
    sender_config.chmod(0o600)
    repo = Path(__file__).resolve().parents[1]
    bound = serve.prepare_minipc_template(sender_config, repo)["camera_destinations"]
    assert bound == {cam: routes[home] for cam, home in origins.items()}
    routes["jetson-d"]["ssh_target"] = routes["jetson-a"]["ssh_target"]
    sender_config.write_text(json.dumps({"pole_destinations": routes}))
    with pytest.raises(ValueError, match="중복"):
        serve.prepare_minipc_template(sender_config, repo)
    fleet["pole_cameras"]["jetson-d"][-1] = "a-1"
    with pytest.raises(ValueError, match="고유"):
        topology.channel_layout(fleet)


def test_four_pole_daemon_check_uses_installed_product_root(modules, tmp_path, monkeypatch):
    """현장 묶음의 product_root 판단기로 16채널 6 FPS 정책을 데몬 기동 경로에서 검증하고, 8채널 판단기는 거부한다."""
    import hashlib

    old, _ = modules
    repo = Path(__file__).resolve().parents[1]
    product = tmp_path / "product"
    services = product / "application" / "src" / "services"
    services.mkdir(parents=True)
    (product / "application" / "src" / "__init__.py").write_text("")
    (services / "__init__.py").write_text("")
    shutil.copy(repo / "src/services/edge_auto_handoff.py", services / "edge_auto_handoff.py")

    def seal_product():
        judge = "application/src/services/edge_auto_handoff.py"
        (product / "SHA256SUMS").write_text(
            f"{hashlib.sha256((product / judge).read_bytes()).hexdigest()}  {judge}\n")

    seal_product()
    kit = tmp_path / "kit"
    shutil.copytree(Path(old.__file__).parent, kit, ignore=shutil.ignore_patterns("__pycache__"))
    fleet = json.loads((kit / "fleet.json").read_text())
    fleet.update(camera_layout="four-pole", product_root=str(product))
    (kit / "fleet.json").write_text(json.dumps(fleet))
    names = [line.split("  ", 1)[1] for line in (kit / "SHA256SUMS").read_text().splitlines()]
    (kit / "SHA256SUMS").write_text("".join(
        f"{hashlib.sha256((kit / name).read_bytes()).hexdigest()}  {name}\n" for name in names))
    monkeypatch.syspath_prepend(str(kit))
    for name in ("topology", "serve", "auto_pole", "orchestrate", "acceptance", "src", "src.services",
                 "src.services.edge_auto_handoff"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(sys, "path", [p for p in sys.path if Path(p).resolve() != repo])
    auto = importlib.import_module("auto_pole")
    policy = dict(auto.default_daemon_policy(), minimum_inference_fps=6.0)
    policy_file = tmp_path / "policy.json"
    policy_file.write_text(json.dumps(policy))
    result = auto.check_daemon_policy("jetson-b", policy_file=policy_file)
    assert result["status"] == "POLICY_OK" and result["layout"] == "four-pole"
    assert result["judge_module"] == str((services / "edge_auto_handoff.py").resolve())
    assert result["camera_count"] == 16 and result["minimum_inference_fps"] == 6.0
    assert result["cameras_per_origin"] == dict.fromkeys(sorted(old.NODES), 4)
    # 운영 8채널 상한 판단기를 그대로 담으면 설치 점검에서 실패해야 한다.
    source = (services / "edge_auto_handoff.py").read_text()
    (services / "edge_auto_handoff.py").write_text(source.replace("<= 16", "<= 8"))
    monkeypatch.delitem(sys.modules, "src.services.edge_auto_handoff", raising=False)
    # 판단기만 바꾸고 제품 무결성 목록을 갱신하지 않으면 스택 기동 전처럼 거부한다.
    with pytest.raises(ValueError, match="SHA"):
        auto.check_daemon_policy("jetson-b", policy_file=policy_file)
    seal_product()
    with pytest.raises(ValueError, match="camera_ids requires"):
        auto.check_daemon_policy("jetson-b", policy_file=policy_file)


def test_package_install_never_updates_source_through_symlink(tmp_path, monkeypatch):
    from hashlib import sha256

    path = Path(__file__).resolve().parents[1] / "deploy/jetson-four-pole-package/install.py"
    spec = importlib.util.spec_from_file_location("jetson_install", path)
    installer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(installer)
    package, source, external = (tmp_path / name for name in ("package", "source", "external"))
    package.mkdir()
    source.mkdir()
    file = external / "src/services/edge_auto_handoff.py"
    file.parent.mkdir(parents=True)
    file.write_bytes(b"original")
    (source / "application").symlink_to(external, target_is_directory=True)
    name = installer.JUDGE
    overlay = package / "overlay" / name
    overlay.parent.mkdir(parents=True)
    overlay.write_bytes(b"candidate")
    (source / "SHA256SUMS").write_text(f"{sha256(file.read_bytes()).hexdigest()}  {name}\n")
    (package / "PACKAGE_SHA256SUMS").write_text(f"{sha256(overlay.read_bytes()).hexdigest()}  overlay/{name}\n")
    monkeypatch.setattr(installer, "HERE", package)
    monkeypatch.setattr(installer, "OVERLAYS", (name,))
    with pytest.raises(ValueError, match="쓰기 경로"):
        installer.install("jetson-a", source, tmp_path / "installed")
    assert file.read_bytes() == b"original"
    assert not (tmp_path / "installed.partial").exists()


def test_package_runtime_seal_covers_all_product_python(tmp_path):
    path = Path(__file__).resolve().parents[1] / "deploy/jetson-four-pole-package/install.py"
    spec = importlib.util.spec_from_file_location("jetson_install", path)
    installer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(installer)
    app, manifest = tmp_path / "app", tmp_path / "runtime.sha256"
    app.mkdir()
    main = app / "main.py"
    main.write_bytes(b"known")
    manifest.write_text(f"{installer.sha256(main)}  main.py\n")
    (app / "venv").mkdir()
    (app / "venv" / "helper.py").touch()
    assert installer.verify_runtime_python(app, manifest) == 1
    main.write_bytes(b"changed")
    with pytest.raises(ValueError, match="main.py"):
        installer.verify_runtime_python(app, manifest)
    main.unlink()
    with pytest.raises(ValueError, match="main.py"):
        installer.verify_runtime_python(app, manifest)
    main.symlink_to(manifest)
    with pytest.raises(ValueError, match="심볼릭 링크"):
        installer.verify_runtime_python(app, manifest)
    main.unlink()
    main.write_bytes(b"known")
    (app / "unexpected.py").touch()
    with pytest.raises(ValueError, match="unexpected.py"):
        installer.verify_runtime_python(app, manifest)


def test_dds_discovery_covers_controller_and_four_relays(modules):
    topology, _ = modules
    path = Path(__file__).resolve().parents[1] / 'deploy/jetson-acd/fastdds.template.xml'
    root = ET.parse(path).getroot()
    ns = {'d': 'http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles'}
    count = root.find('.//d:transport_descriptor/d:maxInitialPeersRange', ns)
    assert count is not None
    assert int(count.text) >= 1 + len(topology.CAMERAS)
    peers = root.findall('.//d:initialPeersList/d:locator/d:udpv4/d:address', ns)
    assert {peer.text for peer in peers} == {item['last_reported_ip'] for item in topology.NODES.values()}


@pytest.fixture
def modules(monkeypatch):
    kit = Path(__file__).resolve().parents[1] / 'deploy/jetson-acd'
    monkeypatch.syspath_prepend(str(kit))
    names = ('topology', 'prepare_auth', 'prepare', 'node', 'bind_owner', 'client', 'etcd_transport', 'prepare_runtime', 'serve', 'acceptance', 'recovery', 'orchestrate', 'auto_pole')
    previous = {name: sys.modules.pop(name) for name in names if name in sys.modules}
    try:
        yield importlib.import_module('topology'), importlib.import_module('prepare_auth')
    finally:
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(previous)


@pytest.mark.parametrize('node', ('jetson-a', 'jetson-b', 'jetson-c', 'jetson-d'))
def test_every_node_can_receive_every_camera(modules, node):
    topology, _ = modules
    directory = topology.TARGET / 'nodes' / node
    assert set(topology.NODES) == {'jetson-a', 'jetson-b', 'jetson-c', 'jetson-d'}
    for peer, identity in topology.NODES.items():
        cameras = topology.camera_peers(identity['last_reported_ip'], directory, peer)
        assert tuple(cameras) == topology.CAMERAS
        assert len({item['url'] for item in cameras.values()}) == 4
        for index, item in enumerate(cameras.values()):
            assert item['url'] == f"https://{identity['last_reported_ip']}:{18444 + index}"
            assert item['credentials_file'] == str(directory / f'{peer}-service-roles.json')
    queries = topology.service_queries(cameras, directory)
    assert all(set(item) == {'url', 'ca_file', 'token_file'} for item in queries.values())
    assert all(item['token_file'] == str(directory / 'service-reader.token') for item in queries.values())


@pytest.mark.parametrize('field,value', (
    ('last_reported_ip', '8.8.8.8'),
    ('last_reported_ip', '127.0.0.1'),
    ('last_reported_ip', '192.168.88.147'),
    ('machine_id', '0083100c0568429ea5d00c5a94d78708'),
))
def test_invalid_fleet_rejected(modules, tmp_path, field, value):
    topology, auth = modules
    nodes = {name: dict(item) for name, item in topology.NODES.items()}
    nodes['jetson-d'][field] = value
    path = tmp_path / 'fleet.json'
    path.write_text(json.dumps({'nodes': nodes}))
    with pytest.raises(ValueError):
        auth.initialize(tmp_path / 'output', path)
    assert not (tmp_path / 'output').exists()


def test_authority_and_symlinks_never_copied(modules, tmp_path):
    _, auth = modules
    role = tmp_path / 'role'
    role.mkdir()
    (role / 'key.pem').write_text('role fixture')
    (role / 'private').mkdir()
    with pytest.raises(ValueError):
        auth.copy_role(role, tmp_path / 'destination')
    (role / 'private').rmdir()
    (role / 'alias').symlink_to(role / 'key.pem')
    with pytest.raises(ValueError):
        auth.copy_role(role, tmp_path / 'destination')
    assert not (tmp_path / 'destination').exists()


def test_secret_is_private_and_not_overwritten(modules, tmp_path):
    _, auth = modules
    path = tmp_path / 'secret'
    auth.save(path, 'fixture')
    assert path.stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError):
        auth.save(path, 'replacement')
    assert path.read_text() == 'fixture'


def test_d_client_uses_abc_members_not_retired_or_local_endpoints(modules, tmp_path, monkeypatch):
    topology, auth = modules
    binding = importlib.import_module('bind_owner')
    directory, source = tmp_path / 'roles', tmp_path / 'client'
    directory.mkdir(mode=0o700)
    source.mkdir(mode=0o700)
    auth.save(directory / 'node.json', {'node_id': 'jetson-d', 'ip': '192.168.88.119',
                                      'machine_id': Path('/etc/machine-id').read_text().strip()})
    for name in ('client.json', 'ca.crt', 'client.crt', 'client.key'):
        auth.save(source / name, 'fixture')
    auth.save(source / 'cluster.json', {'cluster_id': '9876'})
    auth.save(source / 'credentials.json', {'jetson-d': 'fixture-secret'})
    original = {'user': 'jetson-d', 'endpoints': [*topology.ENDPOINTS,
                'https://192.168.88.175:12379']}
    monkeypatch.setattr(binding.client, 'settings', lambda root: (original, object()))
    config, _, password = binding.binding_config(directory, source, 'jetson-d')
    assert config['endpoints'] == topology.ENDPOINTS
    assert len(topology.ENDPOINTS) == 3
    assert len(original['endpoints']) == 4
    assert password == 'fixture-secret'

    assert config['cluster_id'] == '9876'
    owner_file = directory / 'owner-etcd.json'
    for identity in (dict(cluster_id='9877', controller_boot_id=binding.BOOT_ID),
                     dict(cluster_id='9876', controller_boot_id='other')):
        auth.save(owner_file, identity)
        with pytest.raises(ValueError, match='기존 연결 클러스터'):
            binding.binding_config(directory, source, 'jetson-d')
        owner_file.unlink()
    # 현장 4폴은 별도 봉인된 클러스터와 계정 사본도 일치해야 한다.
    with monkeypatch.context() as field:
        field.setattr(binding, 'LAYOUT', 'four-pole')
        field.setattr(binding, 'CLUSTER_ID', '12345')
        with pytest.raises(ValueError, match='클러스터 ID 불일치'):
            binding.binding_config(directory, source, 'jetson-d')
    missing_b = {'user': 'jetson-d', 'endpoints': [topology.ENDPOINTS[0], topology.ENDPOINTS[2]]}
    monkeypatch.setattr(binding.client, 'settings', lambda root: (missing_b, object()))
    with pytest.raises(ValueError, match='A/B/C'):
        binding.binding_config(directory, source, 'jetson-d')


@pytest.mark.parametrize('fault,expected_poles,success', [
    ('offline', 'ab', True), ('range_disconnect', 'ab', True), ('status_503', 'ab', True),
    ('auth_504', 'ab', True), ('range_503', 'ab', True), ('two_offline', 'abc', True),
    ('all_offline', 'abc', False), ('certificate', 'a', False), ('credentials', 'a', False),
    ('cluster', 'a', False), ('range_cluster', 'a', False), ('generation', 'a', False),
])
def test_binding_only_advances_on_unavailable_members(modules, tmp_path, monkeypatch, fault, expected_poles, success):
    """토큰 교체 전에 인증한 멤버에서 세대가 같은 담당권을 정족수로 조회해야 한다."""
    topology, auth = modules
    binding = importlib.import_module('bind_owner')
    directory, source = tmp_path / 'roles', tmp_path / 'client'
    directory.mkdir(mode=0o700)
    source.mkdir(mode=0o700)
    node = 'jetson-d'
    endpoints = topology.ENDPOINTS
    auth.save(directory / 'node.json', dict(node_id=node, machine_id=Path('/etc/machine-id').read_text().strip()))
    for name in ('client.json', 'ca.crt', 'client.crt', 'client.key'):
        auth.save(source / name, 'fixture')
    auth.save(source / 'cluster.json', dict(cluster_id='1234'))
    auth.save(source / 'credentials.json', {node: 'test-password'})
    owner = dict(endpoints=endpoints, cluster_id='1234', controller_boot_id=binding.BOOT_ID,
                 ca_file=str(source / 'ca.crt'), cert_file=str(source / 'client.crt'),
                 key_file=str(source / 'client.key'), token_file=str(directory / 'etcd.token'))
    auth.save(directory / 'owner-etcd.json', owner)
    auth.save(directory / 'etcd.token', 'previous')
    context = SimpleNamespace()
    monkeypatch.setattr(binding.client, 'settings', lambda _path: (dict(user=node, endpoints=endpoints), context))
    monkeypatch.setattr(ssl, 'create_default_context', lambda **kw: SimpleNamespace())
    calls = []
    routes = []

    class Connection:
        def __init__(self, host, port, **kwargs):
            self.pole = 'abc'[endpoints.index(f'https://{host}:{port}')]
            assert kwargs['context'] is context and kwargs['timeout'] == 5

        def request(self, method, route, payload, headers):
            assert method == 'POST'
            body = json.loads(payload)
            routes.append((self.pole, route))
            self.status, self.data = 200, {}
            if route == '/v3/maintenance/status':
                calls.append(self.pole)
                assert 'Authorization' not in headers and not body
                if (fault == 'all_offline' or self.pole == 'a' and fault == 'offline'
                        or self.pole in 'ab' and fault == 'two_offline'):
                    raise ConnectionRefusedError
                if fault == 'certificate':
                    raise ssl.SSLCertVerificationError
                self.data = dict(header=dict(cluster_id='999' if fault == 'cluster' else '1234'))
                if self.pole == 'a' and fault == 'status_503':
                    self.status = 503
            elif route == '/v3/auth/authenticate':
                assert body == dict(name=node, password='test-password')
                self.data = dict(token='token-' + self.pole)
                if fault == 'credentials':
                    self.status = 401
                elif self.pole == 'a' and fault == 'auth_504':
                    self.status = 504
            else:
                assert route == '/v3/kv/range' and body['serializable'] is False
                assert headers['Authorization'] == 'token-' + self.pole
                if self.pole == 'a' and fault == 'range_disconnect':
                    raise ConnectionResetError
                if self.pole == 'a' and fault == 'range_503':
                    self.status = 503
                boot = 'other' if fault == 'generation' else binding.BOOT_ID
                control = dict(controller_boot_id=boot, state=dict(controller_boot_id=boot))
                value = base64.b64encode(json.dumps(control).encode()).decode()
                self.data = dict(header=dict(cluster_id='999' if fault == 'range_cluster' else '1234', revision='7'),
                                 kvs=[dict(key=body['key'], value=value, mod_revision='6')])

        def getresponse(self):
            return SimpleNamespace(status=self.status, read=lambda _limit: json.dumps(self.data).encode())

        def close(self):
            pass

    monkeypatch.setattr(http.client, 'HTTPSConnection', Connection)
    if success:
        binding.bind(directory, source, node, refresh=True)
    else:
        with pytest.raises((ConnectionError, ssl.SSLError, ValueError)):
            binding.bind(directory, source, node, refresh=True)
    assert calls == list(expected_poles)
    assert (directory / 'etcd.token').read_text() == ('token-' + expected_poles[-1] if success else 'previous')
    assert json.loads((directory / 'owner-etcd.json').read_text()) == owner
    assert sorted(p.name for p in directory.iterdir()) == ['etcd.token', 'node.json', 'owner-etcd.json']
    if fault in ('cluster', 'certificate'):
        assert routes == [('a', '/v3/maintenance/status')]


@pytest.mark.parametrize('change', ('expired', 'too_long', 'missing_camera', 'public', 'no_auth', 'wrong_path'))
def test_runtime_rejects_wrong_or_expired_input(modules, change):
    topology, _ = modules
    runtime = importlib.import_module('prepare_runtime')
    data = {'expires_at': 2000, 'sources': {c: f'rtsp://reader:fixture@192.168.88.126:8559/{c}'
                                        for c in topology.CAMERAS}}
    assert runtime.reader_sources(data, 1000) == data['sources']
    if change == 'expired':
        data['expires_at'] = 999
    elif change == 'too_long':
        data['expires_at'] = 2801
    elif change == 'missing_camera':
        data['sources'].pop('camera_200')
    else:
        data['sources']['camera_100'] = {
            'public': 'rtsp://reader:fixture@8.8.8.8:8559/camera_100',
            'no_auth': 'rtsp://192.168.88.126:8559/camera_100',
            'wrong_path': 'rtsp://reader:fixture@192.168.88.126:8559/other',
        }[change]
    with pytest.raises(ValueError):
        runtime.reader_sources(data, 1000)


def test_discovery_only_selected_nodes(modules):
    import xml.etree.ElementTree as ET

    topology, _ = modules
    root = ET.parse(Path(topology.__file__).with_name('fastdds.template.xml'))
    addresses = {e.text for e in root.iter() if e.tag.endswith('}address')}
    assert addresses == {identity['last_reported_ip'] for identity in topology.NODES.values()}


def test_stack_starts_every_supervisor_and_relay_before_agent(modules, tmp_path, monkeypatch):
    import threading

    topology, _ = modules
    serve = importlib.import_module('serve')
    session = object.__new__(serve.Session)
    session.auth, session.root = tmp_path / 'auth', tmp_path
    session.ip, session.node = '192.168.88.119', 'jetson-d'
    session.services = {c: 18444 + i for i, c in enumerate(topology.CAMERAS)}
    session.runtimes = {c: tmp_path / 'runtime' / c for c in topology.CAMERAS}
    session.stop = threading.Event()
    session.refresh_loop = lambda: None
    calls = []
    session.start_ros = lambda role, args: calls.append((role, args))
    session.start_host = lambda role, args: calls.append((role, args))
    session.wait_ready = lambda role: None
    for camera in topology.CAMERAS:
        folder = tmp_path / ('service-' + camera)
        folder.mkdir()
        (folder / 'results-context.sqlite3').touch()
    session.start()
    session.refresh_thread.join()
    # 감독자가 WAL과 전환 표지를 준비한 뒤 제어기를 시작해야 bind mount가 성공한다.
    assert [role for role, _ in calls] == [
        *('service-' + c for c in topology.CAMERAS), 'controller',
        *('relay-' + c for c in topology.CAMERAS), 'agent']
    controller = dict(calls)['controller']
    assert controller[controller.index('--failback-source-root') + 1] == session.root
    assert all('handoff' not in args for _, args in calls)
    for camera in topology.CAMERAS:
        args = dict(calls)['service-' + camera]
        assert args[args.index('--manifest') + 1] == session.runtimes[camera] / 'manifest.json'


def test_cleanup_preserves_failure_and_covers_four_channels(modules, tmp_path):
    import threading
    from types import SimpleNamespace

    topology, _ = modules
    serve = importlib.import_module('serve')
    session = object.__new__(serve.Session)
    session.root, session.lock = tmp_path, None
    session.stop, session.refresh_thread = threading.Event(), None
    session.refresh_error = None
    session.services = dict.fromkeys(topology.CAMERAS)
    session.containers = {}
    session.processes = {role: SimpleNamespace(poll=lambda: 0, wait=lambda **kw: None, returncode=0)
                         for c in topology.CAMERAS for role in ('service-' + c, 'relay-' + c)}
    session.processes['controller'] = SimpleNamespace(poll=lambda: 1, wait=lambda **kw: None, returncode=1)
    assert session.close() is False
    cleanup = json.loads((tmp_path / 'cleanup.json').read_text())
    assert len(cleanup['processes']) == 9
    assert cleanup['processes']['controller'] is False
    assert cleanup['local_process_cleanup'] is False



def test_runtime_keeps_models_and_inference_but_isolates_outputs(modules, tmp_path):
    runtime = importlib.import_module('prepare_runtime')
    origin, dest = tmp_path / 'old', tmp_path / 'new'
    original = {'argv': ['/venv/python', '-B', '/existing/main.py', '--cameras', str(origin / 'cameras.json'),
                         '--pose-model', '/existing/person.engine'],
                'cwd': str(origin / 'work'), 'environment_file': str(origin / 'environment.json'),
                'models': [{'path': '/existing/person.engine', 'sha256': 'fixture'}]}
    environment = {'DS_PRIMARY_INTERVAL': '1', 'DS_HELMET_INTERVAL': '1',
                   'DS_ROTATE_180_CAMERAS': 'camera_200', 'APPEARANCES_DB': str(origin / 'work/db.sqlite3')}
    cameras = [{'id': 'camera_200', 'source': 'old-source', 'enabled': True}]
    data, env, updated = runtime.runtime_configuration(origin, dest, original, environment, cameras, 'new-source')
    assert data['models'] == original['models']
    assert data['argv'][:3] == original['argv'][:3]
    assert data['argv'][-2:] == original['argv'][-2:]
    assert data['argv'][4] == str(dest / 'cameras.json')
    assert data['cwd'] == str(dest / 'work')
    assert env == {**environment, 'DS_ROTATE_180_CAMERAS': '', 'APPEARANCES_DB': str(dest / 'work/db.sqlite3')}
    assert updated[0]['source'] == 'new-source'
    assert cameras[0]['source'] == 'old-source'
    assert original['argv'][4] == str(origin / 'cameras.json')
    with pytest.raises(ValueError):
        runtime.runtime_configuration(tmp_path / 'wrong', dest, original, environment, cameras, 'new-source')


@pytest.fixture
def recovery_case(modules):
    topology, _ = modules
    recovery = importlib.import_module('recovery')
    old = dict(assignment_id='old', epoch=11, node_id='jetson-b', camera_id='camera_102',
               manifest_id='product-pose-helmet-v1', supervisor_boot_id='old-boot',
               session_id='old-session', activation_id='old-activation', sequence_floor=8)
    progress = dict(controller_boot_id=recovery.BOOT_ID, active=old, pending=None)
    snapshots = {node: dict(node_id=node, boot_id=node+'-boot', service=dict(
        supervisor_boot_id=node+'-boot', status='stopped', ready=False, assignment_id=None,
        session_id=None, activation=None, camera_id=old['camera_id'], manifest_id=old['manifest_id']))
                 for node in topology.NODES}
    return recovery, old, progress, snapshots


@pytest.mark.parametrize('change', ('owner', 'pending', 'same_boot', 'running', 'missing_node'))
def test_recovery_rejects_changed_owner_or_live_execution(recovery_case, change):
    recovery, old, progress, snapshots = recovery_case
    if change == 'owner':
        progress['active'] = dict(old, epoch=12)
    elif change == 'pending':
        progress['pending'] = {'assignment_id': 'other'}
    elif change == 'missing_node':
        snapshots.pop('jetson-d')
    elif change == 'running':
        snapshots['jetson-c']['service']['status'] = 'running'
    else:
        snapshots['jetson-c']['boot_id'] = snapshots['jetson-c']['service']['supervisor_boot_id'] = 'old-boot'
    with pytest.raises(ValueError):
        recovery.validate_live(old, progress, snapshots, 'jetson-c')


def test_stopped_b_recovery_retains_expected_owner_cas_without_b_contact(recovery_case):
    recovery, old, progress, snapshots = recovery_case
    task = object.__new__(recovery.RecoveryHandoff)
    task.state = None
    task.arm(old, 'jetson-c-boot')
    task.state = dict(controller_boot_id=None, requests={}, intent=dict(
        camera_id='camera_102', target_node='jetson-c', manifest_id='product-pose-helmet-v1'))
    task.controller = {'reader': 'controller'}
    task._read = lambda reader, path: progress if reader == 'controller' else snapshots[reader]
    contacted = []

    def peer(node, camera):
        contacted.append(node)
        assert node in snapshots
        return {'reader': node}

    task._peer = peer
    task._save = lambda: None
    task._status = lambda *args: None
    sent = []
    task._send = lambda *args: sent.append(args) or {'assignment_id': 'new'}
    assert task._advance() is False
    assert task._advance() is False
    assert set(contacted) == set(snapshots)
    body = sent[0][-1]
    assert body['expected_assignment_id'] == old['assignment_id']
    assert body['expected_epoch'] == old['epoch']
    assert body['supervisor_boot_id'] == 'jetson-c-boot'
    before_stop_contacts = len(contacted)
    assert task._stop_execution('stop_previous', old) == 'stopped'
    assert len(contacted) == before_stop_contacts
    # 이번 새 배정은 과거 정지 예외로 처리하지 않고 기존 실제 중지 경로로 넘긴다.
    task._stop_execution('stop_previous', dict(old, assignment_id='different'))
    assert contacted[-1] == 'jetson-b'
    with pytest.raises(AssertionError):
        task._stop_execution('stop_previous', dict(old, assignment_id='different', node_id='retired-node'))


@pytest.fixture
def partial_case(recovery_case, tmp_path):
    recovery, old, _, _ = recovery_case
    topology = importlib.import_module('topology')
    previous = {'camera_102': old, 'camera_101': dict(old, camera_id='camera_101', node_id='jetson-a')}

    def save(node, name, value):
        folder = tmp_path / node
        folder.mkdir(exist_ok=True)
        path = folder / name
        path.write_text(json.dumps(value))
        path.chmod(0o600)

    for node, start in {'jetson-a': 1794894026.2353053, 'jetson-c': 1794893951.074515,
                        'jetson-d': 1794894009.7249148}.items():
        save(node, 'session.json', dict(node_id=node, machine_id=topology.NODES[node]['machine_id'], started_at=start))
        roles = ['agent', 'controller', *[r+c for c in topology.CAMERAS for r in ('service-', 'relay-')]]
        save(node, 'cleanup.json', dict(processes=dict.fromkeys(roles, True), local_process_cleanup=True))
        save(node, 'result.json', dict(status='FAIL' if node == 'jetson-a' else 'STOPPED', local_process_cleanup=True))
    save('jetson-a', 'recovery-before.json', previous)
    stops = {c+'-'+n: 'not_assigned' for n in ('jetson-a', 'jetson-c', 'jetson-d') for c in topology.CAMERAS}
    stops.update({'camera_100-jetson-a': 'stopped', 'camera_102-jetson-c': 'stopped', 'camera_200-jetson-d': 'stopped'})
    save('jetson-a', 'service-cleanup.json', stops)
    save('jetson-a', 'handoff-03-camera_200-jetson-d-journal.json', dict(
        status='aborted', candidate_stop='stopped', controller_boot_id=recovery.BOOT_ID, previous=None,
        intent=dict(camera_id='camera_200', target_node='jetson-d', manifest_id='product-pose-helmet-v1')))
    for label, camera, node in [('01-camera_100-jetson-a', 'camera_100', 'jetson-a'),
                                ('02-camera_102-jetson-c', 'camera_102', 'jetson-c')]:
        owner = dict(old, camera_id=camera, node_id=node, assignment_id='new-'+camera)
        save('jetson-a', 'handoff-'+label+'-journal.json', dict(status='complete', proof={'stored': True},
             controller_boot_id=recovery.BOOT_ID, activated=owner))
        save('jetson-a', 'progress-'+label+'.json', dict(controller_boot_id=recovery.BOOT_ID, active=owner, pending=None))
        save('jetson-a', 'service-'+label+'.json', dict(node_id=node, service=dict(owner, status='running',
             ready=True, backend='deepstream', activation=dict(activation_id=owner['activation_id'], sequence_floor=owner['sequence_floor']))))
        save('jetson-a', 'stop-'+label[3:]+'.json', dict(assignment_id=owner['assignment_id'], epoch=owner['epoch'],
             manifest_id=owner['manifest_id'], expected_boot_id=owner['supervisor_boot_id'], desired_state='stopped'))
    return recovery, tmp_path, previous


def test_partial_recovery_preserves_unexecuted_camera_and_uses_new_stopped_owners(partial_case):
    recovery, root, previous = partial_case
    owners = recovery.partial_evidence(root, previous)
    assert owners['camera_101'] == previous['camera_101']
    assert owners['camera_100']['node_id'] == 'jetson-a'
    assert owners['camera_102']['node_id'] == 'jetson-c'
    assert 'camera_200' not in owners
    assert previous['camera_102']['node_id'] == 'jetson-b'


@pytest.mark.parametrize('file,field,value', [
    ('jetson-c/cleanup.json', 'local_process_cleanup', False),
    ('jetson-d/session.json', 'started_at', 0),
    ('jetson-a/service-cleanup.json', 'camera_102-jetson-c', 'timeout'),
    ('jetson-a/stop-camera_100-jetson-a.json', 'assignment_id', 'different'),
    ('jetson-a/progress-02-camera_102-jetson-c.json', 'pending', {'assignment_id': 'other'}),
    ('jetson-a/handoff-03-camera_200-jetson-d-journal.json', 'candidate_stop', None),
])
def test_partial_recovery_rejects_incomplete_or_other_execution(partial_case, file, field, value):
    recovery, root, previous = partial_case
    path = root / file
    data = json.loads(path.read_text())
    data[field] = value
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        recovery.partial_evidence(root, previous)


@pytest.mark.parametrize('expires_at', (1600, 999))
def test_preflight_uses_current_runtime_window(modules, tmp_path, monkeypatch, expires_at):
    topology, _ = modules
    serve = importlib.import_module('serve')
    session = object.__new__(serve.Session)
    session.home = Path('/home/sawwave')
    session.node = 'jetson-a'
    session.machine = Path('/etc/machine-id').read_text().strip()
    session.ip = '192.168.88.147'
    session.prepared = session.auth = session.application = session.integration = tmp_path
    session.runtimes = {'camera_100': tmp_path / 'camera_100'}
    (tmp_path / 'node.json').write_text(json.dumps({
        'node_id': session.node, 'machine_id': session.machine,
        'ip': session.ip, 'domain_id': topology.DOMAIN,
    }))
    (tmp_path / 'input-window.json').write_text(json.dumps({'expires_at': expires_at}))
    monkeypatch.setattr(serve, 'RUNTIME', tmp_path)
    monkeypatch.setattr(serve.os, 'geteuid', lambda: 1000)
    monkeypatch.setattr(serve.platform, 'machine', lambda: 'aarch64')
    monkeypatch.setattr(serve.time, 'time', lambda: 1000)
    monkeypatch.setattr(serve, 'verify_files', lambda root: None)
    session.command = lambda args: SimpleNamespace(
        stdout=session.ip.encode() if args[0] == 'hostname' else b'arm64')
    original_read = Path.read_text

    def read(path, *args, **kwargs):
        if path == session.home / 'product-acd-runtime-01/input-window.json':
            return json.dumps({'expires_at': 999})
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'read_text', read)

    def manifest(path):
        assert path == tmp_path / 'camera_100'
        raise RuntimeError('모델 검사 도달')

    monkeypatch.setitem(sys.modules, 'src.services.edge_service', SimpleNamespace(
        ServiceManifest=lambda path: manifest(path.parent)))
    if expires_at > 1000:
        with pytest.raises(RuntimeError, match='모델 검사 도달'):
            session.preflight()
        assert session.input_expires_at == expires_at
    else:
        with pytest.raises(ValueError, match='중계 유효시간 부족 또는 만료'):
            session.preflight()


@pytest.fixture
def stopped_case(partial_case):
    recovery, root, previous = partial_case
    topology = importlib.import_module("topology")
    starts = {
        "jetson-a": 1794896508.9291937,
        "jetson-c": 1794896488.368406,
        "jetson-d": 1794896499.9250946,
    }
    for node, start in starts.items():
        path = root / node / "session.json"
        data = json.loads(path.read_text())
        data["started_at"] = start
        path.write_text(json.dumps(data))
    folder = root / "jetson-a"
    owners = {}
    stops = {
        c + "-" + n: "not_assigned"
        for n in ("jetson-a", "jetson-c", "jetson-d")
        for c in topology.CAMERAS
    }
    for step, (camera, node) in enumerate(
        [
            ("camera_100", "jetson-a"),
            ("camera_102", "jetson-c"),
            ("camera_200", "jetson-d"),
            ("camera_101", "jetson-a"),
            ("camera_101", "jetson-c"),
        ],
        1,
    ):
        owner = dict(
            previous["camera_102"],
            camera_id=camera,
            node_id=node,
            assignment_id="new-" + str(step),
        )
        journal = dict(
            controller_boot_id=recovery.BOOT_ID,
            activated=owner,
            previous=owners.get(camera),
            status="complete" if step < 5 else "waiting_for_result",
            proof={"stored": True} if step < 5 else None,
            last_error=None if step < 5 else "interrupted",
        )
        if step == 5:
            owner.update(state="active", verified_run=recovery.BOOT_ID)
            journal["activated"] = None
            journal["assignment"] = dict(owner)
            journal["requests"] = {"activate_controller": dict(
                response=owner, peer="controller", method="POST",
                path="/v1/assignments/"+owner["assignment_id"]+"/activate",
                body=dict(controller_boot_id=recovery.BOOT_ID, **{k:owner[k] for k in (
                    "session_id", "activation_id", "sequence_floor")}))}
        for name, value in [
            (
                "handoff-" + f"{step:02d}-" + camera + "-" + node + "-journal.json",
                journal,
            ),
            (
                "stop-" + camera + "-" + node + ".json",
                dict(
                    assignment_id=owner["assignment_id"],
                    epoch=owner["epoch"],
                    manifest_id=owner["manifest_id"],
                    expected_boot_id=owner["supervisor_boot_id"],
                    desired_state="stopped",
                ),
            ),
        ]:
            path = folder / name
            path.write_text(json.dumps(value))
            path.chmod(0o600)
        owners[camera] = owner
        stops[camera + "-" + node] = "stopped"
    for name, value in [
        ("service-cleanup.json", stops),
        (
            "owner-after.json",
            dict(
                controller_boot_id=recovery.BOOT_ID,
                owners=owners,
                pending=dict.fromkeys(topology.CAMERAS),
            ),
        ),
    ]:
        path = folder / name
        path.write_text(json.dumps(value))
        path.chmod(0o600)
    return recovery, root, owners


def test_stopped_active_candidate_can_recover_without_claiming_handoff_complete(
    stopped_case,
):
    recovery, root, owners = stopped_case
    assert recovery.stopped_evidence(root) == owners
    assert owners["camera_101"]["node_id"] == "jetson-c"


@pytest.mark.parametrize("mixed_session", [False, True])
@pytest.mark.parametrize("storage_trial", [False, True])
def test_initial_distribution_stop_uses_its_own_sessions(stopped_case, mixed_session, storage_trial):
    recovery, root, _ = stopped_case
    starts = {"jetson-a": 1794897770.0479279, "jetson-c": 1794897740.4123456,
              "jetson-d": 1794897761.5224798}
    if storage_trial:
        starts = {"jetson-a": 1794902370.2408261, "jetson-c": 1794902348.1245508,
                  "jetson-d": 1794902357.8764398}
    for node, started in starts.items():
        path = root / node / "session.json"
        data = json.loads(path.read_text())
        if not (mixed_session and node == "jetson-d"):
            data['started_at'] = started
        path.write_text(json.dumps(data))
    folder = root / "jetson-a"
    after = json.loads((folder / "owner-after.json").read_text())
    after['owners']['camera_101'] = json.loads(
        (folder / "handoff-04-camera_101-jetson-a-journal.json").read_text())['activated']
    (folder / "owner-after.json").write_text(json.dumps(after))
    path = folder / "service-cleanup.json"
    data = json.loads(path.read_text())
    data['camera_101-jetson-c'] = 'not_assigned'
    path.write_text(json.dumps(data))
    if mixed_session:
        with pytest.raises(ValueError):
            recovery.stopped_evidence(root)
    else:
        assert recovery.stopped_evidence(root) == after['owners']


@pytest.mark.parametrize(
    "file,field,value",
    [
        ("jetson-d/cleanup.json", "local_process_cleanup", False),
        ("jetson-c/session.json", "started_at", 0),
        ("jetson-a/stop-camera_101-jetson-c.json", "expected_boot_id", "other"),
        ("jetson-a/handoff-05-camera_101-jetson-c-journal.json", "previous", None),
        ("jetson-a/handoff-05-camera_101-jetson-c-journal.json", "status", "preparing"),
        ("jetson-a/service-cleanup.json", "camera_101-jetson-c", "timeout"),
        ("jetson-a/owner-after.json", "pending", {"camera_101": "another"}),
        ("jetson-a/owner-after.json", "owners", {}),
    ],
)
def test_stopped_recovery_rejects_unproved_execution(stopped_case, file, field, value):
    recovery, root, _ = stopped_case
    path = root / file
    data = json.loads(path.read_text())
    data[field] = value
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        recovery.stopped_evidence(root)


@pytest.mark.parametrize("change", ["response", "path", "barrier", "assignment"])
def test_stopped_recovery_requires_matching_activation_ack(stopped_case, change):
    recovery, root, _ = stopped_case
    path = root / "jetson-a/handoff-05-camera_101-jetson-c-journal.json"
    data = json.loads(path.read_text())
    request = data["requests"]["activate_controller"]
    if change == "response":
        request["response"] = None
    elif change == "path":
        request["path"] = "/v1/assignments/other/activate"
    elif change == "barrier":
        request["body"]["sequence_floor"] += 1
    else:
        data["assignment"]["assignment_id"] = "other"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        recovery.stopped_evidence(root)


@pytest.mark.parametrize("trial,changed", [(5, change) for change in (None, "stop", "session", "pending")]
                         + [(6, change) for change in (None, "stop", "session", "pending", "followup", "live", "process")])
def test_completed_round_recovery_requires_final_stops_and_current_owners(stopped_case, trial, changed):
    recovery, root, _ = stopped_case
    folder = root / "jetson-a"
    starts = ({"jetson-a": 1794898447.9574234, "jetson-c": 1794898429.4479704, "jetson-d": 1794898440.87528}
              if trial == 5 else {"jetson-a": 1794899753.7940087, "jetson-c": 1794899729.2209709, "jetson-d": 1794899746.184549})
    for node, started in starts.items():
        path = root / node / "session.json"
        body = json.loads(path.read_text())
        body["started_at"] = started
        path.write_text(json.dumps(body))
    old = json.loads((folder / "owner-after.json").read_text())
    stops = json.loads((folder / "service-cleanup.json").read_text())
    for step, node in [(5, "jetson-c"), (6, "jetson-d"), (7, "jetson-a")]:
        owner = dict(old["owners"]["camera_101"], node_id=node, assignment_id="round-"+str(step), epoch=step)
        journal = dict(status="complete", proof={"stored": True}, controller_boot_id=recovery.BOOT_ID, activated=owner)
        values = {
            f"handoff-{step:02d}-camera_101-{node}-journal.json": journal,
            f"stop-camera_101-{node}.json": dict(assignment_id=owner["assignment_id"], epoch=step,
                manifest_id=owner["manifest_id"], expected_boot_id=owner["supervisor_boot_id"], desired_state="stopped"),
        }
        for name, value in values.items():
            path = folder / name
            path.write_text(json.dumps(value))
            path.chmod(0o600)
        stops["camera_101-"+node] = "stopped"
    old["owners"]["camera_101"] = owner
    (folder / "service-cleanup.json").write_text(json.dumps(stops))
    (folder / "owner-after.json").write_text(json.dumps(old))
    if trial == 6:
        stops["camera_101-jetson-a"] = "TimeoutError"
        (folder / "service-cleanup.json").write_text(json.dumps(stops))
        followup = dict(node_id="jetson-a", machine_id=recovery.NODES["jetson-a"]["machine_id"],
                        started_at=starts["jetson-a"], current_command=values["stop-camera_101-jetson-a.json"],
                        context_current_session=None, remaining_processes=[],
                        context_identity={k: owner[k] for k in ("node_id", "camera_id", "assignment_id",
                                                               "epoch", "supervisor_boot_id", "session_id")})
        if changed == "followup":
            followup["context_identity"]["session_id"] = "other"
        elif changed == "live":
            followup["context_current_session"] = owner["session_id"]
        elif changed == "process":
            followup["remaining_processes"] = [123]
        path = folder / "stop-confirmed.json"
        path.write_text(json.dumps(followup))
        path.chmod(0o600)
    if changed in ("stop", "session", "pending"):
        path = root / {"stop": "jetson-a/stop-camera_101-jetson-a.json",
                       "session": "jetson-d/session.json", "pending": "jetson-a/owner-after.json"}[changed]
        value = json.loads(path.read_text())
        if changed == "stop":
            value["assignment_id"] = "earlier-a"
        elif changed == "session":
            value["started_at"] = 0
        else:
            value["pending"]["camera_101"] = "other"
        path.write_text(json.dumps(value))
    if changed:
        with pytest.raises(ValueError):
            recovery.stopped_evidence(root)
    else:
        assert recovery.stopped_evidence(root)["camera_101"] == owner
        if trial == 6:
            assert json.loads((folder / "service-cleanup.json").read_text())["camera_101-jetson-a"] == "TimeoutError"


@pytest.mark.parametrize("outcome", ["stopped", "timeout", "changed"])
def test_cleanup_waits_through_status_timeout_but_preserves_deadline_and_identity(modules, tmp_path, monkeypatch, outcome):
    acceptance = importlib.import_module("acceptance")
    clock = [0.0]
    monkeypatch.setattr(acceptance.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(acceptance.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    monkeypatch.setattr(acceptance, "NODES", {"jetson-a": {}})
    monkeypatch.setattr(acceptance, "CAMERAS", ("camera_101",))
    calls = []
    def read(*args):
        calls.append(args)
        if len(calls) == 1:
            return {"service": {"assignment_id": "owned", "status": "running"}}
        if len(calls) == 2 or outcome == "timeout":
            clock[0] += 4
            raise TimeoutError()
        return {"service": {"assignment_id": "other" if outcome == "changed" else "owned", "status": "stopped"}}
    monkeypatch.setattr(acceptance, "read", read)
    sent = []
    monkeypatch.setattr(acceptance, "stop_assignment", lambda *args: sent.append(args) or {"desired_state": "stopped"})
    peers = {"jetson-a": {"cameras": {"camera_101": {"reader": object()}}}}
    owned = {("jetson-a", "camera_101"): {"assignment_id": "owned"}}
    if outcome == "stopped":
        acceptance.cleanup_assignments(SimpleNamespace(root=tmp_path), peers, owned)
    else:
        with pytest.raises(RuntimeError, match="제품 회수 미확인"):
            acceptance.cleanup_assignments(SimpleNamespace(root=tmp_path), peers, owned)
    result = json.loads((tmp_path / "service-cleanup.json").read_text())
    assert result["camera_101-jetson-a"] == {"stopped": "stopped", "timeout": "timeout", "changed": "ValueError"}[outcome]
    assert len(sent) == 1
    assert clock[0] <= 45


@pytest.mark.parametrize("storage_check", [False, True])
def test_storage_check_keeps_four_channels_and_cleanup_without_round_trip(modules, tmp_path, monkeypatch, storage_check):
    acceptance = importlib.import_module("acceptance")
    from src.services.edge_handoff import EdgeHandoff
    topology, _ = modules
    peers = {node: {"cameras": {camera: {"reader": None} for camera in topology.CAMERAS}}
             for node in topology.NODES}
    monkeypatch.setattr(EdgeHandoff, "read_config", lambda _: ({"reader": None}, peers, None))
    current, calls, observations, cleanup = {}, [], [], []

    class Task:
        def __init__(self):
            self.controller = {"reader": None}
            self.state = {}

        def run(self, camera, target, manifest, **kwargs):
            calls.append((camera, target))
            owner = dict(node_id=target, camera_id=camera, manifest_id=manifest,
                         assignment_id=str(len(calls)), epoch=len(calls), supervisor_boot_id="boot",
                         session_id="session", activation_id="activation", sequence_floor=0)
            self.state = {"activated": owner}
            current[camera] = owner
            return dict(status="complete", proof={"stored": True}, previous_stop="stopped")

        def close(self):
            pass

    def read(_, path):
        if path.endswith("automatic-mode/status"):
            return dict(enabled=False, controller_boot_id=acceptance.BOOT_ID)
        if path == "/v1/nodes":
            return {"nodes": [dict(node_id=node, freshness="online",
                                   services_freshness=dict.fromkeys(topology.CAMERAS, "online"),
                                   report={"services": dict.fromkeys(topology.CAMERAS, True)})
                              for node in topology.NODES]}
        if path == "/v1/node/status":
            return {}
        camera = path.split("/")[3]
        return dict(controller_boot_id=acceptance.BOOT_ID, active=current.get(camera),
                    latest_result={"event_sequence": 1}, pending=None)

    monkeypatch.setattr(EdgeHandoff, "from_file", lambda *_: Task())
    monkeypatch.setattr(acceptance, "read", read)
    monkeypatch.setattr(acceptance, "validate_service", lambda *_: None)
    monkeypatch.setattr(acceptance, "ChannelWatch", lambda *_: SimpleNamespace(
        sample=lambda: None, thread=SimpleNamespace(start=lambda: None), finish=lambda: None))
    monkeypatch.setattr(acceptance, "observe_stage", lambda *args, seconds: observations.append(seconds))
    monkeypatch.setattr(acceptance, "cleanup_assignments", lambda session, peers, owned, **_: cleanup.append(dict(owned)))
    session = SimpleNamespace(root=tmp_path, auth=tmp_path, recovery={}, healthy=lambda: None, stop=None)
    result = acceptance.run_acceptance(session, storage_check=storage_check)
    assert result["status"] == "PASS"
    assert calls[:4] == [("camera_100", "jetson-a"), ("camera_102", "jetson-c"),
                         ("camera_200", "jetson-d"), ("camera_101", "jetson-a")]
    assert len(calls) == (4 if storage_check else 7)
    assert observations == ([60] if storage_check else [20] * 4)
    assert len(cleanup) == 1
    assert {camera for node, camera in cleanup[0]} == set(topology.CAMERAS)
    if storage_check:
        assert "reviewed separately" in result["scope"]


def test_kit_sha256sums_matches_all_files(modules):
    serve = importlib.import_module("serve")
    serve.verify_files(serve.HERE)


def test_minipc_template_validation_and_per_camera_isolation(modules, tmp_path):
    import threading

    topology, _ = modules
    serve = importlib.import_module("serve")
    repo_root = Path(__file__).resolve().parents[1]
    identity = tmp_path / "minipc_key"
    identity.write_text("fixture-private-key\n")
    identity.chmod(0o600)
    known_hosts = tmp_path / "known_hosts"
    known_hosts.write_text("192.168.88.136 ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIFixture\n")
    known_hosts.chmod(0o600)
    image_root = tmp_path / "images"
    image_root.mkdir(mode=0o700)
    route = {
        "origin_id": "test-camera-site",
        "remote_platform": "linux",
        "ssh_target": "sawwavetestpc@192.168.88.136",
        "identity_file": str(identity),
        "known_hosts": str(known_hosts),
        "remote_root": "/home/sawwavetestpc/CCTV-Data",
        "receiver_path": "/home/sawwavetestpc/CCTV-Storage/receive.py",
    }
    raw_template = {
        "sources": {},
        "path_mappings": {},
        "image_roots": [str(image_root)],
        "camera_destinations": {camera: dict(route) for camera in topology.CAMERAS},
    }
    template_path = tmp_path / "minipc-template.json"
    template_path.write_text(json.dumps(raw_template))
    template_path.chmod(0o644)
    with pytest.raises(ValueError, match="0600"):
        serve.prepare_minipc_template(template_path, repo_root, topology.CAMERAS)
    template_path.chmod(0o600)
    validated = serve.prepare_minipc_template(template_path, repo_root, topology.CAMERAS)

    bad_sources = dict(raw_template, sources={"detections": "/tmp/a.jsonl"})
    bad_path = tmp_path / "bad-sources.json"
    bad_path.write_text(json.dumps(bad_sources))
    bad_path.chmod(0o600)
    with pytest.raises(ValueError, match="고정 입력"):
        serve.prepare_minipc_template(bad_path, repo_root, topology.CAMERAS)

    missing_camera = dict(
        raw_template,
        camera_destinations={c: dict(route) for c in topology.CAMERAS[:-1]},
    )
    missing_path = tmp_path / "missing-camera.json"
    missing_path.write_text(json.dumps(missing_camera))
    missing_path.chmod(0o600)
    with pytest.raises(ValueError, match="네 채널 전체"):
        serve.prepare_minipc_template(missing_path, repo_root, topology.CAMERAS)

    session = object.__new__(serve.Session)
    session.auth, session.root = tmp_path / "auth", tmp_path / "session"
    session.root.mkdir(mode=0o700)
    session.ip, session.node = "192.168.88.147", "jetson-a"
    session.services = {c: 18444 + i for i, c in enumerate(topology.CAMERAS)}
    session.runtimes = {}
    for camera in topology.CAMERAS:
        runtime_dir = tmp_path / "runtime" / camera
        (runtime_dir / "work").mkdir(parents=True, mode=0o700)
        session.runtimes[camera] = runtime_dir
        role_dir = session.root / ("service-" + camera)
        role_dir.mkdir(mode=0o700)
        (role_dir / "results-context.sqlite3").touch()
    session.minipc_template = validated
    session.minipc_configs = {}
    session.stop = threading.Event()
    session.refresh_loop = lambda: None
    calls = []
    session.start_ros = lambda role, args: calls.append((role, list(args)))
    session.start_host = lambda role, args: calls.append((role, list(args)))
    session.wait_ready = lambda role: None
    try:
        session.start()
    finally:
        # 시험 경로 회수 전에 백그라운드 미니PC 송신 루프의 대기를 끝낸다.
        session.stop.set()
        session.refresh_thread.join()

    state_dirs = set()
    for camera in topology.CAMERAS:
        args = dict(calls)["service-" + camera]
        assert "--minipc-storage" in args
        cfg_path = Path(args[args.index("--minipc-storage") + 1])
        assert cfg_path == session.minipc_configs[camera]
        assert cfg_path.stat().st_mode & 0o777 == 0o600
        cfg = json.loads(cfg_path.read_text())
        state_dir = Path(cfg["state_dir"])
        assert state_dir.is_dir()
        assert state_dir.stat().st_mode & 0o777 == 0o700
        state_dirs.add(str(state_dir))
        assert str((session.runtimes[camera] / "work").resolve()) in cfg["image_roots"]
    assert len(state_dirs) == len(topology.CAMERAS)


@pytest.mark.parametrize("fail_camera", [None, "camera_101"])
def test_close_drains_minipc_after_relays_and_preserves_failure_evidence(modules, tmp_path, fail_camera):
    import subprocess
    import threading

    topology, _ = modules
    serve = importlib.import_module("serve")
    events = []

    def make_proc(role):
        return SimpleNamespace(
            poll=lambda: 0,
            wait=lambda **kw: events.append(("stop", role)),
            returncode=0,
        )

    session = object.__new__(serve.Session)
    session.root, session.lock = tmp_path, None
    session.node = "jetson-a"
    session.python = Path("/usr/bin/python3")
    session.application = tmp_path / "app"
    session.stop, session.refresh_thread = threading.Event(), None
    session.refresh_error = None
    session.services = dict.fromkeys(topology.CAMERAS)
    session.containers = {}
    session.processes = {
        role: make_proc(role)
        for role in (
            *["service-" + c for c in topology.CAMERAS],
            "agent",
            *["relay-" + c for c in topology.CAMERAS],
            "controller",
        )
    }
    session.minipc_configs = {}
    for camera in topology.CAMERAS:
        folder = tmp_path / ("service-" + camera)
        folder.mkdir(mode=0o700)
        (folder / "results-context.sqlite3").write_bytes(b"sqlite-fixture")
        cfg = folder / "minipc-storage.json"
        cfg.write_text("{}")
        cfg.chmod(0o600)
        session.minipc_configs[camera] = cfg

    counts = dict.fromkeys(topology.CAMERAS, 0)

    def fake_command(args, *, timeout=30):
        db_path = Path(args[args.index("--service-context") + 1])
        camera = db_path.parent.name.removeprefix("service-")
        counts[camera] += 1
        events.append(("drain", camera, counts[camera]))
        if camera == fail_camera:
            raise subprocess.CalledProcessError(1, [str(x) for x in args], output=b'{"status":"retry_required"}')
        status = "stored" if camera == "camera_101" and counts[camera] == 1 else "idle"
        body = {"status": "checked", "sessions": [{"session_id": "s1", "status": status}], "ledger_verified": status == "idle"}
        return SimpleNamespace(stdout=(json.dumps(body) + "\n").encode())

    session.command = fake_command
    assert session.close() is True
    stop_indices = [idx for idx, item in enumerate(events) if item[0] == "stop"]
    drain_indices = [idx for idx, item in enumerate(events) if item[0] == "drain"]
    assert max(stop_indices) < min(drain_indices)

    cleanup = json.loads((tmp_path / "cleanup.json").read_text())
    drain = json.loads((tmp_path / "minipc-drain.json").read_text())
    assert (tmp_path / "minipc-drain.json").stat().st_mode & 0o777 == 0o600
    assert cleanup["local_process_cleanup"] is True
    if fail_camera is None:
        assert session.minipc_drain_ok is True
        assert cleanup["minipc_drain_cleanup"] is True
        assert drain["camera_101"] == {"ok": True, "passes": 2, "stored_batches": 1, "sessions": 1}
    else:
        assert session.minipc_drain_ok is False
        assert cleanup["minipc_drain_cleanup"] is False
        assert drain["camera_101"]["ok"] is False
        assert (tmp_path / "service-camera_101/results-context.sqlite3").read_bytes() == b"sqlite-fixture"


@pytest.mark.parametrize("a_status", ["PASS", "FAIL"])
def test_trial08_passed_storage_round_recovery(stopped_case, a_status):
    recovery, root, _ = stopped_case
    starts = {
        "jetson-a": 1794904030.0939832,
        "jetson-c": 1794904010.726412,
        "jetson-d": 1794904022.4960732,
    }
    for node, started in starts.items():
        path = root / node / "session.json"
        body = json.loads(path.read_text())
        body["started_at"] = started
        path.write_text(json.dumps(body))
    a_result = root / "jetson-a/result.json"
    result_body = json.loads(a_result.read_text())
    result_body["status"] = a_status
    a_result.write_text(json.dumps(result_body))
    folder = root / "jetson-a"
    stops = json.loads((folder / "service-cleanup.json").read_text())
    stops["camera_101-jetson-c"] = "not_assigned"
    (folder / "service-cleanup.json").write_text(json.dumps(stops))
    owner_101 = json.loads((folder / "handoff-04-camera_101-jetson-a-journal.json").read_text())["activated"]
    after = json.loads((folder / "owner-after.json").read_text())
    after["owners"]["camera_101"] = owner_101
    (folder / "owner-after.json").write_text(json.dumps(after))
    if a_status == "PASS":
        recovered = recovery.stopped_evidence(root)
        assert recovered["camera_101"] == owner_101
    else:
        with pytest.raises(ValueError):
            recovery.stopped_evidence(root)


def test_session_python_venv_matches_each_node_role(modules, tmp_path, monkeypatch):
    topology, _ = modules
    serve = importlib.import_module("serve")
    for node in topology.NODES:
        prepared = tmp_path / ("product-owner-reader-" + node + "-v1")
        prepared.mkdir()
        current = tmp_path / ("current-" + node)
        current.symlink_to(prepared)
        monkeypatch.setattr(serve, "CURRENT", current)
        session = serve.Session(node, home=tmp_path)
        expected_venv = "deepstream71" if node in ("jetson-a", "jetson-b") else "cctv-ds71"
        assert session.python == tmp_path / f"venvs/{expected_venv}/bin/python3"


@pytest.mark.parametrize("drain_ok", [True, False])
def test_trial09_minipc_storage_round_recovery_requires_drain_cleanup(stopped_case, drain_ok):
    recovery, root, _ = stopped_case
    starts = {
        "jetson-a": 1794967816.612915,
        "jetson-c": 1794967766.914406,
        "jetson-d": 1794967787.9756715,
    }
    for node, started in starts.items():
        session_path = root / node / "session.json"
        session_body = json.loads(session_path.read_text())
        session_body["started_at"] = started
        session_path.write_text(json.dumps(session_body))

        cleanup_path = root / node / "cleanup.json"
        cleanup_body = json.loads(cleanup_path.read_text())
        cleanup_body["minipc_drain_cleanup"] = drain_ok if node != "jetson-d" else drain_ok
        cleanup_path.write_text(json.dumps(cleanup_body))

        result_path = root / node / "result.json"
        result_body = json.loads(result_path.read_text())
        if node == "jetson-a":
            result_body["status"] = "PASS"
        result_body["minipc_drain_cleanup"] = drain_ok
        result_path.write_text(json.dumps(result_body))

    folder = root / "jetson-a"
    stops = json.loads((folder / "service-cleanup.json").read_text())
    stops["camera_101-jetson-c"] = "not_assigned"
    (folder / "service-cleanup.json").write_text(json.dumps(stops))
    owner_101 = json.loads((folder / "handoff-04-camera_101-jetson-a-journal.json").read_text())["activated"]
    after = json.loads((folder / "owner-after.json").read_text())
    after["owners"]["camera_101"] = owner_101
    (folder / "owner-after.json").write_text(json.dumps(after))
    if drain_ok:
        recovered = recovery.stopped_evidence(root)
        assert recovered["camera_101"] == owner_101
    else:
        with pytest.raises(ValueError):
            recovery.stopped_evidence(root)


@pytest.mark.parametrize("storage_check", [False, True])
def test_pole_four_channel_runs_all_cameras_on_single_node_and_cycles_through_b(modules, tmp_path, monkeypatch, storage_check):
    acceptance = importlib.import_module("acceptance")
    from src.services.edge_handoff import EdgeHandoff
    topology, _ = modules
    peers = {node: {"cameras": {camera: {"reader": None} for camera in topology.CAMERAS}}
             for node in topology.NODES}
    monkeypatch.setattr(EdgeHandoff, "read_config", lambda _: ({"reader": None}, peers, None))
    current, calls, observations, cleanup = {}, [], [], []

    class Task:
        def __init__(self):
            self.controller = {"reader": None}
            self.state = {}

        def run(self, camera, target, manifest, **kwargs):
            calls.append((camera, target))
            owner = dict(node_id=target, camera_id=camera, manifest_id=manifest,
                         assignment_id=str(len(calls)), epoch=len(calls), supervisor_boot_id="boot",
                         session_id="session", activation_id="activation", sequence_floor=0)
            self.state = {"activated": owner}
            current[camera] = owner
            return dict(status="complete", proof={"stored": True}, previous_stop="stopped")

        def close(self):
            pass

    def read(_, path):
        if path.endswith("automatic-mode/status"):
            return dict(enabled=False, controller_boot_id=acceptance.BOOT_ID)
        if path == "/v1/nodes":
            return {"nodes": [dict(node_id=node, freshness="online",
                                   services_freshness=dict.fromkeys(topology.CAMERAS, "online"),
                                   report={"services": dict.fromkeys(topology.CAMERAS, True)})
                              for node in topology.NODES]}
        if path == "/v1/node/status":
            return {}
        camera = path.split("/")[3]
        return dict(controller_boot_id=acceptance.BOOT_ID, active=current.get(camera),
                    latest_result={"event_sequence": 1}, pending=None)

    monkeypatch.setattr(EdgeHandoff, "from_file", lambda *_: Task())
    monkeypatch.setattr(acceptance, "read", read)
    monkeypatch.setattr(acceptance, "validate_service", lambda *_: None)
    monkeypatch.setattr(acceptance, "ChannelWatch", lambda *_: SimpleNamespace(
        sample=lambda: None, thread=SimpleNamespace(start=lambda: None), finish=lambda: None))
    monkeypatch.setattr(acceptance, "observe_stage", lambda *args, seconds: observations.append(seconds))
    monkeypatch.setattr(acceptance, "cleanup_assignments", lambda session, peers, owned, **_: cleanup.append(dict(owned)))
    session = SimpleNamespace(root=tmp_path, auth=tmp_path, recovery={}, healthy=lambda: None, stop=None)
    result = acceptance.run_acceptance(session, storage_check=storage_check, pole_four_channel=True)
    assert result["status"] == "PASS"
    assert calls[:4] == [("camera_100", "jetson-a"), ("camera_102", "jetson-a"),
                         ("camera_200", "jetson-a"), ("camera_101", "jetson-a")]
    if storage_check:
        assert len(calls) == 4
        assert observations == [60]
        assert {(node, cam) for node, cam in cleanup[0]} == {("jetson-a", cam) for cam in topology.CAMERAS}
    else:
        assert calls[4:] == [("camera_101", "jetson-b"), ("camera_101", "jetson-c"),
                             ("camera_101", "jetson-d"), ("camera_101", "jetson-a")]
        assert observations == [20] * 5
        assert {node for node, _ in cleanup[0]} == {"jetson-a", "jetson-b", "jetson-c", "jetson-d"}




def test_every_node_has_its_own_pole_phase_plan(modules):
    acceptance = importlib.import_module("acceptance")
    topology, _ = modules
    order = list(topology.NODES)
    for index, node in enumerate(order):
        steps = acceptance.pole_phase_steps(node)
        neighbor = order[(index + 1) % len(order)]
        assert steps[:4] == tuple((camera, node) for camera in ("camera_100", "camera_102", "camera_200", "camera_101"))
        assert steps[4:] == (("camera_101", neighbor), ("camera_101", node))
        assert neighbor != node
        assert acceptance.pole_phase_steps(node, bounce=False) == steps[:4]


@pytest.mark.parametrize("final", [False, True])
def test_non_a_orchestrator_adopts_live_owners_and_hands_over_without_cleanup(modules, tmp_path, monkeypatch, final):
    acceptance = importlib.import_module("acceptance")
    from src.services.edge_handoff import EdgeHandoff
    topology, _ = modules
    peers = {node: {"cameras": {camera: {"reader": node} for camera in topology.CAMERAS}}
             for node in topology.NODES}
    monkeypatch.setattr(EdgeHandoff, "read_config", lambda _: ({"reader": "controller"}, peers, None))
    current = {camera: dict(node_id="jetson-a", camera_id=camera, manifest_id="product-pose-helmet-v1",
                            assignment_id="a-" + camera, epoch=1, supervisor_boot_id="boot-a",
                            session_id="s", activation_id="x", sequence_floor=0)
               for camera in topology.CAMERAS}
    calls, guards, validated, cleanup = [], [], [], []

    class Task:
        def __init__(self):
            self.controller = {"reader": None}
            self.state = {}

        def run(self, camera, target, manifest, **kwargs):
            guards.append(self.controller["reader"].expected["node_id"])
            calls.append((camera, target))
            owner = dict(current[camera], node_id=target, assignment_id=str(len(calls)), epoch=len(calls) + 1)
            self.state = {"activated": owner}
            current[camera] = owner
            return dict(status="complete", proof={"stored": True}, previous_stop="stopped")

        def close(self):
            pass

    def read(_, path):
        if path.endswith("automatic-mode/status"):
            return dict(enabled=False, controller_boot_id=acceptance.BOOT_ID)
        if path == "/v1/nodes":
            return {"nodes": [dict(node_id=node, freshness="online",
                                   services_freshness=dict.fromkeys(topology.CAMERAS, "online"),
                                   report={"services": dict.fromkeys(topology.CAMERAS, True)})
                              for node in topology.NODES]}
        if path == "/v1/node/status":
            return {}
        camera = path.split("/")[3]
        return dict(controller_boot_id=acceptance.BOOT_ID, active=current.get(camera),
                    latest_result={"event_sequence": 1}, pending=None)

    monkeypatch.setattr(EdgeHandoff, "from_file", lambda *_: Task())
    monkeypatch.setattr(acceptance, "read", read)
    monkeypatch.setattr(acceptance, "validate_service", lambda snapshot, assignment: validated.append(assignment["node_id"]))
    monkeypatch.setattr(acceptance, "ChannelWatch", lambda *_: SimpleNamespace(
        sample=lambda: None, thread=SimpleNamespace(start=lambda: None), finish=lambda: None))
    monkeypatch.setattr(acceptance, "observe_stage", lambda *args, seconds: None)
    monkeypatch.setattr(acceptance, "cleanup_assignments", lambda session, peers, owned, **_: cleanup.append(dict(owned)))
    session = SimpleNamespace(root=tmp_path, auth=tmp_path, recovery={}, healthy=lambda: None, stop=None)
    steps = acceptance.pole_phase_steps("jetson-b")
    result = acceptance.run_plan(session, steps, scope="b pole", adopt_live=True,
                                 cleanup_on_success=final, require_every_stop=True)
    assert result["status"] == "PASS"
    assert calls == list(steps)
    # 이어받은 첫 인계는 A의 실행 담당을, 왕복 인계는 B 자신의 직전 배정을 기대값으로 사용한다.
    assert guards[:4] == ["jetson-a"] * 4
    assert guards[4:] == ["jetson-b", "jetson-c"]
    assert validated[:4] == ["jetson-a"] * 4
    assert bool(cleanup) is final
    assert (tmp_path / "owner-after.json").exists() is final
    latest = json.loads((tmp_path / "owners-latest.json").read_text())
    assert {item["node_id"] for item in latest.values()} == {"jetson-b"}


def test_adopt_live_rejects_owner_without_running_service(modules, tmp_path, monkeypatch):
    acceptance = importlib.import_module("acceptance")
    from src.services.edge_handoff import EdgeHandoff
    topology, _ = modules
    peers = {node: {"cameras": {camera: {"reader": node} for camera in topology.CAMERAS}}
             for node in topology.NODES}
    monkeypatch.setattr(EdgeHandoff, "read_config", lambda _: ({"reader": "controller"}, peers, None))

    def read(_, path):
        if path.endswith("automatic-mode/status"):
            return dict(enabled=False, controller_boot_id=acceptance.BOOT_ID)
        if path == "/v1/nodes":
            return {"nodes": [dict(node_id=node, freshness="online",
                                   services_freshness=dict.fromkeys(topology.CAMERAS, "online"),
                                   report={"services": dict.fromkeys(topology.CAMERAS, True)})
                              for node in topology.NODES]}
        if path == "/v1/node/status":
            return {"node_id": "jetson-a", "service": {"status": "stopped"}}
        camera = path.split("/")[3]
        return dict(controller_boot_id=acceptance.BOOT_ID, pending=None, active=dict(
            node_id="jetson-a", camera_id=camera, manifest_id="product-pose-helmet-v1", assignment_id="a",
            epoch=1, supervisor_boot_id="b", session_id="s", activation_id="x", sequence_floor=0))

    monkeypatch.setattr(acceptance, "read", read)
    session = SimpleNamespace(root=tmp_path, auth=tmp_path, recovery={}, healthy=lambda: None, stop=None)
    with pytest.raises(ValueError):
        acceptance.run_plan(session, acceptance.pole_phase_steps("jetson-c"), scope="c", adopt_live=True)


def test_runtime_configuration_supports_primary_interval_30_10_and_rejects_invalid(modules, tmp_path):
    runtime = importlib.import_module("prepare_runtime")
    origin, dest = tmp_path / "old", tmp_path / "new"
    original = {
        "argv": ["/venv/python", "-B", "/existing/main.py", "--cameras", str(origin / "cameras.json")],
        "cwd": str(origin / "work"),
        "environment_file": str(origin / "environment.json"),
        "models": [{"path": "/existing/person.engine", "sha256": "fixture"}],
    }
    environment = {"DS_PRIMARY_INTERVAL": "1", "DS_HELMET_INTERVAL": "1", "APPEARANCES_DB": str(origin / "work/db.sqlite3")}
    cameras = [{"id": "camera_100", "source": "old", "enabled": True}]
    _, env_10hz, _ = runtime.runtime_configuration(
        origin, dest, original, environment, cameras, "new", primary_interval="2"
    )
    assert env_10hz["DS_PRIMARY_INTERVAL"] == "2"
    assert env_10hz["DS_HELMET_INTERVAL"] == "1"
    assert "DS_DECODER_DROP_FRAME_INTERVAL" not in env_10hz and "DS_RTSP_TCP_ONLY" not in env_10hz
    for decoder_interval in (0, 3, 30):
        manifest, direct_env, direct_cameras = runtime.runtime_configuration(
            origin, dest, original, environment, cameras, "direct",
            primary_interval=0, direct_decoder_interval=decoder_interval,
        )
        assert [direct_env[k] for k in (
            "DS_PRIMARY_INTERVAL", "DS_HELMET_INTERVAL", "DS_RTSP_TCP_ONLY", "DS_DECODER_DROP_FRAME_INTERVAL"
        )] == ["0", "1", "1", str(decoder_interval)]
        assert manifest["models"] == original["models"] and direct_cameras[0]["source"] == "direct"
        _, relay_env, _ = runtime.runtime_configuration(
            origin, dest, original, direct_env, cameras, "relay", primary_interval=2,
        )
        assert "DS_DECODER_DROP_FRAME_INTERVAL" not in relay_env
        assert relay_env["DS_RTSP_TCP_ONLY"] == "1" and relay_env["DS_PRIMARY_INTERVAL"] == "2"
    for invalid in (-1, 31, True, "invalid"):
        with pytest.raises(ValueError, match="디코더"):
            runtime.runtime_configuration(
                origin, dest, original, environment, cameras, "direct",
                primary_interval=0, direct_decoder_interval=invalid,
            )
    assert environment["DS_PRIMARY_INTERVAL"] == "1"
    for bad in ("0", "3", "ten"):
        with pytest.raises(ValueError):
            runtime.runtime_configuration(
                origin, dest, original, environment, cameras, "new", primary_interval=bad
            )


def test_orchestrator_stopped_evidence_and_pending_abort_reconciliation(modules, tmp_path, monkeypatch):
    topology, _ = modules
    recovery = importlib.import_module("recovery")
    acceptance = importlib.import_module("acceptance")
    from src.services.edge_handoff import EdgeHandoff

    roles = ["agent", "controller", *[r + c for c in topology.CAMERAS for r in ("service-", "relay-")]]
    for idx, (node, info) in enumerate(topology.NODES.items()):
        sdir = tmp_path / "serve" / node
        sdir.mkdir(parents=True)
        for name, body in (
            ("session.json", {"node_id": node, "machine_id": info["machine_id"], "started_at": 1000.0 + idx, "limit_seconds": 1680}),
            ("cleanup.json", {"processes": dict.fromkeys(roles, True), "local_process_cleanup": True, "minipc_drain_cleanup": True}),
            ("result.json", {"status": "STOPPED", "local_process_cleanup": True, "minipc_drain_cleanup": True}),
        ):
            p = sdir / name
            p.write_text(json.dumps(body))
            p.chmod(0o600)

    orch = tmp_path / "orchestrator"
    orch.mkdir()
    (orch / "session.json").write_text(json.dumps({
        "node_id": "jetson-b", "machine_id": topology.NODES["jetson-b"]["machine_id"],
        "started_at": 1200.0, "limit_seconds": 600, "role": "orchestrator",
    }))
    (orch / "session.json").chmod(0o600)

    owners = {}
    stops = {c + "-" + n: "not_assigned" for n in topology.NODES for c in topology.CAMERAS}
    for step, cam in enumerate(("camera_100", "camera_102", "camera_200", "camera_101"), 1):
        act = {
            "assignment_id": f"b-{step}", "epoch": 10 + step, "node_id": "jetson-b", "camera_id": cam,
            "manifest_id": "product-pose-helmet-v1", "supervisor_boot_id": f"old-b-boot-{cam}",
            "session_id": f"sess-{step}", "activation_id": f"act-{step}", "sequence_floor": 0,
        }
        owners[cam] = act
        label = f"{step:02d}-{cam}-jetson-b"
        for fname, body in (
            (f"handoff-{label}-journal.json", {"controller_boot_id": recovery.BOOT_ID, "status": "complete", "proof": {"stored": True}, "activated": act}),
            (f"stop-{cam}-jetson-b.json", {"assignment_id": act["assignment_id"], "epoch": act["epoch"], "manifest_id": act["manifest_id"], "expected_boot_id": act["supervisor_boot_id"], "desired_state": "stopped"}),
        ):
            fp = orch / fname
            fp.write_text(json.dumps(body))
            fp.chmod(0o600)
        stops[f"{cam}-jetson-b"] = "stopped"

    cand = {
        "assignment_id": "c-cand-34", "camera_id": "camera_101", "epoch": 34, "node_id": "jetson-c",
        "supervisor_boot_id": "old-c-boot-101", "manifest_id": "product-pose-helmet-v1",
        "state": "preparing", "expected_id": owners["camera_101"]["assignment_id"],
        "expected_epoch": owners["camera_101"]["epoch"],
    }
    for fname, body in (
        ("handoff-05-camera_101-jetson-c-journal.json", {
            "controller_boot_id": recovery.BOOT_ID, "status": "waiting_for_ready", "last_error": "interrupted",
            "intent": {"camera_id": "camera_101", "target_node": "jetson-c"}, "previous": owners["camera_101"],
            "assignment": cand,
        }),
        ("stop-camera_101-jetson-c.json", {
            "assignment_id": cand["assignment_id"], "epoch": cand["epoch"], "manifest_id": cand["manifest_id"],
            "expected_boot_id": cand["supervisor_boot_id"], "desired_state": "stopped",
        }),
        ("service-cleanup.json", {**stops, "camera_101-jetson-c": "stopped"}),
        ("owner-after.json", {
            "controller_boot_id": recovery.BOOT_ID, "owners": owners,
            "pending": {c: (cand if c == "camera_101" else None) for c in topology.CAMERAS},
        }),
    ):
        fp = orch / fname
        fp.write_text(json.dumps(body))
        fp.chmod(0o600)

    rec_owners, rec_pending = recovery.stopped_evidence_with_pending(tmp_path)
    assert rec_owners == owners
    assert rec_pending == {"camera_101": cand}

    # run_plan이 새 감독자 정지 확인 뒤 공식 abort를 먼저 호출하는지 검증한다.
    aborted_calls = []
    pending_state = {"camera_101": cand}

    class ControlClient:
        def request(self, method, path, body=None):
            aborted_calls.append((method, path, body["controller_boot_id"]))
            pending_state["camera_101"] = None
            return 200, {"assignment_id": cand["assignment_id"], "state": "aborted"}

    peers = {node: {"cameras": {camera: {"reader": (node, camera)} for camera in topology.CAMERAS}}
             for node in topology.NODES}
    monkeypatch.setattr(EdgeHandoff, "read_config", lambda _: ({"reader": "controller", "control": ControlClient()}, peers, None))
    live_owners = dict(owners)

    class RecoveryTask:
        def __init__(self):
            self.controller = {"reader": None}
            self.state = {}

        def arm(self, old, boot):
            pass

        def run(self, camera, target, manifest, **kwargs):
            new_owner = dict(live_owners[camera], node_id=target, assignment_id=f"new-{camera}", epoch=40)
            self.state = {"activated": new_owner}
            live_owners[camera] = new_owner
            return {"status": "complete", "proof": {"stored": True}, "previous_stop": "stopped"}

        def close(self):
            pass

    def fake_read(client_id, path):
        if path.endswith("automatic-mode/status"):
            return {"enabled": False, "controller_boot_id": acceptance.BOOT_ID}
        if path == "/v1/nodes":
            return {"nodes": [{"node_id": n, "freshness": "online",
                               "services_freshness": dict.fromkeys(topology.CAMERAS, "online"),
                               "report": {"services": dict.fromkeys(topology.CAMERAS, True)}}
                              for n in topology.NODES]}
        if path == "/v1/node/status":
            node, camera = client_id
            return {"node_id": node, "boot_id": f"fresh-{node}-{camera}", "service": {
                "supervisor_boot_id": f"fresh-{node}-{camera}", "status": "stopped", "ready": False,
                "assignment_id": None, "session_id": None, "activation": None,
                "camera_id": camera, "manifest_id": "product-pose-helmet-v1",
            }}
        camera = path.split("/")[3]
        return {"controller_boot_id": acceptance.BOOT_ID, "active": live_owners[camera],
                "latest_result": {"event_sequence": 5}, "pending": pending_state.get(camera)}

    monkeypatch.setattr(recovery.RecoveryHandoff, "from_file", lambda *_: RecoveryTask())
    monkeypatch.setattr(acceptance, "read", fake_read)
    monkeypatch.setattr(acceptance, "validate_service", lambda *_: None)
    monkeypatch.setattr(acceptance, "ChannelWatch", lambda *_: SimpleNamespace(
        sample=lambda: None, thread=SimpleNamespace(start=lambda: None), finish=lambda: None))
    monkeypatch.setattr(acceptance, "observe_stage", lambda *args, seconds: None)
    monkeypatch.setattr(acceptance, "cleanup_assignments", lambda *args, **kwargs: None)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    session = SimpleNamespace(root=run_dir, auth=tmp_path, recovery=rec_owners,
                              recovery_pending=rec_pending, healthy=lambda: None, stop=None)
    out = acceptance.run_plan(session, acceptance.pole_phase_steps("jetson-c", bounce=False),
                              scope="c pole 30/10", cleanup_on_success=False, require_every_stop=True)
    assert out["status"] == "PASS"
    assert aborted_calls == [("POST", "/v1/assignments/c-cand-34/abort", acceptance.BOOT_ID)]
    assert (run_dir / "reconciled-pending-camera_101.json").is_file()


def test_orchestrator_stopped_evidence_accepts_recall_slot_final_epoch(modules, tmp_path):
    topology, _ = modules
    recovery = importlib.import_module("recovery")
    roles = ["agent", "controller", *[r + c for c in topology.CAMERAS for r in ("service-", "relay-")]]
    for idx, (node, info) in enumerate(topology.NODES.items()):
        sdir = tmp_path / "serve" / node
        sdir.mkdir(parents=True)
        for name, body in (
            ("session.json", {"node_id": node, "machine_id": info["machine_id"], "started_at": 2000.0 + idx, "limit_seconds": 1680}),
            ("cleanup.json", {"processes": dict.fromkeys(roles, True), "local_process_cleanup": True, "minipc_drain_cleanup": True}),
            ("result.json", {"status": "STOPPED", "local_process_cleanup": True, "minipc_drain_cleanup": True}),
        ):
            fp = sdir / name
            fp.write_text(json.dumps(body))
            fp.chmod(0o600)

    orch = tmp_path / "orchestrator"
    orch.mkdir()
    session_file = orch / "session.json"
    session_file.write_text(json.dumps({
        "node_id": "jetson-a", "machine_id": topology.NODES["jetson-a"]["machine_id"],
        "started_at": 2100.0, "limit_seconds": 600, "role": "orchestrator",
    }))
    session_file.chmod(0o600)

    owners = {}
    stops = {c + "-" + n: "not_assigned" for n in topology.NODES for c in topology.CAMERAS}
    for step, cam in enumerate(("camera_100", "camera_102", "camera_200", "camera_101"), 1):
        act = {
            "assignment_id": f"a-{step}", "epoch": 20 + step, "node_id": "jetson-a", "camera_id": cam,
            "manifest_id": "product-pose-helmet-v1", "supervisor_boot_id": f"a-boot-{cam}",
            "session_id": f"sess-{step}", "activation_id": f"act-{step}", "sequence_floor": 0,
        }
        owners[cam] = act
        jfile = orch / f"handoff-{step:02d}-{cam}-jetson-a-journal.json"
        jfile.write_text(json.dumps({"controller_boot_id": recovery.BOOT_ID, "status": "complete", "proof": {"stored": True}, "activated": act}))
        jfile.chmod(0o600)
        sfile = orch / f"stop-{cam}-jetson-a.json"
        sfile.write_text(json.dumps({"assignment_id": act["assignment_id"], "epoch": act["epoch"], "manifest_id": act["manifest_id"], "expected_boot_id": act["supervisor_boot_id"], "desired_state": "stopped"}))
        sfile.chmod(0o600)
        stops[f"{cam}-jetson-a"] = "stopped"

    b_act = dict(owners["camera_101"], assignment_id="b-50", epoch=50, node_id="jetson-b", supervisor_boot_id="b-boot-101")
    a_recall = dict(owners["camera_101"], assignment_id="a-51", epoch=51, node_id="jetson-a", supervisor_boot_id="a-boot-camera_101")
    for fname, body in (
        ("handoff-05-camera_101-jetson-b-journal.json", {
            "controller_boot_id": recovery.BOOT_ID, "status": "complete", "proof": {"stored": True},
            "previous": owners["camera_101"], "previous_stop": "stopped", "activated": b_act,
        }),
        ("stop-camera_101-jetson-b.json", {
            "assignment_id": b_act["assignment_id"], "epoch": b_act["epoch"], "manifest_id": b_act["manifest_id"],
            "expected_boot_id": b_act["supervisor_boot_id"], "desired_state": "stopped",
        }),
        ("handoff-06-camera_101-jetson-a-journal.json", {
            "controller_boot_id": recovery.BOOT_ID, "status": "complete", "proof": {"stored": True},
            "previous": b_act, "previous_stop": "stopped", "activated": a_recall,
        }),
        ("stop-camera_101-jetson-a.json", {
            "assignment_id": a_recall["assignment_id"], "epoch": a_recall["epoch"], "manifest_id": a_recall["manifest_id"],
            "expected_boot_id": a_recall["supervisor_boot_id"], "desired_state": "stopped",
        }),
        ("service-cleanup.json", {**stops, "camera_101-jetson-b": "stopped"}),
        ("owner-after.json", {
            "controller_boot_id": recovery.BOOT_ID,
            "owners": {**owners, "camera_101": a_recall},
            "pending": dict.fromkeys(topology.CAMERAS, None),
        }),
    ):
        fp = orch / fname
        fp.write_text(json.dumps(body))
        fp.chmod(0o600)

    rec_owners, rec_pending = recovery.stopped_evidence_with_pending(tmp_path)
    assert rec_owners["camera_101"] == a_recall
    assert rec_pending == {}


def test_auto_pole_threshold_calibration(modules):
    topology, _ = modules
    auto_pole = importlib.import_module("auto_pole")
    samples = []
    for mem_a in (18.2, 18.5, 18.4):
        samples.append([
            {
                "node_id": node,
                "report": {
                    "resources": {
                        "cpu_percent": 22.0 if node == "jetson-a" else 11.0,
                        # 순간 GPU 0% 표본이 섞여도 지속 분리된 지표(cpu/memory)만 과부하 신호로 잡히는지 확인한다.
                        "gpu_percent": 0.0 if (node == "jetson-a" and mem_a == 18.4) else (25.0 if node == "jetson-a" else 0.0),
                        "memory_percent": mem_a if node == "jetson-a" else 8.6,
                    }
                },
            }
            for node in topology.NODES
        ])
    cal = auto_pole.calibrate_pole_thresholds(samples, "jetson-a")
    assert set(cal["separated_metrics"]) == {"cpu_percent", "memory_percent"}
    assert cal["available_percent"]["memory_percent"] < cal["overload_percent"]["memory_percent"] < 18.2
    assert cal["available_percent"]["gpu_percent"] == 85.0
    assert cal["overload_percent"]["gpu_percent"] == 95.0

    fb = auto_pole.calibrate_failback_thresholds(samples, "jetson-b", "jetson-a")
    for key in ("cpu_percent", "gpu_percent", "memory_percent"):
        assert fb["available_percent"][key] < fb["overload_percent"][key] <= 98.0


def test_verify_files_fences_legacy_writer_until_fleet_compatible(modules, tmp_path):
    from scripts.ops import prepare_owner_reader as reader_prep

    serve = importlib.import_module("serve")
    src_dir = tmp_path / "source"
    dst_dir = tmp_path / "prepared"
    (src_dir / "integration").mkdir(parents=True)
    name = "integration/partitioned_storage.py"
    code = (
        "import hashlib\n"
        "def replay(saved, signature, operation):\n"
        "        if saved is not None:\n" + reader_prep.OLD +
        "                raise ValueError('conflict')\n"
        "            return saved['response']\n"
        "def write(writes, request_key, signature, response, operation):\n"
        "    writes[request_key] = dict(command=signature, response=response)\n"
    ).encode()
    (src_dir / name).write_bytes(code)
    manifest = f"{reader_prep.digest(code)}  {name}\n".encode()
    (src_dir / "SHA256SUMS").write_bytes(manifest)

    reader_prep.prepare(src_dir, dst_dir, reader_prep.digest(manifest), {name: reader_prep.digest(code)})
    with pytest.raises(ValueError, match="fleet_compatible"):
        serve.verify_files(dst_dir)

    reader_prep.enable_compact_writer(dst_dir)
    serve.verify_files(dst_dir)


def test_plan_evacuation_spreads_by_load_and_waves_avoid_same_target(modules):
    auto_pole = importlib.import_module("auto_pole")
    entries = [
        {"node_id": n, "freshness": "online" if n != "jetson-a" else "stale",
         "report": {"resources": {"cpu_percent": c, "gpu_percent": g, "memory_percent": 8.0}}}
        for n, c, g in (("jetson-a", 30, 96), ("jetson-b", 3, 0), ("jetson-c", 4, 0), ("jetson-d", 2, 0))
    ]
    cams = ["camera_100", "camera_101", "camera_102", "camera_200"]
    targets, waves = auto_pole.plan_evacuation(entries, "jetson-a", cams)
    assert "jetson-a" not in targets.values()
    assert targets == {"camera_100": "jetson-d", "camera_101": "jetson-b", "camera_102": "jetson-c", "camera_200": "jetson-d"}
    assert waves == [cams[:3], cams[3:]]
    for wave in waves:
        assert len({targets[c] for c in wave}) == len(wave)
    with pytest.raises(ValueError):
        auto_pole.plan_evacuation([dict(e, freshness="stale") for e in entries], "jetson-a", cams)


def test_cleanup_marks_down_node_slots_without_contacting_them(modules, tmp_path):
    topology, _ = modules
    acceptance = importlib.import_module("acceptance")
    session = SimpleNamespace(root=tmp_path)
    peers = {n: {"cameras": {c: {} for c in topology.CAMERAS}} for n in topology.NODES}
    owned = {("jetson-a", c): {"assignment_id": "a-" + c} for c in topology.CAMERAS}
    acceptance.cleanup_assignments(session, peers, owned, down_nodes=("jetson-a",))
    cleanup = json.loads((tmp_path / "service-cleanup.json").read_text())
    assert {k for k, v in cleanup.items() if v == "node_down"} == {c + "-jetson-a" for c in topology.CAMERAS}
    (tmp_path / "service-cleanup.json").unlink()
    # 장애 노드로 지정하지 않은 노드의 미회수는 기존처럼 실패로 남긴다.
    with pytest.raises(RuntimeError):
        acceptance.cleanup_assignments(session, peers, owned, down_nodes=())


def test_orchestrator_stopped_evidence_accepts_node_down_evacuation(modules, tmp_path):
    topology, _ = modules
    recovery = importlib.import_module("recovery")
    roles = ["agent", "controller", *[r + c for c in topology.CAMERAS for r in ("service-", "relay-")]]
    for idx, (node, info) in enumerate(topology.NODES.items()):
        sdir = tmp_path / "serve" / node
        sdir.mkdir(parents=True)
        for name, body in (
            ("session.json", {"node_id": node, "machine_id": info["machine_id"], "started_at": 2000.0 + idx, "limit_seconds": 1680}),
            ("cleanup.json", {"processes": dict.fromkeys(roles, True), "local_process_cleanup": True, "minipc_drain_cleanup": True}),
            ("result.json", {"status": "STOPPED", "local_process_cleanup": True, "minipc_drain_cleanup": True}),
        ):
            fp = sdir / name
            fp.write_text(json.dumps(body))
            fp.chmod(0o600)
    orch = tmp_path / "orchestrator"
    orch.mkdir()

    def put(name, body):
        fp = orch / name
        fp.write_text(json.dumps(body))
        fp.chmod(0o600)

    put("session.json", {"node_id": "jetson-b", "machine_id": topology.NODES["jetson-b"]["machine_id"],
                         "started_at": 2100.0, "limit_seconds": 600, "role": "orchestrator"})
    base = {"manifest_id": "product-pose-helmet-v1", "sequence_floor": 0}
    order = ("camera_100", "camera_102", "camera_200", "camera_101")
    a_items, evac = {}, {}
    for step, cam in enumerate(order, 1):
        a_items[cam] = dict(base, assignment_id=f"a-{step}", epoch=20 + step, node_id="jetson-a", camera_id=cam,
                            supervisor_boot_id="a-boot", session_id=f"s-{step}", activation_id=f"x-{step}")
        put(f"handoff-{step:02d}-{cam}-jetson-a-journal.json",
            {"controller_boot_id": recovery.BOOT_ID, "status": "complete", "proof": {"stored": True}, "activated": a_items[cam]})
    stops = {c + "-" + n: "not_assigned" for n in topology.NODES for c in topology.CAMERAS}
    targets = {"camera_100": "jetson-d", "camera_102": "jetson-b", "camera_200": "jetson-c", "camera_101": "jetson-d"}
    for step, cam in enumerate(order, 5):
        node = targets[cam]
        evac[cam] = dict(a_items[cam], assignment_id=f"e-{step}", epoch=40 + step, node_id=node,
                         supervisor_boot_id=node + "-boot", session_id=f"es-{step}", activation_id=f"ex-{step}")
        put(f"handoff-{step:02d}-{cam}-{node}-journal.json", {
            "controller_boot_id": recovery.BOOT_ID, "status": "complete", "proof": {"stored": True},
            "previous": a_items[cam], "previous_stop": "node_down", "allow_down_previous": True, "activated": evac[cam]})
        put(f"stop-{cam}-{node}.json", {"assignment_id": evac[cam]["assignment_id"], "epoch": evac[cam]["epoch"],
                                         "manifest_id": evac[cam]["manifest_id"], "expected_boot_id": evac[cam]["supervisor_boot_id"],
                                         "desired_state": "stopped"})
        stops[f"{cam}-{node}"] = "stopped"
        stops[f"{cam}-jetson-a"] = "node_down"
    put("service-cleanup.json", stops)
    put("owner-after.json", {"controller_boot_id": recovery.BOOT_ID, "owners": evac,
                             "pending": dict.fromkeys(topology.CAMERAS, None)})
    owners, pending = recovery.stopped_evidence_with_pending(tmp_path)
    assert owners == evac and pending == {}

    # 대피 허용 표지 없이 node_down만 기록된 journal은 정지 근거로 인정하지 않는다.
    bad = json.loads((orch / "handoff-05-camera_100-jetson-d-journal.json").read_text())
    bad.pop("allow_down_previous")
    put("handoff-05-camera_100-jetson-d-journal.json", bad)
    with pytest.raises(ValueError):
        recovery.stopped_evidence_with_pending(tmp_path)


def test_serve_continuous_mode_and_systemd_template(modules, monkeypatch, tmp_path):
    """systemd 상시 모드(--continuous)가 timeout·sudo·중계 만료 없이 안전 경계를 유지하는지 검증한다."""
    serve = importlib.import_module("serve")
    kit = Path(__file__).resolve().parents[1] / "deploy/jetson-acd"
    prepared = tmp_path / "product-owner-reader-jetson-a-v1"
    (prepared / "application").mkdir(parents=True)
    monkeypatch.setattr(serve, "CURRENT", prepared)
    session = serve.Session("jetson-a", home=tmp_path)
    session.continuous = True
    session.limit_seconds = None
    session.docker_prefix = ["docker"]
    session.input_expires_at = None
    session.root = tmp_path
    session.auth = tmp_path / "auth"
    session.auth.mkdir()
    owner_cfg = {
        "ca_file": str(tmp_path / "ca.crt"),
        "cert_file": str(tmp_path / "client.crt"),
        "key_file": str(tmp_path / "client.key"),
    }
    (session.auth / "owner-etcd.json").write_text(json.dumps(owner_cfg), encoding="utf-8")

    cmd = session.docker_command("controller", ["controller", "--port", "18443"])
    for camera in session.services:
        folder = session.root / ("service-" + camera)
        for name, readonly in (("results-context.sqlite3", True), ("results-context.sqlite3-wal", True),
                               ("results-context.sqlite3-shm", True), ("results-context.capture-lock", False)):
            path = folder / name
            assert f"type=bind,src={path},dst={path}" + (",readonly" if readonly else "") in cmd
    assert cmd[0] == "docker"
    assert "sudo" not in cmd
    assert "timeout" not in cmd
    assert cmd[cmd.index("--entrypoint") + 1] == "bash"
    # 상시 모드에서는 input_expires_at=None 이어도 healthy()가 만료 예외를 내지 않는다.
    session.healthy()

    unit = (kit / "cctv-edge-orchestration@.service").read_text(encoding="utf-8")
    assert "User=sawwave" in unit
    assert "SupplementaryGroups=docker" in unit
    assert "NoNewPrivileges=true" in unit
    assert "--continuous" in unit
    assert "--node %i" in unit
    serve.verify_files(kit)


@pytest.mark.parametrize("enabled,expected_calls", [(True, 1), (False, 0)])
def test_daemon_evacuation_pins_shared_mode_at_reservation(modules, tmp_path, monkeypatch, enabled, expected_calls):
    """감시 도중 OFF면 대피를 건너뛰고, ON이면 자동 역할과 관측한 개정으로만 예약한다."""
    from unittest.mock import Mock

    from src.services.edge_auto_handoff import EdgeAutoHandoff
    from src.services.edge_handoff import EdgeHandoff

    auto = importlib.import_module("auto_pole")
    serve = importlib.import_module("serve")
    acceptance = importlib.import_module("acceptance")
    auth = tmp_path / "nodes" / "jetson-b"
    auth.mkdir(parents=True)
    for name in ("auto-handoff.json", "handoff.json"):
        (auth / name).touch()
    monkeypatch.setattr(serve, "CURRENT", tmp_path)
    monkeypatch.setattr(serve, "TARGET", tmp_path)
    monkeypatch.setattr(auto.signal, "signal", lambda *_: None)
    monkeypatch.setattr(EdgeHandoff, "read_config", lambda _: ({"reader": None}, {}, None))
    monkeypatch.setattr(acceptance, "read", lambda _, path: (
        {"enabled": enabled, "revision": "17"} if path.endswith("automatic-mode/status") else {"nodes": []}
    ))
    daemon = Mock()
    def tick(stop):
        if daemon.step.call_count == 1:
            return {"status": "waiting"}
        stop.set()
        return {"status": "disabled", "reason": "shared_mode_off"}
    daemon.step.side_effect = tick
    monkeypatch.setattr(EdgeAutoHandoff, "from_file", lambda *_, **kw: daemon)
    monkeypatch.setattr(auto, "select_down_peer_for_evacuation", lambda *_, **kw: ("jetson-a", ["camera_101"]))
    monkeypatch.setattr(auto, "plan_evacuation", lambda *_: ({"camera_101": "jetson-b"}, [["camera_101"]]))
    task = Mock()
    task.run.return_value = {"status": "complete"}
    factory = Mock(return_value=task)
    monkeypatch.setattr(EdgeHandoff, "from_file", factory)
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps(dict(auto.default_daemon_policy(), poll_seconds=0)))
    auto.run_auto_daemon("jetson-b", policy_file=policy, home=tmp_path)
    assert factory.call_count == task.run.call_count == expected_calls
    if enabled:
        assert factory.call_args.args[0] == auth / "auto-handoff.json"
        assert task.run.call_args.kwargs["automatic_revision"] == "17"
        assert task.run.call_args.kwargs["allow_down_previous"] is True


def test_daemon_off_returns_online_guest_cameras_to_origin_and_skips_offline_origin(
    modules, tmp_path, monkeypatch
):
    """공용 자동 모드가 OFF로 전환되면 온라인 원소속 폴을 가진 로컬 게스트 채널만 전담 노드로 복귀시킨 뒤 고정한다."""
    from unittest.mock import Mock

    from src.services.edge_auto_handoff import EdgeAutoHandoff
    from src.services.edge_handoff import EdgeHandoff

    auto = importlib.import_module("auto_pole")
    serve = importlib.import_module("serve")
    acceptance = importlib.import_module("acceptance")
    auth = tmp_path / "nodes" / "jetson-c"
    auth.mkdir(parents=True)
    for name in ("auto-handoff.json", "handoff.json"):
        (auth / name).touch()
    monkeypatch.setattr(serve, "CURRENT", tmp_path)
    monkeypatch.setattr(serve, "TARGET", tmp_path)
    monkeypatch.setattr(auto.signal, "signal", lambda *_: None)
    monkeypatch.setattr(EdgeHandoff, "read_config", lambda _: ({"reader": None}, {}, None))

    # camera_100(원소속 online jetson-a)과 camera_102(원소속 offline jetson-b), camera_200(원소속 자기 자신 jetson-c)을 보유 중
    state_owner_100 = ["jetson-c"]

    def fake_read(_, path):
        if path.endswith("automatic-mode/status"):
            return {"enabled": False, "revision": "21", "controller_boot_id": "boot-ctrl"}
        if path == "/v1/nodes":
            return {
                "nodes": [
                    {
                        "node_id": "jetson-a",
                        "freshness": "online",
                        "report": {
                            "simulation": False,
                            "services": {
                                "camera_100": {
                                    "status": "stopped" if state_owner_100[0] == "jetson-c" else "running",
                                    "ready": state_owner_100[0] != "jetson-c",
                                    "session_id": None if state_owner_100[0] == "jetson-c" else "sess-a",
                                    # 정상 오프로딩·후보 abort 후 정지된 EdgeService는 직전 assignment_id를 유지한다.
                                    "assignment_id": "assign-prev-stopped" if state_owner_100[0] == "jetson-c" else "assign-a-new",
                                }
                            },
                        },
                    },
                    {"node_id": "jetson-b", "freshness": "stale", "report": {"simulation": False, "services": {}}},
                    {
                        "node_id": "jetson-c",
                        "freshness": "online",
                        "report": {"simulation": False, "services": {}},
                    },
                ]
            }
        cam = path.split("/")[3]
        owners = {
            "camera_100": state_owner_100[0],
            "camera_101": "jetson-a",
            "camera_102": "jetson-c",
            "camera_200": "jetson-c",
        }
        return {
            "controller_boot_id": "boot-ctrl",
            "pending": None,
            "accepting_results": True,
            "active": {
                "node_id": owners[cam],
                "camera_id": cam,
                "assignment_id": f"assign-{cam}",
                "epoch": 5,
            },
        }

    monkeypatch.setattr(acceptance, "read", fake_read)

    daemon = Mock()

    def tick(stop):
        if daemon.step.call_count >= 2:
            stop.set()
        return {"status": "disabled", "reason": "shared_mode_off", "revision": "21"}

    daemon.step.side_effect = tick
    monkeypatch.setattr(EdgeAutoHandoff, "from_file", lambda *_, **kw: daemon)

    task = Mock()

    def run_handoff(cam_id, target_node, *_a, **_kw):
        assert cam_id == "camera_100"
        assert target_node == "jetson-a"
        state_owner_100[0] = "jetson-a"
        return {"status": "complete"}

    task.run.side_effect = run_handoff
    factory = Mock(return_value=task)
    monkeypatch.setattr(EdgeHandoff, "from_file", factory)

    base_policy = dict(auto.default_daemon_policy(), poll_seconds=0)
    base_policy["failback"] = {
        "camera_origins": {
            "camera_100": "jetson-a",
            "camera_101": "jetson-a",
            "camera_102": "jetson-b",
            "camera_200": "jetson-c",
        },
        "sustain_seconds": 15,
    }
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps(base_policy))

    auto.run_auto_daemon("jetson-c", policy_file=policy, home=tmp_path)

    assert factory.call_count == 1
    assert task.run.call_count == 1
    assert factory.call_args.args[0] == auth / "handoff.json"
    kwargs = task.run.call_args.kwargs
    assert "automatic_revision" not in kwargs or kwargs["automatic_revision"] is None
    assert kwargs["drain_previous"] is True
    assert kwargs["allow_restarted_previous"] is True
    assert kwargs["expected_owner"]["assignment_id"] == "assign-camera_100"


def test_auto_daemon_policy_evacuation_leader_and_systemd_template(modules):
    """상시 자동 오케스트레이션 데몬의 기본 정책·장애 피어 리더 선별·systemd 템플릿을 검증한다."""
    auto_pole = importlib.import_module("auto_pole")
    serve = importlib.import_module("serve")
    from src.services.edge_auto_handoff import validate_policy

    policy = auto_pole.default_daemon_policy()
    validated = validate_policy(policy)
    assert set(validated["camera_ids"]) == {"camera_100", "camera_101", "camera_102", "camera_200"}
    assert validated["failback"]["camera_origins"]["camera_100"] == "jetson-a"
    assert validated["available_percent"]["gpu_percent"] == 80.0
    assert validated["overload_percent"]["gpu_percent"] > validated["available_percent"]["gpu_percent"]

    from datetime import datetime, timezone
    now = 1795000000.0
    old_ts = datetime.fromtimestamp(now - 10.0, tz=timezone.utc).isoformat()
    fresh_ts = datetime.fromtimestamp(now - 0.5, tz=timezone.utc).isoformat()
    entries = [
        {"node_id": "jetson-a", "freshness": "stale", "received_at": old_ts},
        {"node_id": "jetson-b", "freshness": "online", "received_at": fresh_ts},
        {"node_id": "jetson-c", "freshness": "online", "received_at": fresh_ts},
        {"node_id": "jetson-d", "freshness": "online", "received_at": fresh_ts},
    ]
    progress = {
        cam: {"pending": None, "active": {"node_id": "jetson-a", "camera_id": cam}}
        for cam in ("camera_100", "camera_101", "camera_102", "camera_200")
    }

    class DownReader:
        def request(self, *_args, **_kwargs):
            raise OSError("connection refused")

    peers = {
        "jetson-a": {
            "cameras": {cam: {"reader": DownReader()} for cam in progress}
        }
    }
    # online 피어 중 가장 앞선 jetson-b만 대피 리더로 선별되고 jetson-c/d는 중복 기동하지 않는다.
    assert auto_pole.select_down_peer_for_evacuation(
        "jetson-b", entries, progress, peers, down_after_seconds=5.0, now=now
    ) == ("jetson-a", ["camera_100", "camera_101", "camera_102", "camera_200"])
    assert auto_pole.select_down_peer_for_evacuation(
        "jetson-c", entries, progress, peers, down_after_seconds=5.0, now=now
    ) is None

    kit = Path(__file__).resolve().parents[1] / "deploy/jetson-acd"
    unit = (kit / "cctv-edge-auto@.service").read_text(encoding="utf-8")
    assert "After=network-online.target cctv-edge-orchestration@%i.service" in unit
    assert "--daemon" in unit
    assert "NoNewPrivileges=true" in unit
    serve.verify_files(kit)


def test_fleet_ip_portability_fastdds_and_install_overlays(modules):
    """현장 AP 대역 전환 시 fleet.json 기반 FastDDS·etcd·install.py 오버레이/IP 치환이 동작해야 한다."""
    import xml.etree.ElementTree as ET

    topology, _ = modules
    serve = importlib.import_module("serve")
    kit = Path(__file__).resolve().parents[1] / "deploy/jetson-acd"
    custom_ips = ["192.168.0.11", "192.168.0.12", "192.168.0.13", "192.168.0.14"]

    assert topology.peer_ips() == ["192.168.88.147", "192.168.88.191", "192.168.88.121", "192.168.88.119"]
    rendered = serve.render_fastdds_xml((kit / "fastdds.template.xml").read_text(encoding="utf-8"), custom_ips)
    parsed = ET.fromstring(rendered)
    addresses = [el.text for el in parsed.iter() if el.tag.endswith("address")]
    assert addresses == custom_ips

    install_spec = importlib.util.spec_from_file_location(
        "four_pole_install",
        Path(__file__).resolve().parents[1] / "deploy/jetson-four-pole-package/install.py",
    )
    install_mod = importlib.util.module_from_spec(install_spec)
    install_spec.loader.exec_module(install_mod)
    assert "application/src/services/edge_handoff.py" in install_mod.OVERLAYS
    assert install_mod.parse_node_ips("jetson-a=192.168.0.11,jetson-b=192.168.0.12") == {
        "jetson-a": "192.168.0.11",
        "jetson-b": "192.168.0.12",
    }


def test_helmet_engine_switch_validates_bytes_and_matching_manifest(modules, tmp_path):
    import hashlib

    runtime = importlib.import_module("prepare_runtime")
    path = tmp_path / "candidate.engine"
    path.write_bytes(b"verified engine")
    path.chmod(0o600)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert runtime.checked_helmet_engine(None, None) is None
    for candidate, expected in ((None, digest), (path, None), (path, "0" * 64)):
        with pytest.raises(ValueError):
            runtime.checked_helmet_engine(candidate, expected)
    old = [{"model_id": "pose", "path": "/pose", "sha256": "a"*64},
           {"model_id": "helmet", "path": "/helmet", "sha256": "b"*64}]
    data = {"argv": ["python", "--pose-model", "/pose", "--helmet-model", "/helmet"], "models": old}
    runtime.select_helmet_engine(data, runtime.checked_helmet_engine(path, digest))
    assert data["argv"] == ["python", "--pose-model", "/pose", "--helmet-model", str(path)]
    assert data["models"] == [old[0], {**old[1], "path": str(path), "sha256": digest}]
    assert old[1]["path"] == "/helmet"
    for argv, models in ((["python", "--helmet-model"], old), (["python", "--helmet-model", "/pose"], old),
                         (["python", "--helmet-model", "/helmet"], old + [old[1]])):
        with pytest.raises(ValueError):
            runtime.select_helmet_engine({"argv": argv, "models": models}, (str(path), digest))


def test_field_camera_file_preserves_site_settings_and_rejects_wrong_slot(modules, tmp_path):
    runtime = importlib.import_module("prepare_runtime")
    from src.services.edge_service import _private_json

    path = tmp_path / "a-1" / "cameras.json"
    path.parent.mkdir()
    camera = {"id": "a-1", "enabled": True, "source": "rtsp://test:test@10.20.30.10:554/media/1/1/Profile1", "zones": []}
    path.write_text(json.dumps([camera]))
    path.chmod(0o600)
    assert runtime.field_camera_file(tmp_path, "a-1", _private_json) == [camera]
    for changed in (dict(camera, id="a-2"), dict(camera, enabled=False), dict(camera, source="file:///dev/null")):
        path.write_text(json.dumps([changed]))
        with pytest.raises(ValueError):
            runtime.field_camera_file(tmp_path, "a-1", _private_json)
