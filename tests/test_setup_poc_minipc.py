"""현장 4폴 미니PC 원클릭 설치기(setup_poc_minipc.py)의 격리 설치·TLS SAN·단독 모드 검증."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


def _load_setup_module():
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "setup_poc_minipc",
        root / "deploy/minipc-storage/setup_poc_minipc.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_setup_poc_minipc_validation_and_mediamtx_render():
    mod = _load_setup_module()
    assert mod._validate_private_ipv4("192.168.0.21", "minipc") == "192.168.0.21"
    with pytest.raises(ValueError):
        mod._validate_private_ipv4("8.8.8.8", "minipc")
    with pytest.raises(ValueError):
        mod._validate_private_ipv4("127.0.0.1", "minipc")

    rtsp = mod._parse_rtsp_args(["b-1=rtsp://user:pw@192.168.0.111:554/stream1"], "b")
    assert rtsp == {"b-1": "rtsp://user:pw@192.168.0.111:554/stream1"}
    with pytest.raises(ValueError):
        mod._parse_rtsp_args(["a-1=rtsp://user:pw@192.168.0.101:554/stream1"], "b")

    yml = mod._render_mediamtx_yml("b", "192.168.0.22", 18889, rtsp)
    assert "webrtcAddress: 127.0.0.1:18889" in yml
    assert "webrtcAdditionalHosts: [192.168.0.22]" in yml
    assert "rtsp://user:pw@192.168.0.111:554/stream1" in yml
    assert "b-4:" in yml


def test_camera_inputs_validate_before_setting_up(tmp_path):
    mod = _load_setup_module()
    path = tmp_path / "cameras.json"
    sources = {f"a-{i}": f"rtsp://host.invalid/preview-{i}" for i in range(1, 5)}
    config = {"sources": sources, "grid_sources": {"a-4": "rtsp://ptz.invalid/grid"}, "rotate_180": ["a-4"]}
    path.write_text(json.dumps(config))
    path.chmod(0o644)
    with pytest.raises(ValueError, match="0600"):
        mod._read_camera_inputs(path, "a")
    path.chmod(0o600)
    assert mod._read_camera_inputs(path, "a") == ({**sources, "a-4-grid": config["grid_sources"]["a-4"]}, ["a-4", "a-4-grid"])
    link = tmp_path / "alias"
    link.symlink_to(path)
    with pytest.raises(OSError):
        mod._read_camera_inputs(link, "a")
    for override in ({"grid_sources": {"b-4": "rtsp://host.invalid/grid"}}, {"rotate_180": ["other"]}, {"sources": {}}):
        path.write_text(json.dumps({**config, **override}))
        with pytest.raises(ValueError):
            mod._read_camera_inputs(path, "a")
    path.write_text(json.dumps({"sources": {**sources, "a-1": "https://private-value.invalid/"}}))
    with pytest.raises(ValueError) as err:
        mod._read_camera_inputs(path, "a")
    assert "private-value" not in str(err.value)


def test_broken_live_config_and_missing_media_fail_before_writes(tmp_path, monkeypatch):
    mod = _load_setup_module()
    monkeypatch.setenv("HOME", str(tmp_path))
    args = dict(bundle_root=tmp_path / "bundle", pole="a", minipc_ip="192.168.0.22", jetson_ip="192.168.0.12",
                identity_file=tmp_path / "id", known_hosts=tmp_path / "known", apply_systemd=False)
    config = tmp_path / "CCTV-Console-Secrets/live-config.json"
    config.parent.mkdir()
    for data in (b"broken", b'{"cameras":[null]}', b"\xff"):
        config.write_bytes(data)
        config.chmod(0o600)
        with pytest.raises(ValueError):
            mod.setup_minipc(**args)
        assert config.read_bytes() == data and not (tmp_path / "CCTV-Storage").exists()
    path = tmp_path / "inputs"
    path.write_text(json.dumps({"sources": {f"a-{i}": "rtsp://camera.invalid/s" for i in range(1, 5)}}))
    path.chmod(0o600)
    with pytest.raises(ValueError, match="MediaMTX"):
        mod.setup_minipc(**args, camera_inputs=path)
    assert not (tmp_path / "CCTV-Storage").exists()


@pytest.mark.parametrize("camera_inputs", [False, True])
def test_service_activation_is_single_pass_and_does_not_start_unspecified_media(monkeypatch, camera_inputs):
    mod = _load_setup_module()
    commands = []
    monkeypatch.setattr(mod.subprocess, "run", lambda args, check: commands.append(args[2:]))
    included = mod._apply_user_units(camera_inputs)
    services = ["cctv-minipc-console.service", "cctv-minipc-tls-proxy.service"]
    if camera_inputs:
        services.append("cctv-minipc-mediamtx.service")
    assert commands == [["daemon-reload"], ["enable", *services, "cctv-minipc-prune.timer"],
                        ["restart", *services], ["start", "cctv-minipc-prune.timer"]]
    assert included == [*services, "cctv-minipc-prune.timer"]


def test_sensor_mqtt_helpers_enforce_private_password_and_enable_unit(tmp_path, monkeypatch):
    mod = _load_setup_module()
    assert mod._validate_mqtt_host("127.0.0.1") == "127.0.0.1"
    with pytest.raises(ValueError):
        mod._validate_mqtt_host("127.0.0.1\nMQTT_HOST=evil")

    pw_file = tmp_path / "mqtt.pw"
    pw_file.write_text("demo-secret-pw\n", encoding="utf-8")
    pw_file.chmod(0o644)
    with pytest.raises(ValueError, match="0600"):
        mod._read_sensor_password(pw_file)
    pw_file.chmod(0o600)
    assert mod._read_sensor_password(pw_file) == "demo-secret-pw"

    dev_file = tmp_path / "sensor-devices.json"
    dev_file.write_text(json.dumps({"0080e11505c9e579": "factory-09"}), encoding="utf-8")
    assert "factory-09" in mod._read_sensor_devices_json(dev_file)

    rendered = mod._render_sensor_mqtt_env(
        host="127.0.0.1",
        port=1883,
        topics="+/+/up",
        archive_port=8090,
        token_file=tmp_path / "reader.token",
        username="a000000000000001,116de0a1425200d7",
        password="demo-secret-pw",
    )
    assert "MQTT_HOST=127.0.0.1" in rendered
    assert "MQTT_USERNAME=a000000000000001,116de0a1425200d7" in rendered
    assert "ARCHIVE_API_URL=http://127.0.0.1:8090/api/v1/sensor-readings" in rendered

    commands = []
    monkeypatch.setattr(mod.subprocess, "run", lambda args, check: commands.append(args[2:]))
    included = mod._apply_user_units(True, configure_sensor=True)
    assert "cctv-minipc-sensor-mqtt.service" in included
    assert commands[1] == [
        "enable",
        "cctv-minipc-console.service",
        "cctv-minipc-tls-proxy.service",
        "cctv-minipc-mediamtx.service",
        "cctv-minipc-sensor-mqtt.service",
        "cctv-minipc-prune.timer",
    ]


def test_console_env_keeps_custom_roots_token_role_and_optional_settings():
    mod = _load_setup_module()
    previous = "# test\nARCHIVE_ROOT=/field/mount\nexport ARCHIVE_TOKEN='example'\nARCHIVE_AUTO_SESSION_CIDRS=127.0.0.1/32\n"
    defaults = {"ARCHIVE_ROOT": "/home/test", "ARCHIVE_TOKEN_FILE": "/home/test/unused", "ARCHIVE_PORT": "8090"}
    text, keys = mod._merge_console_env(previous, defaults, {"ARCHIVE_AUTO_SESSION_CIDRS": ""})
    assert "ARCHIVE_ROOT=/field/mount" in text and "ARCHIVE_TOKEN='example'" in text
    assert keys == {"ARCHIVE_ROOT", "ARCHIVE_TOKEN", "ARCHIVE_PORT"}
    with pytest.raises(ValueError):
        mod._merge_console_env("ARCHIVE_PORT=1\nARCHIVE_PORT=2", defaults, {})


def test_field_sources_match_site_for_detail_grid_and_existing_media(tmp_path):
    mod = _load_setup_module()
    hosts = [f"192.168.50.{10 + i}" for i in range(4)]
    sources = {f"b-{i}": f"rtsp://fixture@{host}/detail" for i, host in enumerate(hosts, 1)}
    sources["b-4-grid"] = f"rtsp://{hosts[-1]}/grid"
    media = tmp_path / "mediamtx.yml"
    mod._check_field_sources("b", hosts, {}, media)
    mod._check_field_sources("b", hosts, sources, media)
    for key in ("b-1", "b-4-grid"):
        with pytest.raises(ValueError, match=key) as exc:
            mod._check_field_sources("b", hosts, {**sources, key: "rtsp://fixture@legacy.invalid/stream"}, media)
        assert "fixture" not in str(exc.value) and "legacy.invalid" not in str(exc.value)
    media.write_text("기존 설정")
    with pytest.raises(ValueError, match="--camera-inputs"):
        mod._check_field_sources("b", hosts, {}, media)
    assert media.read_text() == "기존 설정"


@pytest.mark.parametrize("previous", ("nodes", "automatic", "preview", "partial"))
def test_field_reinstall_needs_all_controller_credentials_before_writes(tmp_path, monkeypatch, previous):
    mod = _load_setup_module()
    monkeypatch.setenv("HOME", str(tmp_path))
    private = tmp_path / "CCTV-Console-Secrets"
    private.mkdir()
    env = private / "console.env"
    text = f"ARCHIVE_{previous.upper()}_CONFIG=/old/{previous}.json\n" if previous in ("nodes", "automatic") else ""
    env.write_text(text)
    env.chmod(0o600)
    if previous == "preview":
        cameras = [{"camera_id": f"a-{i}"} for i in range(1, 5)]
        path = private / "live-config.json"
        path.write_text(json.dumps({"cameras": cameras, "controller_preview": {"backend_origin": "https://former.invalid"}}))
        path.chmod(0o600)
    with pytest.raises(ValueError, match="현장 제어기 CA"):
        mod.setup_minipc(bundle_root=tmp_path, pole="a", minipc_ip="192.168.50.61", jetson_ip="192.168.50.51",
                         identity_file=tmp_path / "identity", known_hosts=tmp_path / "hosts",
                         field_camera_hosts=[f"192.168.50.{i}" for i in range(10, 14)],
                         jetson_ca=tmp_path / "ca" if previous == "partial" else None, apply_systemd=False)
    assert env.read_text() == text and not (tmp_path / "CCTV-Storage").exists()


def test_tls_reissues_for_a_prefix_of_previous_ip(tmp_path):
    mod = _load_setup_module()
    cert, key = tmp_path / "cert", tmp_path / "key"
    assert mod._ensure_tls_cert(cert, key, "192.168.0.110")
    assert mod._ensure_tls_cert(cert, key, "192.168.0.11")
    assert not mod._ensure_tls_cert(cert, key, "192.168.0.11")


def test_setup_poc_minipc_isolated_end_to_end_bundle(tmp_path):
    """실제 four-pole-minipc-release-20261130 번들이 있을 때 격리 HOME에서 전체 원클릭 설치와 단독 콘솔 HTTP 200을 검증한다."""
    rel = Path(
        "/home/sawwave/.codex/visualizations/2026/10/27/"
        "01a17abc-c0e3-7151-9c1c-423fcc04df31/four-pole-minipc-release-20261130"
    )
    if not (rel / "kit/prepare.py").is_file():
        pytest.skip("로컬 릴리스 번들 경로 없음")

    # 격리된 임시 번들 루트에 setup_poc_minipc.py를 배치하고 가짜 HOME에서 실행한다.
    mod = _load_setup_module()
    fake_home = tmp_path / "sawwaveminpc2"
    fake_home.mkdir(mode=0o700)
    ca_src = tmp_path / "ca.crt"
    ca_src.write_text("-----BEGIN CERTIFICATE-----\nFAKE\n-----END CERTIFICATE-----\n")
    tok_src = tmp_path / "reader.token"
    tok_src.write_text("r" * 40 + "\n")

    env = {**os.environ, "HOME": str(fake_home)}
    private_inputs = fake_home / "camera-inputs.json"
    detail = {f"b-{i}": f"rtsp://test-only@camera-{i}.invalid/detail" for i in range(1, 5)}
    private_inputs.write_text(json.dumps({
        "sources": detail, "grid_sources": {"b-4": "rtsp://test-only@ptz.invalid/grid"}, "rotate_180": ["b-4"],
    }))
    private_inputs.chmod(0o600)
    overrides = fake_home / ".config/systemd/user/cctv-minipc-tls-proxy.service.d"
    overrides.mkdir(parents=True)
    legacy = overrides / "override.conf"
    legacy.write_text('[Service]\nEnvironment="CCTV_VIEW_ROTATE_180_CAMERAS=b-2"\n')
    cmd = [
        sys.executable,
        "-B",
        str(Path(mod.__file__).resolve()),
        "--pole",
        "b",
        "--minipc-ip",
        "192.168.0.22",
        "--jetson-ip",
        "192.168.0.12",
        "--auto-session-cidr",
        "192.168.0.0/24",
        "--camera-inputs",
        str(private_inputs),
        "--no-systemd",
    ]
    # setup_poc_minipc.py는 자기 부모 폴더의 kit/을 읽으므로 rel의 사본 링크를 임시 번들에 둔다.
    staged_bundle = tmp_path / "usb-bundle"
    staged_bundle.mkdir(mode=0o700)
    (staged_bundle / "kit").symlink_to(rel / "kit")
    if (rel / "mediamtx-amd64").is_dir():
        (staged_bundle / "mediamtx-amd64").symlink_to(rel / "mediamtx-amd64")
    (staged_bundle / "setup_poc_minipc.py").write_bytes(Path(mod.__file__).read_bytes())
    cmd[2] = str(staged_bundle / "setup_poc_minipc.py")

    out = subprocess.check_output(cmd, env=env, text=True)
    result = json.loads(out)
    assert result["status"] == "POC_MINIPC_READY"
    assert result["pole"] == "pole-b"
    assert result["https_url"] == "https://192.168.0.22:8443/console"
    assert result["standalone_mode"] is True
    assert result["mediamtx_configured"] is True
    secrets = fake_home / "CCTV-Console-Secrets"
    active = secrets / "mediamtx.yml"
    assert active.stat().st_mode & 0o777 == 0o600
    assert "test-only@" not in out and "test-only@" not in (secrets / "mediamtx.yml.template").read_text()
    assert all(url in active.read_text() for url in detail.values()) and "b-4-grid:" in active.read_text()
    live = json.loads((secrets / "live-config.json").read_text())["cameras"]
    assert [row.get("grid_webrtc_path") for row in live] == [None, None, None, "/webrtc/b-4-grid/"]
    assert live[-1]["webrtc_path"] == "/webrtc/b-4/"
    dropin = overrides / "zz-field-cameras.conf"
    assert 'CCTV_VIEW_ROTATE_180_CAMERAS=b-4,b-4-grid"' in dropin.read_text()
    assert sorted(overrides.glob("*.conf")) == [legacy, dropin] and "b-2" in legacy.read_text()
    # 장비가 이미 설정된 경우 자격 파일 없이 재설치해도 경로와 회전을 보존한다.
    retry = [arg for arg in cmd if arg not in {"--camera-inputs", str(private_inputs)}]
    live[-1]["grid_webrtc_path"] = live[-1]["grid_webrtc_path"].rstrip("/")
    live[-1]["raw_webrtc_path"] = "/webrtc/b-4_raw/"
    (secrets / "live-config.json").write_text(json.dumps({"cameras": live}))
    subprocess.run(retry, env=env, capture_output=True, check=True)
    assert json.loads((secrets / "live-config.json").read_text())["cameras"] == live
    assert "test-only@" in active.read_text() and dropin.exists()
    old_rotation = dropin.read_bytes()
    # 기존 계정을 다시 요청하지 않아도 인증·우회·사용자 정책 경로는 남아야 한다.
    envfile = secrets / "console.env"
    envfile.write_text(envfile.read_text() + "export ARCHIVE_EDGE_GATEWAY_CONFIG=/field/former-gateway.json\n"
                       "ARCHIVE_NODES_CONFIG=/etc/test-nodes.json\n"
                       "ARCHIVE_AUTOMATIC_CONFIG=/etc/test-automatic.json\n")
    without_policy = [arg for arg in retry if arg not in {"--auto-session-cidr", "192.168.0.0/24"}]
    result = json.loads(subprocess.check_output(without_policy, env=env, text=True))
    assert result["nodes_configured"]
    assert "ARCHIVE_EDGE_GATEWAY_CONFIG" not in envfile.read_text()
    assert "ARCHIVE_AUTO_SESSION_CIDRS=192.168.0.0/24" in envfile.read_text()
    assert "ARCHIVE_NODES_CONFIG=/etc/test-nodes.json" in envfile.read_text()
    assert "ARCHIVE_AUTOMATIC_CONFIG=/etc/test-automatic.json" in envfile.read_text()

    # 예전 UI를 사용한 이 격리 설치에서는 전용 4분할 경로를 해제한 기존 형식도 확인한다.
    private_inputs.write_text(json.dumps({"sources": detail}))
    subprocess.run(cmd, env=env, capture_output=True, check=True)
    assert all("grid_webrtc_path" not in cam for cam in json.loads((secrets / "live-config.json").read_text())["cameras"])
    assert "b-4-grid:" not in active.read_text()
    assert dropin.read_bytes() == old_rotation
    assert json.loads((secrets / "live-config.json").read_text())["cameras"][-1]["raw_webrtc_path"] == "/webrtc/b-4_raw/"
    private_inputs.write_text(json.dumps({"sources": detail, "rotate_180": []}))
    subprocess.run(cmd, env=env, capture_output=True, check=True)
    assert legacy.read_text().endswith('b-2"\n')
    assert dropin.read_text() == '[Service]\nEnvironment="CCTV_VIEW_ROTATE_180_CAMERAS="\n'

    # TLS 인증서에 현장 IP(192.168.0.22)가 SAN으로 들어갔는지 확인한다.
    san = subprocess.check_output(
        ["openssl", "x509", "-in", str(fake_home / "CCTV-Console-Secrets/tls-cert.pem"), "-noout", "-ext", "subjectAltName"],
        text=True,
    )
    assert "IP Address:192.168.0.22" in san

    # console.env에 개발용 .176 게이트웨이가 전혀 없고 단독 콘솔 경로가 준비됐는지 확인한다.
    env_text = (fake_home / "CCTV-Console-Secrets/console.env").read_text(encoding="utf-8")
    assert "192.168.88.176" not in env_text
    assert "ARCHIVE_EDGE_GATEWAY_CONFIG" not in env_text
    assert "ARCHIVE_AUTO_SESSION_CIDRS=192.168.0.0/24" in env_text

    # 4개 systemd 유닛(콘솔·프록시·MediaMTX·30일 정리 타이머)이 모두 로컬 127.0.0.1:18889 기준으로 생성됐는지 검증한다.
    unit_dir = fake_home / ".config/systemd/user"
    for name in (
        "cctv-minipc-console.service",
        "cctv-minipc-tls-proxy.service",
        "cctv-minipc-mediamtx.service",
        "cctv-minipc-prune.service",
        "cctv-minipc-prune.timer",
    ):
        assert (unit_dir / name).is_file()
    proxy_text = (unit_dir / "cctv-minipc-tls-proxy.service").read_text(encoding="utf-8")
    assert "--webrtc-upstream-host 127.0.0.1 --webrtc-upstream-port 18889" in proxy_text

    # 이 11월 구버전 웹은 원본 영상 옵션 도입 전이다. 운영 옵션 보존은 위에서 검증하고
    # 과거 웹 자체의 HTTP 검사에서만 그 버전이 읽을 수 있는 카메라 목록을 사용한다.
    historical = json.loads((secrets / "live-config.json").read_text())
    for camera in historical["cameras"]:
        camera.pop("raw_webrtc_path", None)
    (secrets / "live-config.json").write_text(json.dumps(historical))

    # 다른 시험의 모듈 캐시가 설치본을 가리지 않도록 별도 인터프리터에서 콘솔을 확인한다.
    subprocess.run([sys.executable, "-I", "-B", __file__, str(fake_home)], env=env, check=True)

    # 주 제어기 토큰만 교체하는 날에도 현장에서 이미 등록한 대체 제어기 경로는 보존한다.
    auto_token = tmp_path / "automatic.token"
    auto_token.write_text("a" * 40)
    fallback = [{"backend_origin": "https://backup.invalid", "backend_token_file": "/field/backup.token"}]
    for filename in ("nodes-config.json", "automatic-config.json"):
        path = secrets / filename
        path.write_text(json.dumps({"fallback_backends": fallback}))
        path.chmod(0o600)
    credentials = ["--jetson-ca", str(ca_src), "--jetson-reader-token", str(tok_src), "--jetson-auto-token", str(auto_token)]
    subprocess.run([*retry, *credentials], env=env, capture_output=True, check=True)
    for filename in ("nodes-config.json", "automatic-config.json"):
        persisted = json.loads((secrets / filename).read_text())
        assert persisted["fallback_backends"] == fallback
        assert persisted["backend_origin"] == "https://192.168.0.12:18443"

    # 현장 직결 설치에서만 이전 사이트의 우회 경로와 MediaMTX에 없는 원본 버튼을 제거한다.
    hosts = [f"192.168.50.{i}" for i in range(10, 14)]
    private_inputs.write_text(json.dumps({"sources": {f"b-{i}": f"rtsp://{host}/detail" for i, host in enumerate(hosts, 1)}}))
    livefile = secrets / "live-config.json"
    old = json.loads(livefile.read_text())
    old["cameras"][-1].update(raw_webrtc_path="/webrtc/b-4_raw/", origin_node="jetson-a")
    livefile.write_text(json.dumps(old))
    subprocess.run([*cmd, *credentials, "--field-camera-hosts", *hosts], env=env, check=True, capture_output=True)
    active = json.loads(livefile.read_text())
    assert active["controller_preview"]["backend_origin"] == "https://192.168.0.12:18443"
    assert active["cameras"][-1]["origin_node"] == "jetson-b" and "raw_webrtc_path" not in active["cameras"][-1]
    for filename in ("nodes-config.json", "automatic-config.json"):
        assert "fallback_backends" not in json.loads((secrets / filename).read_text())


def check_installed_console(fake_home):
    sys.path.insert(0, str(fake_home / "CCTV-Console-UI"))
    import archive_api as api

    cfg = api.load_env_file(fake_home / "CCTV-Console-Secrets/console.env")
    token = api._read_cli_token_file(Path(cfg["ARCHIVE_TOKEN_FILE"]))
    app = api.ArchiveAPI(
        Path(cfg["ARCHIVE_ROOT"]),
        token,
        console_file=Path(cfg["ARCHIVE_CONSOLE_FILE"]),
        live_config=Path(cfg["ARCHIVE_LIVE_CONFIG"]),
    )
    statuses = []
    html = b"".join(app({"REQUEST_METHOD": "GET", "PATH_INFO": "/console", "QUERY_STRING": ""}, lambda s, _: statuses.append(s)))
    assert statuses[0].startswith("200")
    assert b'data-standalone-console="enabled"' in html
    assert b'data-live-streams="enabled"' in html

    statuses.clear()
    summary = json.loads(
        b"".join(
            app(
                {"REQUEST_METHOD": "GET", "PATH_INFO": "/api/v1/archive/summary", "QUERY_STRING": "", "HTTP_AUTHORIZATION": "Bearer " + token},
                lambda s, _: statuses.append(s),
            )
        )
    )
    assert statuses[0].startswith("200")
    assert summary["success"] is True and isinstance(summary["hourly_today"], list)


if __name__ == "__main__":
    check_installed_console(Path(sys.argv[1]))
