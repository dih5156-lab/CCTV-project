"""4폴 현장 유동 설치(`.env` + `field_setup.py`) 단위 테스트."""

from __future__ import annotations

import importlib.util
import json
import stat
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
FIELD_SETUP_DIR = REPO_ROOT / "deploy" / "field-setup"
ENV_EXAMPLE = FIELD_SETUP_DIR / "site.env.example"


def _load_field_setup():
    spec = importlib.util.spec_from_file_location("field_setup", FIELD_SETUP_DIR / "field_setup.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_default_example_loads_and_renders_site_json(tmp_path: Path) -> None:
    mod = _load_field_setup()
    cfg = mod.load_site_config(ENV_EXAMPLE, base_env={"HOME": str(tmp_path)})

    assert cfg.subnet_prefix == "192.168.0"
    assert cfg.auto_session_cidr == "192.168.0.0/24"
    assert cfg.poles["a"].jetson_ip == "192.168.0.51"
    assert cfg.poles["d"].minipc_ip == "192.168.0.64"
    assert cfg.poles["d"].minipc_user == "sawwaveminipc4"

    site_json = mod.build_site_json(cfg)
    assert site_json["manufacturer"] == "하이트론"
    assert len(site_json["poles"]) == 4
    assert site_json["poles"][0]["cameras"][0] == {"id": "a-1", "model": "NUN-220J1", "host": "192.168.0.10"}
    assert site_json["poles"][0]["cameras"][3] == {"id": "a-4", "model": "SMH-52652A1BV", "host": "192.168.0.110"}


def test_omitting_package_paths_uses_current_usb_layout(tmp_path: Path) -> None:
    mod = _load_field_setup()
    env = {"HOME": str(tmp_path)}
    keys = ("MINIPC_BUNDLE_DIR=", "JETSON_PKG_DIR=", "JETSON_INSTALL_DEST=")
    site = tmp_path / "site.env"
    lines = ENV_EXAMPLE.read_text().splitlines()
    site.write_text("\n".join(line for line in lines if not line.startswith(keys)))

    expected = mod.load_site_config(ENV_EXAMPLE, base_env=env)
    actual = mod.load_site_config(site, base_env=env)
    assert (actual.minipc_bundle_dir, actual.jetson_pkg_dir, actual.jetson_install_dest) == (
        expected.minipc_bundle_dir, expected.jetson_pkg_dir, expected.jetson_install_dest
    )


def test_subnet_prefix_single_line_switch_and_individual_override(tmp_path: Path) -> None:
    mod = _load_field_setup()
    env_file = tmp_path / "site.env"
    # 대역 접두사 1줄 변경 + 개별 장비 IP/계정 불규칙 덮어쓰기를 함께 검증한다.
    base_text = ENV_EXAMPLE.read_text(encoding="utf-8").replace(
        "SITE_SUBNET_PREFIX=192.168.0",
        "SITE_SUBNET_PREFIX=10.20.30",
    )
    base_text += "\nMINIPC_B_IP=10.20.30.162\nMINIPC_B_USER=pole2pc\nCAM_C4_IP=10.20.30.212\n"
    env_file.write_text(base_text, encoding="utf-8")

    cfg = mod.load_site_config(env_file, base_env={"HOME": str(tmp_path)})
    assert cfg.auto_session_cidr == "10.20.30.0/24"
    assert cfg.poles["a"].jetson_ip == "10.20.30.51"
    assert cfg.poles["b"].minipc_ip == "10.20.30.162"
    assert cfg.poles["b"].minipc_user == "pole2pc"
    assert cfg.poles["c"].cameras[3]["host"] == "10.20.30.212"
    assert mod.build_node_ips_arg(cfg) == (
        "jetson-a=10.20.30.51,jetson-b=10.20.30.52,jetson-c=10.20.30.53,jetson-d=10.20.30.54"
    )


def test_validation_rejects_duplicate_public_and_cyclic_values(tmp_path: Path) -> None:
    mod = _load_field_setup()

    dup_env = tmp_path / "dup.env"
    dup_env.write_text(
        ENV_EXAMPLE.read_text(encoding="utf-8") + "\nJETSON_B_IP=${JETSON_A_IP}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="중복된 IP"):
        mod.load_site_config(dup_env)

    pub_env = tmp_path / "pub.env"
    pub_env.write_text(
        ENV_EXAMPLE.read_text(encoding="utf-8") + "\nJETSON_A_IP=8.8.8.8\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="사설 IPv4"):
        mod.load_site_config(pub_env)

    cyc_env = tmp_path / "cyc.env"
    cyc_env.write_text("A=${B}\nB=${A}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="순환 참조"):
        mod.parse_env_file(cyc_env)


def test_render_minipc_failover_writes_0600_with_three_peer_fallbacks(tmp_path: Path) -> None:
    mod = _load_field_setup()
    secrets_dir = tmp_path / "CCTV-Console-Secrets"

    rc = mod.main(
        [
            "render-minipc-failover",
            "--env",
            str(ENV_EXAMPLE),
            "--pole",
            "b",
            "--secrets-dir",
            str(secrets_dir),
            "--write-active",
        ]
    )
    assert rc == 0

    nodes_path = secrets_dir / "nodes-config.json"
    auto_path = secrets_dir / "automatic-config.json"
    assert stat.S_IMODE(nodes_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(auto_path.stat().st_mode) == 0o600

    nodes_cfg = json.loads(nodes_path.read_text(encoding="utf-8"))
    assert nodes_cfg["backend_origin"] == "https://192.168.0.52:18443"
    assert [b["backend_origin"] for b in nodes_cfg["fallback_backends"]] == [
        "https://192.168.0.51:18443",
        "https://192.168.0.53:18443",
        "https://192.168.0.54:18443",
    ]
    assert list(nodes_cfg["camera_origins"].keys()) == ["b-1", "b-2", "b-3", "b-4"]

    auto_cfg = json.loads(auto_path.read_text(encoding="utf-8"))
    assert auto_cfg["backend_origin"] == "https://192.168.0.52:18443"
    assert len(auto_cfg["fallback_backends"]) == 3


def test_dry_run_commands_cover_minipc_ssh_and_jetson(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    mod = _load_field_setup()

    assert mod.main(["show", "--env", str(ENV_EXAMPLE)]) == 0
    assert "jetson-a=192.168.0.51" in capsys.readouterr().out

    camera_file = tmp_path / "cameras.json"
    camera_file.write_text("a-private-field-value")
    assert mod.main(["install-minipc", "--env", str(ENV_EXAMPLE), "--pole", "c", "--with-failover-templates",
                     "--camera-inputs", str(camera_file), "--dry-run"]) == 0
    out_minipc = capsys.readouterr().out
    assert "setup_poc_minipc.py" in out_minipc
    assert "--minipc-ip 192.168.0.63" in out_minipc
    assert "--field-camera-hosts 192.168.0.30 192.168.0.31 192.168.0.32 192.168.0.112" in out_minipc
    assert "--jetson-ip 192.168.0.53" in out_minipc
    assert str(camera_file) in out_minipc and "a-private-field-value" not in out_minipc

    assert mod.main(["setup-ssh", "--env", str(ENV_EXAMPLE), "--dry-run"]) == 0
    out_ssh_full = capsys.readouterr().out
    copy_commands = [line for line in out_ssh_full.splitlines() if line.startswith("[DRY-RUN] ssh-copy-id")]
    assert len(copy_commands) == 4
    assert all("StrictHostKeyChecking=yes" in cmd for cmd in copy_commands)
    assert copy_commands[0].endswith("sawwaveminipc1@192.168.0.61")
    assert copy_commands[-1].endswith("sawwaveminipc4@192.168.0.64")

    assert mod.main(["setup-ssh", "--env", str(ENV_EXAMPLE), "--skip-copy-id", "--dry-run"]) == 0
    out_ssh = capsys.readouterr().out
    assert "[DRY-RUN] ssh-copy-id" not in out_ssh
    assert out_ssh.count("BatchMode=yes") == 4

    assert mod.main(["install-jetson", "--env", str(ENV_EXAMPLE), "--pole", "a", "--control-plane-only", "--dry-run"]) == 0
    out_jetson = capsys.readouterr().out
    assert "configure_site.py" in out_jetson
    assert "install.py" in out_jetson
    assert "--control-plane-only" in out_jetson


def test_minipc_access_exports_only_console_roles(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(FIELD_SETUP_DIR))
    from field_cluster import export_minipc_access

    auth = tmp_path / "auth"
    ca = auth / "https-authority"
    ca.mkdir(parents=True)
    (ca / "ca.crt").write_text("test-ca")
    names = ["jetson-" + pole for pole in "abcd"]
    for node in names:
        directory = auth / "nodes" / node
        directory.mkdir(parents=True)
        (directory / "controller-roles.json").write_text(json.dumps({
            "reader_token": node + "-read", "automatic_mode_token": node + "-auto",
            "control_token": "for-controller-only",
        }))
    dest = tmp_path / "handoff"
    export_minipc_access(auth, dest, names)
    assert len(list(dest.iterdir())) == 9
    for node in names:
        for suffix, expected in (("reader", "-read"), ("auto", "-auto")):
            path = dest / f"controller-{node[-1]}-{suffix}.token"
            assert path.read_text().strip() == node + expected
            assert stat.S_IMODE(path.stat().st_mode) == 0o600
    with pytest.raises(FileExistsError):
        export_minipc_access(auth, dest, names)


def test_existing_directory_is_never_used_as_an_install_link(tmp_path):
    mod = _load_field_setup()
    occupied = tmp_path / "current"
    occupied.mkdir()
    site = tmp_path / "site.env"
    site.write_text(ENV_EXAMPLE.read_text() + f"\nJETSON_CURRENT_LINK={occupied}\n")
    with pytest.raises(ValueError, match="실행 링크"):
        mod.main(["install-jetson", "--env", str(site), "--pole", "c"])
    assert list(occupied.iterdir()) == []


def test_field_rejects_unserved_controller_port(tmp_path):
    mod = _load_field_setup()
    env = tmp_path / "site.env"
    env.write_text(ENV_EXAMPLE.read_text().replace("JETSON_CONTROLLER_PORT=18443", "JETSON_CONTROLLER_PORT=18444"))
    with pytest.raises(ValueError, match="18443"):
        mod.load_site_config(env)


def test_field_setup_forwards_local_enc_sensor_mqtt_options(tmp_path, capsys):
    mod = _load_field_setup()
    env = tmp_path / "site.env"
    env.write_text(
        ENV_EXAMPLE.read_text(encoding="utf-8").replace("SENSOR_MQTT_HOST=", "SENSOR_MQTT_HOST=127.0.0.1"),
        encoding="utf-8",
    )
    pw_file = tmp_path / "mqtt.pw"
    pw_file.write_text("demo-pw\n", encoding="utf-8")
    pw_file.chmod(0o600)
    dev_file = tmp_path / "sensor-devices.json"
    dev_file.write_text('{"0080e11505c9e579": "factory-09"}\n', encoding="utf-8")

    cfg = mod.load_site_config(env, base_env={"HOME": str(tmp_path)})
    assert cfg.sensor_mqtt_host == "127.0.0.1"
    assert cfg.sensor_mqtt_port == 1883
    assert cfg.sensor_mqtt_username == "a000000000000001,116de0a1425200d7"

    rc = mod.main(
        [
            "install-minipc",
            "--env",
            str(env),
            "--pole",
            "a",
            "--sensor-mqtt-password-file",
            str(pw_file),
            "--sensor-devices-file",
            str(dev_file),
            "--dry-run",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "--sensor-mqtt-host 127.0.0.1" in out
    assert "--sensor-mqtt-port 1883" in out
    assert "--sensor-mqtt-username a000000000000001,116de0a1425200d7" in out
    assert "--sensor-mqtt-password-file" in out
    assert "--sensor-devices-file" in out
