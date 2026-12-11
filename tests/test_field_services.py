"""현장용 systemd 파일의 입력 경로와 기존 설정 보존을 확인한다."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

SOURCE = Path(__file__).resolve().parents[1] / "deploy/field-setup/field_services.py"
spec = importlib.util.spec_from_file_location("field_services", SOURCE)
services = importlib.util.module_from_spec(spec)
spec.loader.exec_module(services)


@pytest.fixture
def installed(tmp_path):
    def make(pole):
        root = tmp_path / "설치본 %i $HOME"
        kit = root / "kit"
        kit.mkdir(parents=True)
        for filename in ["serve.py", "auto_pole.py", "bind_owner.py"]:
            (kit / filename).touch()
        (root / "four-pole-6fps-policy.json").touch()
        (root / "install-check.json").write_text(json.dumps({
            "node": "jetson-" + pole, "check_returncode": 0, "check": {"layout": "four-pole", "status": "POLICY_OK"}
        }))
        return SimpleNamespace(jetson_user="sawwave", jetson_current_link=str(root))

    return make


@pytest.mark.parametrize("pole", ["a", "b", "c", "d"])
def test_render_field_service_instances(installed, tmp_path, pole):
    cfg = installed(pole)
    node = "jetson-" + pole
    dest = tmp_path / "현장-unit"
    member = "cctv-field-etcd@" + node + ".service"
    member_unit = "[Service]\nExecStart=/bin/true\n" if pole != "d" else None
    services.render_units(cfg, pole, dest, member_unit=member_unit)
    stack_name = "cctv-edge-orchestration@" + node + ".service"
    auto_name = "cctv-edge-auto@" + node + ".service"
    assert {p.name for p in dest.iterdir()} == ({stack_name, auto_name, member} if member_unit else {stack_name, auto_name})
    stack, auto = (dest / stack_name).read_text(), (dest / auto_name).read_text()
    assert ("Wants=" + member in stack) == bool(member_unit)
    assert ("After=" + member in stack) == bool(member_unit)
    assert f"--node {node} --continuous --minipc-storage " in stack
    assert f'--node {node} --client "/home/sawwave/product-four-pole-auth-01/nodes/{node}/etcd-client" --refresh' in stack
    assert stack.index("ExecStartPre=") < stack.index("ExecStart=")
    assert f'"/home/sawwave/poc-site-{pole}-01/minipc-storage.json"' in stack
    assert '설치본 %%i $$HOME/kit/serve.py"' in stack
    assert '설치본 %%i $$HOME/kit/auto_pole.py"' in auto
    assert '--daemon --policy-file ' in auto and '설치본 %%i $$HOME/four-pole-6fps-policy.json"' in auto
    assert "SupplementaryGroups=docker" in stack and "User=sawwave" in stack and "NoNewPrivileges=true" in stack
    assert "product-acd-handoff" not in stack and "minipc-template.json" not in stack
    assert services.render_units(cfg, pole, dest, member_unit=member_unit) == dest


def test_reject_wrong_host_and_preserve_existing_output(installed, tmp_path):
    cfg = installed("d")
    dest = tmp_path / "units"
    with pytest.raises(ValueError, match="이 폴"):
        services.render_units(cfg, "b", dest, member_unit="[Service]")
    with pytest.raises(ValueError, match="A/B/C"):
        services.render_units(cfg, "d", dest, member_unit="[Service]")
    cfg.jetson_user = "root"
    with pytest.raises(ValueError, match="일반 계정"):
        services.render_units(cfg, "d", dest)
    assert not dest.exists()
    cfg.jetson_user = "sawwave"
    dest.mkdir()
    (dest / "existing.service").write_text("operator original")
    with pytest.raises(ValueError, match="기존 유닛"):
        services.render_units(cfg, "d", dest)
    assert [p.read_text() for p in dest.iterdir()] == ["operator original"]


def test_unit_arg_blocks_new_directives():
    with pytest.raises(ValueError, match="제어 문자"):
        services.unit_arg("/tmp/file\nUser=root")
    assert services.unit_arg('/tmp/"camera" %i/$x') == r'"/tmp/\"camera\" %%i/$$x"'
