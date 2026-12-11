"""네 대의 SSH 호스트를 모두 확인한 뒤 신뢰 파일을 교체하는지 검증한다."""

import base64
import os
import shlex
import stat
import subprocess
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.test_field_setup import ENV_EXAMPLE, _load_field_setup


@pytest.fixture
def setup(tmp_path):
    module = _load_field_setup()
    known = tmp_path / "SSH pins" / "known_hosts"
    known.parent.mkdir()
    identity = tmp_path / "sender"
    identity.touch(mode=0o600)
    config = replace(module.load_site_config(ENV_EXAMPLE, {}),
                     sender_known_hosts=str(known), sender_identity_file=str(identity))
    # 공개키 wire format만 구성한다. 네트워크 연결과 개인키는 필요하지 않다.
    prefix = b"\x00\x00\x00\x0bssh-ed25519\x00\x00\x00\x20"
    lines = [f"{p.minipc_ip} ssh-ed25519 " + base64.b64encode(prefix + bytes([i])*32).decode()
             for i, p in enumerate(config.poles.values(), 1)]
    inventory = tmp_path / "trusted"
    inventory.write_text("\n".join(lines) + "\n")
    args = SimpleNamespace(trusted_hosts=inventory, dry_run=False, skip_copy_id=True)
    return module, config, known, args, lines


@pytest.mark.parametrize("failure", ["missing", "changed", "extra-key", "partial-inventory"])
def test_unverified_host_stops_before_key_copy(setup, monkeypatch, failure):
    module, config, known, args, lines = setup
    known.write_text(lines[0] + "\n")
    if failure == "missing":
        args.trusted_hosts = None
    elif failure == "changed":
        known.write_text(lines[0].split()[0] + " " + " ".join(lines[1].split()[1:]) + "\n")
    elif failure == "extra-key":
        alternate = lines[0].split()[0] + " " + " ".join(lines[1].split()[1:])
        known.write_text(lines[0] + "\n" + alternate + "\n")
    else:
        args.trusted_hosts.write_text("\n".join(lines[:3]) + "\n")
    original = known.read_bytes()
    args.skip_copy_id = False
    monkeypatch.setattr(module, "_run_or_print", lambda *_args, **_kwargs: pytest.fail("검증 전 원격 접근"))
    with pytest.raises(ValueError):
        module._cmd_setup_ssh(config, args)
    assert known.read_bytes() == original


@pytest.mark.parametrize("late_failure", [False, True])
def test_new_hosts_published_only_after_fourth_strict_login(setup, monkeypatch, late_failure):
    module, config, known, args, lines = setup
    original = b"# preserve other nodes and comments"
    known.write_bytes(original)
    args.skip_copy_id = False
    commands = []

    def fake(cmd, **_):
        assert known.read_bytes() == original
        commands.append(cmd[0])
        assert "StrictHostKeyChecking=yes" in cmd and "GlobalKnownHostsFile=/dev/null" in cmd
        pins = next(option for option in cmd if option.startswith("UserKnownHostsFile=")).split("=", 1)[1]
        staged = known.parent / shlex.split(pins)[0]
        assert stat.S_IMODE(staged.stat().st_mode) == 0o600
        assert all(line in staged.read_text().splitlines() for line in lines)
        if late_failure and len(commands) == 8:
            raise subprocess.CalledProcessError(255, cmd)

    monkeypatch.setattr(module, "_run_or_print", fake)
    if late_failure:
        with pytest.raises(subprocess.CalledProcessError):
            module._cmd_setup_ssh(config, args)
        assert known.read_bytes() == original
    else:
        assert module._cmd_setup_ssh(config, args) == 0
        assert known.read_text().splitlines() == [original.decode(), *lines]
        assert stat.S_IMODE(known.stat().st_mode) == 0o600
    assert commands == ["ssh-copy-id", "ssh"]*4


def test_hashed_known_hosts_work_without_a_new_inventory(setup, monkeypatch):
    module, config, known, args, lines = setup
    known.write_text("\n".join(lines) + "\n")
    subprocess.run(["ssh-keygen", "-H", "-f", str(known)], check=True, capture_output=True)
    original = known.read_bytes()
    args.trusted_hosts = None
    invocations = []
    monkeypatch.setattr(module, "_run_or_print", lambda cmd, **_: invocations.append(cmd))
    assert module._cmd_setup_ssh(config, args) == 0
    assert len(invocations) == 4
    assert all(cmd[0] == "ssh" and "IdentitiesOnly=yes" in cmd for cmd in invocations)
    assert known.read_bytes() == original

@pytest.mark.parametrize("is_lock", [False, True])
def test_special_file_refused_before_network(setup, monkeypatch, is_lock):
    module, config, known, args, _ = setup
    path = known.with_name(known.name + ".lock") if is_lock else known
    os.mkfifo(path)
    monkeypatch.setattr(module, "_run_or_print", lambda *_args, **_kwargs: pytest.fail("특수 파일 접근"))
    with pytest.raises(ValueError, match="일반 파일"):
        module._cmd_setup_ssh(config, args)
    assert path.is_fifo()


def test_external_change_while_verifying_is_preserved(setup, monkeypatch):
    module, config, known, args, _ = setup
    known.write_text("# before")
    monkeypatch.setattr(module, "_run_or_print", lambda *_args, **_kwargs: known.write_text("# new pin"))
    with pytest.raises(ValueError, match="인증 도중"):
        module._cmd_setup_ssh(config, args)
    assert known.read_text() == "# new pin"
