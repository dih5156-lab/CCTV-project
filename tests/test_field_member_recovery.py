"""신규 생성과 분리된 기존 현장 멤버의 부팅 복구 조건을 확인한다."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def member(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "deploy/field-setup"))
    import field_member

    root = tmp_path / "member"
    db = root / "state/data/member/snap/db"
    wal = root / "state/data/member/wal/0001.wal"
    for p in (db, wal):
        p.parent.mkdir(parents=True)
        p.write_bytes(b"data")
    (root / "tls").mkdir()
    cid = "a" * 64
    config = {"field_install": True, "node": "jetson-c", "container": "smartpole-etcd-jetson-c",
              "machine_id": "1" * 32, "ip": "192.168.50.53", "cluster_token": "field-test"}
    raw = json.dumps(config).encode()
    (root / "node.json").write_bytes(raw)
    (root / "state/config.sha").write_text(hashlib.sha256(raw).hexdigest())
    (root / "state/container.cid").write_text(cid)
    info = {"Id": cid, "Name": "/" + config["container"], "Config": {"Image": "image@sha256:test", "Labels": {
        "smartpole.cluster": "field-test", "smartpole.node": "jetson-c"}},
        "State": {"Status": "exited"},
        "HostConfig": {"RestartPolicy": {"Name": "unless-stopped"}, "PortBindings": {
            f"{p}/tcp": [{"HostIp": config["ip"], "HostPort": str(p + 10000)}] for p in (2379, 2380)}},
        "Mounts": [{"Type": "bind", "Source": str(root / src), "Destination": dst, "RW": rw}
                   for src, dst, rw in (("state/data", "/data", True), ("tls", "/tls", False))]}
    ips = [config["ip"]]
    calls = []

    def run(*args, **kwargs):
        calls.append(args)
        if args[:2] == ("docker", "inspect"):
            return json.dumps([info])
        if args[:2] == ("docker", "start"):
            info["State"]["Status"] = "running"
        return ""

    node = SimpleNamespace(IMAGE=info["Config"]["Image"], run=run,
                           probe=lambda _: dict(architecture="aarch64", machine_id=config["machine_id"], addresses=ips))
    return SimpleNamespace(mod=field_member, root=root, node=node, config=config, info=info,
                           ips=ips, calls=calls, cid=cid, wal=wal, db=db)


def recover(m, supervise=False):
    return m.mod.resume(m.root, m.config["node"], "192.168.50.53", m.node, supervise=supervise)


def test_address_arrives_before_retry_starts_only_saved_container(member):
    m = member
    m.ips.clear()
    assert recover(m) == 75
    assert not m.calls
    m.ips.append(m.config["ip"])
    assert recover(m) == 0
    assert ("docker", "start", m.cid) in m.calls
    assert recover(m) == 0
    assert m.calls.count(("docker", "start", m.cid)) == 1
    assert all(cmd[1] in ("start", "inspect") for cmd in m.calls)


@pytest.mark.parametrize("broken", ["missing-state", "db", "wal", "cid", "mount", "tls", "label", "fingerprint", "port"])
def test_damaged_or_foreign_member_never_starts_or_creates(member, broken):
    m = member
    if broken == "missing-state":
        (m.root / "state").rename(m.root / "other")
    elif broken == "db":
        m.db.write_bytes(b"")
    elif broken == "wal":
        m.wal.unlink()
    elif broken == "cid":
        m.info["Id"] = "b" * 64
    elif broken in ("mount", "tls"):
        m.info["Mounts"][int(broken == "tls")]["Source"] = "/other"
    elif broken == "label":
        m.info["Config"]["Labels"]["smartpole.cluster"] = "other"
    elif broken == "fingerprint":
        (m.root / "state/config.sha").write_text("0" * 64)
    else:
        m.info["HostConfig"]["PortBindings"]["2379/tcp"][0]["HostIp"] = "0.0.0.0"
    with pytest.raises((ValueError, OSError)):
        recover(m, supervise=True)
    assert all(call[:2] == ("docker", "inspect") for call in m.calls)


def test_supervisor_adopts_running_member_without_interrupting_it(member, monkeypatch):
    m = member
    m.info["State"]["Status"] = "running"
    waits = []
    monkeypatch.setattr(m.mod.subprocess, "run", lambda argv, **kw: waits.append(argv) or SimpleNamespace(returncode=0))
    assert recover(m, supervise=True) == 75
    assert ("docker", "update", "--restart=no", m.cid) in m.calls
    assert not any(call[1] in ("run", "start", "stop") for call in m.calls)
    assert waits == [["docker", "wait", m.cid]]


def test_initial_command_never_bootstraps_pinned_cluster(member, tmp_path, monkeypatch):
    import field_cluster

    m = member
    monkeypatch.setenv("HOME", str(tmp_path))
    kit = tmp_path / "installation/kit"
    kit.mkdir(parents=True)
    name = m.config["node"]
    ips = {f"jetson-{p}": {"last_reported_ip": f"192.168.50.{51+i}", "machine_id": str(i)*32}
           for i, p in enumerate("abcd")}
    ips[name]["machine_id"] = m.config["machine_id"]
    (kit / "fleet.json").write_text(json.dumps({"camera_layout": "four-pole", "nodes": ips}))
    auth = tmp_path / "product-four-pole-auth-01"
    client = auth / "nodes" / name / "etcd-client"
    client.mkdir(parents=True)
    (client / "cluster.json").write_text(json.dumps({"cluster_id": "123", "cluster_token": m.config["cluster_token"]}))
    (auth / "field-cluster.json").write_text(json.dumps({"cluster_id": "123", "controller_boot_id": "test"}))
    cfg = SimpleNamespace(jetson_current_link=kit.parent, jetson_controller_port=18443,
                          poles={n: SimpleNamespace(jetson_id=n, jetson_ip=v["last_reported_ip"]) for n, v in ips.items()})
    args = SimpleNamespace(command="start-member", pole="c", member=m.root, dry_run=False)
    import sys
    monkeypatch.setitem(sys.modules, "node", m.node)
    m.db.unlink()
    with pytest.raises(FileNotFoundError):
        field_cluster.run(cfg, args, lambda *a, **kw: pytest.fail("신규 멤버 생성 시도"))
    assert not m.calls
