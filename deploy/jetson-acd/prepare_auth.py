"""새 A/C/D 폴더에 HTTPS 역할·DDS 인증과 네 채널 상호 인계 설정을 조립한다."""

import argparse
import ipaddress
import json
import os
import secrets
import shutil
import stat
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "vendor"))
from node import run  # noqa: E402
from prepare import issue  # noqa: E402
from topology import (  # noqa: E402
    CAMERA_ORIGINS,
    DOMAIN,
    LAYOUT,
    NODES,
    RUNTIME,
    TARGET,
    camera_peers,
    channel_layout,
    service_queries,
)


def save(path, value):
    """기존 비밀을 덮지 않고 완성 파일만 생성한다."""
    data = value if isinstance(value, str) else json.dumps(value, indent=2) + "\n"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def selected_fleet(path):
    document = json.loads(Path(path).read_text())
    profile, origins = channel_layout(document)
    if profile != LAYOUT or list(origins.items()) != list(CAMERA_ORIGINS.items()):
        raise ValueError("인증 생성용 장비 파일과 기동 묶음의 카메라 구성이 다릅니다")
    fleet = document["nodes"]
    selected = {name: fleet[name] for name in NODES}
    addresses, identities = set(), set()
    for item in selected.values():
        address = ipaddress.IPv4Address(item["last_reported_ip"])
        identity = item["machine_id"]
        if (not address.is_private or address.is_loopback or address.is_unspecified
                or address.is_link_local or str(address) in addresses
                or not isinstance(identity, str) or len(identity) != 32
                or any(c not in "0123456789abcdef" for c in identity)
                or identity in identities):
            raise ValueError("장비 ID 또는 사설 IPv4 설정 오류")
        addresses.add(str(address))
        identities.add(identity)
    return selected


def private_directory(path):
    info = path.lstat()
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid()
            or info.st_mode & 0o077):
        raise ValueError("현재 사용자 소유 0700 폴더 필요")


def initialize(output, fleet_path):
    selected = selected_fleet(fleet_path)
    output.mkdir(mode=0o700)
    save(output / "plan.json", {
        "nodes": selected, "domain_id": DOMAIN,
        "target_root": str(TARGET), "status": "AUTH_PREPARING_NOT_RUNNING",
    })


def copy_role(source, destination):
    if not source.is_dir() or source.is_symlink():
        raise ValueError("SROS2 역할 폴더 없음")
    # 기존 도구의 roles에는 CA 개인키가 없다. 심볼릭 링크도 배포물에 허용하지 않는다.
    for path in source.rglob("*"):
        if path.is_symlink() or "private" in path.relative_to(source).parts:
            raise ValueError("역할 배포물에 CA 개인키/링크 금지")
    keys = list(source.rglob("key.pem"))
    if len(keys) != 1:
        raise ValueError("역할별 enclave 개인키 한 개 필요")
    shutil.copytree(source, destination)
    for path in [destination, *destination.rglob("*")]:
        path.chmod(0o700 if path.is_dir() else 0o600)


def finish(output):
    private_directory(output)
    plan = json.loads((output / "plan.json").read_text())
    nodes = plan["nodes"]
    if set(nodes) != set(NODES) or plan["target_root"] != str(TARGET) or plan["domain_id"] != DOMAIN:
        raise ValueError("준비 계획 불일치")
    authority = output / "https-authority"
    authority.mkdir(mode=0o700)
    run("openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
        "-days", "90", "-subj", "/CN=Product ACD isolated control CA",
        "-addext", "basicConstraints=critical,CA:TRUE",
        "-addext", "keyUsage=critical,keyCertSign,cRLSign",
        "-keyout", str(authority / "ca.key"), "-out", str(authority / "ca.crt"))
    node_tokens = {node: secrets.token_urlsafe(32) for node in NODES}
    controller_roles = {
        node: {
            "node_tokens": node_tokens,
            **{
                role: secrets.token_urlsafe(32)
                for role in (
                    "reader_token",
                    "control_token",
                    "consumer_token",
                    "automatic_mode_token",
                    "automatic_handoff_token",
                )
            },
        }
        for node in NODES
    }
    service_roles = {node: {role: secrets.token_urlsafe(32)
                           for role in ("reader_token", "control_token")} for node in NODES}
    certificates = {}
    for node in NODES:
        certificates[node] = issue(authority, authority / node, node, nodes[node]["last_reported_ip"])
    for node in NODES:
        directory = output / "nodes" / node
        directory.mkdir(mode=0o700, parents=True)
        target = TARGET / "nodes" / node
        shutil.copy2(authority / "ca.crt", directory / "ca.crt")
        for source, name in zip(certificates[node], ("server.crt", "server.key")):
            shutil.copy2(source, directory / name)
        save(directory / "controller-roles.json", controller_roles[node])
        save(directory / "service-roles.json", service_roles[node])
        save(directory / "node.token", node_tokens[node])
        save(directory / "service-reader.token", service_roles[node]["reader_token"])
        # 같은 결과를 세 제어기가 중복 CAS하지 않도록 자기 노드 토픽만 수신한다.
        save(directory / "result-dds.json", {"domain_id": DOMAIN, "node_ids": [node]})
        save(directory / "relay.json", {
            "domain_id": DOMAIN,
            "controller_url": f"https://{nodes[node]['last_reported_ip']}:18443",
            "controller_ca_file": str(target / "ca.crt"), "node_token": node_tokens[node],
        })
        peers, reporting = {}, {}
        for peer in NODES:
            save(directory / f"{peer}-service-roles.json", service_roles[peer])
            peers[peer] = {"cameras": camera_peers(nodes[peer]["last_reported_ip"], target, peer)}
            reporting[peer] = {
                "url": f"https://{nodes[peer]['last_reported_ip']}:18443",
                "ca_file": str(target / "ca.crt"), "token_file": str(target / "node.token"),
            }
        save(directory / "controllers.json", reporting)
        save(directory / "services.json", service_queries(peers[node]["cameras"], target))
        save(directory / "handoff.json", {
            "controller": {"url": f"https://{nodes[node]['last_reported_ip']}:18443",
                           "ca_file": str(target / "ca.crt"),
                           "credentials_file": str(target / "controller-roles.json")},
            "nodes": peers,
        })
        # 자동 인계 실행기는 수동 control_token 대신 automatic_revision CAS가 강제되는 최소 권한 토큰만 사용한다.
        save(directory / "auto-controller-roles.json", {
            "reader_token": controller_roles[node]["reader_token"],
            "control_token": controller_roles[node]["automatic_handoff_token"],
        })
        save(directory / "auto-handoff.json", {
            "controller": {"url": f"https://{nodes[node]['last_reported_ip']}:18443",
                           "ca_file": str(target / "ca.crt"),
                           "credentials_file": str(target / "auto-controller-roles.json")},
            "nodes": peers,
        })
        component = "n_" + node.encode("ascii").hex()
        for role, source in (("controller", "controller"), ("sender", component)):
            copy_role(output / "dds" / "roles" / source, directory / f"sros2-{role}")
        save(directory / "node.json", {
            "node_id": node, "machine_id": nodes[node]["machine_id"],
            "ip": nodes[node]["last_reported_ip"], "domain_id": DOMAIN,
            "runtime": str(RUNTIME), "runtime_ready": False,
            "status": "AUTH_PREPARED_ETCD_BINDING_PENDING",
        })
        for path in directory.rglob("*"):
            path.chmod(0o700 if path.is_dir() else 0o600)
    save(output / "prepared.json", {
        "status": "AUTH_PREPARED_NOT_RUNNING", "nodes": list(NODES),
        "remaining": ["existing etcd binding/token lifecycle", "bounded integrated launch/acceptance"],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("init", "finish"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--fleet", type=Path, default=ROOT / "fleet.json")
    args = parser.parse_args()
    previous = os.umask(0o077)
    try:
        if args.action == "init":
            initialize(args.output.absolute(), args.fleet)
        else:
            finish(args.output.absolute())
    finally:
        os.umask(previous)
    print("인증 준비 단계 완료 — 서비스/GPU/etcd 변경 없음")


if __name__ == "__main__":
    main()
