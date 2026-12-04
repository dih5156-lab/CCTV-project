"""현장 노드 식별 및 이 묶음의 etcd 컨테이너만 관리한다."""

import argparse
import hashlib
import json
import os
import shutil
import socket
import stat
import subprocess
from pathlib import Path

IMAGE = "gcr.io/etcd-development/etcd@sha256:a491baeaa0cb0c9cd89c0062ac44ece53886e3e5bddad18d2daf36678ce665b6"


def run(*args, timeout=30):
    return subprocess.run(
        args, check=True, capture_output=True, text=True, timeout=timeout
    ).stdout.strip()


def save(path, data):
    # 중간 파일을 완성된 증거로 오인하지 않도록 같은 디렉터리에서 교체한다.
    temp = path.with_suffix(".tmp")
    with temp.open("w") as stream:
        json.dump(data, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def probe(node):
    if node not in ("jetson-a", "jetson-b", "jetson-c", "jetson-d"):
        raise ValueError("노드 ID 오류")
    return dict(
        node=node,
        machine_id=Path("/etc/machine-id").read_text().strip(),
        architecture=run("uname", "-m"),
        addresses=run("hostname", "-I").split(),
    )


def load_local(root):
    config = json.loads((root / "node.json").read_text())
    actual = probe(config["node"])
    if (
        actual["machine_id"] != config["machine_id"]
        or config["ip"] not in actual["addresses"]
        or actual["architecture"] != "aarch64"
    ):
        raise ValueError(
            "장비 ID/IP/아키텍처 불일치: 설정만 바꿔 기존 클러스터를 시작하지 마세요"
        )
    return config


def owned(config, info):
    if (
        info["Name"] != "/" + config["container"]
        or info["Config"]["Labels"].get("smartpole.cluster") != config["cluster_token"]
        or info["Config"]["Labels"].get("smartpole.node") != config["node"]
    ):
        raise ValueError("다른 컨테이너: 조작 거부")


def tls_owner(root):
    directory = (root / "tls").lstat()
    key = (root / "tls/member.key").lstat()
    if (
        not stat.S_ISDIR(directory.st_mode)
        or not stat.S_ISREG(key.st_mode)
        or directory.st_mode & 0o077
        or key.st_mode & 0o077
        or (directory.st_uid, directory.st_gid) != (key.st_uid, key.st_gid)
        or os.geteuid() not in (0, key.st_uid)
    ):
        raise ValueError("TLS 디렉터리/개인키 소유권 및 비밀권한 불일치")
    return key.st_uid, key.st_gid


def launch_args(root, config, owner):
    args = [
        "docker",
        "run",
        "-d",
        "--pull",
        "never",
        "--restart",
        "unless-stopped" if config.get("field_install") else "no",
        "--name",
        config["container"],
        "--cidfile",
        str(root / "state/container.cid"),
        "--label",
        "smartpole.cluster=" + config["cluster_token"],
        "--label",
        "smartpole.node=" + config["node"],
        "--user",
        f"{owner[0]}:{owner[1]}",
        "--cpus",
        "0.5",
        "--memory",
        "512m",
        "--pids-limit",
        "128",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--tmpfs",
        "/tmp:rw,size=8m",
        "--log-opt",
        "max-size=1m",
        "--log-opt",
        "max-file=2",
        "-e",
        "GOMAXPROCS=2",
        "-p",
        f"{config['ip']}:12379:2379",
        "-p",
        f"{config['ip']}:12380:2380",
        "--mount",
        f"type=bind,source={root}/state/data,target=/data",
        "--mount",
        f"type=bind,source={root}/tls,target=/tls,readonly",
        IMAGE,
        "/usr/local/bin/etcd",
        "--name=" + config["node"],
        "--data-dir=/data",
        "--listen-client-urls=https://0.0.0.0:2379",
        "--advertise-client-urls=https://" + config["ip"] + ":12379",
        "--listen-peer-urls=https://0.0.0.0:2380",
        "--initial-advertise-peer-urls=https://" + config["ip"] + ":12380",
        "--initial-cluster=" + config["initial_cluster"],
        "--initial-cluster-token=" + config["cluster_token"],
        "--initial-cluster-state=new",
        "--cert-file=/tls/member.crt",
        "--key-file=/tls/member.key",
        "--trusted-ca-file=/tls/ca.crt",
        "--client-cert-auth=true",
        "--peer-cert-file=/tls/member.crt",
        "--peer-key-file=/tls/member.key",
        "--peer-trusted-ca-file=/tls/ca.crt",
        "--peer-client-cert-auth=true",
        "--peer-cert-allowed-cn=etcd-peer",
        "--quota-backend-bytes=8589934592" if config.get("field_install") else "--quota-backend-bytes=67108864",
        "--max-wals=2",
        "--max-snapshots=2",
        "--snapshot-count=1000",
        "--auto-compaction-retention=1h",
        "--log-level=warn",
    ]
    return args


def manage(root, action):
    config = load_local(root)
    state = root / "state"
    fingerprint = hashlib.sha256((root / "node.json").read_bytes()).hexdigest()
    if state.exists():
        if (state / "config.sha").read_text().strip() != fingerprint:
            raise ValueError("기존 멤버 설정 변경 거부")
        cid = (state / "container.cid").read_text().strip()
        if len(cid) != 64 or any(c not in "0123456789abcdef" for c in cid):
            raise ValueError("저장된 컨테이너 ID 오류")
        info = json.loads(run("docker", "inspect", cid))[0]
        owned(config, info)
        if action == "stop":
            run("docker", "stop", "--timeout", "20", cid)
        elif action == "start" and not info["State"]["Running"]:
            run("docker", "start", cid)
        info = json.loads(run("docker", "inspect", cid))[0]
        print(
            json.dumps(
                dict(
                    node=config["node"],
                    state=info["State"]["Status"],
                    image=info["Image"],
                    restart_count=info["RestartCount"],
                )
            )
        )
        return
    if action != "start":
        raise ValueError("이 묶음으로 시작한 저장소가 없습니다")
    owner = tls_owner(root)
    image = json.loads(run("docker", "image", "inspect", IMAGE))[0]
    if image["Architecture"] != "arm64" or shutil.disk_usage(root).free < (10 if config.get("field_install") else 2) * 1024**3:
        raise ValueError("ARM64 이미지·디스크 여유 확인 필요(현장 10GiB, 시험 2GiB)")
    if (
        config["container"]
        in run("docker", "ps", "-a", "--format", "{{.Names}}").splitlines()
    ):
        raise ValueError("동일 이름 존재: 덮어쓰기 금지")
    for port in (12379, 12380):
        with socket.socket() as sock:
            sock.bind((config["ip"], port))
    state.mkdir(mode=0o700)
    (state / "data").mkdir(mode=0o700)
    # sudo 호출자 대신 TLS키 소유자로 실행하며 이번에 만든 데이터 폴더만 맞춘다.
    if os.geteuid() == 0:
        os.chown(state / "data", *owner)
    (state / "config.sha").write_text(fingerprint)
    # 세 멤버가 모두 올라오기 전에는 quorum이 없으므로 여기서는 READY를 주장하지 않는다.
    try:
        run(*launch_args(root, config, owner))
    except BaseException:
        # 응답 유실 때도 이 실행이 생성한 CID만 확인하여 정지하고 증거를 보존한다.
        cid_file = state / "container.cid"
        if cid_file.exists():
            cid = cid_file.read_text().strip()
            if len(cid) == 64 and all(c in "0123456789abcdef" for c in cid):
                info = json.loads(run("docker", "inspect", cid))[0]
                owned(config, info)
                run("docker", "stop", "--timeout", "20", cid)
        raise
    print("MEMBER_STARTED: 세 멤버 시작 뒤 관리묶음에서 initialize/check 필요")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["probe", "start", "status", "stop"])
    parser.add_argument(
        "--node", choices=["jetson-a", "jetson-b", "jetson-c", "jetson-d"]
    )
    args = parser.parse_args()
    if args.action == "probe":
        print(json.dumps(probe(args.node)))
    else:
        manage(Path(__file__).resolve().parent, args.action)


if __name__ == "__main__":
    main()
