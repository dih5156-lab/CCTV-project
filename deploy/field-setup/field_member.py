"""기동 순서가 달라져도 기존 현장 etcd 멤버만 복구한다."""

import hashlib
import json
import re
import subprocess
from pathlib import Path


def member_unit(cfg, pole, member, env_path):
    from field_services import unit_arg

    setup = Path(__file__).resolve().with_name("field_setup.py")
    args = [setup, "resume-member", "--env", env_path.resolve(strict=True), "--pole", pole,
            "--member", member.resolve(strict=True), "--supervise"]
    return f"""[Unit]
Description=CCTV field etcd member ({pole})
After=network-online.target docker.service
Wants=network-online.target
Requires=docker.service
PartOf=docker.service
StartLimitIntervalSec=0

[Service]
Type=simple
User={cfg.jetson_user}
SupplementaryGroups=docker
ExecStart=/usr/bin/python3 -B {" ".join(unit_arg(str(a)) for a in args)}
Restart=on-failure
RestartSec=5
RestartPreventExitStatus=78
UMask=0077
NoNewPrivileges=true

[Install]
WantedBy=multi-user.target docker.service
"""


def resume(root, name, expected_ip, node, *, supervise=False):
    config_bytes = (root / "node.json").read_bytes()
    config = json.loads(config_bytes)
    actual = node.probe(name)
    if (config.get("field_install") is not True or config["node"] != name or config["ip"] != expected_ip
            or actual["machine_id"] != config["machine_id"] or actual["architecture"] != "aarch64"):
        raise ValueError("현장 멤버의 장비·주소 설정 불일치")
    if expected_ip not in actual["addresses"]:
        print("현장 관리 IP 할당 대기", flush=True)
        return 75

    # 상태가 일부만 남아도 새 원장 생성 경로로 진입하지 않는다.
    state = root / "state"
    fingerprint = hashlib.sha256(config_bytes).hexdigest()
    cid = (state / "container.cid").read_text().strip()
    if (state / "config.sha").read_text().strip() != fingerprint or not re.fullmatch("[0-9a-f]{64}", cid):
        raise ValueError("기존 멤버 설정 해시 또는 컨테이너 ID 불일치")
    data = state / "data"
    db = data / "member/snap/db"
    if (db.resolve(strict=True) != db or not db.is_file() or not db.stat().st_size or not any(
            p.resolve(strict=True) == p and p.is_file() and p.stat().st_size
            for p in (data / "member/wal").glob("*.wal"))):
        raise ValueError("기존 멤버 DB 또는 WAL 확인 필요")
    info, = json.loads(node.run("docker", "inspect", cid))
    labels = info["Config"].get("Labels") or {}
    ports = {f"{p}/tcp": [{"HostIp": expected_ip, "HostPort": str(10000 + p)}] for p in (2379, 2380)}
    if (info["Id"] != cid or info["Name"] != "/" + config["container"] or info["Config"]["Image"] != node.IMAGE
            or labels.get("smartpole.cluster") != config["cluster_token"] or labels.get("smartpole.node") != name
            or info["HostConfig"]["PortBindings"] != ports):
        raise ValueError("기존 멤버의 이미지·소유권·포트 불일치")
    # 중첩 마운트로 다른 DB나 인증서를 읽는 경우도 차단한다.
    mounts = {m["Destination"]: (m["Type"], m["Source"], m["RW"]) for m in info["Mounts"]
              if m["Destination"].split("/")[:2] in (["", "data"], ["", "tls"])}
    if mounts != {"/data": ("bind", str(data), True), "/tls": ("bind", str(root / "tls"), False)}:
        raise ValueError("기존 멤버의 데이터·TLS 마운트 불일치")
    status = info["State"]["Status"]
    if status not in ("running", "exited", "created"):
        raise ValueError("멤버 컨테이너 상태 확인 필요: " + status)
    if supervise and info["HostConfig"]["RestartPolicy"]["Name"] != "no":
        # 다음 부팅부터 Docker가 주소·원장 검사에 앞서 컨테이너를 시작하지 않도록 한다.
        node.run("docker", "update", "--restart=no", cid)
    if status != "running":
        node.run("docker", "start", cid)
    if supervise:
        # Docker 재기동·컨테이너 종료 뒤에는 systemd가 동일한 CID를 다시 검증한다.
        subprocess.run(["docker", "wait", cid], stdout=subprocess.DEVNULL, check=True)
        return 75
    return 0
