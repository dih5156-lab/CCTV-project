"""설치된 4폴 kit로 새 사이트의 제어 인증과 빈 etcd 클러스터를 준비한다."""

import json
import os
import shutil
import sys
import time
import uuid
from pathlib import Path


def export_minipc_access(auth, destination, addresses):
    """관제용 읽기와 자동 모드 권한만 내보내고 제어기 관리 자격은 장비별 폴더에 둔다."""
    destination.mkdir(mode=0o700)
    shutil.copyfile(auth / "https-authority/ca.crt", destination / "controller-ca.crt")
    for name in addresses:
        roles = json.loads((auth / "nodes" / name / "controller-roles.json").read_text())
        for suffix, role in (("reader", "reader_token"), ("auto", "automatic_mode_token")):
            path = destination / f"controller-{name[-1]}-{suffix}.token"
            with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as stream:
                stream.write(roles[role] + "\n")


def run(cfg, args, execute):
    from field_setup import POLES

    os.umask(0o077)
    kit = (Path(cfg.jetson_current_link).expanduser() / "kit").resolve(strict=True)
    product = kit.parent / "product" / "application"
    fleet = json.loads((kit / "fleet.json").read_text())
    addresses = {p.jetson_id: p.jetson_ip for p in cfg.poles.values()}
    if (fleet.get("camera_layout") != "four-pole" or cfg.jetson_controller_port != 18443
            or addresses != {n: v["last_reported_ip"] for n, v in fleet["nodes"].items()}):
        raise ValueError("설치된 4폴 fleet IP와 site.env 또는 제어기 포트 불일치")
    # 예비 보드 machine_id를 site.env에서 바꾼 경우 install-jetson으로 fleet.json까지 갱신됐는지 먼저 대조한다.
    for pole_cfg in cfg.poles.values():
        expected_mid = getattr(pole_cfg, "jetson_machine_id", None)
        if expected_mid and fleet["nodes"][pole_cfg.jetson_id]["machine_id"] != expected_mid:
            raise ValueError(f"설치된 4폴 fleet machine_id와 site.env 불일치: {pole_cfg.jetson_id}")

    dry = args.dry_run
    if args.command in ("start-member", "resume-member"):
        member = args.member.resolve(strict=True)
        config = json.loads((member / "node.json").read_text())
        if (config.get("field_install") is not True or config["node"] != "jetson-" + args.pole
                or config["ip"] != addresses[config["node"]]
                or config["machine_id"] != fleet["nodes"][config["node"]]["machine_id"]):
            raise ValueError("새 현장 멤버의 노드/IP 불일치")
        auth = Path.home() / "product-four-pole-auth-01"
        cluster = auth / "field-cluster.json"
        if args.command == "resume-member" or os.path.lexists(cluster):
            # 초기화된 현장에서 최초 설치 명령을 재실행해도 새 멤버를 만들 수 없다.
            pin = json.loads(cluster.read_text())
            client_pin = json.loads((auth / "nodes" / config["node"] / "etcd-client/cluster.json").read_text())
            if (not pin.get("cluster_id") or pin["cluster_id"] != client_pin.get("cluster_id")
                    or config["cluster_token"] != client_pin.get("cluster_token")):
                raise ValueError("기존 멤버와 설치된 클러스터 세대 불일치")
            if dry:
                print("[DRY-RUN] 기존 멤버 검증·복구, 신규 생성 없음")
                return
            from field_member import resume

            sys.path.insert(0, str(kit / "vendor"))
            import node

            return resume(member, config["node"], addresses[config["node"]], node,
                          supervise=getattr(args, "supervise", False))
        # node.py는 실제 machine-id·로컬 IP·컨테이너 소유권까지 확인한다.
        execute([sys.executable, "-B", str(member / "node.py"), "start"], dry_run=dry)
        return

    root = args.output.resolve()
    auth, etcd = root / "auth", root / "etcd"
    if args.command == "prepare-control":
        members = {}
        for pole in POLES:
            name = "jetson-" + pole
            probe = json.loads((args.probes / (name + ".json")).read_text())
            if (probe.get("node") != name or probe.get("architecture") != "aarch64"
                    or probe.get("machine_id") != fleet["nodes"][name]["machine_id"]
                    or addresses[name] not in probe["addresses"]):
                raise ValueError("현장 probe와 설치 fleet 불일치: " + name)
            if pole in "abc":
                members[name] = dict(probe, ip=addresses[name], confirmed=True)
        if not dry:
            root.mkdir(mode=0o700)
            (root / "members.json").write_text(json.dumps(members))
        execute([sys.executable, "-B", str(kit / "prepare_auth.py"), "init", str(auth)], dry_run=dry)
        # 오프라인 고정 ROS 이미지에는 현장 비밀 생성에 필요한 폴더만 연결한다.
        from_image = "ros@sha256:def377f78b58f925e26a2f1f082708d5efed8a602ed43f66449c73618df349a9"
        execute(["docker", "run", "--rm", "--network", "none", "--pull", "never", "--user",
                 f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp", "-e", "PYTHONDONTWRITEBYTECODE=1",
                 "-e", "PYTHONPATH=/app", "-v", f"{kit}:/kit:ro", "-v", f"{product}:/app:ro",
                 "-v", f"{auth}:/out", from_image, "python3", "-B", "/kit/create_edge_dds_keystore.py",
                 "--output", "/out/dds", "--domain-id", "83",
                 *[v for n in addresses for v in ("--node-id", n)]], dry_run=dry)
        execute([sys.executable, "-B", str(kit / "prepare_auth.py"), "finish", str(auth)], dry_run=dry)
        execute([sys.executable, "-B", str(kit / "vendor/prepare.py"), "--field",
                 str(root / "members.json"), str(etcd)], dry_run=dry)
        if not dry:
            export_minipc_access(auth, root / "minipc-access", addresses)
        return

    # 최초 준비한 CA·멤버 목록에 대해서만 역할과 빈 담당권 원장을 초기화한다.
    admin = etcd / "admin-client"
    manifest = json.loads((etcd / "manifest.json").read_text())
    if manifest["endpoints"] != [f"https://{addresses['jetson-' + p]}:12379" for p in "abc"]:
        raise ValueError("etcd 묶음과 현장 IP 불일치")
    if not (admin / "cluster.json").exists():
        action = "complete-initialize" if (admin / "initialize.started.json").exists() else "initialize"
        execute([sys.executable, "-B", str(admin / "client.py"), action], dry_run=dry)
    if dry:
        print("[DRY-RUN] 새 클러스터 ID 검증, 빈 원장 CAS, 노드별 pin 발급")
        return
    sys.path[:0] = [str(kit / "vendor"), str(product)]
    import client

    from src.services.edge_shared_owner.partitioned_storage import PartitionedStore

    config, context = client.settings(admin)
    pin = json.loads((admin / "cluster.json").read_text())
    if pin["cluster_token"] != manifest["cluster_token"]:
        raise ValueError("새 클러스터의 생성 세대 불일치")
    endpoint = config["endpoints"][0]
    client.login(admin, endpoint, config, context)
    peer = client.transport(admin, endpoint, config, context)
    store = PartitionedStore(peer, pin["cluster_id"], None, clock=time.time)
    # 통신 중단 후 재실행해도 동일한 생성 세대로만 이어간다.
    boot = str(uuid.uuid5(uuid.NAMESPACE_URL, manifest["cluster_token"] + "/" + pin["cluster_id"]))
    control, _ = store.read("control")
    if control is None:
        store.initialize_empty(boot, time.time())
    control, _ = store.read("control")
    if not control or control.get("controller_boot_id") != boot or control.get("state", {}).get("controller_boot_id") != boot:
        raise ValueError("기존 원장의 세대가 달라 배포를 중단합니다")
    for name in addresses:
        dst = auth / "nodes" / name
        # 각 장비에는 해당 제한 계정만 전달한다. admin·CA 개인키는 생성 호스트에 보관한다.
        client_dir = etcd / (name + "-client")
        shutil.copyfile(admin / "cluster.json", client_dir / "cluster.json")
        target = dst / "etcd-client"
        if not target.exists():
            shutil.copytree(client_dir, target)
        elif any(not (target / p.name).is_file() or (target / p.name).read_bytes() != p.read_bytes()
                 for p in client_dir.iterdir() if p.is_file()):
            raise ValueError("기존 배포용 제한 계정 내용 불일치")
    (auth / "field-cluster.json").write_text(json.dumps({"cluster_id": pin["cluster_id"], "controller_boot_id": boot}))
    print("FIELD_CONTROL_READY")
