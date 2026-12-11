"""기존 제한 계정으로 인증·담당권 조회만 하고 새 제품 연결 설정을 만든다."""

import argparse
import errno
import http.client
import json
import os
import ssl
import stat
import sys
import tempfile
import time
import uuid
from pathlib import Path

from prepare_auth import ROOT, private_directory, save
from topology import (
    CURRENT,
    ENDPOINTS,
    LAYOUT,
    NODES,
    TARGET,
    cluster_identity,
    expected_product,
)

sys.path.insert(0, str(ROOT / "vendor"))
import client  # noqa: E402
from etcd_transport import EtcdTLS  # noqa: E402

CLUSTER_ID, BOOT_ID = cluster_identity()


def validate_control(control):
    if (not isinstance(control, dict) or control.get("controller_boot_id") != BOOT_ID
            or not isinstance(control.get("state"), dict)
            or control["state"].get("controller_boot_id") != BOOT_ID):
        raise ValueError("기존 담당권 세대와 불일치: 초기화/덮어쓰기 금지")
    uuid.UUID(control["controller_boot_id"])


def binding_config(directory, source, node_id):
    private_directory(directory)
    node = json.loads((directory / "node.json").read_text())
    if node["node_id"] != node_id:
        raise ValueError("다른 노드 인증 묶음")
    if Path("/etc/machine-id").read_text().strip() != node["machine_id"]:
        raise ValueError("실제 장비 ID 불일치")
    # 기존 CA/키/계정 파일은 읽기만 하며 원본 token.txt도 교체하지 않는다.
    for name in ("client.json", "cluster.json", "ca.crt", "client.crt", "client.key", "credentials.json"):
        path = source / name
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid():
            raise ValueError("현재 계정의 일반 클라이언트 파일 필요")
    config, context = client.settings(source)
    cluster_id = json.loads((source / "cluster.json").read_text())["cluster_id"]
    if (not BOOT_ID or config["user"] != node_id or not isinstance(cluster_id, str)
            or not cluster_id.isascii() or not cluster_id.isdecimal() or not 0 < int(cluster_id) < 2**64
            or (LAYOUT == "four-pole" and cluster_id != CLUSTER_ID)):
        raise ValueError("제한 계정 또는 클러스터 ID 불일치")
    # 재기동 때 기존 바인딩을 다른 클러스터나 제어 세대로 바꾸지 않는다.
    owner_file = directory / "owner-etcd.json"
    if owner_file.exists():
        client.private(owner_file)
        previous = json.loads(owner_file.read_text())
        if previous.get("cluster_id") != cluster_id or previous.get("controller_boot_id") != BOOT_ID:
            raise ValueError("기존 연결 클러스터 ID 또는 제어 세대 불일치")
    # D는 etcd 멤버가 아닌 클라이언트다. 복구된 A/B/C 3멤버 endpoint 전체가 포함된 설정만 허용한다.
    if not isinstance(config["endpoints"], list) or not all(e in config["endpoints"] for e in ENDPOINTS):
        raise ValueError("기존 클라이언트에 A/B/C endpoint 없음")
    config = dict(config, endpoints=list(ENDPOINTS), cluster_id=cluster_id)
    client.private(source / "credentials.json")
    credentials = json.loads((source / "credentials.json").read_text())
    return config, context, credentials[node_id]


def verified_control(source, node_id, config, context, password, staging):
    from src.services.edge_shared_owner.partitioned_storage import PartitionedStore

    for endpoint in config["endpoints"]:
        try:
            # 장애 시 주소를 바꿔도 같은 클러스터인지 암호를 보내기 전에 확인한다.
            status = client.api(endpoint, context, "/v3/maintenance/status", {})
            cluster_id = config["cluster_id"]
            if status.get("header", {}).get("cluster_id") != cluster_id:
                raise ValueError("실제 etcd 클러스터 ID 불일치")
            answer = client.api(endpoint, context, "/v3/auth/authenticate", {
                "name": node_id, "password": password,
            })
            token = answer["token"]
            if not isinstance(token, str) or not 0 < len(token) <= 8192 or any(not 32 < ord(c) < 127 for c in token):
                raise ValueError("인증 토큰 형식 오류")
            save(staging, token)
            peer = EtcdTLS([endpoint], ca_file=str(source / "ca.crt"), token_file=staging,
                           cluster_id=cluster_id, timeout=5)
            peer.context = context
            store = PartitionedStore(peer, cluster_id, None, clock=time.time)
            control, revision = store.read("control")
            validate_control(control)
            return revision
        except ssl.SSLError:
            raise
        except (ConnectionError, TimeoutError, http.client.IncompleteRead):
            pass
        except OSError as error:
            if error.errno not in (errno.EHOSTUNREACH, errno.ENETUNREACH, errno.ENETDOWN, errno.EHOSTDOWN):
                raise
        # 주소별로 인증부터 다시 확인한다. 설정·토큰은 정족수 조회 성공 뒤에만 교체한다.
        staging.unlink(missing_ok=True)
    raise ConnectionError("A/B/C의 기존 etcd 담당권 원장을 조회할 수 없음")


def bind(directory, source, node_id, *, refresh=False):
    config, context, password = binding_config(directory, source, node_id)
    cluster_id = config["cluster_id"]
    with tempfile.TemporaryDirectory(dir=directory) as work:
        staging = Path(work) / "owner-token.pending"
        revision = verified_control(source, node_id, config, context, password, staging)
        owner = {
            "endpoints": config["endpoints"], "cluster_id": cluster_id,
            "controller_boot_id": BOOT_ID, "ca_file": str(source / "ca.crt"),
            "cert_file": str(source / "client.crt"), "key_file": str(source / "client.key"),
            "token_file": str(directory / "etcd.token"),
        }
        destination = directory / "owner-etcd.json"
        if refresh:
            client.private(destination)
            if json.loads(destination.read_text()) != owner:
                raise ValueError("연결 설정 변경 감지: 토큰 갱신 중단")
        else:
            if destination.exists() or (directory / "etcd.token").exists():
                raise FileExistsError("기존 연결은 refresh로 확인; 덮어쓰기 금지")
            save(destination, owner)
        os.replace(staging, directory / "etcd.token")
        print(json.dumps({"status": "ETCD_BOUND_READ_ONLY", "node_id": node_id,
                          "cluster_id": cluster_id, "controller_boot_id": BOOT_ID,
                          "control_revision": revision, "runtime_ready": False}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--node", choices=NODES, required=True)
    parser.add_argument("--client", type=Path, required=True)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    if args.client.absolute() != Path.home() / NODES[args.node]["client"]:
        raise ValueError("장비별 제한 계정 경로 불일치")
    selected = CURRENT.resolve(strict=True)
    if selected != expected_product(args.node, Path.home()):
        raise ValueError("선택된 호환 실행본 불일치")
    sys.path.insert(0, str(CURRENT / "application"))
    bind(TARGET / "nodes" / args.node, args.client.absolute(), args.node, refresh=args.refresh)


if __name__ == "__main__":
    main()
