"""상호 TLS·토큰 초기화 및 다수결 저장소의 원자 예약만 검증한다."""

import argparse
import base64
import http.client
import json
import os
import re
import ssl
import stat
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from urllib.parse import urlsplit

from etcd_transport import EtcdTLS
from node import save


def private(path):
    info = path.lstat()
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_uid != os.geteuid()
        or info.st_mode & 0o077
    ):
        raise ValueError("현재 사용자 소유의 0600 일반 파일 필요")


def settings(root):
    config = json.loads((root / "client.json").read_text())
    if (
        len(config["endpoints"]) != 3
        or len(set(config["endpoints"])) != 3
        or config["member_names"] != ["jetson-a", "jetson-b", "jetson-c"]
    ):
        raise ValueError("세 멤버 설정 오류")
    for endpoint in config["endpoints"]:
        url = urlsplit(endpoint)
        if (
            url.scheme != "https"
            or not url.hostname
            or url.port != 12379
            or url.username
            or url.password
            or url.path
            or url.query
            or url.fragment
        ):
            raise ValueError("명시된 HTTPS origin 필요")
    private(root / "client.key")
    context = ssl.create_default_context(cafile=str(root / "ca.crt"))
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_cert_chain(str(root / "client.crt"), str(root / "client.key"))
    return config, context


def api(endpoint, context, route, payload, token=None):
    url = urlsplit(endpoint)
    connection = http.client.HTTPSConnection(
        url.hostname, url.port, context=context, timeout=5
    )
    try:
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = token
        connection.request("POST", route, json.dumps(payload), headers)
        response = connection.getresponse()
        raw = response.read(1048577)
        if (
            b"CommonName of client sending a request against gateway" in raw
            and response.status == 400
        ):
            raise ValueError(
                "HTTP400: gateway 클라이언트 인증서의 CN을 제거해야 합니다"
            )
        # 기동 검증만 다른 멤버를 선택할 수 있도록 일시 불가 응답을 구별한다.
        if response.status in (502, 503, 504) and route in ("/v3/maintenance/status", "/v3/auth/authenticate"):
            raise ConnectionError(f"etcd 일시 불가 HTTP{response.status}")
        if response.status != 200 or len(raw) > 1048576:
            raise ValueError(f"API 거절: {route} HTTP{response.status}")
        return json.loads(raw)
    finally:
        connection.close()


def b64(value):
    return base64.b64encode(value.encode()).decode()


def login(root, endpoint, config, context):
    private(root / "credentials.json")
    credentials = json.loads((root / "credentials.json").read_text())
    result = api(
        endpoint,
        context,
        "/v3/auth/authenticate",
        dict(name=config["user"], password=credentials[config["user"]]),
    )
    token = result["token"]
    if not token or any(ord(c) <= 32 or ord(c) >= 127 for c in token):
        raise ValueError("토큰 형식 오류")
    temp = root / "token.tmp"
    temp.write_text(token)
    temp.chmod(0o600)
    temp.replace(root / "token.txt")
    return token


def initialize(root):
    config, context = settings(root)
    if config["user"] != "root" or (root / "initialize.started.json").exists():
        raise ValueError("관리묶음 최초 1회만 가능: 실패 시 원인 검토 후 복구")
    private(root / "credentials.json")
    credentials = json.loads((root / "credentials.json").read_text())
    clusters = set()
    for endpoint in config["endpoints"]:
        status = api(endpoint, context, "/v3/kv/range", dict(key=b64("/smartpole/")))
        clusters.add(status["header"]["cluster_id"])
    if len(clusters) != 1:
        raise ValueError("서로 다른 클러스터: 초기화 거부")
    endpoint = config["endpoints"][0]
    members = api(endpoint, context, "/v3/cluster/member/list", {})["members"]
    actual = {member["name"]: member.get("clientURLs") for member in members}
    expected = {
        name: [url] for name, url in zip(config["member_names"], config["endpoints"])
    }
    if actual != expected or any(member.get("isLearner", False) for member in members):
        raise ValueError("실제 멤버/주소 불일치")
    save(root / "initialize.started.json", dict(cluster_id=next(iter(clusters))))
    api(
        endpoint,
        context,
        "/v3/auth/user/add",
        dict(name="root", password=credentials["root"]),
    )
    api(endpoint, context, "/v3/auth/user/grant", dict(user="root", role="root"))
    api(endpoint, context, "/v3/auth/role/add", dict(name="video_reservation"))
    api(
        endpoint,
        context,
        "/v3/auth/role/grant",
        dict(
            name="video_reservation",
            perm=dict(
                permType="READWRITE",
                key=b64("/smartpole/"),
                range_end=b64("/smartpole0"),
            ),
        ),
    )
    for user in ("jetson-a", "jetson-b", "jetson-c", "jetson-d"):
        api(
            endpoint,
            context,
            "/v3/auth/user/add",
            dict(name=user, password=credentials[user]),
        )
        api(
            endpoint,
            context,
            "/v3/auth/user/grant",
            dict(user=user, role="video_reservation"),
        )
    api(endpoint, context, "/v3/auth/enable", {})
    complete_initialize(root)


def complete_initialize(root):
    # 인증서 교정 후 사용자 재생성 없이 기존 cluster와 권한을 읽어 초기화를 마감한다.
    config, context = settings(root)
    if config["user"] != "root" or (root / "cluster.json").exists():
        raise ValueError("관리묶음의 미완료 초기화에만 사용 가능")
    expected_cluster = json.loads((root / "initialize.started.json").read_text())[
        "cluster_id"
    ]
    endpoint = config["endpoints"][0]
    token = login(root, endpoint, config, context)
    for url in config["endpoints"]:
        response = api(
            url, context, "/v3/kv/range", dict(key=b64("/smartpole/")), token
        )
        if response["header"]["cluster_id"] != expected_cluster:
            raise ValueError("초기화 후 cluster 변경")
    members = api(endpoint, context, "/v3/cluster/member/list", {}, token)["members"]
    expected = {
        name: [url] for name, url in zip(config["member_names"], config["endpoints"])
    }
    if {item["name"]: item.get("clientURLs") for item in members} != expected or any(
        item.get("isLearner", False) for item in members
    ):
        raise ValueError("마감 시 실제 멤버/주소 불일치")
    for user in ("root", "jetson-a", "jetson-b", "jetson-c", "jetson-d"):
        roles = api(endpoint, context, "/v3/auth/user/get", {"name": user}, token)[
            "roles"
        ]
        if set(roles) != {"root" if user == "root" else "video_reservation"}:
            raise ValueError("기존 사용자 역할 불일치")
    permission = api(
        endpoint, context, "/v3/auth/role/get", {"role": "video_reservation"}, token
    )["perm"]
    if permission != [
        dict(permType="READWRITE", key=b64("/smartpole/"), range_end=b64("/smartpole0"))
    ]:
        raise ValueError("기존 예약 범위 권한 불일치")
    save(
        root / "cluster.json",
        dict(cluster_id=expected_cluster, cluster_token=config["cluster_token"]),
    )
    print(
        "AUTH_READY: cluster.json만 네 클라이언트 묶음에 전달하세요. 실제 예약/장애 검증은 별도입니다."
    )


def transport(root, endpoint, config, context):
    pin = json.loads((root / "cluster.json").read_text())
    if pin["cluster_token"] != config["cluster_token"]:
        raise ValueError("다른 생성 묶음의 cluster pin 거부")
    peer = EtcdTLS(
        [endpoint],
        ca_file=str(root / "ca.crt"),
        token_file=root / "token.txt",
        cluster_id=pin["cluster_id"],
    )
    # 기존 토큰/cluster/재전송 검증은 그대로 쓰고 상호 TLS만 추가한다.
    peer.context = context
    return peer


def check(root, label, unavailable=None, previous=None):
    if not re.fullmatch("[a-z0-9-]{1,40}", label):
        raise ValueError("검증 이름 오류")
    config, context = settings(root)
    if config["user"] == "root":
        raise ValueError("검증은 제한된 노드 클라이언트로 실행")
    if unavailable not in (None, *config["member_names"]):
        raise ValueError("장애 멤버 이름 오류")
    if previous is not None and not re.fullmatch("[a-z0-9-]{1,40}", previous):
        raise ValueError("이전 검증 이름 오류")
    checks = root / "checks"
    checks.mkdir(mode=0o700, exist_ok=True)
    evidence = checks / (label + ".json")
    with evidence.open("x") as stream:
        json.dump(dict(status="STARTED", label=label), stream)
    try:
        online = [
            url
            for name, url in zip(config["member_names"], config["endpoints"])
            if name != unavailable
        ]
        login(root, online[0], config, context)
        for name, url in zip(config["member_names"], config["endpoints"]):
            try:
                transport(root, url, config, context).request(
                    "POST", "/v3/kv/range", dict(key=b64("/smartpole/"))
                )
            except ssl.SSLError:
                raise
            except OSError:
                if name != unavailable:
                    raise
            else:
                if name == unavailable:
                    raise ValueError("장애 대상이 아직 응답함")
        # 재합류 검증은 새 쓰기뿐 아니라 장애 전 성공 키가 남아 있는지도 확인한다.
        if previous is not None:
            prior = json.loads((checks / (previous + ".json")).read_text())
            if prior.get("status") != "PASS":
                raise ValueError("이전 성공 증거 필요")
            for url in online:
                _, reply = transport(root, url, config, context).request(
                    "POST", "/v3/kv/range", dict(key=prior["key"])
                )
                if (
                    len(reply.get("kvs", [])) != 1
                    or reply["kvs"][0]["value"] != prior["value"]
                ):
                    raise ValueError("이전 성공 키 유실/불일치")
        key = b64("/smartpole/cluster-check/" + uuid.uuid4().hex)
        barrier = Barrier(2)

        def attempt(index):
            peer = transport(root, online[index], config, context)
            barrier.wait(timeout=5)
            _, reply = peer.request(
                "POST",
                "/v3/kv/txn",
                dict(
                    compare=[
                        dict(key=key, target="VERSION", result="EQUAL", version="0")
                    ],
                    success=[dict(request_put=dict(key=key, value=b64(str(index))))],
                    failure=[],
                ),
            )
            return index, reply.get("succeeded", False)

        with ThreadPoolExecutor(max_workers=2) as pool:
            outcomes = list(pool.map(attempt, [0, 1]))
        winners = [index for index, success in outcomes if success is True]
        if len(winners) != 1:
            raise ValueError("원자 예약 단일 성공 불일치")
        for url in online:
            _, reply = transport(root, url, config, context).request(
                "POST", "/v3/kv/range", dict(key=key)
            )
            if len(reply.get("kvs", [])) != 1 or reply["kvs"][0]["value"] != b64(
                str(winners[0])
            ):
                raise ValueError("멤버 간 저장 값 불일치")
        result = dict(
            status="PASS",
            label=label,
            unavailable=unavailable,
            online=online,
            outcomes=outcomes,
            key=key,
            value=b64(str(winners[0])),
            previous=previous,
            scope="etcd quorum/CAS only; no video or owner policy",
        )
        save(evidence, result)
        print(json.dumps(result))
    except Exception as error:
        save(
            evidence, dict(status="FAIL", label=label, error_type=type(error).__name__)
        )
        raise


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=["initialize", "complete-initialize", "check"]
    )
    parser.add_argument("--label", default="baseline")
    parser.add_argument("--previous")
    parser.add_argument("--unavailable", choices=["jetson-a", "jetson-b", "jetson-c"])
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    if args.action == "initialize":
        initialize(root)
    elif args.action == "complete-initialize":
        complete_initialize(root)
    else:
        check(root, args.label, args.unavailable, args.previous)


if __name__ == "__main__":
    main()
