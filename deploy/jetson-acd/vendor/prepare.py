"""확인된 세 장비의 식별 정보로 독립된 현장용 클러스터 묶음을 생성한다."""

import argparse
import ipaddress
import json
import os
import secrets
import shutil
import uuid
from pathlib import Path

from node import run, save

ROOT = Path(__file__).resolve().parent


def validate(config):
    if set(config) != {"jetson-a", "jetson-b", "jetson-c"}:
        raise ValueError("정확히 A/B/C 세 멤버 필요")
    ips = set()
    machines = set()
    for name, item in config.items():
        address = ipaddress.IPv4Address(item["ip"])
        identity = item["machine_id"]
        if (
            not address.is_private
            or address.is_loopback
            or address.is_unspecified
            or address.is_link_local
            or item.get("architecture") != "aarch64"
            or item.get("node") != name
            or item.get("confirmed") is not True
            or str(address) not in item["addresses"]
            or not isinstance(identity, str)
            or len(identity) != 32
            or any(c not in "0123456789abcdef" for c in identity)
            or identity in machines
            or str(address) in ips
        ):
            raise ValueError("미확인/중복/잘못된 장비 설정")
        machines.add(identity)
        ips.add(str(address))
    return config


def issue(ca, destination, cn, ip=None):
    destination.mkdir(mode=0o700, parents=True, exist_ok=True)
    key, request, cert = (
        destination / name for name in ("key.pem", "request.pem", "cert.pem")
    )
    run(
        "openssl",
        "req",
        "-new",
        "-newkey",
        "rsa:2048",
        "-nodes",
        "-subj",
        # HTTP gateway는 인증 활성화 후 CN이 있는 클라이언트 인증서를 거절한다.
        ("/CN=" if ip else "/O=") + cn,
        "-keyout",
        str(key),
        "-out",
        str(request),
    )
    extension = destination / "extensions.txt"
    extension.write_text(
        "basicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature,keyEncipherment\n"
        + "extendedKeyUsage="
        + ("serverAuth,clientAuth" if ip else "clientAuth")
        + "\n"
        + (f"subjectAltName=IP:{ip},IP:127.0.0.1,DNS:localhost\n" if ip else "")
    )
    run(
        "openssl",
        "x509",
        "-req",
        "-in",
        str(request),
        "-CA",
        str(ca / "ca.crt"),
        "-CAkey",
        str(ca / "ca.key"),
        "-set_serial",
        str(secrets.randbits(128) or 1),
        "-days",
        "90",
        "-sha256",
        "-extfile",
        str(extension),
        "-out",
        str(cert),
    )
    request.unlink()
    extension.unlink()
    return cert, key


def generate(config, output, *, field=False):
    validate(config)
    config = {name: config[name] for name in ("jetson-a", "jetson-b", "jetson-c")}
    output.mkdir(mode=0o700, exist_ok=False)
    ca = output / "private-ca"
    ca.mkdir(mode=0o700)
    run(
        "openssl",
        "req",
        "-x509",
        "-newkey",
        "rsa:2048",
        "-nodes",
        "-days",
        "90",
        "-subj",
        "/CN=Smartpole POC reservation CA",
        "-addext",
        "basicConstraints=critical,CA:TRUE",
        "-addext",
        "keyUsage=critical,keyCertSign,cRLSign",
        "-keyout",
        str(ca / "ca.key"),
        "-out",
        str(ca / "ca.crt"),
    )
    token = "smartpole-" + uuid.uuid4().hex
    endpoints = [f"https://{item['ip']}:12379" for item in config.values()]
    initial = ",".join(
        f"{name}=https://{item['ip']}:12380" for name, item in config.items()
    )
    credentials = {
        name: secrets.token_urlsafe(32)
        for name in ("root", "jetson-a", "jetson-b", "jetson-c", "jetson-d")
    }
    for name, item in config.items():
        bundle = output / (name + "-member")
        bundle.mkdir(mode=0o700)
        shutil.copy2(ROOT / "node.py", bundle / "node.py")
        cert, key = issue(ca, bundle / "tls", "etcd-peer", item["ip"])
        cert.rename(bundle / "tls/member.crt")
        key.rename(bundle / "tls/member.key")
        shutil.copy2(ca / "ca.crt", bundle / "tls/ca.crt")
        save(
            bundle / "node.json",
            dict(
                node=name,
                ip=item["ip"],
                machine_id=item["machine_id"],
                container="smartpole-etcd-" + name,
                cluster_token=token,
                initial_cluster=initial,
                **({"field_install": True} if field else {}),
            ),
        )
    # 노드별 개인키만 전달하고 CA 개인키와 전체 암호 목록은 배포하지 않는다.
    for name in ("admin", "jetson-a", "jetson-b", "jetson-c", "jetson-d"):
        bundle = output / (name + "-client")
        cert, key = issue(ca, bundle, "root" if name == "admin" else name)
        cert.rename(bundle / "client.crt")
        key.rename(bundle / "client.key")
        shutil.copy2(ca / "ca.crt", bundle / "ca.crt")
        for filename in ("client.py", "etcd_transport.py", "node.py"):
            shutil.copy2(ROOT / filename, bundle / filename)
        save(
            bundle / "client.json",
            dict(
                endpoints=endpoints,
                user="root" if name == "admin" else name,
                cluster_token=token,
                member_names=list(config),
            ),
        )
        save(
            bundle / "credentials.json",
            credentials if name == "admin" else {name: credentials[name]},
        )
    save(
        output / "manifest.json",
        dict(
            cluster_token=token,
            endpoints=endpoints,
            members=config,
            native_verified=False,
        ),
    )
    print("PREPARED: 비밀 포함 폴더입니다. 노드별 묶음만 SCP로 전달하세요.")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--field", action="store_true", help="현장 8 GiB 클러스터 구성")
    args = parser.parse_args()
    generate(json.loads(args.config.read_text()), args.output.resolve(), field=args.field)


if __name__ == "__main__":
    main()
