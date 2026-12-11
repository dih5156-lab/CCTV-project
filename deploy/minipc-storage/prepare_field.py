"""새 Ubuntu 미니PC의 사건 수신·조회 파일과 해당 폴의 송신 목적지를 준비한다."""

import argparse
import fcntl
import hashlib
import json
import os
import pwd
import re
import secrets
import subprocess
import tarfile
import tempfile
from pathlib import Path

KIT = Path(__file__).resolve().parent
RELEASE = "four-pole-web-20261209-field"
PREVIOUS_RELEASE = "four-pole-web-20261204-rc2.1"
PREVIOUS_SUMS = "c39e8c9f863c1b8b559f74b8b2dd24fe848a9de3d70493852520c1abc5e7c5fa"
PREVIOUS_MANIFEST = "4e603d090ac13f1084a8899f7fbdca9436ee015d43f397087fb8989153b98e4f"


def verify_previous(directory):
    # 등록된 12/07 원본만 자동 전환한다. 현장 수정본과 알 수 없는 링크는 운영자 확인이 필요하다.
    for name, sha in (("SHA256SUMS", PREVIOUS_SUMS), ("release-manifest.json", PREVIOUS_MANIFEST)):
        path = directory / name
        if path.resolve() != path or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError("기존 콘솔 원본 명세 확인 필요")
    files = json.loads((directory / "release-manifest.json").read_text())["files"]
    for name in files:
        path = directory / name
        if path.resolve() != path or not path.is_file():
            raise ValueError("기존 콘솔 파일 경로 확인 필요")
    known = {*files, "SHA256SUMS", "release-manifest.json"}
    for path in directory.rglob("*"):
        if path.is_symlink():
            raise ValueError("기존 콘솔의 심볼릭 링크 확인 필요")
        if not path.is_dir() and path.relative_to(directory).as_posix() not in known:
            if path.parent != directory / "__pycache__" or path.suffix != ".pyc":
                raise ValueError("기존 콘솔의 추가 파일 확인 필요")
    subprocess.run(["sha256sum", "--check", "--status", "SHA256SUMS"], cwd=directory, check=True)



def keep_or_create(path, data):
    # 재실행 또는 중단 뒤에도 기존 설정·인증을 덮어쓰거나 절반만 쓴 파일을 노출하지 않는다.
    if path.is_symlink():
        raise ValueError(f"심볼릭 링크 확인 필요: {path}")
    if path.exists():
        if not path.is_file() or path.read_bytes() != data:
            raise ValueError(f"기존 설정과 다름: {path}")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent) as staged:
        staged.write(data)
        staged.flush()
        os.link(staged.name, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pole", choices=("a", "b", "c", "d"))
    parser.add_argument("host", help="다른 Jetson에서 접속할 이 미니PC의 유선 IPv4 또는 DNS 이름")
    parser.add_argument("--identity-file", required=True, type=Path, help="송신 Jetson의 SSH 키 경로")
    parser.add_argument("--known-hosts", required=True, type=Path, help="송신 Jetson의 호스트키 목록 경로")
    args = parser.parse_args()
    home = Path.home()
    user = pwd.getpwuid(os.getuid()).pw_name
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]*", args.host):
        parser.error("호스트 이름 또는 IPv4 확인 필요")
    for p in (home, args.identity_file, args.known_hosts):
        if not p.is_absolute() or ".." in p.parts or not re.fullmatch(r"/[A-Za-z0-9_./-]+", str(p)):
            parser.error("송수신 경로 확인 필요")
    os.umask(0o077)
    subprocess.run(["sha256sum", "--check", "--status", "SHA256SUMS"], cwd=KIT, check=True)
    storage, root = home / "CCTV-Storage", home / "CCTV-Data"
    releases, current = home / "CCTV-Console-Releases", home / "CCTV-Console-UI"
    destination = releases / "releases" / RELEASE
    # 기존 설치 업데이트는 원래 릴리스 도구의 별도 작업이다. 신규 준비가 운영 링크를 바꾸지 않게 한다.
    lock = os.open(home, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if current.exists() or current.is_symlink():
            active = current.resolve()
            if not current.is_symlink() or not active.is_dir():
                raise ValueError("기존 운영 콘솔 확인 필요")
            if active == releases / "releases" / PREVIOUS_RELEASE:
                verify_previous(active)
            elif active != destination:
                raise ValueError("기존 운영 콘솔 확인 필요")
        elif releases.exists() and any(releases.iterdir()):
            raise ValueError("기존 릴리스 디렉터리 확인 필요")
        for folder in (storage, root):
            if folder.is_symlink():
                raise ValueError(f"저장 경로 확인 필요: {folder}")
            folder.mkdir(mode=0o700, exist_ok=True)
        if root.stat().st_uid != os.getuid() or root.stat().st_mode & 0o077:
            raise ValueError("CCTV-Data 소유자·권한 확인 필요")
        # 첫 사건 수신 전에도 조회기가 빈 보관함의 공유 잠금을 열 수 있어야 한다.
        receipts = root / ".receipts"
        if receipts.is_symlink():
            raise ValueError("영수증 폴더 확인 필요")
        receipts.mkdir(mode=0o700, exist_ok=True)
        keep_or_create(root / ".archive.lock", b"")
        route = dict(origin_id="pole-" + args.pole, remote_platform="linux",
                     ssh_target=f"{user}@{args.host}", remote_root=str(root),
                     receiver_path=str(storage / "receive.py"), identity_file=str(args.identity_file),
                     known_hosts=str(args.known_hosts))
        routes = {f"{args.pole}-{i}": route for i in range(1, 5)}
        keep_or_create(storage / "camera-destinations.json",
                       (json.dumps({"camera_destinations": routes}, indent=2) + "\n").encode())
        keep_or_create(storage / "receive.py", (KIT / "receive.py").read_bytes())
        keep_or_create(storage / "prune_archive.py", (KIT / "prune_archive.py").read_bytes())
        keep_or_create(storage / "cctv-minipc-prune.service.example", (KIT / "cctv-minipc-prune.service.example").read_bytes())
        keep_or_create(storage / "cctv-minipc-prune.timer.example", (KIT / "cctv-minipc-prune.timer.example").read_bytes())
        token = storage / "reader.token"
        if token.is_symlink():
            raise ValueError("조회 토큰 경로 확인 필요")
        if not token.exists():
            keep_or_create(token, (secrets.token_hex(32) + "\n").encode())
        if not token.is_file() or token.stat().st_uid != os.getuid() or token.stat().st_mode & 0o077:
            raise ValueError("조회 토큰 소유자·권한 확인 필요")
        env = f"ARCHIVE_ROOT={root}\nARCHIVE_TOKEN_FILE={token}\nARCHIVE_PORT=8088\nARCHIVE_CONSOLE_FILE={current}/public-demo.html\n"
        keep_or_create(storage / "archive.env", env.encode())
        if not current.exists() or current.resolve() != destination:
            # 운영 링크 변경 전 번들 ID·해시 목록을 확인하고 파일 검증 및 원자적 교체는 기존 설치기에 맡긴다.
            with tarfile.open(KIT / "console.tar.gz") as bundle:
                info = json.load(bundle.extractfile("release-manifest.json"))
                if (info["release_id"] != RELEASE
                        or bundle.extractfile("SHA256SUMS").read() != (KIT / "live-console.sha256").read_bytes()):
                    raise ValueError("새 콘솔 릴리스 ID 또는 해시 목록 불일치")
            previous = releases / "previous-target.txt"
            if previous.is_symlink() or (previous.exists() and not previous.is_file()):
                raise ValueError("콘솔 복구 링크 기록 경로 확인 필요")
            subprocess.run(["python3", "-B", str(KIT / "deploy_minipc_console.py"), "install",
                            "--bundle", str(KIT / "console.tar.gz"), "--install-base", str(releases),
                            "--current-link", str(current)], check=True)
        subprocess.run(["sha256sum", "--check", "--status", str(KIT / "live-console.sha256")],
                       cwd=current, check=True)
    finally:
        os.close(lock)
    print(f"PREPARED pole-{args.pole} · 수신기·조회 API·4채널 목적지")


if __name__ == "__main__":
    main()
