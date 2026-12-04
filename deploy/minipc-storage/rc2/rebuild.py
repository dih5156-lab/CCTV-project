#!/usr/bin/env python3
"""RC1과 Git 제품 파일로 2026-12-04 미니PC RC2를 바이트 단위로 복원한다.

사용법: python3 -B deploy/minipc-storage/rc2/rebuild.py <RC1.tar.gz> <출력.tar.gz>
입력은 검증된 RC1 한 개이며 결과 파일의 상위 디렉터리가 있어야 한다.
"""

import argparse
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

RECIPE = Path(__file__).resolve().parent
PRODUCT = RECIPE.parent
SEED_SHA256 = "4b33aa5ed4ed352da2114237489b9def811f63ae6099573ad071206603d492e0"
RESULT_SHA256 = "20bf2423768eb52759c935ce00556b915150361e909704f35466b765e642972e"
PACKAGE = "minipc-four-pole-poc-20261204-rc2"
RELEASE = "four-pole-web-20261204-rc2"
CONSOLE_EPOCH = 1796370354
USB_EPOCH = 1796370355
OVERLAYS = (
    "archive.css", "archive_api.py", "automatic-console.mjs", "automatic-mode.mjs",
    "console-design.css", "deploy_minipc_console.py", "edge-console.mjs", "edge_gateway.py",
    "live-console.mjs", "live_streams.py", "node-status.mjs", "public-demo.html",
    "sawwave-ci.png", "tls_reverse_proxy.py",
)


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


def write_sums(path, names):
    path.write_text("".join(f"{digest(path.parent / name)}  {name}\n" for name in names))


def extract(archive, root):
    # 입력은 고정 해시 RC1 또는 이 작업 안에서 공식 생성기가 만든 파일만 허용한다.
    with tarfile.open(archive) as tar:
        for member in tar:
            name = Path(member.name)
            if name.is_absolute() or ".." in name.parts or not (member.isfile() or member.isdir()):
                raise ValueError("예상하지 않은 묶음 항목")
        tar.extractall(root)


def pack(archive, root, rows, *, console, stamp):
    # Git checkout/빌드 시각과 무관하게 당시 발행한 tar 헤더와 gzip 헤더를 복원한다.
    with archive.open("wb") as output:
        with gzip.GzipFile(archive.name, "wb", fileobj=output, mtime=stamp) as compressed:
            with tarfile.open(mode="w", fileobj=compressed) as tar:
                for name, mode, mtime in rows:
                    path = root / name
                    info = tarfile.TarInfo(name)
                    info.mode, info.mtime = int(mode, 8), mtime
                    if console:
                        if name not in {"SHA256SUMS", "release-manifest.json"}:
                            info.uname = info.gname = "root"
                    else:
                        info.uid = info.gid = 1000
                        info.uname = info.gname = "sawwave"
                    if path.is_dir():
                        info.type = tarfile.DIRTYPE
                        tar.addfile(info)
                    else:
                        info.size = path.stat().st_size
                        with path.open("rb") as src:
                            tar.addfile(info, src)


def build_console(staging, source, kit, rows, release, epoch):
    # 실제 설치기와 같은 파일 허용 목록·해시 생성기를 사용한다.
    official = staging / "official.tar.gz"
    subprocess.run([sys.executable, "-B", str(kit / "deploy_minipc_console.py"), "bundle",
                    "--source-dir", str(source), "--output", str(official), "--release-id", release],
                   check=True, stdout=subprocess.DEVNULL)
    assembled = staging / "official"
    extract(official, assembled)
    manifest_path = assembled / "release-manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["created_at_epoch"] = epoch
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    pack(kit / "console.tar.gz", assembled, rows, console=True, stamp=epoch)
    shutil.copyfile(assembled / "SHA256SUMS", kit / "live-console.sha256")


def rebuild(seed, output):
    if digest(seed) != SEED_SHA256:
        raise ValueError("RC1 입력 SHA-256 불일치")
    if output.exists():
        raise FileExistsError(output)
    meta = json.loads((RECIPE / "archive-metadata.json").read_text())
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        staging = Path(scratch)
        extract(seed, staging)
        package = staging / PACKAGE
        (staging / PACKAGE.replace("rc2", "rc1")).rename(package)
        kit = package / "kit"
        source = staging / "source"
        extract(kit / "console.tar.gz", source)
        for name in OVERLAYS:
            shutil.copyfile(PRODUCT / name, source / name)
        shutil.copyfile(PRODUCT / "setup_poc_minipc.py", package / "setup_poc_minipc.py")
        shutil.copyfile(RECIPE / "README_POC_MINIPC.ko.md", package / "README_POC_MINIPC.ko.md")
        shutil.copyfile(PRODUCT / "deploy_minipc_console.py", kit / "deploy_minipc_console.py")

        build_console(staging, source, kit, meta["console"], RELEASE, CONSOLE_EPOCH)

        prepare = kit / "prepare.py"
        old = 'RELEASE = "' + RELEASE.replace("rc2", "rc1") + '"'
        text = prepare.read_text()
        if text.count(old) != 1:
            raise ValueError("RC1 릴리스 지정 위치를 확인하세요")
        prepare.write_text(text.replace(old, f'RELEASE = "{RELEASE}"'))
        sums = kit / "SHA256SUMS"
        write_sums(sums, [line.split("  ", 1)[1] for line in sums.read_text().splitlines()])
        names = sorted(str(f.relative_to(package)) for f in package.rglob("*") if f.is_file()
                       and f.name != "USB_SHA256SUMS")
        write_sums(package / "USB_SHA256SUMS", names)
        archive = staging / (PACKAGE + ".tar.gz")
        pack(archive, staging, meta["usb"], console=False, stamp=USB_EPOCH)
        if digest(archive) != RESULT_SHA256:
            raise ValueError("재조립 파일이 출고 SHA-256과 다릅니다")
        # 검증 후에만 최종 파일을 생성하고 같은 이름의 기존 파일을 보존한다.
        os.link(archive, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rc1", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rebuild(args.rc1, args.output)
    print(f"{RESULT_SHA256}  {args.output}")
