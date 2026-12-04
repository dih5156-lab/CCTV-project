#!/usr/bin/env python3
"""기존 RC2에서 콘솔 4분할 복귀 수정만 적용한 RC2.1 출고 패키지를 재조립한다.

사용법: python3 -B deploy/minipc-storage/rc2/refresh_grid.py <RC2.tar.gz> <출력.tar.gz>
"""

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

import rebuild as rc2

EPOCH = 1796371360
PACKAGE = rc2.PACKAGE + ".1"
RELEASE = rc2.RELEASE + ".1"


def rebuild_rc2_1(seed, output):
    if rc2.digest(seed) != rc2.RESULT_SHA256:
        raise ValueError("RC2 입력 SHA-256 불일치")
    if output.exists():
        raise FileExistsError(output)
    metadata = json.loads((rc2.RECIPE / "archive-metadata.json").read_text())
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        staging = Path(scratch)
        rc2.extract(seed, staging)
        package = staging / PACKAGE
        (staging / rc2.PACKAGE).rename(package)
        kit = package / "kit"
        source = staging / "source"
        rc2.extract(kit / "console.tar.gz", source)
        # 운영 원본과 장비 설정을 읽지 않고 이번 버전의 제품 모듈 하나만 교체한다.
        shutil.copyfile(rc2.PRODUCT / "live-console.mjs", source / "live-console.mjs")
        for row in metadata["console"]:
            if row[0] in {"live-console.mjs", "release-manifest.json", "SHA256SUMS"}:
                row[2] = EPOCH
        rc2.build_console(staging, source, kit, metadata["console"], RELEASE, EPOCH)
        for item in (package / "README_POC_MINIPC.ko.md", kit / "prepare.py"):
            item.write_text(item.read_text().replace(rc2.PACKAGE, PACKAGE).replace(rc2.RELEASE, RELEASE))
        sums = kit / "SHA256SUMS"
        rc2.write_sums(sums, [line.split("  ", 1)[1] for line in sums.read_text().splitlines()])
        rc2.write_sums(package / "USB_SHA256SUMS", sorted(
            str(f.relative_to(package)) for f in package.rglob("*") if f.is_file() and f.name != "USB_SHA256SUMS"
        ))
        updated = {"README_POC_MINIPC.ko.md", "USB_SHA256SUMS", "kit/prepare.py", "kit/SHA256SUMS",
                   "kit/live-console.sha256", "kit/console.tar.gz"}
        for row in metadata["usb"]:
            row[0] = row[0].replace(rc2.PACKAGE, PACKAGE, 1)
            if str(Path(row[0]).relative_to(PACKAGE)) in updated:
                row[2] = EPOCH
        archive = staging / (PACKAGE + ".tar.gz")
        rc2.pack(archive, staging, metadata["usb"], console=False, stamp=EPOCH)
        digest = rc2.digest(archive)
        os.link(archive, output)
        return digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rc2", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(f"{rebuild_rc2_1(args.rc2, args.output)}  {args.output}")
