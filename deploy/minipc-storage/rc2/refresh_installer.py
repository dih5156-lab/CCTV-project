#!/usr/bin/env python3
"""검증된 미니PC RC2.1에 현장 설치기 수정만 반영해 RC2.2를 재조립한다.

사용법: python3 -B deploy/minipc-storage/rc2/refresh_installer.py <RC2.1.tar.gz> <출력.tar.gz>
"""

import argparse
import os
import shutil
import tarfile
import tempfile
from pathlib import Path

import rebuild as rc2

SEED_DIGEST = "0005610cbfd637cd18fc80c3321301ea91443c154696633d7ca637bfb4bf9ea9"
OLD_PACKAGE = rc2.PACKAGE + ".1"
PACKAGE = rc2.PACKAGE + ".2"
EPOCH = 1796372238


def rebuild_installer(seed, output):
    if rc2.digest(seed) != SEED_DIGEST:
        raise ValueError("RC2.1 입력 SHA-256 불일치")
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        staging = Path(scratch)
        rc2.extract(seed, staging)
        package = staging / PACKAGE
        (staging / OLD_PACKAGE).rename(package)
        shutil.copyfile(rc2.PRODUCT / "setup_poc_minipc.py", package / "setup_poc_minipc.py")
        guide = package / "README_POC_MINIPC.ko.md"
        content = guide.read_text().replace(OLD_PACKAGE, PACKAGE)
        note = (
            "이 RC2.2 설치 키트에는 검증된 RC2.1 웹 릴리스가 들어 있다. "
            "기존 설치의 카메라 입력과 회전 설정을 유지하려면 해당 입력을 생략한다. "
            "카메라 입력 파일의 `rotate_180`을 생략하면 기존 회전 설정이 유지되고 빈 목록은 회전을 해제한다. "
            "기본 설치는 콘솔과 TLS를 한 번씩 재기동한다. 카메라 입력을 생략할 때 MediaMTX는 기존 가동 상태를 유지한다. "
            "`--no-systemd`를 사용하면 서비스 반영은 운영자가 직접 수행한다.\n\n"
        )
        guide.write_text(content.replace("## 1. 현장 카메라", note + "## 1. 현장 카메라", 1))
        sums = package / "USB_SHA256SUMS"
        rc2.write_sums(sums, [row.split("  ", 1)[1] for row in sums.read_text().splitlines()])
        # 웹 묶음과 kit는 그대로 두고 수정된 최상위 파일의 발행 시각만 고정한다.
        changed = {"README_POC_MINIPC.ko.md", "USB_SHA256SUMS", "setup_poc_minipc.py"}
        with tarfile.open(seed) as previous:
            rows = []
            for member in previous:
                name = member.name.replace(OLD_PACKAGE, PACKAGE, 1)
                stamp = EPOCH if str(Path(name).relative_to(PACKAGE)) in changed else member.mtime
                rows.append((name, format(member.mode, "o"), stamp))
        archive = staging / (PACKAGE + ".tar.gz")
        rc2.pack(archive, staging, rows, console=False, stamp=EPOCH)
        result = rc2.digest(archive)
        os.link(archive, output)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rc2_1", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(f"{rebuild_installer(args.rc2_1, args.output)}  {args.output}")
