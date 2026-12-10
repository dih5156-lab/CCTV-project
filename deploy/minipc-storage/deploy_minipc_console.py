#!/usr/bin/env python3
"""미니PC 통합 관제 웹 패키지 생성·원자적 배포·백업·롤백 도구.

기존 실행 디렉터리를 백업한 뒤 심볼릭 링크를 원자적으로 교체해 무중단에 가깝게 반영하고,
문제 발생 시 직전 정상 버전으로 즉시 되돌릴 수 있게 한다.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import io
import json
import os
import shutil
import sys
import tarfile
import time
from pathlib import Path

RELEASE_FILES = (
    "receive.py",
    "archive_api.py",
    "node_status.py",
    "live_streams.py",
    "edge_gateway.py",
    "tls_reverse_proxy.py",
    "deploy_minipc_console.py",
    "public-demo.html",
    "archive.html",
    "archive.css",
    "archive.js",
    "node-status.mjs",
    "live-console.mjs",
    "edge-console.mjs",
    "automatic-console.mjs",
    "automatic-mode.mjs",
    "favicon.svg",
    "sawwave-ci.png",
    "cctv-minipc-console.service",
    "cctv-minipc-tls-proxy.service",
    "cctv-minipc-mediamtx.service",
    "nginx-minipc-console.conf.example",
    "mediamtx-minipc-4ch.yml.example",
    "archive.env.example",
    "nodes-config.example.json",
    "live-config.example.json",
    "edge-gateway-config.example.json",
    "CONSOLE_README.ko.md",
)
DESIGN_FILES = ("console-design.css", "fonts/PretendardVariable.woff2", "fonts/OFL.txt")
SENSOR_FILES = (
    "sensor_readings.py",
    "sensor_mqtt_bridge.py",
    "cctv-minipc-sensor-mqtt.service",
    "sensor-mqtt.env.example",
    "tlv/__init__.py",
    "tlv/parser.py",
    "tlv/transformer_v0.py",
    "tlv/transformer_v1.py",
    "vendor/paho_mqtt-2.1.0-py3-none-any.whl",
)
RELEASE_FILES += DESIGN_FILES + SENSOR_FILES


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def create_bundle(source_dir: Path, output_tar: Path, release_id: str) -> dict[str, object]:
    # 배포에 필요한 정적 자산·API·서비스 템플릿이 누락되지 않았는지 먼저 검증한다.
    missing = [name for name in RELEASE_FILES if not (source_dir / name).is_file()]
    if missing:
        raise ValueError(f"missing release files: {', '.join(missing)}")

    checksums: dict[str, str] = {}
    for name in RELEASE_FILES:
        checksums[name] = sha256_file(source_dir / name)

    sums_text = "".join(f"{digest}  {name}\n" for name, digest in sorted(checksums.items()))
    manifest = {
        "release_id": release_id,
        "created_at_epoch": int(time.time()),
        "files": checksums,
    }
    manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    sums_bytes = sums_text.encode("utf-8")

    output_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output_tar, "w:gz") as tar:
        for name in RELEASE_FILES:
            file_path = source_dir / name
            info = tar.gettarinfo(str(file_path), arcname=name)
            info.uid = 0
            info.gid = 0
            info.uname = "root"
            info.gname = "root"
            with file_path.open("rb") as handle:
                tar.addfile(info, handle)
        for meta_name, payload in (("SHA256SUMS", sums_bytes), ("release-manifest.json", manifest_bytes)):
            info = tarfile.TarInfo(name=meta_name)
            info.size = len(payload)
            info.mode = 0o644
            info.mtime = manifest["created_at_epoch"]
            tar.addfile(info, io.BytesIO(payload))
    return manifest


def _safe_extract_verified(bundle_path: Path, staging_dir: Path) -> dict[str, object]:
    # 경로 이탈(tar slip)과 손상된 파일을 막기 위해 일반 파일만 추출 후 SHA-256을 대조한다.
    with tarfile.open(bundle_path, "r:gz") as tar:
        names = tar.getnames()
        # 구버전과 새 버전 모두 정확한 목록만 허용한다. 글꼴·센서 모듈 때문에 임의 하위 경로를 열지 않는다.
        files = RELEASE_FILES
        if not set(names).intersection(DESIGN_FILES):
            files = tuple(name for name in files if name not in DESIGN_FILES)
        if not set(names).intersection(SENSOR_FILES):
            files = tuple(name for name in files if name not in SENSOR_FILES)
        # 이전 정식 릴리스에는 회사 CI가 없다.
        if "sawwave-ci.png" not in names:
            files = tuple(name for name in files if name != "sawwave-ci.png")
        if len(names) != len(set(names)) or set(names) != {*files, "SHA256SUMS", "release-manifest.json"}:
            raise ValueError("릴리스 파일 목록 불일치")
        if not all(member.isfile() for member in tar.getmembers()):
            raise ValueError("일반 파일만 설치할 수 있습니다")
        tar.extractall(staging_dir)

    sums_file = staging_dir / "SHA256SUMS"
    manifest_file = staging_dir / "release-manifest.json"
    if not sums_file.is_file() or not manifest_file.is_file():
        raise ValueError("bundle missing SHA256SUMS or release-manifest.json")

    expected: dict[str, str] = {}
    for line in sums_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split("  ", 1)
        expected[name] = digest

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    if set(expected) != set(files) or expected != manifest.get("files"):
        raise ValueError("릴리스 해시 목록 불일치")
    for name in files:
        extracted = staging_dir / name
        if not extracted.is_file():
            raise ValueError(f"bundle missing required file: {name}")
        if name not in expected or sha256_file(extracted) != expected[name]:
            raise ValueError(f"checksum mismatch for {name}")

    return manifest


def _atomic_symlink(target_dir: Path, link_path: Path) -> None:
    link_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_link = link_path.parent / f".{link_path.name}.tmp.{os.getpid()}"
    if tmp_link.exists() or tmp_link.is_symlink():
        tmp_link.unlink()
    tmp_link.symlink_to(target_dir)
    os.replace(tmp_link, link_path)


def install_bundle(bundle_path: Path, install_base: Path, current_link: Path) -> dict[str, str]:
    releases_dir = install_base / "releases"
    releases_dir.mkdir(parents=True, exist_ok=True)
    staging_dir = releases_dir / f".staging-{os.getpid()}-{int(time.time())}"
    staging_dir.mkdir(parents=True, exist_ok=False)
    try:
        manifest = _safe_extract_verified(bundle_path, staging_dir)
        release_id = str(manifest.get("release_id") or f"rel-{int(time.time())}")
        safe_id = "".join(ch for ch in release_id if ch.isalnum() or ch in ("-", "_", "."))
        if not safe_id or safe_id != release_id or safe_id.startswith("."):
            raise ValueError("invalid release_id")
        release_dir = releases_dir / safe_id
        if release_dir.exists() or release_dir.is_symlink():
            # 기존 버전을 보존한다. 같은 묶음을 다시 설치할 때만 기존 파일을 재사용한다.
            if release_dir.is_symlink() or not release_dir.is_dir() or any(
                not (release_dir / p).is_file() or sha256_file(release_dir / p) != sha256_file(staging_dir / p)
                for p in (*manifest["files"], "SHA256SUMS", "release-manifest.json")
            ):
                raise ValueError("기존 릴리스와 충돌합니다. 새 버전 번호가 필요합니다")
            shutil.rmtree(staging_dir)
        else:
            os.replace(staging_dir, release_dir)
    except Exception:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    previous_target: Path | None = None
    if current_link.is_symlink():
        resolved = current_link.resolve(strict=False)
        if resolved != release_dir and resolved.is_dir():
            previous_target = resolved
    elif current_link.exists():
        if not current_link.is_dir():
            raise ValueError(f"current_link exists and is neither directory nor symlink: {current_link}")
        # 기존 수동 배포 폴더가 있으면 삭제하지 않고 백업 릴리스로 보존한다.
        backup_dir = releases_dir / f"backup-{time.strftime('%Y%m%d-%H%M%S')}"
        suffix = 1
        while backup_dir.exists():
            backup_dir = releases_dir / f"backup-{time.strftime('%Y%m%d-%H%M%S')}-{suffix}"
            suffix += 1
        shutil.move(str(current_link), str(backup_dir))
        previous_target = backup_dir

    if previous_target is not None:
        (install_base / "previous-target.txt").write_text(f"{previous_target}\n", encoding="utf-8")

    _atomic_symlink(release_dir, current_link)
    return {
        "release_id": safe_id,
        "release_dir": str(release_dir),
        "current_link": str(current_link),
        "previous_target": str(previous_target) if previous_target else "",
    }


def rollback_release(install_base: Path, current_link: Path) -> dict[str, str]:
    prev_record = install_base / "previous-target.txt"
    if not prev_record.is_file():
        raise ValueError("no previous-target.txt found for rollback")
    prev_dir = Path(prev_record.read_text(encoding="utf-8").strip())
    if not prev_dir.is_dir() or not (prev_dir / "archive_api.py").is_file():
        raise ValueError(f"invalid rollback target: {prev_dir}")

    current_resolved = current_link.resolve(strict=False) if current_link.is_symlink() else None
    _atomic_symlink(prev_dir, current_link)
    if current_resolved and current_resolved != prev_dir and current_resolved.is_dir():
        prev_record.write_text(f"{current_resolved}\n", encoding="utf-8")
    return {
        "restored_dir": str(prev_dir),
        "current_link": str(current_link),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bundle, install, or rollback CCTV MiniPC Console")
    sub = parser.add_subparsers(dest="command", required=True)

    p_bundle = sub.add_parser("bundle")
    p_bundle.add_argument("--source-dir", default=str(Path(__file__).resolve().parent))
    p_bundle.add_argument("--output", required=True)
    p_bundle.add_argument("--release-id", default=time.strftime("console-%Y%m%d-%H%M%S"))

    p_install = sub.add_parser("install")
    p_install.add_argument("--bundle", required=True)
    p_install.add_argument("--install-base", required=True)
    p_install.add_argument("--current-link", required=True)

    p_rollback = sub.add_parser("rollback")
    p_rollback.add_argument("--install-base", required=True)
    p_rollback.add_argument("--current-link", required=True)

    args = parser.parse_args(argv)
    try:
        if args.command == "bundle":
            result = create_bundle(Path(args.source_dir).resolve(), Path(args.output).resolve(), args.release_id)
        else:
            base = Path(args.install_base).resolve()
            base.mkdir(parents=True, exist_ok=True)
            # 동시 업데이트와 복구가 직전 버전 기록을 교차 갱신하지 않게 한다.
            with (base / ".deploy.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if args.command == "install":
                    result = install_bundle(Path(args.bundle).resolve(), base, Path(args.current_link))
                else:
                    result = rollback_release(base, Path(args.current_link))
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
