#!/usr/bin/env python3
"""현장 4폴 미니PC(sawwaveminpc1~4) 원클릭 통합 설치 스크립트.

기존 prepare.py(수신기·30일 정리기·웹 콘솔·토큰·경로표)에 더해
IP-SAN TLS 인증서, 로컬 MediaMTX(amd64), 현장 단독 관제 console.env,
systemd --user 서비스 3종 및 30일 정리 타이머를 명령 1줄로 일괄 구성한다.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import pwd
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

POLE_TO_NODE = {"a": "jetson-a", "b": "jetson-b", "c": "jetson-c", "d": "jetson-d"}
CAM_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


def _validate_private_ipv4(raw: str, label: str) -> str:
    try:
        addr = ipaddress.IPv4Address(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{label} IPv4 형식 오류: {raw}") from exc
    if not addr.is_private or addr.is_loopback or addr.is_unspecified or addr.is_link_local:
        raise ValueError(f"{label}은(는) 사설 IPv4 주소여야 합니다: {raw}")
    return str(addr)


def _validate_cidrs(raw: str | None) -> str:
    if not raw:
        return ""
    cleaned = []
    for item in raw.split(","):
        text = item.strip()
        if not text:
            continue
        net = ipaddress.ip_network(text, strict=False)
        cleaned.append(str(net))
    return ",".join(cleaned)


def _write_private(path: Path, text: str, mode: int = 0o600) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _ensure_tls_cert(cert_file: Path, key_file: Path, minipc_ip: str) -> bool:
    """현장 미니PC IP가 SAN에 포함된 자체 TLS 인증서를 생성한다(이미 일치하면 재사용)."""
    if cert_file.is_file() and key_file.is_file():
        probe = subprocess.run(
            ["openssl", "x509", "-in", str(cert_file), "-noout", "-ext", "subjectAltName"],
            capture_output=True,
            text=True,
        )
        if probe.returncode == 0 and f"IP Address:{minipc_ip}" in probe.stdout:
            return False

    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-sha256",
            "-days",
            "825",
            "-subj",
            f"/CN=cctv-minipc-{minipc_ip}",
            "-addext",
            f"subjectAltName=IP:{minipc_ip},IP:127.0.0.1,DNS:localhost",
            "-keyout",
            str(key_file),
            "-out",
            str(cert_file),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    os.chmod(key_file, 0o600)
    os.chmod(cert_file, 0o600)
    return True


def _render_mediamtx_yml(pole: str, minipc_ip: str, webrtc_port: int, rtsp_urls: dict[str, str]) -> str:
    """폴 4채널 로컬 WebRTC(WHEP) 중계용 mediamtx.yml 본문을 생성한다."""
    lines = [
        "# 현장 미니PC 로컬 4채널 WebRTC 중계 설정 (권한 0600)",
        "logLevel: warn",
        "logDestinations: [stdout]",
        "udpMaxPayloadSize: 1472",
        "",
        "rtsp: yes",
        "rtspAddress: 127.0.0.1:8554",
        "rtspTransports: [tcp]",
        "hls: no",
        "rtmp: no",
        "srt: no",
        "api: no",
        "",
        "webrtc: yes",
        f"webrtcAddress: 127.0.0.1:{webrtc_port}",
        "webrtcAllowOrigin: '*'",
        "webrtcLocalUDPAddress: :8189",
        "webrtcLocalTCPAddress: :8189",
        f"webrtcAdditionalHosts: [{minipc_ip}]",
        "",
        "pathDefaults:",
        "  rtspTransport: tcp",
        "  sourceOnDemand: yes",
        "  sourceOnDemandStartTimeout: 10s",
        "  sourceOnDemandCloseAfter: 10s",
        "",
        "paths:",
    ]
    for idx in range(1, 5):
        cam_id = f"{pole}-{idx}"
        src = rtsp_urls.get(cam_id, f"rtsp://USER:PASS@<CAMERA_{idx}_IP>:554/stream1")
        lines.append(f"  {cam_id}:")
        lines.append(f"    source: {json.dumps(src, ensure_ascii=False)}")
        grid_id = f"{cam_id}-grid"
        if grid_id in rtsp_urls:
            lines.extend([f"  {grid_id}:", f"    source: {json.dumps(rtsp_urls[grid_id], ensure_ascii=False)}"])
    return "\n".join(lines) + "\n"


def _parse_rtsp_args(raw_list: list[str] | None, pole: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    valid_cams = {f"{pole}-{i}" for i in range(1, 5)}
    for item in raw_list or []:
        if "=" not in item:
            raise ValueError("--rtsp-url은 <카메라ID>=rtsp://... 형식이어야 합니다")
        cam_id, url = item.split("=", 1)
        cam_id, url = cam_id.strip(), url.strip()
        if cam_id not in valid_cams:
            raise ValueError(f"폴 {pole} 카메라 ID가 아닙니다")
        try:
            parts = urlsplit(url)
            valid = parts.scheme in ("rtsp", "rtsps") and parts.hostname and parts.port != 0
        except ValueError:
            valid = False
        if not valid or any(ord(c) < 33 or c.isspace() for c in url):
            raise ValueError(f"올바른 RTSP URL이 아닙니다: {cam_id}")
        parsed[cam_id] = url
    return parsed


def _read_private_json(path: Path):
    """권한과 형식을 검사하되, 오류에는 비공개 설정값을 포함하지 않는다."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, encoding="utf-8") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("카메라 입력은 설치 계정 소유의 비공개 일반 파일이어야 합니다 (0600)")
        try:
            return json.load(stream)
        except (UnicodeError, json.JSONDecodeError):
            raise ValueError("비공개 설정은 올바른 UTF-8 JSON이어야 합니다") from None


def _read_camera_inputs(path: Path, pole: str) -> tuple[dict[str, str], list[str]]:
    """장비 계정 전용 파일에서만 카메라 4대의 주소와 설치 방향을 읽는다."""
    config = _read_private_json(path)
    if not isinstance(config, dict) or set(config) - {"sources", "grid_sources", "rotate_180"}:
        raise ValueError("카메라 입력의 키를 확인하세요: sources, grid_sources, rotate_180")
    cameras = {f"{pole}-{index}" for index in range(1, 5)}
    sources = config.get("sources")
    if not isinstance(sources, dict) or set(sources) != cameras or not all(isinstance(v, str) for v in sources.values()):
        raise ValueError(f"폴 {pole}의 카메라 4대 주소가 모두 필요합니다")
    grids = config.get("grid_sources", {})
    if not isinstance(grids, dict) or not grids.keys() <= cameras or not all(isinstance(v, str) for v in grids.values()):
        raise ValueError("grid_sources에는 이 폴의 카메라 ID와 4분할 전용 주소가 필요합니다")
    rotate = config.get("rotate_180", [])
    if not isinstance(rotate, list) or any(not isinstance(k, str) or k not in cameras for k in rotate):
        raise ValueError("rotate_180에는 이 폴의 카메라 ID 목록이 필요합니다")
    urls = _parse_rtsp_args([f"{key}={value}" for key, value in sources.items()], pole)
    grid_urls = _parse_rtsp_args([f"{key}={value}" for key, value in grids.items()], pole)
    urls.update({f"{key}-grid": value for key, value in grid_urls.items()})
    # 같은 센서의 상세·4분할 영상은 설치 방향이 같으므로 두 실제 플레이어에 함께 적용한다.
    return urls, sorted(set(rotate) | {f"{key}-grid" for key in rotate if key in grids})


def setup_minipc(
    *,
    bundle_root: Path,
    pole: str,
    minipc_ip: str,
    jetson_ip: str,
    identity_file: Path,
    known_hosts: Path,
    https_port: int = 8443,
    archive_port: int = 8090,
    webrtc_port: int = 18889,
    auto_session_cidr: str | None = None,
    operator_auto_cidr: str | None = None,
    jetson_ca: Path | None = None,
    jetson_reader_token: Path | None = None,
    jetson_auto_token: Path | None = None,
    rtsp_urls: dict[str, str] | None = None,
    camera_inputs: Path | None = None,
    apply_systemd: bool = True,
) -> dict[str, object]:
    """단일 현장 미니PC의 저장소·콘솔·TLS·MediaMTX·30일 정리 타이머를 일괄 구성한다."""
    if pole not in POLE_TO_NODE:
        raise ValueError("pole은 a, b, c, d 중 하나여야 합니다")
    minipc_ip = _validate_private_ipv4(minipc_ip, "minipc-ip")
    jetson_ip = _validate_private_ipv4(jetson_ip, "jetson-ip")
    if not (1024 <= https_port <= 65535 and 1024 <= archive_port <= 65535 and 1024 <= webrtc_port <= 65535):
        raise ValueError("포트 번호는 1024~65535 범위여야 합니다")
    if len({https_port, archive_port, webrtc_port}) != 3:
        raise ValueError("HTTPS·콘솔·WebRTC 포트는 서로 달라야 합니다")

    auto_cidrs = _validate_cidrs(auto_session_cidr)
    op_cidrs = _validate_cidrs(operator_auto_cidr)
    rtsp_map = dict(rtsp_urls or {})
    rotated = None
    if camera_inputs is not None:
        if rtsp_map:
            raise ValueError("--camera-inputs와 --rtsp-url은 함께 사용할 수 없습니다")
        rtsp_map, rotated = _read_camera_inputs(camera_inputs, pole)

    mediamtx_src = bundle_root / "mediamtx-amd64" / "mediamtx"
    if camera_inputs is not None and not mediamtx_src.is_file():
        raise ValueError("카메라 설치에 필요한 오프라인 MediaMTX 실행 파일이 없습니다")
    home = Path.home()
    live_cfg_path = home / "CCTV-Console-Secrets/live-config.json"
    old_live = None
    if not rtsp_map and (live_cfg_path.exists() or live_cfg_path.is_symlink()):
        # 입력을 생략한 재설치는 운영자가 설정한 채널명·원본/4분할 경로·제어기 옵션을 유지한다.
        old_live = _read_private_json(live_cfg_path)
        if not isinstance(old_live, dict) or not isinstance(old_live.get("cameras"), list) or not all(
            isinstance(row, dict) and isinstance(row.get("camera_id"), str) for row in old_live["cameras"]
        ):
            raise ValueError("기존 live-config.json 채널 목록을 확인하세요. 기존 설정을 보존합니다")

    kit_dir = bundle_root / "kit"
    if not (kit_dir / "prepare.py").is_file():
        raise ValueError(f"kit/prepare.py를 찾을 수 없습니다: {kit_dir}")

    os.umask(0o077)
    user = pwd.getpwuid(os.getuid()).pw_name

    # 1. 기존 무결성 검증 설치기(prepare.py)로 수신기·정리기·콘솔·토큰·경로표를 준비한다.
    prep = subprocess.run(
        [
            sys.executable,
            "-B",
            str(kit_dir / "prepare.py"),
            pole,
            minipc_ip,
            "--identity-file",
            str(identity_file),
            "--known-hosts",
            str(known_hosts),
        ],
        capture_output=True,
        text=True,
    )
    if prep.returncode != 0:
        raise RuntimeError(f"prepare.py 실패: {(prep.stderr or prep.stdout).strip()}")

    storage = home / "CCTV-Storage"
    data_root = home / "CCTV-Data"
    console_dir = home / "CCTV-Console-UI"
    secrets_dir = home / "CCTV-Console-Secrets"
    secrets_dir.mkdir(mode=0o700, exist_ok=True)
    os.chmod(secrets_dir, 0o700)

    # 2. 현장 미니PC IP-SAN TLS 인증서 발급(기존 동일 IP 인증서가 있으면 유지).
    cert_file = secrets_dir / "tls-cert.pem"
    key_file = secrets_dir / "tls-key.pem"
    cert_created = _ensure_tls_cert(cert_file, key_file, minipc_ip)

    # 3. 오프라인 mediamtx(amd64) 바이너리 설치 및 설정 파일 생성.
    mediamtx_bin = storage / "bin" / "mediamtx"
    mediamtx_installed = False
    if mediamtx_src.is_file():
        mediamtx_bin.parent.mkdir(mode=0o700, exist_ok=True)
        # 실행 중인 바이너리를 다시 설치할 때에도 기존 파일을 열어 덮어쓰지 않는다.
        with tempfile.TemporaryDirectory(dir=mediamtx_bin.parent) as dirname:
            staged = Path(dirname) / "mediamtx"
            shutil.copyfile(mediamtx_src, staged)
            staged.chmod(0o700)
            os.replace(staged, mediamtx_bin)
        mediamtx_installed = True

    mediamtx_template = secrets_dir / "mediamtx.yml.template"
    _write_private(mediamtx_template, _render_mediamtx_yml(pole, minipc_ip, webrtc_port, {}))
    mediamtx_active_cfg = secrets_dir / "mediamtx.yml"
    if len(rtsp_map) > 0:
        _write_private(mediamtx_active_cfg, _render_mediamtx_yml(pole, minipc_ip, webrtc_port, rtsp_map))

    # 4. 폴 4채널 라이브·노드 상태 설정 생성 (개발용 .176 게이트웨이는 포함하지 않는다).
    origin_node = POLE_TO_NODE[pole]
    pole_upper = pole.upper()
    cameras = [
        {
            "camera_id": f"{pole}-{idx}",
            "name": f"스마트폴 {pole_upper} 카메라 {idx}",
            "origin_node": origin_node,
            "webrtc_path": f"/webrtc/{pole}-{idx}/",
        }
        for idx in range(1, 5)
    ]
    live_cfg: dict[str, object] = old_live if old_live is not None else {"cameras": cameras}
    for camera in cameras:
        grid_id = f"{camera['camera_id']}-grid"
        if grid_id in rtsp_map:
            camera["grid_webrtc_path"] = f"/webrtc/{grid_id}/"

    nodes_cfg_path: Path | None = None
    auto_cfg_path: Path | None = None
    backend_origin = f"https://{jetson_ip}:18443"
    if jetson_ca and jetson_reader_token:
        ca_dst = secrets_dir / "controller-ca.crt"
        tok_dst = secrets_dir / "controller-reader.token"
        _write_private(ca_dst, jetson_ca.read_text(encoding="utf-8"))
        _write_private(tok_dst, jetson_reader_token.read_text(encoding="utf-8").strip() + "\n")
        live_cfg["controller_preview"] = {
            "backend_origin": backend_origin,
            "ca_file": str(ca_dst),
            "backend_token_file": str(tok_dst),
        }
        nodes_cfg_path = secrets_dir / "nodes-config.json"
        _write_private(
            nodes_cfg_path,
            json.dumps(
                {
                    "backend_origin": backend_origin,
                    "ca_file": str(ca_dst),
                    "backend_token_file": str(tok_dst),
                    "expected_nodes": ["jetson-a", "jetson-b", "jetson-c", "jetson-d"],
                    "camera_origins": {f"{pole}-{idx}": origin_node for idx in range(1, 5)},
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
        )
        if jetson_auto_token:
            auto_tok_dst = secrets_dir / "controller-auto.token"
            op_tok_dst = secrets_dir / "operator.token"
            _write_private(auto_tok_dst, jetson_auto_token.read_text(encoding="utf-8").strip() + "\n")
            if not op_tok_dst.exists():
                import secrets as _secrets

                _write_private(op_tok_dst, _secrets.token_hex(32) + "\n")
            auto_cfg_path = secrets_dir / "automatic-config.json"
            _write_private(
                auto_cfg_path,
                json.dumps(
                    {
                        "backend_origin": backend_origin,
                        "ca_file": str(ca_dst),
                        "backend_token_file": str(auto_tok_dst),
                        "operator_token_file": str(op_tok_dst),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
            )
    else:
        # Jetson 인증서 복사 전에도 바로 참고할 수 있도록 현장 Jetson IP가 채워진 템플릿을 남긴다.
        _write_private(
            secrets_dir / "nodes-config.json.template",
            json.dumps(
                {
                    "backend_origin": backend_origin,
                    "ca_file": str(secrets_dir / "controller-ca.crt"),
                    "backend_token_file": str(secrets_dir / "controller-reader.token"),
                    "expected_nodes": ["jetson-a", "jetson-b", "jetson-c", "jetson-d"],
                    "camera_origins": {f"{pole}-{idx}": origin_node for idx in range(1, 5)},
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
        )

    _write_private(live_cfg_path, json.dumps(live_cfg, ensure_ascii=False, indent=2) + "\n")

    # 5. 현장 단독 관제 console.env 생성 (개발용 .176 ARCHIVE_EDGE_GATEWAY_CONFIG 미포함).
    env_lines = [
        f"ARCHIVE_ROOT={data_root}",
        f"ARCHIVE_TOKEN_FILE={storage / 'reader.token'}",
        f"ARCHIVE_PORT={archive_port}",
        f"ARCHIVE_CONSOLE_FILE={console_dir / 'public-demo.html'}",
        f"ARCHIVE_LIVE_CONFIG={live_cfg_path}",
    ]
    if nodes_cfg_path:
        env_lines.append(f"ARCHIVE_NODES_CONFIG={nodes_cfg_path}")
    if auto_cfg_path:
        env_lines.append(f"ARCHIVE_AUTOMATIC_CONFIG={auto_cfg_path}")
    if auto_cidrs:
        env_lines.append(f"ARCHIVE_AUTO_SESSION_CIDRS={auto_cidrs}")
    if op_cidrs:
        env_lines.append(f"ARCHIVE_OPERATOR_AUTO_CIDRS={op_cidrs}")
    env_file = secrets_dir / "console.env"
    _write_private(env_file, "\n".join(env_lines) + "\n")

    # 6. systemd --user 서비스 3종 + 30일 정리 타이머 설치.
    unit_dir = home / ".config" / "systemd" / "user"
    unit_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    console_unit = (
        (console_dir / "cctv-minipc-console.service")
        .read_text(encoding="utf-8")
        .replace("@CONSOLE_DIR@", str(console_dir))
        .replace("@ENV_FILE@", str(env_file))
        .replace("@STATE_DIR@", str(storage))
    )
    _write_private(unit_dir / "cctv-minipc-console.service", console_unit)

    proxy_unit = (
        (console_dir / "cctv-minipc-tls-proxy.service")
        .read_text(encoding="utf-8")
        .replace("@CONSOLE_DIR@", str(console_dir))
        .replace("@HTTPS_PORT@", str(https_port))
        .replace("@ARCHIVE_PORT@", str(archive_port))
        .replace("@CERT_FILE@", str(cert_file))
        .replace("@KEY_FILE@", str(key_file))
    )
    proxy_unit = proxy_unit.replace(
        f"--upstream-port {archive_port}",
        f"--upstream-port {archive_port} --webrtc-upstream-host 127.0.0.1 --webrtc-upstream-port {webrtc_port}",
    )
    _write_private(unit_dir / "cctv-minipc-tls-proxy.service", proxy_unit)
    # 과거 systemctl --user edit가 작성하는 override.conf보다 뒤에서 명시적 현장 입력을 적용한다.
    rotation_conf = unit_dir / "cctv-minipc-tls-proxy.service.d/zz-field-cameras.conf"
    if rotated is None and rtsp_map and rotation_conf.is_file():
        # 이전 방식으로 상세 주소만 갱신한 경우 사라진 분할 경로만 정리한다.
        previous = rotation_conf.read_text(encoding="utf-8")
        rotated = sorted(set(re.findall(rf'\b{pole}-[1-4](?=[,"])', previous)))
    if rotated is not None:
        # 개별 카메라의 실제 접속 정보는 MediaMTX에만 전달하고 회전 ID만 서비스에 둔다.
        _write_private(rotation_conf, '[Service]\nEnvironment="CCTV_VIEW_ROTATE_180_CAMERAS=' + ",".join(rotated) + '"\n')

    mediamtx_unit = (
        (console_dir / "cctv-minipc-mediamtx.service")
        .read_text(encoding="utf-8")
        .replace("@MEDIAMTX_BIN@", str(mediamtx_bin))
        .replace("@MEDIAMTX_CONFIG@", str(mediamtx_active_cfg))
        .replace("@STATE_DIR@", str(storage))
    )
    mediamtx_unit = mediamtx_unit.replace(
        f"ConditionPathExists=!{storage}/CONSOLE_PAUSED",
        f"ConditionPathExists=!{storage}/CONSOLE_PAUSED\nConditionPathExists={mediamtx_active_cfg}",
    )
    _write_private(unit_dir / "cctv-minipc-mediamtx.service", mediamtx_unit)

    _write_private(
        unit_dir / "cctv-minipc-prune.service",
        (storage / "cctv-minipc-prune.service.example").read_text(encoding="utf-8"),
    )
    _write_private(
        unit_dir / "cctv-minipc-prune.timer",
        (storage / "cctv-minipc-prune.timer.example").read_text(encoding="utf-8"),
    )

    linger_enabled = None
    systemd_active: list[str] = []
    if apply_systemd:
        subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
        to_enable = ["cctv-minipc-console.service", "cctv-minipc-tls-proxy.service", "cctv-minipc-prune.timer"]
        if mediamtx_active_cfg.is_file() and mediamtx_installed:
            to_enable.append("cctv-minipc-mediamtx.service")
        subprocess.run(["systemctl", "--user", "enable", "--now", *to_enable], check=True)
        if rtsp_map:
            # 재설치에서도 콘솔의 채널 목록, 중계 입력 및 회전 환경을 같은 구성으로 다시 읽는다.
            subprocess.run(["systemctl", "--user", "restart", *(s for s in to_enable if s.endswith(".service"))], check=True)
        systemd_active = to_enable
        linger_probe = subprocess.run(
            ["loginctl", "show-user", user, "-p", "Linger"],
            capture_output=True,
            text=True,
        )
        if linger_probe.returncode == 0:
            linger_enabled = "Linger=yes" in linger_probe.stdout

    return {
        "status": "POC_MINIPC_READY",
        "pole": f"pole-{pole}",
        "user": user,
        "minipc_ip": minipc_ip,
        "jetson_ip": jetson_ip,
        "https_url": f"https://{minipc_ip}:{https_port}/console",
        "standalone_mode": True,
        "cert_created": cert_created,
        "mediamtx_installed": mediamtx_installed,
        "mediamtx_configured": mediamtx_active_cfg.is_file(),
        "nodes_configured": nodes_cfg_path is not None,
        "console_env": str(env_file),
        "systemd_enabled": systemd_active,
        "linger_enabled": linger_enabled,
        "next_steps": [
            step
            for step in (
                None if linger_enabled else f"sudo loginctl enable-linger {user}",
                None if mediamtx_active_cfg.is_file() else f"cp {mediamtx_template} {mediamtx_active_cfg} 후 현장 4채널 RTSP 입력 및 cctv-minipc-mediamtx.service 기동",
                None if nodes_cfg_path else f"Jetson controller-ca.crt·reader.token 배치 후 {secrets_dir}/nodes-config.json 연결",
            )
            if step
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pole", choices=("a", "b", "c", "d"), required=True, help="스마트폴 식별자 (a/b/c/d)")
    parser.add_argument("--minipc-ip", required=True, help="이 미니PC의 현장 고정 IPv4")
    parser.add_argument("--jetson-ip", required=True, help="같은 폴 Jetson의 현장 고정 IPv4")
    parser.add_argument("--identity-file", default="/home/sawwave/.ssh/minipc_sender", type=Path)
    parser.add_argument("--known-hosts", default="/home/sawwave/.ssh/minipc_known_hosts", type=Path)
    parser.add_argument("--https-port", type=int, default=8443)
    parser.add_argument("--archive-port", type=int, default=8090)
    parser.add_argument("--webrtc-port", type=int, default=18889)
    parser.add_argument("--auto-session-cidr", help="관제PC 자동 연결 허용 CIDR (예: 192.168.0.0/24)")
    parser.add_argument("--operator-auto-cidr", help="자동모드 전환 확인창 허용 관제PC CIDR (선택)")
    parser.add_argument("--jetson-ca", type=Path, help="Jetson controller CA 인증서 경로 (선택)")
    parser.add_argument("--jetson-reader-token", type=Path, help="Jetson controller reader 토큰 파일 (선택)")
    parser.add_argument("--jetson-auto-token", type=Path, help="Jetson automatic-mode 토큰 파일 (선택)")
    camera_group = parser.add_mutually_exclusive_group()
    camera_group.add_argument("--rtsp-url", action="append", help="현장 카메라 RTSP (예: --rtsp-url a-1=rtsp://...)")
    camera_group.add_argument("--camera-inputs", type=Path, help="카메라 4대 주소·회전 ID를 담은 장비 계정 전용 JSON")
    parser.add_argument("--no-systemd", action="store_true", help="파일·인증서만 생성하고 systemctl 실행은 생략")
    args = parser.parse_args(argv)

    bundle_root = Path(__file__).resolve().parent
    rtsp_urls = _parse_rtsp_args(args.rtsp_url, args.pole)
    result = setup_minipc(
        bundle_root=bundle_root,
        pole=args.pole,
        minipc_ip=args.minipc_ip,
        jetson_ip=args.jetson_ip,
        identity_file=args.identity_file,
        known_hosts=args.known_hosts,
        https_port=args.https_port,
        archive_port=args.archive_port,
        webrtc_port=args.webrtc_port,
        auto_session_cidr=args.auto_session_cidr,
        operator_auto_cidr=args.operator_auto_cidr,
        jetson_ca=args.jetson_ca,
        jetson_reader_token=args.jetson_reader_token,
        jetson_auto_token=args.jetson_auto_token,
        rtsp_urls=rtsp_urls,
        camera_inputs=args.camera_inputs,
        apply_systemd=not args.no_systemd,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
