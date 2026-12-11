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
        if probe.returncode == 0 and re.search(rf"IP Address:{re.escape(minipc_ip)}(?![0-9.])", probe.stdout):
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


def _read_private_text(path: Path) -> str:
    """권한과 형식을 검사하되, 오류에는 비공개 설정값을 포함하지 않는다."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, encoding="utf-8") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("카메라 입력은 설치 계정 소유의 비공개 일반 파일이어야 합니다 (0600)")
        try:
            return stream.read()
        except UnicodeError:
            raise ValueError("비공개 설정은 올바른 UTF-8이어야 합니다") from None


def _read_private_json(path: Path):
    try:
        return json.loads(_read_private_text(path))
    except json.JSONDecodeError:
        raise ValueError("비공개 설정은 올바른 JSON이어야 합니다") from None


def _read_camera_inputs(path: Path, pole: str) -> tuple[dict[str, str], list[str] | None]:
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
    if "rotate_180" not in config:
        return urls, None
    return urls, sorted(set(rotate) | {f"{key}-grid" for key in rotate if key in grids})


def _check_field_sources(pole, hosts, sources, active_config):
    # 현장 입력은 비공개 파일을 한 번만 해석하고, 같은 결과를 검증과 설치에 함께 사용한다.
    if len(hosts) != 4:
        raise ValueError("현장 대장에 이 폴의 카메라 IP 4개가 필요합니다")
    expected = {f"{pole}-{i}": _validate_private_ipv4(host, "현장 카메라 IP") for i, host in enumerate(hosts, 1)}
    if not sources:
        if active_config.exists() or active_config.is_symlink():
            raise ValueError("기존 영상 경로 확인을 위해 --camera-inputs를 지정하세요")
        return
    if not expected.keys() <= sources.keys():
        raise ValueError("현장 카메라의 상세 영상 입력 4개가 필요합니다")
    for key, url in sources.items():
        camera_id = key.removesuffix("-grid")
        if camera_id not in expected or urlsplit(url).hostname != expected[camera_id]:
            raise ValueError(f"{key} 영상 호스트가 현장 대장의 카메라 IP와 다릅니다")


def _merge_console_env(previous: str, defaults: dict[str, str], changes: dict[str, str]) -> tuple[str, set[str]]:
    """제자리 갱신 시 운영 장비의 저장·인증·제어 경로는 보존하고 명시된 항목만 바꾼다."""
    lines = []
    existing = set()
    for line in previous.splitlines():
        entry = line.strip()
        if not entry or entry.startswith("#"):
            lines.append(line)
            continue
        key, sep, _ = entry.removeprefix("export ").partition("=")
        key = key.strip()
        if not sep or not re.fullmatch(r"ARCHIVE_[A-Z0-9_]+", key) or key in existing:
            raise ValueError("기존 console.env 형식을 확인하세요. 기존 설정을 보존합니다")
        existing.add(key)
        if key not in changes:
            lines.append(line)
    for key, value in defaults.items():
        if key not in existing and key not in changes and not (key == "ARCHIVE_TOKEN_FILE" and "ARCHIVE_TOKEN" in existing):
            lines.append(f"{key}={value}")
            existing.add(key)
    for key, value in changes.items():
        if value:
            lines.append(f"{key}={value}")
            existing.add(key)
        else:
            existing.discard(key)
    return "\n".join(lines) + "\n", existing


def _validate_mqtt_host(value: str) -> str:
    """센서 MQTT 브로커 주소(로컬 enc 127.0.0.1·사설 IP·호스트명)에 개행·공백이 섞이지 않게 검증한다."""
    host = value.strip()
    if not host or any(ch.isspace() for ch in host) or not re.fullmatch(r"[A-Za-z0-9._:-]{1,253}", host):
        raise ValueError("sensor-mqtt-host 형식이 잘못되었습니다")
    return host


def _read_sensor_password(path: Path) -> str:
    """MQTT 비밀번호는 CLI 인자가 아닌 0600 소유자 전용 파일에서만 읽는다."""
    raw = _read_private_text(path)
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    if len(lines) != 1 or any(ch in lines[0] for ch in ("\r", "\n")):
        raise ValueError("sensor-mqtt-password-file은 비밀번호 한 줄만 담아야 합니다")
    return lines[0]


def _read_sensor_devices_json(path: Path) -> str:
    """센서 장비명 매핑 파일(sensor-devices.json)의 JSON 유효성을 확인해 정규화한다."""
    if path.is_symlink() or not path.is_file():
        raise ValueError("sensor-devices-file은 일반 JSON 파일이어야 합니다")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, (dict, list)):
        raise ValueError("sensor-devices-file은 JSON 객체 또는 배열이어야 합니다")
    return json.dumps(data, ensure_ascii=False, indent=2) + "\n"


def _render_sensor_mqtt_env(
    *,
    host: str,
    port: int,
    topics: str,
    archive_port: int,
    token_file: Path,
    username: str | None = None,
    password: str | None = None,
) -> str:
    """미니PC 단독 센서 MQTT 브리지용 0600 환경 파일을 생성한다."""
    lines = [
        "# 현장 미니PC 단독 센서 MQTT 브리지 설정 (권한 0600 필수)",
        f"MQTT_HOST={host}",
        f"MQTT_PORT={port}",
        f"MQTT_TOPICS={topics}",
    ]
    if username:
        lines.append(f"MQTT_USERNAME={username}")
    if password:
        lines.append(f"MQTT_PASSWORD={password}")
    lines.extend(
        [
            "MQTT_KEEPALIVE=30",
            f"ARCHIVE_API_URL=http://127.0.0.1:{archive_port}/api/v1/sensor-readings",
            f"ARCHIVE_TOKEN_FILE={token_file}",
        ]
    )
    return "\n".join(lines) + "\n"


def _apply_user_units(configure_media: bool, configure_sensor: bool = False) -> list[str]:
    """콘솔과 TLS는 현재 릴리스를 다시 읽고, 영상·센서 설정이 있을 때만 해당 서비스를 함께 기동한다."""
    services = ["cctv-minipc-console.service", "cctv-minipc-tls-proxy.service"]
    if configure_media:
        services.append("cctv-minipc-mediamtx.service")
    if configure_sensor:
        services.append("cctv-minipc-sensor-mqtt.service")
    timer = "cctv-minipc-prune.timer"
    systemctl = ["systemctl", "--user"]
    subprocess.run([*systemctl, "daemon-reload"], check=True)
    subprocess.run([*systemctl, "enable", *services, timer], check=True)
    # restart는 미기동 서비스도 한 번 시작하므로 enable --now 후 재기동하는 중복을 피한다.
    subprocess.run([*systemctl, "restart", *services], check=True)
    subprocess.run([*systemctl, "start", timer], check=True)
    return [*services, timer]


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
    field_camera_hosts: list[str] | None = None,
    sensor_mqtt_host: str | None = None,
    sensor_mqtt_port: int = 1883,
    sensor_mqtt_topics: str = "+/+/up",
    sensor_mqtt_username: str | None = None,
    sensor_mqtt_password_file: Path | None = None,
    sensor_devices_file: Path | None = None,
) -> dict[str, object]:
    """단일 현장 미니PC의 저장소·콘솔·TLS·MediaMTX·센서 브리지·30일 정리 타이머를 일괄 구성한다."""
    if pole not in POLE_TO_NODE:
        raise ValueError("pole은 a, b, c, d 중 하나여야 합니다")
    minipc_ip = _validate_private_ipv4(minipc_ip, "minipc-ip")
    jetson_ip = _validate_private_ipv4(jetson_ip, "jetson-ip")
    if not (1024 <= https_port <= 65535 and 1024 <= archive_port <= 65535 and 1024 <= webrtc_port <= 65535):
        raise ValueError("포트 번호는 1024~65535 범위여야 합니다")
    if len({https_port, archive_port, webrtc_port}) != 3:
        raise ValueError("HTTPS·콘솔·WebRTC 포트는 서로 달라야 합니다")

    mqtt_host_clean: str | None = None
    mqtt_topics_clean = (sensor_mqtt_topics or "+/+/up").strip()
    mqtt_user_clean = (sensor_mqtt_username or "").strip() or None
    mqtt_password_clean: str | None = None
    if sensor_mqtt_host is not None and sensor_mqtt_host.strip():
        mqtt_host_clean = _validate_mqtt_host(sensor_mqtt_host)
        if not (1 <= int(sensor_mqtt_port) <= 65535):
            raise ValueError("sensor-mqtt-port는 1~65535 범위여야 합니다")
        if not mqtt_topics_clean or any(ch in mqtt_topics_clean for ch in ("\r", "\n")):
            raise ValueError("sensor-mqtt-topics 형식이 잘못되었습니다")
        if mqtt_user_clean and any(ch in mqtt_user_clean for ch in ("\r", "\n")):
            raise ValueError("sensor-mqtt-username 형식이 잘못되었습니다")
        if sensor_mqtt_password_file is not None:
            mqtt_password_clean = _read_sensor_password(sensor_mqtt_password_file)
    elif sensor_mqtt_password_file is not None:
        raise ValueError("--sensor-mqtt-password-file은 --sensor-mqtt-host와 함께 지정하세요")

    sensor_devices_text: str | None = None
    if sensor_devices_file is not None:
        sensor_devices_text = _read_sensor_devices_json(sensor_devices_file)

    auto_cidrs = _validate_cidrs(auto_session_cidr)
    op_cidrs = _validate_cidrs(operator_auto_cidr)
    rtsp_map = dict(rtsp_urls or {})
    rotated = None
    if camera_inputs is not None:
        if rtsp_map:
            raise ValueError("--camera-inputs와 --rtsp-url은 함께 사용할 수 없습니다")
        rtsp_map, rotated = _read_camera_inputs(camera_inputs, pole)

    home = Path.home()
    if field_camera_hosts is not None:
        _check_field_sources(pole, field_camera_hosts, rtsp_map, home / "CCTV-Console-Secrets/mediamtx.yml")

    mediamtx_src = bundle_root / "mediamtx-amd64" / "mediamtx"
    if rtsp_map and not mediamtx_src.is_file():
        raise ValueError("카메라 설치에 필요한 오프라인 MediaMTX 실행 파일이 없습니다")
    env_file = home / "CCTV-Console-Secrets/console.env"
    previous_env = _read_private_text(env_file) if env_file.exists() or env_file.is_symlink() else ""
    _, previous_keys = _merge_console_env(previous_env, {}, {})
    live_cfg_path = home / "CCTV-Console-Secrets/live-config.json"
    old_live = None
    if live_cfg_path.exists() or live_cfg_path.is_symlink():
        # 입력을 생략한 재설치는 운영자가 설정한 채널명·원본/4분할 경로·제어기 옵션을 유지한다.
        old_live = _read_private_json(live_cfg_path)
        if not isinstance(old_live, dict) or not isinstance(old_live.get("cameras"), list) or not all(
            isinstance(row, dict) and isinstance(row.get("camera_id"), str) for row in old_live["cameras"]
        ):
            raise ValueError("기존 live-config.json 채널 목록을 확인하세요. 기존 설정을 보존합니다")

    if (rtsp_map or field_camera_hosts is not None) and old_live is not None:
        existing_ids = [row["camera_id"] for row in old_live["cameras"]]
        if sorted(existing_ids) != [f"{pole}-{i}" for i in range(1, 5)]:
            raise ValueError("입력과 기존 채널 ID 구성이 다릅니다. 기존 운영 채널을 보존합니다")
    if field_camera_hosts is not None:
        credentials = (jetson_ca, jetson_reader_token, jetson_auto_token)
        # 재설치 중 과거 제어기로 연결되지 않게, 등록된 제어 경로는 현장 자격으로만 교체한다.
        has_controls = ({"ARCHIVE_NODES_CONFIG", "ARCHIVE_AUTOMATIC_CONFIG"} & previous_keys
                        or (old_live or {}).get("controller_preview"))
        if (has_controls or any(credentials)) and not all(credentials):
            raise ValueError("현장 제어기 CA·조회 토큰·자동 토큰을 모두 지정하거나 새 설치 계정을 사용하세요")
    if bool(jetson_ca) != bool(jetson_reader_token) or (jetson_auto_token and not jetson_ca):
        raise ValueError("제어기 인증서와 조회 토큰을 함께 지정하세요")
    old_nodes = {}
    old_auto = {}
    config_dir = live_cfg_path.parent
    for name, target, supplied in (("nodes-config.json", old_nodes, jetson_ca),
                                   ("automatic-config.json", old_auto, jetson_auto_token)):
        path = config_dir / name
        if supplied and (path.exists() or path.is_symlink()):
            previous = _read_private_json(path)
            if not isinstance(previous, dict):
                raise ValueError("기존 제어기 설정을 확인하세요. 기존 설정을 보존합니다")
            if field_camera_hosts is None:
                target.update(previous)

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
    if rtsp_map:
        # 입력이 바뀐 채널의 직접 경로만 갱신하고 현장 별칭·원본 보기·제어기 옵션은 보존한다.
        for camera in live_cfg["cameras"]:
            camera_id = camera["camera_id"]
            camera["webrtc_path"] = f"/webrtc/{camera_id}/"
            camera.pop("grid_webrtc_path", None)
            if field_camera_hosts is not None:
                # 현장 MediaMTX에는 상세·분할 경로만 있으며 원소속은 카메라 대장으로 확정한다.
                camera.pop("raw_webrtc_path", None)
                camera["origin_node"] = origin_node
            grid_id = f"{camera_id}-grid"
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
                    **old_nodes,
                    "backend_origin": backend_origin,
                    "ca_file": str(ca_dst),
                    "backend_token_file": str(tok_dst),
                    "expected_nodes": old_nodes.get("expected_nodes", ["jetson-a", "jetson-b", "jetson-c", "jetson-d"]),
                    "camera_origins": old_nodes.get("camera_origins", {f"{pole}-{idx}": origin_node for idx in range(1, 5)}),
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
                        **old_auto,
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

    # 4-1. 선택적 로컬 LoRa Edge(saw-enc Docker) 센서 MQTT 브리지 설정 및 장비명 매핑 저장.
    sensor_mqtt_env_path = secrets_dir / "sensor-mqtt.env"
    if mqtt_host_clean is not None:
        _write_private(
            sensor_mqtt_env_path,
            _render_sensor_mqtt_env(
                host=mqtt_host_clean,
                port=int(sensor_mqtt_port),
                topics=mqtt_topics_clean,
                archive_port=archive_port,
                token_file=storage / "reader.token",
                username=mqtt_user_clean,
                password=mqtt_password_clean,
            ),
        )
    sensor_devices_dst = secrets_dir / "sensor-devices.json"
    if sensor_devices_text is not None:
        _write_private(sensor_devices_dst, sensor_devices_text)

    # 5. 현장 단독 관제 console.env 생성 (개발용 .176 ARCHIVE_EDGE_GATEWAY_CONFIG 미포함).
    env_defaults = {
        "ARCHIVE_ROOT": str(data_root), "ARCHIVE_TOKEN_FILE": str(storage / "reader.token"),
        "ARCHIVE_CONSOLE_FILE": str(console_dir / "public-demo.html"), "ARCHIVE_LIVE_CONFIG": str(live_cfg_path),
    }
    # 현장 재설치는 개발 게이트웨이 연결만 끊고 저장소와 제어기 등 기존 운영 설정은 유지한다.
    env_changes = {"ARCHIVE_PORT": str(archive_port), "ARCHIVE_EDGE_GATEWAY_CONFIG": ""}
    if sensor_devices_dst.is_file():
        env_changes["ARCHIVE_SENSOR_DEVICES_FILE"] = str(sensor_devices_dst)
    if rtsp_map or field_camera_hosts is not None:
        env_changes["ARCHIVE_LIVE_CONFIG"] = str(live_cfg_path)
    if nodes_cfg_path:
        env_changes["ARCHIVE_NODES_CONFIG"] = str(nodes_cfg_path)
    if auto_cfg_path:
        env_changes["ARCHIVE_AUTOMATIC_CONFIG"] = str(auto_cfg_path)
    if auto_session_cidr is not None:
        env_changes["ARCHIVE_AUTO_SESSION_CIDRS"] = auto_cidrs
    if operator_auto_cidr is not None:
        env_changes["ARCHIVE_OPERATOR_AUTO_CIDRS"] = op_cidrs
    env_text, env_keys = _merge_console_env(previous_env, env_defaults, env_changes)
    _write_private(env_file, env_text)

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
    # 회전 입력 생략은 운영자가 관리하는 기존 drop-in 전체를 보존하고, 명시한 빈 목록은 회전을 해제한다.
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

    sensor_unit_src = console_dir / "cctv-minipc-sensor-mqtt.service"
    sensor_unit_installed = False
    if sensor_unit_src.is_file():
        _write_private(unit_dir / "cctv-minipc-sensor-mqtt.service", sensor_unit_src.read_text(encoding="utf-8"))
        sensor_unit_installed = True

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
        configure_media = bool(rtsp_map) and mediamtx_installed and mediamtx_active_cfg.is_file()
        configure_sensor = sensor_unit_installed and sensor_mqtt_env_path.is_file()
        systemd_active = (
            _apply_user_units(configure_media, configure_sensor)
            if configure_sensor
            else _apply_user_units(configure_media)
        )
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
        "sensor_mqtt_configured": sensor_mqtt_env_path.is_file(),
        "sensor_devices_configured": sensor_devices_dst.is_file(),
        "nodes_configured": "ARCHIVE_NODES_CONFIG" in env_keys,
        "console_env": str(env_file),
        "systemd_enabled": systemd_active,
        "linger_enabled": linger_enabled,
        "next_steps": [
            step
            for step in (
                None if linger_enabled else f"sudo loginctl enable-linger {user}",
                None if mediamtx_active_cfg.is_file() else f"cp {mediamtx_template} {mediamtx_active_cfg} 후 현장 4채널 RTSP 입력 및 cctv-minipc-mediamtx.service 기동",
                None if "ARCHIVE_NODES_CONFIG" in env_keys else f"Jetson controller-ca.crt·reader.token 배치 후 {secrets_dir}/nodes-config.json 연결",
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
    parser.add_argument("--field-camera-hosts", nargs=4, metavar="IP", help="현장 대장의 이 폴 1~4번 카메라 IP")
    parser.add_argument("--sensor-mqtt-host", help="로컬 saw-enc Docker(127.0.0.1) 등 센서 MQTT 브로커 주소 (선택)")
    parser.add_argument("--sensor-mqtt-port", type=int, default=1883, help="센서 MQTT 브로커 포트 (기본 1883)")
    parser.add_argument("--sensor-mqtt-topics", default="+/+/up", help="센서 MQTT 구독 토픽(쉼표 구분)")
    parser.add_argument("--sensor-mqtt-username", help="센서 MQTT 앱 계정(다중 계정은 쉼표 구분)")
    parser.add_argument("--sensor-mqtt-password-file", type=Path, help="센서 MQTT 비밀번호 파일(0600)")
    parser.add_argument("--sensor-devices-file", type=Path, help="센서 장비명 매핑 JSON 파일(sensor-devices.json)")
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
        field_camera_hosts=args.field_camera_hosts,
        sensor_mqtt_host=args.sensor_mqtt_host,
        sensor_mqtt_port=args.sensor_mqtt_port,
        sensor_mqtt_topics=args.sensor_mqtt_topics,
        sensor_mqtt_username=args.sensor_mqtt_username,
        sensor_mqtt_password_file=args.sensor_mqtt_password_file,
        sensor_devices_file=args.sensor_devices_file,
        apply_systemd=not args.no_systemd,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
