#!/usr/bin/env python3
"""4폴 스마트폴 현장 설치용 유동 환경(`.env`) 로더 및 설치 실행기.

현장 네트워크 대역이나 개별 장비 IP·계정이 바뀔 때 `site.env` 한 파일만 수정해
아래 작업을 표준 라이브러리만으로 일관되게 수행한다.
  - `show`: 4폴 전체 IP·계정·카메라·경로 검증 및 요약 출력
  - `render-site-json`: Jetson `configure_site.py` 입력용 `site.json` 생성
  - `render-minipc-failover`: 미니PC 폴별 주 제어기 + 타 3폴 `fallback_backends` 설정 생성
  - `install-minipc`: 미니PC 원클릭 설치기(`setup_poc_minipc.py`) 호출
  - `setup-ssh`: Jetson → 미니PC 4대 송신키 생성·등록(`from=` 제한 없음)·`known_hosts` 갱신·접속 검증
  - `install-jetson`: Jetson `site.json` 생성 + `configure_site.py` + `install.py` + 심볼릭 링크 갱신
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

POLES = ("a", "b", "c", "d")
_VAR_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)")
_USER_PATTERN = re.compile(r"^[a-z_][a-z0-9_-]{0,31}$")


@dataclass(frozen=True)
class PoleConfig:
    """단일 스마트폴(Jetson 1대 + 미니PC 1대 + CCTV 4대) 설정."""

    pole: str
    origin_id: str
    jetson_id: str
    jetson_ip: str
    minipc_ip: str
    minipc_user: str
    cameras: tuple[dict[str, str], ...]


@dataclass(frozen=True)
class SiteConfig:
    """검증이 완료된 4폴 전체 현장 설정."""

    subnet_prefix: str
    auto_session_cidr: str
    operator_auto_cidr: str
    jetson_user: str
    jetson_controller_port: int
    minipc_https_port: int
    minipc_archive_port: int
    minipc_webrtc_port: int
    camera_manufacturer: str
    camera_rtsp_port: int
    camera_bullet_model: str
    camera_bullet_path: str
    camera_ptz_model: str
    camera_ptz_path: str
    sender_identity_file: str
    sender_known_hosts: str
    minipc_bundle_dir: str
    jetson_site_dir: str
    jetson_pkg_dir: str
    jetson_install_dest: str
    jetson_current_link: str
    jetson_control_plane_only: bool
    poles: dict[str, PoleConfig]


def _strip_inline_comment(value: str) -> str:
    """따옴표 바깥의 `#` 주석만 안전하게 제거한다."""
    in_single = False
    in_double = False
    for idx, ch in enumerate(value):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or value[idx - 1].isspace():
                return value[:idx].rstrip()
    return value.strip()


def parse_env_file(path: Path, base_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """`.env` 파일을 셸 실행 없이 안전하게 파싱하고 `${VAR}` 치환을 수행한다.

    현장 설정에 외부 명령 실행이 섞이지 않도록 임의의 셸 평가(`source`) 대신
    단순 키-값과 변수 치환만 허용한다.
    """
    raw: dict[str, str] = {}
    quote_mode: dict[str, str] = {}
    text = Path(path).read_text(encoding="utf-8")
    for line_no, raw_line in enumerate(text.splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        if "=" not in line:
            raise ValueError(f"{path}:{line_no}: '=' 구분자가 없는 줄입니다: {raw_line}")
        key, val = line.split("=", 1)
        key = key.strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            raise ValueError(f"{path}:{line_no}: 잘못된 환경 변수 이름입니다: {key}")
        val = _strip_inline_comment(val.strip())
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            quote_mode[key] = val[0]
            val = val[1:-1]
        else:
            quote_mode[key] = ""
        raw[key] = val

    env_lookup = dict(os.environ if base_env is None else base_env)
    resolved: dict[str, str] = {}

    def _expand(name: str, stack: tuple[str, ...]) -> str:
        if name in resolved:
            return resolved[name]
        if name not in raw:
            return env_lookup.get(name, "")
        if name in stack:
            cycle = " -> ".join((*stack, name))
            raise ValueError(f"환경 변수 순환 참조가 있습니다: {cycle}")
        value = raw[name]
        # 작은따옴표 값은 리터럴로 유지하고, 그 외만 `${VAR}`/`$VAR`을 치환한다.
        if quote_mode.get(name) != "'":
            def _repl(match: re.Match[str]) -> str:
                ref = match.group(1) or match.group(2)
                return _expand(ref, (*stack, name))

            value = _VAR_PATTERN.sub(_repl, value)
        resolved[name] = value
        return value

    for key in raw:
        _expand(key, ())
    return resolved


def _require_private_ipv4(value: str, label: str) -> str:
    """현장 장비 주소는 사설 IPv4만 허용하고 루프백·링크로컬을 거부한다."""
    try:
        addr = ipaddress.IPv4Address(value.strip())
    except ValueError as exc:
        raise ValueError(f"{label} IPv4 형식이 잘못되었습니다: {value!r}") from exc
    if not addr.is_private or addr.is_loopback or addr.is_unspecified or addr.is_link_local:
        raise ValueError(f"{label}은(는) 사설 IPv4 주소여야 합니다: {value}")
    return str(addr)


def _validate_cidr_list(value: str, label: str) -> str:
    """쉼표로 구분된 CIDR 목록을 검증하고 정규화한다."""
    cleaned = [item.strip() for item in value.split(",") if item.strip()]
    normalized = []
    for item in cleaned:
        try:
            net = ipaddress.ip_network(item, strict=False)
        except ValueError as exc:
            raise ValueError(f"{label} CIDR 형식이 잘못되었습니다: {item!r}") from exc
        normalized.append(str(net))
    return ",".join(normalized)


def _require_port(value: str, label: str) -> int:
    try:
        port = int(value)
    except ValueError as exc:
        raise ValueError(f"{label} 포트 숫자가 잘못되었습니다: {value!r}") from exc
    if not (1 <= port <= 65535):
        raise ValueError(f"{label} 포트 범위를 벗어났습니다(1~65535): {port}")
    return port


def _require_username(value: str, label: str) -> str:
    user = value.strip()
    if not _USER_PATTERN.fullmatch(user):
        raise ValueError(f"{label} 리눅스 계정명 형식이 잘못되었습니다: {value!r}")
    return user


def _parse_bool(value: str) -> bool:
    return value.strip().lower() in ("1", "true", "yes", "on")


def load_site_config(env_path: Path, base_env: Mapping[str, str] | None = None) -> SiteConfig:
    """`site.env`를 읽고 4폴 전체 IP·중복·CIDR·포트·계정을 검증해 반환한다."""
    env = parse_env_file(env_path, base_env=base_env)

    def _get(key: str, default: str | None = None) -> str:
        val = env.get(key)
        if val is not None and val != "":
            return val
        if default is not None:
            return default
        raise ValueError(f"필수 설정 값이 비어 있습니다: {key}")

    subnet_prefix = env.get("SITE_SUBNET_PREFIX", "").strip()
    auto_cidr = _validate_cidr_list(env.get("SITE_AUTO_SESSION_CIDR", ""), "SITE_AUTO_SESSION_CIDR")
    op_cidr = _validate_cidr_list(env.get("SITE_OPERATOR_AUTO_CIDR", ""), "SITE_OPERATOR_AUTO_CIDR")
    jetson_user = _require_username(_get("JETSON_USER", "sawwave"), "JETSON_USER")

    bullet_model = _get("CAMERA_BULLET_MODEL", "NUN-220J1")
    ptz_model = _get("CAMERA_PTZ_MODEL", "SMH-52652A1BV")
    bullet_path = _get("CAMERA_BULLET_PATH", "/media/1/1/Profile1")
    ptz_path = _get("CAMERA_PTZ_PATH", "/1/stream1/Profile1")
    for p_label, p_val in (("CAMERA_BULLET_PATH", bullet_path), ("CAMERA_PTZ_PATH", ptz_path)):
        if not p_val.startswith("/"):
            raise ValueError(f"{p_label}은(는) '/'로 시작해야 합니다: {p_val!r}")

    seen_ips: dict[str, str] = {}

    def _register_ip(ip_val: str, label: str) -> str:
        validated = _require_private_ipv4(ip_val, label)
        if validated in seen_ips:
            raise ValueError(f"중복된 IP 주소입니다: {validated} ({seen_ips[validated]} vs {label})")
        seen_ips[validated] = label
        return validated

    poles: dict[str, PoleConfig] = {}
    for pole in POLES:
        up = pole.upper()
        jetson_ip = _register_ip(_get(f"JETSON_{up}_IP"), f"JETSON_{up}_IP")
        minipc_ip = _register_ip(_get(f"MINIPC_{up}_IP"), f"MINIPC_{up}_IP")
        minipc_user = _require_username(_get(f"MINIPC_{up}_USER"), f"MINIPC_{up}_USER")
        cameras = []
        for idx in range(1, 5):
            cam_ip = _register_ip(_get(f"CAM_{up}{idx}_IP"), f"CAM_{up}{idx}_IP")
            model = ptz_model if idx == 4 else bullet_model
            cameras.append({"id": f"{pole}-{idx}", "model": model, "host": cam_ip})
        poles[pole] = PoleConfig(
            pole=pole,
            origin_id=f"pole-{pole}",
            jetson_id=f"jetson-{pole}",
            jetson_ip=jetson_ip,
            minipc_ip=minipc_ip,
            minipc_user=minipc_user,
            cameras=tuple(cameras),
        )

    home_dir = (base_env or os.environ).get("HOME", str(Path.home()))
    return SiteConfig(
        subnet_prefix=subnet_prefix,
        auto_session_cidr=auto_cidr,
        operator_auto_cidr=op_cidr,
        jetson_user=jetson_user,
        jetson_controller_port=_require_port(_get("JETSON_CONTROLLER_PORT", "18443"), "JETSON_CONTROLLER_PORT"),
        minipc_https_port=_require_port(_get("MINIPC_HTTPS_PORT", "8443"), "MINIPC_HTTPS_PORT"),
        minipc_archive_port=_require_port(_get("MINIPC_ARCHIVE_PORT", "8090"), "MINIPC_ARCHIVE_PORT"),
        minipc_webrtc_port=_require_port(_get("MINIPC_WEBRTC_PORT", "18889"), "MINIPC_WEBRTC_PORT"),
        camera_manufacturer=_get("CAMERA_MANUFACTURER", "하이트론"),
        camera_rtsp_port=_require_port(_get("CAMERA_RTSP_PORT", "554"), "CAMERA_RTSP_PORT"),
        camera_bullet_model=bullet_model,
        camera_bullet_path=bullet_path,
        camera_ptz_model=ptz_model,
        camera_ptz_path=ptz_path,
        sender_identity_file=_get("SENDER_IDENTITY_FILE", f"/home/{jetson_user}/.ssh/minipc_sender"),
        sender_known_hosts=_get("SENDER_KNOWN_HOSTS", f"/home/{jetson_user}/.ssh/minipc_known_hosts"),
        # 경로를 생략한 현장 설정도 같은 USB의 설치본을 선택해야 한다.
        minipc_bundle_dir=_get("MINIPC_BUNDLE_DIR", f"{home_dir}/minipc-four-pole-poc-20261204-rc2.2"),
        jetson_site_dir=_get("JETSON_SITE_DIR", f"{home_dir}/poc-setup/hitron-20261126"),
        jetson_pkg_dir=_get("JETSON_PKG_DIR", f"{home_dir}/poc-setup/hitron-20261204/hitron-four-pole-jetson-20261204-rc2"),
        jetson_install_dest=_get("JETSON_INSTALL_DEST", f"{home_dir}/four-pole-20261204-rc2"),
        jetson_current_link=_get("JETSON_CURRENT_LINK", f"{home_dir}/four-pole-current"),
        jetson_control_plane_only=_parse_bool(env.get("JETSON_CONTROL_PLANE_ONLY", "0")),
        poles=poles,
    )


def build_site_json(cfg: SiteConfig) -> dict[str, object]:
    """`configure_site.py` 입력 형식과 동일한 4폴 `site.json` 딕셔너리를 만든다."""
    return {
        "manufacturer": cfg.camera_manufacturer,
        "models": {
            cfg.camera_bullet_model: {
                "type": "bullet",
                "rtsp_port": cfg.camera_rtsp_port,
                "stream_path": cfg.camera_bullet_path,
            },
            cfg.camera_ptz_model: {
                "type": "ptz",
                "rtsp_port": cfg.camera_rtsp_port,
                "stream_path": cfg.camera_ptz_path,
            },
        },
        "poles": [
            {
                "origin_id": cfg.poles[p].origin_id,
                "jetson_id": cfg.poles[p].jetson_id,
                "jetson_host": cfg.poles[p].jetson_ip,
                "minipc_host": cfg.poles[p].minipc_ip,
                "minipc_user": cfg.poles[p].minipc_user,
                "identity_file": cfg.sender_identity_file,
                "known_hosts": cfg.sender_known_hosts,
                "cameras": list(cfg.poles[p].cameras),
            }
            for p in POLES
        ],
    }


def build_minipc_failover_configs(
    cfg: SiteConfig,
    pole: str,
    secrets_dir: Path,
) -> tuple[dict[str, object], dict[str, object]]:
    """미니PC 폴별 주 제어기(자폴 Jetson) + 타 3폴 `fallback_backends` 설정을 만든다.

    로컬 Jetson이 다운돼도 해당 미니PC 웹 콘솔의 노드 상태 조회와 자동모드 ON/OFF가
    살아 있는 다른 폴 Jetson 제어기로 자동 우회되도록 구성한다.
    """
    primary = cfg.poles[pole]
    peers = [cfg.poles[p] for p in POLES if p != pole]
    ca_file = str(secrets_dir / "controller-ca.crt")
    port = cfg.jetson_controller_port

    nodes_cfg = {
        "backend_origin": f"https://{primary.jetson_ip}:{port}",
        "ca_file": ca_file,
        "backend_token_file": str(secrets_dir / f"controller-{primary.pole}-reader.token"),
        "fallback_backends": [
            {
                "backend_origin": f"https://{peer.jetson_ip}:{port}",
                "backend_token_file": str(secrets_dir / f"controller-{peer.pole}-reader.token"),
            }
            for peer in peers
        ],
        "expected_nodes": [cfg.poles[p].jetson_id for p in POLES],
        "camera_origins": {cam["id"]: primary.jetson_id for cam in primary.cameras},
    }

    auto_cfg = {
        "backend_origin": f"https://{primary.jetson_ip}:{port}",
        "ca_file": ca_file,
        "backend_token_file": str(secrets_dir / f"controller-{primary.pole}-auto.token"),
        "operator_token_file": str(secrets_dir / "operator.token"),
        "fallback_backends": [
            {
                "backend_origin": f"https://{peer.jetson_ip}:{port}",
                "backend_token_file": str(secrets_dir / f"controller-{peer.pole}-auto.token"),
            }
            for peer in peers
        ],
    }
    return nodes_cfg, auto_cfg


def build_node_ips_arg(cfg: SiteConfig) -> str:
    """`install.py --node-ips` 인자 문자열을 생성한다."""
    return ",".join(f"{cfg.poles[p].jetson_id}={cfg.poles[p].jetson_ip}" for p in POLES)


def _write_private(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(0o600)


def _run_or_print(cmd: list[str], *, dry_run: bool, cwd: Path | None = None) -> None:
    rendered = " ".join(shlex.quote(part) for part in cmd)
    prefix = f"(cd {shlex.quote(str(cwd))} && {rendered})" if cwd else rendered
    if dry_run:
        print(f"[DRY-RUN] {prefix}")
        return
    print(f"[RUN] {prefix}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def _cmd_show(cfg: SiteConfig) -> int:
    print(f"네트워크 접두사: {cfg.subnet_prefix or '(개별 지정)'}")
    print(f"관제 자동연결 CIDR: {cfg.auto_session_cidr or '(미지정)'}")
    if cfg.operator_auto_cidr:
        print(f"자동모드 확인창 CIDR: {cfg.operator_auto_cidr}")
    print(f"Jetson 계정/포트: {cfg.jetson_user} / controller:{cfg.jetson_controller_port}")
    print(
        f"미니PC 포트: HTTPS={cfg.minipc_https_port}, "
        f"Archive={cfg.minipc_archive_port}, WebRTC={cfg.minipc_webrtc_port}"
    )
    print(f"송신 키: {cfg.sender_identity_file} (known_hosts: {cfg.sender_known_hosts})")
    print("-" * 78)
    for pole in POLES:
        p = cfg.poles[pole]
        cams = ", ".join(f"{c['id']}={c['host']}" for c in p.cameras)
        print(
            f"Pole {pole.upper()} | Jetson: {p.jetson_id} ({p.jetson_ip}) | "
            f"MiniPC: {p.minipc_user}@{p.minipc_ip}"
        )
        print(f"         Cameras: {cams}")
    print("-" * 78)
    print(f"--node-ips 값: {build_node_ips_arg(cfg)}")
    return 0


def _cmd_render_site_json(cfg: SiteConfig, out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(build_site_json(cfg), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"site.json 생성 완료: {out_path}")
    return 0


def _cmd_render_minipc_failover(
    cfg: SiteConfig,
    pole: str,
    secrets_dir: Path,
    *,
    write_active: bool,
) -> int:
    nodes_cfg, auto_cfg = build_minipc_failover_configs(cfg, pole, secrets_dir)
    suffix = "" if write_active else ".template"
    nodes_path = secrets_dir / f"nodes-config.json{suffix}"
    auto_path = secrets_dir / f"automatic-config.json{suffix}"
    _write_private(nodes_path, json.dumps(nodes_cfg, ensure_ascii=False, indent=2) + "\n")
    _write_private(auto_path, json.dumps(auto_cfg, ensure_ascii=False, indent=2) + "\n")
    print(f"생성 완료 (0600): {nodes_path}")
    print(f"생성 완료 (0600): {auto_path}")
    return 0


def _cmd_install_minipc(cfg: SiteConfig, args: argparse.Namespace) -> int:
    pole_cfg = cfg.poles[args.pole]
    bundle_dir = Path(args.bundle_dir or cfg.minipc_bundle_dir).expanduser()
    setup_script = bundle_dir / "setup_poc_minipc.py"
    if not args.dry_run and not setup_script.is_file():
        raise FileNotFoundError(f"미니PC 설치 스크립트가 없습니다: {setup_script}")

    cmd = [
        sys.executable,
        "-B",
        str(setup_script),
        "--pole",
        args.pole,
        "--minipc-ip",
        pole_cfg.minipc_ip,
        "--jetson-ip",
        pole_cfg.jetson_ip,
        "--identity-file",
        cfg.sender_identity_file,
        "--known-hosts",
        cfg.sender_known_hosts,
        "--https-port",
        str(cfg.minipc_https_port),
        "--archive-port",
        str(cfg.minipc_archive_port),
        "--webrtc-port",
        str(cfg.minipc_webrtc_port),
    ]
    if cfg.auto_session_cidr:
        cmd.extend(["--auto-session-cidr", cfg.auto_session_cidr])
    if cfg.operator_auto_cidr:
        cmd.extend(["--operator-auto-cidr", cfg.operator_auto_cidr])
    if args.jetson_ca:
        cmd.extend(["--jetson-ca", str(args.jetson_ca)])
    if args.jetson_reader_token:
        cmd.extend(["--jetson-reader-token", str(args.jetson_reader_token)])
    if args.jetson_auto_token:
        cmd.extend(["--jetson-auto-token", str(args.jetson_auto_token)])
    if args.camera_inputs:
        # 설치 로그에는 비공개 파일의 경로만 남기고 카메라 주소·계정은 출력하지 않는다.
        cmd.extend(["--camera-inputs", str(args.camera_inputs.expanduser().absolute())])
    if args.no_systemd:
        cmd.append("--no-systemd")

    _run_or_print(cmd, dry_run=args.dry_run, cwd=bundle_dir)

    if args.with_failover_templates:
        secrets_dir = Path(args.secrets_dir).expanduser()
        if args.dry_run:
            print(f"[DRY-RUN] 다중 제어기 페일오버 템플릿 생성 대상: {secrets_dir}")
        else:
            _cmd_render_minipc_failover(cfg, args.pole, secrets_dir, write_active=False)
    return 0


def _cmd_setup_ssh(cfg: SiteConfig, args: argparse.Namespace) -> int:
    identity = Path(cfg.sender_identity_file).expanduser()
    pub_key = Path(f"{identity}.pub")
    known_hosts = Path(cfg.sender_known_hosts).expanduser()

    # 1. 송신키가 없으면 신규 생성 (이미 있으면 기존 키 재사용)
    if not identity.exists():
        if not args.dry_run:
            identity.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        _run_or_print(
            ["ssh-keygen", "-t", "ed25519", "-N", "", "-f", str(identity)],
            dry_run=args.dry_run,
        )
    else:
        print(f"[SKIP] 기존 송신키 재사용: {identity}")

    # 2. 대역 무관 사용을 위해 from= IP 제한 없이 미니PC 4대에 공개키 등록
    targets = [f"{cfg.poles[p].minipc_user}@{cfg.poles[p].minipc_ip}" for p in POLES]
    if not args.skip_copy_id:
        for target in targets:
            _run_or_print(["ssh-copy-id", "-i", str(pub_key), target], dry_run=args.dry_run)
    else:
        print("[SKIP] --skip-copy-id 지정으로 ssh-copy-id 생략 (기존 키 재사용, known_hosts만 갱신)")

    # 3. 현장 IP 기준 호스트키 고정 등록 (0600)
    hosts = [cfg.poles[p].minipc_ip for p in POLES]
    scan_cmd = ["ssh-keyscan", "-t", "ed25519", *hosts]
    if args.dry_run:
        print(f"[DRY-RUN] {' '.join(shlex.quote(c) for c in scan_cmd)} > {shlex.quote(str(known_hosts))}")
    else:
        known_hosts.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        proc = subprocess.run(scan_cmd, check=True, capture_output=True, text=True)
        if not proc.stdout.strip():
            raise RuntimeError("ssh-keyscan 결과가 비어 있습니다. 미니PC 4대 SSH 포트를 확인하세요.")
        _write_private(known_hosts, proc.stdout)
        print(f"known_hosts 갱신 완료 (0600): {known_hosts}")

    # 4. 비밀번호 없는 송신 경로 검증
    for target in targets:
        _run_or_print(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "StrictHostKeyChecking=yes",
                "-i",
                str(identity),
                "-o",
                f"UserKnownHostsFile={known_hosts}",
                target,
                f"echo OK:{target}",
            ],
            dry_run=args.dry_run,
        )
    return 0


def _cmd_install_jetson(cfg: SiteConfig, args: argparse.Namespace) -> int:
    pole = args.pole
    node_id = cfg.poles[pole].jetson_id
    site_dir = Path(args.site_dir or cfg.jetson_site_dir).expanduser()
    pkg_dir = Path(args.pkg_dir or cfg.jetson_pkg_dir).expanduser()
    dest_dir = Path(args.dest or cfg.jetson_install_dest).expanduser()
    current_link = Path(cfg.jetson_current_link).expanduser()
    site_json_path = site_dir / "site.json"
    site_output_dir = Path.home() / f"poc-site-{pole}-01"

    # 1. site.json 생성
    if args.dry_run:
        print(f"[DRY-RUN] write site.json -> {site_json_path}")
    else:
        _cmd_render_site_json(cfg, site_json_path)

    # 2. configure_site.py 실행 (카메라 RTSP 계정·비밀번호는 터미널에서 대화형 입력)
    if not args.skip_configure:
        configure_script = site_dir / "configure_site.py"
        if not args.dry_run and not configure_script.is_file():
            raise FileNotFoundError(f"configure_site.py가 없습니다: {configure_script}")
        conf_cmd = [
            sys.executable,
            "-B",
            str(configure_script),
            str(site_json_path),
            "--node",
            node_id,
            "--output",
            str(site_output_dir),
        ]
        if args.check_ports:
            conf_cmd.append("--check-ports")
        _run_or_print(conf_cmd, dry_run=args.dry_run, cwd=site_dir)

    # 3. install.py 실행 (--node-ips로 현장 Jetson 4대 IP 자동 반영)
    install_script = pkg_dir / "install.py"
    if not args.dry_run and not install_script.is_file():
        raise FileNotFoundError(f"install.py가 없습니다: {install_script}")
    inst_cmd = [
        sys.executable,
        "-B",
        str(install_script),
        "--node",
        node_id,
        "--dest",
        str(dest_dir),
        "--fleet-layout",
        str(site_output_dir / "fleet-layout.json"),
        "--node-ips",
        build_node_ips_arg(cfg),
    ]
    if cfg.jetson_control_plane_only or args.control_plane_only:
        inst_cmd.append("--control-plane-only")
    _run_or_print(inst_cmd, dry_run=args.dry_run, cwd=pkg_dir)

    # 4. 현재 설치 심볼릭 링크 갱신
    _run_or_print(["ln", "-sfn", str(dest_dir), str(current_link)], dry_run=args.dry_run)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="4폴 스마트폴 유동 환경(.env) 현장 설치 도구")
    sub = parser.add_subparsers(dest="command", required=True)

    def _add_env(p: argparse.ArgumentParser) -> None:
        p.add_argument("--env", type=Path, default=Path("site.env"), help="현장 환경 파일 경로 (기본: site.env)")

    p_show = sub.add_parser("show", help="site.env 검증 및 4폴 요약표 출력")
    _add_env(p_show)

    p_site = sub.add_parser("render-site-json", help="configure_site.py용 site.json 생성")
    _add_env(p_site)
    p_site.add_argument("--out", type=Path, required=True, help="출력할 site.json 경로")

    p_failover = sub.add_parser("render-minipc-failover", help="미니PC 폴별 다중 제어기 페일오버 설정 생성")
    _add_env(p_failover)
    p_failover.add_argument("--pole", choices=POLES, required=True)
    p_failover.add_argument("--secrets-dir", type=Path, default=Path.home() / "CCTV-Console-Secrets")
    p_failover.add_argument("--write-active", action="store_true", help=".template 대신 실제 활성 JSON 파일에 기록")

    p_minipc = sub.add_parser("install-minipc", help="미니PC 원클릭 설치(setup_poc_minipc.py) 실행")
    _add_env(p_minipc)
    p_minipc.add_argument("--pole", choices=POLES, required=True)
    p_minipc.add_argument("--bundle-dir", type=Path, help="미니PC 설치 번들 폴더 덮어쓰기")
    p_minipc.add_argument("--secrets-dir", type=Path, default=Path.home() / "CCTV-Console-Secrets")
    p_minipc.add_argument("--jetson-ca", type=Path)
    p_minipc.add_argument("--jetson-reader-token", type=Path)
    p_minipc.add_argument("--jetson-auto-token", type=Path)
    p_minipc.add_argument("--camera-inputs", type=Path, help="장비에 보관한 카메라 4대 주소·회전 ID JSON (0600)")
    p_minipc.add_argument("--no-systemd", action="store_true")
    p_minipc.add_argument(
        "--with-failover-templates",
        action="store_true",
        help="설치와 함께 다중 제어기 페일오버 템플릿(nodes/automatic)도 함께 생성",
    )
    p_minipc.add_argument("--dry-run", action="store_true", help="실제 실행 없이 명령만 출력")

    p_ssh = sub.add_parser("setup-ssh", help="Jetson에서 미니PC 4대 송신키 생성·등록·known_hosts 갱신")
    _add_env(p_ssh)
    p_ssh.add_argument("--skip-copy-id", action="store_true", help="대역만 바뀐 경우 키 재등록 생략, known_hosts만 갱신")
    p_ssh.add_argument("--dry-run", action="store_true", help="실제 실행 없이 명령만 출력")

    p_jetson = sub.add_parser("install-jetson", help="Jetson 4폴 설정 생성 및 패키지 설치 실행")
    _add_env(p_jetson)
    p_jetson.add_argument("--pole", choices=POLES, required=True)
    p_jetson.add_argument("--site-dir", type=Path, help="configure_site.py 폴더 덮어쓰기")
    p_jetson.add_argument("--pkg-dir", type=Path, help="install.py 폴더 덮어쓰기")
    p_jetson.add_argument("--dest", type=Path, help="설치 대상 폴더 덮어쓰기")
    p_jetson.add_argument("--check-ports", action="store_true", help="configure_site.py 실행 시 카메라 포트 점검 포함")
    p_jetson.add_argument("--skip-configure", action="store_true", help="이미 생성된 poc-site-<pole>-01 재사용")
    p_jetson.add_argument("--control-plane-only", action="store_true", help="제어 평면 전용 모드 활성화")
    p_jetson.add_argument("--dry-run", action="store_true", help="실제 실행 없이 명령만 출력")

    for name in ("prepare-control", "initialize-control", "start-member"):
        group = sub.add_parser(name)
        _add_env(group)
        group.add_argument("--dry-run", action="store_true")
        if name == "start-member":
            group.add_argument("--pole", choices=("a", "b", "c"), required=True)
            group.add_argument("--member", type=Path, required=True)
        else:
            group.add_argument("--output", type=Path, required=True)
        if name == "prepare-control":
            group.add_argument("--probes", type=Path, required=True)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_site_config(args.env)

    if args.command in ("prepare-control", "initialize-control", "start-member"):
        import field_cluster
        field_cluster.run(cfg, args, _run_or_print)
        return 0
    if args.command == "show":
        return _cmd_show(cfg)
    if args.command == "render-site-json":
        return _cmd_render_site_json(cfg, args.out)
    if args.command == "render-minipc-failover":
        return _cmd_render_minipc_failover(cfg, args.pole, args.secrets_dir, write_active=args.write_active)
    if args.command == "install-minipc":
        return _cmd_install_minipc(cfg, args)
    if args.command == "setup-ssh":
        return _cmd_setup_ssh(cfg, args)
    if args.command == "install-jetson":
        return _cmd_install_jetson(cfg, args)
    raise ValueError(f"알 수 없는 명령: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
