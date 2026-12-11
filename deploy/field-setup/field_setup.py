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
import fcntl
import ipaddress
import json
import os
import re
import shlex
import stat
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

POLES = ("a", "b", "c", "d")
# 출고 기본 실물 보드 4대의 /etc/machine-id. 일부 폴만 예비 보드로 바꿀 때 중복 검출 기준으로 함께 사용한다.
DEFAULT_MACHINE_IDS = {
    "a": "0083100c0568429ea5d00c5a94d78708",
    "b": "4cf640793258424f8ac8ddfc0b1fe89f",
    "c": "ea81b569259f4827a7b64ff9f1d74250",
    "d": "59be8f28d3464359bdff443a8a09da55",
}
_VAR_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)")
_USER_PATTERN = re.compile(r"^[a-z_][a-z0-9_-]{0,31}$")
_MACHINE_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
_SAFE_DIR_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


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
    jetson_machine_id: str | None = None
    jetson_venv: str | None = None
    jetson_template_dir: str | None = None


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
    sensor_mqtt_host: str = ""
    sensor_mqtt_port: int = 1883
    sensor_mqtt_topics: str = "+/+/up"
    sensor_mqtt_username: str = ""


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


def _optional_machine_id(value: str | None, label: str) -> str | None:
    if value is None or not value.strip():
        return None
    cleaned = value.strip()
    if not _MACHINE_ID_PATTERN.fullmatch(cleaned):
        raise ValueError(f"{label}은(는) 32자리 소문자 16진수(/etc/machine-id)여야 합니다: {value!r}")
    return cleaned


def _optional_safe_dir_name(value: str | None, label: str) -> str | None:
    if value is None or not value.strip():
        return None
    cleaned = value.strip()
    if not _SAFE_DIR_PATTERN.fullmatch(cleaned):
        raise ValueError(f"{label}은(는) 경로 구분자가 없는 단일 폴더명이어야 합니다: {value!r}")
    return cleaned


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
    seen_machine_ids: dict[str, str] = {}
    for pole in POLES:
        up = pole.upper()
        jetson_ip = _register_ip(_get(f"JETSON_{up}_IP"), f"JETSON_{up}_IP")
        minipc_ip = _register_ip(_get(f"MINIPC_{up}_IP"), f"MINIPC_{up}_IP")
        minipc_user = _require_username(_get(f"MINIPC_{up}_USER"), f"MINIPC_{up}_USER")
        jetson_machine_id = _optional_machine_id(env.get(f"JETSON_{up}_MACHINE_ID"), f"JETSON_{up}_MACHINE_ID")
        jetson_venv = _optional_safe_dir_name(env.get(f"JETSON_{up}_VENV"), f"JETSON_{up}_VENV")
        jetson_template_dir = _optional_safe_dir_name(
            env.get(f"JETSON_{up}_TEMPLATE_DIR"), f"JETSON_{up}_TEMPLATE_DIR"
        )
        effective_mid = jetson_machine_id or DEFAULT_MACHINE_IDS[pole]
        mid_label = f"JETSON_{up}_MACHINE_ID" + ("" if jetson_machine_id else "(기본값)")
        if effective_mid in seen_machine_ids:
            raise ValueError(
                f"중복된 Jetson machine_id입니다: {effective_mid} ({seen_machine_ids[effective_mid]} vs {mid_label})"
            )
        seen_machine_ids[effective_mid] = mid_label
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
            jetson_machine_id=jetson_machine_id,
            jetson_venv=jetson_venv,
            jetson_template_dir=jetson_template_dir,
        )

    # 제어기 서비스·통신 인증과 미니PC 조회 경로는 같은 고정 포트를 사용한다.
    controller_port = _require_port(_get("JETSON_CONTROLLER_PORT", "18443"), "JETSON_CONTROLLER_PORT")
    if controller_port != 18443:
        raise ValueError("현장 Jetson 제어기는 JETSON_CONTROLLER_PORT=18443 설정이 필요합니다")
    home_dir = (base_env or os.environ).get("HOME", str(Path.home()))
    sensor_mqtt_host = env.get("SENSOR_MQTT_HOST", "").strip()
    if sensor_mqtt_host and (
        any(ch.isspace() for ch in sensor_mqtt_host) or not re.fullmatch(r"[A-Za-z0-9._:-]{1,253}", sensor_mqtt_host)
    ):
        raise ValueError(f"SENSOR_MQTT_HOST 형식이 잘못되었습니다: {sensor_mqtt_host!r}")
    sensor_mqtt_port = _require_port(_get("SENSOR_MQTT_PORT", "1883"), "SENSOR_MQTT_PORT")
    sensor_mqtt_topics = _get("SENSOR_MQTT_TOPICS", "+/+/up")
    sensor_mqtt_username = env.get("SENSOR_MQTT_USERNAME", "").strip()
    return SiteConfig(
        subnet_prefix=subnet_prefix,
        auto_session_cidr=auto_cidr,
        operator_auto_cidr=op_cidr,
        jetson_user=jetson_user,
        jetson_controller_port=controller_port,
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
        minipc_bundle_dir=_get("MINIPC_BUNDLE_DIR", f"{home_dir}/minipc-four-pole-poc-20261209-field"),
        jetson_site_dir=_get("JETSON_SITE_DIR", f"{home_dir}/poc-setup/hitron-20261126"),
        jetson_pkg_dir=_get("JETSON_PKG_DIR", f"{home_dir}/poc-setup/hitron-20261209/field-authority-drain-20261209"),
        jetson_install_dest=_get("JETSON_INSTALL_DEST", f"{home_dir}/four-pole-20261209"),
        jetson_current_link=_get("JETSON_CURRENT_LINK", f"{home_dir}/four-pole-current"),
        jetson_control_plane_only=_parse_bool(env.get("JETSON_CONTROL_PLANE_ONLY", "0")),
        poles=poles,
        sensor_mqtt_host=sensor_mqtt_host,
        sensor_mqtt_port=sensor_mqtt_port,
        sensor_mqtt_topics=sensor_mqtt_topics,
        sensor_mqtt_username=sensor_mqtt_username,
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


def build_node_machine_ids_arg(cfg: SiteConfig) -> str:
    """예비 보드 교체·스왑이 지정된 폴만 `install.py --node-machine-ids` 인자 문자열로 생성한다."""
    return ",".join(
        f"{cfg.poles[p].jetson_id}={cfg.poles[p].jetson_machine_id}"
        for p in POLES
        if cfg.poles[p].jetson_machine_id
    )


def build_node_venvs_arg(cfg: SiteConfig) -> str:
    """가상환경 오버라이드가 지정된 폴만 `install.py --node-venvs` 인자 문자열로 생성한다."""
    return ",".join(
        f"{cfg.poles[p].jetson_id}={cfg.poles[p].jetson_venv}"
        for p in POLES
        if cfg.poles[p].jetson_venv
    )


def build_node_template_dirs_arg(cfg: SiteConfig) -> str:
    """템플릿 폴더 오버라이드가 지정된 폴만 `install.py --node-template-dirs` 인자 문자열로 생성한다."""
    return ",".join(
        f"{cfg.poles[p].jetson_id}={cfg.poles[p].jetson_template_dir}"
        for p in POLES
        if cfg.poles[p].jetson_template_dir
    )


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
        overrides = [
            f"{label}={val}"
            for label, val in (
                ("machine_id", p.jetson_machine_id),
                ("venv", p.jetson_venv),
                ("template_dir", p.jetson_template_dir),
            )
            if val
        ]
        if overrides:
            print(f"         Overrides: {', '.join(overrides)}")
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
        # 숫자 주소만 전달하고 실제 RTSP 자격은 미니PC의 비공개 입력 파일에서 읽는다.
        "--field-camera-hosts",
        *(cam["host"] for cam in pole_cfg.cameras),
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
    sensor_host = (args.sensor_mqtt_host or cfg.sensor_mqtt_host).strip()
    if sensor_host:
        cmd.extend(
            [
                "--sensor-mqtt-host",
                sensor_host,
                "--sensor-mqtt-port",
                str(cfg.sensor_mqtt_port),
                "--sensor-mqtt-topics",
                cfg.sensor_mqtt_topics,
            ]
        )
        if cfg.sensor_mqtt_username:
            cmd.extend(["--sensor-mqtt-username", cfg.sensor_mqtt_username])
        if args.sensor_mqtt_password_file:
            cmd.extend(["--sensor-mqtt-password-file", str(args.sensor_mqtt_password_file.expanduser().absolute())])
    elif args.sensor_mqtt_password_file:
        raise ValueError("--sensor-mqtt-password-file은 SENSOR_MQTT_HOST 또는 --sensor-mqtt-host와 함께 지정하세요")
    if args.sensor_devices_file:
        cmd.extend(["--sensor-devices-file", str(args.sensor_devices_file.expanduser().absolute())])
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

    hosts = [cfg.poles[pole].minipc_ip for pole in POLES]

    def register_and_check(pins: Path) -> None:
        # 공개키를 복사할 때도 최종 송신과 똑같은 신뢰 파일만 사용한다.
        escaped = str(pins).replace("%", "%%").replace("\\", "\\\\").replace('"', '\\"')
        options = ["-F", "/dev/null", "-o", "StrictHostKeyChecking=yes",
                   "-o", "GlobalKnownHostsFile=/dev/null", "-o", "UpdateHostKeys=no",
                   "-o", "HostKeyAlgorithms=ssh-ed25519", "-o", "ConnectTimeout=5",
                   "-o", f'UserKnownHostsFile="{escaped}"']
        if not identity.exists():
            if not args.dry_run:
                identity.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            _run_or_print(["ssh-keygen", "-t", "ed25519", "-N", "", "-f", str(identity)],
                          dry_run=args.dry_run)
        for pole in POLES:
            config = cfg.poles[pole]
            target = f"{config.minipc_user}@{config.minipc_ip}"
            if not args.skip_copy_id:
                _run_or_print(["ssh-copy-id", "-i", str(pub_key), *options, target], dry_run=args.dry_run)
            _run_or_print(["ssh", *options, "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes",
                           "-i", str(identity), target, "true"], dry_run=args.dry_run)

    if args.dry_run:
        print("[DRY-RUN] 기존 미니PC 키 또는 현장 검증 공개키 대장을 확인한 후 네 장비를 인증합니다.")
        register_and_check(known_hosts)
        return 0

    # 최초 신뢰는 현장 대장의 공개키에서 가져오며 네트워크 조회로 대신하지 않는다.
    inventory = {}
    if args.trusted_hosts:
        for line in args.trusted_hosts.expanduser().read_text().splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            fields = line.split()
            if (len(fields) < 3 or fields[0] not in hosts or fields[1] != "ssh-ed25519"
                    or fields[0] in inventory):
                raise ValueError("현장 공개키 대장에는 각 미니PC의 IP와 Ed25519 공개키 한 줄이 필요합니다")
            inventory[fields[0]] = fields[2]
        if set(inventory) != set(hosts):
            raise ValueError("현장 공개키 대장에 네 미니PC가 모두 있어야 합니다")

    def read_active() -> bytes | None:
        # 장치·FIFO·심볼릭 링크를 키 파일로 사용하거나 읽는 도중 대기하지 않는다.
        try:
            fd = os.open(known_hosts, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except FileNotFoundError:
            return None
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError("미니PC 신뢰 파일은 일반 파일이어야 합니다")
            with os.fdopen(fd, "rb", closefd=False) as stream:
                return stream.read()
        finally:
            os.close(fd)

    known_hosts.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    # 동시 설치가 서로의 신뢰 파일을 덮지 않도록 동일 경로의 검사와 교체를 직렬화한다.
    lock = known_hosts.with_name(known_hosts.name + ".lock")
    lock_flags = os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(lock, lock_flags, 0o600), "rb") as guard:
        if not stat.S_ISREG(os.fstat(guard.fileno()).st_mode):
            raise ValueError("미니PC 신뢰 파일 잠금에는 일반 파일이 필요합니다")
        fcntl.flock(guard, fcntl.LOCK_EX)
        original = read_active()
        with tempfile.TemporaryDirectory(dir=known_hosts.parent) as tempdir:
            staged = Path(tempdir) / "known_hosts"
            staged.touch(mode=0o600)
            staged.write_bytes(original or b"")
            extra = []
            for host in hosts:
                # 해시 처리된 기존 호스트명과 별칭도 OpenSSH 규칙에 맞춰 조회한다.
                found = subprocess.run(["ssh-keygen", "-F", host, "-f", str(staged)],
                                       capture_output=True, text=True)
                if found.returncode == 0:
                    if inventory:
                        entries = [line.split() for line in found.stdout.splitlines()
                                   if line and not line.startswith("#")]
                        keys = {row[2] for row in entries if len(row) >= 3 and row[1] == "ssh-ed25519"}
                        if keys != {inventory[host]}:
                            raise ValueError(f"{host}: 기존 호스트키가 현장 공개키 대장과 다릅니다")
                elif found.returncode == 1 and not found.stderr.strip():
                    if host not in inventory:
                        raise ValueError(f"{host}: 최초 등록에는 --trusted-hosts 현장 공개키 대장이 필요합니다")
                    extra.append(f"{host} ssh-ed25519 {inventory[host]}")
                else:
                    raise ValueError(f"{host}: 기존 호스트키를 읽을 수 없습니다")
            if extra:
                with staged.open("ab") as stream:
                    if original and not original.endswith(b"\n"):
                        stream.write(b"\n")
                    stream.write(("\n".join(extra) + "\n").encode())
            register_and_check(staged)
            if read_active() != original:
                raise ValueError("인증 도중 기존 미니PC 신뢰 파일이 변경됐습니다. 최신 대장 확인이 필요합니다")
            if extra:
                os.replace(staged, known_hosts)

    return 0


def _cmd_install_jetson(cfg: SiteConfig, args: argparse.Namespace) -> int:
    pole = args.pole
    node_id = cfg.poles[pole].jetson_id
    site_dir = Path(args.site_dir or cfg.jetson_site_dir).expanduser()
    pkg_dir = Path(args.pkg_dir or cfg.jetson_pkg_dir).expanduser()
    dest_dir = Path(args.dest or cfg.jetson_install_dest).expanduser().absolute()
    current_link = Path(cfg.jetson_current_link).expanduser()
    if os.path.lexists(current_link) and not current_link.is_symlink():
        raise ValueError(f"현장 실행 링크 위치에 기존 파일 또는 디렉터리가 있습니다: {current_link}")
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
    for flag, value in (
        ("--node-machine-ids", build_node_machine_ids_arg(cfg)),
        ("--node-venvs", build_node_venvs_arg(cfg)),
        ("--node-template-dirs", build_node_template_dirs_arg(cfg)),
    ):
        if value:
            inst_cmd.extend([flag, value])
    if cfg.jetson_control_plane_only or args.control_plane_only:
        inst_cmd.append("--control-plane-only")
    _run_or_print(inst_cmd, dry_run=args.dry_run, cwd=pkg_dir)

    # GNU ln의 -T로 동명의 디렉터리 안에 링크를 만들고 배포가 성공하는 일을 막는다.
    _run_or_print(["ln", "-sfnT", str(dest_dir), str(current_link)], dry_run=args.dry_run)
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
    p_minipc.add_argument("--sensor-mqtt-host", help="로컬 saw-enc(127.0.0.1) 등 센서 MQTT 브로커 주소 덮어쓰기")
    p_minipc.add_argument("--sensor-mqtt-password-file", type=Path, help="센서 MQTT 비밀번호 파일 (0600)")
    p_minipc.add_argument("--sensor-devices-file", type=Path, help="센서 장비명 매핑 JSON (sensor-devices.json)")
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
    p_ssh.add_argument("--trusted-hosts", type=Path,
                       help="장비에서 검증한 공개키 대장(미니PC IP ssh-ed25519 공개키, 네 줄)")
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

    p_units = sub.add_parser("render-services", help="설치된 폴의 부팅용 systemd 유닛 생성")
    _add_env(p_units)
    p_units.add_argument("--pole", choices=POLES, required=True)
    p_units.add_argument("--output", type=Path, required=True)
    p_units.add_argument("--member", type=Path, help="A/B/C의 기존 현장 멤버 디렉터리")

    p_assign = sub.add_parser("assign-origin", help="준비된 신규 현장의 자기 폴 카메라 4개 최초 배정")
    _add_env(p_assign)
    p_assign.add_argument("--pole", choices=POLES, required=True)

    for name in ("prepare-control", "initialize-control", "start-member", "resume-member"):
        group = sub.add_parser(name)
        _add_env(group)
        group.add_argument("--dry-run", action="store_true")
        if name in ("start-member", "resume-member"):
            group.add_argument("--pole", choices=("a", "b", "c"), required=True)
            group.add_argument("--member", type=Path, required=True)
        else:
            group.add_argument("--output", type=Path, required=True)
        if name == "prepare-control":
            group.add_argument("--probes", type=Path, required=True)
        if name == "resume-member":
            group.add_argument("--supervise", action="store_true", help="systemd에서 기존 멤버 종료를 감시")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_site_config(args.env)

    if args.command == "assign-origin":
        import field_assign

        field_assign.run(cfg, args.pole)
        return 0
    if args.command == "render-services":
        from field_member import member_unit
        from field_services import render_units

        if (args.pole in ("a", "b", "c")) != (args.member is not None):
            parser.error("A/B/C에는 --member가 필요하고 D에는 지정할 수 없습니다")
        unit = member_unit(cfg, args.pole, args.member, args.env) if args.member else None
        print(render_units(cfg, args.pole, args.output, member_unit=unit))
        return 0
    if args.command in ("prepare-control", "initialize-control", "start-member", "resume-member"):
        import field_cluster
        try:
            return field_cluster.run(cfg, args, _run_or_print) or 0
        except (FileNotFoundError, PermissionError, ValueError, KeyError) as exc:
            if args.command != "resume-member":
                raise
            print(f"현장 멤버 복구 중단: {exc}", file=sys.stderr)
            return 78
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
