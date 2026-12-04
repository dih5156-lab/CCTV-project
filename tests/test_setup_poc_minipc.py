"""현장 4폴 미니PC 원클릭 설치기(setup_poc_minipc.py)의 격리 설치·TLS SAN·단독 모드 검증."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


def _load_setup_module():
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "setup_poc_minipc",
        root / "deploy/minipc-storage/setup_poc_minipc.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_setup_poc_minipc_validation_and_mediamtx_render():
    mod = _load_setup_module()
    assert mod._validate_private_ipv4("192.168.0.21", "minipc") == "192.168.0.21"
    with pytest.raises(ValueError):
        mod._validate_private_ipv4("8.8.8.8", "minipc")
    with pytest.raises(ValueError):
        mod._validate_private_ipv4("127.0.0.1", "minipc")

    rtsp = mod._parse_rtsp_args(["b-1=rtsp://user:pw@192.168.0.111:554/stream1"], "b")
    assert rtsp == {"b-1": "rtsp://user:pw@192.168.0.111:554/stream1"}
    with pytest.raises(ValueError):
        mod._parse_rtsp_args(["a-1=rtsp://user:pw@192.168.0.101:554/stream1"], "b")

    yml = mod._render_mediamtx_yml("b", "192.168.0.22", 18889, rtsp)
    assert "webrtcAddress: 127.0.0.1:18889" in yml
    assert "webrtcAdditionalHosts: [192.168.0.22]" in yml
    assert "rtsp://user:pw@192.168.0.111:554/stream1" in yml
    assert "b-4:" in yml


def test_setup_poc_minipc_isolated_end_to_end_bundle(tmp_path):
    """실제 four-pole-minipc-release-20261130 번들이 있을 때 격리 HOME에서 전체 원클릭 설치와 단독 콘솔 HTTP 200을 검증한다."""
    rel = Path(
        "/home/sawwave/.codex/visualizations/2026/10/27/"
        "01a17abc-c0e3-7151-9c1c-423fcc04df31/four-pole-minipc-release-20261130"
    )
    if not (rel / "kit/prepare.py").is_file():
        pytest.skip("로컬 릴리스 번들 경로 없음")

    # 격리된 임시 번들 루트에 setup_poc_minipc.py를 배치하고 가짜 HOME에서 실행한다.
    mod = _load_setup_module()
    fake_home = tmp_path / "sawwaveminpc2"
    fake_home.mkdir(mode=0o700)
    ca_src = tmp_path / "ca.crt"
    ca_src.write_text("-----BEGIN CERTIFICATE-----\nFAKE\n-----END CERTIFICATE-----\n")
    tok_src = tmp_path / "reader.token"
    tok_src.write_text("r" * 40 + "\n")

    env = {**os.environ, "HOME": str(fake_home)}
    cmd = [
        sys.executable,
        "-B",
        str(Path(mod.__file__).resolve()),
        "--pole",
        "b",
        "--minipc-ip",
        "192.168.0.22",
        "--jetson-ip",
        "192.168.0.12",
        "--auto-session-cidr",
        "192.168.0.0/24",
        "--rtsp-url",
        "b-1=rtsp://cam:pw@192.168.0.111:554/stream1",
        "--no-systemd",
    ]
    # setup_poc_minipc.py는 자기 부모 폴더의 kit/을 읽으므로 rel의 사본 링크를 임시 번들에 둔다.
    staged_bundle = tmp_path / "usb-bundle"
    staged_bundle.mkdir(mode=0o700)
    (staged_bundle / "kit").symlink_to(rel / "kit")
    if (rel / "mediamtx-amd64").is_dir():
        (staged_bundle / "mediamtx-amd64").symlink_to(rel / "mediamtx-amd64")
    (staged_bundle / "setup_poc_minipc.py").write_bytes(Path(mod.__file__).read_bytes())
    cmd[2] = str(staged_bundle / "setup_poc_minipc.py")

    out = subprocess.check_output(cmd, env=env, text=True)
    result = json.loads(out)
    assert result["status"] == "POC_MINIPC_READY"
    assert result["pole"] == "pole-b"
    assert result["https_url"] == "https://192.168.0.22:8443/console"
    assert result["standalone_mode"] is True
    assert result["mediamtx_configured"] is True

    # TLS 인증서에 현장 IP(192.168.0.22)가 SAN으로 들어갔는지 확인한다.
    san = subprocess.check_output(
        ["openssl", "x509", "-in", str(fake_home / "CCTV-Console-Secrets/tls-cert.pem"), "-noout", "-ext", "subjectAltName"],
        text=True,
    )
    assert "IP Address:192.168.0.22" in san

    # console.env에 개발용 .176 게이트웨이가 전혀 없고 단독 콘솔 경로가 준비됐는지 확인한다.
    env_text = (fake_home / "CCTV-Console-Secrets/console.env").read_text(encoding="utf-8")
    assert "192.168.88.176" not in env_text
    assert "ARCHIVE_EDGE_GATEWAY_CONFIG" not in env_text
    assert "ARCHIVE_AUTO_SESSION_CIDRS=192.168.0.0/24" in env_text

    # 4개 systemd 유닛(콘솔·프록시·MediaMTX·30일 정리 타이머)이 모두 로컬 127.0.0.1:18889 기준으로 생성됐는지 검증한다.
    unit_dir = fake_home / ".config/systemd/user"
    for name in (
        "cctv-minipc-console.service",
        "cctv-minipc-tls-proxy.service",
        "cctv-minipc-mediamtx.service",
        "cctv-minipc-prune.service",
        "cctv-minipc-prune.timer",
    ):
        assert (unit_dir / name).is_file()
    proxy_text = (unit_dir / "cctv-minipc-tls-proxy.service").read_text(encoding="utf-8")
    assert "--webrtc-upstream-host 127.0.0.1 --webrtc-upstream-port 18889" in proxy_text

    # 다른 시험의 모듈 캐시가 설치본을 가리지 않도록 별도 인터프리터에서 콘솔을 확인한다.
    subprocess.run([sys.executable, "-I", "-B", __file__, str(fake_home)], env=env, check=True)


def check_installed_console(fake_home):
    sys.path.insert(0, str(fake_home / "CCTV-Console-UI"))
    import archive_api as api

    cfg = api.load_env_file(fake_home / "CCTV-Console-Secrets/console.env")
    token = api._read_cli_token_file(Path(cfg["ARCHIVE_TOKEN_FILE"]))
    app = api.ArchiveAPI(
        Path(cfg["ARCHIVE_ROOT"]),
        token,
        console_file=Path(cfg["ARCHIVE_CONSOLE_FILE"]),
        live_config=Path(cfg["ARCHIVE_LIVE_CONFIG"]),
    )
    statuses = []
    html = b"".join(app({"REQUEST_METHOD": "GET", "PATH_INFO": "/console", "QUERY_STRING": ""}, lambda s, _: statuses.append(s)))
    assert statuses[0].startswith("200")
    assert b'data-standalone-console="enabled"' in html
    assert b'data-live-streams="enabled"' in html

    statuses.clear()
    summary = json.loads(
        b"".join(
            app(
                {"REQUEST_METHOD": "GET", "PATH_INFO": "/api/v1/archive/summary", "QUERY_STRING": "", "HTTP_AUTHORIZATION": "Bearer " + token},
                lambda s, _: statuses.append(s),
            )
        )
    )
    assert statuses[0].startswith("200")
    assert summary["success"] is True and isinstance(summary["hourly_today"], list)


if __name__ == "__main__":
    check_installed_console(Path(sys.argv[1]))
