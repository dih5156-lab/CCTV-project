"""4폴 설치가 검증된 Jetson의 무인 기동용 systemd 인스턴스를 준비한다."""

import json
import os
import tempfile
from pathlib import Path


def unit_arg(path):
    if any(ord(c) < 32 or ord(c) == 127 for c in str(path)):
        raise ValueError("systemd 명령 인자에 제어 문자를 사용할 수 없습니다")
    # ExecStart에는 셸이 없지만 systemd 자체가 인자에서 환경변수와 % 지정자를 확장한다.
    value = str(path).replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%").replace("$", "$$")
    return f'"{value}"'


def render_units(cfg, pole, output, *, member_unit=None):
    """일반 사용자가 검사할 유닛만 발행하며 기존 서비스 변경은 별도 정비 단계에서 한다."""
    if pole not in ("a", "b", "c", "d") or cfg.jetson_user != "sawwave":
        raise ValueError("출고 Jetson의 serve.py는 sawwave 일반 계정과 폴 a/b/c/d가 필요합니다")
    if (pole in ("a", "b", "c")) != bool(member_unit):
        raise ValueError("A/B/C에만 기존 멤버 복구 유닛이 필요합니다")
    node = "jetson-" + pole
    current = Path(cfg.jetson_current_link).expanduser()
    if not current.is_absolute() or ".." in current.parts or any(ord(c) < 32 or ord(c) == 127 for c in str(current)):
        raise ValueError("현장 설치 링크에는 제어 문자가 없는 절대 경로가 필요합니다")
    check = json.loads((current / "install-check.json").read_bytes())
    policy = check.get("check") or {}
    if (check.get("node") != node or check.get("check_returncode") != 0
            or policy.get("layout") != "four-pole" or policy.get("status") != "POLICY_OK"):
        raise ValueError("이 폴에서 검증된 four-pole 설치 결과가 필요합니다")
    kit = current / "kit"
    policy_path = current / "four-pole-6fps-policy.json"
    sender = Path("/home/sawwave") / f"poc-site-{pole}-01/minipc-storage.json"
    client = Path("/home/sawwave/product-four-pole-auth-01/nodes") / node / "etcd-client"
    if not all(path.is_file() for path in (kit / "serve.py", kit / "auto_pole.py", kit / "bind_owner.py", policy_path)):
        raise ValueError("설치본의 제어기·자동 판단기·바인딩 도구·정책 파일을 확인하세요")
    # 기존 유닛과 인스턴스 이름을 공유해 같은 카메라와 포트를 다시 점유하는 두 번째 스택을 막는다.
    stack = f"cctv-edge-orchestration@{node}.service"
    auto = f"cctv-edge-auto@{node}.service"
    member = f"cctv-field-etcd@{node}.service"
    member_deps = f"Wants={member}\nAfter={member}\n" if member_unit else ""
    base = f"""[Service]
Type=simple
User=sawwave
Group=sawwave
WorkingDirectory={str(kit).replace('%', '%%')}
Restart=on-failure
RestartSec=5
UMask=0077
NoNewPrivileges=true
"""
    install = "\n[Install]\nWantedBy=multi-user.target\n"
    # 정족수가 없는 동안 재시도할 때마다 serve.py가 빈 분석 세션을 만들지 않게 한다.
    check_quorum = (f"ExecStartPre=/usr/bin/python3 -B {unit_arg(kit / 'bind_owner.py')} "
                    f"--node {node} --client {unit_arg(client)} --refresh\n")
    units = {
        stack: (f"[Unit]\nDescription=CCTV field orchestration ({node})\n"
                "Wants=network-online.target\nAfter=network-online.target docker.service\nRequires=docker.service\n"
                f"{member_deps}\n{base}SupplementaryGroups=docker\n{check_quorum}"
                f"ExecStart=/usr/bin/python3 -B {unit_arg(kit / 'serve.py')} --node {node} "
                f"--continuous --minipc-storage {unit_arg(sender)}\n"
                f"TimeoutStartSec=120\nTimeoutStopSec=240\nKillMode=mixed\n{install}"),
        auto: (f"[Unit]\nDescription=CCTV field automatic orchestration ({node})\n"
               f"Wants=network-online.target {stack}\nAfter=network-online.target {stack}\n\n{base}"
               f"ExecStart=/usr/bin/python3 -B {unit_arg(kit / 'auto_pole.py')} --node {node} "
               f"--daemon --policy-file {unit_arg(policy_path)}\nTimeoutStopSec=60\n{install}"),
    }
    if member_unit:
        units[member] = member_unit
    output = Path(output)
    if os.path.lexists(output):
        if (output.is_dir() and not output.is_symlink() and {p.name for p in output.iterdir()} == set(units)
                and all(not (output / name).is_symlink() and (output / name).is_file()
                        and (output / name).read_text() == value for name, value in units.items())):
            return output
        raise ValueError("기존 유닛과 다릅니다. 검토할 새 출력 폴더를 지정하세요")
    # 둘 중 한 파일만 준비된 상태에서 다음 설치 작업이 시작되지 않도록 한 번에 공개한다.
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "units"
        stage.mkdir(mode=0o700)
        for name, value in units.items():
            (stage / name).write_text(value, encoding="utf-8")
        stage.rename(output)
    return output
