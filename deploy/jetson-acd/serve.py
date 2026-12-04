"""A/C/D의 네 채널 감독자를 제한 시간 기동하고 자기 자식만 회수한다."""

import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import platform
import re
import signal
import socket
import sqlite3
import stat
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from topology import (
    CAMERA_ORIGINS,
    CAMERAS,
    CURRENT,
    DOMAIN,
    LAYOUT,
    NODES,
    RUNTIME,
    TARGET,
    cluster_identity,
    expected_product,
    peer_ips,
)

IMAGE = "ros@sha256:def377f78b58f925e26a2f1f082708d5efed8a602ed43f66449c73618df349a9"

HERE = Path(__file__).resolve().parent
_, BOOT_ID = cluster_identity()
MAX_MINIPC_DRAIN_PASSES = 16


def render_fastdds_xml(template_text, ips):
    """fleet.json의 실제 4노드 IP로 FastDDS initialPeersList를 렌더링한다."""
    locators = "".join(
        f"\n            <locator><udpv4><address>{ip}</address></udpv4></locator>"
        for ip in ips
    )
    rendered, count = re.subn(
        r"<initialPeersList>.*?</initialPeersList>",
        f"<initialPeersList>{locators}\n          </initialPeersList>",
        template_text,
        count=1,
        flags=re.DOTALL,
    )
    if count != 1:
        raise ValueError("fastdds.template.xml에 initialPeersList가 없습니다")
    return rendered


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def write_private_json(path, value):
    # 호출자의 umask와 무관하게 미니PC 송신 설정과 마감 기록을 소유자 전용(0600)으로 생성한다.
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def _private_regular_file(path):
    candidate = Path(path)
    info = candidate.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise ValueError("비공개 일반 파일(0600)이 필요합니다")
    return candidate


def _load_sender_module(script_path):
    spec = importlib.util.spec_from_file_location("_acd_minipc_sender", script_path)
    if spec is None or spec.loader is None:
        raise ValueError("미니PC 송신 모듈 적재 실패")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare_minipc_template(path, application, cameras=CAMERAS):
    """네 채널 감독자가 공유할 미니PC 세션 템플릿과 SSH 비밀파일 경계를 사전 검증한다."""
    script_path = Path(application) / "scripts/ops/sync_minipc_storage.py"
    runner_path = Path(application) / "runners/run_edge_orchestration.py"
    if not script_path.is_file() or not runner_path.is_file():
        raise ValueError("준비된 application에 미니PC 송신 스크립트가 없습니다")
    if "--minipc-storage" not in runner_path.read_text(encoding="utf-8"):
        raise ValueError("준비된 실행기가 --minipc-storage 옵션을 아직 지원하지 않습니다")
    template = json.loads(_private_regular_file(path).read_text(encoding="utf-8"))
    if (not isinstance(template, dict) or template.get("sources")
            or template.get("product_outbox") or template.get("appearance_database")):
        raise ValueError("미니PC 세션 템플릿에는 고정 입력을 둘 수 없습니다")
    mappings = template.get("path_mappings") or {}
    if not isinstance(mappings, dict) or any(
        not isinstance(k, str) or not isinstance(v, str) for k, v in mappings.items()
    ):
        raise ValueError("미니PC path_mappings 형식 오류")
    raw_roots = template.get("image_roots") or []
    if not isinstance(raw_roots, list) or any(not isinstance(item, str) or not item for item in raw_roots):
        raise ValueError("미니PC image_roots 형식 오류")
    image_roots = []
    for item in raw_roots:
        resolved = Path(item).resolve(strict=True)
        if not resolved.is_dir():
            raise ValueError("미니PC image_roots는 실제 디렉터리여야 합니다")
        if str(resolved) not in image_roots:
            image_roots.append(str(resolved))
    routes = template.get("camera_destinations")
    if LAYOUT == "four-pole":
        # 목적지는 처리 장비가 아니라 카메라 원소속으로 확장해 기존 송신기에 전달한다.
        sites = template.get("pole_destinations")
        if routes is not None or not isinstance(sites, dict) or set(sites) != set(NODES):
            raise ValueError("4폴별 미니PC 목적지 필요")
        for node, route in sites.items():
            if not isinstance(route, dict) or route.get("origin_id") != "pole-" + node[-1]:
                raise ValueError("미니PC 목적지 원소속 불일치")
        routes = {cam: sites[CAMERA_ORIGINS[cam]] for cam in cameras}
    if not isinstance(routes, dict) or not set(cameras).issubset(routes):
        raise ValueError("네 채널 전체의 미니PC 목적지가 필요합니다")
    sender = _load_sender_module(script_path)
    normalized_routes = {}
    for camera in cameras:
        sender.route_product({
            "sources": {},
            "path_mappings": dict(mappings),
            "image_roots": list(image_roots),
            "camera_destinations": routes,
            "product_outbox": {"camera_id": camera},
        })
        route = dict(routes[camera])
        _private_regular_file(route["identity_file"])
        known_hosts = Path(route["known_hosts"])
        known_info = known_hosts.lstat()
        if not stat.S_ISREG(known_info.st_mode) or known_info.st_size <= 0:
            raise ValueError("미니PC known_hosts 일반 파일이 필요합니다")
        normalized_routes[camera] = route
    if LAYOUT == "four-pole" and len({(v["ssh_target"], v["remote_root"]) for v in sites.values()}) != len(NODES):
        raise ValueError("4폴의 저장 목적지가 중복됩니다")
    return {
        "sources": {},
        "path_mappings": dict(mappings),
        "image_roots": image_roots,
        "camera_destinations": normalized_routes,
    }


def build_minipc_camera_config(template, role_dir, runtime_dir=None):
    """카메라 감독자별 state_dir/lock 충돌을 막기 위해 전용 0600 설정과 0700 상태 폴더를 만든다."""
    role_dir = Path(role_dir)
    state_dir = role_dir / "minipc-state"
    state_dir.mkdir(mode=0o700)
    roots = list(template["image_roots"])
    if runtime_dir is not None and (Path(runtime_dir) / "work").is_dir():
        work_dir = str((Path(runtime_dir) / "work").resolve(strict=True))
        if work_dir not in roots:
            roots.append(work_dir)
    config_path = role_dir / "minipc-storage.json"
    write_private_json(config_path, {
        "sources": {},
        "path_mappings": dict(template["path_mappings"]),
        "image_roots": roots,
        "state_dir": str(state_dir),
        "camera_destinations": {k: dict(v) for k, v in template["camera_destinations"].items()},
    })
    return config_path


def verify_compact_request_support(root):
    """요청 원문 축소 이후 구형 비호환 사본으로 되돌려 기동하는 실수를 사전 차단한다."""
    compat_path = Path(root) / "READER_COMPATIBILITY.json"
    compat = json.loads(_private_regular_file(compat_path).read_text(encoding="utf-8"))
    if compat.get("fleet_compatible") is not True or compat.get("writer_format") != "receive command_sha256":
        raise ValueError("공통 기동 사본의 축소형 요청 호환(fleet_compatible) 미활성화")
    storage_files = [
        Path(root) / line.split("  ", 1)[1]
        for line in (Path(root) / "SHA256SUMS").read_text().splitlines()
        if line.split("  ", 1)[1].endswith("/partitioned_storage.py")
    ]
    if not storage_files:
        raise ValueError("준비 사본에 partitioned_storage.py가 없습니다")
    for path in storage_files:
        source = path.read_text(encoding="utf-8")
        if "'command_sha256'" not in source or "dict(command_sha256=" not in source:
            raise ValueError("준비 사본에 command_sha256 읽기·쓰기 지원이 없습니다")


def verify_files(root):
    root = Path(root)
    for line in (root / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("잘못된 무결성 목록")
        if hashlib.sha256((root / relative).read_bytes()).hexdigest() != digest:
            raise ValueError("준비 소스 SHA 불일치")
    if (root / "READER_COMPATIBILITY.json").exists():
        verify_compact_request_support(root)


def host_environment(home, application, integration):
    # 운영/ROS 셸의 설정이 제품 자식에 섞이지 않도록 필요한 기본값만 전달한다.
    return {"HOME": str(home), "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "LANG": "C.UTF-8", "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": f"{application}:{integration}"}


class Session:
    def __init__(self, node, home=None, *, minipc_storage=None):
        self.node = node
        self.home = Path.home() if home is None else Path(home)
        identity = NODES[node]
        self.ip, self.machine, source = identity["last_reported_ip"], identity["machine_id"], identity["client"]
        self.source = self.home / source
        self.prepared = CURRENT.resolve(strict=True)
        if self.prepared != expected_product(node, self.home):
            raise ValueError("공통 기동 경로가 검증된 장비 사본과 다릅니다")
        self.application = self.prepared / "application"
        self.integration = HERE / "vendor"
        self.auth = TARGET / "nodes" / node
        self.auth_tool = HERE
        self.services = {camera: 18444 + index for index, camera in enumerate(CAMERAS)}
        self.runtimes = {camera: RUNTIME / camera for camera in CAMERAS}
        self.runner = self.application / "runners/run_edge_orchestration.py"
        # A·B는 deepstream71, C·D는 cctv-ds71 전용 제품 가상환경을 사용한다.
        self.python = self.home / (
            "venvs/deepstream71/bin/python3"
            if node in ("jetson-a", "jetson-b")
            else "venvs/cctv-ds71/bin/python3"
        )
        self.env = host_environment(self.home, self.application, self.integration)
        self.minipc_storage = None if minipc_storage is None else Path(minipc_storage)
        self.minipc_template = None
        self.minipc_configs = {}
        self.minipc_drain_ok = True
        self.receipt_positions = {}
        self.stop = threading.Event()
        self.processes = {}
        self.containers = {}
        self.root = None
        self.lock = None
        self.refresh_error = None
        self.refresh_thread = None
        self.deadline = None
        # systemd 상시 모드(--continuous)는 20분 제한·임시 중계 만료 검사를 생략하고, docker 그룹 권한 시 sudo 없이 실행한다.
        self.continuous = False
        self.docker_prefix = ["sudo", "-n", "docker"]

    def command(self, args, *, timeout=30):
        return subprocess.run([str(x) for x in args], check=True, timeout=timeout,
                              capture_output=True, env=self.env)

    def _detect_docker_prefix(self):
        # systemd SupplementaryGroups=docker 환경에서는 sudo 없이 직접 docker를 호출해 NoNewPrivileges를 유지한다.
        try:
            self.command(["docker", "info"])
            return ["docker"]
        except (OSError, subprocess.SubprocessError):
            self.command(["sudo", "-n", "true"])
            return ["sudo", "-n", "docker"]

    def preflight(self):
        if os.geteuid() == 0 or self.home != Path("/home/sawwave"):
            raise ValueError("sawwave 일반 사용자로 실행하세요")
        if platform.machine() != "aarch64" or Path("/etc/machine-id").read_text().strip() != self.machine:
            raise ValueError("대상 장비 불일치")
        addresses = self.command(["hostname", "-I"]).stdout.decode().split()
        if self.ip not in addresses:
            raise ValueError("주소 변경: 인증서/접속 설정을 먼저 갱신해야 합니다")
        verify_files(HERE)
        verify_files(self.prepared)
        identity = json.loads((self.auth / "node.json").read_text())
        if any(identity.get(k) != v for k, v in {"node_id": self.node, "machine_id": self.machine,
                                                "ip": self.ip, "domain_id": DOMAIN}.items()):
            raise ValueError("인증 묶음 장비 정보 불일치")
        self.docker_prefix = self._detect_docker_prefix()
        image = self.command([*self.docker_prefix, "image", "inspect", IMAGE,
                              "--format", "{{.Architecture}}"])
        if image.stdout.strip() != b"arm64":
            raise ValueError("고정 ROS ARM64 이미지 필요")
        # 기존 제품 모델·manifest 검증은 감독자와 같은 구현을 사용한다.
        for path in (self.integration, self.application):
            sys.path.insert(0, str(path))
        from src.services.edge_service import ServiceManifest
        if getattr(self, "continuous", False):
            # 상시 서비스 모드는 29분 임시 중계 만료 창에 묶이지 않는다.
            self.input_expires_at = None
        else:
            # 입력 유효시간도 실제 카메라 설정과 같은 실행 세대에서 읽는다.
            window = json.loads((RUNTIME / "input-window.json").read_text())
            if not time.time() + 60 < window["expires_at"] <= time.time() + 1800:
                raise ValueError("중계 유효시간 부족 또는 만료")
            self.input_expires_at = window["expires_at"]
        metrics_ports = []
        for camera, runtime in self.runtimes.items():
            manifest = ServiceManifest(runtime / "manifest.json")
            manifest.verify_models()
            if manifest.data["camera_id"] != camera or manifest.data["manifest_id"] != "product-pose-helmet-v1":
                raise ValueError("네 채널 시험 manifest 불일치")
            if Path(manifest.data["argv"][0]).resolve(strict=True) != self.python.resolve(strict=True):
                raise ValueError("제품 전용 Python 불일치")
            # 준비 후 구형 채널 사본으로 경로가 되돌아간 경우 제품 기동 전에 중단한다.
            if LAYOUT == "four-pole" and manifest.data["argv"][1:3] != ["-B", str(self.application / "main.py")]:
                raise ValueError(f"{camera}: 공통 제품 실행 스크립트 불일치")
            metrics_ports.append(manifest.port)
        if len(set(metrics_ports)) != len(metrics_ports):
            raise ValueError("카메라별 metrics 포트 중복")
        if getattr(self, "minipc_storage", None) is not None:
            self.minipc_template = prepare_minipc_template(
                self.minipc_storage, self.application, tuple(self.services)
            )
        for ip, port in [(self.ip, 18443), *[(self.ip, p) for p in self.services.values()], *[("127.0.0.1", p) for p in metrics_ports]]:
            with socket.socket() as sock:
                sock.bind((ip, port))
        self.lock = (self.home / ".product-ab-launch.lock").open("a")
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.root = Path(tempfile.mkdtemp(prefix="product-acd-" + self.node + "-", dir=self.home))
        # 새로 기동한 세션만 자동 복구해 과거 현장 시험 자료의 재송신을 막는다.
        (self.root / "minipc-recovery-enabled").touch(mode=0o600, exist_ok=False)
        print("로그 위치:", self.root, flush=True)
        for name in ("controller", *["service-" + camera for camera in self.services]):
            (self.root / name).mkdir(mode=0o700)
        write_json(self.root / "session.json", {"node_id": self.node, "ip": self.ip,
                   "machine_id": self.machine, "started_at": time.time(), "limit_seconds": getattr(self, "limit_seconds", 1200)})
        template = (HERE / "fastdds.template.xml").read_text()
        (self.root / "fastdds.xml").write_text(render_fastdds_xml(template, peer_ips()))
        self.refresh()

    def refresh(self):
        outcome = self.command(["python3", "-B", self.auth_tool / "bind_owner.py",
                                "--node", self.node, "--client", self.source, "--refresh"], timeout=25)
        result = json.loads(outcome.stdout)
        if result.get("status") != "ETCD_BOUND_READ_ONLY" or result.get("controller_boot_id") != BOOT_ID:
            raise ValueError("담당권 세대 또는 토큰 갱신 불일치")
        if getattr(self, "docker_prefix", ["sudo", "-n", "docker"])[0] == "sudo":
            self.command(["sudo", "-n", "-v"])
        with (self.root / "token-refresh.jsonl").open("a") as stream:
            stream.write(json.dumps(result) + "\n")

    def refresh_loop(self, *, interval=60, retry_interval=10, max_failures=3):
        # 일시적 etcd 지연 1회로 전체 스택이 내려가지 않도록 짧은 간격으로 연속 3회까지 재시도한다.
        failures = 0
        wait_seconds = interval
        while not self.stop.wait(wait_seconds):
            try:
                self.refresh()
                if failures:
                    print(f"AUTH_REFRESH_RECOVERED: after_failures={failures}", flush=True)
                failures = 0
                wait_seconds = interval
            except Exception as error:
                failures += 1
                print(
                    f"AUTH_REFRESH_RETRY: attempt={failures}/{max_failures} error={type(error).__name__}",
                    flush=True,
                )
                if failures >= max_failures:
                    self.refresh_error = type(error).__name__
                    self.stop.set()
                    return
                wait_seconds = retry_interval

    def start_host(self, role, args):
        # 부모 중단 시 기존 PDEATHSIG 경계를 재사용한다. 정상 종료 유예는 별도로 보장한다.
        command = [self.python, "-B", self.application / "src/services/_edge_process.py",
                   str(os.getpid()), self.python, "-B", self.runner, *args]
        with (self.root / (role + ".log")).open("xb") as log:
            self.processes[role] = subprocess.Popen([str(x) for x in command], env=self.env,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)

    def docker_command(self, role, args):
        name = self.root.name + "-" + role
        self.containers[role] = name
        role_path = self.auth / ("sros2-controller" if role == "controller" else "sros2-sender")
        mounts = [(self.application, "ro"), (self.integration, "ro"), (self.auth, "ro"),
                  (self.root / "fastdds.xml", "ro")]
        if role == "controller":
            mounts += [(self.root / "controller", "rw")]
            # 원장 3개 파일은 조회만 허용하고, 미확정 전환 표지 한 파일만 쓰도록 한다.
            for camera in self.services:
                folder = self.root / ("service-" + camera)
                mounts.extend((folder / name, "ro") for name in (
                    "results-context.sqlite3", "results-context.sqlite3-wal",
                    "results-context.sqlite3-shm",
                ))
                mounts.append((folder / "results-context.capture-lock", "rw"))
            # 기존 제한 계정 비밀번호는 컨테이너에 전달하지 않는다.
            owner = json.loads((self.auth / "owner-etcd.json").read_text())
            mounts += [(Path(owner[k]), "ro") for k in ("ca_file", "cert_file", "key_file")]
        else:
            mounts += [(self.root / ("service-" + role.removeprefix("relay-")), "rw")]
        docker_prefix = getattr(self, "docker_prefix", ["sudo", "-n", "docker"])
        command = [*docker_prefix, "run", "--name", name, "--pull", "never",
                   "--sig-proxy=false",
                   "--network", "host", "--user", f"{os.getuid()}:{os.getgid()}",
                   "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
                   "--cpus", "2", "--memory", "1g", "--pids-limit", "128",
                   "--tmpfs", "/tmp:rw,nosuid,nodev,size=128m,mode=1777"]
        for path, mode in mounts:
            command += ["--mount", f"type=bind,src={path},dst={path},readonly" if mode == "ro"
                        else f"type=bind,src={path},dst={path}"]
        for key, value in {"HOME": "/tmp", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1",
                           "PYTHONPATH": self.env["PYTHONPATH"], "ROS_SECURITY_ENABLE": "true",
                           "ROS_SECURITY_STRATEGY": "Enforce", "RMW_IMPLEMENTATION": "rmw_fastrtps_cpp",
                           "ROS_SECURITY_KEYSTORE": str(role_path), "ROS_DOMAIN_ID": str(DOMAIN),
                           "FASTRTPS_DEFAULT_PROFILES_FILE": str(self.root / "fastdds.xml")}.items():
            command += ["-e", f"{key}={value}"]
        limit = getattr(self, "limit_seconds", 1200)
        if getattr(self, "continuous", False) or limit is None:
            # 상시 서비스 모드에서는 컨테이너가 제한 시간 뒤 자동 종료되지 않도록 timeout 래퍼를 생략한다.
            command += ["--entrypoint", "bash", IMAGE,
                        "-c", 'source /opt/ros/humble/setup.bash && exec python3 -u -B "$@"',
                        "bash", str(self.runner), *map(str, args)]
        else:
            command += ["--entrypoint", "timeout", IMAGE, "--signal=TERM", "--kill-after=45s", f"{limit}s",
                        "bash", "-c", 'source /opt/ros/humble/setup.bash && exec python3 -u -B "$@"',
                        "bash", str(self.runner), *map(str, args)]
        return command

    def start_ros(self, role, args):
        command = self.docker_command(role, args)
        with (self.root / (role + ".log")).open("xb") as log:
            self.processes[role] = subprocess.Popen(command, env=self.env, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT)

    def client(self, role):
        from src.services.edge_node_agent import RegistryClient
        data = json.loads((self.auth / ("controller-roles.json" if role == "controller" else "service-roles.json")).read_text())
        port = 18443 if role == "controller" else self.services[role.removeprefix("service-")]
        return RegistryClient(f"https://{self.ip}:{port}", data["reader_token"],
                              ca_file=self.auth / "ca.crt", timeout=1)

    def wait_ready(self, role):
        client = self.client(role)
        route = "/v1/nodes" if role == "controller" else "/v1/node/status"
        deadline = time.monotonic() + 45
        while not self.stop.is_set() and time.monotonic() < deadline:
            if self.processes[role].poll() is not None:
                raise RuntimeError(role + " 기동 실패: 해당 로그 확인")
            try:
                code, _ = client.request("GET", route)
                if code == 200:
                    return
            except (OSError, ValueError):
                pass
            self.stop.wait(1)
        raise RuntimeError(role + " 준비 시간 초과")

    def legacy_sessions(self):
        """이 노드의 종료된 이전 세션 중 아직 미니PC 마감 송신이 끝나지 않은 서비스 원장을 고른다."""
        # 재기동마다 새 세션 폴더가 생기고 이전 폴더의 송신기는 종료 시 유한 횟수만 돌기 때문에,
        # 새 스택이 이어서 보내지 않으면 drain_bound_exceeded로 끝난 승인 사건이 영구 미전송으로 남는다.
        found = []
        for folder in sorted(self.home.glob("product-acd-" + self.node + "-*")):
            if folder == self.root or not (folder / "cleanup.json").is_file():
                continue
            if not (folder / "minipc-recovery-enabled").is_file():
                continue
            # 사용자가 시험 자료로 보존·마감한 세션은 재전송하지 않는다(seal_legacy_backlog.py).
            if (folder / "minipc-sealed.json").is_file():
                continue
            for service in sorted(folder.glob("service-*")):
                config = service / "minipc-storage.json"
                database = service / "results-context.sqlite3"
                marker = service / "minipc-legacy-drained.json"
                # 구버전 idle 표식은 승인·저장 원장을 대조하지 않았으므로 한 번 재검증한다.
                if marker.is_file() and json.loads(marker.read_text()).get("ledger_verified") is True:
                    continue
                if config.is_file() and database.is_file():
                    found.append((service, config, database))
        return found

    def recover_closed_receipts(self, database):
        """종료 원문의 중앙 영수증만 순환 조회한다. 404인 사건은 대기 상태로 보존한다."""
        from src.services.edge_node_agent import RegistryClient
        from src.services.edge_result_context import EdgeResultContext

        context = EdgeResultContext(database)
        try:
            rows = context.db.execute(
                "SELECT rowid,event_id,sha256 FROM node_outbox WHERE state='pending' AND rowid>? "
                "AND json_extract(body,'$.edge.node_id')=? ORDER BY rowid LIMIT 16",
                (self.receipt_positions.get(database, 0), self.node),
            ).fetchall()
            if not rows:
                self.receipt_positions.pop(database, None)
                return
            client = RegistryClient(f"https://{self.ip}:18443", _private_regular_file(self.auth / "node.token").read_text().strip(),
                                    ca_file=self.auth / "ca.crt", timeout=1)
            for pos, eid, sha in rows:
                if self.stop.is_set():
                    break
                code, receipt = client.request("GET", f"/v1/nodes/{self.node}/receipts/{eid}")
                if code == 200:
                    if (receipt.get("event_id") != eid or receipt.get("sha256") != sha
                            or receipt.get("decision") not in ("accepted", "observed", "rejected")):
                        raise ValueError("중앙 영수증 불일치")
                    context.confirm(receipt)
                elif code != 404:
                    raise ValueError(f"중앙 영수증 조회 실패 HTTP {code}")
                self.receipt_positions[database] = pos
        finally:
            context.close()

    def drain_legacy_once(self):
        """종료 세션 원장을 한 바퀴씩 이어서 보내고, 전부 idle이면 완료 표식을 남겨 다음부터 건너뛴다."""
        script = self.application / "scripts/ops/sync_minipc_storage.py"
        results = {}
        for service, config, database in self.legacy_sessions():
            if self.stop.is_set():
                break
            key = service.parent.name + "/" + service.name
            try:
                self.recover_closed_receipts(database)
            except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
                # 중앙 조회가 일시 실패해도 이미 승인된 사건은 독립적으로 미니PC에 전달한다.
                results[key + "/receipts"] = "retry:" + type(error).__name__
            try:
                outcome = self.command([self.python, "-B", script, "--closed-service", "--config", config,
                                        "--service-context", database, "--node-id", self.node], timeout=45)
                lines = outcome.stdout.decode("utf-8").strip().splitlines()
                payload = json.loads(lines[-1]) if lines else {}
                sessions = payload.get("sessions")
                if payload.get("status") != "checked" or not isinstance(sessions, list):
                    raise ValueError("unexpected sender output")
            except (subprocess.SubprocessError, OSError, ValueError, KeyError) as error:
                # 미니PC 장애·원장 잠금은 다음 주기에 다시 시도하고 원문·커서는 그대로 둔다.
                results[key] = "retry:" + type(error).__name__
                continue
            if payload.get("ledger_verified") is True:
                # 같은 디렉터리에서 원자 교체해 구형 표식과 재기동 중 부분 기록을 처리한다.
                with tempfile.NamedTemporaryFile(mode="w", dir=service, delete=False) as marker:
                    json.dump({"drained_at": time.time(), "by": self.root.name, "ledger_verified": True}, marker)
                os.replace(marker.name, service / "minipc-legacy-drained.json")
                results[key] = "drained"
            else:
                results[key] = "progress"
        return results

    def legacy_drain_loop(self, interval=60):
        while not self.stop.wait(interval):
            try:
                results = self.drain_legacy_once()
            except Exception as error:
                results = {"error": type(error).__name__}
            if results and self.root is not None:
                with (self.root / "minipc-legacy-drain.jsonl").open("a") as stream:
                    stream.write(json.dumps({"at": time.time(), "results": results}) + "\n")

    def start(self):
        a = self.auth
        self.refresh_thread = threading.Thread(target=self.refresh_loop, daemon=True)
        self.refresh_thread.start()
        if getattr(self, "minipc_template", None) is not None:
            threading.Thread(target=self.legacy_drain_loop, daemon=True).start()
        for camera, port in self.services.items():
            role = "service-" + camera
            service_args = ["service", "--node-id", self.node, "--bind", self.ip,
                "--port", str(port), "--manifest", self.runtimes[camera] / "manifest.json",
                "--state-dir", self.root / role, "--credentials", a / "service-roles.json",
                "--cert", a / "server.crt", "--key", a / "server.key", "--enable-results", "--result-sidecar"]
            template = getattr(self, "minipc_template", None)
            if template is not None:
                config_path = build_minipc_camera_config(
                    template, self.root / role, self.runtimes.get(camera)
                )
                if getattr(self, "minipc_configs", None) is None:
                    self.minipc_configs = {}
                self.minipc_configs[camera] = config_path
                service_args += ["--minipc-storage", config_path]
            self.start_host(role, service_args)
            self.wait_ready(role)
            database = self.root / role / "results-context.sqlite3"
            if not database.is_file():
                raise RuntimeError("감독자 결과 DB 미생성")
        self.start_ros("controller", ["controller", "--bind", self.ip, "--port", "18443",
            "--state-dir", self.root / "controller", "--credentials", a / "controller-roles.json",
            "--cert", a / "server.crt", "--key", a / "server.key", "--enable-ownership",
            "--failback-source-root", self.root, "--owner-etcd", a / "owner-etcd.json", "--result-dds", a / "result-dds.json"])
        self.wait_ready("controller")
        for camera in self.services:
            database = self.root / ("service-" + camera) / "results-context.sqlite3"
            self.start_ros("relay-" + camera, ["dds-relay", "--config", a / "relay.json", "--context-db", database, "--node-id", self.node])
        # 노드 보고는 제어기 메모리/로컬 DB만 갱신(etcd 쓰기 없음)하므로 0.5초 주기로 인계·장애 감지 대기를 줄인다.
        self.start_host("agent", ["agent", "--node-id", self.node, "--node-ip", self.ip, "--interval", "0.5",
            "--controllers-config", a / "controllers.json", "--services-config", a / "services.json"])
        print(f"STACK_STARTED: {len(self.services)}채널 감독자 대기 중. 제품 추론은 별도 인계 명령에서 시작합니다.", flush=True)

    def healthy(self):
        if self.input_expires_at is not None and time.time() >= self.input_expires_at:
            raise RuntimeError("시험 중계 유효시간 종료")
        if self.stop.is_set():
            raise RuntimeError("중지 요청 또는 인증 갱신 실패")
        if any(process.poll() is not None for process in self.processes.values()):
            raise RuntimeError("실행 구성요소 종료: 보존 로그 확인")

    def drain_minipc(self):
        """DDS relay 종료 시 확정된 마지막 중앙 영수증까지 미니PC로 유한 마감 송신한다."""
        configs = getattr(self, "minipc_configs", None) or {}
        if not configs or self.root is None:
            return {}, True
        summary = {}
        script = self.application / "scripts/ops/sync_minipc_storage.py"
        for camera, config_path in configs.items():
            database = self.root / ("service-" + camera) / "results-context.sqlite3"
            if not database.is_file():
                summary[camera] = {"ok": False, "passes": 0, "stored_batches": 0, "reason": "missing_database"}
                continue
            stored_batches = 0
            settled = False
            for attempt in range(1, MAX_MINIPC_DRAIN_PASSES + 1):
                try:
                    outcome = self.command(
                        [self.python, "-B", script, "--closed-service", "--config", config_path,
                         "--service-context", database, "--node-id", self.node],
                        timeout=45,
                    )
                    lines = outcome.stdout.decode("utf-8").strip().splitlines()
                    payload = json.loads(lines[-1]) if lines else {}
                    sessions = payload.get("sessions")
                    if payload.get("status") != "checked" or not isinstance(sessions, list):
                        raise ValueError("unexpected sender output")
                except (subprocess.SubprocessError, OSError, ValueError, KeyError) as error:
                    # 송신 장애 시 원문 SQLite와 세션 커서를 그대로 보존하고 실패만 기록한다.
                    summary[camera] = {
                        "ok": False,
                        "passes": attempt,
                        "stored_batches": stored_batches,
                        "error_type": type(error).__name__,
                    }
                    settled = True
                    break
                stored_batches += sum(1 for item in sessions if item.get("status") == "stored")
                if payload.get("ledger_verified") is True:
                    summary[camera] = {
                        "ok": True,
                        "passes": attempt,
                        "stored_batches": stored_batches,
                        "sessions": len(sessions),
                    }
                    settled = True
                    break
                if not sessions:
                    # 중앙 영수증만 남으면 같은 종료 루프에서 반복하지 않고 다음 기동에 인계한다.
                    summary[camera] = {"ok": False, "passes": attempt, "stored_batches": stored_batches,
                                       "reason": "unverified_closed_ledger"}
                    settled = True
                    break
            if not settled:
                summary[camera] = {
                    "ok": False,
                    "passes": MAX_MINIPC_DRAIN_PASSES,
                    "stored_batches": stored_batches,
                    "reason": "drain_bound_exceeded",
                }
        all_ok = bool(summary) and all(item["ok"] for item in summary.values())
        write_private_json(self.root / "minipc-drain.json", summary)
        return summary, all_ok

    def close(self):
        print("회수 시작: 제품 정지 후 agent·DDS·제어기를 순서대로 종료합니다. 전체 약 10분까지 기다릴 수 있습니다.", flush=True)
        self.stop.set()
        if self.refresh_thread is not None:
            self.refresh_thread.join(timeout=30)
        results = {}
        # 감독자의 AI group TERM→30초→KILL→5초 회수를 먼저 기다린다.
        # 카메라별 자식과 relay를 빠짐없이 회수하고 etcd 멤버는 유지한다.
        for role in (*["service-" + c for c in self.services], "agent", *["relay-" + c for c in self.services], "controller"):
            process = self.processes.get(role)
            if process is None:
                continue
            print("회수 중:", role, "(종료 유예 최대 약 1분)", flush=True)
            if role in self.containers:
                name = self.containers[role]
                docker_prefix = getattr(self, "docker_prefix", ["sudo", "-n", "docker"])
                try:
                    self.command([*docker_prefix, "stop", "--timeout", "40", name], timeout=50)
                    inspect = self.command([*docker_prefix, "inspect", name, "--format", "{{.State.Running}}"])
                    results[role] = inspect.stdout.strip() == b"false"
                    if results[role]:
                        self.command([*docker_prefix, "rm", name])
                except Exception:
                    results[role] = False
            else:
                forced = False
                try:
                    if process.poll() is None:
                        process.terminate()
                    try:
                        process.wait(timeout=45)
                    except subprocess.TimeoutExpired:
                        forced = True
                        process.kill()
                        process.wait(timeout=5)
                    results[role] = not forced and process.returncode == 0
                except Exception:
                    results[role] = False
            try:
                process.wait(timeout=5)
            except Exception:
                results[role] = False
            print("회수 결과:", role, "확인" if results[role] else "미확인 — 로그 보존", flush=True)
        local_ok = bool(results) and all(results.values())
        drain_summary, drain_ok = self.drain_minipc()
        self.minipc_drain_ok = drain_ok
        if self.root is not None:
            cleanup_record = {"processes": results,
                "local_process_cleanup": local_ok,
                "refresh_error": self.refresh_error,
                "scope": "owned processes only; etcd ownership history retained"}
            if drain_summary:
                cleanup_record["minipc_drain"] = drain_summary
                cleanup_record["minipc_drain_cleanup"] = drain_ok
            write_json(self.root / "cleanup.json", cleanup_record)
        if self.lock is not None:
            self.lock.close()
        return local_ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--node", choices=NODES, required=True)
    parser.add_argument("--minipc-storage", type=Path, help="카메라 원소속 미니PC 송신 템플릿 JSON(선택)")
    # 4노드가 차례로 오케스트레이션하는 시험은 20분을 넘을 수 있어 중계 창(최대 29분) 안에서만 연장한다.
    parser.add_argument("--limit-seconds", type=int, default=1200)
    parser.add_argument("--continuous", action="store_true", help="systemd 상시 구동 모드(시간 제한·임시 중계 만료 해제)")
    args = parser.parse_args()
    if not args.continuous and not 300 <= args.limit_seconds <= 1740:
        parser.error("limit-seconds는 300~1740초")
    os.umask(0o077)
    session = Session(args.node, minipc_storage=args.minipc_storage)
    session.continuous = bool(args.continuous)
    session.limit_seconds = None if args.continuous else args.limit_seconds
    timer = None if args.continuous else threading.Timer(args.limit_seconds, session.stop.set)
    if timer is not None:
        timer.daemon = True
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: session.stop.set())
    outcome = {"status": "FAIL", "scope": "ACD four-channel supervisors only; no handoff acceptance"}
    try:
        session.preflight()
        if timer is not None:
            session.deadline = time.monotonic() + args.limit_seconds
            timer.start()
        session.start()
        while not session.stop.wait(1):
            session.healthy()
        outcome = {"status": "STOPPED", "scope": "ACD stack only; handoff reviewed separately"}
        if session.refresh_error is not None:
            raise RuntimeError("인증 갱신 실패")
    except Exception as error:
        outcome["status"] = "FAIL"
        outcome["error_type"] = type(error).__name__
        if session.root is not None:
            with (session.root / "failure.txt").open("x") as stream:
                stream.write(repr(error) + "\n")
                if isinstance(error, subprocess.CalledProcessError):
                    stream.write((error.stderr or b"").decode(errors="replace"))
        print("중단:", type(error).__name__, "— failure.txt 또는 구성요소 로그를 확인하세요.", flush=True)
    finally:
        if timer is not None:
            timer.cancel()
        cleanup = session.close()
        outcome["local_process_cleanup"] = cleanup
        if args.minipc_storage is not None:
            outcome["minipc_drain_cleanup"] = getattr(session, "minipc_drain_ok", False)
            if not outcome["minipc_drain_cleanup"]:
                outcome["status"] = "FAIL"
        if not cleanup or session.refresh_error is not None:
            outcome["status"] = "FAIL"
        if session.root is not None:
            write_json(session.root / "result.json", outcome)
        print(json.dumps(outcome, ensure_ascii=False), flush=True)
    raise SystemExit(0 if outcome["status"] in ("PASS", "STOPPED") else 1)


if __name__ == "__main__":
    main()
