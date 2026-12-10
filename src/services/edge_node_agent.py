"""격리 제어기에 모형 또는 읽기 전용 실측 상태를 주기적으로 보고한다."""

# 구형 JetPack의 Python에서도 최신 타입 표기를 실행 시 평가하지 않는다.
from __future__ import annotations

import http.client
import ipaddress
import json
import logging
import math
import ssl
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import wait as futures_wait
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from src.services.jetson_resources import JetsonResourceCollector

logger = logging.getLogger(__name__)


class RegistryClient:
    """로컬 HTTP 또는 명시적으로 신뢰한 인증서의 HTTPS 제어기에 접속한다."""

    def __init__(self, base_url: str, token: str, *, ca_file: str | Path | None = None, timeout=3):
        address = urlsplit(base_url)
        if (
            any(ord(character) <= 32 or ord(character) == 127 for character in base_url)
            or address.scheme not in ("http", "https")
            or not address.hostname
            or not address.port
            or address.path not in ("", "/")
            or address.username
            or address.password
            or address.query
            or address.fragment
        ):
            raise ValueError(
                "an explicit HTTP(S) host and port without a path is required"
            )
        self.context = None
        if address.scheme == "http":
            if address.hostname != "127.0.0.1" or ca_file is not None:
                raise ValueError("plaintext HTTP is restricted to literal 127.0.0.1")
        else:
            if ca_file is None:
                raise ValueError("an explicit CA certificate is required for HTTPS")
            # 서버 신원 검증을 끄거나 운영 환경의 TLS/프록시 설정을 가져오지 않는다.
            self.context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            self.context.minimum_version = ssl.TLSVersion.TLSv1_2
            self.context.load_verify_locations(cafile=str(ca_file))
        self.host = address.hostname
        self.port = address.port
        self.token = token
        self.timeout = timeout

    def request(
        self, method: str, path: str, payload: dict | None = None
    ) -> tuple[int, dict]:
        for attempt in range(2):
            connection = (
                http.client.HTTPSConnection(
                    self.host, self.port, timeout=self.timeout, context=self.context
                )
                if self.context is not None
                else http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
            )
            try:
                connection.request(
                    method,
                    path,
                    body=json.dumps(payload, allow_nan=False)
                    if payload is not None
                    else None,
                    headers={
                        "Authorization": "Bearer " + self.token,
                        "Content-Type": "application/json",
                    },
                )
                response = connection.getresponse()
                # 다중 카메라 노드 목록도 끝까지 읽되 무제한 응답은 허용하지 않는다.
                limit = 2097152 if method == "GET" and path == "/v1/nodes" else 65536
                body = response.read(limit + 1)
                if len(body) > limit:
                    raise ValueError("registry response exceeds size limit")
                code, result = response.status, json.loads(body)
            finally:
                connection.close()
            # 일시 저장소 오류의 읽기만 한 번 복구하고 쓰기 재전송 판단은 기존 호출자에 맡긴다.
            if not (
                attempt == 0 and method == "GET" and code == 503
                and result == {"error": "storage_unavailable"}
            ):
                return code, result
            logger.warning("retrying storage read once")
            time.sleep(0.2)


class MockNodeAgent:
    """등록 및 보고 재시도 중 동일 부팅 ID·sequence·본문을 유지한다."""

    simulation = True
    capabilities = ["mock-inference", "status-report"]
    node_ip = "127.0.0.1"

    def __init__(
        self,
        client: RegistryClient,
        node_id: str,
        *,
        interval: float = 1,
        active: bool = True,
    ):
        if not math.isfinite(interval) or interval <= 0:
            raise ValueError("interval must be positive and finite")
        self.client = client
        self.node_id = node_id
        self.interval = interval
        self.active = active
        self.boot_id = str(uuid.uuid4())
        self.sequence = 0
        self.last_ack_sequence = 0
        self.registered = False
        self.pending = None
        self.started = time.monotonic()
        self.last_error = None

    def _sample(self) -> dict:
        # 수치는 시연용이며 실제 CPU/GPU 계측 또는 추론 성공을 뜻하지 않는다.
        return {
            "boot_id": self.boot_id,
            "sequence": self.sequence + 1,
            "sampled_at": datetime.now(timezone.utc).isoformat(),
            "simulation": True,
            "resources": {
                "cpu_percent": 40 if self.active else 5,
                "memory_percent": 50 if self.active else 10,
                "gpu_percent": 60 if self.active else 0,
                "network_rx_bytes_per_second": 1000000 if self.active else 1000,
                "network_tx_bytes_per_second": 10000 if self.active else 1000,
            },
            "service": {
                "service_id": "mock-cctv-ai",
                "model_id": "mock-model-v1",
                "status": "running" if self.active else "standby",
                "uptime_seconds": time.monotonic() - self.started,
                "inference_fps": 15 if self.active else 0,
            },
        }

    def report_once(self) -> bool:
        try:
            if not self.registered:
                code, result = self.client.request(
                    "POST",
                    "/v1/nodes/register",
                    {
                        "node_id": self.node_id,
                        "node_type": "AEC-100",
                        "boot_id": self.boot_id,
                        "ip": self.node_ip,
                        "capabilities": self.capabilities,
                        "simulation": self.simulation,
                    },
                )
                if not isinstance(result, dict):
                    raise ValueError("invalid registration response")
                if code != 200:
                    self.last_error = result.get("error", "registration_failed")
                    return False
                if type(result.get("last_sequence")) is not int or not 0 <= result["last_sequence"] < 2**63:
                    raise ValueError("invalid registration sequence")
                self.sequence = max(self.sequence, result["last_sequence"])
                self.registered = True
            if self.pending is None:
                self.pending = self._sample()
            code, result = self.client.request(
                "POST", f"/v1/nodes/{self.node_id}/reports", self.pending
            )
            # 잘못된 ACK를 성공으로 세거나 다른 제어기의 보고 루프까지 종료하지 않는다.
            if not isinstance(result, dict):
                raise ValueError("invalid report response")
            if code != 200 or type(result.get("sequence")) is not int or result.get("sequence") != self.pending["sequence"]:
                self.last_error = result.get("error", "invalid_ack")
                if code == 404:
                    self.registered = False
                return False
            self.sequence = self.pending["sequence"]
            self.last_ack_sequence = self.sequence
            self.pending = None
            self.last_error = None
            return True
        except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError, AttributeError) as exc:
            self.last_error = type(exc).__name__
            return False

    def run(self, stop_event, *, report_limit: int | None = None) -> None:
        """중지 요청에 즉시 깨어나며 실패 시 같은 간격으로 재시도한다."""
        if report_limit is not None and (
            type(report_limit) is not int or report_limit <= 0
        ):
            raise ValueError("report_limit must be a positive integer")
        accepted = 0
        while not stop_event.is_set():
            if self.report_once():
                accepted += 1
                if report_limit is not None and accepted >= report_limit:
                    return
            else:
                logger.warning("노드 %s 보고 실패: %s", self.node_id, self.last_error)
            if stop_event.wait(self.interval):
                return


class JetsonNodeAgent(MockNodeAgent):
    """공통 등록·재시도 루프를 재사용하고 모형 표본만 실측으로 교체한다."""

    simulation = False
    capabilities = ["jetson-resources", "status-report"]

    def __init__(
        self, client, node_id, *, interval=1, collector=None, node_ip="127.0.0.1",
        service_client=None, service_clients=None,
    ):
        address = ipaddress.IPv4Address(node_ip)
        if address.is_unspecified or address.is_multicast or address.is_reserved:
            raise ValueError("a unicast IPv4 node address is required")
        super().__init__(client, node_id, interval=interval)
        self.node_ip = str(address)
        self.collector = (
            collector if collector is not None else JetsonResourceCollector()
        )
        if service_client is not None and service_clients is not None:
            raise ValueError("single and multiple service clients are mutually exclusive")
        if service_clients is not None:
            from src.services.edge_orchestrator import _identifier

            if not isinstance(service_clients, dict) or not 1 <= len(service_clients) <= 32:
                raise ValueError("1-32 camera service clients are required")
            for camera_id in service_clients:
                _identifier(camera_id)
        self.service_client = service_client
        self.service_clients = service_clients
        self._running_lock = threading.Lock()
        self._running_cameras: set[str] = set()
        self._running_sessions: dict[str, str] = {}
        self._synced_zones: dict[str, tuple[int, str]] = {}
        if service_client is not None or service_clients is not None:
            self.capabilities = [*self.capabilities, "ai-service-status"]

    def _service_status(self, client=None, camera_id=None):
        client = client if client is not None else self.service_client
        if client is None:
            return None
        # 자원 전용 Agent에는 서버 의존성을 추가하지 않고 명시적으로 연결한 경우만 검사한다.
        from src.services.edge_orchestrator import (
            RegistryError,
            _sample_time,
            validate_service_status,
        )

        try:
            code, result = client.request("GET", "/v1/node/status")
            if code != 200 or not isinstance(result, dict) or set(result) != {"node_id", "boot_id", "service"} or result.get("node_id") != self.node_id:
                return None
            service = result["service"]
            validate_service_status(service, time.time())
            if result["boot_id"] != service["supervisor_boot_id"] or time.time() - _sample_time(service["observed_at"]) >= 5:
                return None
            if camera_id is not None and service["camera_id"] != camera_id:
                return None
            return service
        except (OSError, http.client.HTTPException, ValueError, KeyError, RegistryError):
            return None

    def _sample(self) -> dict:
        service = self._service_status()
        services = {}
        if self.service_clients:
            # 한 감독자의 지연이 다른 카메라 표본을 순차적으로 늦추지 않게 한다.
            with ThreadPoolExecutor(max_workers=len(self.service_clients)) as pool:
                pending = {
                    camera: pool.submit(self._service_status, client, camera)
                    for camera, client in self.service_clients.items()
                }
                services = {camera: future.result() for camera, future in pending.items()}
        # 접속을 기다리기 전의 과거 자원을 현재 여유 용량으로 보고하지 않는다.
        running_cams: set[str] = set()
        running_sessions: dict[str, str] = {}
        if service and service.get("status") == "running" and service.get("ready") is True:
            cid = str(service.get("camera_id") or "")
            if cid:
                running_cams.add(cid)
                running_sessions[cid] = str(service.get("session_id") or "")
        for cam_id, svc in services.items():
            if svc and svc.get("status") == "running" and svc.get("ready") is True:
                running_cams.add(cam_id)
                running_sessions[cam_id] = str(svc.get("session_id") or "")
        running_cams.discard("")
        with self._running_lock:
            self._running_cameras = running_cams
            self._running_sessions = running_sessions
        resources = self.collector.sample()
        return {
            "boot_id": self.boot_id,
            "sequence": self.sequence + 1,
            "sampled_at": datetime.now(timezone.utc).isoformat(),
            "simulation": False,
            "resources": resources,
            # 자원 계측만으로 실제 AI 실행 여부를 추정하지 않는다.
            "service": service,
            **({"services": services} if self.service_clients is not None else {}),
        }

    def _service_detections(self, client, camera_id=None):
        try:
            code, result = client.request("GET", "/v1/node/detections")
            if code != 200 or not isinstance(result, dict):
                return None
            if result.get("running") is not True or not result.get("assignment_id"):
                return None
            if camera_id is not None and result.get("camera_id") != camera_id:
                return None
            return result
        except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
            return None

    def collect_live_detections(self) -> dict:
        """현재 실행 중인 로컬 카메라 감독자에서만 라이브 탐지 박스를 수집한다."""
        with self._running_lock:
            running_cams = set(self._running_cameras)
        cameras = {}
        if self.service_clients:
            targets = [
                (cam, client)
                for cam, client in self.service_clients.items()
                if cam in running_cams
            ]
            if targets:
                with ThreadPoolExecutor(max_workers=len(targets)) as pool:
                    pending = {
                        cam: pool.submit(self._service_detections, client, cam)
                        for cam, client in targets
                    }
                    for cam, future in pending.items():
                        item = future.result()
                        if item is not None:
                            cameras[cam] = item
        elif self.service_client is not None and running_cams:
            item = self._service_detections(self.service_client)
            if item is not None and item.get("camera_id"):
                cameras[str(item["camera_id"])] = item
        return {"cameras": cameras}

    def sync_zones_to_services(self, zones_by_camera: dict) -> int:
        """etcd 구역 버전 또는 실행 세션이 바뀐 로컬 실행 카메라에만 구역을 무중단 반영한다."""
        if not isinstance(zones_by_camera, dict):
            return 0
        with self._running_lock:
            running_sessions = dict(self._running_sessions)
            synced = dict(self._synced_zones)
        applied = 0
        for cam_id, session_id in running_sessions.items():
            entry = zones_by_camera.get(cam_id)
            if not isinstance(entry, dict):
                continue
            zones = entry.get("zones")
            version = int(entry.get("version") or 0)
            if not isinstance(zones, list):
                continue
            # 버전 0(미설정)이라도 직전에 적용한 적 있으면 빈 목록으로 비우고, 최초 미설정은 생략한다.
            if version == 0 and cam_id not in synced:
                continue
            if synced.get(cam_id) == (version, session_id):
                continue
            client = (
                self.service_clients.get(cam_id)
                if self.service_clients
                else self.service_client
            )
            if client is None:
                continue
            try:
                code, resp = client.request(
                    "POST",
                    "/v1/node/zones",
                    {"camera_id": cam_id, "zones": zones, "version": version},
                )
                if code == 200 and isinstance(resp, dict) and resp.get("ok") is True:
                    with self._running_lock:
                        self._synced_zones[cam_id] = (version, session_id)
                    applied += 1
            except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
                continue
        return applied


class MultiControllerNodeAgent(MockNodeAgent):
    """한 실측 표본을 여러 제어기에 보내되 등록·ACK·재시도는 목적지별로 유지한다."""

    def __init__(self, source, clients):
        from src.services.edge_orchestrator import _identifier

        if not isinstance(clients, dict) or not 1 <= len(clients) <= 4:
            raise ValueError("1-4 controller clients required")
        for controller_id in clients:
            _identifier(controller_id)
        super().__init__(None, source.node_id, interval=source.interval)
        self.source = source
        self.boot_id = source.boot_id
        self.reporters = {}
        for controller_id, client in clients.items():
            reporter = MockNodeAgent(client, source.node_id, interval=source.interval)
            reporter.boot_id = self.boot_id
            reporter.simulation = source.simulation
            reporter.node_ip = source.node_ip
            reporter.capabilities = list(source.capabilities)
            self.reporters[controller_id] = reporter
        self._detection_lock = threading.Lock()
        self._detection_inflight: set[str] = set()
        self._detection_backoff_until: dict[str, float] = {}
        self._detection_executor: ThreadPoolExecutor | None = None
        self._zones_backoff_until: dict[str, float] = {}

    def report_once(self):
        # 표본 번호는 생성 시 증가한다. 한 목적지의 ACK 유실로 다른 보고 번호를 재사용하지 않는다.
        self.source.sequence = self.sequence
        sample = self.source._sample()
        self.sequence = sample["sequence"]
        for reporter in self.reporters.values():
            if reporter.pending is None:
                reporter.pending = deepcopy(sample)
        # 느린 목적지는 연결 제한 시간까지만 기다리며 다른 목적지는 병렬로 보고한다.
        with ThreadPoolExecutor(max_workers=len(self.reporters)) as pool:
            results = list(pool.map(lambda reporter: reporter.report_once(), self.reporters.values()))
        complete = all(results)
        self.last_error = None if complete else "controller_reports_incomplete"
        return complete

    def _get_detection_executor(self) -> ThreadPoolExecutor:
        with self._detection_lock:
            if self._detection_executor is None:
                self._detection_executor = ThreadPoolExecutor(
                    max_workers=len(self.reporters),
                    thread_name_prefix="LiveDetSend",
                )
            return self._detection_executor

    def _close_detection_executor(self) -> None:
        with self._detection_lock:
            pool = self._detection_executor
            self._detection_executor = None
        if pool is not None:
            pool.shutdown(wait=False)

    def push_live_detections_once(
        self,
        *,
        wait_timeout: float = 0.08,
        failure_backoff: float = 3.0,
    ) -> None:
        """실행 중인 채널의 라이브 박스를 제어기 메모리 캐시에 최선 전달한다(구버전 제어기 404 무시)."""
        collector = getattr(self.source, "collect_live_detections", None)
        if not callable(collector):
            return
        # 반출·장애로 오프라인인 피어 제어기(1초 connect timeout)가 온라인 제어기 실시간 푸시를 막지 않도록,
        # 이미 전송 대기 중이거나 실패 백오프(기본 3초) 구간인 목적지는 건너뛰고 짧은 상한(80ms)만 대기한다.
        now_mono = time.monotonic()
        with self._detection_lock:
            eligible_ids = [
                cid
                for cid in self.reporters
                if cid not in self._detection_inflight
                and now_mono >= self._detection_backoff_until.get(cid, 0.0)
            ]
        if not eligible_ids:
            return
        payload = collector()
        if not payload or not payload.get("cameras"):
            return

        targets = []
        now_mono = time.monotonic()
        with self._detection_lock:
            for cid in eligible_ids:
                if (
                    cid not in self._detection_inflight
                    and now_mono >= self._detection_backoff_until.get(cid, 0.0)
                ):
                    self._detection_inflight.add(cid)
                    targets.append((cid, self.reporters[cid]))
        if not targets:
            return

        def _send(cid, reporter):
            try:
                code, _ = reporter.client.request("POST", f"/v1/nodes/{self.node_id}/detections", payload)
                with self._detection_lock:
                    if code == 404:
                        self._detection_backoff_until[cid] = time.monotonic() + failure_backoff
                    else:
                        self._detection_backoff_until.pop(cid, None)
            except Exception:
                with self._detection_lock:
                    self._detection_backoff_until[cid] = time.monotonic() + failure_backoff
            finally:
                with self._detection_lock:
                    self._detection_inflight.discard(cid)

        pool = self._get_detection_executor()
        futures = [pool.submit(_send, cid, reporter) for cid, reporter in targets]
        futures_wait(futures, timeout=max(0.0, float(wait_timeout)))

    def sync_zones_once(self, *, failure_backoff: float = 5.0) -> int:
        """제어기 공용 etcd 구역 설정을 조회해 실행 중인 로컬 카메라에 최선 동기화한다(구버전 404·오프라인 피어는 백오프)."""
        syncer = getattr(self.source, "sync_zones_to_services", None)
        if not callable(syncer):
            return 0
        now_mono = time.monotonic()
        for cid, reporter in self.reporters.items():
            if now_mono < self._zones_backoff_until.get(cid, 0.0):
                continue
            try:
                code, payload = reporter.client.request("GET", f"/v1/nodes/{self.node_id}/zones")
                if code == 200 and isinstance(payload, dict) and isinstance(payload.get("cameras"), dict):
                    self._zones_backoff_until.pop(cid, None)
                    return syncer(payload["cameras"])
                if code == 404:
                    self._zones_backoff_until[cid] = time.monotonic() + failure_backoff
            except Exception:
                self._zones_backoff_until[cid] = time.monotonic() + failure_backoff
                continue
        return 0

    def run(self, stop_event, *, report_limit: int | None = None) -> None:
        # 단위 시험(report_limit 지정)은 기존 보고 루프만 실행해 추가 요청으로 계약을 흔들지 않는다.
        if report_limit is not None or not hasattr(self.source, "collect_live_detections"):
            super().run(stop_event, report_limit=report_limit)
            return

        # 10 FPS(100ms) 추론 갱신에 맞춰 120ms 주기로 최신 박스를 밀어 넣어 체감 지연을 최소화한다.
        def _detection_loop() -> None:
            while not stop_event.wait(0.12):
                try:
                    self.push_live_detections_once()
                except Exception:
                    pass

        # 공용 구역 동기화(2초 주기)는 별도 스레드로 분리해 오프라인 피어 타임아웃이 120ms OSD 루프를 막지 않게 한다.
        def _zones_loop() -> None:
            while not stop_event.is_set():
                try:
                    self.sync_zones_once()
                except Exception:
                    pass
                if stop_event.wait(2.0):
                    break

        worker = threading.Thread(target=_detection_loop, name="LiveDetectionPusher", daemon=True)
        zones_worker = threading.Thread(target=_zones_loop, name="ZoneSyncWorker", daemon=True)
        worker.start()
        zones_worker.start()
        try:
            super().run(stop_event, report_limit=report_limit)
        finally:
            worker.join(timeout=2)
            zones_worker.join(timeout=2)
            self._close_detection_executor()

    def delivery_status(self):
        """전체 성공으로 뭉뚱그리지 않고 제어기별 마지막 ACK와 실패를 노출한다."""
        return {
            controller_id: {"last_sequence": reporter.last_ack_sequence,
                            "last_error": reporter.last_error}
            for controller_id, reporter in self.reporters.items()
        }
