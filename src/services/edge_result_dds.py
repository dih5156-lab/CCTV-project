"""격리 ROS 2 보안 토픽과 기존 영속 결과/HTTPS 저장 확인을 연결한다."""

from __future__ import annotations

import json
import logging
import os
import queue
import re
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from src.services.edge_node_agent import RegistryClient
from src.services.edge_orchestrator import RegistryError, _fields, _identifier
from src.services.edge_ownership import _encode, validate_result
from src.services.edge_result_delivery import (
    acquire_delivery_lock,
    deliver_control_plane_progress,
    deliver_pending,
    reconcile_pending_receipts,
)
from src.services.edge_service import _private_json

logger = logging.getLogger(__name__)


def node_component(node_id):
    # 하이픈/점이 있는 기존 ID를 충돌 없이 ROS 이름 규칙에 맞춘다.
    return "n_" + _identifier(node_id).encode("ascii").hex()


def result_topic(node_id):
    return "/soma/edge/raw/" + node_component(node_id)


class _Endpoint:
    def __init__(self, domain_id, enclave):
        if type(domain_id) is not int or not 0 <= domain_id <= 232:
            raise ValueError("explicit ROS domain_id within [0,232] required")
        if any(
            os.environ.get(key) != value
            for key, value in {
                "ROS_SECURITY_ENABLE": "true",
                "ROS_SECURITY_STRATEGY": "Enforce",
                "RMW_IMPLEMENTATION": "rmw_fastrtps_cpp",
            }.items()
        ) or not os.environ.get("ROS_SECURITY_KEYSTORE"):
            raise ValueError("DDS requires SROS2 Enforce, keystore and pinned Fast DDS")
        if os.environ.get("ROS_SECURITY_ENCLAVE_OVERRIDE") or os.environ.get(
            "ROS_SECURITY_LOOKUP_DIRECTORY"
        ):
            raise ValueError("DDS security path overrides are not allowed")
        # 기존 AI/감독자 Python에는 ROS 패키지를 요구하지 않는다.
        import rclpy
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import (
            DurabilityPolicy,
            HistoryPolicy,
            QoSProfile,
            ReliabilityPolicy,
        )
        from rclpy.signals import SignalHandlerOptions
        from std_msgs.msg import String

        self.context = Context()
        self.node = None
        self.executor = None
        self.stop = threading.Event()
        self.thread = None
        self.error = None
        self.message_type = String
        # shortcut: 기관 IDL 미제공으로 내부 시험용 JSON을 사용하며, 계약 수령 시 타입을 대조한다.
        # 4채널 동시 탐지 버스트에서도 RELIABLE 송수신 버퍼가 조기 포화되지 않도록 깊이를 64로 둔다.
        self.qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=64,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        try:
            rclpy.init(
                args=["--ros-args", "--enclave", enclave],
                context=self.context,
                domain_id=domain_id,
                signal_handler_options=SignalHandlerOptions.NO,
            )
            self.node = rclpy.create_node(
                "edge_results",
                namespace="/soma",
                context=self.context,
                enable_rosout=False,
                start_parameter_services=False,
            )
            self.executor = SingleThreadedExecutor(context=self.context)
            self.executor.add_node(self.node)
        except BaseException:
            self.close()
            raise

    def _spin(self):
        try:
            while not self.stop.is_set():
                self.executor.spin_once(timeout_sec=0.2)
        except Exception as error:
            self.error = type(error).__name__
            logger.error("DDS 수신 작업자 중지: %s", self.error)

    def start(self):
        if self.thread is not None:
            raise RuntimeError("DDS endpoint already started")
        self.thread = threading.Thread(target=self._spin, name="edge-dds", daemon=True)
        self.thread.start()

    def check(self):
        if self.error is not None:
            raise RuntimeError("DDS worker failed: " + self.error)

    def close(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=8)
            if self.thread.is_alive():
                raise RuntimeError("DDS worker has not stopped")
        if self.executor is not None:
            self.executor.shutdown(timeout_sec=1)
        if self.node is not None:
            self.node.destroy_node()
        if self.context.ok():
            self.context.shutdown()


class EdgeDdsCollector:
    """SROS2가 노드별 발행 권한을 제한한 토픽의 신원과 본문을 대조한다."""

    _WORKERS = 4
    _QUEUE_SIZE = 256
    _MAX_STREAM_LANES = 64

    def __init__(self, store, node_ids, domain_id):
        self.store = store
        self.node_ids = {_identifier(node) for node in node_ids}
        if not self.node_ids:
            raise ValueError("collector requires explicit node identities")
        self._init_workers()
        self.endpoint = _Endpoint(domain_id, "/soma/controller")
        try:
            self.subscriptions = [
                self.endpoint.node.create_subscription(
                    self.endpoint.message_type,
                    result_topic(node_id),
                    lambda message, node_id=node_id: self._receive(
                        node_id, message.data
                    ),
                    self.endpoint.qos,
                )
                for node_id in sorted(self.node_ids)
            ]
        except BaseException:
            self.endpoint.close()
            raise

    def _init_workers(self):
        # 단일 ROS 콜백 스레드에서 4채널 etcd 커밋을 직렬 실행하면 고부하 채널이 이웃 채널 관측을 지연시키므로
        # 카메라 스트림별 고정 작업자 큐로 분리해 시퀀스 순서와 병렬 저장 처리량을 함께 지킨다.
        self._queues = [
            queue.Queue(maxsize=self._QUEUE_SIZE) for _ in range(self._WORKERS)
        ]
        self._workers = []
        self._worker_stop = threading.Event()
        self._worker_error = None
        self._lane_lock = threading.Lock()
        self._stream_lanes = {}
        self._inflight = set()
        self._inflight_lock = threading.Lock()

    @classmethod
    def from_file(cls, path, store, node_ids):
        data = _private_json(path)
        _fields(data, {"domain_id", "node_ids"} if isinstance(data, dict) and "node_ids" in data else {"domain_id"})
        if "node_ids" in data:
            selected = data["node_ids"]
            # 공유 저장소에서는 노드별 수신을 분담하되 발급된 신원 범위를 넓히지 않는다.
            if (not isinstance(selected, list) or not selected
                    or any(not isinstance(node, str) for node in selected)
                    or len(set(selected)) != len(selected) or not set(selected) <= set(node_ids)):
                raise ValueError("collector node_ids must be a nonempty authorized subset")
            node_ids = selected
        return cls(store, node_ids, data["domain_id"])

    def accept(self, node_id, raw):
        encoded = raw.encode("utf-8")
        try:
            if len(encoded) > 49152:
                raise RegistryError(413, "result_too_large")
            if node_id not in self.node_ids:
                raise RegistryError(403, "dds_identity_mismatch")
            payload = json.loads(encoded)
            validate_result(node_id, payload, self.store.clock())
            self.store.receive(node_id, payload)
        except (
            ValueError,
            TypeError,
            KeyError,
            RecursionError,
            RegistryError,
        ) as error:
            reason = (
                error.code if isinstance(error, RegistryError) else "invalid_dds_result"
            )
            # 기존 격리 거부 원본 표를 재사용하며 DDS 출처를 토픽 접두어로 남긴다.
            self.store.reject_mqtt("dds:" + result_topic(node_id), encoded, reason)

    def _accept_safe(self, node_id, raw):
        try:
            self.accept(node_id, raw)
        except sqlite3.Error as error:
            # DDS 수신만으로 ACK하지 않으므로 저장 실패 원본은 송신 큐에서 재시도된다.
            logger.warning("DDS 원본 저장 대기: %s", type(error).__name__)

    def _lane_for(self, node_id, raw):
        # 정상 식별자를 가진 (node_id, camera_id) 스트림은 순서대로 독립 레인을 배정해 해시 충돌을 막고,
        # 비정상 입력이나 상한 초과 스트림은 사전을 늘리지 않고 0번 레인으로 격리한다.
        if len(raw) <= 49152:
            try:
                parsed = json.loads(raw)
                camera_id = (
                    parsed.get("edge", {}).get("camera_id")
                    if isinstance(parsed, dict) and isinstance(parsed.get("edge"), dict)
                    else None
                )
                if camera_id is not None:
                    _identifier(camera_id)
                    key = (node_id, camera_id)
                    with self._lane_lock:
                        lane = self._stream_lanes.get(key)
                        if (
                            lane is None
                            and len(self._stream_lanes) < self._MAX_STREAM_LANES
                        ):
                            lane = len(self._stream_lanes) % len(self._queues)
                            self._stream_lanes[key] = lane
                    if lane is not None:
                        return lane
            except Exception:
                pass
        return 0

    def _worker_loop(self, work_queue):
        try:
            while not self._worker_stop.is_set():
                try:
                    item = work_queue.get(timeout=0.2)
                except queue.Empty:
                    continue
                if item is None:
                    return
                try:
                    self._accept_safe(*item)
                finally:
                    with self._inflight_lock:
                        self._inflight.discard(item)
        except Exception as error:
            self._worker_error = type(error).__name__
            logger.error("DDS 저장 작업자 중지: %s", self._worker_error)

    def _receive(self, node_id, raw):
        if getattr(self, "_workers", None):
            lane = self._queues[self._lane_for(node_id, raw)]
            item = (node_id, raw)
            # 대기·처리 중인 동일 원문만 합친다. 실패 뒤 재시도와 같은 ID의 다른 본문은 다시 검증한다.
            with self._inflight_lock:
                if item in self._inflight:
                    return
                try:
                    lane.put_nowait(item)
                except queue.Full:
                    logger.warning("DDS 수신 대기열 포화: %s", node_id)
                else:
                    self._inflight.add(item)
            return
        self._accept_safe(node_id, raw)

    def _start_workers(self):
        if not hasattr(self, "_queues"):
            self._init_workers()
        if self._workers:
            raise RuntimeError("DDS collector already started")
        self._workers = [
            threading.Thread(
                target=self._worker_loop,
                args=(work_queue,),
                name=f"edge-dds-store-{index}",
                daemon=True,
            )
            for index, work_queue in enumerate(self._queues)
        ]
        for worker in self._workers:
            worker.start()

    def _close_workers(self):
        workers = getattr(self, "_workers", None)
        if not workers:
            return
        for work_queue in self._queues:
            try:
                work_queue.put_nowait(None)
            except queue.Full:
                self._worker_stop.set()
        deadline = time.monotonic() + 8.0
        for worker in workers:
            worker.join(timeout=max(0.0, deadline - time.monotonic()))
            if worker.is_alive():
                self._worker_stop.set()
                raise RuntimeError("DDS store worker has not stopped")
        self._workers = []

    def start(self):
        self._start_workers()
        try:
            self.endpoint.start()
        except BaseException:
            self._worker_stop.set()
            self._close_workers()
            raise

    def check(self):
        self.endpoint.check()
        if getattr(self, "_worker_error", None) is not None:
            raise RuntimeError("DDS store worker failed: " + self._worker_error)

    def close(self):
        try:
            self.endpoint.close()
        finally:
            self._close_workers()


def _default_direct_storage(data):
    """릴레이 설정·환경변수·공용 control_plane_only.json 순으로 미니PC 직송 모드를 판정한다."""
    if "direct_storage_events" in data:
        return data["direct_storage_events"] is True
    env_val = os.environ.get("CCTV_DIRECT_MINIPC_STORAGE")
    if env_val is not None:
        return env_val == "1"
    from pathlib import Path

    flag_path = Path(__file__).resolve().parents[2] / "config" / "control_plane_only.json"
    if not flag_path.is_file():
        return False
    cfg = json.loads(flag_path.read_text(encoding="utf-8"))
    return isinstance(cfg, dict) and cfg.get("enabled") is True and cfg.get("direct_outbox", True) is True


def run_dds_relay(path, context, node_id, stop):
    """호스트 AI의 전용 결과 DB를 공유하는 별도 ROS 프로세스에서 실행한다."""
    data = _private_json(path)
    allowed_fields = {"domain_id", "controller_url", "controller_ca_file", "node_token"}
    if "direct_storage_events" in data:
        if type(data["direct_storage_events"]) is not bool:
            raise ValueError("direct_storage_events must be a boolean")
        allowed_fields.add("direct_storage_events")
    _fields(data, allowed_fields)
    direct_storage = _default_direct_storage(data)
    if not isinstance(data["node_token"], str) or not re.fullmatch(
        r"[A-Za-z0-9_-]{32,128}", data["node_token"]
    ):
        raise ValueError("invalid private node token")
    node_id = _identifier(node_id)
    controller = RegistryClient(
        data["controller_url"], data["node_token"], ca_file=data["controller_ca_file"]
    )
    fd = acquire_delivery_lock(context.path)
    endpoint = None
    try:
        if direct_storage:
            # 직접 미니PC 저장 모드에서는 사건 본문을 DDS/etcd로 보내지 않고 제어 평면 progress만 보고한다.
            print(
                json.dumps({"dds_node_id": node_id, "domain_id": data["domain_id"], "mode": "control_plane_progress"}),
                flush=True,
            )
            proven = set()
            while not stop.is_set():
                try:
                    deliver_control_plane_progress(
                        context, node_id, controller, stop, proven_activations=proven
                    )
                except sqlite3.Error as error:
                    logger.warning("제어 평면 진행 보고 대기: %s", type(error).__name__)
                stop.wait(0.5)
            return
        endpoint = _Endpoint(data["domain_id"], "/soma/" + node_component(node_id))
        publisher = endpoint.node.create_publisher(
            endpoint.message_type, result_topic(node_id), endpoint.qos
        )

        def publish(payload):
            publisher.publish(endpoint.message_type(data=_encode(payload)))
            return "waiting_for_central_receipt"

        endpoint.start()
        print(
            json.dumps({"dds_node_id": node_id, "domain_id": data["domain_id"]}),
            flush=True,
        )
        # HTTPS 영수증 대기만 분리하고 DDS 엔드포인트와 원장은 기존 송신 스레드가 소유한다.
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="dds-receipt") as receipts:
            while not stop.is_set():
                endpoint.check()
                try:
                    if deliver_pending(
                        context, node_id, controller, publish, stop,
                        receipt_budget=1.0, receipt_executor=receipts,
                    ):
                        continue
                except sqlite3.Error as error:
                    logger.warning("DDS 송신 큐 대기: %s", type(error).__name__)
                stop.wait(0.5)
        # DDS 엔드포인트와 송신 잠금을 해제하기 전에 직전 발행 건의 중앙 저장 영수증만 마감 확인한다.
        try:
            reconcile_pending_receipts(context, node_id, controller)
        except sqlite3.Error as error:
            logger.warning("DDS 종료 영수증 마감 대기: %s", type(error).__name__)
    finally:
        try:
            if endpoint is not None:
                endpoint.close()
        finally:
            os.close(fd)
