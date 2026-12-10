"""기존 노드 등록 API에 명시적으로 활성화하는 중앙 담당·결과 저장 API."""

from __future__ import annotations

import math
import re
import sqlite3
import threading
import time
from pathlib import Path

from src.services.edge_orchestrator import (
    EdgeRegistryHandler,
    RegistryError,
    _fields,
    _identifier,
    _sample_time,
    _utc,
    create_edge_server,
)


class LiveDetectionCache:
    """담당권과 일치하는 최신 라이브 탐지 박스만 메모리(TTL 3초)에 보관한다."""

    def __init__(self, *, ttl_seconds: float = 3.0, owner_ttl_seconds: float = 0.0, clock=time.monotonic):
        self.ttl_seconds = float(ttl_seconds)
        self.owner_ttl_seconds = float(owner_ttl_seconds)
        self.clock = clock
        self._lock = threading.Lock()
        self._entries = {}
        self._owner_cache = {}

    @staticmethod
    def _validate_camera(node_id: str, camera_id: str, item: object) -> dict:
        _identifier(camera_id)
        if not isinstance(item, dict):
            raise RegistryError(400, "invalid_detection_entry")
        if item.get("node_id") != node_id or item.get("camera_id") != camera_id:
            raise RegistryError(400, "detection_identity_mismatch")
        assignment_id = _identifier(item.get("assignment_id"))
        session_id = _identifier(item.get("session_id"))
        supervisor_boot_id = _identifier(item.get("supervisor_boot_id"))
        epoch = item.get("epoch")
        if type(epoch) is not int or not 1 <= epoch < 2**63:
            raise RegistryError(400, "invalid_detection_epoch")
        observed_at = item.get("observed_at")
        _sample_time(observed_at)
        frame_width = item.get("frame_width", 1920)
        frame_height = item.get("frame_height", 1080)
        if (
            type(frame_width) is not int
            or type(frame_height) is not int
            or not 1 <= frame_width <= 8192
            or not 1 <= frame_height <= 8192
        ):
            raise RegistryError(400, "invalid_frame_dimensions")
        raw_boxes = item.get("detections")
        if not isinstance(raw_boxes, list) or len(raw_boxes) > 32:
            raise RegistryError(400, "invalid_detection_list")
        cleaned = []
        for det in raw_boxes:
            if not isinstance(det, dict):
                raise RegistryError(400, "invalid_detection_item")
            label = det.get("label")
            if not isinstance(label, str) or not 1 <= len(label) <= 32 or any(ord(c) < 32 for c in label):
                raise RegistryError(400, "invalid_detection_label")
            conf = det.get("confidence")
            if type(conf) not in (int, float) or not math.isfinite(conf) or not 0.0 <= float(conf) <= 1.0:
                raise RegistryError(400, "invalid_detection_confidence")
            box = det.get("box")
            if not isinstance(box, list) or len(box) != 4:
                raise RegistryError(400, "invalid_detection_box")
            coords = []
            for value in box:
                if type(value) not in (int, float) or not math.isfinite(value) or not 0.0 <= float(value) <= 1.0:
                    raise RegistryError(400, "invalid_detection_box")
                coords.append(round(float(value), 4))
            if coords[2] <= 0.0 or coords[3] <= 0.0:
                continue
            obj_id = det.get("object_id")
            if obj_id is not None and (type(obj_id) is not int or not 0 <= obj_id <= 2**64 - 1):
                raise RegistryError(400, "invalid_detection_object_id")
            cleaned.append({
                "label": label,
                "confidence": round(float(conf), 3),
                "box": coords,
                "object_id": obj_id,
            })
        raw_counts = item.get("zone_counts")
        zone_counts = {}
        if isinstance(raw_counts, dict) and len(raw_counts) <= 16:
            for zid, cnt in raw_counts.items():
                if isinstance(zid, str) and 1 <= len(zid) <= 64 and type(cnt) is int and 0 <= cnt <= 10000:
                    zone_counts[zid] = cnt
        return {
            "node_id": node_id,
            "camera_id": camera_id,
            "assignment_id": assignment_id,
            "epoch": epoch,
            "session_id": session_id,
            "supervisor_boot_id": supervisor_boot_id,
            "observed_at": observed_at,
            "frame_width": frame_width,
            "frame_height": frame_height,
            "detections": cleaned,
            "zone_counts": zone_counts,
        }

    def update(self, node_id: str, payload: object) -> dict:
        if not isinstance(payload, dict) or set(payload) != {"cameras"}:
            raise RegistryError(400, "invalid_fields")
        cameras = payload["cameras"]
        if not isinstance(cameras, dict) or len(cameras) > 16:
            raise RegistryError(400, "invalid_cameras")
        now_mono = self.clock()
        validated = {
            cam_id: self._validate_camera(node_id, cam_id, item)
            for cam_id, item in cameras.items()
        }
        with self._lock:
            for cam_id, entry in validated.items():
                self._entries[(node_id, cam_id)] = (now_mono, entry)
        return {"status": "ok", "accepted": len(validated)}

    def _active_owner(self, ownership, cam_id: str, now_mono: float):
        # 공용 etcd 저장소(SharedOwnerStore)는 view() 대신 camera()를 제공하므로 camera()를 우선 사용한다.
        if self.owner_ttl_seconds > 0.0:
            with self._lock:
                cached = self._owner_cache.get(cam_id)
                if cached is not None and 0.0 <= now_mono - cached[0] <= self.owner_ttl_seconds:
                    return cached[1]
        lookup = getattr(ownership, "camera", None) or getattr(ownership, "view", None)
        if not callable(lookup):
            return None
        info = lookup(cam_id)
        active = info.get("active") if isinstance(info, dict) else None
        if self.owner_ttl_seconds > 0.0:
            with self._lock:
                self._owner_cache[cam_id] = (now_mono, active)
        return active

    def snapshot(self, ownership) -> dict:
        now_mono = self.clock()
        with self._lock:
            # 만료된 항목을 정리하고 조회 대상 카메라 목록만 잠금 안에서 복사한다.
            expired = [k for k, (ts, _) in self._entries.items() if now_mono - ts > self.ttl_seconds]
            for key in expired:
                self._entries.pop(key, None)
            cached = dict(self._entries)
        camera_ids = sorted({cam_id for _, cam_id in cached})
        result = {}
        for cam_id in camera_ids:
            try:
                active = self._active_owner(ownership, cam_id, now_mono)
            except Exception:
                continue
            if not isinstance(active, dict):
                continue
            owner_node = active.get("node_id")
            pair = cached.get((owner_node, cam_id))
            if pair is None:
                continue
            ts, entry = pair
            age = now_mono - ts
            if age > self.ttl_seconds or age < 0:
                continue
            # 현재 활성 담당권의 노드·배정·세대·세션과 모두 일치하는 박스만 노출해 구실행 잔상을 막는다.
            if any(
                entry.get(field) != active.get(field)
                for field in ("node_id", "assignment_id", "epoch", "session_id", "supervisor_boot_id")
            ):
                continue
            result[cam_id] = {
                "node_id": entry["node_id"],
                "assignment_id": entry["assignment_id"],
                "epoch": entry["epoch"],
                "observed_at": entry["observed_at"],
                "age_seconds": round(age, 3),
                "frame_width": entry["frame_width"],
                "frame_height": entry["frame_height"],
                "detections": entry["detections"],
                "zone_counts": dict(entry.get("zone_counts") or {}),
            }
        return {"cameras": result, "queried_at": _utc(time.time())}


class EdgeControllerHandler(EdgeRegistryHandler):
    """노드 결과 접수·제어·최종 모의 수신의 인증 권한을 구분한다."""

    def end_headers(self):
        if (
            self.path.endswith("/preview")
            or self.path == "/v1/detections"
            or self.path == "/v1/zones"
            or self.path.startswith("/v1/zones/")
            or self.path.endswith("/zones")
            or self.path.startswith("/v1/orchestration/automatic-mode")
        ):
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()

    def _control_role(self):
        try:
            self._authorize_token(self.server.role_tokens['control'])
            return 'manual'
        except RegistryError as error:
            if error.status != 401:
                raise
        self._authorize_token(self.server.role_tokens.get('automatic_handoff'))
        return 'automatic'

    def _dispatch(self, method):
        if method == "GET" and self.path in ("/viewer", "/viewer.js", "/automatic-mode.mjs"):
            return self._viewer_asset()
        if self.path in ("/v1/nodes", "/v1/nodes/register") or re.fullmatch(
            r"/v1/nodes/[A-Za-z0-9_.-]+/reports", self.path
        ):
            return super()._dispatch(method)
        self.close_connection = True
        store = self.server.ownership
        try:
            camera = re.fullmatch(
                r"/v1/cameras/([A-Za-z0-9_.-]+)(/(?:prepare|progress|view|preview))?",
                self.path,
            )
            assignment = re.fullmatch(
                r"/v1/assignments/([A-Za-z0-9_.-]+)/(activate|abort)", self.path
            )
            result = re.fullmatch(r"/v1/nodes/([A-Za-z0-9_.-]+)/results", self.path)
            detections_push = re.fullmatch(r"/v1/nodes/([A-Za-z0-9_.-]+)/detections", self.path)
            zones_node = re.fullmatch(r"/v1/nodes/([A-Za-z0-9_.-]+)/zones", self.path)
            zone_cam = re.fullmatch(r"/v1/zones/([A-Za-z0-9_.-]+)", self.path)
            receipt = re.fullmatch(
                r"/v1/nodes/([A-Za-z0-9_.-]+)/receipts/([A-Za-z0-9_.-]+)", self.path
            )
            consume = re.fullmatch(r"/v1/results/([A-Za-z0-9_.-]+)/consume", self.path)
            if self.path == "/v1/orchestration/automatic-mode" and method in {"GET", "POST"}:
                # 웹에는 담당권 발급 토큰 대신 모드 전용 역할만 제공한다.
                self._authorize_token(self.server.role_tokens.get("automatic_mode"))
                if not hasattr(store, "automatic_mode"):
                    raise RegistryError(503, "shared_automatic_mode_unavailable")
                response = store.automatic_mode(self._body() if method == "POST" else None)
            elif self.path == "/v1/orchestration/automatic-mode/status" and method == "GET":
                self._authorize()
                if not hasattr(store, "automatic_mode"):
                    raise RegistryError(503, "shared_automatic_mode_unavailable")
                response = store.automatic_mode()
            elif method == "GET" and camera and not camera[2]:
                self._authorize()
                response = store.camera(camera[1])
            elif method == "GET" and camera and camera[2] == "/progress":
                self._authorize()
                response = store.result_progress(camera[1])
            elif method == "GET" and camera and camera[2] == "/view":
                self._authorize()
                response = store.view(camera[1])
                response["preview_available"] = self.server.preview_relay is not None
            elif method == "GET" and camera and camera[2] == "/preview":
                self._authorize()
                if self.server.preview_relay is None:
                    raise RegistryError(503, "preview_disabled")
                response = self.server.preview_relay.frame(
                    camera[1], self.headers.get("X-Edge-Assignment-Id")
                )
            elif method == "POST" and camera and camera[2] == "/prepare":
                role, body = self._control_role(), self._body()
                if role == 'automatic' and 'automatic_revision' not in body:
                    raise RegistryError(400, 'automatic_revision_required')
                response = store.prepare(camera[1], body)
            elif method == "POST" and assignment:
                if self._control_role() == 'automatic':
                    if not hasattr(store, 'authorize_automatic_assignment'):
                        raise RegistryError(503, 'shared_automatic_mode_unavailable')
                    store.authorize_automatic_assignment(assignment[1])
                action = store.activate if assignment[2] == "activate" else store.abort
                response = action(assignment[1], self._body())
            elif method == "POST" and result:
                self._authorize(result[1])
                response = store.receive(result[1], self._body())
            elif method == "POST" and detections_push:
                # 라이브 오버레이용 메모리 캐시만 갱신하며 담당권·DB·etcd를 건드리지 않는다.
                self._authorize(detections_push[1])
                response = self.server.live_detections.update(detections_push[1], self._body())
            elif method == "GET" and self.path == "/v1/detections":
                self._authorize()
                response = self.server.live_detections.snapshot(store)
            elif method == "GET" and self.path == "/v1/zones":
                self._authorize()
                if not hasattr(store, "zones_config"):
                    raise RegistryError(503, "zones_config_unavailable")
                response = store.zones_config()
            elif method == "GET" and zones_node:
                # 노드 에이전트는 reader 토큰 대신 자기 노드 토큰으로 공용 구역 설정을 조회한다.
                self._authorize(zones_node[1])
                if not hasattr(store, "zones_config"):
                    raise RegistryError(503, "zones_config_unavailable")
                response = store.zones_config()
            elif method == "GET" and zone_cam:
                self._authorize()
                if not hasattr(store, "zones_config"):
                    raise RegistryError(503, "zones_config_unavailable")
                response = store.zones_config(zone_cam[1])
            elif method == "POST" and zone_cam:
                # 구역 수정은 운영자(automatic_mode) 또는 control 역할 토큰만 허용한다.
                try:
                    self._authorize_token(self.server.role_tokens.get("automatic_mode"))
                except RegistryError as err:
                    if err.status != 401:
                        raise
                    self._authorize_token(self.server.role_tokens.get("control"))
                if not hasattr(store, "zones_config"):
                    raise RegistryError(503, "zones_config_unavailable")
                body = self._body()
                if not isinstance(body, dict) or "zones" not in body:
                    raise RegistryError(400, "invalid_zones_payload")
                response = store.zones_config(zone_cam[1], body["zones"])
            elif method == "GET" and receipt:
                self._authorize(receipt[1])
                response = store.receipt(receipt[1], receipt[2])
            elif method == "GET" and self.path == "/v1/results/pending":
                self._authorize_token(self.server.role_tokens["consumer"])
                response = {"results": store.pending()}
            elif method == "POST" and consume:
                self._authorize_token(self.server.role_tokens["consumer"])
                body = self._body()
                _fields(body, {"sha256"})
                response = store.consume(consume[1], body["sha256"])
            else:
                raise RegistryError(404, "not_found")
            self._respond(200, response)
        except RegistryError as error:
            self._respond(error.status, {"error": error.code})
        except sqlite3.Error as exc:
            self._storage_unavailable(exc)

    def _viewer_asset(self):
        # 빈 조회 화면만 공개한다. 실제 상태는 기존 읽기 토큰 없이는 조회할 수 없다.
        self.close_connection = True
        filename, content_type = {
            '/viewer': ('edge-viewer.html', 'text/html; charset=utf-8'),
            '/viewer.js': ('edge-viewer.js', 'text/javascript; charset=utf-8'),
            '/automatic-mode.mjs': ('automatic-mode.mjs', 'text/javascript; charset=utf-8'),
        }[self.path]
        try:
            body = (Path(__file__).resolve().parents[2] / "web" / filename).read_bytes()
        except OSError:
            self._respond(503, {"error": "viewer_asset_unavailable"})
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'self'; style-src 'unsafe-inline'; "
            "connect-src 'self'; img-src data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
        )
        self.end_headers()
        self.wfile.write(body)


def create_controller_server(
    registry,
    ownership,
    node_tokens,
    reader_token,
    control_token,
    consumer_token,
    preview_relay=None,
    automatic_mode_token=None,
    automatic_handoff_token=None,
    **options,
):
    roles = {"control": control_token, "consumer": consumer_token}
    if automatic_mode_token is not None:
        roles["automatic_mode"] = automatic_mode_token
    if automatic_handoff_token is not None:
        roles["automatic_handoff"] = automatic_handoff_token
    server = create_edge_server(
        EdgeControllerHandler,
        node_tokens,
        reader_token,
        role_tokens=roles,
        allow_remote=registry.allow_remote_nodes,
        **options,
    )
    server.preview_relay = preview_relay
    # 120ms 라이브 폴링 중 0.5초마다 4채널 etcd mTLS 직렬 재조회 스파이크(150~188ms)가 나지 않도록 1.5초 주기로 캐시한다.
    server.live_detections = LiveDetectionCache(owner_ttl_seconds=1.5)
    server.registry = registry
    server.ownership = ownership
    return server
