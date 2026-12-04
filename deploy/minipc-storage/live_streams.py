"""미니PC 통합 관제용 4채널 실시간 WebRTC 경로 및 담당 노드 추론 프리뷰 읽기 프록시.

정적 화면에는 카메라 주소·인증값을 넣지 않고, 조회 토큰 검증 뒤에만
동일 출처 WebRTC 경로와 담당권이 대조된 추론 프리뷰 프레임을 반환한다.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
import ssl
import stat
import time
from http.client import HTTPSConnection
from pathlib import Path
from urllib.parse import urlsplit

import receive
from node_status import identifier

WEBRTC_PATH = re.compile(r"/webrtc/[A-Za-z0-9][A-Za-z0-9_.-]{0,63}/\Z")
CONTROLLER_STATES = frozenset(
    {"unassigned", "preparing", "reconciling", "unavailable", "awaiting_results", "running", "switching"}
)
ACTIVE_KEYS = (
    "node_id",
    "camera_id",
    "assignment_id",
    "epoch",
    "supervisor_boot_id",
    "session_id",
    "activation_id",
)


def _private_file(path: str | Path) -> Path:
    target = Path(path)
    info = target.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("private owned file (0600) required")
    return target


def _private_token(path: str | Path) -> str:
    target = _private_file(path)
    token = receive.read_file(target, 257).decode("ascii").strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{32,128}", token):
        raise ValueError("private random token required")
    return token


def _parse_strict_json(raw: bytes) -> object:
    def _reject_nan(_value: str) -> None:
        raise ValueError("non-finite JSON")

    return json.loads(raw, object_pairs_hook=receive.unique_object, parse_constant=_reject_nan)


def _webrtc_path(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("invalid webrtc_path")
    path = value if value.endswith("/") else value + "/"
    if not WEBRTC_PATH.fullmatch(path):
        raise ValueError("same-origin /webrtc/<camera_id>/ path required")
    return path


def _validate_camera_entry(entry: object) -> dict[str, str | None]:
    if not isinstance(entry, dict):
        raise ValueError("camera entry must be object")
    allowed = {"camera_id", "name", "origin_node", "webrtc_path", "grid_webrtc_path", "raw_webrtc_path"}
    if not {"camera_id", "name"}.issubset(entry) or not set(entry).issubset(allowed):
        raise ValueError("invalid camera configuration keys")
    camera_id = identifier(entry["camera_id"])
    name = entry["name"]
    if not isinstance(name, str) or not 1 <= len(name.strip()) <= 80 or any(ord(c) < 32 for c in name):
        raise ValueError("invalid camera display name")
    origin_node = entry.get("origin_node")
    if origin_node is not None:
        identifier(origin_node)
    result = {
        "camera_id": camera_id,
        "name": name.strip(),
        "origin_node": origin_node,
        "webrtc_path": _webrtc_path(entry.get("webrtc_path", f"/webrtc/{camera_id}/")),
    }
    # 보조 영상이 지정된 카드에만 경로를 공개하고 기존 설치의 응답 형식을 유지한다.
    grid_path = _webrtc_path(entry.get("grid_webrtc_path"))
    if grid_path is not None:
        if result["webrtc_path"] is None:
            raise ValueError("grid path requires a live camera")
        result["grid_webrtc_path"] = grid_path
    raw_path = _webrtc_path(entry.get("raw_webrtc_path"))
    if raw_path is not None:
        # 현장 원본 전환은 같은 카메라의 전용 경로에만 허용한다.
        if not result["webrtc_path"] or raw_path != f"/webrtc/{camera_id}_raw/" or raw_path == result["webrtc_path"]:
            raise ValueError("same-camera raw WebRTC path required")
        result["raw_webrtc_path"] = raw_path
    return result


class LiveStreamProxy:
    """4채널 WebRTC 설정 조회와 선택적 제어기 추론 프리뷰 대조를 수행한다."""

    def __init__(self, config_file: str | Path, reader_token: str) -> None:
        config_path = _private_file(config_file)
        config = receive.read_json(config_path)
        if not isinstance(config, dict) or not {"cameras"}.issubset(config):
            raise ValueError("cameras list required in live configuration")
        if not set(config).issubset({"cameras", "controller_preview"}):
            raise ValueError("unexpected keys in live configuration")

        raw_cameras = config["cameras"]
        if not isinstance(raw_cameras, list) or not 1 <= len(raw_cameras) <= 4:
            raise ValueError("1 to 4 cameras required for smartpole console")

        cameras: list[dict[str, str | None]] = []
        seen: set[str] = set()
        for raw in raw_cameras:
            validated = _validate_camera_entry(raw)
            cam_id = str(validated["camera_id"])
            if cam_id in seen:
                raise ValueError("duplicate camera_id in live configuration")
            seen.add(cam_id)
            cameras.append(validated)
        self.cameras = cameras
        self.by_id = {str(item["camera_id"]): item for item in cameras}

        preview_cfg = config.get("controller_preview")
        self.controller: dict[str, object] | None = None
        if preview_cfg is not None:
            if not isinstance(preview_cfg, dict) or set(preview_cfg) != {
                "backend_origin",
                "ca_file",
                "backend_token_file",
            }:
                raise ValueError("invalid controller_preview configuration")
            origin = urlsplit(preview_cfg["backend_origin"])
            if (
                origin.scheme != "https"
                or not origin.hostname
                or origin.username
                or origin.password
                or origin.path
                or origin.query
                or origin.fragment
            ):
                raise ValueError("fixed HTTPS backend_origin required")
            backend_token = _private_token(preview_cfg["backend_token_file"])
            if backend_token == reader_token:
                raise ValueError("separate backend reader token required")
            context = ssl.create_default_context(cafile=preview_cfg["ca_file"])
            self.controller = {
                "host": origin.hostname,
                "port": origin.port or 443,
                "context": context,
                "token": backend_token,
            }

    def list_cameras(self) -> dict[str, object]:
        return {
            "cameras": [dict(item) for item in self.cameras],
            "preview_configured": self.controller is not None,
            "scope": "4-channel WebRTC live paths and optional owner-verified inference preview",
        }

    def _controller_get(self, path: str, extra_headers: dict[str, str] | None = None) -> tuple[int, dict[str, object]]:
        assert self.controller is not None
        headers = {"Authorization": "Bearer " + str(self.controller["token"])}
        if extra_headers:
            headers.update(extra_headers)
        conn = HTTPSConnection(
            str(self.controller["host"]),
            int(self.controller["port"]),
            timeout=3,
            context=self.controller["context"],
        )
        try:
            conn.request("GET", path, headers=headers)
            resp = conn.getresponse()
            raw = resp.read(1048577)
            if len(raw) > 1048576:
                raise ValueError("controller response too large")
            body = _parse_strict_json(raw) if raw else {}
            if not isinstance(body, dict):
                raise ValueError("controller response must be JSON object")
            return resp.status, body
        finally:
            conn.close()

    def read_inference_preview(self, camera_id: str) -> dict[str, object]:
        identifier(camera_id)
        if camera_id not in self.by_id:
            raise KeyError(camera_id)
        origin_node = self.by_id[camera_id]["origin_node"]
        if self.controller is None:
            return {
                "camera_id": camera_id,
                "origin_node": origin_node,
                "preview_state": "not_configured",
                "assigned_node": None,
                "epoch": None,
            }

        status_code, view = self._controller_get(f"/v1/cameras/{camera_id}/view")
        if status_code != 200 or view.get("camera_id") != camera_id:
            raise ValueError("controller view lookup failed")
        ctrl_status = view.get("status")
        if ctrl_status not in CONTROLLER_STATES:
            raise ValueError("invalid controller status")

        active = view.get("active")
        if active is None:
            return {
                "camera_id": camera_id,
                "origin_node": origin_node,
                "preview_state": "unassigned",
                "controller_status": ctrl_status,
                "assigned_node": None,
                "epoch": None,
            }
        if not isinstance(active, dict):
            raise ValueError("invalid active owner")
        expected: dict[str, object] = {}
        for key in ACTIVE_KEYS:
            val = active.get(key)
            if key == "epoch":
                if type(val) is not int or val <= 0:
                    raise ValueError("invalid active epoch")
            else:
                identifier(val)
            expected[key] = val
        if expected["camera_id"] != camera_id:
            raise ValueError("active camera mismatch")

        if view.get("inference_ready") is not True:
            return {
                "camera_id": camera_id,
                "origin_node": origin_node,
                "preview_state": "awaiting_inference",
                "controller_status": ctrl_status,
                "assigned_node": expected["node_id"],
                "epoch": expected["epoch"],
            }
        if view.get("preview_available") is not True:
            return {
                "camera_id": camera_id,
                "origin_node": origin_node,
                "preview_state": "preview_disabled",
                "controller_status": ctrl_status,
                "assigned_node": expected["node_id"],
                "epoch": expected["epoch"],
            }

        started = time.monotonic()
        p_code, payload = self._controller_get(
            f"/v1/cameras/{camera_id}/preview",
            {"X-Edge-Assignment-Id": str(expected["assignment_id"])},
        )
        elapsed = time.monotonic() - started
        if p_code in (409, 503):
            return {
                "camera_id": camera_id,
                "origin_node": origin_node,
                "preview_state": "awaiting_frame",
                "controller_status": ctrl_status,
                "assigned_node": expected["node_id"],
                "epoch": expected["epoch"],
            }
        if p_code != 200:
            raise ValueError("controller preview lookup failed")

        # 담당권 세대·실행 ID·프레임 신선도(2초 미만)·JPEG SHA-256을 모두 검증해 묵은 영상이나 다른 노드 영상을 차단한다.
        edge = payload.get("edge")
        if not isinstance(edge, dict) or any(edge.get(k) != expected[k] for k in ACTIVE_KEYS):
            raise ValueError("preview owner mismatch")
        frame = payload.get("frame")
        if not isinstance(frame, dict) or frame.get("camera_id") != camera_id:
            raise ValueError("preview frame mismatch")
        frame_token = frame.get("frame_token")
        generation = frame.get("generation")
        if type(frame_token) is not int or frame_token <= 0 or type(generation) is not int or generation < 0:
            raise ValueError("invalid frame counters")
        age = payload.get("age_seconds")
        if type(age) not in (int, float) or not math.isfinite(age) or age < 0:
            raise ValueError("invalid preview age")
        total_age = float(age) + elapsed
        if total_age >= 2.0:
            return {
                "camera_id": camera_id,
                "origin_node": origin_node,
                "preview_state": "awaiting_frame",
                "controller_status": ctrl_status,
                "assigned_node": expected["node_id"],
                "epoch": expected["epoch"],
            }

        jpeg_b64 = payload.get("jpeg_base64")
        digest = payload.get("sha256")
        if (
            not isinstance(jpeg_b64, str)
            or len(jpeg_b64) > 699052
            or not isinstance(digest, str)
            or not re.fullmatch(r"[a-f0-9]{64}", digest)
        ):
            raise ValueError("invalid preview image metadata")
        image_bytes = base64.b64decode(jpeg_b64, validate=True)
        if (
            not 4 <= len(image_bytes) <= 524288
            or not image_bytes.startswith(b"\xff\xd8")
            or not image_bytes.endswith(b"\xff\xd9")
            or hashlib.sha256(image_bytes).hexdigest() != digest
        ):
            raise ValueError("preview image signature or sha256 mismatch")

        return {
            "camera_id": camera_id,
            "origin_node": origin_node,
            "preview_state": "ok",
            "controller_status": ctrl_status,
            "assigned_node": expected["node_id"],
            "epoch": expected["epoch"],
            "assignment_id": expected["assignment_id"],
            "frame": {
                "generation": generation,
                "frame_token": frame_token,
                "received_at": frame.get("received_at"),
            },
            "age_seconds": round(total_age, 3),
            "jpeg_base64": jpeg_b64,
            "sha256": digest,
        }
