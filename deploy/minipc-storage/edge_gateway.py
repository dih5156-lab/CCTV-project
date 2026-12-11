"""미니PC 통합 관제용 엣지 운영 게이트웨이 읽기·제어 프록시.

미니PC 콘솔의 Bearer 인증을 통과한 동일 출처 요청만 페어링된 Jetson 게이트웨이
(/public-api, /zone-api, /model-api, /face-api, /stream-api)로 전달하며,
콘솔 토큰은 상위 요청에서 제거해 내부 평문 HTTP 구간으로 유출되지 않게 한다.
"""

from __future__ import annotations

import hmac
import json
import os
import re
import ssl
import stat
from http.client import HTTPConnection, HTTPSConnection
from pathlib import Path
from urllib.parse import urlsplit

import receive

EDGE_PREFIXES = (
    "/public-api/",
    "/zone-api/",
    "/model-api/",
    "/face-api/",
    "/stream-api/",
)
ALLOWED_METHODS = frozenset({"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE"})
MAX_JSON_BODY = 65536
MAX_FACE_BODY = 10 * 1024 * 1024
MAX_UPSTREAM_RESPONSE = 8 * 1024 * 1024
UPSTREAM_TIMEOUT_SECONDS = 22.0
CAMERA_ZONE_GET_RE = re.compile(r"/zone-api/cameras/([A-Za-z0-9][A-Za-z0-9_.-]{0,63})/zones\Z")
CAMERA_MODEL_GET_RE = re.compile(r"/model-api/cameras/([A-Za-z0-9][A-Za-z0-9_.-]{0,63})/models\Z")


def _private_file(path: str | Path) -> Path:
    target = Path(path)
    info = target.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("private owned configuration file (0600) required")
    return target


def _private_token(path: str | Path) -> str:
    target = _private_file(path)
    token = receive.read_file(target, 257).decode("ascii").strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{32,256}", token):
        raise ValueError("private random token required")
    return token


def is_edge_gateway_path(path: str) -> bool:
    return any(path.startswith(prefix) for prefix in EDGE_PREFIXES)


class EdgeGatewayProxy:
    """동일 출처 운영 탭 요청을 검증 후 페어링된 Jetson 게이트웨이로 중계한다."""

    def __init__(
        self,
        config_file: str | Path,
        reader_token: str,
        live_cameras: list[dict[str, str | None]] | None = None,
    ) -> None:
        config_path = _private_file(config_file)
        config = receive.read_json(config_path)
        allowed_keys = {"gateway_origin", "ca_file", "operator_token_file"}
        if not isinstance(config, dict) or "gateway_origin" not in config or not set(config).issubset(allowed_keys):
            raise ValueError("invalid edge gateway configuration")

        origin = urlsplit(str(config["gateway_origin"]))
        if (
            origin.scheme not in {"http", "https"}
            or not origin.hostname
            or origin.username
            or origin.password
            or origin.path
            or origin.query
            or origin.fragment
        ):
            raise ValueError("fixed HTTP/HTTPS gateway_origin without path or credentials required")

        self.scheme = origin.scheme
        self.host = origin.hostname
        self.port = origin.port or (443 if origin.scheme == "https" else 80)
        self.ssl_context = (
            ssl.create_default_context(cafile=str(config["ca_file"]))
            if origin.scheme == "https"
            else None
        )

        tokens = [reader_token]
        if config.get("operator_token_file"):
            op_tok = _private_token(str(config["operator_token_file"]))
            if op_tok not in tokens:
                tokens.append(op_tok)
        self._allowed_auth = tuple(("Bearer " + tok).encode("ascii") for tok in tokens)
        self.live_cameras = list(live_cameras or [])

    def _authorized(self, header_value: str) -> bool:
        raw = header_value.encode("utf-8")
        if len(raw) > 270:
            return False
        matched = False
        for candidate in self._allowed_auth:
            if hmac.compare_digest(raw, candidate):
                matched = True
        return matched

    def _connect(self) -> HTTPConnection | HTTPSConnection:
        if self.scheme == "https":
            return HTTPSConnection(
                self.host,
                self.port,
                timeout=UPSTREAM_TIMEOUT_SECONDS,
                context=self.ssl_context,
            )
        return HTTPConnection(self.host, self.port, timeout=UPSTREAM_TIMEOUT_SECONDS)

    def _enrich_cameras(self, raw_body: bytes) -> bytes:
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return raw_body
        if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
            return raw_body

        live_by_id = {str(c.get("camera_id") or ""): c for c in self.live_cameras if c.get("camera_id")}
        items: list[dict[str, object]] = []
        seen_ids: set[str] = set()
        for entry in payload["data"]:
            if not isinstance(entry, dict):
                continue
            item = dict(entry)
            cam_id = str(item.get("id") or "")
            raw_url = str(item.get("url") or "")
            # 단일 AI 엔진의 camera_1(0.100)과 4채널 설정의 camera_100이 같은 카메라일 때 중복 표시하지 않고 하나로 합친다.
            if cam_id == "camera_1" and "camera_100" in live_by_id and ("192.168.0.100" in raw_url or not raw_url):
                live_cam = live_by_id["camera_100"]
                seen_ids.add("camera_100")
                items.append(
                    {
                        "id": "camera_100",
                        "name": live_cam.get("name") or item.get("name") or "camera_100",
                        "url": live_cam.get("webrtc_path") or "/webrtc/camera_100/",
                        "enabled": item.get("enabled", True),
                        "stream_available": True,
                        "origin_node": live_cam.get("origin_node"),
                        "ai_engine_managed": True,
                        "zones": item.get("zones") or [],
                    }
                )
                continue
            if cam_id:
                seen_ids.add(cam_id)
            # 내부 RTSP 주소·계정 정보가 브라우저 표에 노출되지 않도록 동일 출처 WebRTC 경로로 치환한다.
            if raw_url.lower().startswith("rtsp://") and cam_id:
                item["url"] = f"/webrtc/{cam_id}/"
            item["ai_engine_managed"] = True
            items.append(item)

        for live_cam in self.live_cameras:
            cam_id = str(live_cam.get("camera_id") or "")
            if not cam_id or cam_id in seen_ids:
                continue
            seen_ids.add(cam_id)
            items.append(
                {
                    "id": cam_id,
                    "name": live_cam.get("name") or cam_id,
                    "url": live_cam.get("webrtc_path") or f"/webrtc/{cam_id}/",
                    "enabled": True,
                    "stream_available": True,
                    "origin_node": live_cam.get("origin_node"),
                    "ai_engine_managed": False,
                    "zones": [],
                }
            )
        payload["data"] = items
        return json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")

    def request(self, environ: dict[str, object]) -> tuple[int, str, bytes]:
        """검증된 요청을 상위 게이트웨이로 전달하고 (status, content_type, body)를 반환한다."""
        auth = str(environ.get("HTTP_AUTHORIZATION", ""))
        if not self._authorized(auth):
            raise PermissionError("UNAUTHORIZED")

        if environ.get("HTTP_SEC_FETCH_SITE") not in (None, "same-origin", "none"):
            raise ValueError("cross-site request rejected")

        method = str(environ.get("REQUEST_METHOD", "GET")).upper()
        if method not in ALLOWED_METHODS:
            raise LookupError("METHOD_NOT_ALLOWED")

        path = str(environ.get("PATH_INFO", ""))
        query = str(environ.get("QUERY_STRING", ""))
        lowered = (path + "?" + query).lower()
        if (
            not is_edge_gateway_path(path)
            or ".." in path
            or "%2e" in lowered
            or "\\" in path
            or any(ord(ch) < 32 for ch in path)
            or any(ord(ch) < 32 for ch in query)
        ):
            raise ValueError("invalid gateway path")

        body: bytes | None = None
        if method in {"POST", "PUT", "PATCH"}:
            max_body = MAX_FACE_BODY if path == "/face-api/faces" else MAX_JSON_BODY
            raw_len = str(environ.get("CONTENT_LENGTH") or "0").strip()
            if not re.fullmatch(r"[0-9]{1,9}", raw_len):
                raise ValueError("invalid content length")
            content_len = int(raw_len)
            if content_len > max_body:
                raise OverflowError("PAYLOAD_TOO_LARGE")
            if content_len > 0:
                wsgi_input = environ.get("wsgi.input")
                body = wsgi_input.read(content_len) if hasattr(wsgi_input, "read") else b""
                if len(body) != content_len:
                    raise ValueError("incomplete request body")

        # 콘솔 인증 헤더·쿠키는 제거하고 콘텐츠 협상 헤더만 최소 전달한다.
        forward_headers: dict[str, str] = {"Accept": "*/*"}
        content_type = str(environ.get("CONTENT_TYPE") or "").strip()
        if body is not None and content_type:
            forward_headers["Content-Type"] = content_type

        def _send_upstream(target: str) -> tuple[int, str, bytes]:
            conn = self._connect()
            try:
                conn.request(method, target, body=body, headers=forward_headers)
                resp = conn.getresponse()
                raw = resp.read(MAX_UPSTREAM_RESPONSE + 1)
                if len(raw) > MAX_UPSTREAM_RESPONSE:
                    raise OverflowError("UPSTREAM_RESPONSE_TOO_LARGE")
                return resp.status, (resp.getheader("Content-Type") or "application/json; charset=utf-8"), raw
            finally:
                conn.close()

        upstream_target = f"{path}?{query}" if query else path
        resp_status, resp_ct, resp_body = _send_upstream(upstream_target)

        # 단일 AI 엔진이 camera_1(0.100) ID로 실행 중일 때 camera_100 제어·스냅샷 요청을 투명하게 연결한다.
        if resp_status == 404 and path in {
            "/model-api/cameras/camera_100/models",
            "/zone-api/cameras/camera_100/zones",
            "/stream-api/snapshot/camera_100",
        }:
            alias_path = path.replace("camera_100", "camera_1", 1)
            alias_target = f"{alias_path}?{query}" if query else alias_path
            resp_status, resp_ct, resp_body = _send_upstream(alias_target)

        # 단일 AI 엔진(camera_1)에 등록되지 않은 분산 채널 조회 시 404 오류 대신 읽기 전용 빈 상태를 반환한다.
        if method == "GET" and resp_status == 404:
            zone_match = CAMERA_ZONE_GET_RE.fullmatch(path)
            if zone_match:
                fallback = {
                    "camera_id": zone_match.group(1),
                    "zones": [],
                    "managed_by": "orchestration",
                }
                return 200, "application/json; charset=utf-8", json.dumps(fallback).encode("utf-8")
            model_match = CAMERA_MODEL_GET_RE.fullmatch(path)
            if model_match:
                fallback = {
                    "camera_id": model_match.group(1),
                    "model_settings": {},
                    "managed_by": "orchestration",
                }
                return 200, "application/json; charset=utf-8", json.dumps(fallback).encode("utf-8")

        if method == "GET" and path == "/public-api/api/v1/cameras" and resp_status == 200 and not query:
            resp_body = self._enrich_cameras(resp_body)

        return resp_status, resp_ct, resp_body
