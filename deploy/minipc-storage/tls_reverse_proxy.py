#!/usr/bin/env python3
"""미니PC 통합 관제 웹용 표준 라이브러리 LAN HTTPS 리버스 프록시.

nginx 설치나 루트 권한이 없는 미니PC 환경에서도 Windows Chrome의 HTTPS·Web Crypto
요구사항을 충족하고, 루프백 전용 archive_api.py(127.0.0.1) 앞단에서 동시 요청을 처리한다.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import socket
import ssl
import stat
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from socketserver import ThreadingMixIn

MAX_BODY_BYTES = 65536
MAX_FACE_BODY_BYTES = 10 * 1024 * 1024
WHEP_OFFER_PATH = re.compile(r"/webrtc/[A-Za-z0-9][A-Za-z0-9_.-]{0,63}/whep")
MEDIA_DIRECTIONS = {b"a=recvonly", b"a=sendonly", b"a=sendrecv", b"a=inactive"}
ROTATED_VIDEO_STYLE = b"<style>video#video { transform: rotate(180deg); }</style>"


def video_only_offer(body: bytes) -> bytes:
    """WHEP 제안의 음성 방향만 비활성화하고 영상·ICE·MID를 유지한다."""
    separator = b"\r\n" if b"\r\n" in body else b"\n"
    sections = body.split(separator + b"m=")
    for index, section in enumerate(sections):
        if index == 0 or not section.startswith(b"audio "):
            continue
        # 음성 섹션 자체를 지우면 브라우저 제안과 응답의 미디어 순서가 달라진다.
        lines = [line for line in section.split(separator) if line not in MEDIA_DIRECTIONS]
        position = len(lines) - 1 if lines[-1] == b"" else len(lines)
        lines.insert(position, b"a=inactive")
        sections[index] = separator.join(lines)
    return (separator + b"m=").join(sections)

# 콘솔 붙여넣기 없이 읽기 전용 통계를 표시하며, 전체 촬영→화면 지연과 구분한다.
WEBRTC_DIAGNOSTICS = r'''<script>
(() => {
  const panel = document.createElement('pre');
  panel.style.cssText = 'position:fixed;bottom:0;left:0;right:0;z-index:10000;background:#111e;color:white;padding:16px;white-space:pre-wrap;font:16px monospace';
  panel.textContent = '영상 연결 대기 중 · 60초 수신 점검';
  document.body.appendChild(panel);
  let previous = null, previousPc = null, samples = 0;
  const compare = location.search === '?diagnostics=2';
  let receiver = null, savedTarget = null, phase = '기본', attempted = false;
  const totals = {};
  function restoreTarget() {
    if (receiver) { try { receiver.jitterBufferTarget = savedTarget; } catch (_) {} receiver = null; }
  }
  window.addEventListener('pagehide', restoreTarget, {once:true});
  const deadline = performance.now() + 60000;
  const delta = (current, old, key) => Number.isFinite(current[key]) && Number.isFinite(old[key]) && current[key] >= old[key] ? current[key] - old[key] : null;
  const ratio = (numerator, denominator, scale = 1) => numerator !== null && denominator > 0 ? numerator / denominator * scale : null;
  const display = value => Number.isFinite(value) ? value.toFixed(1) : '미지원/표본 없음';
  async function sample() {
    try {
      const pc = typeof reader !== 'undefined' && reader && reader.pc;
      if (!pc || pc.connectionState !== 'connected') {
        previous = null;
        panel.textContent = '영상 연결 대기 중 · 60초 수신 점검';
      } else {
        if (previousPc && previousPc !== pc) { restoreTarget(); phase = '재연결 / 기본'; attempted = true; }
        const reports = [...(await pc.getStats()).values()];
        const current = reports.find(x => x.type === 'inbound-rtp' && (x.kind || x.mediaType) === 'video');
        if (current && previous && previousPc === pc && current.id === previous.id) {
          const elapsed = delta(current, previous, 'timestamp');
          const decoded = delta(current, previous, 'framesDecoded');
          const emitted = delta(current, previous, 'jitterBufferEmittedCount');
          samples += 1;
          const bucket = totals[phase] || (totals[phase] = {seconds:0, frames:0, delay:0, emitted:0, freezes:null, dropped:null});
          if (elapsed > 0 && decoded !== null) { bucket.seconds += elapsed / 1000; bucket.frames += decoded; }
          const delay = delta(current, previous, 'jitterBufferDelay');
          if (delay !== null && emitted > 0) { bucket.delay += delay; bucket.emitted += emitted; }
          const freezes = delta(current, previous, 'freezeCount'), dropped = delta(current, previous, 'framesDropped');
          if (freezes !== null) bucket.freezes = (bucket.freezes || 0) + freezes;
          if (dropped !== null) bucket.dropped = (bucket.dropped || 0) + dropped;
          panel.textContent = [
            '카메라 101 · Chrome 수신 점검 (' + samples + '회 / ' + phase + ')',
            '수신/디코딩 FPS: ' + display(ratio(decoded, elapsed, 1000)),
            '브라우저 버퍼 대기: ' + display(ratio(delta(current, previous, 'jitterBufferDelay'), emitted, 1000)) + ' ms',
            '버퍼 최소 필요값: ' + display(ratio(delta(current, previous, 'jitterBufferMinimumDelay'), emitted, 1000)) + ' ms',
            '프레임 디코딩: ' + display(ratio(delta(current, previous, 'totalDecodeTime'), decoded, 1000)) + ' ms',
            '재생 처리: ' + display(ratio(delta(current, previous, 'totalProcessingDelay'), decoded, 1000)) + ' ms',
            '패킷 손실 증가: ' + display(delta(current, previous, 'packetsLost')),
            '프레임 버림 증가: ' + display(delta(current, previous, 'framesDropped')),
            '멈춤 증가: ' + display(delta(current, previous, 'freezeCount')),
            '최근 구간 값이며 전체 촬영→화면 지연은 아닙니다.',
            ...Object.entries(totals).map(([name, value]) => name + ' 평균: ' + display(ratio(value.frames, value.seconds)) + ' FPS / 버퍼 ' + display(ratio(value.delay, value.emitted, 1000)) + ' ms / 멈춤 ' + display(value.freezes) + ' / 버림 ' + display(value.dropped))
          ].join('\n');
          // 점검 2에서만 기본 15초 뒤 낮은 대기 목표를 비교하고 종료 때 복원한다.
          if (compare && !attempted && samples >= 3) {
            attempted = true;
            const candidate = pc.getReceivers().find(x => x.track && x.track.kind === 'video');
            if (candidate && 'jitterBufferTarget' in candidate) {
              savedTarget = candidate.jitterBufferTarget;
              candidate.jitterBufferTarget = 0;
              receiver = candidate;
              phase = '낮은 대기 목표';
            } else phase = '브라우저 미지원';
          }
        }
        previous = current || null;
        previousPc = pc;
      }
    } catch (_) {
      previous = null;
      panel.textContent = '수신 통계를 읽지 못했습니다. 영상 연결 상태를 확인해 주세요.';
    }
    if (performance.now() < deadline) setTimeout(sample, 5000);
    else { restoreTarget(); panel.textContent += '\n점검 종료 · 원래 대기 목표 복원 · 결과를 복사하거나 사진으로 알려주세요.'; }
  }
  sample();
})();
</script>'''.encode('utf-8')


def add_webrtc_diagnostics(method: str, path: str, status: int, content_type: str, body: bytes) -> bytes:
    # 정확한 점검 URL의 성공한 HTML만 바꿔 WHEP·인증 오류·일반 화면은 보존한다.
    if method in {'GET', 'HEAD'} and path in {'/webrtc/camera_101/?diagnostics=1', '/webrtc/camera_101/?diagnostics=2'} and status == 200 and content_type.lower().startswith('text/html'):
        return body.replace(b'</body>', WEBRTC_DIAGNOSTICS + b'</body>', 1)
    return body


HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
    }
)


def _validate_private_key_file(path: Path) -> Path:
    # 개인키가 다른 계정에 노출된 상태로는 기동하지 않도록 소유자 전용(0600) 권한을 강제한다.
    try:
        st = os.lstat(path)
    except OSError as exc:
        raise ValueError(f"TLS key file missing: {path}") from exc
    if not stat.S_ISREG(st.st_mode):
        raise ValueError("TLS key file must be a regular file")
    if st.st_mode & 0o077:
        raise ValueError("TLS key file must not be accessible to group or others (chmod 600)")
    return path


def build_ssl_context(cert_file: Path, key_file: Path) -> ssl.SSLContext:
    _validate_private_key_file(key_file)
    if not cert_file.is_file():
        raise ValueError(f"TLS cert file missing: {cert_file}")
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(certfile=str(cert_file), keyfile=str(key_file))
    return ctx


class BoundedTLSHTTPServer(ThreadingMixIn, HTTPServer):
    """동시 연결 폭주를 막으면서 유휴 소켓이 다른 요청을 차단하지 않게 제한한다."""

    daemon_threads = True
    allow_reuse_address = True
    max_concurrent_requests = 32
    socket_timeout_seconds = 10.0

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        ssl_context: ssl.SSLContext,
        upstream_port: int,
        webrtc_upstream_port: int = 8889,
        webrtc_upstream_host: str = "127.0.0.1",
    ) -> None:
        super().__init__(server_address, handler_cls)
        self.ssl_context = ssl_context
        self.upstream_port = upstream_port
        self.webrtc_upstream_port = webrtc_upstream_port
        self.webrtc_upstream_host = webrtc_upstream_host
        # 설치 방향은 같은 모델이라도 다르므로 현장에서 지정한 라이브 경로에만 적용한다.
        self.rotated_webrtc_pages = {
            f"/webrtc/{channel.strip()}/"
            for channel in os.environ.get("CCTV_VIEW_ROTATE_180_CAMERAS", "").split(",")
            if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", channel.strip())
        }
        self._concurrency_gate = threading.BoundedSemaphore(self.max_concurrent_requests)

    def get_request(self) -> tuple[socket.socket, tuple[str, int]]:
        raw_sock, addr = super().get_request()
        raw_sock.settimeout(self.socket_timeout_seconds)
        try:
            tls_sock = self.ssl_context.wrap_socket(raw_sock, server_side=True)
        except OSError:
            raw_sock.close()
            raise
        return tls_sock, addr

    def process_request(self, request: socket.socket, client_address: tuple[str, int]) -> None:
        if not self._concurrency_gate.acquire(timeout=2.0):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self._concurrency_gate.release()
            raise

    def process_request_thread(self, request: socket.socket, client_address: tuple[str, int]) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._concurrency_gate.release()

    def handle_error(self, request: object, client_address: object) -> None:
        # 브라우저 새로고침·탭 전환으로 TLS 연결이 먼저 끊긴 정상 종료는 journal 트레이스백으로 도배하지 않는다.
        exc = sys.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionResetError, TimeoutError, ssl.SSLError)):
            return
        super().handle_error(request, client_address)


class ReverseProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    upstream_timeout = 25.0

    def log_message(self, fmt: str, *args: object) -> None:
        # 인증 헤더나 민감 쿼리가 표준 오류 로그에 남지 않도록 메서드와 상태 코드만 최소 기록한다.
        return

    def _send_json_error(self, status: int, code: str) -> None:
        payload = json.dumps({"error": code}).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Connection", "close")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError, TimeoutError, ssl.SSLError, OSError):
            pass
        self.close_connection = True

    def _forward(self) -> None:
        if self.command in ("GET", "HEAD") and self.path == "/":
            # LAN 주소 루트로 접속한 사용자를 통합 관제 진입 경로(/console)로 안내한다.
            self.send_response(302)
            self.send_header("Location", "/console")
            self.send_header("Content-Length", "0")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            return

        if self.headers.get("Transfer-Encoding"):
            self._send_json_error(411, "length_required")
            return

        raw_len = self.headers.get("Content-Length", "0")
        try:
            content_len = int(raw_len)
        except ValueError:
            self._send_json_error(400, "invalid_content_length")
            return
        body_limit = (
            MAX_FACE_BODY_BYTES
            if self.command == "POST" and self.path == "/face-api/faces"
            else MAX_BODY_BYTES
        )
        if content_len < 0 or content_len > body_limit:
            self._send_json_error(413, "payload_too_large")
            return

        body = self.rfile.read(content_len) if content_len > 0 else b""
        webrtc_port = getattr(self.server, "webrtc_upstream_port", 8889)
        webrtc_host = getattr(self.server, "webrtc_upstream_host", "127.0.0.1")
        is_webrtc = webrtc_port > 0 and (self.path == "/webrtc" or self.path.startswith("/webrtc/"))
        path = self.path.partition("?")[0]
        rotate_page = (
            is_webrtc and self.command in {"GET", "HEAD"}
            and path in getattr(self.server, "rotated_webrtc_pages", ())
        )
        filter_offer = (
            is_webrtc and self.command == "POST" and WHEP_OFFER_PATH.fullmatch(path)
            and self.headers.get_content_type() == "application/sdp"
        )
        if filter_offer:
            body = video_only_offer(body)

        forward_headers: dict[str, str] = {}
        for key, value in self.headers.items():
            lower = key.lower()
            if lower in HOP_BY_HOP_HEADERS:
                continue
            if filter_offer and lower == "content-length":
                continue
            if rotate_page and lower in {
                "accept-encoding", "range", "if-range", "if-modified-since", "if-none-match"
            }:
                continue
            # WebRTC 중계 경로로는 관제 인증·쿠키 헤더를 전달하지 않는다.
            if is_webrtc and lower in {"authorization", "cookie", "x-api-key"}:
                continue
            forward_headers[key] = value
        client_ip = self.client_address[0] if self.client_address else ""
        prior_xff = self.headers.get("X-Forwarded-For", "").strip()
        forward_headers["X-Forwarded-For"] = f"{prior_xff}, {client_ip}" if prior_xff else client_ip
        forward_headers["X-Forwarded-Proto"] = "https"
        forward_headers["Connection"] = "close"

        upstream_port = getattr(self.server, "upstream_port", 8088)
        target_host = webrtc_host if is_webrtc else "127.0.0.1"
        target_port = webrtc_port if is_webrtc else upstream_port
        target_path = (self.path[7:] or "/") if is_webrtc else self.path

        conn = http.client.HTTPConnection(target_host, target_port, timeout=self.upstream_timeout)
        try:
            # 회전 페이지는 실제 HTML 길이를 계산해야 HEAD와 GET이 같은 헤더를 돌려준다.
            upstream_method = "GET" if rotate_page else self.command
            conn.request(upstream_method, target_path, body=body if content_len > 0 else None, headers=forward_headers)
            resp = conn.getresponse()
            resp_body = resp.read()
        except OSError:
            self._send_json_error(502, "webrtc_upstream_unavailable" if is_webrtc else "upstream_unavailable")
            return
        finally:
            conn.close()

        original_body = resp_body
        resp_body = add_webrtc_diagnostics(
            self.command, self.path, resp.status, resp.getheader('Content-Type', ''), resp_body
        )
        if rotate_page and resp.status == 200 and resp.getheader("Content-Type", "").lower().startswith("text/html"):
            # 플레이어의 영상에만 적용해 외부 관제 버튼과 이미 보정된 AI 프리뷰를 보존한다.
            resp_body = resp_body.replace(b"</head>", ROTATED_VIDEO_STYLE + b"</head>", 1)
        page_changed = resp_body != original_body
        try:
            self.send_response(resp.status)
            for key, value in resp.getheaders():
                lower = key.lower()
                if lower in HOP_BY_HOP_HEADERS or lower == "content-length":
                    continue
                if page_changed and lower in {'etag', 'last-modified', 'cache-control'}:
                    continue
                # MediaMTX WHEP 세션 응답의 절대 경로(/camera_100/whep/...)를 동일 출처(/webrtc/...)로 유지한다.
                if is_webrtc and lower == "location" and value.startswith("/") and not value.startswith("/webrtc/"):
                    value = "/webrtc" + value
                self.send_header(key, value)
            if page_changed:
                self.send_header('Cache-Control', 'no-store')
            self.send_header("Content-Length", str(len(resp_body)))
            self.send_header("Connection", "close")
            self.end_headers()
            if self.command != "HEAD" and resp_body:
                self.wfile.write(resp_body)
        except (BrokenPipeError, ConnectionResetError, TimeoutError, ssl.SSLError, OSError):
            # 클라이언트가 응답 수신 중 소켓을 닫은 경우 안전하게 연결만 종료한다.
            pass
        self.close_connection = True

    do_GET = _forward
    do_HEAD = _forward
    do_POST = _forward
    do_PUT = _forward
    do_DELETE = _forward
    do_OPTIONS = _forward
    do_PATCH = _forward


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CCTV MiniPC LAN HTTPS reverse proxy")
    parser.add_argument("--listen-host", default="0.0.0.0")
    parser.add_argument("--listen-port", type=int, default=8443)
    parser.add_argument("--upstream-port", type=int, default=8088)
    parser.add_argument("--webrtc-upstream-host", default="127.0.0.1")
    parser.add_argument("--webrtc-upstream-port", type=int, default=8889)
    parser.add_argument("--cert-file", required=True)
    parser.add_argument("--key-file", required=True)
    args = parser.parse_args(argv)

    if not (1 <= args.listen_port <= 65535 and 1 <= args.upstream_port <= 65535):
        print("port must be between 1 and 65535", file=sys.stderr)
        return 2
    if not (0 <= args.webrtc_upstream_port <= 65535):
        print("webrtc-upstream-port must be between 0 and 65535", file=sys.stderr)
        return 2
    if args.listen_port == args.upstream_port or (
        args.webrtc_upstream_host in ("127.0.0.1", "localhost", "0.0.0.0")
        and args.listen_port == args.webrtc_upstream_port
    ):
        print("listen-port and local upstream ports must differ", file=sys.stderr)
        return 2

    try:
        ssl_ctx = build_ssl_context(Path(args.cert_file), Path(args.key_file))
        server = BoundedTLSHTTPServer(
            (args.listen_host, args.listen_port),
            ReverseProxyHandler,
            ssl_ctx,
            args.upstream_port,
            args.webrtc_upstream_port,
            args.webrtc_upstream_host,
        )
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        return 0
    finally:
        server.server_close()


if __name__ == "__main__":
    raise SystemExit(main())
