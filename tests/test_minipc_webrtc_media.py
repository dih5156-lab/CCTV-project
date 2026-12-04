"""관제의 음성 비활성 협상과 설치별 회전을 확인한다."""

import http.client
import importlib.util
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[1] / "deploy/minipc-storage/tls_reverse_proxy.py"
SPEC = importlib.util.spec_from_file_location("minipc_tls_proxy", SOURCE)
proxy = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(proxy)


@pytest.mark.parametrize("eol", [b"\r\n", b"\n"])
def test_video_only_sdp_keeps_mids_ice_and_session_direction(eol):
    lines = [
        b"v=0", b"a=group:BUNDLE a v x", b"a=sendrecv", b"m=audio 9 proto 0",
        b"a=mid:a", b"a=recvonly", b"a=ice-ufrag:key", b"m=video 0 proto 96",
        b"a=bundle-only", b"a=mid:v", b"a=recvonly", b"m=application 9 proto webrtc",
        b"a=mid:x", b"m=audio 0 proto 8", b"a=mid:a2", b"",
    ]
    expected = lines[:5] + [lines[6], b"a=inactive"] + lines[7:-1] + [b"a=inactive", b""]
    adjusted = proxy.video_only_offer(eol.join(lines))
    assert adjusted == eol.join(expected)
    assert proxy.video_only_offer(adjusted) == adjusted
    assert proxy.video_only_offer(b"v=0\r\nm=video 9 proto 96\r\n") == b"v=0\r\nm=video 9 proto 96\r\n"


def test_proxy_forwards_correct_length_and_rotates_only_selected_live_page():
    received = []
    html = b"<html><head></head><body><video id=video></video></body></html>"

    class Upstream(BaseHTTPRequestHandler):
        def do_POST(self):
            data = self.rfile.read(int(self.headers["Content-Length"]))
            received.append((self.path, data))
            self.send_response(201)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("ETag", '"upstream"')
            self.end_headers()
            self.wfile.write(html)

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    server = ThreadingHTTPServer(("127.0.0.1", 0), proxy.ReverseProxyHandler)
    server.upstream_port = server.webrtc_upstream_port = upstream.server_port
    server.rotated_webrtc_pages = {"/webrtc/ptz/"}
    threads = [threading.Thread(target=s.serve_forever) for s in (upstream, server)]
    for thread in threads:
        thread.start()

    def request(method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=3)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            res = conn.getresponse()
            return res.status, res.headers, res.read()
        finally:
            conn.close()

    try:
        # 방향이 생략된 음성 제안은 비활성화를 명시할 때 전송 길이가 늘어난다.
        offer = b"v=0\r\nm=audio 9 proto 0\r\na=mid:a\r\n"
        assert len(proxy.video_only_offer(offer)) > len(offer)
        for path in ("/webrtc/ptz/whep?x=1", "/elsewhere", "/webrtc/ptz/whep/session"):
            assert request("POST", path, offer, {"Content-Type": "application/sdp"})[0] == 201
        assert [b for _, b in received] == [proxy.video_only_offer(offer), offer, offer]
        status, headers, body = request("GET", "/webrtc/ptz/?controls=true")
        assert status == 200 and proxy.ROTATED_VIDEO_STYLE in body and headers["ETag"] is None
        assert headers["Cache-Control"] == "no-store"
        # HTTP 클라이언트는 HEAD 본문을 무시하므로 소켓에서 실제 바이트를 확인한다.
        with socket.create_connection(server.server_address, timeout=3) as sock, sock.makefile("rb") as stream:
            sock.sendall(b"HEAD /webrtc/ptz/ HTTP/1.0\r\n\r\n")
            assert b" 200 " in stream.readline()
            assert int(http.client.parse_headers(stream)["Content-Length"]) == len(body)
            assert stream.read() == b""
        for path in ("/webrtc/other/", "/webrtc/ptz/reader.js", "/console"):
            assert request("GET", path)[2] == html
        del server.rotated_webrtc_pages
        assert request("GET", "/webrtc/ptz/")[2] == html
    finally:
        for s in (server, upstream):
            s.shutdown()
            s.server_close()
        for thread in threads:
            thread.join()
