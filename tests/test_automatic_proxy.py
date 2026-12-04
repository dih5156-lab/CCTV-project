"""실제 소켓 없이 인증 분리·고정 HTTPS 전달·불확실 응답 보존을 확인한다."""
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parents[1] / "deploy/minipc-storage"))
import archive_api as api

BOOT = "aaaaaaaa-aaaa-4aaa-aaaa-aaaaaaaaaaaa"
REQUEST = "bbbbbbbb-bbbb-4bbb-bbbb-bbbbbbbbbbbb"

class ProxyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for name, value in (("operator", "o" * 32), ("backend", "b" * 32)):
            path = self.root / name
            path.write_text(value)
            path.chmod(0o600)
        self.config = {"backend_origin": "https://controller.invalid:9443", "ca_file": str(self.root / "ca.pem"),
                       "backend_token_file": str(self.root / "backend"), "operator_token_file": str(self.root / "operator")}
        self.config_file = self.root / "config.json"
        self.save()
        self.tls = patch.object(api.ssl, "create_default_context", return_value=object())
        self.tls_mock = self.tls.start()
        self.addCleanup(self.tls.stop)
        self.transport = patch.object(api, "HTTPSConnection")
        self.https = self.transport.start()
        self.addCleanup(self.transport.stop)
        self.connection = self.https.return_value
        self.response = self.connection.getresponse.return_value
        self.response.status = 200
        self.response.read.return_value = json.dumps({"enabled": False, "revision": "0", "controller_boot_id": BOOT}).encode()
        self.app = api.ArchiveAPI(self.root, "r" * 32, automatic_config=self.config_file)

    def save(self):
        self.config_file.write_text(json.dumps(self.config))
        self.config_file.chmod(0o600)

    def request(self, method="GET", token="o" * 32, data=None, **extra):
        raw = json.dumps(data).encode() if data is not None else b""
        env = {"PATH_INFO": api.MODE_PATH, "REQUEST_METHOD": method,
               "HTTP_AUTHORIZATION": "Bearer " + token, "QUERY_STRING": "", "CONTENT_TYPE": "application/json",
               "CONTENT_LENGTH": str(len(raw)), "wsgi.input": io.BytesIO(raw), **extra}
        captured = []
        body = b"".join(self.app(env, lambda status, headers: captured.append((int(status.split()[0]), dict(headers)))))
        return captured[0][0], json.loads(body)

    def test_reader_can_read_state_but_cannot_control_and_operator_cannot_read_archive(self):
        # 운영 관제에서는 조회 계정으로 상태를 보되 모드 변경은 운영자에게만 허용한다.
        self.assertEqual(self.request(token="r" * 32)[0], 200)
        self.https.assert_called_once()
        self.https.reset_mock()
        self.assertEqual(self.request("POST", token="r" * 32, data={})[0], 401)
        self.assertEqual(self.request(PATH_INFO=api.PREFIX)[0], 401)
        self.https.assert_not_called()

    def test_fixed_https_origin_path_and_server_only_secret(self):
        code, body = self.request()
        self.assertEqual(code, 200)
        self.https.assert_called_once_with("controller.invalid", 9443, timeout=5, context=self.tls_mock.return_value)
        args, kwargs = self.connection.request.call_args
        self.assertEqual(args, ("GET", api.MODE_PATH))
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer " + "b" * 32)
        self.assertNotIn("b" * 32, json.dumps(body))
        self.tls_mock.assert_called_once_with(cafile=self.config["ca_file"])
        self.connection.close.assert_called_once()

    def test_successful_post_preserves_request_identity(self):
        data = {"request_id": REQUEST, "controller_boot_id": BOOT, "enabled": True, "expected_revision": "0"}
        self.response.read.return_value = json.dumps({"enabled": True, "revision": "1", "controller_boot_id": BOOT, "acknowledged_request_id": REQUEST}).encode()
        self.assertEqual(self.request("POST", data=data)[0], 200)
        self.assertEqual(json.loads(self.connection.request.call_args.kwargs["body"]), data)

    def test_invalid_post_and_cross_site_do_not_connect(self):
        for data in ({}, {"request_id": REQUEST, "controller_boot_id": BOOT, "enabled": 1, "expected_revision": "0"}):
            self.assertEqual(self.request("POST", data=data)[0], 400)
        self.assertEqual(self.request(QUERY_STRING="url=https://attacker.invalid")[0], 400)
        self.assertEqual(self.request(HTTP_SEC_FETCH_SITE="cross-site")[0], 400)
        self.https.assert_not_called()

    def test_redirect_timeout_and_bad_reply_preserve_uncertainty(self):
        for status in (301, 302, 307, 308, 500, 503):
            self.response.status = status
            self.assertEqual(self.request()[0], 503)
        self.response.status = 409
        self.assertEqual(self.request()[0], 409)
        self.response.status = 200
        for raw in (b"{}", b"x" * 16385, b"null"):
            self.response.read.return_value = raw
            self.assertEqual(self.request()[0], 503)
        self.connection.request.side_effect = TimeoutError("SECRET")
        code, body = self.request()
        self.assertEqual(code, 503)
        self.assertNotIn("SECRET", str(body))

    def test_config_rejects_untrusted_origins_and_shared_roles(self):
        for origin in ("http://example.invalid", "https://user:pass@example.invalid", "https://example.invalid/path", "https://example.invalid?q=x", "https://example.invalid#fragment"):
            self.config["backend_origin"] = origin
            self.save()
            with self.assertRaises(ValueError):
                api.AutomaticModeProxy(self.config_file, "r" * 32)
        self.config["backend_origin"] = "https://controller.invalid"
        self.save()
        (self.root / "operator").write_text("r" * 32)
        with self.assertRaises(ValueError):
            api.AutomaticModeProxy(self.config_file, "r" * 32)

    def test_unacknowledged_post_remains_unknown(self):
        data = {"request_id": REQUEST, "controller_boot_id": BOOT, "enabled": True, "expected_revision": "0"}
        self.assertEqual(self.request("POST", data=data)[0], 503)

    def test_without_config_is_disabled(self):
        self.app = api.ArchiveAPI(self.root, "r" * 32)
        self.assertEqual(self.request()[0], 503)
        self.https.assert_not_called()

    def test_public_token_file_rejected(self):
        (self.root / "operator").chmod(0o644)
        with self.assertRaises(ValueError):
            api.AutomaticModeProxy(self.config_file, "r" * 32)

    def test_trusted_operator_cidr_requires_confirm_header_for_post(self):
        self.app = api.ArchiveAPI(
            self.root,
            "r" * 32,
            automatic_config=self.config_file,
            operator_auto_cidrs="192.168.88.10/32",
        )
        # 미지정 IP는 토큰 없이 401 거부
        self.assertEqual(self.request(HTTP_AUTHORIZATION="", REMOTE_ADDR="127.0.0.1", HTTP_X_FORWARDED_FOR="192.168.88.99")[0], 401)
        # 지정 IP라도 잘못된 토큰을 명시하면 401 거부
        self.assertEqual(self.request(token="wrong", REMOTE_ADDR="127.0.0.1", HTTP_X_FORWARDED_FOR="192.168.88.10")[0], 401)
        # 지정 IP의 토큰 없는 GET은 허용
        self.assertEqual(self.request(HTTP_AUTHORIZATION="", REMOTE_ADDR="127.0.0.1", HTTP_X_FORWARDED_FOR="192.168.88.10")[0], 200)
        # 지정 IP의 토큰 없는 POST는 확인 헤더(X-Operator-Confirm: confirmed) 없으면 401 거부
        data = {"request_id": REQUEST, "controller_boot_id": BOOT, "enabled": True, "expected_revision": "0"}
        self.response.read.return_value = json.dumps(
            {"enabled": True, "revision": "1", "controller_boot_id": BOOT, "acknowledged_request_id": REQUEST}
        ).encode()
        self.assertEqual(
            self.request("POST", HTTP_AUTHORIZATION="", data=data, REMOTE_ADDR="127.0.0.1", HTTP_X_FORWARDED_FOR="192.168.88.10")[0],
            401,
        )
        # 확인 헤더가 있으면 토큰 없이 POST 전환 성공
        code, body = self.request(
            "POST",
            HTTP_AUTHORIZATION="",
            data=data,
            REMOTE_ADDR="127.0.0.1",
            HTTP_X_FORWARDED_FOR="192.168.88.10",
            HTTP_X_OPERATOR_CONFIRM="confirmed",
        )
        self.assertEqual(code, 200)
        self.assertEqual(body["acknowledged_request_id"], REQUEST)

    def test_fallback_backend_serves_get_and_post_when_primary_down(self):
        # 1순위 제어기(예: 자폴 Jetson A)가 다운돼도 2순위(타 폴 Jetson B)로 GET/POST 모두 우회한다.
        fb_token = self.root / "backend-b"
        fb_token.write_text("c" * 32)
        fb_token.chmod(0o600)
        self.config["fallback_backends"] = [
            {"backend_origin": "https://controller-b.invalid:18443", "backend_token_file": str(fb_token)},
        ]
        self.save()
        self.app = api.ArchiveAPI(self.root, "r" * 32, automatic_config=self.config_file)
        data = {"request_id": REQUEST, "controller_boot_id": BOOT, "enabled": True, "expected_revision": "0"}
        ok_body = json.dumps({"enabled": True, "revision": "1", "controller_boot_id": BOOT, "acknowledged_request_id": REQUEST}).encode()

        def connect(host, port, timeout, context):
            conn = unittest.mock.MagicMock()
            if host == "controller.invalid":
                conn.request.side_effect = TimeoutError("primary offline")
            else:
                conn.getresponse.return_value.status = 200
                conn.getresponse.return_value.read.return_value = ok_body
            return conn

        self.https.side_effect = connect
        code, body = self.request("POST", data=data)
        self.assertEqual(code, 200)
        self.assertTrue(body["enabled"])
        self.assertEqual(body["acknowledged_request_id"], REQUEST)
        self.assertEqual([c.args[0] for c in self.https.call_args_list], ["controller.invalid", "controller-b.invalid"])

    def test_fallback_does_not_mask_409_cas_conflict(self):
        # 도달 가능한 1순위 제어기가 409 CAS 충돌을 반환하면 페일오버하지 않고 즉시 409를 돌려준다.
        fb_token = self.root / "backend-b"
        fb_token.write_text("c" * 32)
        fb_token.chmod(0o600)
        self.config["fallback_backends"] = [
            {"backend_origin": "https://controller-b.invalid:18443", "backend_token_file": str(fb_token)},
        ]
        self.save()
        self.app = api.ArchiveAPI(self.root, "r" * 32, automatic_config=self.config_file)
        self.response.status = 409
        self.assertEqual(self.request()[0], 409)
        self.assertEqual(self.https.call_count, 1)

if __name__ == "__main__":
    unittest.main()
