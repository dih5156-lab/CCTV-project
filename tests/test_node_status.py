"""노드 조회 권한·노출 범위·표본 신선도와 기존 보관 경계를 확인한다."""
import copy
import io
import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

DEPLOY = Path(__file__).parents[1] / "deploy/minipc-storage"
sys.path.insert(0, str(DEPLOY))
import archive_api as api
from node_status import project_nodes


def report(now):
    stamp = now.isoformat()
    return {"nodes": [{"node_id": "jetson-a", "freshness": "online", "simulation": False,
                       "received_at": stamp, "endpoint": "https://PRIVATE",
                       "services_freshness": {"camera_1": "online"},
                       "report": {"sampled_at": stamp, "simulation": False,
                                  "resources": {"cpu_percent": 12, "gpu_percent": 0, "memory_percent": None},
                                  "services": {"camera_1": {"camera_id": "camera_1", "status": "running",
                                                           "observed_at": stamp, "inference_fps": 14.5,
                                                           "last_error": "PRIVATE", "models": ["PRIVATE"]}}}}]}


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime.now(timezone.utc)
        self.data = report(self.now)

    def project(self):
        return project_nodes(self.data, ["jetson-a", "jetson-b"], now=self.now)

    def test_whitelist_zero_null_and_missing_node(self):
        result = self.project()
        self.assertNotIn("PRIVATE", json.dumps(result))
        a, b = result["nodes"]
        self.assertEqual(a["resources"], {"cpu_percent": 12, "gpu_percent": 0, "memory_percent": None})
        self.assertEqual(a["cameras"][0]["ownership"], "not_checked")
        self.assertIsNone(a["cameras"][0]["frames_dropped"])
        self.assertEqual(b["freshness"], "pending")

    def test_old_and_future_samples_hide_metrics(self):
        for seconds in (-11, 6):
            with self.subTest(seconds=seconds):
                self.data["nodes"][0]["report"]["sampled_at"] = (self.now + timedelta(seconds=seconds)).isoformat()
                node = self.project()["nodes"][0]
                self.assertEqual(node["freshness"], "stale")
                self.assertIsNone(node["resources"]["cpu_percent"])
                self.assertIsNone(node["cameras"][0]["inference_fps"])

    def test_expiry_uses_oldest_displayed_sample(self):
        self.data["nodes"][0]["report"]["sampled_at"] = (self.now - timedelta(seconds=9)).isoformat()
        self.assertEqual(self.project()["expires_in_seconds"], 1)
        self.data["nodes"][0]["report"]["services"]["camera_1"]["observed_at"] = (self.now - timedelta(seconds=9.5)).isoformat()
        self.assertEqual(self.project()["expires_in_seconds"], .5)

    def test_simulation_and_stale_service_not_live(self):
        self.data["nodes"][0]["report"]["simulation"] = True
        self.assertIsNone(self.project()["nodes"][0]["resources"]["gpu_percent"])
        self.data["nodes"][0]["report"]["simulation"] = False
        self.data["nodes"][0]["services_freshness"]["camera_1"] = "stale"
        self.assertIsNone(self.project()["nodes"][0]["cameras"][0]["inference_fps"])

    def test_legacy_simulation_service_has_no_camera(self):
        node = self.data["nodes"][0]
        node["report"].pop("services")
        node["report"]["simulation"] = True
        node["report"]["service"] = {"service_id": "demo", "status": "running",
                                      "uptime_seconds": 1, "inference_fps": 30, "model_id": "demo"}
        output = self.project()["nodes"][0]
        self.assertTrue(output["simulation"])
        self.assertEqual(output["cameras"], [])
        self.assertIsNone(output["resources"]["cpu_percent"])

    def test_invalid_metrics_camera_and_duplicates_fail(self):
        original = copy.deepcopy(self.data)
        for value in (True, float("nan"), -1, 101, "0"):
            self.data = copy.deepcopy(original)
            self.data["nodes"][0]["report"]["resources"]["cpu_percent"] = value
            with self.assertRaises(ValueError):
                self.project()
        self.data = copy.deepcopy(original)
        self.data["nodes"][0]["report"]["services"]["camera_1"]["camera_id"] = "other"
        with self.assertRaises(ValueError):
            self.project()
        self.data = copy.deepcopy(original)
        self.data["nodes"].append(self.data["nodes"][0])
        with self.assertRaises(ValueError):
            self.project()


class NodeProxyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        backend = self.root / "reader.token"
        backend.write_text("b" * 32)
        backend.chmod(0o600)
        self.config = self.root / "nodes.json"
        self.config.write_text(json.dumps({"backend_origin": "https://controller.invalid:18443",
                                          "ca_file": "ca.pem", "backend_token_file": str(backend),
                                          "expected_nodes": ["jetson-a", "jetson-b"]}))
        self.config.chmod(0o600)
        tls = patch.object(api.ssl, "create_default_context", return_value=object())
        tls.start()
        self.addCleanup(tls.stop)
        transport = patch.object(api, "HTTPSConnection")
        self.https = transport.start()
        self.addCleanup(transport.stop)
        self.connection = self.https.return_value
        self.response = self.connection.getresponse.return_value
        self.response.status = 200
        self.response.read.return_value = json.dumps(report(datetime.now(timezone.utc))).encode()
        self.app = api.ArchiveAPI(self.root, "r" * 32, DEPLOY / "public-demo.html", nodes_config=self.config)

    def request(self, **overrides):
        env = {"PATH_INFO": api.NODES_PATH, "REQUEST_METHOD": "GET", "QUERY_STRING": "",
               "HTTP_AUTHORIZATION": "Bearer " + "r" * 32, "wsgi.input": io.BytesIO(), **overrides}
        captured = []
        body = b"".join(self.app(env, lambda status, headers: captured.append((int(status[:3]), dict(headers)))))
        return captured[0][0], body, captured[0][1]

    def test_reader_only_fixed_path_and_no_secret(self):
        code, body, headers = self.request()
        self.assertEqual(code, 200)
        self.connection.request.assert_called_once_with("GET", "/v1/nodes", headers={"Authorization": "Bearer " + "b" * 32})
        self.assertNotIn(b"PRIVATE", body)
        self.assertNotIn(b"b" * 32, body)
        self.assertEqual(headers["Cache-Control"], "private, no-store")
        self.connection.close.assert_called_once()

    def test_auth_method_and_query_rejected_before_backend(self):
        for env, expected in [({"HTTP_AUTHORIZATION": "Bearer " + "o" * 32}, 401),
                              ({"REQUEST_METHOD": "POST"}, 405), ({"QUERY_STRING": "url=bad"}, 400),
                              ({"HTTP_SEC_FETCH_SITE": "cross-site"}, 400)]:
            self.assertEqual(self.request(**env)[0], expected)
        self.https.assert_not_called()

    def test_redirect_malformed_and_timeout_are_unknown(self):
        for status in (301, 401, 403, 500):
            self.response.status = status
            self.assertEqual(self.request()[0], 503)
        self.response.status = 200
        for raw in (b"not json", b"null", b"x" * 1048577, b'{"nodes":[],"nodes":[]}'):
            self.response.read.return_value = raw
            self.assertEqual(self.request()[0], 503)
        self.connection.request.side_effect = TimeoutError("PRIVATE")
        code, body, _ = self.request()
        self.assertEqual(code, 503)
        self.assertNotIn(b"PRIVATE", body)

    def test_console_enabled_only_with_nodes_config(self):
        _, body, headers = self.request(PATH_INFO="/console", HTTP_AUTHORIZATION="")
        self.assertIn(b'data-node-status="enabled"', body)
        self.assertIn("script-src 'self'", headers["Content-Security-Policy"])
        self.app = api.ArchiveAPI(self.root, "r" * 32, DEPLOY / "public-demo.html")
        _, body, _ = self.request(PATH_INFO="/console", HTTP_AUTHORIZATION="")
        self.assertNotIn(b'<body class="archive-only" data-node-status=', body)
        self.assertEqual(self.request()[0], 503)

    def test_node_config_rejects_public_file_redirect_origin_and_shared_token(self):
        config = json.loads(self.config.read_text())
        for origin in ("http://controller.invalid", "https://user:pass@controller.invalid",
                       "https://controller.invalid/path", "https://controller.invalid?q=x"):
            self.config.write_text(json.dumps({**config, "backend_origin": origin}))
            with self.assertRaises(ValueError):
                api.NodeStatusProxy(self.config, "r" * 32)
        self.config.write_text(json.dumps(config))
        with self.assertRaises(ValueError):
            api.NodeStatusProxy(self.config, "b" * 32)
        self.config.chmod(0o644)
        with self.assertRaises(ValueError):
            api.NodeStatusProxy(self.config, "r" * 32)

    def test_node_proxy_fails_over_to_fallback_backend_when_primary_down(self):
        # 자폴 제어기가 다운돼도 fallback_backends의 정상 제어기에서 /v1/nodes를 조회한다.
        fb_token = self.root / "reader-b.token"
        fb_token.write_text("c" * 32)
        fb_token.chmod(0o600)
        config = json.loads(self.config.read_text())
        config["fallback_backends"] = [
            {"backend_origin": "https://controller-b.invalid:18443", "backend_token_file": str(fb_token)},
        ]
        self.config.write_text(json.dumps(config))
        self.config.chmod(0o600)
        self.app = api.ArchiveAPI(self.root, "r" * 32, DEPLOY / "public-demo.html", nodes_config=self.config)
        ok_body = json.dumps(report(datetime.now(timezone.utc))).encode()

        def connect(host, port, timeout, context):
            conn = unittest.mock.MagicMock()
            if host == "controller.invalid":
                conn.request.side_effect = OSError("primary down")
            else:
                conn.getresponse.return_value.status = 200
                conn.getresponse.return_value.read.return_value = ok_body
            return conn

        self.https.side_effect = connect
        code, body, _ = self.request()
        self.assertEqual(code, 200)
        self.assertIn(b"jetson-a", body)
        self.assertEqual([c.args[0] for c in self.https.call_args_list], ["controller.invalid", "controller-b.invalid"])


if __name__ == "__main__":
    unittest.main()
