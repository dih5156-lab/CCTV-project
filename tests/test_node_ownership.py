"""담당·실행 세대 대조와 카메라별 읽기 실패 격리를 확인한다."""
import copy
import json
import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock, patch

# tests 패키지 수집 시 형제 모듈을 찾도록 패키지 경로로 가져온다.
from tests import test_node_status as node_tests

sys.path.insert(0, str(Path(__file__).parents[1] / "deploy/minipc-storage"))
import archive_api as api
from node_status import project_nodes, project_ownership


def evidence(now):
    payload = node_tests.report(now)
    owner = {"node_id": "jetson-a", "camera_id": "camera_1", "assignment_id": "assignment-1",
             "epoch": 3, "session_id": "session-1", "supervisor_boot_id": "boot-1",
             "manifest_id": "product", "activation_id": "activation-1", "sequence_floor": 10}
    service = payload["nodes"][0]["report"]["services"]["camera_1"]
    service.update({key: value for key, value in owner.items() if key not in
                    ("node_id", "activation_id", "sequence_floor")})
    service.update(ready=True, models_verified=True, backend="deepstream", last_error=None,
                   activation={"activation_id": "activation-1", "sequence_floor": 10})
    progress = {"camera_id": "camera_1", "controller_boot_id": "controller-1", "active": owner,
                "pending": None, "accepting_results": True,
                "previous_assignment": {"node_id": "must-not-be-origin"},
                "latest_result": {"event_sequence": 11, "received_at": now.isoformat(),
                                  "expires_at": (now + timedelta(seconds=3)).isoformat()}}
    return payload, progress


class OwnershipProjectionTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime.now(timezone.utc)
        self.payload, self.progress = evidence(self.now)

    def project(self, origin="jetson-b"):
        projected = project_nodes(self.payload, ["jetson-a", "jetson-b"], now=self.now)
        return project_ownership("camera_1", origin, self.progress, self.payload, projected, now=self.now)

    def test_origin_assignment_and_execution_are_distinct(self):
        row, lifetime = self.project()
        self.assertEqual((row["origin_node"], row["assigned_node"], row["executing_node"]),
                         ("jetson-b", "jetson-a", "jetson-a"))
        self.assertEqual(row["status"], "confirmed")
        self.assertEqual(lifetime, 3)
        self.assertIsNone(self.project(None)[0]["origin_node"])
        self.assertNotIn("must-not-be-origin", json.dumps(row))
        self.assertNotIn("assignment-1", json.dumps(row))

    def test_each_execution_boundary_mismatch_prevents_confirmation(self):
        original = copy.deepcopy(self.payload)
        for key in ("assignment_id", "epoch", "session_id", "supervisor_boot_id", "manifest_id", "activation"):
            with self.subTest(key=key):
                self.payload = copy.deepcopy(original)
                service = self.payload["nodes"][0]["report"]["services"]["camera_1"]
                service[key] = 99 if key == "epoch" else "other"
                self.assertIsNone(self.project()[0]["executing_node"])
        self.payload = original
        self.progress["camera_id"] = "camera_2"
        self.assertEqual(self.project()[0]["status"], "unknown")

    def test_pending_missing_expired_or_old_result_and_node(self):
        self.progress["pending"] = {"assignment_id": "next"}
        self.assertEqual(self.project()[0]["status"], "switching")
        original = copy.deepcopy(self.progress)
        for change in ({"event_sequence": 10}, {"expires_at": self.now.isoformat()},
                       {"received_at": (self.now - timedelta(seconds=11)).isoformat()}):
            self.progress = copy.deepcopy(original)
            self.progress["latest_result"].update(change)
            self.assertIsNone(self.project()[0]["executing_node"])
        self.progress = original
        self.progress["latest_result"] = None
        self.assertEqual(self.project()[0]["status"], "awaiting_results")
        self.progress["active"] = None
        self.assertEqual(self.project()[0]["status"], "preparing")
        self.progress["pending"] = None
        self.assertEqual(self.project()[0]["status"], "unassigned")

    def test_stale_service_missing_node_and_retired_controller(self):
        original = copy.deepcopy(self.payload)
        self.payload["nodes"][0]["report"]["sampled_at"] = (self.now - timedelta(seconds=11)).isoformat()
        self.assertIsNone(self.project()[0]["executing_node"])
        self.payload = original
        self.progress["accepting_results"] = False
        self.assertIsNone(self.project()[0]["executing_node"])
        self.payload["nodes"] = []
        self.assertEqual(self.project()[0]["assigned_node"], "jetson-a")
        self.assertIsNone(self.project()[0]["executing_node"])


class OwnershipProxyTests(unittest.TestCase):
    setUp = node_tests.NodeProxyTests.setUp
    request = node_tests.NodeProxyTests.request

    def enable(self, origins):
        config = json.loads(self.config.read_text())
        config["camera_origins"] = origins
        self.config.write_text(json.dumps(config))
        self.app = api.ArchiveAPI(self.root, "r" * 32, nodes_config=self.config)

    def test_parallel_fixed_paths_one_failure_keeps_other_camera_and_resources(self):
        self.enable({"camera_1": "jetson-b", "camera_2": None})
        payload, progress = evidence(datetime.now(timezone.utc))
        calls, connections = [], []
        def connection(*args, **kwargs):
            client = Mock()
            def request(method, path, headers):
                calls.append((method, path, headers))
                if path.endswith("camera_2/progress"):
                    raise TimeoutError("PRIVATE")
                response = client.getresponse.return_value
                response.status = 200
                response.read.return_value = json.dumps(payload if path == "/v1/nodes" else progress).encode()
            client.request.side_effect = request
            connections.append(client)
            return client
        self.https.side_effect = connection
        code, body, _ = self.request()
        self.assertEqual(code, 200)
        data = json.loads(body)
        self.assertEqual([row["status"] for row in data["ownerships"]], ["confirmed", "unknown"])
        self.assertEqual(data["nodes"][0]["resources"]["cpu_percent"], 12)
        self.assertNotIn(b"PRIVATE", body)
        self.assertEqual({item[1] for item in calls},
                         {"/v1/nodes", "/v1/cameras/camera_1/progress", "/v1/cameras/camera_2/progress"})
        self.assertTrue(all(item[0] == "GET" for item in calls))
        self.assertTrue(all(item[2] == {"Authorization": "Bearer " + "b" * 32} for item in calls))
        for client in connections:
            client.close.assert_called_once()

    def test_timeout_elapsed_is_reported_and_expired_result_is_not_revived(self):
        self.enable({"camera_1": "jetson-b", "camera_2": None})
        before = datetime.now(timezone.utc)
        payload, progress = evidence(before)
        # 전송 응답만 대체해 제어기 선택과 시간 만료 판정은 실제 경로로 검증한다.
        def read_path_on(backend, path, timeout=5):
            if path == "/v1/nodes":
                return payload
            if path.endswith("camera_1/progress"):
                return progress
            raise TimeoutError()
        with patch.object(self.app.nodes, "_read_path_on", side_effect=read_path_on), \
             patch.object(api.time, "monotonic", side_effect=[100, 105]), \
             patch.object(api, "datetime") as clock:
            clock.now.return_value = before + timedelta(seconds=5)
            data = self.app.nodes.read()
        self.assertEqual(data["processing_seconds"], 5)
        self.assertEqual(data["nodes"][0]["resources"]["cpu_percent"], 12)
        self.assertEqual([row["status"] for row in data["ownerships"]], ["awaiting_results", "unknown"])
        self.assertGreater(data["expires_in_seconds"], 0)

    def test_origin_configuration_rejects_unknown_nodes_paths_and_excess_count(self):
        for value in ({"camera_1": "not-expected"}, {"../secret": "jetson-a"},
                      {str(i): None for i in range(5)}, []):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.enable(value)

    def test_node_failure_is_not_hidden_by_owner_result(self):
        self.enable({"camera_1": None})
        self.https.side_effect = TimeoutError("PRIVATE")
        code, body, _ = self.request()
        self.assertEqual(code, 503)
        self.assertNotIn(b"PRIVATE", body)
