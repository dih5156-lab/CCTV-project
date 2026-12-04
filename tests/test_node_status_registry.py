"""실제 Agent·Registry의 두 카메라 보고가 웹 투영까지 구분되는지 확인한다."""
import copy
import sys
import tempfile
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parents[1] / "deploy/minipc-storage"))
from node_status import project_nodes

from src.services.edge_node_agent import JetsonNodeAgent
from src.services.edge_orchestrator import NodeRegistry


class RegistryProjectionTests(unittest.TestCase):
    def test_two_camera_fps_and_unavailable_service_through_registry(self):
        with tempfile.TemporaryDirectory() as directory:
            clock = [time.time()]
            registry = NodeRegistry(Path(directory) / "registry.db", clock=lambda: clock[0],
                                    allow_real_resources=True, allow_remote_nodes=True, allow_real_services=True)
            def request(method, path, payload):
                return 200, (registry.register(payload) if path.endswith("register")
                             else registry.report("jetson-b", payload))

            services = {}
            for camera, fps in (("camera_101", 14.5), ("camera_102", 11.25)):
                services[camera] = {
                    "service_id": "product", "camera_id": camera, "manifest_id": "pose-helmet",
                    "supervisor_boot_id": camera + "-boot", "assignment_id": camera + "-assignment",
                    "epoch": 1, "session_id": camera + "-session", "status": "running", "ready": True,
                    "backend": "deepstream", "uptime_seconds": 20, "inference_fps": fps,
                    "observed_at": datetime.fromtimestamp(clock[0], timezone.utc).isoformat(),
                    "last_error": None, "models_verified": True,
                    "models": [{"model_id": "person", "sha256": "a" * 64}],
                }
            def service_client(camera):
                def read(method, path):
                    service = services[camera]
                    return 200, {"node_id": "jetson-b", "boot_id": service["supervisor_boot_id"],
                                 "service": copy.deepcopy(service)}
                return SimpleNamespace(request=read)

            collector = SimpleNamespace(sample=lambda: {
                "cpu_percent": 10, "gpu_percent": 0, "memory_percent": 20,
                "network_rx_bytes_per_second": None, "network_tx_bytes_per_second": None,
            })
            agent = JetsonNodeAgent(SimpleNamespace(request=request), "jetson-b", collector=collector,
                                    node_ip="192.168.88.175",
                                    service_clients={camera: service_client(camera) for camera in services})
            def projected():
                return project_nodes({"nodes": registry.list_nodes()}, ["jetson-a", "jetson-b"],
                                     now=datetime.fromtimestamp(clock[0], timezone.utc))["nodes"]

            self.assertTrue(agent.report_once(), agent.last_error)
            a, b = projected()
            self.assertEqual(a["freshness"], "pending")
            self.assertEqual([row["inference_fps"] for row in b["cameras"]], [14.5, 11.25])
            self.assertTrue(all(row["ownership"] == "not_checked" for row in b["cameras"]))
            # 한 채널 응답 실패가 다른 채널 FPS를 대신 채우거나 지우면 안 된다.
            with patch.object(agent.service_clients["camera_101"], "request", side_effect=TimeoutError):
                self.assertTrue(agent.report_once(), agent.last_error)
            camera_rows = {row["camera_id"]: row for row in projected()[1]["cameras"]}
            self.assertIsNone(camera_rows["camera_101"]["inference_fps"])
            self.assertEqual(camera_rows["camera_102"]["inference_fps"], 11.25)
            clock[0] += 11
            self.assertTrue(all(row["inference_fps"] is None for row in projected()[1]["cameras"]))
