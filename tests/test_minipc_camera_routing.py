"""카메라 원소속 저장과 ACK 유실 중 목적지 변경 방지를 확인한다."""
import contextlib
import copy
import io
import json
import sys
import unittest
from unittest.mock import patch

# tests 패키지 수집 시 형제 모듈을 찾도록 패키지 경로로 가져온다.
from tests import test_minipc_linux_receiver as fixtures

sender = fixtures.sender


class CameraRoutingTests(unittest.TestCase):
    put = fixtures.ProductOutboxTests.put
    receiver = fixtures.ProductOutboxTests.receiver
    upload = fixtures.ProductOutboxTests.upload

    def setUp(self):
        fixtures.ProductOutboxTests.setUp(self)
        self.route = {
            "origin_id": "pole-a", "remote_platform": "linux",
            "ssh_target": "store@minipc-a.invalid", "remote_root": "/home/store/CCTV-Data",
            "receiver_path": "/home/store/CCTV-Storage/receive.py",
            "identity_file": "/private/key", "known_hosts": "/private/known_hosts",
        }
        self.config["camera_destinations"] = {"camera_2": self.route}
        _, binding = sender.route_product(self.config)
        state = sender.read_json(self.state / "cursor.json")
        sender.write_json(self.state / "cursor.json", {**state, "_destination": binding})

    def test_offloaded_payload_goes_to_camera_origin_and_remains_readable(self):
        body, receipt = self.put()
        original = self.database.read_bytes()
        for node in ("jetson-a", "jetson-b", "jetson-c", "jetson-d"):
            config = {**self.config, "product_outbox": {**self.scope, "node_id": node}}
            selected, binding = sender.route_product(config)
            self.assertEqual(sender.Remote(selected).target, "store@minipc-a.invalid")
            self.assertEqual(binding["origin_id"], "pole-a")
        pending = sender.collect(self.config, self.state)
        manifest = sender.read_json(pending / "manifest.json")
        self.assertEqual(manifest["camera_origin"], {"camera_id": "camera_2", "origin_id": "pole-a"})
        result = sender.deliver(self.config, self.state, self)
        raw = (self.root / result["relative_path"] / "detections.jsonl").read_bytes()
        self.assertIn(body.encode(), raw)
        self.assertEqual(json.loads(raw)["product_receipt"], receipt)
        self.assertEqual(json.loads(raw)["payload"]["edge"]["node_id"], "jetson-b")
        self.assertEqual(self.database.read_bytes(), original)
        self.assertEqual(sender.deliver(self.config, self.state, self), {"status": "idle"})

    def test_ack_loss_pins_destination_and_recovers_same_batch(self):
        self.put()
        before = (self.state / "cursor.json").read_bytes()
        self.lose_ack = True
        with self.assertRaises(TimeoutError):
            sender.deliver(self.config, self.state, self)
        batch = sender.read_json(self.state / "pending/manifest.json")["batch_id"]
        for field, value in (("origin_id", "pole-c"), ("ssh_target", "store@minipc-c.invalid"),
                             ("remote_root", "/home/store/Other")):
            config = copy.deepcopy(self.config)
            config["camera_destinations"]["camera_2"][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "destination changed"):
                sender.deliver(config, self.state, self)
        config = {k: v for k, v in self.config.items() if k != "camera_destinations"}
        with self.assertRaisesRegex(ValueError, "destination changed"):
            sender.deliver(config, self.state, self)
        self.assertEqual((self.state / "cursor.json").read_bytes(), before)
        self.assertEqual(self.uploads, 1)
        self.lose_ack = False
        self.assertEqual(sender.deliver(self.config, self.state, self)["batch_id"], batch)
        self.assertEqual(self.uploads, 1)

    def test_missing_or_invalid_route_has_no_default_fallback(self):
        for mapping in ({}, {"camera_2": {**self.route, "origin_id": "../bad"}},
                        {"camera_2": {**self.route, "ssh_target": "-bad"}},
                        {"camera_2": {**self.route, "receiver_path": "/tmp/../bad"}}):
            config = {**self.config, "camera_destinations": mapping, "ssh_target": "fallback@host"}
            with self.subTest(mapping=mapping), self.assertRaises(ValueError):
                sender.collect(config, self.state)
        with self.assertRaises(ValueError):
            sender.route_product({**self.config, "product_outbox": {**self.scope, "camera_id": []}})
        with self.assertRaises(ValueError):
            sender.route_product({**self.config, "sources": {"sensors": "/tmp/sensors"}})
        self.assertEqual(self.uploads, 0)

    def test_cli_binding_and_legacy_cursor_require_explicit_new_state(self):
        config_path = self.home / "route.json"
        new_state = self.home / "new-state"
        sender.write_json(config_path, {**self.config, "state_dir": str(new_state)})
        with patch.object(sys, "argv", ["sync", "--config", str(config_path), "--initialize", "product"]):
            with contextlib.redirect_stdout(io.StringIO()):
                sender.main()
        cursor = sender.read_json(new_state / "cursor.json")
        self.assertEqual(cursor["_destination"], sender.route_product(self.config)[1])
        self.assertEqual(cursor["detections"]["seen"], {})
        del cursor["_destination"]
        sender.write_json(new_state / "cursor.json", cursor)
        with self.assertRaisesRegex(ValueError, "destination changed"):
            sender.collect(self.config, new_state)

    def test_pending_from_another_destination_is_rejected(self):
        self.put()
        pending = sender.collect(self.config, self.state)
        manifest = sender.read_json(pending / "manifest.json")
        manifest["source_cursors"]["_destination"]["origin_id"] = "pole-c"
        sender.write_json(pending / "manifest.json", manifest)
        with self.assertRaisesRegex(ValueError, "pending camera destination"):
            sender.deliver(self.config, self.state, self)
        self.assertEqual(self.uploads, 0)
