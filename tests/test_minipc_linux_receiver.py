"""사설 임시 파일만 사용해 Linux 보관·중복·중단 복구 경계를 확인한다."""

import base64
import contextlib
import fcntl
import hashlib
import importlib.util
import io
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location(
    "linux_receiver", Path(__file__).parents[1] / "deploy/minipc-storage/receive.py"
)
receiver = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(receiver)
SENDER_SPEC = importlib.util.spec_from_file_location(
    "minipc_sender_linux_test", Path(__file__).parents[1] / "scripts/ops/sync_minipc_storage.py"
)
sender = importlib.util.module_from_spec(SENDER_SPEC)
SENDER_SPEC.loader.exec_module(sender)
# archive_api가 같은 디렉터리의 node_status를 가져오므로 단독 수집 시에도 경로를 임시로 연다.
DEPLOY_DIR = str(Path(__file__).parents[1] / "deploy/minipc-storage")
API_SPEC = importlib.util.spec_from_file_location(
    "archive_receiver_test", Path(__file__).parents[1] / "deploy/minipc-storage/archive_api.py"
)
archive_api = importlib.util.module_from_spec(API_SPEC)
sys.path.insert(0, DEPLOY_DIR)
try:
    with patch.dict(sys.modules, {"receive": receiver}):
        API_SPEC.loader.exec_module(archive_api)
finally:
    if DEPLOY_DIR in sys.path:
        sys.path.remove(DEPLOY_DIR)


class LinuxReceiverTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.home = Path(self.temporary.name)
        self.root = self.home / "CCTV-Data"
        self.home_patch = patch.object(receiver.Path, "home", return_value=self.home)
        self.home_patch.start()
        self.addCleanup(self.home_patch.stop)
        self.addCleanup(self.temporary.cleanup)
        self.batch = "a" * 32
        self.body = b'{"event_id":"poc-person-1","camera_id":"camera_1","event_type":"person"}\n'
        self.manifest = {"version": 1, "batch_id": self.batch, "files": [
            {"path": "detections.jsonl", "bytes": len(self.body), "sha256": hashlib.sha256(self.body).hexdigest()}
        ]}
        self.raw_manifest = json.dumps(self.manifest).encode()
        self.digest = hashlib.sha256(self.raw_manifest).hexdigest()
        self.incoming = self.root / ".incoming" / self.batch

    def call(self, action="Status"):
        return receiver.receive(action, self.batch, self.digest, self.root)

    def upload(self):
        self.assertEqual(self.call()["status"], "upload_required")
        (self.incoming / "manifest.json").write_bytes(self.raw_manifest)
        (self.incoming / "detections.jsonl").write_bytes(self.body)

    def test_store_and_status_preserve_id_bytes_path_and_time(self):
        self.upload()
        receipt = self.call("Commit")
        destination = self.root / receipt["relative_path"]
        self.assertEqual(receipt["status"], "stored")
        self.assertEqual((destination / "detections.jsonl").read_bytes(), self.body)
        self.assertEqual(self.call(), receipt)
        self.assertEqual(self.call("Commit"), receipt)
        self.assertEqual(len(list(self.root.glob("????/??/??/??/*"))), 1)
        self.assertFalse(self.incoming.exists())

    def test_hash_mismatch_preserves_upload_without_receipt(self):
        self.upload()
        (self.incoming / "detections.jsonl").write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "size/hash mismatch"):
            self.call("Commit")
        self.assertTrue(self.incoming.exists())
        self.assertFalse((self.root / ".receipts" / (self.batch + ".json")).exists())

    def test_conflicting_batch_hash_is_rejected(self):
        self.upload()
        receipt = self.call("Commit")
        self.digest = "b" * 64
        with self.assertRaisesRegex(ValueError, "conflicting batch"):
            self.call()
        self.assertEqual(receiver.read_json(self.root / receipt["relative_path"] / "receipt.json"), receipt)

    def test_stop_after_prepare_before_rename_preserves_original_time(self):
        self.upload()
        with patch.object(receiver.os, "rename", side_effect=OSError("power loss")):
            with self.assertRaises(OSError):
                self.call("Commit")
        prepared = receiver.read_json(self.root / ".receipts" / (self.batch + ".json"))
        self.assertEqual(prepared["status"], "preparing")
        self.assertEqual(self.call()["status"], "upload_required")
        stored = self.call("Commit")
        self.assertEqual(stored["stored_at"], prepared["stored_at"])
        self.assertEqual(stored["relative_path"], prepared["relative_path"])

    def test_stop_after_rename_is_recovered_by_status(self):
        self.upload()
        with patch.object(receiver, "finish", side_effect=OSError("power loss")):
            with self.assertRaises(OSError):
                self.call("Commit")
        self.assertFalse(self.incoming.exists())
        receipt = self.call()
        self.assertEqual(receipt["status"], "stored")
        self.assertEqual(len(list(self.root.glob("????/??/??/??/*"))), 1)

    def test_missing_stored_archive_is_not_reported_stored(self):
        self.upload()
        receipt = self.call("Commit")
        shutil.rmtree(self.root / receipt["relative_path"])
        with self.assertRaisesRegex(ValueError, "stored directory is missing"):
            self.call()

    def test_root_and_uploaded_symlinks_are_rejected(self):
        outside = self.home / "outside"
        outside.mkdir()
        self.root.symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "symlink"):
            self.call()
        self.root.unlink()
        self.upload()
        (outside / "event").write_bytes(self.body)
        (self.incoming / "detections.jsonl").unlink()
        (self.incoming / "detections.jsonl").symlink_to(outside / "event")
        with self.assertRaisesRegex(ValueError, "symlink"):
            self.call("Commit")

    def test_busy_writer_fails_without_waiting(self):
        self.upload()
        with (self.root / ".archive.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaises(BlockingIOError):
                self.call("Commit")

    def test_low_space_preserves_upload(self):
        self.upload()
        with patch.object(receiver.shutil, "disk_usage", return_value=shutil._ntuple_diskusage(100, 99, 1)):
            with self.assertRaisesRegex(ValueError, "2 GiB"):
                self.call("Commit")
        self.assertEqual((self.incoming / "detections.jsonl").read_bytes(), self.body)

    def test_public_root_and_non_home_root_are_rejected(self):
        self.root.mkdir(mode=0o755)
        os.chmod(self.root, 0o755)
        with self.assertRaisesRegex(ValueError, "private"):
            self.call()
        with self.assertRaisesRegex(ValueError, "only home"):
            receiver.receive("Status", self.batch, self.digest, self.home / "other")

    def test_invalid_manifest_shapes_names_and_limits(self):
        self.upload()
        valid_item = self.manifest["files"][0]
        cases = [
            [], {**self.manifest, "version": True},
            {**self.manifest, "files": []},
            {**self.manifest, "files": [valid_item] * 33},
            {**self.manifest, "files": [valid_item] * 2},
            {**self.manifest, "files": [{**valid_item, "path": "../secret"}]},
            {**self.manifest, "files": [{**valid_item, "bytes": True}]},
            {**self.manifest, "files": [{**valid_item, "bytes": receiver.MAX_BATCH + 1}]},
            {**self.manifest, "files": [{**valid_item, "sha256": "invalid"}]},
        ]
        for manifest in cases:
            raw = json.dumps(manifest).encode()
            (self.incoming / "manifest.json").write_bytes(raw)
            self.digest = hashlib.sha256(raw).hexdigest()
            with self.subTest(manifest=manifest), self.assertRaises(ValueError):
                self.call("Commit")
        self.assertFalse((self.root / ".receipts" / (self.batch + ".json")).exists())

    def test_duplicate_json_keys_and_oversize_manifest(self):
        self.upload()
        for raw in [b'{"version":1,"version":1}', b" " * (receiver.MAX_JSON + 1)]:
            (self.incoming / "manifest.json").write_bytes(raw)
            self.digest = hashlib.sha256(raw).hexdigest()
            with self.assertRaises(ValueError):
                self.call("Commit")

    def test_missing_or_unexpected_files_are_rejected(self):
        self.upload()
        (self.incoming / "detections.jsonl").unlink()
        with self.assertRaises(FileNotFoundError):
            self.call("Commit")
        (self.incoming / "detections.jsonl").write_bytes(self.body)
        (self.incoming / "unknown.bin").write_bytes(b"not in manifest")
        with self.assertRaisesRegex(ValueError, "unexpected file"):
            self.call("Commit")

    def test_hardlink_and_fifo_are_rejected(self):
        self.upload()
        item = self.incoming / "detections.jsonl"
        os.link(item, self.home / "alias")
        with self.assertRaisesRegex(ValueError, "single-link"):
            self.call("Commit")
        item.unlink()
        os.mkfifo(item)
        with self.assertRaisesRegex(ValueError, "regular file"):
            self.call("Commit")

    def test_index_and_parent_symlinks_are_rejected(self):
        self.upload()
        index = self.root / ".receipts" / (self.batch + ".json")
        index.symlink_to(self.home / "missing")
        with self.assertRaisesRegex(ValueError, "symlink"):
            self.call()
        index.unlink()
        self.incoming.rename(self.home / "original")
        self.incoming.symlink_to(self.home / "original")
        with self.assertRaisesRegex(ValueError, "symlink"):
            self.call("Commit")

    def test_receipt_path_and_manifest_tamper_are_rejected(self):
        self.upload()
        stored = self.call("Commit")
        index = self.root / ".receipts" / (self.batch + ".json")
        receiver.write_json(index, {**stored, "relative_path": "../escape"})
        with self.assertRaisesRegex(ValueError, "date/time path"):
            self.call()
        receiver.write_json(index, stored)
        (self.root / stored["relative_path"] / "manifest.json").write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "manifest hash"):
            self.call()

    def fail_receipt_write(self, number):
        self.upload()
        original = receiver.write_json
        calls = 0

        def fail(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == number:
                raise OSError("simulated write failure")
            return original(*args, **kwargs)

        with patch.object(receiver, "write_json", side_effect=fail), self.assertRaises(OSError):
            self.call("Commit")
        status = self.call()
        if status["status"] == "upload_required":
            status = self.call("Commit")
        self.assertEqual(status["status"], "stored")
        self.assertEqual((self.root / status["relative_path"] / "detections.jsonl").read_bytes(), self.body)
        self.assertEqual(len(list(self.root.glob("????/??/??/??/*"))), 1)

    def test_prepare_receipt_write_failure_recovers(self):
        self.fail_receipt_write(1)

    def test_archive_receipt_write_failure_recovers(self):
        self.fail_receipt_write(2)

    def test_final_index_write_failure_recovers(self):
        self.fail_receipt_write(3)

    def test_orphan_receipt_temp_does_not_block_recovery(self):
        self.upload()
        with patch.object(receiver, "finish", side_effect=OSError("simulated stop")), self.assertRaises(OSError):
            self.call("Commit")
        (self.root / ".receipts/.write-interrupted").write_bytes(b"partial receipt")
        self.assertEqual(self.call()["status"], "stored")


class RemoteTransportTests(unittest.TestCase):
    def setUp(self):
        self.config = {"remote_platform": "linux", "ssh_target": "cctv@minipc.example.invalid",
                       "remote_root": "/home/cctv/CCTV-Data", "receiver_path": "/home/cctv/CCTV-Storage/receive.py",
                       "known_hosts": "/private/known_hosts", "identity_file": "/private/key"}
        self.batch = "a" * 32
        self.digest = "b" * 64
        self.network = patch.object(sender.subprocess, "run", side_effect=AssertionError("network forbidden"))
        self.network.start()
        self.addCleanup(self.network.stop)

    def test_linux_command_and_encoding(self):
        remote = sender.Remote(self.config)
        reply = {"status": "upload_required", "batch_id": self.batch, "manifest_sha256": self.digest}
        with patch.object(remote, "run", return_value=base64.b64encode(json.dumps(reply).encode())) as run:
            self.assertEqual(remote.receiver("Status", self.batch, self.digest), reply)
        argv = run.call_args.args[0]
        self.assertEqual(argv[0], "ssh")
        self.assertIn("StrictHostKeyChecking=yes", argv)
        self.assertEqual(argv[-1], f"/usr/bin/python3 -B /home/cctv/CCTV-Storage/receive.py --action Status --batch-id {self.batch} --manifest-hash {self.digest} --root /home/cctv/CCTV-Data")

    def test_windows_default_retains_encoded_powershell(self):
        config = {key: value for key, value in self.config.items() if key != "remote_platform"}
        config.update(remote_root="C:/Users/JECS/CCTV-Data", receiver_path="C:/Users/JECS/CCTV-Storage/receive.ps1")
        remote = sender.Remote(config)
        with patch.object(remote, "run", return_value=base64.b64encode(b'{"status":"upload_required"}')) as run:
            remote.receiver("Status", self.batch, self.digest)
        self.assertTrue(run.call_args.args[0][-1].startswith("powershell.exe -NoLogo"))
        encoded = run.call_args.args[0][-1].split("-EncodedCommand ", 1)[1]
        self.assertIn("-Action Status", base64.b64decode(encoded).decode("utf-16le"))

    def test_upload_uses_posix_root_and_manifest_last(self):
        remote = sender.Remote(self.config)
        with patch.object(remote, "run") as run:
            remote.upload(Path("/private/pending"), {"batch_id": self.batch, "files": [{"path": "detections.jsonl"}]})
        script = run.call_args.args[1].decode()
        self.assertIn(f'"/home/cctv/CCTV-Data/.incoming/{self.batch}/detections.jsonl"', script)
        self.assertTrue(script.splitlines()[-1].endswith('/manifest.json"'))
        self.assertNotIn('"//home', script)

    def test_invalid_platform_paths_and_batch_never_run(self):
        for path in ["relative/path", "/home/cctv/../other", "/home/cctv/./data", "/home//data", "/tmp/a;touch", "/tmp/a\nother"]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                sender.Remote({**self.config, "remote_root": path})
        with self.assertRaises(ValueError):
            sender.Remote({**self.config, "remote_platform": "unknown"})
        remote = sender.Remote(self.config)
        with self.assertRaises(ValueError):
            remote.receiver("Status", "../escape", self.digest)
        with self.assertRaises(ValueError):
            remote.upload(Path("/private"), {"batch_id": "../escape", "files": []})


class LocalDeliveryTests(unittest.TestCase):
    def setUp(self):
        LinuxReceiverTests.setUp(self)
        self.state = self.home / "state"
        self.state.mkdir()
        self.source = self.home / "events.jsonl"
        self.source.write_bytes(b'{"old":1}\n')
        self.config = {"sources": {"detections": str(self.source)}, "path_mappings": {},
                       "image_roots": [str(self.home)]}
        sender.write_json(self.state / "cursor.json", {"detections": sender.initial_cursor(self.source)})
        self.record = {"event_id": "poc-person-1", "camera_id": "camera_2", "event_type": "person",
                       "timestamp": 1793836800, "object_id": "9007199254740993"}
        self.uploads = 0
        self.lose_ack = False
        self.network = patch.object(sender.subprocess, "run", side_effect=AssertionError("network forbidden"))
        self.network.start()
        self.addCleanup(self.network.stop)

    def append(self):
        raw = json.dumps(self.record).encode() + b"\n"
        with self.source.open("ab") as stream:
            stream.write(raw)
        return raw

    def receiver(self, action, batch_id, manifest_hash):
        reply = receiver.receive(action, batch_id, manifest_hash, self.root)
        if self.lose_ack and action == "Commit":
            raise TimeoutError("ACK lost after durable save")
        return reply

    def upload(self, pending, manifest):
        self.uploads += 1
        target = self.root / ".incoming" / manifest["batch_id"]
        for name in [item["path"] for item in manifest["files"]] + ["manifest.json"]:
            (target / name).parent.mkdir(exist_ok=True)
            shutil.copyfile(pending / name, target / name)

    def test_sender_to_real_receiver_preserves_event_and_image(self):
        image = self.home / "image.jpg"
        image.write_bytes(b"\xff\xd8private-fixture\xff\xd9")
        self.record["metadata"] = {"snapshot_path": str(image)}
        raw = self.append()
        original = self.source.read_bytes()
        result = sender.deliver(self.config, self.state, self)
        stored = self.root / result["relative_path"]
        self.assertEqual((stored / "detections.jsonl").read_bytes(), raw)
        self.assertEqual((stored / "images" / (sender.digest(image.read_bytes()) + ".jpg")).read_bytes(), image.read_bytes())
        self.assertEqual(result["files"], 2)
        self.assertEqual(self.source.read_bytes(), original)
        self.assertEqual(sender.deliver(self.config, self.state, self), {"status": "idle"})

    def test_real_receiver_ack_loss_retry_does_not_duplicate_or_skip(self):
        raw = self.append()
        cursor = (self.state / "cursor.json").read_bytes()
        self.lose_ack = True
        with self.assertRaises(TimeoutError):
            sender.deliver(self.config, self.state, self)
        self.assertEqual((self.state / "cursor.json").read_bytes(), cursor)
        manifest = sender.read_json(self.state / "pending/manifest.json")
        self.record["event_id"] = "poc-person-2"
        next_raw = self.append()
        self.lose_ack = False
        result = sender.deliver(self.config, self.state, self)
        self.assertEqual(result["batch_id"], manifest["batch_id"])
        self.assertEqual(self.uploads, 1)
        self.assertEqual((self.root / result["relative_path"] / "detections.jsonl").read_bytes(), raw)
        following = sender.read_json(self.state / "cursor.json")["detections"]
        self.assertEqual(sender.read_increment(self.source, following)[0], next_raw)

    def test_product_envelope_delivery_to_archive_list_detail_and_image(self):
        image = self.home / "product.jpg"
        image.write_bytes(b"\xff\xd8\xffproduct-fixture\xff\xd9")
        self.record["metadata"] = {"snapshot_path": str(image)}
        product_event = dict(self.record)
        self.record = {"receivedAt": "2026-11-11T07:00:01Z", "payload": {
            "kind": "event", "event": product_event, "edge": {
                "node_id": "jetson-b", "camera_id": "camera_2", "epoch": 2,
                "assignment_id": "3c02207d-1aff-43b6-9354-0b1a1727dd61",
                "session_id": "2e80be71-4395-4656-b84b-6596967e981d",
                "supervisor_boot_id": "59cf3ae4-1b71-4cc8-8154-724a39787f39",
                "activation_id": "f31c955e-4ed0-44e8-b8dd-57e730028c27",
                "event_sequence": 1, "captured_at": "2026-11-11T07:00:00Z",
                "expires_at": "2026-11-11T07:00:30Z"}}}
        raw = self.append()
        result = sender.deliver(self.config, self.state, self)
        stored = self.root / result["relative_path"]
        self.assertEqual((stored / "detections.jsonl").read_bytes(), raw)
        app = archive_api.ArchiveAPI(self.root, "t" * 32)
        listing, _ = app.query(archive_api.PREFIX, "camera_id=camera_2&event_type=person")
        self.assertEqual(listing["total"], 1)
        item = listing["items"][0]
        detail, _ = app.query(archive_api.PREFIX + "/" + item["record_id"], "")
        self.assertEqual(detail["data"]["event_id"], product_event["event_id"])
        self.assertEqual(detail["data"]["object_id"], product_event["object_id"])
        self.assertEqual(detail["data"]["source_timestamp"], product_event["timestamp"])
        self.assertEqual(detail["data"]["source_received_at"], self.record["receivedAt"])
        self.assertEqual(detail["data"]["delivery_status"], "unknown")
        data, content_type = app.query(item["images"][0]["url"], "")
        self.assertEqual((content_type, data), ("image/jpeg", image.read_bytes()))
        self.assertEqual(sender.deliver(self.config, self.state, self), {"status": "idle"})

    def test_cli_base64_receipt_and_no_success_on_failure(self):
        argv = ["receive.py", "--action", "Status", "--batch-id", self.batch,
                "--manifest-hash", self.digest, "--root", str(self.root)]
        output = io.StringIO()
        old_umask = os.umask(0o077)
        try:
            with patch.object(receiver.sys, "argv", argv), contextlib.redirect_stdout(output):
                self.assertEqual(receiver.main(), 0)
            self.assertEqual(json.loads(base64.b64decode(output.getvalue()))["status"], "upload_required")
            output = io.StringIO()
            argv[-1] = str(self.home / "forbidden")
            with patch.object(receiver.sys, "argv", argv), contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(receiver.main(), 1)
            self.assertEqual(output.getvalue(), "")
        finally:
            os.umask(old_umask)


if __name__ == "__main__":
    unittest.main()


class ProductOutboxTests(unittest.TestCase):
    receiver = LocalDeliveryTests.receiver
    upload = LocalDeliveryTests.upload

    def setUp(self):
        LocalDeliveryTests.setUp(self)
        self.database = self.home / "context.sqlite3"
        self.db = sqlite3.connect(self.database)
        self.addCleanup(self.db.close)
        self.db.executescript("""
            PRAGMA application_id=1162102613;
            CREATE TABLE node_outbox(event_id TEXT PRIMARY KEY, body TEXT NOT NULL,
                sha256 TEXT NOT NULL, state TEXT NOT NULL DEFAULT 'pending', receipt TEXT,
                last_error TEXT, last_attempt REAL NOT NULL DEFAULT 0);
        """)
        self.scope = {"database": str(self.database), "node_id": "jetson-b",
                      "session_id": "2e80be71-4395-4656-b84b-6596967e981d", "camera_id": "camera_2"}
        self.config = {**self.config, "sources": {}, "product_outbox": self.scope}
        _, cursor = sender.read_product_outbox(self.database, scope=self.scope)
        sender.write_json(self.state / "cursor.json", {"detections": cursor})

    def put(self, event_id="product-1", decision="accepted", state="committed", kind="event"):
        payload = {"kind": kind, "event": {**self.record, "event_id": event_id},
                   "edge": {key: self.scope[key] for key in ("node_id", "session_id", "camera_id")}}
        body = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        digest = sender.digest(body.encode())
        receipt = {"stored": True, "event_id": event_id, "sha256": digest,
                   "decision": decision, "reason": "current_owner", "received_at": "2026-11-12T03:00:00Z"}
        with self.db:
            self.db.execute("INSERT INTO node_outbox(event_id,body,sha256,state,receipt) VALUES (?,?,?,?,?)",
                            (event_id, body, digest, state, json.dumps(receipt)))
        return body, receipt

    def test_confirmed_product_to_archive_preserves_body_receipt_and_identity(self):
        body, receipt = self.put()
        original = self.database.read_bytes()
        result = sender.deliver(self.config, self.state, self)
        raw = (self.root / result["relative_path"] / "detections.jsonl").read_bytes()
        self.assertIn(body.encode(), raw)
        self.assertEqual(json.loads(raw)["product_receipt"], receipt)
        app = archive_api.ArchiveAPI(self.root, "t" * 32)
        listing, _ = app.query(archive_api.PREFIX, "camera_id=camera_2")
        self.assertEqual(listing["total"], 1)
        detail, _ = app.query(archive_api.PREFIX + "/" + listing["items"][0]["record_id"], "")
        self.assertEqual(detail["data"]["event_id"], "product-1")
        self.assertEqual(detail["data"]["object_id"], self.record["object_id"])
        self.assertEqual(self.database.read_bytes(), original)
        self.assertEqual(sender.deliver(self.config, self.state, self), {"status": "idle"})

    def test_routed_ack_is_durable_only_after_receipt_and_stable_on_retry(self):
        route = {"origin_id": "pole-2", "remote_platform": "linux", "ssh_target": "cctv@minipc",
                 "remote_root": "/data/archive", "receiver_path": "/opt/receive.py",
                 "identity_file": "/private/key", "known_hosts": "/private/hosts"}
        self.config["camera_destinations"] = {"camera_2": route}
        cursor = sender.read_json(self.state / "cursor.json")
        cursor["_destination"] = {"camera_id": "camera_2", **route}
        sender.write_json(self.state / "cursor.json", cursor)
        self.put("pending", state="pending")
        self.put("denied", decision="rejected")
        _, product_receipt = self.put("saved")
        self.lose_ack = True
        with self.assertRaises(TimeoutError):
            sender.deliver(self.config, self.state, self)
        with sqlite3.connect(self.state / "archived.sqlite3") as db:
            self.assertFalse(db.execute("SELECT 1 FROM sqlite_master WHERE name='storage_acks'").fetchone())
            self.lose_ack = False
            record = sender.record_storage_acks

            def interrupt(*args):
                record(*args)
                raise InterruptedError

            with patch.object(sender, "record_storage_acks", side_effect=interrupt), self.assertRaises(InterruptedError):
                sender.deliver(self.config, self.state, self)
            query = "SELECT event_id,sha,origin_id,target,remote_root,batch_id,manifest_sha256,confirmed_at FROM storage_acks"
            first = db.execute(query).fetchall()
            result = sender.deliver(self.config, self.state, self)
            self.assertEqual(db.execute(query).fetchall(), first)
        self.assertEqual(len(first), 1)
        self.assertEqual(first[0][:7], ("saved", product_receipt["sha256"], "pole-2", "cctv@minipc",
                                        "/data/archive", result["batch_id"],
                                        sender.read_json(self.state / "last_receipt.json")["manifest_sha256"]))
        self.assertGreater(first[0][7], 0)
        self.assertEqual(self.uploads, 1)

    def test_late_confirmation_is_not_skipped_by_newer_event(self):
        self.put("older", state="pending")
        self.put("newer")
        first = sender.deliver(self.config, self.state, self)
        with self.db:
            self.db.execute("UPDATE node_outbox SET state='committed' WHERE event_id='older'")
        second = sender.deliver(self.config, self.state, self)
        self.assertNotEqual(first["batch_id"], second["batch_id"])
        saved = json.loads((self.root / second["relative_path"] / "detections.jsonl").read_bytes())
        self.assertEqual(saved["payload"]["event"]["event_id"], "older")

    def test_selected_event_preserves_other_rows_and_retries_same_batch(self):
        route = {"origin_id": "pole-2", "remote_platform": "linux", "ssh_target": "cctv@minipc",
                 "remote_root": "/data/archive", "receiver_path": "/opt/receive.py",
                 "identity_file": "/private/key", "known_hosts": "/private/hosts"}
        self.config["camera_destinations"] = {"camera_2": route}
        _, old = self.put("previously-saved")
        cursor = sender.read_json(self.state / "cursor.json")
        cursor["_destination"] = {"camera_id": "camera_2", **route}
        cursor["detections"].update(after_rowid=1, sweep_end=100, seen={"previously-saved": old["sha256"]})
        sender.write_json(self.state / "cursor.json", cursor)
        self.put("backlog")
        self.put("fresh")
        self.put("later")
        self.lose_ack = True
        with self.assertRaises(TimeoutError):
            sender.deliver(self.config, self.state, self, event_id="fresh")
        with self.assertRaisesRegex(ValueError, "another pending"):
            sender.deliver(self.config, self.state, self, event_id="later")
        self.lose_ack = False
        result = sender.deliver(self.config, self.state, self, event_id="fresh")
        self.assertEqual(self.uploads, 1)
        self.assertEqual(json.loads((self.root / result["relative_path"] / "detections.jsonl").read_text())
                         ["product_receipt"]["event_id"], "fresh")
        after = sender.read_json(self.state / "cursor.json")["detections"]
        self.assertEqual((after["after_rowid"], after["sweep_end"]), (1, 100))
        self.assertEqual(set(after["seen"]), {"previously-saved", "fresh"})
        with sqlite3.connect(self.state / "archived.sqlite3") as db:
            self.assertEqual(db.execute("SELECT event_id FROM storage_acks").fetchall(), [("fresh",)])

    def test_ack_loss_reuses_batch_and_does_not_advance_seen(self):
        self.put()
        before = (self.state / "cursor.json").read_bytes()
        self.lose_ack = True
        with self.assertRaises(TimeoutError):
            sender.deliver(self.config, self.state, self)
        self.assertEqual((self.state / "cursor.json").read_bytes(), before)
        batch = sender.read_json(self.state / "pending/manifest.json")["batch_id"]
        self.lose_ack = False
        self.assertEqual(sender.deliver(self.config, self.state, self)["batch_id"], batch)
        self.assertEqual(self.uploads, 1)
        self.assertEqual(sender.deliver(self.config, self.state, self), {"status": "idle"})

    def test_pending_rejected_and_observation_are_not_archived(self):
        self.put("pending", state="pending")
        self.put("rejected", decision="rejected")
        self.put("observed", decision="observed", kind="observation")
        self.assertEqual(sender.deliver(self.config, self.state, self), {"status": "idle"})

    def test_receipt_or_body_tampering_stops_without_cursor_change(self):
        self.put()
        original = (self.state / "cursor.json").read_bytes()
        for column, value in [("body", "{}"), ("receipt", "{}")]:
            with self.subTest(column=column):
                old = self.db.execute(f"SELECT {column} FROM node_outbox").fetchone()[0]
                with self.db:
                    self.db.execute(f"UPDATE node_outbox SET {column}=?", (value,))
                with self.assertRaises(ValueError):
                    sender.deliver(self.config, self.state, self)
                self.assertEqual((self.state / "cursor.json").read_bytes(), original)
                self.assertFalse((self.state / "pending").exists())
                with self.db:
                    self.db.execute(f"UPDATE node_outbox SET {column}=?", (old,))

    def test_changed_scope_or_database_stops_and_large_db_is_paged(self):
        cursor = sender.read_json(self.state / "cursor.json")["detections"]
        with self.assertRaisesRegex(ValueError, "identity/scope"):
            sender.read_product_outbox(self.database, cursor, scope={**self.scope, "node_id": "jetson-c"})
        with self.db:
            self.db.execute("PRAGMA application_id=0")
        with self.assertRaisesRegex(ValueError, "not an edge"):
            sender.read_product_outbox(self.database, cursor, scope=self.scope)
        self.put("late", state="pending")
        with self.db:
            self.db.execute("PRAGMA application_id=1162102613")
            self.db.executemany("INSERT INTO node_outbox(event_id,body,sha256) VALUES (?,?,?)",
                                [(str(i), "{}", "x") for i in range(4097)])
        self.put("tail")
        for _ in range(10):
            data, cursor = sender.read_product_outbox(self.database, cursor, scope=self.scope)
            if data:
                break
        self.assertEqual(json.loads(data)["payload"]["event"]["event_id"], "tail")
        # 첫 페이지에서 보류됐던 행도 뒤늦게 저장되면 다음 순회가 읽는다.
        with self.db:
            self.db.execute("UPDATE node_outbox SET state='committed' WHERE event_id='late'")
        data, _ = sender.read_product_outbox(self.database, cursor, scope=self.scope)
        self.assertEqual(json.loads(data)["payload"]["event"]["event_id"], "late")

    def test_oversized_legacy_pending_keeps_batch_and_retries_compact_manifest(self):
        self.config["remote_platform"] = "linux"
        self.put()
        pending = sender.collect(self.config, self.state)
        manifest = sender.read_json(pending / "manifest.json")
        del manifest["local_product_checkpoint"]
        manifest["source_cursors"]["legacy_padding"] = "x" * (256 * 1024)
        sender.write_json(pending / "manifest.json", manifest)
        original = (pending / "manifest.json").read_bytes()
        before = (self.state / "cursor.json").read_bytes()
        self.lose_ack = True
        with self.assertRaises(TimeoutError):
            sender.deliver(self.config, self.state, self)
        self.assertEqual((pending / "manifest.json").read_bytes(), original)
        self.assertEqual((self.state / "cursor.json").read_bytes(), before)
        self.lose_ack = False
        result = sender.deliver(self.config, self.state, self)
        self.assertEqual(result["batch_id"], manifest["batch_id"])
        self.assertEqual(self.uploads, 1)
        saved = sender.read_json(self.root / result["relative_path"] / "manifest.json")
        self.assertNotIn("next_cursors", saved)
        self.assertEqual(saved["files"], manifest["files"])

    def test_lost_ledger_never_replays_previously_delivered_rows(self):
        self.put()
        sender.deliver(self.config, self.state, self)
        sender.deliver(self.config, self.state, self)
        self.assertEqual(sender.read_json(self.state / "cursor.json")["detections"]["seen"], {})
        (self.state / "archived.sqlite3").rename(self.state / "archived-preserved.sqlite3")
        with self.assertRaisesRegex(ValueError, "ledger missing"):
            sender.deliver(self.config, self.state, self)
        self.assertEqual(self.uploads, 1)

    def test_product_cli_initializes_empty_seen_and_excludes_jsonl_collision(self):
        self.put()
        new_state = self.home / "new-state"
        config = self.home / "product-config.json"
        sender.write_json(config, {**self.config, "state_dir": str(new_state)})
        with patch.object(sys, "argv", ["sync", "--config", str(config), "--initialize", "product"]):
            with contextlib.redirect_stdout(io.StringIO()):
                sender.main()
        self.assertEqual(sender.read_json(new_state / "cursor.json")["detections"]["seen"], {})
        bad = {**self.config, "sources": {"detections": str(self.source)}}
        with self.assertRaisesRegex(ValueError, "cannot share"):
            sender.collect(bad, self.state)


    def test_product_scope_excludes_other_session_and_batch_limit_keeps_remainder(self):
        self.put("one")
        self.put("two")
        body, _ = self.put("foreign")
        payload = json.loads(body)
        payload["edge"]["session_id"] = "00000000-0000-4000-8000-000000000001"
        body = json.dumps(payload)
        digest = sender.digest(body.encode())
        receipt = {"stored": True, "event_id": "foreign", "sha256": digest, "decision": "accepted"}
        with self.db:
            self.db.execute("UPDATE node_outbox SET body=?,sha256=?,receipt=? WHERE event_id='foreign'",
                            (body, digest, json.dumps(receipt)))
        first, cursor = sender.read_product_outbox(self.database, max_rows=1, scope=self.scope)
        self.assertEqual(json.loads(first)["payload"]["event"]["event_id"], "one")
        second, cursor = sender.read_product_outbox(self.database, cursor, scope=self.scope)
        self.assertEqual(json.loads(second)["payload"]["event"]["event_id"], "two")
        self.assertEqual(set(cursor["seen"]), {"one", "two"})

    def test_deleted_delivered_event_is_not_silently_reinitialized(self):
        self.put()
        sender.deliver(self.config, self.state, self)
        before = (self.state / "cursor.json").read_bytes()
        with self.db:
            self.db.execute("DELETE FROM node_outbox")
        with self.assertRaisesRegex(ValueError, "event missing"):
            sender.deliver(self.config, self.state, self)
        self.assertEqual((self.state / "cursor.json").read_bytes(), before)
