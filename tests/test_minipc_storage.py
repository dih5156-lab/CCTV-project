"""실장비 없이 커서·재전송·날짜 분류·이미지 경계를 검사한다."""

import importlib.util
import json
import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location(
    "minipc_storage", Path(__file__).parents[1] / "scripts/ops/sync_minipc_storage.py"
)
archive = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(archive)


class MemoryReceiver:
    def __init__(self, lose_ack=False):
        self.uploads = 0
        self.receipt = None
        self.manifest = None
        self.lose_ack = lose_ack

    def receiver(self, action, batch_id, manifest_hash):
        if self.receipt:
            return self.receipt
        if action == "Status":
            return {"status": "upload_required"}
        self.receipt = {"status": "stored", "batch_id": batch_id,
                        "manifest_sha256": manifest_hash, "files": self.manifest["files"],
                        "stored_at": "2026-10-27T00:01:02.345+09:00",
                        "relative_path": "2026/10/27/00/000102_345_" + batch_id}
        if self.lose_ack:
            raise TimeoutError("ACK lost after remote commit")
        return self.receipt

    def upload(self, pending, manifest):
        self.uploads += 1
        self.manifest = manifest
        for item in manifest["files"]:
            data = (pending / item["path"]).read_bytes()
            assert archive.digest(data) == item["sha256"]
            assert len(data) == item["bytes"]


class MiniPCStorageTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.log = self.root / "events.jsonl"
        self.log.write_bytes(b'{"old":1}\n')
        self.images = self.root / "images"
        self.images.mkdir()
        self.state_dir = self.root / "state"
        self.state_dir.mkdir()
        self.config = {"sources": {"detections": str(self.log)},
                       "path_mappings": {"/app/data/images/": str(self.images) + "/"},
                       "image_roots": [str(self.images)]}
        archive.write_json(self.state_dir / "cursor.json", {"detections": archive.initial_cursor(self.log)})

    def tearDown(self):
        self.temporary.cleanup()

    def append(self, record):
        with self.log.open("ab") as stream:
            stream.write(json.dumps(record, ensure_ascii=False).encode() + b"\n")

    def test_latest_initialization_keeps_last_complete_record(self):
        self.log.write_bytes(b'{"old":1}\n{"new":2}\n{"partial":')
        cursor = archive.initial_cursor(self.log, tail=True)
        data, _ = archive.read_increment(self.log, cursor)
        self.assertEqual(data, b'{"new":2}\n')

    def test_latest_initialization_rejects_truncated_read_boundary(self):
        self.log.write_bytes(b'{"old":1}\n{"large":"' + b'x' * archive.MAX_LOG + b'"}\n')
        with self.assertRaisesRegex(ValueError, "initialization boundary"):
            archive.initial_cursor(self.log, tail=True)

    def test_partial_record_is_not_committed(self):
        with self.log.open("ab") as stream:
            stream.write(b'{"partial":')
        self.assertIsNone(archive.collect(self.config, self.state_dir))
        with self.log.open("ab") as stream:
            stream.write(b'2}\n')
        pending = archive.collect(self.config, self.state_dir)
        self.assertEqual((pending / "detections.jsonl").read_bytes(), b'{"partial":2}\n')

    def test_copytruncate_drains_rotated_file_then_current(self):
        self.append({"before_rotation": 1})
        shutil.copyfile(self.log, str(self.log) + ".1")
        self.log.write_bytes(b'{"after_rotation":2}\n')
        remote = MemoryReceiver()
        archive.deliver(self.config, self.state_dir, remote)
        data, _ = archive.read_increment(self.log, archive.read_json(self.state_dir / "cursor.json")["detections"])
        self.assertEqual(data, b'{"after_rotation":2}\n')

    def test_copytruncate_larger_new_file_cannot_skip_old_tail(self):
        self.append({"old_tail": 1})
        shutil.copyfile(self.log, str(self.log) + ".1")
        self.log.write_bytes((b'{"new":999999}\n') * 30)
        pending = archive.collect(self.config, self.state_dir)
        self.assertEqual(json.loads((pending / "detections.jsonl").read_bytes()), {"old_tail": 1})

    def test_missing_rotated_cursor_fails_without_advancing(self):
        old = (self.state_dir / "cursor.json").read_bytes()
        self.log.write_bytes(b'{"different":123456789}\n')
        with self.assertRaisesRegex(ValueError, "cursor missing"):
            archive.collect(self.config, self.state_dir)
        self.assertEqual((self.state_dir / "cursor.json").read_bytes(), old)

    def test_invalid_record_preserves_cursor(self):
        with self.log.open("ab") as stream:
            stream.write(b'not-json\n')
        with self.assertRaises(ValueError):
            archive.collect(self.config, self.state_dir)
        self.assertFalse((self.state_dir / "pending").exists())

    def test_source_symlink_is_rejected(self):
        link = self.root / "link"
        link.symlink_to(self.log)
        with self.assertRaises(OSError):
            archive.initial_cursor(link)

    def test_image_and_original_event_time_are_preserved(self):
        (self.images / "event.jpg").write_bytes(b"\xff\xd8test\xff\xd9")
        record = {"occurred_at": "2026-10-26T23:59:00+09:00", "metadata": {
            "snapshot_path": "/app/data/images/event.jpg"}}
        self.append(record)
        pending = archive.collect(self.config, self.state_dir)
        self.assertEqual(json.loads((pending / "detections.jsonl").read_bytes()), record)
        self.assertEqual(len(archive.read_json(pending / "manifest.json")["files"]), 2)
        result = archive.deliver(self.config, self.state_dir, MemoryReceiver())
        self.assertTrue(result["relative_path"].startswith("2026/10/27/00/000102_345_"))

    def test_outside_image_and_external_url_are_rejected(self):
        outside = self.root / "private.jpg"
        outside.write_bytes(b"\xff\xd8secret\xff\xd9")
        (self.images / "escape.jpg").symlink_to(outside)
        for reference in ("/app/data/images/escape.jpg", str(outside), "https://host/image.jpg"):
            with self.subTest(reference=reference), self.assertRaises(ValueError):
                archive.resolve_image(reference, self.config)

    def test_incomplete_image_does_not_advance(self):
        (self.images / "event.jpg").write_bytes(b"\xff\xd8partial")
        self.append({"snapshot_path": "/app/data/images/event.jpg"})
        with self.assertRaisesRegex(ValueError, "not complete"):
            archive.collect(self.config, self.state_dir)

    def test_ack_loss_reuses_batch_without_duplicate_upload(self):
        self.append({"new": 1})
        remote = MemoryReceiver(lose_ack=True)
        old = (self.state_dir / "cursor.json").read_bytes()
        with self.assertRaises(TimeoutError):
            archive.deliver(self.config, self.state_dir, remote)
        self.assertEqual((self.state_dir / "cursor.json").read_bytes(), old)
        batch_id = archive.read_json(self.state_dir / "pending/manifest.json")["batch_id"]
        result = archive.deliver(self.config, self.state_dir, remote)
        self.assertEqual(result["batch_id"], batch_id)
        self.assertEqual(remote.uploads, 1)
        self.assertFalse((self.state_dir / "pending").exists())
        self.assertEqual(archive.deliver(self.config, self.state_dir, remote), {"status": "idle"})

    def test_bad_receipt_does_not_advance_cursor(self):
        self.append({"new": 1})
        remote = MemoryReceiver()
        remote.receipt = {"status": "stored", "batch_id": "wrong"}
        with self.assertRaisesRegex(ValueError, "receipt does not match"):
            archive.deliver(self.config, self.state_dir, remote)
        self.assertTrue((self.state_dir / "pending").is_dir())

    def test_pending_content_tamper_stops_before_network(self):
        self.append({"new": 1})
        pending = archive.collect(self.config, self.state_dir)
        (pending / "detections.jsonl").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "content changed"):
            archive.deliver(self.config, self.state_dir, MemoryReceiver())

    def test_pending_retry_ignores_new_source_until_ack(self):
        self.append({"first": 1})
        pending = archive.collect(self.config, self.state_dir)
        original = (pending / "manifest.json").read_bytes()
        self.append({"second": 2})
        self.assertEqual((archive.collect(self.config, self.state_dir) / "manifest.json").read_bytes(), original)
        archive.deliver(self.config, self.state_dir, MemoryReceiver())
        pending = archive.collect(self.config, self.state_dir)
        self.assertEqual(json.loads((pending / "detections.jsonl").read_bytes()), {"second": 2})

    def test_disk_limit_stops_collection(self):
        self.append({"new": 1})
        usage = shutil._ntuple_diskusage(100, 99, 1)
        with patch.object(archive.shutil, "disk_usage", return_value=usage), self.assertRaisesRegex(ValueError, "free space"):
            archive.collect(self.config, self.state_dir)
        self.assertFalse((self.state_dir / "pending").exists())

    def test_appearance_readonly_increment_and_crop_delivery(self):
        database = self.root / "appearances.db"
        with sqlite3.connect(database) as connection:
            connection.execute("CREATE TABLE appearance_log(id INTEGER PRIMARY KEY, timestamp REAL, crop_path TEXT)")
            connection.execute("INSERT INTO appearance_log VALUES(1,1.0,NULL)")
        cursor = archive.read_appearances(database)
        image = self.images / "crop.jpg"
        image.write_bytes(b"\xff\xd8crop\xff\xd9")
        with sqlite3.connect(database) as connection:
            connection.execute("INSERT INTO appearance_log VALUES(2,2.0,?)", (str(image),))
        state = archive.read_json(self.state_dir / "cursor.json")
        state["appearances"] = cursor
        archive.write_json(self.state_dir / "cursor.json", state)
        self.config["appearance_database"] = str(database)
        before = database.read_bytes()
        pending = archive.collect(self.config, self.state_dir)
        record = json.loads((pending / "appearances.jsonl").read_bytes())
        self.assertEqual(record["payload"]["id"], 2)
        self.assertEqual(record["payload"]["timestamp"], 2.0)
        self.assertEqual(len(archive.read_json(pending / "manifest.json")["files"]), 2)
        archive.deliver(self.config, self.state_dir, MemoryReceiver())
        self.assertEqual(database.read_bytes(), before)
        self.assertEqual(archive.read_json(self.state_dir / "cursor.json")["appearances"]["last_id"], 2)

    def test_appearance_replacement_or_cursor_reset_stops(self):
        database = self.root / "appearances.db"
        with sqlite3.connect(database) as connection:
            connection.execute("CREATE TABLE appearance_log(id INTEGER PRIMARY KEY)")
            connection.execute("INSERT INTO appearance_log VALUES(10)")
        cursor = archive.read_appearances(database)
        with sqlite3.connect(database) as connection:
            connection.execute("DELETE FROM appearance_log")
        with self.assertRaisesRegex(ValueError, "regressed"):
            archive.read_appearances(database, cursor)
        old_database = self.root / "old.db"
        database.rename(old_database)
        shutil.copyfile(old_database, database)
        with self.assertRaisesRegex(ValueError, "identity changed"):
            archive.read_appearances(database, cursor)

    def test_batch_limit_splits_records_without_starving_sensor(self):
        sensor = self.root / "sensors.jsonl"
        sensor.write_bytes(b"{\"old\":0}\n")
        self.config["sources"]["sensors"] = str(sensor)
        state = archive.read_json(self.state_dir / "cursor.json")
        state["sensors"] = archive.initial_cursor(sensor)
        archive.write_json(self.state_dir / "cursor.json", state)
        for i in range(5):
            self.append({"number": i, "value": "x" * 40})
        with sensor.open("ab") as stream:
            stream.write(b"{\"sensor\":1}\n")
        with patch.object(archive, "MAX_BATCH", 140):
            first = MemoryReceiver()
            archive.deliver(self.config, self.state_dir, first)
            second = MemoryReceiver()
            archive.deliver(self.config, self.state_dir, second)
        self.assertIn("sensors.jsonl", [item["path"] for item in second.manifest["files"]])
        self.assertLessEqual(sum(item["bytes"] for item in first.manifest["files"]), 140)

    def test_cp949_error_is_separate_from_exit_code(self):
        self.assertEqual(archive.diagnostic("권한 없음".encode("cp949")), "권한 없음")
        self.assertEqual(archive.diagnostic("한글".encode()), "한글")


if __name__ == "__main__":
    unittest.main()
