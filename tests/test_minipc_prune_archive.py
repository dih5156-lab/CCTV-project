"""임시 홈의 보관함만 사용해 30일 경계·incoming 보호·불일치 중단·멱등을 확인한다."""

import fcntl
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

DEPLOY = Path(__file__).parents[1] / "deploy/minipc-storage"
sys.path.insert(0, str(DEPLOY))
SPEC = importlib.util.spec_from_file_location("prune_archive", DEPLOY / "prune_archive.py")
prune_archive = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prune_archive)
sys.path.remove(str(DEPLOY))
receive = prune_archive.receive


class PruneArchiveTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.home = Path(temporary.name)
        os.chmod(self.home, 0o700)
        home = patch.object(Path, "home", return_value=self.home)
        home.start()
        self.addCleanup(home.stop)
        self.root = self.home / "CCTV-Data"
        self.log = self.home / "prune.jsonl"

    def store(self, batch, root=None, payload_bytes=b'{"event_id":"e1"}\n'):
        root = root or self.root
        data = payload_bytes
        manifest = {"version": 1, "batch_id": batch,
                    "files": [{"path": "detections.jsonl", "bytes": len(data),
                               "sha256": hashlib.sha256(data).hexdigest()}]}
        raw = json.dumps(manifest).encode()
        digest = hashlib.sha256(raw).hexdigest()
        receive.receive("Status", batch, digest, root)
        (root / ".incoming" / batch / "detections.jsonl").write_bytes(data)
        (root / ".incoming" / batch / "manifest.json").write_bytes(raw)
        return receive.receive("Commit", batch, digest, root)

    def at(self, receipt, **delta):
        return datetime.fromisoformat(receipt["stored_at"]) + timedelta(days=30) + timedelta(**delta)

    def test_boundary_plan_only(self):
        receipt = self.store("a" * 32)
        self.assertEqual(prune_archive.prune(self.root, now=self.at(receipt))["batches"], 0)
        plan = prune_archive.prune(self.root, now=self.at(receipt, milliseconds=1))
        self.assertEqual((plan["batches"], plan["bytes"]), (1, 18))
        self.assertTrue((self.root / receipt["relative_path"]).is_dir())
        self.assertFalse(self.log.exists())

    def test_apply_deletes_keeps_incoming_and_is_idempotent(self):
        old = self.store("a" * 32)
        receive.receive("Status", "b" * 32, "c" * 64, self.root)  # 진행 중 incoming
        (self.root / ".incoming" / ("b" * 32) / "partial").write_bytes(b"x")
        now = self.at(old, days=1)
        result = prune_archive.prune(self.root, now=now, apply=True, log_path=self.log)
        self.assertEqual(result["batches"], 1)
        self.assertFalse((self.root / ".receipts" / ("a" * 32 + ".json")).exists())
        self.assertFalse((self.root / old["relative_path"][:4]).exists())  # 빈 날짜 폴더도 정리
        self.assertTrue((self.root / ".incoming" / ("b" * 32) / "partial").exists())
        self.assertEqual(list((self.root / ".pruning").iterdir()), [])
        self.assertEqual(self.log.stat().st_mode & 0o777, 0o600)
        self.assertEqual(json.loads(self.log.read_text())["batch_id"], "a" * 32)
        again = prune_archive.prune(self.root, now=now, apply=True, log_path=self.log)
        self.assertEqual(again["batches"], 0)
        self.assertEqual(len(self.log.read_text().splitlines()), 1)

    def test_tampered_batch_stops_without_delete(self):
        receipt = self.store("a" * 32)
        target = self.root / receipt["relative_path"] / "detections.jsonl"
        os.chmod(target, 0o600)
        target.write_bytes(b'{"event_id":"e2"}\n')
        with self.assertRaises(ValueError):
            prune_archive.prune(self.root, now=self.at(receipt, days=1), apply=True, log_path=self.log)
        self.assertTrue(target.exists())
        self.assertTrue((self.root / ".receipts" / ("a" * 32 + ".json")).exists())

    def test_recovers_interrupted_move(self):
        receipt = self.store("a" * 32)
        (self.root / ".pruning").mkdir(mode=0o700)
        os.rename(self.root / receipt["relative_path"], self.root / ".pruning" / ("a" * 32))
        result = prune_archive.prune(self.root, now=self.at(receipt), apply=True, log_path=self.log)
        self.assertEqual(result["batches"], 0)
        self.assertFalse((self.root / ".receipts" / ("a" * 32 + ".json")).exists())
        self.assertEqual(list((self.root / ".pruning").iterdir()), [])

    def test_busy_lock_and_owner_archive(self):
        owner = self.home / "CCTV-Owner-Archive"
        receipt = self.store("a" * 32, owner)
        with (owner / ".archive.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH)  # 조회기 공유 잠금
            with self.assertRaisesRegex(ValueError, "busy"):
                prune_archive.prune(owner, now=self.at(receipt, days=1), apply=True, log_path=self.log, wait=0.1)
        result = prune_archive.prune(owner, now=self.at(receipt, days=1), apply=True, log_path=self.log)
        self.assertEqual(result["batches"], 1)
        with self.assertRaises(ValueError):
            prune_archive.prune(self.home / "other", now=self.at(receipt))

    def test_search_index_auto_removes_pruned_batches(self):
        # archive_api의 검색 색인(events-v2.sqlite3)이 삭제된 묶음을 다음 조회에서 자동 제거하는지 확인한다.
        sys.path.insert(0, str(DEPLOY))
        try:
            api_spec = importlib.util.spec_from_file_location("archive_api", DEPLOY / "archive_api.py")
            archive_api = importlib.util.module_from_spec(api_spec)
            api_spec.loader.exec_module(archive_api)
        finally:
            sys.path.remove(str(DEPLOY))
        old = self.store("a" * 32)
        reader = archive_api.Reader(self.root)
        items_before, total_before = archive_api.history_page(reader, {"history": True, "limit": 50, "offset": 0})
        self.assertEqual((len(items_before), total_before), (1, 1))
        prune_archive.prune(self.root, now=self.at(old, days=1), apply=True, log_path=self.log)
        items_after, total_after = archive_api.history_page(reader, {"history": True, "limit": 50, "offset": 0})
        self.assertEqual((len(items_after), total_after), (0, 0))

    def test_background_indexer_warms_search_db_and_skips_when_lock_busy(self):
        # 백그라운드 증분 색인이 새 묶음을 사전 색인하고, 실시간 조회가 잠금을 잡았을 때는 경합 없이 건너뛰는지 확인한다.
        sys.path.insert(0, str(DEPLOY))
        try:
            api_spec = importlib.util.spec_from_file_location("archive_api_bg", DEPLOY / "archive_api.py")
            archive_api = importlib.util.module_from_spec(api_spec)
            api_spec.loader.exec_module(archive_api)
        finally:
            sys.path.remove(str(DEPLOY))
        self.store("a" * 32)
        self.assertTrue(archive_api.warm_search_index(self.root))
        search_db = self.home / "CCTV-Data-Search" / "events-v2.sqlite3"
        self.assertTrue(search_db.is_file())
        # 잠금이 점유된 상태에서는 블로킹 없이 False를 반환한다.
        lock = archive_api._index_sync_lock(search_db)
        with lock:
            self.assertFalse(archive_api.warm_search_index(self.root))
        # 데몬 스레드 시작·종료가 정상 동작하는지 확인한다.
        stop, worker = archive_api.start_background_indexer(self.root, interval=0.05)
        self.assertIsNotNone(worker)
        stop.set()
        worker.join(timeout=2)
        self.assertFalse(worker.is_alive())

    def test_b_plan_normal_14d_vs_alert_90d_and_disk_pressure(self):
        # B안 기준: 일반 사람 검출은 14일 뒤 만료, 위험·경고(fall_detected/head)는 90일간 보존,
        # 디스크 80% 초과 시에도 최근 24시간 묶음과 90일 미만 위험·경고 묶음은 보호한다.
        from types import SimpleNamespace

        normal_batch = self.store("1" * 32, payload_bytes=b'{"event_id":"n1","event_type":"person_detected"}\n')
        alert_batch = self.store("2" * 32, payload_bytes=b'{"event_id":"a1","event_type":"fall_detected"}\n')
        warn_batch = self.store("3" * 32, payload_bytes=b'{"event_id":"w1","event_type":"head"}\n')
        base_dt = datetime.fromisoformat(warn_batch["stored_at"])

        # 15일 경과: 일반 검출만 만료, 위험·경고 2건은 90일 미만이라 보존된다.
        plan_15d = prune_archive.prune(self.root, now=base_dt + timedelta(days=15), normal_days=14, alert_days=90)
        self.assertEqual([item["batch_id"] for item in plan_15d["items"]], ["1" * 32])
        self.assertEqual(plan_15d["items"][0]["tier"], "normal")

        # 91일 경과: 위험·경고 포함 3건 모두 만료된다.
        plan_91d = prune_archive.prune(self.root, now=base_dt + timedelta(days=91), normal_days=14, alert_days=90)
        self.assertEqual(plan_91d["batches"], 3)

        # 디스크 85% 압박(저장 후 3일 경과): 일반 검출 1건만 disk_pressure로 선별되고 위험·경고 2건은 보호된다.
        high_disk = lambda _p: SimpleNamespace(total=1000, used=850, free=150)  # noqa: E731
        plan_press = prune_archive.prune(
            self.root, now=base_dt + timedelta(days=3), normal_days=14, alert_days=90,
            max_disk_percent=80.0, target_disk_percent=75.0, disk_usage_fn=high_disk,
        )
        self.assertEqual([item["batch_id"] for item in plan_press["items"]], ["1" * 32])
        self.assertEqual(plan_press["items"][0]["reason"], "disk_pressure")
        self.assertEqual(plan_press["disk_pressure_batches"], 1)

        # 저장 후 12시간(24시간 안전 하한 이내)에는 디스크 85% 압박이어도 삭제하지 않는다.
        plan_recent = prune_archive.prune(
            self.root, now=base_dt + timedelta(hours=12), normal_days=14, alert_days=90,
            max_disk_percent=80.0, target_disk_percent=75.0, disk_usage_fn=high_disk,
        )
        self.assertEqual(plan_recent["batches"], 0)
        self.assertIsNotNone(normal_batch)
        self.assertIsNotNone(alert_batch)


if __name__ == "__main__":
    unittest.main()
