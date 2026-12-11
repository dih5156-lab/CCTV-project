"""세션 종료·재시작·저장 장애에서 원문을 보존하는 송신 연결을 검증한다."""
import contextlib
import copy
import io
import json
import sqlite3
import sys
import unittest
from unittest.mock import patch

# tests 패키지 수집 시 형제 모듈을 찾도록 패키지 경로로 가져온다.
from src.services.edge_result_context import EdgeResultContext
from tests import test_minipc_camera_routing as routing

sender = routing.sender


class SessionSenderTests(unittest.TestCase):
    put = routing.CameraRoutingTests.put
    receiver = routing.CameraRoutingTests.receiver
    upload = routing.CameraRoutingTests.upload

    def setUp(self):
        routing.CameraRoutingTests.setUp(self)
        self.db.close()
        self.database.unlink()
        self.context = EdgeResultContext(self.database, create=True)
        self.addCleanup(self.context.close)
        self.db = self.context.db
        self.config.pop("product_outbox")
        self.worker_state = self.home / "worker"
        self.worker_state.mkdir(mode=0o700)
        self.identity = {
            **{k: self.scope[k] for k in ("node_id", "session_id", "camera_id")},
            "assignment_id": "00000000-0000-4000-8000-000000000001", "epoch": 1,
            "supervisor_boot_id": "00000000-0000-4000-8000-000000000002",
        }
        self.context.begin(self.identity)
        patcher = patch.object(sender.Remote, "receiver", side_effect=self.receiver)
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = patch.object(sender.Remote, "upload", side_effect=self.upload)
        patcher.start()
        self.addCleanup(patcher.stop)

    def step(self, config=None):
        return sender.sync_sessions(config or self.config, self.worker_state, self.database, "jetson-b")

    def test_active_end_and_late_confirmation_deliver_with_stable_session_cursor(self):
        self.put("late", state="pending")
        self.assertEqual(self.step()["sessions"][0]["status"], "idle")
        self.context.end()
        with self.db:
            self.db.execute("UPDATE node_outbox SET state='committed' WHERE event_id='late'")
        self.assertEqual(self.step()["sessions"][0]["status"], "stored")
        self.assertEqual(self.step()["sessions"][0]["status"], "idle")
        self.assertEqual(self.uploads, 1)

    def test_failed_old_session_does_not_block_new_session_and_retry_deduplicates(self):
        self.put("old")
        old = self.scope["session_id"]
        self.lose_ack = True
        self.assertEqual(self.step()["status"], "retry_required")
        cursor = (self.worker_state / old / "cursor.json").read_bytes()
        self.assertEqual(json.loads(cursor)["detections"]["seen"], {})
        self.context.end()
        new = "00000000-0000-4000-8000-000000000003"
        self.scope["session_id"] = new
        self.context.begin({**self.identity, "session_id": new})
        self.put("new")
        self.lose_ack = False
        batch = sender.read_json(self.worker_state / old / "pending/manifest.json")["batch_id"]
        def fail_old(action, batch_id, manifest_hash):
            if batch_id == batch:
                raise OSError("offline")
            return self.receiver(action, batch_id, manifest_hash)
        with patch.object(sender.Remote, "receiver", side_effect=fail_old):
            result = self.step()
        self.assertEqual([o["status"] for o in result["sessions"]], ["retry_required", "stored"])
        self.assertEqual((self.worker_state / old / "cursor.json").read_bytes(), cursor)
        self.assertEqual([o["status"] for o in self.step()["sessions"]], ["stored", "idle"])
        self.assertEqual(self.uploads, 2)
        self.assertEqual([o["status"] for o in self.step()["sessions"]], ["idle", "idle"])

    def test_closed_service_verifies_pending_and_acceptance_even_with_old_marker(self):
        def closeout():
            return sender.sync_sessions(self.config, self.worker_state, self.database, "jetson-b", closed_service=True)

        self.put("late", state="pending")
        self.assertFalse(closeout()["ledger_verified"])
        self.context.end()
        folder = self.worker_state / self.scope["session_id"]
        folder.mkdir(exist_ok=True)
        (folder / "session-drained.json").write_text("{}")
        with self.db:
            self.db.execute("UPDATE node_outbox SET state='committed' WHERE event_id='late'")
        self.lose_ack = True
        failed = closeout()["sessions"][0]
        self.assertEqual(failed["stage"], "Commit")
        self.assertEqual(failed["batch_id"], sender.read_json(folder / "pending/manifest.json")["batch_id"])
        self.lose_ack = False
        self.assertFalse(closeout()["ledger_verified"])
        self.assertTrue(closeout()["ledger_verified"])
        self.assertEqual(self.uploads, 1)

    def test_route_change_and_missing_route_are_visible_and_preserve_pending(self):
        self.put()
        self.lose_ack = True
        self.step()
        folder = self.worker_state / self.scope["session_id"]
        before = (folder / "pending/manifest.json").read_bytes()
        changed = copy.deepcopy(self.config)
        changed["camera_destinations"]["camera_2"]["origin_id"] = "pole-c"
        result = self.step(changed)
        self.assertEqual(result["status"], "retry_required")
        self.assertEqual((folder / "pending/manifest.json").read_bytes(), before)
        self.assertEqual(self.uploads, 1)
        del changed["camera_destinations"]["camera_2"]
        changed["camera_destinations"]["other_camera"] = self.route
        self.assertEqual(self.step(changed)["status"], "retry_required")

    def test_source_database_replacement_and_foreign_node_rejected(self):
        self.step()
        with self.assertRaisesRegex(ValueError, "database changed"):
            sender.sync_sessions(self.config, self.worker_state, self.database, "jetson-a")
        old = self.database.with_suffix(".old")
        self.database.rename(old)
        with sqlite3.connect(self.database) as replacement:
            self.db.backup(replacement)
        with self.assertRaisesRegex(ValueError, "database changed"):
            self.step()

    def test_single_pass_retry_returns_failure_without_reinitializing(self):
        config_path = self.home / "session-config.json"
        sender.write_json(config_path, {**self.config, "state_dir": str(self.worker_state)})
        self.put()
        self.lose_ack = True
        args = ["sync", "--config", str(config_path), "--service-context", str(self.database), "--node-id", "jetson-b"]
        with patch.object(sys, "argv", args), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as failed:
                sender.main()
        self.assertEqual(failed.exception.code, 1)
        self.assertTrue((self.worker_state / self.scope["session_id"] / "pending").exists())

    def test_session_table_identity_and_limit_fail_closed(self):
        with self.db:
            self.db.execute("UPDATE sessions SET identity='{}'")
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            self.step()
        with self.db:
            self.db.execute("DELETE FROM sessions")
            self.db.executemany("INSERT INTO sessions(session_id,identity) VALUES (?,?)", [(str(i), "{}") for i in range(65)])
        with self.assertRaisesRegex(ValueError, "64 sessions"):
            self.step()

    def test_drained_closed_sessions_bypass_64_limit_while_pending_stays_active(self):
        # 65개 종료 세션을 순서대로 송신·완료하면 완료 표식으로 건너뛰어 64개 상한에 걸리지 않는다.
        self.context.end()
        self.assertEqual(self.step()["sessions"][0]["status"], "idle")
        for index in range(1, 66):
            sid = f"00000000-0000-4000-8000-{index:012d}"
            self.scope["session_id"] = sid
            self.context.begin({**self.identity, "session_id": sid})
            self.put(f"ev-{index}")
            self.assertEqual([o["status"] for o in self.step()["sessions"]], ["stored"])
            self.context.end()
            self.assertEqual([o["status"] for o in self.step()["sessions"]], ["idle"])
            self.assertTrue((self.worker_state / sid / "session-drained.json").is_file())
        final = self.step()
        self.assertEqual(final["skipped_drained"], 66)
        self.assertEqual(final["sessions"], [])

    def test_new_receipt_precedes_history_and_restarts_without_loss(self):
        # 최근 512행 우선 탐색 후 다음 회차에 과거 순회로 복귀해 지연·과거 승인까지 유실 없이 회수하는지 검증한다.
        self.put("late", state="pending")
        self.put("history")
        with self.db:
            self.db.executemany(
                "INSERT INTO node_outbox(event_id,body,sha256) VALUES (?,?,?)",
                [(f"waiting-{i}", "{}", "x") for i in range(4096)],
            )
        self.put("recent")
        folder = self.worker_state / self.scope["session_id"]
        self.lose_ack = True
        self.assertEqual(self.step()["status"], "retry_required")
        pending = folder / "pending"
        self.assertEqual(json.loads((pending / "detections.jsonl").read_bytes())["product_receipt"]["event_id"], "recent")
        batch = sender.read_json(pending / "manifest.json")["batch_id"]
        self.context.end()
        self.lose_ack = False

        def closeout():
            return sender.sync_sessions(self.config, self.worker_state, self.database, "jetson-b", closed_service=True)

        self.assertEqual(closeout()["sessions"][0]["batch_id"], batch)
        self.put("newer")
        self.assertEqual(closeout()["sessions"][0]["status"], "stored")
        with sqlite3.connect(folder / "archived.sqlite3") as ledger:
            self.assertEqual({r[0] for r in ledger.execute("SELECT event_id FROM storage_acks")}, {"recent", "history"})
        with self.db:
            self.db.execute("UPDATE node_outbox SET state='committed' WHERE event_id='late'")
        for _ in range(15):
            closeout()
        with sqlite3.connect(folder / "archived.sqlite3") as ledger:
            self.assertEqual(
                {r[0] for r in ledger.execute("SELECT event_id FROM storage_acks")},
                {"recent", "history", "late", "newer"},
            )
        self.assertEqual(self.uploads, 4)
        self.assertFalse(closeout()["ledger_verified"])

    def test_end_of_history_does_not_mark_late_acceptance_drained(self):
        # 순회 위치 뒤의 늦은 승인 사건이 남아 있으면 session-drained.json으로 조기 마감하지 않는다.
        self.put("late", state="pending")
        self.put("observed", decision="observed", kind="observation")
        self.step()
        folder = self.worker_state / self.scope["session_id"]
        cursor = sender.read_json(folder / "cursor.json")
        cursor["detections"].update(after_rowid=1, sweep_end=2)
        sender.write_json(folder / "cursor.json", cursor)
        self.context.end()
        with self.db:
            self.db.execute("UPDATE node_outbox SET state='committed' WHERE event_id='late'")
        self.assertEqual(self.step()["sessions"][0]["status"], "waiting_for_storage_receipt")
        self.assertFalse((folder / "session-drained.json").exists())
        self.assertEqual(self.step()["sessions"][0]["status"], "stored")
        self.assertEqual(self.step()["sessions"][0]["status"], "idle")
        self.assertTrue((folder / "session-drained.json").is_file())

    def test_direct_outbox_prioritizes_recent_pending_and_returns_to_history(self):
        # direct_outbox 모드에서 대량 과거 적체 뒤에 들어온 활성 pending 사건을 1회차에 먼저 저장하고 2회차에 과거를 회수한다.
        act_id = "00000000-0000-4000-8000-0000000000aa"
        self.context.activate(
            self.scope["session_id"],
            {"command_id": "act-direct-1", "expected_activation_id": None, "activation_id": act_id},
        )
        observation = self.context.capture(self.scope["session_id"])
        queued = self.context.enqueue({"kind": "observation", "edge": observation["edge"], "event": {
            "event_id": observation["event_id"], "camera_id": self.scope["camera_id"], "frames_inferred": 10,
        }})
        self.context.confirm({**queued, "stored": True, "decision": "observed", "reason": "preparation_sample",
                              "direct_owner": {**self.identity, "activation_id": act_id}})
        old_cap = self.context.capture(self.scope["session_id"])
        self.context.enqueue({
            "kind": "event",
            "event": {"event_id": old_cap["event_id"], "camera_id": self.scope["camera_id"], "label": "person"},
            "edge": old_cap["edge"],
        })
        with self.db:
            self.db.executemany(
                "INSERT INTO node_outbox(event_id,body,sha256,state) VALUES (?,?,?,?)",
                [(f"obs-filler-{i}", json.dumps({"kind": "observation"}), "x", "rejected") for i in range(4096)],
            )
        recent_cap = self.context.capture(self.scope["session_id"])
        self.context.enqueue({
            "kind": "event",
            "event": {"event_id": recent_cap["event_id"], "camera_id": self.scope["camera_id"], "label": "helmet"},
            "edge": recent_cap["edge"],
        })
        direct_cfg = {**self.config, "direct_outbox": True}
        folder = self.worker_state / self.scope["session_id"]

        first = self.step(direct_cfg)
        self.assertEqual(first["sessions"][0]["status"], "stored")
        with sqlite3.connect(folder / "archived.sqlite3") as ledger:
            self.assertEqual({r[0] for r in ledger.execute("SELECT event_id FROM storage_acks")}, {recent_cap["event_id"]})
        self.assertTrue(sender.read_json(folder / "cursor.json")["detections"].get("history_due"))

        # 2회차는 history_due로 과거 순회로 복귀해 old_cap을 회수·확정한다.
        second = self.step(direct_cfg)
        self.assertEqual(second["sessions"][0]["status"], "stored")
        with sqlite3.connect(folder / "archived.sqlite3") as ledger:
            self.assertEqual(
                {r[0] for r in ledger.execute("SELECT event_id FROM storage_acks")},
                {recent_cap["event_id"], old_cap["event_id"]},
            )
        states = dict(self.db.execute("SELECT event_id, state FROM node_outbox WHERE event_id IN (?,?)",
                                      (old_cap["event_id"], recent_cap["event_id"])))
        self.assertEqual(states, {old_cap["event_id"]: "committed", recent_cap["event_id"]: "committed"})

    def test_aborted_local_activation_never_reaches_minipc_archive(self):
        # 현장 epoch 128은 로컬 활성화 뒤 중앙 승격이 거절됐다. 닫힌 후보도 직송 대상으로 승격하지 않는다.
        session = self.scope["session_id"]
        self.context.activate(session, {
            "command_id": "candidate-activate", "expected_activation_id": None,
            "activation_id": "00000000-0000-4000-8000-0000000000aa",
        })
        stamp = self.context.capture(session)
        self.context.enqueue({"kind": "event", "edge": stamp["edge"], "event": {
            "event_id": stamp["event_id"], "camera_id": self.scope["camera_id"], "label": "helmet",
        }})
        config = {**self.config, "direct_outbox": True}
        self.assertEqual(self.step(config)["sessions"][0]["status"], "idle")
        self.context.end()
        closed = sender.sync_sessions(config, self.worker_state, self.database, "jetson-b", closed_service=True)
        self.assertEqual(self.uploads, 0)
        self.assertTrue(self.context.is_pending(stamp["event_id"]))
        self.assertFalse(closed["ledger_verified"])

    def test_legacy_pending_batch_requires_owner_proof_before_new_upload(self):
        # 구버전이 만든 전송 묶음은 재시작 직후에도 소유권 증거 없이 신규 업로드되지 않는다.
        session = self.scope["session_id"]
        token = "00000000-0000-4000-8000-0000000000aa"
        self.context.activate(session, {"command_id": "candidate", "expected_activation_id": None,
                                        "activation_id": token})
        stamp = self.context.capture(session)
        self.context.enqueue({"kind": "event", "edge": stamp["edge"], "event": {
            "event_id": stamp["event_id"], "camera_id": self.scope["camera_id"], "label": "person",
        }})
        config = {**self.config, "direct_outbox": True}
        # 수집 시점만 옛 송신기의 로컬 활성화 판정으로 모의한다.
        with patch.object(sender, "direct_owner_boundary", return_value=(token, 0)), \
                patch.object(sender.Remote, "receiver", side_effect=TimeoutError):
            self.assertEqual(self.step(config)["sessions"][0]["stage"], "Status")
        folder = self.worker_state / session / "pending"
        before = (folder / "manifest.json").read_bytes()
        held = self.step(config)["sessions"][0]
        self.assertEqual(held["status"], "held_for_owner_boundary")
        self.assertEqual((folder.parent / ("review-pending-" + held["batch_id"]) / "manifest.json").read_bytes(), before)
        self.assertFalse(folder.exists())
        self.assertTrue(self.context.is_pending(stamp["event_id"]))
        self.assertEqual(self.uploads, 0)


if __name__ == "__main__":
    unittest.main()
