"""송신 프로세스가 서비스 수명주기를 따르고 종료 실패 때도 회수되는지 확인한다."""
import json
import signal
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from runners import run_edge_orchestration as runner
from src.services import edge_service
from src.services.edge_result_transport import EdgeResultRelay


class SenderLifecycleTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name)
        credentials = self.home / "roles.json"
        credentials.write_text(json.dumps({"control_token": "c" * 32, "reader_token": "r" * 32}))
        credentials.chmod(0o600)
        self.config = self.home / "storage.json"
        self.config.write_text('{}')
        self.config.chmod(0o600)
        self.args = runner.build_parser().parse_args([
            "service", "--node-id", "jetson-a", "--manifest", "unused.json",
            "--state-dir", str(self.home / "service"), "--credentials", str(credentials),
            "--enable-results", "--minipc-storage", str(self.config)])
        self.owned, self.server, self.child = MagicMock(), MagicMock(), MagicMock()
        self.owned.boot_id = "fixture"
        self.owned.result_context.path = self.home / "results-context.sqlite3"
        self.server.__enter__.return_value = self.server
        self.server.server_port = 12345
        self.child.pid = 8765
        self.child.poll.return_value = None
        self.stop = threading.Event()
        self.server.handle_request.side_effect = self.stop.set
        for target, name, value in (
            (edge_service, "ServiceManifest", MagicMock()),
            (edge_service, "EdgeServiceSupervisor", MagicMock(return_value=self.owned)),
            (edge_service, "create_service_server", MagicMock(return_value=self.server)),
            (runner.subprocess, "Popen", MagicMock(return_value=self.child)),
            (runner.os, "killpg", MagicMock()),
        ):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_start_and_stop_own_group_with_explicit_context(self):
        runner.run_service(self.args, self.stop)
        command = runner.subprocess.Popen.call_args.args[0]
        self.assertEqual(command[command.index("--service-context") + 1], str(self.owned.result_context.path))
        self.assertIn("--watch", command)
        self.assertTrue(runner.subprocess.Popen.call_args.kwargs["start_new_session"])
        runner.os.killpg.assert_called_once_with(8765, signal.SIGTERM)
        self.child.wait.assert_called_once_with(timeout=5)
        self.owned.close.assert_called_once_with()

    def test_transport_close_failure_still_closes_supervisor_and_sender(self):
        relay = MagicMock()
        relay.close.side_effect = RuntimeError("relay close failed")
        self.args.result_transport = self.config
        with patch.object(EdgeResultRelay, "from_file", return_value=relay):
            with self.assertRaisesRegex(RuntimeError, "relay close failed"):
                runner.run_service(self.args, self.stop)
        self.owned.close.assert_called_once_with()
        runner.os.killpg.assert_called_once_with(8765, signal.SIGTERM)

    def test_stalled_sender_is_killed_with_bounded_wait(self):
        self.child.wait.side_effect = [subprocess.TimeoutExpired("sender", 5), 0]
        runner.run_service(self.args, self.stop)
        self.assertEqual([c.args for c in runner.os.killpg.call_args_list],
                         [(8765, signal.SIGTERM), (8765, signal.SIGKILL)])

    def test_sender_exit_is_not_reported_as_running(self):
        self.child.poll.return_value = 1
        with self.assertRaisesRegex(RuntimeError, "sender exited"):
            runner.run_service(self.args, self.stop)
        self.owned.close.assert_called_once_with()
        runner.os.killpg.assert_called_once()

    def test_capture_required_and_existing_default_unchanged(self):
        self.args.enable_results = False
        with self.assertRaises(ValueError):
            runner.run_service(self.args, self.stop)
        runner.subprocess.Popen.assert_not_called()
        self.args.enable_results = True
        self.args.minipc_storage = None
        runner.run_service(self.args, self.stop)
        runner.subprocess.Popen.assert_not_called()
        self.owned.close.assert_called_once_with()
