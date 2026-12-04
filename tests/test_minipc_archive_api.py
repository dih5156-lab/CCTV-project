"""임시 archive만 사용해 조회의 원문 보존·부분 자료·변조 거부를 확인한다."""

import base64
import contextlib
import fcntl
import hashlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from wsgiref.util import setup_testing_defaults
from wsgiref.validate import validator

DEPLOY = Path(__file__).parents[1] / "deploy/minipc-storage"
sys.path.insert(0, str(DEPLOY))
SPEC = importlib.util.spec_from_file_location("archive_api", DEPLOY / "archive_api.py")
api = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(api)
sys.path.remove(str(DEPLOY))


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.home = Path(self.temp.name)
        self.root = self.home / "CCTV-Data"
        home = patch.object(api.receive.Path, "home", return_value=self.home)
        home.start()
        self.addCleanup(home.stop)
        self.batch = "a" * 32
        self.event = {"camera_id": "camera_1", "event_id": "person-1", "type": "person",
                      "object_id": 2**64 - 1, "timestamp": None}
        self.store()

    def store(self, image=None, suffix=".jpg", origin=None):
        data = json.dumps(self.event).encode() + b"\n"
        files = {"detections.jsonl": data}
        references = {}
        if image is not None:
            name = "images/" + hashlib.sha256(image).hexdigest() + suffix
            files[name] = image
            references[self.event["image_path"]] = name
        self.manifest = {"version": 1, "batch_id": self.batch, "image_references": references,
                         "files": [{"path": k, "bytes": len(v), "sha256": hashlib.sha256(v).hexdigest()} for k, v in files.items()]}
        if origin:
            self.manifest["camera_origin"] = {"origin_id": origin, "camera_id": "camera_1"}
        raw = json.dumps(self.manifest).encode()
        digest = hashlib.sha256(raw).hexdigest()
        api.receive.receive("Status", self.batch, digest, self.root)
        incoming = self.root / ".incoming" / self.batch
        (incoming / "manifest.json").write_bytes(raw)
        for name, value in files.items():
            (incoming / name).parent.mkdir(exist_ok=True)
            (incoming / name).write_bytes(value)
        self.receipt = api.receive.receive("Commit", self.batch, digest, self.root)
        self.directory = self.root / self.receipt["relative_path"]

    def items(self):
        reader = api.Reader(self.root)
        with reader.locked():
            receipts, truncated = reader.recent()
            self.assertFalse(truncated)
            return [item for receipt in receipts for item in api.batch_items(receipt, *reader.batch(receipt))]

    def test_incidents_keep_original_and_conflicts_separate_from_rules(self):
        detection = self.event.copy()
        for i, (role, origin, confidence) in enumerate([
            ("rule", "pole-a", .7), ("detection", "pole-a", .7), ("detection", "pole-a", .7),
            ("detection", "pole-a", .8), ("detection", "pole-b", .7), ("rule", "pole-b", .7),
            ("rule", None, .7), ("rule", None, .7), ("rule", "pole-c", .7),
        ], 1):
            event = {**detection, "confidence": confidence}
            self.event = ({"payload": {"kind": "event", "edge": {"node_id": "jetson-c", "camera_id": "camera_1"},
                                       "event": event}} if role == "detection" else
                          {"payload": {"topic": "cctv/rules/intrusion/filtered", "event": event}})
            self.batch = f"{i:032x}"
            self.store(origin=origin)
        status, _, page = self.request(query="view=incidents&camera_id=camera_1")
        self.assertEqual(status, 200)
        self.assertEqual(page["total"], 6)
        poles = {item["origin_id"]: item for item in page["items"] if item["origin_id"]}
        for origin, count, conflict in (("pole-a", 4, True), ("pole-b", 2, False)):
            item = poles[origin]
            self.assertEqual((item["record_kind"], item["processing_node"]), ("detection", "jetson-c"))
            self.assertEqual(item["incident"]["record_count"], count)
            self.assertEqual(item["incident"]["conflict"], conflict)
            self.assertEqual(item["incident"]["rules"], ["intrusion_confidence_filter"])
            for ref in item["incident"]["related"]:
                code, _, detail = self.request(path=api.PREFIX + "/" + ref["record_id"])
                self.assertEqual((code, detail["data"]["origin_id"]), (200, origin))
        self.assertEqual(poles["pole-c"]["record_kind"], "rule_result")
        self.assertEqual(self.request(query="history=1")[2]["total"], 10)

    def test_projection_preserves_uint64_missing_time_and_no_writes(self):
        before = {str(p): (p.read_bytes(), p.stat().st_mtime_ns) for p in self.root.rglob("*") if p.is_file()}
        item = self.items()[0]
        self.assertEqual(item["object_id"], str(2**64 - 1))
        self.assertIsNone(item["occurred_at"])
        self.assertEqual(item["delivery_status"], "unknown")
        self.assertEqual(item["record_id"], self.batch + ":1")
        self.assertEqual(before, {str(p): (p.read_bytes(), p.stat().st_mtime_ns) for p in self.root.rglob("*") if p.is_file()})

    def test_product_envelope_keeps_event_identity_and_missing_occurred_time(self):
        envelope = {"kind": "event", "event": self.event,
                    "edge": {"camera_id": "camera_1", "node_id": "jetson-b",
                             "captured_at": "2026-11-11T07:00:00Z"}}
        raw = json.dumps(envelope)
        contents = {"detections.jsonl": raw.encode() + b"\n"}
        for entry in (envelope, {"payload": envelope, "receivedAt": "2026-11-11T07:00:01Z"}):
            with self.subTest(wrapped="payload" in entry):
                item = api.event_item(entry, 1, self.receipt, self.manifest, contents)
                self.assertEqual(item["event_id"], "person-1")
                self.assertEqual(item["camera_id"], "camera_1")
                self.assertEqual(item["event_type"], "person")
                self.assertEqual(item["object_id"], str(2**64 - 1))
                self.assertIsNone(item["occurred_at"])
                self.assertEqual(item["delivery_status"], "unknown")
                self.assertEqual(item["received_at"], api.iso_time(entry.get("receivedAt")))
        self.assertEqual(json.dumps(envelope), raw)

    def test_product_envelope_conflict_or_observation_is_not_a_detection_event(self):
        valid = {"kind": "event", "event": self.event, "edge": {"camera_id": "camera_1"}}
        invalid = [
            {**valid, "kind": "observation"},
            {**valid, "edge": {"camera_id": "camera_2"}},
            {**valid, "edge": None},
            {**valid, "event": {}},
            {**valid, "event": {**self.event, "event_id": None}},
        ]
        for entry in invalid:
            with self.subTest(entry=entry), self.assertRaises(api.APIError):
                api.event_item(entry, 1, self.receipt, self.manifest, {"detections.jsonl": b"{}\n"})

    def test_preparing_is_not_visible(self):
        index = self.root / ".receipts" / (self.batch + ".json")
        index.write_text(json.dumps({**self.receipt, "status": "preparing"}))
        self.assertEqual(self.items(), [])

    def test_tampered_file_and_receipt_rejected(self):
        for name in ("detections.jsonl", "receipt.json", "manifest.json"):
            path = self.directory / name
            data = path.read_bytes()
            path.write_bytes(b"{}")
            with self.subTest(name=name), self.assertRaises(api.APIError):
                self.items()
            path.write_bytes(data)

    def test_symlink_hardlink_and_fifo_rejected(self):
        path = self.directory / "detections.jsonl"
        original = path.read_bytes()
        outside = self.home / "outside"
        outside.write_bytes(original)
        for kind in ("symlink", "hardlink", "fifo"):
            path.unlink()
            if kind == "symlink":
                path.symlink_to(outside)
            elif kind == "hardlink":
                os.link(outside, path)
            else:
                os.mkfifo(path)
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                self.items()

    def test_budget_fails_instead_of_partial_success(self):
        with patch.object(api, "MAX_QUERY_BYTES", 10), self.assertRaises(api.APIError) as error:
            self.items()
        self.assertEqual(error.exception.code, "QUERY_BUDGET_EXCEEDED")

    def test_image_reference_uses_manifest_not_original_path(self):
        self.batch = "b" * 32
        self.event["image_path"] = "/app/private/person.jpg"
        self.store(b"\xff\xd8\xfftest\xff\xd9")
        item = self.items()[0]
        self.assertEqual(len(item["images"]), 1)
        self.assertNotIn("/app/private", json.dumps(item))

    def test_event_values_and_json_keys_fail_closed(self):
        for value in (True, 1.5, -1, 2**64, "not-an-id"):
            self.event["object_id"] = value
            with self.subTest(value=value), self.assertRaises(api.APIError):
                api.event_item(self.event, 1, self.receipt, self.manifest, {"detections.jsonl": b"{}\n"})
        for raw in (b'{"x":1,"x":2}', b'{"x":NaN}'):
            with self.assertRaises(ValueError):
                api.parse_json(raw)

    def test_timestamp_does_not_invent_timezone(self):
        self.assertIsNone(api.iso_time("2026-11-05T13:00:00"))
        self.assertIsNone(api.iso_time(True))
        self.assertIsNone(api.iso_time(float("inf")))
        self.assertEqual(api.iso_time(0), "1970-01-01T00:00:00+00:00")
        self.assertEqual(api.iso_time("2026-11-05T13:00:00+09:00"), "2026-11-05T13:00:00+09:00")

    def request(self, path=None, query="", method="GET", auth=None, console=False):
        console_file = Path(__file__).parents[1] / "deploy/minipc-storage/public-demo.html" if console else None
        app = api.ArchiveAPI(self.root, "t" * 32, console_file)
        response = []
        body = b"".join(app({"REQUEST_METHOD": method, "PATH_INFO": path or api.PREFIX,
                             "QUERY_STRING": query, "HTTP_AUTHORIZATION": auth if auth is not None else "Bearer " + "t" * 32},
                            lambda status, headers: response.append((status, dict(headers)))))
        status, headers = response[0]
        return int(status.split()[0]), headers, json.loads(body) if headers["Content-Type"] == "application/json" else body

    def test_authenticated_list_detail_filter_and_pagination(self):
        status, headers, body = self.request()
        self.assertEqual(status, 200)
        self.assertEqual(body["total"], 1)
        self.assertNotIn("source_timestamp", body["items"][0])
        self.assertEqual(headers["Cache-Control"], "private, no-store")
        status, _, body = self.request(api.PREFIX + "/" + self.batch + ":1")
        self.assertEqual(status, 200)
        self.assertEqual(body["data"]["source_file_sha256"], self.manifest["files"][0]["sha256"])
        for query in ("camera_id=other", "event_type=fall_detected", "offset=1&limit=1"):
            self.assertEqual(self.request(query=query)[2]["items"], [])

    def test_period_search_outside_recent_batches_and_refresh(self):
        old = self.batch
        day = self.receipt["stored_at"][:10]
        query = f"camera_id=camera_1&stored_from={day}&stored_to={day}"
        self.assertEqual(self.request(query=query)[2]["total"], 1)
        self.event["camera_id"] = "camera_2"
        for number in range(101):
            self.batch = f"{number:032x}"
            self.store()
        self.assertEqual(self.request(query="camera_id=camera_1")[2]["total"], 0)
        status, _, page = self.request(query=query)
        self.assertEqual((status, page["total"], page["items"][0]["record_id"]), (200, 1, old + ":1"))
        self.assertEqual(self.request(api.PREFIX + "/" + old + ":1")[2]["data"]["event_id"], "person-1")
        self.assertEqual(self.request(query="history=1&camera_id=camera_2")[2]["total"], 101)
        self.assertEqual(self.request(query="stored_to=2000-01-01")[2]["total"], 0)
        self.assertEqual(self.request(query="stored_to=2026-02-30")[0], 400)
        self.assertEqual(self.request(query="stored_from=2026-01-02&stored_to=2026-01-01")[0], 400)

    def test_auth_before_filesystem_and_method_rejection(self):
        with patch.object(api.Reader, "locked", side_effect=AssertionError("read before auth")):
            for auth in ("", "Bearer wrong", "Bearer " + "x" * 1000, "Bearer 한글"):
                self.assertEqual(self.request(auth=auth)[0], 401)
            for method in ("POST", "PUT", "DELETE", "HEAD"):
                self.assertEqual(self.request(method=method)[0], 405)

    def test_invalid_query_and_path_inputs(self):
        for query in ("limit=0", "limit=101", "offset=-1", "offset=1001", "limit=true", "limit=1&limit=2",
                      "unknown=x", "camera_id=", "camera_id=%00", "x=1&x=2&x=3&x=4&x=5"):
            with self.subTest(query=query):
                self.assertEqual(self.request(query=query)[0], 400)
        for suffix in ("../etc/passwd", self.batch + ":0", self.batch + ":1/images/../../secret"):
            self.assertEqual(self.request(api.PREFIX + "/" + suffix)[0], 400)

    def test_missing_record_unknown_route_and_missing_archive(self):
        self.assertEqual(self.request(api.PREFIX + "/" + "f" * 32 + ":1")[0], 404)
        self.assertEqual(self.request(api.PREFIX + "/" + self.batch + ":2")[0], 404)
        self.assertEqual(self.request("/other")[0], 404)
        (self.directory / "detections.jsonl").unlink()
        self.assertEqual(self.request()[0], 409)

    def test_errors_do_not_expose_paths_or_tracebacks(self):
        with patch.object(api.Reader, "recent", side_effect=PermissionError("/private/password")):
            status, _, body = self.request()
            self.assertEqual(status, 503)
            self.assertNotIn("private", json.dumps(body))
        with patch.object(api.Reader, "recent", side_effect=RuntimeError("secret")):
            self.assertEqual(self.request()[2]["error"]["code"], "INTERNAL_ERROR")

    def test_short_write_lock_allows_same_query_to_finish(self):
        with (self.root / ".archive.lock").open("rb") as writer:
            fcntl.flock(writer, fcntl.LOCK_EX | fcntl.LOCK_NB)
            # 첫 충돌 뒤 저장 완료를 재현해 같은 요청이 다시 잠금을 얻는지 확인한다.
            with patch.object(api.time, "sleep", side_effect=lambda _: fcntl.flock(writer, fcntl.LOCK_UN)) as wait:
                self.assertEqual(self.request()[0], 200)
            wait.assert_called_once()

    def test_busy_writer_returns_503_and_releases_reader_lock(self):
        with (self.root / ".archive.lock").open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assertEqual(self.request()[0], 503)
        self.assertEqual(self.request()[0], 200)
        with (self.root / ".archive.lock").open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_image_bytes_auth_scope_signature_and_headers(self):
        self.batch = "b" * 32
        self.event["image_path"] = "/private/image.jpg"
        data = b"\xff\xd8\xfffixture\xff\xd9"
        self.store(data)
        image_path = self.request()[2]["items"][0]["images"][0]["url"]
        status, headers, body = self.request(image_path)
        self.assertEqual((status, body), (200, data))
        self.assertEqual(headers["X-Content-Type-Options"], "nosniff")
        self.assertEqual(self.request(image_path, auth="")[0], 401)
        self.assertEqual(self.request(image_path.replace("b" * 32, "a" * 32))[0], 404)
        self.batch = "c" * 32
        self.store(b"<html>not jpeg</html>")
        url = self.request()[2]["items"][0]["images"][0]["url"]
        self.assertEqual(self.request(url)[0], 409)

    def test_nested_alert_and_canonical_payload_preserve_mapping(self):
        self.batch = "b" * 32
        self.event = {"receivedAt": "2026-11-05T12:00:01+09:00", "payload": {"topic": "events", "event": {
            "event_id": "original", "device": {"camera_id": "camera_2"}, "event": {"event_type": "person"},
            "occurred_at": "2026-11-05T12:00:00+09:00", "raw": {"object_id": "9007199254740993"}}}}
        self.store()
        item = self.request()[2]["items"][0]
        self.assertEqual((item["event_id"], item["camera_id"], item["event_type"]), ("original", "camera_2", "person"))
        self.assertEqual(item["object_id"], "9007199254740993")
        self.assertNotEqual(item["occurred_at"], item["received_at"])

    def test_duplicate_event_id_batches_are_distinct_records(self):
        self.batch = "b" * 32
        self.store()
        items = self.request()[2]["items"]
        self.assertEqual(len(items), 2)
        self.assertEqual(items[0]["event_id"], items[1]["event_id"])
        self.assertNotEqual(items[0]["record_id"], items[1]["record_id"])

    def test_scan_row_and_response_budgets(self):
        with patch.object(api, "MAX_INDEX_ENTRIES", 0):
            self.assertEqual(self.request()[2]["error"]["code"], "QUERY_BUDGET_EXCEEDED")
        with patch.object(api, "MAX_ROWS", 0):
            self.assertEqual(self.request()[0], 503)
        with patch.object(api.ArchiveAPI, "query", return_value=({"huge": "x" * (api.receive.MAX_BATCH + 1)}, "application/json")):
            self.assertEqual(self.request()[0], 503)

    def test_camera_conflict_rejected(self):
        self.event["device"] = {"camera_id": "camera_other"}
        with self.assertRaises(api.APIError):
            api.event_item(self.event, 1, self.receipt, self.manifest, {"detections.jsonl": b"{}\n"})

    def test_no_default_token_or_relative_root(self):
        for token in ("", "short", "x" * 257, "\n" * 32):
            with self.assertRaises(ValueError):
                api.ArchiveAPI(self.root, token)
        with self.assertRaises(ValueError):
            api.ArchiveAPI(Path("relative"), "t" * 32)

    def test_wsgi_protocol_and_json_content_length(self):
        environ = {}
        setup_testing_defaults(environ)
        environ.update(PATH_INFO=api.PREFIX, QUERY_STRING="", HTTP_AUTHORIZATION="Bearer " + "t" * 32)
        environ["wsgi.input"] = io.BytesIO()
        response = []
        result = validator(api.ArchiveAPI(self.root, "t" * 32))(environ, lambda status, headers: response.append((status, dict(headers))))
        try:
            body = b"".join(result)
        finally:
            result.close()
        self.assertEqual(response[0][0], "200 OK")
        self.assertEqual(int(response[0][1]["Content-Length"]), len(body))
        self.assertEqual(json.loads(body)["items"][0]["event_id"], "person-1")

    def test_malformed_jsonl_and_missing_image_mapping_do_not_disappear(self):
        receipt, manifest = self.receipt, self.manifest
        for data in (b'{"broken":}\n', b'[]\n', b'{}', b'\n'):
            with self.subTest(data=data), self.assertRaises((ValueError, api.APIError)):
                list(api.batch_items(receipt, manifest, {"detections.jsonl": data}))
        self.event["image_path"] = "/private/not-transferred.jpg"
        with self.assertRaises(api.APIError):
            api.event_item(self.event, 1, receipt, manifest, {"detections.jsonl": b"{}\n"})

    def test_recent_scope_is_bounded_and_ties_have_stable_order(self):
        directory = self.root / ".receipts"
        for number in range(101):
            (directory / (f"{number:032x}" + ".json")).write_bytes(b"{}")
        reader = api.Reader(self.root)
        with patch.object(reader, "receipt", side_effect=lambda batch: {**self.receipt, "batch_id": batch}):
            receipts, truncated = reader.recent()
        self.assertTrue(truncated)
        self.assertEqual(len(receipts), 100)
        self.assertEqual(receipts[0]["batch_id"], "0" * 32)
        self.assertEqual(receipts[-1]["batch_id"], f"{99:032x}")

    def test_deep_image_metadata_has_bounded_traversal(self):
        value = {}
        for _ in range(66):
            value = {"nested": value}
        with self.assertRaises(api.APIError):
            list(api.image_references(value))

    def test_png_signature_and_missing_root(self):
        with patch.object(api.ArchiveAPI, "query", side_effect=FileNotFoundError("private")):
            self.assertEqual(self.request()[0], 503)
        self.batch = "b" * 32
        self.event["image_path"] = "/private/image.png"
        # MIME와 확장자 불일치는 JPEG로 오인해 제공하지 않는다.
        self.store(b"\x89PNG\r\n\x1a\nfixture")
        url = self.request()[2]["items"][0]["images"][0]["url"]
        self.assertEqual(self.request(url)[0], 409)
        self.batch = "c" * 32
        data = b"\x89PNG\r\n\x1a\nfixture"
        self.store(data, suffix=".png")
        url = self.request()[2]["items"][0]["images"][0]["url"]
        status, headers, body = self.request(url)
        self.assertEqual((status, headers["Content-Type"], body), (200, "image/png", data))

    def test_cli_loopback_only_and_token_permissions(self):
        token = self.home / "token"
        token.write_text("t" * 32)
        token.chmod(0o600)
        args = ["archive_api.py", "--root", str(self.root), "--token-file", str(token)]
        with patch.object(sys, "argv", args), patch.object(api, "make_server") as server:
            api.main()
            self.assertEqual(server.call_args.args[:2], ("127.0.0.1", 8088))
            server.return_value.__enter__.return_value.serve_forever.assert_called_once()
        token.chmod(0o644)
        with patch.object(sys, "argv", args), patch.object(api, "make_server") as server, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                api.main()
            server.assert_not_called()

    def test_cli_env_file_supports_private_env_and_never_leaks_token_to_static_shell(self):
        secret = "e" * 32
        env_file = self.home / "archive.env"
        env_file.write_text(
            f"# private server env\nARCHIVE_ROOT={self.root}\nARCHIVE_TOKEN='{secret}'\nARCHIVE_PORT=18088\n"
        )
        env_file.chmod(0o600)
        with patch.object(sys, "argv", ["archive_api.py", "--env-file", str(env_file)]), patch.object(api, "make_server") as server:
            api.main()
            self.assertEqual(server.call_args.args[:2], ("127.0.0.1", 18088))
            built_app = server.call_args.args[2]
        response = []
        shell = b"".join(built_app({"REQUEST_METHOD": "GET", "PATH_INFO": "/archive", "QUERY_STRING": ""},
                                   lambda status, headers: response.append((status, dict(headers)))))
        self.assertEqual(response[0][0], "200 OK")
        self.assertNotIn(secret.encode(), shell)

        token_file = self.home / "reader.token"
        token_file.write_text("r" * 32 + "\n")
        token_file.chmod(0o600)
        env_file.write_text(f"ARCHIVE_ROOT={self.root}\nARCHIVE_TOKEN_FILE={token_file}\nARCHIVE_PORT=18088\n")
        with patch.object(sys, "argv", ["archive_api.py", "--env-file", str(env_file), "--port", "18089"]), patch.object(api, "make_server") as server:
            api.main()
            self.assertEqual(server.call_args.args[:2], ("127.0.0.1", 18089))

        for bad_content in (
            f"ARCHIVE_ROOT={self.root}\nARCHIVE_TOKEN={secret}\nARCHIVE_TOKEN_FILE={token_file}\n",
            f"ARCHIVE_ROOT={self.root}\nARCHIVE_TOKEN=${{SECRET}}\n",
            f"ARCHIVE_ROOT={self.root}\nUNKNOWN_KEY=1\n",
            f"ARCHIVE_ROOT={self.root}\nARCHIVE_ROOT={self.root}\nARCHIVE_TOKEN={secret}\n",
        ):
            env_file.write_text(bad_content)
            with self.subTest(bad_content=bad_content), patch.object(sys, "argv", ["archive_api.py", "--env-file", str(env_file)]), patch.object(api, "make_server") as server, contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    api.main()
                server.assert_not_called()

        env_file.write_text(f"ARCHIVE_ROOT={self.root}\nARCHIVE_TOKEN={secret}\n")
        env_file.chmod(0o644)
        with patch.object(sys, "argv", ["archive_api.py", "--env-file", str(env_file)]), patch.object(api, "make_server") as server, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                api.main()
            server.assert_not_called()

    def test_idle_request_timeout_closes_without_dispatch(self):
        handler = object.__new__(api.LocalHandler)
        with patch.object(handler, "rfile", create=True) as stream:
            stream.readline.side_effect = TimeoutError("idle connection")
            handler.handle()
            stream.readline.assert_called_once_with(65537)

    def test_request_read_other_errors_are_not_hidden(self):
        handler = object.__new__(api.LocalHandler)
        with patch.object(handler, "rfile", create=True) as stream:
            stream.readline.side_effect = RuntimeError("unexpected reader failure")
            with self.assertRaisesRegex(RuntimeError, "unexpected reader failure"):
                handler.handle()

    def test_public_static_shell_never_reads_archive_and_api_stays_private(self):
        with patch.object(api.Reader, "locked", side_effect=AssertionError("static read archive")):
            for path, kind in (("/archive", "text/html"), ("/archive.js", "text/javascript"), ("/archive.css", "text/css")):
                status, headers, body = self.request(path, auth="")
                self.assertEqual(status, 200)
                self.assertTrue(headers["Content-Type"].startswith(kind))
                self.assertGreater(len(body), 0)
                self.assertIn("frame-ancestors 'none'", headers["Content-Security-Policy"])
                self.assertEqual(headers["Referrer-Policy"], "no-referrer")
            self.assertEqual(self.request(auth="")[0], 401)
            self.assertEqual(self.request("/archive.js/../receive.py", auth="")[0], 401)

    def test_static_get_only_and_no_secret_in_shell(self):
        self.assertEqual(self.request("/archive", method="POST")[0], 405)
        body = self.request("/archive", auth="")[2].decode()
        self.assertIn('type="password"', body)
        self.assertNotIn("t" * 32, body)
        self.assertNotIn(str(self.root), body)

    def test_console_is_opt_in_and_does_not_read_storage(self):
        self.assertEqual(self.request("/console")[0], 404)
        with patch.object(api.Reader, "locked", side_effect=AssertionError("console read archive")):
            status, headers, body = self.request("/console", auth="", console=True)
        self.assertEqual(status, 200)
        text = body.decode()
        self.assertIn('<body class="archive-only">', text)
        script = text.split("<script>", 1)[1].split("</script>", 1)[0]
        digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
        self.assertIn("script-src 'self' 'sha256-" + digest + "'", headers["Content-Security-Policy"])
        self.assertIn("connect-src 'self'", headers["Content-Security-Policy"])
        self.assertNotIn("t" * 32, text)
        self.assertNotIn(str(self.root), text)
        self.assertEqual(self.request("/console", method="POST", console=True)[0], 405)
        self.assertEqual(self.request("/console", query="file=credentials.json", console=True)[0], 404)

    def test_only_archive_document_allows_same_origin_embedding(self):
        for path in ("/console", "/archive", "/archive.js", api.PREFIX):
            status, headers, _ = self.request(path, console=True)
            self.assertEqual(status, 200)
            embedded = path == "/archive"
            self.assertEqual(headers["X-Frame-Options"], "SAMEORIGIN" if embedded else "DENY")
            self.assertIn("frame-ancestors 'self'" if embedded else "frame-ancestors 'none'",
                          headers["Content-Security-Policy"])
        self.assertEqual(self.request(auth="", console=True)[0], 401)
        self.assertEqual(self.request(auth="Bearer invalid", console=True)[0], 401)
        self.assertEqual(self.request(method="POST", console=True)[0], 405)

    def test_console_rejects_unadapted_html(self):
        candidate = self.home / "wrong.html"
        candidate.write_text('<body><script>alert("not console")</script></body>')
        with self.assertRaises(ValueError):
            api.ArchiveAPI(self.root, "t" * 32, candidate)

    def test_archive_summary_and_storage_health_endpoints(self):
        # 인증 없이는 요약·저장소 상태 엔드포인트에 접근할 수 없다.
        self.assertEqual(self.request(api.ARCHIVE_SUMMARY_PATH, auth="")[0], 401)
        self.assertEqual(self.request(api.STORAGE_HEALTH_PATH, auth="")[0], 401)
        self.assertEqual(self.request(api.ARCHIVE_SUMMARY_PATH, query="extra=1")[0], 400)
        self.assertEqual(self.request(api.STORAGE_HEALTH_PATH, query="extra=1")[0], 400)

        # 낙상·안전모 미착용 사건 묶음을 추가 저장하고 색인 반영 후 KST 오늘 집계를 검증한다.
        self.batch, self.event = "b" * 32, {"camera_id": "a-1", "event_id": "e1", "type": "fall_detected"}
        self.store()
        self.batch, self.event = "c" * 32, {"camera_id": "a-2", "event_id": "e2", "type": "head"}
        self.store()
        api.warm_search_index(self.root)

        status, _, summary = self.request(api.ARCHIVE_SUMMARY_PATH)
        self.assertEqual(status, 200)
        self.assertTrue(summary["success"])
        self.assertEqual(summary["today_total"], 3)
        self.assertEqual(summary["today_critical"], 2)
        self.assertEqual(summary["today_fall"], 1)
        self.assertEqual(summary["today_warning"], 1)
        self.assertEqual(summary["today_normal"], 1)
        self.assertEqual(summary["today_by_type"], {"fall_detected": 1, "head": 1, "person": 1})
        self.assertEqual(summary["today_by_camera"], {"a-1": 1, "a-2": 1, "camera_1": 1})

        # 관제판의 유입 목록은 동일 요약 시점으로 고정하고 요청한 카메라만 반환한다.
        inflow = summary["recent_inflow"]
        query = f"camera_id=a-1&end_ms={inflow['end_ms']}&watermark={inflow['watermark']}&offset=0"
        self.assertEqual(self.request(api.ARCHIVE_INFLOW_PATH, query=query, auth="")[0], 401)
        status, _, inflow_page = self.request(api.ARCHIVE_INFLOW_PATH, query=query)
        self.assertEqual((status, inflow_page["total"]), (200, 1))
        self.assertEqual([row["record_id"] for row in inflow_page["items"]], [f"{'b' * 32}:1"])

        self.assertEqual(summary["cameras"], ["a-1", "a-2", "camera_1"])
        self.assertEqual(sum(b["total"] for b in summary["hourly_today"]), 3)
        self.assertEqual(sum(b["critical"] for b in summary["hourly_today"]), 1)
        self.assertEqual(sum(b["warning"] for b in summary["hourly_today"]), 1)
        self.assertEqual(sum(b["normal"] for b in summary["hourly_today"]), 1)
        self.assertEqual(len(summary["recent_alerts"]), 2)
        self.assertEqual({row["record_id"] for row in summary["recent_alerts"]}, {f"{'b' * 32}:1", f"{'c' * 32}:1"})
        self.assertEqual(summary["total_indexed_events"], 3)
        self.assertEqual(summary["total_indexed_batches"], 3)

        # 새 묶음이 색인되면 3초 요약 캐시가 WAL mtime 변경을 감지해 즉시 갱신되어야 한다.
        self.batch, self.event = "d" * 32, {"camera_id": "a-1", "event_id": "e3", "type": "helmet"}
        self.store()
        api.warm_search_index(self.root)
        status, _, summary2 = self.request(api.ARCHIVE_SUMMARY_PATH)
        self.assertEqual(status, 200)
        self.assertEqual(summary2["today_total"], 4)
        self.assertEqual(summary2["today_normal"], 2)
        self.assertEqual(sum(b["total"] for b in summary2["hourly_today"]), 4)

        # 저장소 상태 API는 디스크 수치, 묶음/색인 수, 30일 보관 정책을 반환한다.
        status, _, health = self.request(api.STORAGE_HEALTH_PATH)
        self.assertEqual(status, 200)
        self.assertTrue(health["success"])
        self.assertGreater(health["disk_total_bytes"], 0)
        self.assertGreaterEqual(health["disk_used_pct"], 0.0)
        self.assertEqual(health["stored_batches"], 4)
        self.assertEqual(health["indexed_events"], 4)
        self.assertEqual(health["retention_days"], 30)

    def test_recent_incidents_fast_pagination_and_ordering(self):
        # 서로 다른 저장 시각을 가진 여러 묶음에 대해 빠른 경로가 정확한 최신순·페이지네이션을 반환해야 한다.
        import time

        for idx in range(1, 6):
            time.sleep(0.01)
            self.batch = f"{idx:032x}"
            self.event = {"camera_id": "camera_100", "event_id": f"inc-{idx}", "type": "person"}
            self.store()
        status, _, page1 = self.request(api.PREFIX, query="limit=2&offset=0&view=incidents")
        self.assertEqual(status, 200)
        self.assertEqual(page1["total"], 6)
        self.assertEqual([item["event_id"] for item in page1["items"]], ["inc-5", "inc-4"])
        status, _, page2 = self.request(api.PREFIX, query="limit=2&offset=2&view=incidents")
        self.assertEqual(status, 200)
        self.assertEqual(page2["total"], 6)
        self.assertEqual([item["event_id"] for item in page2["items"]], ["inc-3", "inc-2"])


if __name__ == "__main__":
    unittest.main()
