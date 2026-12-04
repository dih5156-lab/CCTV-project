"""종료된 결과 DB의 중앙 미저장 옛 담당권/세대 보존 묶음·held 마감과 소비자 호환성을 검사한다."""

import json
import os
import threading
import uuid
from unittest.mock import MagicMock

import pytest

from scripts.ops import retain_unaccepted_outbox as retention_tool
from scripts.ops import sync_minipc_storage as minipc_sender
from src.services.edge_result_delivery import acquire_delivery_lock, deliver_pending
from tests.test_edge_ownership import activate, observed, prepare
from tests.test_edge_ownership import lab as lab
from tests.test_edge_result_transport import LocalController, sample, setup_node
from tests.test_edge_service import private_json


def _activate_node(lab, node_id, assignment, context, service):
    obs = sample(context, service["session_id"], kind="observation")
    lab.store.receive(node_id, obs)
    context.confirm(lab.store.receipt(node_id, obs["event"]["event_id"]))
    activation = context.activate(
        service["session_id"],
        {
            "command_id": f"activate-{node_id}-{assignment['epoch']}",
            "expected_activation_id": None,
            "activation_id": assignment["activation_id"],
        },
    )
    service["activation"] = activation
    return lab.store.activate(
        assignment["assignment_id"],
        {
            "request_id": f"activate-{node_id}-{assignment['epoch']}",
            "controller_boot_id": lab.store.boot_id,
            "session_id": service["session_id"],
            **activation,
        },
    )


def test_trial_style_171_unaccepted_and_1_stored_are_archived_held_and_never_republished(
    lab, tmp_path
):
    a_assign, context, a_service = setup_node(lab, tmp_path, "jetson-a")
    _activate_node(lab, "jetson-a", a_assign, context, a_service)
    try:
        # 1건은 중앙 accepted로 저장됐으나 로컬 ACK 대기로 남고, 171건은 중앙 미저장으로 남는다.
        stored_event = sample(context, a_service["session_id"])
        stored_id = stored_event["event"]["event_id"]
        lab.store.receive("jetson-a", stored_event)
        context.record_error(stored_id, "waiting_for_central_receipt")

        unaccepted_ids = []
        for _ in range(171):
            item = sample(context, a_service["session_id"])
            eid = item["event"]["event_id"]
            context.record_error(eid, "waiting_for_central_receipt")
            unaccepted_ids.append(eid)

        # 세션 종료 및 카메라 담당권 전환(A -> B) + 유효시간 경과
        context.end(a_service["session_id"])
        b_assign, _ = prepare(lab, "jetson-b")
        observed(lab, b_assign)
        activate(lab, b_assign)
        lab.clock.now += 120.0

        snapshot_before = context.db.execute(
            "SELECT event_id, state, sha256, last_error, last_attempt FROM node_outbox ORDER BY rowid"
        ).fetchall()
        lookup_receipt, lookup_camera = retention_tool.store_adapters(lab.store)
        archive_dir = tmp_path / "retention-archive"

        manifest = retention_tool.build_retention_archive(
            context.path,
            "jetson-a",
            archive_dir,
            lookup_receipt=lookup_receipt,
            lookup_camera=lookup_camera,
            expected_boot_id=lab.store.boot_id,
            now=lab.clock.now,
        )
        # 보존 묶음 생성은 읽기 전용이며 로컬 DB 상태를 바꾸지 않는다.
        snapshot_after_plan = context.db.execute(
            "SELECT event_id, state, sha256, last_error, last_attempt FROM node_outbox ORDER BY rowid"
        ).fetchall()
        assert [tuple(r) for r in snapshot_before] == [tuple(r) for r in snapshot_after_plan]
        assert manifest["central_stored_count"] == 1
        assert manifest["unaccepted_count"] == 171
        assert (archive_dir.stat().st_mode & 0o077) == 0

        outcome = retention_tool.apply_retention_archive(
            context.path,
            archive_dir,
            lookup_receipt=lookup_receipt,
            lookup_camera=lookup_camera,
            now=lab.clock.now,
        )
        assert outcome == {"committed": 1, "held": 171, "resumed": 0}
        # 재실행은 멱등(resumed)으로 통과하며 원문을 다시 쓰지 않는다.
        assert retention_tool.apply_retention_archive(
            context.path,
            archive_dir,
            lookup_receipt=lookup_receipt,
            lookup_camera=lookup_camera,
            now=lab.clock.now,
        ) == {"committed": 0, "held": 0, "resumed": 172}

        # 이후 deliver_pending이 실행되어도 옛 세대 held 171건은 강제 재전송되지 않는다.
        republished = []
        deliver_pending(
            context,
            "jetson-a",
            LocalController(lab.store, "jetson-a"),
            lambda payload: republished.append(payload) or "waiting_for_central_receipt",
            threading.Event(),
        )
        assert republished == []
        assert context.pending() == []

        counts = dict(
            context.db.execute(
                "SELECT state, COUNT(*) FROM node_outbox GROUP BY state"
            ).fetchall()
        )
        # 활성화 observation 1건 + stored_event 1건 = committed 2건, 미저장 171건 = held 171건
        assert counts == {"committed": 2, "held": 171}
        assert (
            context.db.execute("SELECT COUNT(*) FROM captures").fetchone()[0] == 173
        )

        # 미니PC 송신기는 중앙 accepted 확정 사건 1건만 내보내고 held 171건은 오류 없이 건너뛴다.
        data, next_cursor = minipc_sender.read_product_outbox(
            context.path,
            scope={
                "database": str(context.path),
                "node_id": "jetson-a",
                "session_id": a_service["session_id"],
                "camera_id": "camera_1",
            },
        )
        lines = [json.loads(line) for line in data.splitlines()]
        assert len(lines) == 1
        assert lines[0]["payload"]["event"]["event_id"] == stored_id
        assert set(next_cursor["seen"]) == {stored_id}
    finally:
        context.close()


def test_retention_refuses_active_session_live_assignment_lock_and_tampered_archive(
    lab, tmp_path
):
    a_assign, context, a_service = setup_node(lab, tmp_path, "jetson-a")
    _activate_node(lab, "jetson-a", a_assign, context, a_service)
    lookup_receipt, lookup_camera = retention_tool.store_adapters(lab.store)
    try:
        pending_event = sample(context, a_service["session_id"])
        pending_id = pending_event["event"]["event_id"]
        context.record_error(pending_id, "waiting_for_central_receipt")

        # 1. 로컬 활성 세션이 끝나기 전에는 거부한다.
        with pytest.raises(ValueError, match="active result session"):
            retention_tool.build_retention_archive(
                context.path,
                "jetson-a",
                tmp_path / "fail-active-session",
                lookup_receipt=lookup_receipt,
                lookup_camera=lookup_camera,
                expected_boot_id=lab.store.boot_id,
                now=lab.clock.now,
            )

        context.end(a_service["session_id"])

        # 2. 중앙에서 아직 현재 활성 배정이고 유효시간 전이면 미저장 보존 마감을 거부한다.
        with pytest.raises(ValueError, match="assignment_still_active"):
            retention_tool.build_retention_archive(
                context.path,
                "jetson-a",
                tmp_path / "fail-live-owner",
                lookup_receipt=lookup_receipt,
                lookup_camera=lookup_camera,
                expected_boot_id=lab.store.boot_id,
                now=lab.clock.now,
            )

        # 3. 다른 제어기 세대(boot_id) 불일치를 거부한다.
        lab.clock.now += 60.0
        with pytest.raises(ValueError, match="camera_state_or_boot_mismatch"):
            retention_tool.build_retention_archive(
                context.path,
                "jetson-a",
                tmp_path / "fail-boot",
                lookup_receipt=lookup_receipt,
                lookup_camera=lookup_camera,
                expected_boot_id=str(uuid.uuid4()),
                now=lab.clock.now,
            )

        archive_dir = tmp_path / "valid-archive"
        retention_tool.build_retention_archive(
            context.path,
            "jetson-a",
            archive_dir,
            lookup_receipt=lookup_receipt,
            lookup_camera=lookup_camera,
            expected_boot_id=lab.store.boot_id,
            now=lab.clock.now,
        )

        # 4. 송신 락을 살아 있는 relay가 점유 중이면 적용을 거부한다.
        fd = acquire_delivery_lock(context.path)
        try:
            with pytest.raises(BlockingIOError):
                retention_tool.apply_retention_archive(
                    context.path,
                    archive_dir,
                    lookup_receipt=lookup_receipt,
                    lookup_camera=lookup_camera,
                    now=lab.clock.now,
                )
        finally:
            os.close(fd)

        # 5. 보존 파일 해시 변조 시 적용을 거부하고 pending 상태를 유지한다.
        records_file = archive_dir / "unaccepted-records.jsonl"
        original_bytes = records_file.read_bytes()
        records_file.write_bytes(original_bytes + b" ")
        with pytest.raises(ValueError, match="hash mismatch"):
            retention_tool.apply_retention_archive(
                context.path,
                archive_dir,
                lookup_receipt=lookup_receipt,
                lookup_camera=lookup_camera,
                now=lab.clock.now,
            )
        records_file.write_bytes(original_bytes)

        # 6. 계획 생성 뒤 중앙에 뒤늦게 저장된 경우 임의로 held 처리하지 않고 재작성을 요구한다.
        lab.store.receive("jetson-a", pending_event)
        with pytest.raises(ValueError, match="central receipt appeared"):
            retention_tool.apply_retention_archive(
                context.path,
                archive_dir,
                lookup_receipt=lookup_receipt,
                lookup_camera=lookup_camera,
                now=lab.clock.now,
            )
        assert len(context.pending()) == 1
    finally:
        context.close()


def test_cli_builds_read_only_archive_via_http_adapters(lab, tmp_path, monkeypatch):
    a_assign, context, a_service = setup_node(lab, tmp_path, "jetson-a")
    _activate_node(lab, "jetson-a", a_assign, context, a_service)
    try:
        item = sample(context, a_service["session_id"])
        context.record_error(item["event"]["event_id"], "waiting_for_central_receipt")
        context.end(a_service["session_id"])
        lab.clock.now += 60.0

        reader_client = MagicMock()
        node_client = MagicMock()
        reader_client.request.side_effect = lambda m, p: (200, lab.store.camera("camera_1"))
        node_client.request.side_effect = lambda m, p: (404, {"error": "receipt_not_found"})
        clients = [reader_client, node_client]
        monkeypatch.setattr(
            retention_tool, "RegistryClient", lambda *a, **kw: clients.pop(0)
        )
        monkeypatch.setattr(retention_tool.time, "time", lambda: lab.clock.now)
        cfg = private_json(
            tmp_path / "controller.json",
            {
                "controller_url": "https://127.0.0.1:18443",
                "controller_ca_file": str(tmp_path / "ca.crt"),
                "reader_token": "r" * 32,
                "node_token": "n" * 32,
            },
        )
        out = tmp_path / "cli-archive"
        retention_tool.main(
            [
                "--database",
                str(context.path),
                "--node-id",
                "jetson-a",
                "--controller-config",
                str(cfg),
                "--expected-boot-id",
                lab.store.boot_id,
                "--output",
                str(out),
            ]
        )
        manifest, records = retention_tool.verify_retention_archive(out)
        assert manifest["unaccepted_count"] == 1
        assert records[0]["retention"]["reason"] == "expired"
        assert len(context.pending()) == 1
        # 기존 보존 폴더 덮어쓰기는 거부한다.
        monkeypatch.setattr(
            retention_tool, "RegistryClient", lambda *a, **kw: MagicMock()
        )
        with pytest.raises(FileExistsError):
            retention_tool.main(
                [
                    "--database",
                    str(context.path),
                    "--node-id",
                    "jetson-a",
                    "--controller-config",
                    str(cfg),
                    "--expected-boot-id",
                    lab.store.boot_id,
                    "--output",
                    str(out),
                ]
            )
    finally:
        context.close()
