"""자동 모드 경계만 모형 노드·실제 임시 SQLite로 확인한다."""

import json
import sqlite3

import pytest

from src.services.edge_handoff import EdgeHandoff
from tests.test_edge_auto_handoff import automatic as automatic
from tests.test_edge_auto_handoff import warmup
from tests.test_edge_handoff import Steps
from tests.test_edge_handoff import handoff_lab as handoff_lab
from tests.test_edge_ownership import lab as lab
from tests.test_edge_shared_prepare_policy import no_external as no_external


def test_default_off_does_not_read_or_change_remote_owner(automatic):
    env = automatic
    task = env.make_auto(enabled=False)
    before = env.lab.store.camera("camera_1")
    env.calls.clear()
    assert task.step(Steps())["status"] == "disabled"
    assert env.calls == [] and task.decision is None
    assert env.lab.store.camera("camera_1") == before
    assert task.control(task.root)["requested_mode"] == "off"


def test_off_on_resets_samples_and_preserves_cooldown(automatic):
    env = automatic
    task = env.make_auto()
    warmup(env, task)
    task.control(task.root, "off")
    task.control(task.root, "on")
    assert task.step(Steps())["reason"] == "collecting_overload_samples"
    assert task.decision is None
    task.cooldown_until = env.monotonic + 60
    task.control(task.root, "off")
    task.control(task.root, "on")
    assert task.step(Steps())["reason"] == "cooldown"


@pytest.mark.parametrize("turn_back_on", [False, True])
def test_mode_change_during_selection_blocks_new_decision(automatic, monkeypatch, turn_back_on):
    env = automatic
    task = env.make_auto()
    warmup(env, task)
    candidate = task._candidate

    def changed(*args):
        result = candidate(*args)
        assert result[0] is not None
        task.control(task.root, "off")
        if turn_back_on:
            task.control(task.root, "on")
        return result

    monkeypatch.setattr(task, "_candidate", changed)
    env.calls.clear()
    assert task.step(Steps())["reason"] == "automatic_mode_changed"
    assert task.decision is None and task.window is None
    assert all(key[1] == "GET" for key, _ in env.calls)
    assert task.db.execute("SELECT COUNT(*) FROM decisions").fetchone()[0] == 0


def test_off_finishes_recorded_handoff_then_blocks_new_work(automatic, monkeypatch):
    env = automatic
    task = env.make_auto()
    warmup(env, task)
    run = EdgeHandoff.run

    def disable_during_handoff(self, *args, **kwargs):
        status = task.control(task.root, "off")
        assert status["transition"] == "draining"
        return run(self, *args, **kwargs)

    monkeypatch.setattr(EdgeHandoff, "run", disable_during_handoff)
    assert task.step(Steps())["status"] == "complete"
    assert task.control(task.root)["transition"] == "disabled"
    assert env.lab.store.camera("camera_1")["active"]["node_id"] == "jetson-b"
    env.refresh(61)
    env.calls.clear()
    assert task.step(Steps())["status"] == "disabled"
    assert env.calls == []


def test_mode_survives_restart_and_missing_legacy_mode_defaults_off(automatic):
    env = automatic
    task = env.make_auto()
    root = task.root
    task.close()
    task = env.make_auto(enabled=False)
    assert task.control(root)["requested_mode"] == "on"
    task.control(root, "off")
    task.close()
    task = env.make_auto(enabled=False)
    assert task.step(Steps())["status"] == "disabled"
    with task.db:
        task.db.execute("DROP TABLE automatic_mode")
    task.close()
    task = env.make_auto(enabled=False)
    assert task.control(root)["requested_mode"] == "off"


def test_off_restart_finishes_unfinished_journal(automatic):
    env = automatic
    task = env.make_auto()
    warmup(env, task)
    assert task.step(Steps(0))["status"] == "executing"
    task.control(task.root, "off")
    task.close()
    task = env.make_auto(enabled=False)
    assert task.step(Steps())["status"] == "complete"
    assert task.step(Steps())["status"] == "disabled"


def test_reconciliation_is_not_reported_as_normal_off(automatic):
    task = automatic.make_auto()
    task.decision = {"decision_id": "test", "status": "reconcile_required"}
    task._save()
    assert task.control(task.root, "off")["transition"] == "manual_review_required"
    assert task.step(Steps())["status"] == "reconcile_required"


def test_missing_mode_storage_blocks_external_commands(automatic):
    env = automatic
    task = env.make_auto()
    with task.db:
        task.db.execute("DROP TABLE automatic_mode")
    env.calls.clear()
    with pytest.raises(sqlite3.OperationalError):
        task.step(Steps())
    assert env.calls == []


def test_cli_changes_mode_without_starting_another_runner(automatic, capsys):
    from runners.run_edge_orchestration import main

    task = automatic.make_auto(enabled=False)
    main(["auto-mode", "on", "--state-dir", str(task.root)])
    assert json.loads(capsys.readouterr().out)["requested_mode"] == "on"
    status = task.control(task.root)
    assert task.control(task.root, "on")["revision"] == status["revision"]
    main(["auto-mode", "off", "--state-dir", str(task.root)])
    assert json.loads(capsys.readouterr().out)["requested_mode"] == "off"


def test_control_rejects_wrong_path_and_database(automatic, tmp_path):
    task = automatic.make_auto(enabled=False)
    with pytest.raises(ValueError):
        task.control(task.root, "invalid")
    alias = tmp_path / "alias"
    alias.symlink_to(task.root, target_is_directory=True)
    with pytest.raises(ValueError):
        task.control(alias, "on")
    with pytest.raises(FileNotFoundError):
        task.control(tmp_path / "missing", "off")
    task.db.execute("PRAGMA application_id=1")
    with pytest.raises(ValueError):
        task.control(task.root, "on")
