from __future__ import annotations

import json
from pathlib import Path

from scripts.health import check_crop_pose_gie_registry


def test_crop_pose_gie_registry_is_consistent(capsys) -> None:
    # 저장소에 추적되지 않는 로컬 .engine 파일과 무관하게 GIE 설정 일관성을 검증한다.
    assert check_crop_pose_gie_registry.main(["--skip-models"]) == 0
    payload = json.loads(capsys.readouterr().out)

    assert payload["passed"] is True
    assert [row["configured_gie_id"] for row in payload["checks"]] == ["1", "2", "3", "4"]
    assert [row["operate_on_gie_id"] for row in payload["checks"]] == [None, "1", "1", "1"]


def test_crop_pose_gie_registry_requires_engine_files_by_default(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    # 기본 실행에서는 TensorRT .engine 누락을 실패로 보고하고 모두 존재하면 통과한다.
    for gie_id, (config_rel, _model_rel, parent_id) in check_crop_pose_gie_registry.EXPECTED.items():
        config_path = tmp_path / config_rel
        config_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [f"gie-unique-id={gie_id}"]
        if parent_id is not None:
            lines.append(f"operate-on-gie-id={parent_id}")
        config_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    monkeypatch.setattr(check_crop_pose_gie_registry, "ROOT", tmp_path)
    assert check_crop_pose_gie_registry.main([]) == 1
    failed = json.loads(capsys.readouterr().out)
    assert failed["passed"] is False
    assert len(failed["errors"]) == 4

    for _config_rel, model_rel, _parent_id in check_crop_pose_gie_registry.EXPECTED.values():
        model_path = tmp_path / model_rel
        model_path.parent.mkdir(parents=True, exist_ok=True)
        model_path.write_bytes(b"engine")

    assert check_crop_pose_gie_registry.main([]) == 0
    passed = json.loads(capsys.readouterr().out)
    assert passed["passed"] is True
