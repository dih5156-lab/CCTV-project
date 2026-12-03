from __future__ import annotations

import json
from pathlib import Path

from scripts.health import check_model_layout


def test_model_layout_includes_crop_pose_profile(capsys) -> None:
    # 저장소에 추적되지 않는 모델 바이너리와 무관하게 설정 파일과 매니페스트 분류 규칙을 검증한다.
    assert check_model_layout.main(["--skip-artifacts"]) == 0
    payload = json.loads(capsys.readouterr().out)

    assert payload["passed"] is True
    checks = payload["crop_pose_checks"]
    assert len(checks) == 4
    assert all(item["config_exists"] for item in checks)
    assert payload["manifest_artifacts_checked"] > 0


def test_model_layout_requires_directories_and_artifacts_by_default(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    # 기본 실행에서는 필수 모델 디렉터리와 매니페스트·crop-Pose 산출물이 모두 존재해야 통과한다.
    model_root = tmp_path / "models"
    model_root.mkdir()
    (model_root / "model_manifest.json").write_text(
        json.dumps({"models": [{"name": "m1", "artifacts": {"tensorrt": "models/person/yolov8n.engine"}}]}),
        encoding="utf-8",
    )
    for config_rel in check_model_layout.CROP_POSE_ARTIFACTS:
        cfg = tmp_path / config_rel
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_text("[property]\n", encoding="utf-8")

    monkeypatch.setattr(check_model_layout, "ROOT", tmp_path)
    monkeypatch.setattr(check_model_layout, "MODEL_ROOT", model_root)
    assert check_model_layout.main([]) == 1
    assert json.loads(capsys.readouterr().out)["passed"] is False

    for sub in check_model_layout.REQUIRED_DIRS:
        (model_root / sub).mkdir(parents=True, exist_ok=True)
    for model_rel in check_model_layout.CROP_POSE_ARTIFACTS.values():
        path = tmp_path / model_rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"engine")

    assert check_model_layout.main([]) == 0
    passed = json.loads(capsys.readouterr().out)
    assert passed["passed"] is True
    assert all(item["config_exists"] and item["model_exists"] for item in passed["crop_pose_checks"])
