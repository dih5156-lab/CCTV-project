import subprocess
from pathlib import Path

import pytest


def _require_rethinking_env(project_root: Path) -> tuple[Path, Path]:
    # 외부 학습 저장소와 전용 .venv는 CI·클린 체크아웃에 없으므로 미배치 시 건너뛴다.
    repo_dir = project_root / "Rethinking_of_PAR"
    venv_python = project_root / ".venv/bin/python"
    if not repo_dir.is_dir() or not venv_python.is_file():
        pytest.skip("Rethinking_of_PAR checkout or .venv unavailable")
    return repo_dir, venv_python


def test_aihub_kreid_smoke_config_loads():
    project_root = Path(__file__).resolve().parents[1]
    repo_dir, venv_python = _require_rethinking_env(project_root)
    code = "from configs import cfg,update_config; from types import SimpleNamespace; update_config(cfg,SimpleNamespace(cfg='configs/pedes_baseline/aihub_kreid_smoke.yaml')); print(cfg.NAME,cfg.TRAIN.MAX_EPOCH,cfg.DATASET.LABEL,cfg.DATASET.TRAIN_SPLIT,cfg.DATASET.VAL_SPLIT)"
    result = subprocess.run(
        [str(venv_python), "-c", code],
        cwd=repo_dir,
        check=True,
        capture_output=True,
        text=True,
    )

    assert result.stdout.strip() == "aihub_kreid.resnet50.smoke1 1 all train val"


def test_aihub_kreid_native11_smoke_config_loads():
    project_root = Path(__file__).resolve().parents[1]
    repo_dir, venv_python = _require_rethinking_env(project_root)
    code = "from configs import cfg,update_config; from types import SimpleNamespace; update_config(cfg,SimpleNamespace(cfg='configs/pedes_baseline/aihub_kreid_native11_smoke.yaml')); print(cfg.NAME,cfg.TRAIN.MAX_EPOCH,cfg.DATASET.LABEL,cfg.DATASET.TRAIN_SPLIT,cfg.DATASET.VAL_SPLIT)"
    result = subprocess.run(
        [str(venv_python), "-c", code],
        cwd=repo_dir,
        check=True,
        capture_output=True,
        text=True,
    )

    assert result.stdout.strip() == "aihub_kreid.resnet50.native11.smoke1 1 all train val"
