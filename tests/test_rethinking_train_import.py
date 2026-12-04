import os
import subprocess
from pathlib import Path

import pytest


def test_rethinking_train_imports_without_mmcv():
    project_root = Path(__file__).resolve().parents[1]
    repo_dir = project_root / "Rethinking_of_PAR"
    venv_python = project_root / ".venv/bin/python"
    # 외부 학습 저장소와 전용 .venv는 클린 체크아웃·CI에 없으므로 미배치 시 건너뛴다.
    if not repo_dir.is_dir() or not venv_python.is_file():
        pytest.skip("Rethinking_of_PAR checkout or .venv unavailable")
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(project_root / ".training_env/numpy1")
    result = subprocess.run(
        [str(venv_python), "-c", "import train"],
        cwd=repo_dir,
        env=environment,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr


def test_rethinking_train_skips_tensorboard_visualizer_when_writer_is_disabled():
    project_root = Path(__file__).resolve().parents[1]
    train_py = project_root / "Rethinking_of_PAR/train.py"
    if not train_py.is_file():
        pytest.skip("Rethinking_of_PAR checkout unavailable")
    source = train_py.read_text(encoding="utf-8")

    assert "if args.local_rank == 0 and tb_writer is not None:" in source
