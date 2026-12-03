import os
import subprocess
from pathlib import Path

import pytest


def test_get_pkl_rootpath_accepts_environment_override(tmp_path):
    project_root = Path(__file__).resolve().parents[1]
    repo_dir = project_root / "Rethinking_of_PAR"
    venv_python = project_root / ".venv/bin/python"
    # 외부 학습 저장소와 전용 .venv는 클린 체크아웃·CI에 없으므로 미배치 시 건너뛴다.
    if not repo_dir.is_dir() or not venv_python.is_file():
        pytest.skip("Rethinking_of_PAR checkout or .venv unavailable")
    code = "from tools.function import get_pkl_rootpath; print(get_pkl_rootpath('RAP2', False))"
    environment = os.environ.copy()
    environment["PAR_DATA_ROOT"] = str(tmp_path)

    result = subprocess.run(
        [str(venv_python), "-c", code],
        cwd=repo_dir,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )

    assert result.stdout.strip() == str(tmp_path / "RAP2/dataset_all.pkl")
