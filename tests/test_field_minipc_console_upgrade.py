"""기존 현장 웹만 자동 교체하도록 이전 명세와 설치 중 변형을 검증한다."""

import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path

import pytest


def load_preparation():
    src = Path(__file__).resolve().parents[1] / "deploy/minipc-storage/prepare_field.py"
    spec = importlib.util.spec_from_file_location("prepare_field", src)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("change", ("none", "modified", "extra", "symlink", "manifest"))
def test_only_known_previous_console_can_be_switched(tmp_path, monkeypatch, change):
    mod = load_preparation()
    root = tmp_path / "previous"
    root.mkdir()
    (root / "console.js").write_text("original")
    sha = hashlib.sha256(b"original").hexdigest()
    sums = root / "SHA256SUMS"
    sums.write_text(f"{sha}  console.js\n")
    manifest = root / "release-manifest.json"
    manifest.write_text(json.dumps({"files": {"console.js": sha}}))
    monkeypatch.setattr(mod, "PREVIOUS_SUMS", hashlib.sha256(sums.read_bytes()).hexdigest())
    monkeypatch.setattr(mod, "PREVIOUS_MANIFEST", hashlib.sha256(manifest.read_bytes()).hexdigest())
    if change == "none":
        mod.verify_previous(root)
        return
    if change == "modified":
        (root / "console.js").write_text("user change")
    elif change == "extra":
        (root / "custom.css").write_text("user file")
    elif change == "symlink":
        (root / "console.js").rename(tmp_path / "original")
        (root / "console.js").symlink_to(tmp_path / "original")
    else:
        manifest.write_text("{}")
    with pytest.raises((ValueError, subprocess.CalledProcessError)):
        mod.verify_previous(root)
