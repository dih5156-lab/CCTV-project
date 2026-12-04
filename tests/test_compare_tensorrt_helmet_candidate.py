"""헬멧 엔진 비교가 검출 누락·추가와 손상된 평가 입력을 거부하는지 확인한다."""

import json
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from scripts.ops import compare_tensorrt_helmet_candidate as check
from scripts.ops.evaluate_detection import Box


@pytest.mark.parametrize("missing,correct_truth,expected", [(False, True, True), (True, True, False), (False, False, False)])
def test_paired_comparison_checks_both_classes_without_returning_detections(monkeypatch, missing, correct_truth, expected):
    frame = np.zeros((320, 320, 3), np.uint8)
    truth = [Box("helmet", (80, 80, 120, 120)), Box("head", (180, 180, 220, 220))]
    if not correct_truth:
        truth = [Box(label, (0, 0, 20, 20)) for label in check.LABELS]
    monkeypatch.setattr(check, "sealed_inputs", lambda *_: [(frame, truth)] * 100)
    baseline = np.zeros((1, 6, 2100), dtype=np.float32)
    baseline[0, :, 0] = [100, 100, 40, 40, .95, .01]
    baseline[0, :, 1] = [200, 200, 40, 40, .01, .95]
    candidate = baseline.copy()
    if missing:
        candidate[0, 5, 1] = .1
    adapters = []

    def load(path, *, expected_sha256):
        assert expected_sha256 == path
        adapter = MagicMock()
        adapter.run_named.return_value = {"output": baseline if path == "old" else candidate}
        adapters.append(adapter)
        return {"adapter": adapter, "details": {"profile": [check.SHAPE] * 3}}

    monkeypatch.setattr(check, "load_runtime", load)
    args = SimpleNamespace(dataset=None, dataset_manifest=None, reference="old", candidate="new",
                           reference_sha256="old", candidate_sha256="new")
    report = check.compare(args)
    assert report["passed"] is expected
    assert report["paired"]["head"]["fn"] == (100 if missing else 0)
    assert "xyxy" not in json.dumps(report)
    for adapter in adapters:
        adapter.close.assert_called_once()


def test_fixture_hash_mismatch_precedes_decode(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    (tmp_path / "images/000.jpg").write_bytes(b"altered")
    (tmp_path / "labels/000.txt").write_text("")
    hashes = {f"data/eval/helmet/images/{n:03}.jpg": "wrong" for n in range(100)}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"plan": {"sha256": hashes}}))
    with pytest.raises(ValueError, match="SHA256"):
        list(check.sealed_inputs(tmp_path, manifest))


def test_command_keeps_native_trt_messages_out_of_json():
    program = """import os
from scripts.ops import compare_tensorrt_helmet_candidate as check
def native_message(_):
    os.write(1, b'[TRT] diagnostic\\n')
    return {'passed': True}
check.compare = native_message
raise SystemExit(check.main())
"""
    command = [sys.executable, "-c", program]
    for option in ("reference", "candidate", "reference-sha256", "candidate-sha256", "dataset", "dataset-manifest"):
        command.extend(["--" + option, "stub"])
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    assert json.loads(result.stdout) == {"passed": True}
    assert "[TRT] diagnostic" in result.stderr
