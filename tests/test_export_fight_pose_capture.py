"""GPU 캡처 좌표·시각·다인ID를 학습 전 검수 자료로 보존하는지 검사한다."""

import json

import numpy as np
import pytest

from scripts.datasets.export_fight_pose_capture import (
    convert_frames,
    export_capture,
    file_sha256,
)
from scripts.datasets.train_fight_pair_tcn import load_development_rows
from src.core.ai.fight_temporal_model import encode_pair_sequence


def capture():
    metadata, arrays = [], {}
    for number in range(3):
        key = f"frame_{number:06d}"
        metadata.append({"key": key, "pts_ns": number * 100_000_000, "frame_num": number,
                         "source_id": 0, "frame_width": 1920, "frame_height": 1080,
                         "network_width": 960, "network_height": 960, "rows_saved": 3})
        people = []
        for left, confidence in ((300, 0.9), (340, 0.85), (900, 0.49)):
            # 1920x1080 → 960x960 레터박스는 비율0.5·상하 여백210이다.
            row = [0.5 * (left + 50), 335, 50, 150, confidence]
            row.extend(value for i in range(17) for value in (0.5 * (left + 50), 285 + i * 5, 0.9))
            people.append(row)
        arrays[key] = np.asarray(people, dtype=np.float32)
    return metadata, arrays


def test_raw_gpu_layout_maps_full_frame_and_preserves_two_ids_and_pts():
    metadata, arrays = capture()
    result = convert_frames(metadata, arrays, original_sha256="a" * 64, input_size=960)
    assert len(result) == 3 and all(len(frame["people"]) == 2 for frame in result)
    first = result[0]["people"]
    assert {tuple(p["bbox_xyxy"]) for p in first} == {(300, 100, 400, 400), (340, 100, 440, 400)}
    assert len({p["track_id"] for p in first}) == 2
    assert [f["pts_ns"] for f in result] == [0, 100_000_000, 200_000_000]
    assert result[-1]["people"][0]["track_id"] == first[0]["track_id"]
    np.testing.assert_allclose(first[0]["keypoints"][0], [350, 150, 0.9])
    encoded = encode_pair_sequence(result, [p["track_id"] for p in first])
    assert encoded.shape == (48, 139) and np.isfinite(encoded).all()


def test_empty_observation_is_kept_and_long_gap_resets_generation():
    metadata, arrays = capture()
    arrays[metadata[1]["key"]] = np.empty((0, 56), dtype=np.float32)
    metadata[1]["rows_saved"] = 0
    metadata[-1]["pts_ns"] = 900_000_000
    result = convert_frames(metadata, arrays, original_sha256="a" * 64, input_size=960)
    assert result[1]["people"] == [] and len(result) == 3
    assert result[0]["generation"] == 0 and result[-1]["generation"] == 1
    assert {p["track_id"] for p in result[0]["people"]}.isdisjoint(
        p["track_id"] for p in result[-1]["people"])


@pytest.mark.parametrize("key,value,message", [
    ("pts_ns", 0, "increasing"), ("pts_ns", 2**64 - 1, "invalid"),
    ("frame_num", True, "invalid"), ("source_id", 1, "mixed"),
    ("frame_width", 3840, "1920x1080"), ("network_width", 640, "network dimensions"),
    ("rows_saved", 999, "counts"), ("key", "frame_000000", "keys"),
])
def test_capture_contract_rejects_ambiguous_inputs(key, value, message):
    metadata, arrays = capture()
    metadata[1][key] = value
    with pytest.raises(ValueError, match=message):
        convert_frames(metadata, arrays, original_sha256="a" * 64, input_size=960)


def test_nonfinite_raw_rows_and_unknown_extra_frame_rejected():
    metadata, arrays = capture()
    arrays[metadata[0]["key"]][0, 5] = np.nan
    with pytest.raises(ValueError, match="finite"):
        convert_frames(metadata, arrays, original_sha256="a" * 64, input_size=960)
    metadata, arrays = capture()
    arrays["extra"] = np.zeros((0, 56))
    with pytest.raises(ValueError, match="keys"):
        convert_frames(metadata, arrays, original_sha256="a" * 64, input_size=960)


def test_export_is_unlabeled_and_rejected_by_training_loader(tmp_path):
    trial = tmp_path / "trial"
    raw = trial / "output"
    raw.mkdir(parents=True)
    video = trial / "source.mp4"
    video.write_bytes(b"synthetic bytes for provenance contract test")
    digest = file_sha256(video)
    manifest = {"original": {"video_path": str(video), "video_sha256": digest},
                "derived_video_path": str(video), "video_sha256": digest}
    (trial / "manifest.json").write_text(json.dumps(manifest))
    (raw / "runtime_proof.json").write_text(json.dumps({"engine_sha256": "b" * 64, "input_size": 960}))
    metadata, arrays = capture()
    (raw / "raw_pose_frames.json").write_text(json.dumps(metadata))
    np.savez(raw / "raw_pose_rows.npz", **arrays)
    output = tmp_path / "converted"
    report = export_capture(trial, output)
    assert report["training_ready"] is False and report["label_generated"] is False
    assert report["frames_with_two_or_more_people"] == 3
    with pytest.raises(ValueError, match="contract"):
        load_development_rows(output / "pose_frames.jsonl", "train", {"rows": []})
    with pytest.raises(FileExistsError):
        export_capture(trial, output)
    video.write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        export_capture(trial, tmp_path / "failed")
    assert not (tmp_path / "failed").exists()
