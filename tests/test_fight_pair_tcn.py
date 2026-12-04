"""싸움 입력의 시간·인물 보존, 평가 누수 차단과 후보 학습 경로를 검사한다."""

import copy
import hashlib
import json

import numpy as np
import pytest
import torch

from scripts.datasets import train_fight_pair_tcn
from scripts.datasets.train_fight_pair_tcn import (
    load_development_rows,
    train_candidate,
    validate_development_split,
)
from src.core.ai.fight_temporal_model import (
    FEATURE_SCHEMA,
    FRAME_FEATURES,
    PERSON_FEATURES,
    PairPoseTCN,
    encode_pair_sequence,
)


@pytest.fixture(scope="module", autouse=True)
def limited_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def person(track_id, left):
    return {"track_id": track_id, "confidence": 0.9,
            "bbox_xyxy": [left, 100, left + 100, 400],
            "keypoints": [[left + 50, 150 + i * 10, 0.9] for i in range(17)]}


def frames():
    return [{"pts_s": index / 15, "people": [person("18446744073709551614", 300), person("B", 500)]}
            for index in range(4)]


PAIR_IDS = ["18446744073709551614", "B"]


def row(split, label):
    source = f"{split}-{label}.mp4"
    observations = frames()
    if label:
        for i, frame in enumerate(observations):
            frame["people"][0]["keypoints"][9][0] += i * 30
    return {"schema": FEATURE_SCHEMA, "split": split, "resolution": [1920, 1080],
            "person_pose_confidence": 0.5, "label_reviewed": True, "grouping_verified": True,
            "label": label, "clip_id": source, "source_id": source,
            "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
            "group_id": f"group-{split}-{label}", "group_evidence": "synthetic fixture",
            "data_kind": "synthetic", "evaluation_reserved": False,
            "pair_ids": PAIR_IDS, "frames": observations}


def load_rows(tmp_path, split, rows=None, reserved=None):
    path = tmp_path / f"{split}.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in (rows or [row(split, 0), row(split, 1)])))
    return load_development_rows(path, split, reserved or {"rows": []})


def test_full_frame_pair_geometry_identity_and_actual_pts():
    observations = frames()
    observations[1]["people"].reverse()
    observations[2]["people"][0]["confidence"] = 0.49
    observations[3]["pts_s"] = 0.24
    encoded = encode_pair_sequence(observations, PAIR_IDS)
    assert encoded.shape == (48, FRAME_FEATURES)
    assert np.all(encoded[:-4] == 0)
    assert encoded[-4, 0] == pytest.approx(-100 / 300)
    assert encoded[-4, PERSON_FEATURES] == pytest.approx(100 / 300)
    assert np.all(encoded[-2, :PERSON_FEATURES] == 0)
    assert encoded[-2, PERSON_FEATURES * 2 - 1] == 1
    assert encoded[-1, -1] == pytest.approx(0.24 - 2 / 15)
    np.testing.assert_array_equal(encoded[-4, :-1], encoded[-3, :-1])


def test_keypoint_threshold_masks_without_filling_missing_coordinates():
    observations = frames()
    observations[-1]["people"][0]["keypoints"][9][2] = 0.49
    observations[-1]["people"][0]["keypoints"][10][2] = 0.5
    encoded = encode_pair_sequence(observations, PAIR_IDS)
    np.testing.assert_array_equal(encoded[-1, 9 * 4:10 * 4], 0)
    assert encoded[-1, 10 * 4 + 3] == 1


@pytest.mark.parametrize("pts", [0.0, -1, float("nan"), 2.0, True])
def test_reject_pts_reorder_and_discontinuity(pts):
    observations = frames()
    observations[1]["pts_s"] = pts
    with pytest.raises(ValueError, match="PTS|pts_s"):
        encode_pair_sequence(observations, PAIR_IDS)


def test_reject_long_clip_duplicate_identity_nonfinite_and_no_pair():
    with pytest.raises(ValueError, match="1..48"):
        encode_pair_sequence(frames() * 13, PAIR_IDS)
    observations = frames()
    observations[0]["people"].append(person("B", 700))
    with pytest.raises(ValueError, match="unique"):
        encode_pair_sequence(observations, PAIR_IDS)
    observations = frames()
    observations[0]["people"][0]["keypoints"][1][0] = float("nan")
    with pytest.raises(ValueError, match="finite COCO17"):
        encode_pair_sequence(observations, PAIR_IDS)
    with pytest.raises(ValueError, match="both selected"):
        encode_pair_sequence(frames(), [PAIR_IDS[0], "absent"])


def test_model_ignores_person_order_but_retains_distance():
    observations = frames()
    original = encode_pair_sequence(observations, PAIR_IDS)
    reversed_pair = encode_pair_sequence(observations, PAIR_IDS[::-1])
    model = PairPoseTCN(channels=4).eval()
    with torch.inference_mode():
        torch.testing.assert_close(model(torch.from_numpy(original[None])),
                                   model(torch.from_numpy(reversed_pair[None])), rtol=0, atol=0)
    for frame in observations:
        frame["people"][1] = person("B", 800)
    farther = encode_pair_sequence(observations, PAIR_IDS)
    assert farther[-1, PERSON_FEATURES] > original[-1, PERSON_FEATURES]


@pytest.mark.parametrize("key,value,error", [
    ("label_reviewed", False, "reviewed"), ("grouping_verified", False, "reviewed"),
    ("group_evidence", "", "group_evidence"), ("label", True, "integer"),
    ("person_pose_confidence", 0.25, "contract"), ("resolution", [3840, 2160], "contract"),
    ("evaluation_reserved", True, "reserved"), ("source_sha256", "missing", "sha256"),
    ("archive_filekey", "49753", "integer"),
])
def test_input_gates(tmp_path, key, value, error):
    rows = [row("train", 0), row("train", 1)]
    rows[0][key] = value
    with pytest.raises(ValueError, match=error):
        load_rows(tmp_path, "train", rows)


@pytest.mark.parametrize("method", ["hash", "name", "archive"])
def test_reserved_source_cannot_be_renamed_or_derived_into_training(tmp_path, method):
    rows = [row("train", 0), row("train", 1)]
    reserved = {"rows": [{"video_sha256": "a" * 64, "video_member": "reserved/original.mp4"}]}
    if method == "hash":
        rows[0]["source_sha256"] = "a" * 64
    elif method == "name":
        rows[0]["source_id"] = "resized/original.mp4"
    else:
        rows[0].update(dataset_id=171, archive_filekey=49753)
    with pytest.raises(ValueError, match="reserved"):
        load_rows(tmp_path, "train", rows, reserved)


@pytest.mark.parametrize("key", ["source_id", "source_sha256", "group_id", "clip_id"])
def test_development_overlap_rejected(tmp_path, key):
    training = load_rows(tmp_path, "train")
    validation = load_rows(tmp_path, "validation")
    validation[0][key] = training[0][key]
    with pytest.raises(ValueError, match=key):
        validate_development_split(training, validation)


def test_single_class_and_mixed_synthetic_real_rejected(tmp_path):
    with pytest.raises(ValueError, match="fight and non-fight"):
        load_rows(tmp_path, "train", [row("train", 1)])
    training = load_rows(tmp_path, "train")
    validation = load_rows(tmp_path, "validation")
    validation[0]["data_kind"] = "video"
    with pytest.raises(ValueError, match="synthetic"):
        validate_development_split(training, validation)


def test_cpu_training_updates_weights_reproduces_and_reload_matches(tmp_path):
    training = load_rows(tmp_path, "train")
    validation = load_rows(tmp_path, "validation")
    torch.manual_seed(20261015)
    initial = copy.deepcopy(PairPoseTCN(channels=4).state_dict())
    checkpoint, report = train_candidate(training, validation, epochs=3, channels=4)
    assert any(not torch.equal(initial[k], v) for k, v in checkpoint["state_dict"].items())
    assert len(report["history"]) == 3 and report["scope"] == "synthetic_pipeline_check"
    assert report["production_approved"] is False
    assert sum(report[k] for k in ("tp", "fp", "fn", "tn")) == len(validation)
    repeated, _ = train_candidate(training, validation, epochs=3, channels=4)
    for key in checkpoint["state_dict"]:
        torch.testing.assert_close(checkpoint["state_dict"][key], repeated["state_dict"][key], rtol=0, atol=0)
    path = tmp_path / "candidate.pt"
    torch.save(checkpoint, path)
    restored = torch.load(path, map_location="cpu", weights_only=True)
    model = PairPoseTCN(channels=restored["channels"]).eval()
    model.load_state_dict(restored["state_dict"])
    with torch.inference_mode():
        predictions = model(torch.from_numpy(np.stack([r["sequence"] for r in validation]))).sigmoid()
    np.testing.assert_allclose(predictions.numpy(), [r["score"] for r in report["validation_predictions"]])


def test_cli_rejects_empty_reserved_manifest_before_creating_output(tmp_path, monkeypatch):
    manifest = tmp_path / "empty_reserved.json"
    manifest.write_text('{"rows": []}')
    output = tmp_path / "output"
    monkeypatch.setattr(train_fight_pair_tcn, "RESERVED_MANIFEST", manifest)
    monkeypatch.setattr("sys.argv", ["train_fight_pair_tcn.py", "--train", "unused.jsonl",
                                    "--validation", "unused2.jsonl", "--output-dir", str(output)])
    with pytest.raises(ValueError, match="reserved evaluation manifest"):
        train_fight_pair_tcn.main()
    assert not output.exists()
