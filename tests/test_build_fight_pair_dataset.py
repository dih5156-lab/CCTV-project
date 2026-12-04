"""합성 관절로 사람쌍 연결·원본 시각 보존·미검수/평가 자료 차단을 검사한다."""

import copy
import json

import pytest

from scripts.datasets.build_fight_pair_dataset import build_dataset
from scripts.datasets.export_fight_pose_capture import file_sha256
from scripts.datasets.train_fight_pair_tcn import (
    load_development_rows,
    validate_development_split,
)


def write_json(path, value):
    path.write_text(json.dumps(value))


@pytest.fixture
def inputs(tmp_path):
    capture_dir = tmp_path / "capture"
    capture_dir.mkdir()
    original_sha, derived_sha, xml_sha = "1" * 64, "2" * 64, "3" * 64
    people = [{"track_id": ident, "confidence": 0.9,
               "bbox_xyxy": [x, 100, x + 100, 400],
               "keypoints": [[x + 50, 150 + j * 10, 0.9] for j in range(17)]}
              for ident, x in zip(["18446744073709551614", "B", "C", "D"], [300, 500, 900, 1100])]
    frames = [{"schema": "fight_pose_capture_v1", "camera_id": f"capture:{original_sha}",
               "source_id": 0, "generation": 0, "frame_num": i * 2,
               "pts_ns": round(i / 15 * 1e9), "pts_s": round(i / 15 * 1e9) / 1e9,
               "people": people} for i in range(105)]
    labels = {"schema": "fight_pair_window_labels_v1",
              "scope": "development_only_not_reserved_evaluation", "split": "train",
              "grouping_verified": True, "conservative_group": "fixture-group",
              "group_evidence": "synthetic fixture only", "source_sha256": original_sha,
              "input_sha256": derived_sha, "source_label_sha256": xml_sha,
              "source_video_member": "fixture.mp4", "dataset_id": 171, "archive_filekey": 49754,
              "evaluation_reserved": False,
              "windows": [{"name": "event", "requested_source_interval_s": [231, 238],
                           "pair_annotations": [
                               {"participants": ["active1", "active2"], "label": 1,
                                "label_reviewed": True, "label_scope": "development_pair_window_only"},
                               {"participants": ["seated1", "seated2"], "label": 0,
                                "label_reviewed": True, "label_scope": "development_pair_window_only"}]}]}
    bindings = {"schema": "fight_pair_bindings_v1", "windows": [
        {"name": "event", "generation": 0, "identity_reviewed": True, "continuity_reviewed": True,
         "review_note": "synthetic fixture; not actual person review",
         "people": dict(zip(["active1", "active2", "seated1", "seated2"], [p["track_id"] for p in people]))}]}
    mapping = {"source_pts_s": [231 + i / 30 for i in range(210)],
               "derived_pts_s": [i / 30 for i in range(210)]}
    manifest = {"original": {"video_sha256": original_sha, "video_member": "fixture.mp4",
                              "label_sha256": xml_sha},
                "video_sha256": derived_sha, "pts_mapping_path": str(tmp_path / "mapping.json"),
                "frame_count": 210}
    report = {"schema": "fight_pose_capture_v1", "resolution": [1920, 1080],
              "person_pose_confidence": 0.5, "pose_scope": "full_frame_before_fall_postfilters",
              "original_video_sha256": original_sha, "capture_video_sha256": derived_sha,
              "frames": len(frames)}
    reserved = {"rows": [{"video_sha256": "f" * 64, "video_member": "reserved.mp4"}]}
    state = dict(frames=frames, labels=labels, bindings=bindings, mapping=mapping,
                 manifest=manifest, report=report, reserved=reserved)

    def save():
        write_json(tmp_path / "mapping.json", mapping)
        manifest["pts_mapping_sha256"] = file_sha256(tmp_path / "mapping.json")
        write_json(tmp_path / "manifest.json", manifest)
        report["inputs"] = [{"path": str(tmp_path / "manifest.json"),
                             "sha256": file_sha256(tmp_path / "manifest.json")}]
        capture = capture_dir / "pose_frames.jsonl"
        capture.write_text("".join(json.dumps(f) + "\n" for f in frames))
        report["capture_sha256"] = bindings["capture_sha256"] = file_sha256(capture)
        write_json(capture_dir / "report.json", report)
        write_json(tmp_path / "labels.json", labels)
        bindings["labels_sha256"] = file_sha256(tmp_path / "labels.json")
        write_json(tmp_path / "bindings.json", bindings)
        write_json(tmp_path / "reserved.json", reserved)

    state["save"] = save
    state["args"] = (capture_dir, tmp_path / "labels.json", tmp_path / "bindings.json",
                     tmp_path / "output", tmp_path / "reserved.json")
    save()
    return state


def test_pair_labels_original_pts_and_remainders_reach_existing_training_loader(inputs):
    report = build_dataset(*inputs["args"])
    rows = load_development_rows(inputs["args"][3] / "pairs.jsonl", "train", inputs["reserved"])
    assert report["rows"] == 6
    assert report["positive_rows"] == report["negative_rows"] == 3
    assert report["source_videos"] == report["groups"] == 1
    assert report["training_executed"] is False
    assert [len(r["frames"]) for r in rows] == [48, 48, 9, 48, 48, 9]
    assert [r["label"] for r in rows] == [1, 1, 1, 0, 0, 0]
    assert rows[0]["pair_ids"] == ["18446744073709551614", "B"]
    assert rows[3]["pair_ids"] == ["C", "D"]
    for row in rows:
        assert row["sequence"].shape == (48, 139)
        for frame in row["frames"]:
            assert set(p["track_id"] for p in frame["people"]) == set(row["pair_ids"])
            assert frame["pts_s"] == pytest.approx(231 + frame["capture_pts_ns"] / 1e9)
            assert "pts_ns" not in frame
    assert rows[1]["frames"][0]["source_frame_index"] == 96
    with pytest.raises(ValueError, match="overlap"):
        validate_development_split(rows, rows)
    before = (inputs["args"][3] / "pairs.jsonl").read_bytes()
    with pytest.raises(FileExistsError):
        build_dataset(*inputs["args"])
    assert (inputs["args"][3] / "pairs.jsonl").read_bytes() == before


@pytest.mark.parametrize("case,match", [
    ("group", "grouping"), ("split", "grouping"), ("label", "must be reviewed"),
    ("label_type", "integer"), ("identity", "identity"), ("continuity", "continuity"),
    ("unknown_alias", "aliases"), ("reused_id", "distinct"), ("absent_id", "both selected"),
    ("generation", "generation"), ("duplicate_id", "duplicate"),
    ("wrong_source", "source mismatch"), ("reserved_hash", "reserved evaluation"),
    ("reserved_archive", "reserved evaluation"), ("reserved_flag", "reserved evaluation"),
    ("empty_reserved", "non-empty"), ("mapping", "offset changed"),
    ("unmapped_pts", "no unique"), ("boundary_gap", "continuous"),
    ("duplicate_binding", "exactly one"), ("duplicate_pair", "duplicate or invalid pair"),
    ("confidence", "contract/hash"), ("group_evidence", "group_evidence"),
])
def test_invalid_or_unreviewed_inputs_do_not_create_dataset(inputs, case, match):
    labels, bindings, frames = inputs["labels"], inputs["bindings"], inputs["frames"]
    binding = bindings["windows"][0]
    pair = labels["windows"][0]["pair_annotations"][0]
    if case == "group":
        labels["grouping_verified"] = False
    elif case == "split":
        labels["split"] = None
    elif case == "label":
        pair["label_reviewed"] = False
    elif case == "label_type":
        pair["label"] = True
    elif case == "identity":
        binding["identity_reviewed"] = False
    elif case == "continuity":
        binding["continuity_reviewed"] = False
    elif case == "unknown_alias":
        binding["people"]["stranger"] = "Z"
    elif case == "reused_id":
        binding["people"]["active2"] = binding["people"]["active1"]
    elif case == "absent_id":
        binding["people"]["active2"] = "absent"
    elif case == "generation":
        frames[48]["generation"] = 1
        frames[49:]=[dict(f, generation=1) for f in frames[49:]]
    elif case == "duplicate_id":
        frames[0]["people"] = frames[0]["people"] + [frames[0]["people"][0]]
    elif case == "wrong_source":
        labels["source_sha256"] = "5" * 64
    elif case == "reserved_hash":
        inputs["reserved"]["rows"][0]["video_sha256"] = labels["source_sha256"]
    elif case == "reserved_archive":
        labels["archive_filekey"] = 49753
    elif case == "reserved_flag":
        labels["evaluation_reserved"] = True
    elif case == "empty_reserved":
        inputs["reserved"]["rows"] = []
    elif case == "mapping":
        inputs["mapping"]["source_pts_s"][-1] += 0.01
    elif case == "unmapped_pts":
        frames[1]["pts_ns"] += 100000
        frames[1]["pts_s"] = frames[1]["pts_ns"] / 1e9
    elif case == "boundary_gap":
        del frames[48:58]
        inputs["report"]["frames"] = len(frames)
    elif case == "duplicate_binding":
        bindings["windows"].append(binding)
    elif case == "duplicate_pair":
        labels["windows"][0]["pair_annotations"].append(pair)
    elif case == "confidence":
        inputs["report"]["person_pose_confidence"] = 0.25
    elif case == "group_evidence":
        labels.pop("group_evidence")
    inputs["save"]()
    with pytest.raises(ValueError, match=match):
        build_dataset(*inputs["args"])
    assert not inputs["args"][3].exists()


@pytest.mark.parametrize("name", ["labels.json", "capture/pose_frames.jsonl", "mapping.json", "manifest.json"])
def test_changed_reviewed_files_are_rejected(inputs, name):
    path = inputs["args"][1].parent / name
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="hash"):
        build_dataset(*inputs["args"])
    assert not inputs["args"][3].exists()


@pytest.mark.parametrize("label", [0, 1])
def test_overlapping_pair_labels_need_review_even_if_classes_match(inputs, label):
    window = copy.deepcopy(inputs["labels"]["windows"][0])
    window["name"] = "overlap"
    window["pair_annotations"][0]["label"] = label
    inputs["labels"]["windows"].append(window)
    binding = copy.deepcopy(inputs["bindings"]["windows"][0])
    binding["name"] = "overlap"
    inputs["bindings"]["windows"].append(binding)
    inputs["save"]()
    with pytest.raises(ValueError, match="overlapping windows"):
        build_dataset(*inputs["args"])
    assert not inputs["args"][3].exists()


def test_nonfinite_masked_coordinates_do_not_leave_partial_output(inputs):
    person = copy.deepcopy(inputs["frames"][0]["people"][0])
    person["confidence"] = 0.49
    person["keypoints"][0][0] = float("nan")
    inputs["frames"][0]["people"] = [person] + inputs["frames"][0]["people"][1:]
    inputs["save"]()
    with pytest.raises(ValueError, match="JSON compliant"):
        build_dataset(*inputs["args"])
    assert not inputs["args"][3].exists()
