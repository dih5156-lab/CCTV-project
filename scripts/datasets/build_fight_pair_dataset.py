#!/usr/bin/env python3
"""검수한 사람 쌍·추적ID·원본 PTS를 연결해 오프라인 학습 입력을 만든다."""

from __future__ import annotations

import argparse
import json
import math
import sys
from bisect import bisect_left
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.datasets.export_fight_pose_capture import file_sha256  # noqa: E402
from scripts.datasets.train_fight_pair_tcn import (  # noqa: E402
    RESERVED_MANIFEST,
    validate_development_row,
)
from src.core.ai.fight_temporal_model import (  # noqa: E402
    FEATURE_SCHEMA,
    SEQUENCE_LENGTH,
)


def checked_json(path: Path, expected_sha: str) -> dict:
    """검수 당시 파일과 현재 파일이 같은지 먼저 확인한다."""
    if file_sha256(path) != expected_sha:
        raise ValueError(f"hash mismatch: {path}")
    return json.loads(path.read_text())


def source_frames(capture_dir: Path, labels: dict, bindings: dict) -> tuple[list[dict], dict]:
    """추론 관측 PTS를 검증된 원본 프레임 시각에 연결하며 보간하지 않는다."""
    report = json.loads((capture_dir / "report.json").read_text())
    capture_path = capture_dir / "pose_frames.jsonl"
    if (report.get("schema") != "fight_pose_capture_v1"
            or report.get("resolution") != [1920, 1080]
            or report.get("person_pose_confidence") != 0.5
            or report.get("pose_scope") != "full_frame_before_fall_postfilters"
            or file_sha256(capture_path) != report.get("capture_sha256")
            or report["capture_sha256"] != bindings.get("capture_sha256")):
        raise ValueError("capture contract/hash mismatch")
    reference = report["inputs"][0]
    manifest = checked_json(Path(reference["path"]), reference["sha256"])
    if (labels["source_sha256"] != report["original_video_sha256"]
            or labels["source_sha256"] != manifest["original"]["video_sha256"]
            or labels["source_video_member"] != manifest["original"]["video_member"]
            or labels["source_label_sha256"] != manifest["original"]["label_sha256"]
            or labels["input_sha256"] != report["capture_video_sha256"]
            or labels["input_sha256"] != manifest["video_sha256"]):
        raise ValueError("label/capture original or derived source mismatch")
    mapping = checked_json(Path(manifest["pts_mapping_path"]), manifest["pts_mapping_sha256"])
    original, derived = mapping["source_pts_s"], mapping["derived_pts_s"]
    if not original or len(original) != len(derived) or len(original) != manifest["frame_count"]:
        raise ValueError("PTS mapping frame count mismatch")
    for values in (original, derived):
        if (any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in values)
                or any(b <= a for a, b in zip(values, values[1:]))):
            raise ValueError("PTS mapping must be finite and strictly increasing")
    offset = original[0] - derived[0]
    if any(abs(a - b - offset) > 2e-6 for a, b in zip(original, derived)):
        raise ValueError("PTS mapping offset changed")
    frames = [json.loads(line) for line in capture_path.read_text().splitlines() if line.strip()]
    if not frames or len(frames) != report["frames"]:
        raise ValueError("capture frame count mismatch")
    previous_pts, previous_number, previous_index = -1, -1, -1
    previous_generation, source_id = 0, frames[0]["source_id"]
    for frame in frames:
        pts, number, generation = frame["pts_ns"], frame["frame_num"], frame["generation"]
        if (frame.get("schema") != "fight_pose_capture_v1"
                or frame["camera_id"] != f"capture:{labels['source_sha256']}"
                or type(frame["source_id"]) is not int or frame["source_id"] < 0
                or frame["source_id"] != source_id
                or type(pts) is not int or not previous_pts < pts < 2**64 - 1
                or type(number) is not int or number <= previous_number
                or type(generation) is not int or generation < previous_generation
                or type(frame["pts_s"]) not in (int, float)
                or not math.isfinite(frame["pts_s"])
                or abs(frame["pts_s"] - pts / 1e9) > 1e-9):
            raise ValueError("capture identity/PTS discontinuity")
        ids = [person["track_id"] for person in frame["people"]]
        if any(not isinstance(i, str) or not i.strip() for i in ids) or len(ids) != len(set(ids)):
            raise ValueError("duplicate or invalid capture person ID")
        # 추론 간격/누락으로 frame_num과 원본 프레임 번호가 다를 수 있으므로 PTS로 대조한다.
        pos = bisect_left(derived, pts / 1e9)
        index = min((i for i in (pos - 1, pos) if 0 <= i < len(derived)),
                    key=lambda i: abs(derived[i] - pts / 1e9))
        if abs(derived[index] - pts / 1e9) > 2e-6 or index <= previous_index:
            raise ValueError("capture PTS has no unique derived frame match")
        frame["pts_s"] = original[index]
        frame["capture_pts_ns"] = frame.pop("pts_ns")
        frame["source_frame_index"] = index
        previous_pts, previous_number, previous_index = pts, number, index
        previous_generation = generation
    return frames, report


def build_dataset(capture_dir: Path, labels_path: Path, bindings_path: Path,
                  output_dir: Path, reserved_path: Path = RESERVED_MANIFEST) -> dict:
    """확인되지 않은 정답·인물 연결·분할은 거절하고 기존 출력은 덮어쓰지 않는다."""
    if output_dir.exists():
        raise FileExistsError(output_dir)
    bindings = json.loads(bindings_path.read_text())
    labels = checked_json(labels_path, bindings.get("labels_sha256"))
    if (bindings.get("schema") != "fight_pair_bindings_v1"
            or labels.get("schema") != "fight_pair_window_labels_v1"
            or labels.get("scope") != "development_only_not_reserved_evaluation"
            or labels.get("grouping_verified") is not True
            or labels.get("split") not in ("train", "validation")):
        raise ValueError("reviewed development grouping/split and schemas required")
    reserved = json.loads(reserved_path.read_text())
    if not reserved.get("rows"):
        raise ValueError("non-empty reserved evaluation manifest required")
    frames, capture_report = source_frames(capture_dir, labels, bindings)
    windows = labels["windows"]
    names = [w["name"] for w in windows]
    bound_names = [w["name"] for w in bindings["windows"]]
    if not names or len(names) != len(set(names)) or sorted(names) != sorted(bound_names):
        raise ValueError("exactly one binding per label window required")
    by_name = {w["name"]: w for w in bindings["windows"]}
    rows = []
    reviewed_intervals = {}
    for window in windows:
        binding = by_name[window["name"]]
        if (binding.get("identity_reviewed") is not True
                or binding.get("continuity_reviewed") is not True
                or not isinstance(binding.get("review_note"), str)
                or not binding["review_note"].strip()
                or type(binding.get("generation")) is not int):
            raise ValueError("reviewed pair identity and continuity required")
        pairs, people = window["pair_annotations"], binding["people"]
        aliases = [alias for pair in pairs for alias in pair["participants"]]
        if (not pairs or set(aliases) != set(people)
                or any(not isinstance(i, str) or not i.strip() for i in people.values())
                or len(set(people.values())) != len(people)):
            raise ValueError("distinct pose IDs for all reviewed participant aliases required")
        start, end = window["requested_source_interval_s"]
        if (any(type(x) not in (int, float) or not math.isfinite(x) for x in (start, end))
                or not 0 <= start < end):
            raise ValueError("invalid source label interval")
        selected = [f for f in frames if start <= f["pts_s"] < end]
        if (not selected or any(f["generation"] != binding["generation"] for f in selected)
                or any(b["pts_s"] - a["pts_s"] > 0.5 for a, b in zip(selected, selected[1:]))):
            raise ValueError("window has no continuous capture in the reviewed generation")
        seen_pairs = set()
        for pair_number, pair in enumerate(pairs):
            pair_ids = [people[alias] for alias in pair["participants"]]
            pair_key = tuple(sorted(pair_ids))
            if len(pair_ids) != 2 or len(set(pair_ids)) != 2 or pair_key in seen_pairs:
                raise ValueError("duplicate or invalid pair annotation")
            seen_pairs.add(pair_key)
            intervals = reviewed_intervals.setdefault((binding["generation"], pair_key), [])
            if any(start < old_end and old_start < end for old_start, old_end in intervals):
                raise ValueError("overlapping windows for the same pair require label review")
            intervals.append((start, end))
            if pair.get("label_scope") != "development_pair_window_only":
                raise ValueError("pair-specific reviewed label scope required")
            # 한 화면의 양성 라벨이 주변 비참여자에게 전파되지 않게 지정한 쌍만 남긴다.
            pair_frames = [{"pts_s": f["pts_s"], "capture_pts_ns": f["capture_pts_ns"],
                            "frame_num": f["frame_num"], "source_frame_index": f["source_frame_index"],
                            "generation": f["generation"],
                            "people": [p for p in f["people"] if p["track_id"] in pair_ids]}
                           for f in selected]
            for first in range(0, len(pair_frames), SEQUENCE_LENGTH):
                row = {"schema": FEATURE_SCHEMA, "split": labels["split"],
                       "resolution": [1920, 1080], "person_pose_confidence": 0.5,
                       "label_reviewed": pair.get("label_reviewed"), "label": pair["label"],
                       "grouping_verified": True, "group_id": labels["conservative_group"],
                       "group_evidence": labels.get("group_evidence"),
                       "clip_id": f"{labels['source_sha256']}:{window['name']}:{pair_number}:{first}",
                       "source_id": labels["source_video_member"], "source_sha256": labels["source_sha256"],
                       "dataset_id": labels.get("dataset_id"), "archive_filekey": labels.get("archive_filekey"),
                       "data_kind": "video", "evaluation_reserved": labels.get("evaluation_reserved"),
                       "pair_ids": pair_ids, "frames": pair_frames[first:first + SEQUENCE_LENGTH],
                       "label_window": window["name"], "labels_sha256": bindings["labels_sha256"],
                       "bindings_sha256": file_sha256(bindings_path),
                       "capture_sha256": capture_report["capture_sha256"]}
                validate_development_row(row, labels["split"], reserved)
                row.pop("sequence")
                rows.append(row)
    serialized = "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows)
    output_dir.mkdir(parents=True, exist_ok=False)
    dataset_path = output_dir / "pairs.jsonl"
    dataset_path.write_text(serialized)
    report = {"schema": FEATURE_SCHEMA, "rows": len(rows),
              "positive_rows": sum(r["label"] == 1 for r in rows),
              "negative_rows": sum(r["label"] == 0 for r in rows),
              "source_videos": 1, "groups": 1, "split": labels["split"],
              "training_executed": False, "independent_evaluation": False,
              "dataset_sha256": file_sha256(dataset_path),
              "inputs": [{"path": str(p), "sha256": file_sha256(p)} for p in
                         (labels_path, bindings_path, capture_dir / "report.json", reserved_path)],
              "remaining": ["별도 원본·촬영 그룹에서 양쪽 클래스 개발 분할 검증", "실영상 학습·독립 평가"]}
    (output_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture-dir", "labels", "bindings", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build_dataset(args.capture_dir, args.labels, args.bindings, args.output_dir),
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
