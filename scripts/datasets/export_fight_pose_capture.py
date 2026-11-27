#!/usr/bin/env python3
"""기존 GPU 원시 Pose 캡처를 1080p·0.5의 라벨 없는 다인 자세 기록으로 변환한다."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.core._deepstream_event_factory import detections_to_events  # noqa: E402
from src.core._synthetic_object_ids import SyntheticObjectIdAssigner  # noqa: E402
from src.core._yolo_postprocess import detections_from_yolo_output  # noqa: E402
from src.core.events import EventType  # noqa: E402


def file_sha256(path: Path) -> str:
    """원본 영상을 통째로 메모리에 올리지 않고 출처 해시를 확인한다."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def convert_frames(metadata: list[dict], arrays, *, original_sha256: str,
                   input_size: int) -> list[dict]:
    """검출 순서 대신 추적ID를 보존하되 IoU 임시ID를 검수된 인물로 간주하지 않는다."""
    if not re.fullmatch(r"[a-f0-9]{64}", original_sha256):
        raise ValueError("original video SHA256 is required")
    if type(input_size) is not int or input_size <= 0:
        raise ValueError("explicit positive network input size required")
    if not metadata:
        raise ValueError("capture contains no observations")
    keys = [row["key"] for row in metadata]
    if len(keys) != len(set(keys)) or set(keys) != set(arrays):
        raise ValueError("duplicate or unmatched raw frame keys")
    tracker = SyntheticObjectIdAssigner(track_iou=0.3, track_timeout=0.5)
    camera = f"capture:{original_sha256}"
    frames = []
    previous_pts, previous_number, source_id = None, None, None
    generation = 0
    for row in metadata:
        pts, number, source = row["pts_ns"], row["frame_num"], row["source_id"]
        if (type(pts) is not int or not 0 <= pts < 2**64 - 1
                or type(number) is not int or number < 0
                or type(source) is not int or source < 0):
            raise ValueError("invalid PTS/frame/source identity")
        if previous_pts is not None and (pts <= previous_pts or number <= previous_number):
            raise ValueError("capture observations must have strictly increasing PTS/frame numbers")
        if source_id is not None and source != source_id:
            raise ValueError("mixed camera source IDs require separate captures")
        if (row["frame_width"], row["frame_height"]) != (1920, 1080):
            raise ValueError("capture resolution must be full-frame 1920x1080")
        if (row.get("network_width"), row.get("network_height")) != (input_size, input_size):
            raise ValueError("network dimensions must match the recorded engine input")
        if previous_pts is not None and pts - previous_pts > 500_000_000:
            generation += 1
        source_id, previous_pts, previous_number = source, pts, number
        raw = np.asarray(arrays[row["key"]])
        if (raw.ndim != 2 or raw.shape[1] != 56 or not np.isfinite(raw).all()
                or row["rows_saved"] != len(raw)):
            raise ValueError("raw Pose rows must be finite Nx56 and match capture counts")
        # 소수 제안의 Nx56 배열을 축 자동 판별기가 뒤집지 않도록 0점 제안만 덧댄다.
        padded = np.zeros((max(56, len(raw)), 56), dtype=np.float32)
        padded[:len(raw)] = raw
        detections = detections_from_yolo_output(
            padded, task="pose", gie_id=1, labels=["person"], frame_width=1920,
            frame_height=1080, confidence_threshold=0.5, class_ids_filter={0},
            input_size=input_size, iou_threshold=0.45, max_detections=100,
            # 싸움용 자료를 낙상/기립 자세 규칙으로 먼저 거르면 학습 입력이 편향된다.
            fall_checker=lambda *_: False, person_pose_validator=lambda _: True,
        )
        events = detections_to_events(
            detections, camera_name=camera, source_id=source, frame_num=number,
            timestamp_factory=lambda: pts / 1e9, event_type_for_label=lambda _: EventType.PERSON,
            frame_width=1920, frame_height=1080,
        )
        for event in events:
            event.metadata["frame_identity"] = {
                "camera_id": camera, "generation": generation, "source_pts_ns": pts,
                "source_id": source, "frame_num": number,
            }
        events = tracker.assign(camera, events)
        people = [{"track_id": str(event.object_id), "confidence": event.confidence,
                   "bbox_xyxy": [event.x, event.y, event.x + event.width, event.y + event.height],
                   "keypoints": event.keypoints} for event in events]
        if len({p["track_id"] for p in people}) != len(people):
            raise ValueError("duplicate person IDs in one frame")
        frames.append({"schema": "fight_pose_capture_v1", "camera_id": camera,
                       "generation": generation, "source_id": source, "frame_num": number,
                       "pts_ns": pts, "pts_s": pts / 1e9, "people": people})
    return frames


def export_capture(trial_dir: Path, output_dir: Path) -> dict:
    """기존 독립 GPU 시험의 원본/파생 영상 해시를 확인하고 미라벨 기록만 저장한다."""
    manifest_path = trial_dir / "manifest.json"
    raw_dir = trial_dir / "output"
    manifest = json.loads(manifest_path.read_text())
    proof_path = raw_dir / "runtime_proof.json"
    proof = json.loads(proof_path.read_text())
    metadata_path, arrays_path = raw_dir / "raw_pose_frames.json", raw_dir / "raw_pose_rows.npz"
    original_path = Path(manifest["original"]["video_path"])
    derived_path = Path(manifest["derived_video_path"])
    original_sha = file_sha256(original_path)
    if (original_sha != manifest["original"]["video_sha256"]
            or file_sha256(derived_path) != manifest["video_sha256"]):
        raise ValueError("source/derived video hash mismatch")
    if not re.fullmatch(r"[a-f0-9]{64}", proof["engine_sha256"]):
        raise ValueError("recorded engine hash required")
    metadata = json.loads(metadata_path.read_text())
    with np.load(arrays_path, allow_pickle=False) as arrays:
        frames = convert_frames(metadata, arrays, original_sha256=original_sha,
                                input_size=proof["input_size"])
    output_dir.mkdir(parents=True, exist_ok=False)
    capture_path = output_dir / "pose_frames.jsonl"
    capture_path.write_text("".join(json.dumps(frame, ensure_ascii=False) + "\n" for frame in frames))
    report = {
        "schema": "fight_pose_capture_v1", "training_ready": False, "label_generated": False,
        "scope": "saved_gpu_pose_cpu_decode_only", "resolution": [1920, 1080],
        "person_pose_confidence": 0.5, "network_input_size": proof["input_size"],
        "engine_sha256": proof["engine_sha256"], "original_video_sha256": original_sha,
        "capture_video_sha256": manifest["video_sha256"],
        "track_origin": "iou_temporary_requires_identity_review",
        "pose_scope": "full_frame_before_fall_postfilters",
        "frames": len(frames), "frames_with_two_or_more_people": sum(len(f["people"]) >= 2 for f in frames),
        "detections": sum(len(f["people"]) for f in frames),
        "generations": len({f["generation"] for f in frames}),
        "inputs": [{"path": str(p), "sha256": file_sha256(p)}
                   for p in (manifest_path, proof_path, metadata_path, arrays_path)],
        "capture_sha256": file_sha256(capture_path),
        "remaining": ["별도 개발 자료/라벨·배우/촬영 그룹 검수", "임시ID 교차/가림 검수·2인 창 선택",
                      "fight_pair_pose_v1 학습 입력 승격", "실영상 학습/독립 평가"],
    }
    (output_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = export_capture(args.trial_dir, args.output_dir)
    print(json.dumps({key: report[key] for key in
                      ("scope", "frames", "detections", "training_ready")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
