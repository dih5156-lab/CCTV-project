"""오프라인 싸움 후보 학습을 위한 두 사람 자세 입력과 대칭 시계열 모델."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from src.core.ai.fall_temporal_model import FallTemporalTCN

POSE_CONFIDENCE = 0.5
SEQUENCE_LENGTH = 48
PERSON_FEATURES = 17 * 4 + 1
FRAME_FEATURES = PERSON_FEATURES * 2 + 1
FEATURE_SCHEMA = "fight_pair_pose_v1"


def encode_pair_sequence(frames: list[dict], pair_ids: list[str]) -> np.ndarray:
    """실제 PTS·인물 식별을 보존하고 미관측 관절은 값과 마스크를 함께 비운다."""
    if (len(pair_ids) != 2 or any(not isinstance(x, str) or not x.strip() for x in pair_ids)
            or pair_ids[0] == pair_ids[1]):
        raise ValueError("pair_ids must contain two distinct non-empty strings")
    if not 1 <= len(frames) <= SEQUENCE_LENGTH:
        raise ValueError("frames must contain 1..48 observations; segment before encoding")
    sequence = np.zeros((SEQUENCE_LENGTH, FRAME_FEATURES), dtype=np.float32)
    previous_pts = None
    observed_pair = False
    for index, frame in enumerate(frames, start=SEQUENCE_LENGTH - len(frames)):
        pts = frame["pts_s"]
        if isinstance(pts, bool) or not isinstance(pts, (int, float)) or not np.isfinite(pts) or pts < 0:
            raise ValueError("pts_s must be a finite non-negative number")
        delta = 0.0 if previous_pts is None else pts - previous_pts
        # 단절을 보간하거나 순서를 정렬하면 실제 접촉 속도와 누락이 바뀐다.
        if previous_pts is not None and not 0 < delta <= 0.5:
            raise ValueError("PTS must increase with gaps <= 0.5s; segment at discontinuities")
        previous_pts = pts
        sequence[index, -1] = delta
        people = {}
        for person in frame["people"]:
            track_id = person["track_id"]
            if not isinstance(track_id, str) or not track_id.strip() or track_id in people:
                raise ValueError("track_id must be a unique non-empty string per frame")
            people[track_id] = person
        present = []
        for slot, track_id in enumerate(pair_ids):
            if track_id not in people:
                continue
            person = people[track_id]
            confidence = person["confidence"]
            if (isinstance(confidence, bool) or not isinstance(confidence, (int, float))
                    or not np.isfinite(confidence) or not 0 <= confidence <= 1):
                raise ValueError("person confidence must be finite in [0, 1]")
            if confidence < POSE_CONFIDENCE:
                continue
            bbox = np.asarray(person["bbox_xyxy"], dtype=np.float64)
            points = np.asarray(person["keypoints"], dtype=np.float64)
            if (bbox.shape != (4,) or not np.isfinite(bbox).all()
                    or not 0 <= bbox[0] < bbox[2] <= 1920
                    or not 0 <= bbox[1] < bbox[3] <= 1080):
                raise ValueError("bbox must be valid full-frame 1920x1080 xyxy coordinates")
            if (points.shape != (17, 3) or not np.isfinite(points).all()
                    or np.any((points[:, 2] < 0) | (points[:, 2] > 1))):
                raise ValueError("keypoints must be finite COCO17 x/y/confidence")
            valid = ((points[:, 2] >= POSE_CONFIDENCE)
                     & (points[:, 0] >= 0) & (points[:, 0] <= 1920)
                     & (points[:, 1] >= 0) & (points[:, 1] <= 1080))
            present.append((slot, bbox, points, valid))
        if not present:
            continue
        # 공통 중심/크기를 사용해야 각 사람의 독립 정규화로 상대 거리가 사라지지 않는다.
        center = np.mean([(box[:2] + box[2:]) / 2 for _, box, _, _ in present], axis=0)
        scale = max(float(box[3] - box[1]) for _, box, _, _ in present)
        observed_pair |= len(present) == 2 and all(mask.any() for _, _, _, mask in present)
        for slot, _, points, valid in present:
            offset = slot * PERSON_FEATURES
            encoded = sequence[index, offset:offset + 68].reshape(17, 4)
            encoded[valid, :2] = (points[valid, :2] - center) / scale
            encoded[valid, 2] = points[valid, 2]
            encoded[valid, 3] = 1.0
            sequence[index, offset + 68] = 1.0
    if not observed_pair:
        raise ValueError("at least one frame must observe keypoints of both selected people")
    if not np.isfinite(sequence).all():
        raise ValueError("encoded features must be finite")
    return sequence


class PairPoseTCN(nn.Module):
    """낙상 가중치 없이 신경망 구조만 재사용하고 인물 나열 순서의 영향을 없앤다."""

    def __init__(self, channels: int = 32) -> None:
        super().__init__()
        self.temporal = FallTemporalTCN(input_features=FRAME_FEATURES, channels=channels)

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        swapped = torch.cat((sequence[..., PERSON_FEATURES:2 * PERSON_FEATURES],
                             sequence[..., :PERSON_FEATURES], sequence[..., -1:]), dim=-1)
        return (self.temporal(sequence) + self.temporal(swapped)) * 0.5
