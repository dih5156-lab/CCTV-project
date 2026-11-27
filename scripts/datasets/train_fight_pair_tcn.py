#!/usr/bin/env python3
"""검수한 두 사람 자세 JSONL에서 오프라인 싸움 TCN 후보를 학습한다."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.core.ai.fight_temporal_model import (  # noqa: E402
    FEATURE_SCHEMA,
    POSE_CONFIDENCE,
    SEQUENCE_LENGTH,
    PairPoseTCN,
    encode_pair_sequence,
)

RESERVED_MANIFEST = PROJECT_ROOT / "docs/planning/evidence/fight_candidate_pool_20261015.json"


def validate_development_row(row: dict, split: str, reserved: dict) -> dict:
    """직접 학습과 관절·라벨 연결에서 같은 출처/정답/특징 검증을 사용한다."""
    reserved_hashes = {item["video_sha256"] for item in reserved["rows"]}
    reserved_names = {Path(item["video_member"]).name for item in reserved["rows"]}
    if not isinstance(row, dict):
        raise ValueError("expected an object")
    if (row.get("schema") != FEATURE_SCHEMA or row.get("split") != split
            or row.get("resolution") != [1920, 1080]
            or row.get("person_pose_confidence") != POSE_CONFIDENCE):
        raise ValueError("schema/split/resolution/confidence contract mismatch")
    if row.get("label_reviewed") is not True or row.get("grouping_verified") is not True:
        raise ValueError("label and actor/session grouping must be reviewed")
    if type(row.get("label")) is not int or row["label"] not in (0, 1):
        raise ValueError("label must be integer 0 (non-fight) or 1 (fight)")
    for key in ("clip_id", "source_id", "source_sha256", "group_id", "group_evidence"):
        if not isinstance(row.get(key), str) or not row[key].strip():
            raise ValueError(f"{key} must be a non-empty string")
    if not re.fullmatch(r"[a-f0-9]{64}", row["source_sha256"]):
        raise ValueError("source_sha256 must identify the original video")
    if row.get("data_kind") not in ("video", "synthetic"):
        raise ValueError("data_kind must be video or synthetic")
    # 원본 해시를 받아 자르기·리사이즈로 평가 예약 검사를 우회하지 못하게 한다.
    for key in ("dataset_id", "archive_filekey"):
        if key in row and type(row[key]) is not int:
            raise ValueError(f"{key} must be an integer when supplied")
    if (row["source_sha256"] in reserved_hashes
            or Path(row["source_id"]).name in reserved_names
            or row.get("evaluation_reserved") is not False
            or (row.get("dataset_id") == 171 and row.get("archive_filekey") == 49753)):
        raise ValueError("reserved evaluation source cannot enter development training")
    row["sequence"] = encode_pair_sequence(row["frames"], row["pair_ids"])
    return row


def load_development_rows(path: Path, split: str, reserved: dict) -> list[dict]:
    """평가 예약·미검수 입력을 거절하고 양쪽 클래스가 있는 개발 자료를 읽는다."""
    rows = [validate_development_row(json.loads(line), split, reserved)
            for line in path.read_text().splitlines() if line.strip()]
    if {row["label"] for row in rows} != {0, 1}:
        raise ValueError(f"{split} must include reviewed fight and non-fight examples")
    if len({row["clip_id"] for row in rows}) != len(rows):
        raise ValueError("duplicate clip_id")
    return rows


def validate_development_split(training: list[dict], validation: list[dict]) -> None:
    """개발 검증도 동일 원본·촬영 그룹을 공유하지 않도록 검사한다."""
    for key in ("clip_id", "source_id", "source_sha256", "group_id"):
        if {r[key] for r in training} & {r[key] for r in validation}:
            raise ValueError(f"training/validation overlap: {key}")
    if len({r["data_kind"] for r in training + validation}) != 1:
        raise ValueError("synthetic checks cannot be mixed with real video training")


def train_candidate(training: list[dict], validation: list[dict], *, epochs: int = 30,
                    channels: int = 32, seed: int = 20261015,
                    device: str = "cpu") -> tuple[dict, dict]:
    """고정한 개발 분할로 학습하고 검증 손실이 가장 작은 후보를 반환한다."""
    validate_development_split(training, validation)
    if epochs < 1 or channels < 1 or device not in ("cpu", "cuda"):
        raise ValueError("positive epochs/channels and explicit cpu/cuda device required")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable; CPU fallback is not implicit")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = PairPoseTCN(channels=channels).to(device)
    train_x = torch.from_numpy(np.stack([r["sequence"] for r in training])).to(device)
    val_x = torch.from_numpy(np.stack([r["sequence"] for r in validation])).to(device)
    train_y = torch.tensor([r["label"] for r in training], dtype=torch.float32, device=device)
    val_y = torch.tensor([r["label"] for r in validation], dtype=torch.float32, device=device)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    history = []
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(training), device=device)
        total_loss = 0.0
        for batch in order.split(16):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(train_x[batch]), train_y[batch])
            if not torch.isfinite(loss):
                raise ValueError("non-finite training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            total_loss += float(loss.detach()) * len(batch)
        model.eval()
        with torch.inference_mode():
            val_loss = float(loss_fn(model(val_x), val_y))
        if not np.isfinite(val_loss):
            raise ValueError("non-finite validation loss")
        history.append({"epoch": epoch + 1, "train_loss": total_loss / len(training),
                        "validation_loss": val_loss})
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch + 1
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        probabilities = model(val_x).sigmoid().cpu().numpy()
    predicted = probabilities >= 0.5
    actual = val_y.cpu().numpy().astype(bool)
    tp = int((predicted & actual).sum())
    fp = int((predicted & ~actual).sum())
    fn = int((~predicted & actual).sum())
    tn = int((~predicted & ~actual).sum())
    checkpoint = {"schema": FEATURE_SCHEMA, "model_type": "fight_pair_tcn",
                  "state_dict": best_state, "channels": channels,
                  "sequence_length": SEQUENCE_LENGTH, "person_pose_confidence": POSE_CONFIDENCE,
                  "decision_threshold": 0.5, "seed": seed, "best_epoch": best_epoch,
                  "data_kind": training[0]["data_kind"], "production_approved": False}
    report = {k: v for k, v in checkpoint.items() if k != "state_dict"}
    report.update({"device": device, "epochs": epochs, "history": history,
                   "training_windows": len(training), "validation_windows": len(validation),
                   "training_groups": len({r["group_id"] for r in training}),
                   "validation_groups": len({r["group_id"] for r in validation}),
                   "scope": "synthetic_pipeline_check" if training[0]["data_kind"] == "synthetic"
                   else "development_window_metrics_not_independent_event_evaluation",
                   "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                   "window_f1": 2 * tp / max(1, 2 * tp + fp + fn),
                   "window_specificity": tn / max(1, tn + fp),
                   "validation_predictions": [
                       {"clip_id": r["clip_id"], "label": r["label"], "score": float(p)}
                       for r, p in zip(validation, probabilities)]})
    return checkpoint, report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    reserved = json.loads(RESERVED_MANIFEST.read_text())
    if not isinstance(reserved.get("rows"), list) or not reserved["rows"]:
        raise ValueError("reserved evaluation manifest must contain source rows")
    training = load_development_rows(args.train, "train", reserved)
    validation = load_development_rows(args.validation, "validation", reserved)
    validate_development_split(training, validation)
    # 기존 후보·운영 가중치를 덮어쓰지 않고 실패한 실행 디렉터리도 재사용하지 않는다.
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    checkpoint, report = train_candidate(training, validation, epochs=args.epochs, device=args.device)
    report["inputs"] = [{"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                        for p in (args.train, args.validation, RESERVED_MANIFEST)]
    model_path = args.output_dir / "candidate.pt"
    torch.save(checkpoint, model_path)
    report["checkpoint_sha256"] = hashlib.sha256(model_path.read_bytes()).hexdigest()
    (args.output_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"scope": report["scope"], "epochs": args.epochs,
                      "output_dir": str(args.output_dir), "production_approved": False}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
