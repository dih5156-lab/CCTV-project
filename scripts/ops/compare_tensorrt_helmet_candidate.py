"""봉인된 헬멧 평가세트로 두 장비별 B1 엔진의 동일 입력 결과를 집계한다."""

import argparse
import hashlib
import json
import os
import sys
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from .compare_tensorrt_pose_candidate import letterbox_pose, load_runtime
    from .evaluate_detection import Box, match_detections, merge_counts, yolo_to_xyxy
else:
    from compare_tensorrt_pose_candidate import letterbox_pose, load_runtime
    from evaluate_detection import Box, match_detections, merge_counts, yolo_to_xyxy

from src.core._yolo_postprocess import detections_from_yolo_output

LABELS = ["helmet", "head"]
SHAPE = [1, 3, 320, 320]


def sealed_inputs(dataset, manifest):
    checks = json.loads(manifest.read_text(encoding="utf-8"))["plan"]["sha256"]
    prefix = "data/eval/helmet/images/"
    names = sorted(key[len(prefix):] for key in checks if key.startswith(prefix))
    if len(names) != 100 or any(Path(name).name != name for name in names):
        raise ValueError("봉인된 이미지 100장이 필요합니다.")
    for name in names:
        label = Path(name).with_suffix(".txt").name
        image_data = (dataset / "images" / name).read_bytes()
        label_data = (dataset / "labels" / label).read_bytes()
        if (hashlib.sha256(image_data).hexdigest() != checks[prefix + name] or
                hashlib.sha256(label_data).hexdigest() != checks["data/eval/helmet/labels/" + label]):
            raise ValueError("평가 입력 SHA256 불일치")
        frame = cv2.imdecode(np.frombuffer(image_data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("평가 이미지 디코딩 실패")
        height, width = frame.shape[:2]
        truth = []
        for row in label_data.decode().splitlines():
            key, *box = row.split()
            if key not in ("0", "1") or len(box) != 4:
                raise ValueError("헬멧 평가 라벨 형식 불일치")
            truth.append(Box(LABELS[int(key)], yolo_to_xyxy(list(map(float, box)), width, height)))
        yield frame, truth


def decode(output, width, height):
    if output.shape != (1, 6, 2100) or not np.isfinite(output).all():
        raise ValueError("헬멧 B1 출력 shape 또는 유한값 검증 실패")
    rows = detections_from_yolo_output(
        output, task="detect", gie_id=2, labels=LABELS, frame_width=width, frame_height=height,
        confidence_threshold=0.65, class_ids_filter={0, 1}, input_size=320, iou_threshold=0.45,
        max_detections=100, fall_checker=lambda *_: False, person_pose_validator=lambda _: True,
    )
    boxes = []
    for row in rows:
        x, y, w, h = row["box"]
        boxes.append(Box(row["label"], (x, y, x + w, y + h), row["confidence"]))
    return boxes


def compare(args):
    reference_counts, candidate_counts, paired_counts = {}, {}, {}
    raw_class_max = 0.0
    with ExitStack() as cleanup:
        models = []
        for path, expected in ((args.reference, args.reference_sha256), (args.candidate, args.candidate_sha256)):
            model = load_runtime(path, expected_sha256=expected)
            cleanup.callback(model["adapter"].close)
            if model["details"]["profile"] != [SHAPE] * 3:
                raise ValueError("헬멧 엔진 B1 최적화 프로필 불일치")
            models.append(model)
        for frame, truth in sealed_inputs(args.dataset, args.dataset_manifest):
            height, width = frame.shape[:2]
            tensor = letterbox_pose(frame, 320, padding=0)
            outputs = [model["adapter"].run_named(tensor)["output"] for model in models]
            reference, candidate = [decode(output, width, height) for output in outputs]
            raw_class_max = max(raw_class_max, float(np.max(np.abs(outputs[0][:, 4:] - outputs[1][:, 4:]))))
            merge_counts(reference_counts, match_detections(reference, truth, 0.5))
            merge_counts(candidate_counts, match_detections(candidate, truth, 0.5))
            merge_counts(paired_counts, match_detections(candidate, reference, 0.5))
        details = [model["details"] for model in models]
    # 두 엔진이 같은 오검출만 낸 경우와 이미지별 누락·추가가 서로 상쇄된 경우를 모두 거른다.
    passed = (reference_counts == candidate_counts and all(
        candidate_counts.get(label, {}).get("tp", 0) > 0 and paired_counts.get(label, {}).get("tp", 0) > 0 and
        paired_counts[label]["fp"] == paired_counts[label]["fn"] == 0
        for label in LABELS
    ))
    return {"passed": passed, "images": 100, "confidence": 0.65, "match_iou": 0.5,
            "engines": details, "reference": reference_counts, "candidate": candidate_counts,
            "paired": paired_counts, "class_score_max_abs": raw_class_max}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "candidate", "dataset", "dataset-manifest"):
        parser.add_argument("--" + name, required=True, type=Path)
    for name in ("reference-sha256", "candidate-sha256"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    # Jetson의 네이티브 TensorRT도 stdout에 진단문을 쓰므로 별도 파일 기술자로 JSON만 전달한다.
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8") as report:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        result = compare(args)
        print(json.dumps(result, ensure_ascii=False), file=report)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
