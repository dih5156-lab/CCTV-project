#!/usr/bin/env python3
"""AI Hub171 원본 ZIP의 라벨·영상·중복 후보를 오프라인으로 검사한다."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path, PurePosixPath

from PIL import Image


def seconds(value: str) -> float:
    """라벨 시각의 형식·범위를 확인하며 초로 변환한다."""
    # 실제171 라벨에 시:분:초와 분:초 표기가 혼재하므로 두 형식만 명시적으로 허용한다.
    if not re.fullmatch(r"(?:\d+:)?\d+:\d{2}(?:\.\d+)?", value):
        raise ValueError(f"invalid_time:{value}")
    parts = list(map(float, value.split(":")))
    hours, minutes, secs = parts if len(parts) == 3 else [0, *parts]
    if (len(parts) == 3 and minutes >= 60) or secs >= 60:
        raise ValueError(f"invalid_time:{value}")
    result = hours * 3600 + minutes * 60 + secs
    if not math.isfinite(result):
        raise ValueError(f"invalid_time:{value}")
    return result


def read_label(data: bytes, member: str) -> dict:
    """동작 라벨을 검사하되 인물 번호를 전역 배우 ID로 해석하지 않는다."""
    if len(data) > 2_000_000 or b"<!DOCTYPE" in data.upper():
        raise ValueError("unsafe_or_oversized_xml")
    root = ET.fromstring(data)
    filename = (root.findtext("filename") or "").strip()
    if filename != PurePosixPath(member).with_suffix(".mp4").name:
        raise ValueError("label_filename_mismatch")
    duration = seconds(root.findtext("header/duration", ""))
    fps = float(root.findtext("header/fps", "0"))
    frames = int(root.findtext("header/frames", "0"))
    width = int(root.findtext("size/width", "0"))
    height = int(root.findtext("size/height", "0"))
    if not math.isfinite(fps) or min(fps, frames, width, height, duration) <= 0:
        raise ValueError("invalid_video_dimensions_or_timing")
    start = seconds(root.findtext("event/starttime", ""))
    end = start + seconds(root.findtext("event/duration", ""))
    event = root.findtext("event/eventname", "").strip().lower()
    if event not in {"fight", "assault"} or not 0 <= start < end <= duration + 0.1:
        raise ValueError("invalid_event_interval_or_class")
    people = []
    actions = []
    last_action_frame = 0
    for person in root.findall("object"):
        name = person.findtext("objectname", "").strip()
        if not name or name in people:
            raise ValueError("invalid_local_participant_id")
        people.append(name)
        for action in person.findall("action"):
            action_name = action.findtext("actionname", "").strip().lower()
            if not action_name:
                raise ValueError("missing_action_name")
            # 접촉 라벨도 도움/장난일 수 있으므로 최종 싸움 정답으로 자동 승격하지 않는다.
            kind = ("contact_candidate" if action_name in {"pushing", "pulling", "punching", "kicking", "throwing"}
                    else {"threaten": "threat", "falldown": "fall"}.get(action_name, "unmapped"))
            for span in action.findall("frame"):
                first = int(span.findtext("start", "-1"))
                last = int(span.findtext("end", "-1"))
                if not 0 <= first <= last <= frames:
                    raise ValueError("action_frame_out_of_bounds")
                last_action_frame = max(last_action_frame, last)
                actions.append({"participant": name, "action_name": action_name, "kind": kind,
                                "start_frame": first, "end_frame": last})
    prefix = filename.split("_cam", 1)[0]
    if "_cam" not in filename or len(people) < 2:
        raise ValueError("missing_scene_prefix_or_participants")
    first_contact = min((a["start_frame"] for a in actions if a["kind"] == "contact_candidate"), default=None)
    # 0/1 시작 번호가 미확정이므로 명목FPS 양쪽 후보만 기록하고 원본 사건 시각은 보존한다.
    contact_times = None if first_contact is None else [max(0, first_contact - 1) / fps, first_contact / fps]
    location = root.findtext("header/location")
    location_match = re.search(r"_(place\d+)(?:_|\.)", filename, re.IGNORECASE)
    filename_location = location_match.group(1).upper() if location_match else None
    # 장소 충돌을 조용히 덮어쓰면 학습/평가 분리 근거가 틀어지므로 양쪽 값과 경고를 보존한다.
    metadata_conflicts = (["filename_label_location_mismatch"]
                          if filename_location and location and filename_location != location.strip().upper() else [])
    return {
        "filename": filename,
        "event_type": event,
        "event_start_s": start,
        "event_end_s": end,
        "label_time_text": {
            "video_duration": root.findtext("header/duration"),
            "event_start": root.findtext("event/starttime"),
            "event_duration": root.findtext("event/duration"),
        },
        "duration_s": duration,
        "fps": fps,
        "frames": frames,
        "width": width,
        "height": height,
        "participants": people,
        "last_action_frame": last_action_frame,
        "actions": actions,
        "action_audit": {
            "kind_counts": dict(Counter(a["kind"] for a in actions)),
            "first_contact_frame": first_contact,
            "first_contact_nominal_s_range": contact_times,
            "header_to_contact_delay_s_range": None if contact_times is None else [t - start for t in contact_times],
            "frame_index_base_verified": False,
            "ready_for_training_or_scoring": False,
            "policy": "위협·쓰러짐·접촉 후보를 구분. 미라벨 구간은 정상으로 간주하지 않으며 PTS/행동 경계 검수 전 자동 학습·채점 금지.",
        },
        "scene_group": f"nia2019:{event}:{prefix}",
        "location": location,
        "filename_location": filename_location,
        "metadata_conflicts": metadata_conflicts,
        "time_of_day": root.findtext("header/time"),
        "actor_identity_verified": False,
        "label_sha256": hashlib.sha256(data).hexdigest(),
    }


def inspect_media(path: Path, label: dict, preview_dir: Path, identity: str) -> dict:
    """CPU로 미디어 규격을 확인하며 학습·추론은 실행하지 않는다."""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,avg_frame_rate,nb_frames,duration:format=duration",
         "-of", "json", str(path)],
        capture_output=True, check=True, timeout=45,
    )
    probe = json.loads(result.stdout)
    stream = probe["streams"][0]
    duration = float(stream.get("duration") or probe["format"]["duration"])
    numerator, denominator = map(int, stream["avg_frame_rate"].split("/"))
    fps = numerator / denominator
    issues = []
    warnings = list(label.get("metadata_conflicts", []))
    if (stream["width"], stream["height"]) != (label["width"], label["height"]):
        issues.append("label_media_resolution_mismatch")
    if abs(duration - label["duration_s"]) > 0.15 or abs(fps - label["fps"]) > 0.05:
        issues.append("label_media_timing_mismatch")
    if abs(label["frames"] / label["fps"] - label["duration_s"]) > 0.15:
        issues.append("label_frame_duration_mismatch")
    nominal_fps_differs = abs(fps - label["fps"]) > 0.00001
    actual_frames = stream.get("nb_frames", "")
    if str(actual_frames).isdigit():
        if label["last_action_frame"] > int(actual_frames):
            # FPS가 다른 프레임 번호를 직접 비교해 라벨 손상으로 확정하지 않는다.
            if nominal_fps_differs:
                warnings.append("action_frame_requires_pts_validation")
            else:
                issues.append("action_frame_exceeds_media")
        if int(actual_frames) != label["frames"]:
            warnings.append("label_media_frame_count_difference")
    # 라벨의 반올림30FPS를 실제29.97FPS/PTS로 덮어써 사건 시각을 바꾸지 않는다.
    if nominal_fps_differs:
        warnings.append("nominal_fps_requires_frame_pts_mapping")
    previews = []
    for index, position in enumerate([
        max(0, label["event_start_s"] - 5),
        (label["event_start_s"] + label["event_end_s"]) / 2,
        max(0, min(duration - 0.1, label["event_end_s"] + 2)),
    ]):
        frame = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-ss", str(position),
             "-i", str(path), "-frames:v", "1", "-vf", "scale=320:-2",
             "-threads", "1", "-f", "image2pipe", "-vcodec", "png", "pipe:1"],
            capture_output=True, check=True, timeout=45,
        ).stdout
        image = Image.open(io.BytesIO(frame))
        pixels = list(image.convert("L").resize((9, 8)).getdata())
        bits = [pixels[y * 9 + x] > pixels[y * 9 + x + 1] for y in range(8) for x in range(8)]
        fingerprint = sum(int(bit) << i for i, bit in enumerate(bits))
        preview = preview_dir / f"{identity}_{index}.png"
        preview.write_bytes(frame)
        previews.append({"position_s": position, "dhash": f"{fingerprint:016x}", "path": str(preview)})
    return {"probe": probe, "issues": issues, "warnings": warnings, "previews": previews}


def inspect_archive(archive_path: Path, work_dir: Path) -> dict:
    """ZIP 전체를 풀지 않고 영상 한 개씩 임시 파일로 검사한다."""
    work_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = work_dir / "previews"
    preview_dir.mkdir(exist_ok=True)
    rows, errors = [], []
    with zipfile.ZipFile(archive_path) as archive:
        entries = archive.infolist()
        names = [entry.filename for entry in entries]
        if len(names) != len(set(names)):
            raise ValueError("duplicate_archive_member_name")
        for entry in entries:
            path = PurePosixPath(entry.filename)
            if path.is_absolute() or ".." in path.parts or "\\" in entry.filename or entry.flag_bits & 1:
                raise ValueError("unsafe_archive_member")
        media = {name for name in names if name.lower().endswith(".mp4")}
        labels = {name for name in names if name.lower().endswith(".xml")}
        for name in sorted(media):
            label_name = str(PurePosixPath(name).with_suffix(".xml"))
            row = {"archive": str(archive_path), "video_member": name, "label_member": label_name}
            try:
                size = archive.getinfo(name).file_size
                if shutil.disk_usage(work_dir).free < size + 30_000_000_000:
                    raise OSError("insufficient_reserve")
                # 임시 이름을 사용해 ZIP 내부 경로로 임의 파일이 쓰이지 않게 한다.
                with tempfile.NamedTemporaryFile(dir=work_dir, suffix=".mp4") as video:
                    digest = hashlib.sha256()
                    with archive.open(name) as source:
                        while chunk := source.read(4 * 1024 * 1024):
                            digest.update(chunk)
                            video.write(chunk)
                    video.flush()
                    row["video_sha256"] = digest.hexdigest()
                    row["video_bytes"] = size
                    # 라벨 불량 파일도 원본 해시를 남겨 묶음 간 정확 중복 검사에서 빠지지 않게 한다.
                    if label_name not in labels:
                        raise ValueError("missing_label")
                    if archive.getinfo(label_name).file_size > 2_000_000:
                        raise ValueError("oversized_xml")
                    row.update(read_label(archive.read(label_name), label_name))
                    # 같은 영상에 다른 라벨이 붙어도 검수 화면이 서로 덮어써지지 않게 한다.
                    identity = hashlib.sha256(f"{archive_path}::{name}".encode()).hexdigest()[:16]
                    row.update(inspect_media(Path(video.name), row, preview_dir, identity))
                row["status"] = "REVIEW_REQUIRED" if not row["issues"] else "QUARANTINE"
            except (ValueError, KeyError, IndexError, ZeroDivisionError, ET.ParseError,
                    zipfile.BadZipFile, OSError, subprocess.SubprocessError) as error:
                row.update(status="QUARANTINE", issues=[f"{type(error).__name__}:{error}"])
            rows.append(row)
            print(json.dumps({"checked": len(rows), "total": len(media), "video": name, "status": row["status"]}), flush=True)
        for name in sorted(labels):
            if str(PurePosixPath(name).with_suffix(".mp4")) not in media:
                errors.append({"label_member": name, "issue": "missing_video"})
    by_hash, by_scene = defaultdict(list), defaultdict(list)
    for row in rows:
        if "video_sha256" in row:
            by_hash[row["video_sha256"]].append(row["video_member"])
        if "scene_group" in row:
            by_scene[row["scene_group"]].append(row["video_member"])
    return {
        "archive": str(archive_path), "videos": len(media), "labels": len(labels),
        "statuses": dict(Counter(row["status"] for row in rows)), "rows": rows,
        "orphan_labels": errors,
        "exact_duplicate_groups": [group for group in by_hash.values() if len(group) > 1],
        "scene_groups": dict(by_scene),
        # 다시점 영상을 독립 장면으로 세거나 인물·정상 라벨 미확인 상태로 잠그지 않는다.
        "independent_manifest_frozen": False,
        "freeze_blockers": ["actor_and_session_identity_unverified", "visual_and_negative_label_review_required"],
    }


def duplicate_candidates(reports: list[dict]) -> dict:
    """묶음 경계를 넘어 중복을 대조하며 시각 유사도만으로 파일을 제외하지 않는다."""
    rows = [row for report in reports for row in report["rows"] if "video_sha256" in row]
    exact, scenes = defaultdict(list), defaultdict(list)
    for row in rows:
        identity = f"{row['archive']}::{row['video_member']}"
        exact[row["video_sha256"]].append(identity)
        if "scene_group" in row:
            scenes[row["scene_group"]].append(identity)
    similar = []
    for left, right in combinations(rows, 2):
        if left["video_sha256"] == right["video_sha256"]:
            continue
        if "scene_group" not in left or "scene_group" not in right:
            continue
        if left["scene_group"] == right["scene_group"] or abs(left["duration_s"] - right["duration_s"]) > 1:
            continue
        if len(left.get("previews", [])) != 3 or len(right.get("previews", [])) != 3:
            continue
        distances = [
            (int(a["dhash"], 16) ^ int(b["dhash"], 16)).bit_count()
            for a, b in zip(left["previews"], right["previews"])
        ]
        # 배경이 같아도 해시가 유사할 수 있으므로 두 표본 이상 일치해도 검토 후보일 뿐이다.
        if sum(distance <= 8 for distance in distances) >= 2:
            similar.append({
                "left": f"{left['archive']}::{left['video_member']}",
                "right": f"{right['archive']}::{right['video_member']}",
                "distances": distances,
                "status": "REVIEW_REQUIRED",
            })
    return {
        "exact_duplicate_groups": [group for group in exact.values() if len(group) > 1],
        "scene_groups": dict(scenes), "visual_duplicate_candidates": similar,
        "visual_method": "시작 전/사건 중간/종료 후3표본 dHash,2표본 이상 Hamming<=8·길이 차<=1초. 전 프레임 대조 아님.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = inspect_archive(args.archive, args.work_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
