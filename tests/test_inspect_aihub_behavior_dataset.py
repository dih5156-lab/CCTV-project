import shutil
import subprocess
import zipfile
from types import SimpleNamespace

import pytest

from scripts.datasets import inspect_aihub_behavior_dataset as inspect


def label(filename="10-4_cam01_fight03.mp4", *, end_frame=60, event_duration="00:00:01"):
    return f"""<annotation><filename>{filename}</filename>
    <size><width>128</width><height>72</height></size>
    <header><duration>00:00:04</duration><fps>30</fps><frames>120</frames></header>
    <event><eventname>fight</eventname><starttime>00:00:01</starttime>
    <duration>{event_duration}</duration></event>
    <object><objectname>person_1</objectname><action><actionname>pushing</actionname><frame><start>30</start>
    <end>{end_frame}</end></frame></action></object>
    <object><objectname>person_2</objectname></object></annotation>""".encode()


@pytest.mark.parametrize("value", ["NaN", "-1:00:00", "00:60:00", "00:00:60", "9" * 400 + ":00:00"])
def test_rejects_invalid_timestamp(value):
    with pytest.raises(ValueError, match="invalid_time"):
        inspect.seconds(value)


def test_accepts_observed_short_timestamp_without_changing_seconds():
    assert inspect.seconds("03:48.0") == inspect.seconds("00:03:48.0") == 228


def test_rejects_wrong_filename_and_out_of_range_annotations():
    with pytest.raises(ValueError, match="filename_mismatch"):
        inspect.read_label(label(), "other.xml")
    with pytest.raises(ValueError, match="event_interval"):
        inspect.read_label(label(event_duration="00:00:04"), "10-4_cam01_fight03.xml")
    with pytest.raises(ValueError, match="frame_out_of_bounds"):
        inspect.read_label(label(end_frame=121), "10-4_cam01_fight03.xml")


def test_rejects_xml_entities():
    with pytest.raises(ValueError, match="unsafe"):
        inspect.read_label(b'<!DOCTYPE x [<!ENTITY e "test">]><x/>', "x.xml")


def test_preserves_header_and_separates_contact_from_threat_and_fall():
    data = label().replace(b"<start>30", b"<start>46")
    extra = b"""<action><actionname>threaten</actionname><frame><start>30</start><end>40</end></frame></action>
    <action><actionname>falldown</actionname><frame><start>40</start><end>45</end></frame></action>"""
    data = data.replace(b"</action></object>", b"</action>" + extra + b"</object>")
    result = inspect.read_label(data, "10-4_cam01_fight03.xml")
    audit = result["action_audit"]
    assert result["event_start_s"] == 1
    assert audit["kind_counts"] == {"contact_candidate": 1, "threat": 1, "fall": 1}
    assert audit["first_contact_frame"] == 46
    assert audit["header_to_contact_delay_s_range"] == pytest.approx([0.5, 0.5333333333])
    assert audit["frame_index_base_verified"] is False
    assert audit["ready_for_training_or_scoring"] is False
    assert result["actions"][0]["participant"] == "person_1"


@pytest.mark.parametrize("action", ["threaten", "falldown", "unrecognized"])
def test_does_not_make_noncontact_labels_positive_or_normal(action):
    result = inspect.read_label(label().replace(b"pushing", action.encode()), "10-4_cam01_fight03.xml")
    assert result["action_audit"]["first_contact_frame"] is None
    assert result["action_audit"]["header_to_contact_delay_s_range"] is None
    assert result["action_audit"]["ready_for_training_or_scoring"] is False


def test_rejects_missing_action_name():
    with pytest.raises(ValueError, match="missing_action_name"):
        inspect.read_label(label().replace(b"<actionname>pushing</actionname>", b""), "10-4_cam01_fight03.xml")


@pytest.mark.parametrize("filename,location,expected_conflicts", [
    ("15-1_cam01_fight02_place04_night_summer.mp4", "PLACE02", ["filename_label_location_mismatch"]),
    ("15-1_cam01_fight02_place04_night_summer.mp4", " place04 ", []),
    ("10-4_cam01_fight03.mp4", "PLACE02", []),
])
def test_preserves_conflicting_location_sources(filename, location, expected_conflicts):
    data = label(filename).replace(b"</header>", f"<location>{location}</location></header>".encode())
    result = inspect.read_label(data, filename[:-4] + ".xml")
    assert result["location"] == location
    assert result["filename_location"] == ("PLACE04" if "_place04_" in filename else None)
    assert result["metadata_conflicts"] == expected_conflicts
    assert result["actor_identity_verified"] is False
    assert result["action_audit"]["ready_for_training_or_scoring"] is False


@pytest.fixture
def room_for_video(monkeypatch):
    # 작은 시험 영상의 검증 결과가 호스트 디스크 잔량에 좌우되지 않도록 한다.
    monkeypatch.setattr(inspect.shutil, "disk_usage", lambda path: SimpleNamespace(free=40_000_000_000))


def test_keeps_multicamera_group_and_duplicate_evidence_without_freezing(tmp_path, monkeypatch, room_for_video):
    archive = tmp_path / "source.zip"
    with zipfile.ZipFile(archive, "w") as source:
        for camera in ["01", "02"]:
            name = f"10-4_cam{camera}_fight03"
            source.writestr(name + ".xml", label(name + ".mp4"))
            source.writestr(name + ".mp4", b"same source bytes")
        source.writestr("missing.mp4", b"unlabeled")
        source.writestr("orphan.xml", label("orphan.mp4"))
    identities = []

    def fake_media(*args):
        identities.append(args[-1])
        return {"probe": {}, "issues": [], "previews": []}

    monkeypatch.setattr(inspect, "inspect_media", fake_media)
    report = inspect.inspect_archive(archive, tmp_path / "work")
    assert report["statuses"] == {"REVIEW_REQUIRED": 2, "QUARANTINE": 1}
    assert len(report["scene_groups"]) == 1
    assert len(report["exact_duplicate_groups"][0]) == 2
    assert len(set(identities)) == 2
    assert report["orphan_labels"] == [{"label_member": "orphan.xml", "issue": "missing_video"}]
    assert report["independent_manifest_frozen"] is False
    assert all(not row.get("actor_identity_verified", False) for row in report["rows"])
    assert all(len(row["video_sha256"]) == 64 for row in report["rows"])
    assert len(inspect.duplicate_candidates([report])["scene_groups"]) == 1
    assert not list((tmp_path / "work").glob("*.mp4"))


@pytest.mark.parametrize("name", ["../outside.mp4", "/outside.mp4", "a\\outside.mp4"])
def test_rejects_archive_path_escape(tmp_path, name):
    archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive, "w") as source:
        source.writestr(name, b"payload")
    with pytest.raises(ValueError, match="unsafe_archive_member"):
        inspect.inspect_archive(archive, tmp_path / "work")
    assert not (tmp_path / "outside.mp4").exists()


@pytest.mark.parametrize("case", ["resolution", "nominal_frames", "out_of_bounds", "location"])
def test_reads_real_video_and_separates_timing_uncertainty(tmp_path, case, room_for_video):
    # ffmpeg/ffprobe 시스템 바이너리가 없는 CI·최소 실행 환경에서는 실제 영상 생성 검사를 건너뛴다.
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg/ffprobe binary unavailable")
    video = tmp_path / "video.mp4"
    rate = "30" if case == "out_of_bounds" else "30000/1001"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=size=128x72:rate={rate}",
         "-t", "4", "-threads", "1", "-c:v", "mpeg4", str(video)],
        check=True, timeout=30,
    )
    archive = tmp_path / "source.zip"
    annotation = (label().replace(b"<width>128", b"<width>256") if case == "resolution"
                  else label(end_frame=121).replace(b"<frames>120", b"<frames>121"))
    filename = "10-4_cam01_fight03"
    if case == "location":
        filename = "15-1_cam01_fight02_place04_night_summer"
        annotation = label(filename + ".mp4").replace(b"</header>", b"<location>PLACE02</location></header>")
    with zipfile.ZipFile(archive, "w") as source:
        source.writestr(filename + ".xml", annotation)
        source.write(video, filename + ".mp4")
    report = inspect.inspect_archive(archive, tmp_path / "work")
    row = report["rows"][0]
    if case in {"nominal_frames", "location"}:
        assert row["status"] == "REVIEW_REQUIRED"
        assert row["issues"] == []
        expected_warning = ("filename_label_location_mismatch" if case == "location"
                            else "action_frame_requires_pts_validation")
        assert expected_warning in row["warnings"]
    else:
        assert row["status"] == "QUARANTINE"
        assert row["issues"] == ["label_media_resolution_mismatch" if case == "resolution"
                                 else "action_frame_exceeds_media"]
    assert ("nominal_fps_requires_frame_pts_mapping" in row["warnings"]) == (case != "out_of_bounds")
    assert len(row["video_sha256"]) == 64
    assert len(row["previews"]) == 3
    assert row["probe"]["streams"][0]["width"] == 128


def test_cross_archive_duplicates_and_visual_candidates_remain_distinct():
    def row(archive, member, sha, scene, hashes):
        return {"archive": archive, "video_member": member, "video_sha256": sha,
                "scene_group": scene, "duration_s": 10,
                "previews": [{"dhash": h} for h in hashes]}

    base = ["0000000000000000"] * 3
    reports = [
        {"rows": [row("a.zip", "a.mp4", "same", "scene1", base)]},
        {"rows": [row("b.zip", "copy.mp4", "same", "scene1", base),
                  row("b.zip", "similar.mp4", "different", "scene2", ["0000000000000001"] * 3),
                  row("b.zip", "different.mp4", "another", "scene3", ["ffffffffffffffff"] * 3)]},
    ]
    result = inspect.duplicate_candidates(reports)
    assert result["exact_duplicate_groups"] == [["a.zip::a.mp4", "b.zip::copy.mp4"]]
    assert len(result["scene_groups"]) == 3
    assert len(result["visual_duplicate_candidates"]) == 2
    assert all(row["status"] == "REVIEW_REQUIRED" for row in result["visual_duplicate_candidates"])


def test_insufficient_space_quarantines_video_before_extraction(tmp_path, monkeypatch):
    monkeypatch.setattr(inspect.shutil, "disk_usage", lambda path: SimpleNamespace(free=0))
    archive = tmp_path / "source.zip"
    with zipfile.ZipFile(archive, "w") as source:
        source.writestr("10-4_cam01_fight03.xml", label())
        source.writestr("10-4_cam01_fight03.mp4", b"video payload")
    row = inspect.inspect_archive(archive, tmp_path / "work")["rows"][0]
    assert row["status"] == "QUARANTINE"
    assert row["issues"] == ["OSError:insufficient_reserve"]
    assert "video_sha256" not in row
    assert not list((tmp_path / "work").glob("*.mp4"))


def test_corrupt_zip_payload_is_quarantined(tmp_path, room_for_video):
    archive = tmp_path / "source.zip"
    name = "10-4_cam01_fight03.mp4"
    with zipfile.ZipFile(archive, "w") as source:
        source.writestr(name[:-4] + ".xml", label())
        source.writestr(name, b"video payload")
        offset = source.getinfo(name).header_offset + 30 + len(name)
    with archive.open("r+b") as stream:
        stream.seek(offset)
        stream.write(b"X")
    result = inspect.inspect_archive(archive, tmp_path / "work")
    assert result["rows"][0]["status"] == "QUARANTINE"
    assert "BadZipFile" in result["rows"][0]["issues"][0]
    assert not list((tmp_path / "work").glob("*.mp4"))


def test_invalid_media_is_quarantined_even_when_zip_crc_passes(tmp_path, room_for_video):
    # ffprobe 바이너리가 없는 환경에서는 CalledProcessError 대신 FileNotFoundError가 발생하므로 건너뛴다.
    if not shutil.which("ffprobe"):
        pytest.skip("ffprobe binary unavailable")
    archive = tmp_path / "source.zip"
    with zipfile.ZipFile(archive, "w") as source:
        source.writestr("10-4_cam01_fight03.xml", label())
        source.writestr("10-4_cam01_fight03.mp4", b"not an MP4")
    report = inspect.inspect_archive(archive, tmp_path / "work")
    row = report["rows"][0]
    assert row["status"] == "QUARANTINE"
    assert len(row["video_sha256"]) == 64
    assert "CalledProcessError" in row["issues"][0]
