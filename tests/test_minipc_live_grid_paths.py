"""4분할 경로는 설치 시 선택하며 카메라 자격증명을 브라우저에 노출하지 않는다."""

import json
from pathlib import Path

import pytest


def test_camera_listing_retains_detail_and_only_exposes_valid_grid_paths(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "deploy/minipc-storage"))
    from live_streams import LiveStreamProxy

    config = tmp_path / "live.json"
    camera = {"camera_id": "ptz", "name": "PTZ"}

    def listed(extra):
        config.write_text(json.dumps({"cameras": [{**camera, **extra}]}))
        config.chmod(0o600)
        return LiveStreamProxy(config, "").list_cameras()["cameras"][0]

    assert "grid_webrtc_path" not in listed({})
    entry = listed({"grid_webrtc_path": "/webrtc/ptz-grid"})
    assert (entry["webrtc_path"], entry["grid_webrtc_path"]) == ("/webrtc/ptz/", "/webrtc/ptz-grid/")
    both = listed({"raw_webrtc_path": "/webrtc/ptz_raw", "grid_webrtc_path": "/webrtc/ptz-grid/"})
    assert both["raw_webrtc_path"] == "/webrtc/ptz_raw/" and both["grid_webrtc_path"] == entry["grid_webrtc_path"]
    with pytest.raises(ValueError):
        listed({"raw_webrtc_path": "/webrtc/another_raw/"})
    for invalid in ["//other/path", "rtsp://example.invalid/stream", "/webrtc/../private", 2]:
        with pytest.raises(ValueError):
            listed({"grid_webrtc_path": invalid})
    with pytest.raises(ValueError):
        listed({"webrtc_path": None, "grid_webrtc_path": "/webrtc/ptz-grid/"})
