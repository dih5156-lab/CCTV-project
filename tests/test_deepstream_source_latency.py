"""입력 버퍼 설정과 기존 파일 입력·소스 연결 동작을 확인한다."""
from unittest.mock import MagicMock

import pytest

from src.core._deepstream_source_manager import attach_camera_source_to_pipeline


@pytest.mark.parametrize("uri,value,expected", [
    ("rtsp://example/live", None, None),
    ("rtsp://example/live", "0", None),
    ("rtsp://example/live", "bad", None),
    ("rtsp://example/live", "-1", None),
    ("rtsp://example/live", "4194304", 4194304),
    ("rtsps://example/live", "4194304", 4194304),
    ("file:///tmp/input.mp4", "4194304", None),
])
def test_udp_buffer_preserves_default_and_file_input(monkeypatch, uri, value, expected):
    if value is None:
        monkeypatch.delenv("DS_RTSP_UDP_BUFFER_BYTES", raising=False)
    else:
        monkeypatch.setenv("DS_RTSP_UDP_BUFFER_BYTES", value)
    source = MagicMock()
    pipeline = MagicMock()
    info = {"source": uri}
    pads = {}
    assert attach_camera_source_to_pipeline(
        camera_id="camera_101", info=info, pad_to_camera=pads,
        gst_module=MagicMock(), pipeline=pipeline, streammux=MagicMock(),
        pad_id=1, make_element=lambda *args: source, normalize_uri=lambda value: value,
        on_source_pad_added=MagicMock(), next_pad_id=lambda: 1,
    )
    actual = [c.args[1] for c in source.set_property.call_args_list if c.args[0] == "udp-buffer-size"]
    assert actual == ([] if expected is None else [expected])
    assert pads[1] == "camera_101"
    source.sync_state_with_parent.assert_called_once()


@pytest.mark.parametrize("variable,value,property_name", [
    ("DS_RTSP_UDP_BUFFER_BYTES", "4194304", "udp-buffer-size"),
    ("DS_DECODER_DROP_FRAME_INTERVAL", "3", "drop-frame-interval"),
])
def test_unsupported_rtsp_property_does_not_break_source(monkeypatch, caplog, variable, value, property_name):
    monkeypatch.setenv(variable, value)
    source = MagicMock()
    def set_property(name, value):
        if name == property_name:
            raise TypeError("unsupported")
    source.set_property.side_effect = set_property
    assert attach_camera_source_to_pipeline(
        camera_id="camera_101", info={"source": "rtsp://example/live"}, pad_to_camera={},
        gst_module=MagicMock(), pipeline=MagicMock(), streammux=MagicMock(),
        pad_id=1, make_element=lambda *args: source, normalize_uri=lambda value: value,
        on_source_pad_added=MagicMock(), next_pad_id=lambda: 1,
    )
    assert f"{property_name} property 미지원" in caplog.text


@pytest.mark.parametrize("uri,setting,expected", [
    ("rtsp://example/live", "3", [3]), ("rtsps://example/live", "2", [2]),
    ("rtsp://example/live", "0", []), ("rtsp://example/live", None, []),
    ("file:///tmp/input.mp4", "3", []),
])
def test_decoder_interval_is_applied_only_to_configured_rtsp_sources(monkeypatch, uri, setting, expected):
    if setting is None:
        monkeypatch.delenv("DS_DECODER_DROP_FRAME_INTERVAL", raising=False)
    else:
        monkeypatch.setenv("DS_DECODER_DROP_FRAME_INTERVAL", setting)
    source = MagicMock()
    assert attach_camera_source_to_pipeline(
        camera_id="camera_100", info={"source": uri}, pad_to_camera={},
        gst_module=MagicMock(), pipeline=MagicMock(), streammux=MagicMock(),
        pad_id=0, make_element=lambda *_: source, normalize_uri=lambda value: value,
        on_source_pad_added=MagicMock(), next_pad_id=lambda: 0,
    )
    assert [c.args[1] for c in source.set_property.call_args_list if c.args[0] == "drop-frame-interval"] == expected


@pytest.mark.parametrize('uri,enabled,active', [
    ('rtsp://example/live', 'true', True),
    ('rtsps://example/live', 'true', True),
    ('rtsp://example/live', 'false', False),
    ('file:///tmp/input.mp4', 'true', False),
])
def test_latest_frame_only_limits_direct_decoded_video_queue(monkeypatch, uri, enabled, active):
    monkeypatch.setenv('DS_RTSP_LATEST_FRAME', enabled)
    source = MagicMock()
    assert attach_camera_source_to_pipeline(
        camera_id='camera_101', info={'source': uri}, pad_to_camera={},
        gst_module=MagicMock(), pipeline=MagicMock(), streammux=MagicMock(),
        pad_id=1, make_element=lambda *args: source, normalize_uri=lambda value: value,
        on_source_pad_added=MagicMock(), next_pad_id=lambda: 1,
    )
    callbacks = [c.args[1] for c in source.connect.call_args_list
                 if c.args[0] == 'deep-element-added' and c.args[1].__name__ == 'limit_decoded_queue']
    assert bool(callbacks) is active
    copied = [c.args for c in source.set_property.call_args_list if c.args[0] == 'disable-passthrough']
    assert copied == ([('disable-passthrough', True)] if active else [])
    if active:
        for name, factory, parent, should_limit in [
            ('queue', 'queue', source, True),
            ('dec_que', 'queue', source, False),
            ('queue', 'queue', MagicMock(), False),
            ('queue', 'capsfilter', source, False),
        ]:
            element = MagicMock()
            element.get_name.return_value = name
            element.get_factory.return_value.get_name.return_value = factory
            element.get_parent.return_value = parent
            callbacks[0](source, parent, element)
            assert element.set_property.call_count == (4 if should_limit else 0)
            if should_limit:
                element.set_property.assert_any_call('leaky', 2)
                element.set_property.assert_any_call('max-size-buffers', 2)


@pytest.mark.parametrize("uri", ["rtsp://example/live", "rtsps://example/live", "file:///tmp/input.mp4"])
def test_rtsp_reconnect_selects_only_video_without_changing_file_sources(monkeypatch, uri):
    monkeypatch.setenv("DS_RTSP_LATEST_FRAME", "false")
    source = MagicMock()
    assert attach_camera_source_to_pipeline(
        camera_id="camera_200", info={"source": uri}, pad_to_camera={},
        gst_module=MagicMock(), pipeline=MagicMock(), streammux=MagicMock(),
        pad_id=1, make_element=lambda *args: source, normalize_uri=lambda value: value,
        on_source_pad_added=MagicMock(), next_pad_id=lambda: 1,
    )
    callbacks = [c.args[1] for c in source.connect.call_args_list
                 if c.args[0] == "deep-element-added" and c.args[1].__name__ == "configure_rtsp_streams"]
    if uri.startswith("file:"):
        assert not callbacks
        return
    for factory in (None, "queue", "rtspsrc", "rtspsrc"):
        element = MagicMock()
        if factory is None:
            element.get_factory.return_value = None
        else:
            element.get_factory.return_value.get_name.return_value = factory
        callbacks[0](source, source, element)
        if factory != "rtspsrc":
            element.connect_after.assert_not_called()
            continue
        element.connect_after.assert_called_once()
        signal, select = element.connect_after.call_args.args
        assert signal == "select-stream"
        for media, size, expected in [("video", 1, True), ("audio", 1, False),
                                      ("application", 1, False), (None, 1, False), (None, 0, False)]:
            caps = MagicMock()
            caps.get_size.return_value = size
            caps.get_structure.return_value.get_string.return_value = media
            assert select(element, 0, caps) is expected
        # 실제 GStreamer 신호에서도 SDK의 선행 True 응답을 뒤집는지 확인한다.
        gi = pytest.importorskip("gi")
        gi.require_version("Gst", "1.0")
        from gi.repository import Gst
        Gst.init(None)
        rtsp = Gst.ElementFactory.make("rtspsrc")
        assert rtsp is not None
        rtsp.connect("select-stream", lambda *_args: True)
        rtsp.connect_after("select-stream", select)
        for media in ("video", "audio", "application"):
            caps = Gst.Caps.from_string("application/x-rtp,media=(string)" + media)
            assert rtsp.emit("select-stream", 0, caps) is (media == "video")
