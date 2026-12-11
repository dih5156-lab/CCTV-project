"""DeepStream 카메라 입력 연결·회전·분리를 관리한다."""

from __future__ import annotations

import logging
import os
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from ..utils.env import get_env_bool, get_env_int
from ._deepstream_source_state import (
    clear_source_state,
    remove_pad_mapping,
    set_source_state,
)

logger = logging.getLogger(__name__)


def detach_camera_source_from_pipeline(
    *,
    camera_id: str,
    info: Dict[str, Any],
    pad_to_camera: Dict[int, str],
    gst_module: Any,
    pipeline: Optional[Any],
    streammux: Optional[Any],
) -> Optional[int]:
    """카메라 source element와 streammux request pad를 파이프라인에서 제거한다."""
    previous_pad_id = info.get("pad_id")
    src = info.get("src_element")
    sinkpad = info.get("sinkpad")

    if src is not None:
        try:
            src.set_state(gst_module.State.NULL)
        except Exception as exc:
            logger.debug("[%s] source NULL 전환 실패: %s", camera_id, exc)
        if pipeline is not None:
            try:
                pipeline.remove(src)
            except Exception as exc:
                logger.debug("[%s] source pipeline 제거 실패: %s", camera_id, exc)

    if sinkpad is not None and streammux is not None and hasattr(streammux, "release_request_pad"):
        try:
            streammux.release_request_pad(sinkpad)
        except Exception as exc:
            logger.debug("[%s] streammux request pad 해제 실패: %s", camera_id, exc)

    remove_pad_mapping(pad_to_camera, previous_pad_id)
    clear_source_state(info)
    return previous_pad_id


def attach_camera_source_to_pipeline(
    *,
    camera_id: str,
    info: Dict[str, Any],
    pad_to_camera: Dict[int, str],
    gst_module: Any,
    pipeline: Any,
    streammux: Any,
    pad_id: Optional[int],
    make_element: Callable[[str, str], Any],
    normalize_uri: Callable[[Union[str, int]], str],
    on_source_pad_added: Callable[[Any, Any, Any], None],
    next_pad_id: Callable[[], int],
    detach_existing: bool = False,
) -> bool:
    """카메라 source를 nvstreammux에 연결한다."""
    try:
        source_uri = normalize_uri(info["source"])
    except ValueError as exc:
        logger.warning("[%s] DeepStream 소스 제외: %s", camera_id, exc)
        return False

    if detach_existing:
        previous_pad_id = detach_camera_source_from_pipeline(
            camera_id=camera_id,
            info=info,
            pad_to_camera=pad_to_camera,
            gst_module=gst_module,
            pipeline=pipeline,
            streammux=streammux,
        )
        if pad_id is None:
            pad_id = previous_pad_id

    if pad_id is None:
        pad_id = next_pad_id()

    src = make_element("nvurisrcbin", f"src-{camera_id}")
    src.set_property("uri", source_uri)
    try:
        src.set_property("latency", int(os.environ.get("DS_RTSP_LATENCY_MS", "200")))
    except TypeError:
        logger.debug("nvurisrcbin latency property 미지원")

    if source_uri.lower().startswith(("rtsp://", "rtsps://")):
        # 4채널 직결에서는 디코더에서 먼저 줄여 주 모델과 헬멧 모델에 같은 프레임을 전달한다.
        decoder_interval = get_env_int("DS_DECODER_DROP_FRAME_INTERVAL", 0, minimum=0, maximum=30, logger=logger)
        if decoder_interval:
            try:
                src.set_property("drop-frame-interval", decoder_interval)
            except TypeError:
                logger.warning("[%s] nvurisrcbin drop-frame-interval property 미지원", camera_id)

        def select_video_stream(_source: Any, _index: int, caps: Any) -> bool:
            return caps.get_size() > 0 and caps.get_structure(0).get_string("media") == "video"

        def configure_rtsp_streams(_source_bin: Any, _sub_bin: Any, element: Any) -> None:
            factory = element.get_factory()
            if factory is not None and factory.get_name() == "rtspsrc":
                # DS 7.1은 disable-audio여도 음성을 SETUP하므로 SDK 선택 뒤 영상만 허용한다.
                element.connect_after("select-stream", select_video_stream)

        src.connect("deep-element-added", configure_rtsp_streams)
        if get_env_bool("DS_RTSP_LATEST_FRAME", False):
            # 복사 없이 큐만 제한하면 추론의 surface 참조가 디코더 반환을 막는다.
            src.set_property("disable-passthrough", True)

            def limit_decoded_queue(source_bin: Any, _sub_bin: Any, element: Any) -> None:
                factory = element.get_factory()
                # DS 7.1 RTSP의 디코딩 후 queue만 제한한다. dec_que는 참조 프레임을 보존한다.
                if (factory is not None and factory.get_name() == "queue"
                        and element.get_name() == "queue" and element.get_parent() == source_bin):
                    element.set_property("leaky", 2)
                    element.set_property("max-size-buffers", 2)
                    element.set_property("max-size-bytes", 0)
                    element.set_property("max-size-time", 0)

            src.connect("deep-element-added", limit_decoded_queue)
        # IDR 패킷 버스트의 소켓 손실을 줄인다. 호스트 rmem_max도 이 값 이상이어야 한다.
        udp_buffer_bytes = get_env_int(
            "DS_RTSP_UDP_BUFFER_BYTES", 0, minimum=0, logger=logger
        )
        if udp_buffer_bytes:
            try:
                src.set_property("udp-buffer-size", udp_buffer_bytes)
            except TypeError:
                logger.warning("[%s] nvurisrcbin udp-buffer-size property 미지원", camera_id)
        if get_env_bool("DS_RTSP_TCP_ONLY", False):
            # SSH 포워딩은 TCP만 전달하므로 UDP RTP로 우회하지 않도록 강제한다.
            src.set_property("select-rtp-protocol", 4)
        if "DS_RTSP_DROP_ON_LATENCY" in os.environ:
            try:
                src.set_property(
                    "drop-on-latency", get_env_bool("DS_RTSP_DROP_ON_LATENCY", True)
                )
            except TypeError:
                logger.warning("[%s] nvurisrcbin drop-on-latency property 미지원", camera_id)
        reconnect_seconds = get_env_int(
            "DS_RTSP_RECONNECT_INTERVAL_SEC", 0, minimum=0, logger=logger
        )
        if reconnect_seconds > 0:
            try:
                src.set_property("rtsp-reconnect-interval", reconnect_seconds)
            except TypeError:
                logger.warning(
                    "[%s] nvurisrcbin RTSP reconnect property 미지원", camera_id
                )

    sinkpad = streammux.get_request_pad(f"sink_{pad_id}")
    if sinkpad is None:
        logger.warning("[%s] nvstreammux sink_%s pad 요청 실패", camera_id, pad_id)
        return False

    try:
        rotate = camera_id in {
            value.strip() for value in os.environ.get("DS_ROTATE_180_CAMERAS", "").split(",")
            if value.strip()
        }
        if rotate:
            # 추론 전 채널별 회전이며 Bin 단위로 묶어 재연결 때 변환기도 함께 회수한다.
            source = src
            src = gst_module.Bin.new(f"src-{camera_id}-rotated")
            if src is None:
                raise RuntimeError("회전 source bin 생성 실패")
            converter = make_element("nvvideoconvert", f"src-{camera_id}-rotate")
            converter.set_property("flip-method", 2)
            capsfilter = make_element("capsfilter", f"src-{camera_id}-nvmm")
            capsfilter.set_property(
                "caps", gst_module.Caps.from_string("video/x-raw(memory:NVMM)")
            )
            src.add(source)
            src.add(converter)
            src.add(capsfilter)
            if not converter.link(capsfilter):
                raise RuntimeError("회전 NVMM 연결 실패")
            converter_sink = converter.get_static_pad("sink")
            output_pad = capsfilter.get_static_pad("src")
            if converter_sink is None or output_pad is None:
                raise RuntimeError("회전 입출력 pad 없음")
            source.connect("pad-added", on_source_pad_added, converter_sink)
            source_pad = source.get_static_pad("src")
            if source_pad is not None:
                on_source_pad_added(source, source_pad, converter_sink)
            ghost = gst_module.GhostPad.new("src", output_pad)
            if ghost is None or not src.add_pad(ghost):
                raise RuntimeError("회전 ghost pad 생성 실패")
        pipeline.add(src)
        if rotate:
            if src.get_static_pad("src").link(sinkpad) != gst_module.PadLinkReturn.OK:
                raise RuntimeError("회전 source streammux 연결 실패")
        else:
            src.connect("pad-added", on_source_pad_added, sinkpad)
            static_srcpad = src.get_static_pad("src")
            if static_srcpad is not None:
                on_source_pad_added(src, static_srcpad, sinkpad)
        if hasattr(src, "sync_state_with_parent"):
            if src.sync_state_with_parent() is False:
                raise RuntimeError("source 상태 동기화 실패")
    except Exception as exc:
        logger.warning("[%s] source attach 중 오류: %s", camera_id, exc)
        try:
            src.set_state(gst_module.State.NULL)
        except Exception:
            pass
        try:
            pipeline.remove(src)
        except Exception:
            pass
        try:
            streammux.release_request_pad(sinkpad)
        except Exception:
            pass
        return False

    set_source_state(info, src_element=src, sinkpad=sinkpad, pad_id=pad_id)
    pad_to_camera[pad_id] = camera_id
    logger.info("[%s] DeepStream source attach 완료: pad_id=%s uri=%s", camera_id, pad_id, source_uri)
    return True


def attach_camera_sources_batch(
    *,
    source_entries: List[Tuple[int, str, Dict[str, Any], str]],
    pad_to_camera: Dict[int, str],
    gst_module: Any,
    pipeline: Any,
    streammux: Any,
    make_element: Callable[[str, str], Any],
    normalize_uri: Callable[[Union[str, int]], str],
    on_source_pad_added: Callable[[Any, Any, Any], None],
) -> None:
    """source entry 목록을 순회하며 카메라 source를 파이프라인에 연결한다."""
    for pad_id, camera_id, info, _source_uri in source_entries:
        attached = attach_camera_source_to_pipeline(
            camera_id=camera_id,
            info=info,
            pad_to_camera=pad_to_camera,
            gst_module=gst_module,
            pipeline=pipeline,
            streammux=streammux,
            pad_id=pad_id,
            make_element=make_element,
            normalize_uri=normalize_uri,
            on_source_pad_added=on_source_pad_added,
            next_pad_id=lambda: pad_id,
        )
        if not attached:
            raise RuntimeError(f"DeepStream source attach 실패: {camera_id}")
