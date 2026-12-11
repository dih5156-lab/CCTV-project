"""검증한 12월 7일 USB 기준에서 부팅 수정 후보를 별도 경로에 조립한다."""

import argparse
import ast
import gzip
import hashlib
import json
import os
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path

BASE_SHA = "70bd5387e557f38a3dab0a05ddb0d9ba990c90c974ab36ce40bc413ecebb89c8"
OLD = "field-authority-drain-20261207"
NEW = "field-authority-drain-20261209"
MINI_BASE = "minipc-four-pole-poc-20261204-rc2.2"
MINI = "minipc-four-pole-poc-20261209-field"
WEB = "four-pole-web-20261209-field"
WEB_FPS5 = "four-pole-web-20261209-fps5"
WEB_FPS6 = "four-pole-web-20261209-fps6"
WEB_FPS7 = "four-pole-web-20261209-fps7"
WEB_FPS8 = "four-pole-web-20261209-fps8"
WEB_FPS9 = "four-pole-web-20261210-fps9"
WEB_FPS10 = "four-pole-web-20261211-fps10"
DEPLOY = Path(__file__).resolve().parents[1]
BOOTFIX_SHA = "353343efa813347b2c4545f91d121f42058748e7a0d1abc208d60faf060941c2"
FPS_PACKAGE = NEW + "-fps1"
FPS1_SHA = "c07d4148bc06421c6af2b8bc1c6e01f572395949509c53f4e546de891366a8c2"
FPS2_SHA = "b27686b04fbe63fe49589d163a8e391adad3d5774aeb59602db35d64c3064f5a"
FPS3_SHA = "8908863c5677b4916d85f3be28b25fef78cc34221750a0d5e046bcccb573a5bb"
FPS4_SHA = "661602f9467d4951e9ea7552c3456db059f7f7fc4ffc8e83087ea7faba501de2"
FPS5_SHA = "4b4326e54623e0b6da14dd57905e6e25582d43be0a0930169d5ee40b478e1889"
FPS6_SHA = "7b4ba06becb8d89648303ea1e51eae1d59c27fff96f1119ae066119e37b3306b"
FPS7_SHA = "6ab1af8840e23a6958e961f8d81f1e73d1c592bcd2a74a78b7b4fa8325cbd54f"
FPS8_SHA = "57aed1189f5810c6139bc2f618334344f9e7287a5a8daa8befd0369d33c4a4ba"
FPS9_SHA = "911186dc49b639dce077cf5ae8718816d7da0c2f005130a9844c2ba844811ce5"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory(root, name):
    return {p.relative_to(root).as_posix(): sha(p) for p in sorted(root.rglob("*"))
            if p.is_file() and p != root / name}


def seal(root, name):
    (root / name).write_text("".join(f"{digest}  {path}\n" for path, digest in inventory(root, name).items()))


def pack(src, dest):
    # 작업 시각·UID에 관계없이 같은 출고 소스는 같은 압축 해시가 된다.
    def metadata(info):
        info.uid = info.gid = info.mtime = 0
        info.uname = info.gname = ""
        info.pax_headers = {}
        return info

    with dest.open("xb") as out, gzip.GzipFile(fileobj=out, filename="", mode="wb", mtime=0) as compressor:
        with tarfile.open(fileobj=compressor, mode="w|") as tar:
            tar.add(src, arcname=src.name, filter=metadata)


def build_minipc(stage, scratch):
    # 기존 웹 파일 허용 목록과 공식 콘솔 검증기를 그대로 사용해 같은 바이트로 재조립한다.
    sys.path.insert(0, str(DEPLOY / "minipc-storage/rc2"))
    import rebuild as rc2

    old = stage / (MINI_BASE + ".tar.gz")
    rc2.extract(old, scratch)
    package = scratch / MINI
    (scratch / MINI_BASE).rename(package)
    kit = package / "kit"
    source = scratch / "console-source"
    rc2.extract(kit / "console.tar.gz", source)
    for filename in ("edge-console.mjs", "live-console.mjs", "public-demo.html"):
        shutil.copyfile(rc2.PRODUCT / filename, source / filename)
    with tarfile.open(kit / "console.tar.gz") as tar:
        rows = [(item.name, format(item.mode, "o"), 1796774400) for item in tar]
    rc2.build_console(scratch, source, kit, rows, WEB, 1796774400)
    shutil.copyfile(rc2.PRODUCT / "setup_poc_minipc.py", package / "setup_poc_minipc.py")
    shutil.copyfile(rc2.PRODUCT / "prepare_field.py", kit / "prepare.py")
    sums = kit / "SHA256SUMS"
    rc2.write_sums(sums, [row.split("  ", 1)[1] for row in sums.read_text().splitlines()])
    guide = package / "README_POC_MINIPC.ko.md"
    content = (rc2.RECIPE / "README_POC_MINIPC.ko.md").read_text().replace("minipc-four-pole-poc-20261204-rc2", MINI)
    guide.write_text("이 패키지의 웹 릴리스는 `" + WEB + "`이다. 현장 재설치 후 자기 폴에서 "
                     "영상·상태·사건 저장을 확인한다. 설치 절차는 USB의 field-setup/README.md를 따른다.\n\n" +
                     content.replace("이 RC2.2 설치 키트에는 검증된 RC2.1 웹 릴리스가 들어 있다. ", ""))
    seal(package, "USB_SHA256SUMS")
    pack(package, stage / (MINI + ".tar.gz"))
    old.unlink()


def refresh_minipc(
    stage,
    scratch,
    *,
    files=("edge-console.mjs", "live-console.mjs", "public-demo.html"),
    release=WEB,
):
    """기존 현장 미니PC 번들에 갱신된 웹 콘솔·보관 API·TLS 프록시와 안내서를 결정적으로 재조립한다."""
    sys.path.insert(0, str(DEPLOY / "minipc-storage/rc2"))
    import rebuild as rc2

    archive = stage / (MINI + ".tar.gz")
    work = scratch / "mini-refresh"
    work.mkdir()
    rc2.extract(archive, work)
    package = work / MINI
    kit = package / "kit"
    source = work / "console-source"
    rc2.extract(kit / "console.tar.gz", source)
    for filename in files:
        dst = source / filename
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(rc2.PRODUCT / filename, dst)
    if "deploy_minipc_console.py" in files:
        shutil.copyfile(rc2.PRODUCT / "deploy_minipc_console.py", kit / "deploy_minipc_console.py")
    with tarfile.open(kit / "console.tar.gz") as tar:
        rows = [(item.name, format(item.mode, "o"), 1796774400) for item in tar]
    existing_names = {name for name, _, _ in rows}
    additions = [(name, "644", 1796774400) for name in sorted(files) if name not in existing_names]
    if additions:
        meta_rows = [row for row in rows if row[0] in {"SHA256SUMS", "release-manifest.json"}]
        body_rows = [row for row in rows if row[0] not in {"SHA256SUMS", "release-manifest.json"}]
        rows = body_rows + additions + meta_rows
    rc2.build_console(work, source, kit, rows, release, 1796774400)
    shutil.copyfile(rc2.PRODUCT / "setup_poc_minipc.py", package / "setup_poc_minipc.py")
    prepare_text = (rc2.PRODUCT / "prepare_field.py").read_text(encoding="utf-8")
    if release != WEB:
        prepare_text = _replace_once(
            prepare_text,
            f'RELEASE = "{WEB}"',
            f'RELEASE = "{release}"',
            "prepare_field.py:release",
        )
    (kit / "prepare.py").write_text(prepare_text, encoding="utf-8")
    sums = kit / "SHA256SUMS"
    rc2.write_sums(sums, [row.split("  ", 1)[1] for row in sums.read_text().splitlines()])
    guide = package / "README_POC_MINIPC.ko.md"
    content = (rc2.RECIPE / "README_POC_MINIPC.ko.md").read_text().replace("minipc-four-pole-poc-20261204-rc2", MINI)
    guide.write_text("이 패키지의 웹 릴리스는 `" + release + "`이다. 현장 재설치 후 자기 폴에서 "
                     "영상·상태·사건 저장을 확인한다. 설치 절차는 USB의 field-setup/README.md를 따른다.\n\n" +
                     content.replace("이 RC2.2 설치 키트에는 검증된 RC2.1 웹 릴리스가 들어 있다. ", ""))
    seal(package, "USB_SHA256SUMS")
    archive.unlink()
    pack(package, archive)


def check_input(base, output, expected_sha):
    manifest = "SHA256SUMS.txt"
    if sha(base / manifest) != expected_sha or any(p.is_symlink() for p in base.rglob("*")):
        raise ValueError("기준 USB 후보 또는 명세 불일치")
    declared = {name: digest for digest, name in
                (line.split("  ", 1) for line in (base / manifest).read_text().splitlines())}
    if inventory(base, manifest) != declared or os.path.lexists(output):
        raise ValueError("기준 파일이 일치하고 새 출력 위치가 비어 있어야 합니다")


def build(base, output):
    manifest = "SHA256SUMS.txt"
    check_input(base, output, BASE_SHA)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "usb"
        shutil.copytree(base, stage)
        old_archive = stage / (OLD + ".tar.gz")
        with tarfile.open(old_archive) as tar:
            if any(not (m.isfile() or m.isdir()) or Path(m.name).parts[:1] != (OLD,) or ".." in Path(m.name).parts
                   for m in tar.getmembers()):
                raise ValueError("기준 Jetson 압축 경로 오류")
            tar.extractall(tmp, filter="data")
        old_archive.unlink()
        package = Path(tmp) / NEW
        (Path(tmp) / OLD).rename(package)
        for name in ("bind_owner.py", "vendor/client.py", "vendor/etcd_transport.py"):
            shutil.copyfile(DEPLOY / "jetson-acd" / name, package / "kit" / name)
        version = json.loads((package / "VERSION.json").read_text())
        version.pop("built_at", None)
        if "git_commit" in version:
            version["base_git_commit"] = version.pop("git_commit")
        version.update(version=NEW, package_name=NEW, base_usb_manifest_sha256=BASE_SHA)
        (package / "VERSION.json").write_text(json.dumps(version, indent=2) + "\n")
        seal(package / "kit", "SHA256SUMS")
        seal(package, "PACKAGE_SHA256SUMS")
        pack(package, stage / (NEW + ".tar.gz"))
        build_minipc(stage, Path(tmp))
        setup = stage / "field-setup"
        for filename in ("README.md", "field_setup.py", "field_cluster.py", "field_services.py", "field_member.py",
                         "field_assign.py", "site.env.example"):
            shutil.copyfile(DEPLOY / "field-setup" / filename, setup / filename)
        shutil.copyfile(setup / "site.env.example", setup / "site.env")
        guide = stage / "README.md"
        text = guide.read_text().replace("2026-12-07", "2026-12-09").replace(OLD, NEW).replace("hitron-20261207", "hitron-20261209")
        text = text.replace(MINI_BASE, MINI).replace("미니PC 번들은 RC2.2이며 웹 화면 릴리스는 RC2.1이다.",
                           f"미니PC 웹 릴리스는 `{WEB}`이다.")
        text = text.replace("## 설치 전 현장점검", "기존 3멤버의 부팅 복구, 폴별 서비스 설치 및 최초 담당 배정 명령은 "
                            "[현장 설치 순서](field-setup/README.md)를 따른다.\n\n## 설치 전 현장점검")
        guide.write_text(text)
        seal(stage, manifest)
        stage.rename(output)
    return sha(output / manifest)


def _replace_once(text, target, replacement, label):
    if text.count(target) != 1:
        raise ValueError(f"{label}: 기준 앵커 개수 불일치 ({text.count(target)})")
    return text.replace(target, replacement, 1)


def _patch_fps5_overlays(package, hashes):
    """fps4 검증본의 authority/drain·DeepStream 기준을 보존하면서 실시간 박스 오버레이 5개 파일만 반영한다."""
    # worktree와 fps4 기준이 동일한 2개 파일은 그대로 복사하고 install.py 오버레이 목록에 추가한다.
    for name in ("src/services/processor_metrics.py", "src/services/edge_node_agent.py"):
        if name not in hashes:
            raise ValueError(f"기준 실행 목록 누락: {name}")
        target = package / "overlay/application" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(DEPLOY.parent / name, target)
        compile(target.read_text(encoding="utf-8"), name, "exec")
        hashes[name] = sha(target)

    installer = package / "install.py"
    inst_text = installer.read_text(encoding="utf-8")
    svc_anchor = '    "application/src/services/edge_service.py",\n'
    inst_text = _replace_once(
        inst_text,
        svc_anchor,
        svc_anchor
        + '    "application/src/services/processor_metrics.py",\n'
        + '    "application/src/services/edge_node_agent.py",\n',
        "install.py",
    )
    installer.write_text(inst_text, encoding="utf-8")

    # 기존 fps4 오버레이 3개(deepstream_processor/edge_service/edge_controller_api)는 제자리 최소 패치로 기존 수정분을 보존한다.
    ds_path = package / "overlay/application/src/core/deepstream_processor.py"
    ds_text = ds_path.read_text(encoding="utf-8")
    ds_text = _replace_once(
        ds_text,
        '        self._tensor_probe_warned = False\n'
        '        self._preview_enabled = self._env_bool("DS_PREVIEW_ENABLED", True)',
        '        self._tensor_probe_warned = False\n'
        '        # 라이브 관제 1080p WebRTC 위 실시간 박스 오버레이용 최신 프레임 탐지(메모리 전용, GPU/디스크 비용 없음).\n'
        '        self._live_detections: Dict[str, Dict[str, Any]] = {}\n'
        '        self._live_detections_lock = threading.Lock()\n'
        '        self._preview_enabled = self._env_bool("DS_PREVIEW_ENABLED", True)',
        "deepstream_processor.py:init",
    )
    ds_text = _replace_once(
        ds_text,
        '        with reset_context:\n            self.track_manager.remove_camera(camera_id)',
        '        with reset_context:\n'
        '            with self._get_live_detections_lock():\n'
        '                self._live_detections.pop(camera_id, None)\n'
        '            self.track_manager.remove_camera(camera_id)',
        "deepstream_processor.py:reset",
    )
    ds_text = _replace_once(
        ds_text,
        '        if self.running:\n            return\n\n        self.running = True',
        '        if self.running:\n            return\n\n'
        '        with self._get_live_detections_lock():\n'
        '            self._live_detections.clear()\n'
        '        self.running = True',
        "deepstream_processor.py:start",
    )
    ds_text = _replace_once(
        ds_text,
        '        self._pipeline = None\n        self.event_publisher.disconnect()',
        '        self._pipeline = None\n'
        '        with self._get_live_detections_lock():\n'
        '            self._live_detections.clear()\n'
        '        self.event_publisher.disconnect()',
        "deepstream_processor.py:stop",
    )
    ds_text = _replace_once(
        ds_text,
        '    def _emit_tensor_events(\n'
        '        self, batch_meta: Any, frame_meta: Any, camera_name: str,\n'
        '        emit: Optional[Callable[[str, List[DetectionEvent]], None]] = None,\n'
        '    ) -> int:\n'
        '        """텐서 메타 기반 이벤트 생성/후처리를 수행하고 처리 건수를 반환한다."""\n'
        '        # 배치 처리 시 기본·보조 모델 출력을 같은 프레임에서 먼저 대조한다.\n'
        '        if emit is None:\n'
        '            emit = self._apply_existing_event_pipeline\n'
        '        detected = emit_tensor_events(\n'
        '            batch_meta=batch_meta,\n'
        '            frame_meta=frame_meta,\n'
        '            camera_name=camera_name,\n'
        '            pyds_module=pyds,\n'
        '            detections_from_tensor=self._detections_from_tensor,\n'
        '            add_osd_overlays=self._add_osd_overlays,\n'
        '            apply_existing_event_pipeline=emit,\n'
        '            feature_flags_for_camera=self._feature_flags_for_camera,\n'
        '            event_type_for_label=self._event_type_for_label,\n'
        '            object_meta_events_for_frame=self._object_meta_events_from_frame,\n'
        '        )\n'
        '        if self._crop_pose_enabled:\n'
        '            detected += self._emit_crop_pose_events(batch_meta, frame_meta, camera_name, emit)\n'
        '        detected += self._emit_helmet_object_events(batch_meta, frame_meta, camera_name, emit)\n'
        '        return detected',
        '    def _get_live_detections_lock(self) -> Any:\n'
        '        """__new__ 기반 경량 테스트에서도 라이브 탐지 캐시 락을 지연 초기화해 안전하게 반환한다."""\n'
        '        lock = getattr(self, "_live_detections_lock", None)\n'
        '        if lock is None:\n'
        '            lock = threading.Lock()\n'
        '            self._live_detections_lock = lock\n'
        '        if not hasattr(self, "_live_detections"):\n'
        '            self._live_detections = {}\n'
        '        return lock\n'
        '\n'
        '    def _record_live_detections(\n'
        '        self,\n'
        '        camera_name: str,\n'
        '        events: List[DetectionEvent],\n'
        '        *,\n'
        '        infer_done: bool = True,\n'
        '    ) -> None:\n'
        '        """현재 추론 프레임의 정규화 bbox·라벨을 메모리 캐시에 갱신한다."""\n'
        '        if not infer_done and not events:\n'
        '            return\n'
        '        frame_width, frame_height = ds_element_config.streammux_dimensions()\n'
        '        fw = float(max(1, frame_width))\n'
        '        fh = float(max(1, frame_height))\n'
        '        priority = {"fall_detected": 0, "head": 1, "helmet": 2, "person": 3}\n'
        '        fall_ids = {\n'
        '            ev.object_id\n'
        '            for ev in events\n'
        '            if ev.event_type == EventType.FALL_DETECTED and ev.object_id is not None\n'
        '        }\n'
        '        items: List[Dict[str, Any]] = []\n'
        '        for ev in events:\n'
        '            if ev.event_type == EventType.PERSON and ev.object_id is not None and ev.object_id in fall_ids:\n'
        '                continue\n'
        '            bx = max(0.0, min(1.0, float(ev.x) / fw))\n'
        '            by = max(0.0, min(1.0, float(ev.y) / fh))\n'
        '            bw = max(0.0, min(1.0 - bx, float(ev.width) / fw))\n'
        '            bh = max(0.0, min(1.0 - by, float(ev.height) / fh))\n'
        '            if bw <= 0.0 or bh <= 0.0:\n'
        '                continue\n'
        '            label = ev.event_type.value\n'
        '            conf = max(0.0, min(1.0, float(ev.confidence)))\n'
        '            items.append({\n'
        '                "label": label,\n'
        '                "confidence": round(conf, 3),\n'
        '                "box": [round(bx, 4), round(by, 4), round(bw, 4), round(bh, 4)],\n'
        '                "object_id": ev.object_id,\n'
        '            })\n'
        '        items.sort(key=lambda item: (priority.get(item["label"], 4), -item["confidence"]))\n'
        '        if len(items) > 32:\n'
        '            items = items[:32]\n'
        '        snapshot = {\n'
        '            "camera_id": camera_name,\n'
        '            "observed_at": time.time(),\n'
        '            "frame_width": int(frame_width),\n'
        '            "frame_height": int(frame_height),\n'
        '            "detections": items,\n'
        '        }\n'
        '        with self._get_live_detections_lock():\n'
        '            self._live_detections[camera_name] = snapshot\n'
        '\n'
        '    def get_live_detections(self, camera_id: Optional[str] = None) -> Dict[str, Any]:\n'
        '        """루프백 /detections 조회용 최신 프레임 탐지 스냅샷을 반환한다."""\n'
        '        with self._get_live_detections_lock():\n'
        '            if camera_id is not None:\n'
        '                entry = self._live_detections.get(camera_id)\n'
        '                cameras = {camera_id: dict(entry)} if entry is not None else {}\n'
        '            else:\n'
        '                cameras = {cam: dict(entry) for cam, entry in self._live_detections.items()}\n'
        '        return {"cameras": cameras, "server_time": time.time()}\n'
        '\n'
        '    def _emit_tensor_events(\n'
        '        self, batch_meta: Any, frame_meta: Any, camera_name: str,\n'
        '        emit: Optional[Callable[[str, List[DetectionEvent]], None]] = None,\n'
        '    ) -> int:\n'
        '        """텐서 메타 기반 이벤트 생성/후처리를 수행하고 처리 건수를 반환한다."""\n'
        '        # 배치 처리 시 기본·보조 모델 출력을 같은 프레임에서 먼저 대조한다.\n'
        '        raw_emit = self._apply_existing_event_pipeline if emit is None else emit\n'
        '        frame_events: List[DetectionEvent] = []\n'
        '\n'
        '        def _collect_emit(cam: str, evs: List[DetectionEvent]) -> None:\n'
        '            if evs:\n'
        '                frame_events.extend(evs)\n'
        '            raw_emit(cam, evs)\n'
        '\n'
        '        detected = emit_tensor_events(\n'
        '            batch_meta=batch_meta,\n'
        '            frame_meta=frame_meta,\n'
        '            camera_name=camera_name,\n'
        '            pyds_module=pyds,\n'
        '            detections_from_tensor=self._detections_from_tensor,\n'
        '            add_osd_overlays=self._add_osd_overlays,\n'
        '            apply_existing_event_pipeline=_collect_emit,\n'
        '            feature_flags_for_camera=self._feature_flags_for_camera,\n'
        '            event_type_for_label=self._event_type_for_label,\n'
        '            object_meta_events_for_frame=self._object_meta_events_from_frame,\n'
        '        )\n'
        '        if self._crop_pose_enabled:\n'
        '            detected += self._emit_crop_pose_events(batch_meta, frame_meta, camera_name, _collect_emit)\n'
        '        detected += self._emit_helmet_object_events(batch_meta, frame_meta, camera_name, _collect_emit)\n'
        '        self._record_live_detections(\n'
        '            camera_name,\n'
        '            frame_events,\n'
        '            infer_done=bool(getattr(frame_meta, "bInferDone", True)),\n'
        '        )\n'
        '        return detected',
        "deepstream_processor.py:emit",
    )
    compile(ds_text, "src/core/deepstream_processor.py", "exec")
    ds_path.write_text(ds_text, encoding="utf-8")
    hashes["src/core/deepstream_processor.py"] = sha(ds_path)

    svc_path = package / "overlay/application/src/services/edge_service.py"
    svc_text = svc_path.read_text(encoding="utf-8")
    svc_text = _replace_once(
        svc_text,
        '        samples[key] = value\n    return samples\n\n\nclass EdgeServiceSupervisor:',
        '        samples[key] = value\n'
        '    return samples\n\n\n'
        'def _read_detections(port):\n'
        '    """루프백 메트릭 서버의 최신 프레임 탐지 박스 JSON을 읽는다(미지원/지연 시 None)."""\n'
        '    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=0.5)\n'
        '    try:\n'
        '        connection.request("GET", "/detections")\n'
        '        response = connection.getresponse()\n'
        '        body = response.read(65537)\n'
        '        if response.status != 200 or len(body) > 65536:\n'
        '            return None\n'
        '        parsed = json.loads(body)\n'
        '        return parsed if isinstance(parsed, dict) else None\n'
        '    except (OSError, http.client.HTTPException, ValueError):\n'
        '        return None\n'
        '    finally:\n'
        '        connection.close()\n\n\n'
        'class EdgeServiceSupervisor:',
        "edge_service.py:read_detections",
    )
    svc_text = _replace_once(
        svc_text,
        '            return response\n\n    def capture_observation(',
        '            return response\n\n'
        '    def live_detections(self):\n'
        '        """현재 실행 중인 로컬 AI의 최신 프레임 탐지 박스만 실행 신원과 묶어 반환한다."""\n'
        '        with self.mutex:\n'
        '            now = self.clock()\n'
        '            ready = (\n'
        '                self.status == "running"\n'
        '                and self.process is not None\n'
        '                and self.process.poll() is None\n'
        '                and self.last_progress is not None\n'
        '                and now - self.last_progress < self.manifest.data["stale_after_seconds"]\n'
        '                and self.fps is not None\n'
        '                and self.desired\n'
        '                and self.applied == self.desired["command_id"]\n'
        '            )\n'
        '            camera_id = self.manifest.data["camera_id"]\n'
        '            if not ready or not self.session_id or not self.desired:\n'
        '                return {"node_id": self.node_id, "camera_id": camera_id, "running": False, "detections": []}\n'
        '            identity = {\n'
        '                "node_id": self.node_id,\n'
        '                "camera_id": camera_id,\n'
        '                "assignment_id": self.desired["assignment_id"],\n'
        '                "epoch": self.desired["epoch"],\n'
        '                "session_id": self.session_id,\n'
        '                "supervisor_boot_id": self.boot_id,\n'
        '            }\n'
        '            port = self.manifest.port\n'
        '        payload = _read_detections(port)\n'
        '        if not isinstance(payload, dict):\n'
        '            return {"node_id": self.node_id, "camera_id": camera_id, "running": False, "detections": []}\n'
        '        cameras = payload.get("cameras")\n'
        '        entry = cameras.get(camera_id) if isinstance(cameras, dict) else None\n'
        '        if not isinstance(entry, dict):\n'
        '            return {"node_id": self.node_id, "camera_id": camera_id, "running": False, "detections": []}\n'
        '        observed = entry.get("observed_at")\n'
        '        if type(observed) not in (int, float) or not math.isfinite(observed) or abs(time.time() - float(observed)) > 3.0:\n'
        '            return {"node_id": self.node_id, "camera_id": camera_id, "running": False, "detections": []}\n'
        '        return {\n'
        '            **identity,\n'
        '            "running": True,\n'
        '            "observed_at": _utc(float(observed)),\n'
        '            "frame_width": int(entry.get("frame_width", 1920)),\n'
        '            "frame_height": int(entry.get("frame_height", 1080)),\n'
        '            "detections": entry.get("detections") if isinstance(entry.get("detections"), list) else [],\n'
        '        }\n\n'
        '    def capture_observation(',
        "edge_service.py:live_detections",
    )
    svc_text = _replace_once(
        svc_text,
        '            if method == "GET" and self.path == "/v1/node/status":\n'
        '                self._authorize()\n'
        '                result = self.server.supervisor.snapshot()',
        '            if method == "GET" and self.path == "/v1/node/status":\n'
        '                self._authorize()\n'
        '                result = self.server.supervisor.snapshot()\n'
        '            elif method == "GET" and self.path == "/v1/node/detections":\n'
        '                self._authorize()\n'
        '                result = self.server.supervisor.live_detections()',
        "edge_service.py:route",
    )
    compile(svc_text, "src/services/edge_service.py", "exec")
    svc_path.write_text(svc_text, encoding="utf-8")
    hashes["src/services/edge_service.py"] = sha(svc_path)

    # edge_controller_api.py는 LiveDetectionCache 정의를 worktree에서 정확히 재사용해 단일 소스를 유지한다.
    wt_ctrl = (DEPLOY.parent / "src/services/edge_controller_api.py").read_text(encoding="utf-8")
    cache_start = wt_ctrl.index("class LiveDetectionCache:")
    cache_end = wt_ctrl.index("\n\nclass EdgeControllerHandler(")
    cache_src = wt_ctrl[cache_start:cache_end]

    ctrl_path = package / "overlay/application/src/services/edge_controller_api.py"
    ctrl_text = ctrl_path.read_text(encoding="utf-8")
    ctrl_text = _replace_once(
        ctrl_text,
        'import re\nimport sqlite3\nfrom pathlib import Path\n\n'
        'from src.services.edge_orchestrator import (\n'
        '    EdgeRegistryHandler,\n'
        '    RegistryError,\n'
        '    _fields,\n'
        '    create_edge_server,\n'
        ')',
        'import math\nimport re\nimport sqlite3\nimport threading\nimport time\nfrom pathlib import Path\n\n'
        'from src.services.edge_orchestrator import (\n'
        '    EdgeRegistryHandler,\n'
        '    RegistryError,\n'
        '    _fields,\n'
        '    _identifier,\n'
        '    _sample_time,\n'
        '    _utc,\n'
        '    create_edge_server,\n'
        ')\n\n\n'
        + cache_src,
        "edge_controller_api.py:imports_and_cache",
    )
    ctrl_text = _replace_once(
        ctrl_text,
        'if self.path.endswith("/preview") or self.path.startswith("/v1/orchestration/automatic-mode"):',
        'if (\n'
        '            self.path.endswith("/preview")\n'
        '            or self.path == "/v1/detections"\n'
        '            or self.path.startswith("/v1/orchestration/automatic-mode")\n'
        '        ):',
        "edge_controller_api.py:headers",
    )
    ctrl_text = _replace_once(
        ctrl_text,
        '            result = re.fullmatch(r"/v1/nodes/([A-Za-z0-9_.-]+)/results", self.path)\n',
        '            result = re.fullmatch(r"/v1/nodes/([A-Za-z0-9_.-]+)/results", self.path)\n'
        '            detections_push = re.fullmatch(r"/v1/nodes/([A-Za-z0-9_.-]+)/detections", self.path)\n',
        "edge_controller_api.py:regex",
    )
    ctrl_text = _replace_once(
        ctrl_text,
        '            elif method == "POST" and result:\n'
        '                self._authorize(result[1])\n'
        '                response = store.receive(result[1], self._body())\n',
        '            elif method == "POST" and result:\n'
        '                self._authorize(result[1])\n'
        '                response = store.receive(result[1], self._body())\n'
        '            elif method == "POST" and detections_push:\n'
        '                self._authorize(detections_push[1])\n'
        '                response = self.server.live_detections.update(detections_push[1], self._body())\n'
        '            elif method == "GET" and self.path == "/v1/detections":\n'
        '                self._authorize()\n'
        '                response = self.server.live_detections.snapshot(store)\n',
        "edge_controller_api.py:routes",
    )
    ctrl_text = _replace_once(
        ctrl_text,
        '    server.preview_relay = preview_relay\n'
        '    server.registry = registry\n'
        '    server.ownership = ownership\n'
        '    return server',
        '    server.preview_relay = preview_relay\n'
        '    server.live_detections = LiveDetectionCache(owner_ttl_seconds=0.5)\n'
        '    server.registry = registry\n'
        '    server.ownership = ownership\n'
        '    return server',
        "edge_controller_api.py:server_attr",
    )
    compile(ctrl_text, "src/services/edge_controller_api.py", "exec")
    ctrl_path.write_text(ctrl_text, encoding="utf-8")
    hashes["src/services/edge_controller_api.py"] = sha(ctrl_path)


def build_fps_candidate(base, output, *, shutdown=False, wal=False, upright_hd=False, live_overlay=False):
    """부팅 수정본의 4폴 구성 위에 검증된 개선(WAL·정방향·고화질·실시간 박스 오버레이)만 결정적으로 적용한다."""
    manifest = "SHA256SUMS.txt"
    install_dir = "four-pole-20261209"
    if live_overlay:
        parent_sha = FPS4_SHA
        parent_name = NEW + "-fps4"
        package_name = NEW + "-fps5"
        old_dest = install_dir + "-fps4"
        new_dest = install_dir + "-fps5"
    elif upright_hd:
        parent_sha = FPS3_SHA
        parent_name = NEW + "-fps3"
        package_name = NEW + "-fps4"
        old_dest = install_dir + "-fps3"
        new_dest = install_dir + "-fps4"
    elif wal:
        parent_sha = FPS2_SHA
        parent_name = NEW + "-fps2"
        package_name = NEW + "-fps3"
        old_dest = install_dir + "-fps2"
        new_dest = install_dir + "-fps3"
    else:
        parent_sha = FPS1_SHA if shutdown else BOOTFIX_SHA
        parent_name = FPS_PACKAGE if shutdown else NEW
        package_name = NEW + "-fps2" if shutdown else FPS_PACKAGE
        old_dest = install_dir + "-fps1" if shutdown else install_dir
        new_dest = install_dir + ("-fps2" if shutdown else "-fps1")
    check_input(base, output, parent_sha)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        scratch = Path(tmp)
        stage = scratch / "usb"
        shutil.copytree(base, stage)
        archive = stage / (parent_name + ".tar.gz")
        with tarfile.open(archive) as tar:
            tar.extractall(scratch, filter="data")
        archive.unlink()
        package = (scratch / parent_name).rename(scratch / package_name)
        runtime = package / "RUNTIME_PY_SHA256SUMS"
        old_hash = sha(runtime)
        if live_overlay:
            hashes = {name: digest for digest, name in
                      (line.split("  ", 1) for line in runtime.read_text().splitlines())}
            _patch_fps5_overlays(package, hashes)
            runtime.write_text("".join(f"{digest}  {name}\n" for name, digest in sorted(hashes.items())))
        elif upright_hd:
            # 현장 PTZ 정방향 설치에 맞춰 템플릿의 180도 회전 전파를 차단한 prepare_runtime.py만 교체한다.
            shutil.copyfile(DEPLOY / "jetson-acd/prepare_runtime.py", package / "kit/prepare_runtime.py")
            seal(package / "kit", "SHA256SUMS")
        else:
            hashes = {name: digest for digest, name in
                      (line.split("  ", 1) for line in runtime.read_text().splitlines())}
            names = ["src/core/video_event_ingest.py", "src/event_ingest_store.py"]
            if shutdown:
                names.append("src/bootstrap/runtime.py")
            for name in names:
                if name not in hashes:
                    raise ValueError(f"기준 실행 목록 누락: {name}")
                target = package / "overlay/application" / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(DEPLOY.parent / name, target)
                hashes[name] = sha(target)
            runtime.write_text("".join(f"{digest}  {name}\n" for name, digest in sorted(hashes.items())))
            # 고정한 기준 설치기의 기존 오버레이 목록을 보존한다. 제어기 파일도 여기에 포함된다.
            installer = package / "install.py"
            anchor = '    "application/src/core/video_event_ingest.py",\n'
            text = installer.read_text()
            if text.count(anchor) != 1:
                raise ValueError("기준 설치기 영상 오버레이 불일치")
            if wal:
                # fps2 기준 설치기는 이미 세 영상 접수/종료 오버레이를 모두 포함한다.
                for required in (
                    "application/src/core/video_event_ingest.py",
                    "application/src/event_ingest_store.py",
                    "application/src/bootstrap/runtime.py",
                ):
                    if f'    "{required}",\n' not in text:
                        raise ValueError(f"기준 설치기 오버레이 누락: {required}")
            else:
                addition = "src/bootstrap/runtime.py" if shutdown else "src/event_ingest_store.py"
                installer.write_text(text.replace(anchor, anchor + f'    "application/{addition}",\n'))
        version_file = package / "VERSION.json"
        version = json.loads(version_file.read_text())
        version.update(version=package_name, package_name=package_name, base_usb_manifest_sha256=parent_sha)
        version_file.write_text(json.dumps(version, indent=2) + "\n")
        seal(package, "PACKAGE_SHA256SUMS")
        pack(package, stage / (package_name + ".tar.gz"))
        if live_overlay:
            refresh_minipc(
                stage,
                scratch,
                files=(
                    "archive_api.py",
                    "tls_reverse_proxy.py",
                    "console-design.css",
                    "edge-console.mjs",
                    "live-console.mjs",
                    "public-demo.html",
                ),
                release=WEB_FPS5,
            )
        elif upright_hd:
            refresh_minipc(stage, scratch)
            shutil.copyfile(DEPLOY / "field-setup/README.md", stage / "field-setup/README.md")
        for file in ("README.md", "field-setup/site.env", "field-setup/site.env.example", "field-setup/field_setup.py"):
            path = stage / file
            text = path.read_text().replace(parent_name, package_name).replace(old_dest, new_dest)
            if file == "README.md":
                if live_overlay:
                    text = text.replace(WEB, WEB_FPS5)
                    note = (
                        "1080p WebRTC 위에 담당 노드의 실시간 AI 탐지 박스·라벨을 캔버스 오버레이(ON/OFF)로 표시하고, "
                        "미니PC 보관함 색인 지연(15초 주기·30만 배치 상한)과 TLS 프록시 정상 연결 종료 예외를 개선했다."
                    )
                elif upright_hd:
                    note = (
                        "현장 PTZ 정방향 설치에 맞춰 Jetson 런타임 생성기의 180도 회전 전파와 설치 예시의 회전 기본값을 제거했고, "
                        "관제 라이브 4분할 기본을 고화질(1080p)로 전환(저사양 로컬 미니PC용 경량 전환 제공)했다."
                    )
                elif wal:
                    note = (
                        "감독 세션의 원본 접수 DB에 WAL+FULL 영속 연결과 단일 로컬 제출 커밋을 적용하고, "
                        "송신함 적재 중 영상 스레드 잠금 대기를 분리했다."
                    )
                elif shutdown:
                    note = "영상 입력 종료 시 마지막에 영속 접수된 원본까지 송신함으로 이관한다."
                else:
                    note = (
                        "이 시험본은 사건 접수 DB의 쓰기 횟수를 줄였다. 단일 Jetson의 4채널 다인 장면에서 "
                        "240초간 채널별 10초 구간 96개가 모두 추론 6 FPS 이상인지 확인하고, "
                        "유효 사건 원본과 폴별 미니PC 영수증의 일치 여부를 기록한다."
                    )
                text = text.replace(old_hash, sha(runtime)).replace("## 설치 전 현장점검", note + "\n\n## 설치 전 현장점검")
            path.write_text(text)
        seal(stage, manifest)
        stage.rename(output)
    return sha(output / manifest)


def build_minipc_ui_fix(base, output):
    """검증된 fps5 Jetson 패키지는 바이트 그대로 유지하고 미니PC 단독 관제 웹 CSS 수정만 반영한다."""
    manifest = "SHA256SUMS.txt"
    check_input(base, output, FPS5_SHA)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        scratch = Path(tmp)
        stage = scratch / "usb"
        shutil.copytree(base, stage)
        refresh_minipc(
            stage,
            scratch,
            files=(
                "archive_api.py",
                "tls_reverse_proxy.py",
                "console-design.css",
                "edge-console.mjs",
                "live-console.mjs",
                "public-demo.html",
            ),
            release=WEB_FPS6,
        )
        readme = stage / "README.md"
        text = readme.read_text(encoding="utf-8")
        text = _replace_once(text, WEB_FPS5, WEB_FPS6, "README.md:web_release")
        note = (
            "현장 단독 관제(`data-standalone-console=\"enabled\"`)에서 개요·설정 탭 표시, "
            "라이브 좌측 경고 기록 2열 배치, 중복 인라인 로그인 바 숨김, 사이드바 활성 메뉴 고정 CSS를 보정하고 "
            "구버전 제어기 혼합 시 실시간 탐지 폴링 백오프를 적용했다."
        )
        text = _replace_once(
            text,
            "## 설치 전 현장점검",
            note + "\n\n## 설치 전 현장점검",
            "README.md:fps6_note",
        )
        readme.write_text(text, encoding="utf-8")
        seal(stage, manifest)
        stage.rename(output)
    return sha(output / manifest)


def build_minipc_sensor_bundle(base, output):
    """검증된 fps5 Jetson 바이트는 그대로 유지하고 미니PC 단독 센서 수신·TLV 파서·MQTT 브리지를 추가한다."""
    manifest = "SHA256SUMS.txt"
    check_input(base, output, FPS6_SHA)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        scratch = Path(tmp)
        stage = scratch / "usb"
        shutil.copytree(base, stage)
        refresh_minipc(
            stage,
            scratch,
            files=(
                "archive_api.py",
                "tls_reverse_proxy.py",
                "deploy_minipc_console.py",
                "console-design.css",
                "edge-console.mjs",
                "live-console.mjs",
                "public-demo.html",
                "sensor_readings.py",
                "sensor_mqtt_bridge.py",
                "cctv-minipc-sensor-mqtt.service",
                "sensor-mqtt.env.example",
                "tlv/__init__.py",
                "tlv/parser.py",
                "tlv/transformer_v0.py",
                "tlv/transformer_v1.py",
                "vendor/paho_mqtt-2.1.0-py3-none-any.whl",
            ),
            release=WEB_FPS7,
        )
        readme = stage / "README.md"
        text = readme.read_text(encoding="utf-8")
        text = _replace_once(text, WEB_FPS6, WEB_FPS7, "README.md:web_release_fps7")
        note = (
            "미니PC 현장 단독 관제에 `센서 수신 로그` 탭과 자체 `/api/v1/sensor-readings`(GET/POST)를 내장하고, "
            "기존 `parser-python/tlv` 디코더 재활용(JSON·Raw Base64 TLV 모두 수용, 미해석 프레임 원문 보존)과 오프라인 `paho-mqtt` wheel 동봉 MQTT 브리지(`sensor_mqtt_bridge.py`)를 포함했다."
        )
        text = _replace_once(
            text,
            "## 설치 전 현장점검",
            note + "\n\n## 설치 전 현장점검",
            "README.md:fps7_note",
        )
        readme.write_text(text, encoding="utf-8")
        seal(stage, manifest)
        stage.rename(output)
    return sha(output / manifest)


def _check_py38_syntax(source, filename):
    """구형 JetPack(Python 3.8)에서 실행되는 Jetson 오버레이의 문법 호환성을 빌드 시점에 검증한다."""
    compile(source, filename, "exec")
    ast.parse(source, filename=filename, feature_version=(3, 8))


def _patch_fps8_overlays(package, hashes):
    """fps5 검증본의 authority/drain·실시간 오버레이 기준을 유지한 채 4폴 위험구역·인파 연동 패치를 반영한다."""
    # worktree HEAD와 fps5 기준이 바이트 단위 일치하는 5개 파일은 worktree 소스를 그대로 복사한다.
    direct_copies = (
        "src/services/edge_ownership.py",
        "src/services/processor_metrics.py",
        "src/services/edge_node_agent.py",
        "src/core/_deepstream_event_queue.py",
        "src/utils/zone_detection.py",
    )
    for name in direct_copies:
        if name not in hashes:
            raise ValueError(f"기준 실행 목록 누락: {name}")
        target = package / "overlay/application" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(DEPLOY.parent / name, target)
        _check_py38_syntax(target.read_text(encoding="utf-8"), name)
        hashes[name] = sha(target)

    installer = package / "install.py"
    inst_text = installer.read_text(encoding="utf-8")
    ds_anchor = '    "application/src/core/deepstream_processor.py",\n'
    inst_text = _replace_once(
        inst_text,
        ds_anchor,
        ds_anchor + '    "application/src/utils/zone_detection.py",\n',
        "install.py:zone_detection",
    )
    installer.write_text(inst_text, encoding="utf-8")

    # 1) partitioned_storage.py (application + integration 양쪽 모두 동일 zones_config CAS 메서드 주입)
    wt_part = (DEPLOY.parent / "src/services/edge_shared_owner/partitioned_storage.py").read_text(encoding="utf-8")
    z_start = wt_part.index("    def zones_config(self, controller_boot_id, camera_id=None, zones=None):")
    z_end = wt_part.index("\n    def _archived_assignment(", z_start)
    zones_config_method = wt_part[z_start:z_end]

    for rel, hash_key in (
        ("overlay/application/src/services/edge_shared_owner/partitioned_storage.py",
         "src/services/edge_shared_owner/partitioned_storage.py"),
        ("overlay/integration/partitioned_storage.py", None),
    ):
        part_path = package / rel
        part_text = part_path.read_text(encoding="utf-8")
        part_text = _replace_once(
            part_text,
            "from src.services.edge_orchestrator import RegistryError, _fields, _identifier, _number\n",
            "from src.services.edge_orchestrator import RegistryError, _fields, _identifier, _number, _utc\n",
            f"{rel}:import_utc",
        )
        part_text = _replace_once(
            part_text,
            "    _uuid,\n    validate_result,\n",
            "    _uuid,\n    validate_camera_zones,\n    validate_result,\n",
            f"{rel}:import_validate_zones",
        )
        part_text = _replace_once(
            part_text,
            "                    existing_workloads='unchanged')\n\n    def direct_batch_authority(",
            "                    existing_workloads='unchanged')\n\n"
            + zones_config_method
            + "\n\n    def direct_batch_authority(",
            f"{rel}:zones_config",
        )
        _check_py38_syntax(part_text, rel)
        part_path.write_text(part_text, encoding="utf-8")
        if hash_key is not None:
            hashes[hash_key] = sha(part_path)

    # 2) owner_http_store.py: zones_config 위임 메서드 추가
    owner_path = package / "overlay/application/src/services/edge_shared_owner/owner_http_store.py"
    owner_text = owner_path.read_text(encoding="utf-8")
    owner_text = _replace_once(
        owner_text,
        "    def automatic_mode(self, body=None):\n"
        "        self._control()\n"
        "        return self._call(self.store.automatic_mode, self.boot_id, body)\n",
        "    def automatic_mode(self, body=None):\n"
        "        self._control()\n"
        "        return self._call(self.store.automatic_mode, self.boot_id, body)\n\n"
        "    def zones_config(self, camera_id=None, zones=None):\n"
        "        self._control()\n"
        "        return self._call(self.store.zones_config, self.boot_id, camera_id, zones)\n",
        "owner_http_store.py:zones_config",
    )
    _check_py38_syntax(owner_text, "src/services/edge_shared_owner/owner_http_store.py")
    owner_path.write_text(owner_text, encoding="utf-8")
    hashes["src/services/edge_shared_owner/owner_http_store.py"] = sha(owner_path)

    # 3) edge_controller_api.py: LiveDetectionCache(zone_counts 포함) + /v1/zones·/v1/nodes/<id>/zones 라우트 추가
    wt_ctrl = (DEPLOY.parent / "src/services/edge_controller_api.py").read_text(encoding="utf-8")
    wt_cache_start = wt_ctrl.index("class LiveDetectionCache:")
    wt_cache_end = wt_ctrl.index("\n\nclass EdgeControllerHandler(", wt_cache_start)
    wt_cache_src = wt_ctrl[wt_cache_start:wt_cache_end]

    ctrl_path = package / "overlay/application/src/services/edge_controller_api.py"
    ctrl_text = ctrl_path.read_text(encoding="utf-8")
    old_cache_start = ctrl_text.index("class LiveDetectionCache:")
    old_cache_end = ctrl_text.index("\n\nclass EdgeControllerHandler(", old_cache_start)
    ctrl_text = ctrl_text[:old_cache_start] + wt_cache_src + ctrl_text[old_cache_end:]
    ctrl_text = _replace_once(
        ctrl_text,
        '            or self.path == "/v1/detections"\n'
        '            or self.path.startswith("/v1/orchestration/automatic-mode")\n',
        '            or self.path == "/v1/detections"\n'
        '            or self.path == "/v1/zones"\n'
        '            or self.path.startswith("/v1/zones/")\n'
        '            or self.path.endswith("/zones")\n'
        '            or self.path.startswith("/v1/orchestration/automatic-mode")\n',
        "edge_controller_api.py:zones_headers",
    )
    ctrl_text = _replace_once(
        ctrl_text,
        '            detections_push = re.fullmatch(r"/v1/nodes/([A-Za-z0-9_.-]+)/detections", self.path)\n',
        '            detections_push = re.fullmatch(r"/v1/nodes/([A-Za-z0-9_.-]+)/detections", self.path)\n'
        '            zones_node = re.fullmatch(r"/v1/nodes/([A-Za-z0-9_.-]+)/zones", self.path)\n'
        '            zone_cam = re.fullmatch(r"/v1/zones/([A-Za-z0-9_.-]+)", self.path)\n',
        "edge_controller_api.py:zones_regex",
    )
    ctrl_text = _replace_once(
        ctrl_text,
        '            elif method == "GET" and self.path == "/v1/detections":\n'
        '                self._authorize()\n'
        '                response = self.server.live_detections.snapshot(store)\n',
        '            elif method == "GET" and self.path == "/v1/detections":\n'
        '                self._authorize()\n'
        '                response = self.server.live_detections.snapshot(store)\n'
        '            elif method == "GET" and self.path == "/v1/zones":\n'
        '                self._authorize()\n'
        '                if not hasattr(store, "zones_config"):\n'
        '                    raise RegistryError(503, "zones_config_unavailable")\n'
        '                response = store.zones_config()\n'
        '            elif method == "GET" and zones_node:\n'
        '                # 노드 에이전트는 reader 토큰 대신 자기 노드 토큰으로 공용 구역 설정을 조회한다.\n'
        '                self._authorize(zones_node[1])\n'
        '                if not hasattr(store, "zones_config"):\n'
        '                    raise RegistryError(503, "zones_config_unavailable")\n'
        '                response = store.zones_config()\n'
        '            elif method == "GET" and zone_cam:\n'
        '                self._authorize()\n'
        '                if not hasattr(store, "zones_config"):\n'
        '                    raise RegistryError(503, "zones_config_unavailable")\n'
        '                response = store.zones_config(zone_cam[1])\n'
        '            elif method == "POST" and zone_cam:\n'
        '                # 구역 수정은 운영자(automatic_mode) 또는 control 역할 토큰만 허용한다.\n'
        '                try:\n'
        '                    self._authorize_token(self.server.role_tokens.get("automatic_mode"))\n'
        '                except RegistryError as err:\n'
        '                    if err.status != 401:\n'
        '                        raise\n'
        '                    self._authorize_token(self.server.role_tokens.get("control"))\n'
        '                if not hasattr(store, "zones_config"):\n'
        '                    raise RegistryError(503, "zones_config_unavailable")\n'
        '                body = self._body()\n'
        '                if not isinstance(body, dict) or "zones" not in body:\n'
        '                    raise RegistryError(400, "invalid_zones_payload")\n'
        '                response = store.zones_config(zone_cam[1], body["zones"])\n',
        "edge_controller_api.py:zones_routes",
    )
    _check_py38_syntax(ctrl_text, "src/services/edge_controller_api.py")
    ctrl_path.write_text(ctrl_text, encoding="utf-8")
    hashes["src/services/edge_controller_api.py"] = sha(ctrl_path)

    # 4) edge_service.py: _push_zones, apply_zones, zone_counts, POST /v1/node/zones 추가
    wt_svc = (DEPLOY.parent / "src/services/edge_service.py").read_text(encoding="utf-8")
    pz_start = wt_svc.index("def _push_zones(port, camera_id, zones):")
    pz_end = wt_svc.index("\n\nclass EdgeServiceSupervisor:", pz_start)
    push_zones_src = wt_svc[pz_start:pz_end]

    az_start = wt_svc.index("    def apply_zones(self, payload):")
    az_end = wt_svc.index("\n\n    def capture_observation(", az_start)
    apply_zones_src = wt_svc[az_start:az_end]

    svc_path = package / "overlay/application/src/services/edge_service.py"
    svc_text = svc_path.read_text(encoding="utf-8")
    svc_text = _replace_once(
        svc_text,
        "\n\nclass EdgeServiceSupervisor:",
        "\n\n" + push_zones_src + "\n\nclass EdgeServiceSupervisor:",
        "edge_service.py:push_zones",
    )
    svc_text = _replace_once(
        svc_text,
        '            "detections": entry.get("detections") if isinstance(entry.get("detections"), list) else [],\n'
        '        }\n\n'
        '    def capture_observation(',
        '            "detections": entry.get("detections") if isinstance(entry.get("detections"), list) else [],\n'
        '            "zone_counts": entry.get("zone_counts") if isinstance(entry.get("zone_counts"), dict) else {},\n'
        '        }\n\n'
        + apply_zones_src
        + '\n\n    def capture_observation(',
        "edge_service.py:apply_zones",
    )
    svc_text = _replace_once(
        svc_text,
        '            elif method == "GET" and self.path == "/v1/node/detections":\n'
        '                self._authorize()\n'
        '                result = self.server.supervisor.live_detections()\n',
        '            elif method == "GET" and self.path == "/v1/node/detections":\n'
        '                self._authorize()\n'
        '                result = self.server.supervisor.live_detections()\n'
        '            elif method == "POST" and self.path == "/v1/node/zones":\n'
        '                # 동일 호스트의 노드 에이전트(로컬 주소) 또는 control 토큰만 구역 동기화를 허용한다.\n'
        '                try:\n'
        '                    self._authorize(self.server.supervisor.node_id)\n'
        '                except RegistryError as err:\n'
        '                    if err.status != 401:\n'
        '                        raise\n'
        '                    peer_ip = self.client_address[0] if self.client_address else ""\n'
        '                    sock = getattr(self, "connection", None) or getattr(self, "request", None)\n'
        '                    local_ip = sock.getsockname()[0] if sock and hasattr(sock, "getsockname") else ""\n'
        '                    server_ip = self.server.server_address[0] if self.server.server_address else ""\n'
        '                    if peer_ip not in ("127.0.0.1", "::1", server_ip, local_ip):\n'
        '                        raise\n'
        '                    self._authorize()\n'
        '                result = self.server.supervisor.apply_zones(self._body())\n',
        "edge_service.py:node_zones_route",
    )
    _check_py38_syntax(svc_text, "src/services/edge_service.py")
    svc_path.write_text(svc_text, encoding="utf-8")
    hashes["src/services/edge_service.py"] = sha(svc_path)

    # 5) deepstream_processor.py: 무중단 apply_live_zones + 프레임당 1회 _evaluate_frame_zones + zone_counts 전달
    wt_ds = (DEPLOY.parent / "src/core/deepstream_processor.py").read_text(encoding="utf-8")
    alz_start = wt_ds.index("    def _get_zones_lock(self) -> Any:")
    alz_end = wt_ds.index("\n    def update_zones(", alz_start)
    apply_live_zones_src = wt_ds[alz_start:alz_end]

    efz_start = wt_ds.index("    def _evaluate_frame_zones(")
    efz_end = wt_ds.index("\n    def _observe_prepared_pose_events(", efz_start)
    evaluate_frame_zones_src = wt_ds[efz_start:efz_end]

    ds_path = package / "overlay/application/src/core/deepstream_processor.py"
    ds_text = ds_path.read_text(encoding="utf-8")
    ds_text = _replace_once(
        ds_text,
        "\n    def update_zones(\n",
        "\n" + apply_live_zones_src + "\n\n    def update_zones(\n",
        "deepstream_processor.py:apply_live_zones",
    )
    ds_text = _replace_once(
        ds_text,
        '    def _apply_existing_event_pipeline(\n'
        '        self, camera_name: str, events: List[DetectionEvent]\n'
        '    ) -> None:\n'
        '        """기존 트래킹/필터/구역/얼굴 후처리 파이프라인을 적용한다."""\n'
        '        ds_apply_existing_event_pipeline(\n'
        '            camera_name=camera_name,\n'
        '            events=events,\n'
        '            assign_synthetic_object_ids=self._assign_synthetic_object_ids,\n'
        '            track_manager=self.track_manager,\n'
        '            violation_filter=self.violation_filter,\n'
        '            submit_face_work=self._submit_face_work,\n'
        '            zone_manager=self.zone_manager,\n'
        '            enqueue_zone_events_cb=self._enqueue_zone_events,\n'
        '            enqueue_event=self._enqueue_event_or_defer_fall_aux,\n'
        '            add_filtered_event_count=lambda delta: self._increment_stat(\n'
        '                "events_filtered", delta\n'
        '            ),\n'
        '            observe_prepared_events=self._observe_prepared_pose_events,\n'
        '        )\n',
        '    def _apply_existing_event_pipeline(\n'
        '        self, camera_name: str, events: List[DetectionEvent], *, skip_zones: bool = False\n'
        '    ) -> List[DetectionEvent]:\n'
        '        """기존 트래킹/필터/구역/얼굴 후처리 파이프라인을 적용한다."""\n'
        '        return ds_apply_existing_event_pipeline(\n'
        '            camera_name=camera_name,\n'
        '            events=events,\n'
        '            assign_synthetic_object_ids=self._assign_synthetic_object_ids,\n'
        '            track_manager=self.track_manager,\n'
        '            violation_filter=self.violation_filter,\n'
        '            submit_face_work=self._submit_face_work,\n'
        '            zone_manager=self.zone_manager,\n'
        '            enqueue_zone_events_cb=self._enqueue_zone_events,\n'
        '            enqueue_event=self._enqueue_event_or_defer_fall_aux,\n'
        '            add_filtered_event_count=lambda delta: self._increment_stat(\n'
        '                "events_filtered", delta\n'
        '            ),\n'
        '            observe_prepared_events=self._observe_prepared_pose_events,\n'
        '            skip_zones=skip_zones,\n'
        '        )\n\n'
        + evaluate_frame_zones_src
        + '\n',
        "deepstream_processor.py:evaluate_frame_zones",
    )
    ds_text = _replace_once(
        ds_text,
        '    def _record_live_detections(\n'
        '        self,\n'
        '        camera_name: str,\n'
        '        events: List[DetectionEvent],\n'
        '        *,\n'
        '        infer_done: bool = True,\n'
        '    ) -> None:\n',
        '    def _record_live_detections(\n'
        '        self,\n'
        '        camera_name: str,\n'
        '        events: List[DetectionEvent],\n'
        '        *,\n'
        '        infer_done: bool = True,\n'
        '        zone_counts: Optional[Dict[str, int]] = None,\n'
        '    ) -> None:\n',
        "deepstream_processor.py:record_sig",
    )
    ds_text = _replace_once(
        ds_text,
        '            "frame_height": int(frame_height),\n'
        '            "detections": items,\n'
        '        }\n',
        '            "frame_height": int(frame_height),\n'
        '            "detections": items,\n'
        '            "zone_counts": dict(zone_counts or {}),\n'
        '        }\n',
        "deepstream_processor.py:record_zone_counts",
    )
    ds_text = _replace_once(
        ds_text,
        '        raw_emit = self._apply_existing_event_pipeline if emit is None else emit\n'
        '        frame_events: List[DetectionEvent] = []\n\n'
        '        def _collect_emit(cam: str, evs: List[DetectionEvent]) -> None:\n'
        '            if evs:\n'
        '                frame_events.extend(evs)\n'
        '            raw_emit(cam, evs)\n',
        '        raw_emit = self._apply_existing_event_pipeline if emit is None else emit\n'
        '        use_unified_zones = emit is None\n'
        '        frame_events: List[DetectionEvent] = []\n'
        '        zone_inputs: List[DetectionEvent] = []\n\n'
        '        def _collect_emit(cam: str, evs: List[DetectionEvent]) -> None:\n'
        '            if evs:\n'
        '                frame_events.extend(evs)\n'
        '            if use_unified_zones:\n'
        '                filtered = self._apply_existing_event_pipeline(cam, evs, skip_zones=True)\n'
        '                if filtered:\n'
        '                    zone_inputs.extend(filtered)\n'
        '            else:\n'
        '                raw_emit(cam, evs)\n',
        "deepstream_processor.py:unified_collect",
    )
    ds_text = _replace_once(
        ds_text,
        '        self._record_live_detections(\n'
        '            camera_name,\n'
        '            frame_events,\n'
        '            infer_done=bool(getattr(frame_meta, "bInferDone", True)),\n'
        '        )\n',
        '        infer_done = bool(getattr(frame_meta, "bInferDone", True))\n'
        '        zone_counts = (\n'
        '            self._evaluate_frame_zones(camera_name, zone_inputs, infer_done=infer_done)\n'
        '            if use_unified_zones\n'
        '            else {}\n'
        '        )\n'
        '        self._record_live_detections(\n'
        '            camera_name,\n'
        '            frame_events,\n'
        '            infer_done=infer_done,\n'
        '            zone_counts=zone_counts,\n'
        '        )\n',
        "deepstream_processor.py:emit_zone_counts",
    )
    ulzc_start = wt_ds.index("    def _update_live_zone_counts(")
    ulzc_end = wt_ds.index("\n    def get_live_detections(", ulzc_start)
    update_live_zone_counts_src = wt_ds[ulzc_start:ulzc_end]

    ds_text = _replace_once(
        ds_text,
        "\n    def get_live_detections(",
        "\n" + update_live_zone_counts_src + "\n\n    def get_live_detections(",
        "deepstream_processor.py:update_live_zone_counts",
    )
    ds_text = _replace_once(
        ds_text,
        '        previous_frames = self._frames_processed\n'
        '        self._frames_processed, self._tensor_probe_warned = process_batch_frames(\n'
        '            batch_meta=batch_meta,\n'
        '            pyds_module=pyds,\n'
        '            pad_to_camera=self._pad_to_camera,\n'
        '            frames_processed=self._frames_processed,\n'
        '            tensor_probe_warned=self._tensor_probe_warned,\n'
        '            cleanup_interval=1000,\n'
        '            cleanup_callback=self._cleanup_event_filters,\n'
        '            emit_tensor_events_for_frame=self._emit_tensor_events,\n'
        '            object_meta_events_for_frame=self._object_meta_events_from_frame,\n'
        '            apply_existing_event_pipeline=self._apply_existing_event_pipeline,\n'
        '            tensor_warn_log=self._log_tensor_probe_waiting,\n'
        '            prepare_frame=self._context_worker.stamp_frame,\n'
        '            finish_frame=self._context_worker.finish_frame,\n'
        '        )\n',
        '        previous_frames = self._frames_processed\n'
        '        # 배치 프레임에서 pose·helmet·object_meta 그룹을 모두 병합·필터링한 뒤 finish_frame 시점에\n'
        '        # ZoneManager를 프레임당 정확히 1회만 호출해 이중 호출에 의한 진입/이탈 폭주와 인파 카운트 초기화를 막는다.\n'
        '        frame_zone_inputs: Dict[str, List[DetectionEvent]] = {}\n'
        '        frame_infer_done: Dict[str, bool] = {}\n\n'
        '        def _prepare_frame_with_zones(frame_meta: Any, camera_name: str) -> None:\n'
        '            frame_zone_inputs[camera_name] = []\n'
        '            frame_infer_done[camera_name] = bool(getattr(frame_meta, "bInferDone", True))\n'
        '            self._context_worker.stamp_frame(frame_meta, camera_name)\n\n'
        '        def _apply_pipeline_defer_zones(camera_name: str, events: List[DetectionEvent]) -> None:\n'
        '            filtered = self._apply_existing_event_pipeline(camera_name, events, skip_zones=True)\n'
        '            if filtered:\n'
        '                frame_zone_inputs.setdefault(camera_name, []).extend(filtered)\n\n'
        '        def _finish_frame_with_zones(frame_meta: Any, camera_name: str) -> None:\n'
        '            try:\n'
        '                inputs = frame_zone_inputs.pop(camera_name, [])\n'
        '                infer_done = frame_infer_done.pop(camera_name, bool(getattr(frame_meta, "bInferDone", True)))\n'
        '                counts = self._evaluate_frame_zones(camera_name, inputs, infer_done=infer_done)\n'
        '                self._update_live_zone_counts(camera_name, counts)\n'
        '            finally:\n'
        '                self._context_worker.finish_frame(frame_meta, camera_name)\n\n'
        '        self._frames_processed, self._tensor_probe_warned = process_batch_frames(\n'
        '            batch_meta=batch_meta,\n'
        '            pyds_module=pyds,\n'
        '            pad_to_camera=self._pad_to_camera,\n'
        '            frames_processed=self._frames_processed,\n'
        '            tensor_probe_warned=self._tensor_probe_warned,\n'
        '            cleanup_interval=1000,\n'
        '            cleanup_callback=self._cleanup_event_filters,\n'
        '            emit_tensor_events_for_frame=self._emit_tensor_events,\n'
        '            object_meta_events_for_frame=self._object_meta_events_from_frame,\n'
        '            apply_existing_event_pipeline=_apply_pipeline_defer_zones,\n'
        '            tensor_warn_log=self._log_tensor_probe_waiting,\n'
        '            prepare_frame=_prepare_frame_with_zones,\n'
        '            finish_frame=_finish_frame_with_zones,\n'
        '        )\n',
        "deepstream_processor.py:process_batch_frames_zones",
    )
    _check_py38_syntax(ds_text, "src/core/deepstream_processor.py")
    ds_path.write_text(ds_text, encoding="utf-8")
    hashes["src/core/deepstream_processor.py"] = sha(ds_path)


def build_four_pole_zones_candidate(base, output):
    """검증된 fps7 기준 위에 4폴 위험구역·인파분석(MiniPC↔etcd↔Jetson DeepStream) 종단간 연동을 조립한다."""
    manifest = "SHA256SUMS.txt"
    parent_name = NEW + "-fps5"
    package_name = NEW + "-fps8"
    old_dest = "four-pole-20261209-fps5"
    new_dest = "four-pole-20261209-fps8"
    check_input(base, output, FPS7_SHA)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        scratch = Path(tmp)
        stage = scratch / "usb"
        shutil.copytree(base, stage)
        archive = stage / (parent_name + ".tar.gz")
        with tarfile.open(archive) as tar:
            tar.extractall(scratch, filter="data")
        archive.unlink()
        package = (scratch / parent_name).rename(scratch / package_name)
        runtime = package / "RUNTIME_PY_SHA256SUMS"
        old_hash = sha(runtime)
        hashes = {
            name: digest
            for digest, name in (line.split("  ", 1) for line in runtime.read_text().splitlines())
        }
        _patch_fps8_overlays(package, hashes)
        runtime.write_text("".join(f"{digest}  {name}\n" for name, digest in sorted(hashes.items())))
        version_file = package / "VERSION.json"
        version = json.loads(version_file.read_text())
        version.update(version=package_name, package_name=package_name, base_usb_manifest_sha256=FPS7_SHA)
        version_file.write_text(json.dumps(version, indent=2) + "\n")
        seal(package, "PACKAGE_SHA256SUMS")
        pack(package, stage / (package_name + ".tar.gz"))

        refresh_minipc(
            stage,
            scratch,
            files=(
                "archive_api.py",
                "archive.html",
                "archive.js",
                "console-design.css",
                "edge-console.mjs",
                "live-console.mjs",
                "public-demo.html",
            ),
            release=WEB_FPS8,
        )
        for file in ("README.md", "field-setup/site.env", "field-setup/site.env.example", "field-setup/field_setup.py"):
            path = stage / file
            text = path.read_text(encoding="utf-8").replace(parent_name, package_name).replace(old_dest, new_dest)
            if file == "README.md":
                text = _replace_once(text, WEB_FPS7, WEB_FPS8, "README.md:web_release_fps8")
                text = text.replace(old_hash, sha(runtime))
                note = (
                    "미니PC 단독 관제에 `카메라·구역` 탭(위험구역·객체감시·인파분석 인원 임계값 편집 및 라이브 다각형·인원 오버레이)을 복구하고, "
                    "4폴 공용 etcd(`zones-config`)→Jetson `edge_node_agent`→`edge_service`→DeepStream `ZoneManager` 무중단 실시간 동기화와 "
                    "프레임당 1회 구역 판정·`zone_counts` 전달을 연동했다."
                )
                text = _replace_once(
                    text,
                    "## 설치 전 현장점검",
                    note + "\n\n## 설치 전 현장점검",
                    "README.md:fps8_note",
                )
            path.write_text(text, encoding="utf-8")
        seal(stage, manifest)
        stage.rename(output)
    return sha(output / manifest)


def _patch_fps9_overlays(package, hashes):
    """fps8 검증본 위에 2026-12-10 통합 패치(유동 보드 식별값·헬멧 중복 제거·자동/OFF 복귀·OSD 캐시)를 반영한다."""
    # 1) kit (유동 machine_id/venv/template_dir + OFF 전환 복귀) 갱신 후 kit/SHA256SUMS 재봉인
    for kit_file in ("auto_pole.py", "prepare_runtime.py", "serve.py", "topology.py"):
        shutil.copy2(DEPLOY / "jetson-acd" / kit_file, package / "kit" / kit_file)
    seal(package / "kit", "SHA256SUMS")
    # install.py는 worktree 최신본(유동 machine_id/venv/template_dir 지원)을 가져오되 fps8의 zone_detection 오버레이 항목을 유지한다.
    inst_text = (DEPLOY / "jetson-four-pole-package/install.py").read_text(encoding="utf-8")
    ds_anchor = '    "application/src/core/deepstream_processor.py",\n'
    zone_entry = '    "application/src/utils/zone_detection.py",\n'
    if zone_entry not in inst_text:
        inst_text = _replace_once(inst_text, ds_anchor, ds_anchor + zone_entry, "install.py:zone_detection_fps9")
    (package / "install.py").write_text(inst_text, encoding="utf-8")

    # 2) fps8과 바이트 기준이 일치하는 서비스 2종 직접 복사
    for name in ("src/services/edge_auto_handoff.py", "src/services/edge_node_agent.py"):
        if name not in hashes:
            raise ValueError(f"기준 실행 목록 누락: {name}")
        target = package / "overlay/application" / name
        shutil.copy2(DEPLOY.parent / name, target)
        _check_py38_syntax(target.read_text(encoding="utf-8"), name)
        hashes[name] = sha(target)

    # 3) edge_controller_api.py: 라이브 캐시 TTL 0.5s -> 1.5s
    ctrl_path = package / "overlay/application/src/services/edge_controller_api.py"
    ctrl_text = ctrl_path.read_text(encoding="utf-8")
    ctrl_text = _replace_once(
        ctrl_text,
        "    server.live_detections = LiveDetectionCache(owner_ttl_seconds=0.5)\n",
        "    server.live_detections = LiveDetectionCache(owner_ttl_seconds=1.5)\n",
        "edge_controller_api.py:owner_ttl_fps9",
    )
    _check_py38_syntax(ctrl_text, "src/services/edge_controller_api.py")
    ctrl_path.write_text(ctrl_text, encoding="utf-8")
    hashes["src/services/edge_controller_api.py"] = sha(ctrl_path)

    # 4) deepstream_processor.py: _bbox_iou + _record_live_detections + _emit_tensor_events + _emit_helmet_object_events 반영
    wt_ds = (DEPLOY.parent / "src/core/deepstream_processor.py").read_text(encoding="utf-8")
    ds_path = package / "overlay/application/src/core/deepstream_processor.py"
    ds_text = ds_path.read_text(encoding="utf-8")

    wt_rec_start = wt_ds.index("    @staticmethod\n    def _bbox_iou(")
    wt_rec_end = wt_ds.index("\n    def _update_live_zone_counts(", wt_rec_start)
    old_rec_start = ds_text.index("    def _record_live_detections(")
    old_rec_end = ds_text.index("\n    def _update_live_zone_counts(", old_rec_start)
    ds_text = ds_text[:old_rec_start] + wt_ds[wt_rec_start:wt_rec_end] + ds_text[old_rec_end:]

    wt_emit_start = wt_ds.index("    def _emit_tensor_events(")
    wt_emit_end = wt_ds.index("\n    def _emit_crop_pose_events(", wt_emit_start)
    old_emit_start = ds_text.index("    def _emit_tensor_events(")
    old_emit_end = ds_text.index("\n    def _emit_crop_pose_events(", old_emit_start)
    ds_text = ds_text[:old_emit_start] + wt_ds[wt_emit_start:wt_emit_end] + ds_text[old_emit_end:]

    _check_py38_syntax(ds_text, "src/core/deepstream_processor.py")
    ds_path.write_text(ds_text, encoding="utf-8")
    hashes["src/core/deepstream_processor.py"] = sha(ds_path)


def build_fps9_candidate(base, output):
    """검증된 fps8 기준 위에 2026-12-10 통합본(유동 보드·헬멧 중복 제거·보관함 최적화·자동/OFF 복귀·센서 강화)을 조립한다."""
    manifest = "SHA256SUMS.txt"
    parent_name = NEW + "-fps8"
    package_name = "field-authority-drain-20261210-fps9"
    old_dest = "four-pole-20261209-fps8"
    new_dest = "four-pole-20261210-fps9"
    check_input(base, output, FPS8_SHA)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        scratch = Path(tmp)
        stage = scratch / "usb"
        shutil.copytree(base, stage)
        archive = stage / (parent_name + ".tar.gz")
        with tarfile.open(archive) as tar:
            tar.extractall(scratch, filter="data")
        archive.unlink()
        package = (scratch / parent_name).rename(scratch / package_name)
        runtime = package / "RUNTIME_PY_SHA256SUMS"
        old_hash = sha(runtime)
        hashes = {
            name: digest
            for digest, name in (line.split("  ", 1) for line in runtime.read_text().splitlines())
        }
        _patch_fps9_overlays(package, hashes)
        runtime.write_text("".join(f"{digest}  {name}\n" for name, digest in sorted(hashes.items())))
        version_file = package / "VERSION.json"
        version = json.loads(version_file.read_text())
        version.update(version=package_name, package_name=package_name, base_usb_manifest_sha256=FPS8_SHA)
        version_file.write_text(json.dumps(version, indent=2) + "\n")
        seal(package, "PACKAGE_SHA256SUMS")
        pack(package, stage / (package_name + ".tar.gz"))

        # USB 내 field-setup 도구 최신본 반영 (유동 machine_id/venv/template_dir 지원)
        for fs_file in ("field_cluster.py", "field_setup.py", "site.env.example"):
            shutil.copy2(DEPLOY / "field-setup" / fs_file, stage / "field-setup" / fs_file)
        shutil.copy2(stage / "field-setup/site.env.example", stage / "field-setup/site.env")

        refresh_minipc(
            stage,
            scratch,
            files=(
                "archive_api.py",
                "automatic-mode.mjs",
                "deploy_minipc_console.py",
                "live-console.mjs",
                "public-demo.html",
                "sensor-mqtt.env.example",
                "sensor_mqtt_bridge.py",
                "sensor_readings.py",
                "tlv/parser.py",
                "vendor/paho_mqtt-2.1.0-py3-none-any.whl",
            ),
            release=WEB_FPS9,
        )
        for file in ("README.md", "field-setup/site.env", "field-setup/site.env.example", "field-setup/field_setup.py"):
            path = stage / file
            text = (
                path.read_text(encoding="utf-8")
                .replace(parent_name, package_name)
                .replace("field-authority-drain-20261209", package_name)
                .replace(old_dest, new_dest)
                .replace("four-pole-20261209", new_dest)
            )
            if file == "README.md":
                text = _replace_once(text, WEB_FPS8, WEB_FPS9, "README.md:web_release_fps9")
                text = text.replace(old_hash, sha(runtime))
                note = (
                    "2026-12-10 통합 출고본(`fps9`): 예비 보드 교체·스왑용 유동 식별값(`machine_id`·`venv`·`template_dir`), "
                    "실시간 헬멧/헤드 중복 탐지 제거, 미니PC 보관함 고속 조회·SQLite 인덱스 고정, 자동 ON/OFF 복귀 보강, "
                    "라이브 OSD 1.5s 캐시 및 t34959 40B 가스/MEMS 디코더·KOSHA 판정·오프라인 `paho-mqtt` wheel 동봉 다중 계정 브리지를 통합했다."
                )
                text = _replace_once(
                    text,
                    "## 설치 전 현장점검",
                    note + "\n\n## 설치 전 현장점검",
                    "README.md:fps9_note",
                )
            path.write_text(text, encoding="utf-8")
        seal(stage, manifest)
        stage.rename(output)
    return sha(output / manifest)


def build_fps10_candidate(base, output):
    """검증된 fps9 Jetson 바이트는 보존하고 센서보관함·개요 차트 UI와 로컬 enc MQTT 자동 설치를 반영한 출고본을 조립한다."""
    manifest = "SHA256SUMS.txt"
    package_name = "field-authority-drain-20261210-fps9"
    new_dest = "four-pole-20261210-fps9"
    check_input(base, output, FPS9_SHA)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        scratch = Path(tmp)
        stage = scratch / "usb"
        shutil.copytree(base, stage)

        # USB 내 field-setup 도구에 로컬 enc MQTT 자동 설정(SENSOR_MQTT_*) 지원본을 반영한다.
        for fs_file in ("field_cluster.py", "field_setup.py", "site.env.example"):
            shutil.copy2(DEPLOY / "field-setup" / fs_file, stage / "field-setup" / fs_file)
        shutil.copy2(stage / "field-setup/site.env.example", stage / "field-setup/site.env")

        # 미니PC 번들은 최신 센서 UI·개요 추이 차트·setup_poc_minipc.py만 결정적으로 재조립한다.
        refresh_minipc(
            stage,
            scratch,
            files=(
                "console-design.css",
                "edge-console.mjs",
                "public-demo.html",
            ),
            release=WEB_FPS10,
        )
        for file in ("README.md", "field-setup/site.env", "field-setup/site.env.example", "field-setup/field_setup.py"):
            path = stage / file
            text = (
                path.read_text(encoding="utf-8")
                .replace("field-authority-drain-20261209", package_name)
                .replace("four-pole-20261209", new_dest)
            )
            if file == "README.md":
                text = _replace_once(text, WEB_FPS9, WEB_FPS10, "README.md:web_release_fps10")
                note = (
                    "2026-12-11 미니PC 센서 UI·자동화 보강본(`fps10`): Jetson `fps9` 바이트는 그대로 유지하고, "
                    "센서 수신 로그 가독성 개선(상단 장비 카드·한글 측정값 칩·접이식 세부 진단·카드 클릭 필터 고정), "
                    "개요 탭 `센서 환경 현황` 요약·SVG 추이 차트(온도·기울기·CO·O₂) 및 `field_setup.py`/`setup_poc_minipc.py`의 "
                    "로컬 `saw-enc` Docker 센서 MQTT 브리지 자동 구성을 추가했다."
                )
                text = _replace_once(
                    text,
                    "## 설치 전 현장점검",
                    note + "\n\n## 설치 전 현장점검",
                    "README.md:fps10_note",
                )
            path.write_text(text, encoding="utf-8")
        seal(stage, manifest)
        stage.rename(output)
    return sha(output / manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--fps-candidate", action="store_true", help="12월 9일 부팅 수정본에서 4채널 시험본을 만든다")
    variants.add_argument("--shutdown-candidate", action="store_true", help="FPS 시험본에서 종료 원본 이관판을 만든다")
    variants.add_argument("--fps3-candidate", action="store_true", help="종료 원본 이관판에서 WAL+잠금 분리판을 만든다")
    variants.add_argument("--fps4-candidate", action="store_true", help="WAL+잠금 분리판에서 PTZ 정방향·1080p 라이브판을 만든다")
    variants.add_argument("--fps5-candidate", action="store_true", help="fps4에서 실시간 객체감시 오버레이·보관함 지연 해소판을 만든다")
    variants.add_argument("--fps6-candidate", action="store_true", help="fps5 Jetson 바이트를 유지한 채 미니PC 단독 관제 UI 보정판을 만든다")
    variants.add_argument("--fps7-candidate", action="store_true", help="fps6에서 미니PC 단독 센서 수신·TLV 재활용·MQTT 브리지판을 만든다")
    variants.add_argument("--fps8-candidate", action="store_true", help="fps7에서 4폴 위험구역·인파분석(MiniPC↔etcd↔DeepStream) 종단간 연동판을 만든다")
    variants.add_argument("--fps9-candidate", action="store_true", help="fps8에서 2026-12-10 통합 출고본(유동 보드·헬멧 중복 제거·보관함 최적화·센서 강화)을 만든다")
    variants.add_argument("--fps10-candidate", action="store_true", help="fps9 Jetson 바이트를 유지한 채 센서보관함·개요 차트 UI와 로컬 enc MQTT 자동화판을 만든다")
    args = parser.parse_args()
    base = args.base.resolve(strict=True)
    if args.fps10_candidate:
        print(build_fps10_candidate(base, args.output))
    elif args.fps9_candidate:
        print(build_fps9_candidate(base, args.output))
    elif args.fps8_candidate:
        print(build_four_pole_zones_candidate(base, args.output))
    elif args.fps7_candidate:
        print(build_minipc_sensor_bundle(base, args.output))
    elif args.fps6_candidate:
        print(build_minipc_ui_fix(base, args.output))
    elif args.fps_candidate or args.shutdown_candidate or args.fps3_candidate or args.fps4_candidate or args.fps5_candidate:
        print(
            build_fps_candidate(
                base,
                args.output,
                shutdown=args.shutdown_candidate,
                wal=args.fps3_candidate,
                upright_hd=args.fps4_candidate,
                live_overlay=args.fps5_candidate,
            )
        )
    else:
        print(build(base, args.output))
