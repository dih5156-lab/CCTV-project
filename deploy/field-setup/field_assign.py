"""빈 현장 원장에 자기 폴의 카메라만 기존 인계 절차로 최초 배정한다."""

import json
import re
import subprocess
import sys
import uuid
from contextlib import closing
from pathlib import Path

MANIFEST = "product-pose-helmet-v1"


def assign_camera(task, node, camera):
    from acceptance import InitialOwnerGuard, read, validate_progress, validate_service
    from serve import BOOT_ID

    reader = task.controller["reader"]
    path = f"/v1/cameras/{camera}/progress"
    before = read(reader, path)
    if not BOOT_ID or before["controller_boot_id"] != BOOT_ID or before["camera_id"] != camera:
        raise ValueError("현장 원장 세대 또는 카메라 불일치")
    state = task.state or {}
    intent = {"camera_id": camera, "target_node": node, "manifest_id": MANIFEST}
    if state and (state["intent"] != intent or state["config_id"] != task.config_id
                  or state["controller_boot_id"] not in (None, BOOT_ID) or state.get("previous")):
        raise ValueError("이 설치의 최초 배정 원장이 아닙니다")
    active, pending = before["active"], before["pending"]
    own = state.get("assignment")
    if pending:
        prepare = state.get("requests", {}).get("prepare") or {}
        own = own or prepare.get("response")
        if not own and prepare and not active:
            # 준비 응답 유실 시 원래 요청 ID·세대·본문만 재전송해 중앙이 보관한 배정 ID를 되찾는다.
            body = prepare["body"]
            if (prepare["path"] != f"/v1/cameras/{camera}/prepare" or prepare["method"] != "POST"
                    or prepare["peer"] != "controller" or body["controller_boot_id"] != BOOT_ID
                    or body["expected_assignment_id"] is not None or body["expected_epoch"] != 0
                    or body["request_id"] != str(uuid.uuid5(uuid.UUID(state["operation_id"]), "prepare"))
                    or (pending["node_id"], pending["manifest_id"], pending["supervisor_boot_id"])
                    != (node, MANIFEST, body["supervisor_boot_id"])):
                raise ValueError("중단된 최초 배정 요청과 준비 담당 불일치")
            code, response = task.controller["control"].request("POST", prepare["path"], body)
            if code == 200:
                own = response
        if active or not own or own["assignment_id"] != pending["assignment_id"]:
            raise ValueError("다른 작업의 준비 배정이 있습니다")
    if active and (active["node_id"] != node or (state and (not own or own["assignment_id"] != active["assignment_id"]))):
        raise ValueError("기존 담당이 변경되어 최초 배정을 중단합니다")
    if not active or (state and state["status"] != "complete"):
        # 사전 조회 뒤 담당이 생기는 경합도 첫 조회와 prepare의 None/0 CAS에서 막는다.
        task.controller["reader"] = InitialOwnerGuard(reader, task, None, camera)
        outcome = task.run(camera, node, MANIFEST, timeout=180)
        if outcome["status"] != "complete" or not outcome.get("proof"):
            raise RuntimeError(f"{camera} 최초 배정 미완료: {outcome['status']}")
        active = task.state["activated"]
    current = read(reader, path)
    if current["pending"] or not current["accepting_results"]:
        raise ValueError("담당권 전환 중이거나 결과 수신이 중지됐습니다")
    owner = validate_progress(current, node, camera, active)
    peer = task.nodes[node]["cameras"][camera]["reader"]
    validate_service(read(peer, "/v1/node/status"), owner)
    proof = current["latest_result"]
    if (proof.get("kind") not in ("event", "observation") or not proof.get("event_id")
            or type(proof.get("event_sequence")) is not int or proof["event_sequence"] <= owner["sequence_floor"]
            or not re.fullmatch(r"[0-9a-f]{64}", proof.get("sha256") or "")):
        raise ValueError("활성 배정의 유효한 추론 결과와 해시가 필요합니다")
    return {key: owner[key] for key in ("camera_id", "node_id", "assignment_id", "epoch", "session_id")}


def run(cfg, pole):
    current = Path(cfg.jetson_current_link).expanduser().resolve(strict=True)
    kit = current / "kit"
    sys.path[:0] = list(map(str, (kit, current / "product/application", kit / "vendor")))
    import topology
    from serve import verify_files

    from src.services.edge_handoff import EdgeHandoff

    site = cfg.poles[pole]
    node = site.jetson_id
    cameras = tuple(camera["id"] for camera in site.cameras)
    machine = Path("/etc/machine-id").read_text().strip()
    addresses = subprocess.check_output(["hostname", "-I"], text=True).split()
    auth = topology.TARGET / "nodes" / node
    identity = json.loads((auth / "node.json").read_text())
    cluster, boot = topology.cluster_identity()
    if (not cluster or not boot or topology.LAYOUT != "four-pole" or len(cameras) != 4
            or set(cameras) != {cam for cam, home in topology.CAMERA_ORIGINS.items() if home == node}
            or site.jetson_ip not in addresses or (identity["node_id"], identity["machine_id"], identity["ip"])
            != (node, machine, site.jetson_ip) or topology.NODES[node]["machine_id"] != machine
            or topology.NODES[node]["last_reported_ip"] != site.jetson_ip):
        raise ValueError("현장 장비·원소속·인증·클러스터 세대가 일치해야 배정할 수 있습니다")
    verify_files(kit)
    verify_files(current / "product")
    # 클러스터 재구축과 설치 명령 중단을 구별하도록 작업 기록은 설치 링크 밖에 세대별로 둔다.
    journal = topology.TARGET / "origin-assignments" / str(uuid.UUID(boot)) / node
    owners = []
    for camera in cameras:
        with closing(EdgeHandoff.from_file(auth / "handoff.json", journal / camera)) as task:
            owners.append(assign_camera(task, node, camera))
    print(json.dumps({"status": "FIELD_ORIGINS_READY", "owners": owners}, ensure_ascii=False))
