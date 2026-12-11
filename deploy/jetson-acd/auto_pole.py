"""폴(4채널) 과부하 시 유휴 3채널은 유지하고 원인 1채널만 최적 피어로 자동 오프로딩하는 실장비 검증 도구."""

import argparse
import json
import os
import signal
import sqlite3
import sys
import time
import uuid
from contextlib import closing
from pathlib import Path

from orchestrate import MAX_SECONDS, Orchestrator
from serve import BOOT_ID, HERE, write_json, write_private_json
from topology import CAMERA_ORIGINS, CAMERAS, LAYOUT, NODES

RESOURCES = ("cpu_percent", "gpu_percent", "memory_percent")


def calibrate_pole_thresholds(node_samples, home):
    """4채널 담당 폴과 유휴 피어의 실측 자원 격차에서 자동 오프로딩 시험 임계치를 산출한다.

    인위적 GPU 부하 생성기를 돌리지 않고 실제 4채널 DeepStream 점유율만으로 정책 상태 기계를 검증하기 위해,
    모든 표본에서 폴 최솟값이 피어 최댓값보다 1.5%p 이상 높은 지표만 과부하 신호로 삼는다.
    """
    if not node_samples or home not in NODES:
        raise ValueError("보정용 노드 표본 또는 기준 폴 노드 오류")
    overload, available, separated = {}, {}, []
    for key in RESOURCES:
        home_vals, peer_vals = [], []
        for sample in node_samples:
            by_id = {entry["node_id"]: entry for entry in sample}
            if set(by_id) != set(NODES):
                raise ValueError("4노드 전체 자원 표본 필요")
            for name, entry in by_id.items():
                val = ((entry.get("report") or {}).get("resources") or {}).get(key)
                if type(val) not in (int, float) or not 0 <= val <= 100:
                    raise ValueError(f"{name} {key} 실측값 누락")
                (home_vals if name == home else peer_vals).append(float(val))
        min_home, max_peer = min(home_vals), max(peer_vals)
        if min_home > max_peer + 1.5:
            gap = min_home - max_peer
            available[key] = round(max_peer + gap * 0.4, 2)
            overload[key] = round(max_peer + gap * 0.6, 2)
            separated.append(key)
        else:
            # 순간 변동 지표(예: 프레임 사이 sysfs GPU 0% 구간)로 피어가 잘못 탈락하지 않도록 여유 상한을 둔다.
            available[key] = 85.0
            overload[key] = 95.0
    if not separated:
        raise ValueError("4채널 폴과 유휴 피어 사이의 지속 자원 격차 미확인")
    return {
        "overload_percent": overload,
        "available_percent": available,
        "separated_metrics": separated,
    }


def calibrate_failback_thresholds(node_samples, guest_node, home_node):
    """과부하 해소 후 3+1 상태에서 게스트 피어가 원래 홈 폴로 복귀시키는 임계치를 산출한다."""
    if not node_samples or guest_node not in NODES or home_node not in NODES or guest_node == home_node:
        raise ValueError("복귀 보정용 노드 표본 또는 폴 지정 오류")
    overload, available = {}, {}
    for key in RESOURCES:
        home_vals, active_vals = [], []
        for sample in node_samples:
            by_id = {entry["node_id"]: entry for entry in sample}
            if set(by_id) != set(NODES):
                raise ValueError("4노드 전체 자원 표본 필요")
            for name in (home_node, guest_node):
                val = ((by_id[name].get("report") or {}).get("resources") or {}).get(key)
                if type(val) not in (int, float) or not 0 <= val <= 100:
                    raise ValueError(f"{name} {key} 실측값 누락")
                active_vals.append(float(val))
                if name == home_node:
                    home_vals.append(float(val))
        avail_val = round(min(90.0, max(max(home_vals) + 10.0, 25.0)), 2)
        over_val = round(min(98.0, max(max(active_vals) + 15.0, avail_val + 5.0)), 2)
        if avail_val >= over_val:
            raise ValueError(f"{key} 복귀 임계치 여유 부족")
        available[key] = avail_val
        overload[key] = over_val
    return {"overload_percent": overload, "available_percent": available}


def _set_shared_auto_mode(mode_client, enabled):
    code, current = mode_client.request("GET", "/v1/orchestration/automatic-mode")
    if code != 200 or current.get("controller_boot_id") != BOOT_ID:
        raise RuntimeError("공용 자동 모드 조회 실패 HTTP " + str(code))
    if current.get("enabled") is enabled:
        return current
    code, updated = mode_client.request(
        "POST",
        "/v1/orchestration/automatic-mode",
        {
            "request_id": str(uuid.uuid4()),
            "enabled": enabled,
            "expected_revision": current["revision"],
            "controller_boot_id": BOOT_ID,
        },
    )
    if code != 200 or updated.get("enabled") is not enabled:
        raise RuntimeError("공용 자동 모드 전환 실패 HTTP " + str(code))
    return updated


def run_auto_pole(
    session,
    *,
    adopt_live=False,
    cleanup_on_success=True,
    cooldown_seconds=8,
    sustain_seconds=4,
    min_samples=2,
    policy_file=None,
):
    from acceptance import (
        cleanup_assignments,
        observe_stage,
        read,
        run_plan,
        same_assignment,
        validate_progress,
        validate_service,
        write_owner_after,
    )

    from src.services.edge_auto_handoff import EdgeAutoHandoff
    from src.services.edge_handoff import EdgeHandoff
    from src.services.edge_node_agent import RegistryClient

    roles = json.loads((session.auth / "controller-roles.json").read_text())
    if "automatic_mode_token" not in roles or not (session.auth / "auto-handoff.json").is_file():
        raise ValueError("자동 모드 전용 인증 설정(auto-handoff.json / automatic_mode_token) 필요")
    mode_client = RegistryClient(
        f"https://{NODES[session.node]['last_reported_ip']}:18443",
        roles["automatic_mode_token"],
        ca_file=session.auth / "ca.crt",
        timeout=3,
    )
    _set_shared_auto_mode(mode_client, False)

    setup_steps = tuple((cam, session.node) for cam in ("camera_100", "camera_102", "camera_200", "camera_101"))
    run_plan(
        session,
        setup_steps,
        scope=f"{session.node} pole 4-channel baseline before automatic culprit offload",
        adopt_live=adopt_live,
        cleanup_on_success=False,
        require_every_stop=True,
    )

    controller, peers, _ = EdgeHandoff.read_config(session.auth / "handoff.json")
    reader = controller["reader"]
    initial_latest = json.loads((session.root / "owners-latest.json").read_text())
    latest = dict(initial_latest)
    owned = {(session.node, cam): item for cam, item in initial_latest.items()}
    succeeded = False
    auto = None

    try:
        node_samples = []
        while len(node_samples) < 3:
            session.healthy()
            entries = read(reader, "/v1/nodes")["nodes"]
            by_id = {entry["node_id"]: entry for entry in entries}
            home_services = ((by_id.get(session.node) or {}).get("report") or {}).get("services") or {}
            resources_ready = all(
                type(((by_id.get(n) or {}).get("report") or {}).get("resources", {}).get(k)) in (int, float)
                for n in NODES
                for k in RESOURCES
            )
            obs_ready = all(
                isinstance((home_services.get(cam) or {}).get("inference_observation"), dict)
                for cam in CAMERAS
            )
            if resources_ready and obs_ready:
                node_samples.append(entries)
            session.stop.wait(2)
        write_json(session.root / "pre-auto-nodes.json", node_samples)

        if policy_file is not None:
            policy = json.loads(Path(policy_file).read_text())
        else:
            calibration = calibrate_pole_thresholds(node_samples, session.node)
            write_json(session.root / "pre-auto-calibration.json", calibration)
            policy = {
                "camera_ids": list(CAMERAS),
                "manifests": dict.fromkeys(NODES, "product-pose-helmet-v1"),
                "overload_percent": calibration["overload_percent"],
                "available_percent": calibration["available_percent"],
                "sustain_seconds": sustain_seconds,
                "min_samples": min_samples,
                "max_report_age_seconds": 10,
                "cooldown_seconds": cooldown_seconds,
                "poll_seconds": 1,
                "handoff_timeout_seconds": 180,
            }
        policy_path = session.root / "auto-policy.json"
        write_private_json(policy_path, policy)

        completed_dirs = []
        for handoff_dir in sorted(session.root.glob("handoff-0[1-4]-*")):
            if handoff_dir.is_dir() and (handoff_dir / "handoff.sqlite3").is_file():
                try:
                    rec = EdgeHandoff.read_completed_recovery(handoff_dir)
                    if rec["active"]["node_id"] == session.node:
                        completed_dirs.append(handoff_dir)
                except ValueError:
                    pass

        auto = EdgeAutoHandoff.from_file(
            session.auth / "auto-handoff.json",
            policy_path,
            session.root / "auto-state",
            local_node_id=session.node,
            completed_handoff=completed_dirs or None,
        )
        local_off_gate = auto.step(session.stop)
        if local_off_gate.get("status") != "disabled":
            raise RuntimeError("로컬 자동 OFF 기본 차단 미작동")
        auto.control(auto.root, "on")
        shared_off_gate = auto.step(session.stop)
        if shared_off_gate.get("status") != "disabled" or shared_off_gate.get("reason") != "shared_mode_off":
            raise RuntimeError("공용 자동 OFF 차단 미작동")

        before_sequences = {
            cam: read(reader, f"/v1/cameras/{cam}/progress")["latest_result"]["event_sequence"]
            for cam in CAMERAS
        }
        transitions = [local_off_gate, shared_off_gate]
        _set_shared_auto_mode(mode_client, True)
        try:
            last_key = None
            while True:
                session.healthy()
                step_out = auto.step(session.stop)
                key = (step_out.get("status"), step_out.get("reason"), step_out.get("decision_id"))
                if key != last_key:
                    transitions.append({"at": time.time(), **step_out})
                    print("자동 판단 상태:", json.dumps(step_out, ensure_ascii=False), flush=True)
                    last_key = key
                if step_out.get("status") == "complete":
                    cooldown_gate = auto.step(session.stop)
                    transitions.append({"at": time.time(), **cooldown_gate})
                    if cooldown_gate != {"status": "waiting", "reason": "cooldown"}:
                        raise RuntimeError("원인 1채널 이동 직후 폴 cooldown 차단 미확인")
                    break
                if step_out.get("status") in {"reconcile_required", "aborted", "rejected"}:
                    raise RuntimeError("자동 인계 비정상 종료: " + str(step_out))
                session.stop.wait(1)
        finally:
            auto.control(auto.root, "off")
            _set_shared_auto_mode(mode_client, False)

        write_json(session.root / "auto-transitions.json", transitions)
        decision = auto.decision
        write_json(session.root / "auto-decision.json", decision)
        culprit = decision["camera_id"]
        target = decision["target_node"]
        kept = [cam for cam in CAMERAS if cam != culprit]
        if target not in NODES or target == session.node or sorted(decision.get("kept_cameras", [])) != sorted(kept):
            raise ValueError("원인 단일 채널 또는 피어 선택 결과 불일치")

        label = f"05-{culprit}-{target}"
        handoff_db = auto.root / ("handoff-" + decision["decision_id"]) / "handoff.sqlite3"
        with closing(sqlite3.connect(handoff_db.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            journal = json.loads(db.execute("SELECT body FROM operation WHERE id=1").fetchone()[0])
        write_json(session.root / f"handoff-{label}-journal.json", journal)
        write_json(session.root / f"handoff-{label}.json", decision["outcome"])
        if journal.get("status") != "complete" or journal.get("previous_stop") != "stopped":
            raise ValueError("자동 인계 journal 완료/이전 실행 정지 미확인")

        current_culprit = read(reader, f"/v1/cameras/{culprit}/progress")
        moved_assignment = validate_progress(current_culprit, target, culprit, journal.get("activated"))
        write_json(session.root / f"progress-{label}.json", current_culprit)
        target_snap = read(peers[target]["cameras"][culprit]["reader"], "/v1/node/status")
        validate_service(target_snap, moved_assignment)
        write_json(session.root / f"service-{label}.json", target_snap)
        latest[culprit] = owned[(target, culprit)] = moved_assignment

        kept_proof = {}
        for cam in kept:
            prog = read(reader, f"/v1/cameras/{cam}/progress")
            cur = validate_progress(prog, session.node, cam, initial_latest[cam])
            if not same_assignment(cur, initial_latest[cam]) or prog.get("pending") is not None:
                raise ValueError(f"유지 채널 {cam} 담당권 변경 발생")
            snap = read(peers[session.node]["cameras"][cam]["reader"], "/v1/node/status")
            validate_service(snap, initial_latest[cam])
            seq_after = prog["latest_result"]["event_sequence"]
            if seq_after <= before_sequences[cam]:
                raise ValueError(f"유지 채널 {cam} 결과 순번 미증가")
            kept_proof[cam] = {
                "node_id": session.node,
                "assignment_id": cur["assignment_id"],
                "epoch": cur["epoch"],
                "sequence_before": before_sequences[cam],
                "sequence_after": seq_after,
            }
        write_json(session.root / "kept-channels-proof.json", kept_proof)
        write_json(session.root / "owners-after-auto.json", latest)

        observe_stage(session, reader, peers, latest, label, seconds=20)
        succeeded = True
        return {
            "status": "PASS",
            "scope": f"{session.node} pole overload -> culprit {culprit} auto-offloaded to {target}; {kept} kept uninterrupted",
            "orchestrator": session.node,
            "offloaded_camera": culprit,
            "target_node": target,
            "kept_cameras": kept,
            "culprit_ranking": decision["culprit_ranking"],
            "target_resources": decision["resources"][target],
        }
    finally:
        if auto is not None:
            try:
                auto.control(auto.root, "off")
            except Exception:
                pass
            auto.close()
        try:
            _set_shared_auto_mode(mode_client, False)
        except Exception:
            pass
        if cleanup_on_success or not succeeded:
            cleanup_assignments(session, peers, owned, controller=controller)
            write_owner_after(session, reader)


def run_failback_pole(
    session,
    home_pole,
    *,
    cleanup_on_success=True,
    cooldown_seconds=8,
    sustain_seconds=4,
    min_samples=2,
    policy_file=None,
):
    """오프로딩을 받아 실행 중인 피어 노드가 홈 폴 여유 회복을 감지해 원래 홈 폴로 자동 복귀시킨다."""
    from acceptance import (
        cleanup_assignments,
        observe_stage,
        read,
        same_assignment,
        validate_progress,
        validate_service,
        write_owner_after,
    )

    from src.services.edge_auto_handoff import EdgeAutoHandoff
    from src.services.edge_handoff import EdgeHandoff
    from src.services.edge_node_agent import RegistryClient

    if home_pole not in NODES or home_pole == session.node:
        raise ValueError("복귀 대상 홈 폴은 현재 피어와 다른 설정 노드여야 합니다")
    roles = json.loads((session.auth / "controller-roles.json").read_text())
    if "automatic_mode_token" not in roles or not (session.auth / "auto-handoff.json").is_file():
        raise ValueError("자동 모드 전용 인증 설정(auto-handoff.json / automatic_mode_token) 필요")
    mode_client = RegistryClient(
        f"https://{NODES[session.node]['last_reported_ip']}:18443",
        roles["automatic_mode_token"],
        ca_file=session.auth / "ca.crt",
        timeout=3,
    )
    _set_shared_auto_mode(mode_client, False)

    controller, peers, _ = EdgeHandoff.read_config(session.auth / "handoff.json")
    reader = controller["reader"]
    initial_latest = {}
    owned = {}
    guest_cameras = []
    before_sequences = {}
    for cam in CAMERAS:
        prog = read(reader, f"/v1/cameras/{cam}/progress")
        write_json(session.root / f"owner-before-{cam}.json", prog)
        active = prog.get("active")
        if prog.get("controller_boot_id") != BOOT_ID or prog.get("pending") is not None or not isinstance(active, dict):
            raise ValueError(f"{cam} 활성 담당권 미확인")
        owner_node = active["node_id"]
        if owner_node not in {home_pole, session.node}:
            raise ValueError(f"{cam} 예상 밖 노드({owner_node}) 담당")
        validate_progress(prog, owner_node, cam, active)
        validate_service(read(peers[owner_node]["cameras"][cam]["reader"], "/v1/node/status"), active)
        initial_latest[cam] = active
        owned[(owner_node, cam)] = active
        before_sequences[cam] = prog["latest_result"]["event_sequence"]
        if owner_node == session.node:
            guest_cameras.append(cam)
    if len(guest_cameras) != 1:
        raise ValueError(f"현재 피어({session.node})의 복귀 대상 게스트 채널이 1개가 아닙니다: {guest_cameras}")
    guest_cam = guest_cameras[0]
    kept = [cam for cam in CAMERAS if cam != guest_cam]
    latest = dict(initial_latest)
    write_json(session.root / "owners-latest.json", initial_latest)

    succeeded = False
    auto = None
    try:
        node_samples = []
        while len(node_samples) < 3:
            session.healthy()
            entries = read(reader, "/v1/nodes")["nodes"]
            by_id = {entry["node_id"]: entry for entry in entries}
            resources_ready = all(
                type(((by_id.get(n) or {}).get("report") or {}).get("resources", {}).get(k)) in (int, float)
                for n in NODES
                for k in RESOURCES
            )
            guest_obs = ((((by_id.get(session.node) or {}).get("report") or {}).get("services") or {}).get(guest_cam) or {}).get("inference_observation")
            if resources_ready and isinstance(guest_obs, dict):
                node_samples.append(entries)
            session.stop.wait(2)
        write_json(session.root / "pre-failback-nodes.json", node_samples)

        if policy_file is not None:
            policy = json.loads(Path(policy_file).read_text())
        else:
            cal = calibrate_failback_thresholds(node_samples, session.node, home_pole)
            write_json(session.root / "pre-failback-calibration.json", cal)
            policy = {
                "camera_ids": list(CAMERAS),
                "manifests": dict.fromkeys(NODES, "product-pose-helmet-v1"),
                "overload_percent": cal["overload_percent"],
                "available_percent": cal["available_percent"],
                "failback": {
                    "camera_origins": dict.fromkeys(CAMERAS, home_pole),
                    "sustain_seconds": sustain_seconds,
                },
                "sustain_seconds": sustain_seconds,
                "min_samples": min_samples,
                "max_report_age_seconds": 10,
                "cooldown_seconds": cooldown_seconds,
                "poll_seconds": 1,
                "handoff_timeout_seconds": 180,
            }
        policy_path = session.root / "auto-failback-policy.json"
        write_private_json(policy_path, policy)

        auto = EdgeAutoHandoff.from_file(
            session.auth / "auto-handoff.json",
            policy_path,
            session.root / "auto-failback-state",
            local_node_id=session.node,
        )
        local_off_gate = auto.step(session.stop)
        if local_off_gate.get("status") != "disabled":
            raise RuntimeError("복귀 로컬 OFF 기본 차단 미작동")
        auto.control(auto.root, "on")
        shared_off_gate = auto.step(session.stop)
        if shared_off_gate.get("status") != "disabled" or shared_off_gate.get("reason") != "shared_mode_off":
            raise RuntimeError("복귀 공용 OFF 차단 미작동")

        transitions = [local_off_gate, shared_off_gate]
        _set_shared_auto_mode(mode_client, True)
        try:
            last_key = None
            while True:
                session.healthy()
                step_out = auto.step(session.stop)
                key = (step_out.get("status"), step_out.get("reason"), step_out.get("decision_id"))
                if key != last_key:
                    transitions.append({"at": time.time(), **step_out})
                    print("자동 복귀 상태:", json.dumps(step_out, ensure_ascii=False), flush=True)
                    last_key = key
                if step_out.get("status") == "complete":
                    cooldown_gate = auto.step(session.stop)
                    transitions.append({"at": time.time(), **cooldown_gate})
                    if cooldown_gate != {"status": "waiting", "reason": "cooldown"}:
                        raise RuntimeError("복귀 완료 직후 cooldown 차단 미확인")
                    break
                if step_out.get("status") in {"reconcile_required", "aborted", "rejected"}:
                    raise RuntimeError("자동 복귀 비정상 종료: " + str(step_out))
                session.stop.wait(1)
        finally:
            auto.control(auto.root, "off")
            _set_shared_auto_mode(mode_client, False)

        write_json(session.root / "auto-failback-transitions.json", transitions)
        decision = auto.decision
        write_json(session.root / "auto-failback-decision.json", decision)
        if (
            decision["camera_id"] != guest_cam
            or decision["target_node"] != home_pole
            or decision["reasons"] != ["preferred_node_recovered"]
        ):
            raise ValueError("자동 복귀 대상 채널·홈 폴·사유 불일치")

        label = f"06-{guest_cam}-{home_pole}"
        handoff_db = auto.root / ("handoff-" + decision["decision_id"]) / "handoff.sqlite3"
        with closing(sqlite3.connect(handoff_db.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            journal = json.loads(db.execute("SELECT body FROM operation WHERE id=1").fetchone()[0])
        write_json(session.root / f"handoff-{label}-journal.json", journal)
        write_json(session.root / f"handoff-{label}.json", decision["outcome"])
        if journal.get("status") != "complete" or journal.get("previous_stop") != "stopped":
            raise ValueError("자동 복귀 journal 완료/이전 피어 정지 미확인")

        current_returned = read(reader, f"/v1/cameras/{guest_cam}/progress")
        returned_assignment = validate_progress(current_returned, home_pole, guest_cam, journal.get("activated"))
        write_json(session.root / f"progress-{label}.json", current_returned)
        home_snap = read(peers[home_pole]["cameras"][guest_cam]["reader"], "/v1/node/status")
        validate_service(home_snap, returned_assignment)
        write_json(session.root / f"service-{label}.json", home_snap)
        latest[guest_cam] = owned[(home_pole, guest_cam)] = returned_assignment

        kept_proof = {}
        for cam in kept:
            prog = read(reader, f"/v1/cameras/{cam}/progress")
            cur = validate_progress(prog, home_pole, cam, initial_latest[cam])
            if not same_assignment(cur, initial_latest[cam]) or prog.get("pending") is not None:
                raise ValueError(f"복귀 중 홈 폴 유지 채널 {cam} 담당권 변경 발생")
            snap = read(peers[home_pole]["cameras"][cam]["reader"], "/v1/node/status")
            validate_service(snap, initial_latest[cam])
            seq_after = prog["latest_result"]["event_sequence"]
            if seq_after <= before_sequences[cam]:
                raise ValueError(f"복귀 중 홈 폴 유지 채널 {cam} 결과 순번 미증가")
            kept_proof[cam] = {
                "node_id": home_pole,
                "assignment_id": cur["assignment_id"],
                "epoch": cur["epoch"],
                "sequence_before": before_sequences[cam],
                "sequence_after": seq_after,
            }
        write_json(session.root / "kept-channels-failback-proof.json", kept_proof)
        write_json(session.root / "owners-after-failback.json", latest)

        observe_stage(session, reader, peers, latest, label, seconds=20)
        succeeded = True
        return {
            "status": "PASS",
            "scope": f"{session.node} auto-failback -> {guest_cam} returned to {home_pole}; {kept} kept uninterrupted",
            "orchestrator": session.node,
            "returned_camera": guest_cam,
            "home_pole": home_pole,
            "kept_cameras": kept,
            "reasons": decision["reasons"],
        }
    finally:
        if auto is not None:
            try:
                auto.control(auto.root, "off")
            except Exception:
                pass
            auto.close()
        try:
            _set_shared_auto_mode(mode_client, False)
        except Exception:
            pass
        if cleanup_on_success or not succeeded:
            cleanup_assignments(session, peers, owned, controller=controller)
            write_owner_after(session, reader)


def plan_evacuation(entries, failed_node, cameras):
    """장애 노드의 채널을 남은 노드에 자원 여유 순으로 고르게 나누고, 같은 노드 동시 준비 금지에 맞춰 물결로 나눈다."""
    by_id = {entry["node_id"]: entry for entry in entries}
    ranks = []
    for name in NODES:
        if name == failed_node:
            continue
        entry = by_id.get(name) or {}
        res = (entry.get("report") or {}).get("resources") or {}
        if entry.get("freshness") != "online" or any(type(res.get(k)) not in (int, float) for k in RESOURCES):
            continue
        ranks.append((sum(float(res[k]) for k in RESOURCES), name))
    if not ranks:
        raise ValueError("대피 가능한 정상 노드 없음")
    order = [name for _, name in sorted(ranks)]
    targets = {cam: order[i % len(order)] for i, cam in enumerate(cameras)}
    waves = [list(cameras[i:i + len(order)]) for i in range(0, len(cameras), len(order))]
    return targets, waves


def run_evacuation(session, failed_node, *, cleanup_on_success=True, down_after_seconds=3.0, wait_seconds=180):
    """홈 폴 4채널 구동 → 노드 장애(스택 정지) 감지 → 남은 노드로 4채널 분산 대피(etcd 세대 CAS로 옛 결과 차단)를 검증한다."""
    import threading

    from acceptance import (
        cleanup_assignments,
        observe_stage,
        read,
        run_plan,
        validate_progress,
        validate_service,
        write_owner_after,
    )

    from src.services.edge_handoff import EdgeHandoff
    from src.services.edge_orchestrator import _sample_time

    if failed_node not in NODES or failed_node == session.node:
        raise ValueError("대피 대상 장애 노드는 현재 오케스트레이터와 다른 설정 노드여야 합니다")
    setup_steps = tuple((cam, failed_node) for cam in ("camera_100", "camera_102", "camera_200", "camera_101"))
    run_plan(
        session,
        setup_steps,
        scope=f"{failed_node} pole 4-channel baseline before node-failure evacuation",
        cleanup_on_success=False,
        require_every_stop=True,
    )
    controller, peers, _ = EdgeHandoff.read_config(session.auth / "handoff.json")
    reader = controller["reader"]
    latest = json.loads((session.root / "owners-latest.json").read_text())
    owned = {(failed_node, cam): item for cam, item in latest.items()}
    down_nodes = ()
    succeeded = False
    try:
        # 장애 직전 마지막 결과 시각을 계속 갱신해 실제 감시 공백(옛 마지막 결과 → 새 첫 결과)을 계산한다.
        last_seen = {}
        print("NODE_FAILURE_READY:", failed_node, flush=True)
        deadline = time.monotonic() + wait_seconds
        detected_at = None
        while time.monotonic() < deadline:
            session.healthy()
            for cam in CAMERAS:
                try:
                    lr = read(reader, f"/v1/cameras/{cam}/progress").get("latest_result")
                    if lr:
                        last_seen[cam] = lr["captured_at"]
                except RuntimeError:
                    pass
            entries = read(reader, "/v1/nodes")["nodes"]
            entry = next((e for e in entries if e["node_id"] == failed_node), {})
            received = entry.get("received_at")
            silent = received is None or time.time() - _sample_time(received) >= down_after_seconds
            unreachable = True
            if silent:
                for cam in CAMERAS:
                    try:
                        peers[failed_node]["cameras"][cam]["reader"].request("GET", "/v1/node/status")
                        unreachable = False
                        break
                    except OSError:
                        continue
            if silent and unreachable:
                detected_at = time.time()
                break
            session.stop.wait(0.2)
        if detected_at is None:
            raise RuntimeError("대기 시간 안에 노드 장애 미감지")
        targets, waves = plan_evacuation(entries, failed_node, list(CAMERAS))
        write_json(session.root / "evacuation-plan.json", {
            "failed_node": failed_node, "detected_at": detected_at, "down_after_seconds": down_after_seconds,
            "last_seen_captured_at": last_seen, "targets": targets, "waves": waves,
        })
        print("NODE_FAILURE_DETECTED:", json.dumps({"targets": targets, "waves": waves}), flush=True)
        down_nodes = (failed_node,)

        labels = {cam: f"{5 + i:02d}-{cam}-{targets[cam]}" for i, cam in enumerate(CAMERAS)}
        results = {}

        def evacuate(cam):
            task = EdgeHandoff.from_file(session.auth / "handoff.json", session.root / ("handoff-" + labels[cam]))
            try:
                outcome = task.run(cam, targets[cam], "product-pose-helmet-v1", timeout=150, stop=session.stop,
                                   allow_down_previous=True, down_after_seconds=down_after_seconds)
                results[cam] = (outcome, dict(task.state or {}))
            finally:
                task.close()

        for wave in waves:
            # 같은 노드에 동시 준비를 겹치지 않도록 물결 안에서는 서로 다른 대상 노드만 병렬로 진행한다.
            threads = [threading.Thread(target=evacuate, args=(cam,), daemon=True) for cam in wave]
            for t in threads:
                t.start()
            for t in threads:
                t.join(200)
        metrics = {}
        for cam in CAMERAS:
            if cam not in results:
                raise RuntimeError(f"{cam} 대피 결과 없음")
            outcome, state = results[cam]
            write_json(session.root / f"handoff-{labels[cam]}-journal.json", state)
            write_json(session.root / f"handoff-{labels[cam]}.json", outcome)
            active = state.get("activated")
            if active:
                owned[(targets[cam], cam)] = active
            if outcome.get("status") != "complete" or outcome.get("previous_stop") not in ("stopped", "node_down"):
                raise RuntimeError(f"{cam} 대피 미완료: {outcome.get('status')} {outcome.get('last_error')}")
            current = read(reader, f"/v1/cameras/{cam}/progress")
            moved = validate_progress(current, targets[cam], cam, active)
            write_json(session.root / f"progress-{labels[cam]}.json", current)
            snap = read(peers[targets[cam]]["cameras"][cam]["reader"], "/v1/node/status")
            validate_service(snap, moved)
            write_json(session.root / f"service-{labels[cam]}.json", snap)
            latest[cam] = moved
            first = outcome["proof"]["captured_at"]
            metrics[cam] = {
                "target": targets[cam],
                "previous_stop": outcome["previous_stop"],
                "handoff_seconds": round(outcome["completed_at"] - outcome["started_at"], 3),
                "detect_to_first_result_seconds": round(_sample_time(first) - detected_at, 3),
                "monitoring_gap_seconds": round(_sample_time(first) - _sample_time(last_seen[cam]), 3)
                if cam in last_seen else None,
            }
        write_json(session.root / "evacuation-metrics.json", metrics)
        write_json(session.root / "owners-after-evacuation.json", latest)
        observe_stage(session, reader, peers, latest, f"{5 + len(CAMERAS):02d}-evacuated", seconds=20)
        succeeded = True
        return {"status": "PASS", "scope": f"{failed_node} node failure -> 4 channels evacuated",
                "orchestrator": session.node, "failed_node": failed_node, "targets": targets, "metrics": metrics}
    finally:
        if cleanup_on_success or not succeeded:
            cleanup_assignments(session, peers, owned, controller=controller, down_nodes=down_nodes)
            write_owner_after(session, reader)


def default_daemon_policy():
    """상시 자동 오케스트레이션 데몬의 기본 정책(과부하 1채널 오프로딩 + 홈 폴 자동 복귀)을 반환한다."""
    # 30W 모드(612MHz) 다인 검출 1채널만으로도 GPU가 60~80%를 오가며 원소속 복귀가 candidate_busy로 막히지 않도록
    # 복귀 허용치(available_percent)를 80%로 두고, validate_policy의 available < overload 제약을 만족하도록
    # 과부하 기준선(overload_percent)을 90%로 둔다(minimum_inference_fps=6.0 결합 시 6 FPS 미만 동반 때만 오프로딩).
    return {
        "camera_ids": list(CAMERAS),
        "manifests": dict.fromkeys(NODES, "product-pose-helmet-v1"),
        "overload_percent": {
            "cpu_percent": 90.0,
            "gpu_percent": 90.0,
            "memory_percent": 85.0,
        },
        "available_percent": {
            "cpu_percent": 80.0,
            "gpu_percent": 80.0,
            "memory_percent": 75.0,
        },
        "failback": {
            "camera_origins": dict(CAMERA_ORIGINS),
            "sustain_seconds": 15,
        },
        "sustain_seconds": 8,
        "min_samples": 3,
        "max_report_age_seconds": 10,
        "cooldown_seconds": 20,
        "poll_seconds": 1,
        "handoff_timeout_seconds": 150,
    }


def select_down_peer_for_evacuation(
    local_node,
    entries,
    progress_by_camera,
    peers,
    *,
    down_after_seconds=5.0,
    now=None,
):
    """공용 자동 모드 ON 상태에서 장애가 확정된 피어와 대피 대상 카메라를 결정적 리더 1대만 선별한다."""
    from src.services.edge_orchestrator import _sample_time

    current_time = time.time() if now is None else float(now)
    by_id = {entry["node_id"]: entry for entry in entries if isinstance(entry, dict) and "node_id" in entry}
    online_nodes = sorted(
        name
        for name in NODES
        if (by_id.get(name) or {}).get("freshness") == "online"
    )
    if local_node not in online_nodes or not online_nodes:
        return None

    owned_by_node = {}
    for cam, prog in progress_by_camera.items():
        if not prog or prog.get("pending") is not None:
            continue
        active = prog.get("active")
        if isinstance(active, dict) and active.get("node_id") in NODES:
            owned_by_node.setdefault(active["node_id"], []).append(cam)

    for failed_node in sorted(owned_by_node):
        if failed_node == local_node:
            continue
        # 생존 피어 여러 대가 동시에 대피를 시작하지 않도록 online 노드 중 가장 앞선 ID 1대만 대피를 주도한다.
        leader = next((name for name in online_nodes if name != failed_node), None)
        if leader != local_node:
            continue
        entry = by_id.get(failed_node) or {}
        received = entry.get("received_at")
        silent = received is None or (current_time - _sample_time(received)) >= down_after_seconds
        if not silent:
            continue
        peer_cams = (peers.get(failed_node) or {}).get("cameras") or {}
        readers = [(peer_cams.get(cam) or {}).get("reader") for cam in progress_by_camera]
        # 조회 경로가 전혀 없는 장비는 단절을 확인할 수 없으므로 대피시키지 않는다.
        readers = [reader for reader in readers if reader is not None]
        if not readers:
            continue
        for reader in readers:
            try:
                reader.request("GET", "/v1/node/status")
                break
            except OSError:
                continue
        else:
            return failed_node, owned_by_node[failed_node]
    return None


def select_stalled_local_cameras_for_recovery(
    local_node,
    entries,
    progress_by_camera,
    *,
    stalled_after_seconds=15.0,
    now=None,
    observed_stalled=None,
):
    """감독자 재기동(boot_id 변경) 뒤 stopped 상태로 고립된 로컬 담당 카메라를 선별한다."""
    current_time = time.time() if now is None else float(now)
    tracker = observed_stalled if observed_stalled is not None else {}
    by_id = {entry["node_id"]: entry for entry in entries if isinstance(entry, dict) and "node_id" in entry}
    local_entry = by_id.get(local_node) or {}
    report = local_entry.get("report")
    if (
        local_entry.get("freshness") != "online"
        or not isinstance(report, dict)
        or report.get("simulation") is not False
    ):
        tracker.clear()
        return []
    services = report.get("services")
    if not isinstance(services, dict):
        tracker.clear()
        return []

    ready = []
    for cam in sorted(progress_by_camera):
        prog = progress_by_camera.get(cam) or {}
        active = prog.get("active")
        # 진행 중인 인계가 없고 이 노드가 현재 etcd 담당이면서, 새 boot_id 감독자가 stopped일 때만 자가복구 대상이다.
        if (
            prog.get("pending") is not None
            or not isinstance(active, dict)
            or active.get("node_id") != local_node
        ):
            tracker.pop(cam, None)
            continue
        service = services.get(cam)
        if not isinstance(service, dict):
            tracker.pop(cam, None)
            continue
        restarted_and_stopped = (
            service.get("status") == "stopped"
            and bool(service.get("supervisor_boot_id"))
            and service.get("supervisor_boot_id") != active.get("supervisor_boot_id")
        )
        if not restarted_and_stopped:
            tracker.pop(cam, None)
            continue
        first_seen = tracker.setdefault(cam, current_time)
        if current_time - first_seen >= stalled_after_seconds:
            ready.append(cam)
    return ready


def select_local_guest_cameras_for_off_failback(
    local_node,
    entries,
    progress_by_camera,
    policy,
    *,
    retry_after=None,
    now=None,
):
    """공용 자동 모드 OFF 상태에서 현재 노드가 임시 보유 중인 게스트 채널 중 원소속 폴이 온라인·대기 중인 대상을 선별한다."""
    recovery = (policy or {}).get("failback") or {}
    if "camera_origins" in recovery:
        origins = dict(recovery["camera_origins"])
    elif recovery.get("preferred_node"):
        monitored = policy.get("camera_ids") or [policy["camera_id"]]
        origins = dict.fromkeys(monitored, recovery["preferred_node"])
    else:
        return []

    current_time = time.monotonic() if now is None else float(now)
    backoff = retry_after if retry_after is not None else {}
    by_id = {entry["node_id"]: entry for entry in entries if isinstance(entry, dict) and "node_id" in entry}
    returns = []
    for cam in sorted(progress_by_camera):
        origin_node = origins.get(cam)
        if not origin_node or origin_node == local_node:
            backoff.pop(cam, None)
            continue
        if current_time < backoff.get(cam, 0.0):
            continue
        prog = progress_by_camera.get(cam) or {}
        active = prog.get("active")
        if (
            prog.get("pending") is not None
            or prog.get("accepting_results") is not True
            or not isinstance(active, dict)
            or active.get("node_id") != local_node
            or not prog.get("controller_boot_id")
            or not active.get("assignment_id")
            or type(active.get("epoch")) is not int
        ):
            continue
        origin_entry = by_id.get(origin_node) or {}
        report = origin_entry.get("report")
        services = report.get("services") if isinstance(report, dict) else None
        origin_svc = services.get(cam) if isinstance(services, dict) else None
        # 현장에 출고되어 오프라인인 폴(예: jetson-b/d)로는 절대 반환하지 않고 온라인·정지(직전 정지 assignment_id 보유 포함) 상태인 전담 폴로만 복귀시킨다.
        if (
            origin_entry.get("freshness") != "online"
            or not isinstance(report, dict)
            or report.get("simulation") is not False
            or not isinstance(origin_svc, dict)
            or origin_svc.get("status") != "stopped"
            or origin_svc.get("ready") is True
            or origin_svc.get("session_id") is not None
        ):
            continue
        returns.append((cam, origin_node, prog["controller_boot_id"], active["assignment_id"], active["epoch"]))
    return returns


def _write_or_replace_private_json(path, value):
    """데몬 재시작 시에도 동일 정책 파일을 안전하게(0600) 갱신한다."""
    tmp_path = Path(str(path) + f".tmp-{os.getpid()}-{time.time_ns()}")
    write_private_json(tmp_path, value)
    os.replace(tmp_path, path)


def _prepare_daemon_application():
    """데몬과 설치 점검이 같은 무결성 확인·제품 경로·판단기 import 순서를 쓰도록 묶는다."""
    from serve import CURRENT, verify_files

    verify_files(HERE)
    prepared = CURRENT.resolve(strict=True)
    application = prepared / "application"
    for path in (HERE / "vendor", application):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    return application


def _load_daemon_policy(policy_file):
    """정책 파일(또는 기본 정책)을 읽고 4폴 소속을 대조한다. 기록 형식은 기존 원장과 같게 원본을 유지한다."""
    policy = json.loads(Path(policy_file).read_text(encoding="utf-8")) if policy_file is not None else default_daemon_policy()
    # 장애 감시와 자동 인계의 채널·원소속이 서로 다른 설정으로 시작하는 것을 막는다.
    if LAYOUT == "four-pole" and (set(policy.get("camera_ids", [])) != set(CAMERAS)
            or policy.get("failback", {}).get("camera_origins") != CAMERA_ORIGINS):
        raise ValueError("자동 정책이 4폴 카메라 소속과 불일치")
    return policy


def check_daemon_policy(node, *, policy_file=None):
    """현장 설치 후 상주 데몬 기동 경로에서 정책을 실제 판단기로 검증한다. 제어기·인증·상태 폴더는 건드리지 않는다."""
    import hashlib
    import importlib
    import inspect

    from serve import verify_files

    application = _prepare_daemon_application()
    # 같은 제품 사본을 쓰는 오케스트레이션 스택은 제품 무결성 목록도 검사하므로, 판단기 교체 후 목록 갱신 누락을 여기서 잡는다.
    verify_files(application.parent)
    edge_auto_handoff = importlib.import_module("src.services.edge_auto_handoff")

    policy = _load_daemon_policy(policy_file)
    edge_auto_handoff.validate_policy(policy)
    module = Path(edge_auto_handoff.__file__).resolve()
    origins = (policy.get("failback") or {}).get("camera_origins") or {}
    return {
        "status": "POLICY_OK",
        "node": node,
        "layout": LAYOUT,
        "application": str(application.resolve()),
        "judge_module": str(module),
        "judge_sha256": hashlib.sha256(module.read_bytes()).hexdigest(),
        "validate_policy_sha256": hashlib.sha256(inspect.getsource(edge_auto_handoff.validate_policy).encode()).hexdigest(),
        "policy_sha256": hashlib.sha256(json.dumps(policy, sort_keys=True).encode()).hexdigest(),
        "camera_count": len(policy.get("camera_ids") or [policy.get("camera_id")]),
        "cameras_per_origin": {n: sum(1 for o in origins.values() if o == n) for n in sorted(set(origins.values()))},
        "minimum_inference_fps": policy.get("minimum_inference_fps"),
    }


def run_auto_daemon(
    node,
    *,
    policy_file=None,
    completed_handoff=None,
    state_dir=None,
    down_after_seconds=5.0,
    home=None,
):
    """systemd 상시 자동 오케스트레이션 데몬(과부하 오프로딩 · 홈 폴 자동 복귀 · 장애 피어 자동 대피)."""
    import threading

    from serve import TARGET

    home_dir = Path.home() if home is None else Path(home)
    _prepare_daemon_application()

    from acceptance import read

    from src.services.edge_auto_handoff import EdgeAutoHandoff
    from src.services.edge_handoff import EdgeHandoff

    auth = TARGET / "nodes" / node
    if not (auth / "auto-handoff.json").is_file() or not (auth / "handoff.json").is_file():
        raise ValueError("자동 모드 전용 인증 파일(auto-handoff.json / handoff.json) 필요")

    state_name = "product-four-pole-auto-state" if LAYOUT == "four-pole" else "product-abcd-auto-state"
    root = (home_dir / state_name / node) if state_dir is None else Path(state_dir)
    root.mkdir(parents=True, exist_ok=True)
    os.chmod(root, 0o700)

    policy = _load_daemon_policy(policy_file)
    policy_path = root / "daemon-policy.json"
    _write_or_replace_private_json(policy_path, policy)

    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())

    controller, peers, _ = EdgeHandoff.read_config(auth / "handoff.json")
    reader = controller["reader"]

    print(f"AUTO_DAEMON_STARTING: node={node} policy={policy_path}", flush=True)
    while not stop.is_set():
        try:
            read(reader, "/v1/nodes")
            break
        except Exception as err:
            print(f"AUTO_DAEMON_WAITING_CONTROLLER: {type(err).__name__}: {err}", flush=True)
            stop.wait(2)
    if stop.is_set():
        return {"status": "STOPPED", "node": node}

    auto = EdgeAutoHandoff.from_file(
        auth / "auto-handoff.json",
        policy_path,
        root / "auto-state",
        local_node_id=node,
        completed_handoff=completed_handoff,
    )
    # 로컬 모드는 ON으로 고정하고, 웹 콘솔의 공용 자동 모드(shared_mode)를 단일 마스터 스위치로 사용한다.
    auto.control(auto.root, "on")
    evac_proof_lock = threading.Lock()
    # 재기동 전 완료된 자노드 대피 journal이 있으면 최신 증거를 복원해 원소속 복귀가 막히지 않게 한다.
    if hasattr(auto, "register_completed_evacuation"):
        loaded_evac_cams = set()
        for handoff_dir in sorted(
            (p.parent for p in root.glob("evac-*/handoff-*/handoff.sqlite3")),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        ):
            try:
                proof = EdgeHandoff.read_completed_evacuation(handoff_dir)
            except Exception:
                continue
            cam = proof["active"]["camera_id"]
            if cam in loaded_evac_cams:
                continue
            try:
                auto.register_completed_evacuation(handoff_dir)
                loaded_evac_cams.add(cam)
            except Exception:
                continue
    print(f"AUTO_DAEMON_READY: node={node} (controlled by shared automatic mode)", flush=True)

    last_key = None
    observed_stalled = {}
    off_failback_backoff = {}
    poll_seconds = float(policy.get("poll_seconds", 1.0))
    try:
        while not stop.is_set():
            try:
                step_out = auto.step(stop)
                key = (step_out.get("status"), step_out.get("reason"), step_out.get("decision_id"))
                if key != last_key:
                    print("AUTO_STEP:", json.dumps(step_out, ensure_ascii=False), flush=True)
                    last_key = key
                if step_out.get("status") != "disabled":
                    off_failback_backoff.clear()
                    entries = read(reader, "/v1/nodes")["nodes"]
                    monitored = policy.get("camera_ids") or [policy["camera_id"]]
                    progress_by_cam = {cam: read(reader, f"/v1/cameras/{cam}/progress") for cam in monitored}
                    evac = select_down_peer_for_evacuation(
                        node,
                        entries,
                        progress_by_cam,
                        peers,
                        down_after_seconds=down_after_seconds,
                    )
                    if evac is not None:
                        # 대피 결정 시점의 ON 개정을 모든 채널 예약에 고정해 OFF 이후 새 배정을 막는다.
                        mode = read(reader, "/v1/orchestration/automatic-mode/status")
                        if mode["enabled"] is not True:
                            stop.wait(poll_seconds)
                            continue
                        revision = mode["revision"]
                        if not isinstance(revision, str) or not revision:
                            raise ValueError("대피에 필요한 공용 자동 모드 개정이 없습니다")
                        failed_node, failed_cams = evac
                        targets, waves = plan_evacuation(entries, failed_node, failed_cams)
                        print(
                            "AUTO_EVACUATION_START:",
                            json.dumps({"failed_node": failed_node, "targets": targets, "waves": waves}, ensure_ascii=False),
                            flush=True,
                        )
                        evac_dir = root / f"evac-{failed_node}-{int(time.time())}"
                        evac_dir.mkdir(mode=0o700, exist_ok=True)
                        for wave in waves:
                            def _run_one(cam_id, automatic_revision):
                                handoff_dir = evac_dir / f"handoff-{cam_id}-{targets[cam_id]}"
                                task = EdgeHandoff.from_file(
                                    auth / "auto-handoff.json",
                                    handoff_dir,
                                )
                                try:
                                    out = task.run(
                                        cam_id,
                                        targets[cam_id],
                                        "product-pose-helmet-v1",
                                        timeout=150,
                                        stop=stop,
                                        automatic_revision=automatic_revision,
                                        allow_down_previous=True,
                                        allow_restarted_previous=True,
                                        down_after_seconds=down_after_seconds,
                                    )
                                    print(
                                        "AUTO_EVACUATION_RESULT:",
                                        json.dumps({"camera": cam_id, "target": targets[cam_id], "status": out.get("status"), "error": out.get("last_error")}, ensure_ascii=False),
                                        flush=True,
                                    )
                                finally:
                                    task.close()
                                # 대피 완료 직후 이 노드가 담당자가 된 채널은 원소속 회복 시 자동 복귀할 수 있도록 증거를 등록한다.
                                if (
                                    out.get("status") == "complete"
                                    and targets[cam_id] == node
                                    and hasattr(auto, "register_completed_evacuation")
                                ):
                                    with evac_proof_lock:
                                        try:
                                            auto.register_completed_evacuation(handoff_dir)
                                        except Exception as reg_err:
                                            print(f"AUTO_EVAC_PROOF_SKIP: {cam_id}: {reg_err}", flush=True)

                            threads = [threading.Thread(target=_run_one, args=(c, revision), daemon=True) for c in wave]
                            for t in threads:
                                t.start()
                            for t in threads:
                                t.join(200)
                    else:
                        # 로컬 스택 재기동 뒤 owner_execution_changed 상태로 멈춘 자기 담당 채널을 자동 자가복구한다.
                        stalled_cams = select_stalled_local_cameras_for_recovery(
                            node,
                            entries,
                            progress_by_cam,
                            stalled_after_seconds=15.0,
                            observed_stalled=observed_stalled,
                        )
                        if stalled_cams:
                            mode = read(reader, "/v1/orchestration/automatic-mode/status")
                            if mode["enabled"] is not True:
                                stop.wait(poll_seconds)
                                continue
                            revision = mode["revision"]
                            if not isinstance(revision, str) or not revision:
                                raise ValueError("자가복구에 필요한 공용 자동 모드 개정이 없습니다")
                            manifests = policy.get("manifests") or {}
                            manifest_id = manifests.get(node, "product-pose-helmet-v1")
                            print(
                                "AUTO_LOCAL_RECOVERY_START:",
                                json.dumps({"node": node, "cameras": stalled_cams}, ensure_ascii=False),
                                flush=True,
                            )
                            rec_dir = root / f"recover-{node}-{int(time.time())}"
                            rec_dir.mkdir(mode=0o700, exist_ok=True)
                            for cam_id in stalled_cams:
                                if stop.is_set():
                                    break
                                observed_stalled.pop(cam_id, None)
                                task = EdgeHandoff.from_file(
                                    auth / "auto-handoff.json",
                                    rec_dir / f"handoff-{cam_id}-{node}",
                                )
                                try:
                                    out = task.run(
                                        cam_id,
                                        node,
                                        manifest_id,
                                        timeout=150,
                                        stop=stop,
                                        automatic_revision=revision,
                                        allow_restarted_previous=True,
                                    )
                                    print(
                                        "AUTO_LOCAL_RECOVERY_RESULT:",
                                        json.dumps({"camera": cam_id, "node": node, "status": out.get("status"), "error": out.get("last_error")}, ensure_ascii=False),
                                        flush=True,
                                    )
                                finally:
                                    task.close()
                elif not stop.is_set() and step_out.get("reason") == "shared_mode_off":
                    # 오케스트레이션을 OFF로 전환하면 임시 보유 중인 게스트 채널을 온라인 전담 폴로 되돌린 뒤 고정한다.
                    entries = read(reader, "/v1/nodes")["nodes"]
                    monitored = policy.get("camera_ids") or [policy["camera_id"]]
                    progress_by_cam = {cam: read(reader, f"/v1/cameras/{cam}/progress") for cam in monitored}
                    off_returns = select_local_guest_cameras_for_off_failback(
                        node,
                        entries,
                        progress_by_cam,
                        policy,
                        retry_after=off_failback_backoff,
                    )
                    if off_returns:
                        manifests = policy.get("manifests") or {}
                        max_age = float(policy.get("max_report_age_seconds", 10.0))
                        cooldown_sec = float(policy.get("cooldown_seconds", 20.0))
                        timeout_sec = float(policy.get("handoff_timeout_seconds", 150.0))
                        print(
                            "AUTO_OFF_FAILBACK_START:",
                            json.dumps(
                                {
                                    "node": node,
                                    "returns": [{"camera": c, "target": t} for c, t, *_ in off_returns],
                                },
                                ensure_ascii=False,
                            ),
                            flush=True,
                        )
                        ret_dir = root / f"off-failback-{node}-{int(time.time())}"
                        ret_dir.mkdir(mode=0o700, exist_ok=True)
                        for cam_id, target_node, ctrl_boot, assign_id, epoch in off_returns:
                            if stop.is_set():
                                break
                            mode = read(reader, "/v1/orchestration/automatic-mode/status")
                            if mode.get("enabled") is not False:
                                break
                            now_ts = time.time()
                            expected_owner = {
                                "controller_boot_id": ctrl_boot,
                                "assignment_id": assign_id,
                                "epoch": epoch,
                                "decided_at": now_ts,
                                "expires_at": now_ts + max_age,
                            }
                            task = EdgeHandoff.from_file(
                                auth / "handoff.json",
                                ret_dir / f"handoff-{cam_id}-{target_node}",
                            )
                            try:
                                out = task.run(
                                    cam_id,
                                    target_node,
                                    manifests.get(target_node, "product-pose-helmet-v1"),
                                    expected_owner=expected_owner,
                                    drain_previous=True,
                                    allow_restarted_previous=True,
                                    timeout=timeout_sec,
                                    stop=stop,
                                )
                                print(
                                    "AUTO_OFF_FAILBACK_RESULT:",
                                    json.dumps(
                                        {
                                            "camera": cam_id,
                                            "target": target_node,
                                            "status": out.get("status"),
                                            "error": out.get("last_error"),
                                        },
                                        ensure_ascii=False,
                                    ),
                                    flush=True,
                                )
                                if out.get("status") == "complete":
                                    off_failback_backoff.pop(cam_id, None)
                                else:
                                    off_failback_backoff[cam_id] = time.monotonic() + cooldown_sec
                            finally:
                                task.close()
            except Exception as err:
                err_key = ("error", type(err).__name__, str(err))
                if err_key != last_key:
                    print(f"AUTO_DAEMON_RETRY: {type(err).__name__}: {err}", flush=True)
                    last_key = err_key
                stop.wait(2)
                continue
            stop.wait(poll_seconds)
    finally:
        auto.close()
    return {"status": "STOPPED", "node": node}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--node", choices=NODES, required=True)
    start = parser.add_mutually_exclusive_group(required=True)
    start.add_argument("--recover-stopped", type=Path, help="정지 완료된 이전 실행 증거에서 출발")
    start.add_argument("--adopt-live", action="store_true", help="이미 실행 중인 4채널 담당에서 출발")
    start.add_argument("--failback-to", choices=NODES, help="피어 노드가 보유 중인 게스트 채널을 지정 홈 폴로 자동 복귀")
    start.add_argument("--daemon", action="store_true", help="systemd 상시 자동 오케스트레이션 데몬(공용 자동 모드 ON/OFF 연동)")
    parser.add_argument("--final", action="store_true", help="성공 후 배정 전체를 정지·회수")
    parser.add_argument("--evacuate-from", choices=NODES,
                        help="--recover-stopped와 함께: 지정 노드에 4채널을 올린 뒤 그 노드 장애 시 남은 노드로 분산 대피")
    parser.add_argument("--policy-file", type=Path, help="명시적 자동 인계 정책 JSON(생략 시 실측 보정 또는 데몬 기본 정책)")
    parser.add_argument("--state-dir", type=Path, help="--daemon 전용 영속 상태 폴더(생략 시 ~/product-abcd-auto-state/<node>)")
    parser.add_argument("--completed-handoff", type=Path, action="append", help="상주 판단에 연결할 검증된 채널별 복구 원장 폴더(반복 지정)")
    parser.add_argument("--down-after-seconds", type=float, default=5.0, help="--daemon 장애 피어 판정 단절 시간(초)")
    parser.add_argument("--cooldown-seconds", type=float, default=8.0)
    parser.add_argument("--sustain-seconds", type=float, default=4.0)
    parser.add_argument("--min-samples", type=int, default=2)
    parser.add_argument("--limit-seconds", type=int, default=600)
    parser.add_argument("--check-policy", action="store_true",
                        help="--daemon 기동 경로에서 제품 판단기로 정책만 검증하고 종료(제어기·인증·상태 미사용)")
    args = parser.parse_args()
    if args.completed_handoff and not args.daemon:
        parser.error("--completed-handoff는 --daemon에서만 사용합니다.")
    if args.check_policy and not args.daemon:
        parser.error("--check-policy는 --daemon과 함께 사용합니다.")
    os.umask(0o077)
    if args.check_policy:
        print(json.dumps(check_daemon_policy(args.node, policy_file=args.policy_file), ensure_ascii=False), flush=True)
        raise SystemExit(0)
    if args.daemon:
        outcome = run_auto_daemon(
            args.node,
            policy_file=args.policy_file,
            state_dir=args.state_dir,
            completed_handoff=args.completed_handoff,
            down_after_seconds=args.down_after_seconds,
        )
        print(json.dumps(outcome, ensure_ascii=False), flush=True)
        raise SystemExit(0)
    if not 60 <= args.limit_seconds <= MAX_SECONDS:
        parser.error("limit-seconds는 60~900초")
    session = Orchestrator(args.node, args.limit_seconds)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: session.stop.set())
    outcome = {"status": "FAIL", "scope": "automatic pole orchestration by " + args.node}
    try:
        session.preflight()
        for path in (HERE / "vendor", session.application):
            sys.path.insert(0, str(path))
        if args.recover_stopped is not None:
            from recovery import stopped_evidence_with_pending

            session.recovery, session.recovery_pending = stopped_evidence_with_pending(args.recover_stopped)
            write_json(
                session.root / "recovery-before.json",
                {"owners": session.recovery, "pending": session.recovery_pending},
            )
        if args.evacuate_from is not None:
            if args.recover_stopped is None:
                raise ValueError("--evacuate-from은 --recover-stopped와 함께 사용")
            outcome = run_evacuation(session, args.evacuate_from, cleanup_on_success=args.final)
        elif args.failback_to is not None:
            outcome = run_failback_pole(
                session,
                args.failback_to,
                cleanup_on_success=args.final,
                cooldown_seconds=args.cooldown_seconds,
                sustain_seconds=args.sustain_seconds,
                min_samples=args.min_samples,
                policy_file=args.policy_file,
            )
        else:
            outcome = run_auto_pole(
                session,
                adopt_live=args.adopt_live,
                cleanup_on_success=args.final,
                cooldown_seconds=args.cooldown_seconds,
                sustain_seconds=args.sustain_seconds,
                min_samples=args.min_samples,
                policy_file=args.policy_file,
            )
    except Exception as error:
        outcome["status"], outcome["error_type"] = "FAIL", type(error).__name__
        if session.root is not None:
            (session.root / "failure.txt").write_text(repr(error) + "\n")
        print("중단:", type(error).__name__, "—", error, flush=True)
    finally:
        if session.root is not None:
            write_json(session.root / "result.json", outcome)
        print(json.dumps(outcome, ensure_ascii=False), flush=True)
    raise SystemExit(0 if outcome["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
