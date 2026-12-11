"""완료된 옛 실행의 정지 증거가 일치할 때만 기존 CAS 인계로 새 세대를 만든다."""

from pathlib import Path

from acceptance import same_assignment, validate_service
from serve import BOOT_ID
from topology import CAMERAS, NODES

from src.services.edge_handoff import EdgeHandoff
from src.services.edge_service import _private_json

PREVIOUS = {
    "jetson-a": ("0083100c0568429ea5d00c5a94d78708", "3b4e936a-c505-487f-a16b-d35e0cd839ed"),
    "jetson-b": ("4cf640793258424f8ac8ddfc0b1fe89f", "e886d539-da47-4338-9ce9-0da1410505d0"),
}
STAGES = ("01-camera_102-jetson-b", "02-camera_101-jetson-a")


def evidence(root):
    """B 접속 대신 이미 회수한 동일 시험의 종료 기록을 엄격히 대조한다."""
    root = Path(root)
    roles = ("service-camera_101", "service-camera_102", "agent", "relay-camera_101", "relay-camera_102", "controller")
    for node, (machine, session_id) in PREVIOUS.items():
        folder = root / node
        session = _private_json(folder / "session.json")
        cleanup = _private_json(folder / "cleanup.json")
        result = _private_json(folder / "result.json")
        automatic = _private_json(folder / "automatic-finished.json")
        if (session.get("node_id") != node or session.get("machine_id") != machine
                or session.get("session_id") != session_id
                or cleanup.get("processes") != dict.fromkeys(roles, True)
                or cleanup.get("local_process_cleanup") is not True
                or cleanup.get("automatic_worker_closed") is not True
                or result.get("local_process_cleanup") is not True
                or automatic.get("session_id") != session_id
                or automatic.get("trial_id") != PREVIOUS["jetson-a"][1]
                or automatic.get("workers_closed") is not True
                or automatic.get("decisions") != {"camera_101": [], "camera_102": []}
                or any((automatic.get("local_modes", {}).get(c) or {}).get("requested_mode") != "off"
                       for c in ("camera_101", "camera_102"))):
            raise ValueError("과거 시험의 장비·실행·자동 결정·회수 근거 불일치")
    folder = root / "jetson-a"
    expected_stops = {"camera_101-jetson-a": "stopped", "camera_102-jetson-b": "stopped",
                      "camera_101-jetson-b": "not_assigned", "camera_102-jetson-a": "not_assigned"}
    if (_private_json(folder / "service-cleanup.json") != expected_stops
            or _private_json(folder / "automatic-counts.json") != {"automatic-camera_101": 0, "automatic-camera_102": 0}):
        raise ValueError("과거 실제 영상 정지 또는 무인계 근거 불일치")
    initial = _private_json(folder / "bootstrap-ready.json")
    if initial.get("trial_id") != PREVIOUS["jetson-a"][1]:
        raise ValueError("다른 초기 배정 시험")
    owners = {}
    for stage in STAGES:
        label = stage[3:]
        journal = _private_json(folder / ("journal-" + stage + ".json"))
        old = journal.get("activated")
        if (journal.get("status") != "complete" or not journal.get("proof")
                or journal.get("controller_boot_id") != BOOT_ID or not isinstance(old, dict)
                or old.get("camera_id", "") + "-" + old.get("node_id", "") != label
                or old.get("manifest_id") != "product-pose-helmet-v1"
                or not same_assignment(initial.get("initial", {}).get(old["camera_id"]), old)):
            raise ValueError("과거 배정 journal/초기 배정 불일치")
        progress = _private_json(folder / ("progress-" + stage + ".json"))
        if progress.get("controller_boot_id") != BOOT_ID or not same_assignment(progress.get("active"), old):
            raise ValueError("과거 담당권 불일치")
        validate_service(_private_json(folder / ("service-" + stage + ".json")), old)
        stop = _private_json(folder / ("stop-" + label + ".json"))
        if (any(stop.get(k) != old[k] for k in ("assignment_id", "epoch", "manifest_id"))
                or stop.get("expected_boot_id") != old["supervisor_boot_id"]
                or stop.get("desired_state") != "stopped"):
            raise ValueError("과거 정지 요청의 실행 식별자 불일치")
        owners[old["camera_id"]] = old
    return owners


def validate_live(old, progress, snapshots, target):
    if (progress.get("controller_boot_id") != BOOT_ID or progress.get("pending") is not None
            or not same_assignment(progress.get("active"), old) or set(snapshots) != set(NODES)):
        raise ValueError("복구 직전 담당권 또는 참여 장비 불일치")
    for node, snapshot in snapshots.items():
        service = snapshot["service"]
        if (snapshot.get("node_id") != node or not snapshot.get("boot_id")
                or snapshot["boot_id"] != service.get("supervisor_boot_id")
                or snapshot["boot_id"] == old["supervisor_boot_id"]
                or service.get("status") != "stopped" or service.get("ready") is not False
                or service.get("assignment_id") is not None or service.get("session_id") is not None
                or service.get("activation") is not None or service.get("camera_id") != old["camera_id"]
                or service.get("manifest_id") != old["manifest_id"]):
            raise ValueError("새 감독자의 미배정 정지/새 세대 확인 실패")
    return snapshots[target]["boot_id"]


def partial_evidence(root, previous):
    """첫 A/C/D 실패의 완료 배정만 추가하고 미실행 101의 옛 정지 증거는 유지한다."""
    root = Path(root)
    starts = {"jetson-a": 1794894026.2353053, "jetson-c": 1794893951.074515,
              "jetson-d": 1794894009.7249148}
    roles = ["agent", "controller", *[role + c for c in CAMERAS for role in ("service-", "relay-")]]
    for node, started in starts.items():
        folder = root / node
        session = _private_json(folder / "session.json")
        cleanup = _private_json(folder / "cleanup.json")
        result = _private_json(folder / "result.json")
        if (session.get("node_id") != node or session.get("machine_id") != NODES[node]["machine_id"]
                or session.get("started_at") != started or cleanup.get("processes") != dict.fromkeys(roles, True)
                or cleanup.get("local_process_cleanup") is not True or result.get("local_process_cleanup") is not True
                or result.get("status") != ("FAIL" if node == "jetson-a" else "STOPPED")):
            raise ValueError("이번 부분 실행의 장비·시작·전체 회수 근거 불일치")
    folder = root / "jetson-a"
    before = _private_json(folder / "recovery-before.json")
    if set(before) != set(previous) or any(not same_assignment(before[c], previous[c]) for c in previous):
        raise ValueError("부분 실행의 이전 담당 근거 불일치")
    stops = _private_json(folder / "service-cleanup.json")
    # B 복귀 이후에도 과거 3노드 실행의 회수 기록은 당시 참여 노드(starts) 기준으로만 대조한다.
    expected = {c + "-" + n: "not_assigned" for n in starts for c in CAMERAS}
    expected.update({"camera_100-jetson-a": "stopped", "camera_102-jetson-c": "stopped",
                     "camera_200-jetson-d": "stopped"})
    abort = _private_json(folder / "handoff-03-camera_200-jetson-d-journal.json")
    if (stops != expected or abort.get("status") != "aborted" or abort.get("candidate_stop") != "stopped"
            or abort.get("controller_boot_id") != BOOT_ID or abort.get("previous") is not None
            or abort.get("intent") != {"camera_id": "camera_200", "target_node": "jetson-d",
                                       "manifest_id": "product-pose-helmet-v1"}):
        raise ValueError("부분 실행의 실제 정지/취소 근거 불일치")
    owners = dict(previous)
    for label in ("01-camera_100-jetson-a", "02-camera_102-jetson-c"):
        journal = _private_json(folder / ("handoff-" + label + "-journal.json"))
        old = journal.get("activated")
        if (journal.get("status") != "complete" or not journal.get("proof")
                or journal.get("controller_boot_id") != BOOT_ID or not isinstance(old, dict)
                or old.get("camera_id", "") + "-" + old.get("node_id", "") != label[3:]
                or old.get("manifest_id") != "product-pose-helmet-v1"):
            raise ValueError("부분 실행의 완료 배정 근거 불일치")
        progress = _private_json(folder / ("progress-" + label + ".json"))
        if (progress.get("controller_boot_id") != BOOT_ID or progress.get("pending") is not None
                or not same_assignment(progress.get("active"), old)):
            raise ValueError("부분 실행의 담당권 관측 불일치")
        validate_service(_private_json(folder / ("service-" + label + ".json")), old)
        stop = _private_json(folder / ("stop-" + label[3:] + ".json"))
        if (any(stop.get(k) != old[k] for k in ("assignment_id", "epoch", "manifest_id"))
                or stop.get("expected_boot_id") != old["supervisor_boot_id"]
                or stop.get("desired_state") != "stopped"):
            raise ValueError("부분 실행의 정지 대상 불일치")
        owners[old["camera_id"]] = old
    # 새 감독자의 정지·현재 active/pending은 기동 후 validate_live에서 다시 대조한다.
    return owners


def stopped_evidence(root):
    """결과 대기 중 중단된 활성 배정도 실제 정지·전체 회수·현재 담당 증거로 복구한다."""
    root = Path(root)
    starts = {"jetson-a": 1794896508.9291937, "jetson-c": 1794896488.368406,
              "jetson-d": 1794896499.9250946}
    # 최초 배분 뒤 중단된 다음 실행도 별도 시작 식별자로 고정하며 두 실행의 증거를 섞지 않는다.
    initial_only = _private_json(root / "jetson-a/session.json").get("started_at") == 1794897770.0479279
    if initial_only:
        starts = {"jetson-a": 1794897770.0479279, "jetson-c": 1794897740.4123456,
                  "jetson-d": 1794897761.5224798}
    # 저장 크기 오류로 중단된 네 채널 실행은 실제 회수된 그 실행의 증거만 받는다.
    if _private_json(root / "jetson-a/session.json").get("started_at") == 1794902370.2408261:
        initial_only = True
        starts = {"jetson-a": 1794902370.2408261, "jetson-c": 1794902348.1245508,
                  "jetson-d": 1794902357.8764398}
    # trial08 저장·정지 완료 실행은 A의 PASS와 네 채널 정지·회수가 함께 일치할 때만 다음 실행 기준점으로 받는다.
    passed_storage_round = _private_json(root / "jetson-a/session.json").get("started_at") == 1794904030.0939832
    if passed_storage_round:
        initial_only = True
        starts = {"jetson-a": 1794904030.0939832, "jetson-c": 1794904010.726412,
                  "jetson-d": 1794904022.4960732}
    # trial09 미니PC 송신·정지 완료 실행은 A의 PASS와 세 장비 미니PC 마감 송신 성공까지 함께 대조한다.
    minipc_storage_round = _private_json(root / "jetson-a/session.json").get("started_at") == 1794967816.612915
    if minipc_storage_round:
        passed_storage_round = True
        initial_only = True
        starts = {"jetson-a": 1794967816.612915, "jetson-c": 1794967766.914406,
                  "jetson-d": 1794967787.9756715}
    completed_round = _private_json(root / "jetson-a/session.json").get("started_at") == 1794898447.9574234
    if completed_round:
        starts = {"jetson-a": 1794898447.9574234, "jetson-c": 1794898429.4479704,
                  "jetson-d": 1794898440.87528}
    stop_timeout_round = _private_json(root / "jetson-a/session.json").get("started_at") == 1794899753.7940087
    if stop_timeout_round:
        completed_round = True
        starts = {"jetson-a": 1794899753.7940087, "jetson-c": 1794899729.2209709,
                  "jetson-d": 1794899746.184549}
    expected_a_status = "PASS" if passed_storage_round else "FAIL"
    roles = ["agent", "controller", *[role + c for c in CAMERAS for role in ("service-", "relay-")]]
    for node, started in starts.items():
        session = _private_json(root / node / "session.json")
        cleanup = _private_json(root / node / "cleanup.json")
        result = _private_json(root / node / "result.json")
        if (session.get("node_id") != node or session.get("machine_id") != NODES[node]["machine_id"]
                or session.get("started_at") != started or cleanup.get("processes") != dict.fromkeys(roles, True)
                or cleanup.get("local_process_cleanup") is not True or result.get("local_process_cleanup") is not True
                or (minipc_storage_round and (cleanup.get("minipc_drain_cleanup") is not True
                                              or result.get("minipc_drain_cleanup") is not True))
                or result.get("status") != (expected_a_status if node == "jetson-a" else "STOPPED")):
            raise ValueError("중단 실행의 장비·전체 회수 근거 불일치")
    folder = root / "jetson-a"
    stops = _private_json(folder / "service-cleanup.json")
    expected = {c + "-" + n: "not_assigned" for n in starts for c in CAMERAS}
    labels = ("01-camera_100-jetson-a", "02-camera_102-jetson-c", "03-camera_200-jetson-d",
              "04-camera_101-jetson-a", "05-camera_101-jetson-c")
    if initial_only:
        labels = labels[:4]
    elif completed_round:
        # 왕복 후 A101 정지 파일은 마지막 배정을 가리키므로 장비·채널별 마지막 배정만 대조한다.
        labels = labels[:3] + ("05-camera_101-jetson-c", "06-camera_101-jetson-d", "07-camera_101-jetson-a")
    owners = {}
    for index, label in enumerate(labels, 1):
        journal = _private_json(folder / ("handoff-" + label + "-journal.json"))
        old = journal.get("activated")
        interrupted_candidate = index == 5 and not completed_round
        if interrupted_candidate:
            # 결과 인수 전이라 activated 기록은 없다. 확정된 제어기 활성화 ACK만 사용한다.
            request = journal.get("requests", {}).get("activate_controller", {})
            old = request.get("response")
            assignment = journal.get("assignment") or {}
            body = request.get("body") or {}
            if (not isinstance(old, dict) or old.get("state") != "active"
                    or old.get("verified_run") != BOOT_ID or request.get("peer") != "controller"
                    or request.get("method") != "POST"
                    or request.get("path") != "/v1/assignments/" + str(old.get("assignment_id")) + "/activate"
                    or body.get("controller_boot_id") != BOOT_ID
                    or any(body.get(k) != old.get(k) for k in ("session_id", "activation_id", "sequence_floor"))
                    or any(assignment.get(k) != old.get(k) for k in ("assignment_id", "epoch", "node_id",
                                                                  "camera_id", "manifest_id", "supervisor_boot_id"))):
                raise ValueError("중단 후보의 활성화 ACK 불일치")
        complete = journal.get("status") == "complete" and bool(journal.get("proof"))
        interrupted = journal.get("status") == "waiting_for_result" and journal.get("last_error") == "interrupted"
        if (not (interrupted if interrupted_candidate else complete) or journal.get("controller_boot_id") != BOOT_ID
                or not isinstance(old, dict) or old.get("camera_id", "") + "-" + old.get("node_id", "") != label[3:]
                or old.get("manifest_id") != "product-pose-helmet-v1"
                or (interrupted_candidate and not same_assignment(journal.get("previous"), owners.get("camera_101")))):
            raise ValueError("중단 실행의 활성 배정 journal 불일치")
        stop = _private_json(folder / ("stop-" + label[3:] + ".json"))
        if (any(stop.get(k) != old.get(k) for k in ("assignment_id", "epoch", "manifest_id"))
                or stop.get("expected_boot_id") != old.get("supervisor_boot_id")
                or stop.get("desired_state") != "stopped"):
            raise ValueError("중단 실행의 실제 정지 대상 불일치")
        expected[label[3:]] = "stopped"
        owners[old["camera_id"]] = old
    after = _private_json(folder / "owner-after.json")
    if stop_timeout_round:
        # 원본 TimeoutError는 보존한다. 동일 정지 명령·종료된 세션·잔존 실행 없음이 함께 있어야 보완한다.
        followup = _private_json(folder / "stop-confirmed.json")
        stop = _private_json(folder / "stop-camera_101-jetson-a.json")
        owner = owners["camera_101"]
        identity = followup.get("context_identity") or {}
        if (stops.get("camera_101-jetson-a") != "TimeoutError"
                or followup.get("node_id") != "jetson-a"
                or followup.get("machine_id") != NODES["jetson-a"]["machine_id"]
                or followup.get("started_at") != starts["jetson-a"]
                or followup.get("current_command") != stop
                or followup.get("context_current_session", "missing") is not None
                or followup.get("remaining_processes") != []
                or any(identity.get(k) != owner[k] for k in ("node_id", "camera_id", "assignment_id",
                                                            "epoch", "supervisor_boot_id", "session_id"))):
            raise ValueError("종료 조회 시간초과의 실제 정지 보완 증거 불일치")
        stops = dict(stops, **{"camera_101-jetson-a": "stopped"})
    if (stops != expected or after.get("controller_boot_id") != BOOT_ID
            or set(after.get("owners", {})) != set(CAMERAS)
            or after.get("pending") != dict.fromkeys(CAMERAS)
            or any(not same_assignment(after["owners"][c], owners[c]) for c in CAMERAS)):
        raise ValueError("중단 실행 이후 담당권/정지 근거 불일치")
    # 인계 성공으로 간주하지 않는다. 새 기동의 validate_live와 기존 expected ID/epoch CAS가 다시 검증한다.
    return owners


def _valid_preparing_candidate(candidate, owner, camera):
    required = {"assignment_id", "camera_id", "epoch", "node_id", "supervisor_boot_id",
                "manifest_id", "state", "expected_id", "expected_epoch"}
    return (isinstance(candidate, dict) and required <= candidate.keys()
            and candidate["state"] == "preparing" and candidate["camera_id"] == camera
            and candidate["node_id"] in NODES and candidate["manifest_id"] == "product-pose-helmet-v1"
            and candidate["expected_id"] == owner["assignment_id"]
            and candidate["expected_epoch"] == owner["epoch"])


def orchestrator_stopped_evidence(root):
    """4노드 스택 종료·미니PC 마감과 분산 orchestrate.py의 정지·중단 준비 예약을 함께 대조한다."""
    root = Path(root)
    roles = ["agent", "controller", *[role + c for c in CAMERAS for role in ("service-", "relay-")]]
    serve_windows = {}
    for node in NODES:
        folder = root / "serve" / node
        session = _private_json(folder / "session.json")
        cleanup = _private_json(folder / "cleanup.json")
        result = _private_json(folder / "result.json")
        started = session.get("started_at")
        limit_sec = session.get("limit_seconds")
        if (session.get("node_id") != node or session.get("machine_id") != NODES[node]["machine_id"]
                or type(started) not in (int, float) or type(limit_sec) is not int
                or cleanup.get("processes") != dict.fromkeys(roles, True)
                or cleanup.get("local_process_cleanup") is not True
                or cleanup.get("minipc_drain_cleanup") is not True
                or result.get("local_process_cleanup") is not True
                or result.get("minipc_drain_cleanup") is not True
                # 중계 유효시간 만료로 종료된 스택(status='FAIL')도 10역할 회수·미니PC 마감이 모두 true이면 정지 증거로 인정한다.
                or result.get("status") not in ("STOPPED", "FAIL")):
            raise ValueError("4노드 감독자 스택 회수·미니PC 마감 근거 불일치")
        serve_windows[node] = (started, started + limit_sec)

    orch_dir = root / "orchestrator"
    orch_session = _private_json(orch_dir / "session.json")
    orch_node = orch_session.get("node_id")
    orch_started = orch_session.get("started_at")
    if (orch_node not in NODES or orch_session.get("role") != "orchestrator"
            or orch_session.get("machine_id") != NODES[orch_node]["machine_id"]
            or type(orch_started) not in (int, float)
            or not serve_windows[orch_node][0] <= orch_started <= serve_windows[orch_node][1]):
        raise ValueError("분산 오케스트레이터 실행 신원 불일치")

    stops = _private_json(orch_dir / "service-cleanup.json")
    expected_stops = {c + "-" + n: "not_assigned" for n in NODES for c in CAMERAS}
    journals = sorted(orch_dir.glob("handoff-*-journal.json"))
    if len(journals) < len(CAMERAS):
        raise ValueError("오케스트레이터 journal 수 부족")
    owners, pending, slot_latest, down_slots = {}, {}, {}, {}
    for index, jpath in enumerate(journals, 1):
        label = jpath.name.removeprefix("handoff-").removesuffix("-journal.json")
        prefix = f"{index:02d}-"
        if not label.startswith(prefix):
            raise ValueError("오케스트레이터 journal 순서 불일치")
        target_label = label[len(prefix):]
        journal = _private_json(jpath)
        if journal.get("controller_boot_id") != BOOT_ID:
            raise ValueError("오케스트레이터 담당권 세대 불일치")
        is_last = index == len(journals)
        if is_last and journal.get("status") == "waiting_for_ready" and journal.get("last_error") == "interrupted":
            cand = journal.get("assignment")
            camera = (journal.get("intent") or {}).get("camera_id", "")
            if (camera not in owners or not _valid_preparing_candidate(cand, owners[camera], camera)
                    or cand["camera_id"] + "-" + cand["node_id"] != target_label
                    or not same_assignment(journal.get("previous"), owners[camera])):
                raise ValueError("중단된 준비 예약 journal 불일치")
            slot_latest[target_label] = cand
            pending[camera] = cand
            continue
        active = journal.get("activated")
        if (journal.get("status") != "complete" or not journal.get("proof")
                or not isinstance(active, dict)
                or active.get("camera_id", "") + "-" + active.get("node_id", "") != target_label
                or active.get("manifest_id") != "product-pose-helmet-v1"):
            raise ValueError("오케스트레이터 완료 배정 journal 불일치")
        camera = active["camera_id"]
        # 왕복 인계(예: A→B→A)에서 교체된 중간 세대는 후속 인계 journal의 previous_stop으로 정지를 확인하고,
        # 슬롯별 최종 정지 파일(stop-<camera>-<node>.json)은 해당 슬롯의 마지막 배정 세대와 대조한다.
        if camera in owners:
            prev_stop = journal.get("previous_stop")
            if not same_assignment(journal.get("previous"), owners[camera]) or prev_stop not in ("stopped", "node_down"):
                raise ValueError("오케스트레이터 인계 직전 세대 정지 근거 불일치")
            if prev_stop == "node_down":
                # 장애 대피는 꺼진 노드에 정지 명령을 보낼 수 없다. 대피 허용 journal과 해당 노드 스택 회수 증거로만 대조한다.
                if journal.get("allow_down_previous") is not True or owners[camera]["node_id"] == orch_node:
                    raise ValueError("노드 장애 대피 journal 근거 불일치")
                down_slots[camera + "-" + owners[camera]["node_id"]] = owners[camera]
        slot_latest[target_label] = active
        owners[camera] = active

    for target_label, item in slot_latest.items():
        if target_label in down_slots and same_assignment(item, down_slots[target_label]):
            # 위에서 4노드 모두 STOPPED/FAIL + 10역할 회수 true를 확인했으므로 해당 노드 실행 종료가 증명된다.
            expected_stops[target_label] = "node_down"
            continue
        stop = _private_json(orch_dir / ("stop-" + target_label + ".json"))
        if (any(stop.get(k) != item[k] for k in ("assignment_id", "epoch", "manifest_id"))
                or stop.get("expected_boot_id") != item["supervisor_boot_id"]
                or stop.get("desired_state") != "stopped"):
            raise ValueError("오케스트레이터 슬롯 최종 배정의 정지 명령 불일치")
        expected_stops[target_label] = "stopped"

    after = _private_json(orch_dir / "owner-after.json")
    expected_pending = {c: pending.get(c) for c in CAMERAS}
    if (set(owners) != set(CAMERAS) or stops != expected_stops
            or after.get("controller_boot_id") != BOOT_ID
            or set(after.get("owners", {})) != set(CAMERAS)
            or any(not same_assignment(after["owners"][c], owners[c]) for c in CAMERAS)
            or after.get("pending") != expected_pending):
        raise ValueError("분산 오케스트레이터 종료 후 담당권/준비 예약 근거 불일치")
    return owners, pending


def stopped_evidence_with_pending(root):
    root = Path(root)
    if (root / "orchestrator").is_dir():
        return orchestrator_stopped_evidence(root)
    return stopped_evidence(root), {}


class RecoveryHandoff(EdgeHandoff):
    """종료된 이전 담당만 복구한다. 이후 CAS·준비·활성화는 기존 인계를 재사용한다."""

    def arm(self, old, boot):
        if self.state is not None:
            raise ValueError("복구 journal 재사용 금지")
        self.old, self.recovery_boot = old, boot

    def _advance(self):
        state = self.state
        if state["controller_boot_id"] is None:
            camera = state["intent"]["camera_id"]
            target = state["intent"]["target_node"]
            current = self._read(self.controller["reader"], "/v1/cameras/" + camera + "/progress")
            snapshots = {node: self._read(self._peer(node, camera)["reader"], "/v1/node/status") for node in NODES}
            boot = validate_live(self.old, current, snapshots, target)
            if state["requests"] or boot != self.recovery_boot:
                raise ValueError("복구 요청 또는 새 세대 변경")
            # 종료 증거가 있는 B에 재접속하지 않는다. 새 배정도 이전 ID/epoch를 조건으로 CAS한다.
            state.update(controller_boot_id=BOOT_ID, previous=self.old, target_boot_id=boot,
                         assignment=None, recovery={"previous": self.old, "new_boot_id": boot,
                         "stop_evidence": "matched previous service stop and all process cleanup"})
            self._save()
            return False
        return super()._advance()

    def _stop_execution(self, name, assignment):
        if name == "stop_previous" and same_assignment(assignment, self.old):
            return "stopped"
        return super()._stop_execution(name, assignment)
