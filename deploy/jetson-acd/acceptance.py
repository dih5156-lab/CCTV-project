"""제품 인계의 기존 상태 기계를 호출하고 실제 결과·이전 실행 정지를 대조한다."""

import threading
import time
import uuid

from serve import BOOT_ID, write_json
from topology import CAMERAS, NODES


def same_assignment(current, expected):
    required = {"assignment_id", "epoch", "node_id", "camera_id", "manifest_id",
                "supervisor_boot_id", "session_id", "activation_id", "sequence_floor"}
    if not all(isinstance(value, dict) and required <= value.keys() for value in (current, expected)):
        return False
    # 활성 결과 수신 때 바뀌는 표본 두 필드만 제외한다. 실행 세대·상태와 추가 필드는 모두 대조한다.
    return ({k: v for k, v in current.items() if k not in ("sample_at", "sample_id")}
            == {k: v for k, v in expected.items() if k not in ("sample_at", "sample_id")})


def read(client, path):
    # 인수 확인도 결과 수신과 경합할 수 있다. 읽기만 제한 재시도하고 반환 배정은 호출자가 대조한다.
    for attempt in range(3):
        code, value = client.request("GET", path)
        if code == 200:
            return value
        if (attempt < 2 and path.startswith("/v1/cameras/") and path.endswith("/progress")
                and code == 409 and isinstance(value, dict)
                and value.get("error") == "owner_changed"):
            time.sleep(0.1)
            continue
        raise RuntimeError("통합 조회 HTTP " + str(code))


def validate_progress(value, target, camera, expected):
    assignment = value.get("active")
    if value.get("controller_boot_id") != BOOT_ID or not isinstance(assignment, dict):
        raise ValueError("담당권 세대 또는 활성 배정 없음")
    if (assignment.get("node_id") != target or assignment.get("camera_id") != camera
            or assignment.get("manifest_id") != "product-pose-helmet-v1"):
        raise ValueError("제품 담당권 불일치")
    keys = ("assignment_id", "epoch", "supervisor_boot_id", "session_id", "activation_id", "sequence_floor")
    if not isinstance(expected, dict) or any(k not in expected or assignment.get(k) != expected[k] for k in keys):
        raise ValueError("인계 완료 이후 다른 배정 관측")
    if not value.get("latest_result"):
        raise ValueError("담당 결과 없음")
    return assignment


def stop_assignment(peer, assignment, snapshot):
    # 이번 배정과 부팅 세대가 모두 일치하는 서비스만 멈춘다.
    service = snapshot["service"]
    keys = ("assignment_id", "epoch", "manifest_id", "camera_id", "supervisor_boot_id")
    if snapshot.get("node_id") != assignment["node_id"] or any(
            service.get(k) != assignment[k] for k in keys):
        raise ValueError("중지 대상 배정 변경")
    command = {key: assignment[key] for key in ("assignment_id", "epoch", "manifest_id")}
    command.update(command_id=str(uuid.uuid4()), desired_state="stopped",
                   expected_boot_id=assignment["supervisor_boot_id"])
    code, _ = peer["control"].request("PUT", "/v1/assignments/" + assignment["camera_id"], command)
    if code != 200:
        raise RuntimeError("제품 중지 ACK 미확인")
    return command


class InitialOwnerGuard:
    """기존 인계가 채택하는 첫 조회 자체를 대조해 다른 시험의 담당을 중지하지 않는다."""

    def __init__(self, reader, task, expected, camera):
        self.reader, self.task, self.expected, self.camera = reader, task, expected, camera

    def request(self, method, path, payload=None):
        result = self.reader.request(method, path) if payload is None else self.reader.request(method, path, payload)
        if (method == "GET" and path == "/v1/cameras/" + self.camera + "/progress"
                and self.task.state is not None and self.task.state["controller_boot_id"] is None):
            code, current = result
            if code == 200:
                active = current.get("active")
                matches = active is None if self.expected is None else same_assignment(active, self.expected)
                if current.get("controller_boot_id") != BOOT_ID or not matches or current.get("pending"):
                    raise ValueError("동시 담당권 변경: 이번 인계 시작 중단")
        return result


def validate_service(snapshot, assignment):
    """주소가 같은 다른 채널이나 재시작된 세션을 정상 처리로 오인하지 않는다."""
    from src.services.edge_handoff import EdgeHandoff
    observed = snapshot["service"]
    if (snapshot.get("node_id") != assignment["node_id"]
            or not EdgeHandoff._matches(observed, assignment)
            or observed.get("session_id") != assignment["session_id"]
            or observed.get("activation") != {"activation_id": assignment["activation_id"],
                                              "sequence_floor": assignment["sequence_floor"]}
            or not observed.get("ready") or observed.get("backend") != "deepstream"):
        raise ValueError("실제 제품 DeepStream 준비 상태/실행 세대 불일치")


class ChannelWatch:
    """인계 전·중·후 이동하지 않는 채널의 실행 세대와 결과 증가를 관측한다."""

    def __init__(self, session, reader, peer, assignment):
        self.session, self.reader, self.peer, self.assignment = session, reader, peer, assignment
        self.stop = threading.Event()
        self.samples = []
        self.error = None
        self.thread = threading.Thread(target=self.loop, daemon=True)

    def sample(self):
        progress = read(self.reader, "/v1/cameras/" + self.assignment["camera_id"] + "/progress")
        current = validate_progress(progress, self.assignment["node_id"], self.assignment["camera_id"], self.assignment)
        if not same_assignment(current, self.assignment) or progress.get("pending"):
            raise ValueError("유지 채널 담당권 변경")
        snapshot = read(self.peer["reader"], "/v1/node/status")
        validate_service(snapshot, self.assignment)
        sequence = progress["latest_result"]["event_sequence"]
        if self.samples and sequence < self.samples[-1]["event_sequence"]:
            raise ValueError("유지 채널 결과 순번 역행")
        self.samples.append({"observed_at": time.time(), "event_sequence": sequence,
                             "inference_fps": snapshot["service"].get("inference_fps"),
                             "assignment_id": current["assignment_id"], "session_id": current["session_id"]})

    def loop(self):
        try:
            while not self.stop.wait(1):
                self.sample()
        except Exception as error:
            self.error = repr(error)
            self.session.stop.set()

    def finish(self):
        self.stop.set()
        self.thread.join(timeout=15)
        if self.thread.is_alive():
            raise RuntimeError("자기 채널 관측기 종료 미확인")
        write_json(self.session.root / (self.assignment["camera_id"] + "-continuity.json"), {
            "error": self.error, "samples": self.samples,
            "scope": "sampled same-session readiness and result sequence; not zero frame loss"})
        if self.error or len(self.samples) < 2 or self.samples[-1]["event_sequence"] <= self.samples[0]["event_sequence"]:
            raise RuntimeError("유지 채널 연속 처리 미확인")


def remember_owned(state, peers, camera, owned):
    """롤백 중 이동된 실패 배정도 보존하되 외부 previous는 회수하지 않는다."""
    items = [(state.get("rollback") or {}).get("failed_assignment")]
    items += [state.get(key) for key in ("assignment", "activated")]
    for item in items:
        if item and item.get("node_id") in peers and item.get("camera_id") == camera:
            owned[(item["node_id"], camera)] = item


def pole_phase_steps(home, *, bounce=True):
    """노드 home이 자기 제어기로 4채널을 모두 끌어오고, 101을 다음 노드로 넘겼다 되찾는 폴 단위 계획."""
    order = list(NODES)
    neighbor = order[(order.index(home) + 1) % len(order)]
    steps = (("camera_100", home), ("camera_102", home), ("camera_200", home), ("camera_101", home))
    if bounce:
        steps += (("camera_101", neighbor), ("camera_101", home))
    return steps


def run_acceptance(session, *, storage_check=False, pole_four_channel=False):
    if pole_four_channel:
        # 스마트폴 1기(Jetson 1대 + CCTV 4대) 목표에 맞춰 먼저 단일 노드(A)에 4채널을 동시 배정하고,
        # 순환 시에는 과부하 채널(101)을 복구된 B를 포함한 A→B→C→D→A 4노드로 인계·복귀한다.
        steps = (("camera_100", "jetson-a"), ("camera_102", "jetson-a"),
                 ("camera_200", "jetson-a"), ("camera_101", "jetson-a"))
        if not storage_check:
            steps += (("camera_101", "jetson-b"), ("camera_101", "jetson-c"),
                      ("camera_101", "jetson-d"), ("camera_101", "jetson-a"))
    else:
        steps = (("camera_100", "jetson-a"), ("camera_102", "jetson-c"),
                 ("camera_200", "jetson-d"), ("camera_101", "jetson-a"))
        # 저장 회귀는 이미 통과한 인계 순환을 반복하지 않고 같은 네 채널 배분에서 확인한다.
        if not storage_check:
            steps += (("camera_101", "jetson-c"), ("camera_101", "jetson-d"),
                      ("camera_101", "jetson-a"))
    if pole_four_channel:
        scope = (
            "single-pole four-camera simultaneous load on jetson-a (60s) and stop; event/outbox/log acceptance reviewed separately"
            if storage_check
            else "single-pole four-camera simultaneous load on jetson-a plus manual camera_101 A-B-C-D-A handoff"
        )
    else:
        scope = ("four-camera 60s result continuity and stop; event/outbox/log acceptance reviewed separately"
                 if storage_check else "four real cameras across A/C/D; manual camera_101 A-C-D-A; sampled other-channel continuity; no automatic/wireless/miniPC acceptance")
    return run_plan(session, steps, scope=scope, stage_seconds=60 if storage_check else 20)


def run_plan(session, steps, *, scope, stage_seconds=20, adopt_live=False,
             cleanup_on_success=True, require_every_stop=False):
    """session.auth의 자기 제어기로 계획을 수행한다. 어느 노드에서 실행해도 같은 인계 상태 기계를 쓴다.

    adopt_live: 직전 노드 오케스트레이터가 남긴 '실행 중' 담당을 실제 서비스 세대로 대조해 출발점으로 삼는다.
    cleanup_on_success=False: 다음 노드 오케스트레이터가 이어받도록 성공 시 제품을 정지하지 않는다(실패 시에는 회수).
    """
    from src.services.edge_handoff import EdgeHandoff
    controller, peers, _ = EdgeHandoff.read_config(session.auth / "handoff.json")
    reader = controller["reader"]
    mode = read(reader, "/v1/orchestration/automatic-mode/status")
    if mode.get("enabled") is not False or mode.get("controller_boot_id") != BOOT_ID:
        raise ValueError("공용 자동 OFF/세대 확인 필요")
    first_targets = {}
    for camera, target in steps:
        first_targets.setdefault(camera, target)
    wanted = dict.fromkeys(NODES, CAMERAS)
    deadline = time.monotonic() + 90
    while True:
        session.healthy()
        nodes = read(reader, "/v1/nodes")["nodes"]
        entries = {n["node_id"]: n for n in nodes}
        if all(node in entries and entries[node].get("freshness") == "online"
               and all((entries[node].get("services_freshness") or {}).get(camera) == "online"
                       and ((entries[node].get("report") or {}).get("services") or {}).get(camera)
                       for camera in cameras) for node, cameras in wanted.items()):
            break
        if time.monotonic() >= deadline:
            raise RuntimeError("참여 노드 카메라별 상태 보고 대기 시간 초과")
        session.stop.wait(1)
    write_json(session.root / "nodes-before.json", nodes)
    live = {}
    recovery_pending = getattr(session, "recovery_pending", None) or {}
    for camera in CAMERAS:
        initial = read(reader, "/v1/cameras/" + camera + "/progress")
        write_json(session.root / ("owner-before-" + camera + ".json"), initial)
        if camera in session.recovery:
            from recovery import validate_live
            snapshots = {node: read(peer["cameras"][camera]["reader"], "/v1/node/status")
                         for node, peer in peers.items() if camera in peer.get("cameras", {})}
            expected_cand = recovery_pending.get(camera)
            observed_cand = initial.get("pending")
            if expected_cand is not None and observed_cand is not None:
                # 정지 증거가 확인된 이전 준비 예약은 새 감독자 세대·미배정 정지를 대조한 뒤 공식 abort API로 정리한다.
                cand_node = expected_cand["node_id"]
                cand_snap = snapshots.get(cand_node) or {}
                cand_service = cand_snap.get("service") or {}
                if (initial.get("controller_boot_id") != BOOT_ID
                        or not same_assignment(initial.get("active"), session.recovery[camera])
                        or observed_cand != expected_cand
                        or cand_snap.get("boot_id") == expected_cand["supervisor_boot_id"]
                        or cand_service.get("status") != "stopped"
                        or cand_service.get("assignment_id") is not None):
                    raise ValueError("이전 준비 예약 정리 조건 불일치")
                code, aborted = controller["control"].request(
                    "POST",
                    "/v1/assignments/" + expected_cand["assignment_id"] + "/abort",
                    {"request_id": str(uuid.uuid4()), "controller_boot_id": BOOT_ID},
                )
                if code != 200:
                    raise RuntimeError("이전 준비 예약 abort 실패 HTTP " + str(code))
                write_json(session.root / ("reconciled-pending-" + camera + ".json"), aborted)
                initial = read(reader, "/v1/cameras/" + camera + "/progress")
            validate_live(session.recovery[camera], initial, snapshots, first_targets[camera])
        elif adopt_live and initial.get("active"):
            # 이전 오케스트레이터가 넘긴 담당은 실제 감독자의 같은 세션·DeepStream 준비로 살아 있을 때만 이어받는다.
            active = initial["active"]
            if (initial.get("controller_boot_id") != BOOT_ID or initial.get("pending")
                    or active.get("camera_id") != camera or active.get("node_id") not in peers):
                raise ValueError("이어받을 실행 담당권 불일치")
            validate_service(read(peers[active["node_id"]]["cameras"][camera]["reader"], "/v1/node/status"), active)
            live[camera] = active
        elif initial.get("controller_boot_id") != BOOT_ID or initial.get("pending") or initial.get("active"):
            raise ValueError("기존 활성/준비 담당권 존재: 자동 덮어쓰기 없이 중단")
    outcomes, assignments, owned, latest = [], [], {}, {}
    watches = []
    succeeded = False
    try:
        for step, (camera, target) in enumerate(steps, 1):
            session.healthy()
            print("제품 인계 진행:", camera, target, flush=True)
            # 복귀 인계는 처음 A 실행과 다른 journal을 사용한다.
            label = f"{step:02d}-" + camera + "-" + target
            old = session.recovery.get(camera) if camera not in latest else None
            expected = latest[camera] if camera in latest else (old if old is not None else live.get(camera))
            task_class = EdgeHandoff
            if old is not None:
                from recovery import RecoveryHandoff, validate_live
                task_class = RecoveryHandoff
            task = task_class.from_file(session.auth / "handoff.json", session.root / ("handoff-" + label))
            try:
                if old is not None:
                    snapshots = {node: read(peer["cameras"][camera]["reader"], "/v1/node/status")
                                 for node, peer in peers.items() if camera in peer.get("cameras", {})}
                    boot = validate_live(old, read(reader, "/v1/cameras/" + camera + "/progress"), snapshots, target)
                    task.arm(old, boot)
                task.controller["reader"] = InitialOwnerGuard(task.controller["reader"], task, expected, camera)
                outcome = task.run(camera, target, "product-pose-helmet-v1", timeout=180, stop=session.stop)
            finally:
                state = task.state or {}
                remember_owned(state, peers, camera, owned)
                # 다음 실행의 정지 증거 대조용으로 journal 원문을 함께 남긴다.
                write_json(session.root / ("handoff-" + label + "-journal.json"), state)
                task.close()
            write_json(session.root / ("handoff-" + label + ".json"), outcome)
            if outcome.get("status") != "complete" or not outcome.get("proof"):
                raise RuntimeError("인계 결과 미완료: handoff JSON 확인")
            current = read(reader, "/v1/cameras/" + camera + "/progress")
            assignment = validate_progress(current, target, camera, task.state.get("activated"))
            owned[(target, camera)] = latest[camera] = assignment
            assignments.append(assignment)
            outcomes.append(outcome)
            write_json(session.root / ("progress-" + label + ".json"), current)
            snapshot = read(peers[target]["cameras"][camera]["reader"], "/v1/node/status")
            validate_service(snapshot, assignment)
            write_json(session.root / ("service-" + label + ".json"), snapshot)
            if camera != "camera_101":
                watch = ChannelWatch(session, reader, peers[target]["cameras"][camera], assignment)
                watch.sample()
                watch.thread.start()
                watches.append(watch)
            had_previous = expected is not None
            if ((step >= 5 or (require_every_stop and had_previous))
                    and outcome.get("previous_stop") != "stopped"):
                raise ValueError("직전 담당의 실제 실행 정지 미확인")
            if step >= 4:
                observe_stage(session, reader, peers, latest, label, seconds=stage_seconds)
        result = {"status": "PASS", "scope": scope,
                  "assignments": [{k: a[k] for k in ("node_id", "camera_id", "assignment_id", "epoch", "manifest_id")}
                                  for a in assignments], "ownership_history_retained": True}
        succeeded = True
        return result
    finally:
        try:
            errors = []
            for watch in watches:
                try:
                    watch.finish()
                except Exception as error:
                    errors.append(type(error).__name__)
            if errors:
                succeeded = False
                raise RuntimeError("유지 채널 관측 실패: " + ",".join(errors))
        finally:
            write_json(session.root / "owners-latest.json", latest)
            if cleanup_on_success or not succeeded:
                cleanup_assignments(session, peers, owned, controller=controller)
                write_owner_after(session, reader)


def write_owner_after(session, reader):
    """회수 직후 공용 담당권을 기록한다. 실패해도 원래 결과/예외를 가리지 않는다."""
    try:
        owners, pending, boot = {}, {}, None
        for camera in CAMERAS:
            progress = read(reader, "/v1/cameras/" + camera + "/progress")
            owners[camera], pending[camera] = progress.get("active"), progress.get("pending")
            boot = progress.get("controller_boot_id")
        write_json(session.root / "owner-after.json", {"controller_boot_id": boot, "owners": owners, "pending": pending})
    except Exception as error:
        write_json(session.root / "owner-after-error.json", {"error_type": type(error).__name__})


def observe_stage(session, reader, peers, latest, label, *, seconds=20):
    """관측 시간 동안 네 채널 결과 증가와 실행 세대를 대조한다."""
    before = {}
    for camera, item in latest.items():
        progress = read(reader, "/v1/cameras/" + camera + "/progress")
        validate_progress(progress, item["node_id"], camera, item)
        before[camera] = progress["latest_result"]["event_sequence"]
    write_json(session.root / ("stage-" + label + "-start.json"), {
        "at": time.time(), "assignments": latest, "sequences": before})
    print("WEB_STAGE:", label, flush=True)
    for _ in range(seconds // 2):
        session.stop.wait(2)
        session.healthy()
        after = {}
        for camera, item in latest.items():
            progress = read(reader, "/v1/cameras/" + camera + "/progress")
            validate_progress(progress, item["node_id"], camera, item)
            validate_service(read(peers[item["node_id"]]["cameras"][camera]["reader"],
                                  "/v1/node/status"), item)
            after[camera] = progress["latest_result"]["event_sequence"]
    if any(after[camera] <= before[camera] for camera in before):
        raise ValueError("단계 관측 중 채널 결과 증가 미확인")
    write_json(session.root / ("stage-" + label + "-end.json"), {
        "at": time.time(), "before": before, "after": after})


def cleanup_assignments(session, peers, owned, *, controller=None, down_nodes=()):
    """노드와 카메라를 함께 식별해 이번 journal의 배정만 회수한다."""
    cleanup = {}
    for target, camera in ((node, camera) for node in reversed(tuple(NODES)) for camera in CAMERAS):
        label = camera + "-" + target
        peer = peers[target]["cameras"][camera]
        assignment = owned.get((target, camera))
        if assignment is None:
            cleanup[label] = "not_assigned"
            continue
        if target in down_nodes:
            # 장애 대피로 이미 다른 노드가 인수한 배정이다. 꺼진 노드에는 접속하지 않고 노드 스택 정지 증거로 대조한다.
            cleanup[label] = "node_down"
            continue
        try:
            snapshot = read(peer["reader"], "/v1/node/status")
            service = snapshot["service"]
            if service.get("assignment_id") is None and service.get("status") == "stopped":
                cleanup[label] = "not_started"
                continue
            command = stop_assignment(peer, assignment, snapshot)
            write_json(session.root / ("stop-" + label + ".json"), command)
            deadline = time.monotonic() + 45
            while time.monotonic() < deadline:
                try:
                    snapshot = read(peer["reader"], "/v1/node/status")
                except TimeoutError:
                    # 제품 종료 중 감독자 잠금으로 조회가 늦어져도 기존 회수 한도 안에서만 재확인한다.
                    time.sleep(0.5)
                    continue
                service = snapshot["service"]
                if service.get("assignment_id") != assignment["assignment_id"]:
                    raise ValueError("회수 중 다른 배정 관측")
                if service.get("status") == "stopped":
                    cleanup[label] = "stopped"
                    break
                time.sleep(0.5)
            if label not in cleanup:
                cleanup[label] = "timeout"
        except Exception as error:
            cleanup[label] = type(error).__name__
    if controller is not None and controller.get("control") is not None and controller.get("reader") is not None:
        # 준비 중 중단된 이번 후보가 실제 정지까지 확인됐으면 공용 pending 예약도 함께 취소한다.
        owned_ids = {(item.get("camera_id"), item.get("assignment_id")): item
                     for item in owned.values() if isinstance(item, dict)}
        for camera in CAMERAS:
            try:
                progress = read(controller["reader"], "/v1/cameras/" + camera + "/progress")
                cand = progress.get("pending")
                if isinstance(cand, dict) and (camera, cand.get("assignment_id")) in owned_ids:
                    cand_label = camera + "-" + str(cand.get("node_id"))
                    if cleanup.get(cand_label) in ("stopped", "not_started"):
                        code, body = controller["control"].request(
                            "POST",
                            "/v1/assignments/" + cand["assignment_id"] + "/abort",
                            {"request_id": str(uuid.uuid4()), "controller_boot_id": BOOT_ID},
                        )
                        if code == 200:
                            write_json(session.root / ("abort-" + cand_label + ".json"), body)
            except Exception:
                pass
    write_json(session.root / "service-cleanup.json", cleanup)
    if any(
        value not in ("stopped", "not_started", "not_assigned")
        # node_down은 지정된 장애 노드의 배정에만 허용한다(label 형식: camera_xxx-jetson-y).
        and not (value == "node_down" and label.split("-", 1)[1] in down_nodes)
        for label, value in cleanup.items()
    ):
        raise RuntimeError("제품 회수 미확인: service-cleanup.json 확인")
