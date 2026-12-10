"""4카메라 폴 과부하 시 유휴 3채널은 유지하고 원인 1채널만 최적 피어로 자동 오프로딩하는지 검증한다."""

import copy
import uuid
from types import SimpleNamespace

import pytest

from src.services.edge_auto_handoff import EdgeAutoHandoff, validate_policy
from src.services.edge_handoff import EdgeHandoff
from src.services.edge_orchestrator import RegistryError, _utc
from src.services.edge_ownership import EdgeOwnershipStore
from src.services.edge_shared_owner.owner_http_store import SharedOwnerStore
from src.services.edge_shared_owner.partitioned_storage import PartitionedStore
from tests.test_edge_handoff import Steps, source_ledger
from tests.test_edge_shared_etcd_owner_cas import Gateway
from tests.test_edge_shared_prepare_policy import (
    no_external as no_external,  # noqa: F401
)

POLE_CAMERAS = ("camera_100", "camera_101", "camera_102", "camera_200")
FLEET_NODES = ("jetson-a", "jetson-b", "jetson-c", "jetson-d")


class PolePeer:
    """4노드·4카메라 인메모리 제어기/감독자 모형."""

    def __init__(self, env, node=None, camera_id=None):
        self.env = env
        self.node = node
        self.camera_id = camera_id

    def request(self, method, path, payload=None):
        env, shared = self.env, self.env.shared
        try:
            if self.node is None:
                if method == "GET" and path == "/v1/nodes":
                    return 200, {"nodes": env.registry.list_nodes()}
                if method == "GET" and path == "/v1/orchestration/automatic-mode/status":
                    return 200, shared.automatic_mode()
                if method == "GET" and path.endswith("/progress"):
                    cam = path.split("/")[-2]
                    return 200, shared.result_progress(cam)
                if path.endswith("/prepare"):
                    cam = path.split("/")[-2]
                    return 200, shared.prepare(cam, payload)
                if path.endswith("/activate"):
                    aid = path.split("/")[-2]
                    if "drain_assignment_id" in payload:
                        source = env.ledgers[payload["drain_assignment_id"]]
                        shared.store.failback_source_root = source.path.parent.parent
                    active = shared.activate(aid, payload)
                    root = env.ledger_root / aid
                    root.mkdir()
                    ledger = env.ledgers[aid] = source_ledger(root, active, shared.clock)
                    stamp = ledger.capture(active["session_id"])
                    event = dict(kind="event", edge=stamp["edge"], event=dict(
                        camera_id=active["camera_id"], event_id=stamp["event_id"], type="person"))
                    ledger.enqueue(event)
                    ledger.confirm(shared.receive(active["node_id"], event))
                    return 200, active
                if path.endswith("/abort"):
                    aid = path.split("/")[-2]
                    return 200, shared.abort(aid, payload)
                raise AssertionError(path)
            service = env.nodes[self.node]["report"]["services"][self.camera_id]
            if method == "GET":
                return 200, {
                    "node_id": self.node,
                    "boot_id": service["supervisor_boot_id"],
                    "service": copy.deepcopy(service),
                }
            if payload["expected_boot_id"] != service["supervisor_boot_id"]:
                raise RegistryError(409, "stale_supervisor_boot")
            if payload["command_id"] in env.commands:
                prev_payload, answer = env.commands[payload["command_id"]]
                assert prev_payload == payload
                return 200, answer
            if path.endswith("/activate"):
                service["activation"] = {
                    "activation_id": payload["activation_id"],
                    "sequence_floor": 1,
                }
                answer = copy.deepcopy(service["activation"])
            else:
                if payload["epoch"] < service["epoch"]:
                    raise RegistryError(409, "stale_epoch")
                running = payload["desired_state"] == "running"
                service.update(
                    assignment_id=payload["assignment_id"],
                    epoch=payload["epoch"],
                    status="running" if running else "stopped",
                    ready=running,
                    models_verified=running,
                    backend="deepstream" if running else None,
                    session_id=str(uuid.uuid4()) if running else None,
                    activation=None,
                )
                if running:
                    candidate = shared.camera(self.camera_id)["pending"]
                    shared.receive(
                        self.node,
                        env.make_result(candidate, 1, kind="observation", activation=False),
                    )
                else:
                    env.stops.append((self.node, self.camera_id, payload["assignment_id"]))
                answer = {
                    "accepted": True,
                    "command_id": payload["command_id"],
                    "boot_id": service["supervisor_boot_id"],
                }
            env.commands[payload["command_id"]] = (copy.deepcopy(payload), answer)
            return 200, answer
        except RegistryError as error:
            return error.status, {"error": error.code}


@pytest.fixture
def pole_lab(tmp_path, request):
    origins = getattr(request, "param", dict.fromkeys(POLE_CAMERAS, "jetson-a"))
    cameras = tuple(origins)
    clock = SimpleNamespace(now=1800000000.0, monotonic=100.0)
    nodes = {}
    resources = {
        "jetson-a": {"cpu_percent": 55, "gpu_percent": 92, "memory_percent": 48},
        "jetson-b": {"cpu_percent": 45, "gpu_percent": 55, "memory_percent": 40},
        "jetson-c": {"cpu_percent": 20, "gpu_percent": 15, "memory_percent": 25},
        "jetson-d": {"cpu_percent": 35, "gpu_percent": 40, "memory_percent": 35},
    }
    obs_seq = {cam: 0 for cam in cameras}
    camera_load = {
        cam: {"frames": 20.0, "object_frames": 0.0, "elapsed": 2.0}
        for cam in cameras
    }
    for node_id in FLEET_NODES:
        services = {}
        for cam in cameras:
            services[cam] = {
                "camera_id": cam,
                "manifest_id": "pole-v1",
                "supervisor_boot_id": str(uuid.uuid4()),
                "observed_at": _utc(clock.now),
                "status": "stopped",
                "epoch": 0,
                "assignment_id": None,
                "session_id": None,
                "ready": False,
                "last_error": None,
                "backend": None,
                "models_verified": False,
                "activation": None,
            }
        nodes[node_id] = {
            "node_id": node_id,
            "boot_id": str(uuid.uuid4()),
            "simulation": False,
            "freshness": "online",
            "service_freshness": "online",
            "services_freshness": {cam: "online" for cam in cameras},
            "last_sequence": 1,
            "received_at": _utc(clock.now),
            "report": {
                "boot_id": None,
                "simulation": False,
                "sequence": 1,
                "sampled_at": _utc(clock.now),
                "resources": copy.deepcopy(resources[node_id]),
                "service": services[cameras[0]],
                "services": services,
            },
        }
        nodes[node_id]["report"]["boot_id"] = nodes[node_id]["boot_id"]

    registry = SimpleNamespace(list_nodes=lambda: copy.deepcopy(list(nodes.values())))
    local_store = EdgeOwnershipStore(
        tmp_path / "local-control", registry, clock=lambda: clock.now
    )
    gateway = Gateway()
    gateway.data.clear()
    part_store = PartitionedStore(
        gateway, "123", registry, clock=lambda: clock.now
    )
    assert part_store.initialize_empty(local_store.boot_id, local_store.started_at) == 2
    shared = SharedOwnerStore(part_store, local_store.boot_id, local_store)
    before = shared.automatic_mode()
    shared.automatic_mode(
        {
            "request_id": str(uuid.uuid4()),
            "enabled": True,
            "expected_revision": before["revision"],
            "controller_boot_id": shared.boot_id,
        }
    )

    def make_result(assignment, seq, *, kind="observation", activation=True):
        svc = nodes[assignment["node_id"]]["report"]["services"][assignment["camera_id"]]
        return {
            "kind": kind,
            "event": {
                "event_id": str(uuid.uuid4()),
                "camera_id": assignment["camera_id"],
                "frames_inferred": 20,
            },
            "edge": {
                "node_id": assignment["node_id"],
                "camera_id": assignment["camera_id"],
                "assignment_id": assignment["assignment_id"],
                "epoch": assignment["epoch"],
                "supervisor_boot_id": assignment["supervisor_boot_id"],
                "session_id": svc["session_id"],
                "activation_id": assignment["activation_id"] if activation else None,
                "event_sequence": seq,
                "captured_at": _utc(clock.now),
                "expires_at": _utc(clock.now + 60),
            },
        }

    def refresh(advance=0.0):
        clock.now += advance
        clock.monotonic += advance
        stamp = _utc(clock.now)
        for cam in cameras:
            obs_seq[cam] += 1
        for node_id, entry in nodes.items():
            entry["last_sequence"] += 1
            entry["received_at"] = stamp
            report = entry["report"]
            report["sequence"] = entry["last_sequence"]
            report["sampled_at"] = stamp
            report["resources"] = copy.deepcopy(resources[node_id])
            for cam, svc in report["services"].items():
                svc["observed_at"] = stamp
                if svc["status"] == "running":
                    load = camera_load[cam]
                    fps = load["frames"] / load["elapsed"]
                    svc["inference_fps"] = fps
                    svc["inference_observation"] = {
                        "sequence": obs_seq[cam],
                        "sampled_at": stamp,
                        "elapsed_seconds": load["elapsed"],
                        "frames": load["frames"],
                        "object_frames": load["object_frames"],
                    }

    # 카메라는 각 원소속에서 시작해야 다른 폴에 이미 작업이 있는 경우도 검증할 수 있다.
    for cam in cameras:
        svc = nodes[origins[cam]]["report"]["services"][cam]
        cand = shared.prepare(
            cam,
            {
                "request_id": str(uuid.uuid4()),
                "controller_boot_id": shared.boot_id,
                "node_id": origins[cam],
                "manifest_id": "pole-v1",
                "supervisor_boot_id": svc["supervisor_boot_id"],
                "expected_assignment_id": None,
                "expected_epoch": 0,
            },
        )
        svc.update(
            status="running",
            epoch=cand["epoch"],
            assignment_id=cand["assignment_id"],
            session_id=str(uuid.uuid4()),
            ready=True,
            backend="deepstream",
            models_verified=True,
            activation={"activation_id": cand["activation_id"], "sequence_floor": 1},
        )
        shared.receive(
            origins[cam], make_result(cand, 1, kind="observation", activation=False)
        )
        shared.activate(
            cand["assignment_id"],
            {
                "request_id": str(uuid.uuid4()),
                "controller_boot_id": shared.boot_id,
                "session_id": svc["session_id"],
                "activation_id": cand["activation_id"],
                "sequence_floor": 1,
            },
        )

    policy = {
        "camera_ids": list(cameras),
        "manifests": {n: "pole-v1" for n in FLEET_NODES},
        "overload_percent": {"cpu_percent": 85, "gpu_percent": 85, "memory_percent": 85},
        "available_percent": {"cpu_percent": 70, "gpu_percent": 70, "memory_percent": 75},
        "sustain_seconds": 6,
        "min_samples": 3,
        "max_report_age_seconds": 10,
        "cooldown_seconds": 30,
        "poll_seconds": 2,
        "handoff_timeout_seconds": 30,
    }

    env = SimpleNamespace(
        clock=clock,
        ledger_root=tmp_path,
        ledgers={},
        nodes=nodes,
        resources=resources,
        camera_load=camera_load,
        registry=registry,
        local_store=local_store,
        shared=shared,
        policy=policy,
        commands={},
        stops=[],
        created=[],
        make_result=make_result,
        refresh=refresh,
    )
    controller = {"reader": PolePeer(env), "control": PolePeer(env)}
    peer_nodes = {
        n: {
            "cameras": {
                cam: {"reader": PolePeer(env, n, cam), "control": PolePeer(env, n, cam)}
                for cam in cameras
            }
        }
        for n in FLEET_NODES
    }
    env.controller = controller
    env.peer_nodes = peer_nodes

    def make_auto(state_name="auto-a", *, local_node="jetson-a", completed_handoff=None, enable=True):
        task = EdgeAutoHandoff(
            tmp_path / state_name,
            controller,
            peer_nodes,
            env.policy,
            config_id="pole-abcd-config",
            clock=lambda: clock.now,
            monotonic=lambda: clock.monotonic,
            shared_mode=True,
            local_node_id=local_node,
            completed_handoff=completed_handoff,
        )
        if enable:
            task.control(task.root, "on")
        env.created.append(task)
        return task

    env.make_auto = make_auto
    refresh(2.0)
    try:
        yield env
    finally:
        for task in env.created:
            task.close()
        for ledger in env.ledgers.values():
            ledger.close()
        local_store.close()


@pytest.mark.parametrize(
    "culprit,best_peer",
    [
        ("camera_200", "jetson-c"),
        ("camera_100", "jetson-d"),
        ("camera_101", "jetson-b"),
        ("camera_102", "jetson-c"),
    ],
)
def test_pole_offloads_only_single_culprit_camera_to_least_loaded_peer(
    pole_lab, culprit, best_peer
):
    """4채널 중 유휴 3채널은 남기고 객체 검출이 몰린 원인 1채널만 가장 여유로운 피어로 자동 이동한다."""
    env = pole_lab
    for peer in ("jetson-b", "jetson-c", "jetson-d"):
        env.resources[peer] = {"cpu_percent": 45, "gpu_percent": 55, "memory_percent": 45}
    env.resources[best_peer] = {"cpu_percent": 12, "gpu_percent": 8, "memory_percent": 20}
    env.camera_load[culprit] = {"frames": 15.0, "object_frames": 18.0, "elapsed": 2.0}
    env.refresh(2.0)

    task = env.make_auto(f"auto-{culprit}-{best_peer}")
    assert task.step(Steps())["reason"] == "ownership_cooldown"
    env.refresh(31.0)
    assert task.step(Steps())["reason"] == "collecting_overload_samples"
    env.refresh(3.0)
    assert task.step(Steps())["reason"] == "collecting_overload_samples"
    env.refresh(3.0)
    outcome = task.step(Steps())
    assert outcome["status"] == "complete"

    assert task.decision["camera_id"] == culprit
    assert task.decision["target_node"] == best_peer
    assert sorted(task.decision["kept_cameras"]) == sorted(
        cam for cam in POLE_CAMERAS if cam != culprit
    )
    assert task.decision["culprit_ranking"][culprit]["object_fps"] == 9.0
    for cam in POLE_CAMERAS:
        owner = env.shared.camera(cam)["active"]["node_id"]
        if cam == culprit:
            assert owner == best_peer
        else:
            assert owner == "jetson-a"
            assert env.nodes["jetson-a"]["report"]["services"][cam]["status"] == "running"
    # 중지 명령도 원인 카메라 1대에 대해서만 1회 실행되어야 한다.
    assert [(node, cam) for node, cam, _ in env.stops] == [("jetson-a", culprit)]
    # 직후 재호출 시 폴 cooldown으로 들어가 나머지 3채널을 연쇄 대피시키지 않는다.
    env.refresh(2.0)
    assert task.step(Steps()) == {"status": "waiting", "reason": "cooldown"}


@pytest.mark.parametrize("pole_lab", [
    {f"{node[-1]}-{slot}": node for node in FLEET_NODES for slot in range(1, 5)}
], indirect=True)
@pytest.mark.parametrize(
    "home,peer", [(home, peer) for home in FLEET_NODES for peer in FLEET_NODES if home != peer]
)
def test_sixteen_channels_keep_other_assignments_during_offload_and_return(pole_lab, home, peer):
    """네 폴이 자기 채널을 처리 중일 때 부하에 따라 손님 채널 하나를 받고 원소속으로 돌려보낸다."""
    env = pole_lab
    origins = {cam: env.shared.camera(cam)["active"]["node_id"] for cam in env.policy["camera_ids"]}
    original = {cam: env.shared.camera(cam)["active"]["assignment_id"] for cam in origins}
    env.policy["failback"] = {"camera_origins": origins, "sustain_seconds": 6}
    # 입력을 대칭으로 맞춰 장비 이름과 무관하게 품질이 저하된 원소속 채널만 이동하는지 검사한다.
    channel = f"{home[-1]}-3"
    env.policy["minimum_inference_fps"] = 6.0
    for resources in env.resources.values():
        resources.update(cpu_percent=35, gpu_percent=35, memory_percent=35)
    env.resources[home]["gpu_percent"] = 94
    env.resources[peer].update(cpu_percent=8, gpu_percent=9, memory_percent=20)
    env.camera_load[channel].update(frames=8, object_frames=8)
    source = env.make_auto("busy", local_node=home)
    guest = env.make_auto("guest", local_node=peer)
    for task, expected in ((source, peer), (guest, home)):
        env.refresh(2)
        assert task.step(Steps())["reason"] == "ownership_cooldown"
        for seconds in (31, 3, 3):
            env.refresh(seconds)
            outcome = task.step(Steps())
        assert outcome["status"] == "complete" and task.decision["camera_id"] == channel
        assert env.shared.camera(channel)["active"]["node_id"] == expected
        for cam in original.keys() - {channel}:
            assert env.shared.camera(cam)["active"]["assignment_id"] == original[cam]
        env.resources[home]["gpu_percent"] = 30
        env.camera_load[channel].update(frames=20, object_frames=0)
    assert [(node, cam) for node, cam, _ in env.stops] == [(home, channel), (peer, channel)]


def test_object_fps_beats_shared_gpu_fps_dip_and_fps_breaks_ties(pole_lab):
    """공유 GPU 경합으로 유휴 채널 FPS가 조금 더 흔들려도 실제 객체 검출 채널(object_fps)을 원인으로 고른다."""
    env = pole_lab
    # camera_101은 빈 화면(object_frames=0)인데 공유 GPU 영향으로 14프레임(7.0 FPS),
    # camera_200은 다수 객체 검출(object_frames=16, 8.0 object_fps)이면서 15프레임(7.5 FPS)인 상황
    env.camera_load["camera_101"] = {"frames": 14.0, "object_frames": 0.0, "elapsed": 2.0}
    env.camera_load["camera_200"] = {"frames": 15.0, "object_frames": 16.0, "elapsed": 2.0}
    env.refresh(2.0)

    task = env.make_auto("auto-jitter")
    assert task.step(Steps())["reason"] == "ownership_cooldown"
    env.refresh(31.0)
    assert task.step(Steps())["reason"] == "collecting_overload_samples"
    env.refresh(3.0)
    assert task.step(Steps())["reason"] == "collecting_overload_samples"
    env.refresh(3.0)
    assert task.step(Steps())["status"] == "complete"
    assert task.decision["camera_id"] == "camera_200"
    assert task.decision["target_node"] == "jetson-c"


@pytest.mark.parametrize("partial", [False, True])
def test_pole_completed_recovery_directory_unlocks_restarted_pole(pole_lab, tmp_path, partial):
    """재기동 전 일부 채널(camera_200)이 피어(B)에 있었던 경우까지 포함해 복구 폴더 연결 시 다음 자동 인계를 허용한다."""
    env = pole_lab
    pre_move = EdgeHandoff(
        tmp_path / "pre-move-200",
        env.controller,
        env.peer_nodes,
        config_id="pole-abcd-config",
        clock=lambda: env.clock.now,
    )
    try:
        assert pre_move.run("camera_200", "jetson-b", "pole-v1", stop=Steps())["status"] == "complete"
    finally:
        pre_move.close()

    orch_dir = tmp_path / "orchestrator-recovery"
    orch_dir.mkdir(mode=0o700)

    for idx, cam in enumerate(POLE_CAMERAS, start=1):
        old = copy.deepcopy(env.shared.camera(cam)["active"])
        old_svc = env.nodes[old["node_id"]]["report"]["services"][cam]
        old_svc.update(status="stopped", ready=False)
        stopped_snapshot = copy.deepcopy(old_svc)
        for node_id in ("jetson-a", "jetson-b"):
            env.nodes[node_id]["report"]["services"][cam].update(
                supervisor_boot_id=str(uuid.uuid4()),
                status="stopped",
                assignment_id=None,
                epoch=0,
                session_id=None,
                ready=False,
                activation=None,
            )
        new_boot = env.nodes["jetson-a"]["report"]["services"][cam]["supervisor_boot_id"]

        class PoleRecovery(EdgeHandoff):
            def _advance(self, _old=old, _new_boot=new_boot):
                initial = self.state["controller_boot_id"] is None
                answer = super()._advance()
                if initial and not answer:
                    self.state.update(
                        assignment=None,
                        previous=_old,
                        recovery={"previous": _old, "new_boot_id": _new_boot},
                    )
                    self._save()
                return answer

            def _stop_execution(self, name, assignment, _old=old, _stopped=stopped_snapshot):
                if name == "stop_previous" and assignment == _old:
                    assert _stopped["status"] == "stopped" and self._matches(_stopped, _old)
                    return "stopped"
                return super()._stop_execution(name, assignment)

        rec = PoleRecovery(
            orch_dir / f"handoff-0{idx}",
            env.controller,
            env.peer_nodes,
            config_id="pole-abcd-config",
            clock=lambda: env.clock.now,
        )
        try:
            assert rec.run(cam, "jetson-a", "pole-v1", stop=Steps())["status"] == "complete"
        finally:
            rec.close()

    env.camera_load["camera_102"] = {"frames": 14.0, "object_frames": 18.0, "elapsed": 2.0}
    env.refresh(2.0)

    # 복구 증거 없이는 이전 세대 정지 미확인으로 차단되어야 한다.
    without_proof = env.make_auto("auto-no-proof")
    assert without_proof.step(Steps())["reason"] == "ownership_cooldown"
    env.refresh(31.0)
    assert without_proof.step(Steps())["reason"] == "previous_execution_not_stopped"

    # 완료된 오케스트레이터 복구 디렉터리를 연결하면 OFF/cooldown을 거친 뒤 원인 1채널만 정상 이동한다.
    proof = orch_dir
    chosen = "camera_102"
    if partial:
        # 미확인 102와 정상 FPS인 200의 객체 수가 많아도, 지속 저하된 101만 이동해야 한다.
        proof = [orch_dir / "handoff-02", orch_dir / "handoff-04"]
        chosen = "camera_101"
        env.policy["minimum_inference_fps"] = 6.0
        env.camera_load[chosen] = {"frames": 8.0, "object_frames": 1.0, "elapsed": 2.0}
        env.camera_load["camera_200"] = {"frames": 16.0, "object_frames": 20.0, "elapsed": 2.0}
        env.refresh(2.0)
    with_proof = env.make_auto("auto-with-proof", completed_handoff=proof, enable=False)
    assert with_proof.step(Steps())["status"] == "disabled"
    with_proof.control(with_proof.root, "on")
    assert with_proof.step(Steps())["reason"] == "ownership_cooldown"
    env.refresh(31.0)
    assert with_proof.step(Steps())["reason"] == "collecting_overload_samples"
    env.refresh(3.0)
    assert with_proof.step(Steps())["reason"] == "collecting_overload_samples"
    env.refresh(3.0)
    assert with_proof.step(Steps())["status"] == "complete"
    assert with_proof.decision["camera_id"] == chosen
    assert env.shared.camera(chosen)["active"]["node_id"] == "jetson-c"
    for kept in set(POLE_CAMERAS) - {chosen}:
        assert env.shared.camera(kept)["active"]["node_id"] == "jetson-a"


def test_pole_offload_then_automatic_failback_when_home_pole_recovers(pole_lab):
    """과부하 시 원인 1채널만 피어로 오프로딩하고, 홈 폴 여유 회복 후 피어 실행기가 원래 폴로 자동 복귀시킨다."""
    env = pole_lab
    env.policy["failback"] = {
        "camera_origins": dict.fromkeys(POLE_CAMERAS, "jetson-a"),
        "sustain_seconds": 6,
    }
    env.camera_load["camera_200"] = {"frames": 15.0, "object_frames": 18.0, "elapsed": 2.0}
    env.refresh(2.0)

    home_runner = env.make_auto("auto-home-a", local_node="jetson-a")
    guest_runner = env.make_auto("auto-guest-c", local_node="jetson-c")

    # 초기 상태: jetson-c는 담당 채널이 없으므로 not_local_owner 대기
    assert guest_runner.step(Steps()) == {"status": "waiting", "reason": "not_local_owner"}
    assert home_runner.step(Steps())["reason"] == "ownership_cooldown"
    env.refresh(31.0)
    assert home_runner.step(Steps())["reason"] == "collecting_overload_samples"
    env.refresh(3.0)
    assert home_runner.step(Steps())["reason"] == "collecting_overload_samples"
    env.refresh(3.0)
    assert home_runner.step(Steps())["status"] == "complete"
    assert env.shared.camera("camera_200")["active"]["node_id"] == "jetson-c"

    # 피어(jetson-c)가 새 게스트 채널을 받은 직후에는 ownership_cooldown을 거친다.
    assert guest_runner.step(Steps())["reason"] == "ownership_cooldown"
    env.refresh(31.0)

    # 홈 폴(jetson-a)이 아직 후보 가용 임계치(70%)를 넘으면(GPU 82%) 복귀하지 않고 대기한다.
    env.resources["jetson-a"]["gpu_percent"] = 82
    env.refresh(2.0)
    assert guest_runner.step(Steps()) == {"status": "waiting", "reason": "candidate_busy"}

    # 홈 폴 과부하가 해소되어 available_percent 이하(GPU 35%)로 안정되면 원래 홈 폴(jetson-a)로만 자동 복귀한다.
    env.resources["jetson-a"] = {"cpu_percent": 30, "gpu_percent": 35, "memory_percent": 38}
    env.resources["jetson-b"] = {"cpu_percent": 5, "gpu_percent": 2, "memory_percent": 10}
    env.camera_load["camera_200"] = {"frames": 20.0, "object_frames": 0.0, "elapsed": 2.0}
    env.refresh(2.0)
    assert guest_runner.step(Steps())["reason"] == "collecting_recovery_samples"
    env.refresh(3.0)
    assert guest_runner.step(Steps())["reason"] == "collecting_recovery_samples"
    env.refresh(3.0)
    owner = env.shared.camera("camera_200")["active"]
    ledger = env.ledgers[owner["assignment_id"]]
    stamp = ledger.capture(owner["session_id"])
    pending = dict(kind="event", edge=stamp["edge"],
                   event=dict(camera_id="camera_200", event_id=stamp["event_id"], type="person"))
    ledger.enqueue(pending)
    guest_runner.step(Steps(12))
    assert env.shared.camera("camera_200")["active"]["assignment_id"] == owner["assignment_id"]
    ack = env.shared.receive(owner["node_id"], pending)
    assert ack["decision"] == "accepted"
    ledger.confirm(ack)
    outcome = guest_runner.step(Steps())
    assert outcome["status"] == "complete"
    assert guest_runner.decision["camera_id"] == "camera_200"
    assert guest_runner.decision["target_node"] == "jetson-a"
    assert guest_runner.decision["reasons"] == ["preferred_node_recovered"]
    for cam in POLE_CAMERAS:
        assert env.shared.camera(cam)["active"]["node_id"] == "jetson-a"
    # 전체 왕복 동안 100, 101, 102는 단 한 번도 중지되지 않아야 한다.
    assert [(node, cam) for node, cam, _ in env.stops] == [
        ("jetson-a", "camera_200"),
        ("jetson-c", "camera_200"),
    ]


def test_guest_d_returns_to_restarted_a_only_after_proof_and_event_ack(pole_lab, monkeypatch):
    """분리된 세대에서 이전 A 실행 증거와 D 사건 영수증을 모두 확인한 뒤 자동 복귀한다."""
    env = pole_lab
    cam = "camera_100"
    env.policy["failback"] = {"camera_origins": dict.fromkeys(POLE_CAMERAS, "jetson-a"), "sustain_seconds": 6}
    env.resources["jetson-d"] = dict.fromkeys(env.resources["jetson-d"], 5)
    env.camera_load[cam] = {"frames": 15.0, "object_frames": 18.0, "elapsed": 2.0}
    prior = env.shared.camera(cam)["active"]
    home = env.make_auto(local_node="jetson-a")
    guest = env.make_auto("guest-d", local_node="jetson-d")
    for delay in (2, 31, 3, 3):
        env.refresh(delay)
        home.step(Steps())
    owner = env.shared.camera(cam)["active"]
    assert owner["node_id"] == "jetson-d" and owner["epoch"] == prior["epoch"] + 1

    env.resources["jetson-a"] = dict.fromkeys(env.resources["jetson-a"], 30)
    svc = env.nodes["jetson-a"]["report"]["services"][cam]
    svc.update(supervisor_boot_id=str(uuid.uuid4()), epoch=0, assignment_id=None, session_id=None,
               activation=None, ready=False, status="stopped")
    env.refresh(1)
    guest.step(Steps())
    env.refresh(31)
    assert guest.step(Steps())["reason"] == "previous_execution_not_stopped"

    peer = env.peer_nodes["jetson-a"]["cameras"][cam]["reader"]
    status_request = peer.request

    def read(method, path, payload=None):
        if method == "GET" and path == "/v1/node/retired-executions/" + prior["assignment_id"]:
            return 200, {"boot_id": svc["supervisor_boot_id"], "execution": prior}
        return status_request(method, path, payload)

    monkeypatch.setattr(peer, "request", read)
    for delay in (1, 3):
        env.refresh(delay)
        assert guest.step(Steps())["reason"] == "collecting_recovery_samples"
    ledger = env.ledgers[owner["assignment_id"]]
    stamp = ledger.capture(owner["session_id"])
    event = dict(kind="event", edge=stamp["edge"], event=dict(camera_id=cam, event_id=stamp["event_id"], type="person"))
    ledger.enqueue(event)
    env.refresh(3)
    guest.step(Steps(12))
    assert env.shared.camera(cam)["active"]["assignment_id"] == owner["assignment_id"]
    ack = env.shared.receive("jetson-d", event)
    assert ack["decision"] == "accepted" and ack["event_id"] == stamp["event_id"]
    ledger.confirm(ack)
    assert guest.step(Steps())["status"] == "complete"
    returned = env.shared.camera(cam)["active"]
    assert returned["node_id"] == "jetson-a" and returned["epoch"] == owner["epoch"] + 1
    assert returned["supervisor_boot_id"] == svc["supervisor_boot_id"]
    assert guest.decision["reasons"] == ["preferred_node_recovered"]


def test_pole_policy_validation_guards(pole_lab, tmp_path):
    base = copy.deepcopy(pole_lab.policy)
    both = dict(base, camera_id="camera_100")
    with pytest.raises(RegistryError, match="invalid_fields"):
        validate_policy(both)
    too_few = dict(base, camera_ids=["camera_100"])
    with pytest.raises(ValueError, match="2-16 distinct"):
        validate_policy(too_few)
    dup = dict(base, camera_ids=["camera_100", "camera_100"])
    with pytest.raises(ValueError, match="2-16 distinct"):
        validate_policy(dup)
    valid_preferred = dict(
        base, failback={"preferred_node": "jetson-a", "sustain_seconds": 10}
    )
    assert validate_policy(valid_preferred)["failback"]["preferred_node"] == "jetson-a"
    valid_origins = dict(
        base,
        failback={
            "camera_origins": dict.fromkeys(POLE_CAMERAS, "jetson-a"),
            "sustain_seconds": 10,
        },
    )
    assert validate_policy(valid_origins)["failback"]["sustain_seconds"] == 10
    bad_origins_missing = dict(
        base,
        failback={"camera_origins": {"camera_100": "jetson-a"}, "sustain_seconds": 10},
    )
    with pytest.raises(RegistryError, match="invalid_fields"):
        validate_policy(bad_origins_missing)
    bad_origins_node = dict(
        base,
        failback={
            "camera_origins": {**dict.fromkeys(POLE_CAMERAS, "jetson-a"), "camera_200": "unknown-node"},
            "sustain_seconds": 10,
        },
    )
    with pytest.raises(ValueError, match="camera_origins"):
        validate_policy(bad_origins_node)
    with pytest.raises(ValueError, match="local_node_id"):
        EdgeAutoHandoff(
            tmp_path / "missing-local",
            pole_lab.controller,
            pole_lab.peer_nodes,
            base,
            config_id="pole-abcd-config",
            local_node_id=None,
        )


def test_pole_sustained_slow_channel_keeps_window_across_peer_and_other_channel_jitter(pole_lab):
    """계속 6 FPS 미만인 채널이 유지되면 다른 채널의 FPS 경계 변동이나 유휴 피어 순위 변동으로 창을 초기화하지 않는다."""
    env = pole_lab
    env.policy["minimum_inference_fps"] = 6.0
    for peer in ("jetson-b", "jetson-c", "jetson-d"):
        env.resources[peer] = {"cpu_percent": 15, "gpu_percent": 0, "memory_percent": 20}
    env.resources["jetson-d"]["cpu_percent"] = 8
    # 1표본: camera_100, camera_101 둘 다 6 FPS 미만, 1순위 피어 jetson-d
    env.camera_load["camera_100"] = {"frames": 9.0, "object_frames": 10.0, "elapsed": 2.0}
    env.camera_load["camera_101"] = {"frames": 10.0, "object_frames": 20.0, "elapsed": 2.0}
    env.refresh(2.0)

    task = env.make_auto("auto-jitter-sustained")
    assert task.step(Steps())["reason"] == "ownership_cooldown"
    env.refresh(31.0)
    assert task.step(Steps())["reason"] == "collecting_overload_samples"

    # 2표본: camera_101이 6 FPS 이상으로 회복하고 유휴 피어 1순위가 jetson-b로 바뀌어도 camera_100 창 유지
    env.camera_load["camera_101"] = {"frames": 14.0, "object_frames": 20.0, "elapsed": 2.0}
    env.resources["jetson-d"]["cpu_percent"] = 14
    env.resources["jetson-b"]["cpu_percent"] = 6
    env.refresh(3.0)
    assert task.step(Steps())["reason"] == "collecting_overload_samples"

    # 3표본: camera_101이 다시 6 FPS 미만이고 유휴 피어 1순위가 jetson-c로 바뀌어도, 내내 저속이었던 camera_100이 선택됨
    env.camera_load["camera_101"] = {"frames": 10.0, "object_frames": 30.0, "elapsed": 2.0}
    env.resources["jetson-b"]["cpu_percent"] = 12
    env.resources["jetson-c"]["cpu_percent"] = 5
    env.refresh(3.0)
    outcome = task.step(Steps())
    assert outcome["status"] == "complete"
    assert task.decision["camera_id"] == "camera_100"
    assert task.decision["target_node"] == "jetson-c"


def test_pole_alternating_slow_channels_reset_window(pole_lab):
    """서로 다른 채널이 번갈아 6 FPS 미만으로 떨어지면 같은 채널 지속이 아니므로 창을 초기화한다."""
    env = pole_lab
    env.policy["minimum_inference_fps"] = 6.0
    env.camera_load["camera_100"] = {"frames": 9.0, "object_frames": 10.0, "elapsed": 2.0}
    env.refresh(2.0)

    task = env.make_auto("auto-alternating-slow")
    assert task.step(Steps())["reason"] == "ownership_cooldown"
    env.refresh(31.0)
    assert task.step(Steps())["reason"] == "collecting_overload_samples"

    # camera_100 회복, 대신 camera_101이 저하 → 교집합 소멸로 창 초기화
    env.camera_load["camera_100"] = {"frames": 16.0, "object_frames": 0.0, "elapsed": 2.0}
    env.camera_load["camera_101"] = {"frames": 9.0, "object_frames": 10.0, "elapsed": 2.0}
    env.refresh(3.0)
    assert task.step(Steps())["reason"] == "collecting_overload_samples"

    # t+6초라도 camera_101 기준으로는 3초·2표본뿐이므로 이동하면 안 된다.
    env.refresh(3.0)
    assert task.step(Steps())["reason"] == "collecting_overload_samples"
    assert env.shared.camera("camera_101")["active"]["node_id"] == "jetson-a"


def test_guest_pole_failback_continues_even_when_guest_gpu_exceeds_overload_at_healthy_fps(pole_lab):
    """게스트 채널을 임시 보유한 피어는 GPU가 과부하 임계 이상이어도 FPS가 정상이면 복귀 창을 초기화하지 않고 원소속으로 되돌린다."""
    env = pole_lab
    env.policy["minimum_inference_fps"] = 6.0
    env.policy["failback"] = {
        "camera_origins": dict.fromkeys(POLE_CAMERAS, "jetson-a"),
        "sustain_seconds": 6,
    }
    for peer in ("jetson-b", "jetson-c", "jetson-d"):
        env.resources[peer] = {"cpu_percent": 15, "gpu_percent": 10, "memory_percent": 20}

    # 1) 홈 노드(jetson-a)가 자기 채널만 가진 상태에서 GPU>=과부하이고 FPS>=6.0이면 기존처럼 source_quality_healthy를 유지한다.
    env.resources["jetson-a"] = {"cpu_percent": 30, "gpu_percent": 95, "memory_percent": 40}
    for cam in POLE_CAMERAS:
        env.camera_load[cam] = {"frames": 16.0, "object_frames": 4.0, "elapsed": 2.0}
    env.refresh(2.0)
    task_a = env.make_auto("auto-home-healthy", local_node="jetson-a")
    assert task_a.step(Steps())["reason"] == "ownership_cooldown"
    env.refresh(31.0)
    assert task_a.step(Steps())["reason"] == "source_quality_healthy"

    # 2) camera_100 저속 과부하로 jetson-c로 오프로딩한다.
    env.resources["jetson-c"] = {"cpu_percent": 10, "gpu_percent": 5, "memory_percent": 18}
    env.camera_load["camera_100"] = {"frames": 9.0, "object_frames": 16.0, "elapsed": 2.0}
    env.refresh(2.0)
    assert task_a.step(Steps())["reason"] == "collecting_overload_samples"
    env.refresh(3.0)
    assert task_a.step(Steps())["reason"] == "collecting_overload_samples"
    env.refresh(3.0)
    assert task_a.step(Steps())["status"] == "complete"
    assert env.shared.camera("camera_100")["active"]["node_id"] == "jetson-c"

    # 3) 홈 노드(jetson-a)가 회복된 뒤 게스트 노드(jetson-c)의 GPU가 95~99%를 찍더라도 FPS>=6.0이면
    #    source_quality_healthy로 복귀 창을 깨지 않고 jetson-a로 자동 복귀해야 한다.
    env.resources["jetson-a"] = {"cpu_percent": 18, "gpu_percent": 12, "memory_percent": 25}
    env.resources["jetson-c"] = {"cpu_percent": 32, "gpu_percent": 99, "memory_percent": 30}
    env.camera_load["camera_100"] = {"frames": 17.0, "object_frames": 6.0, "elapsed": 2.0}
    env.refresh(2.0)

    task_c = env.make_auto("auto-guest-high-gpu-failback", local_node="jetson-c")
    assert task_c.step(Steps())["reason"] == "ownership_cooldown"
    env.refresh(31.0)
    assert task_c.step(Steps())["reason"] == "collecting_recovery_samples"
    env.resources["jetson-c"]["gpu_percent"] = 88
    env.refresh(3.0)
    assert task_c.step(Steps())["reason"] == "collecting_recovery_samples"
    env.resources["jetson-c"]["gpu_percent"] = 98
    env.refresh(3.0)
    outcome = task_c.step(Steps())
    assert outcome["status"] == "complete"
    assert env.shared.camera("camera_100")["active"]["node_id"] == "jetson-a"
