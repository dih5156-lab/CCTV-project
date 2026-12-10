"""신선한 자원의 과부하·명시된 회복 조건이 지속될 때 기존 인계 실행기를 호출한다."""

from __future__ import annotations

import fcntl
import hashlib
import http.client
import json
import math
import os
import sqlite3
import stat
import time
import uuid
from contextlib import closing
from pathlib import Path

from src.services.edge_handoff import EdgeHandoff
from src.services.edge_orchestrator import (
    RegistryError,
    _fields,
    _identifier,
    _number,
    _sample_time,
    observed_camera_service,
)
from src.services.edge_ownership import _encode
from src.services.edge_service import _private_json

_APPLICATION_ID = 1162102610
_RESOURCES = {"cpu_percent", "gpu_percent", "memory_percent"}
_TERMINAL = {"complete", "rolled_back", "failed", "aborted", "superseded"}


def validate_policy(policy):
    """운영 기본값 없이 명시한 2~4개 노드 및 단일 카메라 또는 다채널 폴(`camera_ids`) 시험 정책만 받는다."""
    pole_mode = isinstance(policy, dict) and "camera_ids" in policy
    camera_field = "camera_ids" if pole_mode else "camera_id"
    optional = {"failback", "minimum_inference_fps"}
    _fields(
        policy,
        {
            camera_field,
            "manifests",
            "overload_percent",
            "available_percent",
            "sustain_seconds",
            "min_samples",
            "max_report_age_seconds",
            "cooldown_seconds",
            "poll_seconds",
            "handoff_timeout_seconds",
        } | (set(policy) & optional if isinstance(policy, dict) else set()),
    )
    if pole_mode:
        # 스마트폴 과부하 시 4채널 전체 대피 대신 원인 채널 1개만 선별 오프로딩하기 위한 폴 카메라 집합.
        camera_ids = policy["camera_ids"]
        if (
            not isinstance(camera_ids, list)
            or not 2 <= len(camera_ids) <= 16
            or len(set(camera_ids)) != len(camera_ids)
        ):
            raise ValueError("camera_ids requires 2-16 distinct cameras")
        for cam in camera_ids:
            _identifier(cam)
    else:
        _identifier(policy["camera_id"])
    if "minimum_inference_fps" in policy:
        _number(policy["minimum_inference_fps"], 10000)
        if policy["minimum_inference_fps"] <= 0:
            raise ValueError("minimum inference FPS must be positive")
    manifests = policy["manifests"]
    if not isinstance(manifests, dict) or not 2 <= len(manifests) <= 4:
        raise ValueError("two to four node manifests are required")
    for node, manifest in manifests.items():
        _identifier(node)
        _identifier(manifest)
    if "failback" in policy:
        recovery = policy["failback"]
        if pole_mode and isinstance(recovery, dict) and "camera_origins" in recovery:
            # 다채널 폴 복귀 시 카메라별 원소속 폴(camera_origins)을 명시해 게스트 채널만 원래 폴로 복귀시킨다.
            _fields(recovery, {"camera_origins", "sustain_seconds"})
            origins = recovery["camera_origins"]
            _fields(origins, set(policy["camera_ids"]))
            for origin_node in origins.values():
                _identifier(origin_node)
                if origin_node not in manifests:
                    raise ValueError("failback camera_origins requires configured nodes")
            _number(recovery["sustain_seconds"], 600)
            if recovery["sustain_seconds"] <= 0:
                raise ValueError("failback requires a positive recovery duration")
        else:
            _fields(recovery, {"preferred_node", "sustain_seconds"})
            _identifier(recovery["preferred_node"])
            _number(recovery["sustain_seconds"], 600)
            if recovery["preferred_node"] not in manifests or recovery["sustain_seconds"] <= 0:
                raise ValueError("failback requires a configured node and positive recovery duration")
    for field in ("overload_percent", "available_percent"):
        _fields(policy[field], _RESOURCES)
        for value in policy[field].values():
            _number(value, 100)
    if any(
        policy["available_percent"][key] >= policy["overload_percent"][key]
        for key in _RESOURCES
    ):
        raise ValueError(
            "available resource thresholds must be below overload thresholds"
        )
    for key, maximum in {
        "sustain_seconds": 600,
        "max_report_age_seconds": 30,
        "cooldown_seconds": 3600,
        "poll_seconds": 10,
        "handoff_timeout_seconds": 600,
    }.items():
        _number(policy[key], maximum)
        if policy[key] <= 0:
            raise ValueError("policy durations must be positive")
    if type(policy["min_samples"]) is not int or not 2 <= policy["min_samples"] <= 100:
        raise ValueError("min_samples must be within [2,100]")
    if policy["poll_seconds"] > policy["max_report_age_seconds"]:
        raise ValueError("poll interval exceeds report freshness")
    return json.loads(_encode(policy))


class EdgeAutoHandoff:
    """결정을 영속 보존하며 명시된 복귀 정책에서만 회복 후 원래 노드로 돌아간다."""

    @staticmethod
    def _mode(db):
        row = db.execute("SELECT enabled, revision FROM automatic_mode WHERE id=1").fetchone()
        if row is None or row[0] not in (0, 1) or type(row[1]) is not int or row[1] < 1:
            raise ValueError("invalid automatic mode")
        return bool(row[0]), row[1]

    @classmethod
    def control(cls, state_dir, action="status"):
        """실행기의 잠금을 뺏지 않고 같은 로컬 DB의 요청 모드만 바꾼다."""
        if action not in {"on", "off", "status"}:
            raise ValueError("invalid automatic mode command")
        root = Path(state_dir)
        info = root.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("automatic state directory must be owner-only")
        path = root / "decisions.sqlite3"
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid():
            raise ValueError("automatic database must be an owned regular file")
        mode = "ro" if action == "status" else "rw"
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=" + mode, uri=True, timeout=2)) as db:
            if db.execute("PRAGMA application_id").fetchone()[0] != _APPLICATION_ID:
                raise ValueError("not an automatic handoff database")
            with db:
                db.execute("BEGIN" if action == "status" else "BEGIN IMMEDIATE")
                enabled, revision = cls._mode(db)
                if action != "status" and enabled != (action == "on"):
                    enabled, revision = action == "on", revision + 1
                    db.execute("UPDATE automatic_mode SET enabled=?, revision=? WHERE id=1", (enabled, revision))
                row = db.execute("SELECT body FROM decisions ORDER BY rowid DESC LIMIT 1").fetchone()
                decision = json.loads(row[0]) if row else None
                phase = decision["status"] if decision else None
        transition = "enabled" if enabled else "disabled"
        if phase == "reconcile_required":
            transition = "manual_review_required"
        elif not enabled and phase and phase not in _TERMINAL:
            transition = "draining"
        return {"requested_mode": "on" if enabled else "off", "revision": revision,
                "transition": transition, "decision_status": phase,
                "scope": "this local state-dir only; not fleet-wide", "runner_liveness": "not_checked"}

    @classmethod
    def from_file(cls, config, policy, state_dir, *, local_node_id=None, completed_handoff=None):
        controller, nodes, config_id = EdgeHandoff.read_config(config)
        return cls(
            state_dir, controller, nodes, _private_json(policy), config_id=config_id,
            local_node_id=local_node_id, completed_handoff=completed_handoff,
        )

    def __init__(
        self,
        state_dir,
        controller,
        nodes,
        policy,
        *,
        config_id,
        clock=time.time,
        monotonic=time.monotonic,
        shared_mode=True,
        local_node_id=None,
        completed_handoff=None,
    ):
        self.policy = validate_policy(policy)
        self.pole_mode = "camera_ids" in self.policy
        if set(nodes) != set(self.policy["manifests"]):
            raise ValueError("policy and handoff nodes must match")
        if self.pole_mode and local_node_id is None:
            raise ValueError("pole camera_ids policy requires local_node_id")
        if local_node_id is not None:
            _identifier(local_node_id)
            if local_node_id not in nodes:
                raise ValueError("local node must be in configured peers")
        self.completed_handoff = None
        self.completed_handoffs = {}
        # 장애 노드 대피 완료 증거(previous_stop=node_down)를 카메라별로 보관해 재기동된 원소속 복귀를 허용한다.
        self.completed_evacuations = {}
        if completed_handoff is not None:
            if self.pole_mode:
                # 폴 재시작 복구 시 개별 복구 폴더 목록이나 상위 오케스트레이터 폴더(handoff-*)를 카메라별로 연결한다.
                if isinstance(completed_handoff, (list, tuple)):
                    rec_dirs = [Path(p) for p in completed_handoff]
                else:
                    base = Path(completed_handoff)
                    rec_dirs = (
                        [base]
                        if (base / "handoff.sqlite3").exists()
                        else sorted(p.parent for p in base.glob("handoff-*/handoff.sqlite3"))
                    )
                if not rec_dirs:
                    raise ValueError("completed pole recovery directories required")
                allowed_cameras = set(self.policy["camera_ids"])
                for rec_dir in rec_dirs:
                    recovery = EdgeHandoff.read_completed_recovery(rec_dir)
                    active = recovery["active"]
                    cam = active["camera_id"]
                    if (
                        active["node_id"] != local_node_id
                        or cam not in allowed_cameras
                        or cam in self.completed_handoffs
                        or active["manifest_id"] != self.policy["manifests"][local_node_id]
                    ):
                        raise ValueError("completed recovery must match local node and pole camera policy")
                    self.completed_handoffs[cam] = recovery
            else:
                recovery = EdgeHandoff.read_completed_recovery(completed_handoff)
                active = recovery["active"]
                if (local_node_id is None or active["node_id"] != local_node_id
                        or active["camera_id"] != self.policy["camera_id"]
                        or active["manifest_id"] != self.policy["manifests"][local_node_id]):
                    raise ValueError("completed recovery must match local node and camera policy")
                self.completed_handoff = recovery
                self.completed_handoffs[active["camera_id"]] = recovery
        self.local_node_id = local_node_id
        self.observed_local_owner = None
        self.ownership_cooldown_until = 0
        self.observed_local_owners = {}
        self.ownership_cooldown_until_by_camera = {}
        self.controller, self.nodes = controller, nodes
        self.shared_mode = shared_mode
        self.shared_revision = None
        self.clock, self.monotonic = clock, monotonic
        identity = {"peers": config_id, "policy": self.policy, "shared_mode": shared_mode}
        # 구형 journal은 유지하되 분산 실행 journal을 다른 장비에서 재사용하지 않는다.
        if local_node_id is not None:
            identity["local_node_id"] = local_node_id
        if self.completed_handoff is not None:
            identity["completed_handoff"] = self.completed_handoff
        elif self.completed_handoffs:
            identity["completed_handoffs"] = self.completed_handoffs
        self.config_id = hashlib.sha256(_encode(identity).encode()).hexdigest()
        self.root = Path(state_dir)
        self.db = self.lock_fd = None
        self.storage_failed = False
        self.window = None
        self.mode_revision = None
        self.cooldown_until = 0
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = self.root.lstat()
        if (
            not stat.S_ISDIR(info.st_mode)
            or info.st_uid != os.getuid()
            or info.st_mode & 0o077
        ):
            raise ValueError("automatic state directory must be owner-only")
        try:
            self.lock_fd = os.open(
                self.root / "auto.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600
            )
            info = os.fstat(self.lock_fd)
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_uid != os.getuid()
                or info.st_mode & 0o077
            ):
                raise ValueError("automatic lock must be owner-only")
            fcntl.flock(self.lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            path = self.root / "decisions.sqlite3"
            if path.is_symlink():
                raise ValueError("automatic database cannot be a symlink")
            if path.exists():
                with closing(
                    sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
                ) as check:
                    if (
                        check.execute("PRAGMA application_id").fetchone()[0]
                        != _APPLICATION_ID
                    ):
                        raise ValueError("not an automatic handoff database")
            self.db = sqlite3.connect(path, timeout=2)
            self.db.executescript(f"""
                PRAGMA application_id={_APPLICATION_ID};
                CREATE TABLE IF NOT EXISTS settings (id INTEGER PRIMARY KEY CHECK(id=1), config_id TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS decisions (id TEXT PRIMARY KEY, body TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS automatic_mode (
                    id INTEGER PRIMARY KEY CHECK(id=1),
                    enabled INTEGER NOT NULL CHECK(enabled IN (0,1)),
                    revision INTEGER NOT NULL CHECK(revision > 0)
                );
                INSERT OR IGNORE INTO automatic_mode VALUES(1,0,1);
            """)
            row = self.db.execute(
                "SELECT config_id FROM settings WHERE id=1"
            ).fetchone()
            if row and row[0] != self.config_id:
                raise ValueError("automatic journal belongs to another configuration")
            with self.db:
                self.db.execute(
                    "INSERT OR IGNORE INTO settings VALUES(1,?)", (self.config_id,)
                )
            row = self.db.execute(
                "SELECT body FROM decisions ORDER BY rowid DESC LIMIT 1"
            ).fetchone()
            self.decision = json.loads(row[0]) if row else None
            if self.decision and self.decision["status"] in _TERMINAL:
                # 재시작/벽시계 변경으로 대기 시간을 건너뛰지 않는다.
                self.cooldown_until = self.monotonic() + self.policy["cooldown_seconds"]
        except BaseException:
            self.close()
            raise

    def _save(self, expected_mode_revision=None):
        if self.storage_failed:
            raise RuntimeError(
                "automatic journal must be reopened after storage failure"
            )
        try:
            with self.db:
                # OFF 확정과 새 결정을 직렬화해 판단 중의 모드 변경도 놓치지 않는다.
                self.db.execute("BEGIN IMMEDIATE")
                if expected_mode_revision is not None and self._mode(self.db) != (True, expected_mode_revision):
                    return False
                self.db.execute(
                    "INSERT OR REPLACE INTO decisions VALUES(?,?)",
                    (self.decision["decision_id"], _encode(self.decision)),
                )
            return True
        except sqlite3.Error:
            self.storage_failed = True
            raise

    def _read(self, path):
        code, body = self.controller["reader"].request("GET", path)
        if not isinstance(body, dict):
            raise ValueError("invalid automatic observation")
        if code != 200:
            raise RegistryError(code, _identifier(body.get("error", "request_failed")))
        return body

    def _fresh(self, node, now, camera_id=None):
        report = node.get("report") or {}
        target_camera = self.policy["camera_id"] if camera_id is None else camera_id
        try:
            service = observed_camera_service(node, target_camera)
        except RegistryError:
            return False
        if (
            node.get("simulation") is not False
            or report.get("simulation") is not False
            or node.get("freshness") != "online"
            or not isinstance(node.get("boot_id"), str)
            or report.get("boot_id") != node["boot_id"]
            or type(node.get("last_sequence")) is not int
            or node["last_sequence"] < 1
            or report.get("sequence") != node["last_sequence"]
        ):
            return False
        try:
            return all(
                -5 <= now - _sample_time(value) <= self.policy["max_report_age_seconds"]
                for value in (
                    node.get("received_at"),
                    report.get("sampled_at"),
                    service.get("observed_at"),
                )
            )
        except RegistryError:
            return False

    def _restarted_previous_stopped(self, service, previous):
        """새 감독자의 빈 상태와 인증된 이전 작업자 종료 근거가 같은 세대인지 확인한다."""
        boot = service.get("supervisor_boot_id")
        if (not boot or boot == previous.get("supervisor_boot_id")
                or service.get("camera_id") != previous["camera_id"] or service.get("manifest_id") != previous["manifest_id"]
                or service.get("status") != "stopped" or service.get("ready") is not False
                or service.get("session_id") is not None or service.get("assignment_id") is not None
                or service.get("epoch") != 0):
            return False
        peer = self.nodes[previous["node_id"]]
        if "cameras" in peer:
            peer = peer["cameras"].get(previous["camera_id"])
        if not peer:
            return False
        try:
            code, proof = peer["reader"].request("GET", "/v1/node/retired-executions/" + previous["assignment_id"])
        except (OSError, ValueError, http.client.HTTPException, RegistryError):
            return False
        if code != 200 or not isinstance(proof, dict) or proof.get("boot_id") != boot:
            return False
        execution = proof.get("execution")
        fields = ("node_id", "camera_id", "supervisor_boot_id", "assignment_id", "epoch")
        return (isinstance(execution, dict) and bool(execution.get("session_id")) and bool(execution.get("activation_id"))
                and all(execution.get(key) == previous[key] for key in fields))

    def _wait(self, reason):
        self.window = None
        return None, reason

    def _quality(self, service, now):
        """조회 시각 대신 실제 주 모델 출력 표본의 신선도와 속도·객체 검출 부하를 확인한다."""
        sample = service.get("inference_observation")
        if not isinstance(sample, dict):
            return None
        try:
            sequence, frames, elapsed = sample["sequence"], sample["frames"], sample["elapsed_seconds"]
            object_frames = sample.get("object_frames", 0.0)
            if (
                type(sequence) is not int or not 0 < sequence < 2**63
                or type(frames) not in (int, float) or not math.isfinite(frames) or frames < 0
                or type(object_frames) not in (int, float) or not math.isfinite(object_frames) or object_frames < 0
                or type(elapsed) not in (int, float) or not math.isfinite(elapsed)
                or not 0 < elapsed <= self.policy["max_report_age_seconds"]
                or not -5 <= now - _sample_time(sample["sampled_at"]) <= self.policy["max_report_age_seconds"]
            ):
                return None
            fps = frames / elapsed
            object_fps = object_frames / elapsed
            if not math.isfinite(fps) or fps > 10000 or not math.isfinite(object_fps) or object_fps > 10000:
                return None
            return dict(sample, fps=fps, object_fps=object_fps)
        except (KeyError, RegistryError):
            return None

    def _candidate(self, current, entries):
        owner = current.get("active")
        if (
            not owner
            or not current.get("accepting_results")
            or current.get("pending") is not None
        ):
            return self._wait("owner_not_active")
        names = self.policy["manifests"]
        if (
            owner["node_id"] not in names
            or owner["camera_id"] != self.policy["camera_id"]
        ):
            return self._wait("owner_not_configured")
        by_id = {entry["node_id"]: entry for entry in entries}
        source = owner["node_id"]
        if self.local_node_id is not None:
            if source != self.local_node_id:
                self.observed_local_owner = None
                return self._wait("not_local_owner")
            identity = (current["controller_boot_id"], owner["assignment_id"], owner["epoch"])
            if identity != self.observed_local_owner:
                # 새 담당/재시작은 로컬 단조 시계로 대기해 다른 실행기의 cooldown 우회를 막는다.
                self.observed_local_owner = identity
                self.ownership_cooldown_until = self.monotonic() + self.policy["cooldown_seconds"]
            if self.monotonic() < self.ownership_cooldown_until:
                return self._wait("ownership_cooldown")
        now = self.clock()
        minimum_fps = self.policy.get("minimum_inference_fps")
        quality = {}

        def usable(name):
            if name not in by_id:
                return "node_missing"
            if not self._fresh(by_id[name], now):
                return "report_not_fresh"
            peer = self.nodes[name]
            if "cameras" in peer and self.policy["camera_id"] not in peer["cameras"]:
                return "candidate_unavailable"
            service = observed_camera_service(by_id[name], self.policy["camera_id"])
            if (
                service.get("camera_id") != self.policy["camera_id"]
                or service.get("manifest_id") != names[name]
                or service.get("status") not in {"stopped", "running"}
            ):
                return "candidate_unavailable"
            resources = by_id[name]["report"].get("resources") or {}
            if any(
                type(resources.get(key)) not in (int, float)
                or not 0 <= resources[key] <= 100
                for key in _RESOURCES
            ):
                return "resources_missing"
            if name != source and any(
                resources[key] > self.policy["available_percent"][key]
                for key in _RESOURCES
            ):
                return "candidate_busy"
            if minimum_fps is not None and name != source:
                report = by_id[name]["report"]
                services = report.get("services", {self.policy["camera_id"]: report.get("service")})
                for camera, other in services.items():
                    if not isinstance(other, dict) or other.get("status") not in {"running", "stopped"}:
                        return "candidate_quality_unknown"
                    try:
                        observed_camera_service(by_id[name], camera)
                        if not -5 <= now - _sample_time(other.get("observed_at")) <= self.policy["max_report_age_seconds"]:
                            return "candidate_quality_unknown"
                    except RegistryError:
                        return "candidate_quality_unknown"
                    # 오래된 정지 표본은 현재 채널이 비어 있다는 근거가 아니다.
                    if other["status"] == "stopped":
                        continue
                    sample = self._quality(other, now)
                    if (
                        sample is None or other.get("ready") is not True
                        or other.get("last_error") is not None
                        or other.get("manifest_id") != names[name]
                    ):
                        return "candidate_quality_unknown"
                    if sample["fps"] < minimum_fps:
                        return "candidate_quality_low"
                    quality[(name, camera)] = (other, sample)
            return None

        reason = usable(source)
        if reason:
            return self._wait(reason)
        source_service = observed_camera_service(by_id[source], self.policy["camera_id"])
        if (
            not EdgeHandoff._matches(source_service, owner)
            or source_service.get("session_id") != owner["session_id"]
            or (source_service.get("activation") or {}).get("activation_id")
            != owner["activation_id"]
            or source_service.get("status") != "running"
            or source_service.get("backend") != "deepstream"
            or source_service.get("models_verified") is not True
        ):
            return self._wait("owner_execution_changed")
        if minimum_fps is not None:
            sample = self._quality(source_service, now)
            if sample is None:
                return self._wait("source_quality_unknown")
            quality[(source, self.policy["camera_id"])] = (source_service, sample)
        if self.local_node_id is not None and owner.get("expected_id"):
            # cooldown은 이전 실행의 정지 증거가 아니다. 다른 담당의 미완료 회수를 앞지르지 않는다.
            previous = current.get("previous_assignment")
            if not previous or previous.get("assignment_id") != owner["expected_id"]:
                return self._wait("previous_execution_unknown")
            node = by_id.get(previous["node_id"])
            if node is None or not self._fresh(node, now):
                return self._wait("previous_execution_unknown")
            service = observed_camera_service(node, self.policy["camera_id"])
            stopped = EdgeHandoff._matches(service, previous) and service.get("status") == "stopped"
            # 같은 감독자는 새 배정을 시작하기 전에 기존 자식을 회수한다. boot 변경은 추정하지 않는다.
            replaced_here = (
                previous["node_id"] == source
                and previous["supervisor_boot_id"] == owner["supervisor_boot_id"]
                and previous["camera_id"] == owner["camera_id"]
            )
            # 재시작 이전의 정지는 완료된 복구 연결이 현재 양쪽 배정과 같을 때만 재사용한다.
            recovery = self.completed_handoff
            recovered_here = recovery is not None and (
                recovery["controller_boot_id"] == current["controller_boot_id"]
                and source == self.local_node_id == recovery["active"]["node_id"]
                and all(previous.get(key) == value for key, value in recovery["previous"].items())
                and all(owner.get(key) == value for key, value in recovery["active"].items())
            )
            evac = self.completed_evacuations.get(self.policy["camera_id"])
            # 장애 대피 완료 증거가 있고, 재기동된 이전 노드가 새 boot에서 정지 상태(후보 abort 후 직전 assignment_id 유지 포함)를 신선하게 보고할 때만 복귀를 허용한다.
            evacuated_here = (
                evac is not None
                and evac["controller_boot_id"] == current["controller_boot_id"]
                and source == self.local_node_id == evac["active"]["node_id"]
                and all(previous.get(key) == value for key, value in evac["previous"].items())
                and all(owner.get(key) == value for key, value in evac["active"].items())
                and service.get("status") == "stopped"
                and service.get("ready") is not True
                and service.get("session_id") is None
                and service.get("assignment_id") != previous["assignment_id"]
                and service.get("supervisor_boot_id") != previous["supervisor_boot_id"]
            )
            if not (stopped or replaced_here or recovered_here or evacuated_here
                    or self._restarted_previous_stopped(service, previous)):
                return self._wait("previous_execution_not_stopped")
        rejected = {name: usable(name) for name in sorted(names) if name != source}
        candidates = [name for name, reason in rejected.items() if reason is None]
        if not candidates:
            return self._wait(next(iter(rejected.values())))
        source_resources = by_id[source]["report"]["resources"]
        signals = {
            key for key in _RESOURCES
            if source_resources[key] >= self.policy["overload_percent"][key]
        }
        had_resource_pressure = bool(signals)
        if signals and minimum_fps is not None:
            if quality[(source, self.policy["camera_id"])][1]["fps"] >= minimum_fps:
                # 추론 FPS가 기준 이상이면 과부하 오프로딩은 생략하되, 게스트 노드인 경우 원소속 복귀 판단으로 이어간다.
                signals = set()
            # FPS 저하만으로 네트워크 문제를 과부하로 단정하지 않는다. 자원 압력도 함께 지속돼야 한다.
        elif minimum_fps is not None and "failback" not in self.policy:
            return self._wait("no_resource_pressure")
        sustain_seconds = self.policy["sustain_seconds"]
        collecting_reason, confirmed_reason = "collecting_overload_samples", "overload_confirmed"
        if not signals:
            recovery = self.policy.get("failback")
            if not recovery or source == recovery["preferred_node"]:
                if had_resource_pressure and minimum_fps is not None:
                    return self._wait("source_quality_healthy")
                return self._wait("below_threshold")
            target = recovery["preferred_node"]
            if target not in candidates:
                return self._wait(rejected[target])
            signals = {"preferred_node_recovered"}
            sustain_seconds = recovery["sustain_seconds"]
            collecting_reason, confirmed_reason = "collecting_recovery_samples", "recovery_confirmed"
        else:
            # 가장 높은 사용률, 합계, 노드 ID 순으로 고른다. 예측 처리량/예약 용량은 아니다.
            def rank(name):
                values = [by_id[name]["report"]["resources"][key] for key in sorted(_RESOURCES)]
                return max(values), sum(values), name
            target = min(candidates, key=rank)
        # 탈락 노드의 단절은 선택된 두 노드의 신선도·지속 관측을 막지 않는다.
        names = (source, target)
        services = {
            name: observed_camera_service(by_id[name], self.policy["camera_id"])
            for name in names
        }
        resources = {name: by_id[name]["report"]["resources"] for name in names}
        expected = {
            "controller_boot_id": current["controller_boot_id"],
            "assignment_id": owner["assignment_id"],
            "epoch": owner["epoch"],
        }
        identity = (
            expected,
            tuple(
                (
                    name,
                    by_id[name]["boot_id"],
                    services[name]["supervisor_boot_id"],
                    services[name].get("session_id"),
                )
                for name in sorted(names)
            ),
        )
        sequences = tuple(by_id[name]["last_sequence"] for name in sorted(names))
        selected_quality = {
            key: value for key, value in quality.items() if key[0] in names
        }
        if minimum_fps is not None:
            # 보고기가 같은 감독자 표본을 재전송해도 지속 표본 수를 늘리지 않는다.
            identity += (tuple(
                (key, service.get("supervisor_boot_id"), service.get("session_id"))
                for key, (service, _) in sorted(selected_quality.items())
            ),)
            sequences += tuple(
                sample["sequence"] for _, (_, sample) in sorted(selected_quality.items())
            )
        tick = self.monotonic()
        if (
            self.window is None
            or self.window["identity"] != identity
            or tick - self.window["last_checked"]
            > self.policy["max_report_age_seconds"]
        ):
            self.window = {"identity": identity, "sequences": None, "metrics": {}}
        self.window["last_checked"] = tick
        for key in set(self.window["metrics"]) - signals:
            self.window["metrics"].pop(key, None)
        previous = self.window["sequences"]
        if minimum_fps is not None and previous is not None and any(
            new < old for new, old in zip(sequences, previous)
        ):
            return self._wait("observation_regressed")
        if previous is not None and any(
            new <= old for new, old in zip(sequences, previous)
        ):
            # 같은 표본을 반복 조회한 시간은 새 과부하 표본 수로 세지 않는다.
            return None, "waiting_for_new_samples"
        self.window["sequences"] = sequences
        for key in signals:
            metric = self.window["metrics"].setdefault(
                key, {"since": tick, "samples": 0}
            )
            metric["samples"] += 1
        ready = {
            key: value
            for key, value in self.window["metrics"].items()
            if value["samples"] >= self.policy["min_samples"]
            and tick - value["since"] >= sustain_seconds
        }
        if not ready:
            return None, collecting_reason
        return {
            "decision_id": str(uuid.uuid4()),
            "status": "executing",
            "decided_at": now,
            "camera_id": self.policy["camera_id"],
            "source_node": source,
            "target_node": target,
            "manifest_id": self.policy["manifests"][target],
            "expected_owner": dict(
                expected,
                decided_at=now,
                expires_at=now + self.policy["max_report_age_seconds"],
            ),
            "reasons": sorted(ready),
            "resources": resources,
            "observed_sequences": {name: by_id[name]["last_sequence"] for name in sorted(names)},
            **({"quality_observations": {
                name: {camera: sample for (node, camera), (_, sample) in selected_quality.items() if node == name}
                for name in names
            }} if minimum_fps is not None else {}),
            "sustained_seconds": {
                key: tick - value["since"] for key, value in ready.items()
            },
            "execution_seconds": 0,
            "outcome": None,
        }, confirmed_reason

    def _pole_candidate(self, currents, entries):
        """폴 단위 과부하 시 유휴 채널은 유지하고 객체 검출 부하가 가장 큰 원인 카메라 1대만 가장 여유로운 피어로 오프로딩한다."""
        names = self.policy["manifests"]
        source = self.local_node_id
        for cam in self.policy["camera_ids"]:
            current = currents[cam]
            if current.get("pending") is not None:
                return self._wait("owner_not_active")
            owner = current.get("active")
            if owner and (owner["node_id"] not in names or owner["camera_id"] != cam):
                return self._wait("owner_not_configured")
        local_cameras = []
        for cam in self.policy["camera_ids"]:
            current = currents[cam]
            owner = current.get("active")
            if owner and owner["node_id"] == source:
                if not current.get("accepting_results"):
                    return self._wait("owner_not_active")
                local_cameras.append(cam)
            else:
                self.observed_local_owners.pop(cam, None)
                self.ownership_cooldown_until_by_camera.pop(cam, None)
        if not local_cameras:
            return self._wait("not_local_owner")
        tick = self.monotonic()
        eligible = []
        for cam in local_cameras:
            current = currents[cam]
            owner = current["active"]
            identity = (current["controller_boot_id"], owner["assignment_id"], owner["epoch"])
            if identity != self.observed_local_owners.get(cam):
                # 카메라별 담당 변경은 로컬 단조 시계로 대기해 재귀 인계나 cooldown 우회를 막는다.
                self.observed_local_owners[cam] = identity
                self.ownership_cooldown_until_by_camera[cam] = tick + self.policy["cooldown_seconds"]
            if tick >= self.ownership_cooldown_until_by_camera[cam]:
                eligible.append(cam)
        if not eligible:
            return self._wait("ownership_cooldown")
        by_id = {entry["node_id"]: entry for entry in entries}
        now = self.clock()
        minimum_fps = self.policy.get("minimum_inference_fps")
        quality = {}
        if source not in by_id:
            return self._wait("node_missing")
        if any(not self._fresh(by_id[source], now, cam) for cam in local_cameras):
            return self._wait("report_not_fresh")
        source_peer = self.nodes[source]
        source_resources = by_id[source]["report"].get("resources") or {}
        if any(
            type(source_resources.get(key)) not in (int, float)
            or not 0 <= source_resources[key] <= 100
            for key in _RESOURCES
        ):
            return self._wait("resources_missing")
        confirmed = []
        for cam in eligible:
            if "cameras" in source_peer and cam not in source_peer["cameras"]:
                return self._wait("candidate_unavailable")
            current = currents[cam]
            owner = current["active"]
            source_service = observed_camera_service(by_id[source], cam)
            if (
                source_service.get("camera_id") != cam
                or source_service.get("manifest_id") != names[source]
                or not EdgeHandoff._matches(source_service, owner)
                or source_service.get("session_id") != owner["session_id"]
                or (source_service.get("activation") or {}).get("activation_id")
                != owner["activation_id"]
                or source_service.get("status") != "running"
                or source_service.get("backend") != "deepstream"
                or source_service.get("models_verified") is not True
            ):
                return self._wait("owner_execution_changed")
            sample = self._quality(source_service, now)
            if sample is None:
                return self._wait("source_quality_unknown")
            if owner.get("expected_id"):
                previous = current.get("previous_assignment")
                if not previous or previous.get("assignment_id") != owner["expected_id"]:
                    return self._wait("previous_execution_unknown")
                prev_node = by_id.get(previous["node_id"])
                if prev_node is None or not self._fresh(prev_node, now, cam):
                    return self._wait("previous_execution_unknown")
                prev_service = observed_camera_service(prev_node, cam)
                stopped = (
                    EdgeHandoff._matches(prev_service, previous)
                    and prev_service.get("status") == "stopped"
                )
                replaced_here = (
                    previous["node_id"] == source
                    and previous["supervisor_boot_id"] == owner["supervisor_boot_id"]
                    and previous["camera_id"] == owner["camera_id"]
                )
                recovery = self.completed_handoffs.get(cam)
                recovered_here = recovery is not None and (
                    recovery["controller_boot_id"] == current["controller_boot_id"]
                    and source == self.local_node_id == recovery["active"]["node_id"]
                    and all(previous.get(key) == value for key, value in recovery["previous"].items())
                    and all(owner.get(key) == value for key, value in recovery["active"].items())
                )
                evac = self.completed_evacuations.get(cam)
                # 장애 대피 완료 증거가 있고 재기동된 원소속 노드가 새 boot에서 정지 상태(후보 abort 후 직전 assignment_id 유지 포함)면 자동 복귀를 허용한다.
                evacuated_here = (
                    evac is not None
                    and evac["controller_boot_id"] == current["controller_boot_id"]
                    and source == self.local_node_id == evac["active"]["node_id"]
                    and all(previous.get(key) == value for key, value in evac["previous"].items())
                    and all(owner.get(key) == value for key, value in evac["active"].items())
                    and prev_service.get("status") == "stopped"
                    and prev_service.get("ready") is not True
                    and prev_service.get("session_id") is None
                    and prev_service.get("assignment_id") != previous["assignment_id"]
                    and prev_service.get("supervisor_boot_id") != previous["supervisor_boot_id"]
                )
                if not (stopped or replaced_here or recovered_here or evacuated_here
                        or self._restarted_previous_stopped(prev_service, previous)):
                    # 이전 실행 정지가 불명확한 채널은 고정하고 증거가 있는 다른 채널만 평가한다.
                    continue
            confirmed.append(cam)
            quality[(source, cam)] = (source_service, sample)
        if not confirmed:
            return self._wait("previous_execution_not_stopped")
        eligible = confirmed

        def peer_usable(name):
            if name not in by_id:
                return "node_missing"
            if any(not self._fresh(by_id[name], now, cam) for cam in eligible):
                return "report_not_fresh"
            peer = self.nodes[name]
            for cam in eligible:
                if "cameras" in peer and cam not in peer["cameras"]:
                    return "candidate_unavailable"
                service = observed_camera_service(by_id[name], cam)
                if (
                    service.get("camera_id") != cam
                    or service.get("manifest_id") != names[name]
                    or service.get("status") not in {"stopped", "running"}
                ):
                    return "candidate_unavailable"
            resources = by_id[name]["report"].get("resources") or {}
            if any(
                type(resources.get(key)) not in (int, float)
                or not 0 <= resources[key] <= 100
                for key in _RESOURCES
            ):
                return "resources_missing"
            if any(
                resources[key] > self.policy["available_percent"][key]
                for key in _RESOURCES
            ):
                return "candidate_busy"
            if minimum_fps is not None:
                report = by_id[name]["report"]
                services = report.get("services")
                if not isinstance(services, dict) or not services:
                    return "candidate_quality_unknown"
                for camera, other in services.items():
                    if not isinstance(other, dict) or other.get("status") not in {"running", "stopped"}:
                        return "candidate_quality_unknown"
                    try:
                        observed_camera_service(by_id[name], camera)
                        if not -5 <= now - _sample_time(other.get("observed_at")) <= self.policy["max_report_age_seconds"]:
                            return "candidate_quality_unknown"
                    except RegistryError:
                        return "candidate_quality_unknown"
                    if other["status"] == "stopped":
                        continue
                    sample = self._quality(other, now)
                    if (
                        sample is None or other.get("ready") is not True
                        or other.get("last_error") is not None
                        or other.get("manifest_id") != names[name]
                    ):
                        return "candidate_quality_unknown"
                    if sample["fps"] < minimum_fps:
                        return "candidate_quality_low"
                    quality[(name, camera)] = (other, sample)
            return None

        rejected = {name: peer_usable(name) for name in sorted(names) if name != source}
        candidates = [name for name, reason in rejected.items() if reason is None]
        signals = {
            key for key in _RESOURCES
            if source_resources[key] >= self.policy["overload_percent"][key]
        }
        had_resource_pressure = bool(signals)
        sustain_seconds = self.policy["sustain_seconds"]
        collecting_reason, confirmed_reason = "collecting_overload_samples", "overload_confirmed"
        failback_cam = None
        slow_now = None
        if signals and minimum_fps is not None:
            # 다른 채널이 임계치 경계를 넘나들더라도 계속 기준 미만인 채널의 지속 시간은 이어서 추적한다.
            # 모든 채널이 기준 FPS 이상이면 과부하 신호만 비워 임시 게스트 채널의 원소속 복귀 창이 초기화되지 않게 한다.
            slow_now = [cam for cam in eligible if quality[(source, cam)][1]["fps"] < minimum_fps]
            if not slow_now:
                signals = set()
                slow_now = None
        if not signals:
            recovery = self.policy.get("failback")
            if recovery:
                origins = (
                    recovery["camera_origins"]
                    if "camera_origins" in recovery
                    else dict.fromkeys(self.policy["camera_ids"], recovery["preferred_node"])
                )
                guest_cameras = [cam for cam in eligible if origins[cam] != source]
            else:
                guest_cameras = []
            if not guest_cameras:
                if had_resource_pressure and minimum_fps is not None:
                    return self._wait("source_quality_healthy")
                if not candidates:
                    return self._wait(next(iter(rejected.values())))
                return self._wait("no_resource_pressure" if minimum_fps is not None else "below_threshold")
            recoverable = [cam for cam in guest_cameras if origins[cam] in candidates]
            if not recoverable:
                return self._wait(rejected[origins[guest_cameras[0]]])
            # 과부하 해소 복귀 시에도 한 번에 게스트 카메라 1대만 원래 홈 폴로 되돌리고 cooldown으로 재측정한다.
            failback_cam = min(recoverable, key=lambda cam: (origins[cam], cam))
            target = origins[failback_cam]
            signals = {"preferred_node_recovered"}
            sustain_seconds = recovery["sustain_seconds"]
            collecting_reason, confirmed_reason = "collecting_recovery_samples", "recovery_confirmed"
        else:
            if not candidates:
                return self._wait(next(iter(rejected.values())))

            # 순차 고정 체인(A->B->C->D)이 아니라 후보 피어 중 자원 여유가 가장 큰 노드를 선택한다.
            def rank(name):
                values = [by_id[name]["report"]["resources"][key] for key in sorted(_RESOURCES)]
                return max(values), sum(values), name

            target = min(candidates, key=rank)
        selected_nodes = (source, target)
        # 과부하 창은 소스 부하 지속이 본질이므로 유휴 피어 순위 변동으로 창을 초기화하지 않는다.
        # 복귀 창은 특정 홈 폴(target)의 회복 지속이 조건이므로 기존처럼 양쪽 노드를 고정한다.
        window_nodes = (source,) if failback_cam is None else selected_nodes
        expected_by_camera = {
            cam: {
                "controller_boot_id": currents[cam]["controller_boot_id"],
                "assignment_id": currents[cam]["active"]["assignment_id"],
                "epoch": currents[cam]["active"]["epoch"],
            }
            for cam in eligible
        }
        selected_quality = {
            key: value for key, value in quality.items() if key[0] in selected_nodes
        }
        window_quality = {
            key: value for key, value in quality.items() if key[0] in window_nodes
        }
        identity = (
            failback_cam,
            tuple(sorted((cam, tuple(sorted(exp.items()))) for cam, exp in expected_by_camera.items())),
            tuple((name, by_id[name]["boot_id"]) for name in sorted(window_nodes)),
            tuple(
                (
                    name,
                    cam,
                    observed_camera_service(by_id[name], cam)["supervisor_boot_id"],
                    observed_camera_service(by_id[name], cam).get("session_id"),
                )
                for name in sorted(window_nodes)
                for cam in eligible
            ),
            tuple(
                (key, svc.get("supervisor_boot_id"), svc.get("session_id"))
                for key, (svc, _) in sorted(window_quality.items())
            ),
        )
        sequences = (
            tuple(by_id[name]["last_sequence"] for name in sorted(window_nodes))
            + tuple(sample["sequence"] for _, (_, sample) in sorted(window_quality.items()))
        )
        reset_window = (
            self.window is None
            or self.window["identity"] != identity
            or tick - self.window["last_checked"] > self.policy["max_report_age_seconds"]
        )
        if not reset_window and slow_now is not None:
            # 창 시작 이후 계속 저속인 채널이 하나도 남지 않았을 때만 새 관측 창을 연다.
            prev_slow = self.window.get("slow_cameras")
            if prev_slow is None or not (prev_slow & set(slow_now)):
                reset_window = True
        if reset_window:
            self.window = {
                "identity": identity,
                "sequences": None,
                "metrics": {},
                "camera_totals": {},
                "slow_cameras": set(slow_now) if slow_now is not None else None,
            }
        elif slow_now is not None:
            self.window["slow_cameras"] &= set(slow_now)
        self.window["last_checked"] = tick
        for key in set(self.window["metrics"]) - signals:
            self.window["metrics"].pop(key, None)
        previous_seq = self.window["sequences"]
        if previous_seq is not None and any(
            new < old for new, old in zip(sequences, previous_seq)
        ):
            return self._wait("observation_regressed")
        if previous_seq is not None and any(
            new <= old for new, old in zip(sequences, previous_seq)
        ):
            return None, "waiting_for_new_samples"
        self.window["sequences"] = sequences
        for cam in eligible:
            totals = self.window["camera_totals"].setdefault(
                cam, {"object_frames": 0.0, "frames": 0.0, "elapsed_seconds": 0.0}
            )
            sample = quality[(source, cam)][1]
            totals["object_frames"] += sample["object_frames"]
            totals["frames"] += sample["frames"]
            totals["elapsed_seconds"] += sample["elapsed_seconds"]
        for key in signals:
            metric = self.window["metrics"].setdefault(
                key, {"since": tick, "samples": 0}
            )
            metric["samples"] += 1
        ready = {
            key: value
            for key, value in self.window["metrics"].items()
            if value["samples"] >= self.policy["min_samples"]
            and tick - value["since"] >= sustain_seconds
        }
        if not ready:
            return None, collecting_reason
        sustained_candidates = (
            [cam for cam in eligible if cam in self.window["slow_cameras"]]
            if slow_now is not None
            else eligible
        )
        culprit_ranking = {}
        for cam in sustained_candidates:
            totals = self.window["camera_totals"][cam]
            elapsed_total = totals["elapsed_seconds"]
            culprit_ranking[cam] = {
                "object_fps": round(totals["object_frames"] / elapsed_total, 3),
                "fps": round(totals["frames"] / elapsed_total, 3),
                "object_frames": totals["object_frames"],
                "frames": totals["frames"],
                "elapsed_seconds": round(elapsed_total, 3),
            }
        # 과부하 시에는 보조 객체 모델 출력 빈도(object_fps) 최상위 1대만 이동하고, 복귀 시에는 게스트 1대만 원래 폴로 되돌린다.
        chosen_cam = (
            failback_cam
            if failback_cam is not None
            else max(
                sustained_candidates,
                key=lambda cam: (
                    culprit_ranking[cam]["object_fps"],
                    -culprit_ranking[cam]["fps"],
                    cam,
                ),
            )
        )
        return {
            "decision_id": str(uuid.uuid4()),
            "status": "executing",
            "decided_at": now,
            "camera_id": chosen_cam,
            "kept_cameras": [cam for cam in local_cameras if cam != chosen_cam],
            "source_node": source,
            "target_node": target,
            "manifest_id": self.policy["manifests"][target],
            "expected_owner": dict(
                expected_by_camera[chosen_cam],
                decided_at=now,
                expires_at=now + self.policy["max_report_age_seconds"],
            ),
            "reasons": sorted(ready),
            "resources": {name: by_id[name]["report"]["resources"] for name in selected_nodes},
            "observed_sequences": {name: by_id[name]["last_sequence"] for name in sorted(selected_nodes)},
            "quality_observations": {
                name: {camera: sample for (node, camera), (_, sample) in selected_quality.items() if node == name}
                for name in selected_nodes
            },
            "culprit_ranking": culprit_ranking,
            "sustained_seconds": {
                key: tick - value["since"] for key, value in ready.items()
            },
            "execution_seconds": 0,
            "outcome": None,
        }, confirmed_reason

    def _execute(self, stop):
        decision = self.decision
        task = EdgeHandoff(
            self.root / ("handoff-" + decision["decision_id"]),
            self.controller,
            self.nodes,
            config_id=self.config_id,
            clock=self.clock,
        )
        started = self.monotonic()
        try:
            outcome = task.run(
                decision["camera_id"],
                decision["target_node"],
                decision["manifest_id"],
                expected_owner=decision["expected_owner"],
                drain_previous="preferred_node_recovered" in decision["reasons"],
                automatic_revision=decision.get("automatic_revision"),
                timeout=self.policy["handoff_timeout_seconds"],
                stop=stop,
            )
        finally:
            task.close()
        decision["execution_seconds"] += self.monotonic() - started
        decision["outcome"] = outcome
        if outcome["status"] in _TERMINAL | {"reconcile_required"}:
            decision["status"] = outcome["status"]
            decision["finished_at"] = self.clock()
            self.cooldown_until = self.monotonic() + self.policy["cooldown_seconds"]
        self._save()
        return {
            "status": decision["status"],
            "decision_id": decision["decision_id"],
            "outcome": outcome,
        }

    def step(self, stop):
        if self.storage_failed:
            raise RuntimeError("automatic journal storage unavailable")
        if self.decision and self.decision["status"] == "reconcile_required":
            return {
                "status": "reconcile_required",
                "decision_id": self.decision["decision_id"],
            }
        if self.decision and self.decision["status"] not in _TERMINAL:
            # OFF는 새 결정만 막는다. 이미 기록된 인계는 기존 완료·복구 경로로 정리한다.
            return self._execute(stop)
        enabled, revision = self._mode(self.db)
        if revision != self.mode_revision:
            self.window = None
            self.mode_revision = revision
        if not enabled:
            self.window = None
            return {"status": "disabled", "revision": revision}
        if self.shared_mode:
            try:
                mode = self._read("/v1/orchestration/automatic-mode/status")
                shared_revision = mode.get("revision")
                if (type(mode.get("enabled")) is not bool or type(shared_revision) is not str
                        or not shared_revision.isascii() or not shared_revision.isdecimal()
                        or len(shared_revision) > 19 or not 0 <= int(shared_revision) < 2**63):
                    raise ValueError("invalid shared automatic mode")
            except Exception:
                self.window = None
                raise
            if shared_revision != self.shared_revision:
                self.window = None
                self.shared_revision = shared_revision
            if not mode["enabled"]:
                self.window = None
                return {"status": "disabled", "reason": "shared_mode_off", "revision": shared_revision}
        if self.monotonic() < self.cooldown_until:
            return {"status": "waiting", "reason": "cooldown"}
        try:
            if self.pole_mode:
                currents = {
                    cam: self._read(f"/v1/cameras/{cam}/progress")
                    for cam in self.policy["camera_ids"]
                }
            else:
                current = self._read(f"/v1/cameras/{self.policy['camera_id']}/progress")
            entries = self._read("/v1/nodes").get("nodes")
        except (OSError, http.client.HTTPException, RegistryError):
            self.window = None
            raise
        if not isinstance(entries, list):
            raise ValueError("node observation must be a list")
        decision, reason = (
            self._pole_candidate(currents, entries)
            if self.pole_mode
            else self._candidate(current, entries)
        )
        if decision is None:
            return {"status": "waiting", "reason": reason}
        previous = self.decision
        if self.shared_mode:
            decision["automatic_revision"] = self.shared_revision
        self.decision = decision
        if not self._save(expected_mode_revision=revision):
            self.decision = previous
            self.window = None
            return {"status": "waiting", "reason": "automatic_mode_changed"}
        self.window = None
        return self._execute(stop)

    def run(self, stop):
        previous = None
        while not stop.is_set():
            try:
                outcome = self.step(stop)
            except (OSError, http.client.HTTPException, RegistryError) as error:
                self.window = None
                outcome = {
                    "status": "waiting",
                    "reason": getattr(error, "code", type(error).__name__),
                }
            identity = (
                outcome.get("status"),
                outcome.get("reason"),
                outcome.get("decision_id"),
            )
            if identity != previous:
                print(json.dumps(outcome, ensure_ascii=False), flush=True)
                previous = identity
            stop.wait(self.policy["poll_seconds"])

    def register_completed_evacuation(self, handoff_dir):
        """현재 노드가 완료한 장애 대피 journal을 검증해 원소속 자동 복귀 증거로 등록한다."""
        proof = EdgeHandoff.read_completed_evacuation(handoff_dir)
        active = proof["active"]
        allowed = set(self.policy["camera_ids"]) if self.pole_mode else {self.policy["camera_id"]}
        if (
            self.local_node_id is None
            or active["node_id"] != self.local_node_id
            or active["camera_id"] not in allowed
            or active["manifest_id"] != self.policy["manifests"][self.local_node_id]
        ):
            raise ValueError("completed evacuation must match local node and camera policy")
        self.completed_evacuations[active["camera_id"]] = proof
        return proof

    def close(self):
        if self.db is not None:
            self.db.close()
            self.db = None
        if self.lock_fd is not None:
            os.close(self.lock_fd)
            self.lock_fd = None
