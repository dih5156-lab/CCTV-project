"""제어기 보고에서 화면에 필요한 실측 필드만 추출한다."""

import math
import re
from datetime import datetime, timezone

IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\Z")


def identifier(value):
    if not isinstance(value, str) or not IDENTIFIER.fullmatch(value):
        raise ValueError("invalid identifier")
    return value


def number(value, maximum):
    if value is None:
        return None
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= maximum:
        raise ValueError("invalid metric")
    return value


def observed_time(value):
    if value is None:
        return None
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.utcoffset() is None:
        raise ValueError("timezone required")
    return stamp


def recent(value, now):
    stamp = observed_time(value)
    # shortcut: 기존 기본 10초 보고 계약. 다른 freshness 정책 배포 시 함께 조정한다.
    return stamp is not None and -5 <= (now - stamp).total_seconds() < 10


def project_nodes(payload, expected_nodes, *, now=None):
    """미수신·지연·모형 표본은 수치 대신 null로 남기며 담당권을 추정하지 않는다."""
    now = now or datetime.now(timezone.utc)
    entries = payload["nodes"]
    if not isinstance(entries, list) or len(entries) > 64:
        raise ValueError("invalid node list")
    by_id = {}
    for entry in entries:
        node_id = identifier(entry["node_id"])
        if node_id in by_id:
            raise ValueError("duplicate node")
        by_id[node_id] = entry
    nodes = []
    expires_in_seconds = 5.0
    for node_id in expected_nodes:
        node = by_id.get(node_id, {})
        report = node.get("report")
        if report is not None and not isinstance(report, dict):
            raise ValueError("invalid report")
        simulation = report.get("simulation") if report else node.get("simulation")
        if simulation is not None and type(simulation) is not bool:
            raise ValueError("invalid simulation flag")
        sampled_at = report.get("sampled_at") if report else None
        received_at = node.get("received_at")
        sampled = observed_time(sampled_at)
        received = observed_time(received_at)
        freshness = "pending" if report is None else "stale"
        if report and node.get("freshness") == "online" and recent(sampled_at, now) and recent(received_at, now):
            freshness = "online"
        measured = freshness == "online" and simulation is False
        if measured:
            expires_in_seconds = min(expires_in_seconds, 10 - (now - sampled).total_seconds(),
                                     10 - (now - received).total_seconds())
        resources = report.get("resources", {}) if report else {}
        projected = {name: number(resources.get(name), 100) if measured else None
                     for name in ("cpu_percent", "gpu_percent", "memory_percent")}
        services = report.get("services") if report else None
        service_freshness = node.get("services_freshness", {})
        # 모형 service는 camera_id가 없는 별도 계약이며 실카메라 행으로 바꾸지 않는다.
        if simulation is not False:
            services = {}
        if services is None:
            single = report.get("service") if report else None
            services = {single["camera_id"]: single} if single else {}
            service_freshness = {key: node.get("service_freshness") for key in services}
        if not isinstance(services, dict) or len(services) > 64:
            raise ValueError("invalid services")
        cameras = []
        for camera_id, service in services.items():
            identifier(camera_id)
            if service is not None and (not isinstance(service, dict) or service.get("camera_id") != camera_id):
                raise ValueError("camera mismatch")
            service = service or {}
            observed = observed_time(service.get("observed_at"))
            usable = measured and service_freshness.get(camera_id) == "online" and recent(service.get("observed_at"), now)
            if usable:
                expires_in_seconds = min(expires_in_seconds, 10 - (now - observed).total_seconds())
            status = service.get("status")
            if status is not None:
                identifier(status)
            fps = number(service.get("inference_fps"), 10000) if usable else None
            # 실측 보고의 inference_observation(elapsed_seconds/frames) 또는 inference_fps로 프레임 처리 간격(ms)을 계산한다.
            avg_frame_ms = None
            obs = service.get("inference_observation")
            if usable and isinstance(obs, dict):
                elapsed = number(obs.get("elapsed_seconds"), 86400)
                frames = number(obs.get("frames"), 1000000)
                if elapsed is not None and frames is not None and elapsed > 0 and frames > 0:
                    avg_frame_ms = round((elapsed / frames) * 1000.0, 1)
            if avg_frame_ms is None and fps is not None and fps > 0:
                avg_frame_ms = round(1000.0 / fps, 1)
            uptime_seconds = (
                number(service.get("uptime_seconds"), 365 * 86400)
                if usable and status == "running"
                else None
            )
            models_verified = (
                service.get("models_verified")
                if usable and type(service.get("models_verified")) is bool
                else None
            )
            cameras.append({
                "camera_id": camera_id, "freshness": "online" if usable else "stale",
                "reported_status": status if usable else None,
                "inference_fps": fps,
                "avg_frame_ms": avg_frame_ms,
                "uptime_seconds": uptime_seconds,
                "models_verified": models_verified,
                "observed_at": observed.isoformat() if observed else None,
                "ownership": "not_checked",
                # 지연·드롭·대기량은 노드 보고에 없으므로 다른 지표로 대신하지 않는다.
                "mean_inference_ms": None, "frames_dropped": None, "queue_depth": None,
            })
        nodes.append({"node_id": node_id, "freshness": freshness, "simulation": simulation,
                      "sampled_at": sampled.isoformat() if sampled else None,
                      "received_at": received.isoformat() if received else None,
                      "resources": projected, "cameras": cameras})
    return {"nodes": nodes, "queried_at": now.isoformat(), "expires_in_seconds": expires_in_seconds,
            "scope": "node reports only; ownership and historical trends not checked"}


def project_ownership(camera_id, origin_node, progress, payload, projected, *, now):
    """설정상 원래 담당·현재 배정·일치하는 실행 관측을 서로 구분한다."""
    result = {"camera_id": camera_id, "origin_node": origin_node, "assigned_node": None,
              "executing_node": None, "status": "unknown", "observed_at": now.isoformat()}
    lifetime = 5.0
    try:
        if not isinstance(progress, dict) or progress["camera_id"] != camera_id:
            return result, lifetime
        identifier(progress["controller_boot_id"])
        owner, pending = progress["active"], progress["pending"]
        if pending is not None and not isinstance(pending, dict):
            return result, lifetime
        if owner is None:
            result["status"] = "preparing" if pending else "unassigned"
            return result, lifetime
        node_id = identifier(owner["node_id"])
        if owner["camera_id"] != camera_id:
            return result, lifetime
        visible = next(row for row in projected["nodes"] if row["node_id"] == node_id)
        # 배정은 확인돼도 실행 표본이 없거나 세대가 다르면 처리 중으로 승격하지 않는다.
        for key in ("assignment_id", "session_id", "supervisor_boot_id", "manifest_id", "activation_id"):
            identifier(owner[key])
        if type(owner["epoch"]) is not int or owner["epoch"] <= 0:
            return result, lifetime
        floor = owner["sequence_floor"]
        if type(floor) is not int or floor < 0:
            return result, lifetime
        result.update(assigned_node=node_id, status="execution_unverified")
        node = next((row for row in payload["nodes"] if row["node_id"] == node_id), {})
        report = node.get("report") or {}
        services = report.get("services")
        service = services.get(camera_id) if isinstance(services, dict) else report.get("service")
        camera = next(row for row in visible["cameras"] if row["camera_id"] == camera_id)
        if (visible["freshness"] != "online" or visible["simulation"] is not False
                or camera["freshness"] != "online" or camera["inference_fps"] is None
                or camera["inference_fps"] <= 0 or progress["accepting_results"] is not True
                or not isinstance(service, dict) or service.get("status") != "running"
                or service.get("ready") is not True or service.get("models_verified") is not True
                or service.get("backend") != "deepstream" or service.get("last_error") is not None
                or type(service.get("epoch")) is not int
                or any(service.get(key) != owner[key] for key in (
                    "assignment_id", "epoch", "session_id", "supervisor_boot_id", "manifest_id", "camera_id"))
                or service.get("activation") != {"activation_id": owner["activation_id"], "sequence_floor": floor}):
            return result, lifetime
        latest = progress.get("latest_result")
        if not isinstance(latest, dict):
            result["status"] = "awaiting_results"
            return result, lifetime
        sequence = latest["event_sequence"]
        received = observed_time(latest["received_at"])
        expires = observed_time(latest["expires_at"])
        if (type(sequence) is not int or sequence <= floor
                or not recent(latest["received_at"], now) or expires is None or expires <= now):
            result["status"] = "awaiting_results"
            return result, lifetime
        lifetime = min(lifetime, 10 - (now - received).total_seconds(), (expires - now).total_seconds())
        result.update(executing_node=node_id, status="switching" if pending else "confirmed")
    except (KeyError, TypeError, ValueError, AttributeError, StopIteration):
        # 상위 원문과 오류 세부는 노출하지 않으며 빠진 필드를 일치로 취급하지 않는다.
        result["executing_node"] = None
    return result, lifetime
