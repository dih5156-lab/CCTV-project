"""전송 방식과 무관한 원본 저장 ACK 확인과 노드별 단일 송신 소유권."""

from __future__ import annotations

import fcntl
import logging
import os
import sqlite3
import stat
import time
from concurrent.futures import wait

from src.services.edge_orchestrator import RegistryError, _number, _sample_time, _utc
from src.services.edge_ownership import _uuid, validate_result

# 공유 etcd의 72시간 정리 경계와 맞춘다. 이 기간을 넘긴 미확정 원문은 재전송하지 않는다.
RETENTION_CUTOFF_SECONDS = 72 * 3600
RETENTION_CUTOFF_ERROR = "retention_cutoff_72h_expired"


def _beyond_retention_cutoff(item, now):
    """촬영 시각 기준 72시간이 지난 미확정 원문인지 판정한다(순번 키 정리 후 중복 승인 방지)."""
    edge = item.get("payload", {}).get("edge")
    captured = edge.get("captured_at") if isinstance(edge, dict) else None
    if not isinstance(captured, str):
        return False
    try:
        return (now - _sample_time(captured)) >= RETENTION_CUTOFF_SECONDS
    except (RegistryError, ValueError, TypeError):
        return False


def acquire_delivery_lock(path):
    """MQTT와 DDS가 같은 원본 큐를 동시에 전송하지 않도록 프로세스 락을 잡는다."""
    fd = os.open(
        str(path) + ".delivery.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600
    )
    try:
        info = os.fstat(fd)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.getuid()
            or info.st_mode & 0o077
        ):
            raise ValueError("delivery lock requires owner-only regular file")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        os.close(fd)
        raise
    return fd


def _confirm_central_receipt(context, item, receipt):
    """중앙 영수증의 원본 ID와 SHA256이 로컬 대기본과 일치할 때만 확정한다."""
    event_id = item["event_id"]
    if (
        not isinstance(receipt, dict)
        or receipt.get("event_id") != event_id
        or receipt.get("sha256") != item["sha256"]
    ):
        raise ValueError("central_receipt_mismatch")
    context.confirm(receipt)


def _publish_unattempted(context, node_id, items, publish, stop, *, now=None):
    # 발행과 원장 갱신을 송신 스레드 하나가 담당해야 같은 미발행 건을 두 번 집지 않는다.
    checked_now = context.clock() if now is None else now
    for item in items:
        if stop.is_set():
            return
        if item.get("last_error") is not None:
            continue
        event_id = item["event_id"]
        try:
            if item["payload"]["edge"]["node_id"] != node_id:
                raise ValueError("wrong_node_result_context")
            if _beyond_retention_cutoff(item, checked_now):
                context.record_error(event_id, RETENTION_CUTOFF_ERROR)
                continue
            context.record_error(event_id, publish(item["payload"]))
        except Exception as error:
            context.record_error(event_id, type(error).__name__)


def _get_receipt(context, node_id, controller, path, publish, stop, executor):
    if executor is None:
        return controller.request("GET", path)
    # HTTPS 한 요청만 백그라운드에서 기다린다. 대기 중에는 새 원본만 발행하고 재시도는 기존 루프에 맡긴다.
    request = executor.submit(controller.request, "GET", path)
    try:
        while not stop.is_set() and not wait((request,), timeout=0.25).done:
            items = context.pending(limit=100, include_attempt=True)
            _publish_unattempted(context, node_id, items, publish, stop)
    except sqlite3.Error as error:
        # 다른 원본을 읽다가 잠긴 경우에도 이미 도착한 영수증은 정상 대조한다.
        logging.getLogger(__name__).warning("DDS 송신 큐 대기: %s", type(error).__name__)
    finally:
        # 종료나 로컬 DB 오류 때도 미완료 GET이 다음 조회·종료 마감과 겹치지 않게 한다.
        wait((request,))
    return request.result()


def deliver_pending(
    context, node_id, controller, publish, stop, *, in_flight_grace=1.5,
    receipt_budget=None, receipt_executor=None,
):
    """발행 성공과 무관하게 중앙의 동일 ID/해시 저장 확인 뒤에만 원본을 완료한다."""
    _number(in_flight_grace, 60)
    now = context.clock()
    items = context.pending(limit=100, include_attempt=True)
    _publish_unattempted(context, node_id, items, publish, stop, now=now)
    # 긴 HTTPS 조회 묶음 사이에도 DDS의 새 원문을 읽는다. 한 번에 한 조회는 반드시 마친다.
    deadline = None if receipt_budget is None else time.monotonic() + receipt_budget
    polled = False
    for item in items:
        if stop.is_set():
            return
        if item.get("last_error") is None:
            continue
        if item.get("last_error") == RETENTION_CUTOFF_ERROR and _beyond_retention_cutoff(item, now):
            # 이미 72시간 경계로 중단된 항목은 반복 조회·재발행하지 않고 held 마감 도구를 기다린다.
            continue
        if polled and deadline is not None and time.monotonic() >= deadline:
            return True
        polled = True
        event_id = item["event_id"]
        try:
            if item["payload"]["edge"]["node_id"] != node_id:
                raise ValueError("wrong_node_result_context")
            code, receipt = _get_receipt(
                context, node_id, controller, f"/v1/nodes/{node_id}/receipts/{event_id}",
                publish, stop, receipt_executor,
            )
            if code == 200:
                _confirm_central_receipt(context, item, receipt)
            elif code == 404:
                if stop.is_set():
                    return
                if _beyond_retention_cutoff(item, now):
                    context.record_error(event_id, RETENTION_CUTOFF_ERROR)
                    continue
                if (
                    item.get("last_error") == "waiting_for_central_receipt"
                    and item.get("last_attempt", 0) > 0
                    and 0 <= (now - item["last_attempt"]) < in_flight_grace
                ):
                    continue
                context.record_error(event_id, publish(item["payload"]))
            else:
                context.record_error(event_id, f"central_http_{code}")
        except Exception as error:
            context.record_error(event_id, type(error).__name__)


def deliver_control_plane_progress(
    context, node_id, controller, stop, *, proven_activations=None, limit=100
):
    """제어 평면 전용 모드: 관측과 활성화 직후 인계 증명 1건만 중앙 progress에 보고하고 사건 저장은 미니PC 직송에 맡긴다."""
    proven = set() if proven_activations is None else proven_activations
    now = context.clock()
    items = context.pending(limit=limit, include_attempt=True)
    stats = {"observations_confirmed": 0, "handoff_proofs_reported": 0, "events_deferred_to_minipc": 0}
    for item in items:
        if stop.is_set():
            return stats
        event_id = item["event_id"]
        payload = item["payload"]
        edge = payload.get("edge") if isinstance(payload, dict) else None
        if not isinstance(edge, dict) or edge.get("node_id") != node_id:
            context.record_error(event_id, "wrong_node_result_context")
            continue
        kind = payload.get("kind")
        if kind == "observation":
            if _beyond_retention_cutoff(item, now):
                context.record_error(event_id, RETENTION_CUTOFF_ERROR)
                continue
            try:
                code, receipt = controller.request("POST", f"/v1/nodes/{node_id}/results", payload)
                if code == 200:
                    _confirm_central_receipt(context, item, receipt)
                    stats["observations_confirmed"] += 1
                else:
                    context.record_error(event_id, f"central_http_{code}")
            except Exception as error:
                context.record_error(event_id, type(error).__name__)
        elif kind == "event":
            # 검출 사건 원문 저장과 로컬 committed 확정은 미니PC 직송(sync_minipc_storage --direct-outbox)이 전담한다.
            # 인계 직후 edge_handoff의 latest_accepted_result 검증을 위해 활성화 세대당 최초 1건만 제어 평면 progress에 보고한다.
            activation_id = edge.get("activation_id")
            session_id = edge.get("session_id")
            activation_key = (session_id, activation_id) if (session_id and activation_id) else None
            if activation_key is not None and activation_key not in proven and not _beyond_retention_cutoff(item, now):
                try:
                    code, receipt = controller.request("POST", f"/v1/nodes/{node_id}/results", payload)
                    if (
                        code == 200
                        and isinstance(receipt, dict)
                        and receipt.get("event_id") == event_id
                        and receipt.get("sha256") == item["sha256"]
                        and receipt.get("decision") == "accepted"
                    ):
                        proven.add(activation_key)
                        stats["handoff_proofs_reported"] += 1
                except Exception:
                    pass
            stats["events_deferred_to_minipc"] += 1
    return stats


def reconcile_pending_receipts(
    context,
    node_id,
    controller,
    *,
    grace_timeout=2.0,
    poll_interval=0.2,
    in_flight_window=10.0,
    monotonic=time.monotonic,
    sleep=time.sleep,
):
    """종료 시 새 발행이나 미저장 원문 변경 없이 중앙에 저장된 영수증만 재조회해 확정한다."""
    # 종료 후 과거 미저장 대기를 강제 재전송하거나 last_error/last_attempt를 덮어쓰지 않는다.
    # 직전 발행되어 중앙 커밋 중인 항목을 먼저 마감하고, 남은 시간에만 기타 대기를 1회 대조한다.
    deadline = monotonic() + max(0.0, grace_timeout)
    now = context.clock()
    in_flight, older = [], []
    for item in context.pending_receipts():
        if item.get("payload", {}).get("edge", {}).get("node_id") != node_id:
            continue
        if (
            item.get("last_error") == "waiting_for_central_receipt"
            and item.get("last_attempt", 0) > 0
            and (now - item["last_attempt"]) <= in_flight_window
        ):
            in_flight.append(item)
        else:
            older.append(item)

    candidates = in_flight
    while candidates:
        retry = []
        for index, item in enumerate(candidates):
            if index > 0 and monotonic() >= deadline:
                return
            try:
                code, receipt = controller.request(
                    "GET", f"/v1/nodes/{node_id}/receipts/{item['event_id']}"
                )
            except Exception:
                # 제어기 종료·연결 실패 시 남은 로컬 원문을 그대로 보존하고 마감을 끝낸다.
                return
            if code == 200:
                try:
                    _confirm_central_receipt(context, item, receipt)
                except (ValueError, RegistryError):
                    pass
            elif code == 404 or code >= 500:
                retry.append(item)
        if not retry:
            break
        remaining = deadline - monotonic()
        if remaining <= 0:
            return
        sleep(min(poll_interval, remaining))
        candidates = retry

    for item in older:
        if monotonic() >= deadline:
            return
        try:
            code, receipt = controller.request(
                "GET", f"/v1/nodes/{node_id}/receipts/{item['event_id']}"
            )
        except Exception:
            return
        if code == 200:
            try:
                _confirm_central_receipt(context, item, receipt)
            except (ValueError, RegistryError):
                pass


def classify_unaccepted_retention(
    node_id, item, camera_state, *, expected_boot_id, now
):
    """중앙 미저장 대기가 종료된 옛 담당권/세대/만료 결과인지 기존 소유권 계약으로 판정한다."""
    # 아직 활성/준비 중이고 미만료인 결과는 미저장 보존으로 마감하지 않고 거부한다.
    _uuid(expected_boot_id)
    _number(now)
    payload = item.get("payload")
    if not isinstance(payload, dict):
        raise ValueError("invalid_outbox_payload")
    edge, event_id, captured, expires, _, digest = validate_result(
        node_id, payload, max(now, time.time())
    )
    if item.get("event_id") != event_id or item.get("sha256") != digest:
        raise ValueError("outbox_identity_mismatch")
    if captured > now + 5:
        raise ValueError("future_captured_result")
    if (
        not isinstance(camera_state, dict)
        or camera_state.get("camera_id") != edge["camera_id"]
        or camera_state.get("controller_boot_id") != expected_boot_id
    ):
        raise ValueError("camera_state_or_boot_mismatch")

    pending = camera_state.get("pending")
    if isinstance(pending, dict) and pending.get("assignment_id") == edge["assignment_id"]:
        raise ValueError("assignment_still_pending")

    expired = bool(now >= expires)
    active = camera_state.get("active")
    if isinstance(active, dict) and active.get("assignment_id") == edge["assignment_id"]:
        if (active.get("session_id"), active.get("activation_id")) != (
            edge["session_id"],
            edge["activation_id"],
        ):
            reason = "inactive_execution"
        elif expired:
            reason = "expired"
        else:
            raise ValueError("assignment_still_active")
    else:
        if isinstance(active, dict) and active.get("epoch", 0) < edge["epoch"]:
            raise ValueError("central_epoch_behind_local")
        reason = "not_current_owner"

    return {
        "stored": False,
        "retention": "central_absent_superseded",
        "event_id": event_id,
        "sha256": digest,
        "reason": reason,
        "expired": expired,
        "controller_boot_id": expected_boot_id,
        "checked_at": _utc(now),
    }
