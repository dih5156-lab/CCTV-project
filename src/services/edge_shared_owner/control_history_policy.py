"""공통 control 값의 48KiB 상한 초과를 막기 위해 종료된 옛 배정을 개별 키로 분리한다."""

from __future__ import annotations

import json

from src.services.edge_orchestrator import _fields, _identifier
from src.services.edge_ownership import _encode, _epoch, _uuid

RETAINED_RECENT_PER_CAMERA = 2
MAX_INLINE_ASSIGNMENTS = 24
TARGET_CONTROL_BYTES = 32768
MAX_EVICT_PER_TXN = 32

_ASSIGNMENT_FIELDS = {
    "assignment_id",
    "camera_id",
    "epoch",
    "node_id",
    "supervisor_boot_id",
    "manifest_id",
    "session_id",
    "activation_id",
    "sequence_floor",
    "state",
    "expected_id",
    "expected_epoch",
    "verified_run",
    "prepared_at",
    "activated_at",
    "sample_id",
    "sample_at",
}


def validate_archived_assignment(assignment_id, row):
    """개별 키 assignments/<id>에 보관된 종료 배정의 식별자·상태·컬럼을 검증한다."""
    _uuid(assignment_id)
    if not isinstance(row, dict):
        raise ValueError("invalid archived assignment")
    _fields(row, _ASSIGNMENT_FIELDS)
    if row["assignment_id"] != assignment_id or row["state"] not in (
        "retired",
        "aborted",
    ):
        raise ValueError("archived assignment must be retired or aborted")
    _identifier(row["camera_id"])
    _identifier(row["node_id"])
    _identifier(row["manifest_id"])
    _uuid(row["supervisor_boot_id"])
    _uuid(row["activation_id"])
    if row["expected_id"] is not None:
        _uuid(row["expected_id"])
    _epoch(row["epoch"])
    _epoch(row["expected_epoch"], zero=True)
    return row


def pinned_assignment_ids(state):
    """현재 담당·준비 배정과 직전 정지 대조용 expected_id는 항상 control 안에 고정한다."""
    cameras = state.get("cameras")
    assignments = state.get("assignments")
    if type(cameras) is not dict or type(assignments) is not dict:
        raise ValueError("invalid control snapshot")
    pinned = set()
    for camera_row in cameras.values():
        if type(camera_row) is not dict:
            raise ValueError("invalid camera snapshot")
        for key in ("active_id", "pending_id"):
            aid = camera_row.get(key)
            if aid is not None:
                pinned.add(_uuid(aid))
    for aid, row in assignments.items():
        _uuid(aid)
        if type(row) is not dict or row.get("assignment_id") != aid:
            raise ValueError("invalid assignment snapshot")
        if row.get("state") in ("active", "preparing"):
            pinned.add(aid)
    # 구형/현행 reader의 result_progress가 읽는 직전 배정(expected_id)도 인라인에 유지한다.
    linked = set()
    for aid in pinned:
        row = assignments.get(aid)
        expected_id = row.get("expected_id") if isinstance(row, dict) else None
        if expected_id is not None and expected_id in assignments:
            linked.add(_uuid(expected_id))
    return pinned | linked


def _age_key(row):
    return (int(row["epoch"]), float(row["prepared_at"]), row["assignment_id"])


def trim_control_assignments(
    control,
    *,
    max_evict=MAX_EVICT_PER_TXN,
    max_inline=MAX_INLINE_ASSIGNMENTS,
    target_bytes=TARGET_CONTROL_BYTES,
    per_camera_recent=RETAINED_RECENT_PER_CAMERA,
):
    """필수 배정과 최근 여유분만 control에 남기고 오래된 종료 배정을 배치 상한 내에서 분리한다."""
    # 구형 제어기와 스키마 호환을 지키고 etcd 단일 txn 연산 한도(128)를 넘지 않게 제한한다.
    if (
        type(control) is not dict
        or type(control.get("state")) is not dict
        or control["state"].get("camera_id") != "control"
    ):
        raise ValueError("control snapshot required")
    copied = json.loads(json.dumps(control))
    state = copied["state"]
    assignments = state["assignments"]
    pinned = pinned_assignment_ids(state)

    by_camera = {}
    for aid, row in assignments.items():
        if aid in pinned:
            continue
        validate_archived_assignment(aid, row)
        by_camera.setdefault(row["camera_id"], []).append(row)

    keep_optional = []
    evict_pool = []
    for rows in by_camera.values():
        newest_first = sorted(rows, key=_age_key, reverse=True)
        keep_optional.extend(newest_first[: max(0, per_camera_recent)])
        evict_pool.extend(newest_first[max(0, per_camera_recent) :])

    keep_optional.sort(key=_age_key)
    keep_ids = {row["assignment_id"] for row in keep_optional}

    def candidate_size():
        subset = {
            aid: row
            for aid, row in assignments.items()
            if aid in pinned or aid in keep_ids
        }
        probe = dict(copied, state=dict(state, assignments=subset))
        return len(
            json.dumps(
                probe, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode()
        )

    while keep_optional and (
        len(pinned) + len(keep_ids) > max_inline or candidate_size() > target_bytes
    ):
        oldest = keep_optional.pop(0)
        keep_ids.remove(oldest["assignment_id"])
        evict_pool.append(oldest)

    evict_pool.sort(key=_age_key)
    selected = evict_pool[: max(0, max_evict)]
    evicted_ids = {row["assignment_id"] for row in selected}
    trimmed_assignments = {
        aid: row for aid, row in assignments.items() if aid not in evicted_ids
    }
    trimmed_state = dict(state, assignments=trimmed_assignments)
    # 분리 후에도 단일 저장 단위 48KiB 검사를 통과하는지 확인한다.
    _encode(dict(copied, state=trimmed_state))
    return trimmed_state, {row["assignment_id"]: row for row in selected}
