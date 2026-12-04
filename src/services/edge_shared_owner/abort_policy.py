"""준비 취소는 기존 실행 담당과 epoch를 보존한다."""

import json

from src.services.edge_orchestrator import RegistryError, _fields, _identifier
from src.services.edge_ownership import _encode, _uuid


def plan_abort(snapshot, assignment_id, payload):
    """실행 중지 확인은 호출자 책임이며 이 함수는 저장 상태만 전이한다."""
    _uuid(assignment_id)
    _fields(payload, {"request_id", "controller_boot_id"})
    _identifier(payload["request_id"])
    state = json.loads(_encode(snapshot))
    if state.get("camera_id") != "control":
        raise ValueError("control state required")
    if state.get("controller_boot_id") != payload["controller_boot_id"]:
        raise RegistryError(409, "stale_controller_boot")
    assignments = state.get("assignments")
    cameras = state.get("cameras")
    if type(assignments) is not dict or type(cameras) is not dict:
        raise ValueError("invalid control snapshot")
    assignment = assignments.get(assignment_id)
    if assignment is None:
        raise RegistryError(404, "assignment_not_found")
    if type(assignment) is not dict or assignment.get("assignment_id") != assignment_id:
        raise ValueError("invalid assignment identity")
    if assignment.get("state") != "preparing":
        raise RegistryError(409, "assignment_not_prepared")
    camera = cameras.get(assignment.get("camera_id"))
    if (type(camera) is not dict or camera.get("pending_id") != assignment_id
            or camera.get("active_id") == assignment_id):
        raise ValueError("invalid pending assignment")
    # 준비 취소로 epoch를 되돌리면 늦게 도착한 이전 실행이 재사용될 수 있다.
    assignment["state"] = "aborted"
    camera["pending_id"] = None
    return state, assignment
