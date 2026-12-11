"""조회 스냅샷 경합만 대기하고 실제 쓰기 충돌은 중단하는 회귀시험."""

import pytest

from tests.test_edge_handoff import Steps
from tests.test_edge_handoff import handoff_lab as handoff_lab
from tests.test_edge_ownership import activate, prepare
from tests.test_edge_ownership import lab as lab


class BusyReader:
    def __init__(self, peer, count, skip=0):
        self.peer, self.count, self.skip = peer, count, skip

    def request(self, method, path, payload=None):
        if method == "GET" and path.endswith("/progress") and self.count:
            if self.skip:
                self.skip -= 1
                return self.peer.request(method, path, payload)
            self.count -= 1
            return 409, {"error": "owner_changed"}
        return self.peer.request(method, path, payload)


@pytest.mark.parametrize("skip", [0, 1])
def test_transient_read_conflict_completes_same_handoff(handoff_lab, skip):
    env = handoff_lab
    with_task = env.make()
    try:
        with_task.controller["reader"] = BusyReader(with_task.controller["reader"], 2, skip)
        result = with_task.run("camera_1", "jetson-b", "lab-v1", stop=Steps())
        assert result["status"] == "complete"
        assert len(env.stops) == 1 and env.stops[0][0] == "jetson-a"
        assert len([key for key, _ in env.calls if key[1:] == ("POST", "/v1/cameras/camera_1/prepare")]) == 1
    finally:
        with_task.close()


def test_continuous_read_conflict_obeys_deadline(handoff_lab):
    task = handoff_lab.make()
    try:
        task.controller["reader"] = BusyReader(task.controller["reader"], 100)
        result = task.run("camera_1", "jetson-b", "lab-v1", timeout=1e-9, stop=Steps())
        assert result["status"] == "failed"
        assert result["last_error"] == "handoff_timeout"
        assert task.state["requests"] == {}
    finally:
        task.close()


def test_write_owner_conflict_is_not_retried(handoff_lab):
    task = handoff_lab.make()
    calls = []

    class ChangedOwner:
        def request(self, method, path, payload=None):
            calls.append((method, path))
            return 409, {"error": "owner_changed"}

    try:
        task.controller["control"] = ChangedOwner()
        result = task.run("camera_1", "jetson-b", "lab-v1", stop=Steps())
        assert result["status"] == "failed" and result["last_error"] == "owner_changed"
        assert calls == [("POST", "/v1/cameras/camera_1/prepare")]
        assert not handoff_lab.stops
    finally:
        task.close()


@pytest.mark.parametrize("suffix", ["/prepare", "/activate"])
def test_known_cas_collision_reuses_same_command(handoff_lab, suffix):
    task = handoff_lab.make()
    peer = task.controller["control"]
    requests = []

    class BusyWriter:
        def request(self, method, path, payload=None):
            if method == "POST" and path.endswith(suffix):
                requests.append(dict(payload))
                if len(requests) == 1:
                    return 503, {"error": "owner_cas_conflict"}
            return peer.request(method, path, payload)

    try:
        task.controller["control"] = BusyWriter()
        outcome = task.run("camera_1", "jetson-b", "lab-v1", stop=Steps())
        assert outcome["status"] == "complete"
        assert len(requests) == 2 and requests[0] == requests[1]
    finally:
        task.close()


def test_real_owner_change_during_busy_read_still_blocks_prepare(handoff_lab):
    env = handoff_lab
    task = env.make()
    reader = task.controller["reader"]

    class ConcurrentOwner:
        reads = 0

        def request(self, method, path, payload=None):
            if method == "GET" and path.endswith("/progress"):
                self.reads += 1
                if self.reads == 2:
                    candidate, _ = prepare(env.lab, "jetson-b")
                    activate(env.lab, candidate)
                    return 409, {"error": "owner_changed"}
            return reader.request(method, path, payload)

    try:
        task.controller["reader"] = ConcurrentOwner()
        outcome = task.run("camera_1", "jetson-b", "lab-v1", stop=Steps())
        assert outcome["status"] == "failed" and outcome["last_error"] == "owner_changed"
        assert not env.stops
        assert env.lab.store.camera("camera_1")["active"]["node_id"] == "jetson-b"
    finally:
        task.close()
