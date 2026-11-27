"""실제 자동 선택·인계·공용 저장 정책을 외부 장비 없이 연결한다."""
import uuid

import pytest

from src.services.edge_shared_owner.owner_http_store import SharedOwnerStore
from src.services.edge_shared_owner.partitioned_storage import (
    PartitionedStore,
    sequence_key,
)
from tests.test_edge_auto_handoff import automatic as automatic  # noqa: F401
from tests.test_edge_auto_handoff import warmup
from tests.test_edge_handoff import Steps  # noqa: F401
from tests.test_edge_handoff import handoff_lab as handoff_lab
from tests.test_edge_ownership import lab as lab  # noqa: F401
from tests.test_edge_shared_etcd_owner_cas import Gateway
from tests.test_edge_shared_prepare_policy import (
    no_external as no_external,  # noqa: F401
)


@pytest.fixture
def shared_runner(automatic, monkeypatch):
    env = automatic
    original = env.lab.store
    peer = Gateway()
    peer.data.clear()
    store = PartitionedStore(peer, '123', original.registry, clock=original.clock)
    store.initialize_empty(original.boot_id, original.started_at)
    control, rev = store.read('control')
    control['state']['cameras'] = {r['camera_id']: {k:r[k] for k in ('high_epoch','active_id','pending_id')}
                                  for r in original.db.execute('SELECT * FROM cameras')}
    control['state']['assignments'] = {r['assignment_id']:dict(r) for r in original.db.execute('SELECT * FROM assignments')}
    writes = {'control':control}
    for r in original.db.execute('SELECT * FROM results'):
        row = dict(r)
        writes['results/'+r['event_id']] = row
        writes[sequence_key(row)] = {'event_id':r['event_id']}
        writes['progress/'+r['assignment_id']] = {k:r[k] for k in ('event_id','event_sequence','expires_at')}
    store._commit({'control':rev}, writes)
    shared = SharedOwnerStore(store, original.boot_id, original)
    monkeypatch.setattr(env.lab, 'store', shared)
    task = env.make_auto()
    task.shared_mode = True
    request = task.controller['reader'].request
    def routed(method, path, body=None):
        if path == '/v1/orchestration/automatic-mode/status':
            return 200, shared.automatic_mode()
        return request(method, path, body)
    monkeypatch.setattr(task.controller['reader'], 'request', routed)
    def mode(enabled):
        before = shared.automatic_mode()
        return shared.automatic_mode(dict(request_id=str(uuid.uuid4()), enabled=enabled,
                expected_revision=before['revision'], controller_boot_id=shared.boot_id))
    return env, task, shared, mode


def test_off_blocks_then_on_uses_load_choice_and_shared_prepare(shared_runner):
    env, task, shared, mode = shared_runner
    assert task.step(Steps())['reason'] == 'shared_mode_off'
    assert env.calls == []
    mode(True)
    warmup(env, task)
    assert task.step(Steps())['status'] == 'complete'
    assert shared.camera('camera_1')['active']['node_id'] == 'jetson-b'
    assert task.decision['automatic_revision']


def test_off_before_remote_prepare_preserves_a(shared_runner, monkeypatch):
    env, task, shared, mode = shared_runner
    mode(True)
    warmup(env, task)
    execute = task._execute
    def off(stop):
        mode(False)
        return execute(stop)
    monkeypatch.setattr(task, '_execute', off)
    out = task.step(Steps())
    assert out['status'] == 'failed'
    assert out['outcome']['last_error'] == 'automatic_mode_changed'
    assert shared.camera('camera_1')['active']['node_id'] == 'jetson-a'
    assert not env.commands


def test_off_after_shared_prepare_still_finishes_handoff(shared_runner):
    env, task, shared, mode = shared_runner
    mode(True)
    warmup(env, task)
    def off(node, method, path, payload, answer):
        if node is None and method == 'POST' and path.endswith('/prepare'):
            mode(False)
    env.after_request = off
    assert task.step(Steps())['status'] == 'complete'
    assert shared.camera('camera_1')['active']['node_id'] == 'jetson-b'
    assert len(env.stops) == 1
    assert task.step(Steps())['reason'] == 'shared_mode_off'


def test_off_during_failed_active_target_requires_review_not_new_rollback(shared_runner):
    env, task, shared, mode = shared_runner
    mode(True)
    warmup(env, task)
    def fail(node, method, path, payload, answer):
        if node is None and method == 'POST' and path.endswith('/activate'):
            env.lab.nodes['jetson-b']['report']['service'].update(status='error', ready=False)
            mode(False)
    env.after_request = fail
    out = task.step(Steps())
    assert out['status'] == 'reconcile_required'
    assert out['outcome']['last_error'] == 'automatic_mode_changed'
    assert shared.camera('camera_1')['pending'] is None
