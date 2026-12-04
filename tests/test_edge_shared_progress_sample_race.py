"""결과 수신 경합은 허용하되 실제 담당 경계 변경과 만료는 거절한다."""

import copy
import uuid

import pytest

from src.services.edge_orchestrator import RegistryError
from tests.test_edge_ownership import result
from tests.test_edge_shared_partitioned_storage import (  # noqa: F401
    active,
    execute,
    no_external,
)
from tests.test_edge_shared_partitioned_storage import lab as lab
from tests.test_edge_shared_partitioned_storage import store as store


@pytest.mark.parametrize('kind', ['observation', 'event'])
@pytest.mark.parametrize('expired', [False, True])
def test_progress_allows_actual_receive_between_control_reads(store, lab, monkeypatch, kind, expired):
    assignment = active(store, lab)
    original = store.read
    changed, receive_finished, snapshots = False, False, []
    event = result(lab, assignment, 2, kind=kind)

    def read(name):
        nonlocal changed, receive_finished
        answer = original(name)
        if name == 'control':
            snapshots.append((answer[0], copy.deepcopy(answer[0])))
            if not changed:
                changed = True
                lab.clock.now += .1
                response = execute(store, lab, 'receive', 'jetson-b', event)
                assert response['status'] == 'RECORDED'
                receive_finished = True
            elif receive_finished and expired:
                lab.clock.now += 11
        return answer

    monkeypatch.setattr(store, 'read', read)
    progress = store.progress('camera_1')
    assert progress['active']['assignment_id'] == assignment['assignment_id']
    if expired:
        assert progress['latest_result'] is None
    else:
        assert progress['latest_result']['event_id'] == event['event']['event_id']
    if kind == 'observation':
        current = original('control')[0]['state']['assignments'][assignment['assignment_id']]
        # 활성 담당의 준비 표본은 유지하고 최신 관측은 결과 포인터에서 읽는다.
        assert current == snapshots[0][1]['state']['assignments'][assignment['assignment_id']]
    assert all(snapshot == before for snapshot, before in snapshots)


@pytest.mark.parametrize('section,field,value', [
    ('assignment', 'session_id', str(uuid.uuid4())),
    ('assignment', 'activation_id', str(uuid.uuid4())),
    ('assignment', 'epoch', 99),
    ('assignment', 'epoch', True),
    ('assignment', 'sequence_floor', 99),
    ('assignment', 'verified_run', None),
    ('assignment', 'state', 'aborted'),
    ('assignment', 'supervisor_boot_id', str(uuid.uuid4())),
    ('camera', 'pending_id', str(uuid.uuid4())),
    ('camera', 'active_id', None),
    ('camera', 'high_epoch', 99),
    ('state', 'controller_boot_id', str(uuid.uuid4())),
    ('control', 'controller_boot_id', str(uuid.uuid4())),
    ('control', 'started_at', 0),
])
def test_progress_rejects_actual_owner_boundary_change(store, lab, monkeypatch, section, field, value):
    assignment = active(store, lab)
    original, reads = store.read, 0

    def read(name):
        nonlocal reads
        answer = original(name)
        if name == 'control':
            reads += 1
            if reads == 2:
                control = copy.deepcopy(answer[0])
                targets = {'control': control, 'state': control['state'],
                           'camera': control['state']['cameras']['camera_1'],
                           'assignment': control['state']['assignments'][assignment['assignment_id']]}
                targets[section][field] = value
                return control, answer[1] + 1
        return answer

    monkeypatch.setattr(store, 'read', read)
    with pytest.raises(RegistryError, match='owner_changed'):
        store.progress('camera_1')


@pytest.mark.parametrize('which_read', [1, 2])
@pytest.mark.parametrize('corruption', ['missing_control', 'missing_sample', 'bad_row', 'bad_sample_id', 'bad_sample_at'])
def test_progress_never_ignores_malformed_sample_or_missing_control(store, lab, monkeypatch, which_read, corruption):
    assignment = active(store, lab)
    original, reads = store.read, 0

    def read(name):
        nonlocal reads
        answer = original(name)
        if name == 'control':
            reads += 1
            if reads == which_read:
                control = copy.deepcopy(answer[0])
                assignments = control['state']['assignments']
                row = assignments[assignment['assignment_id']]
                if corruption == 'missing_control':
                    control = None
                elif corruption == 'missing_sample':
                    del row['sample_at']
                elif corruption == 'bad_row':
                    assignments[assignment['assignment_id']] = []
                elif corruption == 'bad_sample_id':
                    row['sample_id'] = []
                else:
                    row['sample_at'] = 'invalid'
                return control, answer[1]
        return answer

    monkeypatch.setattr(store, 'read', read)
    with pytest.raises((RegistryError, ValueError)):
        store.progress('camera_1')
