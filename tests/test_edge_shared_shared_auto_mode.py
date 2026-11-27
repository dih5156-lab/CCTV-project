"""공용 모드와 예약의 경합·권한을 실제 정책/모의 etcd에서 확인한다."""
import uuid
from types import SimpleNamespace

import pytest

from src.services.edge_controller_api import EdgeControllerHandler
from src.services.edge_orchestrator import RegistryError
from src.services.edge_shared_owner.etcd_owner_cas import CommitUnknown
from src.services.edge_shared_owner.owner_http_store import SharedOwnerStore
from tests.test_edge_shared_partitioned_storage import store as store  # noqa: F401
from tests.test_edge_shared_prepare_policy import lab as lab  # noqa: F401
from tests.test_edge_shared_prepare_policy import no_external as no_external
from tests.test_edge_shared_prepare_policy import payload


def switch(store, lab, enabled, current=None):
    current = current or store.automatic_mode(lab.store.boot_id)
    return dict(request_id=str(uuid.uuid4()), controller_boot_id=lab.store.boot_id,
                enabled=enabled, expected_revision=current['revision'])


def test_shared_default_restart_and_stale_write(store, lab):
    a = SharedOwnerStore(store, lab.store.boot_id, lab.store)
    b = SharedOwnerStore(store, lab.store.boot_id, lab.store)
    assert a.automatic_mode()['enabled'] is False
    on = switch(store, lab, True)
    assert a.automatic_mode(on)['enabled'] is True
    assert b.automatic_mode()['revision'] == a.automatic_mode()['revision']
    with pytest.raises(RegistryError, match='automatic_mode_changed'):
        b.automatic_mode(dict(on, request_id=str(uuid.uuid4()), enabled=False))
    off = switch(store, lab, False)
    assert b.automatic_mode(off)['enabled'] is False
    assert a.automatic_mode(on)['enabled'] is False
    with pytest.raises(RegistryError, match='request_id_conflict'):
        a.automatic_mode(dict(on, enabled=False))


def test_lost_mode_ack_recovers_without_rewrite(store, lab):
    body = switch(store, lab, True)
    def lost(answer):
        raise TimeoutError('lost')
    store.peer.after = lost
    with pytest.raises(CommitUnknown):
        store.automatic_mode(lab.store.boot_id, body)
    store.peer.after = None
    rev = store.peer.rev
    assert store.automatic_mode(lab.store.boot_id, body)['enabled'] is True
    assert store.peer.rev == rev


@pytest.mark.parametrize('re_enable', [False, True])
def test_off_wins_before_prepare_even_after_on(store, lab, re_enable):
    mode = store.automatic_mode(lab.store.boot_id, switch(store, lab, True))
    body = dict(payload(lab), automatic_revision=mode['revision'])
    store.automatic_mode(lab.store.boot_id, switch(store, lab, False))
    if re_enable:
        store.automatic_mode(lab.store.boot_id, switch(store, lab, True))
    with pytest.raises(RegistryError, match='automatic_mode_changed'):
        store.execute('prepare', 'camera_1', body, request_id=body['request_id'], controller_boot_id=lab.store.boot_id)
    assert not store.read('control')[0]['state']['assignments']


def test_mode_changes_between_read_and_reservation_txn(store, lab, monkeypatch):
    mode = store.automatic_mode(lab.store.boot_id, switch(store, lab, True))
    body = dict(payload(lab), automatic_revision=mode['revision'])
    commit = store._commit
    def race(versions, values):
        if 'control' in values:
            monkeypatch.setattr(store, '_commit', commit)
            store.automatic_mode(lab.store.boot_id, switch(store, lab, False))
        return commit(versions, values)
    monkeypatch.setattr(store, '_commit', race)
    out = store.execute('prepare', 'camera_1', body, request_id=body['request_id'], controller_boot_id=lab.store.boot_id)
    assert out['status'] == 'CONFLICT'
    assert not store.read('control')[0]['state']['assignments']


def test_prepare_wins_and_same_request_drains_after_off(store, lab):
    mode = store.automatic_mode(lab.store.boot_id, switch(store, lab, True))
    body = dict(payload(lab), automatic_revision=mode['revision'])
    first = store.execute('prepare', 'camera_1', body, request_id=body['request_id'], controller_boot_id=lab.store.boot_id)
    store.automatic_mode(lab.store.boot_id, switch(store, lab, False))
    rev = store.peer.rev
    assert store.execute('prepare', 'camera_1', body, request_id=body['request_id'], controller_boot_id=lab.store.boot_id)['response'] == first['response']
    assert store.peer.rev == rev


def test_api_mode_role_cannot_be_replaced_by_control_or_reader(store, lab):
    h = EdgeControllerHandler.__new__(EdgeControllerHandler)
    h.server = SimpleNamespace(ownership=SharedOwnerStore(store, lab.store.boot_id, lab.store),
                               role_tokens={'automatic_mode':'limited', 'control':'control'}, reader_token='reader')
    h.path = '/v1/orchestration/automatic-mode'
    h._body = lambda: switch(store, lab, True)
    responses = []
    h._respond = lambda code, data: responses.append((code, data))
    for token in ['reader', 'control', 'invalid']:
        h.headers = {'Authorization':'Bearer '+token}
        h._dispatch('POST')
        assert responses[-1][0] == 401
    h.headers = {'Authorization':'Bearer limited'}
    h._dispatch('POST')
    assert responses[-1][0] == 200 and responses[-1][1]['enabled']
    h.path='/v1/cameras/camera_1/prepare'
    h._dispatch('POST')
    assert responses[-1][0] == 401
    h.path='/v1/orchestration/automatic-mode/status'
    h.headers={'Authorization':'Bearer reader'}
    h._dispatch('GET')
    assert responses[-1][0] == 200


def test_automatic_role_requires_mode_and_cannot_modify_manual_assignment(store, lab):
    h = EdgeControllerHandler.__new__(EdgeControllerHandler)
    shared=SharedOwnerStore(store, lab.store.boot_id, lab.store)
    h.server=SimpleNamespace(ownership=shared, role_tokens={'control':'manual','automatic_handoff':'auto'})
    h.headers={'Authorization':'Bearer auto'}
    responses=[]
    h._respond=lambda code, body: responses.append((code,body))
    body=payload(lab)
    h._body=lambda: body
    h.path='/v1/cameras/camera_1/prepare'
    h._dispatch('POST')
    assert responses[-1] == (400, {'error':'automatic_revision_required'})
    manual=shared.prepare('camera_1', body)
    h.path='/v1/assignments/'+manual['assignment_id']+'/abort'
    h._dispatch('POST')
    assert responses[-1][0] == 403
    h.path='/v1/orchestration/automatic-mode'
    h._dispatch('POST')
    assert responses[-1][0] == 401


def test_automatic_assignment_marker_and_bad_mode_fail_closed(store, lab):
    shared=SharedOwnerStore(store,lab.store.boot_id,lab.store)
    mode=shared.automatic_mode(switch(store,lab,True))
    assigned=shared.prepare('camera_1',dict(payload(lab),automatic_revision=mode['revision']))
    shared.authorize_automatic_assignment(assigned['assignment_id'])
    current,rev=store.read('automatic-mode')
    store._commit({'automatic-mode':rev},{'automatic-mode':dict(current,enabled='false')})
    with pytest.raises(RegistryError,match='owner_store_unavailable'):
        shared.automatic_mode()


@pytest.mark.parametrize('value',[True,1,'-1','01','9'*20])
def test_invalid_expected_revision_rejected(store,lab,value):
    body=switch(store,lab,True)
    body['expected_revision']=value
    with pytest.raises(RegistryError):
        store.automatic_mode(lab.store.boot_id,body)
    assert store.read('automatic-mode') == (None,0)


def test_committed_mode_then_same_boot_read_race_succeeds(store,lab,monkeypatch):
    body=switch(store,lab,True)
    read=store.read
    reads=0
    def racing(suffix):
        nonlocal reads
        value,rev=read(suffix)
        if suffix=='control':
            reads+=1
            if reads==3:
                store._commit({'control':rev},{'control':value})
                return read(suffix)
        return value,rev
    monkeypatch.setattr(store,'read',racing)
    assert store.automatic_mode(lab.store.boot_id,body)['acknowledged_request_id']==body['request_id']
    assert read('automatic-mode')[0]['enabled'] is True
    monkeypatch.setattr(store,'read',read)
    assert store.automatic_mode(lab.store.boot_id,body)['acknowledged_request_id']==body['request_id']


@pytest.mark.parametrize('damaged', ['missing', 'type', 'outer_boot', 'state_boot', 'state_type'])
@pytest.mark.parametrize('at_read', [1, 2])
def test_mode_get_rejects_changed_or_invalid_control(store, lab, monkeypatch, damaged, at_read):
    read = store.read
    count = 0
    def changed(suffix):
        nonlocal count
        value, rev = read(suffix)
        if suffix == 'control':
            count += 1
            if count == at_read:
                if damaged == 'missing':
                    value = None
                elif damaged == 'type':
                    value = []
                elif damaged == 'outer_boot':
                    value = dict(value, controller_boot_id=str(uuid.uuid4()))
                elif damaged == 'state_boot':
                    value = dict(value, state=dict(value['state'], controller_boot_id=str(uuid.uuid4())))
                else:
                    value = dict(value, state=None)
        return value, rev
    monkeypatch.setattr(store, 'read', changed)
    with pytest.raises(RegistryError, match='stale_controller_boot'):
        store.automatic_mode(lab.store.boot_id)


def test_committed_mode_then_boot_change_preserves_request(store, lab, monkeypatch):
    body = switch(store, lab, True)
    read = store.read
    count = 0
    def changed(suffix):
        nonlocal count
        value, rev = read(suffix)
        if suffix == 'control':
            count += 1
            if count == 3:
                value = dict(value, controller_boot_id=str(uuid.uuid4()))
        return value, rev
    monkeypatch.setattr(store, 'read', changed)
    with pytest.raises(RegistryError, match='automatic_mode_refresh_required') as error:
        store.automatic_mode(lab.store.boot_id, body)
    assert error.value.status == 503
    assert read('automatic-mode')[0]['enabled'] is True
    monkeypatch.setattr(store, 'read', read)
    assert store.automatic_mode(lab.store.boot_id, body)['acknowledged_request_id'] == body['request_id']
