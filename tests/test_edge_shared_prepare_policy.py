"""기존 SQLite prepare와 후보 판단을 동일 입력으로 대조한다."""

import copy
import socket
import subprocess
import uuid

import pytest

from src.services.edge_orchestrator import RegistryError
from src.services.edge_shared_owner.prepare_policy import plan_prepare
from tests.test_edge_ownership import activate, prepare
from tests.test_edge_ownership import lab as lab


@pytest.fixture(autouse=True)
def no_external(monkeypatch):
    def denied(*args, **kwargs):
        raise AssertionError('external execution forbidden')
    monkeypatch.setattr(socket.socket, 'connect', denied)
    monkeypatch.setattr(socket.socket, 'bind', denied)
    monkeypatch.setattr(subprocess, 'Popen', denied)


def snapshot(lab):
    return dict(camera_id='control', controller_boot_id=lab.store.boot_id,
                cameras={r['camera_id']:{k:r[k] for k in ('high_epoch','active_id','pending_id')}
                         for r in lab.store.db.execute('SELECT * FROM cameras')},
                assignments={r['assignment_id']:dict(r) for r in lab.store.db.execute('SELECT * FROM assignments')})


def payload(lab):
    return dict(request_id=str(uuid.uuid4()), controller_boot_id=lab.store.boot_id,
                node_id='jetson-b', manifest_id='lab-v1',
                supervisor_boot_id=lab.nodes['jetson-b']['report']['service']['supervisor_boot_id'],
                expected_assignment_id=None, expected_epoch=0)


def plan(lab, body, state=None):
    return plan_prepare(snapshot(lab) if state is None else state, 'camera_1', body,
                        lab.registry, clock=lambda:lab.clock.now)


def test_prepare_matches_original_without_mutating_input(lab, monkeypatch):
    body, before = payload(lab), snapshot(lab)
    ids = [uuid.uuid4(), uuid.uuid4()]
    it = iter(ids)
    monkeypatch.setattr(uuid, 'uuid4', lambda:next(it))
    state, result = plan(lab, body, before)
    assert snapshot(lab) == before
    it = iter(ids)
    original = lab.store.prepare('camera_1', body)
    assert result == original and state == snapshot(lab)


def test_existing_active_owner_is_preserved(lab):
    first,_ = prepare(lab,'jetson-a')
    active,_ = activate(lab,first)
    body = dict(payload(lab),expected_assignment_id=active['assignment_id'],expected_epoch=active['epoch'])
    state, response = plan(lab,body)
    assert state['cameras']['camera_1']['active_id'] == active['assignment_id']
    assert response['epoch'] > active['epoch'] and response['state'] == 'preparing'


@pytest.mark.parametrize('field,value,code', [
    ('controller_boot_id','wrong','stale_controller_boot'),
    ('expected_epoch',99,'owner_changed'), ('expected_epoch',True,'invalid_epoch'),
    ('node_id','../b','invalid_identifier'),('manifest_id','other','node_manifest_changed')])
def test_rejections_match_product(lab,field,value,code):
    body = dict(payload(lab), **{field:value})
    for call in (lambda:plan(lab,body),lambda:lab.store.prepare('camera_1',body)):
        with pytest.raises(RegistryError) as e:
            call()
        assert e.value.code == code


def test_same_camera_pending_matches_product(lab):
    prepare(lab,'jetson-b')
    for call in (lambda:plan(lab,payload(lab)),lambda:lab.store.prepare('camera_1',payload(lab))):
        with pytest.raises(RegistryError) as e:
            call()
        assert e.value.code == 'preparation_in_progress'


def test_cross_camera_target_pending_matches_product(lab):
    prepare(lab,'jetson-b')
    with lab.store.db:
        lab.store.db.execute("UPDATE cameras SET camera_id='camera_2'")
        lab.store.db.execute("UPDATE assignments SET camera_id='camera_2'")
    body = payload(lab)
    for call in (lambda:plan(lab,body),lambda:lab.store.prepare('camera_1',body)):
        with pytest.raises(RegistryError) as e:
            call()
        assert e.value.code == 'target_preparation_in_progress'


def test_stale_observation_matches_product(lab):
    lab.clock.now += 11
    body = payload(lab)
    for call in (lambda:plan(lab,body),lambda:lab.store.prepare('camera_1',body)):
        with pytest.raises(RegistryError) as e:
            call()
        assert e.value.code == 'node_observation_stale'


def test_corrupted_reference_is_not_unassigned(lab):
    first,_ = prepare(lab,'jetson-a')
    state = snapshot(lab)
    state['assignments'][first['assignment_id']]['state'] = 'retired'
    before = copy.deepcopy(state)
    with pytest.raises(ValueError,match='reference'):
        plan(lab,payload(lab),state)
    assert state == before
