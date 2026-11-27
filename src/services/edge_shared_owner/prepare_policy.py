"""기존 prepare 정책을 전역 제어 상태 CAS에 연결하는 격리 후보."""

import json
import uuid
from types import SimpleNamespace

from src.services.edge_orchestrator import RegistryError, _fields, _identifier, _number
from src.services.edge_ownership import EdgeOwnershipStore, _encode, _epoch, _uuid


def plan_prepare(snapshot, camera, payload, registry, *, clock, stale_after=10):
    """현재 담당은 보존하고 pending만 만든다. 결과는 아직 저장/실행 승인이 아니다."""
    snapshot, payload = json.loads(_encode(snapshot)), json.loads(_encode(payload))
    _identifier(camera)
    _fields(payload, {'request_id','controller_boot_id','node_id','manifest_id',
                      'supervisor_boot_id','expected_assignment_id','expected_epoch'})
    _identifier(payload['request_id'])
    _fields(snapshot, {'camera_id','controller_boot_id','cameras','assignments'} |
            ({'results'} if 'results' in snapshot else set()))
    if snapshot['camera_id'] != 'control' or type(snapshot['cameras']) is not dict or type(snapshot['assignments']) is not dict:
        raise ValueError('invalid global owner snapshot')
    _uuid(snapshot['controller_boot_id'])
    if payload['controller_boot_id'] != snapshot['controller_boot_id']:
        raise RegistryError(409, 'stale_controller_boot')
    for field in ('node_id','manifest_id'):
        _identifier(payload[field])
    _uuid(payload['supervisor_boot_id'])
    if payload['expected_assignment_id'] is not None:
        _uuid(payload['expected_assignment_id'])
    _epoch(payload['expected_epoch'], zero=True)
    # 신뢰된 저장소라도 핵심 참조가 손상됐으면 빈 담당으로 간주하지 않는다.
    for name, row in snapshot['cameras'].items():
        _identifier(name)
        _fields(row, {'high_epoch','active_id','pending_id'})
        _epoch(row['high_epoch'], zero=True)
        for key, state in (('active_id','active'),('pending_id','preparing')):
            if row[key] is not None:
                assignment = snapshot['assignments'][_uuid(row[key])]
                if assignment['camera_id'] != name or assignment['state'] != state or assignment['epoch'] > row['high_epoch']:
                    raise ValueError('invalid owner reference')
    for aid, row in snapshot['assignments'].items():
        _uuid(aid)
        if row['assignment_id'] != aid or row['state'] not in ('preparing','active','retired','aborted'):
            raise ValueError('invalid assignment snapshot')
        _identifier(row['camera_id'])
        _identifier(row['node_id'])
        _epoch(row['epoch'])
    current = snapshot['cameras'].get(camera, {'high_epoch':0,'active_id':None,'pending_id':None})
    active = snapshot['assignments'][current['active_id']] if current['active_id'] else None
    if (active['assignment_id'] if active else None, active['epoch'] if active else 0) != (payload['expected_assignment_id'], payload['expected_epoch']):
        raise RegistryError(409, 'owner_changed')
    if current['pending_id'] is not None:
        raise RegistryError(409, 'preparation_in_progress')
    if any(a['node_id'] == payload['node_id'] and a['camera_id'] != camera and a['state'] == 'preparing'
           for a in snapshot['assignments'].values()):
        raise RegistryError(409, 'target_preparation_in_progress')
    _number(stale_after, 300)
    if stale_after <= 0:
        raise ValueError('stale_after must be positive')
    context = SimpleNamespace(registry=registry, clock=clock, stale_after=stale_after)
    service = EdgeOwnershipStore._service(context, payload['node_id'], camera)
    if (service['camera_id'],service['manifest_id'],service['supervisor_boot_id']) != (camera,payload['manifest_id'],payload['supervisor_boot_id']):
        raise RegistryError(409, 'node_manifest_changed')
    epoch = _epoch(max(current['high_epoch'], service['epoch']) + 1)
    aid, activation = str(uuid.uuid4()), str(uuid.uuid4())
    if aid in snapshot['assignments']:
        raise ValueError('assignment ID collision')
    response = dict(assignment_id=aid, camera_id=camera, epoch=epoch, node_id=payload['node_id'],
                    supervisor_boot_id=payload['supervisor_boot_id'], manifest_id=payload['manifest_id'],
                    session_id=None, activation_id=activation, sequence_floor=None, state='preparing',
                    expected_id=payload['expected_assignment_id'], expected_epoch=payload['expected_epoch'],
                    verified_run=None, prepared_at=clock(), activated_at=None, sample_id=None, sample_at=None)
    snapshot['assignments'][aid] = response
    snapshot['cameras'][camera] = dict(current, high_epoch=epoch, pending_id=aid)
    _encode(snapshot)
    return snapshot, response
