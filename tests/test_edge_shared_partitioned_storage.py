"""결과 분리, 명령 복구, 빈 저장소 초기화와 CAS 충돌을 검증한다."""

import base64
import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from src.services.edge_orchestrator import RegistryError
from src.services.edge_shared_owner.etcd_owner_cas import CommitUnknown, encode
from src.services.edge_shared_owner.partitioned_storage import (
    PREFIX,
    PartitionedStore,
    sequence_key,
)
from tests.test_edge_ownership import observed, result
from tests.test_edge_shared_etcd_owner_cas import Gateway
from tests.test_edge_shared_prepare_policy import lab as lab
from tests.test_edge_shared_prepare_policy import no_external, payload  # noqa: F401


@pytest.fixture
def store(lab):
    gateway = Gateway()
    gateway.data.clear()
    store = PartitionedStore(gateway, '123', lab.registry, clock=lambda:lab.clock.now)
    assert store.initialize_empty(lab.store.boot_id, lab.store.started_at) == 2
    return store


def execute(store, lab, op, identity, value, request=None):
    return store.execute(op, identity, value, request_id=request or (
        value.get('request_id', str(uuid.uuid4())) if isinstance(value, dict) else str(uuid.uuid4())),
        controller_boot_id=lab.store.boot_id)


def active(store, lab):
    assignment = execute(store, lab, 'prepare', 'camera_1', payload(lab))['response']
    service = observed(lab, assignment)
    sample = result(lab, assignment, 1, kind='observation', activation=False)
    assert execute(store, lab, 'receive', 'jetson-b', sample)['response']['decision'] == 'observed'
    body = dict(request_id=str(uuid.uuid4()), controller_boot_id=lab.store.boot_id,
                session_id=service['session_id'], activation_id=assignment['activation_id'], sequence_floor=1)
    return execute(store, lab, 'activate', assignment['assignment_id'], body)['response']


def test_result_history_is_outside_control_and_consumption_works(store, lab):
    assignment = active(store, lab)
    control_size = len(json.dumps(store.read('control')[0]))
    # 전체 이력은 32KiB를 넘겨도 단일 제어 상태는 커지지 않는다.
    for i in range(2, 62):
        event = result(lab, assignment, i)
        response = execute(store, lab, 'receive', 'jetson-b', event)
        assert response['status'] == 'RECORDED' and response['response']['decision'] == 'accepted'
    control = store.read('control')[0]
    assert 'results' not in control['state'] and len(json.dumps(control)) == control_size
    rows = [base64.b64decode(v[0]) for k,v in store.peer.data.items()
            if base64.b64decode(k).decode().startswith(PREFIX+'results/')]
    assert sum(map(len, rows)) > 32768 and len(rows) == 61
    ack = response['response']
    assert execute(store, lab, 'consume', ack['event_id'], ack['sha256'])['response']['consumed']


def test_large_owner_history_keeps_individual_result_limits(store, lab):
    from src.services.edge_ownership import _encode
    assignment = active(store, lab)
    control, revision = store.read('control')
    # 실장비처럼 이력이 커져도 개별 결과의 합산 크기로 접수·조회가 막히면 안 된다.
    while len(_encode(control).encode()) < 44000:
        epoch = control['state']['cameras']['camera_1']['high_epoch'] + 1
        retired = dict(control['state']['assignments'][assignment['assignment_id']],
                       assignment_id=str(uuid.uuid4()), epoch=epoch, state='retired')
        control['state']['assignments'][retired['assignment_id']] = retired
        control['state']['cameras']['camera_1']['high_epoch'] = epoch
    assert store._commit({'control': revision}, {'control': control})
    before = store.read('control')
    event = result(lab, assignment, 2)
    event['event']['detail'] = 'x' * 6000
    saved = execute(store, lab, 'receive', 'jetson-b', event)['response']
    assert saved['decision'] == 'accepted'
    assert store.progress('camera_1')['latest_result']['event_id'] == event['event']['event_id']
    assert store.receipt('jetson-b', event['event']['event_id']) == saved
    assert execute(store, lab, 'consume', saved['event_id'], saved['sha256'])['response']['consumed']
    assert store.read('control') == before
    oversized = result(lab, assignment, 3)
    oversized['event']['detail'] = 'x' * 49152
    with pytest.raises(RegistryError, match='result_too_large'):
        execute(store, lab, 'receive', 'jetson-b', oversized)
    assert store.read('control') == before


def test_progress_keeps_accepted_event_when_observation_arrives_out_of_order(store, lab):
    owner = active(store, lab)
    def receive(seq, kind):
        return execute(store, lab, 'receive', 'jetson-b', result(lab, owner, seq, kind=kind))['response']

    assert receive(10, 'observation')['decision'] == 'observed'
    assert store.progress('camera_1')['latest_accepted_result'] is None
    assert receive(13, 'observation')['decision'] == 'observed'
    accepted = receive(12, 'event')
    assert receive(11, 'event')['decision'] == 'accepted'
    progress = store.progress('camera_1')
    assert progress['latest_result']['event_sequence'] == 13
    proof = progress['latest_accepted_result']
    assert (proof['event_id'], proof['decision'], proof['reason']) == (accepted['event_id'], 'accepted', 'current_owner')
    lab.clock.now += 11
    assert store.progress('camera_1')['latest_accepted_result'] is None


def test_event_duplicate_and_sequence_conflict_survive_new_client(store, lab):
    assignment = active(store, lab)
    event = result(lab, assignment, 2)
    first = execute(store, lab, 'receive', 'jetson-b', event)
    reopened = PartitionedStore(store.peer, '123', lab.registry, clock=lambda:lab.clock.now)
    assert execute(reopened, lab, 'receive', 'jetson-b', event)['response'] == first['response']
    with pytest.raises(RegistryError, match='sequence_conflict'):
        execute(reopened, lab, 'receive', 'jetson-b', result(lab, assignment, 2))
    event['event']['confidence'] = 0.1
    with pytest.raises(RegistryError, match='event_id_conflict'):
        execute(reopened, lab, 'receive', 'jetson-b', event)


@pytest.mark.parametrize('kind,decision', [('event', 'accepted'), ('observation', 'observed')])
def test_active_results_preserve_control_revision_and_keep_cas_guard(store, lab, kind, decision):
    assignment = active(store, lab)
    before = store.read('control')
    event = result(lab, assignment, 2, kind=kind)
    saved = execute(store, lab, 'receive', 'jetson-b', event)
    assert saved['response']['decision'] == decision
    assert store.read('control') == before
    transaction = store.peer.calls[-2][1]
    assert any(c['key'] == encode(PREFIX + 'control') for c in transaction['compare'])
    assert all(p['request_put']['key'] != encode(PREFIX + 'control') for p in transaction['success'])
    assert store.progress('camera_1')['latest_result']['event_id'] == event['event']['event_id']


@pytest.mark.parametrize('kind,decision', [('event', 'accepted'), ('observation', 'observed')])
def test_independent_camera_results_commit_concurrently(store, lab, kind, decision):
    first = active(store, lab)
    lab.nodes['jetson-a']['report']['service']['camera_id'] = 'camera_2'
    body = dict(payload(lab), node_id='jetson-a',
                supervisor_boot_id=lab.nodes['jetson-a']['report']['service']['supervisor_boot_id'])
    second = execute(store, lab, 'prepare', 'camera_2', body)['response']
    service = observed(lab, second)
    sample = result(lab, second, 1, kind='observation', activation=False)
    sample['event']['camera_id'] = sample['edge']['camera_id'] = 'camera_2'
    assert execute(store, lab, 'receive', 'jetson-a', sample)['response']['decision'] == 'observed'
    activate = dict(request_id=str(uuid.uuid4()), controller_boot_id=lab.store.boot_id,
                    session_id=service['session_id'], activation_id=second['activation_id'], sequence_floor=1)
    second = execute(store, lab, 'activate', second['assignment_id'], activate)['response']
    events = [result(lab, assignment, 2, kind=kind) for assignment in (first, second)]
    events[1]['event']['camera_id'] = events[1]['edge']['camera_id'] = 'camera_2'
    revision = store.read('control')[1]
    store.peer.barrier = Barrier(2)
    with ThreadPoolExecutor(max_workers=2) as pool:
        saved = list(pool.map(lambda event: execute(store, lab, 'receive', event['edge']['node_id'], event), events))
    assert all(item['status'] == 'RECORDED' and item['response']['decision'] == decision for item in saved)
    assert store.read('control')[1] == revision


def test_result_commit_still_rejects_changed_owner_revision(store, lab, monkeypatch):
    assignment = active(store, lab)
    commit = store._commit
    def changed(versions, writes):
        control, revision = store.read('control')
        assert versions['control'] == revision and 'control' not in writes
        control['state']['cameras']['camera_1']['active_id'] = None
        assert commit({'control': revision}, {'control': control})
        return commit(versions, writes)
    monkeypatch.setattr(store, '_commit', changed)
    event = result(lab, assignment, 2)
    assert execute(store, lab, 'receive', 'jetson-b', event)['status'] == 'CONFLICT'
    assert store.read('results/' + event['event']['event_id'])[0] is None


def test_lost_commit_response_recovers_original_assignment(store, lab):
    body = payload(lab)
    def lost(answer):
        raise TimeoutError('lost committed reply')
    store.peer.after = lost
    with pytest.raises(CommitUnknown):
        execute(store, lab, 'prepare', 'camera_1', body)
    store.peer.after = None
    first = execute(store, lab, 'prepare', 'camera_1', body)
    again = execute(store, lab, 'prepare', 'camera_1', body)
    assert first == again and store.peer.rev == 3


def test_bootstrap_does_not_reset_existing_or_partially_missing_state(store, lab):
    assert store.initialize_empty(str(uuid.uuid4()), lab.clock.now) is None
    del store.peer.data[encode(PREFIX+'control')]
    assert store.initialize_empty(str(uuid.uuid4()), lab.clock.now) is None
    with pytest.raises(ValueError, match='bootstrap'):
        execute(store, lab, 'prepare', 'camera_1', payload(lab))


def test_new_request_cannot_change_shared_boot(store, lab):
    with pytest.raises(RegistryError, match='stale_controller_boot'):
        store.execute('prepare', 'camera_1', payload(lab), request_id='new',
                      controller_boot_id=str(uuid.uuid4()))
    assert store.peer.rev == 2


def test_concurrent_prepare_exactly_one_commit(store, lab):
    store.peer.barrier = Barrier(2)
    bodies = [payload(lab), payload(lab)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = list(pool.map(lambda b:execute(store, lab, 'prepare', 'camera_1', b), bodies))
    assert sorted(r['status'] for r in responses) == ['CONFLICT','RECORDED']
    assert store.peer.rev == 3


def test_sequence_orphan_fails_closed(store, lab):
    assignment = active(store, lab)
    event = result(lab, assignment, 2)
    key = encode(PREFIX+sequence_key(event['edge']))
    store.peer.data[key] = (encode(json.dumps({'event_id':str(uuid.uuid4())})), store.peer.rev)
    with pytest.raises(ValueError, match='without result'):
        execute(store, lab, 'receive', 'jetson-b', event)


def test_wrong_cluster_read_never_writes(store, lab):
    store.peer.cluster = '999'
    before = store.peer.rev
    with pytest.raises(ValueError, match='cluster'):
        execute(store, lab, 'prepare', 'camera_1', payload(lab))
    assert store.peer.rev == before


def test_request_payload_conflict_is_not_duplicate(store, lab):
    body = payload(lab)
    execute(store, lab, 'prepare', 'camera_1', body)
    body['expected_epoch'] = False
    with pytest.raises(RegistryError, match='request_id_conflict'):
        execute(store, lab, 'prepare', 'camera_1', body)


def test_no_ack_on_malformed_commit_response(store, lab):
    store.peer.after = lambda answer:(200,dict(header=answer['header'],succeeded=True,responses=[]))
    with pytest.raises(CommitUnknown):
        execute(store, lab, 'prepare', 'camera_1', payload(lab))


def test_sequence_cannot_point_to_other_execution(store, lab):
    assignment = active(store, lab)
    event = result(lab, assignment, 2)
    execute(store, lab, 'receive', 'jetson-b', event)
    new = result(lab, assignment, 3)
    key = encode(PREFIX+sequence_key(new['edge']))
    store.peer.data[key] = (encode(json.dumps({'event_id':event['event']['event_id']})), store.peer.rev)
    with pytest.raises(ValueError, match='sequence result mismatch'):
        execute(store, lab, 'receive', 'jetson-b', new)


def test_value_size_boundary_roundtrips(store):
    value = {'x':'a' * (49152 - 8)}
    assert store._commit({'boundary':0}, {'boundary':value})
    assert store.read('boundary')[0] == value


def test_oversize_value_is_rejected_before_any_request(store):
    before = len(store.peer.calls)
    with pytest.raises(RegistryError, match='result_too_large'):
        store._commit({'too-big':0}, {'too-big':{'x':'a' * (49152 - 7)}})
    assert len(store.peer.calls) == before
    assert encode(PREFIX+'too-big') not in store.peer.data


def test_progress_read_rejects_concurrent_control_change(store, lab, monkeypatch):
    active(store, lab)
    original = store.read
    changed = False
    def read(name):
        nonlocal changed
        answer = original(name)
        if name == 'control' and not changed:
            changed = True
            key = encode(PREFIX+'control')
            updated = json.loads(json.dumps(answer[0]))
            updated['state']['cameras']['camera_1']['high_epoch'] += 1
            store.peer.rev += 1
            store.peer.data[key] = (encode(json.dumps(updated)), store.peer.rev)
        return answer
    monkeypatch.setattr(store, 'read', read)
    with pytest.raises(RegistryError, match='owner_changed'):
        store.progress('camera_1')


def test_progress_checks_freshness_after_last_remote_read(store, lab, monkeypatch):
    assignment = active(store, lab)
    execute(store, lab, 'receive', 'jetson-b', result(lab, assignment, 2))
    assert store.progress('camera_1')['latest_result'] is not None
    original = store.read
    reads = 0
    def delayed(key):
        nonlocal reads
        answer = original(key)
        if key == 'control':
            reads += 1
            if reads == 2:
                lab.clock.now += 11
        return answer
    monkeypatch.setattr(store, 'read', delayed)
    assert store.progress('camera_1')['latest_result'] is None


def test_receive_request_keeps_hash_and_original_receipt(store, lab):
    assignment = active(store, lab)
    event = result(lab, assignment, 2)
    request = "compact-receive"
    first = execute(store, lab, 'receive', 'jetson-b', event, request)
    saved, rev = store.read('requests/' + request)
    assert set(saved) == {'command_sha256', 'response'}
    assert len(saved['command_sha256']) == 64
    row, _ = store.read('results/' + event['event']['event_id'])
    assert json.loads(row['body']) == event
    assert store.receipt('jetson-b', event['event']['event_id']) == first['response']
    # 응답 유실 후 재시도는 새 쓰기 없이 동일 영수증으로 복구한다.
    assert execute(store, lab, 'receive', 'jetson-b', event, request) == first
    assert store.peer.rev == rev
    event['event']['confidence'] = 0.1
    with pytest.raises(RegistryError, match='request_id_conflict'):
        execute(store, lab, 'receive', 'jetson-b', event, request)


def test_legacy_receive_request_remains_replayable(store, lab):
    assignment = active(store, lab)
    event = result(lab, assignment, 2)
    request = "legacy-receive"
    first = execute(store, lab, 'receive', 'jetson-b', event, request)
    saved, rev = store.read('requests/' + request)
    old = dict(command=dict(operation='receive', identity='jetson-b', payload=event,
                           controller_boot_id=lab.store.boot_id), response=saved['response'])
    store.peer.data[encode(PREFIX + 'requests/' + request)] = (encode(json.dumps(old)), rev)
    assert execute(store, lab, 'receive', 'jetson-b', event, request) == first
    assert store.peer.rev == rev


def test_repeated_handoffs_past_80_epochs_keep_control_bounded_and_preserve_history(store, lab):
    from src.services.edge_ownership import _encode
    from src.services.edge_shared_owner.control_history_policy import (
        MAX_INLINE_ASSIGNMENTS,
        TARGET_CONTROL_BYTES,
    )

    current = active(store, lab)
    all_created = {current['assignment_id']: current}
    # A와 B 사이에서 85회 이상 연속 인계·취소를 반복해도 48KiB 한도에 걸리지 않아야 한다.
    for turn in range(85):
        node = 'jetson-a' if turn % 2 == 0 else 'jetson-b'
        boot = lab.nodes[node]['report']['service']['supervisor_boot_id']
        prep_body = dict(
            payload(lab),
            node_id=node,
            supervisor_boot_id=boot,
            expected_assignment_id=current['assignment_id'],
            expected_epoch=current['epoch'],
        )
        candidate = execute(store, lab, 'prepare', 'camera_1', prep_body)['response']
        if turn % 17 == 0:
            aborted = execute(
                store,
                lab,
                'abort',
                candidate['assignment_id'],
                {'request_id': str(uuid.uuid4()), 'controller_boot_id': lab.store.boot_id},
            )['response']
            all_created[aborted['assignment_id']] = aborted
            continue
        service = observed(lab, candidate)
        obs = result(lab, candidate, 1, kind='observation', activation=False)
        assert execute(store, lab, 'receive', node, obs)['response']['decision'] == 'observed'
        act_body = dict(
            request_id=str(uuid.uuid4()),
            controller_boot_id=lab.store.boot_id,
            session_id=service['session_id'],
            activation_id=candidate['activation_id'],
            sequence_floor=1,
        )
        previous_id = current['assignment_id']
        current = execute(store, lab, 'activate', candidate['assignment_id'], act_body)['response']
        all_created[previous_id] = dict(all_created[previous_id], state='retired', verified_run=None)
        all_created[current['assignment_id']] = current

    control, control_rev = store.read('control')
    control_bytes = len(_encode(control).encode())
    assert control_bytes <= TARGET_CONTROL_BYTES < 49152
    inline = control['state']['assignments']
    assert len(inline) <= MAX_INLINE_ASSIGNMENTS
    # 현재 active와 직전 expected_id는 항상 인라인에 고정된다.
    assert current['assignment_id'] in inline
    assert current['expected_id'] in inline
    progress = store.progress('camera_1')
    assert progress['previous_assignment']['assignment_id'] == current['expected_id']

    # 모든 과거 배정은 인라인 또는 assignments/<id>에 삭제 없이 보존된다.
    archived_ids = set()
    for aid in all_created:
        if aid not in inline:
            saved_row, _ = store.read('assignments/' + aid)
            assert saved_row is not None and saved_row['assignment_id'] == aid
            archived_ids.add(aid)
    assert len(archived_ids) > 60
    assert set(inline) | archived_ids == set(all_created)

    # 분리된 아주 오래된 배정의 늦은 결과 수신도 unknown이 아니라 not_current_owner로 판정하고 control을 다시 쓰지 않는다.
    oldest_aid = min(archived_ids, key=lambda aid: all_created[aid]['epoch'])
    oldest = all_created[oldest_aid]
    late_event = result(lab, oldest, 2)
    late_ack = execute(store, lab, 'receive', oldest['node_id'], late_event)['response']
    assert late_ack['decision'] == 'rejected' and late_ack['reason'] == 'not_current_owner'
    assert store.read('control')[1] == control_rev

    # 분리된 옛 배정에 대한 새 activate/abort 시도도 404가 아니라 기존과 같은 409 상태로 거절한다.
    with pytest.raises(RegistryError, match='assignment_not_prepared') as act_err:
        execute(
            store,
            lab,
            'activate',
            oldest_aid,
            {
                'request_id': str(uuid.uuid4()),
                'controller_boot_id': lab.store.boot_id,
                'session_id': str(uuid.uuid4()),
                'activation_id': oldest['activation_id'],
                'sequence_floor': 1,
            },
        )
    assert act_err.value.status == 409
    with pytest.raises(RegistryError, match='assignment_not_prepared'):
        execute(
            store,
            lab,
            'abort',
            oldest_aid,
            {'request_id': str(uuid.uuid4()), 'controller_boot_id': lab.store.boot_id},
        )


def test_compact_observation_preserves_first_sample_72h_recovery_and_mixed_receipts(store, lab):
    """반복 일반 관측만 축약하고 첫 경계 표본·승인 사건·72시간 재연결 복구·혼합 읽기·위조 거부를 보장한다."""
    compact_store = PartitionedStore(
        store.peer, '123', lab.registry, clock=lambda: lab.clock.now, compact_observations=True
    )
    owner = active(compact_store, lab)

    # 1) 활성 경계 첫 일반 관측(seq=2)은 progress에 기록돼야 하므로 본문형 보존
    first_obs = result(lab, owner, 2, kind='observation')
    first_ack = execute(compact_store, lab, 'receive', 'jetson-b', first_obs)['response']
    assert first_ack['decision'] == 'observed'
    first_row, _ = compact_store.read('results/' + first_obs['event']['event_id'])
    assert 'body' in first_row and 'receipt_key' not in first_row

    # 2) 승인 사건(person/head/helmet/fall_detected)은 모두 본문형 보존 및 progress 승인 포인터 유지
    accepted_acks = {}
    for offset, ev_type in enumerate(('person', 'head', 'helmet', 'fall_detected'), start=3):
        ev = result(lab, owner, offset, kind='event')
        ev['event']['type'] = ev_type
        ack = execute(compact_store, lab, 'receive', 'jetson-b', ev)['response']
        assert ack['decision'] == 'accepted'
        row, _ = compact_store.read('results/' + ev['event']['event_id'])
        assert 'body' in row and 'receipt_key' not in row
        accepted_acks[ev_type] = (ev, ack)

    # 3) 이후 반복 일반 관측(seq=7, 8)은 본문 대신 축약 영수증 링크 + latest-observation으로 기록
    obs7 = result(lab, owner, 7, kind='observation')
    obs7['event'] = {'event_id': obs7['event']['event_id'], 'camera_id': 'camera_1', 'frames_inferred': 15}
    ack7 = execute(compact_store, lab, 'receive', 'jetson-b', obs7)['response']
    assert ack7['decision'] == 'observed'
    row7, _ = compact_store.read('results/' + obs7['event']['event_id'])
    assert 'body' not in row7 and row7['receipt_key'].startswith('requests/')
    latest, _ = compact_store.read('latest-observation/camera_1')
    assert latest['event_id'] == obs7['event']['event_id'] and latest['frames_inferred'] == 15

    # progress의 승인 사건 포인터는 축약 관측에 의해 덮이지 않고 유지된다.
    progress = compact_store.progress('camera_1')
    assert progress['latest_accepted_result']['event_id'] == accepted_acks['fall_detected'][1]['event_id']

    # 4) 기본(compact_observations=False) 읽기 전용 클라이언트도 5종 혼합 영수증을 모두 읽고 타 노드는 거부
    reader_store = PartitionedStore(store.peer, '123', lab.registry, clock=lambda: lab.clock.now)
    assert reader_store.receipt('jetson-b', first_obs['event']['event_id']) == first_ack
    for ev, ack in accepted_acks.values():
        assert reader_store.receipt('jetson-b', ev['event']['event_id']) == ack
    assert reader_store.receipt('jetson-b', obs7['event']['event_id']) == ack7
    with pytest.raises(RegistryError, match='receipt_not_found'):
        reader_store.receipt('jetson-a', obs7['event']['event_id'])

    # 5) 72시간 경과 후 새 request_id로 재전송해도 원래 ACK 멱등 반환, 변조/순번충돌/소비 시도는 거부
    lab.clock.now += 72 * 3600
    replayed = execute(reader_store, lab, 'receive', 'jetson-b', obs7, request=str(uuid.uuid4()))
    assert replayed['status'] == 'RECORDED' and replayed['response'] == ack7
    tampered = json.loads(json.dumps(obs7))
    tampered['event']['frames_inferred'] = 999
    with pytest.raises(RegistryError, match='event_id_conflict'):
        execute(reader_store, lab, 'receive', 'jetson-b', tampered, request=str(uuid.uuid4()))
    same_seq = result(lab, owner, 7, kind='observation')
    with pytest.raises(RegistryError, match='sequence_conflict'):
        execute(reader_store, lab, 'receive', 'jetson-b', same_seq, request=str(uuid.uuid4()))
    with pytest.raises(RegistryError, match='result_not_accepted'):
        execute(reader_store, lab, 'consume', obs7['event']['event_id'], ack7['sha256'])

    # 6) 요청 영수증을 관측(observed)→승인(accepted)으로 위조하면 혼합 읽기가 즉시 거부
    forged_key = encode(PREFIX + row7['receipt_key'])
    forged_saved, rev = reader_store.read(row7['receipt_key'])
    forged_saved['response']['decision'] = 'accepted'
    reader_store.peer.data[forged_key] = (encode(json.dumps(forged_saved)), rev)
    with pytest.raises(ValueError, match='incomplete_observation_receipt'):
        reader_store.receipt('jetson-b', obs7['event']['event_id'])


@pytest.mark.parametrize("legacy_marker", [False, True])
@pytest.mark.parametrize("committed_before_disconnect", [False, True])
@pytest.mark.parametrize("control_plane_only", [False, True])
def test_failback_unknown_commit_fences_late_activation_before_resuming_capture(
    store, lab, tmp_path, monkeypatch, committed_before_disconnect, legacy_marker, control_plane_only
):
    from threading import Event

    from src.services.edge_result_context import reconcile_failback_capture
    from tests.test_edge_handoff import source_ledger

    store.control_plane_only = control_plane_only
    old = active(store, lab)
    camera = old["camera_id"]
    ledger = source_ledger(tmp_path, old, store.clock)
    store.failback_source_root = tmp_path
    target = "jetson-a"
    body = dict(payload(lab), node_id=target, expected_assignment_id=old["assignment_id"],
                expected_epoch=old["epoch"], supervisor_boot_id=lab.nodes[target]["report"]["service"]["supervisor_boot_id"])
    candidate = execute(store, lab, "prepare", camera, body)["response"]
    service = observed(lab, candidate)
    sample = result(lab, candidate, 1, kind="observation", activation=False)
    execute(store, lab, "receive", target, sample)
    activation = dict(request_id=str(uuid.uuid4()), controller_boot_id=lab.store.boot_id,
                      session_id=service["session_id"], activation_id=candidate["activation_id"],
                      sequence_floor=1, drain_assignment_id=old["assignment_id"])
    pending = []
    commit = store._commit

    def disconnect(versions, writes):
        pending.append((versions, writes))
        if committed_before_disconnect:
            commit(versions, writes)
        raise CommitUnknown("응답 유실")

    gate = ledger.path.with_suffix(".capture-lock")
    try:
        with monkeypatch.context() as patch:
            patch.setattr(store, "_commit", disconnect)
            with pytest.raises(CommitUnknown):
                execute(store, lab, "activate", candidate["assignment_id"], activation)
        assert gate.read_bytes() == b"?" + old["session_id"].encode()
        if legacy_marker:
            gate.write_bytes(b"1")
        started = Event()

        def capture():
            started.set()
            return ledger.capture(old["session_id"])

        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(capture)
            try:
                assert started.wait(1) and not future.done()
                for _ in range(100):
                    reconcile_failback_capture(gate, store)
                    if gate.read_bytes() not in (b"1", b"?" + old["session_id"].encode()):
                        break
                    time.sleep(0.01)
                assert gate.read_bytes() == (b"!" + old["session_id"].encode() if committed_before_disconnect else b"")
            finally:
                # 실패한 시험도 모형 생산자를 계속 대기시키지 않는다.
                if gate.read_bytes() in (b"1", b"?" + old["session_id"].encode()):
                    gate.write_bytes(b"")
            stamp = future.result(timeout=2)
            if committed_before_disconnect:
                assert stamp is None
            else:
                assert stamp["edge"]["event_sequence"] == 2
        assert commit(*pending[0]) is None
        current = store.progress(camera)["active"]["assignment_id"]
        assert current == (candidate["assignment_id"] if committed_before_disconnect else old["assignment_id"])
        if committed_before_disconnect:
            replay = execute(store, lab, "activate", candidate["assignment_id"], activation)
            assert replay["response"]["assignment_id"] == current
    finally:
        ledger.close()
