"""보관 증거·CAS·응답 유실 복구와 축소 후 기존 ACK/중복 방지 계약을 검증한다."""

import base64
import copy
import json
import uuid

import pytest

from scripts.ops import archive_owner_history as archive
from scripts.ops import compact_owner_history as compact
from src.services.edge_orchestrator import RegistryError
from src.services.edge_ownership import _encode
from src.services.edge_shared_owner.etcd_owner_cas import CommitUnknown, encode
from tests.test_edge_ownership import result
from tests.test_edge_shared_partitioned_storage import active, execute
from tests.test_edge_shared_partitioned_storage import lab as lab
from tests.test_edge_shared_partitioned_storage import no_external as no_external
from tests.test_edge_shared_partitioned_storage import store as store


def export(store, folder):
    rows = [dict(key=k, value=v, mod_revision=str(r)) for k, (v, r) in store.peer.data.items()]

    def call(path, body):
        assert path == '/v3/kv/range'
        key = base64.b64decode(body['key'])
        end = base64.b64decode(body.get('range_end', body['key']))
        selected = sorted((r for r in rows if (
            key <= base64.b64decode(r['key']) < end if 'range_end' in body else r['key'] == body['key']
        )), key=lambda r: base64.b64decode(r['key']))
        answer = dict(header=store.peer.header(), count=str(len(selected)))
        if not body.get('count_only'):
            size = int(body['limit'])
            answer.update(kvs=selected[:size], more=len(selected) > size)
        return answer

    catalog = archive.export_history(call, store.cluster_id, folder)

    def receipt(batch):
        manifest = json.loads((folder / batch['batch_id'] / 'manifest.json').read_bytes())
        return dict(status='stored', **batch, files=manifest['files'])

    return catalog, receipt


@pytest.fixture
def prepared(store, lab, tmp_path):
    assignment = active(store, lab)
    event = result(lab, assignment, 2)
    request = str(uuid.uuid4())
    response = execute(store, lab, 'receive', 'jetson-b', event, request)['response']
    key = 'requests/' + request
    command = dict(operation='receive', identity='jetson-b', payload=event,
                   controller_boot_id=lab.store.boot_id)
    _, revision = store.read(key)
    store.peer.data[encode(archive.PREFIX + key)] = (
        encode(_encode(dict(command=command, response=response))), revision)
    store.automatic_mode(lab.store.boot_id, dict(request_id=str(uuid.uuid4()), enabled=False,
                                              controller_boot_id=lab.store.boot_id, expected_revision='0'))
    folder = tmp_path / 'archive'
    catalog, receipt = export(store, folder)
    plan = compact.build_plan(folder, receipt)
    assert plan['candidate_count'] == 1 and plan['saved_value_bytes'] > 0
    return dict(folder=folder, receipt=receipt, plan=plan, request=request,
                event=event, response=response, assignment=assignment, catalog=catalog)


def apply(store, prepared, **kwargs):
    return compact.apply_plan(store, prepared['folder'], prepared['receipt'], prepared['plan'],
                              compatible_readers=True, **kwargs)


def test_compaction_preserves_ack_retry_sequence_and_every_other_key(store, lab, prepared):
    before = copy.deepcopy(store.peer.data)
    assert apply(store, prepared) == dict(status='COMPACTED', changed=1, already_compact=0,
                                         deleted_keys=0, physical_reclamation=False)
    changed = [k for k in before if before[k] != store.peer.data[k]]
    assert changed == [encode(archive.PREFIX + 'requests/' + prepared['request'])]
    assert set(before) == set(store.peer.data)
    assert store.receipt('jetson-b', prepared['response']['event_id']) == prepared['response']
    assert execute(store, lab, 'receive', 'jetson-b', prepared['event'], prepared['request'])['response'] == prepared['response']
    assert execute(store, lab, 'receive', 'jetson-b', prepared['event'])['response'] == prepared['response']
    altered = copy.deepcopy(prepared['event'])
    altered['event']['confidence'] = 0.1
    with pytest.raises(RegistryError, match='request_id_conflict'):
        execute(store, lab, 'receive', 'jetson-b', altered, prepared['request'])
    with pytest.raises(RegistryError, match='sequence_conflict'):
        execute(store, lab, 'receive', 'jetson-b', result(lab, prepared['assignment'], 2))


@pytest.mark.parametrize('failure', ['compatibility', 'receipt', 'plan', 'changed_request', 'on', 'cluster'])
def test_guard_failure_makes_no_writes(store, lab, prepared, failure):
    if failure == 'receipt':
        prepared['receipt'] = lambda batch: dict(status='pending')
    elif failure == 'plan':
        prepared['plan']['candidates'][0]['replacement']['response']['stored'] = False
    elif failure == 'changed_request':
        key = encode(archive.PREFIX + 'requests/' + prepared['request'])
        value, rev = store.peer.data[key]
        store.peer.rev += 1
        store.peer.data[key] = (value, store.peer.rev)
    elif failure == 'on':
        mode = store.automatic_mode(lab.store.boot_id)
        store.automatic_mode(lab.store.boot_id, dict(request_id=str(uuid.uuid4()), enabled=True,
                                                  controller_boot_id=lab.store.boot_id, expected_revision=mode['revision']))
    elif failure == 'cluster':
        store.cluster_id = '999'
    before = copy.deepcopy(store.peer.data)
    with pytest.raises(ValueError):
        compact.apply_plan(store, prepared['folder'], prepared['receipt'], prepared['plan'],
                           compatible_readers=failure != 'compatibility')
    assert store.peer.data == before


@pytest.mark.parametrize('suffix', ['control', 'automatic-mode', 'request'])
def test_race_is_not_overwritten_or_retried(store, prepared, monkeypatch, suffix):
    key = encode(archive.PREFIX + ('requests/' + prepared['request'] if suffix == 'request' else suffix))
    original = store.peer.request
    attempts = []

    def race(method, path, body):
        if path.endswith('/txn'):
            attempts.append(body)
            store.peer.rev += 1
            value, _ = store.peer.data[key]
            store.peer.data[key] = (value, store.peer.rev)
        return original(method, path, body)

    monkeypatch.setattr(store.peer, 'request', race)
    with pytest.raises(ValueError, match='changed'):
        apply(store, prepared)
    assert len(attempts) == 1
    assert 'command' in store.read('requests/' + prepared['request'])[0]


def test_lost_commit_reply_requires_explicit_resume_and_keeps_ack(store, prepared):
    def lost(answer):
        raise TimeoutError('lost committed response')

    # 계획 검증 뒤 조회에도 훅이 호출되므로 txn 결과에만 응답 유실을 넣는다.
    original = store.peer.request

    def request(method, path, body):
        store.peer.after = lost if path.endswith('/txn') else None
        return original(method, path, body)

    store.peer.request = request
    with pytest.raises(CommitUnknown):
        apply(store, prepared)
    store.peer.request, store.peer.after = original, None
    revision = store.peer.rev
    answer = apply(store, prepared)
    assert answer['changed'] == 0 and answer['already_compact'] == 1
    assert store.peer.rev == revision
    assert store.receipt('jetson-b', prepared['response']['event_id']) == prepared['response']


def test_archived_request_without_matching_result_is_rejected(store, prepared, tmp_path):
    del store.peer.data[encode(archive.PREFIX + 'results/' + prepared['response']['event_id'])]
    folder = tmp_path / 'incomplete'
    _, receipt = export(store, folder)
    with pytest.raises(ValueError, match='receive/result/ACK'):
        compact.build_plan(folder, receipt)


def test_partial_bounded_batches_resume_without_rewriting_completed_keys(store, prepared, tmp_path):
    value, _ = store.peer.data[encode(archive.PREFIX + 'requests/' + prepared['request'])]
    for _ in range(32):
        store.peer.rev += 1
        store.peer.data[encode(archive.PREFIX + 'requests/' + str(uuid.uuid4()))] = (value, store.peer.rev)
    folder = tmp_path / 'many'
    _, receipt = export(store, folder)
    prepared.update(folder=folder, receipt=receipt, plan=compact.build_plan(folder, receipt))
    assert prepared['plan']['candidate_count'] == 33
    original = store.peer.request
    batches = []

    def request(method, path, body):
        if path.endswith('/txn'):
            batches.append(len(body['success']))
            if len(batches) == 2:
                raise TimeoutError('connection lost before second transaction')
        return original(method, path, body)

    store.peer.request = request
    with pytest.raises(CommitUnknown):
        apply(store, prepared)
    assert batches == [32, 1]
    store.peer.request = original
    answer = apply(store, prepared)
    assert answer['changed'] == 1 and answer['already_compact'] == 32


def test_compact_control_and_archived_assignments_roundtrip_with_history_compaction(
    store, lab, tmp_path
):
    assignment = active(store, lab)
    control, revision = store.read('control')
    retired_ids = []
    # trial07/08처럼 44KiB 이상 종료 배정이 control에 누적된 상태를 만든다.
    for extra in range(80):
        epoch = control['state']['cameras']['camera_1']['high_epoch'] + 1
        aid = str(uuid.uuid4())
        retired = dict(
            control['state']['assignments'][assignment['assignment_id']],
            assignment_id=aid,
            epoch=epoch,
            state='retired',
            verified_run=None,
        )
        control['state']['assignments'][aid] = retired
        control['state']['cameras']['camera_1']['high_epoch'] = epoch
        retired_ids.append(aid)
    assert len(_encode(control).encode()) > 44000
    assert store._commit({'control': revision}, {'control': control})

    # 공용 자동 모드가 ON이면 유지보수 분리를 거부한다.
    store.automatic_mode(
        lab.store.boot_id,
        dict(
            request_id=str(uuid.uuid4()),
            enabled=True,
            controller_boot_id=lab.store.boot_id,
            expected_revision='0',
        ),
    )
    with pytest.raises(RegistryError, match='automatic_mode_must_be_off'):
        store.compact_control(lab.store.boot_id)

    mode = store.automatic_mode(lab.store.boot_id)
    store.automatic_mode(
        lab.store.boot_id,
        dict(
            request_id=str(uuid.uuid4()),
            enabled=False,
            controller_boot_id=lab.store.boot_id,
            expected_revision=mode['revision'],
        ),
    )
    compacted = store.compact_control(lab.store.boot_id)
    assert compacted['status'] == 'COMPACTED'
    assert compacted['moved_assignments'] == 78
    assert compacted['batches'] == 3
    assert compacted['deleted_keys'] == 0
    assert compacted['control_bytes_after'] < 4096
    # 재실행은 멱등(moved=0)이다.
    assert store.compact_control(lab.store.boot_id)['moved_assignments'] == 0

    # 구형 receive 요청 1건을 추가한 뒤 스냅샷 내보내기와 요청 원문 축소 도구가 assignments 그룹과 함께 동작하는지 확인한다.
    event = result(lab, assignment, 2)
    req_id = str(uuid.uuid4())
    ack = execute(store, lab, 'receive', 'jetson-b', event, req_id)['response']
    cmd = dict(operation='receive', identity='jetson-b', payload=event, controller_boot_id=lab.store.boot_id)
    _, req_rev = store.read('requests/' + req_id)
    store.peer.data[encode(archive.PREFIX + 'requests/' + req_id)] = (
        encode(_encode(dict(command=cmd, response=ack))),
        req_rev,
    )

    folder = tmp_path / 'archive-with-assignments'
    catalog, receipt = export(store, folder)
    assert catalog['groups']['assignments'] == 78
    plan = compact.build_plan(folder, receipt)
    assert plan['candidate_count'] == 1
    outcome = compact.apply_plan(store, folder, receipt, plan, compatible_readers=True)
    assert outcome['status'] == 'COMPACTED' and outcome['changed'] == 1


def test_bounded_chunk_apply_allows_incremental_progression_and_final_verification(
    store, prepared, tmp_path
):
    value, _ = store.peer.data[encode(archive.PREFIX + 'requests/' + prepared['request'])]
    # 150개 이상 후보(계획 JSON > 48KiB)에서도 단일 키 48KiB 제한(result_too_large)에 걸리지 않는지 함께 검증
    for _ in range(149):
        store.peer.rev += 1
        store.peer.data[encode(archive.PREFIX + 'requests/' + str(uuid.uuid4()))] = (value, store.peer.rev)
    folder = tmp_path / 'chunked'
    _, receipt = export(store, folder)
    plan = compact.build_plan(folder, receipt)
    assert plan['candidate_count'] == 150
    assert len(archive.wire(plan)) > 49152

    step1 = compact.apply_plan(
        store, folder, receipt, plan, compatible_readers=True, start_index=0, max_writes=90
    )
    assert step1 == dict(
        status='PARTIAL',
        changed=90,
        already_compact=0,
        next_index=90,
        remaining=60,
        deleted_keys=0,
        physical_reclamation=False,
    )
    step2 = compact.apply_plan(
        store, folder, receipt, plan, compatible_readers=True, start_index=step1['next_index'], max_writes=90
    )
    assert step2 == dict(
        status='COMPACTED',
        changed=60,
        already_compact=0,
        next_index=150,
        remaining=0,
        deleted_keys=0,
        physical_reclamation=False,
    )
    # 전체 청크 적용 후 start_index=0 전체 검증 호출 시 쓰기 0건으로 150건 전원 압축 확인
    final = compact.apply_plan(store, folder, receipt, plan, compatible_readers=True)
    assert final == dict(
        status='COMPACTED',
        changed=0,
        already_compact=150,
        deleted_keys=0,
        physical_reclamation=False,
    )
