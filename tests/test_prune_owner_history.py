"""72시간 etcd 판정 장부 정리(prune_owner_history)의 안전 경계·CAS·멱등성을 검증한다."""

import copy
import uuid

import pytest

from scripts.ops import prune_owner_history as prune
from src.services.edge_shared_owner.etcd_owner_cas import CommitUnknown, encode
from src.services.edge_shared_owner.partitioned_storage import (
    PREFIX,
    PartitionedStore,
    sequence_key,
)
from tests.test_edge_ownership import result
from tests.test_edge_shared_etcd_owner_cas import Gateway
from tests.test_edge_shared_partitioned_storage import active, execute
from tests.test_edge_shared_partitioned_storage import lab as lab
from tests.test_edge_shared_partitioned_storage import no_external as no_external
from tests.test_edge_shared_partitioned_storage import store as store
from tests.test_owner_history_compaction import export


def _set_auto_off(store, lab):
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


def _retire_assignment(store, lab, assignment_id):
    """테스트용으로 배정을 retired로 전환하고 카메라 active/pending에서 분리한다."""
    control, rev = store.read('control')
    control['state']['assignments'][assignment_id]['state'] = 'retired'
    for cam in control['state']['cameras'].values():
        if cam.get('active_id') == assignment_id:
            cam['active_id'] = None
        if cam.get('pending_id') == assignment_id:
            cam['pending_id'] = None
    assert store._commit({'control': rev}, {'control': control}) is not None


def _make_old_history(store, lab, *, compact_observations=False):
    """종료 배정에 승인 사건 2건 + 관측 2건(최신은 progress/latest 보호 대상)을 만든다."""
    store.compact_observations = compact_observations
    assignment = active(store, lab)
    ev1 = result(lab, assignment, 2, kind='event')
    r1 = execute(store, lab, 'receive', 'jetson-b', ev1)['response']
    obs1 = result(lab, assignment, 3, kind='observation')
    o1 = execute(store, lab, 'receive', 'jetson-b', obs1)['response']
    ev2 = result(lab, assignment, 4, kind='event')
    r2 = execute(store, lab, 'receive', 'jetson-b', ev2)['response']
    obs2 = result(lab, assignment, 5, kind='observation')
    o2 = execute(store, lab, 'receive', 'jetson-b', obs2)['response']
    return assignment, [ev1, ev2], [r1, r2], [obs1, obs2], [o1, o2]


def test_build_plan_enforces_72h_protection_and_minipc_confirmation(store, lab, tmp_path):
    assignment, events, ev_acks, _, obs_acks = _make_old_history(store, lab)
    _retire_assignment(store, lab, assignment['assignment_id'])
    _set_auto_off(store, lab)

    folder = tmp_path / 'archive'
    _, receipt = export(store, folder)
    # 아직 72시간 전이면 모두 recent로 제외된다.
    early = prune.build_plan(
        folder, receipt, store, cutoff=lab.clock.now - 1, minipc_stored=lambda eid, row: True
    )
    assert early['candidate_count'] == 0
    assert early['excluded']['recent'] == 5  # 초기 sample(seq=1) + 4건

    # 72시간 경과 후: ev2(progress.accepted)와 obs2(progress.event_id & latest-observation)는 보호된다.
    lab.clock.now += prune.RETENTION_SECONDS + 10
    cutoff = lab.clock.now - prune.RETENTION_SECONDS

    # minipc_stored 미제공 시 승인 사건(ev1)은 제외되고, 비보호 관측(obs1)만 후보가 된다.
    # sample(seq=1, sample_id), ev2(progress.accepted), obs2(progress·latest-observation) 3건은 보호된다.
    without_minipc = prune.build_plan(folder, receipt, store, cutoff=cutoff)
    assert without_minipc['excluded']['minipc_unconfirmed'] == 1
    assert without_minipc['excluded']['protected'] == 3  # sample_id, ev2, obs2
    assert ev_acks[0]['event_id'] not in {c['event_id'] for c in without_minipc['candidates']}

    # minipc_stored가 ev1만 True 반환하면 ev1도 후보에 포함된다.
    with_minipc = prune.build_plan(
        folder,
        receipt,
        store,
        cutoff=cutoff,
        minipc_stored=lambda eid, row: eid == ev_acks[0]['event_id'],
    )
    ids = {c['event_id'] for c in with_minipc['candidates']}
    assert ev_acks[0]['event_id'] in ids
    assert obs_acks[0]['event_id'] in ids
    assert ev_acks[1]['event_id'] not in ids  # progress.accepted 보호
    assert obs_acks[1]['event_id'] not in ids  # progress & latest-observation 보호


def test_active_assignment_protects_all_its_results(store, lab, tmp_path):
    assignment, _, _, _, _ = _make_old_history(store, lab)
    _set_auto_off(store, lab)
    folder = tmp_path / 'archive'
    _, receipt = export(store, folder)
    lab.clock.now += prune.RETENTION_SECONDS + 10
    plan = prune.build_plan(
        folder,
        receipt,
        store,
        cutoff=lab.clock.now - prune.RETENTION_SECONDS,
        minipc_stored=lambda eid, row: True,
    )
    assert plan['candidate_count'] == 0
    assert plan['excluded']['protected'] == 5


def test_apply_plan_deletes_bundles_atomically_and_is_idempotent(store, lab, tmp_path):
    assignment, _, ev_acks, _, obs_acks = _make_old_history(store, lab)
    _retire_assignment(store, lab, assignment['assignment_id'])
    _set_auto_off(store, lab)
    folder = tmp_path / 'archive'
    _, receipt = export(store, folder)
    lab.clock.now += prune.RETENTION_SECONDS + 10
    cutoff = lab.clock.now - prune.RETENTION_SECONDS
    minipc_ok = lambda eid, row: True  # noqa: E731
    plan = prune.build_plan(folder, receipt, store, cutoff=cutoff, minipc_stored=minipc_ok)
    assert plan['candidate_count'] == 2  # ev1(seq=2), obs1(seq=3); sample_id·ev2·obs2 보호

    before_keys = set(store.peer.data)
    outcome = prune.apply_plan(
        store, folder, receipt, plan, compatible_readers=True, minipc_stored=minipc_ok
    )
    assert outcome == dict(
        status='PRUNED',
        deleted_keys=6,  # 2 bundles * (result + sequence + request)
        deleted_bundles=2,
        already_deleted=0,
        next_index=2,
        remaining=0,
        physical_reclamation=False,
    )
    deleted_keys = before_keys - set(store.peer.data)
    assert len(deleted_keys) == 6
    # 보호된 키(control, progress, latest-observation, ev2, obs2)는 모두 남아 있어야 한다.
    assert store.read('control')[0] is not None
    assert store.read('progress/' + assignment['assignment_id'])[0] is not None
    assert store.read('results/' + ev_acks[1]['event_id'])[0] is not None
    assert store.read('results/' + obs_acks[1]['event_id'])[0] is not None
    assert store.read('results/' + ev_acks[0]['event_id'])[0] is None

    # 같은 계획 재실행은 멱등(deleted=0, already_deleted=2)이다.
    rev_after = store.peer.rev
    again = prune.apply_plan(
        store, folder, receipt, plan, compatible_readers=True, minipc_stored=minipc_ok
    )
    assert again['deleted_keys'] == 0 and again['already_deleted'] == 2
    assert store.peer.rev == rev_after


def test_compact_observation_rows_prune_cleanly_with_linked_request_and_sequence(lab, tmp_path):
    gateway = Gateway()
    gateway.data.clear()
    store = PartitionedStore(
        gateway, '123', lab.registry, clock=lambda: lab.clock.now, compact_observations=True
    )
    assert store.initialize_empty(lab.store.boot_id, lab.store.started_at) == 2
    assignment, _, _, _, obs_acks = _make_old_history(store, lab, compact_observations=True)
    # 축약 관측 행 확인
    row, _ = store.read('results/' + obs_acks[0]['event_id'])
    assert 'receipt_key' in row
    _retire_assignment(store, lab, assignment['assignment_id'])
    _set_auto_off(store, lab)

    folder = tmp_path / 'archive-compact'
    _, receipt = export(store, folder)
    lab.clock.now += prune.RETENTION_SECONDS + 10
    cutoff = lab.clock.now - prune.RETENTION_SECONDS
    plan = prune.build_plan(folder, receipt, store, cutoff=cutoff)
    assert obs_acks[0]['event_id'] in {c['event_id'] for c in plan['candidates']}
    outcome = prune.apply_plan(store, folder, receipt, plan, compatible_readers=True)
    assert outcome['status'] == 'PRUNED'
    assert store.read('results/' + obs_acks[0]['event_id'])[0] is None
    assert store.read(row['receipt_key'])[0] is None
    assert store.read(sequence_key(row))[0] is None


@pytest.mark.parametrize(
    'failure', ['compatibility', 'receipt', 'plan', 'on', 'cutoff', 'changed_key']
)
def test_guard_failures_delete_nothing(store, lab, tmp_path, failure):
    assignment, _, _, _, obs_acks = _make_old_history(store, lab)
    _retire_assignment(store, lab, assignment['assignment_id'])
    _set_auto_off(store, lab)
    folder = tmp_path / 'archive'
    _, receipt = export(store, folder)
    lab.clock.now += prune.RETENTION_SECONDS + 10
    cutoff = lab.clock.now - prune.RETENTION_SECONDS
    plan = prune.build_plan(folder, receipt, store, cutoff=cutoff)
    assert plan['candidate_count'] >= 1

    if failure == 'receipt':
        receipt = lambda batch: dict(status='pending')  # noqa: E731
    elif failure == 'plan':
        plan = copy.deepcopy(plan)
        plan['candidates'][0]['event_id'] = 'tampered'
    elif failure == 'on':
        mode = store.automatic_mode(lab.store.boot_id)
        store.automatic_mode(
            lab.store.boot_id,
            dict(
                request_id=str(uuid.uuid4()),
                enabled=True,
                controller_boot_id=lab.store.boot_id,
                expected_revision=mode['revision'],
            ),
        )
    elif failure == 'cutoff':
        lab.clock.now -= 3600  # cutoff가 72시간 보호 구간 안으로 들어옴
    elif failure == 'changed_key':
        target_key = encode(PREFIX + plan['candidates'][0]['keys'][0]['key'])
        val, _ = store.peer.data[target_key]
        store.peer.rev += 1
        store.peer.data[target_key] = (val, store.peer.rev)

    before = copy.deepcopy(store.peer.data)
    with pytest.raises(ValueError):
        prune.apply_plan(
            store, folder, receipt, plan, compatible_readers=failure != 'compatibility'
        )
    assert store.peer.data == before


@pytest.mark.parametrize('suffix', ['control', 'automatic-mode', 'history'])
def test_cas_race_aborts_without_retry(store, lab, tmp_path, monkeypatch, suffix):
    assignment, _, _, _, _ = _make_old_history(store, lab)
    _retire_assignment(store, lab, assignment['assignment_id'])
    _set_auto_off(store, lab)
    folder = tmp_path / 'archive'
    _, receipt = export(store, folder)
    lab.clock.now += prune.RETENTION_SECONDS + 10
    plan = prune.build_plan(folder, receipt, store, cutoff=lab.clock.now - prune.RETENTION_SECONDS)
    race_key = encode(
        PREFIX + (plan['candidates'][0]['keys'][0]['key'] if suffix == 'history' else suffix)
    )
    original = store.peer.request
    attempts = []

    def race(method, path, body):
        if path.endswith('/txn'):
            attempts.append(body)
            store.peer.rev += 1
            val, _ = store.peer.data[race_key]
            store.peer.data[race_key] = (val, store.peer.rev)
        return original(method, path, body)

    monkeypatch.setattr(store.peer, 'request', race)
    with pytest.raises(ValueError, match='changed'):
        prune.apply_plan(store, folder, receipt, plan, compatible_readers=True)
    assert len(attempts) == 1
    assert encode(PREFIX + plan['candidates'][0]['keys'][0]['key']) in store.peer.data


def test_commit_unknown_and_chunked_apply_resume_cleanly(store, lab, tmp_path):
    assignment, _, _, _, _ = _make_old_history(store, lab)
    # 12개 추가 관측을 만들어 32키 청크 경계를 넘긴다(총 14개 후보 = 42키).
    for seq in range(6, 18):
        obs = result(lab, assignment, seq, kind='observation')
        execute(store, lab, 'receive', 'jetson-b', obs)
    _retire_assignment(store, lab, assignment['assignment_id'])
    _set_auto_off(store, lab)
    folder = tmp_path / 'archive-chunk'
    _, receipt = export(store, folder)
    lab.clock.now += prune.RETENTION_SECONDS + 10
    cutoff = lab.clock.now - prune.RETENTION_SECONDS
    minipc_ok = lambda eid, row: True  # noqa: E731
    plan = prune.build_plan(folder, receipt, store, cutoff=cutoff, minipc_stored=minipc_ok)
    assert plan['candidate_count'] == 14  # 17 - 3(protected sample_id, ev2, obs17)

    compacted_revs = []
    step1 = prune.apply_plan(
        store,
        folder,
        receipt,
        plan,
        compatible_readers=True,
        minipc_stored=minipc_ok,
        start_index=0,
        max_deletes=32,
        after_chunk=compacted_revs.append,
    )
    assert step1['status'] == 'PARTIAL'
    assert step1['deleted_bundles'] == 10 and step1['deleted_keys'] == 30
    assert len(compacted_revs) == 1

    # 두 번째 청크 응답 유실(CommitUnknown) 뒤 같은 계획 재실행으로 마무리한다.
    original = store.peer.request

    def drop_txn(method, path, body):
        store.peer.after = (lambda answer: (_ for _ in ()).throw(TimeoutError('lost'))) if path.endswith('/txn') else None
        return original(method, path, body)

    store.peer.request = drop_txn
    with pytest.raises(CommitUnknown):
        prune.apply_plan(
            store,
            folder,
            receipt,
            plan,
            compatible_readers=True,
            minipc_stored=minipc_ok,
            start_index=step1['next_index'],
        )
    store.peer.request, store.peer.after = original, None
    final = prune.apply_plan(
        store, folder, receipt, plan, compatible_readers=True, minipc_stored=minipc_ok
    )
    assert final['status'] == 'PRUNED'
    assert final['deleted_keys'] == 0 and final['already_deleted'] == 14
