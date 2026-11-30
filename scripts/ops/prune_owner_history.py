#!/usr/bin/env python3
"""보관이 확인된 24시간(기본) 이상 경과 판정 장부(results·requests·sequences 묶음)를 삭제 계획으로 만든다.

CLI는 보관 스냅샷과 etcd 현재 control·progress를 읽어 계획만 작성하며 키를 삭제하지 않는다.
삭제는 승인된 운영 도구가 apply_plan()을 직접 호출할 때만 수행한다.
"""

import argparse
import http.client
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

from scripts.ops import archive_owner_history as archive
from scripts.ops import compact_owner_history as compact
from src.services.edge_orchestrator import _sample_time
from src.services.edge_shared_owner.etcd_owner_cas import (
    CommitUnknown,
    encode,
    revision,
)
from src.services.edge_shared_owner.partitioned_storage import (
    PREFIX,
    PartitionedStore,
    sequence_key,
)

# 사용자 결정(2026-11-30): 현장 16채널 8 GiB 한도 대응을 위해 미니PC 저장 영수증 확인 + 담당권 종료 후 24시간 보관.
# 미전송·미확정 사건은 minipc_unconfirmed/protected로 보호되어 72시간 통신 단절 복구 버퍼를 유지한다.
MIN_RETENTION_SECONDS = 24 * 3600
RETENTION_SECONDS = 24 * 3600
# compact 도구와 같은 32건 단위. 묶음(결과·순번·요청)은 한 txn에서 함께 지워 반쪽 상태를 남기지 않는다.
MAX_TXN_KEYS = 32
_CLOSED_STATES = ('retired', 'aborted')


def _receive_request(value):
    """receive 요청 영수증(축소형·구형)만 결과에 연결한다. 다른 명령 영수증은 건드리지 않는다."""
    if type(value) is not dict or type(value.get('response')) is not dict:
        return False
    if set(value) == {'command_sha256', 'response'}:
        return True
    command = value.get('command')
    return set(value) == {'command', 'response'} and type(command) is dict and command.get('operation') == 'receive'


def _received_at(row, requests):
    """본문형은 결과의 received_at, 축약형은 연결된 요청 ACK의 received_at으로 판단한다."""
    if 'receipt_key' in row:
        linked = requests.get(row['receipt_key'])
        stamp = linked[0]['response'].get('received_at') if linked and _receive_request(linked[0]) else None
        return _sample_time(stamp) if isinstance(stamp, str) else None
    stamp = row.get('received_at')
    return float(stamp) if type(stamp) in (int, float) else None


def _protected(store, control, assignment_ids):
    """현재 배정·표본·progress 승인 위치·최신 관측이 가리키는 사건과 배정을 보호 목록으로 만든다."""
    state = control.get('state') if type(control) is dict else None
    if type(state) is not dict or type(state.get('assignments')) is not dict or type(state.get('cameras')) is not dict:
        raise ValueError('invalid control state')
    assignments, events = set(), set()
    for camera_id, camera in state['cameras'].items():
        assignments.update(v for v in (camera.get('active_id'), camera.get('pending_id')) if v)
        latest, _ = store.read('latest-observation/' + camera_id)
        if type(latest) is dict and latest.get('event_id'):
            events.add(latest['event_id'])
    for aid, row in state['assignments'].items():
        # 종료되지 않은 배정과 인계 대조용 expected_id는 결과 전체를 남긴다(보수적).
        if type(row) is not dict or row.get('state') not in _CLOSED_STATES:
            assignments.add(aid)
        if type(row) is dict:
            events.update(v for v in (row.get('sample_id'),) if v)
            if row.get('expected_id'):
                assignments.add(row['expected_id'])
    for aid in sorted(assignment_ids - assignments):
        pointer, _ = store.read('progress/' + aid)
        if type(pointer) is dict:
            for marker in (pointer, pointer.get('accepted')):
                if type(marker) is dict and marker.get('event_id'):
                    events.add(marker['event_id'])
    return assignments, events


def build_plan(directory, receipt, store, *, cutoff, minipc_stored=None, retention_seconds=RETENTION_SECONDS):
    """보관 스냅샷의 묶음 중 조건을 모두 만족하는 것만 후보로 만들고 확인 불가 묶음은 제외한다.

    minipc_stored(event_id, row)는 승인 사건의 원소속 미니PC 저장 확인 콜백이며, 없으면 승인 사건은 모두 제외한다.
    """
    if type(cutoff) not in (int, float) or cutoff <= 0:
        raise ValueError('invalid cutoff')
    if type(retention_seconds) not in (int, float) or retention_seconds < MIN_RETENTION_SECONDS:
        raise ValueError('retention_seconds below minimum 24h')
    catalog, catalog_sha, records = compact.archived_records(directory, receipt)
    if store.cluster_id != catalog['cluster_id']:
        raise ValueError('cluster mismatch')
    control, control_revision = store.read('control')
    if type(control) is not dict:
        raise ValueError('existing control required')
    requests, linked, unlinkable = {}, {}, set()
    for suffix, item in records.items():
        if not suffix.startswith('requests/'):
            continue
        requests[suffix] = item
        value = item[0]
        event_id = value.get('response', {}).get('event_id') if type(value.get('response')) is dict else None
        if event_id is None:
            continue
        if _receive_request(value):
            linked.setdefault(event_id, set()).add(suffix)
        else:
            # 같은 사건을 가리키지만 형식을 확정할 수 없는 영수증이 있으면 그 묶음 전체를 남긴다.
            unlinkable.add(event_id)
    results = {s[len('results/'):]: item for s, item in records.items() if s.startswith('results/')}
    aids = {item[0].get('assignment_id') for item in results.values() if isinstance(item[0].get('assignment_id'), str)}
    protected_aids, protected_events = _protected(store, control, aids)
    excluded = dict.fromkeys(('recent', 'protected', 'minipc_unconfirmed', 'unlinked', 'unrecognized'), 0)
    candidates = []
    keys = 0
    for event_id, (row, row_revision, _) in sorted(results.items()):
        try:
            received = _received_at(row, requests)
            sequence = sequence_key(row)
        except (KeyError, TypeError, ValueError, Exception):
            received = sequence = None
        compact_row = 'receipt_key' in row
        if (received is None or sequence is None
                or (not compact_row and row.get('event_id') != event_id)
                or not isinstance(row.get('assignment_id'), str)):
            excluded['unrecognized'] += 1
            continue
        if received >= cutoff:
            excluded['recent'] += 1
            continue
        if row['assignment_id'] in protected_aids or event_id in protected_events:
            excluded['protected'] += 1
            continue
        if not compact_row and row.get('decision') == 'accepted' and row.get('kind') == 'event':
            if minipc_stored is None or minipc_stored(event_id, row) is not True:
                excluded['minipc_unconfirmed'] += 1
                continue
        if compact_row:
            linked_req = requests.get(row['receipt_key'])
            # 축약 행은 관측(observed)만 허용한다. 승인 사건이 축약 형태로 우회 삭제되지 않게 방어한다.
            if not linked_req or linked_req[0].get('response', {}).get('decision') != 'observed':
                excluded['unrecognized'] += 1
                continue
        names = set(linked.get(event_id, ()))
        if compact_row:
            names.add(row['receipt_key'])
        seq_item = records.get(sequence)
        if (event_id in unlinkable or not names or seq_item is None or seq_item[0] != {'event_id': event_id}
                or any(n not in requests or not _receive_request(requests[n][0])
                       or requests[n][0]['response'].get('event_id') != event_id for n in names)):
            excluded['unlinked'] += 1
            continue
        bundle = [dict(key='results/' + event_id, mod_revision=row_revision),
                  dict(key=sequence, mod_revision=seq_item[1])]
        bundle += [dict(key=n, mod_revision=requests[n][1]) for n in sorted(names)]
        if len(bundle) > MAX_TXN_KEYS:
            excluded['unlinked'] += 1
            continue
        candidates.append(dict(event_id=event_id, keys=bundle))
        keys += len(bundle)
    return dict(version=1, cluster_id=catalog['cluster_id'], catalog_sha256=catalog_sha,
                source_revision=catalog['revision'], control_revision=control_revision,
                cutoff=cutoff, retention_seconds=retention_seconds, candidates=candidates,
                candidate_count=len(candidates), key_count=keys, excluded=excluded,
                scope='results/requests/sequences bundle deletion; MVCC compaction and defrag are separate')


def delete_keys(store, versions, names):
    """_commit은 put만 지원하므로 단일 키 delete_range txn을 따로 만든다. 모든 키 수정 번호를 비교한다."""
    if not names or not all(type(r) is int and r > 0 for r in versions.values()):
        raise ValueError('existing key revisions required')
    comparisons = [dict(key=encode(PREFIX + name), target='MOD', result='EQUAL', mod_revision=str(rev))
                   for name, rev in versions.items()]
    deletes = [dict(request_delete_range=dict(key=encode(PREFIX + name))) for name in names]
    body = dict(compare=comparisons, success=deletes, failure=[])
    if len(json.dumps(body).encode()) > 262144:
        raise ValueError('transaction too large')
    try:
        answer, rev = store._call('/v3/kv/txn', body)
        succeeded = answer.get('succeeded', False)
        responses = answer.get('responses', [])
        if type(succeeded) is not bool or type(responses) is not list:
            raise ValueError('invalid transaction response')
        if not succeeded:
            if responses:
                raise ValueError('unexpected conflict response')
            return None
        if rev <= max(versions.values()) or len(responses) != len(deletes):
            raise ValueError('invalid committed revision or deletes')
        for response in responses:
            item = response.get('response_delete_range') if type(response) is dict else None
            if (type(item) is not dict or revision(item.get('header', {}).get('revision')) != rev
                    or int(item.get('deleted', 0)) != 1):
                raise ValueError('invalid delete response')
        return rev
    except (OSError, ValueError, TypeError, AttributeError, http.client.HTTPException) as error:
        # 응답 유실·이상 응답은 성공으로 간주하지 않고 자동 재시도도 하지 않는다.
        raise CommitUnknown('preserve plan; delete outcome unknown') from error


def apply_plan(store, directory, receipt, plan, *, compatible_readers=False, minipc_stored=None,
               start_index=0, max_deletes=None, after_chunk=None):
    """승인된 운영 도구만 호출한다. 경합·변경·응답 불명은 중단하고 같은 계획 재실행은 멱등이다.

    after_chunk(revision)를 주면 각 txn 직후 호출하므로 MVCC compaction을 끼워 넣을 수 있다.
    멤버별 순차 defrag는 호출자 책임이다.
    """
    if compatible_readers is not True:
        raise ValueError('compatible reader deployment required')
    candidates = plan.get('candidates') if isinstance(plan, dict) else None
    if type(start_index) is not int or not isinstance(candidates, list) or not 0 <= start_index <= len(candidates):
        raise ValueError('invalid start_index')
    if max_deletes is not None and (type(max_deletes) is not int or max_deletes < MAX_TXN_KEYS):
        raise ValueError('invalid max_deletes')
    # 계획 시각 이후 시계가 뒤로 가거나 최소 보관 기간(24시간) 안쪽으로 앞당긴 계획은 거절한다.
    plan_retention = plan.get('retention_seconds', RETENTION_SECONDS)
    if type(plan_retention) not in (int, float) or plan_retention < MIN_RETENTION_SECONDS:
        raise ValueError('invalid retention_seconds in plan')
    if plan.get('cutoff', float('inf')) > store.clock() - plan_retention:
        raise ValueError('cutoff inside retention window')
    # 현재 보호 목록·보관 영수증 재조회로 계획을 다시 만들어 변조와 control 변경을 거절한다.
    expected = build_plan(directory, receipt, store, cutoff=plan['cutoff'], minipc_stored=minipc_stored,
                          retention_seconds=plan_retention)
    if archive.wire(expected) != archive.wire(plan):
        raise ValueError('plan, control or protection mismatch')
    control, control_revision = store.read('control')
    if control_revision != plan['control_revision'] or 'controller_boot_id' not in control:
        raise ValueError('control changed')
    mode = store.automatic_mode(control['controller_boot_id'])
    mode_revision = int(mode['revision'])
    if mode['enabled'] or not mode_revision:
        raise ValueError('explicit shared OFF required')
    deleted = bundles = already = 0
    chunk_items = []
    chunk_key_count = 0

    def commit_bundles(items):
        nonlocal deleted, bundles
        if not items:
            return True
        versions = {'control': control_revision, 'automatic-mode': mode_revision}
        names = []
        for bundle in items:
            for item in bundle:
                versions[item['key']] = item['mod_revision']
                names.append(item['key'])
        committed = delete_keys(store, versions, names)
        if committed is None:
            return False
        deleted += len(names)
        bundles += len(items)
        if after_chunk is not None:
            after_chunk(committed)
        return True

    def flush():
        nonlocal already, chunk_items, chunk_key_count
        if not chunk_items:
            return
        items = chunk_items
        chunk_items, chunk_key_count = [], 0
        # 32키 CAS txn이 모든 키의 mod_revision과 control·automatic-mode를 원자 검사하므로
        # 정상 경로에서는 키별 사전 조회 없이 즉시 삭제하고, CAS 불일치 시에만 원인을 판별한다.
        if commit_bundles(items):
            return
        cur_ctrl, cur_ctrl_rev = store.read('control')
        cur_mode = store.automatic_mode(control['controller_boot_id']) if type(cur_ctrl) is dict else {}
        if cur_ctrl_rev != control_revision or int(cur_mode.get('revision', 0)) != mode_revision:
            raise ValueError('control/mode/history changed; preserve partial progress')
        remaining_items = []
        for bundle in items:
            current = [store.read(item['key'])[1] for item in bundle]
            if not any(current):
                already += 1
                continue
            if current != [item['mod_revision'] for item in bundle]:
                # 보관 이후 바뀐 키는 지우지 않고 전체를 멈춘다. 새 보관·계획이 필요하다.
                raise ValueError('history changed; preserve plan and inspect before resuming')
            remaining_items.append(bundle)
        if remaining_items and not commit_bundles(remaining_items):
            raise ValueError('control/mode/history changed; preserve partial progress')

    next_index = len(candidates)
    for index in range(start_index, len(candidates)):
        bundle = candidates[index]['keys']
        if max_deletes is not None and deleted + chunk_key_count + len(bundle) > max_deletes:
            next_index = index
            break
        if chunk_key_count + len(bundle) > MAX_TXN_KEYS:
            flush()
        chunk_items.append(bundle)
        chunk_key_count += len(bundle)
    flush()
    status = 'PRUNED' if next_index == len(candidates) else 'PARTIAL'
    return dict(status=status, deleted_keys=deleted, deleted_bundles=bundles, already_deleted=already,
                next_index=next_index, remaining=len(candidates) - next_index, physical_reclamation=False)


class _KitPeer:
    """기존 노드별 client.py 묶음의 TLS·인증을 재사용하는 읽기용 연결이다."""

    def __init__(self, endpoint, context, token):
        target = urlsplit(endpoint)
        self.connection = http.client.HTTPSConnection(target.hostname, target.port, context=context, timeout=10)
        self.token = token

    def request(self, method, path, body):
        if path != '/v3/kv/range':
            raise ValueError('plan CLI is read-only')
        self.connection.request(method, path, json.dumps(body),
                                {'Content-Type': 'application/json', 'Authorization': self.token})
        response = self.connection.getresponse()
        raw = response.read(1048577)
        if len(raw) > 1048576:
            raise ValueError('response too large')
        return response.status, json.loads(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--receipts', type=Path, required=True, help='stored 영수증 폴더; 적용 시 재조회 필요')
    parser.add_argument('--client-kit', type=Path, required=True, help='기존의 신뢰된 노드별 client.py 묶음')
    parser.add_argument('--endpoint', required=True)
    parser.add_argument('--minipc-stored', type=Path, help='미니PC 저장 확인 사건 ID JSON 목록; 없으면 승인 사건 제외')
    parser.add_argument('--retention-hours', type=int, default=24, help='저장 확인 후 중앙 보관 시간(기본 24, 최소 24)')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.retention_hours < 24:
        parser.error('--retention-hours는 24 이상이어야 합니다')
    retention_seconds = args.retention_hours * 3600
    os.umask(0o077)
    root = args.client_kit.resolve(strict=True)
    sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location('owner_prune_client', root / 'client.py')
    client = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(client)
    config, context = client.settings(root)
    if args.endpoint not in config['endpoints']:
        raise ValueError('endpoint not pinned in client kit')
    client.private(root / 'credentials.json')
    credentials = json.loads((root / 'credentials.json').read_text())
    pin = json.loads((root / 'cluster.json').read_text())
    token = client.api(args.endpoint, context, '/v3/auth/authenticate', dict(
        name=config['user'], password=credentials[config['user']]))['token']
    stored = set(json.loads(args.minipc_stored.read_text())) if args.minipc_stored else None
    peer = _KitPeer(args.endpoint, context, token)
    try:
        store = PartitionedStore(peer, str(pin['cluster_id']), None, clock=time.time, compact_observations=False)
        plan = build_plan(args.archive, lambda batch: json.loads(
            (args.receipts / (batch['batch_id'] + '.json')).read_bytes()), store,
            cutoff=time.time() - retention_seconds,
            minipc_stored=None if stored is None else (lambda event_id, row: event_id in stored),
            retention_seconds=retention_seconds)
    finally:
        peer.connection.close()
    archive.save(args.output, archive.wire(plan))
    print(json.dumps({k: v for k, v in plan.items() if k != 'candidates'}))


if __name__ == '__main__':
    main()
