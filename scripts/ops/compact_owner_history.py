#!/usr/bin/env python3
"""보관된 구형 receive 요청의 중복 원문만 축소한다. CLI는 계획만 만들며 키를 삭제하지 않는다."""

import argparse
import base64
import json
import os
import re
from pathlib import Path

from scripts.ops import archive_owner_history as archive
from src.services.edge_ownership import _encode, _utc

# 4노드 누적 스냅샷(2MiB 배치 150개 이상) 검증에 맞추되 무제한 메모리 적재는 차단한다.
MAX_BATCHES = 512


def archived_records(directory, receipt):
    """완료 목록과 stored 재조회 콜백을 원문에 대조한 뒤에만 후보 생성을 허용한다."""
    directory = Path(directory)
    catalog_raw = (directory / 'catalog.json').read_bytes()
    catalog = json.loads(catalog_raw)
    if (catalog.get('version') != 1 or not str(catalog['cluster_id']).isdecimal()
            or int(catalog['revision']) <= 0 or not 0 < len(catalog['batches']) <= MAX_BATCHES
            or not isinstance(catalog.get('groups'), dict)):
        raise ValueError('invalid archive catalog')
    extra = set(catalog['groups']) - set(archive.GROUPS)
    if not set(archive.GROUPS) <= set(catalog['groups']) or not extra <= set(getattr(archive, 'OPTIONAL_GROUPS', ())):
        raise ValueError('invalid archive catalog groups')
    records, batches = {}, set()
    groups = dict.fromkeys(catalog['groups'], 0)
    total_bytes = 0
    for batch in catalog['batches']:
        batch_id = batch['batch_id']
        if not re.fullmatch('[0-9a-f]{32}', batch_id) or batch_id in batches:
            raise ValueError('invalid or duplicate archive batch')
        batches.add(batch_id)
        folder = directory / batch_id
        archive.verify_receipt(folder, receipt(batch), batch)
        manifest = json.loads((folder / 'manifest.json').read_bytes())
        if (manifest['source_cluster_id'] != catalog['cluster_id']
                or manifest['source_revision'] != catalog['revision']
                or manifest['files'][0]['bytes'] > archive.MAX_BATCH):
            raise ValueError('archive snapshot mismatch')
        for line in (folder / 'owner-records.jsonl').read_bytes().splitlines():
            row = json.loads(line)
            key = base64.b64decode(row['key'], validate=True).decode()
            raw = base64.b64decode(row['value'], validate=True)
            suffix = key.removeprefix(archive.PREFIX)
            group, separator, name = suffix.partition('/')
            revision = int(row['mod_revision'])
            if (not key.startswith(archive.PREFIX) or group not in groups or not separator or not name
                    or suffix in records or not 0 < revision <= int(catalog['revision'])
                    or row['cluster_id'] != catalog['cluster_id']
                    or row['snapshot_revision'] != catalog['revision'] or len(raw) > 49152):
                raise ValueError('invalid archive record')
            value = json.loads(raw)
            if type(value) is not dict:
                raise ValueError('invalid archive value')
            records[suffix] = (value, revision, raw)
            groups[group] += 1
            total_bytes += len(raw)
            if len(records) > archive.MAX_RECORDS or total_bytes > archive.MAX_TOTAL_BYTES:
                raise ValueError('archive bound exceeded')
    if (groups != catalog['groups'] or len(records) != catalog['records']
            or total_bytes != catalog['value_bytes']):
        raise ValueError('incomplete archive')
    return catalog, archive.digest(catalog_raw), records


def build_plan(directory, receipt):
    """결과·ACK·중복 방지 순번은 남기고 같은 결과의 이중 원문만 후보로 만든다."""
    catalog, catalog_sha, records = archived_records(directory, receipt)
    candidates = []
    before = after = 0
    for suffix, (value, revision, raw) in sorted(records.items()):
        if not suffix.startswith('requests/') or 'command' not in value:
            continue
        command = value['command']
        if not isinstance(command, dict) or command.get('operation') != 'receive':
            continue
        if (set(value) != {'command', 'response'}
                or set(command) != {'operation', 'identity', 'payload', 'controller_boot_id'}
                or raw != _encode(value).encode()):
            raise ValueError('unexpected legacy receive format')
        response = value['response']
        result = records.get('results/' + response['event_id'])
        body = _encode(command['payload'])
        if (result is None or result[0]['body'] != body
                or result[0]['node_id'] != command['identity']
                or result[0]['event_id'] != response['event_id']
                or result[0]['sha256'] != archive.digest(body.encode())
                or _encode(dict(stored=True, event_id=result[0]['event_id'], sha256=result[0]['sha256'],
                                decision=result[0]['decision'], reason=result[0]['reason'],
                                received_at=_utc(result[0]['received_at']))) != _encode(response)):
            raise ValueError('archived receive/result/ACK mismatch')
        replacement = dict(command_sha256=archive.digest(_encode(command).encode()), response=response)
        size = len(_encode(replacement).encode())
        if size >= len(raw):
            continue
        candidates.append(dict(key=suffix, mod_revision=revision, original_sha256=archive.digest(raw),
                               replacement=replacement))
        before += len(raw)
        after += size
    return dict(version=1, cluster_id=catalog['cluster_id'], catalog_sha256=catalog_sha,
                source_revision=catalog['revision'], candidates=candidates,
                candidate_count=len(candidates), original_bytes=before, replacement_bytes=after,
                saved_value_bytes=before - after,
                scope='receive duplicate payload only; no key deletion or physical DB reclamation')


def apply_plan(store, directory, receipt, plan, *, compatible_readers=False,
               start_index=0, max_writes=None):
    """신구 형식을 읽는 제어기 배포 확인 후에만 호출하며 경합·응답 불명은 중단한다.

    256MiB 한도 근처에서는 대량 일괄 수정 시 bbolt COW 페이지가 누적되어 NOSPACE가 날 수 있으므로,
    start_index·max_writes로 제한 구간만 수정한 뒤 MVCC compact/defrag를 끼워 넣을 수 있게 지원한다.
    """
    if compatible_readers is not True:
        raise ValueError('compatible reader deployment required')
    candidates = plan.get('candidates') if isinstance(plan, dict) else None
    if (type(start_index) is not int or not isinstance(candidates, list)
            or not 0 <= start_index <= len(candidates)):
        raise ValueError('invalid start_index')
    if max_writes is not None and (type(max_writes) is not int or max_writes <= 0):
        raise ValueError('invalid max_writes')
    # 호출자는 저장된 응답 대신 미니PC Status 재조회를 넘긴다. 계획 변조도 거절한다.
    # 후보가 많아 계획 JSON이 48KiB를 넘겨도 비교할 수 있도록 단일 키 크기 제한이 없는 archive.wire로 대조한다.
    expected = build_plan(directory, receipt)
    if archive.wire(expected) != archive.wire(plan) or store.cluster_id != plan['cluster_id']:
        raise ValueError('plan or cluster mismatch')
    control, control_revision = store.read('control')
    if type(control) is not dict or 'controller_boot_id' not in control:
        raise ValueError('existing control required')
    mode = store.automatic_mode(control['controller_boot_id'])
    mode_revision = int(mode['revision'])
    if mode['enabled'] or not mode_revision:
        raise ValueError('explicit shared OFF required')
    changed = resumed = 0
    next_index = len(candidates)
    for start in range(start_index, len(candidates), 32):
        if max_writes is not None and changed >= max_writes:
            next_index = start
            break
        batch_limit = 32 if max_writes is None else min(32, max_writes - changed)
        chunk = candidates[start:start + batch_limit]
        versions = {'control': control_revision, 'automatic-mode': mode_revision}
        values = {}
        for candidate in chunk:
            key = candidate['key']
            current, revision = store.read(key)
            if _encode(current) == _encode(candidate['replacement']):
                resumed += 1
                continue
            if (revision != candidate['mod_revision']
                    or archive.digest(_encode(current).encode()) != candidate['original_sha256']):
                raise ValueError('request changed; preserve plan and inspect before resuming')
            versions[key] = revision
            values[key] = candidate['replacement']
        if values:
            # 결과 수신도 control을 갱신하므로 시험 중 쓰기와 경합하면 자동 재시도하지 않는다.
            committed = store._commit(versions, values)
            if committed is None:
                raise ValueError('control/mode/request changed; preserve partial progress')
            changed += len(values)
        if batch_limit < 32 and start + batch_limit < len(candidates):
            next_index = start + batch_limit
            break
    if next_index == len(candidates) and start_index == 0 and max_writes is None:
        return dict(status='COMPACTED', changed=changed, already_compact=resumed,
                    deleted_keys=0, physical_reclamation=False)
    status = 'COMPACTED' if next_index == len(candidates) else 'PARTIAL'
    return dict(status=status, changed=changed, already_compact=resumed,
                next_index=next_index, remaining=len(candidates) - next_index,
                deleted_keys=0, physical_reclamation=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--receipts', type=Path, required=True, help='stored 영수증 폴더; 운영 적용 시 재조회 필요')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    plan = build_plan(args.archive, lambda batch: json.loads(
        (args.receipts / (batch['batch_id'] + '.json')).read_bytes()))
    archive.save(args.output, archive.wire(plan))
    print(json.dumps({k: v for k, v in plan.items() if k != 'candidates'}))


if __name__ == '__main__':
    main()
