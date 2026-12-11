#!/usr/bin/env python3
"""고정 revision의 결과 이력을 미니PC 보관 묶음으로 내보낸다. etcd 쓰기·삭제는 없다."""

import argparse
import base64
import hashlib
import http.client
import importlib.util
import json
import os
import sys
import uuid
from pathlib import Path
from urllib.parse import urlsplit

PREFIX = '/smartpole/owner-partitioned-v1/'
GROUPS = ('results', 'requests', 'sequences')
OPTIONAL_GROUPS = ('assignments',)
MAX_BATCH = 2 * 1024 * 1024
# 4노드 누적 이력(30,000건 이상 사건 × 3~4그룹 ≈ 92,000+키)을 단일 스냅샷으로 내보낼 수 있도록 상한을 두되,
# 미니PC 전송 단위(MAX_BATCH=2MiB)와 페이지 크기(32개)는 기존 수신기 계약 그대로 유지한다.
MAX_RECORDS = 300000
MAX_TOTAL_BYTES = 512 * 1024 * 1024


def encoded(value):
    return base64.b64encode(value).decode('ascii')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def wire(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()


def save(path, data):
    with path.open('xb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    descriptor = os.open(path.parent, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def export_history(call, cluster_id, directory):
    """페이지마다 현재값을 섞지 않고 동일 revision·cluster를 검사해 정확한 원문을 보존한다."""
    if not isinstance(cluster_id, str) or not cluster_id.isdecimal():
        raise ValueError('invalid pinned cluster')
    directory = Path(directory)
    directory.mkdir(mode=0o700)
    revision = None

    def read(body):
        answer = call('/v3/kv/range', dict(body, serializable=False))
        header = answer['header']
        if str(header['cluster_id']) != cluster_id:
            raise ValueError('wrong cluster')
        head = int(header['revision'])
        if head <= 0 or (revision is not None and head < revision):
            raise ValueError('invalid snapshot revision')
        return answer

    head = read(dict(key=encoded((PREFIX + 'control').encode()), count_only=True))
    if int(head.get('count', 0)) != 1:
        raise ValueError('existing control required')
    revision = int(head['header']['revision'])
    batches, buffer, groups = [], bytearray(), {}
    records = total_bytes = 0

    def flush():
        if not buffer:
            return
        batch_id = uuid.uuid4().hex
        folder = directory / batch_id
        folder.mkdir(mode=0o700)
        content = bytes(buffer)
        manifest = dict(version=1, batch_id=batch_id, source_cluster_id=cluster_id,
                        source_revision=str(revision), files=[dict(
                            path='owner-records.jsonl', bytes=len(content), sha256=digest(content))])
        raw = wire(manifest)
        save(folder / 'owner-records.jsonl', content)
        save(folder / 'manifest.json', raw)
        batches.append(dict(batch_id=batch_id, manifest_sha256=digest(raw)))
        buffer.clear()

    for group in GROUPS + OPTIONAL_GROUPS:
        prefix = (PREFIX + group + '/').encode()
        end = prefix[:-1] + b'0'
        query = dict(key=encoded(prefix), range_end=encoded(end), revision=str(revision))
        expected = int(read(dict(query, count_only=True)).get('count', 0))
        if group in OPTIONAL_GROUPS and expected == 0:
            # 기존 3그룹 스냅샷 catalog 형식을 그대로 유지하고 분리 배정이 있을 때만 추가한다.
            continue
        # 수만 키를 단일 range_end로 페이지네이션하면 bbolt가 매 페이지마다 잔여 전체 개수를 재계산(O(N^2))하므로,
        # 키가 많을 때는 사전순 불변 분할([prefix..00..ff..g..end))로 쪼개어 동일 순서·무결성을 O(N)에 내보낸다.
        if expected > 256:
            points = [prefix, *(prefix + f'{i:02x}'.encode() for i in range(256)), prefix + b'g', end]
            segments = list(zip(points, points[1:]))
        else:
            segments = [(prefix, end)]
        count = 0
        for seg_start, seg_end in segments:
            start = seg_start
            while True:
                answer = read(dict(
                    revision=str(revision),
                    key=encoded(start),
                    range_end=encoded(seg_end),
                    limit='32',
                    sort_order='ASCEND',
                    sort_target='KEY',
                ))
                rows = answer.get('kvs', [])
                if type(rows) is not list or len(rows) > 32:
                    raise ValueError('invalid bounded page')
                for row in rows:
                    key = base64.b64decode(row['key'], validate=True)
                    value = base64.b64decode(row['value'], validate=True)
                    mod = int(row['mod_revision'])
                    if (not start <= key < seg_end or not key.startswith(prefix)
                            or not 0 < mod <= revision or len(value) > 49152):
                        raise ValueError('invalid archived key/value/revision')
                    if not isinstance(json.loads(value), dict):
                        raise ValueError('invalid archived record')
                    record = dict(cluster_id=cluster_id, snapshot_revision=str(revision),
                                  key=row['key'], value=row['value'], mod_revision=str(mod))
                    raw = wire(record)
                    if len(buffer) + len(raw) > MAX_BATCH:
                        flush()
                    buffer.extend(raw)
                    count += 1
                    records += 1
                    total_bytes += len(value)
                    if records > MAX_RECORDS or total_bytes > MAX_TOTAL_BYTES:
                        raise ValueError('export bound exceeded; partial files retained')
                    start = key + b'\0'
                if not answer.get('more', False):
                    break
                if not rows:
                    raise ValueError('empty continued page')
        if count != expected:
            raise ValueError('snapshot count mismatch')
        groups[group] = count
    flush()
    catalog = dict(version=1, cluster_id=cluster_id, revision=str(revision), groups=groups,
                   records=records, value_bytes=total_bytes, batches=batches,
                   scope='history archive only; not snapshot restore or deletion permission')
    # 모든 페이지가 대조된 뒤에만 완료 목록을 만든다. 중간 실패 파일은 완료로 취급하지 않는다.
    save(directory / 'catalog.json', wire(catalog))
    return catalog


def verify_receipt(folder, receipt, expected):
    """SSH로 재조회한 stored 영수증을 로컬 원문과 대조한다. 삭제 허가로 사용하지 않는다."""
    folder = Path(folder)
    raw = (folder / 'manifest.json').read_bytes()
    manifest = json.loads(raw)
    if (manifest['batch_id'] != expected['batch_id'] or digest(raw) != expected['manifest_sha256']
            or receipt.get('status') != 'stored' or receipt.get('batch_id') != expected['batch_id']
            or receipt.get('manifest_sha256') != expected['manifest_sha256']
            or receipt.get('files') != manifest['files']):
        raise ValueError('stored archive receipt mismatch')
    if len(manifest['files']) != 1 or manifest['files'][0]['path'] != 'owner-records.jsonl':
        raise ValueError('unexpected history file')
    item = manifest['files'][0]
    data = (folder / item['path']).read_bytes()
    if len(data) != item['bytes'] or digest(data) != item['sha256']:
        raise ValueError('local archive changed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--client-kit', type=Path, required=True, help='기존의 신뢰된 노드별 client.py 묶음')
    parser.add_argument('--endpoint', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    root = args.client_kit.resolve(strict=True)
    sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location('owner_archive_client', root / 'client.py')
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
    # 수천 페이지 조회 시 매번 TLS 핸드셰이크를 반복하지 않도록 동일 엔드포인트 HTTPS 연결을 재사용한다.
    target = urlsplit(args.endpoint)
    connection = http.client.HTTPSConnection(target.hostname, target.port, context=context, timeout=10)
    try:
        def call(route, body):
            connection.request('POST', route, json.dumps(body), {
                'Content-Type': 'application/json',
                'Authorization': token,
            })
            response = connection.getresponse()
            raw = response.read(1048577)
            if response.status != 200 or len(raw) > 1048576:
                raise ValueError(f'API 거절: {route} HTTP{response.status}')
            return json.loads(raw)

        # 단일 고정 revision에서 이력 스냅샷을 내보낸 뒤 연결을 닫는다.
        catalog = export_history(call, str(pin['cluster_id']), args.output)
    finally:
        connection.close()
    print(json.dumps({k: catalog[k] for k in ('cluster_id', 'revision', 'groups', 'records', 'value_bytes')}))


if __name__ == '__main__':
    main()
