"""고정 revision 원문·실제 수신기 영속 ACK와 변조/누락 거절을 검증한다."""

import base64
import importlib.util
import json
import shutil
from pathlib import Path

import pytest


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


archive = load('owner_history_archive', 'scripts/ops/archive_owner_history.py')
receiver = load('owner_history_receiver', 'deploy/minipc-storage/receive.py')


class Source:
    def __init__(self):
        self.calls = []
        self.rows = [dict(key=archive.encoded((archive.PREFIX + group + f'/{i:04}').encode()),
                          value=archive.encoded(json.dumps({'body': 'x' * 200}).encode()),
                          mod_revision='8') for group in archive.GROUPS for i in range(35)]

    def __call__(self, path, body):
        assert path == '/v3/kv/range' and body['serializable'] is False
        self.calls.append(body)
        header = dict(cluster_id='123', revision='10' if len(self.calls) == 1 else '11')
        if len(self.calls) == 1:
            return dict(header=header, count='1')
        # 조회 도중 현재 revision이 늘어나도 모든 페이지는 같은 과거 revision을 지정한다.
        assert body['revision'] == '10'
        start = base64.b64decode(body['key'])
        end = base64.b64decode(body['range_end'])
        rows = sorted((r for r in self.rows if start <= base64.b64decode(r['key']) < end),
                      key=lambda r: base64.b64decode(r['key']))
        if body.get('count_only'):
            return dict(header=header, count=str(len(rows)))
        limit = int(body['limit'])
        return dict(header=header, kvs=rows[:limit], more=len(rows) > limit)


def test_fixed_revision_export_and_durable_receiver_ack(tmp_path, monkeypatch):
    monkeypatch.setattr(archive, 'MAX_BATCH', 4096)
    monkeypatch.setattr(receiver.Path, 'home', lambda: tmp_path)
    source = Source()
    folder = tmp_path / 'export'
    catalog = archive.export_history(source, '123', folder)
    assert catalog['groups'] == dict.fromkeys(archive.GROUPS, 35)
    assert catalog['records'] == 105 and len(catalog['batches']) > 1
    restored = []
    root = tmp_path / 'CCTV-Owner-Archive'
    for batch in catalog['batches']:
        local = folder / batch['batch_id']
        receiver.receive('Status', batch['batch_id'], batch['manifest_sha256'], root)
        incoming = root / '.incoming' / batch['batch_id']
        for name in ('manifest.json', 'owner-records.jsonl'):
            shutil.copyfile(local / name, incoming / name)
        receipt = receiver.receive('Commit', batch['batch_id'], batch['manifest_sha256'], root)
        archive.verify_receipt(local, receipt, batch)
        # 응답 유실 뒤 Status도 원문을 재검증하고 같은 stored 영수증을 돌려준다.
        assert receiver.receive('Status', batch['batch_id'], batch['manifest_sha256'], root) == receipt
        restored.extend(json.loads(line) for line in (root / receipt['relative_path'] / 'owner-records.jsonl').read_text().splitlines())
    assert {r['key']: r['value'] for r in restored} == {r['key']: r['value'] for r in source.rows}
    assert all(r['snapshot_revision'] == '10' for r in restored)


@pytest.mark.parametrize('failure', ['cluster', 'count', 'key', 'revision', 'empty_page'])
def test_bad_snapshot_never_leaves_completed_catalog(tmp_path, failure):
    source = Source()

    def broken(path, body):
        answer = source(path, body)
        if len(source.calls) > 1:
            if failure == 'cluster':
                answer['header']['cluster_id'] = '456'
            if failure == 'count' and body.get('count_only'):
                answer['count'] = '1'
            if answer.get('kvs'):
                if failure == 'key':
                    answer['kvs'][0] = dict(answer['kvs'][0], key=archive.encoded(b'/foreign/key'))
                if failure == 'revision':
                    answer['kvs'][0] = dict(answer['kvs'][0], mod_revision='12')
                if failure == 'empty_page':
                    answer.update(kvs=[], more=True)
        return answer

    with pytest.raises(ValueError):
        archive.export_history(broken, '123', tmp_path / 'export')
    assert not (tmp_path / 'export/catalog.json').exists()


def test_ack_does_not_accept_wrong_hash_unstored_or_changed_local_data(tmp_path):
    folder = tmp_path / 'export'
    catalog = archive.export_history(Source(), '123', folder)
    batch = catalog['batches'][0]
    local = folder / batch['batch_id']
    manifest = json.loads((local / 'manifest.json').read_text())
    receipt = dict(batch, status='stored', files=manifest['files'])
    archive.verify_receipt(local, receipt, batch)
    for invalid in (dict(receipt, status='preparing'), dict(receipt, manifest_sha256='0' * 64),
                    dict(receipt, files=[]), dict(receipt, batch_id='f' * 32)):
        with pytest.raises(ValueError):
            archive.verify_receipt(local, invalid, batch)
    with (local / 'owner-records.jsonl').open('ab') as stream:
        stream.write(b'changed')
    with pytest.raises(ValueError):
        archive.verify_receipt(local, receipt, batch)


def test_large_keyspace_segmented_export_preserves_all_hex_and_non_hex_keys(tmp_path):
    source = Source()
    # 256개를 초과하는 혼합 키(UUID hex + 대문자/기호/후미 zzzz)에서도 누락·중복·순서 역전 없이 전체 수집되는지 검증
    names = [f'{i:02x}-item-{j}' for i in range(256) for j in range(2)] + ['!early', 'A-upper', 'zzzz-tail']
    source.rows = [
        dict(
            key=archive.encoded((archive.PREFIX + 'results/' + name).encode()),
            value=archive.encoded(json.dumps({'id': name}).encode()),
            mod_revision='8',
        )
        for name in names
    ]
    folder = tmp_path / 'segmented'
    catalog = archive.export_history(source, '123', folder)
    assert catalog['groups'] == {'results': len(names), 'requests': 0, 'sequences': 0}
    exported_keys = []
    for batch in catalog['batches']:
        for line in (folder / batch['batch_id'] / 'owner-records.jsonl').read_text().splitlines():
            row = json.loads(line)
            exported_keys.append(base64.b64decode(row['key']).decode())
    assert exported_keys == sorted(archive.PREFIX + 'results/' + n for n in names)


def test_main_invokes_export_history_and_prints_catalog_summary(tmp_path, monkeypatch, capsys):
    # CLI 진입점(main)이 export_history를 호출해 catalog 요약을 정상 출력하는지 회귀 검증한다.
    kit = tmp_path / 'kit'
    kit.mkdir(mode=0o700)
    (kit / 'client.py').write_text(
        "def settings(root): return {'endpoints': ['https://127.0.0.1:12379'], 'user': 'u'}, None\n"
        "def private(path): pass\n"
        "def api(ep, ctx, route, body): return {'token': 'tok'}\n"
    )
    (kit / 'credentials.json').write_text(json.dumps({'u': 'p'}))
    (kit / 'cluster.json').write_text(json.dumps({'cluster_id': '123'}))
    out = tmp_path / 'out'

    class DummyConn:
        def __init__(self, *args, **kwargs):
            self.closed = False

        def close(self):
            self.closed = True

    called = {}

    def fake_export(call, cluster_id, output):
        called['cluster_id'] = cluster_id
        called['output'] = output
        return dict(cluster_id=cluster_id, revision='10', groups={'results': 1}, records=1, value_bytes=12)

    monkeypatch.setattr(archive.http.client, 'HTTPSConnection', DummyConn)
    monkeypatch.setattr(archive, 'export_history', fake_export)
    monkeypatch.setattr(
        archive.sys,
        'argv',
        ['archive', '--client-kit', str(kit), '--endpoint', 'https://127.0.0.1:12379', '--output', str(out)],
    )
    archive.main()
    summary = json.loads(capsys.readouterr().out)
    assert called == {'cluster_id': '123', 'output': out}
    assert summary['cluster_id'] == '123' and summary['records'] == 1
