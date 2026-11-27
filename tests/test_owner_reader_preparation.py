"""호환 사본의 수정 범위와 원본/무결성/경로 보호를 검증한다."""

import json

import pytest

from scripts.ops import prepare_owner_reader as reader

LEGACY = ("import hashlib\ndef replay(saved, signature, operation):\n"
          "        if saved is not None:\n" + reader.OLD +
          "                raise ValueError('conflict')\n"
          "            return saved['response']\n"
          "def write(writes, request_key, signature, response):\n"
          "    writes[request_key] = dict(command=signature, response=response)\n")


@pytest.fixture
def bundle(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    name = 'integration/partitioned_storage.py'
    (source / 'integration').mkdir()
    raw = LEGACY.encode()
    (source / name).write_bytes(raw)
    (source / 'run.sh').write_bytes(b'#!/bin/sh\nexit 0\n')
    (source / 'run.sh').chmod(0o755)
    # 목록에 없는 설정은 새 사본에 포함하지 않는다.
    (source / 'private.json').write_text('{"not_for_copy":true}')
    manifest = ''.join(reader.digest((source / p).read_bytes()) + '  ' + p + '\n'
                       for p in (name, 'run.sh')).encode()
    (source / 'SHA256SUMS').write_bytes(manifest)
    return source, tmp_path / 'destination', reader.digest(manifest), {name: reader.digest(raw)}


def test_only_reader_changes_and_old_writer_is_preserved(bundle):
    source, destination, manifest_sha, readers = bundle
    before = {str(p.relative_to(source)): p.read_bytes() for p in source.rglob('*') if p.is_file()}
    report = reader.prepare(*bundle)
    assert report['writer_format'] == 'legacy full command' and report['fleet_compatible'] is False
    assert before == {str(p.relative_to(source)): p.read_bytes() for p in source.rglob('*') if p.is_file()}
    assert not (destination / 'private.json').exists()
    assert (destination / 'run.sh').stat().st_mode & 0o111 == 0o111
    name = next(iter(readers))
    patched = (destination / name).read_text()
    assert patched.replace(reader.NEW, reader.OLD) == LEGACY
    encode = lambda value: json.dumps(value, sort_keys=True, separators=(',', ':'))  # noqa: E731
    namespace = {'_encode': encode}
    exec(compile(patched, name, 'exec'), namespace)
    signature = dict(operation='receive', identity='jetson-a', payload={'event': 1})
    response = {'stored': True}
    assert namespace['replay'](dict(command=signature, response=response), signature, 'receive') == response
    compact = dict(command_sha256=reader.digest(encode(signature).encode()), response=response)
    assert namespace['replay'](compact, signature, 'receive') == response
    for saved, current, operation in [(compact, {'event': 2}, 'receive'),
                                      (compact, signature, 'prepare'),
                                      (dict(compact, extra=1), signature, 'receive')]:
        with pytest.raises(ValueError, match='conflict'):
            namespace['replay'](saved, current, operation)
    writes = {}
    namespace['write'](writes, 'request', signature, response)
    assert writes == {'request': dict(command=signature, response=response)}
    for line in (destination / 'SHA256SUMS').read_text().splitlines():
        expected, name = line.split('  ', 1)
        assert reader.digest((destination / name).read_bytes()) == expected


@pytest.mark.parametrize('failure', ['manifest', 'file', 'symlink', 'inventory', 'existing', 'reader_hash'])
def test_bad_source_or_existing_target_is_never_overwritten(bundle, failure):
    source, destination, manifest_sha, readers = bundle
    if failure == 'manifest':
        manifest_sha = '0' * 64
    elif failure == 'file':
        (source / 'run.sh').write_text('changed')
    elif failure == 'symlink':
        (source / 'run.sh').unlink()
        (source / 'run.sh').symlink_to(source / 'private.json')
    elif failure == 'inventory':
        readers = {}
    elif failure == 'reader_hash':
        readers = dict.fromkeys(readers, '0' * 64)
    else:
        destination.mkdir()
        (destination / 'keep').write_text('original')
    with pytest.raises((ValueError, FileExistsError)):
        reader.prepare(source, destination, manifest_sha, readers)
    if failure == 'existing':
        assert (destination / 'keep').read_text() == 'original'
        assert list(destination.iterdir()) == [destination / 'keep']
    else:
        assert not destination.exists()


def test_manifest_path_escape_is_rejected(bundle):
    source, destination, _, readers = bundle
    raw = (reader.digest(b'outside') + '  ../outside\n').encode()
    (source / 'SHA256SUMS').write_bytes(raw)
    with pytest.raises(ValueError, match='entry'):
        reader.prepare(source, destination, reader.digest(raw), readers)
    assert not destination.exists()


def test_jetson_b_uses_same_verified_ab_source_inventory():
    assert set(reader.NODES) == {'jetson-a', 'jetson-b', 'jetson-c', 'jetson-d'}
    assert reader.NODES['jetson-b'] == (
        '4cf640793258424f8ac8ddfc0b1fe89f',
        'product-quality-auto-ab-v1',
        reader.NODES['jetson-a'][2],
    )


def test_enable_compact_writer_upgrades_prepared_bundle_idempotently(bundle):
    source, destination, manifest_sha, readers = bundle
    name = next(iter(readers))
    # operation 인자가 있는 실제 execute 문맥과 동일하게 write 시그니처를 맞춘다.
    upgradable = LEGACY.replace(
        'def write(writes, request_key, signature, response):\n',
        'def write(writes, request_key, signature, response, operation):\n'
        '    # fleet_compatible=false 동안 구형 원문 쓰기를 유지한다.\n',
    ).encode()
    (source / name).write_bytes(upgradable)
    manifest = ''.join(reader.digest((source / p).read_bytes()) + '  ' + p + '\n'
                       for p in (name, 'run.sh')).encode()
    (source / 'SHA256SUMS').write_bytes(manifest)
    reader.prepare(source, destination, reader.digest(manifest), {name: reader.digest(upgradable)})

    upgraded = reader.enable_compact_writer(destination)
    assert upgraded['fleet_compatible'] is True
    assert upgraded['writer_format'] == 'receive command_sha256'
    assert reader.enable_compact_writer(destination) == upgraded

    encode = lambda value: json.dumps(value, sort_keys=True, separators=(',', ':'))  # noqa: E731
    namespace = {'_encode': encode}
    exec(compile((destination / name).read_text(), name, 'exec'), namespace)
    sig_rx = dict(operation='receive', identity='jetson-a', payload={'event': 1})
    sig_prep = dict(operation='prepare', identity='camera_100', payload={'request_id': 'r1'})
    resp = {'stored': True}
    writes = {}
    namespace['write'](writes, 'req_rx', sig_rx, resp, 'receive')
    namespace['write'](writes, 'req_prep', sig_prep, resp, 'prepare')
    assert writes['req_rx'] == {
        'command_sha256': reader.digest(encode(sig_rx).encode()),
        'response': resp,
    }
    assert writes['req_prep'] == {'command': sig_prep, 'response': resp}
    for line in (destination / 'SHA256SUMS').read_text().splitlines():
        expected, rel = line.split('  ', 1)
        assert reader.digest((destination / rel).read_bytes()) == expected

