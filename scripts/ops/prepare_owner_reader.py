#!/usr/bin/env python3
"""검증된 공개 실행 묶음에서 읽기 호환 전용 사본을 만든다. 원본·서비스·etcd는 변경하지 않는다."""

import argparse
import hashlib
import json
import os
import re
import stat
from pathlib import Path

NODES = {
    'jetson-a': ('0083100c0568429ea5d00c5a94d78708', 'product-quality-auto-ab-v1',
                 '92bab27c925d29c0a5c2565c66ed2471643a510b39e467853126f86922df5fb8'),
    # B 복귀에 따라 A와 동일한 검증 묶음(product-quality-auto-ab-v1) 기준으로 읽기 호환 사본을 준비한다.
    'jetson-b': ('4cf640793258424f8ac8ddfc0b1fe89f', 'product-quality-auto-ab-v1',
                 '92bab27c925d29c0a5c2565c66ed2471643a510b39e467853126f86922df5fb8'),
    'jetson-c': ('ea81b569259f4827a7b64ff9f1d74250', 'product-runtime-c-v1',
                 'fb20d03814d0dc8d98f59fadc68b4680ac5550a353ecf23147d6e7e387048ec5'),
    'jetson-d': ('59be8f28d3464359bdff443a8a09da55', 'product-runtime-d-v1',
                 'c30e2bfe44938b639f7be21e244330ad522356dd601297c5091e1c7f280db751'),
}
READERS = {
    'application/src/services/edge_shared_owner/partitioned_storage.py':
        'b57ee26d096c849169c5af84b90187f116ee6642797639cbd68b408ebc9eaa9c',
    'integration/partitioned_storage.py':
        '7e1f9bb950de12928d026eb41625b61e5114ab8dd99fcb8929ef7cb5ffe8f676',
}
OLD = "            if type(saved) is not dict or _encode(saved.get('command')) != _encode(signature):\n"
NEW = """            # 구형 쓰기는 유지하되 보관 후 축소된 요청도 원래 ACK로 복원한다.
            matches = type(saved) is dict and (
                ('command' in saved and _encode(saved['command']) == _encode(signature))
                or (operation == 'receive' and set(saved) == {'command_sha256', 'response'}
                    and saved['command_sha256'] == hashlib.sha256(_encode(signature).encode()).hexdigest()))
            if not matches:
"""
LEGACY_WRITER_LINE = "writes[request_key] = dict(command=signature, response=response)\n"


def _atomic_write(path, raw, mode):
    tmp = path.parent / ('.' + path.name + '.pending')
    tmp.unlink(missing_ok=True)
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    with os.fdopen(fd, 'wb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def patch_reader(raw, expected_sha):
    if digest(raw) != expected_sha:
        raise ValueError('reader source changed')
    source = raw.decode()
    if (source.count(OLD) != 1 or 'import hashlib' not in source
            or "writes[request_key] = dict(command=signature, response=response)" not in source):
        raise ValueError('unexpected reader/writer format')
    patched = source.replace(OLD, NEW)
    compile(patched, 'partitioned_storage.py', 'exec')
    return patched.encode()


def prepare(source, destination, manifest_sha, readers):
    source, destination = Path(source), Path(destination)
    if not source.is_absolute() or source.resolve(strict=True) != source:
        raise ValueError('plain absolute source directory required')
    if not destination.is_absolute() or destination.parent.resolve(strict=True) != destination.parent:
        raise ValueError('plain absolute destination parent required')
    raw_manifest = (source / 'SHA256SUMS').read_bytes()
    if digest(raw_manifest) != manifest_sha:
        raise ValueError('source manifest changed')
    files, total = {}, 0
    for line in raw_manifest.decode().splitlines():
        expected, name = line.split('  ', 1)
        relative = Path(name)
        if (not re.fullmatch('[0-9a-f]{64}', expected) or relative.is_absolute()
                or '..' in relative.parts or str(relative) != name or name in files
                or name in {'SHA256SUMS', 'READER_COMPATIBILITY.json'}):
            raise ValueError('invalid public manifest entry')
        path = source / name
        if path.resolve(strict=True) != path or not stat.S_ISREG(path.lstat().st_mode):
            raise ValueError('source symlink/non-file rejected')
        size = path.stat().st_size
        total += size
        if size > 64 * 1024 * 1024 or total > 128 * 1024 * 1024 or len(files) >= 512:
            raise ValueError('public bundle bound exceeded')
        raw = path.read_bytes()
        if digest(raw) != expected:
            raise ValueError('source file changed: ' + name)
        files[name] = (raw, stat.S_IMODE(path.stat().st_mode) & 0o755)
    actual = {name for name in files if name.endswith('/partitioned_storage.py')}
    if actual != set(readers):
        raise ValueError('reader inventory mismatch')
    changes = {}
    for name, expected in readers.items():
        raw, mode = files[name]
        patched = patch_reader(raw, expected)
        files[name] = (patched, mode)
        changes[name] = dict(before=expected, after=digest(patched))
    report = dict(status='READER_PREPARED_NOT_RUNNING', source=str(source),
                  destination=str(destination), source_manifest_sha256=manifest_sha,
                  changes=changes, writer_format='legacy full command',
                  fleet_compatible=False, scope='new copy only; old launchers remain unchanged')
    files['READER_COMPATIBILITY.json'] = ((json.dumps(report, indent=2) + '\n').encode(), 0o600)
    destination.mkdir(mode=0o700)
    # 완료 목록을 마지막에 기록한다. 실패한 사본은 보존하고 서비스 시작에 사용하지 않는다.
    for name, (raw, mode) in files.items():
        path = destination / name
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with path.open('xb') as stream:
            stream.write(raw)
        path.chmod(mode)
    manifest = ''.join(f'{digest(raw)}  {name}\n' for name, (raw, _) in sorted(files.items()))
    with (destination / 'SHA256SUMS').open('x') as stream:
        stream.write(manifest)
    for name, (raw, _) in files.items():
        if (destination / name).read_bytes() != raw:
            raise ValueError('prepared copy mismatch')
    return report


def enable_compact_writer(destination):
    """4노드 전원 읽기 호환 사본이 준비된 뒤 receive 요청의 command_sha256 축소 쓰기를 활성화한다."""
    destination = Path(destination)
    if not destination.is_absolute() or destination.resolve(strict=True) != destination:
        raise ValueError('plain absolute destination directory required')
    raw_manifest = (destination / 'SHA256SUMS').read_bytes().decode()
    entries = {}
    for line in raw_manifest.splitlines():
        expected, name = line.split('  ', 1)
        relative = Path(name)
        if (not re.fullmatch('[0-9a-f]{64}', expected) or relative.is_absolute()
                or '..' in relative.parts or name in entries):
            raise ValueError('invalid prepared manifest entry')
        path = destination / relative
        if path.resolve(strict=True) != path or not stat.S_ISREG(path.lstat().st_mode):
            raise ValueError('prepared symlink/non-file rejected')
        raw = path.read_bytes()
        if digest(raw) != expected:
            raise ValueError('prepared file changed before writer upgrade: ' + name)
        entries[name] = (raw, stat.S_IMODE(path.stat().st_mode) & 0o755)
    if 'READER_COMPATIBILITY.json' not in entries:
        raise ValueError('READER_COMPATIBILITY.json required')
    report = json.loads(entries['READER_COMPATIBILITY.json'][0])
    targets = sorted(name for name in entries if name.endswith('/partitioned_storage.py'))
    if not targets:
        raise ValueError('no partitioned_storage.py in prepared bundle')
    if report.get('fleet_compatible') is True and report.get('writer_format') == 'receive command_sha256':
        for name in targets:
            txt = entries[name][0].decode()
            if "'command_sha256'" not in txt or 'dict(command_sha256=' not in txt:
                raise ValueError('incomplete compact writer in ' + name)
        return report
    writer_changes = {}
    for name in targets:
        raw, mode = entries[name]
        source = raw.decode()
        if "'command_sha256'" not in source or 'import hashlib' not in source:
            raise ValueError('reader compatibility missing in ' + name)
        source = re.sub(
            r'^[ ]*# fleet_compatible=false[^\n]*\n',
            '',
            source,
            flags=re.MULTILINE,
        )
        matches = list(re.finditer(
            r'^([ ]*)' + re.escape(LEGACY_WRITER_LINE),
            source,
            flags=re.MULTILINE,
        ))
        if len(matches) != 1:
            raise ValueError('unexpected writer line in ' + name)
        indent = matches[0].group(1)
        replacement = (
            f"{indent}# 결과 원문은 results에 보존하고 receive 요청은 SHA256만 기록해 중복 용량을 줄인다.\n"
            f"{indent}writes[request_key] = (dict(command_sha256=hashlib.sha256(_encode(signature).encode()).hexdigest(),\n"
            f"{indent}                           response=response) if operation == 'receive'\n"
            f"{indent}                       else dict(command=signature, response=response))\n"
        )
        patched = source[:matches[0].start()] + replacement + source[matches[0].end():]
        compile(patched, 'partitioned_storage.py', 'exec')
        patched_raw = patched.encode()
        entries[name] = (patched_raw, mode)
        writer_changes[name] = dict(before=digest(raw), after=digest(patched_raw))
    updated_report = dict(
        report,
        status='READER_AND_COMPACT_WRITER_READY',
        writer_format='receive command_sha256',
        fleet_compatible=True,
        writer_changes=writer_changes,
    )
    entries['READER_COMPATIBILITY.json'] = (
        (json.dumps(updated_report, indent=2) + '\n').encode(),
        0o600,
    )
    for name in [*targets, 'READER_COMPATIBILITY.json']:
        raw, mode = entries[name]
        _atomic_write(destination / name, raw, mode)
    new_manifest = ''.join(f'{digest(raw)}  {name}\n' for name, (raw, _) in sorted(entries.items())).encode()
    _atomic_write(destination / 'SHA256SUMS', new_manifest, 0o644)
    return updated_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--node', choices=NODES, required=True)
    parser.add_argument('--enable-compact-writer', action='store_true',
                        help='기존 검증된 reader-v1 사본에 receive command_sha256 쓰기를 활성화한다')
    args = parser.parse_args()
    os.umask(0o077)
    machine_id, folder, manifest_sha = NODES[args.node]
    home = Path.home()
    if (home != Path('/home/sawwave') or os.geteuid() == 0
            or Path('/etc/machine-id').read_text().strip() != machine_id):
        raise ValueError('wrong device/user')
    target_dir = home / ('product-owner-reader-' + args.node + '-v1')
    if args.enable_compact_writer:
        print(json.dumps(enable_compact_writer(target_dir)))
        return
    readers = dict(READERS)
    if args.node not in ('jetson-a', 'jetson-b'):
        del readers['integration/partitioned_storage.py']
    report = prepare(home / folder, target_dir, manifest_sha, readers)
    print(json.dumps(report))


if __name__ == '__main__':
    main()
