"""기존 실행권 정책을 임시 메모리 DB에서 평가하고 CAS 상태로 내보낸다."""

import json
import sqlite3
import threading

from src.services.edge_orchestrator import _number
from src.services.edge_ownership import EdgeOwnershipStore, _encode, _uuid

# 제품 스키마와 직접 대조하는 제한 후보다. 실제 영속성은 외부 CAS가 담당한다.
SCHEMA = 'CREATE TABLE IF NOT EXISTS cameras (\n                    camera_id TEXT PRIMARY KEY, high_epoch INTEGER NOT NULL,\n                    active_id TEXT, pending_id TEXT\n                );\n                CREATE TABLE IF NOT EXISTS assignments (\n                    assignment_id TEXT PRIMARY KEY, camera_id TEXT NOT NULL,\n                    epoch INTEGER NOT NULL, node_id TEXT NOT NULL,\n                    supervisor_boot_id TEXT NOT NULL, manifest_id TEXT NOT NULL,\n                    session_id TEXT, activation_id TEXT NOT NULL,\n                    sequence_floor INTEGER, state TEXT NOT NULL,\n                    expected_id TEXT, expected_epoch INTEGER NOT NULL,\n                    verified_run TEXT, prepared_at REAL NOT NULL, activated_at REAL,\n                    sample_id TEXT, sample_at REAL,\n                    UNIQUE(camera_id, epoch)\n                );\n                CREATE TABLE IF NOT EXISTS commands (\n                    request_id TEXT PRIMARY KEY, body TEXT NOT NULL, response TEXT NOT NULL\n                );\n                CREATE TABLE IF NOT EXISTS results (\n                    event_id TEXT PRIMARY KEY, assignment_id TEXT NOT NULL,\n                    session_id TEXT NOT NULL, event_sequence INTEGER NOT NULL,\n                    activation_id TEXT, camera_id TEXT NOT NULL, node_id TEXT NOT NULL,\n                    kind TEXT NOT NULL, body TEXT NOT NULL, sha256 TEXT NOT NULL,\n                    received_at REAL NOT NULL, expires_at REAL NOT NULL,\n                    decision TEXT NOT NULL, reason TEXT NOT NULL,\n                    delivery_state TEXT NOT NULL, delivery_reason TEXT,\n                    consumed_at REAL,\n                    UNIQUE(assignment_id, session_id, event_sequence)\n                );'


def _copy_partitioned_state(snapshot):
    # 합산 임시 뷰가 아니라 실제 저장 단위별로 48KiB·JSON 검증을 유지한다.
    state = json.loads(_encode({key: value for key, value in snapshot.items() if key != 'results'}))
    state['results'] = {key: json.loads(_encode(row)) for key, row in snapshot.get('results', {}).items()}
    return state


def plan_runtime(snapshot, operation, identity, payload, registry, *, clock,
                 started_at, stale_after=10):
    """활성화/결과 정책을 재사용하며 저장 전 응답을 외부 ACK로 내보내지 않는다."""
    if operation not in ('activate', 'receive', 'consume', 'camera', 'result_progress'):
        raise ValueError('unsupported runtime operation')
    state = _copy_partitioned_state(snapshot)
    if state.get('camera_id') != 'control':
        raise ValueError('control snapshot required')
    _uuid(state['controller_boot_id'])
    _number(started_at)
    _number(stale_after)
    if not 0 < stale_after <= 300 or started_at > clock():
        raise ValueError('invalid controller timing')
    # 디스크/프로세스 잠금이나 재기동 토큰 변경 없이 기존 정책 메서드만 평가한다.
    store = EdgeOwnershipStore.__new__(EdgeOwnershipStore)
    store.registry, store.clock = registry, clock
    store.started_at, store.stale_after = started_at, stale_after
    store.boot_id, store.lock = state['controller_boot_id'], threading.RLock()
    store.db = sqlite3.connect(':memory:')
    store.db.row_factory = sqlite3.Row
    try:
        store.db.executescript(SCHEMA)
        tables = {
            'cameras': [dict(camera_id=k, **v) for k, v in state['cameras'].items()],
            'assignments': list(state['assignments'].values()),
            'results': list(state.get('results', {}).values()),
        }
        for table, rows in tables.items():
            columns = [r[1] for r in store.db.execute('PRAGMA table_info(' + table + ')')]
            for row in rows:
                if set(row) != set(columns):
                    raise ValueError('snapshot columns mismatch')
                store.db.execute('INSERT INTO ' + table + ' VALUES (' +
                                 ','.join('?' for _ in columns) + ')',
                                 [row[c] for c in columns])
        store.db.commit()
        response = (getattr(store, operation)(identity)
                    if operation in ('camera', 'result_progress')
                    else getattr(store, operation)(identity, payload))
        state['cameras'] = {
            row['camera_id']: {k: row[k] for k in ('high_epoch','active_id','pending_id')}
            for row in store.db.execute('SELECT * FROM cameras')}
        state['assignments'] = {row['assignment_id']: dict(row)
                                for row in store.db.execute('SELECT * FROM assignments')}
        state['results'] = {row['event_id']: dict(row)
                           for row in store.db.execute('SELECT * FROM results')}
        _copy_partitioned_state(state)
        return state, response
    finally:
        store.db.close()
