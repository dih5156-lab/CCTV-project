"""etcd txn 계약만 모형 검증한다. 서버/네트워크/프로세스 실행은 금지한다."""

import copy
import json
import socket
import subprocess
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Lock

import pytest

from src.services.edge_orchestrator import RegistryError
from src.services.edge_shared_owner.etcd_owner_cas import (
    CommitUnknown,
    commit_transition,
    encode,
)


class Gateway:
    """단일 임계구역의 KV 모형이며 Raft/내구성 검증을 대신하지 않는다."""

    def __init__(self):
        self.rev = 1
        self.key = encode('/smartpole/owner-cas-candidate-v1/camera_1/state')
        self.data = {self.key: (encode('{}'), 1)}
        self.calls = []
        self.lock = Lock()
        self.after = None
        self.barrier = None
        self.cluster = '123'

    def header(self):
        return dict(cluster_id=self.cluster, revision=str(self.rev))

    def read(self, key):
        value = self.data.get(key)
        return dict(header=self.header(), kvs=[] if value is None else
                    [dict(key=key, value=value[0], mod_revision=str(value[1]))])

    def request(self, method, path, payload):
        assert method == 'POST'
        if path.endswith('/txn') and self.barrier:
            self.barrier.wait(timeout=2)
        with self.lock:
            self.calls.append((path, copy.deepcopy(payload)))
            if path.endswith('/range'):
                assert payload.get('serializable') is False
                return 200, self.read(payload['key'])
            assert path == '/v3/kv/txn'
            compares = []
            for c in payload['compare']:
                value = self.data.get(c['key'])
                assert c['result'] == 'EQUAL'
                if c['target'] == 'MOD':
                    compares.append((value[1] if value else 0) == int(c['mod_revision']))
                else:
                    assert c['target'] == 'VERSION' and c['version'] == '0'
                    compares.append(value is None)
            ok = all(compares)
            responses = []
            if ok:
                self.rev += 1
                for op in payload['success']:
                    if 'request_put' in op:
                        put = op['request_put']
                        assert set(put) == {'key','value'}  # TTL로 owner를 없애지 않는다.
                        self.data[put['key']] = (put['value'], self.rev)
                        responses.append(dict(response_put=dict(header=self.header())))
                    elif 'request_delete_range' in op:
                        delete = op['request_delete_range']
                        # 단일 키 삭제만 허용해 범위 삭제(range_end) 실수를 모형에서도 차단한다.
                        assert set(delete) == {'key'}
                        deleted = 1 if self.data.pop(delete['key'], None) is not None else 0
                        responses.append(dict(response_delete_range=dict(header=self.header(), deleted=str(deleted))))
                    else:
                        raise AssertionError(f'unsupported txn op: {op}')
            else:
                for op in payload['failure']:
                    responses.append(dict(response_range=self.read(op['request_range']['key'])))
            answer = dict(header=self.header(), succeeded=ok, responses=responses)
        if self.after:
            return self.after(answer)
        return 200, answer


@pytest.fixture(autouse=True)
def no_external(monkeypatch):
    def denied(*args, **kwargs):
        raise AssertionError('external execution forbidden')
    monkeypatch.setattr(socket.socket, 'connect', denied)
    monkeypatch.setattr(socket.socket, 'bind', denied)
    monkeypatch.setattr(subprocess, 'Popen', denied)


def commit(g, **kwargs):
    values = dict(peer=g, cluster_id='123', camera='camera_1', expected_revision=1,
                  request_id='r1', command={'action':'prepare','node':'B'},
                  state={'camera_id':'camera_1','pending':'B'})
    values.update(kwargs)
    return commit_transition(**values)


def test_state_and_request_share_one_transaction():
    g = Gateway()
    assert commit(g) == dict(status='RECORDED', revision=2, current_execution='UNKNOWN')
    assert {rev for _,rev in g.data.values()} == {2}
    assert len(g.data) == 2


def test_two_proposers_same_revision_only_one_wins():
    g = Gateway()
    g.barrier = Barrier(2)
    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(commit, g, request_id='from-A')
        d = pool.submit(commit, g, request_id='from-D')
        results = [a.result(timeout=3), d.result(timeout=3)]
    assert sorted(r['status'] for r in results) == ['CONFLICT','RECORDED']
    assert len(g.data) == 2 and g.rev == 2


def test_commit_reply_loss_retries_exact_request_without_second_write():
    g = Gateway()
    def lost(answer):
        raise ConnectionResetError('after commit')
    g.after = lost
    with pytest.raises(CommitUnknown):
        commit(g)
    assert g.rev == 2
    g.after = None
    assert commit(g)['revision'] == 2 and g.rev == 2


def test_historical_request_cannot_rewind_later_state():
    g = Gateway()
    commit(g)
    assert commit(g, request_id='r2', expected_revision=2,
                  state={'camera_id':'camera_1','active':'B'})['revision'] == 3
    assert commit(g)['revision'] == 2
    assert g.data[g.key] == (encode('{"active":"B","camera_id":"camera_1"}'),3)


def test_same_request_changed_body_is_rejected():
    g = Gateway()
    commit(g)
    assert commit(g, command={'action':'abort'})['status'] == 'REQUEST_CONFLICT'
    assert g.rev == 2


def test_missing_owner_is_not_initialized():
    g = Gateway()
    g.data.clear()
    with pytest.raises(ValueError, match='owner missing'):
        commit(g)
    assert len(g.calls) == 1


def test_wrong_cluster_blocks_before_transaction():
    g = Gateway()
    g.cluster = '999'
    with pytest.raises(ValueError, match='cluster mismatch'):
        commit(g)
    assert len(g.calls) == 1 and g.rev == 1


@pytest.mark.parametrize('field,value', [('expected_revision',True), ('expected_revision',0),
                                        ('camera','../camera'), ('request_id','a/b'),
                                        ('state',{'camera_id':'other'}), ('command',[]),
                                        ('cluster_id','wrong')])
def test_bad_input_makes_no_calls(field,value):
    g = Gateway()
    with pytest.raises((ValueError, RegistryError)):
        commit(g, **{field:value})
    assert not g.calls


@pytest.mark.parametrize('value', [float('nan'), 'x'*33000])
def test_invalid_or_large_json_makes_no_calls(value):
    g = Gateway()
    with pytest.raises(ValueError):
        commit(g, command={'value':value})
    assert not g.calls


@pytest.mark.parametrize('kind', ['missing-put','wrong-cluster','http-error','bad-revision'])
def test_malformed_ack_is_unknown_not_success(kind):
    g = Gateway()
    def corrupt(answer):
        if kind == 'missing-put':
            answer['responses'] = []
        elif kind == 'wrong-cluster':
            answer['header']['cluster_id'] = '999'
        elif kind == 'bad-revision':
            answer['header']['revision'] = '0'
        return (503 if kind == 'http-error' else 200), answer
    g.after = corrupt
    with pytest.raises(CommitUnknown):
        commit(g)
    assert g.rev == 2


def test_input_mutation_does_not_split_state_and_history():
    g = Gateway()
    state = {'camera_id':'camera_1','pending':'B'}
    original = g.request
    def mutate(*args):
        state['pending'] = 'D'
        return original(*args)
    g.request = mutate
    commit(g, state=state)
    import base64
    values = [json.loads(base64.b64decode(value)) for value,_ in g.data.values()]
    assert all((v.get('state') or v)['pending'] == 'B' for v in values)


@pytest.mark.parametrize('value', [None, {}, '', False])
def test_malformed_falsy_receipt_is_unknown(value):
    g = Gateway()
    commit(g)
    def malformed(answer):
        answer['responses'][0]['response_range']['kvs'] = value
        return 200, answer
    g.after = malformed
    with pytest.raises(CommitUnknown):
        commit(g)


def test_no_commit_timeout_keeps_request_unknown():
    g = Gateway()
    original = g.request
    def timeout(method, path, body):
        if path.endswith('/txn'):
            raise TimeoutError('before commit')
        return original(method,path,body)
    g.request = timeout
    with pytest.raises(CommitUnknown):
        commit(g)
    assert g.rev == 1 and len(g.data) == 1
    g.request = original
    assert commit(g)['revision'] == 2


def test_wrong_success_revision_is_unknown():
    g = Gateway()
    def wrong(answer):
        answer['header']['revision'] = '1'
        return 200, answer
    g.after = wrong
    with pytest.raises(CommitUnknown):
        commit(g)
