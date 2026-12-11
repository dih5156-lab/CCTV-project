"""실제 socket 없이 TLS 설정·인증·재전송 금지 경계를 확인한다."""

import json
import ssl
import threading
import time

import pytest

from src.services.edge_shared_owner.etcd_transport import EtcdTLS


@pytest.fixture
def transport(tmp_path, monkeypatch):
    path = tmp_path/'token'
    path.write_text('test-token')
    path.chmod(0o600)
    context = ssl.create_default_context()
    monkeypatch.setattr('src.services.edge_shared_owner.etcd_transport.ssl.create_default_context', lambda **kw: context)
    peer = EtcdTLS(['https://first:2379','https://second:2379'], ca_file='test-ca',
                   token_file=path, cluster_id='123')
    calls, connections = [], []
    class Connection:
        def __init__(self, host, port, **kw):
            assert kw['context'].verify_mode == ssl.CERT_REQUIRED
            assert kw['context'].check_hostname
            self.host, self.sock, self.closed = host, object(), False
            self.status, self.raw = 200, json.dumps({'header':{'cluster_id':'123','revision':'2'}}).encode()
            connections.append(self)
        def request(self, method, route, data, headers):
            calls.append((self.host, route, headers))
            assert headers['Authorization'] == path.read_text().strip()
        def getresponse(self):
            return self
        def read(self, size):
            return self.raw[:size]
        def close(self):
            self.closed = True
    monkeypatch.setattr('src.services.edge_shared_owner.etcd_transport.http.client.HTTPSConnection', Connection)
    yield peer, path, calls, connections, Connection
    peer.close()


def test_tls_token_cluster_preflight_and_close(transport):
    peer, _, calls, connections, _ = transport
    assert peer.request('POST','/v3/kv/txn',{})[0] == 200
    assert [c[1] for c in calls] == ['/v3/kv/range','/v3/kv/txn']
    assert len(connections) == 1 and not connections[0].closed
    path = peer.token_file
    path.write_text('refreshed-test-token')
    peer.request('POST', '/v3/kv/range', {})
    peer.request('POST', '/v3/kv/txn', {})
    assert len(connections) == 1
    assert [c[1] for c in calls][-2:] == ['/v3/kv/range', '/v3/kv/txn']
    peer.close()
    assert connections[0].closed
    before = len(calls)
    with pytest.raises(ValueError, match='transport closed'):
        peer.request('POST', '/v3/kv/range', {})
    assert len(calls) == before


@pytest.mark.parametrize('endpoint', ['http://first:2379','https://u:p@first','https://first/path','https://first?q=x'])
def test_bad_endpoint_rejected(endpoint):
    with pytest.raises(ValueError):
        EtcdTLS([endpoint], ca_file='absent', token_file='absent',cluster_id='123')


def test_token_permissions_before_network(transport):
    peer,path,calls,_,_ = transport
    path.chmod(0o644)
    with pytest.raises(ValueError, match='private token'):
        peer.request('POST','/v3/kv/range',{})
    assert not calls


def test_token_symlink_rejected(transport, tmp_path):
    peer,path,calls,_,_ = transport
    link = tmp_path/'link'
    link.symlink_to(path)
    peer.token_file = link
    with pytest.raises(OSError):
        peer.request('POST','/v3/kv/range',{})
    assert not calls


def test_failed_send_never_retries_transaction(transport, monkeypatch):
    peer,_,calls,connections,cls = transport
    original = cls.request
    def fail(self, method, route, data, headers):
        original(self, method, route, data, headers)
        if route.endswith('/txn'):
            raise TimeoutError('lost reply')
    monkeypatch.setattr(cls,'request',fail)
    with pytest.raises(TimeoutError):
        peer.request('POST','/v3/kv/txn',{})
    assert len(calls) == 2 and len(connections) == 1 and connections[0].closed
    peer.request('POST','/v3/kv/range',{})
    assert calls[-1][0] == 'second'


@pytest.mark.parametrize('body,expected', [
    ({'code': 8, 'error': 'etcdserver: mvcc: database space exceeded'}, 'EtcdNoSpace'),
    ({'code': 8, 'message': 'etcdserver: mvcc: database space exceeded'}, 'EtcdNoSpace'),
    ({'code': 8, 'error': 'different-secret-error'}, 'ValueError'),
    ({'code': 7, 'error': 'etcdserver: mvcc: database space exceeded'}, 'ValueError'),
    (['private-server-body'], 'ValueError'),
    ('non-json-private-body', 'ValueError'),
])
def test_storage_full_is_classified_without_body_leak_or_retry(transport, monkeypatch, body, expected):
    peer, _, calls, connections, cls = transport
    original = cls.request
    def reject(self, method, route, data, headers):
        original(self, method, route, data, headers)
        if route.endswith('/txn'):
            self.status, self.raw = 429, (body.encode() if isinstance(body, str) else json.dumps(body).encode())
    monkeypatch.setattr(cls, 'request', reject)
    with pytest.raises(ValueError) as error:
        peer.request('POST', '/v3/kv/txn', {})
    assert type(error.value).__name__ == expected
    assert str(error.value) in ('etcd storage full', 'etcd request rejected')
    assert len(calls) == 2 and connections[0].closed


@pytest.mark.parametrize('kind', ['wrong_cluster','redirect','oversize'])
def test_invalid_response_blocks_write(transport, monkeypatch, kind):
    peer,_,calls,_,cls = transport
    def response(self):
        if kind == 'wrong_cluster':
            self.raw = b'{"header":{"cluster_id":"999","revision":"2"}}'
        elif kind == 'redirect':
            self.status = 302
        else:
            self.raw = b'x' * 1048577
        return self
    monkeypatch.setattr(cls,'getresponse',response)
    with pytest.raises(ValueError):
        peer.request('POST','/v3/kv/txn',{})
    assert len(calls) == 1 and calls[0][1].endswith('/range')


def test_parallel_threads_keep_separate_connections(transport):
    peer, _, calls, connections, _ = transport
    barrier = threading.Barrier(2)
    errors = []
    def request():
        try:
            peer.request('POST', '/v3/kv/range', {})
            barrier.wait(timeout=2)
            peer.request('POST', '/v3/kv/txn', {})
        except BaseException as error:
            errors.append(error)
    threads = [threading.Thread(target=request) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=3)
    assert not errors and all(not thread.is_alive() for thread in threads)
    assert len(connections) == 2 and len(calls) == 6
    peer.close()
    assert all(connection.closed for connection in connections)


def test_disconnected_preflight_cannot_send_transaction(transport, monkeypatch):
    peer, _, calls, connections, cls = transport
    read = cls.read
    def disconnected(self, size):
        self.sock = None
        return read(self, size)
    monkeypatch.setattr(cls, 'read', disconnected)
    with pytest.raises(ValueError, match='closed before transaction'):
        peer.request('POST', '/v3/kv/txn', {})
    assert len(calls) == 1 and connections[0].closed


def test_other_thread_failover_discards_old_endpoint(transport, monkeypatch):
    peer, _, calls, connections, cls = transport
    peer.request('POST', '/v3/kv/range', {})
    original = cls.request
    errors = []
    def failure(self, method, route, data, headers):
        original(self, method, route, data, headers)
        if threading.current_thread() is not threading.main_thread():
            raise TimeoutError('lost response')
    monkeypatch.setattr(cls, 'request', failure)
    def fail():
        try:
            peer.request('POST', '/v3/kv/range', {})
        except TimeoutError:
            errors.append(True)
    thread = threading.Thread(target=fail)
    thread.start()
    thread.join(timeout=3)
    assert errors == [True]
    peer.request('POST', '/v3/kv/range', {})
    assert connections[0].closed and calls[-1][0] == 'second'


def test_close_waits_for_active_request_without_reconnection(transport, monkeypatch):
    peer, _, calls, connections, cls = transport
    entered, release, closing = threading.Event(), threading.Event(), threading.Event()
    original = cls.request
    errors = []
    def blocked(self, method, route, data, headers):
        if route.endswith('/txn'):
            entered.set()
            assert release.wait(2)
        assert not self.closed
        original(self, method, route, data, headers)
    monkeypatch.setattr(cls, 'request', blocked)
    def request():
        try:
            peer.request('POST', '/v3/kv/txn', {})
        except BaseException as error:
            errors.append(error)
    def close():
        closing.set()
        peer.close()
    writer = threading.Thread(target=request)
    writer.start()
    assert entered.wait(2)
    closer = threading.Thread(target=close)
    closer.start()
    assert closing.wait(2)
    try:
        deadline = time.monotonic() + 2
        while not peer._closed and time.monotonic() < deadline:
            time.sleep(0.001)
        assert peer._closed and closer.is_alive() and not connections[0].closed
    finally:
        release.set()
        writer.join(3)
        closer.join(3)
    assert not errors and not closer.is_alive() and not writer.is_alive()
    assert connections[0].closed and len(calls) == 2
    with pytest.raises(ValueError, match='transport closed'):
        peer.request('POST', '/v3/kv/range', {})
    assert len(calls) == 2
