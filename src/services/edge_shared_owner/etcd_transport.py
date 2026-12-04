"""명시한 etcd HTTPS endpoint와 제한 토큰만 사용하는 JSON transport."""

import http.client
import json
import math
import os
import ssl
import stat
import threading
import weakref
from urllib.parse import urlsplit


class EtcdNoSpace(ValueError):
    """용량 경보이며, 쓰기 적용 여부는 기존 요청/영수증으로 별도 확인한다."""


class EtcdTLS:
    def __init__(self, endpoints, *, ca_file, token_file, cluster_id, timeout=5):
        if not endpoints or isinstance(endpoints, str):
            raise ValueError('explicit endpoints required')
        self.endpoints = []
        for endpoint in endpoints:
            url = urlsplit(endpoint)
            if (url.scheme != 'https' or not url.hostname or url.username or url.password
                    or url.path not in ('', '/') or url.query or url.fragment):
                raise ValueError('HTTPS origin required')
            self.endpoints.append((url.hostname, url.port or 2379))
        if (type(timeout) not in (int, float) or not math.isfinite(timeout)
                or not 0 < timeout <= 30):
            raise ValueError('bounded timeout required')
        if (not isinstance(cluster_id, str) or not cluster_id.isascii()
                or not cluster_id.isdecimal() or not 0 < int(cluster_id) < 2**64):
            raise ValueError('pinned cluster required')
        self.context = ssl.create_default_context(cafile=ca_file)
        self.context.minimum_version = ssl.TLSVersion.TLSv1_2
        self.token_file, self.cluster_id = token_file, cluster_id
        self.timeout, self.index = timeout, 0
        self._local = threading.local()
        self._connections = weakref.WeakKeyDictionary()
        self._lock = threading.Lock()
        self._closed = False

    def _connection(self):
        # DDS 연속 저장의 TLS 비용을 줄이되 HTTP 요청은 스레드 사이에 공유하지 않는다.
        with self._lock:
            if self._closed:
                raise ValueError('etcd transport closed')
            endpoint = self.endpoints[self.index]
            previous = getattr(self._local, 'connection', None)
            if previous is not None and self._local.endpoint != endpoint:
                previous.close()
                previous = None
            if previous is None:
                previous = http.client.HTTPSConnection(*endpoint, timeout=self.timeout,
                                                       context=self.context)
                self._connections[previous] = threading.Lock()
                self._local.connection, self._local.endpoint = previous, endpoint
            return previous, self.index, self._connections[previous]

    def close(self):
        with self._lock:
            self._closed = True
            connections = list(self._connections.items())
        # 진행 중 txn의 확인/쓰기를 끊지 않고, 종료 뒤 자동 재연결도 막는다.
        for connection, lock in connections:
            with lock:
                connection.close()
        with self._lock:
            self._connections.clear()

    def _token(self):
        fd = os.open(self.token_file, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            info = os.fstat(fd)
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
                    or info.st_mode & 0o077 or not 0 < info.st_size <= 8192):
                raise ValueError('private token file required')
            token = os.read(fd, 8193).decode('ascii').strip()
            if not token or any(ord(c) <= 32 or ord(c) >= 127 for c in token):
                raise ValueError('invalid token')
            return token
        finally:
            os.close(fd)

    def request(self, method, path, payload):
        if method != 'POST' or path not in ('/v3/kv/range', '/v3/kv/txn'):
            raise ValueError('unsupported etcd operation')
        body = json.dumps(payload, allow_nan=False, separators=(',', ':')).encode()
        if len(body) > 262144:
            raise ValueError('request too large')
        token = self._token()
        connection, index, lock = self._connection()
        with lock:
            with self._lock:
                if self._closed:
                    raise ValueError('etcd transport closed')
            def send(route, data):
                connection.request('POST', route, data, {
                    'Content-Type': 'application/json', 'Authorization': token})
                response = connection.getresponse()
                raw = response.read(1048577)
                if len(raw) > 1048576:
                    raise ValueError('response too large')
                if response.status != 200:
                    # 서버 오류 본문/토큰을 예외에 포함하지 않는다. redirect도 따라가지 않는다.
                    try:
                        failure = json.loads(raw)
                    except (ValueError, UnicodeError):
                        failure = None
                    if (type(failure) is dict and type(failure.get('code')) is int
                            and failure['code'] == 8
                            and (failure.get('error') == 'etcdserver: mvcc: database space exceeded'
                                 or failure.get('message') == 'etcdserver: mvcc: database space exceeded')):
                        raise EtcdNoSpace('etcd storage full')
                    raise ValueError('etcd request rejected')
                answer = json.loads(raw)
                if (type(answer) is not dict or type(answer.get('header')) is not dict
                        or answer['header'].get('cluster_id') != self.cluster_id):
                    raise ValueError('etcd cluster mismatch')
                return response.status, answer
            try:
                if path == '/v3/kv/txn':
                    # 쓰기 전 같은 TLS 연결의 cluster를 확인한다. 부하분산기의 backend 교체는 배포 시 금지한다.
                    send('/v3/kv/range', b'{"key":"L3NtYXJ0cG9sZS8=","serializable":false}')
                    if connection.sock is None:
                        raise ValueError('connection closed before transaction')
                return send(path, body)
            except (OSError, ValueError, http.client.HTTPException):
                # 현재 명령은 재전송하지 않는다. 다음 명시적 조회만 다른 endpoint로 연결한다.
                connection.close()
                self._local.connection = None
                with self._lock:
                    if self.index == index:
                        self.index = (index + 1) % len(self.endpoints)
                raise
            except BaseException:
                connection.close()
                self._local.connection = None
                raise
