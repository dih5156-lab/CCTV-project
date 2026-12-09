"""명시한 etcd HTTPS endpoint와 제한 토큰만 사용하는 JSON transport."""

import http.client
import json
import math
import os
import ssl
import stat
from urllib.parse import urlsplit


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
        host, port = self.endpoints[self.index]
        connection = http.client.HTTPSConnection(host, port, timeout=self.timeout,
                                                 context=self.context)
        def send(route, data):
            connection.request('POST', route, data, {
                'Content-Type': 'application/json', 'Authorization': token})
            response = connection.getresponse()
            raw = response.read(1048577)
            if len(raw) > 1048576:
                raise ValueError('response too large')
            # 조회의 일시 불가만 구별한다. 이 계층에서 요청이나 txn을 재전송하지 않는다.
            if route == '/v3/kv/range' and response.status in (502, 503, 504):
                raise ConnectionError('etcd range temporarily unavailable')
            if response.status != 200:
                # 서버 오류 본문/토큰을 예외에 포함하지 않는다. redirect도 따라가지 않는다.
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
            self.index = (self.index + 1) % len(self.endpoints)
            raise
        finally:
            connection.close()
