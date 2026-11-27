"""기존 인계 실행기의 요청 인터페이스를 공용 저장소에 연결한다."""

import hashlib

from src.services.edge_orchestrator import RegistryError, _identifier
from src.services.edge_ownership import _encode

from .etcd_owner_cas import CommitUnknown


class OwnerControlPeer:
    """HTTP 서버가 아닌 프로세스 내부 연결이다. 인증은 저장 transport에서 수행한다."""

    def __init__(self, store):
        self.store = store

    def request(self, method, path, body=None):
        try:
            parts = path.split('/')
            if method == 'GET' and path == '/v1/nodes' and body is None:
                return 200, {'nodes': self.store.registry.list_nodes()}
            if (len(parts) == 5 and parts[:2] == ['', 'v1']
                    and parts[2] == 'cameras' and parts[4] == 'progress'
                    and method == 'GET' and body is None):
                return 200, self.store.progress(parts[3])
            if (len(parts) == 6 and parts[:3] == ['', 'v1', 'nodes']
                    and parts[4] == 'receipts' and method == 'GET' and body is None):
                # 노드 인증은 외부 API가 담당한다. 내부 연결도 노드별 저장 경계를 유지한다.
                return 200, self.store.receipt(parts[3], parts[5])
            if len(parts) != 5 or parts[:2] != ['', 'v1'] or method != 'POST':
                return 404, {'error':'route_not_found'}
            resource, identity, action = parts[2:]
            _identifier(identity)
            if not ((resource == 'cameras' and action == 'prepare') or
                    (resource == 'assignments' and action in ('activate', 'abort'))):
                return 404, {'error':'route_not_found'}
            if type(body) is not dict or not {'request_id','controller_boot_id'} <= body.keys():
                return 400, {'error':'command_identity_required'}
            outcome = self.store.execute(action, identity, body, request_id=body['request_id'],
                                         controller_boot_id=body['controller_boot_id'])
            if outcome['status'] != 'RECORDED':
                return 409, {'error':'owner_changed'}
            return 200, outcome['response']
        except RegistryError as error:
            return error.status, {'error':error.code}
        except CommitUnknown as error:
            # 미확정 응답을 성공으로 바꾸지 않고 기존 실행기의 동일 명령 복구에 넘긴다.
            raise ConnectionResetError('owner commit unconfirmed') from error

    def receive(self, node_id, payload):
        """기존 결과 수신 연결용이다. 실제 DDS 수신부 연결은 별도로 검증해야 한다."""
        control, _ = self.store.read('control')
        if control is None:
            raise ValueError('explicit bootstrap required')
        # 같은 원문은 같은 ID로 재조회하고 다른 원문의 event/sequence 충돌은 기존 정책으로 판정한다.
        request_id = hashlib.sha256(_encode([node_id, payload]).encode()).hexdigest()
        outcome = self.store.execute('receive', node_id, payload, request_id=request_id,
                                     controller_boot_id=control['controller_boot_id'])
        if outcome['status'] != 'RECORDED':
            raise RegistryError(409, 'owner_changed')
        return outcome['response']
