"""etcd JSON gateway 원자 저장 후보. 정책 검증/실행권 발급/실장비 연결은 포함하지 않는다."""

import base64
import json

from src.services.edge_orchestrator import _identifier


class CommitUnknown(RuntimeError):
    """저장 여부를 모른다. 다른 요청으로 바꾸지 말고 같은 요청을 대조해야 한다."""


def encode(value):
    return base64.b64encode(value.encode()).decode('ascii')


def revision(value):
    if type(value) is not str or not value.isascii() or not value.isdecimal() or len(value) > 19:
        raise ValueError('invalid etcd revision')
    result = int(value)
    if not 0 < result < 2**63:
        raise ValueError('invalid etcd revision')
    return result


def commit_transition(peer, cluster_id, camera, expected_revision, request_id, command, state):
    """사전 검증된 상태와 명령 이력을 같은 txn으로 저장한다. 반환값은 현재 실행 허가가 아니다."""
    _identifier(camera)
    _identifier(request_id)
    if (type(cluster_id) is not str or not cluster_id.isascii() or not cluster_id.isdecimal()
            or len(cluster_id) > 20 or not 0 < int(cluster_id) < 2**64):
        raise ValueError('invalid pinned cluster')
    if type(expected_revision) is not int or not 0 < expected_revision < 2**63:
        raise ValueError('existing owner revision required')
    if type(command) is not dict or type(state) is not dict or state.get('camera_id') != camera:
        raise ValueError('invalid prevalidated state')
    record = json.dumps(dict(camera=camera, expected_revision=expected_revision,
                             request_id=request_id, command=command, state=state),
                        sort_keys=True, separators=(',', ':'), allow_nan=False)
    if len(record.encode()) > 32768:
        raise ValueError('transition too large')
    # 사본을 직렬화해 호출자가 transport callback 도중 바꿔도 state와 이력이 어긋나지 않는다.
    snapshot = json.loads(record)['state']
    state_value = json.dumps(snapshot, sort_keys=True, separators=(',', ':'), allow_nan=False)
    prefix = '/smartpole/owner-cas-candidate-v1/'
    key, request_key = encode(prefix + camera + '/state'), encode(prefix + camera + '/requests/' + request_id)

    def call(path, payload):
        status, answer = peer.request('POST', path, payload)
        if status != 200 or type(answer) is not dict:
            raise ValueError('etcd response unavailable')
        header = answer.get('header')
        if type(header) is not dict or header.get('cluster_id') != cluster_id:
            raise ValueError('etcd cluster mismatch')
        return answer, revision(header.get('revision'))

    # 신규 DB/키를 빈 owner로 간주하지 않는다. 초기 기준 이관은 별도 검증 절차다.
    current, observed_revision = call('/v3/kv/range', dict(key=key, serializable=False))
    kvs = current.get('kvs', [])
    if (type(kvs) is not list or len(kvs) != 1 or type(kvs[0]) is not dict
            or kvs[0].get('key') != key):
        raise ValueError('existing owner missing')
    if revision(kvs[0].get('mod_revision')) > observed_revision:
        raise ValueError('future owner revision')
    transaction = dict(
        compare=[dict(key=key, target='MOD', result='EQUAL', mod_revision=str(expected_revision)),
                 dict(key=request_key, target='VERSION', result='EQUAL', version='0')],
        success=[dict(request_put=dict(key=key, value=encode(state_value))),
                 dict(request_put=dict(key=request_key, value=encode(record)))],
        failure=[dict(request_range=dict(key=request_key, serializable=False))])
    try:
        answer, txn_revision = call('/v3/kv/txn', transaction)
        succeeded, responses = answer.get('succeeded', False), answer.get('responses')
        if type(succeeded) is not bool or type(responses) is not list:
            raise ValueError('invalid transaction response')
        if succeeded:
            if len(responses) != 2 or any(type(r) is not dict or type(r.get('response_put')) is not dict for r in responses):
                raise ValueError('incomplete transaction response')
            if txn_revision <= expected_revision:
                raise ValueError('non-increasing commit revision')
            for put in responses:
                if revision(put['response_put'].get('header', {}).get('revision')) != txn_revision:
                    raise ValueError('put revision mismatch')
            saved_revision = txn_revision
        else:
            if len(responses) != 1 or type(responses[0]) is not dict or type(responses[0].get('response_range')) is not dict:
                raise ValueError('invalid transaction range')
            saved = responses[0]['response_range'].get('kvs', [])
            if type(saved) is not list:
                raise ValueError('invalid receipt range')
            if not saved:
                return dict(status='CONFLICT', current_execution='UNKNOWN')
            if (type(saved) is not list or len(saved) != 1 or type(saved[0]) is not dict
                    or saved[0].get('key') != request_key or saved[0].get('value') != encode(record)):
                return dict(status='REQUEST_CONFLICT', current_execution='UNKNOWN')
            saved_revision = revision(saved[0].get('mod_revision'))
            if not expected_revision < saved_revision <= txn_revision:
                raise ValueError('future receipt revision')
        # shortcut: 신뢰된 transport와 사전 정책검증 전제. 인증/실제 서버/실행 fencing 연결 전 배포 금지.
        return dict(status='RECORDED', revision=saved_revision, current_execution='UNKNOWN')
    except (OSError, ValueError, TypeError, AttributeError) as error:
        raise CommitUnknown('transaction outcome unknown; preserve exact request') from error
