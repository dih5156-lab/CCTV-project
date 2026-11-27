"""실행권과 결과/명령 이력을 분리하되 전이를 하나의 etcd txn으로 확정한다."""

import base64
import hashlib
import http.client
import json
import os
import re
from pathlib import Path

from abort_policy import plan_abort
from etcd_owner_cas import CommitUnknown, encode, revision
from prepare_policy import plan_prepare
from runtime_policy import plan_runtime

from src.services.edge_orchestrator import RegistryError, _fields, _identifier, _number
from src.services.edge_ownership import (
    EdgeOwnershipStore,
    _encode,
    _uuid,
    validate_result,
)

PREFIX = '/smartpole/owner-partitioned-v1/'
_COMPACT_RECEIPT_KEY_RE = re.compile(r'^requests/[A-Za-z0-9_.-]+$')
_HEX64_RE = re.compile(r'^[0-9a-f]{64}$')
_ROUTINE_OBSERVATION_KEYS = frozenset({'event_id', 'camera_id', 'frames_inferred'})
_COMPACT_IDENTITY_FIELDS = (
    'assignment_id', 'activation_id', 'epoch', 'supervisor_boot_id',
    'session_id', 'node_id', 'camera_id',
)


def _is_compact_observation_row(row):
    """본문 없이 요청 영수증 키만 연결한 반복 관측 축약 행인지 판별한다."""
    return isinstance(row, dict) and 'body' not in row and 'receipt_key' in row


def _can_compact_observation(row, payload, assignment, previous_progress):
    """활성 경계 첫 표본·승인 사건·거부 건은 본문을 보존하고 실행 중 반복 일반 관측만 축약 대상으로 고른다."""
    edge = payload.get('edge') if isinstance(payload, dict) else None
    event = payload.get('event') if isinstance(payload, dict) else None
    if (
        row.get('kind') != 'observation'
        or row.get('decision') != 'observed'
        or row.get('delivery_state') != 'none'
        or not isinstance(edge, dict)
        or not isinstance(event, dict)
        or set(event) != _ROUTINE_OBSERVATION_KEYS
        or not isinstance(assignment, dict)
        or assignment.get('state') != 'active'
        or not assignment.get('activated_at')
        or not row.get('activation_id')
        or assignment.get('sample_id') == row.get('event_id')
        or any(edge.get(k) != assignment.get(k) for k in _COMPACT_IDENTITY_FIELDS)
        # 활성 경계(sequence_floor) 이후 첫 본문형 표본이 progress에 기록된 뒤부터만 반복 관측을 축약한다.
        or not isinstance(previous_progress, dict)
        or previous_progress.get('event_id') == row.get('event_id')
        or previous_progress.get('event_sequence', 0) <= (assignment.get('sequence_floor') or 0)
    ):
        return False
    return True


def sequence_key(edge):
    values = [edge['assignment_id'], edge['session_id'], edge['event_sequence']]
    return 'sequences/' + hashlib.sha256(_encode(values).encode()).hexdigest()


def _progress_control_identity(control):
    """조회에서 표본 ID·시각만 제외하고 나머지 제어 상태와 자료형을 그대로 비교한다."""
    if (type(control) is not dict or type(control.get('state')) is not dict
            or type(control['state'].get('assignments')) is not dict):
        raise ValueError('invalid progress control')
    assignments = {}
    for key, row in control['state']['assignments'].items():
        if type(row) is not dict or not {'sample_id', 'sample_at'} <= row.keys():
            raise ValueError('invalid progress sample')
        sample_id, sample_at = row['sample_id'], row['sample_at']
        if (sample_id is None) != (sample_at is None):
            raise ValueError('incomplete progress sample')
        if sample_id is not None:
            _identifier(sample_id)
            _number(sample_at)
        assignments[key] = {name: value for name, value in row.items() if name not in {'sample_id', 'sample_at'}}
    # 중첩 원본을 수정하지 않는다. 직렬화 비교로 epoch의 bool/int 변경도 숨기지 않는다.
    return _encode(dict(control, state=dict(control['state'], assignments=assignments)))


def _default_compact_observations():
    """혼합 읽기 배포 완료 후 환경변수 또는 application/config/compact_observations.json으로 축약 쓰기를 켠다."""
    env_val = os.environ.get('CCTV_COMPACT_OBSERVATIONS')
    if env_val is not None:
        return env_val == '1'
    flag_path = Path(__file__).resolve().parents[1] / 'application' / 'config' / 'compact_observations.json'
    if not flag_path.is_file():
        return False
    return json.loads(flag_path.read_text(encoding='utf-8')).get('enabled') is True


class PartitionedStore:
    def __init__(self, peer, cluster_id, registry, *, clock, compact_observations=None):
        self.peer, self.cluster_id, self.registry, self.clock = peer, cluster_id, registry, clock
        # 혼합 읽기는 항상 켜고, 축약 쓰기는 전체 노드 읽기 호환 준비 후 설정으로 켠다.
        self.compact_observations = (
            _default_compact_observations()
            if compact_observations is None
            else bool(compact_observations)
        )

    def _compact_receipt_ack(self, node_id, event_id, link):
        """축약 관측 링크의 소유 노드·순번 인덱스·요청 영수증을 교차 검증하고 원래 observed ACK만 반환한다."""
        _identifier(link.get('node_id'))
        if link['node_id'] != node_id:
            raise RegistryError(404, 'receipt_not_found')
        expected_seq = sequence_key(link)
        index, _ = self.read(expected_seq)
        key = link.get('receipt_key')
        if not isinstance(key, str) or not _COMPACT_RECEIPT_KEY_RE.fullmatch(key):
            raise ValueError('invalid_observation_receipt_key')
        saved, _ = self.read(key)
        ack = saved.get('response') if isinstance(saved, dict) else None
        if (
            index != {'event_id': event_id}
            or not isinstance(ack, dict)
            or ack.get('event_id') != event_id
            or ack.get('stored') is not True
            or ack.get('decision') != 'observed'
            or not _HEX64_RE.fullmatch(str(ack.get('sha256', '')))
        ):
            raise ValueError('incomplete_observation_receipt')
        return ack

    def _call(self, path, body):
        status, answer = self.peer.request('POST', path, body)
        if (status != 200 or type(answer) is not dict or type(answer.get('header')) is not dict
                or answer['header'].get('cluster_id') != self.cluster_id):
            raise ValueError('invalid etcd response or cluster')
        return answer, revision(answer['header'].get('revision'))

    def read(self, suffix):
        key = encode(PREFIX + suffix)
        answer, head = self._call('/v3/kv/range', dict(key=key, serializable=False))
        rows = answer.get('kvs', [])
        if type(rows) is not list or len(rows) > 1:
            raise ValueError('invalid exact range')
        if not rows:
            return None, 0
        row = rows[0]
        if type(row) is not dict or row.get('key') != key:
            raise ValueError('invalid exact key')
        rev = revision(row.get('mod_revision'))
        if rev > head or type(row.get('value')) is not str or len(row['value']) > 65536:
            raise ValueError('invalid stored value')
        raw = base64.b64decode(row['value'], validate=True)
        if len(raw) > 49152:
            raise ValueError('stored value too large')
        value = json.loads(raw)
        _encode(value)
        return value, rev

    def _commit(self, versions, values):
        comparisons = [dict(key=encode(PREFIX + name), target='MOD' if rev else 'VERSION',
                            result='EQUAL', **({'mod_revision':str(rev)} if rev else {'version':'0'}))
                       for name, rev in versions.items()]
        puts = [dict(request_put=dict(key=encode(PREFIX + name), value=encode(_encode(value))))
                for name, value in values.items()]
        body = dict(compare=comparisons, success=puts, failure=[])
        if len(json.dumps(body).encode()) > 262144:
            raise ValueError('transaction too large')
        try:
            answer, rev = self._call('/v3/kv/txn', body)
            succeeded = answer.get('succeeded', False)
            responses = answer.get('responses', [])
            if type(succeeded) is not bool or type(responses) is not list:
                raise ValueError('invalid transaction response')
            if not succeeded:
                if responses:
                    raise ValueError('unexpected conflict response')
                return None
            if rev <= max(versions.values(), default=0) or len(responses) != len(puts):
                raise ValueError('invalid committed revision or puts')
            for response in responses:
                if (type(response) is not dict or type(response.get('response_put')) is not dict
                        or revision(response['response_put'].get('header', {}).get('revision')) != rev):
                    raise ValueError('invalid put response')
            return rev
        except (OSError, ValueError, TypeError, AttributeError, http.client.HTTPException) as error:
            raise CommitUnknown('preserve request; transaction outcome unknown') from error

    def initialize_empty(self, controller_boot_id, started_at):
        """명시적 빈 namespace 초기화만 허용한다. 기존 DB 이관/재기동은 아니다."""
        _uuid(controller_boot_id)
        _number(started_at)
        if started_at > self.clock():
            raise ValueError('future controller start')
        marker = dict(controller_boot_id=controller_boot_id, started_at=started_at)
        state = dict(camera_id='control', controller_boot_id=controller_boot_id,
                     cameras={}, assignments={})
        return self._commit({'control':0, 'bootstrap':0},
                            {'control':dict(state=state, **marker), 'bootstrap':marker})

    def automatic_mode(self, controller_boot_id, body=None):
        """공용 요청 모드만 다룬다. OFF를 기존 실행 종료로 해석하지 않는다."""
        control, control_revision = self.read('control')
        if (type(control) is not dict or control.get('controller_boot_id') != controller_boot_id
                or type(control.get('state')) is not dict
                or control['state'].get('controller_boot_id') != controller_boot_id):
            raise RegistryError(409, 'stale_controller_boot')
        mode, mode_revision = self.read('automatic-mode')
        if mode is not None and (type(mode) is not dict or set(mode) != {'enabled', 'controller_boot_id'}
                                 or type(mode['enabled']) is not bool
                                 or mode['controller_boot_id'] != controller_boot_id):
            raise ValueError('invalid automatic mode')
        enabled = mode['enabled'] if mode else False
        if body is not None:
            _fields(body, {'request_id', 'controller_boot_id', 'enabled', 'expected_revision'})
            _identifier(body['request_id'])
            if body['controller_boot_id'] != controller_boot_id:
                raise RegistryError(409, 'stale_controller_boot')
            if type(body['enabled']) is not bool or type(body['expected_revision']) is not str:
                raise RegistryError(400, 'invalid_automatic_mode')
            expected = body['expected_revision']
            if expected != '0':
                try:
                    revision(expected)
                except ValueError:
                    raise RegistryError(400, 'invalid_automatic_revision') from None
            key = 'automatic-requests/' + body['request_id']
            saved, _ = self.read(key)
            if saved is not None:
                if saved != body:
                    raise RegistryError(409, 'request_id_conflict')
            else:
                if expected != str(mode_revision):
                    raise RegistryError(409, 'automatic_mode_changed')
                committed = self._commit(
                    {'control': control_revision, 'automatic-mode': mode_revision, key: 0},
                    {'automatic-mode': dict(enabled=body['enabled'], controller_boot_id=controller_boot_id), key: body})
                if committed is None:
                    raise RegistryError(409, 'automatic_mode_changed')
            # 같은 요청 재전송도 과거 ACK 대신 현재 모드를 재조회한다.
            try:
                current = self.automatic_mode(controller_boot_id)
            except RegistryError as error:
                # 저장 뒤 조회 경합을 미저장 거절(4xx)로 알리면 웹이 복원할 요청 ID를 잃는다.
                raise RegistryError(503, 'automatic_mode_refresh_required') from error
            return dict(current, acknowledged_request_id=body['request_id'])
        # 결과 표본 갱신은 공용 모드를 바꾸지 않는다. 조회 전후 제어기 세대만 확인하고 쓰기 CAS는 유지한다.
        latest, _ = self.read('control')
        if (type(latest) is not dict or latest.get('controller_boot_id') != controller_boot_id
                or type(latest.get('state')) is not dict
                or latest['state'].get('controller_boot_id') != controller_boot_id):
            raise RegistryError(409, 'stale_controller_boot')
        return dict(enabled=enabled, revision=str(mode_revision), controller_boot_id=controller_boot_id,
                    scope='shared automatic reservations', execution_state='not_checked',
                    existing_workloads='unchanged')

    def execute(self, operation, identity, payload, *, request_id, controller_boot_id):
        """기록 확정 후에만 응답한다. 오류 후 새 ID 생성/자동 재시도를 하지 않는다."""
        if operation not in ('prepare', 'abort', 'activate', 'receive', 'consume'):
            raise ValueError('unsupported owner operation')
        _identifier(identity)
        _identifier(request_id)
        _uuid(controller_boot_id)
        payload = json.loads(_encode(payload))
        control, current_revision = self.read('control')
        if control is None:
            raise ValueError('explicit bootstrap required')
        if control['controller_boot_id'] != controller_boot_id:
            raise RegistryError(409, 'stale_controller_boot')
        state = control['state']
        if state['controller_boot_id'] != controller_boot_id or 'results' in state:
            raise ValueError('invalid partitioned state')
        _number(control['started_at'])
        signature = dict(operation=operation, identity=identity, payload=payload,
                         controller_boot_id=controller_boot_id)
        request_key = 'requests/' + request_id
        saved, saved_revision = self.read(request_key)
        if saved is not None:
            # 구형 쓰기는 유지하되 보관 후 축소된 요청도 원래 ACK로 복원한다.
            matches = type(saved) is dict and (
                ('command' in saved and _encode(saved['command']) == _encode(signature))
                or (operation == 'receive' and set(saved) == {'command_sha256', 'response'}
                    and saved['command_sha256'] == hashlib.sha256(_encode(signature).encode()).hexdigest()))
            if not matches:
                raise RegistryError(409, 'request_id_conflict')
            return dict(status='RECORDED', response=saved['response'], revision=saved_revision,
                        current_execution='UNKNOWN')
        versions = {'control':current_revision, request_key:0}
        writes = {}
        if operation in ('prepare', 'abort', 'activate') and (
                type(payload) is not dict or payload.get('request_id') != request_id
                or payload.get('controller_boot_id') != controller_boot_id):
            raise ValueError('command identity mismatch')
        if operation == 'prepare':
            planned_payload = dict(payload)
            if 'automatic_revision' in planned_payload:
                expected_mode = planned_payload.pop('automatic_revision')
                mode = self.automatic_mode(controller_boot_id)
                if (type(expected_mode) is not str or not mode['enabled']
                        or mode['revision'] != expected_mode):
                    raise RegistryError(409, 'automatic_mode_changed')
                # OFF와 새 예약을 같은 txn 경계로 직렬화한다. 저장된 요청 복원은 위에서 먼저 처리한다.
                versions['automatic-mode'] = int(mode['revision'])
            planned, response = plan_prepare(state, identity, planned_payload, self.registry, clock=self.clock)
            if 'automatic_revision' in payload:
                marker = 'automatic-assignments/' + response['assignment_id']
                versions[marker] = 0
                writes[marker] = dict(controller_boot_id=controller_boot_id, request_id=request_id)
        elif operation == 'abort':
            planned, response = plan_abort(state, identity, payload)
        else:
            subset = {}
            sequence = None
            received_edge = None
            received_digest = None
            if operation == 'receive':
                received_edge, event_id, _, _, _, received_digest = validate_result(
                    identity, payload, self.clock()
                )
                edge = received_edge
                sequence = sequence_key(edge)
                index, index_revision = self.read(sequence)
                versions[sequence] = index_revision
                ids = {event_id}
                if index is not None:
                    if type(index) is not dict:
                        raise ValueError('invalid sequence index')
                    _identifier(index['event_id'])
                    ids.add(index['event_id'])
            elif operation == 'consume':
                event_id, ids = identity, {identity}
            else:
                ids = set()
            for event in ids:
                key = 'results/' + event
                row, row_revision = self.read(key)
                versions[key] = row_revision
                if row is not None:
                    if _is_compact_observation_row(row):
                        # 72시간 재연결 등 축약 관측의 재전송·순번 충돌을 본문 없이 요청 영수증 해시로 판정한다.
                        if operation == 'consume':
                            raise RegistryError(409, 'result_not_accepted')
                        if operation == 'receive':
                            if index is not None and event == index['event_id']:
                                if sequence_key(row) != sequence:
                                    raise ValueError('sequence result mismatch')
                            if event != event_id:
                                raise RegistryError(409, 'sequence_conflict')
                            if row.get('node_id') != identity:
                                raise RegistryError(409, 'wrong_owner')
                            if index != {'event_id': event_id} or sequence_key(row) != sequence:
                                raise RegistryError(409, 'sequence_conflict')
                            ack = self._compact_receipt_ack(identity, event_id, row)
                            if (
                                ack['sha256'] != received_digest
                                or row.get('assignment_id') != received_edge['assignment_id']
                                or row.get('session_id') != received_edge['session_id']
                                or row.get('event_sequence') != received_edge['event_sequence']
                            ):
                                raise RegistryError(409, 'event_id_conflict')
                            return dict(
                                status='RECORDED',
                                response=ack,
                                revision=row_revision,
                                current_execution='UNKNOWN',
                            )
                        raise ValueError('invalid result identity')
                    if type(row) is not dict or row.get('event_id') != event:
                        raise ValueError('invalid result identity')
                    if operation == 'receive' and index is not None and event == index['event_id']:
                        if sequence_key(row) != sequence:
                            raise ValueError('sequence result mismatch')
                    subset[event] = row
                elif operation == 'receive' and index is not None and event == index['event_id']:
                    raise ValueError('sequence without result')
            projected = dict(state, results=subset)
            planned, response = plan_runtime(projected, operation, identity, payload,
                                             self.registry, clock=self.clock,
                                             started_at=control['started_at'])
            results = planned.pop('results')
            for event, row in results.items():
                if row != subset.get(event):
                    writes['results/' + event] = row
            if sequence is not None:
                writes[sequence] = dict(event_id=event_id)
        compact_observation_row = None
        if operation == 'receive' and response['decision'] in ('accepted', 'observed'):
            row = results[event_id]
            progress_key = 'progress/' + row['assignment_id']
            previous, previous_revision = self.read(progress_key)
            versions[progress_key] = previous_revision
            assignment_row = state['assignments'].get(row['assignment_id'])
            # 제어 상태가 변하지 않는 실행 중 반복 일반 관측은 본문 대신 요청 영수증 링크만 남겨 etcd 증가를 줄인다.
            if (
                self.compact_observations
                and _encode(planned) == _encode(state)
                and _can_compact_observation(row, payload, assignment_row, previous)
            ):
                compact_observation_row = row
            else:
                marker = dict(event_id=event_id, event_sequence=row['event_sequence'], expires_at=row['expires_at'])
                progress = dict(previous or marker)
                if (previous is None or previous['event_sequence'] < row['event_sequence']
                        or previous['expires_at'] <= self.clock()):
                    progress.update(marker)
                accepted = progress.get('accepted')
                if response['decision'] == 'accepted' and (
                    accepted is None or accepted['event_sequence'] < row['event_sequence']
                    or accepted['expires_at'] <= self.clock()
                ):
                    progress['accepted'] = marker
                if progress != previous:
                    writes[progress_key] = progress
        # 결과/순번 인덱스와 제어 revision 비교(versions['control'])는 항상 유지하고,
        # 상태가 같을 때는 불필요한 control 덮어쓰기를 줄여 축약 관측 및 다채널 동시 수신 경합을 완화한다.
        if _encode(planned) != _encode(state):
            writes['control'] = dict(control, state=planned)
        elif compact_observation_row is not None:
            row = compact_observation_row
            writes['results/' + event_id] = dict(
                receipt_key=request_key,
                node_id=row['node_id'],
                assignment_id=row['assignment_id'],
                session_id=row['session_id'],
                event_sequence=row['event_sequence'],
            )
            writes['latest-observation/' + row['camera_id']] = dict(
                event_id=event_id,
                assignment_id=row['assignment_id'],
                session_id=row['session_id'],
                activation_id=row['activation_id'],
                node_id=row['node_id'],
                event_sequence=row['event_sequence'],
                expires_at=row['expires_at'],
                captured_at=payload['edge']['captured_at'],
                frames_inferred=payload['event']['frames_inferred'],
            )
        # 결과 원문은 results에 보존하고 receive 요청은 SHA256만 기록해 중복 용량을 줄인다.
        writes[request_key] = (dict(command_sha256=hashlib.sha256(_encode(signature).encode()).hexdigest(),
                                   response=response) if operation == 'receive'
                               else dict(command=signature, response=response))
        committed = self._commit(versions, writes)
        if committed is None:
            return dict(status='CONFLICT', current_execution='UNKNOWN')
        return dict(status='RECORDED', response=response, revision=committed,
                    current_execution='UNKNOWN')

    def receipt(self, node_id, event_id):
        """현재 담당권과 무관하게 같은 노드가 이미 저장한 원문 또는 축약 관측의 ACK만 돌려준다."""
        _identifier(node_id)
        _identifier(event_id)
        row, _ = self.read('results/' + event_id)
        if row is None:
            raise RegistryError(404, 'receipt_not_found')
        if _is_compact_observation_row(row):
            return self._compact_receipt_ack(node_id, event_id, row)
        if not isinstance(row, dict) or row.get('event_id') != event_id:
            raise ValueError('invalid receipt identity')
        _identifier(row.get('node_id'))
        if row['node_id'] != node_id:
            raise RegistryError(404, 'receipt_not_found')
        _number(row['received_at'])
        # 재기동/담당 전환 후에도 원래 저장 시각으로 검증하며 현재 결과로 승격하지 않는다.
        payload = json.loads(row['body'])
        edge, saved_id, _, _, body, digest = validate_result(node_id, payload, row['received_at'])
        if (saved_id != event_id or body != row['body'] or digest != row['sha256']
                or any(row[key] != edge[key] for key in (
                    'assignment_id', 'session_id', 'event_sequence', 'activation_id', 'camera_id'))
                or row['kind'] != payload['kind']
                or row['decision'] not in ('accepted', 'observed', 'rejected')
                or not isinstance(row['reason'], str)):
            raise ValueError('invalid receipt content')
        return EdgeOwnershipStore._ack(self, row)

    def progress(self, camera_id):
        """조회 전후 담당 경계가 같은 현재 담당과 최근 결과만 읽는다."""
        _identifier(camera_id)
        control, _ = self.read('control')
        if control is None:
            raise ValueError('explicit bootstrap required')
        identity = _progress_control_identity(control)
        state = control['state']
        camera = state['cameras'].get(camera_id, {})
        active_id = camera.get('active_id')
        rows = {}
        if active_id:
            pointer, _ = self.read('progress/' + active_id)
            if pointer:
                for marker in (pointer, pointer.get('accepted')):
                    if marker is None or marker['expires_at'] <= self.clock() or marker['event_id'] in rows:
                        continue
                    event_id = _identifier(marker['event_id'])
                    row, _ = self.read('results/' + event_id)
                    if row is None or row['assignment_id'] != active_id or row['event_id'] != event_id:
                        raise ValueError('invalid progress result')
                    rows[event_id] = row
        after, _ = self.read('control')
        # 수신마다 control revision도 바뀐다. 표본만 갱신된 조회는 허용하고 쓰기 CAS는 유지한다.
        if identity != _progress_control_identity(after):
            raise RegistryError(409, 'owner_changed')
        # 마지막 원격 읽기 대기도 신선도 판정에 포함한다.
        _, response = plan_runtime(dict(state, results=rows), 'result_progress', camera_id,
                                   None, self.registry, clock=self.clock,
                                   started_at=control['started_at'])
        # shortcut: 최대 순번 결과 하나만 조회한다. 만료 시 과거 결과로 대체하지 않고 보수적으로 대기한다.
        return response
