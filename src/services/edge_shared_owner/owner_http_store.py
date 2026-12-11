"""제품 HTTPS/DDS 수신을 명시적으로 선택한 공용 담당권 저장소에 연결한다."""

import hashlib
import os
import ssl
import stat
import time
from http.client import HTTPException
from pathlib import Path

from src.services.edge_orchestrator import RegistryError, _identifier
from src.services.edge_ownership import EdgeOwnershipStore, _encode, _uuid
from src.services.edge_service import _private_json

from .etcd_owner_cas import CommitUnknown
from .etcd_transport import EtcdNoSpace, EtcdTLS
from .partitioned_storage import PartitionedStore
from .runtime_policy import plan_runtime


class SharedOwnerStore:
    def __init__(self, store, boot_id, audit):
        _uuid(boot_id)
        self.store, self.boot_id, self.audit = store, boot_id, audit
        self.clock = store.clock
        self.registry = store.registry
        self._control()

    @classmethod
    def from_file(cls, path, registry, audit_directory):
        config = _private_json(path)
        expected = {"endpoints", "cluster_id", "controller_boot_id", "ca_file",
                    "cert_file", "key_file", "token_file"}
        if not isinstance(config, dict) or set(config) != expected:
            raise ValueError("explicit pinned etcd client configuration required")
        _uuid(config["controller_boot_id"])
        if not isinstance(config["endpoints"], list) or not 1 <= len(config["endpoints"]) <= 3:
            raise ValueError("1-3 explicit etcd endpoints required")
        for key in ("ca_file", "cert_file", "key_file", "token_file"):
            value = Path(config[key])
            info = value.lstat()
            if not value.is_absolute() or not stat.S_ISREG(info.st_mode):
                raise ValueError("absolute regular TLS/token files required")
            if key in ("key_file", "token_file") and (info.st_uid != os.geteuid() or info.st_mode & 0o077):
                raise ValueError("private TLS key/token ownership required")
        peer = EtcdTLS(config["endpoints"], ca_file=config["ca_file"],
                       token_file=config["token_file"], cluster_id=config["cluster_id"], timeout=2)
        # 기존 CN 없는 클라이언트 인증서로 mTLS와 gateway 토큰 인증을 함께 유지한다.
        peer.context.load_cert_chain(config["cert_file"], config["key_file"])
        store = PartitionedStore(peer, config["cluster_id"], registry, clock=time.time)
        # 거부 원문 감사만 로컬에 보관한다. 이 객체의 prepare/receive는 호출하지 않는다.
        audit = EdgeOwnershipStore(audit_directory, registry)
        try:
            # 최초 담당권 읽기에서 연결이 끊기면 전송기가 선택한 다음 멤버로 이어간다.
            for attempt in range(len(config["endpoints"])):
                try:
                    return cls(store, config["controller_boot_id"], audit)
                except RegistryError as error:
                    cause = error.__cause__
                    if (not isinstance(cause, OSError) or isinstance(cause, ssl.SSLError)
                            or attempt + 1 == len(config["endpoints"])):
                        raise
        except BaseException:
            peer.close()
            audit.close()
            raise

    @staticmethod
    def _call(operation, *args, **kwargs):
        try:
            return operation(*args, **kwargs)
        except CommitUnknown as error:
            # ACK 유실은 성공이나 신규 명령으로 치환하지 않고 원문 재조회에 맡긴다.
            if isinstance(error.__cause__, EtcdNoSpace):
                # NOSPACE도 쓰기가 반영됐을 수 있으므로 원인만 구분하고 미확정 상태를 유지한다.
                raise RegistryError(503, "owner_storage_full_commit_unconfirmed") from error
            raise RegistryError(503, "owner_commit_unconfirmed") from error
        except EtcdNoSpace as error:
            raise RegistryError(503, "owner_storage_full") from error
        except (OSError, ValueError, TypeError, KeyError, AttributeError, HTTPException) as error:
            # TLS/토큰/저장 오류의 내부 메시지를 API나 DDS 수신기에 노출하지 않는다.
            raise RegistryError(503, "owner_store_unavailable") from error

    def _control(self):
        control, revision = self._call(self.store.read, "control")
        if control is None:
            raise RegistryError(503, "shared_owner_bootstrap_required")
        if not isinstance(control, dict) or not isinstance(control.get("state"), dict):
            raise RegistryError(503, "owner_state_invalid")
        if control.get("controller_boot_id") != self.boot_id:
            raise RegistryError(409, "stale_controller_boot")
        if control.get("state", {}).get("controller_boot_id") != self.boot_id:
            raise RegistryError(503, "owner_state_invalid")
        return control, revision

    def _execute(self, action, identity, body, request_id):
        outcome = self._call(self.store.execute, action, identity, body,
                             request_id=request_id, controller_boot_id=self.boot_id)
        if outcome["status"] == "CONFLICT":
            # 표본 수신도 CAS를 바꾼다. 동일 요청의 재검증은 허용하되 정책상 409는 그대로 거절한다.
            raise RegistryError(503, "owner_cas_conflict")
        if outcome["status"] != "RECORDED":
            raise RegistryError(503, "owner_store_unavailable")
        return outcome["response"]

    def _command(self, action, identity, body):
        if not isinstance(body, dict) or body.get("controller_boot_id") != self.boot_id:
            raise RegistryError(409, "stale_controller_boot")
        request_id = _identifier(body.get("request_id"))
        return self._execute(action, identity, body, request_id)

    def prepare(self, camera_id, body):
        return self._command("prepare", camera_id, body)

    def automatic_mode(self, body=None):
        self._control()
        return self._call(self.store.automatic_mode, self.boot_id, body)

    def zones_config(self, camera_id=None, zones=None):
        self._control()
        return self._call(self.store.zones_config, self.boot_id, camera_id, zones)

    def authorize_automatic_assignment(self, assignment_id):
        self._control()
        _uuid(assignment_id)
        marker, _ = self._call(self.store.read, 'automatic-assignments/' + assignment_id)
        if not isinstance(marker, dict) or marker.get('controller_boot_id') != self.boot_id:
            raise RegistryError(403, 'not_automatic_assignment')

    def activate(self, assignment_id, body):
        return self._command("activate", assignment_id, body)

    def abort(self, assignment_id, body):
        return self._command("abort", assignment_id, body)

    def receive(self, node_id, payload):
        request_id = hashlib.sha256(_encode([node_id, payload]).encode()).hexdigest()
        return self._execute("receive", node_id, payload, request_id)

    def receipt(self, node_id, event_id):
        self._control()
        return self._call(self.store.receipt, node_id, event_id)

    def camera(self, camera_id):
        _identifier(camera_id)
        control, revision = self._control()
        _, response = self._call(plan_runtime, control["state"], "camera", camera_id, None,
                                 self.registry, clock=self.clock, started_at=control.get("started_at"))
        if self._control()[1] != revision:
            raise RegistryError(409, "owner_changed")
        return response

    def result_progress(self, camera_id):
        self._control()
        response = self._call(self.store.progress, camera_id)
        if response.get("controller_boot_id") != self.boot_id:
            raise RegistryError(409, "stale_controller_boot")
        return response

    def reject_mqtt(self, topic, payload, reason):
        return self.audit.reject_mqtt(topic, payload, reason)

    def pending(self):
        raise RegistryError(503, "shared_owner_pending_not_enabled")

    def consume(self, event_id, digest):
        raise RegistryError(503, "shared_owner_consume_not_enabled")

    def view(self, camera_id):
        raise RegistryError(503, "shared_owner_view_not_enabled")

    def close(self):
        # 수신기 종료 뒤 남은 스레드별 TLS 연결도 함께 회수한다.
        try:
            close = getattr(self.store.peer, "close", None)
            if close is not None:
                close()
        finally:
            self.audit.close()
