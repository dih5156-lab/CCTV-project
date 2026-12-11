"""AI 최초 접수와 감독자 활성화가 공유하는 불변 실행 정보·sequence 경계."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import sqlite3
import stat
import threading
import time
import uuid
from contextlib import closing, contextmanager
from pathlib import Path

from src.services.edge_orchestrator import (
    RegistryError,
    _fields,
    _identifier,
    _sample_time,
    _utc,
)
from src.services.edge_ownership import _encode, _epoch, _uuid, validate_result

_APPLICATION_ID = 1162102613


def _closed_capture_session(marker):
    """미확정 표지와 마감된 세션을 구분한다. 손상된 마감 표지는 통과시키지 않는다."""
    if marker.startswith(b"!"):
        return _uuid(marker[1:].decode("ascii"))
    return None


@contextmanager
def guard_failback_capture(root, owner, *, durable=False, committed=lambda: True):
    """원본 생성과 직렬화한 상태에서 기존 담당의 중앙 승인 경계를 검증한다."""
    if root is None:
        raise RegistryError(503, "source_ledger_unavailable")
    database = Path(root) / ("service-" + _identifier(owner["camera_id"])) / "results-context.sqlite3"
    with database.with_suffix(".capture-lock").open("r+b") as gate, closing(sqlite3.connect(
        database.resolve(strict=True).as_uri() + "?mode=ro", uri=True
    )) as db:
        db.row_factory = sqlite3.Row
        if db.execute("PRAGMA application_id").fetchone()[0] != _APPLICATION_ID:
            raise RegistryError(409, "wrong_source_ledger")

        def check_since(first):
            session = db.execute(
                "SELECT s.* FROM sessions s JOIN current c ON c.session_id=s.session_id "
                "WHERE c.id=1 AND s.session_id=?", (owner["session_id"],)
            ).fetchone()
            if (not session or session["activation_id"] != owner["activation_id"]
                    or session["sequence_floor"] != owner["sequence_floor"]
                    or json.loads(session["identity"]) != {k: owner[k] for k in (
                        "node_id", "camera_id", "assignment_id", "epoch", "supervisor_boot_id", "session_id"
                    )}):
                raise RegistryError(409, "source_execution_changed")
            if not db.execute("SELECT 1 FROM commands WHERE command_id=? AND response=?",
                              ("capture-writer:" + owner["session_id"], "3")).fetchone():
                raise RegistryError(409, "source_capture_writer_unverified")
            last = session["next_sequence"]
            # 순번은 일반 관측과 공유한다. 아직 송신 원문이 없는 촬영도 빠짐없이 센다.
            rows = db.execute("""
                SELECT c.event_sequence, c.event_id, json_extract(o.body,'$.kind') AS kind,
                       o.sha256, o.state, o.receipt, CASE WHEN json_extract(o.body,'$.kind')='event' THEN o.body END AS body
                FROM captures c LEFT JOIN node_outbox o USING(event_id)
                WHERE c.session_id=? AND c.event_sequence>? AND c.event_sequence<=?
                ORDER BY c.event_sequence
            """, (owner["session_id"], first, last))
            for row in rows:
                first += 1
                if row["event_sequence"] != first:
                    raise RegistryError(409, "source_capture_gap")
                if row["kind"] == "observation":
                    continue
                if row["state"] in (None, "pending"):
                    raise RegistryError(409, "source_receipt_pending")
                receipt = json.loads(row["receipt"] or "{}")
                if (row["kind"] != "event" or row["state"] != "committed"
                        or receipt.get("stored") is not True or receipt.get("event_id") != row["event_id"]
                        or receipt.get("sha256") != row["sha256"]
                        or hashlib.sha256(row["body"].encode()).hexdigest() != row["sha256"]):
                    raise RegistryError(409, "source_receipt_mismatch")
                if receipt.get("decision") == "accepted" and receipt.get("reason") in ("current_owner", "direct_owner_storage"):
                    continue
                # 중앙이 담당권 부여 전 이미 거절한 준비 사건만 중앙의 같은 시계로 제외한다.
                if (receipt.get("decision") == "rejected" and receipt.get("reason") == "not_current_owner"
                        and _sample_time(receipt["received_at"]) < owner["activated_at"]):
                    continue
                if receipt.get("reason") == "expired":
                    raise RegistryError(409, "source_event_expired")
                raise RegistryError(409, "source_event_rejected")
            if first != last:
                raise RegistryError(409, "source_capture_gap")
            return last

        # 긴 이력은 입력 잠금 밖에서 읽고 중앙 전환 직전에는 새로 생긴 꼬리만 검사한다.
        # 적체된 매 재시도마다 전체 원문의 SHA를 다시 읽지 않도록 최근 대기 사건부터 찾는다.
        pending = db.execute("""
            SELECT 1 FROM captures c LEFT JOIN node_outbox o USING(event_id)
            WHERE c.session_id=? AND c.event_sequence>? AND
                  (o.event_id IS NULL OR (o.state='pending' AND json_extract(o.body,'$.kind')='event'))
            ORDER BY c.event_sequence DESC LIMIT 1
        """, (owner["session_id"], owner["sequence_floor"])).fetchone()
        if pending:
            raise RegistryError(409, "source_receipt_pending")
        checked = check_since(owner["sequence_floor"])
        fcntl.flock(gate, fcntl.LOCK_EX)
        marker = gate.read()
        closed = _closed_capture_session(marker)
        if marker and closed is None:
            raise RegistryError(503, "source_cutover_unconfirmed")
        if closed == owner["session_id"]:
            raise RegistryError(409, "source_execution_changed")
        last = check_since(checked)
        if durable:
            # etcd가 요청을 받은 뒤 연결/제어기가 죽어도 늦은 커밋 앞에 새 순번을 발급하지 않는다.
            os.pwrite(gate.fileno(), b"?" + owner["session_id"].encode("ascii"), 0)
            os.fsync(gate.fileno())
        yield last
        if committed():
            # 작업자 종료보다 중앙 전환이 먼저 끝나므로 같은 세션의 새 촬영만 영구 마감한다.
            # 제어기에는 촬영 DB가 읽기 전용으로 연결되며 이 잠금 파일만 쓰기 가능하다.
            os.pwrite(gate.fileno(), b"!" + owner["session_id"].encode("ascii"), 0)
            os.fsync(gate.fileno())
        elif durable:
            os.ftruncate(gate.fileno(), 0)
            os.fsync(gate.fileno())


def reconcile_failback_capture(path, store):
    """응답 유실 시 지연 전환을 막고 중앙 담당을 대조해 이전 세션의 접수 여부를 결정한다."""
    if not path.stat().st_size:
        return
    with path.open("r+b") as gate:
        try:
            fcntl.flock(gate, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        marker = gate.read()
        if not marker or _closed_capture_session(marker) is not None:
            return
        control, revision = store.read("control")
        if not isinstance(control, dict) or not revision:
            raise ValueError("shared control unavailable")
        # 경합 때는 다음 회차가 새 revision의 실제 담당을 판독한다.
        if store._commit({"control": revision}, {"control": control}) is None:
            return
        database = path.with_suffix(".sqlite3").resolve(strict=True)
        with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
            if marker == b"1":
                # 구버전 표지에는 세션이 없어 현재 원장과 중앙의 종료 상태를 함께 확인한다.
                row = db.execute("SELECT identity FROM sessions JOIN current USING(session_id) WHERE current.id=1").fetchone()
            elif marker.startswith(b"?"):
                row = db.execute("SELECT identity FROM sessions WHERE session_id=?",
                                 (_uuid(marker[1:].decode("ascii")),)).fetchone()
                if row is None:
                    raise ValueError("missing cutover session")
            else:
                raise ValueError("invalid capture marker")
        if row:
            identity = json.loads(row[0])
            state = control["state"]
            assignment = identity["assignment_id"]
            active = state["cameras"][identity["camera_id"]]["active_id"]
            prior = state["assignments"].get(assignment, {})
            if active != assignment and (marker != b"1" or prior.get("state") != "preparing"):
                os.pwrite(gate.fileno(), b"!" + identity["session_id"].encode("ascii"), 0)
                os.fsync(gate.fileno())
                return
        os.ftruncate(gate.fileno(), 0)
        os.fsync(gate.fileno())


class EdgeResultContext:
    """활성화와 표본 번호 할당을 직렬화하며 이미 붙은 메타데이터를 갱신하지 않는다."""

    def __init__(self, path, *, create=False, clock=time.time):
        self.path = Path(path)
        self.clock = clock
        self.lock = threading.RLock()
        parent = self.path.parent.lstat()
        if (
            not stat.S_ISDIR(parent.st_mode)
            or parent.st_uid != os.getuid()
            or parent.st_mode & 0o077
        ):
            raise ValueError("result context requires an owner-only directory")
        new = False
        if create:
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                os.close(fd)
                new = True
            except FileExistsError:
                pass
        info = self.path.lstat()
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.getuid()
            or info.st_mode & 0o077
        ):
            raise ValueError("result context must be an owner-only regular file")
        self.db = sqlite3.connect(
            self.path.resolve().as_uri() + "?mode=rw",
            uri=True,
            check_same_thread=False,
            timeout=2,
        )
        self.db.row_factory = sqlite3.Row
        try:
            if new:
                self.db.executescript(f"""
                    PRAGMA application_id={_APPLICATION_ID};
                    CREATE TABLE sessions (
                        session_id TEXT PRIMARY KEY, identity TEXT NOT NULL,
                        next_sequence INTEGER NOT NULL DEFAULT 0,
                        activation_id TEXT, sequence_floor INTEGER
                    );
                    CREATE TABLE current (id INTEGER PRIMARY KEY CHECK(id=1), session_id TEXT);
                    CREATE TABLE commands (command_id TEXT PRIMARY KEY, body TEXT NOT NULL, response TEXT NOT NULL);
                """)
            elif (
                self.db.execute("PRAGMA application_id").fetchone()[0]
                != _APPLICATION_ID
            ):
                raise ValueError("not an edge result context database")
            if create:
                # 같은 카메라의 AI·감독자와 복귀 제어기가 별도 프로세스에서 공유하는 접수 경계다.
                fd = os.open(self.path.with_suffix(".capture-lock"), os.O_CREAT | os.O_RDONLY | os.O_NOFOLLOW, 0o600)
                os.close(fd)
                # 감독자 준비 시에만 WAL을 적용해 조회가 ACK·접수 커밋을 막지 않게 한다. FULL 동기화는 유지한다.
                if self.db.execute("PRAGMA journal_mode=WAL").fetchone()[0] != "wal":
                    raise ValueError("result context requires WAL journal mode")
                # 운영 DB와 분리된 이 DB에서만 접수 표본과 중앙 저장 ACK를 보관한다.
                self.db.executescript("""
                    CREATE TABLE IF NOT EXISTS captures (
                        event_id TEXT PRIMARY KEY, session_id TEXT NOT NULL,
                        event_sequence INTEGER NOT NULL, edge TEXT NOT NULL,
                        UNIQUE(session_id,event_sequence)
                    );
                    CREATE TABLE IF NOT EXISTS node_outbox (
                        event_id TEXT PRIMARY KEY, body TEXT NOT NULL, sha256 TEXT NOT NULL,
                        state TEXT NOT NULL DEFAULT 'pending', receipt TEXT,
                        last_error TEXT, last_attempt REAL NOT NULL DEFAULT 0
                    );
                """)
                if "last_attempt" not in {
                    row[1] for row in self.db.execute("PRAGMA table_info(node_outbox)")
                }:
                    self.db.execute(
                        "ALTER TABLE node_outbox ADD COLUMN last_attempt REAL NOT NULL DEFAULT 0"
                    )
        except BaseException:
            self.db.close()
            raise

    @contextmanager
    def _capture_transaction(self, *, issuing=False):
        # 촬영·실행 세대 변경만 전환과 직렬화한다. DDS 송신 및 영수증 확인은 계속 진행한다.
        with self.path.with_suffix(".capture-lock").open("rb") as gate:
            while True:
                fcntl.flock(gate, fcntl.LOCK_SH)
                marker = os.pread(gate.fileno(), 64, 0) if issuing else b""
                closed_session = _closed_capture_session(marker)
                if not marker or closed_session is not None:
                    break
                fcntl.flock(gate, fcntl.LOCK_UN)
                time.sleep(0.1)
            with self.lock, self.db:
                self.db.execute("BEGIN IMMEDIATE")
                yield closed_session

    def begin(self, identity):
        _fields(
            identity,
            {
                "node_id",
                "camera_id",
                "assignment_id",
                "epoch",
                "supervisor_boot_id",
                "session_id",
            },
        )
        for key in ("node_id", "camera_id"):
            _identifier(identity[key])
        for key in ("assignment_id", "supervisor_boot_id", "session_id"):
            _uuid(identity[key])
        _epoch(identity["epoch"])
        with self._capture_transaction():
            old = self.db.execute(
                "SELECT session_id FROM current WHERE id=1"
            ).fetchone()
            if old and old[0] is not None:
                raise RegistryError(409, "result_session_already_running")
            self.db.execute(
                "INSERT INTO sessions(session_id,identity) VALUES (?,?)",
                (identity["session_id"], _encode(identity)),
            )
            self.db.execute(
                "INSERT OR REPLACE INTO current VALUES (1,?)", (identity["session_id"],)
            )

    def _session(self, session_id):
        row = self.db.execute(
            """SELECT sessions.* FROM sessions JOIN current
            ON current.session_id=sessions.session_id WHERE current.id=1 AND sessions.session_id=?""",
            (session_id,),
        ).fetchone()
        if row is None:
            raise RegistryError(409, "retired_result_session")
        return row

    def end(self, session_id=None):
        with self._capture_transaction():
            if session_id is None:
                # 감독자가 배타 소유 락을 얻은 직후에는 살아 있는 이전 AI가 없음을 전제로 정리한다.
                self.db.execute("UPDATE current SET session_id=NULL WHERE id=1")
            else:
                self.db.execute(
                    "UPDATE current SET session_id=NULL WHERE id=1 AND session_id=?",
                    (session_id,),
                )

    def register_capture_writer(self, session_id):
        """혼합 배포에서 실제 영상 입력기가 전환 잠금을 지원하는지 세션별로 확인한다."""
        with self._capture_transaction():
            self._session(_uuid(session_id))
            self.db.execute("INSERT OR REPLACE INTO commands VALUES (?,?,?)",
                            ("capture-writer:" + session_id, session_id, "3"))

    def capture(self, session_id, *, lifetime=30, event_id=None):
        if type(lifetime) not in (int, float) or not 0 < lifetime <= 300:
            raise ValueError("result lifetime must be within (0,300]")
        with self._capture_transaction(issuing=True) as closed_session:
            row = self._session(session_id)
            if event_id is not None:
                _identifier(event_id)
                existing = self.db.execute(
                    "SELECT session_id,edge FROM captures WHERE event_id=?", (event_id,)
                ).fetchone()
                if existing:
                    if existing["session_id"] != session_id:
                        raise RegistryError(409, "capture_identity_conflict")
                    return {"event_id": event_id, "edge": json.loads(existing["edge"])}
            # 종료 중인 작업자도 기존 사건을 재전송할 수 있고 새 ID만 발급하지 않는다.
            # 이전 버전에서 원장에 이미 남긴 마감도 재시작 뒤 유지한다.
            if closed_session == session_id or self.db.execute(
                "SELECT 1 FROM commands WHERE command_id=?", ("capture-closed:" + session_id,)
            ).fetchone():
                return None
            if event_id is None:
                event_id = str(uuid.uuid4())
            sequence = _epoch(row["next_sequence"] + 1)
            self.db.execute(
                "UPDATE sessions SET next_sequence=? WHERE session_id=?",
                (sequence, session_id),
            )
            edge = json.loads(row["identity"])
            now = self.clock()
            edge.update(
                event_sequence=sequence,
                activation_id=row["activation_id"],
                captured_at=_utc(now),
                expires_at=_utc(now + lifetime),
            )
            self.db.execute(
                "INSERT INTO captures VALUES (?,?,?,?)",
                (event_id, session_id, sequence, _encode(edge)),
            )
            return {"event_id": event_id, "edge": edge}

    def check_capture(self, stamp):
        _fields(stamp, {"event_id", "edge"})
        with self.lock:
            row = self.db.execute(
                "SELECT edge FROM captures WHERE event_id=?",
                (_identifier(stamp["event_id"]),),
            ).fetchone()
            if row is None or row["edge"] != _encode(stamp["edge"]):
                raise RegistryError(409, "capture_identity_conflict")

    def enqueue(self, payload):
        if not isinstance(payload, dict) or not isinstance(payload.get("edge"), dict):
            raise RegistryError(400, "invalid_result")
        edge, event_id, _, _, body, digest = validate_result(
            payload.get("edge", {}).get("node_id"), payload, self.clock()
        )
        with self.lock, self.db:
            self.db.execute("BEGIN IMMEDIATE")
            self.check_capture({"event_id": event_id, "edge": edge})
            old = self.db.execute(
                "SELECT sha256 FROM node_outbox WHERE event_id=?", (event_id,)
            ).fetchone()
            if old and old["sha256"] != digest:
                raise RegistryError(409, "result_identity_conflict")
            # 새 결과의 0 우선순위 때문에 과거 재시도가 계속 밀리지 않도록 한다.
            self.db.execute(
                "INSERT OR IGNORE INTO node_outbox(event_id,body,sha256,last_attempt) VALUES (?,?,?,?)",
                (event_id, body, digest, self.clock()),
            )
        return {"event_id": event_id, "sha256": digest}

    def pending(self, limit=20, *, include_attempt=False):
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("pending limit must be within [1,100]")
        if type(include_attempt) is not bool:
            raise ValueError("include_attempt must be boolean")
        # 기존 호출자의 3개 키 계약을 유지하고, 재발행 유예 판단이 필요한 송신기만 시도 메타데이터를 함께 읽는다.
        with self.lock:
            rows = self.db.execute(
                "SELECT * FROM node_outbox WHERE state='pending' ORDER BY last_attempt,rowid LIMIT ?",
                (limit,),
            ).fetchall()
            # 대기가 가득 차도 첫 발행 전의 유효 표본에 일부 자리를 주고, 나머지는 오래 기다린 순서를 유지한다.
            if include_attempt and len(rows) == limit and limit > 1:
                fresh = self.db.execute(
                    "SELECT * FROM node_outbox WHERE state='pending' AND last_error IS NULL "
                    "AND julianday(json_extract(body,'$.edge.expires_at')) > julianday(?,'unixepoch') "
                    "ORDER BY rowid LIMIT ?",
                    (self.clock(), min(16, limit // 2)),
                ).fetchall()
                fresh_ids = {row["event_id"] for row in fresh}
                rows = (fresh + [row for row in rows if row["event_id"] not in fresh_ids])[:limit]
        items = []
        for row in rows:
            item = {
                "event_id": row["event_id"],
                "sha256": row["sha256"],
                "payload": json.loads(row["body"]),
            }
            if include_attempt:
                item["last_error"] = row["last_error"]
                item["last_attempt"] = row["last_attempt"]
            items.append(item)
        return items

    def is_pending(self, event_id):
        """직전 일반 관측의 영수증 대기 여부만 기본 키로 확인한다."""
        with self.lock:
            return self.db.execute(
                "SELECT 1 FROM node_outbox WHERE event_id=? AND state='pending'", (event_id,)
            ).fetchone() is not None

    def pending_receipts(self, limit=4096):
        """종료 마감 시 새 발행 없이 중앙 영수증만 대조할 대기 목록을 최근 발행 우선으로 읽는다."""
        # 과거 미저장 대기가 누적돼도 방금 발행한 waiting_for_central_receipt 항목이 가려지지 않게 한다.
        if type(limit) is not int or not 1 <= limit <= 4096:
            raise ValueError("pending receipt limit must be within [1,4096]")
        with self.lock:
            return [
                {
                    "event_id": row["event_id"],
                    "sha256": row["sha256"],
                    "payload": json.loads(row["body"]),
                    "last_error": row["last_error"],
                    "last_attempt": row["last_attempt"],
                }
                for row in self.db.execute(
                    """SELECT event_id, sha256, body, last_error, last_attempt
                    FROM node_outbox
                    WHERE state='pending'
                    ORDER BY CASE WHEN last_error='waiting_for_central_receipt' THEN 1 ELSE 0 END DESC,
                             last_attempt DESC, rowid DESC
                    LIMIT ?""",
                    (limit,),
                )
            ]

    def confirm(self, receipt):
        if not isinstance(receipt, dict) or receipt.get("stored") is not True:
            raise RegistryError(400, "central_storage_receipt_required")
        event_id = _identifier(receipt.get("event_id"))
        # owner 증빙은 일반 영수증의 불변 필드가 아니다. 과거 단건 조회 응답과도 동일하게 비교한다.
        encoded = _encode({k: value for k, value in receipt.items() if k != "direct_owner"})
        with self.lock, self.db:
            self.db.execute("BEGIN IMMEDIATE")
            row = self.db.execute(
                "SELECT sha256,state,receipt,body FROM node_outbox WHERE event_id=?", (event_id,)
            ).fetchone()
            if row is None or row["sha256"] != receipt.get("sha256"):
                raise RegistryError(409, "central_receipt_mismatch")
            grant = receipt.get("direct_owner")
            if grant is not None:
                # 중앙 응답과 원본을 대조하고 같은 트랜잭션에서 로컬 접수 순번을 고정한다.
                # 그 전 자료는 순서를 추측하지 않고 원장에 보존한다. 재시작·ACK 중복이 경계를 밀지 않는다.
                payload = json.loads(row["body"])
                edge = payload["edge"]
                keys = ("assignment_id", "activation_id", "epoch", "supervisor_boot_id",
                        "session_id", "node_id", "camera_id")
                if (payload["kind"] != "observation" or receipt.get("decision") != "observed"
                        or not edge.get("activation_id") or grant != {k: edge[k] for k in keys}):
                    raise RegistryError(409, "central_owner_proof_mismatch")
                key = "direct-owner:" + edge["session_id"] + ":" + edge["activation_id"]
                self.db.execute(
                    "INSERT OR IGNORE INTO commands(command_id,body,response) "
                    "SELECT ?,identity,CAST(next_sequence AS TEXT) FROM sessions "
                    "WHERE session_id=? AND activation_id=?",
                    (key, edge["session_id"], edge["activation_id"]),
                )
            if row["state"] == "committed":
                # 이미 전환 근거로 읽은 원본의 중앙 판정을 다른 응답으로 덮어쓸 수 없다.
                if row["receipt"] != encoded:
                    raise RegistryError(409, "central_receipt_conflict")
                return
            self.db.execute(
                "UPDATE node_outbox SET state='committed',receipt=?,last_error=NULL WHERE event_id=?",
                (encoded, event_id),
            )

    def retain_unaccepted(self, event_id, retention):
        """중앙 미저장으로 끝난 종료 세션 결과를 원문·오류 불변인 held 보존 상태로 마감한다."""
        # 현재 담당 결과처럼 재전송하거나 원문을 삭제하지 않고 활성 pending 큐에서만 분리한다.
        event_id = _identifier(event_id)
        if not isinstance(retention, dict) or retention.get("stored") is not False:
            raise RegistryError(400, "unaccepted_retention_requires_stored_false")
        _fields(
            retention,
            {
                "stored",
                "retention",
                "event_id",
                "sha256",
                "reason",
                "expired",
                "controller_boot_id",
                "checked_at",
            },
        )
        if (
            retention["event_id"] != event_id
            or retention["retention"] != "central_absent_superseded"
            or retention["reason"]
            not in ("not_current_owner", "inactive_execution", "expired")
            or type(retention["expired"]) is not bool
        ):
            raise RegistryError(400, "invalid_unaccepted_retention")
        _uuid(retention["controller_boot_id"])
        _sample_time(retention["checked_at"])
        encoded = _encode(retention)
        with self.lock, self.db:
            self.db.execute("BEGIN IMMEDIATE")
            row = self.db.execute(
                "SELECT body,sha256,state,receipt FROM node_outbox WHERE event_id=?",
                (event_id,),
            ).fetchone()
            if row is None or row["sha256"] != retention["sha256"]:
                raise RegistryError(409, "retention_identity_mismatch")
            payload = json.loads(row["body"])
            self.check_capture({"event_id": event_id, "edge": payload["edge"]})
            active = self.db.execute(
                "SELECT session_id FROM current WHERE id=1"
            ).fetchone()
            if active and active["session_id"] == payload["edge"]["session_id"]:
                raise RegistryError(409, "active_result_session")
            if row["state"] == "committed":
                raise RegistryError(409, "result_already_committed")
            if row["state"] == "held":
                saved = json.loads(row["receipt"] or "null")
                if not isinstance(saved, dict) or any(
                    saved.get(k) != retention[k]
                    for k in ("stored", "retention", "event_id", "sha256", "reason")
                ):
                    raise RegistryError(409, "retention_conflict")
                return saved
            if row["state"] != "pending":
                raise RegistryError(409, "unexpected_outbox_state")
            self.db.execute(
                "UPDATE node_outbox SET state='held',receipt=? WHERE event_id=? AND state='pending'",
                (encoded, event_id),
            )
            return json.loads(encoded)

    def record_error(self, event_id, error_name):
        # 오류 본문에는 주소·비밀번호가 포함될 수 있으므로 분류명만 저장한다.
        _identifier(error_name)
        with self.lock, self.db:
            self.db.execute(
                "UPDATE node_outbox SET last_error=?,last_attempt=? WHERE event_id=? AND state='pending'",
                (error_name, self.clock(), event_id),
            )

    def activate(self, session_id, payload):
        _fields(payload, {"command_id", "expected_activation_id", "activation_id"})
        _identifier(payload["command_id"])
        _uuid(payload["activation_id"])
        if payload["expected_activation_id"] is not None:
            _uuid(payload["expected_activation_id"])
        encoded = _encode({"session_id": session_id, **payload})
        with self._capture_transaction():
            row = self._session(session_id)
            old = self.db.execute(
                "SELECT body,response FROM commands WHERE command_id=?",
                (payload["command_id"],),
            ).fetchone()
            if old:
                if old["body"] != encoded:
                    raise RegistryError(409, "activation_command_conflict")
                return json.loads(old["response"])
            if row["activation_id"] != payload["expected_activation_id"]:
                raise RegistryError(409, "activation_changed")
            if row["activation_id"] == payload["activation_id"]:
                raise RegistryError(409, "activation_token_reused")
            response = {
                "activation_id": payload["activation_id"],
                "sequence_floor": row["next_sequence"],
            }
            self.db.execute(
                "UPDATE sessions SET activation_id=?,sequence_floor=? WHERE session_id=?",
                (response["activation_id"], response["sequence_floor"], session_id),
            )
            self.db.execute(
                "INSERT INTO commands VALUES (?,?,?)",
                (payload["command_id"], encoded, _encode(response)),
            )
            return response

    def snapshot(self, session_id):
        with self.lock:
            row = self._session(session_id)
            return (
                None
                if row["activation_id"] is None
                else {
                    "activation_id": row["activation_id"],
                    "sequence_floor": row["sequence_floor"],
                }
            )

    def preview_identity(self, session_id):
        """현재 활성 실행의 읽기 전용 식별 정보이며 결과 sequence를 소비하지 않는다."""
        with self.lock:
            row = self._session(session_id)
            if row["activation_id"] is None:
                raise RegistryError(409, "preview_not_activated")
            return {**json.loads(row["identity"]), "activation_id": row["activation_id"]}

    def close(self):
        with self.lock:
            self.db.close()
