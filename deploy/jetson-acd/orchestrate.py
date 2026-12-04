"""A/B/C/D 어느 노드에서나 자기 제어기로 폴(4채널) 배정·인계를 주도한다.

감독자 스택(serve.py)은 각 노드에서 별도로 실행 중이어야 하며, 이 도구는 GPU·sudo 없이
기존 인계 상태 기계(EdgeHandoff)만 호출한다. 특정 노드(A)를 고정 오케스트레이터로 두지 않는다.
"""

import argparse
import json
import os
import signal
import sys
import tempfile
import threading
import time
from pathlib import Path

from serve import HERE, verify_files, write_json
from topology import CURRENT, DOMAIN, NODES, RUNTIME, TARGET

MAX_SECONDS = 900


class Orchestrator:
    """run_plan이 요구하는 최소 세션(root·auth·stop·healthy·recovery)만 제공한다."""

    def __init__(self, node, limit_seconds):
        self.node = node
        self.home = Path.home()
        self.auth = TARGET / "nodes" / node
        self.stop = threading.Event()
        self.limit_seconds = limit_seconds
        self.deadline = None
        self.recovery = {}
        self.recovery_pending = {}
        self.root = None
        self.input_expires_at = None
        self.prepared = CURRENT.resolve(strict=True)
        if self.prepared != self.home / ("product-owner-reader-" + node + "-v1"):
            raise ValueError("공통 기동 경로가 검증된 장비 사본과 다릅니다")
        self.application = self.prepared / "application"

    def preflight(self):
        if os.geteuid() == 0:
            raise ValueError("일반 사용자로 실행하세요")
        identity = NODES[self.node]
        if Path("/etc/machine-id").read_text().strip() != identity["machine_id"]:
            raise ValueError("대상 장비 불일치")
        node = json.loads((self.auth / "node.json").read_text())
        if any(node.get(k) != v for k, v in {"node_id": self.node, "machine_id": identity["machine_id"],
                                            "ip": identity["last_reported_ip"], "domain_id": DOMAIN}.items()):
            raise ValueError("인증 묶음 장비 정보 불일치")
        verify_files(HERE)
        verify_files(self.prepared)
        # 중계 입력 만료 뒤에는 감독자가 내려가므로 인계를 새로 시작하지 않는다.
        window = json.loads((RUNTIME / "input-window.json").read_text())
        self.input_expires_at = window["expires_at"]
        if time.time() + 60 >= self.input_expires_at:
            raise ValueError("중계 유효시간 부족 또는 만료")
        self.root = Path(tempfile.mkdtemp(prefix="product-abcd-orchestrate-" + self.node + "-", dir=self.home))
        print("로그 위치:", self.root, flush=True)
        write_json(self.root / "session.json", {"node_id": self.node, "ip": identity["last_reported_ip"],
                   "machine_id": identity["machine_id"], "started_at": time.time(),
                   "limit_seconds": self.limit_seconds, "role": "orchestrator"})
        self.deadline = time.monotonic() + self.limit_seconds

    def healthy(self):
        if self.stop.is_set():
            raise RuntimeError("중지 요청")
        if time.monotonic() >= self.deadline:
            raise RuntimeError("오케스트레이션 제한 시간 초과")
        if time.time() >= self.input_expires_at:
            raise RuntimeError("시험 중계 유효시간 종료")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--node", choices=NODES, required=True)
    start = parser.add_mutually_exclusive_group(required=True)
    start.add_argument("--recover-stopped", type=Path, help="정지 완료된 이전 실행 증거에서 출발")
    start.add_argument("--adopt-live", action="store_true", help="직전 노드 오케스트레이터가 넘긴 실행 담당에서 출발")
    parser.add_argument("--final", action="store_true", help="마지막 노드: 성공 후 이번 배정 제품을 정지·회수")
    parser.add_argument("--no-bounce", action="store_true", help="101의 이웃 노드 왕복 인계를 생략")
    parser.add_argument("--limit-seconds", type=int, default=600)
    args = parser.parse_args()
    if not 60 <= args.limit_seconds <= MAX_SECONDS:
        parser.error("limit-seconds는 60~900초")
    os.umask(0o077)
    session = Orchestrator(args.node, args.limit_seconds)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: session.stop.set())
    outcome = {"status": "FAIL", "scope": "pole orchestration by " + args.node}
    try:
        session.preflight()
        for path in (HERE / "vendor", session.application):
            sys.path.insert(0, str(path))
        from acceptance import pole_phase_steps, run_plan
        if args.recover_stopped is not None:
            from recovery import stopped_evidence_with_pending
            session.recovery, session.recovery_pending = stopped_evidence_with_pending(args.recover_stopped)
            write_json(session.root / "recovery-before.json", {
                "owners": session.recovery, "pending": session.recovery_pending,
            })
        steps = pole_phase_steps(args.node, bounce=not args.no_bounce)
        scope = (f"{args.node} orchestrates its pole: four cameras on {args.node}"
                 + ("" if args.no_bounce else f", camera_101 offload to {steps[4][1]} and recall"))
        outcome = run_plan(session, steps, scope=scope, adopt_live=args.adopt_live,
                           cleanup_on_success=args.final, require_every_stop=True)
        outcome["orchestrator"] = args.node
    except Exception as error:
        outcome["status"], outcome["error_type"] = "FAIL", type(error).__name__
        if session.root is not None:
            (session.root / "failure.txt").write_text(repr(error) + "\n")
        print("중단:", type(error).__name__, "—", error, flush=True)
    finally:
        if session.root is not None:
            write_json(session.root / "result.json", outcome)
        print(json.dumps(outcome, ensure_ascii=False), flush=True)
    raise SystemExit(0 if outcome["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
