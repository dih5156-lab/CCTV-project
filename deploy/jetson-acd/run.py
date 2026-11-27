"""A에서 네 채널 배분과 101의 A→C→D→A 인계만 제한 시간 수행한다."""

import argparse
import json
import os
import signal
import sys
import threading
from pathlib import Path

from serve import Session, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    recovery = parser.add_mutually_exclusive_group()
    recovery.add_argument("--recover-partial", type=Path)
    recovery.add_argument("--recover-stopped", type=Path)
    parser.add_argument("--storage-check", action="store_true", help="네 채널 최초 배분 후 60초 결과 저장·정지만 확인")
    parser.add_argument("--pole-four-channel", action="store_true", help="스마트폴 기준 단일 노드(A) 4채널 동시 구동 및 A-B-C-D-A 인계 수행")
    parser.add_argument("--minipc-storage", type=Path, help="카메라 원소속 미니PC 송신 템플릿 JSON(선택)")
    args = parser.parse_args()
    os.umask(0o077)
    session = Session("jetson-a", minipc_storage=args.minipc_storage)
    timer = threading.Timer(1200, session.stop.set)
    timer.daemon = True
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: session.stop.set())
    outcome = {"status": "FAIL", "scope": "manual four-camera distribution and handoff"}
    try:
        session.preflight()
        sys.path.insert(0, str(session.application))
        from acceptance import run_acceptance
        from recovery import evidence, partial_evidence, stopped_evidence
        session.recovery = evidence(args.previous)
        if args.recover_partial is not None:
            session.recovery = partial_evidence(args.recover_partial, session.recovery)
        if args.recover_stopped is not None:
            session.recovery = stopped_evidence(args.recover_stopped)
        write_json(session.root / "recovery-before.json", session.recovery)
        timer.start()
        session.start()
        outcome = run_acceptance(
            session,
            storage_check=args.storage_check,
            pole_four_channel=args.pole_four_channel,
        )
    except Exception as error:
        outcome["status"], outcome["error_type"] = "FAIL", type(error).__name__
        if session.root is not None:
            (session.root / "failure.txt").write_text(repr(error) + "\n")
        print("중단:", type(error).__name__, "— 보존 로그 확인", flush=True)
    finally:
        timer.cancel()
        outcome["local_process_cleanup"] = session.close()
        if args.minipc_storage is not None:
            outcome["minipc_drain_cleanup"] = getattr(session, "minipc_drain_ok", False)
            if not outcome["minipc_drain_cleanup"]:
                outcome["status"] = "FAIL"
        if not outcome["local_process_cleanup"]:
            outcome["status"] = "FAIL"
        if session.root is not None:
            write_json(session.root / "result.json", outcome)
        print(json.dumps(outcome, ensure_ascii=False), flush=True)
    raise SystemExit(0 if outcome["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
