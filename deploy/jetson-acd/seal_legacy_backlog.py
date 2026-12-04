"""종료된 시험 세션의 미니PC 미저장 승인 사건을 원장 그대로 보존한 채 재전송 대상에서 마감한다.

2026-11-27 사용자 결정: 11/17~25 시험 세션의 미저장 승인 사건은 재전송하지 않고 시험 자료로 보관한다.
원장 SQLite와 미니PC 송신 커서는 수정하지 않으며, 세션 폴더에 마감 표식과 미저장 사건 ID 목록만 남긴다.
serve.py의 종료 세션 이어 송신은 이 표식이 있는 폴더를 건너뛴다.
"""

import argparse
import hashlib
import json
import os
import sqlite3
import time
from contextlib import closing
from datetime import datetime
from pathlib import Path


def _ro(path):
    return closing(sqlite3.connect(Path(path).as_uri() + "?mode=ro", uri=True, timeout=5))


def running_paths():
    """현재 실행 중인 프로세스 명령줄에 들어 있는 세션 폴더는 마감하지 않는다."""
    found = set()
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            found.update(arg.decode(errors="replace") for arg in (proc / "cmdline").read_bytes().split(b"\0") if arg)
        except OSError:
            continue
    return found


def summarize(folder):
    """서비스별 승인 사건과 미니PC 저장 영수증을 대조해 미저장 사건 ID를 모은다."""
    cameras = {}
    unsent = []
    for service in sorted(folder.glob("service-*")):
        database = service / "results-context.sqlite3"
        if not database.is_file():
            continue
        acked = set()
        for archived in (service / "minipc-state").glob("*/archived.sqlite3"):
            with _ro(archived) as db:
                if db.execute("SELECT 1 FROM sqlite_master WHERE name='storage_acks'").fetchone():
                    acked.update(row[0] for row in db.execute("SELECT event_id FROM storage_acks"))
        with _ro(database) as db:
            accepted = [row[0] for row in db.execute(
                "SELECT event_id FROM node_outbox WHERE json_extract(body,'$.kind')='event' "
                "AND json_extract(receipt,'$.decision')='accepted'")]
        missing = sorted(set(accepted) - acked)
        unsent.extend(missing)
        cameras[service.name[len("service-"):]] = {"accepted": len(accepted), "stored": len(acked & set(accepted)),
                                                   "unsent": len(missing)}
    return cameras, sorted(unsent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--node", required=True, help="jetson-a 등 이 장비의 노드명")
    parser.add_argument("--before", required=True, help="이 시각(ISO8601) 이전에 마지막으로 바뀐 종료 세션만 대상")
    parser.add_argument("--reason", default="test-backlog-sealed-20261127")
    parser.add_argument("--apply", action="store_true", help="표식을 실제로 기록(생략 시 계획만 출력)")
    args = parser.parse_args()
    cutoff = datetime.fromisoformat(args.before).timestamp()
    home = Path.home()
    live = running_paths()
    plan = []
    for folder in sorted(home.glob("product-acd-" + args.node + "-*")):
        if (not (folder / "cleanup.json").is_file() or (folder / "minipc-sealed.json").exists()
                or folder.stat().st_mtime >= cutoff or any(str(folder) in arg for arg in live)):
            continue
        cameras, unsent = summarize(folder)
        if not cameras:
            continue
        plan.append((folder, cameras, unsent))
    total = sum(len(u) for _, _, u in plan)
    print(json.dumps({"mode": "apply" if args.apply else "plan", "sessions": len(plan), "unsent_total": total,
                      "items": [{"session": f.name, "cameras": c} for f, c, _ in plan]}, ensure_ascii=False))
    if not args.apply:
        return
    os.umask(0o077)
    for folder, cameras, unsent in plan:
        body = "\n".join(unsent) + ("\n" if unsent else "")
        # ID 목록을 먼저 원자적으로 남긴 뒤 표식을 쓴다. 표식만 있고 목록이 없는 상태를 만들지 않는다.
        ids_path = folder / "minipc-sealed-unsent.txt"
        tmp = ids_path.with_suffix(".tmp")
        tmp.write_text(body)
        os.replace(tmp, ids_path)
        marker = {"sealed_at": time.time(), "reason": args.reason, "node": args.node, "cameras": cameras,
                  "unsent_count": len(unsent), "unsent_ids_sha256": hashlib.sha256(body.encode()).hexdigest(),
                  "note": "원장·커서 무변경, 재전송 제외"}
        tmp = folder / "minipc-sealed.json.tmp"
        tmp.write_text(json.dumps(marker, ensure_ascii=False, indent=2) + "\n")
        os.replace(tmp, folder / "minipc-sealed.json")
    print(json.dumps({"status": "SEALED", "sessions": len(plan), "unsent_total": total}))


if __name__ == "__main__":
    main()
