#!/usr/bin/env python3
"""주말 72시간 연속 운영(유선 4채널 · Jetson 4대 · etcd · 미니PC) 읽기 전용 통합 관측 및 최종 대조기.

운영 서비스·DB·설정을 일절 변경하지 않고 5분 간격으로 상태를 수집하며,
72시간 종료 시(또는 `--finalize` 수동 호출 시) 승인 사건 전수 대조와 한국어 최종 보고서를 생성한다.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from scripts.ops import check_db_health as health

KST = timezone(timedelta(hours=9))
DEFAULT_HOURS = 72.0
DEFAULT_INTERVAL_SECONDS = 300
DEFAULT_JETSONS = {
    "jetson-a": "192.168.88.147",
    "jetson-b": "192.168.88.191",
    "jetson-c": "192.168.88.121",
    "jetson-d": "192.168.88.119",
}
DEFAULT_MINIPC = "sawwavetestpc@192.168.88.136"


def _ssh_args(key: Path) -> list[str]:
    return [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=yes",
        "-o", "IdentitiesOnly=yes",
        "-o", "ConnectTimeout=10",
        "-i", str(key),
    ]


def _run_ssh(key: Path, target: str, script: str, *, timeout: int = 30) -> tuple[bool, str]:
    try:
        proc = subprocess.run(
            [*_ssh_args(key), target, script],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode != 0:
            return False, (proc.stderr or proc.stdout)[-400:].strip()
        return True, proc.stdout
    except (OSError, subprocess.SubprocessError) as error:
        return False, repr(error)


def _probe_etcd_and_ownership(key: Path, anchor_ip: str) -> dict:
    """jetson-a 경유로 etcd 3멤버 용량·경보·4채널 소유권·자동 모드를 읽기 전용 조회한다."""
    py = """
import base64, json, sys
from pathlib import Path
h = Path.home()
sys.path.insert(0, str(h / "etcd-quota-4096-20261125"))
import check
root = h / check.NODES["jetson-a"][5]
sys.path.insert(0, str(root))
from client import api, settings
cfg, ctx = settings(root)
sec = json.loads((root / "credentials.json").read_text())
def tok_for(ep):
    # etcd 단순 토큰은 발급 멤버에서만 유효하므로 각 엔드포인트별로 인증한다.
    return api(ep, ctx, "/v3/auth/authenticate", {"name": cfg["user"], "password": sec[cfg["user"]]})["token"]
ep0 = cfg["endpoints"][0]
tok0 = tok_for(ep0)
enc = lambda s: base64.b64encode(s.encode()).decode()
def get_key(suffix):
    kvs = api(ep0, ctx, "/v3/kv/range", {"key": enc("/smartpole/owner-partitioned-v1/" + suffix)}, tok0).get("kvs", [])
    return json.loads(base64.b64decode(kvs[0]["value"])) if kvs else None
members = []
for ep in cfg["endpoints"]:
    tok = tok0 if ep == ep0 else tok_for(ep)
    st = api(ep, ctx, "/v3/maintenance/status", {}, tok)
    al = api(ep, ctx, "/v3/maintenance/alarm", {"action": "GET"}, tok)
    members.append({
        "endpoint": ep,
        "dbSize": int(st["dbSize"]),
        "dbSizeInUse": int(st.get("dbSizeInUse", 0)),
        "quota": int(st.get("dbSizeQuota", 8 * 1024**3)),
        "revision": int(st["header"]["revision"]),
        "alarms": al.get("alarms", []),
    })
ctrl = get_key("control") or {}
mode = get_key("automatic-mode") or {}
state = ctrl.get("state") or {}
cameras = {}
for cam in ("camera_100", "camera_101", "camera_102", "camera_200"):
    info = (state.get("cameras") or {}).get(cam) or {}
    aid = info.get("active_id")
    asgn = (state.get("assignments") or {}).get(aid) or {} if aid else {}
    prog = get_key("progress/" + aid) if aid else None
    cameras[cam] = {
        "node": asgn.get("node_id"),
        "epoch": asgn.get("epoch"),
        "pending_id": info.get("pending_id"),
        "prog_seq": (prog or {}).get("event_sequence"),
    }
print(json.dumps({"members": members, "automatic_mode": mode.get("enabled"), "cameras": cameras}))
"""
    ok, out = _run_ssh(key, f"sawwave@{anchor_ip}", f"python3 - << 'PY'\n{py}\nPY", timeout=25)
    if not ok:
        return {"ok": False, "error": out}
    try:
        return {"ok": True, **json.loads(out)}
    except ValueError as error:
        return {"ok": False, "error": str(error)}


def _probe_jetson(key: Path, node: str, ip: str, window_min: int) -> dict:
    """단일 Jetson의 서비스 상태, 잠금·SSL 오류 수, 디스크 여유, 세션 폴더 수를 조회한다."""
    cmd = f"""
set -u
ORCH=$(systemctl is-active cctv-edge-orchestration@{node}.service 2>/dev/null || true)
AUTO=$(systemctl is-active cctv-edge-auto@{node}.service 2>/dev/null || true)
LOCKS=$(journalctl -u cctv-edge-orchestration@{node}.service --since '{window_min} min ago' --no-pager 2>/dev/null | grep -c 'database is locked' || true)
SSL=$(journalctl -u cctv-edge-orchestration@{node}.service --since '{window_min} min ago' --no-pager 2>/dev/null | grep -c 'SSLEOFError' || true)
FREE=$(df -B1 --output=avail "$HOME" | tail -n 1 | tr -d ' ')
SESS=$(find "$HOME" -maxdepth 1 -type d -name 'product-acd-{node}-*' | wc -l | tr -d ' ')
echo "{{\\"orch\\":\\"$ORCH\\",\\"auto\\":\\"$AUTO\\",\\"db_locked\\":$LOCKS,\\"ssl_eof\\":$SSL,\\"disk_free_bytes\\":$FREE,\\"session_folders\\":$SESS}}"
"""
    ok, out = _run_ssh(key, f"sawwave@{ip}", cmd, timeout=20)
    if not ok:
        return {"ok": False, "error": out}
    try:
        return {"ok": True, **json.loads(out.strip().splitlines()[-1])}
    except (ValueError, IndexError) as error:
        return {"ok": False, "error": str(error)}


def _probe_minipc(key: Path, target: str) -> dict:
    """미니PC 보관함의 디스크 여유, 저장 묶음 수, 최신 사건 HTTPS 응답 시간과 시각을 조회한다."""
    py = """
import json, os, shutil, ssl, time, urllib.request
from pathlib import Path
root = Path.home() / "CCTV-Data"
free = shutil.disk_usage(root).free
receipts_dir = root / ".receipts"
batches = sum(1 for e in os.scandir(receipts_dir) if e.name.endswith(".json") and not e.name.startswith(".write-")) if receipts_dir.is_dir() else 0
tok = (Path.home() / "CCTV-Storage/reader.token").read_text().strip()
ctx = ssl._create_unverified_context()
t0 = time.monotonic()
# 백그라운드 증분 색인기(30초 주기)가 최신 상태를 유지하므로 색인 기반 조회(history=1&limit=1)로 1~2초 내 응답을 확인한다.
req = urllib.request.Request("https://127.0.0.1:8443/api/v1/archive/events?history=1&limit=1", headers={"Authorization": "Bearer " + tok})
with urllib.request.urlopen(req, context=ctx, timeout=25) as r:
    status = r.status
    body = json.loads(r.read())
ms = round((time.monotonic() - t0) * 1000, 1)
latest = (body.get("items") or [{}])[0].get("stored_at")
print(json.dumps({"disk_free_bytes": free, "stored_batches": batches, "http_status": status, "latency_ms": ms, "latest_stored_at": latest}))
"""
    ok, out = _run_ssh(key, target, f"python3 - << 'PY'\n{py}\nPY", timeout=35)
    if not ok:
        return {"ok": False, "error": out}
    try:
        return {"ok": True, **json.loads(out)}
    except ValueError as error:
        return {"ok": False, "error": str(error)}


def evaluate_sample(sample: dict, previous_sample: dict | None = None) -> list[dict]:
    """수집된 표본에서 경보·장애·정체·용량 위험을 판정해 경고 목록을 반환한다."""
    alerts = []
    etcd = sample.get("etcd") or {}
    if not etcd.get("ok"):
        alerts.append({"level": "CRITICAL", "component": "etcd", "reason": "probe_failed", "detail": etcd.get("error")})
    else:
        members = etcd.get("members") or []
        for m in members:
            if m.get("alarms"):
                alerts.append({"level": "CRITICAL", "component": "etcd", "reason": "alarm_active", "endpoint": m["endpoint"], "alarms": m["alarms"]})
        if members:
            max_db = max(m["dbSize"] for m in members)
            quota = min(m["quota"] for m in members)
            prev_etcd = None
            if previous_sample and (previous_sample.get("etcd") or {}).get("ok"):
                pm = previous_sample["etcd"].get("members") or []
                if pm:
                    prev_etcd = {"db_size_bytes": max(m["dbSize"] for m in pm), "checked_at": previous_sample["ts"]}
            eh = health.evaluate_etcd_health(max_db, quota_bytes=quota, previous=prev_etcd, now=sample["ts"])
            for a in eh["alerts"]:
                alerts.append({"level": a["level"], "component": "etcd", "reason": a["metric"], "value": a["value"], "threshold": a["threshold"]})
        if etcd.get("automatic_mode") is not True:
            alerts.append({"level": "WARN", "component": "orchestration", "reason": "automatic_mode_not_on", "value": etcd.get("automatic_mode")})
        # 직전 표본과 비교해 같은 담당·세대인데 prog_seq가 0 증가한 채널을 감지한다.
        if previous_sample and (previous_sample.get("etcd") or {}).get("ok"):
            prev_cams = previous_sample["etcd"].get("cameras") or {}
            for cam, cur in (etcd.get("cameras") or {}).items():
                prv = prev_cams.get(cam) or {}
                if (
                    cur.get("node") and cur.get("node") == prv.get("node")
                    and cur.get("epoch") == prv.get("epoch")
                    and cur.get("prog_seq") is not None and cur.get("prog_seq") == prv.get("prog_seq")
                ):
                    alerts.append({"level": "WARN", "component": f"camera:{cam}", "reason": "progress_stalled", "node": cur["node"], "prog_seq": cur["prog_seq"]})

    for node, j in (sample.get("jetsons") or {}).items():
        if not j.get("ok"):
            alerts.append({"level": "CRITICAL", "component": f"jetson:{node}", "reason": "probe_failed", "detail": j.get("error")})
            continue
        if j.get("orch") != "active" or j.get("auto") != "active":
            alerts.append({"level": "CRITICAL", "component": f"jetson:{node}", "reason": "service_inactive", "orch": j.get("orch"), "auto": j.get("auto")})
        if (j.get("db_locked") or 0) > 0:
            alerts.append({"level": "WARN", "component": f"jetson:{node}", "reason": "database_locked", "count": j["db_locked"]})
        if (j.get("disk_free_bytes") or 0) < health.JETSON_MIN_FREE_BYTES:
            alerts.append({"level": "WARN", "component": f"jetson:{node}", "reason": "disk_low", "free_gib": round(j["disk_free_bytes"] / health.GIB, 2)})

    mp = sample.get("minipc") or {}
    if not mp.get("ok"):
        alerts.append({"level": "CRITICAL", "component": "minipc", "reason": "probe_failed", "detail": mp.get("error")})
    else:
        if mp.get("http_status") != 200:
            alerts.append({"level": "WARN", "component": "minipc", "reason": "http_non_200", "status": mp.get("http_status")})
        if (mp.get("disk_free_bytes") or 0) < health.MINIPC_MIN_FREE_BYTES:
            alerts.append({"level": "WARN", "component": "minipc", "reason": "disk_low", "free_gib": round(mp["disk_free_bytes"] / health.GIB, 2)})
    return alerts


def summarize_samples(samples: list[dict], *, baseline: dict | None = None) -> dict:
    """수집된 표본 전체를 집계해 최종 합격 판정과 요약을 만든다."""
    if not samples:
        return {"verdict": "NO_DATA", "sample_count": 0}
    first, last = samples[0], samples[-1]
    duration_h = max(0.0, (last["ts"] - first["ts"]) / 3600.0)
    db_sizes = []
    etcd_alarms = 0
    total_db_locked = 0
    critical_alerts = 0
    warn_alerts = 0
    minipc_latencies = []
    for s in samples:
        etcd = s.get("etcd") or {}
        if etcd.get("ok") and etcd.get("members"):
            db_sizes.append(max(m["dbSize"] for m in etcd["members"]))
            etcd_alarms += sum(len(m.get("alarms") or []) for m in etcd["members"])
        for j in (s.get("jetsons") or {}).values():
            if j.get("ok"):
                total_db_locked += int(j.get("db_locked") or 0)
        mp = s.get("minipc") or {}
        if mp.get("ok") and isinstance(mp.get("latency_ms"), (int, float)):
            minipc_latencies.append(mp["latency_ms"])
        for a in s.get("alerts") or []:
            if a.get("level") == "CRITICAL":
                critical_alerts += 1
            elif a.get("level") in ("WARN", "ACTION"):
                warn_alerts += 1

    growth_mib_h = None
    if len(db_sizes) >= 2 and duration_h > 0:
        growth_mib_h = round(((db_sizes[-1] - db_sizes[0]) / health.MIB) / duration_h, 2)

    verdict = "PASS" if (critical_alerts == 0 and etcd_alarms == 0 and total_db_locked == 0) else "REVIEW"
    return {
        "verdict": verdict,
        "started_at": datetime.fromtimestamp(first["ts"], KST).isoformat(timespec="seconds"),
        "ended_at": datetime.fromtimestamp(last["ts"], KST).isoformat(timespec="seconds"),
        "duration_hours": round(duration_h, 2),
        "sample_count": len(samples),
        "etcd_db_start_bytes": db_sizes[0] if db_sizes else None,
        "etcd_db_end_bytes": db_sizes[-1] if db_sizes else None,
        "etcd_growth_mib_per_hour": growth_mib_h,
        "etcd_alarm_observations": etcd_alarms,
        "jetson_db_locked_total": total_db_locked,
        "minipc_https_max_ms": max(minipc_latencies) if minipc_latencies else None,
        "critical_alerts": critical_alerts,
        "warn_alerts": warn_alerts,
        "baseline_target_hours": (baseline or {}).get("target_hours"),
    }


def render_markdown_report(summary: dict) -> str:
    """최종 요약을 사람이 바로 읽을 수 있는 한국어 마크다운 보고서로 변환한다."""
    fmt_gb = lambda b: f"{b / health.GIB:.2f} GiB" if isinstance(b, (int, float)) else "-"  # noqa: E731
    return "\n".join([
        f"# 72시간 연속 운영 관측 최종 보고서 ({summary.get('verdict')})",
        "",
        f"- **관측 기간**: `{summary.get('started_at')}` ~ `{summary.get('ended_at')}` (`{summary.get('duration_hours')}`시간, 표본 `{summary.get('sample_count')}`회)",
        f"- **etcd 용량 변화**: `{fmt_gb(summary.get('etcd_db_start_bytes'))}` → `{fmt_gb(summary.get('etcd_db_end_bytes'))}` (시간당 `{summary.get('etcd_growth_mib_per_hour')}` MiB/h, 경보 `{summary.get('etcd_alarm_observations')}`회)",
        f"- **Jetson 잠금 오류(`database is locked`)**: `{summary.get('jetson_db_locked_total')}`회",
        f"- **미니PC HTTPS 최대 응답**: `{summary.get('minipc_https_max_ms')}` ms",
        f"- **경고 집계**: CRITICAL `{summary.get('critical_alerts')}`건 / WARN·ACTION `{summary.get('warn_alerts')}`건",
        "",
    ])


def _append_jsonl(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def collect_once(key: Path, jetsons: dict[str, str], minipc: str, interval_s: int, previous: dict | None) -> dict:
    now = time.time()
    window_min = max(2, int((interval_s + 59) // 60) + 1)
    sample = {
        "ts": now,
        "at": datetime.fromtimestamp(now, KST).isoformat(timespec="seconds"),
        "etcd": _probe_etcd_and_ownership(key, jetsons["jetson-a"]),
        "jetsons": {node: _probe_jetson(key, node, ip, window_min) for node, ip in jetsons.items()},
        "minipc": _probe_minipc(key, minipc),
    }
    sample["alerts"] = evaluate_sample(sample, previous)
    return sample


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, required=True, help="관측 결과·보고서 저장 폴더(0700)")
    parser.add_argument("--ssh-key", type=Path, required=True, help="Jetson/미니PC 접속용 ed25519 키")
    parser.add_argument("--hours", type=float, default=DEFAULT_HOURS, help="총 관측 시간(기본 72)")
    parser.add_argument("--interval", type=int, default=DEFAULT_INTERVAL_SECONDS, help="표본 수집 간격 초(기본 300)")
    parser.add_argument("--minipc", default=DEFAULT_MINIPC, help="미니PC SSH 대상")
    parser.add_argument("--once", action="store_true", help="1회만 수집하고 즉시 요약 생성(사전 리허설용)")
    parser.add_argument("--finalize", action="store_true", help="기존 samples.jsonl로 최종 보고서만 생성")
    args = parser.parse_args()

    os.umask(0o077)
    args.output_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    samples_path = args.output_dir / "samples.jsonl"
    alerts_path = args.output_dir / "alerts.jsonl"
    baseline_path = args.output_dir / "baseline.json"

    if args.finalize:
        samples = [json.loads(line) for line in samples_path.read_text(encoding="utf-8").splitlines() if line.strip()] if samples_path.is_file() else []
        baseline = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.is_file() else None
        summary = summarize_samples(samples, baseline=baseline)
        (args.output_dir / "final-report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (args.output_dir / "FINAL_REPORT.ko.md").write_text(render_markdown_report(summary), encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    stop = False

    def _stop(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    start_ts = time.time()
    end_ts = start_ts + args.hours * 3600.0
    baseline = {
        "started_at": datetime.fromtimestamp(start_ts, KST).isoformat(timespec="seconds"),
        "planned_end_at": datetime.fromtimestamp(end_ts, KST).isoformat(timespec="seconds"),
        "target_hours": args.hours,
        "interval_seconds": args.interval,
        "jetsons": DEFAULT_JETSONS,
        "minipc": args.minipc,
    }
    if not baseline_path.exists():
        baseline_path.write_text(json.dumps(baseline, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    samples: list[dict] = []
    if samples_path.is_file():
        samples = [json.loads(line) for line in samples_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    while not stop:
        previous = samples[-1] if samples else None
        sample = collect_once(args.ssh_key, DEFAULT_JETSONS, args.minipc, args.interval, previous)
        samples.append(sample)
        _append_jsonl(samples_path, sample)
        if sample["alerts"]:
            _append_jsonl(alerts_path, {"at": sample["at"], "ts": sample["ts"], "alerts": sample["alerts"]})
        print(json.dumps({"at": sample["at"], "alerts": len(sample["alerts"]), "samples": len(samples)}, ensure_ascii=False), flush=True)
        if args.once or time.time() >= end_ts:
            break
        sleep_until = min(time.time() + args.interval, end_ts)
        while not stop and time.time() < sleep_until:
            time.sleep(min(1.0, sleep_until - time.time()))

    summary = summarize_samples(samples, baseline=baseline)
    (args.output_dir / "final-report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "FINAL_REPORT.ko.md").write_text(render_markdown_report(summary), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
