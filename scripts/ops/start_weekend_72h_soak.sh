#!/usr/bin/env bash
# 주말 72시간 연속 운영 관측을 백그라운드(nohup)로 시작하는 래퍼다.
# 운영 서비스·DB·설정을 변경하지 않는 읽기 전용 5분 간격 수집기이며, 72시간 종료 시 최종 보고서를 자동 생성한다.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
DEFAULT_KEY="/home/sawwave/.codex/visualizations/2026/10/27/01a17abc-c0e3-7151-9c1c-423fcc04df31/product-auto-ab-access-20261112/id_ed25519"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT_DIR="${1:-/home/sawwave/.codex/visualizations/2026/10/27/01a17abc-c0e3-7151-9c1c-423fcc04df31/weekend-72h-soak-$STAMP}"
SSH_KEY="${2:-$DEFAULT_KEY}"
HOURS="${HOURS:-72}"
INTERVAL="${INTERVAL:-300}"

mkdir -p -m 700 "$OUT_DIR"
nohup env PYTHONPATH="$REPO_ROOT" python3 -B "$SCRIPT_DIR/run_72h_soak_monitor.py" \
  --output-dir "$OUT_DIR" \
  --ssh-key "$SSH_KEY" \
  --hours "$HOURS" \
  --interval "$INTERVAL" \
  > "$OUT_DIR/monitor.log" 2>&1 &
PID=$!
echo "$PID" > "$OUT_DIR/monitor.pid"

echo "STARTED 72h weekend soak monitor"
echo "  PID        : $PID"
echo "  Output dir : $OUT_DIR"
echo "  Live log   : tail -f $OUT_DIR/monitor.log"
echo "  Alerts     : cat $OUT_DIR/alerts.jsonl"
echo "  Manual end : kill -TERM $PID  (종료 시 final-report.json / FINAL_REPORT.ko.md 자동 생성)"
