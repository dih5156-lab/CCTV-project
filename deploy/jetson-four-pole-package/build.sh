#!/usr/bin/env bash
# 4폴 현장 Jetson 최종 패키지를 워크트리 검증 소스에서 조립한다. 출력 폴더가 있으면 중단한다.
set -euo pipefail
# 로컬 worktree와 GitHub Actions 러너 모두에서 동일하게 동작하도록 스크립트 위치 기준으로 저장소 루트를 계산한다.
W="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT=${1:?출력 폴더}
NAME=${2:-hitron-four-pole-jetson-20261127-final}
VERSION=${3:-$NAME}
P="$OUT/$NAME"
[ ! -e "$P" ] || { echo "exists: $P"; exit 1; }
mkdir -p \
  "$P/overlay/application/src/services/edge_shared_owner" \
  "$P/overlay/application/src/core" \
  "$P/overlay/application/scripts/ops" \
  "$P/overlay/integration" \
  "$P/ops-tools"
rsync -a --exclude __pycache__ --exclude .ruff_cache "$W/deploy/jetson-acd/" "$P/kit/"
# 16채널+창수정 판단기, 감독자 재기동 자가복구(edge_handoff), DDS 영수증 조회 분리+72h 차단, 사람 중복 병합, etcd 축약 관측 영수증, 64세션 완료 건너뛰기
cp "$W/src/services/edge_auto_handoff.py" \
   "$W/src/services/edge_handoff.py" \
   "$W/src/services/edge_orchestrator.py" \
   "$W/src/services/edge_result_dds.py" \
   "$W/src/services/edge_result_delivery.py" \
   "$P/overlay/application/src/services/"
cp "$W/src/services/edge_shared_owner/partitioned_storage.py" \
   "$P/overlay/application/src/services/edge_shared_owner/"
cp "$W/src/core/_deepstream_event_factory.py" \
   "$W/deploy/jetson-four-pole-package/live-overlays/application/src/core/deepstream_processor.py" \
   "$P/overlay/application/src/core/"
cp "$W/scripts/ops/sync_minipc_storage.py" \
   "$P/overlay/application/scripts/ops/"
cp "$W/deploy/jetson-four-pole-package/live-overlays/integration/partitioned_storage.py" \
   "$P/overlay/integration/"
# DB 보존·정리·감시 운영 도구(72h etcd 정리, 대용량 청크 실행기, 이력 보관/축소, 읽기 전용 상태 점검)를 함께 묶는다.
cp "$W/scripts/ops/archive_owner_history.py" \
   "$W/scripts/ops/compact_owner_history.py" \
   "$W/scripts/ops/prune_owner_history.py" \
   "$W/scripts/ops/run_etcd_72h_prune.py" \
   "$W/scripts/ops/check_db_health.py" \
   "$P/ops-tools/"
cp "$W/deploy/jetson-four-pole-package/install.py" \
   "$W/deploy/jetson-four-pole-package/README.ko.md" \
   "$P/"
# 현장 롤링 업데이트·롤백 시 설치 버전을 즉시 대조할 수 있도록 메타데이터를 묶음에 포함한다.
GIT_COMMIT="$(git -C "$W" rev-parse --short HEAD 2>/dev/null || echo unknown)"
BUILT_AT="$(date -Iseconds)"
python3 -c '
import json, sys
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({
    "version": sys.argv[2],
    "package_name": sys.argv[3],
    "git_commit": sys.argv[4],
    "built_at": sys.argv[5],
}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
' "$P/VERSION.json" "$VERSION" "$NAME" "$GIT_COMMIT" "$BUILT_AT"
(cd "$P/kit" && sha256sum -c --quiet SHA256SUMS)
(cd "$P" && find . -type f ! -name PACKAGE_SHA256SUMS | sed 's|^\./||' | sort | xargs sha256sum > PACKAGE_SHA256SUMS)
tar -C "$OUT" -czf "$OUT/$NAME.tar.gz" "$NAME"
sha256sum "$OUT/$NAME.tar.gz"
