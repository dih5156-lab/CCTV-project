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
  "$P/overlay/application/src/config" \
  "$P/overlay/application/scripts/ops" \
  "$P/overlay/application/runners" \
  "$P/overlay/integration" \
  "$P/ops-tools"
rsync -a --exclude __pycache__ --exclude .ruff_cache "$W/deploy/jetson-acd/" "$P/kit/"
mkdir -p "$P/overlay/application/src/bootstrap"
cp "$W/src/bootstrap/runtime.py" "$P/overlay/application/src/bootstrap/"
# 16채널+창수정 판단기, 감독자 재기동 자가복구(edge_handoff), DDS 영수증 조회 분리+72h 차단, 사람 중복 병합, etcd 축약 관측 영수증, 64세션 완료 건너뛰기
cp "$W/src/services/edge_auto_handoff.py" \
   "$W/src/services/edge_ownership.py" \
   "$W/src/services/edge_result_context.py" \
   "$W/src/services/edge_service.py" \
   "$W/src/services/edge_handoff.py" \
   "$W/src/services/edge_orchestrator.py" \
   "$W/src/services/edge_result_dds.py" \
   "$W/src/services/edge_result_delivery.py" \
   "$P/overlay/application/src/services/"
cp "$W/src/services/edge_shared_owner/partitioned_storage.py" \
   "$W/src/services/edge_shared_owner/owner_http_store.py" \
   "$P/overlay/application/src/services/edge_shared_owner/"
# 복귀 요청과 로컬 원장 마감·재시도 코드는 같은 버전으로 설치한다.
cp "$W/runners/run_edge_orchestration.py" "$P/overlay/application/runners/"
# 채널의 manifest가 지정한 모델 경로를 장비의 nvinfer 인스턴스까지 전달한다.
cp "$W/src/config/config.py" "$P/overlay/application/src/config/"
# 영상 접수기와 로컬 제출 메서드를 함께 교체해야 원장에 사건을 남긴 뒤 상태 기록이 완료된다.
cp "$W/src/event_ingest_store.py" "$P/overlay/application/src/"
cp "$W/src/core/_deepstream_source_manager.py" \
   "$W/src/core/_deepstream_event_factory.py" \
   "$W/src/core/_deepstream_event_queue.py" \
   "$W/src/core/event_dispatcher.py" \
   "$W/src/core/video_event_ingest.py" \
   "$W/deploy/jetson-four-pole-package/live-overlays/application/src/core/deepstream_processor.py" \
   "$P/overlay/application/src/core/"
cp "$W/scripts/ops/sync_minipc_storage.py" \
   "$P/overlay/application/scripts/ops/"
cp "$W/deploy/jetson-four-pole-package/live-overlays/integration/partitioned_storage.py" \
   "$P/overlay/integration/"
# DB 보존·정리·감시 운영 도구(72h etcd 정리, 대용량 청크 실행기, 이력 보관/축소, 읽기 전용 상태 점검)를 함께 묶는다.
cp "$W/scripts/convert/convert_onnx_to_engine.py" \
   "$W/scripts/ops/compare_tensorrt_helmet_candidate.py" \
   "$W/scripts/ops/compare_tensorrt_pose_candidate.py" \
   "$W/scripts/ops/evaluate_detection.py" \
   "$W/scripts/ops/archive_owner_history.py" \
   "$W/scripts/ops/compact_owner_history.py" \
   "$W/scripts/ops/prune_owner_history.py" \
   "$W/scripts/ops/run_etcd_72h_prune.py" \
   "$W/scripts/ops/check_db_health.py" \
   "$P/ops-tools/"
# 오프라인 검증에 필요한 고정 표본의 지문만 포함한다. 평가 원본은 승인된 기존 경로에서 읽는다.
python3 - "$W/docs/planning/evidence/helmet_validation_20261007.json" "$P/ops-tools/helmet-eval.sha256.json" <<'PYHASH'
import json
import sys
from pathlib import Path

source, output = map(Path, sys.argv[1:])
checks = json.loads(source.read_text())["plan"]["sha256"]
images = "data/eval/helmet/images/"
labels = "data/eval/helmet/labels/"
selected = {name: digest for name, digest in checks.items() if name.startswith((images, labels))}
expected_labels = {labels + Path(name).stem + ".txt" for name in selected if name.startswith(images)}
if len(expected_labels) != 100 or expected_labels != {name for name in selected if name.startswith(labels)}:
    raise ValueError("평가 이미지·라벨 100쌍의 지문이 필요합니다")
output.write_text(json.dumps({"plan": {"sha256": selected}}, sort_keys=True, indent=2) + "\n")
PYHASH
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
# 검증한 현장 제품 전체 소스에 이번 오버레이를 적용한 뒤의 해시를 출고 기준으로 봉인한다.
python3 - "$W/deploy/jetson-four-pole-package/runtime-base.sha256" "$P" <<'PY'
import hashlib
import sys
from pathlib import Path

baseline, package = map(Path, sys.argv[1:])
expected = {name: digest for digest, name in (line.split("  ", 1) for line in baseline.read_text().splitlines())}
overlay = package / "overlay/application"
for file in overlay.rglob("*.py"):
    expected[file.relative_to(overlay).as_posix()] = hashlib.sha256(file.read_bytes()).hexdigest()
(package / "RUNTIME_PY_SHA256SUMS").write_text("".join(
    f"{digest}  {name}\n" for name, digest in sorted(expected.items())
))
PY
(cd "$P" && find . -type f ! -name PACKAGE_SHA256SUMS | sed 's|^\./||' | sort | xargs sha256sum > PACKAGE_SHA256SUMS)
tar -C "$OUT" -czf "$OUT/$NAME.tar.gz" "$NAME"
sha256sum "$OUT/$NAME.tar.gz"
