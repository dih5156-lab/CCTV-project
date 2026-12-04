# 4폴 현장 Jetson 패키지

4폴 16채널 자동 판단기·검출 승인 지연 해소·사람 중복 검출 병합·`NodeRegistry` SQLite WAL·`etcd` 축약 관측 영수증·DB 보존/정리/감시 도구를 한 번에 적용하고, 상주 데몬 기동 경로에서 네 폴 16채널 정책을 검증하는 설치 묶음이다.

## 포함 오버레이 (`product/` 교체 대상)

|경로|내용|
|---|---|
|`application/runners/run_edge_orchestration.py`|원소속 복귀 전환 응답이 유실되면 etcd의 실제 담당과 로컬 접수 마감 표지를 대조|
|`application/src/services/{edge_handoff,edge_ownership,edge_result_context,edge_service}.py`|현재 담당의 사건 승인 경계를 검증하고 이전 세션의 추가 촬영을 마감|
|`application/src/core/{video_event_ingest,_deepstream_event_queue,event_dispatcher}.py`|마감이 확인된 실행에서 새 사건 발급 중단|
|`application/src/services/edge_auto_handoff.py`|16채널 정책 검증(2~16대) + `slow_set`/`target` 변동 시 관측 창 과도 초기화 수정|
|`application/src/services/edge_orchestrator.py`|`NodeRegistry` SQLite WAL·`busy_timeout=5000` 활성화(동시 조회 잠금 방지)|
|`application/src/services/edge_result_dds.py`|DDS 영수증 HTTPS 조회 백그라운드 1스레드 분리|
|`application/src/services/edge_result_delivery.py`|영수증 GET 대기 중 신규 미발행 원본 즉시 발행 + 72시간 경과 미확정 재발행 차단|
|`application/src/core/_deepstream_source_manager.py`|카메라 입력과 디코더 설정에 공통 실행 코드 적용|
|`application/src/core/_deepstream_event_factory.py`|동일 프레임 트랙 기준 사람 중복 검출 병합|
|`application/src/config/config.py` · `application/src/core/deepstream_processor.py`|실제 PGIE와 헬멧 SGIE 각각에 채널이 지정한 TensorRT 엔진 절대 경로를 전달하고 동일 프레임 사람 검출을 병합|
|`application/src/services/edge_shared_owner/partitioned_storage.py`|`etcd` 축약 관측 영수증 혼합 읽기(상시) + 축약 쓰기(`CCTV_COMPACT_OBSERVATIONS=1` 또는 `compact_observations.json`)|
|`integration/partitioned_storage.py`|A/B 사본에 존재 시 동일 축약 관측 영수증 혼합 읽기·쓰기 함께 교체(선택 오버레이)|
|`application/scripts/ops/sync_minipc_storage.py`|종료 완료 세션 건너뛰기(`session-drained.json`)로 장기 운용 64세션 상한 해소|
|`application/src/services/edge_shared_owner/owner_http_store.py`|기동 시 etcd 소유권 첫 조회가 일시 실패하면 설정된 범위에서 재시도|

## 포함 운영 도구 (`kit/` · `ops-tools/`)

- `kit/serve.py`는 감독자의 결과 원장이 준비되면 제어기에 원장을 읽기 전용으로, 전환 잠금 파일을 쓰기 가능으로 연결한다. 종료 세션의 미전송 승인 사건은 시작 시 `minipc-recovery-enabled`가 생성된 세션만 이어 송신한다.
- `kit/seal_legacy_backlog.py`: 과거 시험 세션 미전송분 원장 무변경 봉인(`minipc-sealed.json`)
- `kit/prune_sessions.py`: 72시간 경과 종료·전송 완료 세션 폴더 계획/정리(기본 계획 전용)
- `ops-tools/{archive_owner_history.py,compact_owner_history.py,prune_owner_history.py,check_db_health.py}`: `etcd` 72시간 보관·정리 및 DB 상태 점검

## 설치 및 검증

```bash
python3 -B install.py --node jetson-a --dest "$HOME/hitron-four-pole-jetson-01" \
  --fleet-layout "$HOME/poc-site-a-01/fleet-layout.json"
```

- 기존 `~/product-owner-current` 무결성 확인 후 새 폴더로 복사·교체·재봉인한다(기존 사본·서비스 무변경).
- 설치기는 `RUNTIME_PY_SHA256SUMS`로 제품 파이썬 소스의 전체 상대경로와 바이트를 확인한다. 차이가 있으면 새 설치를 중단하고 파일 이름을 표시한다. 장비별 모델과 인증 자료는 각 노드에서 유지한다. 설치 후 `install-check.json`의 `runtime_python_manifest_sha256`과 파일 수를 4대에서 대조한다.
- 설치 후 `kit/auto_pole.py --node <노드> --daemon --check-policy --policy-file ...`로 기동 경로·제품 무결성·16채널 6 FPS 정책을 자동 점검해 `POLICY_OK`를 확인한다.
- 축약 관측 쓰기(`compact_observations.json` 또는 `CCTV_COMPACT_OBSERVATIONS=1`)는 모든 컨트롤러 노드에 본 패키지(혼합 읽기 포함)가 적용된 뒤 활성화한다.
- 제어 평면 전용 `etcd` + 미니PC 직송 저장을 켤 때는 `install.py --control-plane-only`로 `application/config/control_plane_only.json`을 생성·봉인한다(`results/`·`sequences/`·`receive` 요청 키를 `etcd`에 쌓지 않고 활성 사건을 미니PC로 직송 확정).

## 장비별 헬멧 엔진 생성과 적용

노드의 검증된 원본 ONNX와 배포 기준 SHA-256, 실제 입력 이름·고정 NCHW를 사용한다. 기존 엔진을 보존할 수 있도록 해당 노드의 새 전용 디렉터리에 출력한다. `ops-tools/convert_onnx_to_engine.py`는 기존 파일을 덮어쓰지 않으며 `--build`를 주면 대상 Jetson의 TensorRT로 생성한다.

```bash
umask 077
python3 -B ops-tools/convert_onnx_to_engine.py \
  --onnx "$HELMET_ONNX" --sha256 "$HELMET_ONNX_SHA256" --engine "$NEW_HELMET_ENGINE" \
  --input-name input --min-shape 1x3x320x320 --opt-shape 1x3x320x320 \
  --max-shape 1x3x320x320 --builder-optimization-level 3 --avg-timing 3 --build
```

기존 승인 평가세트의 `images/`와 `labels/`가 있는 디렉터리를 `HELMET_EVAL`로 지정한다. 검증기는 패키지의 SHA 목록으로 100쌍의 파일을 확인하고 해당 장비의 기존 엔진과 후보를 같은 입력으로 비교한다. Jetson의 TensorRT·OpenCV를 읽을 수 있는 제품 Python을 사용한다.

```bash
PYTHONPATH="$PWD/product/application" "$PRODUCT_PYTHON" ops-tools/compare_tensorrt_helmet_candidate.py \
  --reference "$OLD_HELMET_ENGINE" --reference-sha256 "$OLD_HELMET_SHA256" \
  --candidate "$NEW_HELMET_ENGINE" --candidate-sha256 "$NEW_HELMET_SHA256" \
  --dataset "$HELMET_EVAL" --dataset-manifest ops-tools/helmet-eval.sha256.json
```

장비별 4채널 부하 시험과 기존 엔진 대비 검출 결과가 통과하면 출력 JSON의 절대 엔진 경로와 `engine_sha256`을 실파일과 대조한다. 새 현장 설정을 준비할 때 해당 장비에서 아래처럼 경로와 SHA를 함께 지정한다. 준비 도구가 기존 템플릿 모델의 해시를 먼저 확인하고 `--helmet-model` 인자와 같은 헬멧 선언만 교체한다. 운영 중인 런타임이나 기존 엔진을 보존하며 새 경로에만 설정을 생성한다.

```bash
python3 -B kit/prepare_runtime.py --node "$JETSON_NODE" --site-dir "$SITE_CAMERAS" \
  --helmet-engine "$NEW_HELMET_ENGINE" --helmet-engine-sha256 "$NEW_HELMET_SHA256"
```

이미 가동 중인 구성은 담당 채널을 먼저 인계하고 감독자를 멈춘 정비 창에서 전환한다. 이전 manifest와 엔진을 보관해 원복할 때 경로와 SHA를 한 쌍으로 복원한다.

실물 기동 후 DeepStream 로그의 PGIE(UID 1)·헬멧 SGIE(UID 2) 역직렬화 경로를 해당 채널 `manifest.json`의 모델 경로와 대조하고 두 파일의 SHA256을 확인한다. 두 엔진 로딩과 연속 추론 카운터 증가를 확인한 뒤 같은 부하에서 FPS를 측정한다.
