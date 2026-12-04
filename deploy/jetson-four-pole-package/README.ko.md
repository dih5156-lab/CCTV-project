# 4폴 현장 Jetson 최종 패키지 (2026-11-27)

4폴 16채널 자동 판단기·검출 승인 지연 해소·사람 중복 검출 병합·`NodeRegistry` SQLite WAL·`etcd` 축약 관측 영수증·DB 보존/정리/감시 도구를 한 번에 적용하고, 상주 데몬 기동 경로에서 네 폴 16채널 정책을 검증하는 설치 묶음이다.

## 포함 오버레이 (`product/` 교체 대상)

|경로|내용|
|---|---|
|`application/src/services/edge_auto_handoff.py`|16채널 정책 검증(2~16대) + `slow_set`/`target` 변동 시 관측 창 과도 초기화 수정|
|`application/src/services/edge_orchestrator.py`|`NodeRegistry` SQLite WAL·`busy_timeout=5000` 활성화(동시 조회 잠금 방지)|
|`application/src/services/edge_result_dds.py`|DDS 영수증 HTTPS 조회 백그라운드 1스레드 분리|
|`application/src/services/edge_result_delivery.py`|영수증 GET 대기 중 신규 미발행 원본 즉시 발행 + 72시간 경과 미확정 재발행 차단|
|`application/src/core/_deepstream_event_factory.py`|동일 프레임 트랙 기준 사람 중복 검출 병합|
|`application/src/core/deepstream_processor.py`|운영본(`2c365a89…`) 기준 동일 프레임 사람 병합 이식|
|`application/src/services/edge_shared_owner/partitioned_storage.py`|`etcd` 축약 관측 영수증 혼합 읽기(상시) + 축약 쓰기(`CCTV_COMPACT_OBSERVATIONS=1` 또는 `compact_observations.json`)|
|`integration/partitioned_storage.py`|A/B 사본에 존재 시 동일 축약 관측 영수증 혼합 읽기·쓰기 함께 교체(선택 오버레이)|
|`application/scripts/ops/sync_minipc_storage.py`|종료 완료 세션 건너뛰기(`session-drained.json`)로 장기 운용 64세션 상한 해소|

## 포함 운영 도구 (`kit/` · `ops-tools/`)

- `kit/serve.py`: 종료된 이전 세션의 미전송 승인 사건 이어 송신(`legacy_drain_loop`, 60초 주기)
- `kit/seal_legacy_backlog.py`: 과거 시험 세션 미전송분 원장 무변경 봉인(`minipc-sealed.json`)
- `kit/prune_sessions.py`: 72시간 경과 종료·전송 완료 세션 폴더 계획/정리(기본 계획 전용)
- `ops-tools/{archive_owner_history.py,compact_owner_history.py,prune_owner_history.py,check_db_health.py}`: `etcd` 72시간 보관·정리 및 DB 상태 점검

## 설치 및 검증

```bash
python3 -B install.py --node jetson-a --dest "$HOME/hitron-four-pole-jetson-01" \
  --fleet-layout "$HOME/poc-site-a-01/fleet-layout.json"
```

- 기존 `~/product-owner-current` 무결성 확인 후 새 폴더로 복사·교체·재봉인한다(기존 사본·서비스 무변경).
- 설치 후 `kit/auto_pole.py --node <노드> --daemon --check-policy --policy-file ...`로 기동 경로·제품 무결성·16채널 6 FPS 정책을 자동 점검해 `POLICY_OK`를 확인한다.
- 축약 관측 쓰기(`compact_observations.json` 또는 `CCTV_COMPACT_OBSERVATIONS=1`)는 모든 컨트롤러 노드에 본 패키지(혼합 읽기 포함)가 적용된 뒤 활성화한다.
- 제어 평면 전용 `etcd` + 미니PC 직송 저장을 켤 때는 `install.py --control-plane-only`로 `application/config/control_plane_only.json`을 생성·봉인한다(`results/`·`sequences/`·`receive` 요청 키를 `etcd`에 쌓지 않고 활성 사건을 미니PC로 직송 확정).
