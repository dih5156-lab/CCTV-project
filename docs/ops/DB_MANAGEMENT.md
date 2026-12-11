# 4폴 DB 관리 기준 (확정, 2026-11-27)

현장은 Jetson 4대 × 카메라 4대 = 16채널이다. 데이터는 네 곳에 나뉘어 저장된다. 이 문서는 각 저장소의 역할, 남겨야 하는 기간, 지워도 되는 조건, 감시 기준을 정한다. 2026-11-27 09시 실측값과 사용자 확정 정책을 근거로 한다.

## 1. 저장소별 역할

|저장소|위치|역할|최종 원본 여부|
|---|---|---|---|
|송신 원장 SQLite|처리 Jetson `~/product-acd-jetson-<노드>-<세션>/service-<카메라>/results-context.sqlite3`|사건 발생 기록, 중앙 승인 영수증, 미니PC 송신 대기|아니오. 미니PC 저장 확인 전까지 유일한 원문|
|미니PC 송신 커서|같은 폴더 `minipc-state/*/archived.sqlite3`|미니PC 저장 영수증(`storage_acks`)|아니오|
|공유 etcd|A/B/C 투표 멤버, 키 접두사 `/smartpole/owner-partitioned-v1/`|담당권(control·assignments), 중앙 승인 판정(results·requests·sequences), 인계 증거(progress)|아니오. 판정 장부일 뿐 사건 보관소가 아님|
|원소속 미니PC|폴별 미니PC `~/CCTV-Data`, 검색 색인 `~/CCTV-Data-Search`, etcd 이력 보관 `~/CCTV-Owner-Archive`|사건 원문·첨부·검색|**예. 사건의 최종 보관소**|

원칙: **사건의 최종 원본은 원소속 미니PC 하나다.** Jetson 원장과 etcd는 전달·판정을 위한 임시 장부다. 미니PC 저장이 확인되기 전에는 Jetson 원장의 사건 원문을 지우지 않는다.

## 2. 실측 현황 (2026-11-27 09시)

|항목|값|판단|
|---|---|---|
|etcd 사용량|4.65 GB / 8 GiB 한도, 키 약 294만 개(results·requests·sequences 각 약 98만)|**위험.** 72시간 정리·compaction·defrag 운영 적용 필요|
|etcd 증가 속도|4채널 운영 시 평균 70.5 MiB/h(24시간 시험)|16채널이면 약 280 MiB/h, 미정리 시 남은 3.9 GB는 **약 14시간**|
|축약 관측 효과|일반 관측 1건 6~7 KB → 240 B|관측만 줄어든다. 승인 사건 본문이 대부분이라 전체 절감은 약 8%|
|Jetson 세션 폴더|A 62개(8.6 GB), B 56개, C 62개, D 67개|재시작마다 누적. `prune_sessions.py`로 72시간 경과 완료 세션 정리|
|11/17~25 시험 세션 미전송 승인 사건|A 67,005 / B 7,313 / C 14,852 / D 12,075건|**봉인 완료(2026-11-27).** 원장 무변경 보존 + `minipc-sealed.json` 마감|
|미니PC(.136)|CCTV-Data 1.9 GB(13,209 묶음), Search 100 MB, Owner-Archive 313 MB, 디스크 여유 34 GB|30일 보존 기준 적용 준비 완료|

24시간 시험 구간(11/25~26)은 승인·영수증·원본이 100% 일치했다.

## 3. 확정 보존·정리 기준 (2026-11-27 사용자 승인)

### 3.1 Jetson 송신 원장 및 세션 폴더
- **승인 사건**: 원소속 미니PC 저장 영수증이 확인될 때까지 보존한다. `deploy/jetson-acd/serve.py`의 `legacy_drain_loop`(60초 주기)가 종료된 세션도 이어 송신하며, 완료된 서비스에 `minipc-legacy-drained.json`(0600)을 남긴다.
- **장기 운용 64세션 상한 해소**: `scripts/ops/sync_minipc_storage.py`의 `sync_sessions()`는 종료되고 `pending`이 없는 완료 세션에 `session-drained.json`을 기록해 다음 순회에서 건너뛴다. 활성·미완료 세션 상한(64개) 안전장치는 유지한다.
- **11/17~25 시험 잔여분 마감**: `deploy/jetson-acd/seal_legacy_backlog.py`로 원장·커서 무변경 상태로 A/B/C/D 4대 모두 `minipc-sealed.json` + `minipc-sealed-unsent.txt` 봉인을 완료했다.
- **72시간 재전송 차단**: `src/services/edge_result_delivery.py`는 촬영 시각 기준 72시간이 지난 미확정(`pending`) 원문을 중앙으로 재발행하지 않고 `retention_cutoff_72h_expired`로 중단한다(단, 중앙에 이미 저장된 200 영수증은 그대로 확정한다). 종료 세션의 옛 미확정 원문은 `scripts/ops/retain_unaccepted_outbox.py`로 `held` 마감한다.
- **세션 폴더 정리 (`deploy/jetson-acd/prune_sessions.py`)**: 기본은 계획(읽기 전용), `--apply`일 때만 0600 요약 로그(`~/jetson-session-prune.jsonl`)를 남긴 뒤 삭제한다. 다음을 모두 만족하는 폴더만 대상이다.
  1. 실행 중인 `/proc` 프로세스 명령줄에서 참조하지 않음
  2. `cleanup.json` 존재
  3. 폴더 및 하위 파일의 최근 수정 시각이 72시간 경과
  4. 모든 `service-*`에 `minipc-legacy-drained.json`이 있고 실제 원장 재대조에서도 미저장 승인 사건이 0건임(봉인 시험 세션 `minipc-sealed.json`은 기본 보존하며 `--include-sealed`를 명시할 때만 포함)

### 3.2 공유 etcd (72시간 확정)
- **항상 유지**: `control`, `assignments/*`, `progress/*`, `latest-observation/*`, `automatic-mode`, `automatic-assignments/*`.
- **기간 제한 (`scripts/ops/prune_owner_history.py`)**: `results/*`, `requests/*`, `sequences/*`를 한 묶음으로 다루며, CLI는 계획 생성(읽기 전용)만 수행하고 실제 삭제는 내부 함수 `apply_plan()`으로만 실행한다. 다음을 모두 만족하는 묶음만 삭제 후보다.
  1. 중앙 수신 후 **72시간** 경과(단절 복구 보장 기간과 동일)
  2. 해당 배정이 현재 활성/준비 배정이 아니고(`retired`/`aborted`), `expected_id`·`sample_id`·`progress/*`·`latest-observation/*`가 가리키는 사건이 아님
  3. 승인 사건(`decision=accepted`, `kind=event`)이면 원소속 미니PC 저장 확인 콜백이 참을 반환함(미제공 시 승인 사건 전부 제외)
  4. 삭제 전 `CCTV-Owner-Archive` 보관(`archive_owner_history.py`) 및 미니PC `Status` 재조회 대조 완료
- `apply_plan()`은 `automatic-mode` OFF와 `compatible_readers=True`를 강제하고, 최대 32키 단위로 `control`·`automatic-mode`·대상 키 수정 번호를 CAS 대조해 단일 키 `request_delete_range`로 묶음 삭제한다. 삭제 후 MVCC compaction과 멤버별 순차 defrag를 실행한다. 세부 절차는 [ETCD_HISTORY_COMPACTION.md](ETCD_HISTORY_COMPACTION.md)를 따른다.

### 3.3 미니PC (30일 확정)
- **사건 원문(`~/CCTV-Data`) 및 etcd 이력(`~/CCTV-Owner-Archive`)**: 저장 영수증(`stored_at`) 기준 **30일** 유지 후 `deploy/minipc-storage/prune_archive.py`로 정리한다(기본은 계획 출력, `--apply`로 삭제).
  - `.incoming`은 절대 건드리지 않으며, 수신기·조회기와 같은 `.archive.lock` 배타 잠금 안에서 영수증·manifest SHA256을 재검증한 뒤 `.pruning`으로 원자 이동·영수증 삭제·0600 삭제 로그(`~/CCTV-Storage/prune-archive.jsonl`) 기록을 수행한다.
  - 일일 자동 실행 예시는 `deploy/minipc-storage/cctv-minipc-prune.{service,timer}.example`에 제공한다.
- **검색 색인(`~/CCTV-Data-Search`)**: `archive_api.py`의 `_sync_search_index()`가 `.receipts/`에서 사라진 묶음을 다음 조회 시 `batches`·`events` 테이블에서 자동 제거한다.

## 4. 감시 기준 및 점검 도구 (`scripts/ops/check_db_health.py`)

|지표|경고|조치|
|---|---|---|
|etcd 사용률|50% `WARN`, 70% `ACTION`(정리 즉시 실행), 85% `CRITICAL`(신규 자동 인계 중지)|정리·compaction·defrag|
|etcd 시간당 증가|16채널 기준 300 MiB/h 초과(`WARN`)|관측 주기·축약 설정 점검|
|Jetson 미저장 승인 사건(봉인 제외)|0건 초과 상태로 1시간 이상(`WARN`)|송신기·미니PC 연결 점검|
|Jetson 세션 폴더 수|40개 이상(`WARN`)|`prune_sessions.py` 실행|
|Jetson 디스크 여유|10 GiB 미만(`WARN`)|세션 정리|
|미니PC 디스크 여유 / 30일 초과 묶음|10 GiB 미만 또는 30일 초과 1건 이상(`WARN`)|`prune_archive.py` 점검|

## 5. 구현 현황

1. **(완료)** 현황 조사 스크립트 및 정책 확정(`docs/ops/DB_MANAGEMENT.md`).
2. **(완료)** 11/17~25 시험 세션 미전송 승인 사건 봉인(`deploy/jetson-acd/seal_legacy_backlog.py`, A/B/C/D 적용 완료).
3. **(완료)** 종료 세션 이어 송신(`deploy/jetson-acd/serve.py`) + 64세션 완료 건너뛰기(`scripts/ops/sync_minipc_storage.py`) + 72시간 재전송 차단(`src/services/edge_result_delivery.py`).
4. **(완료)** etcd 72시간 기간 정리 도구(`scripts/ops/prune_owner_history.py`) 및 단위 시험.
5. **(완료)** Jetson 세션 정리(`deploy/jetson-acd/prune_sessions.py`), 미니PC 30일 정리(`deploy/minipc-storage/prune_archive.py` + systemd timer 예시), 읽기 전용 감시 도구(`scripts/ops/check_db_health.py`).
6. **(승인 대기)** 실장비 dry-run 계획 확인 후 운영 etcd 72시간 보관·정리·compaction·defrag 및 세션/미니PC 타이머 적용.
