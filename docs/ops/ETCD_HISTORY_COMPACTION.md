# 보관된 etcd 요청 원문 축소

미니PC의 사건 검색 자료와 etcd의 담당권·ACK 이력은 다르다. `CCTV-Owner-Archive`의 원문 보관 영수증이 있어도 `results`를 지우면 늦은 ACK 조회와 진행 표본 조회가 깨지고, `sequences`를 지우면 같은 순번의 다른 사건을 거절하지 못한다. 따라서 이번 도구는 **구형 receive 요청의 중복 원문만 축소**한다. 결과·순번·담당권·요청 ID·응답은 그대로 남긴다.

기존 `{command, response}`를 현재 `PartitionedStore.execute()`가 지원하는 `{command_sha256, response}`로 바꾼다. 해시는 기존 제품 직렬화 `_encode(command)`를 그대로 사용한다. 새 receive 요청은 이미 소스에서 이 형식으로 작성하지만, 장비의 과거 실행 묶음에 배포됐다는 뜻은 아니다.

## 계획 만들기

프로젝트 루트에서 실행한다. 원문 보관 폴더에는 완료된 `catalog.json`, 각 batch의 `manifest.json`과 `owner-records.jsonl`이 필요하다. 영수증 폴더에는 같은 batch ID의 `.json` 파일을 넣는다. 경로는 실제 로컬 경로로 바꾼다.

```bash
rtk proxy python3 -B -m scripts.ops.compact_owner_history \
  --archive /absolute/path/owner-history \
  --receipts /absolute/path/stored-receipts \
  --output /absolute/path/new-compaction-plan.json
```

CLI는 계획만 작성하며 네트워크나 etcd 쓰기를 수행하지 않는다. 기존 출력 파일은 덮어쓰지 않는다. stored 영수증의 manifest SHA·파일 SHA·바이트 수, snapshot·개수·중복 키, 요청과 해당 결과의 원문·노드·ACK를 대조한다. 결과가 누락되거나 불일치하면 계획 생성을 중단한다. 계획에는 요청 키와 원래 수정 번호·해시·축소 응답이 있으므로 원본과 함께 0700 폴더에 보관한다.

## 운영 적용 조건

`apply_plan()`은 배포 도구에서 호출할 내부 함수이며 CLI 적용 옵션은 제공하지 않는다. 호출 전 다음 조건을 확인한다.

1. 같은 namespace를 읽을 모든 제어기가 신구 요청 형식을 읽는 버전이어야 한다. 종료된 구형 실행 묶음이나 보류 중 B가 나중에 재시작하는 경로도 포함한다. 실제 배포·기동 경로를 확인한 뒤에만 `compatible_readers=True`를 지정한다. 이 인자는 장비 배포를 자동 검사하는 기능이 아니다.
2. 공용 자동 모드는 명시적으로 OFF여야 한다. OFF는 기존 처리 종료 증거가 아니므로 해당 제어기 실행/회수 상태도 별도로 확인한다. 무단 배포·서비스 중단은 하지 않는다.
3. `receipt(batch)`에는 미니PC 수신기의 **현재 Status 재조회**를 연결한다. 저장된 과거 영수증만으로 실제 적용하지 않는다. 함수는 재조회와 원문으로 계획을 다시 만들어 변조를 거절한다.
4. 소형 쓰기도 etcd 이력을 추가하므로 quota 여유·경보·백업을 확인한다. 실제 운영 적용 전 변경 범위와 중단 영향을 검토한다.

적용은 한 번에 최대 32개 요청을 기존 `_commit()`으로 바꾼다. control·automatic-mode·요청 수정 번호를 같은 트랜잭션에서 비교하므로 실행권/모드/요청 변경과 경합하면 중단한다. 응답 유실도 성공으로 간주하거나 자동 재시도하지 않는다. 원 계획과 증거를 보존하고 원인을 확인한 뒤 같은 계획으로 명시적으로 재개하면, 이미 정확히 축소된 요청은 다시 쓰지 않는다. 앞 묶음이 완료되고 뒤 묶음이 실패할 수 있어 전체 원자적 변경은 아니다. `256MiB` 백엔드 한도 근처에서는 `apply_plan(..., start_index=..., max_writes=2048)`처럼 유한 구간 단위로 축소한 뒤 매 구간 직후 MVCC `compaction`과 팔로워 우선 순차 `defrag`를 수행해 COW 페이지 누적에 의한 `NOSPACE`를 예방하고, 마지막에 `start_index=0` 전체 검증으로 전 후보가 축소되었음을 확인한다.

`saved_value_bytes`는 현재 값의 예상 절감량이다. 과거 revision과 DB 빈 페이지를 제거하지 않으므로 파일 크기가 바로 감소하지 않으며, etcd revision compaction·defrag는 별도 유지보수다. 이 단계는 키 만료·outbox 삭제·장기 보존 한도·미니PC 자체의 보관 기간 정책을 구현하지 않는다.

2026-11-17 실제 계획: 보관 27묶음, 5,097개 구형 요청, 17,677,034 → 1,714,809 bytes(15,962,225 bytes 절감 예상). A/C revision 5194에서 후보 원문/수정 번호가 일치했고 256MiB·경보 0·공용 OFF를 확인했다. 운영 적용은 하지 않았다. 근거는 `docs/planning/evidence/product_owner_http_etcd_20261112.json`의 `history_compaction_plan_20261117`이다.

2026-11-19 실장비 전수 보관·축소·공간 회수 완료: `revision=31011` 스냅샷 백업 검증(`~/etcd-space-backup-20261119-02`, `258,555,936 B`, `BACKUP_CHECKSUM_VERIFIED`) 및 4노드(`A/B/C/D`) `fleet_compatible=true`·`writer_format="receive command_sha256"` 전환 뒤, 전체 `91,996`개 키(`results` `30,528`·`requests` `30,814`·`sequences` `30,528`·`assignments` `126`, 원문 `186,005,461 B`)를 `testminipc(.136):~/CCTV-Owner-Archive`에 `129`묶음으로 영속 보관·`Status` 재조회 대조하고 구형 `receive` 요청 `21,671`건(`68,511,269 → 7,290,979 B`, 값 `-61,220,290 B`[`-58.38 MiB`])을 4,096건 단위 청크 `apply_plan` + 인터리브 MVCC `compaction`·순차 `/v3/maintenance/defragment`로 적용했다. `A·B·C` 3멤버 `dbSize`가 **`247.66 MiB → 174.34 MiB / 256.00 MiB`(`-73.32 MiB`, 여유 `8.34 → 81.66 MiB`)**로 감소했고 `deleted_keys=0`·전 프리픽스 키 수·`control` 해시·ACK 복원(`21/21` 표본)·`alarms=[]` 일치를 확인했다.

## 단계적 읽기 호환 준비

`scripts/ops/prepare_owner_reader.py`는 현재 확인된 A/C/D 장비 ID·원본 SHA256SUMS·읽기 모듈 SHA를 고정한 일회성 준비 도구다. 각 장비의 기존 공개 파일만 같은 장비의 새 폴더로 복사한다. 목록 밖 인증 파일은 복사하지 않으며 원본이나 이미 존재하는 목적지를 덮어쓰지 않는다. 실패한 사본에는 완료 무결성 목록이 없을 수 있으므로 임의 시작하지 않는다.

2026-11-17에 다음 사본을 생성하고 실제 장비 Python에서 모듈을 읽었다. 네 모듈에서 총 24항목(구형/축소형 ACK 복원·변경된 요청/노드/형식·비수신 명령 거절)을 통과했다. 원본 전체 SHA 및 변경 대상 밖 사본의 동일 바이트도 확인했다.

| 장비 | 새 사본 | 확인된 읽기 모듈 |
| --- | --- | --- |
| A | `/home/sawwave/product-owner-reader-jetson-a-v1` | application·integration 2개 |
| B | `/home/sawwave/product-owner-reader-jetson-b-v1` | application·integration 2개 (2026-11-18 추가) |
| C | `/home/sawwave/product-owner-reader-jetson-c-v1` | application 1개 |
| D | `/home/sawwave/product-owner-reader-jetson-d-v1` | application 1개 |

이 사본은 **읽기만 호환**, 쓰기는 기존 전체 command 형식을 유지한다. 새 서비스·GPU·etcd 요청은 실행하지 않았다. A의 사본은 기존 A/B 시험 실행기를 그대로 포함하므로 C/D까지 포함한 분산 기동기로 해석하지 않는다. C/D는 런타임 파일 준비이며 분산 서비스 배포 완료가 아니다.

원본 구형 실행 경로는 남아 있고 B도 보류 중이다. 실제 기동 경로를 새 호환본으로 고정하고 구형 경로 재실행·복귀를 통제하기 전에는 `compatible_readers=True`로 전환하거나 새 축소형 쓰기를 켜지 않는다. 데이터 축소 이후에는 구형 reader로 코드만 되돌리는 복귀가 불가능하다. B 복귀 시 읽기 호환과 기존 64MiB quota를 함께 확인한다. 장비별 준비 근거는 같은 evidence의 `reader_preparation_20261117`에 기록한다.

필수 시험:

```bash
rtk proxy python3 -B -m pytest -q tests/test_owner_history_compaction.py \
  tests/test_owner_history_archive.py tests/test_edge_shared_partitioned_storage.py
```

## 선택된 다음 기동 경로

2026-11-17 A/C/D 각각의 `/home/sawwave/product-owner-current` 심볼릭 링크를 위 표의 해당 reader 사본으로 선택했다. 생성 전 원본 전체·사본 전체 SHA를 대조하고, 생성 후 링크 경로에서 실제 실행기의 `--help` 종료 코드 0 및 controller/service 명령을 확인했다. 별도 실행기나 의존성을 추가하지 않았다.

다음 배포 명령을 조립할 때 application 경로는 `~/product-owner-current/application`, A의 integration 경로는 `~/product-owner-current/integration`을 사용한다. 서비스·Agent·DDS·인증·카메라별 manifest를 검증한 뒤 역할별 인자를 연결해야 한다. A 사본의 과거 A/B `run.py`를 C/D 분산시험에 그대로 쓰면 안 된다. 과거 runtime manifest의 GPU 실행 argv까지 이번 링크로 바뀐 것은 아니다.

세 장비에서 아래 명령은 실행기 사용법만 표시하며 GPU·제어기를 시작하지 않는다(장비에는 rtk가 없어 일반 Python을 사용).

```bash
PYTHONPATH="$HOME/product-owner-current/application:$HOME/product-owner-current/integration" \
PYTHONNOUSERSITE=1 python3 -B \
  "$HOME/product-owner-current/application/runners/run_edge_orchestration.py" --help
```

현재 선택된 SHA256SUMS의 SHA256:

| 장비 | SHA256SUMS SHA256 |
| --- | --- |
| A | `1033b549b68127de095faad91da830ba5557ca05d3f1554b094e59c6c63369f0` |
| C | `00c305415dd37fdaad9bcbccfca2eb33ebd06ff4312999a081365046b571458c` |
| D | `58c2cf57f1ef66e14cdbb2792ef4404dc92c3d6172d8e9b127086c5a3d8be7f2` |

이 링크는 **수동 기동 경로 선택**이며 서비스 활성화나 구형 실행 강제 차단이 아니다. 조회한 사용자/system systemd 직접 파일·autostart에는 해당 실행기 참조가 없었지만 모든 관리자 cron·외부 기동기를 조사한 것은 아니다. 2026-11-18 B(`.191`) `256MiB` 복귀 및 2026-11-19 4노드(`A/B/C/D`) 전원 `product-owner-reader-<node>-v1` 고정 확인 후에는 `prepare_owner_reader.py --node <node> --enable-compact-writer`로 `fleet_compatible=true`·`writer_format="receive command_sha256"`을 활성화하며, `deploy/jetson-acd/serve.py`의 `verify_files()`가 기동 전 해당 호환 표지를 강제 검사해 구형 비호환 사본 복귀를 차단한다.

근거: 기존 evidence의 `reader_path_selection_20261117`. 종료 후 세 장비의 `run_edge_orchestration.py` 프로세스는 0개다.

## 종료 세션 로컬 미저장 outbox 원문 보존

종료된 시험·감독자 세션의 `results-context.sqlite3`에 남은 `node_outbox.state='pending'` 행 중 중앙 `results/`에 저장되지 않은 과거 세대(`not_current_owner`·`inactive_execution`·`expired`) 기록은 **현재 담당 결과처럼 강제 재전송하거나 삭제하지 않는다.**

1. CLI는 로컬 DB를 읽기 전용(`?mode=ro`, `query_only=ON`)으로 대조해 `0700` 보존 폴더에 `unaccepted-records.jsonl`과 `manifest.json`만 작성한다. 활성 세션이 남아 있거나 중앙에서 아직 유효·준비 중인 배정이 포함되면 중단한다.

```bash
rtk proxy python3 -B -m scripts.ops.retain_unaccepted_outbox \
  --database /absolute/path/results-context.sqlite3 \
  --node-id jetson-a \
  --controller-config /absolute/path/controller-read.json \
  --expected-boot-id <controller_boot_id> \
  --output /absolute/path/new-unaccepted-archive
```

2. 로컬 상태 확정(`apply_retention_archive()`)은 보존 묶음의 파일 SHA256과 `.delivery.lock` 배타 잠금·중앙 영수증/담당권을 재대조한 뒤에만 호출한다. 중앙 기저장 건은 `committed`로, 중앙 미저장 옛 세대 건은 원문(`body`·`sha256`·`captures`·`last_error`·`last_attempt`) 변경 없이 `state='held'`(`stored=false` 보존 증적)로 분리해 재전송과 미니PC 승인 사건(`CCTV-Data`) 혼입을 막는다.

## 제어 이력(`control`) 48KiB 상한 방지 및 개별 키 분리

`PartitionedStore`의 `control` 값은 단일 키 48KiB(`49,152` bytes) 제한을 받는다. `prepare`·`activate`·`abort` 전이 또는 유지보수용 `PartitionedStore.compact_control(controller_boot_id)` 호출 시 `control_history_policy.trim_control_assignments()`가 다음 경계를 지킨다.

1. 각 카메라의 `active_id`·`pending_id`, 모든 `active`/`preparing` 배정, 그리고 `result_progress` 직전 정지 대조용 `expected_id`는 항상 `control['state']['assignments']` 안에 고정한다(구형 reader와 동일 `control` 스키마 호환 유지).
2. 인라인 상한(`MAX_INLINE_ASSIGNMENTS=24`, 목표 `32KiB`)을 넘는 오래된 종료(`retired`/`aborted`) 배정은 한 트랜잭션당 최대 32개씩 `/smartpole/owner-partitioned-v1/assignments/<assignment_id>` 개별 키로 원자 저장하며 삭제하지 않는다(`deleted_keys=0`).
3. 분리된 옛 배정의 늦은 `receive`·`consume`·`activate`·`abort` 요청은 `assignments/<assignment_id>`를 조회해 `unknown_assignment` 대신 원래 사유(`not_current_owner` 등)를 보존하며, `archive_owner_history.py`는 `assignments/` 키가 존재할 때 스냅샷 보관 묶음에 함께 내보낸다.

## 기간 정리 (72시간, 2026-11-27 확정)

단절 복구 보장 기간(72시간)이 지난 판정 장부(`results/*`·`requests/*`·`sequences/*`)는 `scripts/ops/prune_owner_history.py`로 세 키를 한 묶음으로 정리한다.

1. **계획 생성(읽기 전용 CLI)**: `archive_owner_history.py`로 보관하고 `CCTV-Owner-Archive` 영수증까지 대조된 스냅샷을 입력으로 받아 삭제 후보 계획 JSON만 만든다. CLI는 etcd 삭제를 수행하지 않는다.
   - 제외 규칙: ① 중앙 수신 후 72시간 미만 ② 활성/준비 배정(`control`), `expected_id`, `sample_id`, `progress/*`(최신 및 승인 포인터), `latest-observation/*` 참조 대상 ③ 원소속 미니PC 저장 확인(`minipc_stored`)이 없는 승인 사건(`decision=accepted`, `kind=event`) ④ 묶음 3키가 완전하게 연결되지 않은 기록.
2. **적용(`apply_plan()`, 내부 함수)**: `compatible_readers=True`와 공유 `automatic-mode` OFF를 강제하며, `cutoff <= now - 72h` 및 현재 `control`/영수증 재조회 대조 후에만 최대 32키 단위로 단일 키 `request_delete_range` CAS 트랜잭션을 실행한다. 경합·변경·응답 불명(`CommitUnknown`) 시 자동 재시도 없이 중단하며 같은 계획 재실행은 멱등이다. `after_chunk` 콜백과 `start_index`/`max_deletes`로 MVCC `compaction` 및 팔로워 우선 순차 `defrag`를 구간별로 끼워 넣을 수 있다.
3. **Jetson 측 72시간 경계 일치**: `sequences/*` 정리 뒤 늦게 도착한 옛 재전송이 중복 승인되지 않도록 `src/services/edge_result_delivery.py`는 촬영 시각 기준 72시간이 지난 미확정(`pending`) 원문을 재발행하지 않고 `retention_cutoff_72h_expired`로 차단한다(단, 중앙에 이미 저장된 200 영수증은 정상 확정한다).

