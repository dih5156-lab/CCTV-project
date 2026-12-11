# 4폴 스마트폴 데이터 보존·정리 정책 기준서 (72/24 · 미니PC B안 · Jetson 세션)

확정일: 2026-11-30 (사용자 승인: 1번 `etcd 24h`, 2번 `PoC 영수증 완료 통일`, 3번 `미니PC B안`, 4번 `Jetson 종료 세션 72h`)

---

## 1. 핵심 원칙 및 용어 구분

| 용어 | 정확한 의미 | 절대 깨지 않는 불변 규칙 |
|---|---|---|
| **72시간 단절 복구 버퍼** | 네트워크 단절 등으로 **아직 원소속 미니PC 저장 영수증이 확인되지 않은(미확정·미전송) 사건**을 Jetson/`etcd`에서 최소 72시간 이상 유실 없이 보존하고 복구 후 재전송하는 기준 | 미전송·미확정 사건은 `72시간`이 지나도 자동 삭제 금지 (중복·유실 0건 우선) |
| **24시간 중앙 안전 보관** | **원소속 미니PC 저장 영수증 확인 + 담당권 참조 종료**가 모두 끝난 사건을 `etcd`에 `24시간` 더 유지한 뒤 정리하는 기준 | 현장 4폴 16채널 기준 `etcd` `8 GiB` 한도 초과(`NOSPACE`) 방지 |
| **PoC 완료 기준 통일** | 외부 관제 서버 연동 전 PoC 기간에는 **일반 사람 검출 · 안전모 · 규칙 판정 사건 모두 원소속 미니PC의 검증된 저장 영수증(`stored`)을 최종 완료**로 인정 | 외부 관제 연동 시 별도 소비 확인 게이트를 추가할 수 있음 |
| **72시간 소크 시험** *(구분)* | 시스템 연속 운전 안정성 검증 기간(데이터 보존 기한과 별개 개념) | 시험 기간과 데이터 보관 기간을 혼용하지 않음 |

---

## 2. 계층별 데이터 6종 보존·정리 기준표

| # | 데이터 계층 / 경로 | 보관 기간 | 자동 정리 도구 & 주기 | 보호·예외 조건 |
|---|---|---|---|---|
| **1** | **중앙 원장 (`etcd`)**<br>Jetson A·B·C (`8 GiB` 한도) | 저장 확인 + 담당 종료 후 **`24시간`** | `scripts/ops/prune_owner_history.py`<br>`scripts/ops/run_etcd_72h_prune.py --retention-hours 24`<br>매일 1회 백업→CAS 삭제→`compact`→순차 `defrag` | 활성/대기 배정(`active`/`pending`/`expected`), `progress`, `latest-observation`, 미니PC 미확인(`minipc_unconfirmed`) 사건은 절대 삭제 금지 |
| **2** | **Jetson 로컬 종료 세션**<br>`~/product-acd-jetson-*` | 전량 영수증 확인된 종료 세션 **`72시간(3일)`** | 현장 패키지 `kit/prune_sessions.py --node <노드> --hours 72 --apply`<br>(systemd `kit/cctv-jetson-prune-sessions@.timer.example` 매일 1회; 저장소 단독 보조 스크립트는 `scripts/ops/prune_jetson_sessions.py`) | ① 실행 중 프로세스(`/proc`)·`service.lock`/`minipc-state/lock` 미점유, ② `cleanup.json`(`local_process_cleanup=true`) 정상 종료 확인, ③ 비봉인 세션의 `minipc-legacy-drained.json` + `node_outbox` 미확정(`state != 'committed'`) `0건` + 모든 승인 사건의 `storage_acks` ID·SHA-256 일치, ④ 최종 데이터·영수증 시각 72시간 경과(최소 24시간 하한), ⑤ `minipc-sealed.json` 봉인 세션 기본 보존 — **1개라도 미충족 시 보존** |
| **3** | **미니PC 사건·첨부 (`CCTV-Data`)**<br>원소속 미니PC SSD (**B안**) | **일반 검출 `14일`**<br>**위험·경고 사건 `90일`** | `~/CCTV-Storage/prune_archive.py`<br>`--normal-days 14 --alert-days 90 --max-disk-percent 80 --owner-archive --archive-days 7 --apply`<br>매일 새벽 `cctv-minipc-prune.timer` | **위험·경고(`alert`) 판정 기준**: 묶음 내 `events.jsonl`에 1건이라도 `fall_detected`, `head`, `helmet_missing`, `no_helmet`, `fight`, `violence`, `fire`, `smoke`, `weapon`, `intrusion`, `zone_entered`, `zone_dwelling`, `crowd_warning` 또는 `severity`=`warning`/`critical`/`high` 또는 규칙 결과(`rule`)가 포함되면 `90일` 보관. 읽기·파싱 불가 묶음도 보수적으로 `90일` 분류 |
| **4** | **미니PC 디스크 안전 상한**<br>(`CCTV-Data` + `CCTV-Owner-Archive`) | 사용률 **`80%` 초과 시**<br>**`75%` 목표**까지 추가 정리 | `prune_archive.py --max-disk-percent 80 --target-disk-percent 75` | 디스크 80% 초과 시 **① `CCTV-Owner-Archive` 오래된 순 → ② `CCTV-Data` 일반 검출(`normal`) 오래된 순**으로 정리. **최근 24시간 묶음**과 **90일 미만 위험·경고(`alert`) 묶음**은 디스크 긴급 정리에서도 보호 |
| **5** | **미니PC `etcd` 백업**<br>`~/CCTV-Owner-Archive` | 저장 영수증 기준 **`7일`** | `prune_archive.py --owner-archive --archive-days 7 --apply` | `CCTV-Data`에 원본이 영속 보관되므로 단기 감사·복구용 7일만 유지 |
| **6** | **미니PC 검색 색인 DB**<br>`archive_index.sqlite` | 원본 배치와 자동 동기화 | `archive_api.py` 10초 주기 백그라운드 색인기 | `prune_archive.py`가 `.receipts/<batch>.json`을 제거하면 다음 10초 주기에서 `events`·`batches` 유령 행을 자동 삭제 |
| **7** | **시스템·Docker 로그**<br>Jetson eMMC & 미니PC | 용량 상한 회전 | `journald` `SystemMaxUse=500M`<br>Docker `json-file` `max-size=10m`, `max-file=3` | 60 GiB eMMC에서 로그 비대화 방지 |

---

## 3. 운영 적용 명령 요약

### 미니PC (`sawwaveminpc1~4` / 테스트 미니PC `.136`)
```bash
# 드라이런 (삭제 없이 계획만 확인)
python3 -B ~/CCTV-Storage/prune_archive.py \
  --normal-days 14 --alert-days 90 --archive-days 7 \
  --max-disk-percent 80 --owner-archive

# 실제 적용 (systemd cctv-minipc-prune.service 기본 실행 명령)
python3 -B ~/CCTV-Storage/prune_archive.py \
  --normal-days 14 --alert-days 90 --archive-days 7 \
  --max-disk-percent 80 --owner-archive --apply
```

### Jetson 4대 로컬 종료 세션 정리 (현장 패키지 `kit/prune_sessions.py`)
```bash
# 드라이런 (삭제 없이 계획만 확인; <패키지경로>는 설치된 ~/hitron-four-pole-jetson-01 등)
python3 -B <패키지경로>/kit/prune_sessions.py \
  --node jetson-a --home "$HOME" --hours 72

# 실제 적용 (systemd kit/cctv-jetson-prune-sessions@.service.example과 동일 도구)
python3 -B <패키지경로>/kit/prune_sessions.py \
  --node jetson-a --home "$HOME" --hours 72 --apply
```

### 중앙 `etcd` 24시간 이력 정리 (`automatic-mode OFF` 정비 창에서 실행)
```bash
python3 -B scripts/ops/run_etcd_72h_prune.py \
  --admin-kit <admin-client> \
  --work-dir <work-dir> \
  --minipc-stored <stored-ids.json> \
  --minipc-config <owner-archive-remote.json> \
  --retention-hours 24 \
  --stage export   # 이후 upload -> apply(--compatible-readers) -> reclaim
```
