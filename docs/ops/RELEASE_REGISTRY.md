# 4폴 현장 배포 버전 등록표 (Release Registry)

현장 4폴(Jetson 4대 · 미니PC 4대 · 카메라 16대)에 배포하는 모든 공식 패키지 버전, Git 커밋, 체크섬(SHA-256), 검증 근거, 롤백 기준을 기록한다. 새 버전을 빌드할 때마다 최상단에 1행을 추가한다.

## 버전 명명 규칙

- **릴리스 ID**: `four-pole-vMAJOR.MINOR.PATCH` (Git annotated tag와 동일)
  - `MAJOR`: `etcd` 키 구조·미니PC 수신 규격 등 비호환 변경
  - `MINOR`: 기능 추가·운영 도구/설정 추가 (같은 `MAJOR` 내 1대씩 롤링 업데이트 가능)
  - `PATCH`: 버그 수정·성능/운영 튜닝
- **장비별 현재 버전 확인 명령**:
  - Jetson: `cat ~/four-pole-current/VERSION.json`
  - 미니PC: `readlink -f ~/CCTV-Console-UI` 및 `cat ~/CCTV-Console-UI/release-manifest.json`

---

## 등록된 릴리스 이력

| 릴리스 버전 | 날짜 | Git 커밋 | Jetson 패키지 (SHA-256) | 미니PC 패키지 (SHA-256) | 주요 변경·검증 요약 | 롤백 기준 |
|---|---|---|---|---|---|---|
| **`four-pole-v1.1.0`** | 2026-11-30 | `da28952` (`codex/jetson-field-package-20261126`) | `hitron-four-pole-jetson-20261130-final.tar.gz`<br>`34551843fb6f1709eb29526470edd58ffdbe7fefc4f368c598cf8749a7e79660` | `minipc-four-pole-20261130.tar.gz` (`four-pole-web-20261130-02`)<br>`54ac4b0f0f16821531267ac80e0701743ec214faa14078892cfcf36aa0ba7783`<br>(`console.tar.gz`: `f8320c58bc10b661bb75478b23eb3827c97ce3807b0dc39f9ca4d73d1c0c5407`) | **Jetson**: `serve.py` 인증 갱신 연속 3회 재시도(일시 etcd 지연 내성), `edge_handoff.py` 감독자 재기동(`boot_replaced`)·동일 노드 자가복구(`allow_restarted_previous`), `auto_pole.py` 재기동 후 `owner_execution_changed` 15초 지속 채널 자동 자가복구.<br>**미니PC**: 현장 단독 관제 모드(`data-standalone-console`), 동적 4폴 카메라 ID 병합, `/summary`·`/storage-health`, 보관 사건 한글 배지·빠른 기간·원본 다운로드·수식 안전 CSV, 실시간 위험 상단 배너+WebAudio 알림음, 라이브 1/4분할·전체화면, `최근 보고` 배지·위험구역 모델 그리기 토글·4카메라 ON 버그·담당 상태 1줄 간결화·실측 프레임 간격/가동 시간·FPS 차트 4대 표시.<br>**검증**: Python `193 passed`(evacuation/handoff/auto-handoff/ACD)+`11 passed`(node_status)+`57 passed`(미니PC), JS `29 passed`, Ruff `0`, 4폴 `verify.py` PASS, `.136` 실반영 확인. | 미니PC: `four-pole-web-20261130-01` / `20261127-01`<br>Jetson: 직전 `product-owner-reader-<node>-v1.bak-*` |
| **`four-pole-v1.0.0`** | 2026-11-27 | `3c7d0d4` (`codex/jetson-field-package-20261126`) | `hitron-four-pole-jetson-20261127-final.tar.gz`<br>`bcb02ff6c01f0908e6a7e18c20e7a2b295fa34c9f735c79961f89322aba846b0` | `minipc-four-pole-20261127.tar.gz` (`four-pole-web-20261127-02`)<br>`91f7931bb51803b1c5c0a4daa95a86dc9f7a4ea3ed0e18375916151dc104be6e` | 16ch 자동판단, SQLite WAL, 비동기 DDS 영수증, 사람 pose+object 중복 병합, etcd 축약 관측 혼합읽기, 72h 재전송 차단·64세션 해소, 72h etcd 청크 정리(compaction 안정화 대기), 미니PC 30초 백그라운드 색인기, 선택형 관제PC CIDR 자동 운영인증(`ARCHIVE_OPERATOR_AUTO_CIDRS`+확인 창), 보존 타이머 예시, CI/Release 워크플로우.<br>**검증**: Python `1,161 passed`, JS `34 passed`, Ruff `0`, 4폴 격리 `verify.py` PASS, `.136` HTTPS 실반영 `200`(1~2s), 72h 주말 관측 가동 중. | 미니PC: `four-pole-web-20261126-02`<br>Jetson: 직전 `product-owner-reader-<node>-v1.bak-*` *(단 `compact_observations` ON 후에는 혼합읽기 미지원 구버전 롤백 금지)* |

### 공통 현장 설정 도구

| 도구 패키지 | 버전 | 포함 파일 | 비고 |
|---|---|---|---|
| `hitron-four-pole-site.tar.gz` | `v1.0.0` (2026-11-25) | `configure_site.py`, `site.example.json`, `SITE_SETUP.ko.md` | A/B/C/D `~/poc-setup/hitron-20261126/` 사전 배치 완료 |

---

## 장비별 실배포 현황 추적표 (현장 투입 시 갱신)

| 장비 | 역할 | 현재 적용 버전 | 적용 일시 | 비고 |
|---|---|---|---|---|
| `jetson-a` (`.147`) | Pole A + etcd 멤버 1 | `v1.0.0` 스테이징 완료 | 현장 전환 대기 | 1~5번 핵심 패치 실운영 중, 72h 차단/64세션 2파일 스테이징 |
| `jetson-b` (`.191`) | Pole B + etcd 멤버 2 | `v1.0.0` 스테이징 완료 | 현장 전환 대기 | 반출 전 `sudo docker image prune -f` 권장 |
| `jetson-c` (`.121`) | Pole C + etcd 멤버 3 | `v1.0.0` 스테이징 완료 | 현장 전환 대기 | WAL 6분 3ch 재검증 0% 만료 통과 |
| `jetson-d` (`.119`) | Pole D (etcd 클라이언트) | `v1.0.0` 스테이징 완료 | 현장 전환 대기 | — |
| `minipc-a` (`.136`) | Pole A 저장·관제 | **`four-pole-web-20261130-02` (`v1.1.0`)** | 2026-11-30 | 실반영·UI 6건 개선·실측 프레임 간격/가동 시간 확인 (롤백: `20261130-01` / `20261127-01`) |
| `minipc-b` | Pole B 저장·관제 | 미설치 | 현장/사전 설치 대기 | `minipc-four-pole-20261130.tar.gz` 적용 예정 |
| `minipc-c` | Pole C 저장·관제 | 미설치 | 현장/사전 설치 대기 | `minipc-four-pole-20261130.tar.gz` 적용 예정 |
| `minipc-d` | Pole D 저장·관제 | 미설치 | 현장/사전 설치 대기 | `minipc-four-pole-20261130.tar.gz` 적용 예정 |
