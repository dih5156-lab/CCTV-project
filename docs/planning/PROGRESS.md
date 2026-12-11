# 개발 진행 기록

## 2026-12-11 · `fps9`·`fps10` 출고 통합 및 USB 재검증

- `fps9`(`1146a5ab`)에는 유동 보드 식별·라이브/자동 복귀 보강·헬멧 중복 제거·보관함 최적화·다중 계정 센서 MQTT를 통합했다. `SHA256SUMS.txt`의 SHA-256은 `911186dc49b639dce077cf5ae8718816d7da0c2f005130a9844c2ba844811ce5`다. [fps9 설치 가이드](../ops/FIELD_DEPLOYMENT_GUIDE_20261210_FPS9.ko.md)
- `codex/release-four-pole-20261210`에서 `ced27337..a1d95560` 센서 인계 5커밋(11파일)을 fast-forward했다. `fps10`은 센서 수신 카드·필터·진단, 개요 추이 차트, 로컬 enc MQTT 설치 옵션을 반영했다. Jetson은 `fps9` 아카이브(`51d6ced96ca5ff4ce3cc3ea4a01fa61d31ad2d47a8b44cb35cbfc226c423eb02`)를 그대로 사용한다.
- USB의 통합 README를 확인했고 `poc-release-20261211-fps10-candidate`(`SHA256SUMS.txt` SHA-256 `ed964e1fcaa96c6f8471278e7d58d9e39d45518a4253ab779450a74f28988ae9`), `minipc-offline-docker-enc-20261211`, `jetson-offline-onnx-backup-20261211`을 모두 `sha256sum --check --strict`로 재확인했다. USB·운영 서비스 변경 없음. 비공개 enc 산출물과 `dist/`는 Git에 포함하지 않는다.
- 출고 worktree에서 JS 콘솔 관련 테스트 7종, 전체 Ruff 검사, 민감 기본값 검사, `deploy/jetson-acd/SHA256SUMS` 검증을 통과했다. 첫 전체 pre-push에서 테스트 임시 디스크의 2GiB 여유 조건과 모의 MQTT PUBACK 관측 순서 문제가 확인됐다. 임시 경로를 여유가 있는 작업 디스크로 옮기고 제품 코드 변경 없이 테스트에서 브로커 종료를 기다린 뒤, 보관함·센서·MQTT 큐 69건을 재검증했다.
- enc 스냅샷의 무결성은 확인했다. 현장 센서 목록과 스냅샷 등록 내역의 일치 여부는 미확인이다. 누락 장비가 있을 때만 온라인에서 등록·동기화하고 새 스냅샷을 검증한다. 랩과 현장 실장비에 대한 새 설치·재기동은 하지 않았다.

## 2026-12-09 · `fps8` 4폴 전역 위험구역·인파감시 AI 연동 완성 및 4채널 96/96 + 1,602건 1회 저장 합격

- 전용 worktree(`.worktrees/four-pole-zones-20261209`, 브랜치 `codex/four-pole-zones-20261209`)에서 미니PC 단독 `카메라·구역` UI부터 제어기 etcd 단일키(`/smartpole/owner-partitioned-v1/zones-config` 5회 CAS), Jetson `edge_node_agent` 2초 동기화(페일오버 새 세션 자동 재적용·구버전 B·D `404` 안전), `edge_service`→`processor_metrics`→`DeepStreamProcessor` 실시간 메모리 적용까지 4폴 전역 위험구역·인파감시 AI 연동을 완성했다.
- 실장비 1차 시험(`trial08.py`)에서 `process_batch_frames`가 pose·helmet·object_meta 이벤트 그룹마다 `ZoneManager.check_zones`를 중복 호출해 유령 출입 폭주와 빈 `zone_counts`가 생기는 버그를 포착했다. `_tensor_meta_buffer_probe`에 프레임당 단일 패스 평가(`_prepare_frame_with_zones` / `skip_zones=True` / `_finish_frame_with_zones`)를 적용하고 `ZoneManager`의 빈 경로 방어·`CROWD_COUNT` `object_id` 중복 제거·`get_crowd_counts()`를 보완해 원인을 해소했다.
- `ruff` 0건, Python 회귀(`test_four_pole_zones.py` 8건 + `test_deepstream_processor.py` 190건 + `test_zone_detection.py` 38건 + `archive_api`/`edge_ownership`/`edge_orchestrator`/`live_detections`/`sensor_readings`/`field_setup`/`field_minipc_console_upgrade` 전량), Node.js 회귀 40건을 통과했다.
- `build_field_release.py --fps8-candidate`로 `dist/poc-release-20261209-fps8-candidate`를 독립 2회 빌드해 `SHA256SUMS.txt`(21파일) **`57aed1189f5810c6139bc2f618334344f9e7287a5a8daa8befd0369d33c4a4ba`** 바이트 일치를 확인했다(Jetson `field-authority-drain-20261209-fps8.tar.gz` `3a7d282ba8af`·Python 243파일 `54029588f3a3` Python 3.8 AST 통과, MiniPC `minipc-four-pole-poc-20261209-field.tar.gz` `48b9440b786b`·`four-pole-web-20261209-fps8` 41파일). 4폴 오프라인 설치 리허설(`rehearse_fps8.py`)에서 4 Jetson `POLICY_OK`·11 systemd 유닛·`ptz_rotation: 0`, 4 MiniPC `POC_MINIPC_READY`·`default_hd_with_lite_toggle: true`를 통과했다.
- 시험 미니PC `.136`에 `four-pole-web-20261209-fps8`를 원자적 적용(롤백 `fps7` 보존)하고 실물 Firefox에서 7개 단독 탭(`개요·라이브·보관 사건·센서 수신 로그·카메라·구역·시스템·설정`), `1920×1080` 구역 폴리곤 그리기·인파 임계치 저장, 탭 이탈 시 `#zone-frame` 해제 및 1080p 라이브 위 구역 폴리곤·인파 배지·AI 박스 우선순위 오버레이를 스크린샷으로 검증했다.
- 단일 Jetson A(30W) 격리 설치(`fix8r2`, 243/243 `54029588f3a3`, `POLICY_OK`)에서 `camera_100`·`camera_200` 실시간 `ZoneManager`(위험구역 + 인파 임계치 1)가 동작하는 4채널 정방향(`DS_ROTATE_180_CAMERAS=""`) 240초 시험(`a-maintenance10-20261209-fps8r3`)을 통과했다. **96/96구간 전부 6 FPS 이상(최저 6.499 FPS)**, 평균/최저는 100번 `9.991/9.598`, 101번 `9.995/9.597`, 102번 `10.000/9.991`, 200번 `9.771/6.499` FPS이며 앱 드롭·스트림 리셋 각 0건이었다. 구역/인파 사건을 포함한 유효 사건 **1,602/1,602건**(249+128+158+1,067) 전량이 미니PC 격리 경로에 정확히 1회 저장됐고(`missing=0, extra=0, pending=0, bad_receipts=0`), 실시간 `zone_counts`가 100번 `94/95`(최대 1명)·200번 `91/95`(최대 3명)으로 출력되며 `zone_entered`·`zone_dwelling`·`zone_exited`·`crowd_warning` 송신이 정상 확인됐다. 시험 후 운영 A는 `Result=success`·`FreezerState=running`·`pre/frozen/restored` 체크포인트(`pending=0`)로 자동 원복됐다. 남은 작업: 랩 Jetson C→A 실운영 `fps8` 승격(패키지 스테이징 완료) 후 라이브 클러스터 연동 확인, 새 물리 USB 복사·재읽기 체크섬 확정, 현장 B·D 재접속 확인. [fps8 해시](../../../../tmp_test_dirs/fps-release-20261209-JsiBFlSE/fps8-id.json) · [fps8 4채널 실측](../../../../tmp_test_dirs/fps-release-20261209-JsiBFlSE/fps8-trial-results.json) · [4폴 리허설](../../../../tmp_test_dirs/fps-release-20261209-JsiBFlSE/fps8-smoke-full.json)

## 2026-12-09 · 브랜치 구분 확정(`v2026.12.09-fps6`) 및 `fps7` 미니PC 단독 센서 수신·TLV 파서 재활용·MQTT 브리지 완료

- 출고 배포선과 구형 작업선을 비파괴로 분리·고정했다. `codex/ng-live-recovery-20261204`의 `fps6` 확정본 52파일을 커밋(`d4dd558d`)하고 **배포 브랜치 `codex/release-four-pole-20261209`** · 태그 **`v2026.12.09-fps6`** 를 생성했으며, 구형 기준선은 **`legacy/pre-20261209-main`** (`origin/main`)·**`legacy/260907-260911-base`** (`74d68737`)로 표식하고 원본 작업 폴더 미커밋 192건을 그대로 보존했다.
- 배포 브랜치에서 전용 worktree(`.worktrees/minipc-sensor-mqtt-20261209`, 브랜치 `codex/minipc-sensor-mqtt-20261209`)를 분기해 미니PC 단독 센서 수신을 구현했다. 기존 `parser-python/tlv/`(v0/v1 LwM2M TLV 디코더 4파일)를 바이트 동일 재활용하고(`deploy/minipc-storage/tlv/`), 표준 라이브러리 전용 로컬 저장·분류·조회 모듈(`sensor_readings.py`), `archive_api.py` `GET/POST /api/v1/sensor-readings`, 무의존 MQTT v3.1.1 구독 브리지(`sensor_mqtt_bridge.py` + `cctv-minipc-sensor-mqtt.service` + `sensor-mqtt.env.example`), 단독 모드 `센서 수신 로그` 탭(`public-demo.html`, `edge-console.mjs`)을 추가했다.
- `ruff`, Python 회귀 76건(신규 `test_minipc_sensor_readings.py` — `tlv/` 바이트 일치·JSON/Raw Base64 TLV 파싱·필터·로컬 모의 MQTT v3.1.1 QoS1 PUBACK E2E·번들 검증 포함), JS 회귀 24건을 통과했다.
- `build_field_release.py --fps7-candidate`로 검증된 Jetson `fps5` 아카이브(`64bc2fd88710cf6b21b56fa35c9002c04e3a0d3712d14e24bf3dc72663d4642e`)를 바이트 그대로 유지한 채 미니PC 웹(`four-pole-web-20261209-fps7`, 39파일, `578da1dce3e6d6d223e5ed2545bd91c0eb3c3ea3b5add6ff8712b5b558cdaef9`)만 갱신한 `dist/poc-release-20261209-fps7-candidate`를 독립 2회 빌드해 `SHA256SUMS.txt` `6ab1af8840e23a6958e961f8d81f1e73d1c592bcd2a74a78b7b4fa8325cbd54f` 일치를 확인했다.
- 시험 미니PC `.136`에 `four-pole-web-20261209-fps7`와 `cctv-minipc-sensor-mqtt.service`를 적용하고 실물 Firefox에서 6개 단독 탭(`개요·라이브·보관 사건·센서 수신 로그·시스템·설정`) 노출, Raw Base64 TLV(`t34954` 온도 21°C·습도 80%) 자동 파싱 및 UI 시연 입력 저장·표시를 스크린샷까지 확인했다. [fps7 해시](../../../../tmp_test_dirs/fps-release-20261209-JsiBFlSE/fps7-id.json)

## 2026-12-09 · `fps6` 단독 관제 CSS 보정·랩 Jetson C/A 실운영 승격·실시간 AI 박스 시각 검증 완료

- 시험 미니PC `.136` 단독 모드 전환 직후 확인된 웹 레이아웃 깨짐의 원인이 `deploy/minipc-storage/public-demo.html` 내 `[data-edge-gateway="enabled"]` 전용 CSS 5건(`#tab-overview`·`#tab-settings` 숨김, `#tab-live .monitoring-layout` 1열 밀림, `[data-live-login]`·`[data-node-login]` 중복 노출, 사이드바 활성 메뉴 `order: -1` 상단 점프)에서 `[data-standalone-console="enabled"]`가 누락된 것임을 확인·수정했다. 구버전 제어기 혼합 시 `live-console.mjs` `/api/v1/live/detections` 폴링 3초 백오프와 회귀 테스트(`test_standalone_console_css_rules_match_unified_layout`)를 추가해 `ruff`, Python 72건, JS 24건 통과를 확인했다.
- `build_field_release.py --fps6-candidate`로 검증된 `fps5` Jetson 패키지(`field-authority-drain-20261209-fps5.tar.gz`, `64bc2fd88710cf6b21b56fa35c9002c04e3a0d3712d14e24bf3dc72663d4642e`)를 바이트 그대로 유지한 채 미니PC 웹(`four-pole-web-20261209-fps6`, `8e2be0768a13eb60220d729b42022ad3688947c333ab6484a039e9c46cdefffe`)만 갱신한 `dist/poc-release-20261209-fps6-candidate`를 독립 2회 빌드해 `SHA256SUMS.txt` `7b4ba06becb8d89648303ea1e51eae1d59c27fff96f1119ae066119e37b3306b` 일치를 확인했다.
- 랩 Jetson C(`.121`)·A(`.147`) 실운영을 `fps5`로 승격하고 `cctv-jetson-prune-sessions@*.timer` 설치 및 `DS_ROTATE_180_CAMERAS=""` 정방향 적용을 마쳤다. A 재기동 중 C로 4채널 자동 대피 후 A 복구와 함께 `camera_100`이 A(`9.99 FPS`)로 자동 복귀했고(`101/102/200` C `9.60~10.12 FPS`), 양 노드 `auto_pole` 정상(이전 `previous_execution_not_stopped` 해소)을 확인했다.
- 미니PC `.136` `~/CCTV-Console-UI`를 `four-pole-web-20261209-fps6`로 원자적 전환하고 실물 Firefox 5개 탭(개요·라이브·시스템·설정·보관 사건) + 확대창 스크린샷을 직접 검수해 레이아웃 정상화와 4채널 1080p WebRTC 위 실시간 `사람`/`미착용` 탐지 박스 오버레이를 확인했다. Jetson A 과거 `product-acd-jetson-a-*` 누적은 미완료 실패 부팅 디렉터리 13,098건(DB 없음)과 30일 전 봉인 보관 28건(~15GB)으로 파악됐다. 남은 작업: 새 물리 USB 확보 후 `fps6` 복사·직접 재읽기 체크섬 검증 및 현장 B·D 재접속 확인. [fps6 해시](../../../../tmp_test_dirs/fps-release-20261209-JsiBFlSE/fps6-id.json)

## 2026-12-09 · `fps5` 실시간 1080p 객체감시 오버레이·보관함 지연 해소·미니PC 단독 모드·4채널 96/96 재통과

- 5개 기능 영역(라이브 객체감시·오케스트레이션·데이터관리·미니PC·센서) 실장비 전수 점검을 완료하고, 사용자 확정 방향에 따라 1080p WebRTC 위 실시간 AI 탐지 박스·한글 라벨 `<canvas>` 오버레이(ON/OFF 토글, GPU/JPEG/디스크 부하 0, 구버전 B·D `404` 하위호환)와 미니PC 보관함·프록시 개선을 구현했다(`src/core/deepstream_processor.py`, `src/services/processor_metrics.py`, `src/services/edge_service.py`, `src/services/edge_node_agent.py`, `src/services/edge_controller_api.py`, `deploy/minipc-storage/archive_api.py`, `tls_reverse_proxy.py`, `live-console.mjs`, `public-demo.html`, `console-design.css`).
- 미니PC 보관함 조회의 6.5~8.9초 동기 `stat()` 지연을 백그라운드 색인 기본 주기 `15초`·신선도 창 정합화로 해소하고 30일 보관 수용을 위해 `MAX_INDEX_ENTRIES`를 `300000`으로 상향했다. `tls_reverse_proxy.py`의 정상 클라이언트 단절(`ssl.SSLError`/`BrokenPipeError`) 트레이스백을 억제했다.
- `fps5` 후보(`dist/poc-release-20261209-fps5-candidate`)를 독립 경로 두 곳에서 조립해 `SHA256SUMS.txt` `4b4326e54623e0b6da14dd57905e6e25582d43be0a0930169d5ee40b478e1889`(Jetson `64bc2fd88710`, MiniPC `d19b6408fef2`, 공통 Python 243파일 `d174231454d6`, 웹 릴리스 `four-pole-web-20261209-fps5`) 바이트 일치를 확인했다. `ruff`, Python 회귀 363건(신규 `test_live_detections_pipeline.py` 포함), JS 회귀 24건, 4폴 오프라인 설치 리허설(`rehearse_fps5.py --with-offline-ros`, 4 Jetson·4 MiniPC 모두 `POLICY_OK`/`POC_MINIPC_READY`/`ptz_rotation: 0`)을 통과했다.
- 시험 미니PC `.136`에 `four-pole-web-20261209-fps5`를 원자적 적용하고 개발 게이트웨이(`.176:7000`)를 해제해 현장 단독 모드로 통일했으며 `live-config.json` CA 경로를 `CCTV-Console-Secrets/controller-ca.crt`로 정돈했다. 실측 결과 `view=incidents` **6.99s → 0.76s**, `history=1` **6.54s → 1.39s**, 강제 TLS 단절 트레이스백 0건, 실물 Firefox(`MINIPC_FPS5_STANDALONE_VERIFIED`)에서 단독 탭 5종·4채널 1920×1080 무회전·`객체감시 ON/OFF` 토글 및 4카드/확대창 `<canvas>`를 확인했다.
- 단일 Jetson A(30W) 격리 설치(`fix5`, 243/243, `POLICY_OK`)에서 정방향 4채널(100·101·102·200, `DS_ROTATE_180_CAMERAS=""`) 240초 시험을 수행했다. **96/96구간 전부 6 FPS 이상(최저 9.90 FPS)**, 평균/최저는 100번 `10.00/9.90`, 101번 `9.99/9.90`, 102번 `10.00/9.99`, 200번 `10.00/9.99` FPS이며 앱 드롭·스트림 리셋 각 0건이었다. 유효 사건 **582/582건**(74+128+157+223) 전량이 미니PC 격리 경로에 정확히 한 번 저장됐고(`missing=0, extra=0, pending=0, bad_receipts=0`), 4채널 전체에서 실시간 `/detections` 정규화 박스가 정상 출력됐다(100번 40/96·101번 61/96·102번 72/96·200번 91/96). 시험 후 운영 A는 동일 PID(`1663674`)·`FreezerState=running`·경계 영수증 14/14건(`restored_ack_verified=true`)으로 자동 원복됐다. 남은 작업: 랩 Jetson C→A 실운영 `fps5` 승격 + 세션 정리 타이머 설치(구 세션 정리) + `camera_100` C→A 복귀, 새 물리 USB 기록·재읽기 검증. [fps5 4채널 실측](../../../../tmp_test_dirs/fps-release-20261209-JsiBFlSE/fps5-trial-results.json)

## 2026-12-09 · `fps4` 4채널 96/96 통과·PTZ 무회전·1080p 라이브 개선

- 원인 계측에서 `fps2`의 200번 5.50 FPS 저하가 `VideoEventIngest._lock` 보유 중 송신함 쓰기 대기와 `video-ingest.sqlite3`의 `DELETE+EXTRA` 재연결·3커밋/사건 I/O 경합임을 확인했다. 감독 세션 원본 접수 DB에 영속 `WAL+FULL` 연결과 단일 로컬 제출 커밋을 적용하고(`src/event_ingest_store.py`), 정규화·송신함 적재 구간을 영상 스레드 잠금에서 분리하며 종료 시 WAL 체크포인트까지 마감했다(`src/core/video_event_ingest.py`).
- 사용자 지시에 따라 프로그램상 PTZ 180도 회전을 전면 제거하고 라이브 화질을 개선했다. `deploy/jetson-acd/prepare_runtime.py`가 시험실 템플릿의 `DS_ROTATE_180_CAMERAS`를 현장 폴로 전파하지 않도록 항상 비웠고, 설치 안내서 예시의 `rotate_180`을 `[]`로 변경했다. 관제 웹(`live-console.mjs`, `public-demo.html`)은 기본 4분할·확대 모두 1080p 고화질로 재생하고 저사양 로컬 미니PC용 `고화질`/`경량` 전환을 제공한다.
- `fps4` 후보(`dist/poc-release-20261209-fps4-candidate`)를 독립 경로 두 곳에서 조립해 명세 SHA-256 `661602f9467d4951e9ea7552c3456db059f7f7fc4ffc8e83087ea7faba501de2`(Jetson `a22f42910ea6`, MiniPC `b56e483b94b9`, 공통 Python 243파일 `d2dbb07197b2`) 일치를 확인했다. `ruff`, Python 회귀 341건, JS 회귀 22건, 4폴 오프라인 설치 리허설(`rehearse_fps4.py --with-offline-ros`, 4 Jetson·4 MiniPC 모두 `ptz_rotation: 0`)을 통과했다.
- 시험 미니PC `.136`에 `fps4` 웹 콘솔(`four-pole-web-20261209-field`)과 4채널 1080p 주 스트림·무회전(`CCTV_VIEW_ROTATE_180_CAMERAS=""`)·320×240 제거를 적용했다. 실물 브라우저 검증에서 기본 4분할·PTZ 확대 모두 4채널 `1920×1080`·`rotation: none`·음성 0트랙, `경량` 전환 10초 측정 RTP 손실 0을 확인했다.
- 단일 Jetson A(30W) 격리 설치(`fix4`, 243/243, `POLICY_OK`)에서 정방향 4채널(100·101·102·200, `DS_ROTATE_180_CAMERAS=""`) 240초 시험을 수행했다. **96/96구간 전부 6 FPS 이상(최저 9.09 FPS)**, 평균/최저는 100번 `10.00/9.89`, 101번 `10.00/9.90`, 102번 `10.00/9.99`, 200번 `10.00/9.09` FPS이며 앱 드롭·스트림 리셋 각 0건이었다. 유효 사건 **588/588건**(75+129+158+226) 전량이 미니PC 격리 경로에 정확히 한 번 저장됐고 누락·중복·대기·불량 영수증은 모두 0건이었다. 시험 후 운영 A는 동일 PID(`1663674`)·`FreezerState=running`·자동 모드 `ON`(rev `413058`)으로 자동 복원됐고 경계 영수증 13/13건과 추론 재개(101/102/200번 +22/+26/+20프레임)를 확인했다. 물리 USB 기록 및 재읽기 체크섬 검증은 대상 USB 연결 확인 후 진행한다. [4채널 결과·영수증](../../../../tmp_test_dirs/fps-release-20261209-JsiBFlSE/fps4-trial-results.json) · [4폴 리허설](../../../../tmp_test_dirs/fps-release-20261209-JsiBFlSE/fps4-smoke-full.json)

## 2026-12-09 · Jetson A 4채널 추론과 종료 시 사건 보존

- A 한 대에서 30W, 같은 자세·헬멧 엔진, 같은 4개 재생 입력으로 240초씩 측정했다. 기준판은 10초 구간 90/96개가 6 FPS 이상이었다. 접수 쓰기 감소판은 96/96개였고 101번의 정상 종료 시점에 원본 두 건이 송신함에 들어가지 않아 575건 중 573건이 저장됐다. [기준판·쓰기 감소판](../../../../tmp_test_dirs/fps-release-20261209-JsiBFlSE/trial-results.json)
- 종료 보정판은 입력을 닫은 후 대기 원본을 기존 사건 ID로 처리한다. 101번 원장 사본에서 두 건을 복구하고 반복 처리의 중복이 없음을 확인했다. 회귀시험 172건 및 4폴 격리 설치를 통과했다. 두 번 빌드한 후보의 배포 목록 SHA-256은 `b27686b04fbe`로 일치한다. [파일 변경·해시](../../../../tmp_test_dirs/fps-release-20261209-JsiBFlSE/shutdown-id.json) · [격리 설치](../../../../tmp_test_dirs/fps-release-20261209-JsiBFlSE/shutdown-smoke-full.json)
- 이 판으로 시험한 사건 583건 모두 시험 미니PC의 격리 수신 경로에 정확히 한 번 저장됐다. 100·101·102·200번의 10초 최저 추론은 7.50·8.40·7.20·5.50 FPS로 95/96구간이 통과했다. 앱 드롭·스트림 리셋은 모두 0건이다. 200번 미달 9.996초 동안 eMMC가 7.024초 동작했다. 같은 구간의 보정된 재생 파일에는 패킷 300개가 있었고 표시 시각 간격은 최대 33.334ms였다. 장치 통계만으로 프로세스별 대기 원인은 판정할 수 없다. 다음 시험은 송신·원본 보존을 켠 상태에서 사건 접수와 송신함 동기 쓰기 대기를 구간별로 대조한다. [미니PC 영수증·측정](../../../../tmp_test_dirs/fps-release-20261209-JsiBFlSE/shutdown-trial-results.json) · [구간별 장치 통계](../../../../tmp_test_dirs/fps-release-20261209-JsiBFlSE/shipment-window-detail.json)
- A는 기존 담당·세션·PID와 자동 모드(`ON`, revision 407200)를 복원했다. 101·102·200번 추론이 각각 28·21·21프레임 증가했고 운영 경계 사건 15건을 원본·영수증과 대조했다. USB 최종 배포는 96/96구간과 원소속 미니PC 저장이 같은 후보에서 통과할 때까지 보류한다. [운영 복원](../../../../tmp_test_dirs/a-maintenance3-20261209-atsxnrTk/a-restored.json) · [경계 사건 대조](../../../../tmp_test_dirs/a-maintenance3-20261209-atsxnrTk/checked-restored.json)

- 13:22~13:23 복원된 기존 A의 3채널을 중단 없이 250ms 간격으로 관측했다. 한 10초 구간에 101번 3.90, 102번 4.20, 200번 9.99 FPS였고 eMMC는 7.58초 동작했다. 메타데이터 스레드가 차단된 표본은 채널별 8·12·9개(각 40개 중)로 파일시스템 저널 커밋과 저장 I/O 대기 지점을 확인했다. 4채널 후보의 과거 미달 구간에서 각 DB 쓰기에 걸린 시간은 계측되지 않았다. [운영 복원 후 프로세스별 관측](../../../../tmp_test_dirs/fps-release-20261209-JsiBFlSE/post-restore-io.json)

## 2026-12-09 · 4채널 FPS 시험본 조립과 실장비 준비

- 기존 부팅 수정 후보에서 사건 접수·저장 모듈 두 개를 교체했다. 같은 입력에서 두 번 만든 배포 목록 SHA는 `c07d4148bc06`으로 일치했다. 회귀시험 160건, 네 폴별 격리 설치와 서비스 유닛 11개 검증을 통과했다. A의 별도 폴더에 두 판을 설치해 각각 실행 파일 243개와 정책을 확인했다. [후보 설치 결과](../../../../tmp_test_dirs/fps-release-20261209-JsiBFlSE/smoke-full.json)
- 단일 A에서 30W·동일 엔진·동일 입력으로 기존판과 수정판의 240초 최저 추론 FPS 및 미니PC 원본 보존을 확인한 뒤 USB 배포 여부를 정한다. 두 판의 운영 반영은 대기 중이다.
- 첫 실물 시험은 준비 구간에서 미니PC의 동시 저장 잠금(EAGAIN)을 시험 도구가 처리하지 못해 중단했다. 같은 PID와 세션에서 101·102·200번 추론이 각각 27·26·27프레임 증가하고 자동 판단이 복원됐다. 정비 경계의 사건 12건을 실물 미니PC 원본·영수증과 대조했다. [첫 시험 복구 증거](../../../../tmp_test_dirs/a-maintenance-20261209-gKV6b5e7/checked-restored.json)

## 2026-12-09 · 모델 기준과 추론의 저장장치 대기

- A·C에서 자세·헬멧 빌드 입력 ONNX가 각각 일치하고 생성된 엔진 SHA가 실제 로드 파일과 일치했다. D는 보관한 빌드·실행 기록으로 확인했다. B의 입력과 출력을 연결하는 빌드 영수증은 재접속 후 확인한다.
- A의 원본 102번이 29.58 FPS인 같은 구간에 1차 추론은 3.30 FPS였다. eMMC·ext4 커밋에 세 채널의 메타데이터 처리 스레드가 함께 대기하는 현상을 관측했다. 감독자 로컬 제출에 필요했던 두 상태 커밋을 한 번으로 합쳤다. 4채널 사건 40건 격리 시험에서 원본 접수 DB 커밋 160→120회, 원본·송신 대기 각 40건을 확인했다. 실장비 수정판의 다인 장면 4채널 성능과 미니PC 저장 검증은 대기다. [빌드 근거·전후 시험](../../../../tmp_test_dirs/model-fps-20261209-ewz7y32G/README.md)

## 2026-12-09 · 개발 장비 경로 차단 시 관제·장애 인계

- 시험 미니PC에서 출고 웹을 별도 루프백 네임스페이스에 기동했다. 개발망 두 주소에 대한 커널 연결 시도가 모두 실패한 상태에서 실카메라 4분할이 약 10초간 19.3·22.5·21.7·15.0 FPS로 표시됐다. 기존 MediaMTX의 카메라 직결 소켓·출고 바이너리 해시와 Firefox의 실제 수신 상대를 대조했다. 운영 서비스는 유지했다. [실측](../../../../tmp_test_dirs/development-disconnected-20261209-IGjWuwTC/README.md)
- 네 폴의 격리 웹/API, 합성 영상 20개 경로·브라우저 16화면, A/B/C/D 각각의 대피·원복을 확인했다. 유효 사건 192건 모두 원소속 1회 저장, 퇴역 뒤 늦은 32건 게시 0건. 주 제어기 장애 시 대체 조회와 전체 장애 시 기존 보관함 열람을 확인했다. 물리 AP 장애시간과 실제 근무자 인수는 미확정이다. [운영자 대조표](../handover/FIELD_UAT_CHECKLIST.md#개발-장비-없이-4폴-관제-인수)
- 시험망 A·C 분산 운영의 102번이 최초 10초 구간에 5.90 FPS였다. 60초 재측정에서 같은 10초 구간에 A의 101번 5.50·102번 5.19 FPS가 관측되어 지속 6 FPS 판정은 보류다. 네 카메라에서 최근 사건의 수신 영수증·원문 파일 해시가 일치했다. [추론 카운터](../../../../tmp_test_dirs/development-disconnected-20261209-IGjWuwTC/live-inference.json)

## 2026-12-09 · 현장 관제의 개발 게이트웨이 의존과 부팅 복구 수정

- 10:00경 시험 미니PC의 실제 HTTPS 관제는 카메라 100·101·102·200의 RTSP TCP를 직접 수신했다. PTZ 확대·격자 원본은 모두 200번이었다. 주 제어기 A와 세 대체 제어기는 설정대로였고, 별도의 운영 게이트웨이는 활성 상태로 개발 Jetson `.176:7000`을 가리켰다. A·C의 18443은 응답했고 7000은 연결 거절이었다. 시험 장비에서 서비스 전환은 수행하지 않았다. [실측](../../../../tmp_test_dirs/field-boot-fix-20261209-WjFbiNCg/minipc-web-paths.json)
- [12/9 출고 후보](../../../../dist/poc-release-20261209-bootfix-candidate/README.md) 명세 SHA-256은 `353343efa813347b2c4545f91d121f42058748e7a0d1abc208d60faf060941c2`다. 별도로 조립한 두 폴더 전체가 일치했다. 현장 설치기는 재설치 시 개발 게이트웨이를 해제하고 채널별 상세·격자 입력을 대장과 대조한다. 기존 제어기 설정이 있으면 현장 자격을 요구하고 실험실 채널 목록과 충돌하면 기존 원본을 보존한다. 네 설치 홈의 관제 HTML, 영상 16개·PTZ 격자 4개·제어기 기본/대체 경로를 확인했다. [4폴 관제](../../../../tmp_test_dirs/field-boot-fix-20261209-WjFbiNCg/four-pole-web.json) · [기존 웹 교체·원복](../../../../tmp_test_dirs/field-boot-fix-20261209-WjFbiNCg/mini-upgrade.json)
- 기존 etcd 멤버와 데이터 복구, 제어기 인증 시 생존 멤버 조회, 폴별 기동 유닛·최초 담당 배정·미니PC SSH 신뢰 대조를 반영했다. 4폴 설치 실행, Jetson별 Python 243개·유닛 총 11개, 오프라인 ROS 자격 생성, Python 회귀 178건·웹 시험 4파일 통과. 포트 6개를 분리한 실제 etcd 3멤버에서 정족수와 기존 ID·DB 재사용을 확인했다. 제한 계정 바인딩 3회 중 첫 조회는 실패했고 이후 두 회는 통과했다. 첫 실패 원인은 미확정이다. [설치](../../../../tmp_test_dirs/field-boot-fix-20261209-WjFbiNCg/smoke-full.json) · [3멤버 시험](../../../../tmp_test_dirs/field-boot-fix-20261209-WjFbiNCg/etcd-quorum.json) · [바인딩](../../../../tmp_test_dirs/field-boot-fix-20261209-WjFbiNCg/read-only-binding.json)
- 운영 A·C 버전 전환, 실물 부팅·AP 장애 인계·미니PC 4대 인수와 USB 기록은 대기 상태다. agy는 개발 장비 차단 후 폴별 관제·장애 인계 검증을 질문했다. 코드 리뷰 호출은 10분 제한으로 최종 응답을 받지 못했다.

## 2026-12-09 · Jetson 운영본과 폴별 미니PC 목적지 대조

- 08:53 KST 기존 C etcd 멤버와 4채널 분석이 복구됐다. C 부팅 후 Docker는 08:28:05.109에 관리 IP의 12379 포트 바인딩에 실패했고 주소는 08:28:07.748에 할당됐다. C의 카메라망 임시 주소를 복원해 RTSP 4개를 확인한 뒤 기존 DB·WAL이 있는 컨테이너 하나를 시작했다. A·C에서 기존 클러스터 ID, 서로 다른 멤버, 같은 리더 A 및 revision 390302의 정족수 읽기를 확인했다. 채널 담당은 C 100번, A 101·102·200번이고 인계 대기는 0개였다. 약 20초간 실제 추론 평균은 각각 10.00·9.85·9.85·10.00 FPS였다. A의 장애 전 원본 90건 중 7건은 미니PC 수신 ID·해시 일치 및 중복 0건, 83건은 퇴역 경계로 원본 보존, 미확정 0건이었다. 기존 C 컨테이너의 재시작 정책은 `no`이며 카메라 주소는 임시다. 재부팅 후 무인 복구와 C130 사건 18,747번의 게시 순서, C→A 순차 버전 전환은 남아 있다. [복구 근거](../../../../tmp_test_dirs/jetson-release-map-20261209-BS40Uhk6/recovery-summary.json)
- 08:40 KST에 A·C에서 네 채널의 실행 경로가 가리키는 운영 Python 243개를 출고 후보 `a800af24fff0`와 대조했다. 두 장비 모두 240개가 일치했고, 차이는 `edge_result_context.py`, `edge_service.py`, `edge_shared_owner/partitioned_storage.py`였다. 별도로 두 systemd 서비스의 실행 디렉터리에서 kit 17개가 모두 일치했다. A에는 선택적 integration 복사본도 이전 버전으로 남아 있고, C에서 별도로 준비한 후보는 243/243이었다. B·D는 사용자 확인으로 오프라인이며 마지막 운영 대조는 12/7 각각 243/243이다. [장비별 실측과 범위](../../../../tmp_test_dirs/jetson-release-map-20261209-BS40Uhk6/summary.json)
- 현장 패키지의 설정 생성기·제어기·송신기로 4개 Jetson 각각의 16채널 목적지 선택 64건을 확인했다. 격리 재시험 2건에서 미니PC 4곳이 자기 폴 카메라 4개씩의 사건을 받았고, a-3의 A→C→A 인계 중 C가 만든 사건은 미니PC A에 한 번씩 저장됐다. 다른 15채널의 45건도 모두 통과했다. 실제 미니PC 4대에서의 인수와 실부하 시험은 남아 있다. [목적지 생성 결과](../../../../tmp_test_dirs/jetson-release-map-20261209-BS40Uhk6/field-routes.json) · [인계·복귀 사건 대조](../../../../tmp_test_dirs/jetson-release-map-20261209-BS40Uhk6/routing-results/fix-wt-t2-a3-cycle.json)
- A·C 제어 서비스의 재시작 횟수가 관측 사이에 계속 증가했다. C의 Docker 데몬은 active였고 C 주소의 etcd 12379·12380 및 제어기 18443 연결은 거절됐다. SSH 계정의 Docker 조회는 관리자 인증이 필요했다. 기존 A/B/C 클러스터의 정족수와 사건 원본을 대조한 뒤 C, 이어서 A를 전환한다. 이번 점검에서 운영 전환은 수행하지 않았다.

## 2026-12-07 · B·D 및 미니PC 4대 선반출로 일정 변경

- 18:02 기준 다음 주 설치용 [현장점검 포함 로컬 후보](../../../../dist/poc-release-20261207-fieldcheck-candidate/README.md)를 준비했다. 기준 명세 `2c94c1b2c1f1`에서 README 2개를 갱신하고 인계 PDF·미니PC 점검 셸·H.264 점검 HTML을 추가했다. 독립 경로 2곳에서 조립한 18개 파일의 전체 명세 SHA-256이 `70bd5387e557f38a3dab0a05ddb0d9ba990c90c974ab36ce40bc413ecebb89c8`로 일치했다. Jetson·미니PC·현장 설정 압축본 3개의 바이트 해시는 기존 후보와 같다. IPv4·IPv6 소켓이 모두 거절되는 환경에서 준비된 Jetson 소스와 격리 홈을 사용해 4폴 설정 설치를 재현했다. Jetson별 소스 243개·입력 16개, 미니PC별 4화면 설정을 검증했다. 이 시험의 etcd 기동·초기화는 dry-run이며 실물 USB 기록·현장 부팅·실제 장애 복귀는 남았다. [조립 비교](../../../../tmp_test_dirs/bd-dispatch-20261207-5pKEOa7u/fieldcheck-assembly.json) · [오프라인 설치 결과](../../../../tmp_test_dirs/bd-dispatch-20261207-5pKEOa7u/fieldcheck-install/smoke.json) · [네트워크 차단 확인](../../../../tmp_test_dirs/bd-dispatch-20261207-5pKEOa7u/fieldcheck-install/network.json)
- 18:00 A에서 시험 미니PC의 SSH는 응답했고 B·C·D 관리는 응답하지 않았다. A 오케스트레이션 자동 재시작은 215회, 디스크 여유는 약 15.0 GiB였다. 장비 분리 사유와 나머지 미니PC 3대의 접속 또는 현장 점검 결과를 기다린다. [A 실측](../../../../tmp_test_dirs/bd-dispatch-20261207-5pKEOa7u/dispatch-latest-jetson-a.json)
- 반출 점검 도구를 시험 미니PC 일반 계정에서 검증했다. Ubuntu 22.04.5 x86_64, SSH 서비스 active, 사용자 `Linger=yes`, 관제 서비스 3개 enabled/active, 저장 파일시스템 `/dev/sda3`를 읽었다. 저장 폴더가 없는 시험에서는 상위 파일시스템을 사건 디스크로 표시하지 않았다. 바탕화면 `스마트폴_1208_장비인계` 폴더에 인계서·셸 점검 파일·브라우저 점검 HTML을 보관하고 원본과 대조했다. [미니PC 점검 파일](../handover/check_minipc_before_dispatch.sh) · [시험 장비 결과](../../../../tmp_test_dirs/bd-dispatch-20261207-5pKEOa7u/mini-dispatch-inventory.txt)
- 닫힌 망 첫 사용 조건을 시험하기 위해 .136의 Firefox 161.0 임시 프로필에서 GMP 코덱 다운로드를 차단했다. 코덱 0개인 프로필은 H.264 수신 기능이 없었고, 관제 페이지가 열려도 28초 동안 4채널 모두 0프레임이었다. 같은 조건에 장비에 설치돼 있던 OpenH264를 준비한 임시 프로필은 수신 기능이 표시됐고, 20초간 4채널 최저 표시가 각각 29.93·30.00·29.49·14.98 FPS였다. 두 프로필에서 점검 HTML을 로컬 파일로 열어 판정을 대조했고, 페이지 자체의 HTTP 리소스 요청은 0건이었다. 다른 3대는 실제 운영 프로필로 개별 점검해야 한다. [오프라인 HTML](../handover/check_webrtc_h264.ko.html) · [새 프로필 실측](../../../../tmp_test_dirs/bd-dispatch-20261207-5pKEOa7u/display-fresh-profile.log) · [코덱 준비 후 실측](../../../../tmp_test_dirs/bd-dispatch-20261207-5pKEOa7u/h264-file-known.log)
- A에 고정한 사건 90개의 ID와 SHA-256을 동일 세션의 원본·송신 원장에서 다시 읽었다. 원본 90개가 일치했고 영수증·보류 판정은 각 0, 미확정은 90건이었다. A와 미니PC 양쪽에서 B/C/D의 시험 카메라망 보조 주소에서도 SSH 응답이 없었다. 소유권은 변경하지 않았다. [재대조 원장](../../../../tmp_test_dirs/bd-dispatch-20261207-5pKEOa7u/retained-recheck.json)
- 17:44 시험 미니PC에서도 A의 SSH는 연결됐고 B·C·D는 응답하지 않았다. A→미니PC의 지정 SSH는 연결됐으나 A 제어기는 자동 재시작 128회였다. A 원본 파일시스템의 가용 공간은 15.02 GiB였다. B·D 반출을 유지하며 개발실 정상 송신을 재개하려면 기존 제어 멤버 C를 A와 다시 연결하는 경로를 우선 확인한다. [양 끝 접속 결과](../../../../tmp_test_dirs/bd-dispatch-20261207-5pKEOa7u/mini-recovery-path.json) · [송신 측](../../../../tmp_test_dirs/bd-dispatch-20261207-5pKEOa7u/a-recovery-path.json)
- 시험 미니PC(.136)의 MediaMTX v1.18.2 실행 파일·설치된 `archive_api.py`·HTTPS로 제공된 `live-console.mjs`는 다음 주 후보의 해당 파일 3개와 SHA-256이 각각 같았다. 사건 경로의 실제 저장 장치는 `/dev/sda3`(ext4, 루트 마운트)였다. 다른 3대의 저장 장치는 실물 확인 전이다. [실물 대조](../../../../tmp_test_dirs/bd-dispatch-20261207-5pKEOa7u/mini-candidate-match.json)
- 17:33 개발실에서 B·C·D의 기존 SSH 주소로 연결할 때 모두 `No route to host`였다. A에서는 세 제어 멤버 중 A의 지정 IP만 연결됐고, B·C 연결 실패 및 중앙 정족수 읽기 시간 초과를 확인했다. A 오케스트레이션 서비스가 자동 재시작 중이었다. 전원·배선의 실제 상태는 미확인이다. 17:07 담당 배정은 과거 관측으로 유지하고 바로 전환이나 전원 차단에 쓰지 않는다. [A 서비스](../../../../tmp_test_dirs/bd-dispatch-20261207-5pKEOa7u/state-a.json) · [멤버 접속](../../../../tmp_test_dirs/bd-dispatch-20261207-5pKEOa7u/a-reason.json) · [정족수 읽기](../../../../tmp_test_dirs/bd-dispatch-20261207-5pKEOa7u/control-status.json)
- 17:35 미니PC에서 직전 1시간의 영수증·목록·탐지 원문 637묶음(3,849행)을 대조했다. 마지막 보관은 100번 17:22:05(C141), 101번 17:22:04(A131), 102번 17:22:09(A101), 200번 17:22:03(A100)였다. 마지막 묶음의 발신 장비와 현재 담당을 구분한다. A의 세 원장에서는 101·102·200번의 마지막 영수증 이후 사건 원본이 각각 27·27·36건 남았다. 사건별 SHA-256이 일치하고 저장 ACK와 보류 판정은 모두 0건, 전송 대기 묶음은 3개 세션 모두에 있었다. 17:41까지 미니PC 수신 원문과 전체 검색 색인에서 같은 90개 ID는 0건이었다. 복구 후 중앙 승인분은 보관 원문을 대조하고, 증명 불가분은 정한 정책대로 원본을 보존한다. C·D의 남은 사건은 연결 뒤 별도 대조한다. [수신 영수증](../../../../tmp_test_dirs/bd-dispatch-20261207-5pKEOa7u/last-archived.json) · [A 잔여 원본](../../../../tmp_test_dirs/bd-dispatch-20261207-5pKEOa7u/a-outbox.json) · [미니PC 대조](../../../../tmp_test_dirs/bd-dispatch-20261207-5pKEOa7u/mini-a-tail-check.json)
- 제어 원장을 읽지 못한 상태에서도 미니PC의 실제 브라우저에서 직결 4화면을 30초간 측정했다. 세 구간 최저 표시 FPS는 100·101·102·200번 순서로 29.86·30.00·29.60·14.97, RTP 손실 증분은 모두 0이었다. [네 화면 관측](../../../../tmp_test_dirs/bd-dispatch-20261207-5pKEOa7u/current-display.log)
- 다음 주 후보를 [프로젝트 dist 폴더](../../../../dist/poc-release-20261207-candidate/README.md)에 보관하고 원본과 독립 사본에서 명세 SHA-256 `2c94c1b2c1f1ce507a0b003b0e424003c475223620924b8016fc792ed5759ee6`과 명시된 15개 파일을 대조했다. 별도 사본에서 50대역 모의 설치를 다시 실행해 Jetson A~D별 Python 243개와 직결 입력 16개, 미니PC 4폴별 화면 4개와 대체 제어기 3개를 확인했다. 이 실행은 임시 계정으로 설치했고 etcd 기동·초기화는 dry-run이다. [사본 검증](../../../../tmp_test_dirs/bd-dispatch-20261207-5pKEOa7u/kit-inventory.json) · [설치 결과](../../../../tmp_test_dirs/bd-dispatch-20261207-5pKEOa7u/smoke.json)

- 사용자 결정으로 12월 8일(화)은 Jetson B·D와 미니PC 4대의 장비 반입일로 바꿨다. 최종 USB 배포는 12월 14일 주간이며 설치일과 A·C 합류 시점은 미정이다. 4폴 제어 멤버 A/B/C 중 반입 대상은 B 한 대다. 현장 선반입은 장비·망·카메라 경로 확인까지로 잡고, 4폴 자동 인계·복귀와 16채널 인수는 전체 구성에서 확인한다. [인쇄용 현장 인계서](../handover/SMARTPOLE_EQUIPMENT_RECEIPT_20261208.ko.html)
- 17:07 읽기 조회에서 100번=D139, 101·102·200번=A, B·C 무소유, 대기 배정 0건이었다. 미니PC .136의 Ubuntu 22.04.5 x86_64, SSH 서비스·OpenSSL·Python·Firefox를 확인했다. 사건 디렉터리는 루트 파일시스템에 있고 여유 공간은 24.9 GiB였다. 미니PC 나머지 3대의 실물·폴·저장장치는 인수표에서 대조한다. 개발실 시험을 종료할 때는 여전히 송신하는 A도 포함해 마지막 사건의 보관과 미전송 묶음을 확인해야 한다. 반출 종료 확인·전원 차단·USB 쓰기는 수행 전이다. [현재 담당](../../../../tmp_test_dirs/shipment-recheck-20261207-ARcpKji6/dispatch-owners.jsonl) · [미니PC 점검](../../../../tmp_test_dirs/shipment-recheck-20261207-ARcpKji6/mini-dispatch-probe.json)
- 16:55 C 정비창에서 100번은 D139로 대피했고 C의 기존 서비스 2개가 복구됐다. D 직결 추론은 30초간 300회 증가했다. C130의 중앙 경계 18,746 이하 유효 사건 9,827건 전부와 D139 첫 유효 사건 6번은 미니PC 원문과 일치했다. 추가 18,747번도 저장돼 있다. 시계 측정상 저장은 승격보다 최소 3.77초 앞선다(장비별 ±0.5초 가정). 저장 뒤 C130이 여전히 현 담당이었던 중앙 조회 기록은 없어 해당 한 건의 순서는 미확정으로 유지한다. C 신판 적용과 A 정비는 보류했다. [종료 대조](../../../../tmp_test_dirs/c130-evacuation-20261207-Qz9lxUWs/closed-1796630492884502860.json) · [중앙 전환 revision](../../../../tmp_test_dirs/c130-evacuation-20261207-Qz9lxUWs/causal-control-1796630874618299315.json)
- 미니PC의 15분 관제 브라우저 시험 83구간에서 RTP 손실 증분은 네 채널 모두 0이었다. 표시 10 FPS를 밑돈 구간은 100번 4개(최저 8.89), 102번 1개(9.99)였다. 16:57:36 종료 구간의 100번은 수신 29.86 FPS, 디코딩 8.72 FPS, 드롭 225프레임이었다. 재생·디코딩을 다음 주 확인 대상으로 두며 사건 전송 이상이나 Jetson 추론 저하로 합산하지 않는다. [브라우저 실측](../../../../tmp_test_dirs/shipment-recheck-20261207-ARcpKji6/c130-maint-display.log)

## 2026-12-07 · 독립 검증 인계와 출고 재점검

- 16채널 리허설 초안이 MediaMTX v1.18.2에서 정규식 경로의 `runOnInit` 오류로 기동하지 못하는 것을 재현했다. 별도 리허설 설정을 고정 경로 12개와 외부 FFmpeg 게시 방식으로 수정했다. 운영망과 격리한 루프백에서 H.264 원본 12개를 동시에 받아 공통 12초의 모든 2초 구간에 패킷 수·PTS 증가를 확인했다. 채널당 증가량은 218~362패킷이었다. 원본 2개는 1080p, 10개는 540p다. 공식 설정 생성기로 자격 없는 예시 JSON과 시험용 가상 자격을 사용해 A~D별 16채널·저장 목적지 4개를 렌더했고 12개 중계 경로가 모두 맞았다. 현장 AP·실물 4카메라를 포함한 16채널 추론·미니PC 4대 동시 저장은 실측 전이다. [재현 및 설치 입력](../../../../tmp_test_dirs/shipment-recheck-20261207-ARcpKji6/replay16/README.md)
- C130 단건 정비 도구를 별도 경로에 배치해 실제 C의 `plan`에서 감독자 4개·`C130_READY`를 확인했다. 미니PC 관제·원본 대조기와 정비 절차의 격리 시험 31건이 통과했다. 조작 대상은 C의 기존 제어기·자동 판단기이며, 새 운영 코드 설치에는 후속 원본 대조와 C 무소유 확인이 별도로 필요하다. SSH에서는 `sudo: a password is required`로 장비 터미널 입력이 필요하다. [C 사전검사](../../../../tmp_test_dirs/shipment-recheck-20261207-ARcpKji6/c130-plan.txt) · [정비 절차 시험](../../../../tmp_test_dirs/shipment-recheck-20261207-ARcpKji6/c130-window/tests.txt)

- agy 보고서 ⑦절의 `fix-wt` 사본은 104건 통과, 현재 제품 작업본의 Git diff SHA256은 당시와 같은 `ae267f74ca7f`였다. S4에서 옛 담당의 늦은 사건 둘은 게시 0건이었고 T3에서 네 채널의 마지막 유효 사건과 후속 첫 사건은 각각 1건이었다. 승격 뒤 옛 사건 4건이 게시된 것은 구판 `base`다. 수정본에서 검토 대상으로 잡힌 4건은 승격 전에 게시한 정상 사건이다. Codex는 대조 도구·연속 사건 구형/신형·S4 4건을 별도로 재실행해 통과했다. 최초 제한 환경 실행은 로컬 시험 소켓 생성에서 EPERM이었다. [독립 시험 원문](../../../../tmp_test_dirs/agy-verify-20261207/REPORT.md) · [재실행 결과](../../../../tmp_test_dirs/shipment-recheck-20261207-ARcpKji6/targeted-loopback-tests.txt)
- 승인 revision은 송신이 허용된 시점을 증명한다. 실제 미니PC 보관 완료는 이후 일어나며 별도 원문·영수증이 필요하다. 새 DB 기록은 출고 후보에 추가하지 않았다. C130 사전 대조에서 미니PC 707묶음의 일반 사건 9,573건을 원본과 맞춘 **뒤** 중앙 revision 386266에서 C130이 여전히 담당임을 확인했다. 이 자료는 해당 9,573건이 이후 승격보다 먼저 보관됐음을 장비 간 시계 비교 없이 보여준다. 그 뒤 새로 들어온 사건은 종료 시 별도 대조해야 한다. agy 대조기는 미니PC `recent`의 100개 배치 제한을 검사하므로 큰 세션의 전량 판정에는 기존 배치별 원문·영수증 대조기를 쓴다.
- 대기 B의 운영 설정을 그대로 읽어 카메라 .0.100/.101/.102/.200:554에서 차례로 직접 디코딩했다. 네 채널 모두 1920×1080 프레임 8장씩을 읽었고 채널마다 서로 다른 샘플 8개가 확인됐다. 카메라 계정과 프레임은 저장하지 않았다. 운영 담당은 측정 전후 100번 C130, 101·102·200번 A131/A101/A100으로 동일했다. 240초간 추론 96개 구간의 최저는 100·101·102·200번 순으로 9.90·9.89·9.99·9.99 FPS였다. 미니PC 4화면 23개 구간 최저 표시는 같은 순서로 15.16·17.93·17.19·14.48 FPS, RTP 손실 증분은 모두 0이었다. A 3채널+C 1채널 운영 측정이며 최종 공통 버전 1대의 4채널 부하 시험은 남았다. [B 직결 결과](../../../../tmp_test_dirs/shipment-recheck-20261207-ARcpKji6/b-direct.jsonl) · [4채널 FPS 실측](../../../../tmp_test_dirs/shipment-recheck-20261207-ARcpKji6/summary-fps.json)

## 2026-12-07 · 연속 사건이 있는 정상 인계 수정

- C100 인계 취소 후 실제 분석 프로세스의 1차 추론 카운터를 60초 재측정했다. C의 100번은 601회(10.00 FPS), A의 101·102·200번은 각각 597·598·601회(9.93·9.95·10.00 FPS) 증가했다. 채널별 최저 10초 구간은 모두 9.88 FPS 이상이었다. 원본은 `ca-field-drain-20261207-TLlIIZ1C/after-abort-primary-{a,c}.ndjson`이다.

- 앞선 B97 정비에서 100번 표시 FPS가 9.90이던 구간(15:59:20 종료, 12.93초)을 다시 읽었다. 미니PC 브라우저는 해당 영상 29.95 FPS를 수신하고 9.88 FPS를 디코딩했으며 RTP 손실 증분은 0, 프레임 드롭 증분은 262였다. 이 표본에서는 수신 후 디코딩·표시 구간에서 FPS가 떨어졌다. 미니PC CPU나 GPU 중 어느 자원이 원인인지는 별도로 확인해야 한다.

- C→A 순서의 정비를 승인받아 C의 100번만 정상 인계했다. 16:23 사전검사에서 대기 D의 GPU 0%, 기존 4채널 추론 9.67~10.19 FPS였다. C130→D138은 기존 담당의 사건 영수증 대기가 150초 내에 해소되지 않아 취소됐다. C 정지 단계에 도달하지 않았고 D 후보는 정지했다. D 준비 중 생성한 일반 사건 117건은 미니PC 공개 색인과 보관 원문에 0건, C의 기존 8,437건은 모두 불변이었고 보관 확인 건수는 8,660건으로 증가했다. 미니PC 4화면을 200초 동안 관측한 19구간의 100·101·102·200번 최저 표시는 14.10·16.64·17.31·14.27 FPS였고 RTP 손실 증분은 모두 0이었다. C는 후보만 별도 설치해 243개 파일 지문을 확인했고, C 운영 전환과 A 정비는 중단했다. [100번 인계 원장](../../../../tmp_test_dirs/ca-field-drain-20261207-TLlIIZ1C/c100-journal-terminal.json) · [D 후보 미게시 확인](../../../../tmp_test_dirs/c100-storage-20261207-uzYosNGz/aborted-D138-1796628486125799333.json)
- B의 제어기 재시도 10회 모두 운영 세션 폴더 생성 전 `OSError`였고, 16:20:54까지 기동 후 PID와 재시작 횟수가 유지됐다. 이전 세션의 정상 종료 후 TCP 포트 검사에서 `TIME_WAIT`와 충돌하는 경우를 별도 loopback에서 재현했다. B 실제 로그에는 errno와 포트가 남지 않아 원인은 추정이다. 근거는 `tmp_test_dirs/b-standby-window-20261207-ynZlrYA3/b-startup-evidence.json`에 있다.

- B 정비 중 200번은 B97에서 D99로 자동 대피한 뒤 원소속 A100으로 정상 복귀했다. B 마지막 사건 8617과 D 첫 사건 8을 대조했다. B 원본 2,907건 전부가 미니PC에 있었고, 중앙 경계 8618을 넘은 4건은 시계 오차를 반영해도 D 승격 전에 이미 게시됐다. D의 인계 원장에서 정상 경로(`drain_previous=true`), 사유 `preferred_node_recovered`, 기존 입력 정지와 11.03초 완료를 확인했다. D 원본 210건 전부와 A 첫 사건 10이 미니PC에 있고 경계 사건 중복은 0건이다. D의 마지막 사건 567, 관측을 포함한 마감 순번 568, 영구 마감 표지가 일치했다. 임시 마감 대기 표지가 이 전환에서 발급됐는지는 당시 로그로 확인할 수 없었다. 수동 B→D 정상 인계 재시험은 자동 대피로 선행 조건이 사라졌다. 증거는 `tmp_test_dirs/b200-maint-storage-20261207-pzMAVjTB`의 B97·D99 최종 `closed-*.json`이다.
- B 대기 노드에 공통 코드와 4채널 직결·FPS 설정 8개를 적용했다. B 장비에서 별도 확인한 제어기·자동 판단기는 모두 running, 감독자 4개는 대기, RTSP 주소는 .0.100/.101/.102/.200:554, 설정 8개 권한은 0600이었다. 네 노드에서 각각 운영 공통 Python 243개를 재계산했다. B·D는 `0b44685945d7`, A·C는 이전 `decbbd29fbb8`로 3개 파일이 다르다. B 제어기는 기동 중 10회 재시도 후 16:15:16, 자동 판단기는 16:15:28에 기동했다. 후보 정비창의 원복과 중복 실행 차단 등 격리 시험 16건이 통과했다. 운영 근거는 후보 폴더의 `standby-pre-fleet-*.json`, `standby-b-post-plan.jsonl`, `standby-b-post-units.json`, `standby-b-post-central.json`이다.
- 중앙 원장의 100번 담당은 C, 101·102·200번은 A였고 미확정 전환은 없었다. 실제 분석 프로세스는 네 카메라에 직결됐다. 복귀 직후 60초 채널별 평균 추론은 100·101·102·200 순으로 10.00·9.97·9.93·10.00 FPS였다. B 대기 전환을 포함한 미니PC의 120초 관제 11개 구간 최저 표시는 같은 순서로 17.24·20.12·20.64·14.20 FPS였고 RTP 손실 증가는 0이었다. 앞선 B97 정비 27개 구간에서는 100번이 한 번 9.90 FPS였다. 출고 전 A·C의 버전 정합, 실제 AP와 단일 Jetson 4채널 부하에서의 최저 FPS 재검증, 최종 USB 쓰기 및 검증이 남았다.

- D 운영 전환을 마친 뒤 별도 접속으로 공통 Python 243개, 감독자 4개와 두 서비스를 확인했다. 오케스트레이션은 15:51:13, 자동 판단기는 15:51:21에 기동했다. 정비를 포함하는 15:50:11~15:51:51 미니PC 관제 10개 구간에서 표시 FPS 최저는 100·101·102·200 순으로 15.75·18.46·18.85·14.63이었고 각 채널 RTP 손실 카운터 차분은 0이었다. D 전환 뒤 B97은 계속 활성으로 영수증 2,653건을 미니PC 428개 묶음에서 대조했다. 당시 신규 2건은 송신 대기 중이었다. 근거는 후보 폴더의 `d-verified.json`과 `d-window-display.log`다.

- B·D 순차 정비와 200번 재시험 1회를 승인받아 두 장비의 별도 경로에 후보를 설치했다. 공통 Python 243개와 설치 정책을 양쪽에서 통과했고 운영 서비스 PID·원본 봉인을 보존했다. 각 장비의 임시 원장에서 마감 중 기존 사건 재접수와 마지막 영수증 확정, 이후 새 순번 차단도 통과했다. D에서 감독자 4개와 무소유, 기존 실행 지문을 재확인했다. 미니PC의 세 구간 최저 표시 FPS는 100·101·102·200 순으로 19.45·20.78·21.36·14.74였고 4채널 모두 카메라에 직결됐다. B97 미니PC 보관 2,320건이 원본과 일치했다. 이 시점 두 노드 모두 운영 전환 전이다.

- B97의 200번에서 미확정 사건의 끝 순번이 계속 움직이는 문제를 출고 후보에서 수정했다. 새 감독자와 실제 영상 입력기가 같은 세션에 등록된 경우, 기존 담당은 새 순번 발급을 최대 15초 보류하고 기존 사건 재전송과 영수증 확정을 계속한다. 확인된 마지막 순번에서 중앙 전환을 시도한다. 전환 결과가 불확실하면 중앙과 대조할 때까지 기존 쓰기를 막는다. 감독자의 상태 조회는 대기 중에도 응답한다.
- 구판에서 연속 사건 정상 인계·취소 2건이 실패했고 수정본은 2건과 중앙 전환 경합 시험 12건을 통과했다. 미니PC 원문과 색인에 B 마지막·D 첫 사건이 각 1건이었다. 4폴 별도 시나리오 19+5건, 제품 회귀 319건을 통과했다. 최초 회귀 318건 중 4건은 시험용 `/tmp`가 읽기 전용이라 실패했고, 쓰기 가능한 임시 파일시스템에서 4건과 새 감독자 시험 1건을 통과했다. 변경 파일 Ruff와 공백 검사 통과. agy의 질문을 수신했으나 코드 리뷰는 10분 제한으로 응답이 없었다.
- 기존 출고 후보와 비교해 공통 Python 243개 중 3개가 바뀌었고 선택 설치용 통합 사본도 갱신했다. 50대역 모의 설치에서 Jetson 4대가 각 243개 지문과 16개 직결 입력 설정을 검증했고, 미니PC 4대가 각각 4채널과 대체 제어기 3개를 구성했다. USB 후보 목록 `2c94c1b2c1f1`, Jetson 압축본 `a800af24fff0`, 공통 Python 목록 `0b44685945d7`. 근거는 `tmp_test_dirs/receipt-drain-release-20261207-oGiJwQjm`의 `suite/out.log`, `suite/recheck.log`, `smoke-full.json`과 `receipt-drain.patch`다. 연속 사건 시험은 `tmp_test_dirs/test-continuous-drain-20261207-JLYlqYDR/candidate-q1u4jnaw/pytest.log`다.
- B의 현재 200번 B97 세션에서 6.01초 동안 추론 50회, 사건·관측 공용 순번 6668→6674를 직접 확인했다. 현 세션에 새 마감 기능은 등록되지 않았다. B의 두 제어기와 200번 입력기의 부팅 식별자는 일치했다. 제어기 하나는 시간 네임스페이스가 분리돼 있었고 세 프로세스 모두 단조 시계 오프셋은 0초였다. 이 수정본의 실장비 전환·물리 USB 반영은 대기 중이다. 새 세션의 200번 인계·취소, 무선에서 15초 안의 영수증 도착 여부, 새 순번 발급 보류 중 분석 공백과 4채널 표시·추론을 실측해야 한다.

## 2026-12-07 · 개발 Jetson 재부팅 후 관제와 추론 상태

- 취소한 D98의 후보 사건 54개 ID는 미니PC 전체 일반 색인에 0건이었다. 준비 전 5분을 포함한 14:50:40~15:02:23의 실제 보관 192묶음 1,930행에서도 D98 사건은 0건, B의 200번 사건은 389건이었다. D에서 원본 54개를 확인했다. 52개는 보류 사유 `unverified`와 지문이 일치했고, 순번 1·2는 재조회에서도 로컬 대기·영수증 없음이었다. 원본은 `tmp_test_dirs/b97-storage-20261207-wp1T9VuS/aborted-mini.json`과 `aborted-source-final.json`이다.
- 임시 SQLite 원장을 사용해 새 순번 발급을 잠시 막은 동안 기존 영수증 확정이 진행되고 잠금을 풀면 발급이 재개되는 것을 검증했다. 영수증이 도착하지 않은 경우에도 잠금을 풀면 기존 담당이 다음 번호를 발급했다. 중앙 CAS와 송신 승인 API까지 포함한 전체 복구 시험 및 운영 반영은 미수행이다.
- 14:55~14:58 승인된 PTZ 200번 B97→D98 정상 인계 1회가 `source_receipt_timeout`으로 취소됐다. 중앙에서 D 후보가 사라지고 B97이 계속 담당함을 확인했다. 기존 담당 정지 단계에 도달하지 않았고 B의 직결 설정 8파일과 서비스 정비를 중단했다. 중앙 100번 C130·101번 A131·102번 A101도 유지됐다. B의 보관분은 시도 전 929건에서 시도 후 1,237건으로 증가했고 기존 929건의 원문·영수증 SHA가 같았다. D98은 활성화되지 않았다.
- B97의 마감 대기를 재확인한 26.1초 동안 18개 표본 모두 1~9건의 사건이 영수증 대기 상태였다. 가장 오래 대기하는 순번은 3820에서 3869까지 진행했다. 출고본과 지문이 같은 코드로 이전 사건을 계속 확정하면서 새 사건 하나씩을 추가했을 때 30/30회 마감 대기를 재현했고, 마지막 영수증이 도착하면 순번 31에서 통과했다. 취소된 150초의 모든 순간에 같은 원인이었는지는 미확정이다. 소스 변경·재배포 없이 재현했다. 재현 경로는 `tmp_test_dirs/ptz-b-d-20261207-EfmZGJR4/receipt_tail_repro.py`다.
- 인계 시도 전후 240.31초에서 미니PC 헤드리스 Firefox의 PTZ 표시 프레임이 3,606 증가(15.01 FPS)했고 동일 영상 트랙이 유지됐다. 표시 콜백 일부가 생략돼 최대 프레임 간격의 하한은 352ms, 상한은 2,121ms였다. 해당 값으로 무정지 재생을 확정할 수 없다. 별도 60초 A 추론에서는 101번 최소 10초 구간 6.49, 102번 5.99 FPS였다.
- D 복구 뒤 미니PC 관제 페이지의 헤드리스 Firefox에서 세 구간(채널별 10.71~13.94초)을 측정했다. 표시 FPS 범위는 100번 19.58~21.39, 101번 23.25~23.95, 102번 22.52~23.91, PTZ 200번 13.82~15.74였다. 네 스트림 모두 RTP 패킷 손실 증분은 0이었고 브라우저 프레임 드롭은 있었다. 앞선 정비 중 100번 9.37 FPS와 측정 구간이 다르다. 원본은 `tmp_test_dirs/d-login-witness-20261207-nBcOjmj8/post-d-display-compare.log`에 있다.
- 현장 엔진 안내를 반영한 후보 목록 SHA256은 `456900b7fec97788b8a36bbdb8785f8b49137e1b61ecb96bedad245c8a6d8f97`이다. 앞선 격리 후보와 비교해 15개 중 README 두 파일만 바뀌었다. 예시 50대역에서 Jetson 4대×16채널 직결 설정과 미니PC 4대×4화면·3개 대체 제어기 설정, TLS·SROS2 오프라인 생성을 모의 설치로 확인했다. etcd의 기동·초기화 명령은 모의 실행으로 확인했다. 결과는 `tmp_test_dirs/wed-usb-verified-20261207-j7FJXXZz/smoke-full.json`에 있다. 실물 AP 시험과 최종 USB 반영은 대기 중이다.
- 14:38:11 D의 63개 파일이 최종 후보로 전환됐고 14:38:12 제어 서비스, 14:38:19 자동 판단기가 기동했다. 원격 재검사에서 63개 후보 파일, 공통 Python 243/243, 송신기 4개와 100·200번 구배정의 퇴역 상태가 일치했다. 독립 보관 11파일(1,208,619,949바이트)의 원본 SHA 전부 일치, 재기동 뒤 두 SQLite 공유메모리 파일은 수정 시각만 변경됐다. A/B/C/D 운영 공통본 대조가 완료됐다. 직결 설정이 남은 B는 200번을 운영 중이다. `tmp_test_dirs/d-login-witness-20261207-nBcOjmj8/post-backup.json`에 보관 검증 결과가 있다.
- USB 후보는 격리 설치 4노드·64개 채널 설정에서 직결 및 추론 설정 0/1/1/3을 확인했다. 현장 설치 설명서가 기본 명령에서 새 헬멧 엔진을 강제하던 부분을 통합 작업판에서 보정했다. 기본값은 장비별 기존 엔진이며 새 엔진은 해당 장비 검증 뒤 선택한다. 명령 8개 블록의 셸 구문과 다음 조립 경로를 검사했다. 실제 USB 최종 반영은 운영 검증 뒤에 진행한다.
- D 보완판은 실장비에서 logind·systemd의 PID·UID·부모 관계를 대조했고, 기존 구세션의 보관 파일 11개(1,208,619,949바이트)와 사용 프로세스 종료를 읽기 전용으로 확인했다. 두 후속 세션의 첫 사건과 옛 세션 전체 49,190건 대조를 통과했다. 14:12:59~14:17:01 미니PC 신규 원본 92묶음 630건 가운데 100번은 모두 C, 200번은 모두 B였고 네 채널 모두 저장됐다. 14:21 D의 수정된 콘솔 사전검사와 독립 검증기 기동을 확인했다.
- 14:13 D 첫 정비는 63파일 적용 전 마감 검사에서 중단됐다. D 시간과 중앙 배정은 별개로 추적했다. 원래 두 서비스 복구와 5개 API를 확인했고, D의 동일 UID 로그인 프로세스 `sshd`·`(sd-pam)`의 `/proc/<PID>/cwd`가 일반 계정에 EACCES를 반환해 검사기가 중단됨을 확인했다. 100번은 C/130 첫 사건 9, 200번은 B/97 첫 사건 5의 미니PC 원본이 확인됐다. 세 노드에서 동시에 60초 측정한 1차 추론 평균/최저 10초 FPS는 100(C 직결) 9.98/9.98, 101(A 직결) 9.57/7.79, 102(A 직결) 9.50/7.49, 200(B 개발 중계) 6.64/6.09였다. 원본은 `tmp_test_dirs/d-witness-20261207-iEM5ugLv/four-active-*.json`과 `window-first-receipts.json`이다.
- 14:08 D 사전검사에서 100번 37,461건·200번 11,729건의 기존 사건을 미니PC 원본과 전수 대조했다. 63파일 정비 계획과 제어기·감독자 5개 응답을 확인했다. SSH 계정의 서비스 제어는 관리자 인증이 필요해 D 장비 터미널 실행을 요청했다. 101번의 A 자동 복귀 후 14:07:25까지 미니PC의 신규 영수증 31개에서 A/131 사건 97건, B/130 신규 사건 0건이었다. 첫 유효 사건 156은 승격 7.47초 뒤 보관됐다.
- 14:02:11 C의 운영 파일 67개를 적용했다. 제어 서비스는 14:02:13, 자동 판단기는 14:02:22에 기동했다. 단말의 `jetson-c VERIFIED`와 별도로 송신기 4개·원래 C/124 퇴역 응답, 운영 Python 243/243 지문, 카메라 직결 설정 4개(0600)·1차 추론 간격 0을 확인했다. 독립 백업 5파일 514,519,981바이트와 원본의 SHA가 모두 일치했다. 재기동 후 SQLite 공유메모리 파일의 수정 시각만 변했다.
- C 재시도 중 약 179.5초간 A 102번 추론 1,772회, B 101번 1,261회 증가했고 노드별 360회 관측에서 카운터 초기화가 없었다. 13:44~14:03경 미니PC의 189묶음·1,410건 원문/영수증이 일치했다. 정비 중 브라우저 10.46초 표시는 100·101·102·200 순으로 9.37·12.71·12.90·16.25 FPS, RTP 패킷 손실 증가는 모두 0이었다. 100번은 이 구간에서 표시 10 FPS에 미달했다.
- 101번은 B/130에서 원소속 A/131로 자동 복귀했다. B 마지막 유효 사건 1813과 A 첫 유효 사건 156의 미니PC 보관을 확인했다. A 101·102번은 직결 입력으로 60초 평균 각각 9.88 FPS였고 10초 구간 최저는 9.78·9.87이었다. D 100·200번은 13:58 조회에서 준비 시간 초과였다. A의 복귀 배정을 세 번 대조하고 D의 비활성 후보 272개 파일과 실제 63개 교체 계획을 확인했다.
- 13:57 C 재시도용 독립 검증기 `08130b4e4d71`로 실장비 사전검사를 통과했다. 퇴역 전후의 송신 묶음 2,340개·미니PC 사건 14,070건이 전부 일치했고, B/130의 9번 사건도 원문과 미니PC 영수증이 일치했다. 기존 보관·불일치 시험 10건, 후속 첫 사건 시험 10건 통과. 이 시점의 C 운영본은 구판이고 D는 정비 전이다. 근거는 `tmp_test_dirs/c-console-20261207-yEOFv2et/c-archive-recheck-uZ9hmVGH/live-pre.json`이다.
- 13:45:22 C의 첫 정비는 서비스 정지 직후 중앙 배정 검증에서 중단됐고 기존 제어기·자동 판단기를 다시 기동했다. 5개 API, 무소유 상태, 원래 파일과 67개 변경 계획을 재검사했다. C 101/124는 퇴역했고 B 101/130이 담당이다. B의 두 확정 명령에 기록된 경계는 6이다. 6번은 승격 0.314초 전에 촬영돼 B에 보존됐고, 승격 이후 첫 사건 9번은 13:45:27.782 촬영, 13:45:30.983 미니PC 저장으로 원문 SHA가 일치했다. C 마지막 저장 사건 245712는 대피 상한 245710을 넘지만 대피 전인 11:31:01에 이미 검증된 원본이다. 전환 후 새 게시 허용과 구분해 정비 검증 절차를 보정했다.
- B의 101번은 개발 중계 입력에서 60.11초간 385회 추론(평균 6.41 FPS, 10초 구간 최저 5.19)했고, 같은 시간 A 직결 102번은 595회(평균 9.90 FPS, 최저 9.78)였다. D의 두 채널과 네 채널 동시 운영 인수 시험은 남아 있다. 실측 원본은 `tmp_test_dirs/wed-recovery-control-20261207-H8NCG2Sk/post-c-rollback-primary-*.json`, 사건 증거는 `tmp_test_dirs/wed-b-recovery-20261207/b130-first-mini.json`이다.
- 13:42:40 B 정비 후 미니PC 실제 관제 브라우저에서 10.17초간 100·101·102·200번이 각각 22.03·25.08·25.08·14.95 FPS로 재생됐다. 네 채널 모두 측정 구간 RTP 손실 증가 0, 음성 트랙 0개였고 PTZ 180도 보정을 확인했다. 원본은 `tmp_test_dirs/field-baseline-20261207-DVla4Q/stage-b-observers/b-verified-mini-display.json`에 있다.
- C의 101번은 기존 담당 C/124에서 `readiness_timeout`이었다. 정비 전 원장의 245,713개 연속 순번과 미니PC의 사건 14,070건이 일치했고, 활성화 전 원본 1건을 확인했다. C의 67파일 전환 계획과 원래 엔진 지문, 격리 사본의 교체·원복 시험을 통과했다. B와 C에서 준비된 카메라 직결 설정 4개씩으로 실제 영상 패킷을 수신했다. 13:39 C 대조기가 기동했고 C 물리 터미널의 관리자 입력을 요청했다. 이 시점의 C 운영본과 101번 인계는 전환 전이다.
- B 전환 후 네 노드의 활성 제품 경로에서 출고 목록에 든 Python 243개를 직접 해시 대조했다. A와 B는 각각 243개 일치, C는 226개 일치·17개 차이, D는 230개 일치·13개 차이였다. 파일 누락은 없었다. 이 수치는 Python 목록에 한정된다. 카메라 입력, 전력 모드, TensorRT 엔진과 현장 설정은 별도 확인 대상이다.
- 13:30 B가 공통 제어·송신 릴리스 `2aed425cd785`로 전환됐다. 독립 대조기는 13:29:11에 기존 102번 사건 18,342건의 마감을 확인했고, 13:30:13에 60파일 적용을 기록했다. 원격 재검사에서도 60파일 지문이 일치했다. 제어 서비스는 13:30:15, 자동 판단기는 13:30:23에 active였다. 새 송신기 네 개를 확인했고 중앙은 B의 예전 102번 세션에 `retired`를 반환했다. 원본과 다른 inode로 보관한 5파일(551,887,789바이트)의 SHA가 전부 일치했다.
- B 정비 중 13:27~13:30 각 분에 미니PC 102번 사건이 41·52·52·39건 저장됐다. 13:31:27까지 원문·영수증을 재검증했으며, A 직결 102번은 전환 후 60.12초에 597회 추론(평균 9.93 FPS, 10초 구간 최저 9.88 FPS)했다. B에는 담당이 없고 B의 102번 운영 입력은 개발 중계, 추론 간격은 2다. B에서의 직결 인수·부하 성능은 별도 시험 항목이다. 13:33 C의 101번과 D의 100·200번은 준비 시간 초과였다. 검증 원본은 `tmp_test_dirs/wed-recovery-control-20261207-H8NCG2Sk/post-b-*.json`에 있다.
- 13:05 B 정비의 사전 대조 두 번에서 기존 102번 보관 18,342건을 확인했다. 13:06 중앙에서 102번 담당이 B/95에서 A/101로 넘어갔다. A 직결 입력에서 60.11초간 1차 추론 1,062→1,658회(9.92 FPS), 첫 유효 사건 순번 8의 미니PC 원본·영수증 일치를 확인했다. 13:18에도 A 감독자가 running/ready였고 13:19:14에 102번 저장이 이어졌다. C의 101번과 D의 100·200번 감독자는 13:19에 준비 시간 초과였다.
- B는 구형 B/95 실행본에 없는 `results-context.capture-lock`을 정비 검사기가 요구해 마감 검사에서 중단됐다. 구판은 로컬 프로세스 10개 종료와 4개 채널 송신 완료를 기록했다. 후보 적용 저널은 없고 원래 제어 서비스는 13:07:09, 자동 판단기는 13:07:16에 복귀했다. B의 새 감독자 4개가 모두 대기인 상태에서 기존 제품 60파일 전환 계획을 다시 검증했다. 원본 체크아웃의 `tmp_test_dirs/wed-recovery-control-20261207-H8NCG2Sk`에 추론 측정, 첫 사건 영수증, 미니PC 후속 저장 대조가 있다.
- 13:23 수정한 B 검사기로 구판의 실행 파일·명세 지문, 실제 종료, 미니PC 영수증 18,342건과 A/101의 첫 사건을 재검증했다. 백업 대상은 5개 파일(551,887,789바이트)이었다. 잘못된 표지·변조된 영수증·중복 요청 거부와 분리된 파일로 백업하는 시험도 통과했다. B 운영 교체와 교체 후 승인 응답 검사는 물리 터미널에서 정비를 다시 실행한 뒤 판정한다. 증거는 원본 체크아웃의 `tmp_test_dirs/wed-b-recovery-20261207/repair-0LIe1P/pre-release.json`과 같은 경로의 `test.log`다.
- 개발 Jetson은 12:45:46 KST에 다시 부팅했고 중계 컨테이너는 12:47:32에 시작했다. 리셋 레지스터 값은 `SYS_RESET_N`이었다. 이전 부팅 저널이 없어 원인은 미확정이다. 12:54에 SSH로 조회한 A/B/C/D와 시험 미니PC는 모두 이전 부팅 상태였다. 노드 8개 서비스는 active였고 네 카메라 담당 감독자는 모두 `readiness_timeout`이었다.
- 13:05 시험 미니PC 브라우저에서 11.20초간 표시 FPS는 100/101/102/200번 순서로 18.72/22.01/21.68/15.08이었다. 네 카메라 직결, 음성 트랙 0개, PTZ 180도 보정, 각 채널 RTP 손실 증가 0을 확인했다. B/C/D에서 담당 중계의 RTSP 영상 버퍼를 받았고 D 100번만 첫 시도 실패 후 재시도에 성공했다. B에서는 준비한 102번 직결 입력으로도 영상 버퍼 3개를 수신했다. 미니PC의 마지막 영수증 파일 수정 시각은 11:31:09였다.
- B 102번의 활성화 후 사건 18,342건(2,245묶음)은 원장, 송신 확인, 미니PC 보관 파일의 해시가 모두 일치했다. 활성화 전 4건은 B에 보존됐다. C/D 3채널의 보관 사건 63,260건(10,371묶음)도 독립 대조했다. A는 후보 송신기 4개와 승인 응답을 다시 확인했다. B는 원래 제어기·감독자 5개와 60파일 전환 사전검사를 통과했다. B 물리 터미널용 정비 도구를 설치하고 개발 단말 단절, 만료·중복 요청, 부분 교체 차단을 모의 검증했다. B의 실제 전환과 신규 사건 저장 확인은 대기 중이다.
- 증거는 원본 체크아웃의 `tmp_test_dirs/field-baseline-20261207-DVla4Q/stage-b-observers/second-boot-fps.json`, `tmp_test_dirs/wed-b-recovery-20261207/repair-0LIe1P/pre-live.json`, `tmp_test_dirs/wed-cd-recovery-20261207/current-proof.json`에 있다.

- B 정비는 11:30:42 KST 자동 판단기를 정지한 단계에서 중단됐다. 기존 오케스트레이션의 PID와 구판 파일은 유지됐고 B용 적용 저널은 없었다. 개발 Jetson의 부팅 시각은 11:33:55였고 중계 컨테이너는 11:57:02에 기동했다. 이전 정비 명령이 참조한 개발 Jetson의 임시 디렉터리는 사라졌다. A의 새 송신기 4개와 승인 API 응답은 재확인했다.
- 12:10 시험 미니PC의 실제 관제 4분할은 8.88초 동안 100/101/102/200번이 각각 28.93/30.17/29.84/15.20 FPS로 표시됐다. RTP 손실은 0이었다. B/C/D에서도 각 담당 채널의 개발 중계 RTSP 주소에 DESCRIBE 200 및 영상 버퍼 수신을 확인했다.
- B 자동 판단기는 12:15:21에 다시 기동했다. 그러나 네 채널 모두 원장상 기존 담당에서 감독자가 `readiness_timeout`이었고 운영 AI 카운터를 읽을 수 없었다. 12:18:05까지 11:30 이후 미니PC 저장 22묶음·149건의 원문과 영수증이 일치했고, 마지막 저장 11:31:08 이후 신규 보관은 0건이었다. 저장 공백 동안 발생한 실제 사건 수는 확정할 수 없다. 검증 원본은 원본 체크아웃의 `tmp_test_dirs/field-baseline-20261207-DVla4Q/reboot-*`에 있다.

## 2026-12-07 · 출고 후보 네 장비 설치 예행과 운영 기준선

- 11시대 KST에 네 장비의 별도 디렉터리에 같은 출고 tar `2aed425cd785`를 정식 설치했다. 4/4 `POLICY_OK`, Python 243개 목록 `decbbd29fbb8` 일치. 설치 전후 8개 서비스의 PID·기동 시각과 기존 제품 명세를 대조했다. 당시 운영 제어기 4개와 송신기 16개에는 새 송신 승인 기능이 없었다.
- 네 중앙 조회가 일치했고 각 담당의 추론 카운터가 증가했다. 100번 D/124, 101번 C/124, 102번 B/95, 200번 D/91. 60초간 채널 순서대로 1차 추론 입력은 14.61/14.70/14.26/14.78 FPS, 추론은 4.86/4.89/4.74/4.93 FPS였다. B/C/D의 입력은 개발 중계였고 `DS_PRIMARY_INTERVAL=2`였다. A의 입력 네 개는 카메라 직결이고 담당은 0개였다.
- 미니PC 실제 관제에서 임시 Firefox로 60.73초 동안 측정한 표시 평균은 13.80/17.12/16.94/15.02 FPS, 10초 창 최저는 10.77/14.00/13.71/14.14였다. 네 직결 카메라 소켓의 수신 바이트가 증가했다. 57초 간격의 두 관측에서 영수증이 18개 늘었고, 각 채널 최신 사건 파일·첨부와 영수증 해시가 두 번 모두 일치했다. 시험 장비의 저장소는 OS 디스크 `/dev/sda3`였다.
- 전원 모드는 네 대 모두 30W였다. 7개 순간 표본에서 GR3D 부하는 B 0~97%, C 0~67%, D 0~99%로 변했다. 이 표본이 보여 준 직접적인 추론 빈도 제한은 운영 입력의 1/3 설정이다. 전력 제한을 바꿨을 때의 효과는 이번 시험에서 측정하지 않았다.
- A에서 카메라·미니PC·다른 etcd 멤버로 가는 경로가 모두 `eno1`을 사용했다. 실물 시험에서는 A와 로컬 카메라·미니PC 접속을 유지한 상태에서 폴 간 정족수 연결만 끊어야 한다. 이번 실측 자료는 원본 체크아웃의 `tmp_test_dirs/field-baseline-20261207-DVla4Q/`에 보관했다.
- A 사전검사에서 중앙 revision 361521, 소유·인계 대기 0개, 기존 엔진과 감독자 4개를 확인했다. 후보 전환 대상은 21개 파일이다. 기존 운영 API는 취소된 100번의 128세대 송신 승인 조회에 404를 반환했다. 새 래퍼는 같은 조회에서 200·`unverified`·`last_sequence=null`을 받고 실제 송신기 4개의 실행 경로·해시·권한 설정을 확인한 뒤 자동 판단기를 재개한다. 비대화형 SSH 계정의 서비스 정지 권한 조회가 비밀번호를 요구해 A 터미널 실행을 요청했다.
- A 운영 전환 후 11:22 KST에 제어기·자동 판단기가 모두 active였다. 4개 실제 송신기의 지문·설정을 확인했고 독립 재조회도 취소된 100번/128세대에 200·`unverified`·`last_sequence=null`을 반환했다. 기동 중 10회 재시작했다. 격리 환경에서는 기존 포트 사전검사의 TIME_WAIT 충돌을 재현했다. 현장 최초 오류는 OSError만 남아 실패 포트와 원인은 확정할 수 없다.
- B의 비활성 후보는 60개 파일 전환 예행에 통과했고 기존 102번 세션에서 미니PC 보관 사건 17,814건의 증거를 확인했다. A 전환 후 100번 D/124에 대해 A/129 복귀 준비가 생겼다가 11:25:14 조회에서는 사라졌다. 네 담당 모두 기존 배정이었다. C/D는 장비별 원래 엔진 경로·SHA를 보존하는 조건으로 부분 실패 후 재시도와 원복을 모의 검증했다.
- A/129는 중앙에서 취소됐다. 11:22:25~11:24:51에 A가 생성한 사건 98건의 원본 SHA를 확인했다. 그중 96건은 미승인 보존 처리됐고 2건은 활성화 전 순번이었다. 11:20~11:28:30 미니PC에서 157묶음 1,223건의 영수증과 원문을 대조해 A/129 게시 0건을 확인했다. A가 촬영하던 동안 정식 담당 D/124가 촬영한 103건이 보관됐다. 이 실측은 준비 배정 취소에 해당한다.
- 200번의 복귀 준비도 끝난 뒤 11:29:19 B 사전검사가 다시 통과했다. 102번 B/95의 기존 11,988건 및 추가 6,221건이 미니PC 보관 자료와 일치했고, 가동 중인 마지막 128개 순번은 정지 후 다시 검사한다. 개발 PC 터미널에서 B 관리자 인증을 직접 입력하는 정비 절차를 요청했다.

## 2026-12-07 · A 엔진 경로 보정과 자동 복귀 시험

- 최종 송신기 `70d42442`, 중앙 저장소 `0e3ec0f7`. 같은 실행본으로 AGY 원본 19/19, 추가 5/5, 제품 회귀 291/291 통과. 격리 패키지 압축본을 다시 풀어 외부·kit 체크섬과 Python 기준 목록 243개, 변경된 실행본·설치 오버레이를 대조했다. 정적 AGY 코드 리뷰는 시간 초과로 새 답변을 받지 못했다.
- 송신 단계 장애 대피 보완. 사용자가 정한 (가)에 따라 미승인 원본을 보존·공개 제외하고, 유효한 고정 묶음만 자기 제어기를 거쳐 게시한다. 정상 인계는 원장 마감 순번, 무선 대피는 같은 담당 전환에서 고정한 중앙 관측 순번을 사용한다. 원본 4폴 시나리오를 로컬 HTTPS 제어기에 연결한 시험에서 S4·T3의 옛 담당 사건이 0건이 됐다. 16채널 단절·복구 시험에서 게시 대상 48건이 각 1회, 단절 중 새 게시 0건이었다. 종료 세션의 대기열·저장 확인·원본 보존을 따로 검사하며, 종료 송신 중단 후에는 다음 세션부터 확인한다. 이번 변경은 개발 작업본·격리 패키지에만 반영했다.
- 현장 조건은 새 대역·신규 etcd, 4대 동시 신판, 폴 간 AP 무선 브리지다. 개발 작업본 `codex/candidate-event-fence-20261207`에서 옛 담당의 복구기가 중앙 퇴역과 같은 로컬 세션을 대조해 촬영을 마감했다. 격리 미니PC 일반 탐지 목록에서 기존 마지막·새 담당 첫 사건은 각 1건, 마감 관측 뒤 옛 담당 사건은 0건이었다. 기존 담당이 정족수를 못 보는 원래 S4는 늦은 사건 2건, 4폴 T3는 대피한 4채널 각각 1건을 게시했다. 출고 전 송신 묶음의 소유권과 승인 순번 상한을 검증해야 한다. 실장비 적용은 보류 중이다.
- D4 정상 인계 시험에 실소스 원장을 연결했다. D3는 중앙 응답 유실 직후 실제 담당을 다시 판정해 정족수가 회복된 경우 촬영을 재개하고, 확인할 수 없으면 미확정 표지를 유지한다. 후보의 상주 데몬·수동 대피 시험은 보고 단절 기본값 5초를 공유한다. 현장 임계값은 AP 재가입 오대피 및 실제 단전 후 첫 유효 사건 저장 시간으로 보정한다.
- 제품 회귀시험 5개 파일 216개 통과, AGY 원본 시나리오 19개 중 17개 통과·S4/T3 실패. 추가 시험에서 A의 중앙 퇴역 관측 직전 대기열에 적재한 사건 1건이 마감 뒤에도 게시됐다. 송신 승인 검증에 종료 세션과 대기열 재전송을 포함한다.
- 08:22:03 KST A의 오케스트레이션, 08:22:10 자동 판단기가 기동했다. 운영 Python 243개의 해시 목록이 후보와 일치했다. 네 채널 모두 직결·RTSP/TCP·디코더 간격 3·PGIE 간격 0 설정을 확인했다.
- A의 100번과 200번 후보 프로세스는 각각 원본 카메라의 554 포트에 직접 연결했고, DeepStream UID 1·2가 연 경로와 엔진 파일 SHA가 해당 manifest와 일치했다. 서로 다른 10.17초·10.18초에 주 추론이 각각 100프레임(9.83 FPS)·101프레임(9.92 FPS) 증가했다. 100번은 같은 창에서 헬멧 텐서 100프레임/127객체, 200번은 별도 10초에 59프레임/59객체였다.
- 원장상 담당은 100번 D/124, 101번 C/124, 102번 B/95, 200번 D/91로 유지됐다. B·C는 중앙 전환에서 `invalid_fields`, D 100번은 기존 담당의 영수증 확인 단계에서 150초 후 시간 초과로 후보를 정리했고 200번도 같은 단계에서 `owner_store_unavailable`가 기록됐다. 시계 차이를 보정해 양쪽 추론 수가 모두 증가한 2초 구간은 관측 중 100번 50개, 101번 1개, 200번 75개였다. 운영 중 후보 예열과 중앙 담당 승격 시점은 별도로 판정한다.
- 08:22~08:27에 확정된 사건 454건 모두 미니PC의 영수증과 저장 파일이 일치했다. 이 중 중앙 승격이 취소된 A 100번(epoch 128)의 79건과 200번(epoch 95)의 5건이 일반 탐지 사건으로 색인됐다. 미니PC 인증 API에서도 84건 모두 조회됐다. A 100번 2건·101번 1건은 로컬 활성화 전 생성돼 08:32에도 대기 중이었다. 동일 장면의 의미상 중복은 확인하지 않았다. 기존 기록을 보존한다.
- 08:27 이상 09:08 미만 구간을 추가 대조했다. 확정 사건 5,776건이 미니PC 667개 배치의 영수증·본문과 일치했다. 이 중 08:27:45~08:27:54에 같은 A 200번 후보(epoch 95)가 보낸 4건이 일반 탐지로 색인됐고 인증 API에서 4건 모두 조회됐다. 두 구간에서 확인된 미승격 후보의 게시 건수는 100번 79건·200번 9건으로 총 88건이다.
- B·C 운영 제어기의 구버전은 기존 사건 송신 마감을 요구하는 필드를 지원하지 않는다. D는 해당 필드를 인식하지만 임시 원장 객체에 원본 경로 속성이 없어 503을 반환했다. 동일한 전환 요청을 각 장비의 제품 사본으로 재현했고 수정 후보에서는 원장 마감 확인 후 커밋됐다. 운영 담당은 4채널 모두 이전 세대를 유지했다.
- 미니PC의 기존 관제에서 120.6초간 실제 표시 FPS 평균은 100/101/102/200번 순으로 24.33/26.27/26.04/14.98, 10초 창 최저는 18.38/21.11/21.16/14.82였다. 네 스트림 RTP 손실과 시스템 UDP 버퍼 드롭 증분은 0, PTZ의 키프레임 요청은 121회였다. 네 카메라의 RTSP 직결 소켓, 활성 음성 0개, PTZ 180도, 확대 후 4분할 재개 3/3을 확인했다. B의 카메라망 주소에서 100·101·102번 OPTIONS가 200, PTZ 200번은 실제 프로필 OPTIONS가 200이었다. PTZ의 일반 루트 URI는 응답하지 않아 TCP 연결만으로 판단하지 않았다.
- B 102번의 기존 세션(epoch 95)에서 순번 7~230006까지 23만 건이 연속이었다. 관측 218,012건 외 사건 11,988건을 미니PC 배치 1,509개와 대조해 원문·영수증·manifest 해시가 모두 일치했다. 이 중 3건은 소유 시작 전에 저장된 이력으로 별도 구분한다. 이후 정비 시에는 이 기준점 다음부터 실제 종료 경계까지 추가 대조한다.
- 사용자가 B 한 대에서 102번 AI가 잠시 중단되는 정비를 승인했다. 기존 담당 사건의 송신 마감과 원상복구를 격리 검증한 후 B를 정비하고 분석 중단 시간을 측정한다. C/D 운영 변경과 출고 판정은 보류한다.

## 2026-12-04 · RC2 대표 1폴 실장비 시험

- 17:42~17:47 KST 구간에 기존 담당 노드가 생성·확정한 사건 571건 전부가 미니PC에 보관됐다. 18:02까지 저장된 85개 배치에서 영수증 인덱스와 배치 영수증, 파일·사건 본문 해시, 송신 manifest 및 세션·epoch를 대조했다. 100번은 D(epoch 124) 175/175건, 101번은 C(epoch 124) 126/126건, 102번은 B(epoch 95) 234/234건, 200번은 D(epoch 91) 36/36건이었다. 중복·불일치·미확정 건은 0건이었다. 이 구간 A에는 생성·확정한 행이 없었고 인계 중 추론 공백은 별도 시험이 필요하다.
- 엔진 경로 수정본으로 USB 후보를 다시 조립했다. Jetson 아카이브 SHA-256은 `6bf1f7d14e43ef3d091c932838cfdd8ac94e45e61ac964b6a67c7b03b45b791a`, 전체 USB 명세 SHA-256은 `2108dcccaaaa3738a8a93de6085eda235b55e88592aa49344fbf2e94fde7aea6`다. USB 별도 시험 폴더에서 세 번들의 체크섬, 50대역 예시 4폴 설치 명령과 미니PC 임시 홈 설치를 확인했다. 네 노드용 모의 설치에서 공통 소스 243개가 일치하고 UID 1·2에 각 manifest의 엔진 경로가 전달됐다. A에서는 수정본을 별도 경로에 준비했다. 18:00 원장 조회에서 100·200번은 D, 101번은 C, 102번은 B에서 모두 같은 세션으로 가동 중이었다. 조회 당시 인계 대기 채널은 0개였다. A에서 보정 적용 후 두 엔진의 운영 로드를 확인하는 절차가 남았다.

- 17:41:32/17:41:41 KST A의 오케스트레이션·자동 서비스가 차례로 재기동했다. 저널 54개 항목과 제품 소스 243개, 네 manifest의 공통 main/헬멧 엔진 경로·SHA, 카메라 0600 직결 입력과 TCP/디코더/PGIE 설정을 실파일에서 확인했다. OS 재부팅은 없었다. 실제 자동 복귀에서 100번 SGIE가 공통 설정의 이전 상대 엔진 경로를 열어 `NVDSINFER_CONFIG_FAILED`로 준비 실패했다. 100번은 D에서 계속 실행했고, 동시 수동 102번 요청은 `target_preparation_in_progress`로 거부돼 B 소유권을 유지했다. B의 102번은 209.5초간 1,485프레임 추론 증가가 확인됐다. 소유권·운영 복귀 합격은 보류한다. 앞선 30W 성능 실험은 장비별 엔진 경로가 이미 설정된 격리 실행이므로 공통 제품의 실제 엔진 로딩도 별도 확인해야 한다.
- A의 최종 고정 배치 1 후보를 42초 예열 후 4채널 180초 추가 관측했다. 720개 채널·초 중 추론 카운터 정지 또는 마지막 프레임 나이 1초 초과는 0건, 나이 최댓값은 0.239초였다. 앞선 240초 관측의 200번 최대 나이 7.975초는 발생 시점이 없어 원인을 특정하지 못했다. A에는 검증된 엔진을 원래 파일과 다른 위치에 보관했다(SHA-256 `feb69d0f1c0003d62162ee42147c5301a3be01012a2fcfb46887a0062048e7b7`). 17:38에 정식 동등성 도구가 A에서 4.3초 만에 같은 결과를 재현했다.
- 물리 USB의 세 번들을 해제해 예시 50대역 24개 장비(카메라 16개)의 고유 주소와 폴별 설치 명령 8개를 검증했다. 임시 홈에서 미니PC를 실제 설치해 `POC_MINIPC_READY`와 비공개 카메라 설정 권한을 확인했다. RC2.2 설치기는 RC2.1 웹과 동일한 내부 콘솔을 포함한다. 장비별 RTSP 계정과 운영 원장은 USB에 넣지 않는다.
- 시험 미니PC 실제 `:8443`에 RC2.2 USB의 웹 릴리스 `four-pole-web-20261204-rc2.1`을 적용했다. 웹 서비스만 갱신했으며 TLS·MediaMTX PID와 부팅 ID, 기존 4개 카메라 경로, 사건 영수증 8건, 장비 자격 파일이 유지됐다. Jetson A의 4채널 AI 시험과 겹친 121.46초 동안 100/101/102/200번 평균 표시 FPS는 19.46/21.60/21.83/15.05, 각 10초창 최저는 14.14/15.44/17.48/14.05였다. 각 10초창 평균 수신→표시의 최댓값은 0.525/0.680/0.608/0.330초였다. 확대했다 닫을 때마다 상세 640×480·배경 재생 0·네 영상 실제 프레임 증가를 3/3 확인했다. 네 수신기의 RTP 손실 증분 0, 시스템 전체 UDP 버퍼 드롭 1, PTZ PLI 증가 123을 기록했다.
- A에서 같은 원본 ONNX를 FP16 고정 배치 1로 최적화해 독립 실행을 비교했다. 30W에서 240초 동안 100/101/102/200번 평균 추론 FPS는 8.77/9.94/9.93/10.07, 최저 10초창은 6.99/9.61/9.47/9.90이었다. 96개 구간 모두 6 FPS 이상이었고, 100번의 4.35~5.00명 구간도 기준을 넘었다. 기존 평가셋 100장·정답 352개에서 기존·후보의 helmet/head별 TP·FP·FN이 일치했다. 엔진은 각 장비에서 따로 검증하며 후보 실측과 운영 전환은 별도다. 사용자가 A부터 기존 엔진을 보존한 순차 적용을 승인했다.
- A의 실제 팬은 926 RPM이었고, 현재 30W와 50W의 TPC 마스크는 각각 240과 0이었다. NVIDIA의 전환 조건상 재부팅이 필요해 이번 무재부팅 30W 시험에서는 전원 모드를 유지했다.
- RC2.1 웹을 같은 미니PC의 격리 루프백 포트에서 실제 카메라 중계와 연결했다. 브라우저로 제공된 JS의 SHA-256이 USB 패키지와 일치했다. 121.31초 동안 표시 평균은 18.00/20.38/20.70/14.98 FPS, 각 10초창의 최저는 14.07/16.60/16.09/14.35 FPS였다. 채널별 수신→표시 최장 10초 평균은 0.438/0.628/0.633/0.497초였다. RTP 손실·미니PC UDP 수신 버퍼 드롭 증분은 0, PTZ 키프레임 요청은 122건이었다. PTZ를 세 번 확대해 배경 플레이어 0개, 상세 640×480 및 180도 회전을 확인했고, 세 번 모두 닫은 뒤 네 채널에 영상 프레임이 다시 표시됐다. 4분할 관제와 별개로 A 단독 4채널 다인 장면 및 실제 운영 소유권 인계는 계속 시험 중이다.
- 기존 시험 구성의 etcd 사전 점검에서 RC2 코드에 들어 있던 이전 클러스터 ID와 현 3멤버의 상태 응답이 달랐다. A/B/C/D 제한 계정으로 읽은 12개 상태 응답이 기존 노드 설정과 일치했다. 기존 원장을 유지하는 수정 및 검증 전까지 Jetson 운영 전환을 보류한다.
- 실장비 네 대의 별도 경로에 USB 후보 `3c48439e2078`을 차례로 설치했다. 정식 설치기·현행 test-4 호환 검사에서 네 대 모두 같은 Python 파일 243개를 검증했다(목록 SHA-256 `949478badd469a8d4954c89b87e9e3aa62ab8443420ff0c1e3d66582c3f895eb`). 각 장비의 기존 4개 미니PC 송신 경로를 검증했고, 직결 입력은 별도 0600 파일로 준비했다. 운영 소유권·제어 원장과 Jetson 서비스는 계속 기존 버전이다.
- 미니PC 실제 관제에 USB RC2를 설치해 기존 TLS·조회 인증과 사건 영수증 원본 표본 8건을 대조했다. 17:08:57~17:09:09 KST 수신된 4채널별 최신 사건 각 1건은 양쪽 영수증·manifest·원본 파일 크기와 SHA-256이 일치했다. 연속 영상 녹화는 범위 밖이다.
- 미니PC 실제 화면을 120.94초 관측했다. 평균 표시 FPS는 100/101/102/200번 순서로 16.65/18.97/18.72/14.99였고, 10초 최저는 9.83/12.75/11.65/12.80이었다. 채널별 수신→표시 최장 10초 평균은 0.584/0.802/0.819/0.633초, RTP 손실 증분은 모두 0이었다. 시스템 UDP 수신 버퍼 드롭 501건과 200번 PLI 121건이 있었다. PTZ 상세는 640×480·180도 회전, 배경 연결 0개였다. 닫은 뒤 100번이 25초 이상 0×0인 사례와 후속 4채널 정상 복귀를 모두 관측해 지연 타일만 한 차례 재연결하는 수정을 별도로 시험한다.
- 같은 시간 A의 30W GPU에서 직결 원본 4개를 분리된 실행 환경으로 추론했다. TCP·디코더 3프레임당 1개·PGIE interval 0·헬멧 유지 조건에서 240초 평균은 6.17/8.07/7.87/9.58 FPS, 최저 5.21/7.79/7.69/8.39였다. 100번이 24개 구간 중 9개에서 6 FPS에 미달했다. GPU 평균 99%, 최고 49°C. 같은 설정으로 100·102 두 채널만 구동한 별도의 120초 관측은 평균 10.04/9.89, 최저 9.91/9.80이었다. 기존 운영 중계·기존 추론 설정으로는 B(102)·C(101)·D(100/200)에서 1분간 각각 평균 4.44/4.56/4.52/4.56 FPS였다. 운영 장애 복귀와 같은 장면에서의 인식 품질 검증은 남았다.
- 미니PC의 유선 프로필에서 `ipv4.method=auto`와 영구 보조 주소 `192.168.0.61/24`를 확인했다. 사용자 서비스의 `Linger=yes`도 확인했다. 재부팅 검증은 남았다. 대기 Jetson B·C·D는 각각 임시 주소 .0.52/.53/.54에서 네 카메라 TCP 554로 직접 연결해 RTSP OPTIONS 12건 모두 200을 받았다.
- 카메라가 이미 제공하는 PTZ 보조 프로필 중 320×240·15 FPS를 격리 4분할에서 시험했다. 120.54초 평균 표시 FPS는 100/101/102/200번 순서로 20.83/22.95/22.87/15.02, 최저 10초창은 14.44/16.79/16.88/14.47이었다. 각 10초창의 브라우저 수신→표시 평균은 모두 0.63초 이내, 200번 전체 평균은 0.16초였다. 네 채널 RTP 손실 증분은 0이었으나 200번 키프레임 요청 122건과 디코더 프레임 버림도 관측됐다. 촬영→표시 지연과 물리 모니터 화질은 별도다.
- 카메라 인코더 설정을 유지하고 후보에서 PTZ 4분할과 상세 재생 경로를 분리했다. 확대 중 배경 WebRTC 연결은 닫고 모달 종료 시 복원한다. 기존 경로 전용 카메라, 동일 출처 경로 검증, UI 확대/복귀 회귀를 통과했다. 기존 운영 관제와 출고본 기능 대조 및 최종 USB·재부팅 인수는 진행 중이다.

## 2026-12-04 · 0대역 카메라 직결 시험

### 시험 미니PC의 실제 관제 전환

- 미니PC `.136:8443/console`의 영상 중계를 미니PC 안으로 옮겼다. 전환 전에 카메라 네 대의 H.264 보조 스트림을 각각 열었다. 전환 후 실제 Firefox 4분할을 연 상태에서 MediaMTX 프로세스가 `192.168.0.61`에서 `.0.100/101/102/200:554`로 맺은 TCP 연결 네 개를 확인했다. Jetson A에서도 관리망으로 같은 콘솔에 접속해 HTTP 200을 받았다.
- WHEP 음성 수신 협상을 비활성화했다. 실제 4개 수신기 모두 활성 음성 트랙과 음성 RTP 통계가 0이었다. PTZ인 `camera_200`의 라이브 영상 요소에만 180도 회전이 적용됐고 다른 영상 세 개와 관제 조작부의 회전은 없었다. Jetson의 200번 AI 입력에는 이미 180도 보정이 설정돼 있었다.
- 관제 전환 직후와 재접속 후에 각각 약 62초간 측정했다. 표의 지연은 브라우저에서 프레임이 수신된 시점부터 표시까지의 표본 가중 평균이다. 양쪽 시험 모두 네 수신기의 RTP 손실 증분은 0이었다.

| 카메라 | 평균 표시 FPS 1차 / 재접속 | 10초창 최저 FPS 1차 / 재접속 | 수신→표시 평균 1차 / 재접속 |
| --- | ---: | ---: | ---: |
| 100 | 13.64 / 15.28 | 10.83 / 12.55 | 0.45 / 0.40초 |
| 101 | 15.90 / 17.39 | 12.90 / 13.41 | 0.55 / 0.60초 |
| 102 | 15.62 / 16.76 | 12.46 / 13.22 | 0.62 / 0.58초 |
| 200 | 14.92 / 16.98 | 9.44 / 13.51 | 14.57 / 13.81초 |

- 최종 프록시에서 같은 Firefox로 4분할을 61.10초 재생한 뒤 같은 PTZ의 단독 플레이어를 60.43초 재생했다. 4분할은 100/101/102/200번 순서로 평균 19.13/21.23/21.18/9.71 FPS, 수신→표시 0.31/0.37/0.34/9.00초였다. 200번의 최저 10초창은 2.77 FPS였다. 단독 플레이어는 평균 29.99 FPS, 수신→표시 0.057초, 10초창 최저 29.82 FPS였다. 두 화면 모두 200번에 180도 회전이 적용됐다. 시험은 미니PC의 헤드리스 Firefox에서 진행했다.
- 세 번의 4분할 시험에서 200번 수신기의 PLI(키프레임 요청) 증가량은 37/42/63건, 다른 세 채널은 각 시험에서 0건이었다. 전 채널 RTP 손실 증분은 0이었다. 다음 비교는 4분할에서 PTZ의 디코딩과 표시가 밀리는 구간을 구분하는 것이다. 단독 화면의 측정값은 `/webrtc/camera_200/`에서 재현할 수 있다.
- 추가 4분할 20초창에서 프레임당 평균 디코딩은 200번 34 ms, 다른 세 채널 42~47 ms였다. 수신 버퍼 체류는 200번 2.13초(브라우저 목표 0.15초), 나머지 0.28~0.50초였다. 200번에서 키프레임 요청 16건, 나머지에서 0건, 모든 채널에서 RTP 손실 증분 0건을 확인했다. 4분할일 때 200번 수신 버퍼에 대기가 쌓이는 것은 재현됐다. 대기를 유발하는 정확한 조건은 추가 확인이 필요하다.

- 운영 반영 범위는 시험 미니PC 한 대다. 카메라 주소·접속 정보는 사용자 전용 tmpfs의 MediaMTX 설정에만 추가했다. `cctv-direct-view-pilot.service`와 `cctv-minipc-tls-proxy.service.d/90-cctv-direct-view-pilot.conf`는 런타임 설정이다. 영구 프록시와 사건 저장 경로는 기존 설정을 사용한다. 재부팅하면 기존 개발 중계로 돌아가며 현재 카메라망 보조 주소도 임시 설정이다.
- 기술 검토에서 지적한 회전 설정 누락 시 기본 동작, SDP 요청 길이 재계산, HEAD 응답 본문 검증을 반영했다. 시험 미니PC 프록시와 전용 브랜치의 소스는 `c4149bf` 기준이다. Ruff 및 프록시·현장 설정·미니PC 설치 테스트 11건 통과. Antigravity 최종 코드 재검토에서 추가 지적은 없었다. USB 출고본에는 아직 반영하지 않았다.

### 직결 전환 전 격리 시험

- 사용자 적용 전에는 A와 미니PC에서 4개 카메라의 TCP 554 연결이 모두 만료됐다. 적용 후 A의 eno1에는 192.168.88.147/24와 192.168.0.51/24, 미니PC의 enp2s0에는 192.168.88.136/24와 192.168.0.61/24가 함께 있었다. 두 장비의 관리망 기본 게이트웨이는 192.168.88.254였다. 카메라망 주소는 임시 설정이다.
- 두 장비 각각에서 카메라 100·101·102·200에 직접 TCP 연결을 맺었다. 연결의 실제 출발지는 각각 .0.51과 .0.61이었고 RTSP OPTIONS 응답 8건 모두 200이었다. 두 장비가 camera_100의 자체 H.264 보조 스트림을 각각 약 12초간 수신해 영상 접근 단위 384개씩을 셌다. 개발 중계 .176을 경유하지 않았다.
- 미니PC 격리 관제 콘솔에서 100번 자체 보조 영상을 640×480으로 실제 재생했다. 30.24초간 Firefox에 848프레임이 표시돼 28.04 FPS였다. 이 단일 화면의 RTP 손실과 수신 소켓 드롭 증가량은 0이었다. A는 100번 고화질 원본도 12초간 384개 영상 접근 단위를 받았다. A에서 미니PC의 8443번 포트, 미니PC에서 A의 18443번 포트로 기존 88대역 TCP 연결이 유지됐다.
- 운영자가 지정한 카메라별 기존 RTSP 계정으로 조회해 4대 모두 자체 H.264 보조 프로필을 열었다. 미니PC 격리 콘솔의 MediaMTX 소켓 4개는 .0.61에서 각 카메라의 TCP 554로, 같은 시간대 A의 수신기 소켓 4개는 .0.51에서 각 카메라로 직접 연결됐다. 개발 PC는 SSH로 시험을 시작한 뒤 영상 전송에는 참여하지 않았다. 시험용 MediaMTX 설정은 메모리에만 전달했다.
- 아래 브라우저 표시는 Firefox 4화면 약 92초 평균이다. A의 수신율은 시간이 겹치는 85초간 1920×1080 H.264 원본의 영상 접근 단위를 센 값이다. 이 수신기에서는 AI 모델을 실행하지 않았다.

| 카메라 | A 원본 수신 FPS | 미니PC 보조 해상도 | 실제 표시 프레임 | 표시 FPS | 브라우저 평균 지터 버퍼 체류 |
| --- | ---: | --- | ---: | ---: | ---: |
| 100 | 31.98 | 640×480 | 1,572 | 17.10 | 305 ms |
| 101 | 29.58 | 640×360 | 1,736 | 18.89 | 433 ms |
| 102 | 29.92 | 640×360 | 1,727 | 18.79 | 458 ms |
| 200 | 33.00 | 640×480 | 1,669 | 18.16 | 12,932 ms |

- 네 화면의 RTP 손실 증분은 모두 0이었다. 평균 버퍼 체류는 WebRTC 통계의 누적 지연 증분을 방출 프레임 증분으로 나눈 값이다. 카메라 촬영 시각에서 화면 표시까지의 종단 지연은 이 시험으로 판정할 수 없다. [W3C WebRTC 통계](https://www.w3.org/TR/webrtc-stats/#dom-rtcinboundrtpstreamstats-jitterbufferdelay)
- 101·200번 타일 위치를 교환하고 자체 보조 영상 4개를 120.51초간 재생했다. 각 타일의 10초 측정창 12개에서 최저 표시 FPS는 100/101/102/200번 순서로 10.18/11.17/10.97/10.84였다. 200번은 바뀐 위치에서도 지터 버퍼 평균 체류가 12.15초였다. 브라우저 프레임 콜백의 수신→표시 시간은 10초창 평균 4.05~23.48초였고, 다른 채널은 0.28~0.69초였다. 같은 때 A가 받은 네 보조 스트림의 RTP 시계는 약 120초의 실제 시간과 0.02초 이내로 일치했다.
- 다음 120초 시험에서 200번만 등록된 1080p 원본으로 바꾸자 해당 타일은 평균 3.57 FPS, 수신 소켓 드롭 19,917개, 지터 버퍼 평균 체류 9.93초였다. RTSP 트랙 확인 결과 200번의 주·보조 영상 모두 PCMU 음성을 포함했고, 나머지 세 카메라의 보조 영상에는 오디오 트랙이 없었다.
- 200번을 자체 보조 영상으로 복원하고, 같은 격리 콘솔의 해당 WebRTC 재생기에서 오디오 수신 요청만 제외했다. 변경 전 브라우저가 실제 오디오 바이트를 받았고 재접속 후에는 SDP 오디오 제안이 없으며 수신 통계에 영상만 있음을 확인했다. 120.40초 동안 200번은 평균 30.68 FPS, 최저 10초창 19.58 FPS, 지터 버퍼 평균 체류 1.89초였다. 마지막 10초창의 브라우저 수신→표시 시간은 평균 0.83초였다. 같은 구간 나머지 세 화면의 평균은 20.80~23.02 FPS였다. 카메라와 운영 콘솔은 변경하지 않았다.
- 같은 위치·보조 프로필·재접속 절차로 음성 트랙 수신을 복원했다. 120.25초간 200번은 평균 25.02 FPS, 지터 버퍼 평균 체류 11.56초로 지연이 재현됐다. 200번의 브라우저 프레임 콜백에서 직접 잰 수신→표시 평균은 음성 포함 12.26초, 영상만 1.82초, 음성 복원 11.48초였다. 세 구간에서 200번 RTP 손실 증분은 모두 0이었다. 4분할에서 해당 타일만 영상 트랙을 요청하는 방식을 출고 후보로 둔다. 현장 모니터와 일반 Firefox 세션에서 장시간 지연·화질을 확인한 후 운영 반영 여부를 정한다.

## 2026-12-04 · RC1 관제 4화면과 채널별 수신 손실

- 미니PC .136의 RC1 격리 설치에서 콘솔 로그인부터 HTTPS, MediaMTX, Firefox의 실제 영상 표시까지 확인했다. 해상도가 서로 다른 합성 입력 4개는 각각 의도한 화면에 나타났다. 개발 Jetson .176의 실제 카메라 4개도 모두 1280×720으로 재생됐다. 운영 사건 저장소에서 14:35 KST의 채널별 배치 1건씩 영수증 2부, manifest와 파일 크기·해시가 일치했다.
- 개발 중계의 고유 영상 PTS와 운영 Jetson의 1차 추론 카운터는 약 30초, 격리 Firefox의 표시 카운터는 약 61초간 측정했다. 당시 소유 노드는 아래와 같았다. 각 노드의 처리기 드롭 증분은 모두 0이었다.

| 카메라 | 운영 소유 노드 | 중계 출력 FPS | 1차 추론 FPS | 기존 표시 FPS | 시험용 미리보기 표시 FPS |
| --- | --- | ---: | ---: | ---: | ---: |
| 100 | D | 22.88 | 7.63 | 5.23 | 16.15 |
| 101 | C | 23.03 | 7.69 | 7.06 | 15.23 |
| 102 | B | 22.96 | 7.62 | 7.01 | 15.95 |
| 200 | D | 22.84 | 7.86 | 6.14 | 14.97 |

- 미니PC의 별도 RTSP/TCP 수신기는 30초간 채널별 초당 23.48~24.68개의 H.264 접근 단위를 받았다. 수신기의 RTP 지터 버퍼에서 손실·지연 도착·중복 증분은 모두 0이었다. 같은 장비 안의 MediaMTX → Firefox 구간에서는 ICE 포트와 브라우저 프로세스의 소켓 inode를 대조했다. 약 40초간 각 소켓의 드롭은 100/101/102/200번 순서로 5,278/21,110/21,779/20,231개 증가했다. 그동안 enp2s0의 송수신 드롭·오류 증분은 0이었다. WebRTC를 TCP 전용으로 설정한 별도 시험에서는 28초 내 네 화면이 재생되지 않았다.
- 개발 중계의 실영상으로 관제 전용 H.264 미리보기 4개를 임시로 만들었다. 해상도는 기존과 같은 1280×720, 목표 비트레이트는 채널당 1 Mbps였다. 첫 40초 시험에는 복제 프레임이 포함되어 표에서는 제외했다. 타임스탬프를 보존한 90.37초 재시험에서 인코더별 복제·드롭은 모두 0, 브라우저 표시는 채널당 14.97~16.15 FPS였다. Firefox 소켓 드롭 증분은 채널 순서대로 0/5/0/11개, WebRTC RTP 손실 증분은 모두 0이었다. 재인코딩으로 전송 타이밍과 영상 압축 특성도 달라졌다. 운영 Jetson 입력·전원·추론 주기 및 카메라 프로필은 그대로 유지했다. 시험용 프로세스는 종료했다.
- 개발 카메라에 ONVIF로 실제 프로필을 조회했다. 100은 H.264 640×480·1,024 kbps, 101·102는 H.264 640×360·1,000 kbps를 제공한다. 개발 Jetson에서 100의 보조 영상을 RTSP/TCP로 직접 수신해 고유 PTS 360개, 11.98초, 29.97 FPS를 측정했다. 101·102는 보조 스트림 RTSP에서, 200은 ONVIF 프로필 조회에서 인증 필요(401)를 반환했다. 현장에서는 미니PC의 MediaMTX에 실제 관제용 RTSP를 지정하고 Jetson은 분석 원본을 사용한다.
- 현장 예시 192.168.50.0/24로 RC1 설정을 생성해 4폴의 Jetson 4대·미니PC 4대·카메라 16대 주소가 중복되지 않음을 확인했다. 각 폴의 미니PC 페일오버 설정 생성과 Jetson·미니PC 설치 모의 실행이 통과했다. 개발망에서는 A와 미니PC에서 카메라 원주소 4개로의 TCP 554 연결이 모두 만료됐다. 현장 VLAN에서 직접 재생하는 시험과 A 단독 4채널 추론은 별도로 남는다.

## 2026-12-04 · 대표 1폴 현장 후보와 PoE 경로

- Jetson A eno1과 미니PC enp2s0의 IPv4 방식은 모두 DHCP(auto)이며 각각 192.168.88.147/24, 192.168.88.136/24였다. 두 장비에서 192.168.0.100/101/102/200 TCP 554는 모두 .88.254 게이트웨이 경유 타임아웃이었다. 같은 개발 Jetson에서도 출발지를 eno1의 .0.10으로 지정하면 네 카메라 모두 RTSP OPTIONS 200, 관리 주소 .88.176으로 지정하면 네 대 모두 타임아웃이었다.
- TTL=1 시험 데이터그램을 개발 Jetson의 카메라 NIC와 관리 NIC에 나눠 전송했다. A와 미니PC가 두 출발지의 패킷을 모두 수신했다. PoE 구간의 통신 가능성을 확인했고, 카메라와 두 시험 장비 사이의 유니캐스트 RTSP는 미확인이다. 기존 관리 IP를 유지하며 예약된 카메라망 주소 또는 승인된 라우팅 경로로 다음 시험을 진행한다.
- 별도 사이트 대역의 격리 ARM64 etcd 3멤버에서 TLS·인증·동시 CAS, 한 멤버 중단 후 읽기/쓰기, 재합류 후 이전 기록 확인이 통과했다. 새 원장 초기화 재실행도 같은 세대를 유지했다. Jetson A의 새 임시 설치는 POLICY_OK를 반환했다. A의 기존 모델을 검증해 합성 RTSP 입력으로 16채널 manifest를 만들고 설치본 main.py를 참조하는지 대조했다. GPU는 기동하지 않았다.
- 미니PC .136의 격리 설치에서 로컬 TLS·MediaMTX 준비 및 주 제어기와 3개 대체 제어기의 인증 경로·4채널 관제 설정을 확인했다. Jetson·현장 도구 회귀 107개, 후보 콘솔 API 24개가 통과했다. 실제 카메라 직결, 미니PC 4화면과 사건 영수증, 운영 장애 복귀, FPS 합격은 남아 있다. 전원 모드와 운영 주소는 유지했다.

- 관리망 A↔미니PC 각 20회 ICMP 손실 0%, 평균 0.85ms. 양단 NIC 오류·드롭 증분 0이다. 이 표본으로 영상 RTP 손실률을 판정하지 않는다.
- 바탕화면과 USB의 poc-release-20261204-rc1은 15개 파일을 각각 다시 읽어 검증했다. 두 SHA256SUMS.txt 해시는 7aee973725284c9a593782c7fe145f4599dae3e3d3c4ece042ba1d7d7fbb33eb다. Jetson 패키지 소스 커밋은 56f7150이다. Antigravity Neon XHigh의 망 설계 의견을 수신했다. 전체 변경분 코드 리뷰는 10분 만료로 응답이 없어 미완료다.

## 2026-12-04 · 개발망 4채널 관제·AI 복구

- 후속 계측에서 개발 중계의 RTSP 출력은 디코딩 없이 고유 영상 PTS를 50초간 집계했다. 100/101/102/200번 순서로 17.63/17.69/17.70/17.23 FPS였다. 같은 시간대 미니PC Firefox 4분할 화면은 30초간 7.34/8.81/8.21/8.87 FPS였다. RTSP 출력과 WebRTC 표시 사이의 차이가 확인됐으며 어느 단계에서 프레임 수가 줄었는지는 별도 수신·디코딩 계측이 필요하다.
- agy가 제안한 WebRTC 수신 통계를 실제 콘솔에서 별도 25초간 확인했다. 4채널의 수신은 8.75~11.65 FPS, 디코딩은 6.03~7.68 FPS, 표시는 5.76~7.21 FPS였다. 채널당 RTP 손실 패킷 증가량은 1,081~2,372개, 지터 버퍼 평균 체류 시간은 926~1,456ms였다. 두 장비 사이 IP 경로는 유선이었다. 이 표본만으로 물리 링크 손실과 송신·수신 장비의 패킷 처리 지연을 구분할 수 없다.

- 미니PC의 새 Firefox 시험 프로필은 H.264를 제공하지 않아 WebRTC 코덱 오류를 냈다. 운영 프로필에 설치된 OpenH264만 복사한 격리 프로필에서 재시험했다. 별도로 통합 로그인이 사건 목록 조회에 의존해 HTTP 502가 발생하면 라이브 탭까지 막혔다. 같은 토큰으로 영상 목록은 0.03초, 사건 목록은 성공 표본에서도 22.43초였다.
- 라이브 설정이 있는 콘솔에서 영상 목록으로 조회 토큰을 검증하도록 수정했다. 시험 미니PC 활성 JS의 기존 버전만 선별 패치하고 HTTPS 응답 바이트를 대조했다. 이전 파일은 시험 미니PC의 `~/ng-console-backup-ck8pkmvh/edge-console.mjs`에 보존했다. 4개 iframe 모두 1280픽셀 영상과 표시 프레임 증가를 관측했다.
- A의 4개 감독자가 모두 `readiness_timeout`으로 AI 자식을 종료한 상태였다. 기존 인계 경로로 한 채널씩 A → B → A 전환 8건이 완료됐다. A의 4채널 상태가 모두 running이고 12초 간격 관측 순번이 각각 6회 증가했다. 13:01 KST에 저장된 채널별 사건 1배치씩 영수증·manifest·검출 파일 해시가 일치했다. 장시간 RTSP 중단 뒤 무인 복구는 별도 검증이 필요하다.
- 4채널 동시 60초 표본. A의 처리/추론 FPS는 100번 11.68/3.89, 101번 13.08/4.38, 102번 12.68/4.23, 200번 13.28/4.43이고 처리기 드롭 카운터 증가량은 모두 0이다. 시작이 약 14초 늦은 미니PC Firefox의 60초 표시 FPS는 같은 순서로 8.12/8.83/8.20/8.77이다. 수신 시각과 표시 콜백 시각의 채널별 평균 차이는 720~968ms였다. 카메라 촬영부터 화면 표시까지의 지연은 측정하지 않았다.
- 실제 4개 AI 프로세스의 환경은 모두 `DS_PRIMARY_INTERVAL=2`, `DS_HELMET_SGIE_BATCH_SIZE=1`이었다. A는 30W 모드, 짧은 GPU 표본 2회 모두 99%였다. 모델·전원 설정 변경 없이 측정했다.

10-27 09:13 **Pose 최소구성 1입력 실행 완료·낙상/저장 인수 미통과**: 09:04:26~09:05:27에 엔진 로드·300프레임/실추론150회·정상 종료와 운영 보호12창 PASS를 확인했다. 낙상 수집0/전체 이벤트2건 종류 미기록·제품 DB 미생성·추적 연속성 미평가이므로 모델 자체 미검출이나 운영 전환 합격으로 단정하지 않는다. 헬멧 ON 기존10키 저장 사본은08:54 네트워크 핀 보완 후4게이트 PASS, 새 헬멧 OFF11키 목표와 구분한다. 단일 선택한 ROI39 비교기는09:12 사전5.256678초25.110914FPS/12.555457Hz로 보호 중단돼39모의/Ruff NOT_RUN·자식0·09:13:31 반환했다. 새 배정/운영 변경/자동 재시도 없음, DONE9/37 유지. [엔진 근거](evidence/engine_batch_gpu_20261023.json)·[설정 비교·보호 중단](evidence/two_camera_baseline_20261023.json).

10-27 **v0.141 게시 검증 PASS**: WBS37행/완료9/과제후2·모델10행·PDF6쪽·Unicode 텍스트 대조, 렌더러 Ruff·diff 검사 PASS. 두 주소의 HTML/PDF/포털6건 HTTP200·로컬 바이트 일치, 서비스 재시작0. 현재 운영 처리율/실장비 시험은 별도 미관측이다. [검증](evidence/priority_scope_20261027.json).

10-27 추가 사용자 승인: **Pose 기반 사람 박스+관절 → 추적 → 낙상 → 저장**을 첫 시험 구성으로 삼는다. 별도 사람 검출은 Pose 검출 재사용과 tracker/DB 의존성을 확인한 뒤 제외하고, RF/TCN/의상/색상/얼굴은 우선 비활성 시험 구성을 준비한다. 관절이 부족해도 유효한 사람 bbox/추적을 유지해야 한다. 헬멧은 기본4입력 안정화 뒤 필수 요구를 확인해 별도 추가 비교한다. 기능의 일시 비활성과 과제 요구 삭제는 다르며 코드·가중치를 삭제하지 않는다. 1→2→4 녹화입력 순차 검증 전 설정/초기화 차단을 해결한다. 운영 적용 완료나 현재 backend 확인을 뜻하지 않는다.

10-27 **사용자 우선순위·범위 확정 반영**: 현재 연결 가능1대, 실물4대 목표 유지. 모델 성적은 개발회귀/독립평가/운영 동일성으로 구분하고 추가 학습을 보류했다. P5.1/P6.2의 1대 기준선→영상4입력→실물4대 순서가 우선이며 P3.4/P3.5는 DEFERRED(과제 후), 나머지 장비는 유지한다. 공통 WBS·계획·모델표·HTML/PDF에 같은 범위를 반영한다. 장비/운영 변경·새 시험0, DONE9/37 유지. [10-27 우선순위·범위](POC_SCOPE.md#scope-20261027)

10-27 **ROI 실제 저장 사본 재대조:3 BLOCK→네트워크1 BLOCK**: 전날36모의 PASS 소스와 원본 bundle 해시를 재확인해08:24:23 비공개 CLI1회(exit2,0.171초) 실행했다. 이미지/생성 라벨2항목은 해소됐고 허용설정·카메라·복원3단계 PASS, network.reuse_evidence만 잔여다. 별도08:25:50 저장 network ID1개 조회1회/0.047초에서 기존11필드 타입·값 및 project/network 라벨 일치, config-hash 존재를 확인했다. 공식 타입/인코딩 규칙에서 도출한 제한 바이트 해시는 일치했으나 Go 직접 실행·현재 CLI 계획은 미검증이다. pin/파생 bundle 미생성·원본 보존·운영/모델/GPU 변경0·새 배정 없음, DONE9/37 유지. [근거·다음 경계](evidence/two_camera_baseline_20261023.json).

10-26 17:51 **ROI 라벨 우선순위 보완36모의·Ruff·최종 보호 PASS**: container_labels 한 함수의 이미지 빌드 버전/Compose 생성 버전 구분을 검증했다. 새30.262초 30.004FPS/14.969Hz 사전점검과 보호9창 통과,36모의0.247초·17:50:28 종료·17:51:02 반환/자체PID3개·그룹 잔여0. 이전32PASS 원시16개와 고정 소스를 보존했다. **새 소스의 실제 비공개 사본 비교·네트워크 보충 조회는 NOT_RUN**으로 이전3 BLOCK 해소를 주장하지 않는다. 네트워크 Labels 미수집은 UNKNOWN/BLOCK·pin 생성/운영/GPU 변경0, DONE9/37 유지. [검증·한계](evidence/two_camera_baseline_20261023.json).

10-26 17:42 **모듈 흐름·A/B 구조도 선별 통합·게시 완료**: 담당 커밋1268e25의 문서/정적8파일을4a13b7c로 통합했다. 영상·센서·저장·출력 연결과 제어/DDS/JPEG 통로를 구분했으며 구조도 기준시각은16:55다. 문서 서비스만 같은 이미지·유선/Wi-Fi 바인딩으로 재생성해18건 HTTP200/원본 바이트 일치·차단경로6건404·nginx 검증 PASS, 다른36컨테이너 식별/이미지/시작시각/실행상태 불변. 이후 ROI32모의 PASS/저장대조3 BLOCK과 DONE9/37은 유지한다. [게시·브라우저 검증과 한계](../architecture/archify/module-refresh-20261026-receipt.json)·[모듈 화면](http://192.168.88.146:18081/module_flow.html).

10-26 **ROI 비교기 표현 보완32모의·Ruff·최종 보호 PASS, 저장 설정 대조3 BLOCK**: 17:07:53~17:08:39 실행·17:10:07 반환/자체그룹0. 새30.298초 30.035FPS/14.984Hz, 총9창 보호기준 통과. 저장본1회 대조는 관리라벨2항목과 network_reuse 근거가 차단됐다. 이미지 Compose 버전5.1.4와 컨테이너 생성 버전5.6.0을 같게 요구하는 가정 및 과거 네트워크 Labels 미수집을 보완해야 한다. 원본 bundle/기존 실패 보존, pin 생성·운영 모델변경·GPU0, 새 배정 없음. **모의 PASS를 운영 적용 합격으로 사용하지 않으며 DONE9/37 유지**. [근거](evidence/two_camera_baseline_20261023.json).

10-26 16:55 **A/B 저장 관측 판정기15합성·Ruff·보호 PASS**: 중지 snapshot의 session/backend/activation null 계약을 보완한 READY aa7b29…만 검증했다(이전 ceba76 NOT_RUN). 새30.292초30.272501FPS/15.119744Hz 사전점검→15합성0.018초→Ruff→최종5초 통과,16:52:42.812806 종료·자체PGID잔여0·13고정파일 불변·16:54:05.310106 반환. 보호9창 최저28.243901FPS/14.220705Hz·오류/실행재시작/드롭 증가0이다. 동결 단일카메라 기준의 저장 자료 판정기 검증이며 실제 왕복/복귀60초·자동정책/DDS/장비 정리 합격은 아니다. 새 시험 배정 없음, ROI 설정대조 BLOCK7 보완을 다음 우선 검토로 유지한다. [원시·한계](evidence/edge_automatic_handoff_20261023.json).

10-26 16:35 **ROI 비교기 수정본19모의·Ruff·최종보호 PASS, 저장 설정비교는 BLOCK**: import 순서 외 AST/본문과 이전 증거 보존을 대조했다. 새 단독16:28:47~16:31:47 구간에서30.232초30.034531FPS/14.984188Hz 사전점검·19모의/Ruff·최종5초를 통과하고16:29:33.613759 종료·자체PGID잔여0·16:30:39.969981 반환했다. 전체9창 보호PASS·고정4해시 불변. 별도16:31:48 저장 비공개 사본 비교1회는 허용10환경키/카메라변경/26서비스 roundtrip PASS지만 기준본 대 운영 사본 비교의 attach·label·HostConfig 생략·image ArgsEscaped·IPAM7항목으로 BLOCK했다. 실제값/표현 차이를 저장 자료로 추렸으며 검사 우회 없이 최소 보완·부정회귀를 담당에게 인계했다. 새 호스트조회/운영반영/GPU0·새 배정 없음. [원시·반환·차단 근거](evidence/two_camera_baseline_20261023.json).

10-26 16:21 **ROI 비교기 19모의 PASS·Ruff 정렬 2건으로 종료**: 앞선16:00 입력대기 세션은 handle 소실로 미착수였고16:03 단일PID 확인에서 기존PID 부재·출력 없음이었다. 정상 승인된 단일 실행 안에서 실제16:11:17~16:14:17 구간을 기록한 후 새30.323초30.043348FPS/15.005185Hz 사전점검과19개 모의시험을 통과했다. 비교기·시험의 import 정렬 I001 각1건으로 Ruff가 실패해 재시도 없이16:11:57.916808 종료, 자체PGID 잔여0·고정해시 불변이며16:15:49.827464 반환했다. 보호8창은 모두PASS지만 마지막 별도5초 점검은 미실행이다. 담당에게 import 순서만 수정·새 고정본 준비를 인계했으며 실제 비공개 설정비교/운영변경/GPU0·새 배정 없음이다. [원시·검증·반환](evidence/two_camera_baseline_20261023.json).

10-26 15:50 **ROI15:30 구간도 승인 검토 시간 초과로 미착수 반환**:고정 명령을15:30:01에 요청했지만 CreateProcess 이전 자동 승인 검토가 시간 초과됐다. 프로세스/사전점검/19모의/Ruff0,15:42:23.291059 실제반환·고정7해시 불변이며 안전성 거부나 시험 실패로 해석하지 않는다. 다음은 정상 승인 완료 후 ISO 입력만 기다리는 최대15분 대기 세션을 확인하고 새3분 구간을 배정하는 순서다. 대기 중 계측·시험0, 승인 우회·자동재시도·운영변경0. [원시 반환 근거](evidence/two_camera_baseline_20261023.json).

10-26 15:10 **ROI 비교기 구간 미착수 반환**:15:02~15:05 배정의 준비 명령이 자동 승인 검토 시간 초과로 프로세스 생성 전에 실패했다. 사전점검0·19모의/Ruff NOT_RUN·자식생성/잔여0·운영변경0,15:08:08.036565 반환과 READY/소스/시험/검토4해시 불변을 확인했다. 안전성 거부나 시험 실패로 기록하지 않으며 자동재시도/연장0이다. 새 배정 전 실행기 준비·접근성·고정 명령을 먼저 확인한다. [미착수·반환 근거](evidence/two_camera_baseline_20261023.json).

10-26 14:55 **미니PC 재설치 구간 반환·운영 유지**:14:39 새30.251초29.949774FPS/14.974887Hz·6창과 인증기한 모의2개·신원대조는PASS. 인증은 시작되지 않아 설치/합성/원격쓰기0이며14:47:55.800296 자체PID/socket0으로 반환했다. 새 ROI 비교기는 비공개 사본·logging 명시·26서비스 roundtrip까지 준비했으며15:02~15:05 순수모의만 배정했다. 실제 설정비교/모델변경/GPU는 미실행이다. [미니PC 근거](evidence/minipc_storage_20261026.json)·[비교 준비](evidence/two_camera_baseline_20261023.json).

10-26 14:06 **저장 공간 확보·원본 Git 동기화, 새 시험 배정 없음**: 사용자 지정 휴지통 `download.tar` 한 파일만14:02:44 삭제해 일반 가용 약63.0GiB를 확보했다. 운영·실패자료·미커밋 작업은 보존했고 캐시/실패 Git 임시객체149개는 별도 디스크에 해시 보존 후 정리했다. VS Code 다운로드 캐시 복사는26.602857FPS 보호중단으로 원본 삭제0이다. 원본 HEAD를 이미 푸시한 `ce27716`으로 정상 fast-forward하고 사용자 `requirements/dev.txt`를 보존했다. 정리후14:05:15~45의30.263초29.937713FPS/14.968857Hz·6창PASS, 오류/실행재시작/드롭증가0이다. 단기회복이며 디스크 부족·캐시 복사를 이전 오류의 단독 원인으로 확정하지 않는다. 사람·낙상·헬멧 구성은 유지보수 전 대조 준비 중으로 운영 미적용이며 ROI/GPU 새배정은 없다. [정리·원시·보존 근거](evidence/engine_batch_gpu_20261023.json).

10-26 **문서 게시 경로 분리·Learning11 저장 공간 부족**: attempt5 결과 문서의 원본 Git 커밋이 ENOSPC로 실패했고 `/dev/sda1` 가용0·100%를 확인했다. 시스템 디스크는 약6.6GiB 여유가 있어 문서5개를 해시 대조해 `/tmp` 격리 Git에서 게시한다. 기존 자료 삭제·운영 DB/설정 이동0, 원본 HEAD는 `82a7b55`와 미커밋 변경을 보존하며 공간 확보 후 동기화가 필요하다. 이 사후 용량 확인을13:25 native crash/처리율 저하의 원인으로 단정하지 않는다. 추가 쓰기·부하 배정은 보류한다.

10-26 13:28 **엔진 attempt5 초기화 오류·운영 보호중단, 새 배정 없음**: 새30.127초 사전점검은30.869477FPS/15.401545Hz·6창PASS였으나 첫 기존엔진 컨테이너 착수 뒤5.996초79프레임/40추론=13.175568FPS/6.671174Hz로 중단했다. 저장로그에는 `processor_init_begin` 뒤 `malloc(): invalid size (unsorted)`·exit134가 있으며 오류행 시각이 없어 보호실패와 선후/인과는 미확정이다. 첫회INVALID·나머지8회NOT_RUN(카메라1INVALID/11NOT_RUN), 첫 tensor가 없어 실제GPU추론·정확도·공유4입력성능은 미평가다.13:25:21.266 자체정리/잔여0·운영식별/177해시불변·자동재시도0, 반환통보완료상한13:25:47·통합ACK13:27:48을 구분했다. 정리후 회복은 새로 관측하지 않았다. 다음 실행 전 저장로그/기존소스로 native 초기화 실패를 검토한다. [원시·반환·한계](evidence/engine_batch_gpu_20261023.json).

10-26 13:13 **CodeGraph 범위 제한·검색 복구 완료, 운영 변경0**: 공유7대상 적용·기존 광역감시2PID 종료 뒤 원본896파일 DB의 무결성/main검색과 보호 점검을 통과했다. reload1회 후 원본검색·미준비 worktree NOT_READY·정확한 원본root/DB를 확인했다. 최종56.218초30.061536FPS/14.995192Hz·CPU38.960631%, 새daemon CPU tick증가0·구daemon0이다. 선택2MCP는 현재 connected·도구13/30개와 목록해시가 이전과 같지만 기존4PID 종료 원인/귀속·과거연속성은 미확인이다. 단기 관측으로 장기안정·FPS 단독원인·CPU차이 기여율을 확정하지 않는다. CodeGraph 검색 보류는 해제하되 worktree 자체 READY와 별도 index 배정 기준을 유지한다. vendor 업데이트 시 패치 재검증 필요. [원시·검증·한계](evidence/two_camera_baseline_20261023.json).

10-26 12:40 **CodeGraph 후보 순수모의 PASS·공유 적용 미실행**: 고정 READY `24481af3…`13항목을 대조했고 JS8그룹과 wrapper7시험이0.403203초에 PASS했다.12:40:37.823131 종료·자식0 즉시반환. 실행파일경로/정상fixture 실패2회와 수신·준비지연 미착수2회는 별도 보존했다. 공유적용기에는 사본 준비 후 기한 재검사와 CAS·부분실패복원·고정PID 신호 경로 모의검증이 남았다. 설정/daemon/DB/reload/운영 변경0이며 CPU·FPS 개선은 아직 미평가다. [원시 해시·회차·검토 근거](evidence/two_camera_baseline_20261023.json).

10-26 12:07 **미니PC 설치 전 보호중단·반환**:12:03:57 직접인증은 성공했지만 새30초 사전점검 도중 단조6.671889초126프레임/63추론=18.885206FPS/9.442603Hz·age2.470550초로 중단했다.12:04:59.028778 실행종료·12:05:26.733355 자체PID/socket0 반환, 키생성/Windows쓰기/설치/합성/실데이터/타이머0이다. 원시4창 재계산PASS·오류/실행재시작/드롭증가0, 정리후회복과원인은미확정이다. CodeGraph 후보는 경로경계·오류재시도·Git변경분 제외필터를 검토 중이며 실제공유변경0, ROI10키 모델OFF도미적용이다. [설치전 보호·반환](evidence/minipc_storage_20261026.json).

10-26 11:48 **CodeGraph 범위 기준 확정·ROI 이미지 소스 읽기 반환**: A/B 메타 조회는11:32:14.563515에 종료·반환했다. CodeGraph는 명시 원본 default와 worktree별 projectPath/동일 Git common/해당 READY DB를 사용하고 상위·원본 fallback을 금지한다. 데이터·모델·개발도구·시험산출물 제외는 전용 환경조건의 vendor 후보로만 준비하며 실제 설정/DB/daemon 변경·인덱싱·전체MCP reload는 미배정이다. ROI는5순수모의 PASS 뒤 운영 이미지6소스217473B를0.424453초 읽고11:46:05.213805 자체잔여0으로 반환했다. 운영식별 불변이며 모델off/운영재생성은 미적용이다. 미니PC 설치안은 정적 검토 중이며 실제 전송/자동실행 슬롯은 없다. [범위·원시·반환 근거](evidence/two_camera_baseline_20261023.json).

10-26 11:02 **ROI GPU 착수 전 보호중단·반환 / 미니PC 모의20 PASS**: ROI10:58~11:13 배정의 새30초 사전점검은 첫3창 통과 뒤5.014803초122프레임/62추론=24.327974FPS/12.363397Hz로 중단했다.10:59:07.336527 종료·11:00:03.799321 자체잔여0·11:00:03.799925 반환, GPU/변환/회차0·6결과NOT_RUN이며 정리 후 회복 미관측이다. 앞선 미니PC CPU20/Ruff·9보호창은PASS,10:53:35.605772 반환했고 시험 종료시7해시 불변·이후 문서1개만 결과를 갱신했다. 자동저장 설치/실물전송은 미실행이다. A/B가 별도 codegraph0.9.9의 DB malformed·watcher ENOSPC/반복동기화 로그를 보고했으나 FPS 인과는 미확정이다. A/B 단일PID 식별은11:04:36.296283 종료·반환, 실제 codegraph.js serve --mcp --path /home/sawwave를 확인했다. 넓은감시/동기화오류는 CPU고사용 후보이며 정상/저하 CPU사용량이 비슷하고 로그행시각이 없어 FPS인과는 미확정이다. 현재 새배정없음. 사람·낙상·헬멧 외 모델off 사용자요청은 ROI가 최소설정안/영향을 준비하며 운영반영0. [ROI 원시/반환](evidence/two_camera_baseline_20261023.json)·[미니PC 모의검증](evidence/minipc_storage_20261026.json). P6.2 PLANNED·DONE9/37 유지.

10-26 10:50 **미니PC 이미지 참조 제한읽기 반환·CPU20 배정**:10:47:08.240705~08.251202 읽기에서 appearance_log ID PK/최신2행을 내부대조하고 허용root의 정규JPEG2개 존재·symlink0만 확인했다. 이미지본문/원문ID·얼굴/경로/네트워크 읽기0,10:47:31.773775 자체잔여0/DB close·반환이며 아직 실제이미지전송 합격은 아니다. 고정7파일/실행기 검토 후 CPU0/nice19 모의20개+Ruff를10:52~10:55(10:54:30 진행명령중단) 배정했다. 새30초·5초감시·최종5초 보호, 총시험60초/명령25초·첫실패반환·재시도0·실제DB/SSH/운영변경0. 다음 ROI GPU패키지43해시/6서비스격리는 검토PASS지만 실제반환뒤 새15분배정이 필요하다. [범위와증거](evidence/minipc_storage_20261026.json).

10-26 10:44 **ROI 순차 초기화 모의59 PASS·Ruff PASS·반환**: 새30초 사전점검과 모의/린트/마지막표본의9개 보호창 원시 재계산이 통과했다.10:39:02.948448 종료·10:40:39.541402 자체PID부재·10:40:39.541986 실제반환, 소스3/기존실패자료 해시 보존·운영변경0이다. 마지막5초29.644032FPS/15.019643Hz는 종료 당시 표본이며 새GPU사전점검을 대체하지 않는다. 완성2영상24FPS·12/8/6Hz 비교/실제GPU는 미실행, 새 패키지 고정과 별도배정이 남았다. 미니PC appearance DB 최신2행 내부대조/허용root 이미지stat만10:47~10:49 배정했다(SQL최대3회·1초·실행기30초·10:48:30 신규중단). 실행기 시간/경로/기존증거 보존 검토와 해시 대조 완료, 모의20개는 정의만 완료·CPU/GPU는 별도미배정이다. [ROI 검증/반환 근거](evidence/two_camera_baseline_20261023.json)의 `sequential_initialization_cpu_v4_result_20261026` 참조. P6.2 PLANNED·DONE9/37 유지.

10-26 10:36 **엔진 attempt4 보호중단·실제 반환**: 새30초 사전점검 PASS 뒤 첫 reference 컨테이너 착수 중5.041540초99프레임/49추론=19.636855FPS/9.719252Hz로 중단했다. 호스트CPU52.8014%·가용37.0972GiB·53.125℃·오류/드롭/실행재시작 증가0.10:33:13.448408 정리·자체컨테이너0/exit0·운영식별/고정177 불변을 대조했다. 1INVALID/8NOT_RUN·유효결과0·실제GPU추론UNCONFIRMED·후보/공유4입력 미착수다. Python/import 시작은 실패창 끝부분이므로 단독원인으로 확정하지 않는다. 정리 후 회복은 미관측이며 자동재시도0. 다음 ROI CPU v4만10:38~10:41(10:40:30 실행명령중단), 새30초 보호 PASS 후 모의/Ruff; GPU미배정·DONE9/37 유지. [엔진 원시 재계산](evidence/engine_batch_gpu_20261023.json)·[ROI 범위](evidence/two_camera_baseline_20261023.json).

10-26 10:29 **미니PC 제한 읽기 반환·엔진 attempt4 배정**: JSONL2개 각64KiB/마지막완성2행 구조만 읽고10:28:11 종료·10:28:40.922101 자체잔여0/반환을 확인했다. 탐지기록은 갱신 중이나 센서기록 마지막수정은09-07이며, 해당 표본에 이미지참조가 없어 자동 이미지 저장/현재 센서 유입은 미검증이다. DB는 존재만 확인했다. 다음 엔진은 **10:32~10:47 KST,10:44 신규회차중단**, 고정plan232d37a7…·16개 모의검증본으로 기존batch1×4→후보batch1×4→공유batch4×1을 새30초 사전점검 PASS 후에만 실행한다. 첫 보호실패 원시보존/자체정리·재시도/연장0·운영엔진변경0. ROI v4 모의와 미니PC 추가조회는 엔진 실제반환 뒤 별도 배정한다. [엔진 범위](evidence/engine_batch_gpu_20261023.json)·[저장 확인 한계](evidence/minipc_storage_20261026.json).

10-26 10:24 **A/B CPU 점유 관측 반환·원인 프로세스 미확정**: 149표본/148창 재계산에서 4개 저하창을 확인했으나 호스트CPU 중앙값은 저하43.1156%·정상43.2622%, Node 사용량은1.01651·1.01076코어로 비슷했다. 특정 프로세스/채팅 책임이나 전체CPU 포화 단독원인으로 확정하지 않는다. codebase/index 이름 CPU합계 최대0.01497코어는 이번 CPU폭증 재발 근거가 없다는 뜻이며 워커0의 증명은 아니다. 마지막30.104초30.028920FPS/14.948025Hz·15창 통과는 단기 처리율 관측이고 자원/오류 보호지표는 이번 범위 밖이다.10:17:16.044723 종료·10:17:37.382505 자체PID부재/반환 확인. 추가 단일PID 읽기는10:24:28에0.000909초/exit0으로 종료·반환했고 실행명 codegraph.js만 확인했다. 특정 채팅/인덱싱 활성/저하 인과는 미확정이다. 미니PC 기존파일 제한 읽기만10:28~10:30 배정, GPU는 다음 명시구간 대기·운영 변경0·DONE9/37 유지. [원시·정상 대비·한계](evidence/two_camera_baseline_20261023.json)의 `process_cpu_observation_20261026` 참조.

10-26 10:11 **ROI CPU v3 사전점검 보호중단·모의 미실행 반환**: 10:07:27~32의 실제 단조5.442435초에86프레임/44추론=15.801749FPS/8.084616Hz로 중단했다. pytest/Ruff/모형자식/GPU/영상 실행0·소스실패 판정 아님,10:07:33.339346 종료·10:08:21.688042 자체PID부재/반환·기존실패자료/소스SHA보존. 다음 사용자 요청의 CPU 점유주체 확인은 A/B만10:12~10:18(관측최대300초·10:17:30 신규읽기중단) 기존지표와PID stat을 읽도록 배정했다. 원시argv/env/자격정보 저장0·추가부하/운영변경0·엔진GPU 보류. [실패창·반환 근거](evidence/two_camera_baseline_20261023.json)의 `sequential_initialization_cpu_v3_20261026` 참조.

10-26 10:02 **엔진 CPU 재검증16 PASS·반환**: 고정 시험전용3파일에 대해 새30초29.954FPS/14.977Hz 사전점검 및9표본/8보호창 PASS, Ruff exit0·pytest16 PASS/0 FAIL/0 SKIP를 확인했다.10:00:20.571756 종료·10:00:41.785095 자체프로세스그룹 부재·고정해시불변, 운영/GPU/변환/인덱싱 변경0이다. 계측/보호 모의검증 합격이며 정확도·영상4입력9회는 미실행이다. ROI 실행기 기한/해시 결과 보완 v3를 검토해 CPU10:07~10:10(10:09:30 신규중단)만 새사전점검 조건 배정했고 GPU는 미배정이다. [검증 원시·재계산 근거](evidence/engine_batch_gpu_20261023.json)의 `cpu_instrumentation_retry_20261026` 참조.

10-26 09:57 **미니PC 단발 소량 저장/회수 PASS·실제 반환**: 현재 키/MAC·jecs 인증과 Windows 10 IoT Enterprise LTSC(10.0.19044)를 확인했다. 고유POC폴더 합성 JSONL2+JPEG1 총3,348바이트를 저장·회수해 원격/회수 SHA3/3 일치, 모든 단계 exit0이다.09:55:04.897200 종료·09:55:35.084380 자체SSH/소켓0·09:56:14.607459 반환기록, 기존 실패자료 보존·운영 변경0이다. 실데이터 자동수집·보존정책·운영 안정 합격은 아니다. 다음 엔진 CPU 모의16개/Ruff만09:59~10:02(10:01 진행시험 중단), 새30초 사전점검 PASS 후 실행하도록 배정했다. ROI·GPU는 미배정·DONE9/37 유지. [검증·보존 근거](evidence/minipc_storage_20261026.json).

10-26 09:52 **A/B 최종 분석: CPU 경합 근거·단기 회복 확인**. 저장149표본/148창에서 저하4창 평균18.534FPS/9.142Hz·CPU최대97.6006%, metadata 실행가능 대기 중앙0.511초(정상0.020초)를 확인했다. 이후255.050초/127창 평균30.127FPS/15.060Hz와 마지막30초29.997FPS/14.965Hz는 모두 창 기준 통과했다. 특정 CPU 점유 주체·카메라 단독 입력 품질·장기 안정/부하여유는 미확정이며 새 부하시험 합격이 아니다. 실제 종료09:45:21.347971·상주0, 반환 통보 수신09:46:04.683778을 구분한다. 미니PC09:50~10:00 제한 저장 외 엔진/ROI 시험은 미배정·운영 변경0·DONE9/37 유지. [원시 재계산·최종 분석과 한계](evidence/two_camera_baseline_20261023.json)의 `synchronized_resource_observation_20261026` 참조.

10-26 09:18 A/B 보존로그1회 조회는09:14:04 exit0/0행으로 종료했다. 안정회복 미확인·원인미확정·추가계측0,엔진/ROI 새부하시험 보류를 유지한다. 미니PC는09:20~09:30 단일신원대조/직접인증/합성3파일3,348바이트만 배정하며 운영회복PASS를 전제하지 않는다. [현재 범위/반환 조건](../tooling/CODEX_SKILL_ADOPTION.md)·[미니PC 범위](POC_SCOPE.md#minipc-storage-20261023).

10-26 09:12 **ROI 반환 후 운영 안정회복 미확인**: A/B 단독30초 읽기 평균28.153544FPS/14.027264Hz 중 한5초창18.469373FPS/9.333984Hz가 기준미달이었다. 오류/재시작/드롭증가0·관측자 정상종료/잔여0. A/B만 기존동시간 로그를1회 확인하고 새CPU/GPU시험·중복계측을 보류한다. 원인과 장기안정은 미확정이다. [원시 재계산 근거](evidence/two_camera_baseline_20261023.json)의 `post_roi_readonly_recovery_20261026` 참조.

10-26 09:08 **ROI 재시험 반환·유효결과0**: 새30초 사전점검30.03FPS/14.98Hz PASS, 정상1080p24 변환1개 완료·기존낙상 RO 재사용. 첫12Hz 독립2채널 착수 중 운영24.411883FPS/12.375468Hz로 보호중단했다. 12Hz 회차INVALID·8/6Hz 미실행·capture0·comparison6행 NOT_RUN, 실제GPU추론 미확인·성능/낙상 미평가다.09:07:15 종료·09:08:03 자체잔여0/반환·자동재시도0. A/B만09:10~09:12 기존메트릭30초1회 회복 확인을 맡는다. [원시·변환·반환 근거](evidence/two_camera_baseline_20261023.json)의 `roi_20261026_attempt1_result` 참조.

10-26 **camera-offload 선택 회귀199 PASS·소스14파일 선별 통합** (`d5521d5`): 독립 카메라 감독자/노드 Agent service map·카메라별 인계/미리보기·초기/동적1입력 보호를 반영했다. 원본13파일 before와 신규시험 부재·후보14파일 after를 대조하고 수정 전 사본을 보존했다. A/B 자동복귀는 허용3지점만 결합, 기존 시험/정책은 그대로다. 08:50~08:52 CPU 모형 회귀199 PASS·보호28구간 PASS·자체잔여0이며 운영 반영0이다. 전체 edge_service/bootstrap 회귀·실물 카메라/ROS2/DDS·공유4입력 hot분할은 미검증/범위 밖으로 유지한다. **P6.2 PLANNED·O4 IN_PROGRESS·I68 OPEN·DONE9/37 유지**. [소스·실행·보존 근거](evidence/camera_offload_integration_20261026.json).

10-26 **누적 stage·미통합 소스 검토 후 코드204파일 통합**: `59624ed`에 저장·Action/EdgeX, 엣지 인계, 영상/배포 검사와 A/B3파일·ROI4파일을 기록했다. 원본 index·staged/unstaged patch와 수정 전 파일을 보존했고 타 worktree/운영 엔진/서비스는 변경하지 않았다. 저장·Action528 PASS/11 SKIP, 부분 회귀 포함 중복 제거772 PASS·비동기 플러그인 환경 실패1건/최신 전체 회귀 미완료를 구분한다. 10-26 새 사전점검 PASS 후26.536FPS/13.366Hz 보호중단·자체정리08:30:28.635836, 자동재시도0. camera-offload 수정본/싸움 개발·원시자료는 보존·미통합, 운영 반영0·DONE9/37 유지. [파일별 근거와 한계](evidence/integration_review_20261026.json).

10-23 주간 마감: [이번 주 보고서(10-19~10-23)·다음 주 우선순위](WEEKLY_REPORT_20261023.md). H.264 보완 운영 반영·낙상 후보 보완·A/B/DDS 부분 실증·max4 raw batch1/2/4 검증을 정리했다. 엔진 정확도/영상4입력 유효결과0, ROI6결과 NOT_RUN, camera-offload 수정본 회귀 NOT_RUN, A/B 연속 왕복 미완료·미니PC 지문 불일치로 인증/전송 보류다. 모든 배정 반환·새 배정 없음, 최신 보존 운영 표본16:21:17은17.345FPS/8.870Hz 보호 실패이며 이후 회복 미관측. **DONE9/37(24.3%) 유지**, 아래 시각별 항목은 당시 이력이다.

10-23 16:32 **미니PC SSH 신원 확인 대기 갱신**: 겹치는 시험 배정은 없지만,16:28:40 담당 인계에서 사용자 제공 Windows 서버키 SHA256 값과 앞선 SSH 지문 값의 차이를 확인했다. 앞선 공개키 원문/지문 표시 형식만의 차이와 구분하며 응답 장비/원인·IP 중복은 미확정이다. 사용자 계정ecs 확인·인증 전, Windows IP/MAC/서버 키 대조 후 새구간 조율까지 접속/포트/전송 보류. 합성 기록2종+이미지1장3,348바이트·인증 후3~5분은 준비/예상이며 실제 저장 미검증. 키검사우회/키·IP변경/운영변경0. [근거/범위](POC_SCOPE.md#minipc-storage-20261023).

10-23 16:28 **camera-offload CPU재시험 반환 확정·새배정 없음**: 사전점검17.345155FPS/8.869682Hz 미달로pytest/모형자식0·수정본NOT_RUN.16:21:18 정리·16:21:39 독립잔여0·16:22:31 반환통보등록과 이후 담당인계를 확인했다. 과거24 PASS/1 FAIL/174 NOT_RUN은 별도 이력, 제품/운영 미반영·새시험/자동재시도0. 미니PC는 OpenSSH Running 사용자확인 후 정확한 키/신원 대조 준비와 새구간 대기. P6.2 PLANNED·O4 IN_PROGRESS·기존이슈/DONE9/37 유지. [현재 배정](../tooling/CODEX_SKILL_ADOPTION.md)·[저장 범위](POC_SCOPE.md#minipc-storage-20261023).

10-23 16:26 미니PC 사용자 OpenSSH 설치·Running 확인과 첫 소량 POC경로 기록/이미지 복사·SHA256 읽기대조 제안을 반영했다. 공개키 원문/지문 표시 차이와 실제 불일치를 구분하며 인증·전송은 키 대조/새배정 전 대기. camera-offload 최신 CPU회차는 사전점검17.345155FPS/8.869682Hz 미달로16:21:18 자체정리·pytest/모형자식0, 반환선언대기·자동재시도0. 기존 실패/운영/제품 보존, 진행 완료 수 유지. [저장 범위](POC_SCOPE.md#minipc-storage-20261023)·[배정표](../tooling/CODEX_SKILL_ADOPTION.md).

10-23 16:18 **엔진attempt3 반환·camera-offload CPU재시험 배정**: 엔진 사전점검29.968253FPS/14.967643Hz PASS 뒤 첫기존엔진 시험컨테이너 착수 중14.308866FPS/7.320815Hz 보호중단.16:13:55 정리완료·16:15:59 반환, 착수1/완료0·첫회차 INVALID/나머지8회 NOT_RUN(카메라별1 INVALID/11 NOT_RUN)·실제GPU추론미확인·정확도미평가·공유4입력NOT_RUN. 최신camera READY050731d2…/614해시대조 PASS로 `2026-10-23T16:20:00+09:00`~`2026-10-23T16:25:00+09:00` CPU0/nice19 재시험 배정(16:24 pytest중단/자체정리), 새30초사전점검필수·첫실패반환/재시도0. 기존실패자료/제품/운영 보존·P6.2 PLANNED/I56 OPEN/DONE9/37 유지. [배정표](../tooling/CODEX_SKILL_ADOPTION.md)·[근거](evidence/engine_batch_gpu_20261023.json).

10-23 16:12 camera-offload 수정 READY `050731d2…81a1fd1`·614파일/패치 대조 PASS. HTTP 경계 시험 모형 노드3→4 수정본이며 제품/실행기 변경0, 기존24 PASS/1 FAIL/174 NOT_RUN 보존·새실행NOT_RUN. 지연 도착한df6fa96a/612파일 READY로 되돌리지 않는다. 최대5분 CPU시험은 엔진16:12~16:27 및 실제 반환 확인 후 새구간 배정 대기. 운영미반영·기존 WBS/완료 수 유지. [배정표](../tooling/CODEX_SKILL_ADOPTION.md).

10-23 16:07 **엔진 attempt3 시간 배정**: `2026-10-23T16:12:00+09:00`~`2026-10-23T16:27:00+09:00`(16:24 신규회차중단). ROI15:59:24 실제 반환·A/B/ROI/camera-offload/미니PC 추가시험 보류 확인,177고정해시·영상/라벨8개·격리9개 대조 PASS. 기존batch1×4→후보batch1×4→공유batch4×1, 새변환0·운영엔진변경0. 구간 내 새30초 사전점검 PASS 필수, 첫실패자체정리/반환·재시도/연장0. 현재9회NOT_RUN·정확도미평가, P6.2 PLANNED·I56 OPEN·DONE9/37 유지. [배정/보호조건](../tooling/CODEX_SKILL_ADOPTION.md)·[근거](evidence/engine_batch_gpu_20261023.json).

10-23 16:03 **ROI attempt2 조기 반환**: 새30초 사전점검 29.9418FPS/15.0040Hz PASS 뒤 정상 영상 CPU변환에서24.292493FPS/12.244997Hz 보호 중단. 유효변환1·GPU/수집0·6결과NOT_RUN·정확도/성능미평가. 15:57:11 실행종료,15:58:16 자체잔여0 확인,15:59:24 반환. 실패 원시수치 재계산 PASS, 새 시험 배정/자동재시도 없음. 정리 후 운영 회복은 미측정이며 P6.2 PLANNED·I56 OPEN·DONE9/37 유지. [근거](evidence/two_camera_baseline_20261023.json)·[배정표](../tooling/CODEX_SKILL_ADOPTION.md).

10-23 미니PC 사용자 확정 사항을 반영했다: Windows 10·128GB·192.168.0.20·Jetson과 스위치 연결, 탐지 결과/센서값/이벤트 이미지 저장부터 진행하며 상시 녹화는 제외한다. OpenSSH/SFTP 검토·호스트키/인증·실제 전송 검증은 잔여이며 운영 DB 공유/경로 변경·Docker 설치·OS 전환은 없다. 담당의 과거 TCP22 거부와 후속 SSH 서버 응답 보고를 구분했다. P6.4 PLANNED·완료9/37 유지. [장비·범위](POC_SCOPE.md#minipc-storage-20261023).

15:51 camera-offload CPU사전점검30.3557초30.0108FPS/14.9889Hz PASS 후 pytest24 PASS/1 FAIL/174 NOT_RUN으로중단·자체잔여0·반환기록확인. 실패는HTTP크기경계63915>65536 단언으로 최종합격/통합아님. ROI 새고정40/입력/기존batch1해시대조PASS, **2026-10-23T15:55:00+09:00~2026-10-23T16:10:00+09:00** 배정(16:05 신규중단). 배정내새사전점검→한쌍3조건, 첫실패즉시정리/재시도0; 엔진·camera·A/B·미니PC A호스트시험은보류. [배정표](../tooling/CODEX_SKILL_ADOPTION.md).

15:38 미니PC 사용자 확인IP192.168.0.20을POC_SCOPE/주소표에 반영했다. B비활성cctv-b-test(.0.20/24)는 활성화 전 재조율, 실제중복은 미확정·새네트워크조회0. camera-offload READY614고정/제품14해시대조 PASS, CPU0/nice19 2026-10-23T15:42:00+09:00~2026-10-23T15:47:00+09:00 예약(15:46 신규중단), 새30초사전점검/5초감시/자체정리·첫실패즉시반환·재시도0. GPU/ROI/엔진 새배정없음. [담당/예약](../tooling/CODEX_SKILL_ADOPTION.md)·[주소](POC_SCOPE.md#minipc-address-20261023).

15:31 ROI 재배정 요청 접수: 입력 복구 저장근거는14:53~58 평균29.31FPS/14.65Hz·마지막30초27.2FPS/13.57Hz이며 현재 실시간 안정 판정은 아니다. 확정 시험 점유/예약없음, camera-offload 보호CPU READY 대기. ROI는 계측 보완본의 새 별도 패키지만 고정하고 기존 실패 자료를 보존하도록 요청한다. 한 쌍/3조건·기존batch1·최대15분·정리5분 범위 유지, 시작/종료 미배정·실행0. [배정표](../tooling/CODEX_SKILL_ADOPTION.md).

10-23 camera-offload 제품12+시험2 후보를 **구현 후 최종 검증 대기·운영 미반영**으로 접수했다. 독립 카메라 감독자 구성만 지원하며 공유4입력 가동 중 분할은 제외한다. 중간154 PASS/1 FAIL·11 PASS/1 FAIL의 보완은 최종 합격이 아니며 새 시험 파일 변경으로 고정 manifest 갱신도 남았다. **O4 IN_PROGRESS·I68 OPEN·P6.2 PLANNED·DONE9/37 유지**. [인계 상태](EDGE_ORCHESTRATION_POC.md#camera-offload-20261023).

15:11 camera-offload 자체 활동 이력 접수: 명령등록/완료확인14:18:41~14:20:56(회귀113.85초),14:23:22~14:23:51(시험7.61초)의CPU0/nice19·임시DB/loopback HTTP 시험이 있었다. 운영카메라/RTSP·Docker·네트워크/운영설정 변경은 자체 기록에서 발견되지 않았고14:25이후 실행시험기록 없음. 전체 호스트 감사·CPU구간별 사용량·무영향 증명이 아니며14:25 저하 원인으로 단정하지 않는다. 15:12 담당은 별도세션 모형자식 정리 보완중이며 고정 READY 미수신·최종CPU시험 미배정. ROI에 저장지표 복구/새배정없음 안내 등록(수신확인 전). [근거](evidence/engine_batch_gpu_20261023.json)의`camera_offload_activity_audit_1503` 참조.

15:07 조율 갱신: **RTSP 입력은 운영 자체 복구가 관측됐으며 현재 실패 지속으로 표시하지 않는다.** 사용자 확인으로 Jetson A(Wi-Fi 식별IP192.168.2.141)·CCTV1대·미니PC를 PoE 스위치에 연결했다. A eno1은14:34:25~14:37:44에199초 단절됐고 EOS14:34:51·SDP timeout14:35:32/14:36:52가 모두 단절 구간 안이다. 이 입력 실패의 직접 네트워크 원인은 링크 단절로 설명된다.14:38부터 처리 재개,14:53~14:58 저장5분 평균29.306667FPS/14.650000Hz·마지막30초27.2FPS/13.566667Hz를 재계산했다. 저장 평가 차분이며 중간25~26FPS 구간이 있어 새 사전점검/장기 안정 PASS가 아니다.14:22~14:28 저하는 단절보다 앞서 회복했으므로 별도 원인 미확정이다. 수동 재시작0·운영 컨테이너 동일, A/B 조회 종료·새 GPU/부하 배정 없음. [원시 대조](evidence/engine_batch_gpu_20261023.json)·[현재 배정](../tooling/CODEX_SKILL_ADOPTION.md).

10-23 14:33 **P6.2 개발도구 중복 인덱싱 조치 완료·엔진 재사전점검 차단**: 자동감시/자동시작OFF·직접 갱신 도구 비활성화·단일 잠금 수동 갱신을 적용했다. 설정/해시 대조 및14:15~16의45.20초30FPS/15Hz 회복은 확인했으나, 이후worker0 상태에서4.77FPS/2.39Hz로 다시 낮아졌다(원인 미확정). 엔진14:25 사전점검은4.19FPS/1.99Hz로 GPU0/9·변환0 보호 종료,14:27:02 반환·새 배정 없음. 정확도/영상4입력은 미평가다. ROI guard 보완31 PASS/Ruff PASS는 담당의 모의시험 결과이며 기존 실패 수치는 미기록 유지. camera-offload는 A/B 완성본을 보존한 카메라 서비스 선택3 hunk만 조율해 소스 개발 중이다. 운영 변경0·**P6.2 PLANNED/I56 OPEN/DONE9/37 유지**. [장비/담당](../tooling/CODEX_SKILL_ADOPTION.md)·[엔진 근거](evidence/engine_batch_gpu_20261023.json)·[ROI 근거](evidence/two_camera_baseline_20261023.json)·[카메라1대 이전](EDGE_ORCHESTRATION_POC.md#camera-offload-20261023).

14:52 진단 역할 재조율: 엔진14:51 회신에서 자체 진행 진단0·추가 라이브 점검 예정0을 확인했다. 사용자 신규 요청에 따라 A/B는 기존14:25~14:42 증거/로그·관련 소스의 시간순 대조만 담당한다. 추가 라이브 점검은 담당/부족 지표/방법/시간 합의 전 미배정이며 기존 작업 중단 요청0·새RTSP접속/부하/운영변경0·자동복귀3파일 동결 유지. 확인된 EOS/SDP 응답실패와 앞선 저하의 동일 원인 여부는 미확정이다. [담당표](../tooling/CODEX_SKILL_ADOPTION.md)·[근거/원본 절대경로](evidence/engine_batch_gpu_20261023.json)의`development_tool_coordination.rtsp_diagnosis_followup` 참조.

14:54 누락 자료 조회 범위 확정: A/B만 운영14:20~14:35 보존 로그1회(30초 제한)와 기존 Prometheus의CPU/네트워크 자료 존재 확인 최대2회(각15초)를 수행한다. 자동 재시도·새 호스트 계측·카메라 접속·엔진/통합 중복 조회0. camera-offload14:51:54 공개 회신은 운영/장비/공유도구 변경0이며14:20 이후 연결 이력의 구체 회신은 대기다.

14:42 후속 읽기 진단: 후속14:36:39~49의10.03초에는 frames127556→127556으로0FPS·인덱서0·CPU약17%가 관측됐다.14:34:51 EOS 뒤 운영 자체 복구가RTSP SDP 응답 시간초과로 실패했다. 현재 입력을 열지 못하는 상태와14:25 저하의 동일 원인 여부는 미확정이다. Primary 카운터63778→0 감소는RESET으로 구분하며 음수 처리율로 사용하지 않는다. 카메라 링크/TCP 연결 존재만으로RTSP 정상 판정하지 않는다. 운영 재시작/설정 변경·새 카메라 접속 없이 원인 확인을 이어가며 새 시험은 보류한다.


**14:05 관측의 지연 인계 추가(조치 전 이력):** 30.323360초 전체28.426929FPS/14.246442Hz였지만 마지막5.188020초는 처리84630→84747·Primary42316→42376, **22.551955FPS/11.565105Hz로 보호 기준 미달**이었다.7표본 모두 인덱서13개·CPU99.760~99.904%, 오류/드롭/재시작 증가0·운영 식별 보존·GPU/변환0. 통합 측이 전체/실패창 차분과CPU6구간을 재계산했다. 전체 평균만으로 회복 PASS로 판정하지 않는다. 이는14:13:56 reload 이전 이력이며, 이후 조치 완료·14:27 엔진 반환·14:36 RTSP 입력 실패와 구분한다. 현재 새 배정 없음·자동 재시도0을 유지하고 단독 원인/채팅 책임/재부팅 원인은 확정하지 않는다. [근거](evidence/engine_batch_gpu_20261023.json).

10-23 **P6.2 운영 FPS 진단·중복 인덱싱 수정 담당 지정**: A/B 원시 자료 재계산에서 CPU99.84~99.99%·인덱싱7개 합계3.94~5.11코어와 운영16.57~17.60FPS를 확인했다. 변경 없이 인덱싱0·CPU46.97~54.27%·30.29초 평균30.01FPS로 단기 회복. CPU 경합이 주된 원인으로 판단되나 단독 기여/채팅 귀속은 미확정, PrimaryHz·장기 안정은 미검증이다. 사용자 지시로 A/B는 공유 개발도구 중복 방지 수정, 엔진은 현재 회복 읽기 확인, ROI는 자체 계측 보완을 담당한다. 구체 수정/적용은 대기, GPU 배정 없음·운영 변경0·**P6.2 PLANNED/I56 OPEN/DONE9/37 유지**. [근거](evidence/engine_batch_gpu_20261023.json)·[담당/다음 순서](../tooling/CODEX_SKILL_ADOPTION.md).

10-23 **P6.2 엔진 정확도·영상4입력 사전점검 중단·GPU 반환 보고 수신**: 첫5.0229초 운영25.09FPS/12.54Hz로27/13.5 기준 모두 미달했다. GPU·변환0,9회·카메라별12결과 NOT_RUN·정확도 NOT_EVALUATED. 중단 원시 수치 저장·재계산, 자체 시험 컨테이너0·이번 실행 전후 운영/고정파일 보존. 잔여 배정 종료·새 배정 없음, 운영 회복 후 별도 조율한다. 기존 max4 raw batch1/2/4 PASS 및 **P6.2 PLANNED·I56 OPEN·DONE9/37 유지**. [근거](evidence/engine_batch_gpu_20261023.json)·[인계](handoffs/engine_batch_20261023.md).

10-23 **P6.2 ROI 한 쌍 pilot 보호 중단·12:35:02 GPU 조기 반환**: 24FPS·12/8/6Hz 독립2채널3조건을 배정했으나 사전점검30.18초29.49FPS/14.75Hz PASS 후 첫 CPU 영상 변환 중 운영27FPS 또는13.5Hz 미달 보호로 중단했다. 중단 순간 수치·어느 지표인지는 미기록이다. 검증된 변환0·GPU/수집기/시험 컨테이너 미시작·6결과 NOT_RUN, 정확도/성능 NOT_EVALUATED. 자체 프로세스0·운영 보존 확인, 정리 후10.03초31.71FPS/15.75Hz는 단기 회복 관측이며 지속 성능이 아니다. 오류/드롭/재시작 증가0·재시도 없음·운영 미반영, **P6.2 PLANNED·I56 OPEN·DONE9/37 유지**. [근거](evidence/two_camera_baseline_20261023.json)·[범위/한계](VIDEO_INFERENCE_CONTRACT.md#two-camera-pilot-20261023).

10-23 **P6.2 max4 후보 생성·GPU batch1/2/4 PASS / 11:51:15 GPU 반환**: 별도 FP16 후보를52.14초에 생성했고 profile0 min1/opt4/max4·batch5 정상 거부를 확인했다. 한 실제 영상의 서로 다른4프레임에서 후보 단건 대비 batch2/4 raw 출력 최대차0. 기존 운영 엔진은 profile1/1/1로 batch2/4 불가를 확정했다. 기존 대비 raw 최대차5.75·사람 점수 최대차0.00868이 있어 정답 기반 정확도는 NOT_EVALUATED다. 초기 마운트 오류·반복 프레임 다양성 실패를 보존하고3차 검증 PASS. 원본 engine/ONNX/config SHA·운영 컨테이너 동일, 관측 오류/재시작 증가0·자체 시험 컨테이너/프로세스0 확인. 후보는 전용 worktree에 보존, 운영 미반영. 공유2/4입력 앱·실물4카메라 성능은 잔여이며 **P6.2 PLANNED·I56 OPEN·DONE9/37 유지**. [결과](evidence/engine_batch_gpu_20261023.json)·[인계](handoffs/engine_batch_20261023.md).

10-23 **P6.2 엔진 배치 사전점검 원본 통합 완료(미커밋)**: 현재 소스 기준 작업 패치만 반영해 요청 batch와 profile0 min/opt/max를 대조하고 범위 불일치·잘못된 값은 실패로 처리한다. 테스트의 실제 엔진 객체 검사와 SDK 경계 격리2곳도 보완했다. **원본77 PASS·Ruff PASS**, CPU1코어/nice19 검증·GPU/카메라/Docker 접근0. 기존 변경·Git index를 보존했다. **min1/opt4/max4 후보 준비만 완료**이며 엔진 생성·출력 비교·공유2/4입력·성능 실검증은 오케스트레이션 시험과 장비 순서 조율 후 진행한다. 운영 미반영·P6.2 PLANNED·I56 OPEN·DONE9/37 유지. [검토·검증·백업](handoffs/engine_batch_20261023.md).

10-23 **P6.2 2채널 기준 측정 사전조건 미충족**: 운영1채널 36.03/36.84초 관측에서 처리16.29/18.37FPS·실제추론8.16/9.17회/초·CPU 중앙100%, 관측 오류/재시작 증가0. 유선 수신8.73/무선 송신8.39Mbps는 NIC 합계다. 사용자의 다른 채팅 비간섭 조건을 확인했으나 인덱싱의 채팅 귀속을 분리할 수 없어 신호0·새 GPU0을 유지했다. 기존 도구의 nano1/2채널 격리 설정 준비·42 PASS·Compose2개 PASS, 실제2채널·ROI 개선 효과는 미검증이다. 다음은 병행 개발 작업 종료 후 운영1채널 회복→격리1/2채널 비교이며 기존 상태·완료 수를 유지한다. [분석·운영 코드 대조](VIDEO_INFERENCE_CONTRACT.md#two-camera-baseline-20261023)·[근거](evidence/two_camera_baseline_20261023.json).

10-23 **B 최신 통합본 GPU·2보드 무선 DDS·실영상 미리보기 실증 / 종료 재전송·정리 완료**: B DS6.3/TRT8.5/Python3.8 격리 환경에서 Pose·Helmet GPU 추론과 감독자·Agent·제어기·실제 ROS 2/DDS·브라우저를 연결했다. 기본 OSD/preview 조합의 정지는 기존 `DS_OSD_PROCESS_MODE=0`으로 해소했으며 JIT 원인으로 단정하지 않는다. **301.2446초 B8,887프레임/A7,657프레임 증가·DDS555원본(관측275/이벤트280) 중앙 ID/해시 일치**, 미리보기131조회 중130성공·2초 stale1회 차단 후 회복, Firefox640×360 새 영상4장/3회 변화·JS7·ACK 재시도1 PASS. 제품 변경은 조회 HTML의 pattern/favicon2곳이며 이미지 ID 검증·엔진0444 복사·CPU OSD는 격리 시험 설정 보완이다. A 운영37개 동일·관측 오류/재시작0·AP/운영 설정 변경0. **관측 종료경계 이벤트2건은 소비 만료(원본 보존), 이후 DDS 자동 종료가 AI 중지보다 빨라 남았던161건은 AI 재시작 없이25.4초 내 재전송 ACK를 확인했다. 최종1,962원본 중앙 ID/SHA 일치·committed·대기0, 늦은 재전송 이벤트의 현재 결과 전달0을 확인했다. A 운영37개·양쪽 네트워크·기존 엔진을 보존하고 시험 프로세스/컨테이너·터널·포트·키/인증정보를 정리했다.** 전체 기능 완료나 운영 반영으로 표시하지 않으며 O5 IN_PROGRESS·I68 OPEN·DONE9/37 유지. [실증·잔여 근거](evidence/edge_b_integrated_20261023.json).

10-23 **O5 현재 담당 영상 미리보기 통합 PASS(격리)**: 기존 프레임 저장소→노드 영상 API→담당 검증 릴레이→조회 화면을 연결했다. **Python134·JS7·Firefox1 PASS**, 합성 영상 A→B·JPEG640px·오래된 프레임/이전 실행 차단·실제320/768/1024/1440px 확인. 2초 간격 POC 미리보기이며 연속 영상·새 B GPU/무선은 미검증이다. 운영37컨테이너 유지·AP/운영 설정/추가 설치0. **O5 IN_PROGRESS·I68 OPEN·DONE9/37 유지**. [범위/실행법](EDGE_ORCHESTRATION_POC.md#owner-preview-20261023)·[근거](evidence/edge_owner_preview_20261023.json).

O5 미리보기 마감 검증: 소스48개 해시·Python3.8 문법26파일·문서 링크2,054개·WBS37행/완료9행·P6.2 경로 일치 PASS. 구성원 해시를 대조한 소스/시험 묶음과 실패 기록을 보존했다. 전용 브라우저/서버/프로필 정리, 실제320/1440px 화면·PDF 첫 쪽 육안 확인, 사내 HTML/PDF HTTP200·로컬 바이트 일치. B Python3.8 실제 실행과 새 GPU 통합은 미검증이다. 오전08:00 KST까지 마지막268.4초 운영 관측10회에서 프레임8,043 증가·오류/재시작0·운영37개 동일을 확인했다. 새 통합 기능의 실장비 장시간 시험으로 해석하지 않는다.

10-23 **O5 담당 조회 API·POC 화면·DDS 연결 PASS(격리)**: 기존 제어기에 현재 담당/실행·최근 저장·최근20개 배정 상태 조회를 연결했다. **조회/담당32·인계74·JS6·Firefox1·DDS 통합1 PASS**, 실제320/768/1024/1440px·키보드/인증/통신 실패 검증. DDS 원본555건 ID/해시 일치·영상 접수467건·미처리0, A→B→A 배정1/2/3 조회 확인. 운영37컨테이너 유지·AP/운영 설정/추가 설치0. **영상 재연결·자동 판단 사유 전체 이력·새 B GPU/무선은 잔여**이며 O5 IN_PROGRESS·I68 OPEN·DONE9/37 유지. [범위/사용법](EDGE_ORCHESTRATION_POC.md#owner-view-20261023)·[근거](evidence/edge_owner_view_20261023.json).

앞선 담당 조회 단계 마감 검증: 문서 로컬 링크2,038개·WBS37행/완료9행·P6.2 경로/JSON 일치, 소스37개 해시·Ruff·공백 검사 PASS. 실제320/1440px 화면과 진행판 PDF 첫 쪽 육안 확인, 사내 HTML/PDF HTTP200·로컬 바이트 일치. 전용 DDS/브라우저 시험 폴더4개·키·프로필 정리, DDS 시험 컨테이너 잔여0. 새 영상 재연결/실장비 통합은 미완료.

10-23 **O4 자원 자동 판단→인계·DDS 통합30분 PASS(격리)**: 지속 과부하 판단, 실행기 강제 종료/같은 작업 복구, 정상 복구 후 역전환 방지를 기존 인계에 연결했다. **원본8,407건 ID/해시 일치·영상 접수 이벤트6,653건·최종 미처리/만료0**, 관련74·MQTT1·DDS 단기/30분 각1 PASS. 운영37컨테이너 유지·AP/운영 설정 변경0·전용 시험/키 정리. 모형 AI/통제 보고이며 새 B GPU·2보드 무선 DDS·실제 AI 지연/패킷 손실은 잔여다. O1/O2/O3/O4/O7 IN_PROGRESS·I68 OPEN·DONE9/37 유지. [범위/실행법](EDGE_ORCHESTRATION_POC.md#automatic-handoff-20261023)·[근거](evidence/edge_automatic_handoff_20261023.json).

자동 통합 마감 검증: 문서 로컬 링크2,023개·WBS/JSON37행/완료9행·P6.2 경로 정합 PASS. 소스/시험 묶음 해시·Ruff·변경 문서 공백 검사 PASS. 사내 HTML/PDF HTTP200·로컬 바이트 일치, PDF 첫 쪽 육안 확인. 전용 실행/컨테이너/키 정리, 기존 운영37개 유지.

10-23 **O7 DDS 통합·적체 보완30분 PASS(격리)**: 첫30분의 적체/만료·인계 재개 실패를 보존하고 공통 송신 회차20→100건으로 보완했다. 재시험 **원본8,339건 ID/해시 일치·영상 이벤트6,641건·최종 미처리0**. 이전 A 보존 접수1건은 같은 원본으로 저장 후 만료 차단됐고 그 외 만료0이다. 관련45·실제 DDS3·MQTT5·단기/30분 각각1 PASS, Ruff PASS. 운영37컨테이너 유지·AP/운영 설정 변경0·전용 시험/키 정리, ROS 이미지만 A 캐시 보존. 새 B GPU/무선·기관 계약·자동 판단은 잔여이며 O1/O2/O3/O4/O7 IN_PROGRESS·I68 OPEN·DONE9/37 유지. [범위/한계](EDGE_ORCHESTRATION_POC.md#dds-integration-20261023)·[근거](evidence/edge_dds_integration_20261023.json).


10-23 추가 시험에서 DB 파일 생성과 테이블 준비 사이의 시험 관측 경합1건을 재현했다. 제품 저장소 오류와 구분해 시험의 스키마 준비 확인을 보완한 뒤2 PASS를 확인했다. 과거30분의 잔여1건 자체를 복구한 결과가 아니라 별도 결정적 재현이다.

10-22 **O2 AI 제어·상태 보고 연결 구현**: 허용 manifest 시작/중지→실행 세대/실제 backend·모델 지표→Agent→제어기를 연결했다. 명령 영속화/중복·오래된 세대 거부, 부모 종료·상속 락, CPU/과거 지표 거부·Agent 재기동을 포함해 **격리454 PASS/2 SKIP·Ruff PASS**. A18,086프레임 증가·소스 오류/재시작 증가0, 시험 AI 잔여0. 새 감독자의 B 실장비 시험은 재인증 후 잔여이며 O1/O2 IN_PROGRESS·I68 OPEN·DONE9/37 유지. [상세/실행법](EDGE_ORCHESTRATION_POC.md#service-control-20261022)·[근거](evidence/edge_service_control_20261022.json). 다음 O3 중앙 단일 담당/결과 저장 경계를 진행한다.

10-22 **B 기존 AI 서비스 통합 PASS**: B 전용 SDK·FP16 엔진9개, 실제 `main.py→DeepStream→영속 접수→격리 MQTT`를 연결했다. **5분9,090프레임·재시작1분1,863프레임·사람 이벤트119건 수신**. 관련464 PASS/2 SKIP·Ruff PASS, A 운영37컨테이너/원본 엔진·양쪽 네트워크 보존. B 환경 보존·시험 프로세스/터널/인증 정리. Agent의 AI 상태/제어·자동 인계는 다음 O2이며 O1/O2 IN_PROGRESS·I68 OPEN·DONE9/37 유지. [상세·제약](EDGE_ORCHESTRATION_POC.md#sdk-inference-20261022)·[근거](evidence/edge_b_inference_20261022.json).

10-22 **O1 보고서 재대조·SSH 영상30분 PASS**: 보고서 인쇄15쪽의 AEC 간 원본 전달과 연산 분산/A 전체 장애 경로를 구분했다. 임시 수신기 SPS/PPS 보강 후 B **1800.18초·53,970프레임·29.98FPS·최대 간격0.602초**, A **54,100프레임 증가·오류/재시작 증가0**. 초기 실패·합성4/운영 보호6사례와 실제 결과를 보존했다. A37컨테이너·양쪽 경로 유지·임시 통로/파일/인증 정리, 제품/운영 설정·설치 변경0. B SDK/AI 수명주기→F-29/F-30은 잔여이며 O1/O2 IN_PROGRESS·I68 OPEN·DONE9/37 유지. [원문 대조·결과](EDGE_ORCHESTRATION_POC.md#report-reassessment-20261022)·[근거](evidence/edge_rtsp_soak_20261022.json).

10-22 O1 영상30분 마감 검증: B1800.18초·53,970프레임·29.98FPS·최대 간격0.602초, A54,100프레임/오류·재시작 증가0. 합성4·운영 보호6사례와 B 합성90프레임 확인, 제품 회귀시험은 제품 코드 변경이 없어 재실행하지 않았다. 비문서 기준1,161파일 중 진행판 렌더러/템플릿2개만 변경; WBS37/DONE9·로컬 링크1,956개·Ruff·HTML/PDF 생성/첫 쪽 육안·기존 HTTP200/바이트 일치 PASS. 원본 로그38항목·CSV 해시 일치, 양쪽 시험 프로세스/파일·터널/인증·로컬 임시 폴더 정리. [근거](evidence/edge_rtsp_soak_20261022.json).

10-22 **O1 AP 관리 접속점 조사**: `192.168.2.1`의 DNS 이름 `Sawwave.lan`·SSH22/Dropbear2019.78 확인, 웹 후보8포트 연결 거절. 제공 admin 계정의 SSH 인증1회가 거부됐고 사용자는 별도 계정/모델을 모른다고 확인했다. AP와 게이트웨이 동일성·모델·브리지/WDS·CCTV망 라우팅 지원은 미확정이며 장비 라벨 또는 관리 담당자의 조회 정보가 필요하다. 기존 상위망 라우팅과 CCTV 직접 경로 지원을 구분하며 방식 선택은 보류한다. 운영 설정/배선 변경0·O1/O2 IN_PROGRESS·I68 OPEN·DONE9/37 유지. [상세](EDGE_ORCHESTRATION_POC.md#ap-audit-20261022)·[근거](evidence/edge_ap_audit_20261022.json).

AP 조사 검증: 운영37컨테이너 ID/이미지/상태/시작시각·A 라우팅 불변, AP 설정 명령0·B 접근0·카메라 추가 연결0. 비문서 추적1,156파일 중 진행판 렌더러/템플릿2개만 변경. WBS37행/완료9행 상태 일치·문서 링크1,936개 유효·Ruff/HTML/PDF 생성/첫 쪽 육안 확인 PASS·기존 HTTP200/로컬 바이트 일치. 인증1회 거부 후 추가 시도0·임시 인증 도우미/파일 정리. AP 모델·브리지/카메라 라우팅 지원 판정은 장비 라벨 또는 관리 담당자의 조회 정보 확보 전 미완료.

10-22 **O1 폴 간 무선망 기반 직접 수신 계획으로 수정**: A/B가 같은 SAWWAVE_5GX_Y·BSSID·채널149·게이트웨이192.168.2.1을 사용하고 CCTV는 A의 직결망(.0.100)에 있음을 읽기 전용 확인했다. 동일 물리 스위치는 필수가 아니며, CCTV→A 폴 네트워크→무선 백홀→B 경로를 기준으로 L2/라우팅 조건을 나눴다. AP 모델/실제 백홀·직접 수신은 미확인, B 유선 프로필은 비활성 보존. 운영 설정/배선 변경0·O1/O2 IN_PROGRESS·I68 OPEN·DONE9/37 유지. [수정 계획](EDGE_ORCHESTRATION_POC.md#wireless-plan-20261022)·[조사 근거](evidence/edge_wireless_plan_20261022.json).

이번 계획판 검증: WBS37행/완료9행·진행판 상태 일치, 로컬 문서 링크1,923개 유효, 렌더러 Ruff PASS, HTML/PDF 생성·PDF 첫 쪽 육안 확인 PASS, 기존 HTTP HTML/PDF200·로컬 바이트 일치. 작업 전 비문서 추적1,156파일 중 진행판 렌더러/템플릿2개만 변경, 나머지1,154개 동일. A 운영37컨테이너·A/B 경로 유지·B 프로필 비활성 확인, SSH/임시 인증 파일 정리. AP 내부 설정·무선 백홀 직접 RTSP/AI 인계·브라우저 조작은 미검증.

10-22 O1 B 유선 준비 마감 검증: 새 cctv-b-test .0.20/24 프로필의 비활성/자동OFF/게이트웨이·DNS 없음/기본경로 제외/DAD3000 설정 조회 PASS. 기존 B 프로필·주소·라우팅과 A37컨테이너·라우팅 유지·운영 오류/재시작 증가0. 현 직결망 ARP FAILED는 관측 범위 내 결과이며 스위치망 중복 판정은 대기. 문서 외 추적1156파일 중 진행판2개만 변경, Ruff·렌더·PDF 요약 육안·WBS/JSON37행/완료9행·링크70개·HTML/PDF HTTP200/바이트 일치 PASS. 임시 SSH/인증 보조 파일 정리, B 준비 프로필 보존. [근거](evidence/edge_wired_preparation_20261022.json).

10-22 **O1 B 유선 프로필 준비 완료·비활성 유지**: `cctv-b-test`에 후보192.168.0.20/24·자동 연결OFF·게이트웨이/DNS 없음·기본 경로 제외·IP충돌 검사3초를 저장했다. 현재 A-CCTV 직결망에서 ping0/3·ARP FAILED로 응답 장비는 없었으나, 미연결 스위치망의 최종 중복 검사는 대기다. B 기존 주소/라우팅/프로필과 A 운영37컨테이너 유지·오류/재시작 증가0. 케이블/활성화/설치 변경0·O1/O2 IN_PROGRESS·DONE9/37 유지. [상세](EDGE_ORCHESTRATION_POC.md#wired-profile-20261022)·[근거](evidence/edge_wired_preparation_20261022.json).

10-22 O1 네트워크 후속 마감 검증: 원인(A-CCTV 직결·B 유선 미연결/상위망 경유) 확인, 기존A＋B SSH 경유60초 수신 PASS. 독립 직접 접속은 공용 스위치/배선 전환 전 미해결. 진행판 Ruff·렌더·PDF 요약 육안 PASS, WBS/JSON37행/완료9행·계획 링크69개 정상. 문서 외 추적1156파일 중 진행판 렌더러/템플릿2개만 변경·1154개 불변. HTML/PDF HTTP200·로컬 바이트 일치·서버 재시작0. 운영37컨테이너·양쪽 라우팅 유지, 임시 통로/프로세스/파일/인증 정리·압축 로그 SHA 및 인증정보 제외 검사 PASS. [검증 근거](evidence/edge_network_20261022.json).

10-22 **O1 B 네트워크 원인 확인·임시 우회 동시 수신 PASS**: A-CCTV 직결(사용자 확인), B 유선 NO-CARRIER·CCTV 요청의 상위망 경유를 실측했다. 기존 A 운영＋B SSH 경유 수신에서 A 약60초1799프레임 증가·B60.30초1756프레임/29.97FPS·운영 오류/재시작 증가0. **독립 직접 접속은 미해결**이다. 당시 공용 스위치안은 로컬 실험 대안이며 현재 폴 간 무선망 계획을 따른다. 운영37컨테이너·양쪽 라우팅 유지·설치0·임시 통로/파일/인증 정리. B SDK 호환 잔여·O1/O2 IN_PROGRESS·I68 OPEN·DONE9/37 유지. [상세](EDGE_ORCHESTRATION_POC.md#network-followup-20261022)·[근거](evidence/edge_network_20261022.json).

10-22 O1 SDK·RTSP 마감 검증: 엔진 A9/9·B0/9, 동시 RTSP 시도 A60.16초/1792프레임·B TCP554 timeout. 진행판 렌더러 Ruff·HTML/PDF 생성·PDF 요약 육안 PASS. WBS/JSON37행·완료9행 정합, 계획 로컬 링크67개 정상. 문서 외 추적1156파일 중 변경2개는 진행판 렌더러/템플릿이며 나머지1154개 불변. 기존 엔진 검사기 소스·원본 로그 압축 SHA256 일치. HTML/PDF HTTP200·로컬 바이트 일치, 서버 재시작/설정 변경 없음. 실장비 임시 프로세스/파일/인증/SSH 정리 완료. [검증 근거](evidence/edge_sdk_rtsp_20261022.json).

10-22 **O1 SDK·엔진/동시 RTSP 실장비 검사 완료 — B 호환·접속 불합격**: [상세](EDGE_ORCHESTRATION_POC.md#sdk-rtsp-preflight-20261022)·[근거](evidence/edge_sdk_rtsp_20261022.json). 동일 프로젝트 엔진9개 A9/9 로드, B0/9(Magic tag 불일치). A CUDA12.6/TRT10.3/DS7.1, B CUDA11.4/TRT8.5/DS6.3·기본pyds 없음·libgstrtspserver 누락. 동시 접속 시도에서 A 1080p1792프레임/60.16초/29.94FPS, B CCTV TCP554 timeout/0프레임. A 운영＋추가 접속은 유지됐으나 두 호스트 동시 수신은 실패. B eth0 DOWN·IPv4 없음, Wi-Fi 게이트웨이 경유 경로의 차단 위치는 미확정. 운영37컨테이너·원본 엔진 불변·운영 소스 오류/재시작 증가0·설치/제품 코드/운영 설정 변경0·시험 파일/인증/SSH 정리. 다음 B CCTV 경로와 SDK 정비 방식 확정 후 재시험. O1/O2 IN_PROGRESS·I68 OPEN·DONE9/37 유지.

10-22 O2 30분 보고 마감 검증: 1800.12초/A1703·B1669건·양쪽 중지/재접속 PASS, 오류/누락/중복0·DB 무결성 정상. 관련103시험/0 SKIP·진행판 렌더러 Ruff PASS. 기존 소스/시험9파일 동일·계획 링크64개·WBS/JSON37행/완료9행 정합. 문서 외 추적1156파일 중 변경2개는 진행판 렌더러/템플릿이며 나머지1154개 불변. PDF 요약 육안·HTML/PDF HTTP200 및 로컬 바이트 일치. 시험 프로세스/임시 파일/인증/SSH 정리 완료. [소스 해시·원본 로그·검증 수치](evidence/edge_reporting_soak_20261022.json).

10-22 **O2 실장비 2대 30분 보고·Agent 중지/재접속 PASS**: [상세 결과](EDGE_ORCHESTRATION_POC.md#reporting-soak-20261022)·[근거](evidence/edge_reporting_soak_20261022.json). 10:52:31~11:22:31 KST, 1800.12초 관측. A 1,703건/B 1,669건, 오류·예상 밖 stale·sequence 누락/중복0. 각 Agent 약21초 중지→약10초 후 stale→재실행 후 약2초에 online, 다른 노드 보고 유지. 첫 시험 eMMC commit 최대35.19초/DB 잠금 오류를 재현해 시험 state/log 경로만 /dev/sda1로 이동 후 재검증했다. 관련103 PASS/0 SKIP·DB 무결성 PASS·운영 컨테이너37개 ID/이미지/시작시각 유지. 제품 코드/운영 설정/설치 변경0·시험 프로세스/파일/인증/SSH 정리. 30분 초과 안정성·AI 제어/인계·ROS 2는 잔여. O1/O2 IN_PROGRESS·I68 OPEN·상위DONE9/37 유지.

10-22 O2 원격 보고 마감 검증: 최종103시험/0 SKIP·Ruff PASS, 실장비2대 각5회/online·정상 종료와 원격 임시 파일/프로세스0 확인. 소스9파일 해시·계획 링크62개·WBS/JSON37행/완료9행 정합. 진행판 요약 육안·HTML/PDF HTTP200/로컬 바이트 일치. 문서 외 추적1156파일 중1154개 불변, 변경2개는 진행판 렌더러/템플릿이다. 운영 설정/배포·추가 설치0. 중간 저장 오류1건 및 단독/전체 재검증 경과는 [근거](evidence/edge_remote_reporting_20261022.json)에 보존했다.

10-22 **O2 Jetson 2대 HTTPS 원격 자원 보고 구현·실장비 검증 완료**: [실행법·호환성·검증 범위](EDGE_ORCHESTRATION_POC.md#remote-reporting-20261022). 192.168.2.141/Python3.10.12와192.168.2.203/Python3.8.10의 AGX Orin 2대가 각자 CPU/GPU/메모리를 수집해 동일 제어기에 **각5회·1초 간격 보고, 모두online**을 확인했다. **최종103 PASS/0 SKIP·Ruff PASS**. 추가 설치0·운영 서비스/설정/배포·CCTV 변경0, 시험 프로세스/포트·원격 임시 파일·시험 인증정보/SSH 연결 정리 완료. 단기 보고 검증이며 장시간 안정성·AI 제어·ROS 2·재배치는 잔여다. O1/O2 IN_PROGRESS·O3~O8 PLANNED·I68 OPEN·상위DONE9/37 유지.

10-22 O2 자원 실측 마감 검증: 코드7파일 근거 해시 일치·관련78시험/0 SKIP·Ruff PASS. 계획 로컬 링크56개·WBS/JSON37행/완료9행 정합, 진행판 생성·요약 첫 쪽 육안·HTML/PDF HTTP200 및 로컬 바이트 일치. 작업 시작 당시 문서 외 추적1156파일 중1154개 불변이며 변경2개는 진행판 렌더러/템플릿이다. 구현 대상은 앞 단계의 격리 모듈/시험과 새 수집기/시험에 한정했다. 운영 서비스 재시작·설정/배포·클럭 변경 없음. [근거](evidence/jetson_resource_reporting_20261022.json).

10-22 **O2 Jetson CPU·GPU·메모리 실측 보고 구현 완료**: [실행법·정의·한계](EDGE_ORCHESTRATION_POC.md#jetson-resources-20261022). 표준 라이브러리로 커널 통계를 읽고 격리 제어기에 주기 보고한다. **78 PASS/0 SKIP·Ruff PASS**, 현재 AGX Orin 1대에서 1초 간격3회 보고/정상 종료·마지막 CPU34.65%/GPU2.5%/메모리32.94%. 미측정은null·실측은simulation=false·AI 상태 미수집. 운영 서비스/설정/배포·클럭·CCTV 변경0, 두 번째 보드/원격·네트워크·AI 제어는 잔여. O1/O2 IN_PROGRESS·O3~O8 PLANNED·I68 OPEN·상위DONE9/37 유지.

10-22 O2 모형 등록/보고 마감 검증: 새 코드5파일의 시험 근거 SHA256 일치·기존 제품/설정540파일 불변을 최종 확인했다. 계획 링크48개·WBS/JSON37행/완료9행 정합, 진행판 생성·PDF 요약 육안·HTML/PDF HTTP200/바이트 대조 PASS. [게시 검증 수치](ONLINE_PROGRESS.md). 단위/통합42 PASS와 CLI 검증 이후 제품 코드 변경 없음; 전체 회귀·실장비 시험은 잔여다.

10-22 **O2 모형 2노드 등록·주기 보고 구현 완료**: [실행법·현재 API](EDGE_ORCHESTRATION_POC.md#mock-nodes-20261022). 운영과 분리된 loopback HTTP·임시 SQLite·노드별 인증으로 등록/재등록·sequence/boot 차단·상태 freshness·실패 재시도를 구현했다. 단위/실제HTTP42 PASS·Ruff PASS, CLI1초 간격 각3회 보고/종료 확인. 기존 제품/설정540파일 불변·운영/GPU/CCTV 접근0. O1/O2 IN_PROGRESS(모형 등록/보고 부분 완료)·O3~O8 PLANNED·I68 OPEN·상위DONE9/37 유지. 최초 샌드박스 소켓 차단(33 PASS/HTTP9건 미실행) 후 loopback 허용 환경에서 전체42시험 재실행 PASS. 새 의존성/운영 설정/배포 변경 없음. 다음은 O1 장비/기관 계약 확인과 O2 실자원·AI 시작/중지 연결이며 모형 결과를 F-18/16/22/23의 실장비 합격으로 처리하지 않는다. [검증 근거](evidence/edge_node_mock_20261022.json).

10-22 **공유 대화·과제 원문 대조 및 ROS 2 반영**: 사용자 제공 기능연동 정의서와 연차보고서의 관련 절을 직접 확인했다. EGC/AEC 재배치(F-29/30)와 ENC Active 전환(F-25~28)을 구분하고 노드 등록·자원/서비스 보고·정책/모델·ROS 2/DDS 시험을 [기존 계획](EDGE_ORCHESTRATION_POC.md#source-review-20261022)에 연결했다. O1 요구사항 사전점검 IN_PROGRESS·O2~O8 PLANNED·I68 OPEN·D10 추가. 기존48–78시간은 인계 핵심만의 추정이며 확대 범위/기관 gRPC 통합 공수는 재산정한다. 제품 구현·운영 변경·실장비 시험0, 상위 완료9/37 유지. 다음은 보드/SDK·기관 ROS 타입/RMW·gRPC 계약을 고정하고 O2 모형2노드 등록·주기 보고를 구현하는 것이다. 원문에서 확인한 REST/DDS/gRPC의 구간 구분을 유지한다. 검증: 원문2개 SHA256·관련 절/표 대조, 계획 로컬 링크42개·하위8개·WBS/JSON37행/완료9행·I68/D10 정합 PASS. 렌더러 Ruff/문법·HTML/PDF 생성 PASS, PDF 요약/수정WBS쪽 육안 확인. HTML/PDF HTTP200·로컬 바이트 일치, 제품/설정/배포/시험538파일 해시 불변. 제품 단위시험·ROS 2 실행·GPU/실장비·전체 브라우저 조작은 미실행.

10-22 **Jetson 2대·CCTV 1대 오케스트레이션 소스 검토·계획 완료**: [계획 원본](EDGE_ORCHESTRATION_POC.md)에 기존 runtime/계측/MQTT/Outbox/관제 경로, 실제 동적 소스 변경 미구현, 전용 1카메라 프로세스 제어·단일 담당 버전·늦은 결과 차단·영상 재연결을 정리했다. P6.2-O1~O6 PLANNED·I68 OPEN, 추가48–78시간은 초기 추정이며 기존11월 배정에 포함되지 않았다. 링크39개·WBS/JSON37행·완료9행 정합, 진행판 렌더러 Ruff/문법·HTML/PDF 생성·HTTP200/로컬 해시 대조 PASS. 제품/설정/배포/시험538파일 불변·GPU/실장비 시험0·DONE9/37 유지. 다음 단위는 O1의 보드/SDK·양쪽 RTSP 접근·독립 제어 호스트·격리 구성/전환 상한 사전점검이다. 기존 P5.1/P5.2 순서·운영 시험 승인 범위는 자동 변경하지 않는다.

10-19 P5.1 **H264 보완 이미지 운영 적용·3분 확인 완료**: 같은 AI의1파일 임시 비교에서 처리28.16→30.08FPS·최대 출력 도착 공백0.455→0.178초를 확인하고 원본 복구 후24.70FPS/0.479초(후속22.12FPS)를 기록했다. 이후 설정 대조·복귀12시험 PASS를 거쳐 이미지1항목만 ccbfe02a로 전환했다. **새 AI c6aac881 healthy·3분29.97FPS/추론14.99회·오류/파이프라인 재시작/PTS역행0**, 비대상6서비스 불변. 최대 출력 공백0.302초·원격 브라우저/장기 검증 잔여이며 해결 완료로 표시하지 않는다. P5.1 IN_PROGRESS/I54 OPEN·DONE9/37 유지. [전환·복구·한계](VIDEO_INFERENCE_CONTRACT.md#live-h264-runtime-20261019).

10-19 P6.4 선행 **Jetson·미니PC 분리 설계 문서화**: 소스/그래프로 외형 DB·crop·조건·Alert JSONL·결과 DB 결합을 확인하고 조회 묶음은 Jetson, MQTT/EdgeX 서버·센서·장치 제어는 미니PC에 배치하는 최소 수정안을 정리했다. 현재 소스 정의와 실행 목록 차이, 어댑터 Redis 메시지버스/검증, 주소/기동/백업 이행을 포함했다. AP는 사용자 확인 폴당4대·총16대, 두 스위치의 포트 사양/배선 후보를 연결했다. [분리안·검증 범위](../architecture/JETSON_MINIPC_SPLIT.md). 문서 대조만 수행했으며 제품/운영 변경·분리 실행 시험0, P6.4 PLANNED·완료9/37 유지. 다음은 실제 AP/전원·미니PC 사양 확정 후 격리 후보 구성 작성이다.

10-19 **스마트폴4대·총16카메라 POC 구성 확인**: 사용자 답변으로 Orin AGX2대·NX2대 여분 보유와 폴당 CCTV4대, Jetson·PoE 스위치·미니PC 및 SAWWAVE AP 사용 계획을 기록했다. 배치/소프트웨어 역할 분담은 제안 단계이며 AP 모델·백홀·미니PC 사양·장비 접근일·동시 가동 범위는 미확정이다. 코드/운영 변경·실장비 시험0, 완료9/37 유지. 다음은 폴별 구성/주소·센서 경로 확정 후 기존 P6.2~P6.4/P7.1에서 보드별4채널과4폴 통합 검증 범위를 구분하는 것이다. [범위 원본](POC_SCOPE.md#smartpole-four-sites-20261019).

10-19 **11월 1차 POC 범위 확정·실행안 반영(현장 일정 미정)**: 11-20 내부 준비 → 11-23~27 현장 POC를 제안한다. 사용자가 낙상·영상·센서/출력 중심 1차 현장 POC를 선택했다. 싸움·월담·실물4카메라 등 전체 요구사항·선행조건은 후속 완료 대상으로 유지한다. 주5일×6시간 가정 시 준비25일/150시간, 결함 여유20% 제외 배정120시간이다. C++ 전면 전환을 일정에 추가하지 않고 라이브 보완 실측→단일 낙상 판정→장치/센서→다중·복구 순서로 진행한다. 전체 범위 추가 공수·NX 확보일·현장 접근은 미확정이므로 납기 보장이 아니다. 운영 변경0·완료9/37 유지. [주간 실행안·판단 시점](WBS.md#poc-before-december-20261019).

10-19 P5.1 **웹 라이브 끊김 재현·H.264 송출 탐색 비용 로컬 보완**: 45초 관측에서 처리26.57FPS·송출25.98패킷/초·최대 도착 공백0.385초·영상 시각100ms 초과42회를 확인했다. 매 출력 바이트를 Python으로 순회하던 H.264 시작 코드 탐색을 내장 검색으로 교체했다. 같은120프레임의 보정 합계 중앙1371.05→6.41ms·프레임 p95 42.48→0.106ms, 출력 바이트3회 동일·41시험/Ruff PASS. 함수 CPU 비교이며 실제 화면 개선·전체 원인 확정은 아니다. 수정1파일 후보 ccbfe02a 생성·CPU smoke PASS·운영 미반영·P5.1 IN_PROGRESS/I54 OPEN·완료9/37 유지. [결과·C++/참고 파이프라인 검토](VIDEO_INFERENCE_CONTRACT.md#live-h264-scan-20261019).

10-19 P6.4 선행 **AGX/NX 후보 구성·장치 이력 복구 로컬 검증 완료**: 후보 이미지 전체 ID·GPU venv·화면 세션을 보드별로 선택하도록 보완하고 기존 영속 DB·소스 고정 검사를 유지했다. **후보/Compose78시험·백업14시험=고유92 PASS·Ruff PASS**, 실제 Compose 해석/검사기2경우 PASS(NX는 가상 이미지·빈 venv 경로 선택 시험). 장치3종의 완료/미확정 명령 재출력 차단·복원 후 신규 이력/재시작 보존을 모의 장치로 확인했다. 운영 ID/이미지/시작시각 동일·GPU/이미지 빌드/교체0. NX 이미지·SDK/엔진·16GB 성능·실제 전체 이행/복구는 잔여, P6.4 PLANNED/I07 OPEN·완료9/37 유지. [구성·검증 범위](../guides/JETSON_EDGEX_FIELD_CHECKLIST.md#orin-nx16-compatibility).

10-19 P6.4 선행 **Orin NX16GB 배포 준비 로컬 구현 완료**: 공통 Compose에 모델·DeepStream 설정·GPU venv·TensorRT 캐시 경로 선택과 누락 디렉터리 자동 생성 차단을 추가했다. NX 경로 예시와 선택형 `--load-engines` 검사로 빈/누락 엔진·로드 실패를 식별한다. **관련 고유97시험 PASS·Ruff PASS·현재 AGX Compose 해석 PASS**. 엔진 로드 분기는 모의 TensorRT로 검증했으며 실제 NX 엔진 생성/로드·메모리/성능·설치/복구는 미실시다. 운영 컨테이너 재시작/교체·이미지 빌드0, 공통 추론/API/DB·1080p/신뢰도/4카메라 목표 유지. P6.4 PLANNED·I07 OPEN·완료9/37 유지. [설정·실행 절차](../guides/JETSON_EDGEX_FIELD_CHECKLIST.md#orin-nx16-compatibility).

10-19 **Orin NX 16GB 호환 검토·대응 기준 반영**: 사용자 확인 모델은 Orin NX16GB이며 전환 여부/JetPack/캐리어보드는 미확정. 현재 AGX64GB·L4T36.5.2와 공통 소스/ARM64 배포 경로, 호스트 SDK·GPU Python 의존성을 확인했다. 공통 소스·NX 엔진 재생성·보드별 최소 override·16GB 공유 메모리/1→2→4채널 실측을 P6.2/P6.4에 연결했다. 기능/1080p/신뢰도·4카메라 목표·완료9/37·기존 우선순위 유지. 제품/운영 변경·NX 시험0, 실행 호환성 검토를 성능 보장으로 표시하지 않음. [조건과 근거](../guides/JETSON_EDGEX_FIELD_CHECKLIST.md#orin-nx16-compatibility).

10-19 P5.2 **Pose 클래스 반복 검사 축소·로컬 검증 완료**: 저장100영상 **15,005프레임 출력 동일**, CPU 후처리 중앙 **2.179→1.821ms(약16.4% 감소)**. 느린 텐서8개의 단독/경쟁640회 출력 동일·경쟁 p95 **32.96→22.95ms**. **56 PASS·Ruff PASS**. 현재 **30W·systemd 정상·운영30초30.00FPS/14.97회**, 5서비스 관측 전후 동일. 새 GPU/운영 중단/배포0이며 실제 GPU 지연 개선은 미확인이다. P5.2 IN_PROGRESS/I56 OPEN·완료9/37 유지. 다음은 소스 고정·실행/복구 사전점검 후 승인된 GPU100·정상30분 재검증 → 단일 판정 → 다중. [결과·한계](MODEL_INFERENCE_METRICS.md#fall-pose-filter-20261019) · [근거](evidence/fall_pose_filter_20261019.json).

아래는 각 작업 당시 기록입니다.

10-19 P5.2 **50W 비교 완료·기준 미달·운영 복구 완료**: 동일r4·엔진·1080p·신뢰도0.5 유지. GPU9 PASS·실제 경보 최대4.986→4.497초. 정상RTSP30분 오경보0건·추론 최저14.924/중앙14.995회·0/49구간 하한14.25 미달·지연변동0.873초. 같은 AI복구43.15초·29.69FPS/14.81회·다른4서비스 유지. **비교 미달·50W 미채택, 관리자30W 복귀 필요**. 시험34.03분·복구43.15초로 승인45분+5분 이내다. 재부팅 전후37컨테이너 설정/상태 일치·31가동을 확인했다. 부팅 사전점검의SDK15초 timeout은 같은 조건 재점검PASS이며 Docker가 기존 서비스를 복구했으나 systemd 실패 표시/부팅 안정화는I43 OPEN으로 관리한다. P5.2 IN_PROGRESS/I56 OPEN·DONE9/37(24.3%)·운영 후보 미배포 유지. r4 전체GPU100·독립 평가·다중·운영 승격 잔여; 싸움 보류. [30W/50W 비교](MODEL_INFERENCE_METRICS.md#fall-power50-20261019) · [근거](evidence/fall_power_comparison_20261019.json).

아래는 각 작업 당시 기록입니다.

10-19 P5.2 **r4 재검증·운영 복구 완료, 처리율·지연변동 미달**: 1080p·신뢰도0.5·동일 엔진/30W 유지. 기존0/진단53 차이는 같은 정상 반복 영상에서 자세 후보720→1,919·추적 재연결0→83과 함께 발생했다. 발목 상승의 하강 오인·착석 이력 유지·다리 투영 판정을 보완했고 중복 제거 후 낙상 계산으로 CPU 중앙5.626→2.251ms(약60% 감소), 저장15,005프레임 출력 동일이다. **r4 CPU100 TP50/TN50·기록된 정상7경보→0, GPU9 경보 시점 일치·실제 지연최대4.986초**. r4 정상RTSP30분 오경보0건·추론 최저13.634/중앙14.136회·38/49구간 하한14.25 미달·지연변동0.654초. 같은 AI복구43.30초·29.99FPS/14.98회·다른4서비스 유지. r3 30분FP6·추가20분FP7과 시험DB 준비 실패/복구 기록은 보존했다. **374 PASS/2 SKIP·실행/복구12 PASS·Ruff PASS**. 50W 검토에서 기본Compose와 현재 AI의12항목 차이를 기록했으나, 후속 점검에서 운영 보존 drop-in이 이미 설치·적용된 것을 확인해 정정했다. 전력 전환/재부팅은 미실시다. P5.2 IN_PROGRESS/I56 OPEN·DONE9/37(24.3%)·운영 미배포 유지. [결과·한계](MODEL_INFERENCE_METRICS.md#fall-cadence-fix-20261019) · [근거](evidence/fall_cadence_fix_20261019.json).

아래는 각 작업 당시 기록입니다.

10-19 P5.2 **추가 GPU 진단 1회·30분 관측·운영 복구 완료, 후보 확정 보류**: 1080p·신뢰도 0.5·고정 r2를 유지했다. 후처리 최대 **431ms 중 스레드 CPU 11ms**(계산 외 시간 약 97.4%), 해당 호출 GC/페이지 폴트 0·자발적 문맥 전환 113회를 기록했다. 준비 300초 이후 CPU quota 제한 증가는 0이다. 보존 텐서 8개의 CPU 48회 비교에서 출력은 같았고, 단독 최대 15.73ms·경쟁 스레드 추가 시 최대 98.05ms로 대기 영향이 재현됐으나 실제 GPU 앱의 정확한 대기 원인은 미확정이다. 이번 계측 반복 시험은 **정상 영상 경보 53건·30초 49구간 중 48구간 추론율 미달**(최저 13.35/중앙 14.02회), 지연 변동 0.267초·파이프라인 오류/드롭/재시작 0이었다. **같은 운영 AI 복구 43.85초·29.98FPS/14.99회**, 다른 4서비스 불변·추가 1회 승인 범위 이내·운영 모델 미교체. 다음은 대기 구간과 입력 간격/추적 전환·53경보 원인 분리 → 최소 보완/고정 재검증 → 단일 판정 → 다중 → 운영 준비다. P5.2 IN_PROGRESS/I56 OPEN·완료 9/37 유지. [실행·분석 근거](evidence/fall_postprocess_diagnostic_20261019.json) · [결과와 한계](MODEL_INFERENCE_METRICS.md#fall-postprocess-diagnostic-20261019).

10-19 P6.3 선행 **정기 백업 누락 보완·로컬 11시험 통과**: 10-16 실제 경로 대조에서 어댑터 전용 DB 2개가 정기 백업에 빠진 것을 확인했다. 지정 경로의 필수 DB 검사·동명 Outbox 분리·WAL/권한 보존을 추가했고 누락 3건 실패 재현 후 11시험·Ruff·Bash 문법 검사를 통과했다. 스크립트는 수정했으나 **타이머의 추가 경로 설정은 미적용**, 새 전체 예약 실행은 잔여다. 10-16 관측 백업 파일 크기 합 79.19GB·빈 DB 페이지 4.48GB는 용량 가정과 구분해 기록했으며 원본 삭제/VACUUM은 하지 않았다. I41 FIXED_LOCAL·I22 OPEN·P6.3 PLANNED 유지. [근거](evidence/backup_coverage_20261019.json) · [백업·복구 절차](../handover/BACKUP_RESTORE_RUNBOOK.md).

아래는 각 작업 당시 기록입니다.

10-16 P6.3 선행 I64 **수정 이미지·복귀 구성·온라인 백업 준비 완료, 운영 미반영**: 명령 기능과 지표 서버를 분리한 수정은 관련 8시험·Ruff를 통과했다. 후보 이미지 `ab366dd3`는 기존 17레이어와 실행 설정을 유지하며, 이미지 자체의 격리 시험에서 HTTP 200·명령 비활성(0)을 확인했다. 운영 구성 9항목 및 후보/복귀 프로필 대조를 마쳤고, **DB 2개 온라인 백업·무결성 검사 통과**(Outbox 전달 완료 861,538건·대기 0건)를 확인했다. 백업 후 **29.96FPS·추론 14.98회/초**, 드롭/재시작 증가 0·운영 6컨테이너 불변이다. 부팅 시에도 후보 이미지를 유지할 설정 초안은 미설치 상태다. 복귀 모의 실행은 자동 승인 검토가 차단해 구성 검증까지만 완료했으며, 실제 전환·복귀·재부팅·수집/알림은 잔여다. **운영 4up/1down·P6.3 PLANNED·I64 OPEN·완료 9/37 유지**. 낙상 추가 GPU 진단은 중단 승인 답변 대기다. [근거](evidence/adapter_metrics_20261016.json) · [운영 확인 방법](../operations/edgex-aiot-pilot.md#지표-수집과-명령-기능의-구분).

10-16 P5.2 **r2 GPU100·30분 실행 완료, 지연 변동 기준 미달**: 1080p30·사람/Pose0.5·같은 엔진/소스를 유지했다. **GPU100 TP50/FN0/FP0/TN50·조기/중복0·CPU경보시점100/100 일치**, 실제경보 지연 중앙2.642/p95 3.816/최대4.527초·3초 초과10/5초 초과0이다. **정상RTSP30분 오경보0건**으로 착석 보완을 확인했고49개30초 구간 최저14.879/중앙15.002회·RSS+0.45MiB·추론/카메라/드롭/재시작0이다. 다만 **지연 변동0.589초>고정상한0.5초로 r2 미달**이며 기준을 변경하지 않는다. 약24분52초 지연 최대 구간과 후처리 최대375→530ms 증가가 겹쳤으나 정확한 원인은 아직 미확정이다. **4회운영복구 PASS·최종30.01FPS/14.97회**, 시험·복구 합약68.2분·운영미배포. 다음은 후처리 순간 지연 추적/보완→고정후보 재검증→단일판정→다중→운영 준비·싸움 보류. P5.2 IN_PROGRESS/I56 OPEN·DONE9/37(24.3%) 유지. [판정·지연 구간](MODEL_INFERENCE_METRICS.md#fall-r2-final-gpu-20261016) · [실행 근거](evidence/fall_r2_final_gpu_20261016.json). 추가 원인 분리: 저장RTSP952입력×2회 CPU후처리에서 최대25.47ms·반복결과952/952 일치로530ms 지연은 미재현했다. GPU 실패 구간과 준비300초 이후의 CPU quota 제한 증가는0이다. 실제 CPU 계산/실행대기/GC를 구분하는30분 GPU 계측을 준비했고12시험·고정223입력·읽기전용 운영점검 통과. 추가 시험38분·복구5분의 운영 중단 승인은 자동검토 차단 후 사용자 답변 대기이며 아직 실행하지 않았다. 아래는 각 작업 당시 기록이다.

10-16 P5.2 **RTSP 오경보 원인 보완·r2 짧은GPU 재검증 완료**: 1080p30·사람/Pose0.5·같은 엔진을 유지했다. r1의 정상 착석 중 단일 관절 흔들림이 하강 이력으로 보존되는 오류를 실제RTSP에서 재현하고, 여러 과거 관측 또는 bbox 높이 감소로 교차 확인하도록 공통 판정을 보완했다. **저장GPU100 CPU 재생 TP50/FN0/FP0/TN50·조기/중복0**,99영상의 경보 결과 동일·00702 한 건3.150→3.283초(+0.133초),최대4.446초다. **실제RTSP 약60초 비교 r1 오경보1→r2 0·잘못된 전환228→0**,339 PASS/2 SKIP·복구9시험 PASS. 후속2회 각각시험약81~82초·복구43초, 최종같은AI **29.96FPS/15.02회**·다른4서비스 유지·운영 미배포. **r2 GPU100 전체경로·30분 최종검증은 잔여**, r1 미달 기록은 보존한다. 다음은r2 고정/최종검증→단일판정→다중→운영 준비·싸움 보류. P5.2 IN_PROGRESS/I56 OPEN·DONE9/37(24.3%) 유지. [원인·수정·검증 한계](MODEL_INFERENCE_METRICS.md#fall-rtsp-transition-20261016) · [근거](evidence/fall_rtsp_transition_20261016.json). 아래는 각 작업 당시 기록이다.

## 주말 연속 진행 지시 — 2026-10-16

사용자는 현재 검증 종료 후에도 WBS 잔여 업무를 순서대로 계속 진행하도록 지시했다. 우선순위는 낙상 후보 판정→다중 카메라 검증→운영 적용 준비, 싸움 보류다. 1080p/0.5·후보 판정 기준과 실패 증거를 유지한다. 현재 GPU4묶음은 합계148분 상한으로 승인됐고 매 묶음 복구를 확인한다. 후속 업무는 준비·분석·코드/검증을 자율 진행하되 실제 실물·현장·관제 조건의 미확인을 합격으로 처리하지 않는다. 사용량 초기화권은 최대1개만 허용되었으며 현재 에이전트의 사용은0개다. 현재 제공된 도구에 Codex 사용량/초기화권 실행 기능이 없어 직접 소비·한도 복구를 보장할 수 없다. 각 작업의 결과·복구 상태·다음 단계를 기록해 한도나 세션 종료 후 이어갈 수 있게 한다.

10-16 P5.2 **후보r1 미달 판정·운영 복구 완료**: 1080p30·사람/Pose0.5·같은 엔진/소스211을 유지한 **GPU100영상은 TP50/FN0/FP0/TN50·조기/중복0·CPU 경보100/100 일치**로 통과했다. 실제 경보 지연 중앙2.656/p95 3.819/최대4.524초·3초 초과13/5초 초과0이다. **30분 정상RTSP 반복 관측에서 낙상 오경보30건**이 발생해 후보를 채택하지 않는다. 처리율49개30초 구간 최저14.860/중앙15.005회, 지연 변동0.325초·추론/카메라/드롭/재시작0·RSS+139.9MiB. **4묶음 시험·복구 합약69분(승인148분 이내)**, 매 복구약43초·최종같은AI30.01FPS/14.97회·다른4서비스 유지·운영 모델 미교체. 다음은 RTSP 원시관절·추적/전환 이력 재현→보완/재검증→단일후보 재판정→다중→운영 준비, 싸움 보류. P5.2 IN_PROGRESS/I56 OPEN·DONE9/37(24.3%) 유지. [결과·한계](MODEL_INFERENCE_METRICS.md#fall-final-gpu-20261016) · [실행 근거](evidence/fall_final_gpu_20261016.json).

10-16 P5.2 **늦어도10/21 단일 카메라 후보 판정 준비 완료**: 사용자 확인으로 내부 지연 **목표3초·상한5초**를 고정했다(현장·인증 기준과 별도). **1080p30·사람/Pose0.5**와 같은 엔진, 현재 소스211파일·총798파일 해시를 고정하고 GPU100영상(20/40/40)과 단일 입력30분 시험을 준비했다. 준비 검증 **34 PASS·Compose101개·GPU 없는 import/최종 해시 대조 PASS**. 현재 CPU회귀 낙상50/정상50·미탐/오탐0, 지연 중앙2.556/p95 3.738/최대4.446초·3초 초과9건/5초 초과0건이다. **신규GPU/중단/배포0·운영5개 동일**, GPU 실행 승인 대기. **승인된 창 확보 즉시 GPU비교→연속시험·분석→조기 판정**, 늦어도10/21 채택/미달/미확인 기록, 이후 다중→운영 준비·싸움 보류. P5.2 IN_PROGRESS/I56 OPEN·DONE9/37(24.3%) 유지. [판정 기준·일정·실행 범위](../testing/FALL_SINGLE_CAMERA_CANDIDATE_20261021.md) · [준비 근거](evidence/fall_candidate_lock_20261016.json). 아래 기록은 각 작업 당시 상태다.

10-16 P5.2 착석 오탐 보완: **1080p30·사람/Pose0.5 유지**, 저장GPU100영상 최종 CPU회귀에서 추가80 **TP40/FN0·FP1→0/TN40**, 기존20 **TP10/TN10** 유지·조기/중복0. 후면00689 지연 **3.250→2.317초**, 다른49개 낙상 지연 동일·이번 추가 악화0. 착석 자세만으로 경보를 올리지 않고 실제 하강/수평 몸통을 확인하며, 다리 가림과 느린 하강의 유효 근거를 보존했다. **447 PASS/2 SKIP·Ruff PASS·속도300조건 일치**, 원자료400개/현재 소스 해시 확인. 신규GPU/중단/배포0, 종료 후30초 운영 **29.95FPS/14.98회·재시작 증가0·다른4서비스 유지**. **기존 지연5건·GPU/독립/다중/운영 검증 잔여**, P5.2 IN_PROGRESS/I56 OPEN·DONE9/37(24.3%) 유지. 다음은 지연 근거 보완→고정GPU→다중→운영 준비, 싸움 보류. [결과·검증·한계](MODEL_INFERENCE_METRICS.md#fall-seating-gate-20261016). 아래 기록은 각 작업 당시 상태다.

10-16 P5.2 숙인 자세 후 후면 낙상 보완: **1080p30·사람/Pose0.5 유지**, 저장GPU100영상 CPU회귀에서 추가80 **TP39/FN1→TP40/FN0·FP1/TN39·조기/중복0**, 기존20 TP10/TN10 유지. 남은00795를 **정답 후2.479초** 검출했고 나머지99영상 경보/후보/전환·지연 동일, 추가 오탐/탐지 손실/이번 지연 악화0. **435 PASS/2 SKIP·Ruff PASS·속도300조건 일치**, 원자료400개·현재 소스 해시 확인. 신규GPU/중단/배포0, 종료 후30초 운영 **29.94FPS/14.98회·재시작 증가0·다른4서비스 유지**. **착석FP1·이전 지연5건·GPU/독립/다중 검증은 잔여**, P5.2 IN_PROGRESS/I56 OPEN·DONE9/37(24.3%) 유지. 다음은 잔여 품질 보완→GPU 재검증→다중→운영 준비, 싸움 보류. [결과·검증·한계](MODEL_INFERENCE_METRICS.md#fall-support-transition-20261016).

10-16 주간보고 후 P5.2 지연 원인 분석 완료: 저장GPU9영상에서 숙임 억제 한 조건만 비교해 지연5건의 원인을 재현했다. 조건 제거 시 청소 조기경보가 재발해 채택하지 않았고, 2건은 기존 경보 누적이 정답 전 시작됐음을 시계 추적으로 확인했다. 제품/신규GPU/운영 변경0·P5.2 IN_PROGRESS/I56 OPEN·DONE9/37(24.3%) 유지. 다음은 정답 전 정상 동작을 누적하지 않는 하강/지지 변화 보완 후 GPU 재검증 → 다중 → 운영 준비다. [분석 근거](MODEL_INFERENCE_METRICS.md#fall-latency-cause-20261016) · [주간보고](WEEKLY_REPORT_20261016.md).

10-16 [이번 주 업무보고(10-12~10-16)·다음 주 계획](WEEKLY_REPORT_20261016.md): **전체 WBS 완료24.3%(9/37), 낙상 계획100영상 GPU 평가100%(100/100)**. 세 주간업무의 최종 종료는0/3이며 보완·검증 진행 중이다. 최신 CPU후보 미탐1/오탐1·지연 증가5건, 2/4채널 인수 미통과·최신 낙상 후보 운영 승격 미실시를 구분했다. 다음 주는 잔여 낙상 보완/고정 GPU 재검증 → 다중 카메라 → 운영 후보·복귀 준비 순서다.

10-16 P5.2 전방 미탐·숙임 조기경보 보완 후보: **1080p30·사람/Pose0.5 유지**, 저장GPU100개 CPU 재생에서 후속80 **TP38/FN2→TP39/FN1·FP1/TN39 유지·조기1→0/중복0**, 기존20 TP10/TN10 유지. 전방00683은 직전 직립→숙임→하강을 연결해 **지연2.400초**로 검출했다. **기존TP/TN 손실0이나 기존TP5건 지연이0.533~1.267초 증가**해 품질 최종 승인으로 보지 않는다. 정상 착석00932 오탐1·청소 후00795 실제 낙상 미탐1 잔여. 접힘 제한으로 실제 낙상을 놓친 중간안은 철회했다. **421 PASS/2 SKIP·Ruff PASS·속도300조건 일치**; 신규GPU/중단/배포0, 같은 운영AI 종료 후30초 **29.96FPS/14.98회·재시작 증가0·다른4개 유지**. P5.2 IN_PROGRESS/I56 OPEN·싸움 보류·DONE9/37(24.3%) 유지. 다음은 잔여 품질·지연의 시간적 근거와 고정 GPU/다중 시험 준비이며, 이100개는 독립 성적이 아닌 회귀 자료다. [후보·검증·지연 한계](MODEL_INFERENCE_METRICS.md#fall-pose-controls-20261016) 아래 기록은 각 작업 당시 상태다.

10-16 P5.2 하강 움직임 보완·CPU100영상 회귀: **1080p30·사람/Pose0.5 유지**, 기존 GPU의 경보/후보100개 일치를 먼저 확인한 뒤 동일 출력 재생에서 후속80 **TP35/FN5→TP38/FN2**, 정상 **FP1/TN39·조기1/중복0 유지**, 기존20 **TP10/TN10 유지**. 기존 탐지 손실·추가 오탐/조기·기존TP 지연 악화0, 후면00952 **5.212→2.479초**, 후속80 탐지 지연 최대 **4.313초**. 같은 인물의 영상PTS·고신뢰 관절 하강을 추가했고 회귀를 만든 정적 점수/접힘 억제안은 철회했다. **고유408 PASS/2 SKIP·Ruff PASS·속도300조건 일치**. 이번 신규GPU/운영중단/배포0; CPU 재생 중 운영25.26FPS/12.67회, 종료 후30초 **30.58FPS/15.29회·재시작 증가0·다른4개 유지**. **미탐2·착석 오탐1·청소 조기1과 GPU 전체 재검증이 남아 P5.2 IN_PROGRESS/I56 OPEN·DONE9/37(24.3%) 유지**. 이100개는 보완에 사용한 회귀 자료이며 독립 성적이 아니다. 다음은 잔여 품질 보완→다중→운영 준비, 싸움 보류다. [변경·검증·잔여](MODEL_INFERENCE_METRICS.md#fall-temporal-followup-20261016) 아래 기록은 각 작업 당시 상태다.

10-16 후속80영상 GPU 재평가·운영 복구 완료: **1080p30·사람/Pose0.5·동일 후보 엔진 유지**, 낙상40/정상40에서 **TP35/FN5/FP1/TN39·조기1/중복0**, 영상 단위 **정밀도97.22%·탐지율87.50%·특이도97.50%·F1 92.11%**. 24,004프레임·GPU12,004회·PTS판정1,949건 검증, 추론/카메라/드롭 오류0. 처리 중앙 **29.64FPS·14.84회/초**, 탐지된35건 경보 지연 **중앙2.600초·최대5.212초**. 정상 착석 오탐·숙인 청소 동작의 조기경보·접힌 자세/후보 시간 부족 미탐을 확인했다. 각40개 시험 **22분8초/24분51초**, 복구·처리율 확인 **52초/49초**로 승인45분+5분 이내. 동일 AI 최종 **29.98FPS/14.98회·재시작 증가0**, 다른4개 유지·모델 미교체. **평가는 완료했으나 품질 보완은 남아 P5.2 IN_PROGRESS/I56 OPEN**, 싸움 보류·**DONE9/37(24.3%)** 유지. 다음은 저장GPU 출력의 착석/숙임·미탐·지연 보완/회귀 → 다중 카메라 → 운영 준비다. 배우/현장 독립·지속15회 여유·장시간 합격은 아니다. [결과·실패 사례·복구](MODEL_INFERENCE_METRICS.md#fall-remaining80-20261016) 아래 기록은 각 작업 당시 상태다.

10-16 낙상 새 엔진·GPU20영상 회귀 완료: **1080p·사람/Pose0.5 유지**, Pose 배포 경로와 호스트 FP16/L1 빌드로 GPU 평균 **114.83/120.31→64.69ms(약44–46% 감소)**. 기존20개 **TP10/FN0/FP0/TN10·조기/중복0**, 6,001프레임·GPU3,001회·PTS/추론/카메라 오류0. 처리 중앙 **29.63FPS·실제 추론14.84회/초**(범위27.38–29.90FPS/13.71–14.97회)로 지속30FPS/15회 여유는 미확정이다. 경보 지연6개 단축/4개 동일·악화0, 후면00925의 **4.446초와 자세 후보 공백**은 남았다. 동일 운영 AI 복구 **30.07FPS/15.02회·재시작 증가0**, 다른4개 유지·운영 모델 미교체. 시험15분6초·최초 시작→healthy15분20초·최종 결과→처리율 확인59초로 승인25분+5분 이내. 변환기4시험·복구9시험 PASS. P5.2 **IN_PROGRESS**, 싸움 P5.7 **PLANNED(사용자 보류)**; **DONE9/37(24.3%)·진행2/검증7/대기3/계획16**. 다음은 고정 후보의 **미사용80영상 재평가 → 다중 카메라 → 운영 준비**이며 성능 여유·후면 지연은 잔여로 관리한다. [결과·한계](MODEL_INFERENCE_METRICS.md#fall-performance-20261016) 아래 기록은 각 작업 당시 상태다.

10-16 P5.7 **IN_PROGRESS**: 승인된 주간5·야간1 **GPU6회 추출 완료(1080p·신뢰도0.5)**. 영상6,680프레임·관절 출력3,341프레임·0.5 이상 검출7,668건을 확보했고 전체 처리/PTS·중복ID 검증을 통과했다. 첫 시도는 X11 소켓 누락으로 추론 전 실패해 읽기 전용 연결을 복원했으며 실패 기록을 보존했다(추론 전 실패1·성공6·운영 중단2회). **최초 시작→최종 healthy14분11초, 마지막 추출→복구·30초 처리율 확인45초**, 동일 AI/이미지·비대상4개 유지, 복구 후 **29.43FPS·추론14.72회/초·재시작0**. 실영상 싸움 학습0·운영 미배포이며 실제 사람쌍 ID/연속성·배우/촬영 그룹 분리가 다음이다. **DONE9/37(24.3%)·진행2/검증8/대기3/계획15**. [실행 결과·한계](MODEL_INFERENCE_METRICS.md#fight-gpu6-execution-20261016) 아래 기록은 각 작업 당시 상태다.

10-15 P5.7 공식 가이드·촬영 그룹 확인: **AI Hub 공식2019 통합 가이드북 확보, 관련5쪽과 XML83개 대조 완료**. `person_1`은 영상 내 행위자, `character`는 시나리오 성별/연령대이며 전역 배우 ID가 아니다. 학습/검증 분리에 필요한 **원본 파일→촬영 회차→익명 배우 코드 연결표**를 잔여 조건으로 구체화했다. 우리 싸움 탐지의 일방적 공격 범위를 놓치지 않도록 **AI Hub 폭행/싸움 두 분류 검수**를 반영했다. 개발 라벨5건·GPU6회 개정2는 유지하고 **실영상학습0·신규GPU0·운영 미배포**다. GPU 중단 승인·인물ID/촬영 그룹 검수 잔여,1080p/0.5·P5.7 IN_PROGRESS·DONE9/37(24.3%) 유지. [공식 근거·적용](MODEL_INFERENCE_METRICS.md#fight-group-guide-20261015)

10-15 P5.7 GPU 추출안 개정2: **총6회 중 마지막 입력을 검수한 야간 영상으로 교체해 주간5·야간1,223초·1080p6,680프레임**으로 구성했다. 개발 정답5건(싸움2/비싸움3)이 있는 두 원본을 포함하며, 파일명 계열 차이를 배우/촬영 독립성으로 인정하지 않는다. **50파일 해시·입력 연결·Compose 사전 점검 PASS, 복구 모의15시험 PASS**. 기존 실행안/원본은 보존했다. 시험20분+복구5분 범위의 새 운영 중단 승인 대기이며 **실영상 학습0·신규GPU0·운영 미배포**다. 승인 후 관절 추출→실제 인물ID/그룹 검수→첫 학습 순서이며,1080p/0.5·P5.7 IN_PROGRESS·DONE9/37(24.3%) 유지. [현재 입력·실행안](MODEL_INFERENCE_METRICS.md#fight-development-download-20261015)

10-15 P5.7 학습 입력 연결 완료(오프라인): **검수한 사람쌍 라벨+GPU 관절 기록→기존 학습 JSONL 연결, 관련71항목 PASS·Ruff PASS**. 원본 PTS·큰 인물ID·쌍별 정답을 보존하고 미검수 ID/그룹·평가 예약·중복/겹침 정답·시각 단절을 거절한다. **실영상 싸움 학습0회·실영상 가중치0·신규GPU0**이며 합성 CPU3에포크는 앞선 기능 검사다. 현재 개발 라벨3건은 GPU ID/그룹 연결 전이므로 실제 학습 입력으로 승격하지 않았다. 새GPU6회 운영 중단 승인·별도 촬영 그룹/다양성 검수 잔여,1080p/0.5·운영 미배포·P5.7 IN_PROGRESS·DONE9/37(24.3%) 유지. [현재 단계·연결 규격](MODEL_INFERENCE_METRICS.md#fight-development-download-20261015)

10-15 P5.7 Pose 자료 연결·다인ID 충돌 보완: 같은 프레임의 두 사람에게 같은 임시ID가 배정되는 문제를 **4실패로 재현 후 수정**했다. 라벨 없는 캡처 변환기를 추가하고 기존GPU 원자료1영상 **76프레임/143검출의 PTS·좌표·ID→48×139특징 연결**을 확인했다. **관련169 PASS·Ruff PASS**, 기존20영상/1,501tensor의 CPU재생에서 수정 전후 경보 프레임·시각 **20/20 동일**. 원자료의 다인 검출67프레임은 실제2인 정답/성능을 뜻하지 않는다. **실영상싸움학습0·신규GPU0·운영배포0**, I67 VERIFY(로컬 후보), 평가 예약38개/선행 근거·운영6파일 불변.1080p/0.5 유지·P5.7 IN_PROGRESS·DONE9/37(24.3%) 유지. [결과](MODEL_INFERENCE_METRICS.md#fight-pose-capture-20261015)

10-15 P5.7 싸움 초기 학습 경로 구현: **2인 COCO17 특징·시계열 TCN·오프라인 학습 명령**을 추가했다. 상대 위치·신뢰도0.5·결측 마스크·실제PTS·큰 인물ID를 보존하고 인물 순서 대칭, 평가 예약/원본/촬영 그룹 중복·기존 출력 덮어쓰기를 차단한다. **관련41 PASS(새28+기존13), Ruff PASS, 합성 CPU3에포크→후보 저장/재로딩 확인**. 이는 기능 검사로 **실영상 싸움 학습0·실영상 가중치0·GPU 학습0**이며 정확도 개선 근거가 아니다. 예약38후보/기존 근거·운영6파일 불변,1080p/0.5 유지. P5.7 IN_PROGRESS·DONE9/37(24.3%) 유지. 다음은 별도 개발 영상·정상 대조/그룹 검수와 GPU Pose 특징 추출 연결이다. [구현·검증](MODEL_INFERENCE_METRICS.md#fight-tcn-pipeline-20261015)

10-15 P5.7 학습 상태·착수 조건 정리: **싸움 학습0회·새 가중치0·모델 성능 미측정**. 현재38후보는 독립 평가 예약 풀이라 학습에 사용하지 않는다. AI Hub171 목록189파일/12종에 별도 정상 분류가 없고, XML41개에 명시적 전역 배우/세션 필드가 없음을 확인했다. **최종200장면 확보를 초기 학습의 선행조건으로 두지 않고**, 별도 양·음성 개발 자료/그룹 분리·특징/학습 경로 검증 후 초기 학습한다. 정상 대조 후보 AI Hub62는 공식 설명만 확인했으며 승인/원본/이용 조건 검토·수신은 미실시다. 1080p/0.5·운영 유지, P5.7 IN_PROGRESS·DONE9/37(24.3%) 유지. [학습 착수 조건](MODEL_INFERENCE_METRICS.md#fight-training-readiness-20261015)

10-15 P5.7 잔여27후보 대표 구간 분류: **27영상·각2초·1,614연속프레임(54시트)**에서 타격 동작 후보6·접촉 후 이동 후보11·판정 보류10을 기록했다. 기존11개와 합쳐 **38후보 모두 일부 구간 관측 완료**이며, 전영상 검수·독립38사건·최종 정답 승인과는 다르다. 파일명/XML 장소 불일치2건은 원본을 유지하고 분리 키 사용을 보류했다. 원본 영상/XML27쌍·프레임 해시/연속PTS PASS, 선행5근거·운영6파일 불변.1080p/0.5·AI중단/GPU/학습0. **P5.7 IN_PROGRESS·완료9/37(24.3%)** 유지. 다음은 정상/유사 행동·배우/촬영 세션 근거 보강과 전체 사건 문맥·정답 승인이다. [결과](MODEL_INFERENCE_METRICS.md#fight-context-20261015) · [근거](evidence/fight_context_review_20261015.json)

10-15 P5.7 종료 전후 연속 검수: **11구간·879고유 프레임(49시트)**과 전체화면 문맥22개를 확인했다. 제지 후 분리3·쓰러진 사람 주변 동작/재접촉 판정 보류3·화면 밖 이탈4·먼 거리에서 파일 종료1로 구분했다. 분리/이탈 시각을 실제 공격 종료로 대입하지 않아 **종료 정답 승인0·최종 독립 평가셋 미확정**이다. 원본 영상/XML11쌍·879프레임 해시/연속PTS PASS, 선행4근거·운영6파일 불변.1080p/0.5·AI중단/GPU/학습0. **P5.7 IN_PROGRESS·완료9/37(24.3%)** 유지. 다음은 공격 강도·전후 문맥·나머지27후보 분류와 정상/유사·촬영 그룹 근거 보강이다. [결과](MODEL_INFERENCE_METRICS.md#fight-end-20261015) · [근거](evidence/fight_end_review_20261015.json)

10-15 P5.7 시작 경계 연속 프레임 검수: **11구간·514고유 프레임(27시트)을 생략 없이 확인**했다. 기존 접촉 전환 후보8개의 범위를0.501~1.001초에서 **0.067~0.167초**로 좁혔다. 보류3개는 눈에 보이는 접촉/당김 기준점을 추가했으나 최초 시작은 가림/정의 문제로 미확정이며 시작 지연 평가에서 제외 사유를 남긴다. 시간 범위 축소는 공격성·정답 정확도·모델 성능을 뜻하지 않는다. 원본 영상/XML11쌍·514프레임 해시/연속PTS PASS, 원본 후보·선행 검수·운영6파일 불변.1080p/0.5·AI중단/GPU/학습0. **P5.7 IN_PROGRESS·완료9/37(24.3%)** 유지. [결과](MODEL_INFERENCE_METRICS.md#fight-contiguous-20261015) · [근거](evidence/fight_contiguous_review_20261015.json)

10-15 P5.7 우선11영상 경계 표본 검수: **315표본/293고유 프레임을 실제 디코드PTS로 대조**, 접촉·당김 전환 시각 후보8개(폭0.501~1.001초), 가림/정의 불명확3개 보류. 종료는 제3인 개입3·시야 이탈4·파일 끝 접촉1·종료 지속 미확인3으로 분류했다. **전영상 최초 공격·최종 정답 승인은 아님**: 11개 모두 학습/채점 승격false, 정상 구간 자동 추출0. 원본 영상/XML11쌍 해시·315표본 PTS/해시 PASS, 후보 manifest·선행 감사·운영6파일 불변.1080p/0.5·운영 유지, AI중단/GPU/학습0. **P5.7 IN_PROGRESS·완료9/37(24.3%)** 유지. [영상별 결과](MODEL_INFERENCE_METRICS.md#fight-boundary-20261015) · [검수 sidecar](evidence/fight_boundary_review_20261015.json)

10-15 P5.7 후속 라벨·시간축 검수: **38후보의 행동551구간(접촉 후보379·위협133·쓰러짐39)**을 분리 기록했다. 사건 헤더와 첫 접촉 후보가1초 넘게 다른 영상11개(헤더가 먼저7·나중4)를 우선 검수 대상으로 지정했다. 대표 차이는 +79.57/+54.20/−75.30초이며 모델 경보 지연이 아니라 라벨 간 차이다. 대표4영상 **36,987패킷 PTS 누락/중첩0**,30/29.97FPS만으로 큰 차이를 설명할 수 없음. 검사기 **23 PASS·Ruff PASS**. 원본 라벨·38후보 manifest·1080p/0.5·운영 설정 불변, 학습/GPU/AI중단0. 최종 정답·독립 평가셋 미확정. **P5.7 IN_PROGRESS·9/37 DONE(24.3%)** 유지. [결과](MODEL_INFERENCE_METRICS.md#fight-annotation-20261015) · [근거](evidence/fight_annotation_review_20261015.json)

10-15 P5.7 다운로드·자료 검사: **승인 만료가 원인, 재승인 후 I66 해결**. 실외 ZIP **30.79GB·영상41/XML41**, 전체 CRC/SHA 확인. 손상 MP4 1개·사건 시각 오류2개를 격리하고 **38영상/파일명11그룹의 평가 후보 목록·해시 고정**. 정확 중복0, 시각 유사3쌍은 분리 사용 금지. 독립200장면+정상2시간은 목표이며 **최종 독립 평가셋 미확정**: 정상/유사 행동·폭행 다양성·배우/세션·PTS/사건 경계 검수 부족. 사용자 별도 자료 없음 확인. 검사18 PASS·Ruff PASS,1080p/0.5·운영/GPU/AI중단0. **P5.7 IN_PROGRESS·완료9/37(24.3%)·진행2/검증8/대기3/계획15**. [결과](MODEL_INFERENCE_METRICS.md#fight-access-20261015) · [후보 목록](evidence/fight_candidate_pool_20261015.json)

10-15 P5.6 내부3종 계약·합성 전달 검증: 싸움/월담/쓰러짐의 사건 경계·카메라/세션/PTS·다인 참여자·JSON 유형과 사건F1/정상 창 특이도를 정의했다. **관련186 PASS(신규27 포함)**. 큰 추적ID·원본/메타 보존, 중복/충돌, 재시작 held·잘못된 부모 입력을 검증했다. P5.6 **VERIFY** — 현장 사건/정답창 합의·실제 생산자 연결 대조 잔여. 운영 코드/설정·GPU/AI중단0. **완료9/37(24.3%)·진행1/검증8/대기3/계획16**. 다음은 P5.7 싸움 데이터·모델/라이선스 후보와 독립 평가셋 고정이며 낙상/다중/운영 검증은 유지한다. [계약](OBSERVATION_CONTRACT.md#behavior-contract-20261015) · [시험 근거](evidence/behavior_contract_20261015.json)

10-15 AI 사양서 수신·WBS 반영: 싸움/월담이 기존 확장 계약만으로는 충족되지 않아 P5.7/P5.8, 현장 재학습P5.9, KISA 대응P7.4 추가. 인증 일정은 사용자 답변상 미정,12월POC와 별도. **완료9/37(24.3%)·미완료28**, 추가 공수 미산정. [사양서 대조·공식 신규 기준](POC_SCOPE.md#10-15-ai-모델링-사양서-반영) · [WBS](WBS.md#10-15-사양서-반영--필수3종인증-일정-미정). 당시 다음으로 편성한 P5.6의 후속 결과는 위 최신 기록을 따른다.

10-15 P5.2 엔진 처리 여유 시험 종료: 같은ONNX/FP16/960 L3 빌드를4CPU/16GB·720초로 제한했으나 후반 tactic 탐색 중시간 초과, 새 엔진/후속영상 비교0. 기준 L0 GPU 단독60표본 평균130.686ms·중앙130.051ms이며 앱15회/초 합격 근거가 아니다. 복구 제어시험5 PASS·같은 운영AI/이미지 healthy·30초29.95FPS/추론14.98회·재시작0·비대상4개 불변, 점검착수→재기동735.13초. 제품 판정부/운영 설정 변경0·후보 미배포·P5.2 VERIFY/I56 OPEN. 같은 빌드를 반복하지 않고 별도 빌드 자원/프로파일 근거 확보 후 재개한다. [실행 근거](evidence/ai_spec_1080_standard_20261015.json)

10-15 P5.2 착석 오경보·1080p 처리율 보완: 신뢰도0.5, GPU20회 TP10/FN0/FP0/TN10·조기0/중복0, 처리율 중앙값25.61FPS. 관련350 PASS/2 SKIP·복구13 PASS. 동일 AI healthy·30초29.97FPS/추론15.00회·재시작0·비대상4개 불변. 후보 미배포·P5.2 VERIFY/I56 OPEN·DONE9/33(27.3%)·고유20/100/미사용80 유지. 다음은 처리 여유 확보·미사용80영상·일상 착석/눕기 대조·검출 연속성 → 배치 지원2채널 → 운영 준비. [결과·한계](MODEL_INFERENCE_METRICS.md#fall-floor-perf-20261015) · [근거](evidence/fall_floor_perf_20261015.json)

10-15 P5.2 측면 보완·1080p30 GPU20회: 신뢰도0.5, TP10/FN0/FP1/TN9·조기0/중복0. 측면00610 2.650초. 동일 운영 AI healthy·30초30.00FPS/추론14.98회·재시작0·비대상4개 불변. 후보 미배포·P5.2 VERIFY/I56 OPEN·DONE9/33(27.3%) 유지. 4K는 필수 운영 조건으로 잡지 않고1080p30 검증 기준을 우선한다. 고유20/100·미사용80 유지. 다음은 1080p 착석 오경보·처리율 보완 → 미사용80영상/검출 연속성 → 배치 지원2채널 → 운영 준비. [결과·한계](MODEL_INFERENCE_METRICS.md#fall-side-1080p-20261015) · [근거](evidence/fall_side_20261015.json)

10-15 P5.2 전체화면·신뢰도0.5 보완 GPU20회 완료: 같은20영상에서 기존 TP8/FN2→TP9/FN1, 정상10개 무경보·조기/중복0. 추적 만료를 영상PTS로 바꾸고 직립→후면 바닥 자세 변화를 보강해00709 미탐을 검출(3.954초), 00898 최초 경보5.322→2.586초. 12,002프레임·tensor3,001개·추론/카메라 오류0, CPU 재생20영상의 경보 프레임과 모두 일치. 회귀324 PASS/2 SKIP·복구13 PASS. 동일 운영 AI healthy·30초29.93FPS/추론15.00회·재시작0·비대상4개 불변, 점검착수→재기동430.46초. 측면00610은 실제 검출 점수가0.5 미만으로 떨어져 미탐1개 잔여. 후보 미배포·P5.2 VERIFY/I56 OPEN·DONE9/33(27.3%) 유지. 다음은 측면00610의 실제 저신뢰 검출 단절 보완안 고정·미사용80영상 일반화 검증 → 배치 지원2채널 → 운영 준비. [장면별 결과·한계](MODEL_INFERENCE_METRICS.md#fall-fullframe-20261015) · [근거](evidence/fall_fullframe_20261015.json)

10-15 P5.2 승인된 crop GPU20회·운영 복구 완료: 사람/Pose 신뢰도0.5 고정, 고유20영상 모두 끝 프레임까지 처리·추론/카메라 오류0. 기존 전체화면 낙상8/10→crop 3/10(TP3/FN7/FP0/TN10), 조기0/중복0로 악화해 이번 crop 후보는 보류한다. 동일 운영 AI healthy·30초29.98FPS/추론14.94회·재시작0·비대상4개 불변, 점검착수→재기동708.50초. 운영 후보 미배포·P5.2 VERIFY/I56 OPEN·DONE9/33(27.3%) 유지. 다음은 전체화면 Pose를 기준으로 신뢰도0.5 유지·검출 단절 구간의 입력/추적 보완과 후면 자세 변화 검증 → 미사용80영상 → 배치 지원2채널 → 운영 준비. [결과·장면별 비교](MODEL_INFERENCE_METRICS.md#fall-crop-gpu-20261015) · [근거](evidence/fall_pose_refinement_20261013.json)

10-13 P5.2 신뢰도0.5 유지·자세 지연 보완 로컬 완료: 공통 판정부에 머리-양 골반 위치 근거를 보강했다. 저장GPU20영상 재생에서 TP8/FN2/FP0/TN10·조기/중복0 유지, 긴 최초 경보5.322→2.586초. 관련284 PASS/2 SKIP·복구13 PASS·Ruff PASS. 사람 검출 단절은 기존 Person nano→medium crop Pose20회 비교 구성/사전점검 완료, 자동 승인 검토가 새 운영 중단 승인을 요구해 실제 GPU/운영 정지0·승인 대기다. 제품 후보 미배포·P5.2 VERIFY/I56 OPEN·DONE9/33 유지. [결과·계획](MODEL_INFERENCE_METRICS.md#fall-pose-refinement-20261013) · [근거](evidence/fall_pose_refinement_20261013.json)

10-13 P5.2 필터 전 GPU20회 진단 완료·신뢰도0.5 유지: 기존20영상12,002프레임/tensor3,001개·오류0·이전 후보의 낙상8/10·정상10개 무경보 재현. 0.25는 저장 GPU 출력의 CPU 후처리에서만9/10이며 전역 하향은 미채택했다. 후면 미탐·지연5.322초는 하향 효과 없음. 동일 운영 AI 복구·30초28.90FPS/추론14.47회·재시작0·비대상4개 불변. 제품/운영 변경0·P5.2 VERIFY/I56 OPEN·DONE9/33 유지. 다음은0.5에서 입력 연속성/자세 근거 검증, 미사용80영상과 배치 지원2채널이다. [결과·한계](MODEL_INFERENCE_METRICS.md#fall-pose-diagnostic-20261013) · [근거](evidence/fall_pose_diagnostic_20261013.json)

10-13 P5.2 자세 보완·확대 재검증: 승인31회 중 단일 영상30회 완료·2입력1회 기동 실패. 보완에 사용한10영상은 낙상4/5→5/5·최초 지연6.190→3.587초, 추가10영상은2/5→3/5로 개선했고 정상은각5/5 무경보·조기/중복0이다. 추가 미탐2개와 지연5.322초는 남았다. 18,002프레임·GPU tensor4,501개·관련319 PASS/2 SKIP·복구시험13 PASS. 2입력은 엔진maxBatch1/요청2 불일치로 처리0이며 통과 아님. 같은 운영 AI 복귀·30초29.94FPS/추론14.97회·재시작0·비대상4개 불변, 점검착수→재기동 약12분. 후보 미배포·P5.2 VERIFY/I56 OPEN·DONE9/33 유지. 다음은 잔여 미탐/지연·미사용80영상과 배치 지원 엔진의2채널 검증이다. [성적·한계](MODEL_INFERENCE_METRICS.md#fall-projection-20261013) · [근거](evidence/fall_projection_20261013.json)

10-13 P5.2 첫10영상 GPU 비교·운영 복구 완료: 새100장면 중 낙상5/정상5를 기존/시계 보완 후보로 **20/200회** 실행했다. 양쪽 TP4/FN1/FP0/TN5·조기/중복0, 전체12,004프레임·GPU tensor3,002개·실행 실패0. 탐지4건의 영상PTS 지연은 기존2.786~6.990초→후보2.719~6.190초, 중앙값3.111초로 같다. 후면 미탐1개는 후보 점수2.5<기준3.0으로 판정부 이전 후보 생성부터 실패했다. 같은 운영 AI 컨테이너/이미지 복귀·healthy, 복귀 후30초 처리29.95FPS/추론15.01회·재시작0, 비대상4컨테이너 불변 확인. 후보 운영 미반영·P5.2 VERIFY/I56 OPEN·DONE9/33 유지. 다음은 미탐/긴 최초 지연 분석→후속90영상→2채널→운영 준비다. [성적·한계](MODEL_INFERENCE_METRICS.md#fall-expanded-20261013) · [근거](evidence/fall_expanded_evaluation_20261013.json)

10-13 P3.2 REST 영속 접수·실행 분리 로컬 완료: 기존 수신 DB/작업자를 재사용해 HTTP 원본·접수 상태·만료 계획 저장 뒤 202와 ingest_id를 반환한다. 저장 실패503·접수 조회·REST/MQTT 접수 순서·같은 이벤트의 기한/출력 중복 방지·재시작 보류·저장 전용 우회 차단을 확인했다. **회귀392 PASS+실제 loopback HTTP2 PASS(신규33개)·Ruff PASS**. 핵심2파일 mypy PASS, 변경8파일 전체 mypy는 기존16오류가 전후 동일해 전체 통과 아님. 제품 Python8파일·DB 스키마/경로·새 의존성 추가0·운영/준비 이미지 미반영·실물 출력0. P3.2 전체는 큐 계측·운영 검증이 남아 PLANNED·DONE9/33 유지. 다음은 P3.2 큐 길이·최장 대기·지연 계측이다. [API·동작](ACTION_POLICY_CONTRACT.md#10-13-p32-rest-영속-접수실행-분리) · [검증 근거](evidence/action_rest_intake_20261013.json)

10-13 P3.2 장치별 작업자·느린 장치 격리 로컬 완료: Action 발행/대조와 장치3종 MQTT 실행을 물리 device_id별로 분리했다. 장치 원본 commit 뒤 ACK하며 느린 호출 중에도 다른 장치·수신·읽기 전용 상태 조회가 진행된다. 제한시간 초과는 uncertain으로 기록하고 실행 중 스레드/점유를 유지한다. 재시작 전 대기/실행 명령은 보류해 자동 재출력하지 않는다. **회귀413 PASS+격리 실제MQTT11 PASS(신규26개)·Ruff PASS·핵심4파일 mypy PASS**. 제품 Python7파일·기존 장치 DB에 수신함 테이블1개/인덱스2개 추가·새 의존성0. 장치 옵션 기본 OFF·운영/준비 이미지 미반영·실물 출력0. REST 영속 접수·큐 계측·운영 검증이 남아 P3.2 전체 PLANNED·DONE9/33 유지. 다음은 P3.2 REST 영속 접수·실행 분리다. [동작·설정](ACTION_POLICY_CONTRACT.md#10-13-p32-장치별-작업자느린-장치-격리) · [검증 근거](evidence/device_workers_20261013.json)

10-13 P3.3 전광판 완료·미확정 상태 대조 로컬 완료: 경보와 유휴 화면 전체의 확인된 Dabit 응답을 같은 요청에 연결하고, 완료를 장치 DB에 먼저 저장한 뒤 MQTT로 발행한다. 유실/재시작 때 Action 저장 결과 또는 장치3종의 실행 없는 request_status 조회로 대조하며 원래 경보는 재전송하지 않는다. **회귀389 PASS+격리 실제MQTT9 PASS(신규36개)·Ruff PASS·핵심3파일 mypy PASS**. 제품 Python10파일·DB 스키마/의존성 추가0·운영/준비 이미지 미반영·실물 출력0. 전광판 컨트롤러 응답 기반이며 LED 실물 확인은 별도, 스피커/사이렌 종료 신호·운영 검증은 잔여다. P3.3 전체 PLANNED·DONE9/33 유지. 다음은 P3.2 장치별 작업자 분리·느린 장치 격리다. [동작·한계](ACTION_POLICY_CONTRACT.md#3-장치별-순서와-선점) · [검증 근거](evidence/action_completion_20261013.json)

10-13 P3.1 물리 장치 영속 큐·위험/FIFO 로컬 완료: 같은 물리 device_id를 공유하는 카메라의 출력을 직렬화하고 서버 위험/유형 순서·SQLite 접수 sequence를 고정했다. 다른 물리 대상은 진행하며, 단순 ACK·응답 시간초과·재시작은 점유를 해제하지 않는다. 동일 요청의 출력 완료+유휴 증거가 함께 있어야 다음 경보를 발행한다. **회귀248 PASS+격리 실제MQTT7 PASS(신규40개)·Ruff PASS·핵심3파일 mypy PASS**. 제품 Python9파일·수신 DB 큐 테이블1개/명시 인덱스2개 추가·새 의존성0. 선택 옵션 기본 OFF, 운영/준비 이미지 미반영·실물 출력0. 현재 장치 드라이버의 완료 신호 발행은 미연결이므로 다음은 P3.3 완료/유휴 신호·미확정 상태 대조이며 P3.2 독립 작업자도 잔여다. P3.1 전체/선행 조건·DONE9/33 유지. [동작·제약](ACTION_POLICY_CONTRACT.md#3-장치별-순서와-선점) · [검증 근거](evidence/action_queue_20261013.json)

10-13 P3.1 경보 만료·안전 재개 로컬 완료: 최초 유형/장치별 기한·정책/대상을 SQLite에 고정하고 접수·실행·물리 대상 발행 직전에 검사한다. 재수신/재시작으로 기한을 연장하지 않으며 유효한 미실행 입력만 재개한다. 처리 중 강제 종료·저장 실패·정책/대상 변경·시각 불명은 원본과 사유를 보존해 보류한다. **회귀209 PASS+격리 실제MQTT6 PASS(신규47개)·Ruff PASS·핵심2파일 mypy PASS**. 제품 Python8파일/설정1파일·기존 수신 DB 테이블1개 추가·새 의존성0. 기본 정책은 TTL 미정/시계 미확인으로 출력 보류, 운영/준비 이미지 미반영·실물 출력0. P3.1 전체는 물리 장치 영속 우선순위/FIFO·수동 승인/발행 후 만료·운영 검증이 남아 PLANNED, DONE9/33 유지. 다음은 P3.1 물리 장치별 영속 대기/FIFO다. [동작·설정](ACTION_POLICY_CONTRACT.md#4-만료장기-대기수동-승인) · [검증·한계](evidence/action_expiry_20261013.json)

10-13 장기 운영 보완·도구 설치·P3.1/I23 로컬 수정: [WBS 완료 기준](WBS.md#10-13-장기-운영-구조-보완도구-도입-반영)11행에 만료/안전 재개·장치 격리·보관/관측·운영 조회·배포/보안 조건을 연결했다. Nsight Jetson CLI와 pytest-benchmark 설치·실행 확인, 기존 도구/관측 스택 재사용. 위험 구간·별칭11 FAIL 재현→관련140 PASS·Ruff PASS. mypy는 기존 생성자 타입 오류2건이 남아 통과 아님. I23 FIXED_LOCAL·운영/준비 이미지 미반영; I64 어댑터 지표 수집1건 down 신규 기록. DONE9/33·12월 POC 필수 유지, 다음은 P3.1 만료/시각 검증·안전 재개다. [도구 적용표](../tooling/JETSON_DEVELOPMENT_TOOLS.md) · [검증·한계](evidence/tools_priority_20261013.json)

10-13 사용자 요청 후속: [모듈 흐름 웹](http://192.168.2.141:18081/module_flow.html)에 전체 구조·미적용 입력 보존 후보·code-review-graph 탐색을 연결했다. 그래프 7,564노드/68,808관계/454정적 흐름, 코드와 동적 통신 경계는 구분한다. 파서의 격리 Python 사용자 패키지 누락을 작업용 환경으로 우회했고 새 미추적 파일도 포함했다. Wi-Fi가 .141로 변경되어 문서 nginx만 재생성·새 정적 경로만 허용했다. 구조도 각각9/9·JS/JSON 검사 통과, Chrome 부재로 브라우저 조작은 미검증. CCTV 운영5컨테이너·DONE9/33 유지, 다음 개발은 P3.1 우선순위·만료 정책이다. [근거](evidence/module_graph_20261013.json)


갱신: 2026-10-15 KST · 계획 v0.138 · [개발 기준·SDLC](README.md) · [WBS·일정](WBS.md)

10-13 P3.2 수신 저장·실행 분리 로컬/후보 완료: 기존 IngestStore·지속 MQTT 구독을 재사용해 원본 commit 뒤 ACK, 별도 Action 작업자와 저장 전용 모드를 연결했다. 재시작 pending/실행 중 ready는 원본을 보존하며 보류하고 자동 재출력하지 않는다. **회귀302 PASS+실제MQTT4 PASS, 후보 Action299/로더3/MQTT4 PASS(신규25개)**. 저장 실패 무ACK/동일 packet 재전달·느린 실행 중 수신 지속·프로세스 강제 종료·고정 요청 모의 출력1회 확인. 제품6파일·새 의존성0·후보 누적22파일·표준 백업12경로, 이번 운영 교체/실물 출력0. 초기 MQTT 시간초과3건은 단독 재검증에서 재현되지 않았으나 원인/부하 안정성은 미확정이다. 다음은 P3.1 위험 우선순위·만료·장치별 영속 대기/안전 재개이며 P3.2 전체·선행 조건·DONE9/33은 유지한다. [범위·검증·한계](evidence/action_intake_20261013.json)

오늘 이번 단위 완료: 원본 저장/ACK · 수신/실행 분리 · 복구 보류 · 실제 MQTT/후보 검증. 후속 요청: 작업 종료 후 code-review-graph로 현재 모듈 흐름을 웹에서 확인할 수 있게 제공한다.

10-13 P3.3 운영 대조·전환안 구체화 완료: 대상 환경224/213/13개를 이미지 기본값까지 대조해 스피커 음량30/30을 보존했고, 의도한 추가키2개 외 차이0·비대상23서비스 불변을 확인했다. 전용 로더 후보 `71cb3c3d`는 재시도/원본 ID 누락2 FAIL 재현 후 **2 PASS·2파일 해시 일치**. 표준 백업은 현재8DB 약9.07GiB이며 최종 백업/이관·AI3규칙만 전환/복귀하는 순서를 고정했다. 단, Action 비지속 수신·AI규칙 출력QoS0으로 정지 중 보존이 보장되지 않아 **다음은 P3.1/P3.2 입력 영속 보존·실행 격리 검증**이다. 제품 코드 추가수정0·이번 운영 교체/실물 출력 명령0·전체 백업/전환 리허설 미실행, P3.3 PLANNED·DONE9/33 유지. [근거·남은 조건](evidence/action_cutover_20261013.json)

10-13 P3.3 과거 요청 재수신 차단 로컬·후보 검증 완료: 과거 논리/물리 ID를 `uncertain/legacy_execution_unconfirmed`로 보류하고 새 요청은 정상 실행한다. 장치3종 재출력3 FAIL 재현 후 **관련252 PASS(신규22개), 후보 이미지에서도252 PASS**. 10-12 보존 출력5,774건→식별자5,815개 이관·재전달 모의 장치 호출0, 신규 요청은 재시작/재수신 포함1회 실행, 원본 hash 보존. 제품2파일·기존 테이블 재사용/새 의존성0, 후보 `0f27de36` 누적18파일 일치. 운영 반영/실물 출력0·DONE9/33 유지. 다음은 실행 환경 대조와 최종 백업/이관/전환안 고정이다. [검증·한계](evidence/action_legacy_guard_20261013.json)

10-12 P3.3 배포 후보·보존 준비 완료: 누적17파일만 포함한 후보 `28789d9e`에서 **222 PASS**, 명령5,775건·이벤트 표본40건의 DB 열/인덱스 이관 후 기존 내용 보존을 확인했다. 장치 실행 이력3종의 표준 백업 누락은3 FAIL 재현 후 수정해 **8 PASS**. 후보 Compose 문법·비대상23서비스 불변 확인, 전환/복귀안 작성. 운영 적용·전체3.3GiB DB 백업·실물 출력은 미실행이며, 과거 요청 이력이 부족해 전환 재수신 차단이 다음이다. P3.3 PLANNED·DONE9/33 유지. [근거·전환안](evidence/action_release_20261012.json)

10-12 P3.3 응답 기한·상태 조회 로컬 완료: 미응답을 잠정30초 뒤 uncertain/response_timeout으로 영속 기록하고, 최초 기한을 재시작·재수신에도 보존한다. 늦은 정상 응답은 실제 결과로 갱신하며 기한 초과 이력은 유지한다. 장치3종 GET /requests/{request_id}는 실행 없이 이력만 조회하고, 조회 실패/이력 없음은 재실행 허가로 쓰지 않는다. 동시 중복 대기자도30초 뒤 반환하되 원래 실행 소유권은 유지한다. **관련282 PASS(신규26개)·Ruff/공백 검사 PASS**, 기존 DB 마이그레이션·경계/경합·조회 장치 호출0·DB 미생성/내용 보존·주기 점검 연결 종료 확인. 제품11파일·Action DB 열1개/인덱스1개 추가·새 의존성0, 운영 배포/실물 출력0. P3.3 PLANNED·DONE9/33 유지. [검증·한계](evidence/action_response_20261012.json)

10-12 P3.3 영속 중복·충돌 처리 로컬 완료: 실행 전 SQLite 선점→결과 저장으로 재시작/메모리 축출 후 재출력을 차단하고, 고정 내용 hash가 다르면 원본을 보존하며 conflict를 반환한다. 별도 프로세스 종료3경계·독립2프로세스 경쟁·실행 후 DB 저장 실패를 포함해 **249 PASS(회귀248+추가1, 신규27개)**·Ruff PASS. HTTP 요청 ID 누락400/충돌409, 장치3종 러너의 영속 DB 경로와 전광판 Compose 볼륨을 연결했다. 제품9파일·신규 장치 DB 테이블1개·새 의존성0, 운영 배포/실물 출력0. 요청 이력이 없는 과거 출력은 소급 보호하지 않으며 상태 조회·attempt/응답 제한시간·재시도 자격은 잔여다. P3.3 PLANNED·DONE9/33 유지. [검증·적용 범위·한계](evidence/action_durability_20261012.json)

**10-12 사용자 확정: 2026년 12월 POC 실시가 필수다.** 정확한 날짜·현장 조건은 미정이다. 기존11-27 통합 사전검증을 내부 준비 목표로 유지하고, 12월 POC와12-31 보완·인계 종료 목표를 구분한다. 개발/검증 지연을 연말 완충으로 넘겨 POC 준비를 늦추지 않으며, 미달 위험은 주간 점검에서 별도 보고한다.

10-12 P3.3 동시 실행·응답 유실/부분 실패 로컬 보완: 수정 전7건 실패로 장치3종 이중 실행·결과 덮어쓰기·미응답 성공 오인을 재현했다. 공통 캐시에서 동시 실행을 합치고, 발행 전 전체 대상 등록→장치별 결과 트랜잭션 병합으로 `accepted/pending/partial_failure/uncertain`을 구분했다. 다중 장치 HTTP 대상 누락·사이렌 예외의 잘못된 대상 ID도2건 실패 재현 후 수정했다. 관련162 PASS(신규24개)·Ruff/공백 검사 PASS. 성공 응답 유실 재수신·실패 후 명시 재시도·독립 요청 진행·빠른/역순/동시 응답·발행 예외·대상 저장 실패·위조된 집계 필드 차단·DB 재조회 통과. 제품10파일·DB 테이블/의존성 변경0, 운영4컨테이너 ID/이미지/기동은 앞선 관측과 일치·운영 배포/실물 출력0. **로컬 완료:** 프로세스 내 동시 중복·장치별 결과·미응답 구분. **내부 잔여:** 재시작/캐시 축출 뒤 영속 중복·요청 내용 충돌·attempt/응답 제한시간·상태 조회/재시도. **외부 확인:** 운영 적용 후 실물 시험. P3.3 전체·선행 조건·DONE9/33 유지. [수정/검증/한계](evidence/action_concurrency_20261012.json)

10-12 P3.3 매핑·원본 ID 사전보완 완료(로컬): `camera_1`을 검증된 전광판1대에만 연결하고 eKuiper 단건 필터/고신뢰 규칙에 `event_id`를 보존했다. 관련130 PASS·신규4개 포함, 격리 eKuiper1.11.4에서 기존 ID 유실2출력 재현 후 후보6입력/8출력의 이벤트·추적 ID 일치·예외0. 원본/필터/고신뢰3경로를 쿨다운 이후 전달해도 요청 ID1개·모의 표시1회·이벤트/명령 DB 각각1건이었다. 도착 순서2조건도 통과. 설정·규칙2파일만 제품 변경, 운영4컨테이너 ID/이미지/기동 유지·운영 배포/실물 출력0. **완료:** 대상 설정·단건 ID·순차 재수신. **내부 잔여:** 동일 요청 동시 처리·응답 유실·부분 실패와 운영 적용 준비. **외부 확인:** 실물 재시험/센서·스피커 가동. P3.1/P3.2 선행 미완료로 P3.3 PLANNED·DONE9/33 유지. [검증·한계](evidence/action_identity_20261012.json)

10-12 P5.1/I63 운영 반영 완료·RESOLVED: 기존294e에 추적 ID 수정4파일만 추가한 d95f 이미지와 STRING 스트림을 적용했다. 전환 시작→healthy/video_ready20.62초, 환경243개·마운트18개·명령·모델 유지, 운영 소스206개 일치. 3분 처리29.96FPS·추론14.98회/초·재시작0·서비스3곳 HTTP200, AI3규칙은 관찰 구간 신규153건을 함께 처리하며 예외0이다(공유 입력 합산 금지). 실제 입력28건 중 필터 출력12건 ID 일치·DB28건 대조·기존 기록 표본40건 보존. DB3개 백업·배포 회귀61 PASS·로컬 계약195 PASS, 비대상 운영5개 유지. 자동 시작 프로필과 다음 규칙 로더도 문자열 규격으로 고정했으며 로더는 실행 없이 대기 교체했다. 새 이미지 재부팅/실제 복귀·장시간/다중·실물 전체 경로는 미검증. P5.1 IN_PROGRESS·DONE9/33 유지. [운영·복귀·검증 근거](evidence/track_id_contract_20261012.json)

10-12 P5.1/I63 운영 반영 착수: 사용자 진행 승인으로 기존294e 기반 제품4파일·STRING 스트림/로더만 적용한다. 환경/명령/마운트·모델 유지, 기존 이미지/프로필/8규칙 정의를 보존했다. 종료 기준은①변경 범위·자동 시작/복귀 준비②AI/영상 회복·실제 문자열 입력과 예외 증가0③DB 지속·관제 readiness·비대상 서비스 유지이며 계획 한도60분이다. 적용 전30초 처리29.96FPS·추론15.02회/초·재시작0; AI3규칙 source 예외는각1624로 운영 미해결을 확인했다. [실행 계획](../../data/runtime/track_id_deployment_20261012/plan.json)

10-12 P5.1/I63 추적 ID 규격화 완료·FIXED_LOCAL: DeepStream useUniqueID의 상위32비트 난수+하위32비트 순번을 확인했다. 내부 uint64 의미는 유지하고 Canonical/MQTT/직접 EdgeX 전송은 크기에 관계없이 10진 문자열/null, eKuiper는 STRING으로 맞췄다. 관련195 PASS·Ruff PASS, 독립 broker/eKuiper1.11.4에서 기존 ParseInt 오류 재현 후 큰 값·인접 값·미추적 등9건 입출력/값 보존·예외0을 확인했다. 기존 이벤트 ID·DB 보존, 운영4컨테이너 ID/이미지/기동 불변·배포/장치 출력0. 운영 입력 복구·전체 경로 합격은 잔여이며 P5.1 IN_PROGRESS·DONE9/33 유지. [규격](../features/EVENT_SCHEMA_STANDARD.md#추적-id-계약--2026-10-12--i63) · [검증 근거](evidence/track_id_contract_20261012.json)

10-12 재부팅 복구 검증: 새 boot_id·systemd active/success·호스트/컨테이너 SDK 각6 PASS, 현행294e nano·환경243개·마운트18개·운영 코드/모델 해시 일치. 30초 관측 처리30.11FPS·추론14.98회/초·파이프라인 재시작0·AI video_ready/관제 readiness/전광판 HTTP200을 확인했다. 전광판은 기동 연결 거부1회 뒤 자동 재시작해 복구했다. 8규칙은 running이나 AI3규칙에서 큰 추적 ID의 정수 범위 초과로 decode 실패가 각359→421회 증가해 I63 OPEN을 등록했다(같은 입력을 세 규칙이 공유하므로 합산하지 않음). 자동 시작·영상 복구는 통과, 규칙 입력 전체 합격은 보류. 재연결 뒤 수동 재시작·제품/운영 설정 변경·실물 출력0, I43 VERIFY·P5.1 IN_PROGRESS·DONE9/33 유지. [기동·관측·입력 오류 근거](evidence/operating_readiness_20261007.json)

10-12 I43 설치 반영 확인: 사용자 설치 후 /etc drop-in 해시 일치, 로드된 ExecStart의 현장 프로필·이미지 재사용 옵션, 기존 X11/SDK 사전·사후 검사와 enabled·NeedDaemonReload=no를 확인했다. 운영6개 컨테이너 ID·시작 시각·상태 불변, boot_id도 같아 실제 재부팅은 미실행이다. 이전 failed 상태는 새 설정의 기동 결과가 아니다. 자동 실행 sudo에는 암호가 필요해 다음은 사용자 터미널 재부팅 후 복구 검증이다. I43 VERIFY·P5.1 IN_PROGRESS·DONE9/33 유지. [설치 검증·복구 기준](evidence/operating_readiness_20261007.json)

10-12 I43 자동 시작 반영 착수: 현재 구성 재대조(환경243개/마운트18개), SSD 마운트 선행·X11 인증·호스트/컨테이너 SDK 각6항목 통과. 재부팅 전30초 관측은 처리30.54FPS·추론15.23회/초·재시작0이며 종단 지연 개선 측정은 아니다. 구형 Dabit restart=no 확인. 호스트 sudo 암호가 필요해 사용자에게 준비된 drop-in 설치·daemon-reload 명령을 전달했고 반영 대기 중이다. 아직 /etc 미설치·재부팅/운영 재시작0·I43 VERIFY·P5.1 IN_PROGRESS 유지. [기준값·재부팅 순서](evidence/operating_readiness_20261007.json)

10-12 P5.2 통합 비교 중단·이번 단위 종료: 기존6영상×기존/후보12회 계획의 첫 reference 컨테이너 준비 중 운영 처리율이30.25→22.60/23.12FPS로 연속 하락해 보호 중단했다. 완료0/12회·후보 미실행·품질/속도 NO_RESULT이며 CPU/GPU/기동 준비 중 단일 원인은 미확정이다. 시험 컨테이너 정리 후30초 관측에서 처리29.86FPS·추론14.95회/초·재시작0을 확인했다. 운영 컨테이너/모델/설정은 유지했지만 일시 처리율 하락은 있었으므로 무영향으로 세지 않는다. 동일 공유 호스트 시험은 반복하지 않고 P5.1/I43 운영 구성 재현·복귀 준비로 이동한다. P5.2 VERIFY·I56 OPEN·DONE9/33 유지. [중단·회복 근거](evidence/fall_time_basis_20261012.json)

10-12 P5.1/I43 자동 시작·복귀안 준비 완료: 현재 nano 운영294e의 명령·환경243개·마운트18개와 현장 Compose가 일치했다. 설치된 자동 시작은 기본 Compose만 사용하므로 현재 조합을 고정하는 drop-in을 작성했다. Jetson 정적14/14·구성 회귀60 PASS·서비스 문법 검사 exit0(호스트/watch 경고 있음), 기동 대상3서비스 이미지/경로 존재 확인. 파일 준비만 완료했으며 /etc 설치·reload·운영 재시작·재부팅0, 시간 기준 후보도 운영 미반영이다. 다음은 점검 시간 확보 후 자동 시작 보완 설치·재부팅 복구 확인이며 새 장비 설치 시험은 기능 완성 후로 유지한다. [현재 구성·적용/되돌리기](VIDEO_INFERENCE_CONTRACT.md#live-profile-20261012) · [근거](evidence/operating_readiness_20261007.json)

10-12 P5.2 시간 기준 분리 후보 구현·CPU 검증 완료: 기존 frame_identity를 재사용해 낙상 지속/재연결은 영상PTS, 재알림/보존은 실시간으로 분리했다. 0초·누락/역행/중복PTS·세대 변경·카메라 격리·ID 재연결과 외부 timestamp 보존을 확인했다. 관련275 PASS/2 SKIP·Ruff PASS, 세 이벤트 생성 경로 전달 통과. 기존6영상/12기록의 실제 수신시각12재생+처리속도4배율48재생 모두 동일 경보 프레임이었다. 제품 수정은 공통 판정부1파일, 모델/임계값/운영 배포 변경0·GPU 추론0이다. 신규 모델 성적이나 지연 개선으로 세지 않으며 P5.2 VERIFY·I56 OPEN·DONE9/33 유지. [구현·검증·한계](MODEL_INFERENCE_METRICS.md#fall-time-candidate-20261012) · [근거](evidence/fall_time_basis_20261012.json)

10-12 P5.2 사전분석 완료: 기존6영상/12실행의 보존 후보·시각을 현재 공통 디바운서로 CPU 재현했다. 기록 판정12/12·영상시각 경보6쌍 일치. 처리시간0.5/1/2/4배 가정48재생에서2배는 낙상 총경보2→3, 4배는 정상2/4 경보·낙상 총경보4를 보여 시간 의존성을 확인했다. 실제 운영 오탐·새 모델 성적이 아니다. 시간 기준 분리 후보1개를 선정했으며 제품/GPU/운영 변경0, P5.2 VERIFY·I56 OPEN·DONE9/33 유지. [비교표·후보 범위](MODEL_INFERENCE_METRICS.md#fall-time-basis-20261012) · [검증 근거](evidence/fall_time_basis_20261012.json)

10-12 스피커 가동 대기: 사용자「지금 스피커는 장비를 켤 수 없음」으로 P3.5 실물 시험을 보류했다. 기존 모의9건(서비스7·중단 패킷1·경보 명령 생성1) PASS, 장치 호출/운영 재시작/설정 변경0. 모의 재생·동일 요청 중복 억제·실패 결과·ID/명령 형식을 확인했으며 실제 음성·정지·음량·통신 복구·관제 결과는 미검증이다. P3.5 PLANNED·DONE9/33 유지. 장비 대기 중 다음은 P5.2 낙상 고정 평가의 기존 영상·로그에서 미탐/오탐/탐지 지연을 대조하고 보완 후보1개를 정한다. 이번 사전분석은 추가 GPU 추론·운영 설정 변경 없이 진행하며 P5.1/P2.3 선행 완료나 운영 승격으로 세지 않는다. [근거](evidence/kuiper_restore_20261012.json)

10-12 I61 규칙 복구·실물 경로 확인: 10-02 기동 중 MQTT 연결 거부 뒤 정지한8규칙에 유한 재시도20회/최대 간격30초를 적용해 모두 running·예외 카운터0을 확인했다. 로더/기존 센서 회귀9 PASS·Ruff PASS, 다음 배포용 로더 이미지를 고정했다. 실제 중요 규칙에서 정상/낙상0.89 출력0·낙상0.95 출력1, 전광판 display/clear ACK와 사용자「시험 문구가 보였다가 시간으로 돌아옴」확인. 원본 규칙이 생략한 시험ID/문구는 규칙 결과 뒤 보강했으며 상시 매핑·전체 자동 연동 합격은 아니다. AI/영상/Action/전광판 컨테이너 유지, I61 제한 복구 해결·P3.4 VERIFY·DONE9/33 유지. [근거](evidence/kuiper_restore_20261012.json)

10-12 센서 사전검증: 사용자「지금은 현장 확인 어려움」으로 실물 시험을 보류한다. 기울기 실물 DB 최신6월24일·온습도 t34954는 시험7행뿐이며 현재 연결/대수는 미확인이다. 격리 복제 규칙의 기울기±10/온도60 경계·정상 복귀9건 PASS·임시 자원 제거·운영 정의 불변. 온도 규칙은 복합센서 t34957용이므로 온습도 실물 합격과 구분한다. 설치 각도·주기 단위·t34954 매핑(I15)·실물 수신은 잔여, P4.1/P4.2 VERIFY·P4.3 PLANNED 유지. [근거](evidence/kuiper_restore_20261012.json)

10-12 진행판 주소 정합: 이전IP 고정으로 게시 확인이 실패해 문서 서버만192.168.2.242:18081로 재생성했다. HTML/PDF HTTP200·로컬 일치·WBS33상태/모델8행 보존, AI/영상/Action/장치 기동 유지. I62 해결·다른 PC 접속은 미검증. [현재 진행판](http://192.168.2.242:18081/)

10-12 복구 전 규칙 경로 확인: 사용자 질문에 따라 eKuiper REST 상태를 조회했고 등록8개 모두 stopped를 확인했다(I61 OPEN·정지 원인 미확인). 직전 재배포 시험은 eKuiper 우회 고정 이벤트→Action→EdgeX 경로이며「낙상 연동 시험」은 이벤트에 지정한 시험 문구다. I59 현장치 재배포 합격을 전체 규칙 자동 연동 합격으로 해석하지 않는다. 다음 센서 사전검증에서 규칙 상태·입력 계약도 함께 확인하며 이번 조회로 규칙/운영 출력 설정은 바꾸지 않았다. [근거](evidence/signboard_deployment_20261012.json)

10-12 I59 현장치 재배포·복귀 검증 완료: 기존 컨테이너에만 복사됐던 signboard.py를 복귀 이미지에 보존하고 후보 적용→복귀→후보 재적용3회를 수행했다. 각 단계 healthy/HTTP200·고정 이벤트 display/clear ACK2개·정상/중복 입력 추가 출력0·오류0. 기본 Compose에 검증 이미지5d6457f5를 고정했고 유효 설정23개 일치·소스220개 일치·구성 회귀60 PASS. AI/미디어/Action·중지된 구형 Dabit·상시 매핑 유지. 최종 새 이미지에서도 사용자「경고가 보였다가 시간으로 돌아옴」확인해 I59 현장치 검증 해결. 새 베이스 전체 빌드/재부팅/장기 장애 복구 합격과는 구분한다. P3.4 VERIFY·DONE9/33 유지. [재배포·복귀 근거](evidence/signboard_deployment_20261012.json)

10-12 I58 제한 실물 비교 완료: 사용자 진행·관찰 확인 후 전광판 시간 갱신을 잠시 멈추고 동일 경고를 전송했다. 첫 시도는 제목 TCP 연결 거부로 자동 복귀했으며, 시험 스크립트에 빠진 운영 재접속 처리를 재사용하도록 보완해 모의 FAIL→PASS. 재시험은45.098초 동안 타 표시 명령0·사용자「경고! / 낙상 연동 시험이 보임」, 이어 정상 Action→EdgeX 경로도「경고가 보였다가 시간으로 돌아옴」확인. 정상 경로의 시간 본문 전송은13.690초 뒤였다. 제목/인코딩 결함 가설은 채택하지 않으며 과거 모든 미표시 원인을 단정하지 않는다. 전광판 정상 재개/healthy·운영5개 ID/기동 유지·매핑 불변·임시 계측 종료 확인. I58 제한 검증 해결, P3.4 VERIFY·DONE9/33 유지. [실물·패킷·복귀 근거](evidence/signboard_isolation_20261012.json)

10-12 I60 공간 회복 조치: 루트 디스크 가용28MiB(이동 직전3.3MiB)로 명령 실행이 막혀 썸네일·npm 다운로드·VS Code VSIX 캐시만 SSD에 보존 이동했다. 이후 약4.7GiB·일반 샌드박스 실행 회복. 사용자 원본·설치 패키지·운영 서비스는 변경하지 않았다. 코드 검색 도구 로그의 watcher 한도·인덱스 DB 오류와 장기 공간 증가 추적은 별도 잔여다. [백업·영향 범위](evidence/signboard_isolation_20261012.json)

10-12 주간 실행 착수: 사용자 확인한 월~금 하루6시간·총30시간을 전광판8h→센서6h→스피커4h→영상/품질6h→연결·복구/결함6h에 배정했다. [이번 주 원본](WBS.md#이번-주-계획--10-12월10-16금). 운영 주요 컨테이너의 실행 상태를 읽기 확인했으며, 실제 출력·종단 합격을 뜻하지 않는다. 루트 디스크 가용67MiB·inode18%·샌드박스 시작 ENOSPC를 확인했다. 프로젝트 SSD는168GiB 가용이며 임의 정리·운영 재시작은 하지 않았다.

**10-12 종료 단위 — P3.4 / I59 로컬 배포 준비:** 질문은「실행 중인 전광판을 현재 배포 정의로 재현할 수 있는가」다. 변경 변수는 전광판 서비스의 배포 정의 하나, 조건은 기존 이미지/명령/연결 계약 재사용·실물 출력 없음이다. 종료 기준은①누락 재현과 최소 수정②구성 해석·관련 회귀 통과③운영 미반영/복귀·잔여 명시이며, 로컬 준비 상한2시간이다. I58의45초 실물 비교는 화면 확인 가능 여부와 운영 영향 승인을 확인한 뒤 별도 단위로 수행한다.

10-12 I59 로컬 수정 완료: 전광판 서비스 누락1 FAIL을 재현하고 Jetson Compose에 기존 action 빌드/러너/연결을 복구했다. 공용 env_file의 다장치 레지스트리 유입 차이를 발견해 현재 단일 전광판 설정으로 고정했고, 장치 주소·인증값을 빈 보간값으로 덮지 않게 했다. 관련96 PASS·최종 Compose 회귀60 PASS·Ruff PASS·Compose 해석과 유효 설정23개 운영 대조 통과. 운영 전광판은10-08 기동 시각·healthy 유지, 새 이미지 빌드/재생성·실물 출력은 미실시다. I59는 정의 복구 완료/운영 검증 잔여, I58 OPEN·P3.4 VERIFY·DONE9/33 유지. [검증 근거](evidence/signboard_deployment_20261012.json).

10-12 I59 이미지 준비 후속: 기존 운영 이미지7146의 의존성을 유지하고 현재 src/runners를 담은 별도 검증 후보를 생성했다. 네트워크 없는 읽기 전용 임시 컨테이너에서 소스220개 해시 일치·러너 import 통과, 운영 전광판 기동 시각·healthy 유지. 기본 Dockerfile의 새 베이스 빌드는 네트워크 차단 조건에서 curl 설치 실패로 별도 보존한다. 기존 I58 시험안은 기록 해시와 현재 스크립트가 달라 현재 코드의 clear/복귀4모의를 재검증하고 해시를 갱신했다. 실물 출력0·운영 미교체, 실제45초 비교는 사용자 확인 대기. [후보·실패·재검증 근거](evidence/signboard_deployment_20261012.json).

**바로 다음 한 가지:** P3.3 실행 중 환경·볼륨과 후보를 대조하고, 최종 백업/요청 이관/전환의 중단 범위와 실행안을 고정한다. 운영 반영·실물 재시험과 P3.1/P3.2 선행은 별도 잔여다.

10-08 전광판 실제 전송 시각 계측: 발신도 보이는 캡처로 수동25초 명령9/응답9 확인. 첫 고정 경고는 display/clear 모두 통신 시간 초과, 사용자 요청 재시험은 경고 제목/본문 전송·정상 응답과12.671초 뒤 시간 제목/12.896초 뒤 시간 본문·20.463초 뒤 clear를 확인했다. 기본 유지10초라 시험 종료20초 전에 시간 화면으로 복귀한다. 재시험 사용자 답변은「시간만 보임」이므로 표시 문제 해결이나 제목 원인 확정으로 처리하지 않는다. 운영5컨테이너·출력 매핑 불변, 제품 변경 없음. 다음은 시간 갱신 서비스만 잠시 중지하고 동일 패킷45초 표시 비교로, 복귀4모의 검증을 마친 실행안의 사용자 승인 대기다. I58 OPEN·P3.4 VERIFY·DONE9/33 유지. [실측·실패·실행안](evidence/signboard_event_path_20261008.json)

10-08 전광판 코드·이력 대조: 인수인계 원본과 Git 4시점의 제목5종을 현재 코드와 비교한20건 모두 전송 바이트가 같았다. 기본「경고!」도03-12부터 존재해 최근 WBS 제목 변경은 확인되지 않았다. 본문 효과는03-12에 좌로 이동(`/E0606`)→정지(`/E0100`)로 바뀌었고 같은 옵션의 본문3종에서 이 차이만 확인했다.09-04 신구 전광판 서비스 병존·10-02 기본 Compose 정의 삭제 이력은 확인했다. 제목별 수동 관찰 결과만으로 문자열 자체를 원인으로 확정하지 않으며 I58/I59 OPEN·P3.4 VERIFY·DONE9/33 유지. 제품 코드·설정·운영·실물 출력 변경 없이 기록만 갱신했다. [코드 대조·23건 검증·한계](evidence/signboard_event_path_20261008.json)

10-08 16:15 KST P3.4 고정 이벤트 제한 연동 통과·기본 제목 미해결: 임시 입력→Action 정책→실제 MQTT→전광판에서 일반 person 출력0·낙상1·동일 입력 재수신 추가 출력0을 확인했다. 제목「연동 점검」/본문「낙상 연동 시험」의 실제 표시를 사용자가 확인했고 display/clear·운영 DB/Action 이력·관제 API200이 일치했다. 반면 기본「경고!」와「경고」는 acknowledged이나 사용자 미표시로 실패 기록(I58). 느낌표 원인 가설은 기각, 제품 기본 제목은 유지한다. 조사 중 느린 전송의 유지 시간 단축·유휴 표시 재확인 누락·실패 후 쿨다운 재시도 차단을3 FAIL로 재현하고 공통 표시 함수 수정·관련137 PASS, 만료 뒤 시간 복귀까지3 PASS. 전광판만15:59 재시작·healthy·수정 파일 일치, AI/영상/Action 기동 유지. 현재 전광판 서비스의 기본 Compose 누락(I59)과 이미지 반영·재생성 재현은 별도다. 상시 camera_1 매핑·실시간 모델 성능·동시 요청 중복·장애 복구 전체는 미완료, DONE9/33 유지. [실패/성공 대조·근거](evidence/signboard_event_path_20261008.json)

10-08 P3.3 사전검증·P3.4 제한 재시험 완료: 첫 시험은 DB/관제 acknowledged이나 실제 문구 미표시였다. 같은 전광판의 유휴 시간 표시3주체를 확인하고 사용자 승인으로 구형 Dabit 중지·자동 재시작 해제, EdgeX 모드 Action Layer의 로컬 유휴 표시 비활성화를 적용했다. Action Layer만15:15 KST 재생성,15:20 display/clear 각1건 acknowledged·사용자「시험 문구가 보임」확인. 동일 ID의 결과 DB/Action 이력/관제 API200 일치, 최신 AI 이벤트 접수·Action healthy/MQTT connected·AI/미디어/API/UI 기동 시각 유지 확인. 제품2파일·회귀시험1파일 반영,107 PASS. 원본2파일과 이전 재시작 정책을 되돌리는 복귀안 보존. I57 제한 재시험 해결, 상시 camera_1 매핑·입력 이벤트 전체 경로·동시 중복·장애 복구·재부팅 검증은 남음. [근거·한계](evidence/signboard_preflight_20261008.json)

10-08 스마트폴 연동 점검 완료: AI→EdgeX Core Data의 최신 `camera-camera_1` 이벤트3건과 동일 이벤트 ID의 MQTT/관제 HTTP 발행·Action DB 저장을 확인했다. 반면 운영 컨테이너의 대상 조회에서 `camera_1`은 전광판/스피커/사이렌 모두0개, 설정은 `cam-01`/`sample_eval`만 연결한다. 최근 전광판 명령3건은 failed이며 장치 결과 DB 최신은09-17 시험 기록이다. 이 연결 누락은 FPS와 별도로 해결해야 한다. 20초 구독 관측은 AI19건·센서/센서 규칙0건으로 센서 ID/주기 확인이 남았다(센서 고장 확정 아님). 사용자는 전광판·스피커 각1대와 온습도·기울기 센서 시험 가능, 센서 수량 미정을 확인했다. 대상 조회·명령 전송·결과 처리의 기존 회귀13 PASS, 근거16파일 해시·문서 diff 검사 PASS. 운영 설정/컨테이너/장치 출력 변경 없이 조사 종료, WBS 완료 수9/33 유지. [근거·한계](evidence/smartpole_direction_20261008.json) · [다음 순서](README.md#smartpole-direction-20261008)

10-08 구간 계측 완료·원복: 사용자 승인 후 동일 모델/설정의 임시 관측을 수행했다.1차 광범위 계측은23.80FPS로 기준 미달이라 지연 대표값에서 제외했고,12개 프레임 경계 재검증은29.00FPS·오류/표본 잘림0이었다. 입력 대기열→AI 입력의 체류 중앙값210ms/P95 787ms, AI/메타108ms/P95 180ms, 개별 인코더29ms/P95 114ms로 입력/디코더 쪽 대기를 우선 확인한다. 이는 순수 디코딩 연산 시간이나 체감2–3초 전체의 원인 확정이 아니다. videorate 이후 PTS 대응률2.4%인 전체 지연 계산은 제외했다. 계측2회 시작/원복으로 AI만 총4회 재생성했고, 원래 명령·같은 이미지·healthy 복원 후30초29.87FPS·내부 재시작0·치명/콜백 오류 패턴0 확인. 미디어/API/UI 유지·제품 코드 변경 없음. 다음은 Jetson에서 지원하는 disable-dpb 한 가지의 비교 준비이며 아직 설정 변경/개선 검증은 하지 않았다. I54 OPEN·P5.1 IN_PROGRESS 유지. [계측·한계·복원 근거](evidence/live_refresh_20261008.json)

10-08 활동·원본 비교: 12:17–12:47 KST 동일 운영 구성30분 처리29.972FPS·추론14.986회/초·재시작0, context3435건 접수/완료·실패/큐드롭0. 사용자 체감은 저활동1초→다인/움직임2–3초→휴지 후1초로 회복했다. 원본 임시 경로는 움직여도 거의 지연 없음으로 확인했고12:54 제거·기존 경로 복원 검증을 마쳤다. AI 처리·재인코딩·해당 출력의 수신/재생 구간으로 확인 범위를 좁혔으나 모델 계산을 원인으로 확정하지 않는다. 원본/처리 인코딩과 수신 연결 수가 달라 엄밀한 단일 변수 비교는 아니다. 로컬 송출 PTS100ms 초과814회/1795초는 잔존하며 종단 지연 합격과 구분한다. 임시 PC 진단 페이지의 버튼 사용 실패로 자동 측정 흐름으로 단순화했고 모형 회귀·HTTP 제공 검증 통과, 원격 PC30.33초·16표본 수집까지 완료했다. 재생29.18FPS·버퍼159.7ms·디코드16.9ms/프레임·수신부터 디코드까지176.7ms·손실증가0, 드롭3·일시정지2회/합0.566초였다. 임시 HTTP 서버 종료. PC 버퍼만으로 체감2–3초를 설명하기 어려워 다음은 Jetson 구간별 시간 계측이며 원인 확정은 아니다. 운영 AI/미디어 재시작·모델/설정 변경 없음. [근거·한계](evidence/live_refresh_20261008.json)

10-07 사용자 승인: P5.3 ROI 시험 전에 같은320입력·전후처리의 PT/TensorRT 대조와 PT320/768 비교를 먼저 수행한다. 같은100장·conf0.35/0.70으로 고정하고 이번 단위는 변환/해상도 차이 판별까지다. 재학습·운영 모델/설정 변경은 포함하지 않는다.

**10-08 당시 다음 한 가지:** I58 시간 갱신을 잠시 멈춘 동일 경고 패킷45초 비교. 전광판 서비스 일시정지·종료/오류 시 재개 실행안과 모의4검증 완료, 사용자 승인 대기. 현재 경고 발신/응답·약13초 뒤 시간 화면 전송은 확인했지만 사용자 미표시가 계속돼 해결로 보지 않는다. 상시 camera_1 매핑 보류, 이후 I59 배포 정의·수정 이미지·재생성 복귀 정리. [실측·실행안](evidence/signboard_event_path_20261008.json)

## 현재 작업판

10-08 지연 후속: 사용자는 끊김은 없지만 약1–2초 늦고 사람/움직임 증가 시 지연이 더 생긴다고 보고했다. 11:36–11:37 KST 약64초 계측에서 처리29.97FPS·추론14.97회/초·재시작0, 로컬 송출 PTS100ms 초과44회/60초를 관측했다. 이 구간 context 신규 접수·보조 backend 호출 증가0으로 다인/큰 움직임 조건은 재현하지 못했다. 서버 처리율을 종단 지연 합격으로 해석하지 않으며 I54 OPEN·P5.1 IN_PROGRESS 유지. 운영 설정/제품 수정 없음. [근거·한계](evidence/live_refresh_20261008.json)

10-08 컨테이너 교체 비교 완료: 11:12:38 KST AI를1ace→294e로 교체하고 nano·보조 모델·임계값·카메라를 유지했다. 변경 환경은 CPU OSD 0 하나이며 소스206개 일치·개발 src 마운트 제거·scripts/config 스냅샷을 확인했다. 교체 전35초 처리29.93/추론14.98, 교체 후5분29.97/14.98·재시작0·치명 CUDA 오류 패턴0·health200. 사용자는「끊김이 줄어듦」으로 확인했다. 송출 PTS100ms 초과113회/295초·최대0.400초가 남아 완전 안정화로 세지 않는다. 회귀289 PASS/2 SKIP·네이티브 점검·DB3종 백업 검증 통과. 준비 중 백업 I/O 대기로 점검이 지연됐으나 중복 백업 정리 후 기동0.81초·native PASS; 원래 끊김의 원인 확정은 아니다. 운영 교체 사실을 이전 읽기 전용 조사와 구분한다. 재부팅 자동 시작은 기존 Compose라 시험 구성 영구 유지 미보장. [교체 전후·복귀·한계](evidence/live_refresh_20261008.json)

10-08 사용자 이미지 후속 확인: 각 객체의 `person 점수`는 사용자 정의 OSD, `(null) ID`는 표시 문구가 초기화되지 않은 객체에 tracker가 ID를 덧붙이는 경로와 일치한다. 운영 컨테이너의 tracker 기본값과 설치 소스로 확인했다. 별도로 추적 객체 등록·이벤트 생성에서 같은 tensor 후처리를 반복하는 정적 경로를 확인했지만, 이중 YOLO 추론이나 실제 중복 저장·끊김 원인으로 확정하지 않는다. 다음은 운영 변경 없이 후처리 재사용 후보의 회귀 범위 확인이며, 추적 ID 자체는 유지한다. GPU 시험·제품/설정 수정·재시작 없음. [근거](evidence/live_stutter_20261008.json)

10-08 기준 정립 요청 반영: [판정·중단 기준](README.md#work-gates-20261008)에 운영 보호→Pose 후보1개 선정→낙상/헬멧 품질 검증 순서를 고정했다. 약15회/초 목표와 기존30초 예비 기준(목표95%·시각 진행 비율0.95–1.05·지연 증가≤0.5초)을 재사용하고, 진단6영상의 누락/오경보/조기·중복 경보를 함께 판단한다. 원격 라이브 상한·현장 품질 D04/D07은 미확정이다. 후보의 추가 GPU 시험은 보류하며, 이번에는 계획 문서만 변경했다. 시험·운영 적용·WBS 완료 상태는 변경하지 않았다.

09:35 착수했던 P5.1 읽기 전용 라이브 진단 단위의 당시 범위는 다음과 같다(후속 구간 계측·원복까지 종료). 질문은「원격 PC의 끊김이 서버 송출 전후 어느 구간에서 발생하는가」하나로 제한한다. 조건은 현재1채널 nano·운영 설정 유지·추가 GPU 시험 없음이다. 종료 증거는①서버/원격 수신·재생의 동시 관측 또는 조회 불가 사유②문제 구간·재현 조건과 미확인 항목③다음 조치1개다. 추가 조사 착수 시 시작시각을 기록하고60분을 상한으로 한다. 이 단위의 종료는 라이브 복구나 P5.1 전체 완료가 아니며, 이번 기준 정리에서 원격 관측을 수행한 것으로 세지 않는다.

09:35:43 KST 조사 착수·상한10:35:43 KST. 운영 식별 정보와 시험 컨테이너 부재를 재확인했다. 원격 연결 로그는 Windows Chrome의 WebRTC/H.264, 서버→PC 경로는 Wi‑Fi다. 추가30초 표본의 프레임29.91FPS·추론14.99회/초를 확인했다. Wi‑Fi 신호 -60/-61dBm·표시 송신 속도351/234Mbit/s는 실제 전송량이나 무손실 증명이 아니며, 재전송 계수는 드라이버 미제공이다. 원격 브라우저 직접 접근 도구가 없어 기존 연결의30초 통계만 읽는 코드를 준비하고 사용자에게 결과를 요청했다. 구문·모형 검사는 통과했지만 실제 원격 PC 실행은 아직 미확인이다. 원자료는 `data/runtime/live_stutter_20261008/followup/`에 보존하며 운영 파일·설정·모델은 수정하지 않았다.

후속 관측: 사용자는7000 관제 화면과8889 영상 전용 페이지에서 연결 성공 후 동일 끊김을 확인했다. 따라서 관제 페이지에만 한정된 원인이라는 가설은 지지되지 않는다. 3분 서버 표본은 프레임28.19FPS·추론14.09회/초, 일부3초 구간 프레임13.98FPS였으나 별도60초에서는30.03/15.00으로 돌아와 변동이 관측됐다. 낮은3초 평균을 그 시간 내내 정지했다고 해석하지 않는다. 영상 전용 비교 무렵의 로컬 RTSP는 약30초28.72패킷/초·최대 관측 도착 간격0.239초, PTS 간격100ms 초과11회·최대0.151초였다. CPU/입력 동시60초 표본의 수신량4.31–4.51Mbit/s·UDP 수신 오류 증가0은 원격 WebRTC 무손실 증명이 아니다. Chrome 붙여넣기 보호로 클라이언트 계측은 확보하지 못했으며 보안 설정을 변경하지 않았다. 내장 `chrome://webrtc-internals` 수신 통계를 요청했다. 서버 관측은 60분 상한 전 종료하고 클라이언트 통계 확보 시 원인 분리를 재개한다. 원인·복구 미확정, I54 OPEN·추가 GPU 시험 보류·운영 변경 없음. [후속 근거](evidence/live_stutter_20261008.json)

10-08 라이브 우선 확인: 사용자는 별도 PC·노트북에서 심한 끊김을 보고했다. 운영 AI/미디어의 이미지·기동·재시작 수는 v0.138과 동일하고, 제품 소스206개·기준 파일11개·모델3개 해시가 일치했다. 실행 중인 시험 컨테이너는 없었다. 30초 관측에서 프레임30.04FPS·추론14.99회/초, 로컬 RTSP 영상 패킷29.59개/초·최대 관측 도착 공백0.246초였다. CPU8개가80–99%인 표본과 개발용 코드 분석 부하를 확인했지만 인과관계는 미확정이다. 운영은 개발 src/models/config를 바인드하고 CPU/GPU를 공유하므로 완전 격리로 표현하지 않는다. 원격 WebRTC 통계·종단 지연·끊김 해결은 미검증, 운영 설정/재시작/배포 없이 기록만 갱신했다. [근거·한계](evidence/live_stutter_20261008.json)

P6.2 사전검증 현재 단위(10-08): **기존/배치 후보의 정답6영상 비교 완료·후보 적용 보류.** 12회 단일채널 batch1 재생3602프레임·tensor1802, 두 엔진 모두TP2/TN4·정상 오경보0. 하지만 후보의 약10초 입력 관측은17.45–19.56초이고 첫 낙상 경보가1→2건이었다. 낙상 후보 프레임/ID 순서는6영상 모두 같았으며 처리시계가 지속2초·재연결5초를 다르게 넘었다. 사후 기존 판정 로직의 처리시계12회 재현·동일 영상시각6쌍 대조에서 경보 시점도 일치했다. 모델 개선/지연 개선으로 세지 않고 제품206소스·원본·운영 상태 유지, 관련47테스트 PASS. Pose 결과행 갱신·다른7모델/WBS33상태 유지, I56 OPEN·실제2채널/현장 품질 미검증. [비교표·한계](VIDEO_INFERENCE_CONTRACT.md#pose-decisions-v138) · [근거](evidence/pose_decisions_20261008.json).

10-07 최신 사용자 지시: 내일10-08까지①낙상 보완·재평가 ②다중 카메라 프레임 검증 ③운영 적용 준비를 모두 진척시킨다. 실제 연결 가능한 CCTV는1대다. 실물1대 상태와 격리1→2채널 비교를 구분하고 실물2/4대 합격은 보류한다. 제한 배정6–9시간은 추정이며 오늘 잔여시간은 미확정. 운영 변경 없이 기존 배포/복귀 자료를 구체화한다. [최신 주간 배정](WBS.md#10-07-최신-조정--10-08까지-세-업무-모두-진척)

10-07 추가 승인: I54 조사는11:08 KST 착수,60–90분을 상한으로 입력 재생/수신과 AI의 CPU 제한을 분리하고 AI 없음→사람/Pose 대조를 진행한다. PTS는 segment/running-time으로 정규화하고 반복 프레임을 성능 개선으로 세지 않는다. 범위 안에서 원인/수정을 확보하지 못하면 설정 변경을 멈추고 독립적인 P5.2 낙상 정답 평가로 이동한다. 운영 변경·보조 모델 확대는 포함하지 않는다.

10-07 사용자 승인: 첫 안정화는 단일 카메라의 사람/Pose·라이브·이벤트 저장으로 고정한다. 기존 비호환RF는 평가 구성에서 제외, TCN은 녹화 평가, 헬멧은 별도 작업, 의상·색상·얼굴·큰 리팩토링은 보류한다. 코드와 최종 다중카메라 목표는 보존한다. 동일 낙상 입력의 최소 구성 시험1회 후 유지/보류를 판단하며 운영 설정은 이번 범위에 포함하지 않는다.

10-07 사용자 동의: 입력·시각·통합 안정화(P5.1)와 낙상 정확도·학습(P5.2)을 분리한다. 실제 카메라 규격 대조→최소 보완/검증→후보 채택·보류 판단으로 이번 범위를 제한한다. 제안한5–10시간은 해당 작업 추정이며 전체 해결 보장이 아니다. v0.121에서 입력 규격/시간 대조 단위를 마쳤고 v0.122에서 전체 구성과 별도 사람 경로를 시험하고 결과표를 추가했다. 제한 실행은 확인했으나 낙상 구간20.67FPS로 실시간 성능은 보류했다.

10-06 사용자 요청 반영: 이슈 탐색 확대보다 확인된 I49 수정→후보 통합 검증→다음 업무 판단에 집중한다. 예상 순개발6–10시간(하루6시간 기준1–2일), 새 치명 실패가 없을 때 목요일까지 해당 범위 완료 목표. I37 모델 품질·원인 미확정 I40/I34/I45 전체 해결 기간은 별도 미산정이며 P5.1 완료/운영 배포를 뜻하지 않는다. [범위·시간 추정](WBS.md#10-06-진행-방식-조정--확인된-결함-수정-우선).

10-06 계획 수립 기록: 사용자 확인에 따라 이번 주 업무는10-08(목)까지,10-09(금)부터 연휴다. 하루6시간 확보 시 약18시간을 I40 종료 재진입(화) → I45 DB 동시 저장(수) → 단일 카메라 통합·결함 대응·결과 정리(목)에 배정했다. 오늘 사용한 시간은 차감한다. [일별 목표·중단 기준](WBS.md#이번-주-계획--10-06화10-08목). 계획 수립 시점에는 제품 수정·새 시험·운영 반영이 없었고 이후 실행 결과는 v0.102에 기록한다. P5.1 IN_PROGRESS·DONE9/33 유지, P5.1 전체 완료 확약 아님.

10-02 Git 보존: 사용자 요청으로 이전 미커밋 작업도 포함해 소스·테스트·문서785파일을 정리했다. 민감 설정/루트 생성물/Ruff 검사는 커밋 사본에서 PASS. 외부 모델·학습 의존성은 검증 사본에만 연결했으며, 실제 SSD 임시DB의 전체 시험은 **2737 PASS·52 SKIP·1 FAIL(SQLite 동시 쓰기, I45 OPEN)**이다. 운영 반영·완료 판정과 구분한다. [검증 기록](evidence/environment_20261002.json)

v0.138: **기존/배치 후보의 정답6영상 비교 완료·후보 적용 보류.** 12회 단일채널 batch1 재생3602프레임·tensor1802, 두 엔진 모두TP2/TN4·정상 오경보0. 하지만 후보의 약10초 입력 관측은17.45–19.56초이고 첫 낙상 경보가1→2건이었다. 낙상 후보 프레임/ID 순서는6영상 모두 같았으며 처리시계가 지속2초·재연결5초를 다르게 넘었다. 사후 기존 판정 로직의 처리시계12회 재현·동일 영상시각6쌍 대조에서 경보 시점도 일치했다. 모델 개선/지연 개선으로 세지 않고 제품206소스·원본·운영 상태 유지, 관련47테스트 PASS. Pose 결과행 갱신·다른7모델/WBS33상태 유지, I56 OPEN·실제2채널/현장 품질 미검증. [비교표·한계](VIDEO_INFERENCE_CONTRACT.md#pose-decisions-v138) · [근거](evidence/pose_decisions_20261008.json).

v0.137: **P6.2 medium 배치1~2 후보 생성·배치 일관성 통과, 기존 엔진 동등성은 미달.** 수정 없는 ONNX로 별도 FP16 후보를 만들었다. 고유32장의 batch1/2·역순과 전환1장의 주 출력 최대차0. 기존 대비 원시 출력 allclose는 실패(atol/rtol0.001)했고, conf0.5 검출 수는32/32장 일치했다. 31개 단일 사람 쌍의 최대차는 box성분2px·검출점수0.002315·관절좌표11.25px다. 재계산·기존5테스트 통과, 제품206소스/원본/운영 컨테이너 상태 불변. 실제2채널 앱·정확도·속도는 미검증, I56 OPEN·모델8행·DONE9/33 유지. 다음은 기존 정답6영상의 판정 차이 대조다. [비교표·한계](VIDEO_INFERENCE_CONTRACT.md#pose-batch-v137) · [근거](evidence/pose_batch_candidate_20261007.json).

v0.136: **P6.2 고정 후보의 공유2채널 기동 실패 원인 확인·I56 OPEN.** 실제 medium 엔진 입력/profile은batch1 고정인데 앱은 카메라2대에batch2를 요청했다. 실행 로그의 배치 불일치/NVDSINFER_CONFIG_FAILED 각8회, 150초 준비 제한에서 기동 실패·두 채널 관측 처리0·수신 단계 미도달. FPS/지연은 미측정이다. 코드/기존17테스트로 단일 RTSP 경로와 batch2 preview 거부 계약도 확인했으나 이번 실행의 출력 장애 재현으로 세지 않는다. DB3종ok·행 수 불변·제품206소스/엔진/운영 불변. 기존1채널30분 통과·모델8행·DONE9/33 유지. 다음은 별도 batch1~2 후보의 출력 대조이며 재학습·운영 교체는 하지 않았다. [결과·제약](VIDEO_INFERENCE_CONTRACT.md#two-channel-v136) · [근거](evidence/two_channel_preflight_20261007.json).

v0.135: **P5.1 최소 후보의 1채널 30분 격리 연속 운전 통과·운영 미전환.** 준비 제외1800.50초, Primary 29.90FPS·후처리 29.90FPS, 재시작/관측된 오류0. RSS 중간값 1544.6→1542.1MiB(차이-2.5MiB)·OOM0, 누수 없음의 증명은 아니다. 이벤트214건 로컬 저장·DB3종ok, 영상50,238프레임/1800.33초 디코드 오류0·종료3.08초. 보조 호출0·제품206소스/운영 불변. 녹화 반복·최소 구성의 결과이며 전체 모델/실물 다중/품질/24시간 합격은 아니다. P5.1 IN_PROGRESS·DONE9/33 유지, 다음은 P6.2 재생2채널 전체경로 사전검증. [결과·한계](VIDEO_INFERENCE_CONTRACT.md#soak-v135) · [근거](evidence/soak_validation_20261007.json).

v0.134: **P5.1 신규 DB 행 보존 복귀 검증 완료·운영 미전환.** d5a223fd 후보에서 이전1ace+보존 v0.88 코드로 같은 격리 DB를 연결했다. 기존707,155행+후보 신규11행, 총707,166행 유실/내용 변경0·복귀 후 이벤트32건 및 외형27행 추가. 같은 후보 이벤트 재접수 시 중복/값 변경0. 영상2개 3293프레임·DB3개×3시점ok, 종료1.97/2.60초. 이전 app 진입점3개 해시 일치·제품206소스/운영 불변. 보존 디스크 조합이며 현재 운영 메모리 동등성·실제 전환 합격은 아니다. P5.1 진행 중·DONE9/33 유지, 다음은 30분 격리 연속 운전. [결과·한계](VIDEO_INFERENCE_CONTRACT.md#data-rollback-v134) · [근거](evidence/data_rollback_20261007.json).

v0.133: **P5.1 medium·최소 구성 고정 후보와 격리 입력/출력 복구 검증 완료.** d5a223fd 이미지에 medium 설정·기본값15개를 포함하고 config/source 덮기 없이 실행했다. 각25초 단절 뒤 입력11.19초·출력15.12초 복구, 종료2.70/2.83초. 영상4개 6177프레임·DB3개×2회 정상, 이벤트181건 로컬 저장·보조 호출0. 앞선 같은 입력 비교의 처리+43.9%·수신+35.9%는 보조 모델을 끈 효과이며 전체 안정화 완료율이 아니다. 제품206소스·운영/배포 파일 불변, P5.1 진행 중·DONE9/33 유지. 다음은 신규 DB 행 보존 복귀 검증. [결과·한계](VIDEO_INFERENCE_CONTRACT.md#fixed-candidate-v133) · [근거](evidence/fixed_candidate_20261007.json).

v0.132: **P5.1 운영 구성 대조·복귀 조건 정리 완료, 운영 전환 보류.** 현행 정적 검사14/14·기존 고정 후보 계약 PASS. 운영1ace/기존 후보0c11/평가294e와 보조 모델 설정 차이를 확인했다.294e의 내장 설정도 nano이며, 평가는 medium 파일을 별도 연결했다. 이미지 번호만 바꾼 후보는 기존 계약에서 거부됐다. 자동 시작은 기본 Compose만 사용하고10-01 X11 실패 기록이 남아 있다. 현재 AI healthy와 재부팅 합격은 구분한다. 모델3종 해시쌍·제품206소스 확인, 운영/배포 파일 불변·DONE9/33 유지. 다음은 medium·최소 구성을 고정한 후보의 격리1채널 검증이다. [차이·복귀 조건](VIDEO_INFERENCE_CONTRACT.md#operating-readiness-v132) · [근거](evidence/operating_readiness_20261007.json).

v0.131: **P5.3 사람 상단35% ROI 비교 완료·후보 보류.** 같은100장에서 사람329영역을 추론했다. conf0.35의 helmet/head 재현율72.60/69.01%(전체 화면87.19/85.92%), 총FP14→50·FN46→99로 악화했다. conf0.70도R66.19/43.66%로 개선되지 않았다. 정답352개 중 중심25개가ROI밖이며 사람 미검출2장도 분모에 포함했다. 영역별 unknown/ambiguous를 미착용으로 확정하지 않았고 사람별 경보 정확도는 미검증이다. 제품206소스·운영 불변·P5.3 VERIFY·DONE9/33 유지, 다음은 운영 적용 준비의 구성/복귀 조건 대조다. [결과·한계](MODEL_INFERENCE_METRICS.md#helmet-roi-v131) · [근거](evidence/helmet_roi_20261007.json).

v0.130: **P5.3 PT/TensorRT·입력320/768 대조 완료, 입력 크기 영향 확인.** 같은320입력·공통 후처리에서 두 임계값의 PT/TRT 이미지별100장 집계가 모두 일치했다. PT768·conf0.35의 helmet/head 재현율97.15/94.37%(320은87.19/85.92%), conf0.70은88.26/78.87%다. 원시 출력은 수치 차이가 있어 모든 입력의 동등성을 뜻하지 않는다. 현재 엔진 유지·재학습/운영 변경 보류, 다음은 사람 ROI 검증. 제품206소스·운영 불변·P5.3 VERIFY·DONE9/33 유지. [결과표·한계](MODEL_INFERENCE_METRICS.md#helmet-parity-v130) · [근거](evidence/helmet_parity_20261007.json).

v0.129: **사용자 요청한 헬멧 임계값0.70/0.80/0.90 추가 평가 완료.** 현재 엔진·같은100장·320입력에서0.70의 helmet/head 재현율72.60/56.34%, 오검출2/1건;0.80은35.59/29.58%, 오검출0;0.90은검출0이다. 고임계값은 오검출을 줄이지만 놓침이 커 운영 상향 보류. 앞선0.15/0.35 결과를 비교표에 보존, 다음은 사람 ROI의0.35/0.70 대조와 미착용 연결. 제품206소스·운영 불변·P5.3 VERIFY·DONE9/33 유지. [결과표·한계](MODEL_INFERENCE_METRICS.md#helmet-threshold-v129) · [근거](evidence/helmet_threshold_20261007.json).

v0.128: **P5.3 헬멧 고정100장·현재/구버전×임계값2종 재평가 완료.** 현재 엔진 conf0.35의 helmet/head 재현율87.19/85.92%, conf0.15에서91.10/92.96%이며 오검출은 각각10/4→28/7건이다. 구버전 대비 현재 엔진의 클래스별 F1이 두 임계값 모두 높아 현재 엔진을 유지한다. 같은100장 재사용4회·full-frame 평가로 ROI/미착용 경보 합격은 별도다. 제품206소스·운영 불변·P5.3 VERIFY·DONE9/33 유지, 다음은 사람 ROI 판정 연결. [결과표·한계](MODEL_INFERENCE_METRICS.md#helmet-validation-v128) · [근거](evidence/helmet_validation_20261007.json).

v0.127: **AI15FPS·지연/품질 기준 반영, FPS 제한 시험 종료 후 P5.2 정상 대조 완료.** 디코더 선택 후보는1채널14.99FPS·지연 증가 없음,2채널9.29/9.26FPS·약11초 지연 증가로 미채택. 추가 정상2영상의 기본/접힌 자세4회 모두 최종 오경보0. 기존 결과를 포함한 고유 진단6영상은 각 설정TP2/TN4이나 정상 약40초·재생 지연 잔여로 운영 승격 보류. 제품206소스·운영 불변·DONE9/33 유지, 다음은 P5.3 헬멧 정답/평가 정리. [결과·한계](MODEL_INFERENCE_METRICS.md#cadence-and-controls-v127) · [근거](evidence/cadence_and_normal_controls_20261007.json).

v0.126: **이번 주 세 업무의 첫 검증 완료·운영 적용 보류.** 실제 CCTV1대 유입 확인. 낙상4영상의 기준/접힌 자세 후보 모두TP2/TN2·오경보0, 영상 기준 지연4.92→3.85초·3.00→2.07초이나 작은 단회 진단이라 후보 승격 보류. 독립 Primary1→2채널은30.16→17.31/17.57FPS로 기준 미달. 배포 정적14·후보 계약1 PASS, 배포/평가 이미지·활성 모델 차이 정리. 제품206소스·운영 불변·DONE9/33 유지. [결과표·한계](MODEL_INFERENCE_METRICS.md#weekly-validation-v126) · [근거](evidence/weekly_validation_20261007.json).

v0.125: **I54 조사 범위 종료·P5.2 정답 진단4영상 완료.** AI/재생 CPU 분리 후 AI 없음에도 송출 감소가 재현됐다. 원본PTS 보존 가설은 고유출력24.30→26.82FPS이나 처리28.19FPS로 기준 미달·미채택. 낙상2/정상2 단회 재생1201프레임에서 TP2/TN2·최종 오경보0, 영상 시각 기준 경보 지연4.92/2.74초를 확인했다. 작은 기관측 진단군이며 현장 합격 아님. 제품206소스·운영 불변, I54/I37 OPEN·P5.1 IN_PROGRESS·P5.2 VERIFY·DONE9/33 유지. [비교·한계](MODEL_INFERENCE_METRICS.md#split-and-labels-v125) · [송출 근거](evidence/split_io_validation_20261007.json) · [정답 근거](evidence/labeled_fall_baseline_20261007.json).

v0.124: **I54 감소 구간 관찰·동기화 후보 기각, 제품 변경 철회.** 송출 큐/프레임률 보정 전후를 계측했다. 동기화+200ms 임시 후보는 처리28.89/수신29.35FPS로 통과했으나 실제 새 이미지에서26.12/27.64FPS로 처리 기준이 미달했다. 후보 회귀218 PASS/2 SKIP와 성능 합격을 구분하며 제품206소스 원상 복원·운영 불변. 진단1회 종료30초 초과도 보존, I54/원 I40 OPEN·P5.1 진행 중. [비교·한계](MODEL_INFERENCE_METRICS.md#output-rate-v124) · [근거](evidence/output_rate_validation_20261007.json).

v0.123: **최소 구성 비교 완료·범위 고정, 수신율 기준 미달로 안정화 합격 보류.** 같은 낙상 입력에서 처리20.67→29.74FPS·수신17.30→23.50FPS, 보조 호출0·이벤트30건 저장·영상945프레임/DB3개ok·종료2.29초를 확인했다. 사전 수신 기준26.97FPS에 못 미쳐 I54 OPEN, 다음은 처리→수신 간격 확인 한 가지다. 제품206소스·운영 불변, P5.1 진행 중·정확도 미승인. [비교·한계](MODEL_INFERENCE_METRICS.md#minimal-configuration-v123) · [근거](evidence/minimal_configuration_20261007.json).

v0.122: **전체 모델 결과표·격리 통합 검증 및 사람 ROI 오류 로컬 수정.** medium+CCTV/낙상과 별도 사람 경로를 시험했다. 사람 검출의 관절None 오류(I53)를 재현·수정해 관련157 PASS/2 SKIP, 새 후보의 사람/SGIE 처리를 확인했다. 최종3조건 영상2899프레임·DB8개ok·운영 불변. medium 처리관측27.92/20.67FPS(입력29.97)·RF 예측실패로 실시간/정확도 승격은 보류한다. [전체 모델 표·한계](MODEL_INFERENCE_METRICS.md#all-models-v122) · [근거](evidence/all_models_validation_20261007.json).

v0.121: **실제 CCTV 규격 비교 완료·medium 평가 후보 유지.** 원본 카메라는1080p/29.97FPS, 앞선 시험은4K/59.94FPS였다. 같은 장면·약15Hz 추론으로 맞춘4회 비교에서 입력 구간13.51/13.58→9.98초, Pose148/150·후반66/68을 유지했다. 실제 낙상/정상 발행 큐1/0, 사후 원본시간 판정 위치도두조건408프레임으로 일치했다. 제품206소스·운영모델 불변·audit/독립검토 PASS. 전체모델·송출·정확도 승격 근거는 별도이며 P5.1 안정화와 P5.2 품질 개선을 분리한다. [근거](evidence/camera_rate_validation_20261007.json) · [범위·한계](MODEL_INFERENCE_METRICS.md#camera-rate-v121).

v0.120: **라이브 화면 복구·medium Pose 지연/발행 큐 대조.** WebRTC의 현재 무선 IP 누락을 보완했고 사용자가 영상 복구를 확인했다. AI/RTSP 연결을 유지하며 API 설정과 다음 Compose 환경을 보완했다. 격리4회 모두600프레임·Pose148/150·낙상/정상 발행 큐1/0건. 상세계측 제외14.31/14.63초·포함13.86/14.10초로 약10초 원본 대비 지연이 남는다. 지속조건은 처리시계2.04초/원본PTS1.47초로 달라 품질 합격 아님. 제품206소스/운영모델 유지·P5.1 진행 중. [근거](evidence/live_pose_validation_20261007.json) · [범위·한계](MODEL_INFERENCE_METRICS.md#live-pose-v120).

v0.119: **I37 누운 사람 Pose 누락 단계 확인·격리 입력 개선.** 후반137회 모두 기존 nano 검출 점수가0.5 미만이라 사람 검사 전 제거됐다. 기존 crop 경로도 사람을 놓쳤고, medium+간격3 후보는 같은 후반68프레임에서 Pose0→66개를 관측했다. 입력 구간은17.41→11.08초로 줄었으나 약10초 원본 대비 지연이 남는다. 관련248 PASS/2 SKIP·대표3프레임 대조·제품206소스/운영 불변. 경보 품질 합격·운영 승격 아님. [근거](evidence/pose_gap_analysis_20261006.json) · [비교·한계](MODEL_INFERENCE_METRICS.md#pose-gap-v119).

v0.118: **I37 실패12창 대조·기존 TCN 입력3종 비교 완료.** RF와 같은 학습9/내부3그룹·임계값0.7 고정, 새4영상2401프레임 추가. 새 외부47라벨창에서 움직임 TCN은 RF 대비 TP1→8/9·FP4→3/38이지만 기존 외부 FP6→10, 새 영상 주석 전 양성2창이 남았다. 새00837은 사람이 누워 보이는 후반에 Pose 관측이 없다. 관련67 PASS·TCN3개180창 호스트 재로딩 일치. I37 OPEN·승격 보류·제품/운영 불변. [근거](evidence/tcn_input_comparison_20261006.json) · [비교·한계](MODEL_INFERENCE_METRICS.md#tcn-input-comparison-v118).

v0.117: **I37 독립 학습 확대·외부 비교 완료, 확대 후보 승격 기각.** 새12영상7201프레임 추가, 누적18그룹10801프레임·344창 수집/246창 라벨. 학습 후보군12그룹을 실제학습9/내부검증3으로 분리·외부6그룹 제외. 새 외부4영상에서 오탐4→6창·미탐4→6창으로 악화했다(임계값0.7 고정). 외부115창 후보 재로딩/특징·호스트 결과 일치·관련123 PASS. I37 OPEN·제품/운영 모델 불변. [근거](evidence/rf_training_expansion_20261006.json) · [비교·한계](MODEL_INFERENCE_METRICS.md#rf-training-expansion-v117).

v0.116: **I37 실제 영상 재수집·호환 RF 파일럿 생성.** 독립6영상3600프레임에서53특징116창 수집·84창 라벨 연결. 학습 후보군4그룹을 실제학습2/내부검증2로 분리하고 외부2그룹은 제외했다. 외부39창의 실제 verifier 재로딩·후보 컨테이너 예측/특징 일치·관련123 PASS. 비낙상3/19창 오탐·낙상 구간8/9창 확정으로 품질 미승인, I37 OPEN·운영 모델 불변. [근거](evidence/rf_training_pilot_20261006.json) · [범위](MODEL_INFERENCE_METRICS.md#rf-training-pilot-v116).

v0.115: **I51 RF 대기 중 Pose 입력 유실 로컬 수정.** 기존 후보에서 큐54.24초 대기 후 참조 삭제·no_pose_records를 재현했다. 접수 시 동일 인물·과거 Pose를 보존하고 세대 변경은 거부한다. 수정 전2 FAIL→관련280 PASS/2 SKIP. 새 후보 소스206개 일치·기존 RF 기록 조건 통과, 원 경보 각1건·RF 비호환 결과 각1건 보존. 복구15.33초·종료5.65초·영상3220프레임/DB3개ok. 대기 지연·I37 비호환 등 잔여, 운영 미배포. [근거](evidence/rf_retention_20261006.json) · [범위](VIDEO_INFERENCE_CONTRACT.md#rf-retention-v115).

v0.114: **구형 주석·미사용 코드 정리 완료, 후보 RF 조건 미통과.** 설명3곳을 한글로 정리하고 미사용 래퍼1개 제거(순55줄 감소), 나머지 실행 AST 동일·관련280 PASS/2 SKIP. 소스206개 일치 후보에서 공통 저장40건 ID/hash·큐 포화2조건 확인. 출력 복구23.92초·종료6.04초·영상2724프레임/DB3개ok. 복구 후 RF1건은 약67–69초 뒤 no_pose_records, 원 경보는 각1건 보존. I51 OPEN·종합 판정 미통과·운영 미배포. [근거](evidence/cleanup_integration_20261006.json) · [범위](VIDEO_INFERENCE_CONTRACT.md#cleanup-integration-v114).

v0.113: **낙상 경보 발행 정리·보조 큐 포화 누락 수정.** confirm 후보의 보조 큐 제출 실패에서 중복 억제2회로 원 경보가 막히는 I50을 재현·수정했다. 허용 판단과 큐/리뷰 처리를 분리해 공통 사용한다. 수정 전2 FAIL→수정13 PASS→관련280 PASS/2 SKIP·전체2797 PASS/52 SKIP/0 FAIL. 제품1파일·I50 FIXED_LOCAL·운영 미배포. [근거](evidence/fall_publish_refactor_20261006.json) · [범위](MODEL_INFERENCE_METRICS.md#fall-publish-refactor-v113).

v0.112: **DB 연결 경합 완화·정리 리팩토링 1차 완료.** 같은 프로세스·같은 DB의 연결을 공통 조정하고 종료 코드를 표준 closing으로 정리했다. 진입250ms 초과는 기존 SQLite로 넘겨 새 거절을 막는다. 관련132 PASS·전체2795 PASS/52 SKIP/0 FAIL. 혼합6회 모두48건 저장·ID/hash/ACK 일치·SQL 오류0. I45 잔여 조건 OPEN·제품1파일 변경·운영 미배포. [근거](evidence/ingest_connection_refactor_20261006.json) · [범위](VIDEO_INTAKE_CONTENTION.md#connection-refactor-v112).

v0.111: **I49 shadow RF 비교 연결 로컬 수정·새 후보 통합 검증.** 원 경보를 먼저 큐에 넣고 RF는 비동기 기록만 하도록 보완했다. 신규11조건 포함 관련278 PASS/2 SKIP. 실제 Pose 참조의 합성 낙상2건은 경보 각1건·비호환 RF 결과 각1건 기록, 출력 복구18.44초·종료6.31초·영상3261프레임/DB3개ok. 전체2789 PASS/52 SKIP/1 FAIL(기존 I45 SQLite 잠금 재발). I49 FIXED_LOCAL·I37/원 I40/I45 잔여·운영 미배포. [근거](evidence/shadow_rf_fix_20261006.json) · [검증 범위](MODEL_INFERENCE_METRICS.md#shadow-rf-fix-v111).

v0.110: **RF 미호출 경로·모델 입력 계약 대조.** 동일 후보의 합성6호출/5입력 조건에서 shadow 낙상은 원 이벤트큐1·RF큐0(I49 신규 OPEN), confirm 경계는RF큐1이나 선택 모델은 출처 비호환으로 예측0(I37) 확인. 비교용 inline 후보12Pose 예측1·캐시 재사용, 기존 관련267 PASS/2 SKIP. 관측 누락 해결·정확도 합격 아님. 제품/운영/모델 선택 불변·P5.1 진행 중. [근거](evidence/rf_call_contract_20261006.json) · [분석](MODEL_INFERENCE_METRICS.md#rf-call-contract-v110).

v0.109: **출력 서버 재기동 후 자동 복구 검증.** v0.108 후보에서 출력25초 단절 뒤22.49초에 새 세대 추론·RTSP 송출 회복, 이후90초 처리·SIGTERM5.40초 종료. 전후 영상3400프레임·DB3개ok, 복구 후 이벤트31/외형27행 및 TCN/색상 반환 증가 확인. 시험 관찰기 중복 집계 보완·초기 EGL 구성 실패 보존. 제품/운영 불변·I40/I45 OPEN·P5.1 진행 중. [근거](evidence/output_recovery_20261006.json) · [범위](VIDEO_INFERENCE_CONTRACT.md#output-recovery-v109).

v0.108: **최신 소스 후보 이미지·격리 통합2조건 검증.** 소스206개 일치, 입력25초 단절 후8.18초 복구·SIGTERM9.60초 종료, 출력 단절 후 SIGTERM11.46초 종료. 영상4871프레임 디코드·DB6개ok·이벤트93/외형83행 증가 대조. 시간 단위 경고와 재시작 세대별 계측을 분리 확인했다. 기존 후보/운영 보존·I40/I45 OPEN·P5.1 진행 중. [근거](evidence/candidate_integration_20261006.json) · [범위](VIDEO_INFERENCE_CONTRACT.md#candidate-integration-v108).

v0.107: **I46 배포 구성 대조·로컬 보완.** 외형 미사용 경로와 RF 기본값 정리, 현행 EdgeX 검사와 과거 Direct 복귀 검사를 분리했다. 현행14 PASS·후보 마운트 PASS·관련68 PASS·전체2779 PASS·52 SKIP·0 FAIL. 모델2종 SHA 일치·운영 이미지/시각/설정/health 불변. I46 FIXED_LOCAL, 새 후보 이미지·실행 검증 잔여·운영 미배포. [근거](evidence/deployment_config_20261006.json) · [검사 범위](VIDEO_INFERENCE_CONTRACT.md#deployment-config-v107).

v0.106: **낙상 ID 연계 시험·DeepStream 전달 보완.** I47은262.1ms 지연으로 실패 재현 후 테스트 시계로 보완. 별도 I48은 bbox 이벤트 인자 누락을 실제 큐에서 재현·수정했다. 시간 경계10조건·큐/분리/cooldown5조건 포함 관련190 PASS/2 SKIP·전체2767 PASS·52 SKIP·0 FAIL. I47/I48 FIXED_LOCAL·운영 미배포, 원 I40/I45·I46 잔여. [근거](evidence/fall_reassociation_20261006.json) · [분석](MODEL_INFERENCE_METRICS.md#fall-reassociation-v106).

v0.105: **센서 중복 투영의 불필요한 쓰기 제거.** 완료/invalid 접수의 실제 쓰기 예약 충돌2 FAIL→2 PASS, 쓰기/커밋4조건 원본 보존·복구 후1건 저장 확인. 관련62 PASS/5 SKIP·전체2752 PASS·52 SKIP·0 FAIL. 원래2스레드 시험은 수정 전40회·전체 모두 통과하여 과거 실패 원인 미확정, I45/I47/I40 OPEN·운영 미배포. [근거](evidence/sensor_projection_lock_20261006.json) · [분석](VIDEO_INTAKE_CONTENTION.md#sensor-lock-v105).

v0.104: **I45 SSD DB 경합 구간 관측.** 짧은 쓰기16~22건과 겹친251~257ms BUSY 확인·대표 혼합 시험 단독/전체 각48건 저장·ACK 대조. 전체2744 PASS/52 SKIP/2 FAIL(센서 동시 투영 잠금·낙상 ID 연계), 개별 재확인2 PASS. 원 I45 소진/조회 실패 원인 미확정·I47 추가·제품 변경/운영 배포 없음. [근거](evidence/db_contention_trace_20261006.json) · [분석](VIDEO_INTAKE_CONTENTION.md#db-contention-v104).

v0.103: **인코더 큐·원 실패 시간 관계 대조.** 기존 실패는 SIGTERM보다 최소15.9초 먼저 시작한 것으로 추정·해당 신호 재진입이 최초 원인이라는 설명과 불일치. 수정 전 포함3조건 종료0·STREAMOFF12반환, 정지 전 입력버퍼3개 잔여도 정상 처리. 영상4807프레임/DB9개 정상·제품 소스 불변. 원 native I40 OPEN·운영 미배포·다음 I45. [근거](evidence/encoder_queues_20261006.json) · [분석](TRACKER_VALIDATION.md#encoder-queues-v103).

v0.102: **종료 신호 재진입 재현·로컬 수정.** 정리3지점 수정 전3 FAIL→신규8건 포함 관련196 PASS/2 SKIP. 실제 신호 주입2조건·주입 없는 출력 단절1조건 모두 종료0·중첩 깊이1, 영상5016프레임/DB9개 검증. 전체2745 PASS/52 SKIP/1 FAIL(I45), 원 native I40 OPEN·P5.1 IN_PROGRESS·운영 미배포. [근거](evidence/shutdown_signal_20261006.json) · [분석](TRACKER_VALIDATION.md#shutdown-signal-v102).

v0.101: **실제 AI 후처리·버퍼 소유권5조건 확인, 종료 재진입 관측.** CPU 영상3565개 모두 독립 소유·인코더/디코더 중지20요청 반환, SIGTERM 이후2.18~14.65초 종료. flush 제외 대조에서 동일 스레드 stop() 중첩1건 확인·기존 native 멈춤과 인과 미확정. 제품206파일 불변·운영 정상, I40 OPEN·P5.1 IN_PROGRESS. [근거](evidence/buffer_ownership_20261002.json) · [분석](TRACKER_VALIDATION.md#buffer-ownership-v101).

v0.100: **실녹화·디코더·미리보기 종료6조건 확인.** 약89~90초씩 처리·인코딩15950개, 종료39~59ms·인코더/디코더 중지24요청 모두 반환. 미리보기 CPU 매핑5347개 확인. I40 원 실패는 미재현이며 해결 판정하지 않는다. 제품206파일 불변·운영 정상. [근거](evidence/encoder_decode_20261002.json) · [분석](TRACKER_VALIDATION.md#encoder-decode-v100).

v0.99: **Ponytail 검토·인코더 최소 재현6조건 확인.** 공통 생성/종료 함수와 기존 요청 계측을 재사용, 합성 입력·RTSP·단절·NVMM·mux6조건 종료21~35ms/중지 요청 모두 반환. 실제 AI 통합의90초 실패 조건과 달라 I40 해결 근거 아님. 진단 성공 판정에 실제 게시·단절 순서 확인 추가. 제품206파일 불변·운영 정상, I40 OPEN·P5.1 IN_PROGRESS. [근거](evidence/encoder_minimal_20261002.json) · [검토/시험](TRACKER_VALIDATION.md#encoder-minimal-v099).

v0.98: **종료 대기를 인코더 입력 STREAMOFF로 특정·flush 제외안 미채택.** 격리10회 중 정상 종료8회·30초 초과2회(서로 다른 조건, 실패율 아님). 실패 스택/동일 시점 주소와 SDK 바이너리 대조로 NvVideoEncAbortBuffer→NvOsSemaphoreWait 확인. 요청 계측에서도 인코더 입력 STREAMOFF만 반환되지 않음. 제품 소스·SDK·운영 변경 없음, I40 OPEN·P5.1 IN_PROGRESS. [실행 근거](evidence/native_shutdown_20261002.json) · [분석](TRACKER_VALIDATION.md#native-shutdown-v098).

v0.97: **첫 프레임 지연 구간 확인·새 후보 통합 검증, 종료 실패 잔여.** GPU OSD 첫 처리10.87초→CPU OSD17.64ms, 등록→CPU10.97→0.11초. 새 고정 후보 단절 복구8.16초·CPU1450개 정확 대응/누락0·TCN18회(유효17/Pose 부족1), 구성 회귀85 PASS. 추가 관찰 종료 실패2회(일반30초/진단60초 초과), 전체 NULL→NVIDIA 버퍼 풀/드라이버 대기 native 확보·I40 OPEN. 운영 미배포·P5.1 IN_PROGRESS. [실행 근거](evidence/startup_delay_20261002.json) · [분석](MODEL_INFERENCE_METRICS.md#startup-delay-v097).

v0.96: **매칭 누락 원인별 계측 구현·격리 검증.** 총계 유지·카메라별 최근256개 사유 기록, 실제 누락24건=무대상23+만료1로 프레임 기록/Prometheus 일치. 관련245 PASS/2 SKIP·전체2737 PASS/52 SKIP·Ruff PASS. 첫 프레임10.34초 중 메타 완료→미리보기 분기 전10.29초로 범위를 좁혔으며 원인은 미확정. 영상1333프레임/DB3개 검증·운영 미반영, I32/P5.1 진행 중. [실행 근거](evidence/match_metrics_20261002.json) · [분석](MODEL_INFERENCE_METRICS.md#match-reason-metrics-v096).

v0.95: **매칭 누락 사유 재현·배포 순서 조정.** 격리2회 정상 종료·영상3122프레임 디코드/DB3개ok. 두 번째 누락12건은 빈 사람 메타11·첫 프레임 만료1(도착7.95초)로 분류. 과거13건의 원인 확정은 아니며 I32/I38 OPEN. RF 재생성 설정2개를 현재 운영값에 맞춰 명시·서비스 재시작/제품 소스 변경 없음. 구성 회귀63 PASS·분류10조건 PASS, 기존 배포 구성 검사3실패/외형 모델 경로 불일치는 I46 OPEN. 별도 Jetson 시험은 기능 완성 후로 연기. [실행 근거](evidence/match_reason_20261002.json) · [분석](MODEL_INFERENCE_METRICS.md#match-reasons-v095).

v0.94: **운영 환경 복구·설치 검증 보완.** 호스트 누락2패키지 설치(I44 FIXED), 호스트/컨테이너 SDK·필수 플러그인 각6항목 PASS. X11 권한 복구와 동일 이미지 AI 재시작 후 프레임 진행 재개. 새 health는 첫 프레임 없음/30초 정지에503이며 운영 반영됨. X11 재시도·SDK 사전/사후 검사 서비스도 설치·reload 확인. 187초·7표본에서 처리 카운터6942→12535, 드롭/이벤트 실패0·video_ready=true. 재부팅·새 장비·장시간/다중 카메라 미검증, I43 VERIFY·P5.1 IN_PROGRESS 유지. [실행 근거](evidence/environment_20261002.json) · [설치·검증 절차](../guides/JETSON_EDGEX_FIELD_CHECKLIST.md#1-1-호스트와-컨테이너-의존성-준비). 최종 전체 회귀2717 PASS/52 SKIP/1 FAIL(DB 동시 쓰기 경합), 해당 단독 재시험1 PASS. 실패 경로4파일은 작업 전과 동일하나 원인 미확정으로 I45 OPEN을 등록했다.

v0.93: [복귀 매칭·TCN·CPU 대조](MODEL_INFERENCE_METRICS.md#rollback-match-timing-v093). 보존243표본 분석: 누락13건 중 TCN 시작/진행 구간5·반환 후8, CPU 제한 증가 없는 구간9. 후보/복귀 코드4파일 해시 일치. 개별 프레임 사유는 미확정·I32/I38 OPEN. 새 GPU 시험·제품 변경·운영 배포 없음.

v0.92: [I07 후보→이전 구성 전환](VIDEO_INFERENCE_CONTRACT.md#transition-rollback-v092). 동일 격리 DB에서 후보 실행·제거→이전 이미지 복귀. 후보 신규 이벤트31건/외형28건을 포함한705517행 보존·중복 재접수 시 행/내용 변경0. 복귀 후 이벤트32건/외형28건 추가·영상3009프레임 디코드. 후보/복귀 종료6.37/3.49초·복귀 매칭 누락13·TCN Pose 부족 잔여. 운영 미배포·I07 OPEN.

v0.91: [I07 복구본·이전 이미지 격리 기동](VIDEO_INFERENCE_CONTRACT.md#restore-bundle-v091). 49,917파일 해시 대조·설정12파일 암호화 복원·이전 이미지 내보내기/재적재. 기존705,398행 보존·대기32건/외형28건 추가·SIGTERM2.59초 종료. 첫 기동 timeout·TCN timeout1·매칭 누락17·최대 영상 간격1.936초는 잔여. 후보→이전 구성의 연속 전환은 후속·운영 미배포·I07 OPEN.

v0.90: [I07 후보 전체 기동·복구 의존성](VIDEO_INFERENCE_CONTRACT.md#profile-start-v090). 캐시 연결 디렉터리 누락 I42 수정·종료 유예60초 명시·46 PASS. 격리180초 입력/추론/송출·DB 저장, SIGINT25.12초/SIGTERM4.86초 정상 종료. 누적 이벤트82건 대기·외형73건/DB 무결성 정상. 외부 의존성 약7.69GB는 별도 복구본 준비 잔여·운영 미배포·I07 OPEN.

v0.89: [I07 후보 프로필·영속 저장 검사](VIDEO_INFERENCE_CONTRACT.md#candidate-profile-v089). 고정 이미지·읽기 전용 모델·영속 DB·필수 비밀값을 연결, 구성 회귀44 PASS. 격리 컨테이너 재생성 후 합성 대기2건 보존/중복 방지, 이미지359파일·모델8개 해시 일치. 전체 AI 통합 기동/이전 구성 복구는 후속이며 운영 미배포·I07 OPEN이다.

v0.88: [I07 구성 차이·DB 복구](VIDEO_INFERENCE_CONTRACT.md#rollback-preparation-v088). 재전송 DB 백업 누락 I41 보완·5 PASS, 실제 SQLite8개 복원·1717566행/스키마/상태 동일. 현재 디스크351파일·모델8개 보존, 비밀값/시작 당시 메모리·전체 구성 복구는 미검증. 다음은 운영용 후보의 영속 DB·비밀값·마운트 프로필 확인이며 AI 재배포 없음·I07 OPEN이다.

v0.87: [일반 실행 매칭·TCN 대조](MODEL_INFERENCE_METRICS.md#match-tcn-v087). 기준180초·단절/복구 시험 정상 종료, CPU 영상1497개 전부 등록 메타와 대응·후처리327/정상 제한1170. TCN18회 반환(유효17·Pose 부족1), timeout0·재연결8.23초. 과거 I32/I38 원인은 미확정·I34 OPEN·운영 미배포. 다음은 I07 고정 후보·이전 구성의 차이표와 격리 복구 준비다.

v0.86: [CUDA 할당 경계·수명 검사](TRACKER_VALIDATION.md#cuda-bounds-v086). padding32·비동기 할당 수명 검사를 추가해 원 보존본/고정 후보 각60프레임·정상 종료·메모리 오류0을 확인했다. 원 CUDA700은 미재현·I34 OPEN. 검사 중 TCN timeout과 매칭 누락은 별도 보존, 제품 코드·운영 배포 변경 없음. 다음은 일반 실행의 I32 매칭 사유·I38 상태 대조, 이후 I07 복구 준비다.

v0.85: [RTSP 종료 재활성화 수정·후보 이미지 검증](TRACKER_VALIDATION.md#rtsp-shutdown-fix-v085). 출력 bin이 종료 중 다시 열리는 결함 재현·상태 잠금 보완, 관련36 PASS. 공식 RTSP 보완을 포함한 조합5조건 종료1.62~5.27초·복구6.36초, 영상6파일 디코드/원본 DTS 정상. 후보 이미지 고정·I40 FIXED_LOCAL, I34 CUDA700/I32/I07 잔여·운영 미배포.

v0.84: [출력 장애 종료 대기 분리](TRACKER_VALIDATION.md#output-shutdown-v084). 진단 없는 정상 종료6.25초·출력 서버만 단절하면30초 초과 재현. RTSP caps 대기 native 스택 확보·공식1.20.2 패치 격리 빌드. 수정본 일반 실행의 전체 NULL 대기가 남아 I40 OPEN·배포 보류. CUDA700 해결 근거와 구분.

v0.83: [종료 시간 초과 재현·순서 보완](TRACKER_VALIDATION.md#shutdown-recovery-v083). 인코더 버퍼 풀 회수 대기 native 스택 확보·RTSP 출력 우선 종료로 최소 수정. 실제 후보 정상/입력 단절 종료7.23/2.49초·46 PASS. I40 추가 회귀·I34/I32/I07 잔여, 문제 해결·검증 전 배포 보류.

v0.82: [종료 단계·운영 배포 대조](TRACKER_VALIDATION.md#shutdown-stages-v082). 종료 상태 전환7.47초/보조 회수0.34초 분리·추가2회 정상이나 최초30초 초과 미재현. native 스택 미확보·I40 OPEN. 운영AI09-17 이후 재배포 없음·새 계측 미노출, bind mount와 실행 코드 차이 명시.

v0.81: [현재 후보 모델 실행 대조](MODEL_INFERENCE_METRICS.md#model-state-v081). 격리90초×3회·모델 실행/무결과/미호출 구분. 얼굴 Haar 검출 실행/결과0, RF 미호출·Python 속성 Null 경로와 SGIE 구분. 종료30초 초과1회·재시험2회 정상이나 I40 OPEN. 영상3파일 디코드·PTS/DTS 대조 통과·운영 미반영.

v0.80: [CUDA 최초 조건 대조·GPU 덤프 준비](TRACKER_VALIDATION.md#cuda-comparison-v080). 원 보존본 비동기/동기 각120프레임 통과·실제 적재 영상 라이브러리4개 호스트 해시 일치. 예외 덤프 선택 기능·최초719 기록 보완/12 PASS·수동 덤프719는 원700과 구분. I34 OPEN·운영 미반영.

v0.79: [단절 후 녹화 시간 대조](TRACKER_VALIDATION.md#match-timing-v079). 같은 출력의55/90초 수신기를 동시 대조·2회 확인. 약72초의 복구 프레임이55초 제한을 넘어 짧은 파일 생성;90초 파일에는 복구 후 영상 포함. 4파일 디코드 정상·매칭 누락 재현0. 원 매칭/CUDA 원인 미확정·I32/I34/I07 OPEN·운영 미반영.

v0.78: [현재 후보 종료 SIGABRT 수정](TRACKER_VALIDATION.md#candidate-shutdown-v078). 보조 영상 쓰기 중 2초 대기 후 종료하는 결함 재현·native/Python 스택 확인. 작업 완료 대기·모델 자식 회수, 256 PASS/2 SKIP. 인코더 포함/제외·재연결 중 종료·실제 RTSP 재시험 완료. I39 FIXED_LOCAL·I34 OPEN·운영 미반영.

v0.77: [입력 감시·NVDEC/NVENC·네이티브 대조](TRACKER_VALIDATION.md#source-boundary-v077). 무수신 경고 순간에도 디코더/추론은 직전0.05초까지 진행·큐21개 관측. 검사 전용 재연결60초는40프레임 목표/메모리 오류0. 네이티브 RTSP 대조는 EOS 개입으로 원인 판정 제외·파일 경로 별도 확인. 9 PASS·I34 OPEN·운영 미반영.

v0.76: [CUDA 최초 오류 보존·RTSP 메모리 검사](TRACKER_VALIDATION.md#cuda-capture-v076). 17개 입출력 지점·최근4096기록 보존, 합성 오류/과거 로그 수집 확인·7 PASS. 시작3조건 CUDA700 미재현. 메모리 검사2회 시간초과를 보존, 검사 전용 자동 재연결 해제 후40프레임·최종 memcheck 오류0. I34 OPEN·운영 미반영.

v0.75: [GPU/VIC 비교·P5.1 종료 점검](VIDEO_INFERENCE_CONTRACT.md#p51-closeout-v075). 각120프레임×2회 반복 결과 일치, 장치 간 관절 최대81px/유효점 경계119개 차이로 VIC 전환 보류. GPU 후보359파일 고정·단절 후8.07초 복구. 10-01 종료 검토 목표·I34/I07 등 미해결로 DONE 확약 불가.

v0.74: [CUDA 시작 경로 분리](TRACKER_VALIDATION.md#cuda-startup-v074). 보존본2회/현재 후보2회·Primary VIC1회 시작/35초 관측 통과. GPU 후보120프레임 메모리 검사 오류0·출력5파일 디코드 정상. Primary 전처리와 후단 복사 설정 구분·I34 근본 원인 미확정·운영 미반영.

v0.73: [TCN 재사용 동시 부하600초](MODEL_INFERENCE_METRICS.md#tcn-loaded-v073). 녹화1채널·TCN47회 완료, 첫12.92초/후속1.40~3.13초. timeout·후처리 큐 폐기/실패·CUDA 서명0. Pose SGIE/RF·얼굴 추론·관제 ACK 미검증, 출력 간격/I34 원인 확인 잔여·운영 미반영.

v0.72: [TCN 전용 모델 재사용](MODEL_INFERENCE_METRICS.md#tcn-worker-v072). 선택형 자식 프로세스 재사용·오류/timeout 종료·새 요청 복구. Jetson 동일 영상 단발11.26~12.42초→준비 후1.16~1.60초, 결과 일치. 영상 교체/자식 강제 종료 복구·194개 고유 테스트 통과. 기본false·운영 미반영·I38 원timeout/장시간 및 I37/I32/I34/I07 잔여.

v0.71: [RF 표본 선택 기준 보존](MODEL_INFERENCE_METRICS.md#rf-sampling-contract-v071). 캡처에 고유 균등 표본 정책/실제 최대 개수 기록·학습48개 고정 제거. 미상/혼합 기준 거부·205 PASS, 라벨 도구 포함 통합2건 재확인. 원본 탐색 범위에서 복원 못함·운영 미반영. I37 점수/원본·I38/I32/I34/I07 잔여.

v0.70: [RF 수집 시간창 보존](MODEL_INFERENCE_METRICS.md#rf-window-v070). 학습 시 수집 시간창 무시·3초 고정 결함 수정. 누락/비정상/혼합 시간창 거부, 수집→학습→재로딩→추론 합성 통합 포함155 PASS. 기존 후보 원본5개는 기록 경로에 없어 학습 조건 검증 보류. 운영 미반영·I37/I38/I32/I34/I07 잔여.

v0.69: [RF 학습 출처 검사](MODEL_INFERENCE_METRICS.md#rf-source-v069). 다른 출처/메타데이터 없는 RF의 inline 판정 차단·기존 fail-open 정책/무필터 특징 수집 유지.174 PASS(회귀142+연동32)·실제 불일치 모델 예측0회/호환 후보1회 확인. 기존 RF는 새 후보 적용 시 사용 불가·모델 교체/운영 배포 없음. I37 세부 기준/I38/I32/I34/I07 잔여.

v0.68: [RF 중복 표본 제거·TCN 단계 계측](MODEL_INFERENCE_METRICS.md#fall-sampling-v068). 부족한 Pose를48개로 반복하던 문제 로컬 수정·116 PASS. 실CCTV600초 TCN22회 완료/timeout0·큐 폐기/후처리 실패/재시작/CUDA 서명0·외형DB361건. I37 나머지 특징 계약/I38 기존 timeout 원인/I32/I34/I07 잔여·운영 미반영.

v0.67: [단일 CCTV30분·낙상 전처리 점검](MODEL_INFERENCE_METRICS.md#fall-contract-v067). 기존 후보30분 큐 폐기/후처리 실패/재시작/CUDA 서명0·외형DB847건. TCN 입력640 명시 전달 로컬 수정·170 PASS. TCN timeout24건/I37 특징 계약/I32 매칭122건 잔여·I34 원인 미확정·운영 미반영.

v0.66: [후처리 큐 병목 완화](TRACKER_VALIDATION.md#v066--후처리-큐-병목-완화). GPU 버퍼 재사용·전용 스트림, 인물별 최대2Hz·미완료 중복 방지. 실CCTV180초 큐 폐기/후처리 실패0·218접수/완료·대기 평균46.6ms/P95 363.1ms. 308 PASS/2 SKIP. I36 FIXED_LOCAL·I34 원인 미확정·운영 미반영.

2026-09-29 개발 방식 보완: 변경한 코드 블록에 수정 이유·제약을 한글 주석으로 남긴다.
파일 정리는 기존 변경 기준선 확인 → 실행 코드/검증 자료/실험 산출물의 용도·참조 확인 → 작은 단위 정리 순으로 진행한다.
코드 리팩토링은 P5.1 남은 검증을 이어가면서 해당 모듈의 테스트 범위 안에서 수행한다.
운영 경로·Compose 마운트·문서 증거 링크가 연결된 파일은 참조 확인 후 이동하며, 현재는 이동·삭제하지 않았다.
위 개발 방식 보완 당시에는 기능 변경이 없었다. v0.66 후처리 큐 보완과 검증 결과를 아래 작업판에 반영한다.

| 항목 | 현재 값 |
|---|---|
| 프로젝트 시작 | 2025년 11월 1주차 — 사용자 제공 |
| 목표 종료 | 2026-12-31 — 사용자 희망, 현장 POC·보완 포함 |
| 계획 버전 | 0.138, 2026-10-08 — P6.2 배치 후보 낙상 판정 대조 |
| 현재 개발 단계 | P0.1/P0.3/P1.1~P1.4/P2.1~P2.3 완료. P0.2/P2.4/P3.6 외부 조건 대기 |
| 진행 중 WBS | P5.1 IN_PROGRESS·I43 VERIFY. 현재 장비 재부팅 자동 시작·영상 복구 통과; I63 운영 입력 오류 해결, 종단 지연·장시간/다중은 잔여. P5.2/P5.3 VERIFY·P6.2 PLANNED 유지 |
| 다음 작업 | 처리 여유 확보·미사용80영상·일상 착석/눕기 대조·검출 연속성 → 배치 지원2채널 → 운영 준비. P3 추가 기능 후순위 유지. |
| 실제 착수 / 다음 목표 구간 | P5.1 2026-09-22 착수 / 10-02 완료 목표 미달. 10-06~10-08 종료·DB 결함 수정 및 후보 검증 목표, 필수 조건 충족 전 IN_PROGRESS 유지 |
| 하루 가용시간 | 사용자 확인: 이번 주10-12~10-16 월~금6시간·총30시간. 실제 작업·장비 대기는 별도 차감 |
| 현장 POC 목표 구간 | 2026-11-30~12-11, 현장팀 확정 전 |
| 일정 완충 | 2026-12-14~12-31 |
| 장비 | 현재 연결 가능한 CCTV1대, 온습도·기울기·전광판·스피커 보유. 사이렌 없음·외부 관제 미확정 |
| WBS 상태 집계 | DONE 9 / IN_PROGRESS 1 / READY 0 / VERIFY 7 / BLOCKED 3 / PLANNED 13 — 9/33(작업 수 기준 27.3%) |
| 기술 구현 진척률 | 공식 비율 미산정. 09-30 대화의 POC 제품 완성도 약50%는 잠정 판단이며 공수/합격률 실측 아님. 기능 구현·통합·현장 검증을 구분해 보고. [기존 성과](STATUS.md)와 WBS 수 구분 |

## 이번 실행 단위 종료 — 10-15 P5.7 행동 라벨·시간축 대조

- 범위: 고정38후보의 XML SHA 대조·행동 구간551개 추출, 사건 헤더와 접촉 후보 경계 차이, 차이가 큰/프레임 경계 사례4개 영상의 원본 SHA·전체 packet PTS 및 경계 표본 확인.
- 발견: 접촉 후보379·위협133·쓰러짐39구간. 서로 겹칠 수 있는 인물별 라벨 구간이며 독립 사건551건이 아니다. 헤더→첫 접촉 차이1초 초과7개, 접촉이 헤더보다1초 넘게 먼저인4개를 합쳐11개 우선 검수. 프레임0/1 시작 번호 미확정으로 명목30FPS 두 후보 범위를 기록.
- 미디어:4개/36,987패킷의 PTS 간격1001/30000초·시간 누락/중첩0. 전체 영상 프레임 디코딩 검증이 아니며,4개 결과를38개 전체로 확대하지 않는다. 경계32표본 생성 중20장 시각 검토.
- 수정: 기존 `read_label`에서 참여자·행동명·원본 프레임 범위를 보존하고 접촉 후보/위협/쓰러짐/미매핑을 구분, 사건 헤더와 차이를 반환. 원본 헤더를 덮어쓰거나 미라벨 구간을 정상으로 생성하지 않음. 학습/채점 준비 상태는false로 기록하며 실제 학습 경로 연결은 없음.
- 검증:신규5+기존18=23 PASS·Ruff PASS. 첫 전체 실행의 기존 FFmpeg fixture 생성30초 timeout1건은 fixture/timeout 변경 없이 재실행 통과. 원본4영상 SHA·38XML SHA·기존 후보 manifest SHA 대조.
- 영향/상태: 오프라인 검사기/시험·근거/계획 문서만 변경. 새 의존성·모델/운영 변경·학습/GPU/AI중단0.1080p/0.5 유지. 최종 정답/독립 평가셋 확정0·P5.7 IN_PROGRESS.
- 다음:11개 우선 경계의 사건 시작/종료·참여자 전구간 검수와 나머지27개 정답 승인, 정상/유사 자료·배우/세션 보강 후 독립 목록 고정. [근거](evidence/fight_annotation_review_20261015.json)

## 이번 실행 단위 종료 — 10-15 P5.7 다운로드 복구·평가 후보 고정

- 원인/조치: API502 본문은 데이터셋171 승인 만료. 사용자 재승인 후 같은 키/파일200/TAR 수신. 키 비저장·I66 RESOLVED.
- 확보: 실외49753 ZIP30,793,386,153bytes, 전체 CRC·고유 목록·SHA 확인. 영상41/XML41. 완료 ZIP 뒤 TAR 항목 순서 오류는 상세 원인 미확정이나, 검증된 ZIP 재다운로드는 생략했다.
- 제외: 실내49850 첫 표본은 녹색 크로마키라 제외·부분9.08GB 상태에서 보류. 실외 MP4 손상1·사건 시각 라벨 오류2 격리; 원본/라벨 임의 수정0.
- 검사: 영상41·XML41 해시, 유효 XML39, 미디어 규격/3표본 대조38. 정확 중복0·파일명11그룹·시각 유사3쌍. 후보38개의114표본 화면에서 실제 거리/골목/지하통로 확인; 전구간 정답 검수 완료로 세지 않는다.
- 보완: 30/29.97FPS 차이의 프레임 번호를 직접 비교하던 검사기 오분류를 수정했다. 회귀1 FAIL 재현→전체18 PASS. 실행 중 구버전 검사 결과는 보존하고 저장 probe/PNG로 최신 공통 함수를 재적용해7개를 PTS 확인 필요로 재분류했다.
- 산출물: [후보 manifest](evidence/fight_candidate_pool_20261015.json)에38후보/3격리·영상/라벨 SHA·사건 시각·중복 후보를 고정. **최종 독립 평가셋은 미확정**이고 모델 학습용 분할/연결은 하지 않았다.
- 부족: 사용자 별도 자료 없음. 독립 정상/유사 행동100그룹·정상2시간, 일방 폭행 포함 양성100그룹 다양성, 배우/세션 연계, PTS/사건 경계 검수가 필요하다. 싸움 전후 구간을 독립 정상 자료로 대체하지 않는다.
- 검증/영향:18 PASS·Ruff PASS; 운영/모델/설정6파일 SHA 불변, 새 의존성·학습·GPU·AI중단0.1080p/0.5 유지. 상세 생성물 검증은 [근거](evidence/fight_selection_20261015.json)를 따른다.
- 다음: 자료 보강·후보 검수→독립 목표 충족/목록 확정→TCN 학습·1080p GPU 비교. **P5.7 IN_PROGRESS·9/37 DONE(24.3%)** 유지.

## 이번 실행 단위 종료 — 10-15 P5.6 3종 사건·평가·출력 계약

- 질문: 기존 영상 이벤트/영속 저장/관제 JSON을 유지하면서 싸움·월담·쓰러짐의 입력·판정·평가 경계를 정의할 수 있는가?
- 범위: 기존 관측 계약에 사건/시간창/사람/세션·평가 단위 추가, 합성3종 JSON과 실제 로컬 저장/전달 회귀. 신규 모델/운영 경로 활성화·실물 출력은 포함하지 않는다.
- 기준: ①3종 정의/정상·유사 상황/미관측 처리 ②기존 정규화→영속 저장→관제 메시지에서 ID/시각/메타 보존 및 중복/충돌/재시작 ③WBS/사내 진행판과 미확정 외부 조건 갱신.
- 한도: 한 번의 로컬 계약/회귀 단위.1080p/0.5 유지, GPU 사용·AI 중단0. 외부 인증 매칭/SA·관제 수용은 P7.4/P0.2 확인 항목으로 분리.
- 결과: 합성3종27건과 기존 경로를 합쳐186 PASS. 로컬 SQLite→관제 직렬화/수신 함수 대조이며 외부 네트워크·실제 모델 시험이 아니다.
- 영향: 운영 경로9파일 SHA 불변, 새 의존성/DB 스키마/실물 출력0. 변경은 계약·시험·WBS/정적 진행판이다.
- 상태/다음: P5.6 VERIFY. 현장 라벨 지침/정답창 합의·실제 생산자 대조가 남는다. 신규 모델/P5.7·P5.8, 공식 평가/SA/P7.4와 외부 수신/P6.1을 구분한다. 다음 단위는 P5.7의 데이터·모델/라이선스 후보 및 평가셋 범위 고정이다.

## 이번 실행 단위 종료 — 10-15 P5.2 엔진 시험·사양서 반영

- 질문: 같은1080p/0.5/960 모델에서 L3 엔진으로 추론15회/초 여유를 확보할 수 있는가?
- 고정: 동일ONNX/FP16·제품 판정부·점수3/지속2초. 빌드만4CPU/16GB·720초로 제한.
- 결과: 복구 제어5 PASS; L0 GPU 단독 평균130.686ms; L3 생성720초 시간 초과로 엔진 없음. 전후 비교·새 영상 GPU 실행0으로 성능 개선 미입증.
- 복구: 같은AI/이미지 healthy·30초29.95FPS/추론14.98회·재시작0·비대상4개 불변. 점검착수→재기동735.13초로15분 한도 내.
- 운영 반영: 제품/운영 설정 변경0. P5.2 VERIFY/I56 OPEN. 같은 빌드 반복은 중단하고 별도 빌드 자원/프로파일 근거를 재개 조건으로 둔다.
- 사용자 추가 사양서/인증 미정 답변을 반영해4행 추가. DONE9/37·추가 공수 미산정. 다음 단위 P5.6 3종 사건·데이터/평가·출력 계약.

[근거](evidence/ai_spec_1080_standard_20261015.json) · [사양서 대조](POC_SCOPE.md#10-15-ai-모델링-사양서-반영)

## 이전 실행 단위 — 10-12 I63 운영 반영·실시간 입력 검증 종료

이번 질문은 운영의 큰 추적 ID 입력 오류를 원값/기존 데이터 보존 아래 해소할 수 있는지였다. 기존 이미지에 제품4파일·스트림 타입만 바꾸고, 60분 계획 한도 아래 변경 범위/복귀 준비·AI/영상/실제 입력·DB/관제/비대상 유지의 세 기준을 확인했다. 전환20.62초·실시간 신규153건/예외0·3분 영상29.96FPS·DB 대조로 운영 반영 단위를 종료한다. 백업 복사 지연과 관찰기 인증/환경 순서 가정 수정은 근거에 보존했다. 로컬·배포 회귀는 각각195/61 PASS이며 전체 장기 운전 합격과 구분한다. 다음은 P3.3 상시 카메라→장치 대상 매핑과 규칙 이벤트 ID 전달·중복 실행 결과의 미완료 범위를 확인한다. 센서·스피커 실물은 현장 접근/가동 가능 시 재개하며 선행 P3.1/P3.2 완료로 세지 않는다.

## 이전 실행 계획 — 10-08(목)까지 안정화·결과 정리

10-06 실행 결과: I40 종료 신호 재진입 수정·격리3조건 검증 단위를 마쳤다. 원 native 멈춤은 미해결로 보존하고 다음은 수요일 계획인 I45 DB 경합 재현·수정이다. 아래 일별 배정은 유지한다.

화요일 I40 재진입의 결정적 재현과 최소 수정, 수요일 I45 DB 동시 쓰기 실패의
재현·수정, 목요일 검증 후보의 단일 카메라 통합과 결과 정리 순서다.
새 단서 없는 조사 반복을 중단하고 결함 대응 여유2시간·결과 정리1시간을 확보한다.
미해결 조건은 그대로 남기며 P5.1 전체 완료·운영 배포로 표시하지 않는다.
상세 배정과 완료 근거는 [이번 주 WBS](WBS.md#이번-주-계획--10-06화10-08목)를 따른다.

### 이전10-02 완료 목표와 당시 가정

10-01 v0.86: I40 로컬 수정·회귀 완료 → 강화 CUDA 검사2회 완료·원700 미재현 → 일반 실행의 I32/I38 모델 입력/출력 정합 대조. 구별 조건 없이 같은 CUDA 검사를 반복하지 않는다.
10-02: 발견 결함 보완·최종 통합 확인, 필수 문제 해결 시 고정 후보/복구/운영 확인 후 종료 판정.
가장 큰 일정 변수는 I34 CUDA700이며 해결 시간은 아직 산정할 수 없다.
이전4~7시간은 CUDA 해결·운영 적용 대기 등을 제외한 검토 추정이었다. 전체 잔여 공수로 사용하지 않는다.
[최신 잔여 작업·시간 가정](WBS.md#p51-완료-목표-재확인--10-02금)을 따른다.

### 09-30의 6시간 배정과 당시 결과

2026-09-30: 시험 이력이 늘어나 다음 행동이 묻히는 문제를 보완했다.
[WBS의 다음 작업표](WBS.md#next-session-20260930)를 우선 사용한다.
현재 후보/기존 근거 정리30분 → NVENC·재연결/종료 대조 최대2시간 → 남은 단일 입력 통합 확인2시간30분
→ 통과/실패/미검증 및 다음 행동 판정1시간. 결함이 재현되면 통합 확인 배정을 최소 수정·회귀에 사용한다.
원인 단서가 늘지 않으면 같은 시험을 반복하지 않고 재현 자료·다음 가설을 정리한다.
6시간 내 CUDA 해결이나 P5.1 DONE을 약속한 계획이 아니다. I34/I07 및 기존 종료 기준·운영 반영 보류를 유지한다.
v0.78 실행 결과: 후보359파일·모델8개 고정, 종료 SIGABRT 재현·두 코드 파일 수정, 256 PASS/2 SKIP.
수정 후보의 인코더 포함/제외·재연결 경고 중 종료 및 RTSP/외형DB 확인. 전체 모델/관제/운영 합격은 아니며 I32/I34/I07 잔여.

## 진행 실행 카드 — P5.1 / 단일 영상 입력·추론 계약/계측

- [x] v0.100 녹화·NVDEC·mux·미리보기6조건 종료 검증:39~59ms·중지24요청 반환. [근거](TRACKER_VALIDATION.md#encoder-decode-v100)
- [x] v0.101 후처리 분리·CPU 소유권5조건:3565개 독립 소유·중지20요청 반환, 종료 재진입1건 관측. [근거](TRACKER_VALIDATION.md#buffer-ownership-v101)
- [ ] I40 SIGTERM 중첩 stop()의 자원 수명 영향 재현·검증. native 인코더 멈춤과의 인과는 미확정이다.

- [x] v0.93 보존243표본 시간축 대조: 누락13건 중 TCN 반환 후8·CPU 제한 증가 없는 구간9, 후보/복귀 코드4파일 동일. 원인 미확정·제품/운영 변경 없음. [근거](MODEL_INFERENCE_METRICS.md#rollback-match-timing-v093)
- [x] v0.96~0.97 프레임별 매칭 사유 계측·CPU OSD 후보 대조 완료. 과거 누락 원인과 운영 반영은 별도 잔여. [근거](MODEL_INFERENCE_METRICS.md#startup-delay-v097)

- [x] v0.86 CUDA padding32·stream-ordered 수명 검사: 원 보존본/고정 후보 각60프레임·종료0·오류0. 첫 입력 준비 실패는 제외·보존.
- [ ] I34 원 CUDA700 원인 미확정 유지. 일반 실행의 I32 누락 사유와 I38 TCN 상태를 먼저 대조한다. 검사 중 timeout1/4회·매칭 누락3/2회를 정상 서비스 합격으로 처리하지 않는다.

- [x] v0.81 같은 후보359파일 모델 실행 대조: 얼굴/색상/SGIE/TCN과 RF 미호출 구분·영상3파일 검증.
- [x] I40 추가 회귀 실행: 일반 정상 종료 통과·출력 서버 단절 실패/native 대기 확보·공식 패치 대조.
- [x] v0.85 당시 I40 로컬 보완(현재는 v0.97 종료 실패로 OPEN): 출력 상태 잠금과 공식 RTSP 보완을 함께 적용한 후보의 일반 실행 5조건 통과·회귀 36 PASS·고정 이미지 자체 재검증. [근거](TRACKER_VALIDATION.md#rtsp-shutdown-fix-v085)
- [ ] I07 운영 반영: 검증한 소스·플러그인 조합을 유지하고 실행 설정·복구를 확인한다. Python 수정만 적용한 원플러그인 조합은 실패했으며 운영에는 아직 배포하지 않았다.

- [x] v0.80 원 실패/현재 차이 대조·비동기/동기 각120프레임·실제 라이브러리4개 대조. GPU 덤프 선택 수집/최초719 기록 보완·12 PASS.
- [ ] 원 CUDA700의 GPU 커널/예외 위치는 미확보. 수동 덤프의719·활성 커널 없음은 원인 해결 근거가 아니다.
- [ ] DLA2코어 인식은 확인·실제 모델 이관/성능 평가는 P6.2 후속 후보. P5.1 완료를 대체하지 않는다.

- [x] v0.78 I39 종료 SIGABRT 보완·현재 후보359파일 중2파일 변경. 단위256 PASS/2 SKIP·격리 재시험, 운영 미반영.
- [x] v0.79 짧은 녹화의 시간 대응 확인: 동일 출력55/90초 동시 수신×2회. 복구 PTS 약72초가55초 제한을 넘으며90초 파일에는 복구 영상 포함·4파일 디코드 정상.
- [ ] I32 원 매칭 누락1건은 계측한2회에서 미재현. 카운터 억제/추론 코드 변경 없이 원인 미확정 유지. 지연·단절 중 무영상·모델별 미검증은 별도 잔여.

- [x] v0.77 입력/디코더/인코더 경계 기록·9 PASS. 경고와 처리 진행 공존·검사 전용60초 대조. 네이티브 실패도 보존.
- [x] v0.76 최초 오류·직전4096기록 수집 도구/7 PASS·시작3조건·RTSP memcheck. 원인 해결과 구분.
- [ ] I34 원 장애 조건 차이 확인·최초 잘못된 GPU 접근 규명.
- [x] v0.75 GPU/VIC 각120프레임×2 대조·GPU 유지. 후보359파일 해시 일치·현재 후보25초 단절 후8.07초 복구.
- [ ] [종료 판정표](VIDEO_INFERENCE_CONTRACT.md#p51-closeout-v075)의 모델별 상태/품질·출력 정합·I34/I07 잔여 확인. 10-01 검토 목표이며 완료 확약 아님.
- [x] v0.74 보존본/현재 후보 반복 시작4회·Primary VIC1회·GPU120프레임 메모리 검사. CUDA 미재현, 근본 원인/우회 정확도 미확정.
- [x] v0.73 녹화1채널/선택 모델600초·TCN47회 완료, timeout/큐 폐기/실패/CUDA 서명0. RF·얼굴·관제·장기 안정성 합격과 구분.
- [x] v0.72 TCN 모델 재사용 옵션·단일 녹화 반복 시간 약89% 감소·영상 교체/강제 종료 복구. 194개 고유 테스트, 기본false·운영 미반영.
- [x] v0.71 RF 캡처/학습 표본 계약 보존·205 PASS, 라벨 포함 통합2건 재확인. 원본 탐색 범위/미확인 경로 기록.
- [x] v0.70 RF 학습 시간창 검증/보존·155 PASS. 실제 수집→학습→재로딩→추론 연결은 합성 Pose로 확인.
- [x] v0.69 RF 모델 학습 출처 확인·불일치 예측 차단·142 PASS. 기존 경보 fallback/무필터 학습 특징 수집 유지.
- [ ] 현재 영상 추출 RF는 새 inline 후보에서 사용 불가. 호환 후보의 세부 특징·표본/시간·라벨 검증 후 선택, 운영 미반영.

- [x] v0.68 RF 부족 표본 반복 제거·116 PASS·실제 RF 합성 입력 호환성 확인. 실CCTV600초 TCN22회 완료/timeout0·외형DB361건.
- [ ] I37 관절/점수/시간 기준 및 누락 관측 분모 일치. I38 이전 timeout24건 원인 미확정, 이번 미재현을 해결 판정으로 사용하지 않음.

- [x] v0.67 기존 후보 단일 CCTV30분 관측·큐 폐기/실패0·DB847건 무결성 확인. TCN 입력640 전달 수정·170 PASS.
- [ ] I37 RF 특징/시간창과 I38 TCN timeout(30분24건), I32 매칭 누락122건 원인 분리. CUDA700 원인 확인과 운영 적용도 잔여.

- [x] [입력·추론 계약](VIDEO_INFERENCE_CONTRACT.md): 실행/디스크 구성, 인물·시간창, 계측 위치와 I07/I24 확인.
- [x] [GIE 출력 메타 계측](MODEL_INFERENCE_METRICS.md): 카메라/모델별 tensor·분류 결과·unknown 구분, 217 PASS / 5 SKIP.
- [x] [I24 인물별 입력·캐시 분리](POSE_TRACK_ISOLATION.md): 신규 20개 포함 291 PASS / 5 SKIP, I24 FIXED_LOCAL.
- [x] [inline RF 실행/캐시 계측](MODEL_INFERENCE_METRICS.md#v032--inline-rf-실제-호출캐시-계측): 신규 6개 포함 183 PASS / 5 SKIP.
- [x] [TCN 보조 프로세스 계측](MODEL_INFERENCE_METRICS.md): 실행/실패/timeout/시간·출력 해석 구분, 190 PASS / 5 SKIP.
- [x] 로컬 GI 접근 복구·기존 SKIP 5개 실행 완료. 인접 회귀 148 PASS / 2 SKIP(미설치 전용).
- [x] Copilot 색상/의상 계측·특징 캐시 검토, TCN 최소 구간 보호·명시적 실행 수 보완. 284 PASS / 2 SKIP.
- [x] I20 ERROR/EOS 식별별 계측·재시작 성공/실패 판정·Prometheus 연결, 134 PASS / 2 SKIP.
- [x] Pose 수치/shape/크기 오류를 인물별 제외하고 정상 인물 처리를 유지, 신규 19개 포함 197 PASS / 2 SKIP. I25 FIXED_LOCAL.
- [x] 현재 소스 321개 해시·보존본 및 운영 적용/복구·단절 시험 절차 준비.
- [x] 보존본의 별도 경로 복원·격리 실제 영상 2회 실행, Primary 190/215프레임 및 225 PASS / 2 SKIP. 전체 앱 복구 합격과 구분.
- [x] 실제 CLI/Pose 후보 2입력 격리 단절 시험: 선택 재연결 15초에서 약 14.9초 후 재개·정상 입력 진행, 전체 재시작 0.
- [x] native reset 신호 처리·Pose 세대/기록·추적/판정 캐시 초기화, 격리 2채널 재시험·258 PASS/2 SKIP.
- [x] 얼굴·의상 비동기 이전 세대 반영 차단: 대기/얼굴 추론/의상 추론 중 reset, 다른 카메라·새 작업 유지. 신규 9개 포함 211 PASS/2 SKIP.
- [x] 프레임 출처 점검·다른 카메라 fallback 제거·native 식별/PTS 보존, 단일 입력 65샘플·172 PASS/2 SKIP. 운영 모델 지표 미노출 재확인.
- [x] I27 동일 프레임 결합·reset 전 샘플 제외: native 토큰과 세대, 후처리 128건 식별/영상 해시 일치. 235 PASS/2 SKIP, FIXED_LOCAL.
- [x] 단일 입력 모델별 지표 대조: SGIE 입력 누락과 tracker 표시 보완(I29), 동일 해상도에서 의상/헬멧 각 266프레임 출력 관측. 201 PASS/2 SKIP.
- [x] I30 mux 좌표·ROI 경계 보정: 신규 17개 포함 230 PASS/2 SKIP. 4K→1080p·4:3 padding 격리 변환 오류 0. FIXED_LOCAL, 운영 미반영.
- [x] [v0.46 추적·입력 대조](TRACKER_VALIDATION.md): 패킷 폐기 해제 시 표본 개선, 지연 위험 분리. NvDCF 첫 실패/재시험 성공 보존, IOU 유지. 172 PASS/2 SKIP.
- [x] [I31 추적 ID 저장/조회](APPEARANCE_TRACK_ID.md): uint64 정확한 문자열 저장·API 응답, 기존 DB 호환·실패 후 재시도. 67 PASS·실영상 13건/대형 ID 3종 별도 대조.
- [x] [v0.48 입력 전송 대조](TRACKER_VALIDATION.md#v048--시험-rtsp-전송-손실-분리): 격리 6회, 시험 큐 확대 2회에서 폐기 경고 0·영상 표본 개선. 초기 지연·실CCTV는 잔여.
- [x] [v0.49 반복 시작·단절/복구](TRACKER_VALIDATION.md#v049--반복-시작과-단절복구): 송신 25초 중단 후 2회 약 9.3초에 복구. 371건 영상/식별자 일치·새 세대 195건 관측·전체 재시작 0.
- [x] [v0.50 실CCTV 수집 영상](TRACKER_VALIDATION.md#v050--실cctv-수집-영상과-적용-준비): 후처리 183건 일치·후보 357파일 보존. 상대 적체 +2.684초/약 20초 관측, 전신 시험 미검증.
- [x] [v0.51 관측 부하·후보 복원](TRACKER_VALIDATION.md#v051--관측-부하-대조와-후보-복원-실행): 357파일 복원 실행·178건 일치, 가벼운 관측에서 적체 감소. CPU 상한 확대 채택 안 함.
- [x] 운영 환경 키 134개·설정 4개 대조, RC1 소스/설정 357개·모델 8개 보존·해시 확인. 운영 Pose 엔진/얼굴/TCN/송출 조합의 통합 시험은 잔여.
- [x] RC1 기능 통합 격리 2회 실행, GIE/색상/TCN/얼굴 호출·영상 수신·DB 저장 근거 확보. 전체 합격 아님: I33 출력 시간 헤더 오류, RF 실호출/TCN 자세 부족 잔여.
- [x] v0.54 당시 I33 제한된 입력 검증: mux0/1→인코더의 잘못된 시간 헤더 원인 확인. 출력 videorate 적용·정상 헤더·수신386프레임/20.210초·디코드 경고0. 158 PASS/2 SKIP, 운영 미반영.
- [x] v0.55 RF 명시적 부품 호출1회(status=ok), TCN 자연 near-miss/주기 경로 유효 결과3건 확인. 모델 정확도·자연 RF 경보 호출은 미검증. [근거](MODEL_INFERENCE_METRICS.md#v055--rf·tcn-실제-호출-검증).
- [x] v0.56 원인 분리: 출력 수정 전/출력 없는 경로에도 초기 멈춤 확인. 버퍼 복사·풀 확대·TCN 제외·파일 출력·지연 패킷 유지 후보는 확정 해결책으로 채택하지 않음. [근거](TRACKER_VALIDATION.md#v056--초기-정지-원인-분리와-판정-정정).
- [x] v0.57 GPU OSD의 PTX JIT 정지 확인·CPU 그리기 선택 설정 추가(기본 유지). 15/29.97fps 후보 검증·167 PASS/2 SKIP. [근거](TRACKER_VALIDATION.md#v057--osd-초기-jit-정지와-cpu-우회-검증).
- [x] v0.58 CPU OSD 후보3회 단절/새 컨테이너 재시작 검증. VUI 기록 보완·6파일 정상 시간 헤더/디코드·167 PASS/2 SKIP. I33 FIXED_LOCAL. [근거](TRACKER_VALIDATION.md#v058--cpu-osd-단절-복구와-vui-보완).
- [ ] I20: 다른 입력 장애·실CCTV/장기 부하·기존 외부 클라이언트 연결 유지·운영 검증은 잔여. P5.1 종료 범위와 P6.3 후속을 구분한다.
- [x] v0.66 I36 후처리 큐 포화 로컬 보완: 실CCTV180초218접수/완료·큐 폐기/실패0·308 PASS/2 SKIP. 최대2Hz 사용자 합의·미완료 중복 방지, 운영 미반영.
- [x] v0.65 I35 시작·종료 대기 수정·실제 CLI CUDA 메모리 검사30프레임/오류0·RTSP 게시/정상 종료. 182 PASS/2 SKIP. I34 OPEN 유지.
- [x] v0.64 RC4 실CCTV600/180초·CUDA 미재현. Primary/최소 경로 메모리 검사 근거 확보, 큐 폐기1535건은 I32 잔여. 최초 원인 미확정.
- [x] v0.63 RC3 600초/RC4 GPU·VIC 대조4회. 치명적 재사용 차단·합성 bus 오류 종료1·255 PASS/2 SKIP. 최초 CUDA 원인 미확정.
- [x] v0.62 I34 GPU MMU fault 확인·VIC 복사 설정 추가. 격리3회/복구7.876초·4파일 디코드 오류0·248 PASS/2 SKIP. 장기/운영 검증 잔여.
- [x] v0.61 격리4회·TCN 단독 원인 배제·외형 평균92ms 관측. 후처리 지표6개 추가·실제 폐기5건 노출·213 PASS/2 SKIP. 큐/시작 오류 해결과 구분.
- [x] v0.60 장구간 재실행330초·수신8194프레임·디코드 오류0. 첫 CUDA 실패(I34)와 후처리 큐 폐기22건 보존, 운영 적용 보류.
- [x] v0.59 RC2 후처리327건 식별자/해시·native/preview11쌍 원본PTS 일치, 첫/후반2쌍 장면/박스 대응 육안 확인. 소스357개·모델8개 보존, DB 복사본485568건 보존·큰ID3종 검증.
- [ ] I32: 가벼운29.97fps 관측의 상대 적체+0.638초/약20초 지속 여부, 절대 지연·전신·운영 확인은 잔여. I28 batch2는 P6.2, I31 저장/조회는 FIXED_LOCAL.
- [ ] P5.1 종료 점검: 프레임·PTS·후처리 영상 대응, 실제 모델 완료 지표, 단일 입력 품질/단절의 남은 계약 확인. 아래 범위 분리 기준 적용.
- [ ] 변경 파일·복구본·재시작 범위를 준비하고 허용된 운영 점검에서 활성 코드와 지표를 확인. I07 OPEN.
- [ ] 실제 다인 영상의 추적 ID 연속성·오탐/미탐 영향과 P5.1 완료 기준 판정.

[사내 진행판 v0.82](http://192.168.2.141:18081/)과 [게시 근거](ONLINE_PROGRESS.md)를 함께 갱신한다.
P2.3은 [내부 완료 판정](MONITORING_SERVICE.md)으로 DONE이다. P2.4는
[혼합 적체·재시작 시험](MONITORING_BACKLOG_RESTART.md)을 보존하고 실제 부하·보관/지연 기준 대기로 BLOCKED다.
P1.3도 [계약](ACTION_POLICY_CONTRACT.md)을 완료했으며 I23 구현 수정은 후속 P3 범위다.
아래 과거 카드·이력의 당시 미완료 표시는 해당 시점의 기록이고 현재 상태는 이 작업판과 WBS를 따른다.

### P5.1 종료 점검과 후속 범위

- I27 로컬 완료: 동일 프레임 토큰·세대·camera/frame/source PTS 결합과 누락/재연결 이전 샘플 제외를 검증했다. 운영 반영·모델 품질 합격과 구분한다.
- 실제 활성 모델별 완료/실패/시간 지표와 후보 실행 증거를 대조한다. 운영 반영 확인은 I07로 남기고 검증 버전을 명시한다.
- 단일 입력 단절·품질 부족의 정의된 경계를 점검한 후 P5.1 완료 여부를 판정한다. 테스트 개수만으로 DONE으로 옮기지 않는다.
- 모델별 정확도·고정 평가셋·임계값은 P5.2~P5.5, 전체 AI 1→2→4채널 부하는 P6.2, 지속 운전·느린 DB/저장 중 복구 지연은 P6.3에서 검증한다. 관련 I20/D07 제한은 유지한다.
- 새 개선 요청은 관련 후속 WBS로 배정한다. 현재 2~3D 예상 공수를 잔여 공수로 해석하지 않으며 종료 점검 결과로 남은 범위를 재산정한다.

### 다중 카메라·객체추적·장비 연동 검증 순서 — 09-28 확인

- **지금 P5.1**: 단일 입력 프레임/시각/추적 ID 대응, 재연결 세대 격리, 운영 기능 조합의 실행·저장·송출. 단일 입력 문제를 다중 시험까지 미루지 않는다.
- **객체추적 후속**: P5.2~P5.5 고정 평가에서 다인·가림·재등장·ID 변경이 모델 판정에 미치는 영향을 확인한다. P6.2에서 카메라별 ID 구분·입력/캐시 혼합과 부하 영향을 확인한다. 카메라 간 동일인 ReID는 현재 확정 범위에 포함하지 않는다.
- **장비 P3/P4**: P3.1~3.3 우선순위·장치 격리/결과, P3.4 전광판·P3.5 스피커·P3.6 사이렌(장비 대기), P4.1~4.3 센서/TLV·실물→장치→관제. P6.1에서 영상·센서 동시 이벤트를 시험한다.
- **다중 P6.2**: 전체 AI 1→2→4채널. 카메라별 입력 손실·의도적 추론 skip·후처리 누락·출력 손실을 구분하고 FPS/지연/큐/자원을 함께 기록한다. 현재 보유 1~2대와 실물 4대 확보 여부를 구분한다.
- **장시간 P6.3**: 지속 운전·장애/재시작·복구. 일정과 외부 기준/장비 대기는 기존 WBS를 따른다.

## 대기 실행 카드 — P0.2

기준선은 [P0.1 결과](STATUS.md#2-p01-기준선-확인-결과--done)에 기록했다.
다음 업무로 [자원·POC 시험표](POC_SCOPE.md)를 작성해 순차 시험과 결정 항목을 구체화했다.

- [x] 하루 6시간 이상, 보유/미보유 장비를 사용자 답변으로 기록한다.
- [x] 공수 단위 1D=4시간을 유지하고 최소 주 30시간(주 5일 가정)으로 시간 여유를 환산한다.
- [x] 저장/관제·전광판·스피커·센서·영상·동시 이벤트·부하·최종 실물 시험 8개를 나눈다.
- [x] 지연·센서 부하·모델 품질·보관·우선순위 등 수치 결정 항목·책임 역할·목표일을 적는다.
- [ ] 센서별 대수·주기·최신 패킷, 외부 관제 수신/조회/화면 접근을 확인한다.
- [ ] 현장팀 시험 가능일과 사이렌·실물 4카메라 확보 계획을 확인한다.
- [ ] P0.2 완료 조건을 다시 판정하고 결과를 공통 계약 입력에 반영한다.

P0.2는 센서 실제 부하·관제·현장 협력 조건 확인 대기로 BLOCKED다.
선행 P0.1이 완료된 P0.3을 수행한 뒤, 관제 독립 범위의 P1.1로 전환했다.

## 완료 실행 카드 — P2.2 / 공통 이벤트·전달 대기 영속화

- [x] P2.1 [센서 저장 복구 구현·완료 판정](SENSOR_RECOVERY.md)을 남기고 DONE으로 닫는다.
- [x] 외부 MQTT bytes를 JSON 해석 전에 공통 저장소에 연결하고 기존 센서 schema v1을 보존하며 v2로 확장한다.
- [x] 외부 MQTT 이벤트·정규화 회차·전달 대기를 같은 transaction으로 저장하고 저장 실패를 서비스 호출자에게 전파한다.
- [x] 발행 예외·같은 ID의 중복/충돌·4개 강제 종료 경계 후 원본/이벤트/전달 작업을 대조한다. 복구는 기록 전용이다.
- [x] 외부 MQTT의 고정 ID/QoS 1/지속 세션/수동 ACK를 영속 handler와 연결하고 실제 격리 브로커에서 검증한다.
- [x] 직접 TLV MQTT 원본 bytes 선저장·고정 client ID·수신 ACK와 같은 접수 ID의 PG 복구를 격리 검증한다.
- [ ] 후속 D02/I19·P4.1/P1.3: 센서 생산자 메시지 ID/부팅·시퀀스 계약 확인과 별도 MQTT 재수신의 업무 중복 식별. 미해결 유지.
- [x] DeepStream/OpenCV 영상 큐 전 공통 접수·오류 보관·기록 전용 복구와 5개 실제 프로세스 종료 경계를 검증한다.
- [x] 기록 목적지별 worker/lease·실제 MQTT PUBACK·ACK 유실 재시도·4개 실제 프로세스 종료 경계를 검증한다.
- [x] 직접 TLV 센서 관측을 공통 레코드·기록 전달 작업으로 연결하고 중간 종료/복구를 검증한다.
- [ ] 외부 관제 최종 수신/저장 ACK(P1.4/P2.3), 물리 경보 유효시간·재실행 정책(P1.3/P3)을 해당 계약에 연결한다.

[완료 판정·인계](TLV_RECORD_DELIVERY.md#4-p22-완료-판정과-인계)에 따라 P2.2를 DONE으로 닫았다.
현재 선택 설정은 개발/격리 검증용이다. 외부 MQTT ACK 결과는 [후속 보고서](MQTT_ACK_RECOVERY.md)에
기록했고 [직접 TLV 원본/ACK·PG 복구](TLV_MQTT_RECOVERY.md)도 검증했다.
[영상 접수·저장 복구](VIDEO_INGEST_RECOVERY.md)도 로컬 검증했다.
[기록 전달 worker·lease·PUBACK·재시도](RECORD_DELIVERY.md)도 격리 검증했다.
[직접 TLV 공통 관측·기록 전달](TLV_RECORD_DELIVERY.md)을 추가 검증했다. 최종 **490 PASS / 5 SKIP**다.
센서 재수신 식별은 기존 설계의 접수 ID 사용 규칙으로 범위를 구분하고 D02/I19를 계속 추적한다.
동일 접수의 복구 완료와 생산자 메시지 단위의 중복 제거 완료를 혼동하지 않는다.
이번 ACK는 MQTT broker까지이며 관제 저장·화면·물리 출력 확인과 구분한다.

P2.1은 설정으로 선택하는 새 센서 경로의 로컬 구현과 격리 DB 시험을 완료했다.
운영에는 미적용이며 새 경로를 켜기 전 기존 메모리 큐 배수·mount·이미지·복구 준비가 필요하다.
관측·발행의 앞선 147 PASS와 이번 센서/DB/패키징 57 PASS는 서로 다른 검증 범위다.

P0.3은 [성능 판단](PERFORMANCE_DECISION.md)을 남겨 완료했다. P0.2의 외부 조건,
센서 최신 규격 D02와 관제 선정 D06은 대기다. 내부 저장 설계는 계속 진행할 수 있다.

## 완료 실행 카드 — P1.4 / 관제 전달·계측 계약

사용자 요청으로 착수 전 [다중 카메라 공유 답변 검토](MULTICAMERA_ARCHITECTURE_REVIEW.md)를 수행했다.
검토는 완료했으며 영상 구조 변경은 미착수다. 기존 다음 작업 순서는 유지한다.

- [x] 관제 제품과 독립적인 envelope·관측/이벤트/전달 ID·수신 중복 처리 규칙을 정한다.
- [x] broker PUBACK와 관제 DB 저장 ACK를 구분하고 재시도·재조회·누락 대조 예제를 검증한다.
- [x] 단계별 시각/지연 계측 항목을 정리한다. D04 수치와 D06 실제 수신처는 확인 전 확정하지 않는다.
- [x] P2.3 최소 흐름에 전달할 계약/미확정 항목을 문서화한다. 09-21 사용자 승인으로 착수 후 내부 계약 DONE.

[계약·검증·인계](MONITORING_DELIVERY_CONTRACT.md): 임시 DB/현행 wire 예제 55 PASS.
현장 지연 상한의 실제 수치 합의·외부 관제/화면·실행 서비스 구현 완료는 아니다.

## 과거 실행 카드 — P2.3 착수 당시 / 현재 DONE

- [x] P1.4 기준으로 origin/consumer binding·최초 wire bytes/hash·관제 ACK 상태를 source DB v4에 영속화한다.
- [x] 모형 receiver에서 레코드+중복 장부 commit 후 ACK 반환·재조회·중복/충돌 격리를 구현한다.
- [x] receiver commit 전/후 실제 프로세스 종료와 기존 센서/AI wire 연결을 검증한다. 신규 28개, 인접 회귀 포함 158 PASS.
- [x] sender에서 저장 ACK를 검증하고 로컬 DB에 저장한다. 잘못된 ACK와 늦은 실패 응답으로 완료 상태가 바뀌지 않게 한다.
- [x] broker 제출 후에도 최종 ACK 조회/동일 ID·bytes 재전송을 이어간다. 종료 5경계·실제 MQTT 센서/영상 시험을 검증한다.
- [ ] 주기 실행과 서비스 시작/종료·통신 어댑터를 연결한다. 현재 worker는 호출자 소유이며 자동 시작하지 않는다.
- [ ] snapshot 조회·ID/hash 누락 대조와 단계별 지연 계측을 붙여 센서/AI 입력으로 시험한다.
- [ ] 실제 관제 D06·지연 기준 D04는 별도 대기 상태로 유지한다. 09-21 사용자 요청으로 P2.3 IN_PROGRESS에 착수했다.

최근 완료 실행 단위: [관제 송신 상태·ACK·재전송](MONITORING_SENDER.md).
격리 MQTT publish/PUBACK까지 검증했고 ACK 조회는 로컬 모형 DB다.
실제 관제 네트워크/인증 연동·서비스 자동 실행·P2.3 전체 완료는 아니다.

## 결정 대기 목록

아래 목표일은 내부 계획일이며 외부 부서의 약속이 아니다. 미결정 항목은 해당
구현·시험 전에 해소한다. 회신이 늦으면 담당·영향·새 목표일을 갱신한다.

| ID | 정할 내용 | 담당/협력 | 목표일 | 상태·영향 |
|---|---|---|---|---|
| D01 | 실제 하루/주 가용시간, 공휴일·다른 업무, 현장 POC 가능일 | 사용자·현장팀 | 09-25 | 일부 확인: 하루 ≥6시간. 주당 일수·휴무·POC 가능일은 미정 |
| D02 | 센서 수·송신 주기·최대 순간 부하, TLV 버전·단위·예제·실물 제공일 | 사용자·센서 부서 | 09-25 | 일부 확인: 온습도·기울기 보유. 대수·송신 부하·규격은 미정 |
| D03 | 장치별 현장·구역·연결 가능일, 명령·응답·중단/정지 기능 | 사용자·현장팀 | 09-25 | 일부 확인: 전광판·스피커 보유, 사이렌 없음. 연결/실물 확인과 확보일 미정 |
| D04 | 저장/명령/관제 p95·최대 지연, 최대 동시 이벤트·대기량 | 사용자·관제/현장 담당 | 10-02 | 대기: '병목없음'을 수치로 고정. P1.4 계측 정의 완료와 수치 합격 구분; P2.4/P6에서 검증 |
| D05 | 경보별 중요도, 선점·동순위·반복·유효시간·최대 대기 규칙 | 사용자·현장팀 | 10-02 | 대기: 데이터 보존과 늦은 경보 재생을 구분 |
| D06 | 관제 API·수신 확인·이력 재조회, 보관기간·디스크 예산·장애 보관시간 | 사용자·관제 담당 | 10-02 | 관제 대상 미정(09-18 사용자 확인). P1.4 내부 계약 완료, 실제 ACK/조회/표시·장부 보관 정책은 선정 후 |
| D07 | 모델별 현장 평가셋·precision/recall/오탐·탐지 지연 기준 | 사용자·현장팀 | 09-25 | 대기: 과거 모델별 수치를 새 합격 기준으로 자동 사용하지 않음 |
| D08 | 4카메라 전체 AI 30FPS 개선/검증 경로, 실물 4대·시험 시간 확보 | 사용자·개발 담당·현장팀 | 10-02 | 일부 확인: CCTV 1~2대 보유. 4대 목표 유지, 추가 실물 확보·전체 성능 검증 필요 |

## 현재 위험과 대응

| ID | 확인된 근거 또는 불확실성 | 대응 WBS | 다음 확인 |
|---|---|---|---|
| K01 | 많은 기존 미커밋 변경, 운영 소스 bind mount와 미반영 변경 가능성 | P0.1 | 기준선 확인 완료: staged 185 / unstaged tracked 37 / untracked 905. 원자료 보존, 전체 변경 일괄 커밋 금지 |
| K02 | 센서 영속 접수·ID 장부·재시작 복구 로컬 검증 완료. 새 경로 운영 미적용 | P2.4 및 적용 절차 | 기존 큐 배수·공유 경로·이미지 확인 후 단일 서비스 적용/장기 장애·용량 시험 |
| K03 | 낮은 우선순위 출력 스킵, 장치 실행 후 전달·저장 경로 | P3.1,P3.2 | 후순위 보관/만료와 장치 장애 격리 검증 |
| K04 | 4채널 전체 AI 30FPS 미검증, Pose 단독 성능도 공유 부하에 따라 변동 | P0.3,P5.1,P6.2 | 초기에 개선 경로·설비 판단, 합격 전 목표 유지 |
| K05 | 센서 타 부서 일정·실물 출력 장비·관제 수신 환경 미확정 | P0.2,P3.4,P3.5,P3.6,P4.3 | 외부 준비 가능일 확인; 차단 시 독립 작업만 순서 변경 |
| K06 | 운영 모드·모델 문서의 과거 Direct/confirm 기록과 최신 EdgeX/shadow 기록 혼재 | P0.1,P1.3 | 현재 EdgeX·shadow 설정 확인, 과거 문서에 최신 상태 안내. 정책·검사 정합성 I06은 미해결 |
| K07 | 정식 계약·부하·모델 결함에 따라 공수 상한이 연말 가용시간을 넘을 수 있음 | P0.2,P0.3 | 주간 실제/잔여 공수 예측, 재학습·설비 변경 별도 산정 |

## 작업 이력

### 2026-09-18 — 개발 문서 체계 준비

- 사용자와 정리한 입력·출력·DB·우선순위·모델·POC 요구사항을 R01~R12로 연결했다.
- 프로젝트 시작 2025년 11월 1주차, 목표 종료 2026-12-31을 반영했다.
- 개발 기준·SDLC, WBS·목표 일정, 이 진행 기록을 작성했다. 기존 작업 문서는 보존했다.
- 문서 목차와 기존 계획/작업 기록에 현재 문서 링크를 추가했다. 로컬 `AGENTS.md`에도
  다음 세션의 읽기·갱신 순서를 연결했다. 이 파일은 기존 Git ignore 대상이며,
  공유할 개발 절차의 원본은 `docs/planning/`의 세 문서다.
- 문서 준비는 기술 모듈의 완료를 뜻하지 않는다. WBS P0.1부터 기준선을 확인한다.
- 이번 변경 범위: 문서와 문서 탐색 안내. 앱·DB·배포 설정·운영 모델 변경 없음.
- 검증: 문서 7개·로컬 링크 49개·WBS 33개·요구사항 12개를 정적 검사했다.
  링크/앵커, 요구사항 연결, 의존성 순환 없음, 공수 합계, 초기 상태 검사 PASS.
  관련 추적 문서의 `git diff --check`도 PASS. 문서 변경이므로 앱 테스트·빌드와
  실장비 시험은 실행하지 않았으며, 모듈 검증 완료를 의미하지 않는다.

### 2026-09-18 — Figma 일정표와 시각화 보드

- [온라인 FigJam](https://www.figma.com/board/2GQKlBrmSVjZljX74IJLij)에 P0~P7,
  연말 완충, 12월 31일 목표를 담은 간트 차트를 생성하고 노드 구조·날짜를 확인했다.
- 후속 편집에서 Figma MCP Starter 플랜 호출 한도에 도달했다. 온라인 WBS·SDLC
  추가는 미완료이며 [SVG·PNG 보드 3개](figma_exports/README.md)로 준비했다.
- 로드맵, 전체 33개 WBS, 모듈 흐름·SDLC·POC 판정 기준을 나눠 시각화했다.
  목표와 실제 완료를 구분하고 공수 가정·미확정 사항을 표시했다.
- SVG XML·WBS 원본 일치·로컬 링크를 검사하고 PNG 세 장의 한글·배치를 확인했다.
  Figma 재가져오기 검증과 전체 보드 온라인 배치는 호출 한도로 수행하지 못했다.
- 변경 범위는 문서·시각화 자료다. 앱 테스트·빌드·실장비 시험은 실행하지 않았다.
  WBS 상태는 변경하지 않았으며 다음 작업은 계속 **P0.1 기준선 확인**이다.

### 2026-09-18 — 기존 성과 최신화·P0.1 완료·P0.2 착수

- 기존 구현·시험 성과 13개 영역을 STATUS에 정리하고 새 WBS의 잔여 완료 조건에 연결했다.
  전체 프로젝트를 0% 또는 임의 비율로 표시하지 않았다.
- **P0.1 DONE:** Git·Docker 이미지/시작/mount·모드·소스/모델 해시, 과거/현재 시험,
  복구 조사 위치와 한계를 기록했다. [기준선](STATUS.md#2-p01-기준선-확인-결과--done).
- 현재 선별 검사 **100 PASS / 1 FAIL**, 29.98초. 어제와 같은 롤백 계약 실패이며
  이번 선택 범위 내 신규 실패는 없다. 전체 테스트·GPU·물리 장치 합격으로 확장하지 않는다.
- 실제 운영은 EdgeX다. 과거 Direct 안내 문서 3개에 현행 대조/이력 안내를 추가했다.
  정책·Compose·검사·테스트의 정합성은 I06으로 남겼으며 운영 모드를 변경하지 않았다.
- 사용자 확인: 하루 ≥6시간, CCTV 1~2대·온습도/기울기·전광판·스피커 보유,
  사이렌 미보유. 주당 일수·외부 관제·현장 일정은 아직 미정이다.
- **P0.2 IN_PROGRESS:** [자원·POC 시험표](POC_SCOPE.md)를 작성했다. 8개 시험 범위와
  수치 결정 항목·협력 역할·목표일을 정리했고, 실제 부하·관제·접근 조건 확인이 남았다.
- WBS는 DONE 1 / IN_PROGRESS 1 / READY 1 / VERIFY 7 / BLOCKED 1 / PLANNED 22다.
  실물 사이렌과 총 4카메라 요구를 자동 제외하지 않았다.
- 초기 총공수 186시간과 1D=4시간은 보존했다. 하루 6시간·주 5일 가정이면 최소
  주 30시간이며 상한+여유 약 343시간은 순개발 약 11.4주다. 잔여 공수나 납기 확정은 아니다.
- 변경은 문서·기준선 증거·시각화다. 앱 코드·모델·DB·배포 설정 변경, 서비스 재시작,
  실제 출력은 없다. 자동 작업의 순개발 공수는 별도 계측하지 않았으며 가용시간과 혼동하지 않는다.
- 이후 완료/이슈 때 같은 작업에서 문서를 갱신하는 규칙을 공유 README와 로컬 AGENTS에 명시했다.
- 문서 10개·로컬 링크/앵커 101개, WBS 33개·상태 집계·요구사항 연결을 검사했다.
  SVG/PNG 3개를 v0.2로 갱신하고 WBS ID·제목·공수·상태 대조와 변경된 보드의
  한글·배치를 확인했다. 원자료의 소스/설정 11개·모델 6개 해시는 그대로다.
  문서 정적 검사와 관련 `git diff --check` PASS. 온라인 FigJam은 v0.1 그대로이며
  로컬 보드 최신화와 구분해 안내했다.

### 2026-09-18 — P0.3 완료·관제 미정 반영·P1.1 정보 보존 수정

- 사용자 확인: 관제 대상 아직 미정. 내부 공통 계약까지 막지 않도록 P1.1 선행을
  P0.2 전체 완료에서 P0.1로 조정했다. 외부 관제별 ACK/조회/화면은 P1.4/P2.3의
  준비 조건이다. P0.2의 센서 실제 부하·현장·장비 조건은 BLOCKED로 유지한다.
- **P0.3 DONE:** 기존 Primary 원자료 26개·카메라 측정 구간 80개를 워밍업 제외 후
  독립 재계산했다. tensor 수/FPS·가능한 적체 값이 원 집계와 일치했다. 원본 SHA256,
  표본·공식과 [판단 근거](PERFORMANCE_DECISION.md)를 저장했다. 전체 AI 성능 합격은 아니다.
- 계측 적용 확인→전체 AI 1/2/4채널 검증→근거에 따른 최적화·장비 검토 순서를 정했다.
  09-25 장비/점검 환경 확인, 10-02 경로·장비 판단일 유지. I04/I05/I07은 미해결이다.
- **P1.1 IN_PROGRESS:** [공통 계약 초안](COMMON_DATA_CONTRACT.md)에 영상/외부 MQTT/TLV의
  현행 경로, 공통 필드, 시간/ID·단위 대응과 남은 작업을 기록했다.
- I11 재현: schema_version/event가 없는 부분 형식 보강 시 기존 측정값/장치/원본 정보가
  기본값에 덮였다. 수정 전 **3 FAIL / 4 PASS**. `src/canonical_event.py`에서 생산자
  필드를 보존하도록 수정하고 `tests/test_canonical_event.py`, `tests/test_event_publish.py`에
  재현·발행 경로 회귀를 추가했다. 기존 형식·발행 경로 관련 **32 PASS (1.57초)**,
  변경한 Python 3파일 Ruff PASS. 종단 장비/관제·GPU 시험은 아니다.
- 그래프 변경 분석이 실제 diff의 함수를 잡지 못해 Git diff로 수동 대조했다.
  ID 없는 부분 형식의 자동 해시 입력이 달라질 수 있음을 계약 초안에 명시했다.
  기존 명시 ID는 유지하고 DB 기록을 재작성하지 않는다.
- I12 신규: 잘못된 시간·장치 누락·미지원 버전·빈 ID의 입력 검증 경계가 없다.
  읽기 전용 입력 점검으로 확인했다. 다음 실행 카드에서 오류 정책과 회귀를 정한다.
- 적용 범위: 공통 보강 함수 1개·테스트 2개·문서/증거. DB/API/배포 설정 변경,
  운영 서비스 재시작·GPU 부하·물리 출력은 없다. bind mount 소스 수정과 실행 중
  프로세스의 로딩은 구분하며 운영 적용 완료로 표시하지 않는다.
- 현재 WBS: **DONE 2 / IN_PROGRESS 1 / READY 0 / VERIFY 7 / BLOCKED 2 / PLANNED 21**.
  온라인 FigJam v0.1·로컬 보드 v0.2는 과거 스냅샷으로 안내하며 문서 원본은 v0.3이다.
- 이번 선별 32개 통과와 앞선 기준선의 Compose 롤백 검사 실패 1개(I06)는 다른 범위다.
  I06을 수정/해결했다고 표시하지 않는다.
- 마무리 검증: Markdown 9개·로컬 링크/앵커 93개, WBS 33개 상태 집계·의존성
  순환 없음, 원자료 26개 해시와 RED/GREEN XML 대조 PASS. 관련 `git diff --check` PASS.

### 2026-09-18 — P1.1 외부 MQTT 입력 검증·오류 보관

- 범위: I12의 첫 적용 모듈인 외부 MQTT. 영상 큐는 실패 항목을 영속 보관하지 않고,
  직접 TLV도 별도 경로라 일괄 거절을 적용하지 않았다. P1.1 전체는 IN_PROGRESS다.
- `src/event_validation.py`에 장치 식별·시각·명시 ID·버전 검증을 분리했다.
  `src/services/external_ingest.py`에서 원본 정보가 보강되기 전에 검사하고 실패 사유를
  저장한다. JSON 구조/측정 매핑 오류도 구분한다. 새 라이브러리는 추가하지 않았다.
- 오류는 기존 ingest_events의 원본/정규화 JSON과 republished=0으로 보관하고
  발행기 호출을 막는다. JSON/UTF-8 오류 원본 바이트는 base64로 보관한다. 수신별
  격리 ID를 써 같은 원본 ID의 다른 오류 기록도 남긴다. 저장 실패는 핸들러에서
  전파하며 성공 계수 증가나 재발행이 없다. 실제 MQTT 재전송 보장은 별개다.
- 누락된 시각은 수신 시각으로 보강하고 received_at/occurred_at_source를 추가한다.
  명시한 잘못된 시각은 덮어쓰지 않는다. epoch 0·초/ms/μs·시간대 있는 ISO를 확인했다.
  정상 입력의 기존 자동 이벤트 ID 규칙과 원본의 source ID 보관은 유지했다.
- 호환 영향: 장치 누락/공백/unknown, 명시한 빈 ID, 미지원 버전, 시간대 없는 문자열·
  null/빈 시간 등은 적용 후 정상 재발행되지 않는다. 운영 적용 전 생산자 패킷 대조가
  필요하다. API 경로/DB 스키마/배포 설정은 그대로이며 JSON 시각 출처·통계 키가 추가됐다.
- TDD 초기 재현: tests/test_external_ingest.py 37개에서 31 FAIL / 6 PASS.
  LoRa 오류/epoch 사례까지 보강한 최종 외부 입력 41개 + 인접 경로 27개 **68 PASS,
  3.24초**. [최종 XML](evidence/external_validation_green_20260918.xml).
  Ruff 변경 Python 3개 PASS, Black 신규 모듈·시험 파일 PASS. 초기 Black 서식 지적은 수정했다.
- 검증 환경은 프로젝트 .venv·임시 SQLite·모형 발행기다. 서비스 재시작·배포·운영 DB
  쓰기·실제 브로커/장치/관제·GPU 시험은 없다. 소스 변경과 운영 로딩 검증은 구분한다.
- 그래프 변경 탐지가 실제 수정 함수를 잡지 못해 Git diff와 호출/저장 순서를 수동 검토했다.
  I13 신규: 상위 MQTT 콜백의 DB 예외 로그 종료, 정상 발행→DB 순서의 영속 접수 문제.
  P1.2/P2.2에서 접수·재시도·장애 복구를 검증해야 한다. 이번 작업을 무손실 완료로 표현하지 않는다.
- 다음 카드: 관측 ID·시간 출처·품질·단위의 공통 필드/정상·결측 예제 확정. 센서 실물
  단위/배율은 D02, 제품별 관제 계약은 D06 대기를 유지한다.
- WBS 집계와 계획 기간은 그대로다. Figma/로컬 보드는 이전에 표시한 구버전 스냅샷이며,
  최신 구현 근거는 WBS·이 기록·공통 계약이다. 기존 I06 Compose 실패는 이번 수정 대상이 아니다.
- 마무리 문서 검증: Markdown 8개·로컬 링크/앵커 92개, WBS 33개 상태 집계,
  I12/I13 표와 초기/최종 시험 XML 대조 PASS. 관련 `git diff --check` PASS.

### 2026-09-18 — P1.1 센서 관측 ID·시간·단위·결측 변환

- [관측 계약](OBSERVATION_CONTRACT.md)을 작성했다. 기존 TLV의 단위가 드러난 키를
  근거로 t34954(온습도), t34955(기울기), t34957(온도/기울기)를 지원한다.
- `src/sensor_observation.py`에 부수 효과 없는 변환을 추가했다. ID는 입력 경로·장치·
  프로필·원본 기록 ID로 결정하고 현재 시각을 내부 생성하지 않는다. 실제 0, 결측,
  잘못된 수치를 구분하고 단위/원본 필드를 기록한다. 측정 시각이 없으면 null이며
  서비스 수신 시각과 혼합하지 않는다. 모르는 프로필은 변환하지 않는다.
- `src/services/external_ingest.py`에서 기존 이벤트 JSON에 observation을 추가한다.
  기존 이벤트 ID·필드·원본과 DB 스키마/저장 순서를 유지한다. 생산자 원본 없이
  이미 0으로 보정된 센서 테이블에서 결측을 복원한 것은 아니다.
- tests/test_sensor_observation.py, tests/test_external_ingest.py에 변환/연결 회귀 추가.
  최초 연결 시험 **1 FAIL / 2 PASS**, observation 누락 재현. 최종 8개 파일
  **101 PASS (3.70초)**. 단위/시각/ID·입력 불변·SQLite 보존과 기존 경로 확인.
  Ruff 변경 Python 4개, Black 신규 모듈/시험 3개 PASS.
- [정상/결측/오류 JSON 예제 3개](evidence/observation_examples_20260918.json)를 저장했다.
  모형 예제이며 실제 센서 패킷으로 표시하지 않는다. 테스트는 .venv·임시 SQLite·
  모형 발행기를 사용했고 운영 적용·구독 설정 변경·실장비·GPU 시험은 없다.
- 영상은 카메라/인물/기존 ID·프레임 시각·범주 속성·모델 근거의 대응 방향을 정리했다.
  센서 수치 변환을 그대로 적용하지 않으며 실제 영상 예제 검증은 다음 카드다.
- I14 신규: 직접 TLV의 _get_float에서 누락/잘못된 값이 0.0으로 변환되는 경로.
  I15 신규: EdgeX Core Data 매핑에 t34954 누락. 두 항목 모두 코드 확인이며 기존
  운영 동작/실물 센서의 실제 패킷은 미검증이다. 이번 공통 변환으로 닫지 않는다.
- 그래프 변경 탐지의 0개 결과는 실제 diff와 일치하지 않아 소스·diff·저장 호출을
  직접 검토했다. 기존 I06/I12/I13과 DB 장애 복구·직접 TLV 검증은 이번에 해결하지 않았다.
- WBS 상태 집계·목표 기간은 유지한다. 최신 근거는 계약·이 기록이며 Figma 보드는
  이전에 표시한 구버전 스냅샷 상태다. 다음은 영상 관측 예제와 진입점 대응이다.
- 마무리 검증: Markdown 9개·로컬 링크/앵커 100개, WBS 33개 상태 집계,
  I14/I15 표·시험 XML·예제 3개 재생성 대조 PASS. 관련 `git diff --check` PASS.

### 2026-09-18 — P1.1 영상 관측·실장비 적용 순서 정리

- 사용자 질문에 따라 실장비 적용을 모듈별 검증 직후 단계적으로 진행하는 것으로
  명시했다. 실제 수신 읽기 확인→한 서비스 적용→한 장치 시험→통합/현장 POC이며,
  [POC 범위](POC_SCOPE.md#31-모듈별-실장비-적용-시점)에 준비·증거·현재 미적용 상태를 기록했다.
- 영상 원본 조사: DetectionEvent timestamp는 현재 DeepStream factory/외형 매칭의
  처리 시각이다. 촬영 시각·트래커 세션·모델 버전 보장은 없다. 트랙 0과 미추적
  uint64 최댓값, metadata 속성/모델 근거를 [관측 계약](OBSERVATION_CONTRACT.md)에 대응했다.
- 신규 `src/video_observation.py`: 기존 원본 기록 ID로 관측 ID 생성, 처리/수신 시각
  분리, 촬영 시각은 null, 트랙/속성의 valid·unknown·missing·invalid 표현을 구현했다.
  원본을 수정하지 않고 false를 0/문자열에서 추측 변환하지 않는다. 추가 라이브러리 없음.
- `src/core/_event_publish.py`: 알려진 문자열 camera_id의 DetectionEvent에만 관측을
  추가한다. 기존 event_id 생성 뒤 붙여 토픽·ID·원본을 유지한다. dict/OpenCV·구역
  경로에 임의 적용하지 않으며 미상 카메라의 기존 경로는 I12로 남긴다.
- `tests/test_video_observation.py`, `tests/test_event_publish.py`: 처음 2 FAIL/8 PASS로
  누락 재현 후 순수 변환·발행 회귀를 추가했다. [초기 XML](evidence/video_observation_red_20260918.xml),
  [최종 11개 파일 147 PASS / 6.59초](evidence/video_observation_green_20260918.xml).
  Ruff 변경 Python 4개, Black 신규 모듈/시험 3개 PASS. 트랙 0·같은 시각의 다른 인물,
  epoch 0·잘못된 시간, 속성 품질, 원본/ID/재정규화 유지와 인접 센서/발행 경로를 확인했다.
- [합성 JSON 예제 3개](evidence/video_observation_examples_20260918.json)를 생성했다.
  임시 SQLite/모형 발행기·CPU 테스트이며 실제 카메라/GPU·MQTT 브로커·실물 출력·
  관제 시험은 아니다. DB 스키마·설정·모델·배포 변경과 서비스 재시작 없음.
- **I16 신규:** 작은 crop에서 헬멧/가방 False 기본값, 외형 매칭의 bool/default로
  이미 사라진 품질은 복원 불가. valid를 형식 품질로 제한하고 P5.3/P5.4/P1.3에 연결했다.
  I12 부모 canonical의 잘못된 시간·0 보강/큐 오류 보관, I13/I14/I15는 미해결이다.
- 그래프 도구가 변경 함수/흐름 0개 또는 오래된 줄의 snippet을 반환해 현재 소스와
  Git diff로 대조했다. 그래프 risk 0을 검증 근거로 사용하지 않았다.
- WBS 상태·일정은 유지한다. 로컬 코드 검증과 운영 로딩/실물 합격을 분리했다.
  Figma는 기존 구버전 스냅샷 안내를 유지한다. 다음은 진입점/오류 보관 경계 확정이다.
  자동 작업의 순개발 공수는 별도 계측하지 않았으며 가용시간/잔여 공수로 환산하지 않았다.
- 마무리 검증: Markdown 9개·로컬 링크/앵커 115개, WBS 33개/상태 집계,
  I16 행·시험 XML·영상 예제 3개 재생성 대조 PASS. 관련 `git diff --check` PASS.

재실행 명령(기존 증거를 보존하도록 XML 경로는 새 실행 이름으로 지정):

```bash
rtk proxy .venv/bin/python -m pytest \
  tests/test_video_observation.py tests/test_sensor_observation.py \
  tests/test_external_ingest.py tests/test_canonical_event.py tests/test_event_publish.py \
  tests/test_event_forwarding.py tests/test_event_routing.py tests/test_event_priority.py \
  tests/test_sensor_classifier.py tests/test_deepstream_event_factory.py \
  tests/test_event_dispatcher.py -q -o addopts=--tb=short
```

### 2026-09-18 — P1.1 실패/재처리 계약 완료·P1.2 저장 조사 착수

- 영상 DetectionEvent/dict·외부 MQTT·직접 TLV/배치·EdgeX 투영/결과를
  [입력별 대응표](INGEST_FAILURE_CONTRACT.md)에 연결했다. 해석 전 원본 접수, 업무 ID와
  ingest_id 구분, 저장 완료/오류 격리/전달 실패, 기록 전용 재처리와 실제 출력 재실행의
  분리를 확정했다. ingest_id와 영속 접수의 저장/이행 구현은 P1.2/P2에서 진행한다.
- [경계 진단 도구](evidence/ingest_boundary_probe_20260918.py)를 추가해 실제 현재 함수를
  합성 입력·임시 SQLite·모형 발행/DB 오류로 호출했다. DB/센서 서비스 생성자를 호출하지
  않아 실제 DB·MQTT·worker를 시작하지 않았다. 결과는 [JSON](evidence/ingest_boundary_probe_20260918.json)이다.
- **9개 사례: 정상 대조 2개 충족 / 실패 보관 기준 7개 미충족, 종료 코드 2.** 센서
  배치 DB 오류 후 2행 유실/복구 재시도 0, 영상 정규화·발행 오류 후 큐 잔여 0,
  TLV 오류 return, 외부 발행→저장 실패/발행 예외로 저장 건너뜀을 재현했다.
  기존 정상 TLV 큐 2행과 외부 오류 SQLite 원본 격리 1행은 대조 사례로 확인했다.
- I01/I12/I13의 근거를 갱신하고 I17 영상 발행 실패 원본 보관 누락을 등록했다.
  재현은 해당 함수 경계이며 전체 앱·브로커 ACK·프로세스/전원 장애 검증은 아니다.
  애플리케이션 동작을 수정하거나 해당 결함을 해결했다고 기록하지 않는다.
- **P1.1 DONE:** ID/시간/단위/버전, 기존 payload 대응, 정상/오류 예제와 현행 차이
  검토라는 계약 완료 기준을 충족했다. [완료 판정/후속 WBS](INGEST_FAILURE_CONTRACT.md#5-p11-완료-판정과-인계).
  앞선 회귀 147 PASS는 그대로 참조하며 이번 결함 재현과 혼동하지 않는다.
- **P1.2 IN_PROGRESS:** [저장 설계](STORAGE_DESIGN.md)에 PostgreSQL 센서, 외부 수신,
  Action 이벤트/명령, HTTP/MQTT/센서 EdgeX outbox, 물리 결과의 쓰기 주체 7개를
  정리했다. `_EventRepo.save/record_command`의 DB 오류 로그 처리도 I18로 등록했다.
  I18은 소스 확인이며 이번 장애 주입 대상은 아니다. 다음은 접수 저장소/쓰기 주체
  선정과 기존 ID·충돌/중복·조회·이행 설계다. P1.2 전체는 아직 진행 중이다.
- 변경 범위는 진단 도구·증거·계약/진행 문서다. 앱·기존 테스트·DB 스키마·설정·
  배포·모델 변경과 운영 재시작/실물 출력은 없다. 앱 코드 변경이 없어 기존 147개
  회귀를 반복 실행하지 않았다. 새 진단 도구의 Ruff(초기 import 정렬 2건 수정)·Black PASS.
- 그래프 호출 관계/일부 snippet이 현재 파일을 충분히 반영하지 않아 실제 소스와
  대조했다. 계획 v0.4, DONE 3 / IN_PROGRESS 1 / READY 3 / VERIFY 7 / BLOCKED 2 /
  PLANNED 17이다. 목표 기간/요구사항은 유지하고 Figma 구버전 안내를 최신 문서 버전에 맞췄다.
  자동 작업 순개발 시간은 별도 계측하지 않았으며 잔여 공수로 환산하지 않았다.
- 마무리 검증: 수정된 진단 도구 재실행 결과가 원자료와 동일했고, 주요 앱 소스 6개
  해시도 그대로다. Markdown 11개·로컬 링크/앵커 146개·WBS 33개/선행·상태 집계,
  I17/I18 OPEN·진행 카드 일치 검사 PASS. 관련 `git diff --check` PASS.

### 2026-09-18 — P1.2 DONE·P2.1 센서 배치 보존 수정

- **P1.2 DONE:** [저장 설계](STORAGE_DESIGN.md)에 공통 SQLite 접수/정규화/전달 대기,
  PostgreSQL 조회 반영, writer 책임·ID/충돌·조회·추가 이행/복구를 확정했다.
  Compose의 파서 volume과 공통 모듈 패키징 차이도 확인해 적용 선행 작업으로 남겼다.
- 임시 SQLite에서 정규화 중 실패 rollback/재연결·중복·충돌·과거 기록 출력 방지·FK·
  이행 키 매핑/backup 읽기 7개를 검증했다. 호스트 SQLite 3.37.2를 확인했고 새 공통 DB의
  초기 기준을 DELETE/EXTRA로 정했다. WAL 선택은 수정 버전 확인·부하 시험 후 판단한다.
  실제 운영 DB/migration/공유 volume은 변경하지 않았다.
- **P2.1 IN_PROGRESS:** `parser-python/database/processor.py`에서 INSERT 성공 후에만
  배치를 제거한다. `_flush_lock`으로 중복 flush를 직렬화하고 입력 추가 lock은 DB 대기 중
  해제한다. 실패한 테이블은 남기고 성공한 테이블은 재시도하지 않는다.
  public API·DB 스키마·설정·신규 의존성 변경 없이 센서 배치 처리에 한정했다.
- [센서 회귀 테스트](../../parser-python/tests/test_data_processor.py): 수정 전
  **3 FAIL / 3 PASS**, [실패 원자료](evidence/sensor_batch_retention_red_20260918.xml).
  수정 후 배치 6개 + 기존 TLV 16개 + 저장 모형 7개 = **29 PASS, 12.06초**,
  [최종 결과](evidence/storage_sensor_green_20260918.xml). Python 4파일 Ruff·Black PASS.
- [수정 후 경계 재현](evidence/ingest_boundary_after_batch_fix_20260918.json)에서 B06의
  DB 실패 뒤 잔여/복구 후 재시도가 각각 **0→2건**이다. 전체 9개 중 정상 대조 2개·
  B06 1개 충족, 나머지 6개 미충족으로 진단 종료 코드는 의도대로 2다.
  과거 JSON은 보존했고 진단 도구에는 새 flush lock 초기화만 추가했다.
- I01은 **부분 수정 / OPEN**이다. 프로세스 종료 시 메모리 원본 유실, commit 응답 유실 뒤
  재시도 중복, 장기 장애의 적체·잘못된 행 격리는 아직 해결하지 않았다. 다음 실행은
  **센서 영속 접수·PostgreSQL 처리 ID 장부와 입력별 transaction → 재시작/ID 대조**다.
- 그래프 변경 분석이 실제 함수 변경을 0개로 반환해 해당 diff를 직접 검토했다.
  기존 connection.py 변경은 보존했다. 로컬 psycopg2 pool의 반납 시 rollback 경로를 확인했지만
  실제 PostgreSQL 장애/복구는 이번에 시험하지 않았다. GPU·브로커·장비 출력·운영 재시작도 없다.
- 문서는 계획 v0.5, DONE 4 / IN_PROGRESS 1 / READY 3 / VERIFY 7 / BLOCKED 2 /
  PLANNED 16으로 갱신했다. 종료한 계약/설계의 결함 구현은 후속 WBS에서 추적한다.
  목표 일정·요구사항은 유지한다. Figma 온라인/로컬 이미지의 구버전 안내도 갱신했다.
  자동 작업의 순개발 시간은 별도 계측하지 않았으며 납기/잔여 공수로 환산하지 않았다.
- [검증 요약·소스 해시](evidence/storage_sensor_validation_20260918.json)에 29개 시험,
  경계 재현·WBS 33개 상태/선행·문서 링크/앵커 검사를 연결했다. `git diff --check` PASS.
  회귀 재실행 명령:

  ```bash
  rtk proxy .venv/bin/python -m pytest parser-python/tests/test_data_processor.py parser-python/tests/test_tlv_parser.py docs/planning/evidence/test_storage_design.py -q
  ```

### 2026-09-18 — P2.1 DONE: 센서 영속 접수·재시작·중복 방지

- 작은 구현 순서로 공통 원본 저장소→PostgreSQL 입력별 저장기→복구 worker→센서 서비스
  선택 연결을 진행했다. [구현·검증·적용 준비](SENSOR_RECOVERY.md)에 책임과 남은 경계를 기록했다.
- `src/ingest_store.py`는 원본 접수 commit과 처리 상태를 저장한다. 초기 접수 시험은 모듈
  미구현으로 실패한 뒤 5 PASS, 처리 상태 확장 전 3 FAIL/5 PASS 후 8 PASS였다.
  후속 출처 분리까지 최종 9 PASS. SQL 모형만 시험한 이전 작업에서 실제 모듈로 전진했다.
- `sensor_projection.py`는 동일 입력의 typed/sensor_data/처리 ID 장부를 한 PG transaction으로
  쓴다. 중복 재시도는 행을 추가하지 않고 다른 본문이면 충돌 격리한다. 기존 connection.py와
  무관한 사용자 변경은 보존했다. schema 추가는 새 설정 경로 선택 시에만 실행된다.
- 서비스는 영속 접수 뒤 TLV를 해석하고 준비된 payload를 고정한다. 새 경로에서는 기존
  메모리 writer를 만들지 않는다. 복구 worker는 같은 ID로 저장을 재개하고 과거 출력/알림을
  재발행하지 않는다. 직접 TLV base64/해석 오류도 원본을 남기도록 I12를 일부 보완했다.
- 실제 자식 프로세스가 원본을 접수한 뒤 접수 직후·작업 준비 후·PG commit 직전·직후에
  종료하도록 시험했다. 복구 후 원래 ingest_id와 세 테이블의 1건을 대조했다. 동시 재시도,
  commit 응답 유실, 잘못된 한 입력 뒤 다음 정상 입력 처리도 검증했다.
- 최종 **57 PASS, 58.51초**, [JUnit 원자료](evidence/sensor_durable_recovery_20260918.xml).
  앞선 46/54 PASS 이후 프로세스 종료 경계와 출처/오류 격리를 보강해 최종 실행했다.
  Ruff 7파일·Black 새 파일 5개·앱 py_compile 5파일 PASS. Dockerfile 소스 검사 3개를
  포함했으며 전체 parser 이미지 build/redeploy는 미실행이다.
- 격리 `postgres:16-alpine`을 network none·포트 미노출·일회용 DB로 생성했다. Docker 접근과
  Unix socket 연결이 샌드박스에 차단돼 권한 요청 후 시험했으며, 시험 컨테이너는 종료했다.
  운영 컨테이너/DB·물리 장치·GPU·실제 관제에는 접근/변경하지 않았다.
- 운영 기본 동작은 유지한다. `AIOT_INGEST_DB` 설정 경로와 parser Dockerfile COPY를 추가했으나
  Compose/.env에 활성화하지 않았다. 운영 전환에는 기존 큐 배수·공유 mount/권한·새 이미지·
  백업/복구 확인이 필요하다. MQTT 외부 JSON/ACK, 출력 재전송·관제·장기 부하/용량은 미완료다.
- **P2.1 DONE(새 경로 로컬 구현/격리 DB 검증), I01 FIXED_LOCAL**, 다음 **P2.2 READY**.
  계획 v0.6, DONE 5 / IN_PROGRESS 0 / READY 4 / VERIFY 7 / BLOCKED 2 / PLANNED 15.
  목표 일정은 유지한다. 그래프가 새 저장기 노드를 찾지 못해 실제 코드/호출부와 시험으로 검토했다.
  전체 완성률의 앞선 40~50%는 설명용 추정이며 이번 완료 행 수를 더해 자동 상승시키지 않았다.
  순개발 시간은 별도 계측하지 않아 잔여 공수로 환산하지 않았다.
- [최종 검증 요약·소스 해시](evidence/sensor_durable_validation_20260918.json)에 새 코드와
  시험·상태 집계를 연결했다. Markdown 12개·로컬 링크/앵커·WBS 33개 상태/선행 검사와
  관련 `git diff --check` PASS. 기존 미커밋 변경을 일괄 stage/commit하지 않았다.

### 2026-09-18 — P2.2 착수·외부 MQTT 저장 1차 구현

- R03/R06, SDLC 구현·로컬 검증. [외부 MQTT 저장](EVENT_PERSISTENCE.md)의 원본 bytes 접수,
  공통 이벤트/정규화 회차/전달 작업 동시 commit, 같은 ID의 중복·충돌 보존을 구현했다.
- `src/event_ingest_store.py`가 공통 DB를 v1→v2로 추가 이행한다. `src/ingest_store.py`는
  v2 센서 호환을 허용하며 `src/services/external_ingest.py`에서 선택 설정으로 연결했다.
  기존 센서 대기·고정 payload 보존, 이행/정규화 중 rollback을 검증했다.
- 실제 자식 프로세스 4개 종료 지점(T1 직후/T2 직후/발행 중/submitted 기록 후)에서 복구하고
  원본/업무/작업 ID와 행 수를 대조했다. 기록 복구만 수행하며 과거 경보는 자동 재발행하지 않는다.
- [시험 XML](evidence/event_persistence_slice_20260918.xml) **231 PASS / 실패·오류·SKIP 0,
  12.29초**. 신규 시험 31개와 기존 센서/공통 이벤트/관측/발행 회귀를 포함한다.
  Ruff 5파일·신규 Python 3파일 Black·앱 3파일 py_compile PASS. 최초 lint import 순서/
  신규 파일 포맷 지적은 수정 후 재검증했다. [검증 요약](evidence/event_persistence_validation_20260918.json).
- 실제 MQTT/PG·GPU·실장비·관제·운영 서비스에 연결하지 않았다. 전체 이미지 build와 운영 적용도
  하지 않았다. 기존 조회 DB와 새 공통 파일을 자동 이행하지 않는다. 기존 미커밋 작업은 보존했다.
- I13/I12는 일부 로컬 보완이며 OPEN 유지. 상위 MQTT ACK·영상 큐 전 접수·전달 worker가 남아
  **P2.2 IN_PROGRESS**다. 다음은 격리 브로커에서 접수 commit/ACK·단절·재전송 검증이다.
  계획 v0.7, DONE 5 / IN_PROGRESS 1 / READY 3 / VERIFY 7 / BLOCKED 2 / PLANNED 15.
  목표 일정·전체 완성률 추정은 유지한다. 실제 순개발 공수를 계측하지 않아 잔여 공수로 환산하지 않았다.
- 그래프 도구가 새 변경을 0개로 반환해 실제 소스·호출 경계·시험으로 검토했다. 온라인 FigJam과
  SVG/PNG 보드는 이번에 갱신하지 않았으며 안내에 최신 문서 버전과 차이를 표시했다.

### 2026-09-18 — P2.2 외부 MQTT 수신 ACK·격리 브로커 검증

- R03/R06, SDLC 구현·검증. [수신 ACK 보고서](MQTT_ACK_RECOVERY.md)에 변경 파일·옵션·실제
  저장/ACK 순서·재접속과 보장 범위를 기록했다. 고정 client_id·QoS 1·지속 세션·Paho 2 수동 ACK를
  외부 MQTT 선택 경로에 연결했다. 미지원 옵션을 자동 ACK로 폴백하지 않는다.
- handler 정상 반환 후 ACK하며, 저장 실패/ACK 오류 시 연결을 중단하고 소유 반복문에서
  같은 세션으로 다시 연결한다. 모든 토픽의 QoS 1 SUBACK를 확인해야 준비 완료가 된다.
  DB 스키마·업무 ID·설정 파일·의존성 파일은 이번에 바꾸지 않았다.
- 실제 Mosquitto 2.0.22/Paho 2.1.0 시험 7개: 정상/오류 격리 후 ACK, SQLite 실패 후 자동 복구,
  오프라인 대기, T1 전/후·ACK 전/브로커 ACK 수신 후 자식 프로세스 강제 종료를 검증했다.
  ACK 전 재전송과 ACK 후 재전송 없음, 재접수 2건일 때 업무 이벤트 1건을 대조했다.
- [최종 결과](evidence/mqtt_ack_final_20260918.xml) **253 PASS / 실패·오류·SKIP 0,
  26.63초**. 신규 단위 13개·실제 브로커 7개와 인접 모듈 회귀다. Ruff 6파일·Black 4파일·
  앱 3파일 py_compile PASS. [검증 요약·소스 해시](evidence/mqtt_ack_validation_20260918.json).
  수정 전 12개 실패와 1개 기존 동작 대조 PASS도 별도 보존했다.
- 시험 컨테이너는 network none·호스트 포트 없음·전용 Unix socket·64MiB/0.5CPU로 실행하고
  시험 후 종료/제거했다. 운영 MQTT/DB·GPU·실장비·관제에는 접근하지 않았다. 브로커 자체
  재시작/정전, 실제 TCP/TLS/ACL, 부하·장기 용량, 출력/관제 수신 ACK는 미검증이다.
- 직접 TLV Manager는 별도 코드이며 시간 기반 client_id/자동 ACK·바깥 JSON 오류 로그 처리로
  남아 있음을 확인했다. 다음은 이 수신 경계를 영속 보관/ACK에 연결하는 작업이다.
  **P2.2 IN_PROGRESS**, 계획 v0.8, 상태 집계·목표 일정·완성률 추정은 유지한다.
- 그래프가 변경 함수/영향 경로를 0개로 반환해 실제 소스 차이와 호출부·회귀로 검토했다.
  기존 staged 변경은 보존했고 일괄 commit하지 않았다. Figma 보드는 미갱신이며 구버전 안내만 갱신했다.

## 이후 작업 기록 양식

작업을 마칠 때 아래 항목을 실제 값으로 작성한다. 미실행 항목은 이유와 필요한
조건을 남긴다. 비밀값과 원본 개인정보는 붙이지 않는다.

| 기록 항목 | 작성할 내용 |
|---|---|
| 날짜·WBS·요구사항 | 실제 작업일과 작업 ID, R-ID |
| SDLC 단계·범위 | 분석/설계/구현/검증/적용/종료 중 현재 단계, 이번 작은 작업 |
| 완료 기준 | 이번 실행 카드의 검증 가능한 조건 최대 3개 |
| 변경·운영 반영 | 실제 파일과 이유, 미적용/적용 상태, 복구 근거 |
| 검증·증거 | 실행 명령, 환경·버전, 성공/실패/제외, 원자료 또는 문서 링크 |
| 실제 공수·잔여 | 순작업 시간, 외부 대기 경과시간, 남은 예상 공수 |
| 결정·차단·일정 영향 | 결정 근거와 관련 D/K ID, 해제 조건·담당·목표일 |
| 종료 상태·다음 행동 | WBS 상태와 맞추고 다음 작업 하나를 구체적으로 적음 |

완료·실패·차단·범위 변경이 생기면 같은 작업에서 WBS·이 기록·STATUS의 이슈를
갱신한다. 다음 사용자 요청까지 미루지 않는다.

매주 마지막 작업일에는 완료 항목, 실제/남은 공수, 차단, 다음 주 한 작업,
연말 목표 및 POC 일정 영향을 추가한다. 계획일은 [WBS](WBS.md)에,
실제 실행일과 결과는 이 문서에 남긴다.

### 2026-09-18 — 직접 TLV MQTT 원본·ACK·PG 복구 검증

- **P2.2 부분 완료 / 전체 IN_PROGRESS:** 직접 TLV MQTT bytes를 외부 JSON 해석 전에 보존하고
  공용 수동 ACK 구독기를 연결했다. 같은 접수 ID로 센서 파싱·PG 투영을 복구한다.
- MQTT 해석을 `mqtt/uplink.py`로 분리했다. 기존 Manager 형식 처리 함수는 공유하고,
  새 영속 모드에서 잘못된 JSON·UTF-8·중첩 구조·비유한 값·필수 필드를 격리한다.
- 고정 `AIOT_MQTT_CLIENT_ID_PREFIX`·Paho 2가 필요하다. 선택 모드의 설정 오류는 숨기지 않고,
  재접속은 main 소유 반복문에서 수행한다. Docker parser COPY에 공용 경량 MQTT 모듈을 포함했다.
- [최종 회귀 298 PASS / 실패·오류·SKIP 0](evidence/tlv_mqtt_final_20260918.xml), 133.13초.
  신규 단위·패키징 17개·통합 9개와 기존 PG 복구 19개·MQTT/저장/관측 회귀를 검증했다.
  Ruff 7파일·Black 4파일·앱 py_compile 5파일·관련 diff 공백 검사 PASS다.
- 실제 격리 Mosquitto/PostgreSQL로 T1 실패·오프라인 대기·T1 이후 prepare 실패·PG commit 응답
  불확실성과 4개 자식 프로세스 종료 경계를 확인했다. 복구 worker의 물리 출력 재생은 없다.
- I19 추가: 같은 접수 ID 재처리는 PG 중복이 없지만, ACK 유실로 별도 수신된 측정은 2건 보존된다.
  센서 생산자 안정 ID 계약 D02를 확인한 후 업무 중복 식별을 연결한다. 값이 같다고 임의 제거하지 않는다.
- 시험 초기 PG 소켓 설정 실패와 구독 준비/ACK 대기 시간 초과는 [상세 보고서](TLV_MQTT_RECOVERY.md)에
  원인·관측·수정 전 결과와 함께 남겼다. 해당 시험 시간은 처리량/지연 합격 기준이 아니다.
- DB 스키마·외부 API·운영 설정·실물 출력은 변경하지 않았다. 이미지 build·운영 적용·장기 부하·
  broker 재시작/전원 장애·관제 종단 ACK는 미검증이다. ACK는 원본 확보이며 종단 성공이 아니다.
- [센서/영상/EdgeX 역할 그림](TLV_MQTT_RECOVERY.md#5-센서영상edgex-역할-구분)을 추가했다.
  현재 TLV 수신은 parser-python이고 EdgeX Device Service 내부로 이전한 상태는 아니다.
- 다음 작업은 영상 큐 전 원본 접수 → 목적지별 전달 worker/ACK/재시도다.
  계획 v0.9로 갱신했으며 WBS 33개 상태 집계·목표 일정·설명용 전체 진척 추정은 유지한다.
- 문서 15개·로컬 링크 247개·WBS 33개 상태/의존성·공백 검사 PASS. 격리 시험 컨테이너는 모두 종료·제거했다.

### 2026-09-18 — 영상 큐 전 원본 접수·기록 복구 검증

- R03/R06, SDLC 구현·로컬 검증. **P2.2 영상 접수 항목 로컬 완료 / 전체 IN_PROGRESS**.
  [상세 보고서](VIDEO_INGEST_RECOVERY.md)에 변경 파일과 저장·복구 경계, 시험 결과를 기록했다.
- DeepStream/OpenCV의 발행 대상 이벤트를 큐 이전에 공통 DB로 접수하고 큐에는 접수 ID만 넣는다.
  `video_event_ingest.py`로 접수·정규화·기록 복구를 분리하고 기존 7개 앱 파일의 저장/큐/발행 경계에
  연결했다. DetectionEvent의 변환 오류도 원본 접수 뒤에 격리한다. 새 라이브러리는 추가하지 않았다.
- 큐 포화·T2 저장 실패 후 원본을 같은 접수 ID로 복구한다. 기록 복구는 물리 출력을 호출하지 않는다.
  발행 실패는 uncertain으로 보존하며 정상 반환 submitted도 broker/관제/장비 ACK로 간주하지 않는다.
  변환 후 NaN, 잘못된 중첩 구조, epoch 0, 목적지 설정 변경에 따른 원본 hash 변동을 보완했다.
- [최종 회귀](evidence/video_ingest_final_20260918.xml) **403 PASS / 실패·오류 0 / SKIP 5, 25.66초**.
  새 시험 26개에는 실제 자식 프로세스 종료 5지점(T1 후/큐 적재 후/T2 후/claim 후/발행 콜백 후)이 포함된다.
  SKIP 5개는 pyds가 없는 환경에서 실행할 수 없는 기존 Jetson 전용 시험이다.
  Ruff 9파일·Black 6파일·앱 py_compile 8파일·관련 diff 공백 검사 PASS.
  [검증 요약·소스 해시](evidence/video_ingest_validation_20260918.json)에 근거를 연결했다.
- `AIOT_INGEST_DB` 선택 모드에만 적용한다. 새 DB 스키마 버전·외부 API·운영 설정은 변경하지 않았다.
  v1 DB를 사용하면 기존 EventIngestStore의 v2 확장은 적용된다. 운영 배포·이미지 build·GPU/실장비·
  실제 MQTT 종단 ACK 시험은 하지 않았다. 이번 시험은 임시 SQLite와 대역 콜백을 사용했다.
- T1 직렬화·commit은 생산자 스레드에서 동기 실행한다. 발행 콜백 대기 중 다른 입력 접수는 검증했지만,
  실제 4카메라/전체 AI/매 프레임 30FPS·장기 부하·전원 장애는 별도 검증이 필요하다.
  공통 DB당 활성 영상 수신 프로세스 하나를 전제로 하며 분산 복구 lease는 아직 없다.
- 다음 작업은 목적지별 전달 worker의 lease·실제 ACK·재시도/미확정 상태 처리다. 센서 생산자 ID 계약
  D02/I19와 물리 경보 만료 정책도 남는다. I12/I17은 새 선택 경로의 부분 보완으로 기록하고 OPEN 유지한다.
- 계획 v0.10으로 갱신했다. WBS 33개 상태 집계·목표 일정·설명용 전체 진척 추정은 유지하며,
  순개발 시간을 계측하지 않아 잔여 공수로 환산하지 않았다. 기존 미커밋 변경은 보존했다.
  그래프의 변경 함수 0개 응답은 검증 근거로 삼지 않고 실제 소스·호출 경계·회귀를 확인했다.
  온라인 FigJam과 SVG/PNG 보드는 미갱신이며 최신 문서와의 버전 차이를 안내했다.
- 문서 16개·로컬 링크 274개·WBS 33개 상태/선행 의존성·공백 검사를 통과했다.

### 2026-09-18 — 기록 전달 worker·lease·PUBACK·재시도 검증

- R03/R06, SDLC 구현·격리 검증. **P2.2 기록 전달 모듈 로컬 완료 / 전체 IN_PROGRESS**.
  [상세 보고서](RECORD_DELIVERY.md)에 변경 파일·추가 스키마·전달 계약·적용 범위와 제한을 정리했다.
- canonical 이벤트의 기록 목적지별 작업과 상태를 함께 생성하고, lease token으로 짧게 점유한 뒤
  DB 밖에서 발행한다. 기존 물리 경보 held/uncertain 작업은 재실행하지 않는다. 같은 목적지의
  broker 주소/transport/TLS 사용 여부를 바꾸면 새 destination 버전을 요구한다.
- Paho 2·MQTT 3.1.1 QoS 1 PUBACK 확인 뒤 ACK 시각을 기록한다. rc=0이나 bool 반환만으로 성공을
  확정하지 않는다. 단절/ACK 유실/중간 종료는 같은 전달 ID·본문으로 재시도하며 늦은 이전 token은 차단한다.
  수신측 중복 저장 방지는 관제 계약에서 별도 검증해야 한다. 관제/실물 완료 ACK로 표시하지 않는다.
- 공통 DB v3는 targets/state/attempts 3개 테이블과 인덱스를 추가한다. 기존 테이블은 보존하며 이행
  실패 시 v2로 rollback한다. 센서/이벤트 writer의 v3 호환을 검증했다. 종전 v2 전용 코드로의 복귀는
  DB 백업/복구·공유 writer 버전 확인이 필요하다. 운영 DB·설정·서비스는 변경하지 않았다.
- [최종 회귀](evidence/record_delivery_final_20260918.xml) **427 PASS / 실패·오류 0 / SKIP 5, 30.90초**.
  신규 18개 단위/DB·6개 실제 MQTT 시험과 인접 회귀다. pyds 미설치로 Jetson 전용 5개만 제외했다.
  작업 생성/claim/PUBACK/ACK 저장 후 실제 자식 프로세스 종료 4곳을 검증했다.
  Ruff 6파일·Black 6파일·앱 py_compile 4파일 PASS.
- 실제 시험은 network none·호스트 포트 없음·64MiB/0.5CPU의 임시 Mosquitto·전용 Unix socket을
  사용했고 종료/자동 제거했다. 초기 import 경로 오류와 샌드박스/소켓 권한 문제를 수정한 뒤 검증했다.
  운영 MQTT/PG·GPU·실물 장치에 연결하지 않았다. [소스 해시·검증 요약](evidence/record_delivery_validation_20260918.json).
- 현재 서비스의 자동 시작 경로에는 연결하지 않았다. 독립 worker 호출을 검증한 범위이며 직접 TLV의
  PG 관측 연결, 관제 최종 저장 ACK, 장기 용량/부하, TCP/TLS/ACL, broker 정전은 미검증이다.
  매 전송 시도별 연결과 canonical scan 비용은 P2.4에서 측정한다. 전체 AI 4카메라 30FPS 기준은 유지한다.
- 다음은 직접 TLV 관측의 공통 레코드·기록 전달 연결이다. 센서 생산자 ID D02/I19를 계속 추적하고,
  관제 계약은 P1.4/P2.3, 물리 경보 재실행 정책은 P1.3/P3에서 처리한다. I13/I17은 부분 보완으로 OPEN 유지한다.
- 계획 v0.11, WBS 33개 상태 집계·목표 일정·기존 전체 진척 추정은 유지한다. 실제 순개발 공수는 미계측이다.
  그래프는 변경 함수 0개를 반환해 실제 소스와 DB/통합 시험으로 검토했다. 기존 미커밋 변경을 보존했고
  일괄 commit하지 않았다. 온라인 FigJam·SVG/PNG는 미갱신이며 문서와의 버전 차이를 안내했다.
- 문서 17개·로컬 링크 298개·WBS 33개 상태/선행 의존성·관련 diff 공백 검사를 통과했다.

### 2026-09-21 — 직접 TLV 공통 관측·기록 전달 연결, P2.2 종료

- R03/R06, SDLC 구현·검증·종료. **P2.2 DONE(선택 경로 로컬/격리 검증)**.
  [상세 변경·완료 기준 대조·잔여 인계](TLV_RECORD_DELIVERY.md)를 남겼다. 운영 반영 완료가 아니다.
- `sensor_record.py`에서 고정된 해석 원본을 기존 관측 변환기로 처리하고 공통 canonical/revision에
  저장한다. PG 저장과 독립적으로 실행해 DB 제약 거절 후에도 원본 기반 공통 기록을 전달한다.
  온습도·기울기의 실제 0/결측/오류, 측정·수신 시각과 품질을 구분한다.
- 이벤트 저장소의 transaction을 관측에도 재사용하고 기록 envelope는 observation_id로 식별한다.
  기존 영상/외부 이벤트의 event_id는 유지한다. 같은 접수 ID 복구와 별도 재수신은 구분한다.
  기존 저장 설계의 ingest_id 사용 규칙에 따라 서로 다른 접수를 값으로 합치지 않는다.
- 기존 영속 모드에서 센서 서비스가 공통 관측 worker를 시작/종료하도록 연결하고 parser COPY를
  보완했다. 앱/빌드 5파일·시험 3파일 변경. 신규 스키마 버전/PG 컬럼/환경변수/라이브러리는 없다.
  기존 v1→v2/v3 추가 이행을 재사용한다. 기록 전송 worker의 자동 서비스 실행은 P2.3에 남긴다.
- 신규 11개 단위/SQLite·7개 파서/통합 시험과 기존 인접 회귀를 검증했다.
  [최종 JUnit](evidence/sensor_record_final_20260921.xml) **490 PASS / 실패·오류 0 / SKIP 5, 123.47초**.
  제외 5개는 pyds가 없는 환경의 Jetson 전용 시험이다. Ruff 7파일·Black 6파일·앱 py_compile 4파일 PASS.
- 실제 자식 프로세스를 projection/canonical/job/ACK commit 뒤 4지점에서 종료했다.
  같은 접수의 PG 각 테이블 1행·관측/revision/job 1건·실제 MQTT 수신/PUBACK를 대조했다.
  PG 거절 후 전달·관측 commit rollback/재시도·동시 처리·서비스 종료·분리 패키징 import도 검증했다.
- 최초 PG 시험 환경은 이미지 초기화의 기본 소켓 누락으로 실패했다. PGHOST만으로 해결되지 않아
  기본/시험 소켓을 함께 열었다. 서비스 시작 시험의 반복 초기화/조회 잠금은 읽기 전용 확인으로 수정했다.
  실패 XML과 재검증을 보존했다. [시험 환경·실패 이력·소스 해시](evidence/sensor_record_validation_20260921.json).
- 격리 Mosquitto·PG 컨테이너는 network none·호스트 포트 없음·전용 Unix socket으로 실행했다.
  시험용 컨테이너를 모두 종료/제거하고 잔여 없음 확인. 운영/실장비·GPU 부하·이미지 빌드 미실행이다.
- 기존 WBS 세 완료 기준을 충족해 P2.2를 닫았다. I13/I14/I17은 새 경로 보완으로 기록하고 OPEN 유지한다.
  I19 생산자 재수신 식별은 D02/P4.1/P1.3으로 인계하되 해결했다고 표시하지 않는다.
  관제 저장 ACK/조회는 다음 P1.4→P2.3, 장기 용량/scan/경합은 P2.4, 출력 정책은 P1.3/P3 범위다.
- 계획 v0.12, **DONE 6 / IN_PROGRESS 0 / READY 3 / VERIFY 7 / BLOCKED 2 / PLANNED 15**.
  다음 P1.4는 READY·미착수다. 연말 목표 일정·설명용 진척 추정은 유지하고 미계측 시간을 공수로 환산하지 않았다.
  기존 미커밋 변경과 과거 검증 파일을 보존했다. 그래프의 변경 함수 0개 응답은 실제 검토의 한계로 기록했다.
  온라인 FigJam·SVG/PNG는 이전 스냅샷이며 최신 문서와의 차이를 안내했다.
- 문서 18개·로컬 링크/앵커 332개·WBS 33개 상태/선행 의존성/순환·공백 검사를 통과했다.
  관련 `git diff --check`도 PASS다. 테스트 수를 전체 프로젝트 완성률로 환산하지 않았다.

### 2026-09-21 — 공유 GPT 대화의 다중 카메라 설계 적용 검토

- 사용자 요청: 다음 개발 전 공유 질문/답변을 실제 프로젝트에 적용할 수 있는지 검토.
  [검토 보고서](MULTICAMERA_ARCHITECTURE_REVIEW.md)에 질문 7종·코드·실행 컨테이너·공식 문서의 차이를 정리했다.
- 기존 코드에 pyds·nvinfer/TensorRT·서로 다른 모델 입력 크기·leaky 출력/preview 큐가 있다.
  컨테이너 pyds 1.2.0 import, nvinfer/nvurisrcbin 7.1.0을 확인했다. 이전 5 SKIP는 로컬 .venv의
  pyds 미설치이며 프로젝트 미구현이 아니다. deepstream-app이 PATH에 없어 plugin/SDK 경로로 보완 확인했다.
- 원문 DS 9.1/DGX Spark/외부 Triton/카메라별 RTMP와 현재 7.1/Jetson/로컬 엔진/RTSP publish는 다르다.
  nvunixfd는 현재도 registry에 있으나 0.0.1 버전의 실제 IPC/메타/버퍼 수명 호환은 미검증이다.
  PyServiceMaker·GstInterpipe·프로세스 전면 분리를 즉시 도입하는 결정은 하지 않았다.
- I20 등록: 소스별 ERROR/EOS가 전체 파이프라인 stop/start로 이어지는 코드 경로를 확인했다.
  한 입력 장애 시 다른 카메라의 처리 유지·출력 정체 전파는 P5.1/P6.3의 실제 격리 시험으로 검증한다.
- Primary interval=1 등의 컨테이너 환경값을 확인했다. 실행 요소/실제 완료 FPS 측정과 구분하며
  매 프레임 30FPS 목표를 프레임 생략으로 달성 표시하지 않는다. 기존 I04/I07 유지.
- preview 캐시의 CPU 후처리 연결과 영상 T1 동기 commit을 고려해, 단순 큐 축소/전체 DB 비동기화가
  모델 입력·원본 보존 계약을 바꾸지 않도록 검토 조건을 남겼다.
- 코드/설정/DB 수정·서비스 재시작·신규 추론 부하·카메라/출력 장애 주입은 없다. 기능 시험을 새로
  실행하지 않았으며 성능 개선 수치·격리 합격을 주장하지 않는다. [증거·소스 해시](evidence/multicamera_architecture_review_20260921.json).
- 계획 v0.12와 WBS 상태·다음 P1.4 READY를 유지한다. 보조 검토를 새 개발 완료 건수에 더하지 않는다.

### 2026-09-21 — P1.4 관제 전달·계측 내부 계약 완료

- 사용자 승인에 따라 P1.4 한 항목을 진행했다. R04/R10, SDLC 설계·모형 검증·종료.
  [관제 계약](MONITORING_DELIVERY_CONTRACT.md)에 기존 event/observation envelope, 전달 범위/ID,
  관제 DB commit ACK, 중복/내용 충돌, 조회·재전송·고정 목록 누락 대조와 단계별 계측을 정리했다.
- 현행 record worker는 PUBACK 후 submitted로 종료한다. 관제 ACK·최초 wire bytes/hash 고정·
  별도 상태/재전송·서비스 자동 실행·조회 API는 P2.3 구현 대상으로 명시했다. 계약을 구현으로 표시하지 않는다.
- 기존 `record.source_record_id`와 canonical 업무 키를 구분하고, received_at 기반 증분만으로
  늦은 정규화 기록을 놓치지 않도록 고정 snapshot과 다음 회차 전체 대상 재대조를 정의했다.
- 현행 RecordDeliveryStore가 만든 센서/이벤트 envelope를 임시 SQLite 수신 모형으로 검증했다.
  정상 저장, 장부 insert 실패 rollback, commit 후 ACK 유실/재조회, 같은 ID 재시도/내용 충돌,
  잘못된 ACK·JSON·ID 거절, snapshot 도중 과거 시각 신규 기록과 건수만 같은 누락을 확인했다.
- [JUnit](evidence/monitoring_contract_20260921.xml) **55 PASS / 실패·오류·SKIP 0, 47.89초**.
  Ruff·Black check·py_compile 각 1파일 PASS. 첫 실행의 예제 destination 인자 누락(7 PASS/48 setup ERROR)을
  수정하고 초기 XML을 보존했다. 앱 결함 수정·새 기능 TDD 실패로 계산하지 않는다.
- WBS P1.4를 내부 계약 완료로 닫고 P2.3을 READY로 전환했다. '지연 상한'은 계측 정의와
  결정 책임/기한을 명시한 범위다. 실제 수치 D04/제품 D06과 그 수치 검증 P2.4/P6, P0.2는 미완료로 유지한다.
  I10 BLOCKED·I13/I17 OPEN 유지. 최종 ACK·인증·API/lifecycle·실제 장애 복구·화면 표시는 구현/시험 전이다.
- 계획 v0.13, **DONE 7 / IN_PROGRESS 0 / READY 3 / VERIFY 7 / BLOCKED 2 / PLANNED 14**.
  다음 P2.3은 READY·미착수다. 목표 일정·전체 프로젝트 추정은 변경하지 않았다. 실제 순개발 공수는 미계측이다.
- 변경 범위는 계약·문서 예제/증거·WBS/진행/이슈/목차/시각화 버전 안내다. 앱·DB 스키마·설정·
  실행 서비스·GPU·실장비 변경은 없다. 온라인 FigJam/SVG/PNG는 구버전 상태를 표시했다.
  [검증 요약·해시](evidence/monitoring_contract_validation_20260921.json)에 문서 정합성 결과도 기록한다.
- 문서 20개·로컬 링크/앵커 370개·WBS 33개 상태/선행 의존성/순환·공백 검사를 통과했다.
  관련 `git diff --check`도 PASS다. 미추적 문서는 별도 링크/공백 검사에 포함했다.

### 2026-09-21 — P2.3 착수·관제 수신 저장/ACK/재조회 1차 구현

- R04/R10, SDLC 설계·구현·검증. P2.3을 IN_PROGRESS로 전환하고 수신 모듈을 먼저 구현했다.
  [변경·검증·잔여](MONITORING_RECEIVER.md). WBS 전체 완료로 승격하지 않는다.
- 신규 앱 `monitoring_contract.py`/`monitoring_receiver.py`, 시험 3파일. 별도 consumer DB에서
  고정 consumer/origin/destination·업무 레코드·전달 장부·오류 원본을 관리한다.
  원본 bytes hash와 식별자를 확인하고 레코드/장부의 commit 성공 뒤에만 저장 ACK를 반환한다.
- ACK 유실 후 같은 delivery_id 재조회/재수신, 동시 중복, 서로 다른 origin, 동일 ID의 내용 충돌,
  잘못된 JSON/비정상 수치·문자·버전/ACK, DB 읽기·commit·격리 실패를 검증했다.
- 기존 센서 worker/record store가 만든 센서 관측과 AI 이벤트를 수신 DB에서 대조했다.
  실제 0/결측/원래 시각 보존, source broker ACK 미변경, 물리 경보 held 유지 확인.
  레코드/장부 insert 뒤 commit 전과 commit 뒤 ACK 전, 실제 자식 프로세스 종료 2곳을 시험했다.
- 신규 **28 PASS**, [인접 회귀 포함 최종](evidence/monitoring_receiver_final_20260921.xml)
  **158 PASS / 실패·오류·SKIP 0, 62.88초**. Ruff·Black check·py_compile 각 5파일 PASS.
  초기 잘못된 Unicode 예제 생성의 수집 오류·모듈 미구현 실패·import 순서 검사 실패를 수정했다.
  예제 수집 오류와 구현 전 기능 실패를 구분하고 초기 XML을 보존했다.
- 신규 파일의 변경 그래프는 함수 0개를 반환했다. 실제 소스와 DB/종료 시험으로 보완 검토했다.
  incremental-implementation 스킬의 선택적 DoD 부록은 설치 경로에 없어 프로젝트 SDLC/완료 기준을 적용했다.
- source 공통 DB v1~v3/브로커 ACK/입력/물리 출력 코드는 변경하지 않았다. 새 DB는 임시 시험 경로만
  사용했고 운영 DB·설정·서비스·GPU·실장비에는 적용하지 않았다. 신규 라이브러리/공개 endpoint는 없다.
- 다음은 source binding·최초 wire bytes/hash·최종 ACK 상태 영속화, PUBACK 이후 조회/자동 재전송이다.
  snapshot·누락 대조·지연 계측·서비스 실행 연결도 남는다. 실제 제품 D06/지연 수치 D04 미정 유지.
  I10 BLOCKED·I13/I17 OPEN, 목표 일정/전체 완성률 추정은 그대로다. 실제 순개발 공수는 미계측이다.
- 계획 v0.14, **DONE 7 / IN_PROGRESS 1 / READY 2 / VERIFY 7 / BLOCKED 2 / PLANNED 14**.
  [검증 요약·파일 해시](evidence/monitoring_receiver_validation_20260921.json)를 추가했다.
  온라인 FigJam/SVG/PNG는 이전 스냅샷이며 문서와의 버전 차이를 안내했다.
- 문서 21개·로컬 링크/앵커 387개·WBS 33개 상태/선행 의존성/순환·공백 검사를 통과했다.
  신규 소스/시험 공백과 관련 `git diff --check`도 PASS. P1.4 증거에 있던 기존 src 4파일의 해시는 동일하다.

### 2026-09-21 — P2.3 송신 상태·관제 ACK 영속화·조회/재전송

- [송신 모듈 보고서](MONITORING_SENDER.md): source origin/consumer/endpoint 등록, 최초
  wire bytes·ID·hash 고정, 관제 ACK와 broker PUBACK 분리 저장을 구현했다.
  PUBACK 이후에도 조회하고 미저장이면 같은 본문을 재전송한다. ACK 검증과 DB commit 후 완료한다.
- source DB v4 확장을 추가했고 v4 이행 실패·전송 준비 실패의 rollback을 시험했다.
  기존 writer의 v4 지원, 기존 broker worker의 관제 destination claim 방지 최소 수정을 했다.
  이미 실행 중인 구버전 코드는 보호되지 않으므로 적용 전 모든 writer/worker 호환 전환이 필요하다.
- 조회 장애·잘못된 ACK·ACK 저장 실패·lease 만료·동시 claim을 시험했다.
  실제 프로세스 종료 5경계 후 동일 ID/bytes/hash·수신 record/장부 각 1건·물리 경보 held를 확인했다.
- 실제 격리 Mosquitto에서 센서/영상의 PUBACK 후 늦은 수신·재전송·관제 ACK를 검증했다.
  broker는 네트워크/포트 없이 임시 Unix 소켓만 사용했고 시험 후 컨테이너를 종료했다.
  ACK 조회는 로컬 모형 DB이며 실제 관제 인증/HTTP 연동은 아니다.
- [최종 회귀](evidence/monitoring_sender_verified_20260921.xml) **187 PASS / 실패·오류·SKIP 0,
  116.48초**, 신규 23개 포함. Ruff·Black check·py_compile 각 8파일 PASS.
  초기 MQTT 실패는 샌드박스/임시 소켓 권한 문제로 확인해 보정했고 XML을 보존했다.
  변경 그래프는 8파일/함수 0개로 현재 소스와 시험으로 검토했다.
- 운영 DB 이행·서비스 재시작·설정 변경·GPU/실장비 시험은 하지 않았다. 신규 라이브러리는 없다.
  다음은 snapshot 누락 대조·지연/적체 계측이며 서비스 시작/종료·통신 어댑터 연결도 남는다.
- 계획 v0.15. P2.3 IN_PROGRESS, **DONE 7 / IN_PROGRESS 1 / READY 2 / VERIFY 7 / BLOCKED 2 / PLANNED 14**.
  D04/D06 미정·I10 BLOCKED·I13/I17 OPEN과 연말 목표를 유지한다.
  [검증 요약·파일 해시](evidence/monitoring_sender_validation_20260921.json)에 근거를 남긴다.
  FigJam/SVG/PNG는 이전 버전이며 시각화 안내에 문서와의 차이를 갱신했다.
- 문서 22개·로컬 링크/앵커 409개·WBS 33개 상태/의존성/순환·공백 검사를 통과했다.
  변경 파일 Ruff·Black·컴파일과 관련 `git diff --check`도 PASS다.


### 2026-09-22 — P5.1 I24 인물별 자세 입력·캐시 분리 로컬 완료

- [구현·검증 보고서](POSE_TRACK_ISOLATION.md): 서로 다른 명시적 추적 ID의 자세가
  한 모델 입력에 섞이던 문제를 수정했다. 같은 카메라의 다른 사람에게 캐시·연속 확정 횟수를 재사용하지 않는다.
- 임시 ID 부여 직후 자세를 접수하고, 같은 프레임·bbox의 유일한 PERSON을 후보에 연결한다.
  이전 세대·후보 이후 프레임·다른 인물 결과를 확정 근거에서 제외한다.
  프레임 역행·카메라 제거·파이프라인 재생성 시 기록을 초기화한다.
- 앱 5파일·시험 5파일 변경, 새 라이브러리·DB 스키마·모델/임계값 변경 없음.
  내부 metadata에 pose_scope가 추가된다. 실제 추적기 ID 오류·모든 재연결 탐지까지 해결한 것은 아니다.
- [JUnit](evidence/pose_track_isolation_20260922.xml): **291 PASS / 0 FAIL / 5 SKIP**, 신규 20개 포함.
  5 SKIP은 로컬 pyds 필요 시험이다. Ruff·Black 변경 범위/신규 파일·컴파일 검사를 통과했다.
  [합성 대조](evidence/pose_track_isolation_example_20260922.json)에서 2인 6개 기록을 각 3개씩 분리했다.
  최종 대조에서 작업 범위 외 `src/config/config.py` 변경을 확인해 보존하고,
  [현재 작업 트리 회귀](evidence/pose_track_isolation_current_tree_20260922.xml)를 재실행했다. 같은 291 PASS / 5 SKIP, 34.11초다.
- [모델 metadata](evidence/pose_track_model_contract_20260922.json)는 디스크 artifact만 확인했다.
  실제 모델 추론·GPU·실영상 평가·운영 AI 재시작·실장비 명령은 수행하지 않았다.
  I24는 FIXED_LOCAL, I07/I20은 OPEN, P5.1은 IN_PROGRESS로 유지한다.
- WBS와 사내 HTML/PDF v0.31을 갱신했다. **DONE 9 / IN_PROGRESS 1 / READY 0 /
  VERIFY 7 / BLOCKED 3 / PLANNED 13**. [종합 검증](evidence/pose_track_isolation_validation_20260922.json).
  대조 중 이 문서 상단의 오래된 v0.15 요약을 확인해 WBS와 모듈별 근거에 맞춰 최신화했다.
  과거 작업 기록은 보존한다.
- 다음 작업은 남은 Python 모델 실행/캐시 계측과 입력 품질·단절 경계 검증이다.
  실영상 인물 추적·모델 정확도와 운영 활성화는 별도 검증을 남긴다.


### 2026-09-22 — v0.32 P5.1 inline RF 실행·캐시 계측

- [기존 계측 보고서](MODEL_INFERENCE_METRICS.md)에 RF 호출·완료·실패·경과 시간·캐시와 요청 결과의 의미를 추가했다.
- 앱 3파일·기존 시험 2파일 변경. 관련 183 PASS / 5 SKIP(신규 6개), [JUnit](evidence/inline_rf_metrics_20260922.xml).
- 모델 호출 실패와 반환 후 변환 실패, 오래된 세대의 결과 폐기를 구분한다. 입력 부족/캐시는 새 모델 실행으로 세지 않는다.
- WBS DONE 9/33, P5.1 IN_PROGRESS, I07 OPEN 유지. 운영 AI 재시작·모델/DB/실장비 변경 없음.
- 기존 사내 진행판을 v0.32로 갱신한다. 다음은 TCN 등 잔여 Python 계측과 입력 품질·단절 검증이다.
- 종료 확인: Ruff·변경 범위 Black·컴파일 6파일 PASS. WBS/JSON/HTML 33행 일치, 사내 게시 HTML/PDF bytes 일치, PDF 개요 화면 확인.


### 2026-09-23 — v0.33 P5.1 TCN 보조 프로세스 계측

- 기존 앱 3파일·시험 2파일에 실행/실패/시간 초과/경과 시간/출력 해석 카운터와 stats·Prometheus 연결을 추가했다.
- [검증/의미/다음 작업](MODEL_INFERENCE_METRICS.md), [JUnit](evidence/temporal_metrics_20260923.xml): 신규 7개 포함 190 PASS / 5 SKIP.
- 프로세스 종료는 실제 TCN 윈도 추론 완료 수와 다르며 카메라별 수치로 추정하지 않는다.
- 이전 SKIP 원인 설명 정정: pyds는 설치되어 있고 `.venv`에서 gi를 찾지 못했다. 이번 환경 변경 없음.
- P5.1 IN_PROGRESS, DONE 9/33, I07 OPEN. 운영 재시작·실장비 출력 없음. 사내 진행판 v0.33 갱신.


### 2026-09-28 — v0.34 P5.1 로컬 GI 복구

- `.venv`에 시스템 GI 링크 하나 추가, pyds 재설치 없음. 기존 미실행 5개 시험 모두 통과.
- [환경/복구/검증](MODEL_INFERENCE_METRICS.md), [인접 회귀](evidence/local_gi_regression_20260928.xml): 148 PASS / 2 SKIP.
  SKIP 2개는 DeepStream 미설치 전용 시험이다. 테스트 1파일의 오해 소지가 있는 안내 문구도 정정했다.
- 운영 재시작·모델 변경·카메라 연결 없음. I07 OPEN, P5.1 IN_PROGRESS, WBS DONE 9/33 유지.
- 주간 실행안(하루 6시간×5일 가정): 월 GI 복구/잔여 범위 확인, 화 잔여 모델 계측,
  수 입력 품질·단절 검증, 목 적용/복구안과 합의된 운영 점검, 금 P5.1 완료 조건 판정.
  조건 충족 시 P5.2 착수하며 금요일 완료를 보장하지 않는다. 외부 D02/D04/D06/D07/D08도 확인 필요.
- 종료 확인: 시험 파일 Ruff·관련 공백 검사 PASS, WBS/JSON/HTML 33행 및 게시 HTML/PDF bytes 일치, 로컬 문서 링크 확인.


### 2026-09-28 — v0.35 Copilot 변경 확인 후 TCN 보완

- 최근 커밋의 특징 캐시 재사용·학습 입력 검사·색상/의상 계측을 보존하고 [검토 결과](MODEL_INFERENCE_METRICS.md)에 범위를 기록했다.
- 요구 연속 구간을 입력 수에 맞춰 낮추던 동작과 미보고 실행 수를 1로 추정하던 계측을 보완했다.
  입력 부족/미확인을 정상이나 낙상 확정으로 확대하지 않는다.
- [최종 회귀](evidence/copilot_review_tcn_20260928.xml) 신규 8개 포함 284 PASS / 2 SKIP. 로컬 시험이며 실영상 정확도 검증은 아니다.
- WBS DONE 9/33·P5.1 IN_PROGRESS·I07/I20 OPEN 유지. 운영 재시작·모델/DB 변경 없음.
- 다음 작업은 입력 품질·단절/복구 경계다. I20 미식별 오류/EOS 카운터의 미연결도 포함한다.
- 게시 확인: v0.35 HTML/PDF가 생성본과 bytes 일치, WBS/JSON/HTML 33행 및 로컬 문서 링크 검증.


## 2026-09-28 — v0.36 / I20 입력 오류·재시작 계측

- 미식별 ERROR/EOS 카운터를 버스 처리 경로에 연결하고 식별 오류도 같은 경계에서 1회 집계한다.
- stop/start 예외를 명시적 실패로 반환하여 running=True가 남아도 성공으로 세지 않는다.
- 전체 종료·재시작 요청/거절·완료/실패·누적 실행 시간을 기존 stats와 Prometheus로 노출한다.
- 신규 13개 포함 **134 PASS / 2 SKIP**, 기존 stats 조회 시험 보강. [JUnit](evidence/i20_metrics_20260928.xml).
- Ruff 통과. 운영 AI/실물 출력 변경 없음. I20 OPEN·I07 OPEN·P5.1 IN_PROGRESS, DONE 9/33 유지.
- 다음: 입력 품질 경계 점검과 검토 가능한 운영 적용/복구·단절 시험 묶음 준비.
- 게시 검증: v0.36 HTML/PDF HTTP 수신 bytes 일치, WBS 33행·스냅샷·HTML 상태 대조와 문서 링크 확인 통과.


## 2026-09-28 — v0.37 / 입력 수치 경계·적용 검토 준비

- 잘못된 Pose 수치/배열/크기의 16개 재현 시험이 수정 전 모두 실패했다. 문자열 수치·같은 bbox의 scope 오연결을 추가해 신규 19개로 보완했다.
- `src/core/ai/_falldata_aux.py`에서 잘못된 인물 입력만 제외하고 다른 인물의 정상 처리와 기존 시간창 분리를 유지한다.
- 기존 `tests/test_falldata_aux.py`와 인물 분리·낙상 정책·processor 회귀: **197 PASS / 2 SKIP**, Ruff·컴파일 통과. [JUnit](evidence/input_quality_20260928.xml).
- 운영 컨테이너는 09-17 08:45:46 KST 시작 상태 유지, 호스트 src bind mount 확인. 재시작은 누적 변경 전체에 영향을 줌을 [적용 준비](VIDEO_INFERENCE_CONTRACT.md)에 명시했다.
- `data/runtime/p51_review_20260928_v037/`에 현재 Python 321파일 해시·압축 보존본을 만들고 내용 해시 대조 완료. 이전 운영 프로세스 코드 복구본과 구분한다.
- 운영 재시작·모델/설정/DB 변경·실물 출력 없음. I25 FIXED_LOCAL, I20/I07 OPEN, P5.1 IN_PROGRESS, DONE 9/33 유지.
- 다음: 격리 실행 구성·복구 기준 확정 후 영상/단절 시험. 저신뢰 관절·허용 간격은 D07/학습 조건과 함께 확정한다.
- 게시 검증: v0.37 HTML/PDF HTTP bytes 일치, WBS 33행·상태·JUnit·문서 링크 및 후보 321파일 현재 해시 대조 통과.


## 2026-09-28 — v0.38 / 격리 실행·복원본 재실행

- 사용자 실행 요청에 따라 v0.37 보존본을 candidate/restored 두 경로에 각각 복원하고 321파일 해시를 모두 대조했다.
- 기존 `benchmark_deepstream_primary.py` 재사용. 네트워크 none·외부 포트 없음·소스/모델/영상 읽기 전용·개별 output·180초 실행 제한의 별도 컨테이너에서 실제 디코딩/Primary 추론 실행.
- 로컬 영상 1채널, 1280×720 mux, batch 1, interval 0, warmup 1초+측정 약 3초. candidate 190 / restored 215 tensor 메타 프레임, 두 실행 모두 오류 0. 정확도/전체 모델 성능 합격은 아님.
- 복원본 격리 회귀 **225 PASS / 2 SKIP**. 테스트 소스는 별도 읽기 전용, 임시 파일은 /tmp, 새 패키지 설치 없음. [JUnit](evidence/isolated_restored_tests_20260928.xml).
- 초기 읽기 전용 마운트 대상·UID·pytest 의존성·tmp_path 작업 폴더 오류를 격리 구성에서 보완했다. 애플리케이션 소스 수정 없음.
- 운영 시작 시각 유지·재시작 0회·healthy, 전후 프레임 카운터 28,513,894→28,535,555. 순간 지연/무중단을 연속 측정한 것은 아님.
- 모델/설정/입력 해시 동일, 시험 컨테이너 잔여 0. [실행 근거](evidence/isolated_execution_20260928.json).
- I07/I20 OPEN, P5.1 IN_PROGRESS, DONE 9/33 유지. 다음은 전체 앱 격리 구성과 2입력 단절/복구 시험.
- 게시 검증: v0.38 HTML/PDF HTTP bytes 일치, WBS 33행·상태·JUnit·문서 링크 대조 통과.


## 2026-09-28 — v0.39 / 실제 앱 2입력 단절·선택 재연결

- `main.py`→실제 DeepStreamProcessor와 두 로컬 RTSP 입력으로 시험. Pose 후보 프로필, 외부 MQTT/실물 출력 미연결.
- 기본 Pose 엔진의 batch1 제한으로 첫 앱 시작 실패. 이전 2채널 시험 근거가 있는 batch1~4 후보 엔진을 시험 복사본에만 사용했다.
- 기본 무수신 재연결 0: 정상 입력은 진행했지만 중단 입력은 재발행 후 30초간 미복구. source ERROR/전체 재시작 카운터도 증가하지 않음.
- `src/core/_deepstream_source_manager.py`에 `DS_RTSP_RECONNECT_INTERVAL_SEC` 선택 설정 추가. 기본 0, RTSP에만 적용. 기존 테스트 확장, **140 PASS / 2 SKIP**, Ruff·컴파일·공백 검사 통과.
- 3초 시험은 초기화 중 반복 재연결로 실패. 15초 시험은 20초 발행 중단 후 재발행 약 14.859초에 프레임 재개. 정상 입력은 중단/복구 구간 +496/+974프레임, 전체 재시작 0.
- [실측 비교](evidence/rtsp_reconnect_comparison_20260928.json) · [최종 표본](evidence/rtsp_reconnect_samples_20260928.jsonl) · [JUnit](evidence/rtsp_reconnect_20260928.xml).
- 운영 AI 시작 시각 유지·restart 0·healthy, 전후 프레임 +40,337. 시험 컨테이너 잔여 0, 운영 모델 해시 동일. 운영 설정/서비스 재시작 없음.
- I20 OPEN·I07 OPEN·P5.1 IN_PROGRESS, DONE 9/33 유지. 다음은 native 재연결 관측과 입력 세대/캐시 초기화 검증.
- 게시 검증: v0.39 HTML/PDF HTTP bytes 일치, WBS 33행·상태·JUnit·문서 링크 대조 통과.


## 2026-09-28 — v0.40 / native 재연결 세대·캐시 격리

- 실제 CLI/2개 로컬 RTSP 시험에서 reset 신호 2개가 도착해도 프레임 번호는 증가하고 이전 Pose 101개가 남는 문제를 재현했다. 재연결 성공과 캐시 격리는 별도 조건이다.
- 프레임 처리와 같은 출력 pad에 직렬화된 reset 관찰을 연결했다. 해당 카메라의 Pose 세대·기록/inline 결과·임시 추적 ID·추적/위반/디바운싱·얼굴/컨텍스트 캐시를 정리하며 카메라 등록은 유지한다.
- Prometheus에 `source_stream_reset_events`/`source_stream_reset_unidentified`를 추가. 신호 수이며 재연결 시도/성공 횟수로 해석하지 않는다.
- 수정 후 실제 앱: reset 직전 Pose 기록 90개 제거, 세대 1→3→4; 첫 복구 표본은 frame 182의 기록 1개만 존재. 정상 입력 세대 2 유지·중단/복구 구간 +556/+1006프레임, 전체 재시작 0.
- 기존 테스트 fixture 2곳의 새 초기화 의존성을 보완. 신규 10개 포함 **258 PASS / 2 SKIP**, Ruff·컴파일 통과. [JUnit](evidence/native_reset_20260928.xml) · [전후 실측](evidence/native_reset_20260928.json).
- 운영 AI 시작 시각 09-17 08:45:46 KST 유지·restart 0·healthy, 시험 컨테이너 잔여 0. 운영 설정/서비스 재시작·실물 출력 없음.
- native object meta는 비어 있어 임시 ID 경로만 관찰. RF 파일은 시험에서 의도적으로 없는 경로로 설정해 실제 Pose 버퍼 경계만 확인했으며, RF/TCN 정확도·얼굴/의상 비동기 결과·운영 무지연 합격은 아님.
- I20/I07 OPEN·P5.1 IN_PROGRESS, DONE 9/33 유지. 다음: 얼굴·의상 비동기 작업의 재연결 세대 검증.
- 게시 검증: v0.40 HTML/PDF HTTP bytes 일치, WBS 33행·상태·JUnit·문서 링크 대조 통과.


## 2026-09-28 — v0.41 / 얼굴·의상 비동기 재연결 경계

- 기존 worker는 작업의 입력 세대를 갖지 않았고 얼굴 캐시·의상 smoothing/DB 갱신이 반환 전 실행됐다. 최종 enqueue만 검사해서는 이전 결과 반영을 막을 수 없는 경로를 확인했다.
- `FaceContextTask.generation`과 worker의 세대 확인/반영 잠금을 추가. 추론은 잠금 밖에서 실행하고 캐시·snapshot/crop·DB·이벤트 반영 시 세대를 확인한다. native reset·카메라 제거·파이프라인 재생성에 같은 초기화를 연결했다.
- 의상 smoothing·대표 crop 경로·쿨다운을 카메라별 제거한다. 기존 로그/조건 매칭 쿨다운에 camera ID가 없어 같은 track ID를 공유하던 문제(I26)를 카메라/종류별 key로 분리했다.
- 신규 9개: queue 대기/얼굴 추론/의상 추론 중 reset × 대상/다른 카메라, 카메라별 상태 정리와 로그·매칭 쿨다운 분리. Event로 추론을 대기시킨 실제 스레드 시험에서 reset 완료 후 구작업 반영 차단·새 작업 재개 확인.
- 이번 인접 회귀 **211 PASS / 2 SKIP**, Ruff·컴파일 통과. 이전 258개와 선택 범위가 다르다. [JUnit](evidence/context_generation_20260928.xml) · [범위·파일 해시](evidence/context_generation_20260928.json).
- 모델 출력·DB insert는 시험 대역이다. 실제 모델/영상/DB 부하 시험은 아니다. 이미 반영된 과거 DB·스냅샷은 보존한다. commit 구간에는 저장 I/O도 포함되어 느린 저장 중 reset 대기 시간은 아직 미측정이다.
- 운영 AI started_at 2026-09-16T23:45:46.903505745Z·restart 0·healthy 확인. 운영 재시작·설정·DB 스키마 변경·실물 출력 없음.
- I26 FIXED_LOCAL, I20/I07 OPEN, P5.1 IN_PROGRESS·DONE 9/33 유지. 다음은 P5.1 종료 점검이며 모델 품질·전체 부하·지속 운전은 해당 후속 WBS에서 수행한다.
- 게시 검증: v0.41 HTML/PDF HTTP bytes 일치, WBS 33행·상태·JUnit·문서 링크·변경 파일 해시 대조 통과.


## 2026-09-28 — v0.42 / 프레임 출처·PTS·종료 점검

- 요청 카메라가 없을 때 첫 카메라 preview를 반환하고 reset 후 기존 이미지가 남는 결함 2개를 수정 전 재현(2 FAIL)했다. fallback 제거·해당 카메라 preview/식별 정보 삭제로 보완했다.
- appsink에서 native 단일 frame/batch_id 0·알려진 source ID만 수용. camera/frame 번호·원본 source PTS·변환 buffer PTS·수신 monotonic/wall time을 별도 저장하며 PTS를 촬영 UTC로 바꾸지 않는다.
- 식별 불가/다중 frame 샘플 거절 및 저장 수를 Prometheus로 노출. FPS 제한으로 제외된 샘플은 이전 이미지를 보조 버퍼에 다시 넣지 않는다. 카메라별로 분리되지 않은 원시 clip 버퍼는 단일 입력에서만 사용한다.
- 실제 단일 RTSP 후보 실행: preview callback 65건, 마지막 scrape 저장 62건·식별 거절 0. 관측 시점 차이이며 유실 수로 해석하지 않는다. 14개 preview 표본에서 source PTS와 변환 buffer PTS가 서로 달랐다.
- batch2 + preview 실행은 변환 오류 1회·preview 0건으로 실패(I28). driver의 completed_experiment는 실행 절차 종료 표시일 뿐 합격이 아니다. 실패·단일 입력 전후 로그 보존.
- 초기 관찰 도구가 매 호출 class를 생성하며 sample 참조를 오래 보관할 수 있어 고정 class로 수정했다. 단일 입력 초기 meta pool 경고 125/137회 → 최종 0회. 제품의 추적기 설정을 조정한 결과가 아니다.
- 신규 17개 포함 **172 PASS / 2 SKIP**, Ruff·컴파일 통과. [JUnit](evidence/frame_identity_20260928.xml) · [격리 실행/범위](evidence/frame_identity_20260928.json).
- [운영 metrics](evidence/model_exit_metrics_20260928.prom): 프레임 누적 28,730,127, Primary/model-label 지표 없음. avg_inference_ms=후처리 평균=3.992ms이므로 GPU 추론 시간으로 사용하지 않는다. I07 OPEN 유지.
- 운영 started_at 유지·restart 0·healthy, 시험 컨테이너 잔여 0. 운영 설정/재시작/실물 출력 없음.
- I27 OPEN: native 출처 보존은 완료했으나 worker는 최신 preview를 조회해 탐지 프레임과의 동일성은 아직 미보장. reset 이전에 큐에 남은 preview 샘플의 세대 결합도 후속이다. P5.1 IN_PROGRESS·DONE 9/33 유지.
- 게시 검증: v0.42 HTML/PDF HTTP bytes 일치, WBS 33행·상태·JUnit·문서 링크 대조 통과.


### 2026-09-28 — v0.43 / P5.1 I27 동일 프레임 결합

v0.43: [동일 프레임 결합](VIDEO_INFERENCE_CONTRACT.md). native 프레임 토큰·세대·camera/frame/source PTS로 탐지와 CPU 영상을 연결하고 최신 이미지 조회를 제거했다. **235 PASS / 2 SKIP**. 실제 단일 입력·단절/복구에서 후처리 128건의 식별자·영상 SHA-256 일치, 새 세대 108건 처리. I27 FIXED_LOCAL, I28/I07 OPEN, 운영 미반영·P5.1 IN_PROGRESS.

- 수정: `_deepstream_context_worker.py`, `_deepstream_event_factory.py`, `_preview_frame_store.py`, `deepstream_processor.py` 및 관련 테스트 3개.
- 대기 데이터는 카메라당 메타 32프레임 제한, 2초 초과는 다음 접근에서 만료 처리한다. 영상 누락을 기다리지 않고 기존 감지 이벤트 저장/전달 경로를 유지한다.
- 실제 Primary Pose·RTSP 입력·CPU 변환을 사용했다. 얼굴 backend는 disabled이며 얼굴/의상 정확도·ROI 좌표 보정 합격을 뜻하지 않는다.
- [JUnit](evidence/frame_matching_20260928.xml)·[격리 실행/해시 대조](evidence/frame_matching_20260928.json), 소스/관찰기 manifest 347개.
- Ruff·컴파일 통과. 전체 트리 diff 점검에서 기존 `docker-compose.jetson.yml` 1423/1428행 공백 오류가 확인돼 그대로 보존했다. 이번 수정 파일은 별도 검사한다.
- 다음: P5.1: 단일 입력 모델별 실제 실행·완료 지표 최종 대조. I28 다중 입력 변환 오류는 P6.2, 모델 품질은 P5.2~P5.5, 느린 저장/지속 운전은 P6.3으로 유지한다.
- 게시 검증: v0.43 HTML/PDF HTTP 수신 bytes 일치, WBS/JSON/HTML 33개 ID·상태·집계 일치, 관련 문서 링크 정상. 이번 변경 경로 diff 검사 통과. 전체 상태는 DONE 9 / IN_PROGRESS 1 / VERIFY 7 / BLOCKED 3 / PLANNED 13이다.


### 2026-09-28 — v0.44 / P5.1 모델별 실제 실행 대조

v0.44: [모델별 실제 출력 대조](MODEL_INFERENCE_METRICS.md). 일반 Pose 경로의 SGIE 사람 영역 등록·탐지 완료 표시 누락을 보완했다(I29 FIXED_LOCAL). 원본/처리 해상도 일치 시험에서 Primary 325·의상 266·헬멧 266프레임 tensor 관측, 색상 229호출/228완료. **201 PASS / 2 SKIP**. 4K 원본→1080p 처리 좌표 오류는 I30 OPEN, 운영 미반영·P5.1 IN_PROGRESS.

- 실제 격리 CLI를 5회 비교했다. 수정 전 SGIE 출력 0 → ROI 연결 후 4K/1080p 좌표 오류 → 같은 해상도에서도 tracker 이후 객체 소실 → bInferDone 보완 후 tensor 보존을 확인했다.
- 앱 2파일(`deepstream_processor.py`, `_deepstream_pipeline_builder.py`)·시험 2파일을 수정했다. 모델·운영 설정·DB 스키마 변경은 없다.
- 마지막 관측: 650프레임 중 Primary tensor 325, 의상/헬멧 각각 266. 색상 229요청/228완료(1건 완료 미관측), HSV 속성 backend 134완료. RF enabled지만 요청 표본 없음, TCN/얼굴 비활성.
- 201 PASS/2 SKIP, 신규 9케이스 포함. 수정 전 회귀 3실패·탐지 완료 표시 추가 회귀 2실패를 확인했다. Ruff·컴파일·수정 경로 공백 검사 통과.
- [JUnit](evidence/model_runtime_audit_20260928.xml)·[실행·엔진/소스 해시](evidence/model_runtime_audit_20260928.json). 운영 AI started_at 유지·restart 0·healthy, 시험 컨테이너 종료.
- 다음: P5.1 I30: 원본→처리 영상의 좌표 변환·ROI 경계 보정. 동일 해상도 시험 성공을 기본 구성 합격·모델 품질·전체 완료 FPS로 해석하지 않는다.
- 게시 검증: v0.44 HTML/PDF의 HTTP 수신 bytes와 생성본 일치, WBS/JSON/HTML 33개 ID·상태·집계 일치, 관련 문서 링크 정상. 기존 배치를 유지했으며 브라우저 상호작용 시험은 반복하지 않았다.

## 2026-09-28 — v0.45 / P5.1 I30 좌표·ROI 경계 보정

- 원인: 원본 해상도로 해석한 YOLO 좌표를 축소된 mux ROI에 직접 기록했고, 객체 이벤트·Crop-Pose의 크기 메타도 원본 기준이었다.
- 수정: 처리 surface 크기를 공통으로 사용, ROI 교차 영역만 등록·빈 영역 제외. 소스 3개·기존 시험 1개·신규 좌표 시험 1개. 새 의존성·DB schema·운영 설정 변경 없음.
- 회귀: 수정 전 13 FAIL/1 PASS → 신규 17개 포함 230 PASS/2 SKIP, Ruff/py_compile/변경 경로 diff 검사 PASS. SKIP은 DeepStream 미설치 환경 전용 2개.
- 실제 격리 시험: 최초 150초 프레임 미수신 실패 보존(I20), 재시험 4K→1080p 833프레임·SGIE 각 326프레임 tensor, 4:3 padding 877프레임·SGIE 각 275프레임 tensor. 두 시험 변환 오류 0, 후처리 126/112건 토큰·크기 불일치 0.
- 제한: 동영상 padding 첫 화면의 ROI가 인물과 어긋났다. 고정 첫 프레임 반복에서는 ROI가 인물 부근으로 복원됐으나 화면 하단 손상도 관측했다. I32 OPEN; 시간/내용 대응 원인 미확정, 종단 합격 아님.
- I31 OPEN: 시험 추적 ID가 SQLite signed INTEGER 범위를 넘어 의상 로그 저장 오류 12/14/12회(1080p/padding/고정). P5.4/저장 회귀에 배정, POC 전 해결 필요.
- 운영: 시작 2026-09-16T23:45:46.903505745Z·재시작 0·healthy 전후 동일. 별도 시험 컨테이너 모두 제거. GPU 자원은 공유하므로 운영 지연 영향 없음까지 증명하지는 않는다.
- 근거: [JSON](evidence/coordinates_20260928.json), [JUnit](evidence/coordinates_20260928.xml), fixture `data/runtime/p51_coordinates_20260928_v045/`의 원본 로그·이미지·보존본·patch·manifest.
- 일정: 하루 6시간 기준 10-02 종료 판정을 새 목표로 기록. I32와 나머지 종료 기준·운영 적용 I07이 충족되지 않으면 날짜만으로 DONE 처리하지 않는다. 모델 품질/다중 입력/장시간 시험은 기존 후속 WBS 범위를 유지한다.
- 게시 확인: v0.45 HTML/PDF HTTP 재조회 bytes 일치·WBS/JSON/HTML 33개 상태 대조 PASS. 해시는 [근거 JSON](evidence/coordinates_20260928.json)의 publication에 기록. 이번 브라우저 상호작용 재시험은 하지 않았다.

## 2026-09-28 · v0.46 추적·입력 대조

v0.46: [추적·입력 대조](TRACKER_VALIDATION.md). RTSP 지연 패킷 폐기 선택 설정 추가(기본 유지), **172 PASS / 2 SKIP**. 해제 시 영상 표본 개선이나 4K/59.94fps 처리 지연은 잔여(I32 OPEN). NvDCF 첫 시험 10프레임 정지·재시험 Primary 644프레임/35초 완료, 영상 추출 유지. I20/I31 OPEN·IOU 유지·운영 미반영·P5.1 IN_PROGRESS.

실행 가능성과 채택을 분리했다. NvDCF 품질 비교를 P5.1의 추가 완료 조건으로 확대하지 않는다.

## 2026-09-28 · v0.47 추적 ID 저장·조회

v0.47: [I31 추적 ID 저장·조회 보정](APPEARANCE_TRACK_ID.md). 정확한 10진 TEXT 저장·API 문자열 필드 추가, 이전 DB 호환·저장 실패 후 재시도 보완. **67 PASS**, 실제 영상 의상 로그 13건 ID 일치·큰 ID 3종 별도 저장/재조회 통과. I31 FIXED_LOCAL, 운영 미반영·P5.1 IN_PROGRESS.


## 2026-09-28 — v0.48 입력 전송 대조 완료

v0.48: [입력 전송 대조](TRACKER_VALIDATION.md#v048--시험-rtsp-전송-손실-분리). 격리 6회 실행에서 FPS 단독 조정으로 손상이 해결되지 않음을 확인. 동일 4K15 입력의 시험 서버 큐 512→4096 확대 후 2회 각각 40초 실행·폐기 경고 0건·검토 표본 개선. 초기 준비 19.393~57.918초·실CCTV/절대 지연은 잔여. I32/I20/I07 OPEN, 제품/운영 변경 없음·P5.1 IN_PROGRESS.

- 초기 추정과 달리 FPS를 낮춘 재인코딩 파일의 전송량이 커져 시험 서버 손실을 유발했다. 대기열을 넓힌 두 실행에서 마지막 약 20초 상대 적체 변화 −0.101/−0.002초를 확인했다. 절대 지연·전체 영상 품질 합격은 아니다.
- 제품 코드/API/DB/운영 설정 변경 없음. 진단 fixture·기존 보고서·WBS·진행판만 갱신했다. 운영 AI 재시작 0·healthy, 시험 컨테이너 종료.
- 다음 한 작업: 큐 4096·4K15·drop=false 후보를 고정하고 반복 시작·단절/복구의 영상/PTS 대응을 확인한다. P5.1 종료 판정과 10/02 조건부 목표, DONE 9/33을 유지한다.


## 2026-09-28 — v0.49 반복 시작·단절/복구 검증

v0.49: [동일 입력 재시작·단절 복구](TRACKER_VALIDATION.md#v049--반복-시작과-단절복구)를 격리 2회 검증했다. 송신 25초 중단 후 각각 9.287/9.308초에 처리 재개, 후처리 371건 식별자·영상 해시 일치·복구 후 새 세대만 관측. 파이프라인 재시작/서버 폐기 경고 0. 실CCTV·초기 정지 재발 방지·운영 계측은 잔여, I20/I32/I07 OPEN·P5.1 IN_PROGRESS.

- SDLC 검증: 동일 v0.48 후보를 독립 프로세스로 2회 시작. 초기 준비 35.639/22.525초, 복구 후 25초 관측 완료. 같은 세대 내 PTS 역행 0·마지막 약 20초 상대 적체 변화 +0.054/+0.051초. 절대 지연 합격과 구분한다.
- 제품 코드/API/DB/운영 설정 변경 없음. 시험 도구·기존 보고서·WBS·진행판 갱신, 운영 AI 재시작 0·healthy.
- 다음 한 작업: 실CCTV 1채널의 영상 내용 대응 확인과 운영 적용 후보/복구 범위 정리. 로컬 재생 반복 시험은 이번 단위를 종료하고 실제 입력 경계로 이동한다. DONE 9/33, 10/02 조건부 목표 유지.


## 2026-09-28 — v0.50 실CCTV 수집 영상·후보 보존

v0.50: [실CCTV 수집 영상 검증·후보 보존](TRACKER_VALIDATION.md#v050--실cctv-수집-영상과-적용-준비). 1080p/29.97fps 약 25초를 수집해 격리 재생, 후처리 183건 영상/식별자 일치·변환/저장 오류 0. 마지막 약 20초 상대 적체 +2.684초로 지연 합격 아님. 후보 소스/설정 357파일 보존·해시 대조, 이전 운영 복구본과 구분. 전신 시험은 사용자 사정으로 미검증, P5.1 IN_PROGRESS·I32/I20/I07 OPEN.

- 사용자: 현재 전신 보행 시험 불가능, 현재 화면으로 가능한 검증만 요청. 전신/다인/낙상 품질은 합격 처리하지 않았다.
- SDLC 검증/적용 준비: 원본 24.989초·13,208,214bytes를 무재인코딩 수집. 격리 후보 준비 22.566초 후 40초 재생, 처리 최종 표본 1101프레임. 제품 코드/API/DB/운영 설정 변경 없음.
- 운영 처리 29,220,039→29,224,320, 재시작 0·healthy. 새 Primary/model 지표 미노출로 I07 OPEN. 후보 archive는 이전 실행 코드 복구본이 아니다.
- 다음 한 작업: 실제 입력 속도 대비 처리 지연 원인을 후보 환경에서 분리하고, 고정된 소스/설정/모델 조합의 복구 실행을 검증한다. P5.1 IN_PROGRESS·DONE 9/33 유지.


## 2026-09-28 — v0.51 관측 부하 대조·후보 복원 실행

v0.51: [관측 부하 대조·후보 복원 실행](TRACKER_VALIDATION.md#v051--관측-부하-대조와-후보-복원-실행). 복원 357파일/모델4개 해시 일치, 복원 후보 후처리 178건 영상/식별자 일치. 무거운 관측/CPU2 상대 적체 +1.214초, 가벼운 관측/CPU2 −0.128초·CPU4 +0.382초(각 마지막 약20초). CPU 제한 발생 0, 운영 CPU 확대 근거 없음. 제품/운영 변경 없음·P5.1 IN_PROGRESS.

- 복원 최초 기동 실패: 읽기 전용 경로의 중첩 마운트 지점 누락. 빈 디렉터리 준비 후 3회 실행 완료, 소스 변경 없음. 이전 운영 버전/DB 롤백과 구분한다.
- 이후 지연 측정은 영상 해시·PNG·native probe를 뺀 관측으로 시행. light4에서 소폭 적체가 남아 전체 지연 해결·장기 성능 합격으로 판단하지 않는다.
- 다음 한 작업: 운영과 검증 후보의 모델/설정 차이 대조 및 최초 적용 후보 고정. 전신 시험은 사용자 가능 시 진행, P5.1 IN_PROGRESS·DONE 9/33 유지.

## 2026-09-28 — v0.52 운영 대조·RC1 고정

v0.52: [운영 설정 대조·RC1 고정](TRACKER_VALIDATION.md#v052--운영-설정-대조와-rc1-고정). 환경 키 134개·설정 4개 대조, 소스/설정 357파일·모델 8개 별도 보존 및 해시 확인. 운영 Pose 엔진·얼굴·TCN·RTSP 송출이 기존 격리 시험과 달라 RC1 통합 실행은 미검증. 운영 변경 없음·P5.1 IN_PROGRESS.

- 이전 시험의 fakesink/얼굴 비활성/TCN 미지정과 운영 구성을 구분했다. 운영 설정 유지 + 재연결 15초 명시안을 후보 프로필에 기록했다.
- 아카이브 357개 멤버와 모델 복사본 8개 SHA-256 대조 PASS. 런타임 기능 합격이 아닌 산출물 무결성 확인이다.
- 누락된 외형 모델 경로와 응답 중인 API의 launch flag 불일치는 실제 사용 경로를 추가 확인한다.
- 운영 코드/설정/DB 변경·재시작 없음. RC1 전체 기능 실행·I31 DB 복사본 이행/복구·이전 운영 복구본 확보 후 적용 검토.
- 다음: P5.1: RC1 운영 기능 포함 격리 통합 시험·실제 모델 실행/RTSP 송출 확인

## 2026-09-28 — v0.53 RC1 기능 통합 실행

v0.53: [RC1 기능 통합 실행](TRACKER_VALIDATION.md#v053--rc1-기능-통합-실행). 격리 2회에서 Pose/헬멧/의상/색상·TCN 호출·RTSP 수신·DB 저장 확인. 얼굴 344호출 완료(결과 0), inline RF 실호출 미관측·TCN 자세 부족. H.264 시간 헤더 오류 I33 OPEN, POC 보정 해제로 해결 안 됨. 운영 변경 없음·P5.1 IN_PROGRESS.

- 준비 중 로그 폴더 read-only 오류는 시험용 tmpfs로 해소하고 실패 근거를 보존했다.
- RC1 baseline: 준비39.829초, 이후45초 관측, Primary843프레임·DB16행·RTSP354프레임/19.950초.
- 보정 해제 대조: Primary1078프레임·DB16행·얼굴344호출 완료, RTSP490프레임/19.974초. 시간 헤더 경고 유지·DTS 경고 추가로 해제안 미채택.
- 소스357파일 해시 일치, 새 DB integrity_check=ok. 운영 DB 이행·관제 전달·모델 정확도·다중 성능 합격은 아님.
- 운영 서비스 시작 시각 유지·재시작0·healthy, 시험 컨테이너 종료 확인. 다음: P5.1: I33 H.264 출력 시간 정보 원인 분리·보정 검증, RF 호출 조건 확인

## 2026-09-29 — v0.54 I33 출력 시간 정보 수정

v0.54: [I33 출력 시간 정보 수정](TRACKER_VALIDATION.md#v054--i33-출력-시간-정보-수정). mux의0/1 FPS가 인코더에 전달되는 원인 확인, H.264 출력에 제한된 videorate 변환 적용. 실제 소스 격리 실행에서 수신386프레임/20.210초·정상 시간 헤더·디코드 경고0. 158 PASS/2 SKIP, I33 FIXED_LOCAL·운영 미반영·P5.1 IN_PROGRESS.

- 인코더 직후부터 num_units_in_tick=0을 확인했다. FPS caps 단독/드랍 전용 변환은 연결 실패로 미채택. 제한된 출력 변환에서1/60 정상값 확인.
- 소스 수정은 H.264 출력 생성 함수1개. 회귀 테스트2파일 보완·신규8개 RED→GREEN, 전체158 PASS/2 SKIP·Ruff/diff 공백 PASS.
- 마지막 격리 실행: 입력 준비31.578초·출력 준비32.606초, 이후45초 관측. Primary964프레임·DB16행/integrity ok·추론/계측 오류0.
- 영상 수신 도구가 스트림 생성 전에 접속하던404 경합을 고치고 수신 실패를 시험 실패로 처리했다. 실패 원자료도 보존.
- 출력 변환은 프레임 반복/드랍 가능. 헤더30/1은 추론30FPS 성능이 아니다. 운영 재시작0·healthy, I33 FIXED_LOCAL·P5.1 IN_PROGRESS.
- 다음: P5.1: I34 시작 CUDA 오류 재현·원인 분리, I32 후처리 큐 폐기/TCN 경합 대조; I07 운영 적용 보류

## 2026-09-29 — v0.57 OSD 초기 정지 우회

v0.57: [OSD 초기 정지 우회 검증](TRACKER_VALIDATION.md#v057--osd-초기-jit-정지와-cpu-우회-검증). native 스택에서 GPU OSD의 PTX JIT 대기를 확인하고 CPU 그리기 선택 설정을 추가했다. 실제 수정 소스 15/29.97fps 재생에서 최대 프레임 간격0.761/0.840초·디코드 오류0, 167 PASS/2 SKIP. I20/I33 OPEN·운영 미반영·P5.1 IN_PROGRESS.

다음: P5.1: I34 시작 CUDA 오류 재현·원인 분리, I32 후처리 큐 폐기/TCN 경합 대조; I07 운영 적용 보류. WBS 집계는 DONE9/IN_PROGRESS1/VERIFY7/BLOCKED3/PLANNED13으로 유지한다.

## 2026-09-29 — v0.58 CPU OSD 복구·출력 시간 정보

v0.58: [CPU OSD 복구·출력 시간 정보 보완](TRACKER_VALIDATION.md#v058--cpu-osd-단절-복구와-vui-보완). 격리 후보3회에서 입력25초 단절 후7.794~10.984초에 처리 재개·전체 재시작0. VUI 기록 보완으로 전후6파일 정상 시간 헤더·디코드 오류0, 167 PASS/2 SKIP. I33 FIXED_LOCAL·I20/I32/I07 OPEN·운영 미반영·P5.1 IN_PROGRESS.

다음: P5.1: I34 시작 CUDA 오류 재현·원인 분리, I32 후처리 큐 폐기/TCN 경합 대조; I07 운영 적용 보류. OSD는 기존 P5.1 처리 경로로 유지하며 별도 WBS 항목을 추가하지 않았다.

## 2026-09-29 — v0.59 RC2 영상 대응·DB 복사본 검증

v0.59: [RC2 영상 대응·DB 복사본 검증](TRACKER_VALIDATION.md#v059--rc2-영상-대응과-db-복사본-검증). 후처리327건 식별자/영상 해시 일치·native/preview11쌍 원본PTS 일치. 소스357개·모델8개 해시 확인, DB 기존485568건 보존·큰ID3종 재조회 통과. 가벼운29.97fps 관측의 상대 적체+0.638초/약20초는 잔여. 제품 코드/운영 변경 없음·P5.1 IN_PROGRESS.

다음: P5.1: I34 시작 CUDA 오류 재현·원인 분리, I32 후처리 큐 폐기/TCN 경합 대조; I07 운영 적용 보류. 기존 운영 코드/전체 DB 롤백 완료나 배포 승인을 받은 상태로 표시하지 않는다.

## 2026-09-29 — v0.60 RC2 장구간 관측·시작 오류 등록

v0.60: [RC2 장구간 관측·적용 범위](TRACKER_VALIDATION.md#v060--rc2-장구간-관측과-적용-범위). 첫 시작 CUDA 오류 I34 OPEN, 동일 후보 재실행은 330초 관측·300.333초/8194프레임 수신·디코드 오류0. 상대 적체 +0.304초/302.504초, 후처리 큐 폐기22건으로 무손실 합격 아님. 운영 변경 없음·P5.1 IN_PROGRESS.

다음: P5.1: I34 시작 CUDA 오류 재현·원인 분리, I32 후처리 큐 폐기/TCN 경합 대조; I07 운영 적용 보류. WBS 33행 상태는 유지하며 시험 수행과 품질 합격을 구분한다.

## 2026-09-29 — v0.61 반복 시작·후처리 누락 계측 보완

v0.61: [시작 반복·후처리 누락 계측](TRACKER_VALIDATION.md#v061--시작-반복과-후처리-누락-계측). 격리4회 각90초 완료·CUDA700 미재현. TCN을 꺼도 큐 폐기8건, 외형 분석 평균92ms. 후처리 Prometheus 지표6개 추가·실영상 폐기5건 노출 확인, 213 PASS/2 SKIP. 큐 포화·I34 해결은 아님·운영 미반영·P5.1 IN_PROGRESS.

다음: P5.1: 외형 분석의 색상 추론·전처리·저장 시간 분리, I32 큐 포화 원인 축소; I34 재발 감시·I07 적용 보류. WBS 33행 상태 유지.

## 2026-09-29 — v0.62 CUDA 오류 우선 해결·VIC 복사 후보

v0.62: [CUDA 메모리 오류 진단·VIC 복사 후보](TRACKER_VALIDATION.md#v062--cuda-메모리-오류-진단과-vic-복사-후보). 원 장애의 GPU MMU fault 확인, 공식 VIC 복사 우회 설정 추가. RC3 격리3회 CUDA700 미재현·단절 복구7.876초·수신4파일 디코드 오류0, 248 PASS/2 SKIP. 원인 확정/영구 해결 아님·I34 OPEN·운영 미반영·P5.1 IN_PROGRESS.

다음: P5.1: I34 VIC 복사 RC3 장시간·실CCTV 검증 및 운영 적용 준비 우선; I32 큐 포화 분석 후속·I07 적용 보류. WBS 33행 상태 유지.

## 2026-09-29 — v0.63 CUDA 연속/대조·치명적 오류 종료

v0.63: [CUDA 연속·대조와 치명적 오류 종료](TRACKER_VALIDATION.md#v063--cuda-연속-대조와-치명적-오류-종료). RC3 600초 관측·최대14389처리프레임, RC4 GPU/VIC 각2회 오류 미재현. 손상된 프로세스 재사용 차단·실제 앱 bus 오류 주입 종료1 확인·255 PASS/2 SKIP. GPU 대조도 통과하여 VIC 인과 효과 미입증·I34 OPEN·운영 미반영.

다음: P5.1: I34 원인 재현·동일 후보 실CCTV/장기 검증을 우선. 치명적 오류 종료 수정과 최초 CUDA 오류 해결을 구분; I07 운영 보류. WBS33행 상태 유지.

## 2026-09-29 — v0.64 실CCTV·CUDA 최소 경로 검사

v0.64: [실CCTV·CUDA 최소 경로 검사](TRACKER_VALIDATION.md#v064--실cctv와-cuda-최소-경로-검사). RC4 실CCTV VIC600초/GPU180초·CUDA 오류 미재현. 단독 Primary와 최소 경로 메모리 검사 결과 확보. VIC 후처리 큐 폐기1535건은 I32 잔여. 최초 CUDA 원인 미확정·I34 OPEN·운영 미반영.

다음: P5.1: I34 SGIE·Python 메타 처리 추가에 따른 최초 실패 경계 확인. 출력 최소 경로 통과는 근본 해결과 구분; I32/I07 잔여. WBS33행 상태 유지.

## 2026-09-29 — v0.65 파일→RTSP 시작·종료 대기 수정

v0.65: [파일→RTSP 시작·종료 대기 수정](TRACKER_VALIDATION.md#v065--파일rtsp-시작종료-대기-수정). I35 FIXED_LOCAL: preview 첫 버퍼 대기 해제·NULL 전환 전 FLUSH_START. 실제 앱 전체30프레임 CUDA 메모리 오류0·RTSP 게시·정상 종료. 182 PASS/2 SKIP. 최초 CUDA700 원인(I34)은 미확정·운영 미반영.

P5.1: I34 최초 CUDA700 재현·GPU 오류 위치 확보. 후처리 주기/중복 방지의 군중·다중 입력/정확도 확인, I32 영상 매칭·I07 잔여

최종 후보 실CCTV 회귀:60초 관측·최대1422처리프레임·재시작0·CUDA 오류0. 수신30.203초/693패킷의 전체 디코드 오류0. 후처리 큐 폐기307건은 I32 잔여이며 무손실 합격 아님. 운영 healthy/restart0·시작 시각 유지·배포 없음.

## 2026-09-29 — v0.66 후처리 큐 병목 완화

v0.66: [후처리 큐 병목 완화](TRACKER_VALIDATION.md#v066--후처리-큐-병목-완화). GPU 버퍼 재사용·전용 스트림, 인물별 최대2Hz·미완료 중복 방지. 실CCTV180초 큐 폐기/후처리 실패0·218접수/완료·대기 평균46.6ms/P95 363.1ms. 308 PASS/2 SKIP. I36 FIXED_LOCAL·I34 원인 미확정·운영 미반영.

사용자 합의: 같은 인물의 얼굴·의상·색상은 최대 초당2회, 새 인물은 즉시 대상. 느린 분석 중 중복 작업을 쌓지 않으며 주기 생략/분석 중 생략/실제 큐 폐기를 구분한다. Primary/헬멧/낙상과 생성 이벤트 저장 경로는 변경하지 않았다. 새 의존성·모델 재빌드·DB 변경 없음.

## 2026-09-30 — v0.76 CUDA 원인 추적 근거 보강

v0.76: [CUDA 최초 오류 보존·RTSP 메모리 검사](TRACKER_VALIDATION.md#cuda-capture-v076). 17개 입출력 지점·최근4096기록 보존, 합성 오류/과거 로그 수집 확인·7 PASS. 시작3조건 CUDA700 미재현. 메모리 검사2회 시간초과를 보존, 검사 전용 자동 재연결 해제 후40프레임·최종 memcheck 오류0. I34 OPEN·운영 미반영.

P5.1: I34 최초 오류·버퍼 경계 근거를 기반으로 원 장애의 동시 GPU 작업/환경 차이 조사. 미재현은 해결로 처리하지 않음; 최종 모델별 상태·출력 정합 점검 잔여

## 2026-09-30 — v0.77 입력 감시·하드웨어 코덱 경계

v0.77: [입력 감시·NVDEC/NVENC·네이티브 대조](TRACKER_VALIDATION.md#source-boundary-v077). 무수신 경고 순간에도 디코더/추론은 직전0.05초까지 진행·큐21개 관측. 검사 전용 재연결60초는40프레임 목표/메모리 오류0. 네이티브 RTSP 대조는 EOS 개입으로 원인 판정 제외·파일 경로 별도 확인. 9 PASS·I34 OPEN·운영 미반영.

P5.1: 현재 후보의 NVENC 포함/제외 및 재연결 중 종료 순서 대조. 최초 CUDA700 원인 추적 유지·전면 C++ 전환은 보류

## 2026-09-30 — v0.78 현재 후보 종료 결함 수정

v0.78: [현재 후보 종료 SIGABRT 수정](TRACKER_VALIDATION.md#candidate-shutdown-v078). 보조 영상 쓰기 중 2초 대기 후 종료하는 결함 재현·native/Python 스택 확인. 작업 완료 대기·모델 자식 회수, 256 PASS/2 SKIP. 인코더 포함/제외·재연결 중 종료·실제 RTSP 재시험 완료. I39 FIXED_LOCAL·I34 OPEN·운영 미반영.

P5.1: 복구 경계 프레임 매칭 누락(I32)과 모델별 미검증 상태를 확인. I39 종료 보완 완료·I34 CUDA 원인/I07 운영 검증 잔여


## 2026-10-01 — v0.85 종료 재활성화 수정·런타임 후보 고정

v0.85: [RTSP 종료 재활성화 수정·후보 이미지 검증](TRACKER_VALIDATION.md#rtsp-shutdown-fix-v085). 출력 bin이 종료 중 다시 열리는 결함 재현·상태 잠금 보완, 관련36 PASS. 공식 RTSP 보완을 포함한 조합5조건 종료1.62~5.27초·복구6.36초, 영상6파일 디코드/원본 DTS 정상. 후보 이미지 고정·I40 FIXED_LOCAL, I34 CUDA700/I32/I07 잔여·운영 미배포.

P5.1: I34 CUDA700 최초 오류 조건/위치를 최대2시간 대조하고, I32 모델·프레임 정합과 I07 고정 후보 이미지·복구 검증을 진행한다


## 2026-10-01 — v0.86 CUDA 할당 경계·수명 검사

v0.86: [CUDA 할당 경계·수명 검사](TRACKER_VALIDATION.md#cuda-bounds-v086). padding32·비동기 할당 수명 검사를 추가해 원 보존본/고정 후보 각60프레임·정상 종료·메모리 오류0을 확인했다. 원 CUDA700은 미재현·I34 OPEN. 검사 중 TCN timeout과 매칭 누락은 별도 보존, 제품 코드·운영 배포 변경 없음. 다음은 일반 실행의 I32 매칭 사유·I38 상태 대조, 이후 I07 복구 준비다.

P5.1: 고정 후보의 일반 실행에서 I32 매칭 누락·만료·정상 샘플링과 I38 TCN 상태를 대조한 뒤 I07 복구 준비를 진행한다. I34 OPEN·새 구별 조건 없는 반복 CUDA 시험은 중단

## 2026-10-01 · v0.87 — 일반 실행의 매칭·TCN 상태 대조

v0.87: [일반 실행 매칭·TCN 대조](MODEL_INFERENCE_METRICS.md#match-tcn-v087). 기준180초·단절/복구 시험 정상 종료, CPU 영상1497개 전부 등록 메타와 대응·후처리327/정상 제한1170. TCN18회 반환(유효17·Pose 부족1), timeout0·재연결8.23초. 과거 I32/I38 원인은 미확정·I34 OPEN·운영 미배포. 다음은 I07 고정 후보·이전 구성의 차이표와 격리 복구 준비다.

다음: P5.1/I07: 고정 후보·이전 운영 구성의 소스/모델/환경·bind mount 차이표와 격리 DB 복구 시험을 준비한다. I32/I38 일반 실행 대조 근거를 재사용하고 원인 미확정 범위·I34 OPEN·운영 배포 보류를 유지한다.

## 2026-10-01 · v0.88 — I07 구성 차이·실제 DB 복원

v0.88: [I07 구성 차이·DB 복구](VIDEO_INFERENCE_CONTRACT.md#rollback-preparation-v088). 재전송 DB 백업 누락 I41 보완·5 PASS, 실제 SQLite8개 복원·1717566행/스키마/상태 동일. 현재 디스크351파일·모델8개 보존, 비밀값/시작 당시 메모리·전체 구성 복구는 미검증. 다음은 운영용 후보의 영속 DB·비밀값·마운트 프로필 확인이며 AI 재배포 없음·I07 OPEN이다.

다음: P5.1/I07: 운영용 후보 프로필에 영속 DB/재전송·비밀값 주입·마운트 조건을 명시하고 격리 검증한다. v0.88 DB 복원 근거를 재사용하며 전체 구성 복구·I32/I34/I37/I38 잔여와 운영 배포 보류를 유지한다.

## 2026-10-02 · v0.93 — 복귀 매칭 누락 시간축 대조

v0.93: [복귀 매칭·TCN·CPU 대조](MODEL_INFERENCE_METRICS.md#rollback-match-timing-v093). 보존243표본 분석: 누락13건 중 TCN 시작/진행 구간5·반환 후8, CPU 제한 증가 없는 구간9. 후보/복귀 코드4파일 해시 일치. 개별 프레임 사유는 미확정·I32/I38 OPEN. 새 GPU 시험·제품 변경·운영 배포 없음.

다음: P5.1/I32·I38: 복귀 구성과 입력·자원 제한을 유지하고 기존 프레임별 관찰기만 추가하는 격리 시험을 준비한다. 등록·만료·용량 제거·CPU 도착 키를 연결하고, 미등록 영상은 사람 메타/처리 대상 여부를 확인한다. I07 전환 근거 재사용·I34 등 필수 조건 충족 전 운영 배포 보류.
