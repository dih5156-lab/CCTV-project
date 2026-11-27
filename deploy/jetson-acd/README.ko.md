# A/C/D 네 채널 시험 기동 준비

A(.147), C(.121), D(.119)의 기존 product-owner-current 읽기 호환 사본을 사용한다.
B에는 접속하지 않는다. etcd는 기존 ABC 클러스터의 A/C에만 접근하며 D는 클라이언트다.

## 현재 확인

최신 trial06에서는 최초 네 채널 배분과 101 A→C→D→A, 나머지 채널 연속성을 확인했다.
원 실행 FAIL은 마지막 정지 조회 시간초과로 보존하며, 실제 제품·30역할 종료는 후속 증거로 확인했다.
종료 조회는 기존 45초 한도 안에서 시간초과만 재조회하도록 수정했다.

이벤트 접수 DB의 읽기/ACK 저장 경합은 임시 DB에서 재현했고, 감독자 준비 시 WAL을 적용한다.
기존 application_id 확인·FULL 동기화·순번/활성화 트랜잭션·중앙 저장 ACK 검사는 유지한다.
GPU·relay가 같은 장비의 로컬 디렉터리를 공유해야 하며, DB 파일 하나만 마운트하면 안 된다.
실행 중 백업은 SQLite backup API를 사용하거나 모든 사용자를 종료한 뒤 수행한다.
`-wal`·`-shm` 파일을 임의 삭제하거나 열린 DB 파일만 복사하지 않는다.
기존 시험 DB는 직접 변환하지 않았으며 다음 감독자 준비에서 적용된다. 장기 쓰기 경합과
실제 영상 중 이벤트 무손실은 아직 인수하지 않았다. 아래는 이전 단계 기록이다.

각 노드에 자기 HTTPS·DDS 역할과 상호 인계용 토큰만 전달했다. CA 개인키는 개발용에 남는다.
세 노드 제한 계정으로 같은 cluster/controller 세대를 읽었다. ROS 이미지 arm64는 사용자 출력으로 확인했다.
2026-11-17 첫 통합 실행은 A100·C102 배정까지 완료했다. D200은 DeepStream 준비·약 15FPS와
결과 418건 생성까지 확인했지만 DDS 수신 확인이 없어 인계 시간 초과로 중단했다.
101 순환 인계는 미실행이다. 세 장비의 30개 시험 프로세스·중계·임시 입력 인증을 회수했다.

같은 보안 역할·ROS 이미지의 외부망 차단 CPU 시험에서 마지막 송신기 누락을 재현했다.
DDS 탐색 범위를 8로 명시한 뒤 송신기 4/4 수신을 확인했고 관련 27시험을 통과했다.
이 수정의 실장비 인수는 아직 하지 않았다. 현재 A100·C102 담당 기록은 보존되어 있다.
`--recover-partial ~/product-acd-partial-proof-01`은 첫 실패의 세 장비·시작시각·전체 회수와
A100/C102 완료 journal·실행 관측·정지 대상·D200 취소를 대조한다. 미실행101은 옛 증거를 유지한다.
기동 후 현재 담당권과 새 감독자의 미배정 정지를 다시 확인하고 기존 expected ID/epoch CAS로 인계한다.
복구 연결까지 관련 34시험을 통과했다. 새 입력 준비와 안내 전에는 재실행하지 않는다.

## 입력 및 기동

prepare_runtime.py --node jetson-a --reader <비공개_임시_중계_JSON>으로 새 product-acd-runtime-02를 만든다.
reader는 expires_at과 정확히 네 camera_100/101/102/200 sources를 가진 비공개 파일이다.
최대 30분의 인증된 사설 RTSP 중계만 허용한다. 원본 카메라 비밀번호는 장비에 보내지 않는다.
기존 product-four-장비-01의 모델·추론 코드·주기는 재사용하고 입력과 출력 폴더만 분리한다.
기존 출력이 있으면 덮지 않고 중단한다. 재시험은 이전 프로세스 회수와 새 입력 준비가 먼저다.

준비가 모두 끝난 뒤 일반 사용자로 sudo -v && python3 -B serve.py --node jetson-a를 실행한다.
C/D는 노드명만 바꾼다. 임시 입력 준비가 끝난 뒤 안내에 따라 실행한다. C/D 감독자가 준비되면 A에서 다음을 실행한다.

```bash
python3 -B run.py --previous "$HOME/product-acd-previous-01" \
  --recover-partial "$HOME/product-acd-partial-proof-01"
```
serve는 20분 제한이며 네 감독자·네 DDS relay·제어기·보고기를 시작한다.
감독자 대기만으로 GPU 추론을 시작하지 않는다. 실제 시작은 검증된 인계 요청으로만 수행한다.
Ctrl+C/TERM에서 소유 프로세스만 순서대로 종료하며 실패 증거를 남긴다.
기존 담당권·이력·etcd 컨테이너는 정리 대상으로 삼지 않는다.

## 재사용 및 한계

serve.py는 기존 product-two-web-v1 실행기의 기동/회수를 네 채널로 확장했다.
bind_owner.py는 product-quality-auto-ab-v1의 제한 계정 읽기·갱신을 재사용했다.
prepare_auth.py와 vendor는 기존 product-control-auth-v1/quality-auto의 인증 준비·전송 코드를 재사용했다.
create_edge_dds_keystore.py는 프로젝트 기존 운영 도구의 공개 사본이다.
새 라이브러리·모델·제품 API·DB 스키마 변경은 없다.
이 묶음은 자동 판단·미니PC 보존·4대 Jetson 실물 인수·장애 승계 완료를 뜻하지 않는다.

## 이번 수동 통합 범위

네 실물 카메라를 A100/A101/C102/D200으로 배분하고 101만 A→C→D→A로 이동한다.
각 단계에서 나머지 세 채널의 실행 세대·결과 순번 증가를 함께 관측한다.
기존101/102는 종료된 자동 시험의 journal·정지 요청·A/B 전체 회수·자동결정0 증거와 현재 담당이 일치할 때만 새 epoch로 복구한다.
B는 과거 정지 증거로만 처리하고 접속하지 않는다. 이 예외는 정지된 옛 배정 하나에만 적용한다.
B로 자동 롤백하지 않으며 새 배정 실패 시 시험을 중단하고 이번 생성 실행만 회수한다.
과거 시험의 FAIL을 PASS로 바꾸지 않는다. 현재 공용 자동 OFF가 아니면 착수하지 않는다.


2026-11-17 결과 수신 분담 수정: `result-dds.json`의 `node_ids`를 자기 노드 하나로 제한한다.
A/C/D는 각자 발행한 모든 카메라 결과만 수신하여 같은 결과의 중복 저장 경쟁을 줄인다.
공유 etcd와 결과 ACK·10초 신선도·장비 간 인계 규칙은 유지한다. 자기 제어기 장애 시 다른
제어기의 자동 수신 대행은 이번 범위에 포함하지 않는다.

`--recover-stopped`는 세 장비 전체 회수·실제 제품 정지·활성화 ACK·현재 담당권이 일치하는
이번 중단 기록만 허용한다. 최신 결과 대기 중 중단된 101번을 완료로 표시하지 않는다.
기존 `--recover-partial`과 동시에 사용할 수 없으며 새 기동에서도 담당권 CAS를 다시 검사한다.

일반 결과 저장에서 제어 상태가 동일하면 공통 control 값을 다시 쓰지 않는다.
control revision 비교는 결과·순번·진행 포인터 저장과 같은 트랜잭션에 남겨 담당 전환 중 늦은 수락을 막는다.
준비 표본이나 담당 변경처럼 제어 상태가 달라질 때는 기존대로 control도 갱신한다.

활성 담당의 주기 관측은 결과 저장·신선도 검사만 갱신한다. 준비 및 제어기 재시작 복구의 중앙 표본 갱신은 유지한다. trial05의 마지막 담당/실제 정지 기록은 `--recover-stopped ~/product-acd-stopped-proof-05`로 대조한다. 실물 연속성 통과 전 전체 PASS로 판정하지 않는다.

`--storage-check`는 최초 A100/A101·C102·D200 배분 후 60초 결과 관측과 정지만 수행한다.
101 순환은 반복하지 않는다. 검출 이벤트 건수·ACK 및 잠금 로그는 종료 후 별도로 대조한다.
trial06은 `--recover-stopped ~/product-acd-stopped-proof-06`을 사용하며 원본 TimeoutError를
실제 동일 정지명령·해당 세션 종료·잔존 실행 없음으로 보완한다. 새 입력 준비 전 재실행하지 않는다.

선택형 `--minipc-storage <비공개_세션_템플릿_JSON>`을 `serve.py`·`run.py`에 전달하면 사전검사에서
네 채널 `camera_destinations`·`identity_file`(0600)·`known_hosts`와 준비된 `sync_minipc_storage.py`를 확인한 뒤,
감독자별 전용 `minipc-state`(0700)·`minipc-storage.json`(0600)으로 분리해 `--watch` 송신 자식을 연결한다.
회수 시에는 `service-*`·`relay-*`(종료 시 중앙 영수증 재조회 포함)·`controller` 정지 뒤에 채널별 단발
마감 송신(`drain_minipc`)을 최대 16회 수행하고 `minipc-drain.json`에 기록한다. 송신 실패 시 원문 SQLite와
커서는 그대로 보존하고 결과 상태를 `FAIL`로 표시한다. trial08 저장·정지 완료 이후 재기동은
`--recover-stopped ~/product-acd-stopped-proof-08`로 실제 정지·현재 담당권(10032)을 대조한다.

2026-11-18 Jetson B(`.191`) 복귀 및 스마트폴 노드당 4채널 기준 반영:
`topology.py`·`fleet.json`·`fastdds.template.xml`을 `A(.147)`·`B(.191)`·`C(.121)`·`D(.119)` 4노드와
`256MiB` 3멤버 `etcd`(`147/191/121`)로 확장하고, 이전 3노드 인증·런타임과 분리된
`~/product-abcd-auth-01`·`~/product-abcd-runtime-01`을 사용한다.
`trial09` 완료 기록은 `--recover-stopped ~/product-acd-stopped-proof-09`로 세 장비 회수·미니PC 마감 송신과
현재 담당권(`control` 10873)을 대조하며, `--pole-four-channel` 지정 시 단일 노드(A)에서 네 채널을 동시 구동한 뒤
`camera_101`을 `A→B→C→D→A`로 순환 인계한다.

2026-11-18 분산 오케스트레이션: 각 노드에서 `serve.py --node <노드> --minipc-storage ... --limit-seconds <=1740`로 스택을 띄운 뒤, `orchestrate.py --node <노드>`가 그 노드의 제어기로 폴 4채널을 끌어오고 101을 다음 노드로 넘겼다 되찾는다. 첫 노드는 `--recover-stopped`, 이후는 `--adopt-live`, 마지막은 `--final`로 회수한다. trial10에서 A 주도는 통과, B 주도는 4채널 동시 처리 FPS 부족으로 중단됐다.

2026-11-18 30/10(`DS_PRIMARY_INTERVAL=2`, 30FPS 실시간 RTSP 입력 유지·주 모델 초당 10회 추론) 및 분산 중단 복구 연결:
`prepare_runtime.py --primary-interval 2`(기본값 `2`)로 `~/product-abcd-runtime-02`를 생성하며 `trial10`의 `runtime-01`은 보존한다.
`orchestrator_stopped_evidence`는 4노드 스택 회수·미니PC 마감과 분산 오케스트레이터의 완료 배정·중단된 `waiting_for_ready` 준비 예약을 함께 검증하고,
새 기동 시 새 감독자 부팅 세대와 정지를 확인한 뒤 공식 `POST /v1/assignments/<id>/abort`로 잔여 `pending`을 정리한다.

2026-11-19 4노드(`A/B/C/D`) 축소형 `receive` 요청(`command_sha256`) 기동 경계 고정:
`serve.verify_files()`는 준비 사본(`~/product-owner-reader-<node>-v1`)의 `READER_COMPATIBILITY.json`(`fleet_compatible=true`,
`writer_format="receive command_sha256"`)과 `partitioned_storage.py`의 `command_sha256` 읽기·쓰기 지원을 사전 검사해
요청 원문 축소 이후 구형 비호환 사본으로 되돌려 기동하는 실수를 차단한다.

2026-11-18 폴 과부하 원인 단일 채널 자동 오프로딩(`auto_pole.py`):
폴(4채널) 중 유휴 3채널은 홈 노드에 그대로 유지하고, 보조 객체 모델 텐서 출력 빈도(`object_fps`)가 가장 높은 원인 카메라 1대만
`{A,B,C,D} - {source}` 중 가장 여유로운 피어(`min(candidates, key=rank)`)로 자동 오프로딩한다.
`auto-handoff.json`은 `automatic_revision` CAS가 강제되는 최소 권한 `automatic_handoff_token`을 사용하며,
실행 전 로컬·공용 `OFF` 차단과 이동 직후 폴 `cooldown`(나머지 3채널 연쇄 대피 방지)을 확인한 뒤 자동 모드를 다시 `OFF`로 복원한다.
과부하 해소 뒤에는 게스트를 보유한 피어에서 `auto_pole.py --node <피어> --failback-to <홈폴>`로 홈 폴 가용 회복(`preferred_node_recovered`)을 감지해 원래 홈 폴로 자동 복귀시킨다.

상주 판단기는 `--daemon --completed-handoff <채널별 완료 원장 폴더>`로 로컬에서 복구한 담당권의 증거를 사용한다. 여러 채널은 옵션을 반복한다. 운영과 다른 정책으로 시험할 때는 미완료 결정이 없는지 확인한 뒤 별도 `--state-dir`을 지정한다. 기존 원장은 정책 식별자가 달라지면 기동을 거절한다. 실제 직전·현재 배정과 원장의 ID 및 세대가 일치해야 한다. 이전 담당의 정지가 확인되지 않은 채널은 그대로 두고, 확인된 다른 채널을 평가한다. `minimum_inference_fps`를 설정하면 과부하와 분석 FPS 저하가 관측 창에서 함께 지속된 채널만 이동 후보가 된다.

### 4폴·16채널용 기동 묶음

기존 `fleet.json`의 `camera_layout: test-4`는 네 시험 채널과 기존 원장을 사용한다. 별도 기동 묶음을 준비할 때 `camera_layout`을 `four-pole`로 선택한다. 인증 생성·런타임 준비·서비스·자동 데몬에는 동일한 공개 fleet 파일을 배포하고, 변경한 묶음의 체크섬을 작성해 검증한다.

- `pole_cameras`에는 장비별 네 카메라를 슬롯 순서대로 등록한다. 기본은 a-1~d-4이며 슬롯 1~4는 기존 블릿 3개·PTZ 1개의 모델 설정을 재사용한다. 입력 설정의 `sources`는 각 논리 ID를 키로 하고 중계 경로도 해당 ID여야 한다. RTSP 인증값은 기존 비공개 입력 파일에만 넣는다.
- 미니PC 비공개 템플릿은 `camera_destinations` 대신 `pole_destinations`를 사용한다. 키는 `jetson-a`~`jetson-d`, 각 값의 `origin_id`는 `pole-a`~`pole-d`이며 나머지 접속·수신기 필드는 기존 목적지 형식과 같다. 네 장비 모두 이 매핑을 사용한다. 송신 커서는 새 세션에서 시작한다.
- 새 구성은 별도 인증·런타임·자동 판단 이력 폴더를 쓴다. 운영 승격 전 16채널 입력과 목적지 준비, 기존 담당권·세션 종료, 새 카메라의 초기 담당 배정이 필요하다. 상주 감독자와 자동 데몬은 각각 기존 `--continuous`와 `--daemon` 진입점을 사용한다. 고정 시험 시나리오의 A→B 명령은 기존 네 채널 전용이다.
- `fleet.json`의 선택 항목 `product_root`는 제품 사본 위치다(생략 시 `/home/sawwave/product-owner-current`). 현장 패키지는 이 값을 자기 설치 폴더로 지정해 운영 중인 시험 사본을 덮지 않는다.
- `auto_pole.py --node <노드> --daemon --policy-file <정책> --check-policy`는 데몬 기동 경로에서 묶음·제품 무결성, 판단기 import, 4폴 소속, `validate_policy`만 확인하고 종료한다. 제어기·인증·상태 폴더는 사용하지 않는다.

