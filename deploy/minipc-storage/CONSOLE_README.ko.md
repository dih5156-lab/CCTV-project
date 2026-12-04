# 미니PC 보관 관제 · UI 개선 후보

## 4노드(A·B·C·D) 폴 담당 관계 통합 · 2026-11-19

`nodes-config.json`의 `expected_nodes`(`jetson-a`~`jetson-d`)와 `camera_origins`(`camera_100/101/102/200`)를 연결할 때, `node-status.mjs`는 비배정 피어의 정상 대기(`stopped`) 감독자 슬롯은 숨기고 실제 배정 장비 행과 비정상 중복 실행(`running` 등 → `불일치`)만 표에 노출한다. 과부하 시 원인 단일 채널 오프로딩(`원래 A → 배정 B`)과 과부하 해소 후 자동 복귀(`원래 A → 배정 A`)를 동일 `/api/v1/system/nodes` 응답으로 구분한다.

## 담당 관계 조회 연결 · 2026-11-16

조회 응답의 `processing_seconds`는 서버에서 원격 조회를 기다린 시간이다. `expires_in_seconds`는 그 대기 후 다시 계산하며, 화면은 전체 왕복시간에서 서버 대기를 뺀 나머지만 차감한다. 카메라 조회가 5초 지연되어도 아직 신선한 자원 표본은 유지하고, 기다리는 동안 만료된 실행 결과는 확인 상태로 되살리지 않는다.

`nodes-config.json`에 선택 항목 `camera_origins`를 추가하면 기존 시스템 표의 상태 칸에
**원래 담당 → 배정 담당 · 실행 관측 상태**를 함께 표시한다. 별도 화면·라이브러리는 추가하지 않는다.
기존 설정에서 이 항목을 생략하면 자원/FPS 조회만 유지한다. 실제 설정 변경 후 서버 재시작이 필요하다.

```json
"camera_origins": {
  "camera_101": "jetson-a",
  "camera_102": null
}
```

이 조각은 예시이며 현재 배치를 선언하지 않는다. 카메라 ID는 IP가 아닌 실제 제품 설정의 ID와
일치해야 한다. 원래 담당을 확인하지 못했으면 null로 두고 ‘미설정’으로 표시한다.
최대4카메라, 원래 담당은 `expected_nodes`에 있는 장비만 허용한다. IP가 바뀌어도 이 관계에는
장비 ID를 사용한다. 제어기 주소/TLS 인증서 변경은 별도의 검증 절차로 처리한다.

- 같은 고정 HTTPS 제어기에 reader GET `/v1/nodes`와 각 `/v1/cameras/{id}/progress`만 호출한다.
  신규 쓰기·담당권 발급·영상 시작은 하지 않는다. 제어/etcd 토큰을 브라우저에 전달하지 않는다.
- `ownerships` 응답은 카메라 ID, 설정상 원래 담당, 배정 담당, 실행 확인 장비, 상태, 관측 시각만 포함한다.
  이전 배정·주소·세션·활성화 ID·원문 결과는 노출하지 않는다.
- 실행 확인은 최신 실제 노드/카메라 보고와 배정·세션·모델 구성 ID·활성화 경계가 일치하고,
  DeepStream 준비·모델 검증·최근 유효 결과까지 충족한 경우다. 결과 미수신은 ‘최근 결과 대기’,
  세대 불일치/보고 만료는 ‘실행 미확인’, 준비 배정이 있으면 ‘인계 준비 중’으로 구분한다.
- 카메라 조회 실패는 해당 담당 관계만 미확인으로 남기며 다른 자원 보고를 지우지 않는다.
  노드 조회 자체 실패는 전체 표시를 지운다. 보고가 없는 설정 카메라도 표에 남긴다.
- 병렬 조회는 원자적이지 않으므로 **조회 표본 기준 실행 확인**이다. 바로 뒤의 담당 변경,
  이전 장비 정지, 전체 인계 완료, 영상 재생 성공을 보장하지 않는다.
- 현재 자원·실행 표본과 최근 결과 유효시간 중 가장 짧은 표시 수명을 적용하고 왕복 지연을 차감한다.

회귀는 `python3 -m unittest discover -s tests -p 'test_node_*.py'`와
`node --test tests/test_node_status.mjs`로 확인한다. 실제 원래 담당 설정 및 영상 중 담당 관계
표시는 아직 현장 인수 전이며, 아래 이전 날짜별 한계는 각 당시 구현 상태를 기록한 것이다.

## 현재 소스 통합 범위 · 2026-11-16

제품 저장소의 `deploy/minipc-storage/`에 조회 서버·수신 형식 검사·화면 모듈을 함께 보존한다.
아래 날짜별 기록의 "미검증"은 당시 상태이며, 최신 결과는 이 절을 따른다.
A/B 자원 실측 → 격리 미니PC 웹 → Firefox 표시·갱신과 A 보고 지연/복귀는 확인했다.
이 결과는 운영 웹 배포나 영상 처리 용량 확인을 뜻하지 않는다. 시험 서버·인증은 회수했다.

- `node_status.py`는 카메라별 `inference_fps`를 그대로 표시한다. 이는 필수 모델의
  처리 프레임 증가율이며 입력 영상 FPS나 디코딩 FPS로 바꾸어 해석하지 않는다.
- 실제 Agent·Registry를 사용한 로컬 회귀에서 B의 두 카메라 FPS 분리,
  한 채널 조회 실패 시 해당 채널만 미확인, 보고 만료 시 과거 수치 제거를 확인한다.
  이 시험의 서비스 응답·자원 수치는 시험 자료이며 실장비 영상 FPS 증거가 아니다.
- 공유 담당권 모드의 `/v1/cameras/{id}/view`는 현재 503을 반환한다.
  후속 담당 관계 연결은 reader `/progress`의 현재 배정과 노드 실행 보고의
  배정·세션·활성화 경계·신선도·최근 결과를 대조해야 한다.
- `previous_assignment`는 직전 담당일 뿐 원래 담당이 아니다. 원래 담당은
  명시적인 카메라별 설정이 필요하며, 설정/증거가 없으면 미확인으로 유지한다.
- 현재 UI의 담당권 표시는 미확인이다. 이 기능은 제어·예약·GPU 실행을 시작하지 않는다.

로컬 검증(저장소 루트, 네트워크·GPU 실행 없음):

```bash
python3 -m unittest discover -s tests -p 'test_node_status*.py'
node --test tests/test_node_status.mjs
```

기존 목록·상세·이미지 조회와 인증을 유지하고 남색 메뉴, 밝은 작업 영역, 목록/상세 분할 배치, 접을 수 있는 조회 연결 영역을 적용했습니다. 새 라이브러리는 없습니다. 라이브·제어 등 미연결 메뉴는 준비 중으로 표시합니다.

## 설치와 실행

기존 실행본을 덮어쓰지 않는 `CCTV-Console-UI-20261111/` 묶음입니다. 기존 8089 서버는 그대로 두고 후보를 8090에서 최대 20분 실행합니다. 8090이 사용 중이면 중단하고 중복 기동하지 마세요.

```bash
cd "$HOME"
test ! -e CCTV-Console-UI-20261111 && tar -xzf minipc-console-ui-20261111.tar.gz
cd "$HOME/CCTV-Console-UI-20261111" && sha256sum -c SHA256SUMS
```

해시 확인 뒤 미니PC에서 실행합니다. 기존 저장소와 조회 토큰은 읽기만 합니다.

```bash
cd "$HOME/CCTV-Console-UI-20261111" &&
timeout --signal=TERM --kill-after=5s 1200s python3 -B archive_api.py --root "$HOME/CCTV-Data" --token-file "$HOME/CCTV-Storage/reader.token" --console-file "$PWD/public-demo.html" --port 8090
```

반복 실행 시 매번 CLI 인자를 적는 대신 저장소 바깥의 소유자 전용(`0600`) `.env` 파일(`archive.env.example` 참고)로 기동할 수도 있습니다. `.env` 파일에는 `ARCHIVE_TOKEN_FILE`(권장) 또는 `ARCHIVE_TOKEN` 중 하나만 두며, 공개 권한(`0644` 등)·심볼릭 링크·셸 치환 문자는 시작 시 거부합니다. 정적 화면(`/archive`, `/console`)은 무인증으로 제공되므로 서버 `.env`의 토큰을 브라우저 HTML에 자동 주입하거나 `localStorage`에 저장하지 않습니다.

```bash
python3 -B archive_api.py --env-file "$HOME/CCTV-Storage/archive.env"
```

Windows PowerShell에서 별도 터널을 열고 창을 유지합니다.

```powershell
ssh -N -o ExitOnForwardFailure=yes -L 18090:127.0.0.1:8090 sawwavetestpc@192.168.88.136
```

Windows Chrome/Edge 주소창에 `http://127.0.0.1:18090/console`을 직접 입력합니다. IP가 바뀌면 확인한 미니PC IP를 SSH 명령에 반영합니다. reader.token은 미니PC의 기존 `~/CCTV-Storage/reader.token`에 있습니다. 화면에만 입력하고 채팅이나 URL에 넣지 마세요.

## 확인할 것

1. 조회 연결에 토큰을 입력하고 목록→상세를 엽니다. 연결 영역은 접을 수 있습니다.
2. 카메라/종류 필터, 이전/다음, 이미지가 있는 기록의 이미지 표시를 확인합니다.
3. 창 폭을 줄여 목록/상세가 세로 배치되는지, Tab 키와 Enter로 조회/상세/연결 접기가 되는지 확인합니다.

개발 사건 `evt_6836a6049e3d04e2` 한 건은 기존 실행본에서 실제 송신→원문 저장→목록/상세 API 대조를 마쳤습니다. 그 사건에는 이미지가 없습니다. UI 개선 후보의 실제 브라우저 인수는 별도입니다. 디자인 미리보기의 5개 행은 예시이며 묶음에 예시 사건을 저장하는 기능은 없습니다.

## 검증과 한계

- API 35개, Linux 수신 28개 시험 PASS는 포함된 Python 기능 변경의 검증입니다. 임시 파일/모의 요청 기반이며 실제 장비 부하 검증이 아닙니다.
- 목록 UI 10개·관제 모드 2개 JS 시험 PASS. DOM 식별자 보존, archive.js 원문 불변 확인.
- Figma MCP에서 디자인을 만들고 시각 검토했습니다. 실제 브라우저 렌더링·반응형·키보드 인수는 미검증입니다.
- 종료하면 기존 8089 화면을 계속 사용합니다. 서비스 자동기동, 상시 동기화, 운영 7000 화면 교체는 하지 않습니다.
- 토큰/SSH 키/실제 사건 원문/모델은 배포 묶음에 포함하지 않습니다.
- shortcut: 단일 로컬 POC WSGI 서버입니다. 상시 다중 사용자 운영 전 TLS·동시 요청·서비스 수명을 별도로 검증해야 합니다.

디자인: https://www.figma.com/design/FHg7Rfhy6ke0GT2HTjSlnp?node-id=1-2


## 2026-11-16 디자인 v4 시스템 화면의 노드 보고 연결

기존 디자인 채팅의 레이아웃·카드·표를 사용한다. 이 후보는 운영 미배포이며,
4채널 라이브·담당권 대조·장기 추이·지연/드롭/대기 지표까지 완성했다는 뜻은 아니다.

- 브라우저 GET `/api/v1/system/nodes`는 기존 미니PC 조회 토큰을 사용한다.
- 서버는 고정 HTTPS 제어기의 GET `/v1/nodes`만 호출한다. 별도 **제어기 reader 토큰**과 CA를 서버에만 둔다.
- ON/OFF의 기존 별도 operator 토큰/API는 변경하지 않는다. reader로 POST는 거부한다.
- 원 응답의 endpoint·모델 경로·에러 원문·비밀을 전달하지 않는다. 기대 장비는 `expected_nodes`로 명시하며 미등록은 미수신이다.
- CPU/GPU/RAM `%`, `sampled_at`, `received_at`, 카메라별 `inference_fps`/`observed_at`만 투영한다.
  FPS는 원 보고 의미를 유지하며 입력 FPS·primary Hz나 여러 카메라 합계로 대체하지 않는다.
- 보고 지연은 오프라인 확정이 아니다. 등록만 된 장비·미수집·모형·오래된 값은 null/미확인으로 표시한다.
  10초 freshness와 최대 5초 표시 수명 중 남은 시간을 적용하며 브라우저는 요청 왕복시간도 차감한다.
- 카메라 실행 보고는 담당권 증거가 아니다. 표는 `담당권 미확인`을 표시하며 A→B 인계 완료를 추정하지 않는다.
- 평균 추론 ms/누적 드롭/대기량과 장기 추이는 미연결로 유지한다. 합성 그래프·값을 제품에 넣지 않는다.
- 연결 버튼에 입력한 조회 토큰은 메모리에만 유지하고 입력칸은 비운다. 5초 간격·한 요청씩 조회하며
  해제/페이지 이탈/탭 숨김에는 요청·타이머·토큰을 정리한다. 조회 실패나 표본 만료 시 이전 수치를 제거한다.

### 설정 및 실행 준비

`nodes-config.example.json`을 비밀 폴더로 복사하고 현재 제어기 주소·CA·reader 토큰 경로를 기입한다.
설정과 토큰 파일은 실행 사용자 소유, 권한0600이어야 한다. example.invalid 주소는 실행값이 아니다.
현재 A/B 주소는 재확인하며 제어기 서비스가 실제 실행 중일 때 연결한다. 이 웹 서버는 장비를 시작하지 않는다.

기존 서버의 실행 명령에 다음 옵션을 추가한다. 실행 전 포트 사용 여부를 확인하고 운영 서버를 중복 기동하지 않는다.

```bash
python3 -B archive_api.py   --root "$HOME/CCTV-Data"   --token-file "$HOME/CCTV-Storage/reader.token"   --console-file "$PWD/public-demo.html"   --nodes-config "$HOME/CCTV-Storage/nodes-config.json"   --port 8088
```

기존 ON/OFF 프록시를 사용하면 기존 `--automatic-config` 옵션을 유지한다.
`--nodes-config`가 없으면 기존 보관 전용 메뉴 제한이 유지된다. 설정이 있으면 `/console`의 시스템 메뉴만 추가로 활성화하며
라이브/장치제어 등 미연결 메뉴를 활성화하지 않는다. 내부 진단 버튼은 이 모드에서 숨긴다.
서버는 기존대로127.0.0.1에 바인딩한다. 원격 화면은 기존 SSH 터널 또는 승인된 인증/TLS 프록시 경로를 사용한다.

배포 묶음에는 archive_api.py와 함께 **node_status.py·node-status.mjs**도 포함해야 한다.
소스와 예시 설정에는 실제 인증값을 넣지 않는다. 이번 후보로 기존 미니PC 실행본을 교체하지 않았다.
