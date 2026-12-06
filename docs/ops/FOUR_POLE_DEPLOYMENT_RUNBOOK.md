# 4폴 현장 배포 실행서 (Jetson 4대 · 미니PC 4대 · 카메라 16대)

현장 4폴(폴당 Jetson 1대 + 미니PC 1대 + 카메라 4대 = 총 8대 장비, 16채널)에 **개발용 Jetson(`.176`) 없이** 독립 배포·운영·지속 업데이트하는 표준 절차다. 모든 배포 버전 이력과 체크섬은 [RELEASE_REGISTRY.md](RELEASE_REGISTRY.md)에 등록·관리한다.

## 1. 배포 묶음 3종 (`four-pole-v1.1.1` 기준)

1. **미니PC 패키지**: `minipc-four-pole-20261130.tar.gz` (`four-pole-web-20261130-06`)
   - 포함: `receive.py`, `prune_archive.py`, `cctv-minipc-prune.{service,timer}.example`, `console.tar.gz`(현장 단독 관제 UI·시간대별 위험단계 통계·빠른 사건 검색·30초 백그라운드 색인기 포함 `archive_api.py`·로컬 `mediamtx-minipc-4ch.yml.example`), `prepare.py`, `SHA256SUMS`
2. **현장 설정 생성기**: `hitron-four-pole-site.tar.gz`
   - 포함: `configure_site.py`, `site.example.json`, `SITE_SETUP.ko.md`
3. **Jetson 최종 패키지**: `hitron-four-pole-jetson-20261130-final.tar.gz` (`four-pole-v1.1.0`)
   - 포함: `VERSION.json`, `kit/`(16채널·재기동 자가복구 `auto_pole.py`, 인증 갱신 3회 재시도 `serve.py`, `seal_legacy_backlog.py`, `prune_sessions.py`, 일일 자동 정리 systemd 타이머 예시), `overlay/`(10종, `edge_handoff.py` 포함), `ops-tools/`(`run_etcd_72h_prune.py`, `prune_owner_history.py`, `check_db_health.py` 등), `install.py`

## 2. 현장 제원값 설정 위치 (딱 3곳)

현장별 IP·계정·RTSP 경로를 여기저기 흩어 수정하지 않고 아래 **3곳**에서만 입력한다.

| 구분 | 설정 파일 / 명령 | 입력하는 제원값 | 자동 생성되는 결과 |
|---|---|---|---|
| **1. 현장 공통 제원표** | Jetson의 `~/poc-setup/hitron-20261126/site.json` (`site.example.json` 복사, 4대 동일 파일) | 카메라 모델별 RTSP 포트·경로(`NUN-220J1`, `SMH-52652A1BV`), 폴별 `jetson_host`/`minipc_host`/`minipc_user`, 카메라 16대(`a-1`~`d-4`) IP *(비밀번호는 실행 시 터미널 입력)* | `configure_site.py` 1회 실행으로 `a-1`~`d-4/cameras.json`(16개), `minipc-storage.json`, `fleet-layout.json` 자동 생성 |
| **2. 미니PC 4대 (각 1회)** | ① `prepare.py <a\|b\|c\|d> <미니PC-IP> ...`<br>② `mediamtx-minipc-4ch.yml`<br>③ `nodes-config.json` / `automatic-config.json` | ① 폴 문자·미니PC 유선 IP<br>② 해당 폴 카메라 4대 RTSP 주소·계정<br>③ 연결할 Jetson 주소 (`https://<Jetson-IP>:18443`) | `archive.env`, `reader.token`, `camera-destinations.json`, `receive.py`, `prune_archive.py`, 콘솔 UI 자동 생성 |
| **3. 현장 튜닝 값 (선택)** | ① `four-pole-6fps-policy.json` (`install.py` 생성)<br>② `a-1`~`d-4/cameras.json`의 `zones` | ① 자동 인계 기준 (`minimum_inference_fps=6.0`, GPU 임계치, 지속시간)<br>② 현장 화각에 맞춘 카메라별 ROI(감지 구역) | 서비스 1회 재시작으로 즉시 반영 |

> [!IMPORTANT]
> 개발실 Jetson 고정 IP(`.147` / `.191` / `.121` / `.119`)를 현장 스위치/AP 브리지에서도 **그대로 유지(A안)**하면 `etcd` 클러스터·TLS 인증서·SROS2 DDS·`fleet.json`을 재생성할 필요가 없다.
>
> ### 현장 AP 대역으로 전체 IP를 바꿀 때(B안 — 예: `192.168.0.x` + `sawwaveminpc1~4`)
> AP가 고정 대역이라 Jetson·미니PC·CCTV 전체를 새 대역으로 옮겨야 할 때는 아래 **4단계**로 일괄 전환한다(`topology.py`·`serve.py`의 `fastdds.xml`·`prepare_auth.py`는 모두 `fleet.json`의 IP를 자동 참조하도록 통합됨).
> 1. **고정 IP 표 확정 (DHCP 제외 구간 사용)**: 예) Jetson A~D `.11~.14`, 미니PC 1~4(`sawwaveminpc1~4`) `.21~.24`, CCTV 16대 `.101~.134`.
> 2. **Jetson `install.py` 실행 시 `--node-ips` 전달**: `--node-ips jetson-a=192.168.0.11,jetson-b=192.168.0.12,jetson-c=192.168.0.13,jetson-d=192.168.0.14` → `kit/fleet.json`·`topology.ENDPOINTS`·`fastdds.xml` 자동 반영.
> 3. **새 IP 기준 TLS 인증서 및 `etcd` 3멤버(A/B/C) 신규 기동**: `prepare_auth.py`로 새 IP SAN 서버 인증서·역할 설정을 생성하고, 현장용 새 8 GiB `etcd` 3멤버(A/B/C, `--restart unless-stopped`)를 새 IP로 기동(개발실 시험 이력 미포함, DB 0% 시작).
> 4. **미니PC 4대(`sawwaveminpc1~4`)**: 각 미니PC에서 `prepare.py <a|b|c|d> <현장-미니PC-IP> ...` + `mediamtx`(`webrtcAdditionalHosts: [<현장-미니PC-IP>]`) + 현장 IP SAN TLS 인증서 + `sudo loginctl enable-linger sawwaveminpc<1~4>` 적용.

## 3. 개발용 Jetson(`.176`) 완전 분리 체크리스트 (반출 전 필수)

현장 PoC에는 개발용 Jetson(`.176`)이 나가지 않으므로 아래 3곳의 참조를 반드시 현장 로컬 경로로 전환한다.

- [ ] **Jetson A/B/C/D RTSP 입력**: `cameras.json`의 개발실 중계(`rtsp://192.168.88.176:18554/...`)를 `configure_site.py`로 생성한 **현장 실물 CCTV RTSP 직접 주소**로 교체 (`etcd`·`DDS`·`자동인계`·`미니PC 저장`은 `.176` 의존성 없음).
- [ ] **미니PC 라이브 WebRTC 중계**: 각 미니PC에서 `cctv-minipc-mediamtx.service`(`mediamtx-minipc-4ch.yml`)를 활성화해 자기 폴 카메라 4대를 직접 중계하고, `cctv-minipc-tls-proxy.service`의 `--webrtc-upstream-host`를 `192.168.88.176` → **`127.0.0.1`**(`:18889`)로 변경.
- [ ] **미니PC 게이트웨이 정리**: `CCTV-Console-Secrets/console.env`에서 개발용 Jetson(`http://192.168.88.176:7000`)을 가리키는 `ARCHIVE_EDGE_GATEWAY_CONFIG`를 제거(또는 주석 처리)해 502/타임아웃 차단.
- [ ] **반출 전 디스크 정리**: `jetson-b`에서 `sudo docker system df` 확인 후 미사용 구형 이미지 정리(`sudo docker image prune -f`, **실행 중 `etcd` 컨테이너·볼륨 제외**).

## 4. 단계별 최초 설치 절차

### STEP 1. 미니PC 4대 준비 (`sawwaveminpc1~4`, 폴당 1줄 원클릭 설치)

오프라인 USB 묶음(`minipc-four-pole-poc-20261130-usb.tar.gz`, `mediamtx v1.18.2` 포함)을 각 미니PC 계정에 복사해 **명령 1줄**로 실행한다(`a`→`b/c/d` 및 현장 IP 교체).

```bash
tar -xzf minipc-four-pole-poc-20261130-usb.tar.gz && cd minipc-four-pole-poc-20261130-usb
sha256sum -c USB_SHA256SUMS
python3 -B setup_poc_minipc.py \
  --pole a \
  --minipc-ip <미니PC-A-IP> \
  --jetson-ip <Jetson-A-IP> \
  --auto-session-cidr <현장-대역CIDR>
sudo loginctl enable-linger "$USER"
```

확인:
- `~/CCTV-Storage/{receive.py,prune_archive.py,reader.token,camera-destinations.json,bin/mediamtx}`, `~/CCTV-Data`, `~/CCTV-Console-UI`, `~/CCTV-Console-Secrets/{tls-cert.pem,console.env,live-config.json,mediamtx.yml.template}` 및 `systemd --user` 서비스 3종 + 30일 정리 타이머가 자동 설치된다.
- 현장 카메라 4대 RTSP를 `~/CCTV-Console-Secrets/mediamtx.yml`에 입력한 뒤 `systemctl --user enable --now cctv-minipc-mediamtx.service`로 라이브 중계를 기동하고 `https://<미니PC-IP>:8443/console` 접속을 확인한다.

### STEP 2. Jetson 4대 ↔ 미니PC 4대 SSH 키 교차 연결 (4 × 4)

각 Jetson(`sawwave` 계정)에 송신 키(`~/.ssh/minipc_sender`)를 준비하고:
1. 4개 Jetson의 공개키(`~/.ssh/minipc_sender.pub`)를 **4개 미니PC 모두의** `~/.ssh/authorized_keys`에 등록.
2. 각 Jetson에서 4개 미니PC 호스트키를 고정 등록:
   ```bash
   ssh-keyscan -t ed25519 <미니PC-A-IP> <미니PC-B-IP> <미니PC-C-IP> <미니PC-D-IP> > ~/.ssh/minipc_known_hosts
   chmod 600 ~/.ssh/minipc_known_hosts
   ```
3. 4 × 4 = 16개 경로 모두 `ssh -o BatchMode=yes -i ~/.ssh/minipc_sender -o UserKnownHostsFile=~/.ssh/minipc_known_hosts <계정>@<IP> true` 성공 확인.

### STEP 3. `site.json` 1장 작성 → Jetson 4대 현장 설정 생성

1. `hitron-four-pole-site.tar.gz`의 `site.example.json`을 `site.json`으로 복사해 실제 현장 값 입력(비밀번호 미기재).
2. 같은 `site.json`을 Jetson 4대에 복사한 뒤 각 장비에서 실행(`a` → `b`/`c`/`d`):
   ```bash
   python3 -B configure_site.py site.json --node jetson-a --output "$HOME/poc-site-a-01" --check-ports
   ```
3. 출력(`~/poc-site-<폴>-01/`)의 `a-1`~`d-4/cameras.json`(16개), `minipc-storage.json`, `fleet-layout.json` 권한(0700/0600) 확인.

### STEP 4. Jetson 4대 최종 패키지 설치 및 전환 (`D → C → B → A` 순서)

1. 각 Jetson에서 버전별 격리 폴더로 설치 및 16채널 6 FPS 정책 자동 검증:
   ```bash
   tar -xzf hitron-four-pole-jetson-20261130-final.tar.gz
   python3 -B hitron-four-pole-jetson-20261130-final/install.py \
     --node jetson-a \
     --dest "$HOME/four-pole-v1.1.0" \
     --fleet-layout "$HOME/poc-site-a-01/fleet-layout.json"
   ln -sfn "$HOME/four-pole-v1.1.0" "$HOME/four-pole-current"
   ```
   - 출력 마지막 `"status": "POLICY_OK"` 및 `~/four-pole-current/VERSION.json`·`install-check.json` 확인.
2. 운영 전환 전 **공용 자동 모드 OFF** 확인 후, `D → C → B → A` 순서로 `cctv-edge-auto-four-pole.conf.example` 반영 → 서비스 재시작:
   ```bash
   sudo systemctl restart cctv-edge-orchestration@jetson-<노드>.service
   sudo systemctl restart cctv-edge-auto@jetson-<노드>.service
   ```
3. 장기 무인 운영 타이머 등록(경로·계정 확인 후 적용):
   - `jetson-a`: `kit/cctv-etcd-prune-72h.{service,timer}.example` (매일 03:30)
   - `jetson-a/b/c/d`: `kit/cctv-jetson-prune-sessions@.{service,timer}.example` (매일 04:00)
4. 4대 모두 혼합 읽기 패키지 반영 확인 뒤 `compact_observations.json`(`{"enabled": true}`) 활성화.
5. 모든 채널 정상 승인 확인 후 공용 자동 모드 ON 복원.

## 5. 지속 업데이트용 버전 관리·등록·롤링 업데이트 표준

현장 배포 이후에도 지속적인 패치·기능 업데이트를 안전하게 추적하기 위해 **SemVer + 심볼릭 링크 원자 전환 + 중앙 등록표** 방식을 사용한다.

### 5.1 버전 번호 규칙 (`vMAJOR.MINOR.PATCH`)
- **공통 릴리스 태그**: `four-pole-vX.Y.Z` (예: `four-pole-v1.0.0`, `four-pole-v1.0.1`, `four-pole-v1.1.0`)
  - `MAJOR`: `etcd` 키 구조·미니PC 수신 규격 등 하위 호환이 깨지는 변경
  - `MINOR`: 기능 추가·운영 도구/설정 항목 추가(같은 `MAJOR` 내 롤링 업데이트 호환)
  - `PATCH`: 버그 수정·성능/정책 튜닝
- **파일 명명**:
  - Jetson: `hitron-four-pole-jetson-vX.Y.Z.tar.gz` (내부 `VERSION.json` 자동 생성: `build.sh <출력폴더> hitron-four-pole-jetson-vX.Y.Z vX.Y.Z`)
  - 미니PC: `minipc-four-pole-vX.Y.Z.tar.gz` (내부 `release_id = four-pole-web-vX.Y.Z`)
  - 현장 설정기: `hitron-four-pole-site-vX.Y.Z.tar.gz`

### 5.2 새 버전 빌드 및 등록 절차 (개발PC)
1. 테스트(`pytest` + JS 테스트 + `ruff`) 통과 후 Git 커밋 및 태그 생성: `git tag -a four-pole-vX.Y.Z -m "..."`
2. 패키지 빌드 시 버전 인자 전달 (`VERSION.json` / `release-manifest.json` 자동 포함).
3. [RELEASE_REGISTRY.md](RELEASE_REGISTRY.md)에 **버전·Git 커밋·패키지 SHA-256·변경 요약·호환성·롤백 기준**을 1행 추가.

### 5.3 현장 롤링 업데이트 절차 (무중단에 가깝게 1대씩)
- **미니PC 4대** (`pole-a` → `b` → `c` → `d`, 1대당 ~5초):
  ```bash
  python3 -B ~/poc-setup/minipc-storage-vX.Y.Z/kit/deploy_minipc_console.py install \
    --bundle ~/poc-setup/minipc-storage-vX.Y.Z/kit/console.tar.gz \
    --install-base ~/CCTV-Console-Releases \
    --current-link ~/CCTV-Console-UI
  systemctl --user restart cctv-minipc-console.service
  ```
  - 즉시 롤백: `deploy_minipc_console.py rollback --install-base ~/CCTV-Console-Releases --current-link ~/CCTV-Console-UI && systemctl --user restart cctv-minipc-console.service`
- **Jetson 4대** (`D → C → B → A`, 공용 자동 모드 OFF → 1대씩 전환 → 승인 확인 → 다음 노드 → 완료 후 자동 ON):
  1. 새 버전 폴더(`~/four-pole-vX.Y.Z`)에 `install.py` 설치(`POLICY_OK` 확인, 기존 `~/four-pole-v1.0.0` 폴더는 삭제하지 않고 보존).
  2. `ln -sfn ~/four-pole-vX.Y.Z ~/four-pole-current` 후 `cctv-edge-orchestration` / `cctv-edge-auto` 재시작.
  3. 현재 실행 버전 확인: `cat ~/four-pole-current/VERSION.json` (미니PC: `readlink -f ~/CCTV-Console-UI`).
  4. 즉시 롤백: `ln -sfn ~/four-pole-v1.0.0 ~/four-pole-current` 후 서비스 재시작.
     - 단, **축약 관측 쓰기(`compact_observations.json`)를 켠 뒤에는** 혼합 읽기 지원 버전(`v1.0.0` / `20261126-final` 이상) 아래로 다운그레이드하지 않는다.

## 6. 배포 후 실물 인수 체크리스트

- [ ] 4개 Jetson `orch=active`, `auto=active`, `VERSION.json` 일치, 30분간 `database is locked=0`, `SSLEOFError=0`
- [ ] `etcd` A/B/C 3멤버 `alarms=[]`, `check_db_health.py` 정상
- [ ] 16채널(`a-1`~`d-4`) 각각 새 검출 1건 이상이 **원소속 폴 미니PC** `~/CCTV-Data`에 저장되고 타 폴 미니PC에는 0건
- [ ] 임의 채널 1개 타 폴 Jetson 인계(`예: a-3 → jetson-c`) 시 새 사건이 `processing_node=jetson-c`, `origin_id=pole-a`로 **A 미니PC**에 저장·웹 상세 HTTP 200 확인
- [ ] 인계·복귀 시험에서 중앙 담당의 배정 ID·epoch·세션과 원소속 미니PC의 실제 사건을 대조한다. 인계가 취소된 후보의 사건은 일반 탐지 목록에 0건이고 기존 담당이 생성한 확정 사건의 영수증·파일 해시가 일치한다.
- [ ] 각 미니PC에서 개발용 Jetson(`.176`) 전원 차단 상태로 4채널 라이브(로컬 `mediamtx`)·노드 상태·사건 검색 정상 동작 확인
- [ ] 4개 Jetson `check_db_health.py` 및 4개 미니PC `prune_archive.py --days 30 --owner-archive` dry-run 통과
