# 4폴 현장 배포 실행서 (Jetson 4대 · 미니PC 4대 · 카메라 16대)

현장 4폴(폴당 Jetson 1대 + 미니PC 1대 + 카메라 4대 = 총 8대 컴퓨터, 16채널)에 검증된 2026-11-27 최종 패키지를 배포·검증하는 절차다.

## 1. 배포 묶음 3종

1. **미니PC 패키지**: `minipc-four-pole-20261127.tar.gz`
   - 포함: `receive.py`, `prune_archive.py`, `cctv-minipc-prune.{service,timer}.example`, `console.tar.gz`(웹 콘솔·검색 API `four-pole-web-20261126-02`), `prepare.py`, `SHA256SUMS`
2. **현장 설정 생성기**: `hitron-four-pole-site.tar.gz`
   - 포함: `configure_site.py`, `site.example.json`, `SITE_SETUP.ko.md`
3. **Jetson 최종 패키지**: `hitron-four-pole-jetson-20261127-final.tar.gz`
   - 포함: `kit/`(16채널 `auto_pole.py`, 이어 송신 `serve.py`, `seal_legacy_backlog.py`, `prune_sessions.py`), `overlay/`(9종), `ops-tools/`(`prune_owner_history.py`, `check_db_health.py` 등), `install.py`

## 2. 사전 준비 정보 (현장 투입 전 확정)

- 폴별(`a`, `b`, `c`, `d`) **미니PC IPv4 및 Ubuntu 수신 계정명** (4대)
- 폴별 **Jetson IPv4** (`jetson-a`~`jetson-d`, 4대)
- 카메라 16대(`a-1`~`d-4`: 블릿 `NUN-220J1` 3대 + PTZ `SMH-52652A1BV` 1대)의 **IPv4 · RTSP 포트 · 스트림 경로 · 인증 계정**
  - 중요: 모든 Jetson(4대)이 16대 카메라 RTSP와 4대 미니PC SSH에 접근 가능해야 인계 시 원소속 저장이 동작한다.

## 3. 단계별 배포 절차

### STEP 1. 미니PC 4대 준비 (`pole-a` ~ `pole-d` 각각 1회)

각 미니PC의 **수신 전용 Ubuntu 계정**에서 실행한다(`a`와 `<미니PC-IP>`를 해당 폴 값으로 교체).

```bash
tar -xzf minipc-four-pole-20261127.tar.gz && cd kit
sha256sum -c SHA256SUMS
python3 -B prepare.py a <미니PC-A-IP> \
  --identity-file /home/sawwave/.ssh/minipc_sender \
  --known-hosts /home/sawwave/.ssh/minipc_known_hosts
```

확인:
- `~/CCTV-Storage/{receive.py,prune_archive.py,archive.env,reader.token,camera-destinations.json}` 및 `~/CCTV-Data`, `~/CCTV-Console-UI` 생성 확인.
- 30일 정리 자동화: `~/CCTV-Storage/cctv-minipc-prune.{service,timer}.example`을 계정/경로 확인 후 systemd에 등록(`prune_archive.py --days 30 --owner-archive`로 먼저 dry-run 확인).
- 콘솔·검색 API·TLS 프록시 서비스 등록 및 `https://<미니PC-IP>:8443/api/v1/archive/events?history=1&limit=1` HTTP 200 확인.

### STEP 2. Jetson 4대 ↔ 미니PC 4대 SSH 키 교차 연결 (4 × 4)

각 Jetson(`sawwave` 계정)에 송신 키(`~/.ssh/minipc_sender`)를 준비하고:
1. 4개 Jetson의 공개키(`~/.ssh/minipc_sender.pub`)를 **4개 미니PC 모두의** `~/.ssh/authorized_keys`에 등록.
2. 각 Jetson에서 4개 미니PC 호스트키를 고정 등록:
   ```bash
   ssh-keyscan -t ed25519 <미니PC-A-IP> <미니PC-B-IP> <미니PC-C-IP> <미니PC-D-IP> > ~/.ssh/minipc_known_hosts
   chmod 600 ~/.ssh/minipc_known_hosts
   ```
3. 각 Jetson에서 4개 미니PC로 `ssh -o BatchMode=yes -i ~/.ssh/minipc_sender -o UserKnownHostsFile=~/.ssh/minipc_known_hosts <계정>@<IP> true` 16개 경로 전부 성공 확인.

### STEP 3. `site.json` 1장 작성 → Jetson 4대 현장 설정 생성

1. `hitron-four-pole-site.tar.gz`의 `site.example.json`을 `site.json`으로 복사해 실제 현장 값 입력(비밀번호는 넣지 않음).
2. 같은 `site.json`을 Jetson 4대에 복사한 뒤 각 장비에서 실행(`a` → `b`/`c`/`d`):
   ```bash
   python3 -B configure_site.py site.json --node jetson-a --output "$HOME/poc-site-a-01" --check-ports
   ```
3. 출력(`~/poc-site-<폴>-01/`)의 `a-1`~`d-4/cameras.json`(16개), `minipc-storage.json`, `fleet-layout.json` 권한(0700/0600) 확인.

### STEP 4. Jetson 4대 최종 패키지 설치 및 전환 (`D → C → B → A` 순서)

1. 각 Jetson에서 격리 설치 및 16채널 6 FPS 정책 자동 검증:
   ```bash
   tar -xzf hitron-four-pole-jetson-20261127-final.tar.gz
   python3 -B hitron-four-pole-jetson-20261127-final/install.py \
     --node jetson-a \
     --dest "$HOME/hitron-four-pole-jetson-01" \
     --fleet-layout "$HOME/poc-site-a-01/fleet-layout.json"
   ```
   - 출력 마지막 `"status": "POLICY_OK"` 및 `install-check.json` 확인.
2. 운영 전환 전 **공용 자동 모드 OFF** 확인 후, `D → C → B → A` 순서로 기존 사본 백업 → 교체 → `cctv-edge-auto-four-pole.conf.example` 반영 → 서비스 재시작:
   ```bash
   sudo systemctl restart cctv-edge-orchestration@jetson-<노드>.service
   sudo systemctl restart cctv-edge-auto@jetson-<노드>.service
   ```
3. 4대 모두 혼합 읽기 패키지 반영 확인 뒤 `compact_observations.json`(`{"enabled": true}`) 활성화.
4. 모든 채널 정상 승인 확인 후 공용 자동 모드 ON 복원.

## 4. 배포 후 실물 인수 체크리스트

- [ ] 4개 Jetson `orch=active`, `auto=active`, 30분간 `database is locked=0`, `SSLEOFError=0`
- [ ] `etcd` A/B/C 3멤버 `alarms=[]`, `check_db_health.py --etcd-db-size ...` 정상
- [ ] 16채널(`a-1`~`d-4`) 각각 새 검출 1건 이상이 **원소속 폴 미니PC** `~/CCTV-Data`에 저장되고 타 폴 미니PC에는 0건
- [ ] 임의 채널 1개 타 폴 Jetson 인계(`예: a-3 → jetson-c`) 시 새 사건이 `processing_node=jetson-c`, `origin_id=pole-a`로 **A 미니PC**에 저장·웹 상세 HTTP 200 확인
- [ ] 4개 Jetson `check_db_health.py --jetson-node <노드>` 및 4개 미니PC `prune_archive.py --days 30 --owner-archive` dry-run 통과

## 5. 롤백 기준

- Jetson 교체 시 기존 `~/product-owner-reader-<노드>-v1`은 `.bak-<날짜>`로 보존한다.
- 단, **축약 관측 쓰기(`compact_observations.json`)를 켠 뒤에는** 구형 비호환 reader로 단순 코드 롤백하지 않고 혼합 읽기 지원 버전(`20261126-final` 이상)을 유지한다.
- 미니PC 콘솔은 `~/CCTV-Console-Releases/releases/`의 직전 릴리스로 심볼릭 링크(`~/CCTV-Console-UI`)를 원자 전환해 즉시 복구한다.
