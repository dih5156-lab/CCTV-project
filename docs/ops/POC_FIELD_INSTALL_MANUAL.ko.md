# 4폴 스마트폴 현장 PoC 통합 설치 매뉴얼 (배선 · IP · 미니PC · Jetson)

현장 4폴(Jetson 4대 · 미니PC 4대 `sawwaveminpc1~4` · CCTV 16대 · AP 4대)을 **개발용 Jetson(`.176`) 없이** 처음부터 끝까지 보고 따라 설치할 수 있는 현장용 통합 매뉴얼입니다.

---

## PART 1. 물리 배선 & 고정 IP 설계

### 1-1. 스위치·AP·장비 물리 배선도 (핵심!)
> **주의**: Jetson 포트 2개를 나눠서 `PoE 스위치`와 `AP`를 따로 꽂지 마세요!
> **`8포트 PoE 스위치`와 `4포트 PoE 스위치(업링크)`를 LAN 케이블 1개로 직결**해야 Jetson 1대가 꺼져도 다른 폴 Jetson이 CCTV에 붙어 장애 대피(오케스트레이션)를 수행할 수 있습니다.

```text
[8포트 PoE 스위치]                           [4포트 PoE 스위치 (+1 업링크)]
 ├─ 포트 1~4 : CCTV 4대 (PoE 전원+영상)       ├─ 포트 1~4 : AP 4대 (PoE 전원+통신)
 ├─ 포트 5   : Jetson (Port 1, 고정 IP)       │
 ├─ 포트 6   : 미니PC (고정 IP)               │
 └─ 포트 7   ◀═══════ LAN 케이블 1개 ═══════▶ └─ 업링크(Uplink) 포트
  ※ Jetson Port 2는 비워둠 (현장 정비 노트북 직결용)
```
*(폴마다 AP가 1대씩 흩어져 있다면 각 폴의 `8포트 스위치(포트 7) ↔ 그 폴 AP LAN 포트`를 1선 직결합니다. 같은 스위치 안에 AP 여러 대가 함께 물려 있을 때는 무선 브로드캐스트 루프가 생기지 않도록 AP 설정을 확인하세요.)*

### 1-2. 전체 장비 고정 IP 배치표 (`192.168.0.0/24` 기준)
> **중요**: `etcd`·TLS 인증서·FastDDS 때문에 **Jetson 4대와 미니PC 4대는 절대 DHCP를 쓰지 말고 반드시 고정 IP**로 설정합니다.
> 만약 현장 AP가 다른 고정 대역(예: `192.168.10.x`)만 강제한다면 아래 표에서 **`0`만 그 대역 숫자로 통째로 바꿔서** 적용하면 됩니다.

| 구분 | Pole A (1번) | Pole B (2번) | Pole C (3번) | Pole D (4번) |
|---|---|---|---|---|
| **AP (브리지 관리 IP)** | `192.168.0.1` | `192.168.0.2` | `192.168.0.3` | `192.168.0.4` |
| **CCTV 블릿 3대 + PTZ 1대** | `.10, .11, .12, .110` | `.20, .21, .22, .111` | `.30, .31, .32, .112` | `.40, .41, .42, .113` |
| **Jetson 4대 (고정 IP)** | **`192.168.0.51`** (`jetson-a`) | **`192.168.0.52`** (`jetson-b`) | **`192.168.0.53`** (`jetson-c`) | **`192.168.0.54`** (`jetson-d`) |
| **미니PC 4대 (고정 IP)** | **`192.168.0.61`** (`sawwaveminpc1`) | **`192.168.0.62`** (`sawwaveminpc2`) | **`192.168.0.63`** (`sawwaveminpc3`) | **`192.168.0.64`** (`sawwaveminpc4`) |
| **관제 PC / 노트북** | `192.168.0.70 ~ .79` (또는 AP DHCP 풀을 `.200 ~ .250`으로 분리) |

- **AP 필수 확인**: AP는 **L2 무선 브리지(WDS/Mesh Bridge)** 모드로 설정하고, DHCP가 켜져 있다면 `.1 ~ .150` 구간은 DHCP 할당 범위에서 제외하세요.

### 1-3. Ubuntu 고정 IP 설정 방법 (미니PC · Jetson 공통)
- GUI: `설정 → 네트워크 → 유선(톱니바퀴) → IPv4 → 수동`
  - 주소: 위 표의 자기 장비 IP (예: `192.168.0.61`)
  - 넷마스크: `255.255.255.0`
  - 게이트웨이: **폐쇄망이면 비워둠(공란)**, 인터넷/공유기가 있을 때만 해당 게이트웨이 입력
  - 적용 후 유선 껐다 켜기 → `ip -4 a`로 고정 IP 확인.
- CLI (`nmcli`, GUI 메뉴가 없거나 게이트웨이 공란 적용이 안 될 때):
  ```bash
  nmcli con show   # 유선 연결 이름 확인 (예: "Wired connection 1")
  sudo nmcli con mod "Wired connection 1" ipv4.method manual ipv4.addresses 192.168.0.61/24 ipv4.gateway ""
  sudo nmcli con up "Wired connection 1"
  ```
- *(참고: 현장 AP가 `0번대`가 아닌 다른 대역(예: `192.168.10.x`)을 강제하면, 고정 IP를 새 대역으로 바꾼 뒤 `setup_poc_minipc.py`를 새 IP로 다시 실행하면 5초 만에 인증서·설정이 깔끔하게 덮어씌워집니다.)*

---

## PART 2. 미니PC 4대 (`sawwaveminpc1` ~ `4`) 설치

### 2-1. 1단계 · USB 복사 및 압축 해제 (4대 공통 — 이미 완료 시 건너뜀)
```bash
ls /media/"$USER"/
cp "/media/$USER/<USB이름>/poc-release-20261130/minipc-four-pole-poc-20261130-usb.tar.gz" ~/
cd ~
tar -xzf minipc-four-pole-poc-20261130-usb.tar.gz
cd ~/minipc-four-pole-poc-20261130-usb
sha256sum -c USB_SHA256SUMS
```

### 2-2. 2단계 · 재부팅 자동 기동 허용 & 방화벽 (4대 공통 — 이미 완료 시 건너뜀)
```bash
sudo loginctl enable-linger "$USER"
loginctl show-user "$USER" -p Linger   # Linger=yes 확인
sudo ufw status | grep -q "Status: active" && sudo ufw allow 8443/tcp && sudo ufw allow 8189/tcp && sudo ufw allow 8189/udp || true
```
*(SSH 서버가 없으면 `sudo apt install -y openssh-server openssl` 설치)*

### 2-3. 3단계 · 원클릭 설치 실행 (**`sudo` 절대 붙이지 말 것!**)
각 미니PC에 본인 계정으로 로그인한 뒤, **자기 폴에 해당하는 1블록만** 실행하세요. (`0번대`가 아닌 다른 대역이면 IP의 `0`만 변경)

- **미니PC 1번 (`sawwaveminpc1` · Pole A)**:
  ```bash
  cd ~/minipc-four-pole-poc-20261130-usb
  python3 -B setup_poc_minipc.py --pole a --minipc-ip 192.168.0.61 --jetson-ip 192.168.0.51 --auto-session-cidr 192.168.0.0/24
  ```
- **미니PC 2번 (`sawwaveminpc2` · Pole B)**:
  ```bash
  cd ~/minipc-four-pole-poc-20261130-usb
  python3 -B setup_poc_minipc.py --pole b --minipc-ip 192.168.0.62 --jetson-ip 192.168.0.52 --auto-session-cidr 192.168.0.0/24
  ```
- **미니PC 3번 (`sawwaveminpc3` · Pole C)**:
  ```bash
  cd ~/minipc-four-pole-poc-20261130-usb
  python3 -B setup_poc_minipc.py --pole c --minipc-ip 192.168.0.63 --jetson-ip 192.168.0.53 --auto-session-cidr 192.168.0.0/24
  ```
- **미니PC 4번 (`sawwaveminpc4` · Pole D)**:
  ```bash
  cd ~/minipc-four-pole-poc-20261130-usb
  python3 -B setup_poc_minipc.py --pole d --minipc-ip 192.168.0.64 --jetson-ip 192.168.0.54 --auto-session-cidr 192.168.0.0/24
  ```

*(성공 시 마지막 줄에 `"status": "POC_MINIPC_READY"` 출력)*

### 2-4. 4단계 · 현장 카메라 4대 RTSP 입력 및 로컬 WebRTC 중계 기동
```bash
cp ~/CCTV-Console-Secrets/mediamtx.yml.template ~/CCTV-Console-Secrets/mediamtx.yml
chmod 600 ~/CCTV-Console-Secrets/mediamtx.yml
nano ~/CCTV-Console-Secrets/mediamtx.yml
```
맨 아래 `paths:`의 4개 카메라(`a-1`~`a-4`, Pole B는 `b-1`~`b-4` 등)에 실제 CCTV RTSP 주소와 계정·비밀번호를 넣고 저장(`Ctrl+O` → Enter → `Ctrl+X`)합니다.
- 하이트론 RTSP 경로 규칙 (개발실 실물 기준):
  - 블릿(`NUN-220J1`, 1~3번): `rtsp://<계정>:<비밀번호>@192.168.0.10:554/media/1/1/Profile1`
  - PTZ(`SMH-52652A1BV`, 4번): `rtsp://<계정>:<비밀번호>@192.168.0.110:554/1/stream1/Profile1`
```bash
systemctl --user enable --now cctv-minipc-mediamtx.service
```

### 2-5. 5단계 · 미니PC 동작 확인
```bash
systemctl --user is-active cctv-minipc-console.service cctv-minipc-tls-proxy.service cctv-minipc-mediamtx.service
systemctl --user list-timers "cctv*" --no-pager
```
브라우저에서 **`https://192.168.0.61:8443/console`** (2~4번은 `.62`, `.63`, `.64`) 접속 확인.
*(수동 로그인 토큰이 필요할 때: `cat ~/CCTV-Storage/reader.token`)*

---

## PART 3. Jetson 4대 ↔ 미니PC 4대 SSH 키 교차 연결 (4 × 4 = 16경로)

어느 Jetson이 다른 폴 카메라를 인계받아 처리하더라도 **원소속 미니PC로 사건을 전송**할 수 있게, Jetson 4대와 미니PC 4대를 교차 연결합니다.

각 **Jetson (`sawwave` 계정)**에서 순서대로 실행:
```bash
# 1) 송신 전용 SSH 키가 없으면 생성 (이미 있으면 건너뜀)
[ -f ~/.ssh/minipc_sender ] || ssh-keygen -t ed25519 -N "" -f ~/.ssh/minipc_sender

# 2) 미니PC 4대에 공개키 등록 (비밀번호 각 1회 입력)
ssh-copy-id -i ~/.ssh/minipc_sender.pub sawwaveminpc1@192.168.0.61
ssh-copy-id -i ~/.ssh/minipc_sender.pub sawwaveminpc2@192.168.0.62
ssh-copy-id -i ~/.ssh/minipc_sender.pub sawwaveminpc3@192.168.0.63
ssh-copy-id -i ~/.ssh/minipc_sender.pub sawwaveminpc4@192.168.0.64

# 3) 미니PC 4대 호스트키 고정 등록
ssh-keyscan -t ed25519 192.168.0.61 192.168.0.62 192.168.0.63 192.168.0.64 > ~/.ssh/minipc_known_hosts
chmod 600 ~/.ssh/minipc_known_hosts

# 4) 비밀번호 없이 접속 테스트 (4개 모두 OK 나오면 성공)
for t in sawwaveminpc1@192.168.0.61 sawwaveminpc2@192.168.0.62 sawwaveminpc3@192.168.0.63 sawwaveminpc4@192.168.0.64; do
  ssh -o BatchMode=yes -i ~/.ssh/minipc_sender -o UserKnownHostsFile=~/.ssh/minipc_known_hosts "$t" "echo OK:$t"
done
```

---

## PART 4. Jetson 4대 (`jetson-a` ~ `jetson-d`) 현장 설치

> 이미 A/B/C/D 4대의 `~/poc-setup/hitron-20261130/`에 `hitron-four-pole-jetson-20261130-final.tar.gz`가, `~/poc-setup/hitron-20261126/`에 `hitron-four-pole-site.tar.gz`가 사전 배치되어 있습니다. USB의 파일로 덮어써도 동일합니다.

### 4-1. `site.json` 1장 준비 (USB의 `site.0band.template.json` 바로 사용)
USB의 `poc-release-20261130/site.0band.template.json`에는 `192.168.0.x` IP, `sawwaveminpc1~4`, CCTV 16대 IP(`.10~.113`), 그리고 하이트론 RTSP 경로(블릿 `/media/1/1/Profile1`, PTZ `/1/stream1/Profile1`)가 이미 모두 채워져 있습니다.
- `0번대` 그대로라면 이 파일을 Jetson 4대의 `~/poc-setup/hitron-20261126/site.json`으로 바로 복사해 사용하면 됩니다.
- 만약 현장 AP가 다른 대역(예: `192.168.10.x`)이라면 아래 한 줄로 대역만 바꿔서 복사합니다:
  ```bash
  sed 's/192\.168\.0\./192.168.10./g' site.0band.template.json > ~/poc-setup/hitron-20261126/site.json
  ```

### 4-2. 각 Jetson에서 현장 16채널 설정 생성 (`configure_site.py`)
각 Jetson(`sawwave` 계정)에서 자기 폴 이름(`a/b/c/d`)에 맞춰 실행 (실행 시 카메라 RTSP 계정·비밀번호를 터미널에 입력):
```bash
cd ~/poc-setup/hitron-20261126
# Pole A (jetson-a) — B/C/D는 --node jetson-b/c/d 및 --output ~/poc-site-b/c/d-01로 변경
python3 -B configure_site.py site.json --node jetson-a --output "$HOME/poc-site-a-01" --check-ports
```

### 4-3. Jetson 최종 패키지 설치 (`v1.1.1`, `install.py`)
각 Jetson에서 실행 (`jetson-a` → `b/c/d`, `poc-site-a-01` → `b/c/d` 변경):
```bash
cd ~/poc-setup/hitron-20261130
tar -xzf hitron-four-pole-jetson-20261130-final.tar.gz

# 192.168.0.51~54 고정 IP를 --node-ips로 전달하면 fleet.json·etcd·FastDDS IP가 자동 반영됩니다.
python3 -B hitron-four-pole-jetson-20261130-final/install.py \
  --node jetson-a \
  --dest "$HOME/four-pole-v1.1.1" \
  --fleet-layout "$HOME/poc-site-a-01/fleet-layout.json" \
  --node-ips jetson-a=192.168.0.51,jetson-b=192.168.0.52,jetson-c=192.168.0.53,jetson-d=192.168.0.54

ln -sfn "$HOME/four-pole-v1.1.1" "$HOME/four-pole-current"
```
- 출력 마지막에 **`"status": "POLICY_OK"`**가 나오면 16채널 6 FPS 정책 검증 완료!
- *(만약 현장 AP가 브리지라 개발실 IP `.147/.191/.121/.119`를 그대로 유지하는 A안이라면 `--node-ips` 옵션만 빼면 됩니다.)*

### 4-4. IP가 바뀐 경우(B안: `88번대 → 0번대`) 인증서 & `etcd` 새 IP 기동
- 개발실 IP(`.147/.191/.121/.119`)를 그대로 유지했다면 이 단계는 **건너뜁니다**.
- `192.168.0.51~54`로 IP를 바꿨다면:
  1. `~/four-pole-current/kit/prepare_auth.py`로 새 IP(`0.51~54`) SAN이 들어간 4노드 TLS 인증서·역할 설정을 생성해 A/B/C/D에 배포합니다.
  2. A(`0.51`)·B(`0.52`)·C(`0.53`) 3대에서 현장용 **새 8 GiB `etcd` 3멤버**(`--restart unless-stopped`)를 기동합니다(개발실 시험 이력 없이 0%로 깔끔하게 시작).
  3. 미니PC 4대의 `~/CCTV-Console-Secrets/`에 새 `controller-ca.crt`와 `controller-reader.token`을 복사하고 `nodes-config.json`을 연결한 뒤 `systemctl --user restart cctv-minipc-console.service`로 노드 상태 탭을 연결합니다.

### 4-5. 서비스 전환 (`D → C → B → A` 순서) & 장기 무인 타이머
1. 공용 자동 오케스트레이션 OFF 확인 후 `D → C → B → A` 순으로 `cctv-edge-auto-four-pole.conf.example` 적용 및 재시작:
   ```bash
   sudo systemctl restart cctv-edge-orchestration@jetson-<a|b|c|d>.service
   sudo systemctl restart cctv-edge-auto@jetson-<a|b|c|d>.service
   ```
2. 무인 장기 운영 정리 타이머 등록:
   - `jetson-a`: `~/four-pole-current/kit/cctv-etcd-prune-72h.{service,timer}.example` (매일 03:30)
   - `jetson-a/b/c/d`: `~/four-pole-current/kit/cctv-jetson-prune-sessions@.{service,timer}.example` (매일 04:00)
3. 4대 모두 정상 기동·검출 승인 확인 후 **공용 자동 오케스트레이션 ON** 복원.

---

## PART 5. 현장 최종 검수 & 자주 나오는 문제 해결

### 최종 검수 5가지
- [ ] 미니PC 4대 브라우저(`https://192.168.0.61~64:8443/console`)에서 **개요·4채널 라이브·보관 사건·시스템·설정** 5개 탭 모두 정상 표시
- [ ] 16채널(`a-1`~`d-4`) 사건이 **각 원소속 미니PC**에만 저장되고 타 폴 미니PC에는 0건
- [ ] 임의 카메라 1개를 다른 폴 Jetson으로 인계해도 **원래 폴 미니PC**에 사건이 정상 저장되고 보관함 상세 조회 HTTP 200 확인
- [ ] `jetson-a/b/c` `etcd` 3멤버 `alarms=[]`, 4대 Jetson `orch=active` · `auto=active`
- [ ] 미니PC 4대 재부팅 후 로그인 없이도 콘솔·프록시·MediaMTX·30일 정리 타이머 자동 기동 확인 (`Linger=yes`)

### 자주 나오는 에러 빠른 해결
| 증상 / 에러 | 원인 | 해결 방법 |
|---|---|---|
| `Failed to connect to bus` | `setup_poc_minipc.py`에 `sudo`를 붙였거나 `su`로 전환 | `sudo` 빼고 해당 계정(`sawwaveminpc1~4`)으로 직접 로그인해서 실행 |
| `기존 설정과 다름: camera-destinations.json` | 이전 임시 IP로 이미 1번 돌린 뒤 IP를 바꿔 재실행 | `rm -f ~/CCTV-Storage/camera-destinations.json ~/CCTV-Storage/archive.env` 후 재실행 |
| 웹 라이브 화면이 검은 화면/연결 실패 | `mediamtx.yml` 미작성 또는 `webrtcAdditionalHosts` IP 불일치 | `~/CCTV-Console-Secrets/mediamtx.yml`의 RTSP 주소와 `webrtcAdditionalHosts`를 현재 미니PC IP로 확인 후 `systemctl --user restart cctv-minipc-mediamtx.service` |
| 재부팅 후 웹 접속 안 됨 | `Linger=no` 상태 | `sudo loginctl enable-linger "$USER"` 1회 실행 |
