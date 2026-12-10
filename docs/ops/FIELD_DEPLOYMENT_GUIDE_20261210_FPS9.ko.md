# 4폴 스마트폴 현장 설치·실행 매뉴얼 (`2026-12-10 fps9` 통합 출고본)

> [!IMPORTANT]
> 이 문서는 확정된 통합 출고 폴더 **`poc-release-20261210-fps9-candidate`** (명세 해시 `911186dc49b639dce077cf5ae8718816d7da0c2f005130a9844c2ba844811ce5`) 기준으로 현장에서 **처음부터 끝까지 그대로 따라 실행**할 수 있도록 정리한 실행 가이드입니다.

---

## 0. 전체 설치 흐름 한눈에 보기

```mermaid
flowchart TD
    S0["0. USB 무결성 확인 및 8대 장비 압축 해제"] --> S1["1. site.env 작성 (현장 IP/계정/예비보드 반영)"]
    S1 --> S2["2. Jetson 4대 패키지 설치·런타임 준비·probe 수집"]
    S2 --> S3["3. 준비 호스트(보통 Jetson A)에서 제어 인증·etcd 번들 생성"]
    S3 --> S4["4. Jetson A/B/C 3멤버 etcd 기동 및 클러스터 초기화"]
    S4 --> S5["5. 인증서 배포(A/B/C/D) 및 etcd 바인딩"]
    S5 --> S6["6. 미니PC 1~4 설치 (관제 웹·WebRTC·페일오버)"]
    S6 --> S7["7. Jetson → 미니PC 4대 SSH 송신 신뢰 등록"]
    S7 --> S8["8. Jetson 4대 부팅 서비스(systemd) 등록·기동"]
    S8 --> S9["9. 각 폴 카메라 4대 최초 담당 배정(assign-origin) 및 인수 확인"]
```

> [!WARNING]
> **etcd 정족수 주의**: 신규 클러스터 초기화(`4단계`)는 **Jetson A·B·C 3대가 모두 켜져 네트워크로 연결된 상태**에서 진행해야 합니다. 운영 중에도 A·B·C 중 최소 2대가 살아 있어야 정족수가 유지됩니다.

---

## 1단계: USB 무결성 검증 및 장비별 압축 해제

USB를 마운트한 폴더(예: `/media/sawwave/SMARTPOLE_USB/poc-release-20261210-fps9-candidate`)로 이동한 뒤 **가장 먼저 전체 해시를 검증**합니다.

```bash
cd /media/sawwave/SMARTPOLE_USB/poc-release-20261210-fps9-candidate
sha256sum -c SHA256SUMS.txt
```

**정상 출력 예시:**
```text
README.md: 성공
field-authority-drain-20261210-fps9.tar.gz: 성공
minipc-four-pole-poc-20261209-field.tar.gz: 성공
... (21개 항목 전부 성공)
```

### 1-1. Jetson 4대(A·B·C·D) 각각에서 해제

> `sawwave` 일반 계정으로 실행합니다 (`root` 금지).

```bash
mkdir -p "$HOME/poc-setup/hitron-20261126" "$HOME/poc-setup/hitron-20261209"
tar -xzf hitron-four-pole-site.tar.gz -C "$HOME/poc-setup/hitron-20261126"
tar -xzf field-authority-drain-20261210-fps9.tar.gz -C "$HOME/poc-setup/hitron-20261209"
cp -r field-setup "$HOME/field-setup"

# 압축 해제 무결성 확인 (출력 없이 종료코드 0이면 정상)
(cd "$HOME/poc-setup/hitron-20261209/field-authority-drain-20261210-fps9" && sha256sum -c --quiet PACKAGE_SHA256SUMS) && echo "JETSON_PKG_OK"
```

### 1-2. 미니PC 4대(1~4번) 각각에서 해제

> 각 미니PC의 현장 계정(`sawwaveminipc1`~`4` 등)으로 실행합니다.

```bash
# 반입 전 1회 사전 점검 (SSH, Linger, 디스크 확인)
sh 현장점검/02_미니PC_반출점검.sh

# 패키지 해제 및 무결성 확인
tar -xzf minipc-four-pole-poc-20261209-field.tar.gz -C "$HOME"
cp -r field-setup "$HOME/field-setup"
(cd "$HOME/minipc-four-pole-poc-20261209-field" && sha256sum -c --quiet USB_SHA256SUMS) && echo "MINIPC_PKG_OK"
```

> [!TIP]
> **폐쇄망 브라우저 H.264 코덱 사전 확인**: 미니PC 브라우저로 `현장점검/03_관제브라우저_H264.html`을 열어 H.264 수신 지원 여부를 확인하세요. 코덱이 없는 새 Firefox 프로필은 라이브 4화면이 0 FPS로 나오므로 반입 전 OpenH264가 준비된 프로필로 확인해야 합니다.

---

## 2단계: `site.env` 현장 설정 작성 (8대 장비 공통 파일)

한 곳에서 `site.env`를 정확히 작성한 뒤 **Jetson 4대와 미니PC 4대의 `~/field-setup/site.env`에 동일한 파일을 복사**합니다.

### 참고 예시 ①: 현장 대역이 `192.168.50.x`로 바뀐 표준 구성

```bash
cd ~/field-setup
cp site.env.example site.env
nano site.env
```

```ini
# 대역만 바뀌면 아래 1줄만 바꿔도 전체 IP가 자동 치환됩니다.
SITE_SUBNET_PREFIX=192.168.50
SITE_AUTO_SESSION_CIDR=${SITE_SUBNET_PREFIX}.0/24

# Jetson 4대 (고정 IP 필수)
JETSON_USER=sawwave
JETSON_A_IP=${SITE_SUBNET_PREFIX}.51
JETSON_B_IP=${SITE_SUBNET_PREFIX}.52
JETSON_C_IP=${SITE_SUBNET_PREFIX}.53
JETSON_D_IP=${SITE_SUBNET_PREFIX}.54
JETSON_CONTROLLER_PORT=18443

# 미니PC 4대 (현장 계정·고정 IP)
MINIPC_A_USER=sawwaveminipc1
MINIPC_B_USER=sawwaveminipc2
MINIPC_C_USER=sawwaveminipc3
MINIPC_D_USER=sawwaveminipc4
MINIPC_A_IP=${SITE_SUBNET_PREFIX}.61
MINIPC_B_IP=${SITE_SUBNET_PREFIX}.62
MINIPC_C_IP=${SITE_SUBNET_PREFIX}.63
MINIPC_D_IP=${SITE_SUBNET_PREFIX}.64

# 개별 IP가 불규칙하면 해당 줄만 직접 IP로 덮어쓰면 됩니다.
CAM_A1_IP=192.168.50.10
CAM_A2_IP=192.168.50.11
CAM_A3_IP=192.168.50.12
CAM_A4_IP=192.168.50.110
```

### 참고 예시 ②: 현장에서 예비 보드 투입 또는 보드 위치 스왑 시 (선택)

출고 실물 보드 A~D를 그대로 제자리에 꽂는다면 `JETSON_*_MACHINE_ID`·`VENV`·`TEMPLATE_DIR`은 **비워 두면 됩니다**.
만약 **Pole B에 예비 보드를 투입**하거나 **A와 C 보드를 서로 바꿔 달았다면**, 해당 보드에서 `cat /etc/machine-id`를 확인해 `site.env`에 추가합니다.

```ini
# 예시: Pole B에 새 예비 보드(venv=cctv-ds71)를 넣은 경우
JETSON_B_MACHINE_ID=99999999999999999999999999999999
JETSON_B_VENV=cctv-ds71
JETSON_B_TEMPLATE_DIR=product-four-b-01
```

### 설정 검증 (필수)

```bash
python3 -B field_setup.py show --env site.env
```

**정상 출력 예시:**
```text
네트워크 접두사: 192.168.50
관제 자동연결 CIDR: 192.168.50.0/24
Jetson 계정/포트: sawwave / controller:18443
미니PC 포트: HTTPS=8443, Archive=8090, WebRTC=18889
------------------------------------------------------------------------------
Pole A | Jetson: jetson-a (192.168.50.51) | MiniPC: sawwaveminipc1@192.168.50.61
         Cameras: a-1=192.168.50.10, a-2=192.168.50.11, a-3=192.168.50.12, a-4=192.168.50.110
...
--node-ips 값: jetson-a=192.168.50.51,jetson-b=192.168.50.52,jetson-c=192.168.50.53,jetson-d=192.168.50.54
```

---

## 3단계: Jetson 4대 패키지 설치 · 런타임 준비 · probe 수집

**Jetson A, B, C, D 각각**에서 자기 폴 문자(`a`, `b`, `c`, `d`)를 지정해 실행합니다.

### 참고 예시: Jetson A (`pole=a`)

```bash
cd ~/field-setup
pole=a

# 1) 카메라 RTSP 계정/비밀번호 입력(대화형) + 패키지 설치 + 16채널 정책 검사
python3 -B field_setup.py install-jetson --env site.env --pole "$pole" --check-ports

# 2) 16채널 런타임 manifest 생성 (기본: 30 FPS 입력 -> 디코더 3프레임당 1개 -> 주 모델 10 Hz)
python3 -B ~/four-pole-current/kit/prepare_runtime.py --node "jetson-$pole" \
  --site-dir "$HOME/poc-site-$pole-01"

# 3) 장비 식별 probe 파일 생성 (4단계 클러스터 인증용)
python3 -B ~/four-pole-current/kit/vendor/node.py probe --node "jetson-$pole" > "$HOME/jetson-$pole.json"
```

> [!NOTE]
> * **Jetson B/C/D**에서는 맨 위 `pole=a`만 `pole=b`, `pole=c`, `pole=d`로 바꿔 동일하게 실행합니다.
> * 설치 직후 `~/four-pole-current/install-check.json`에서 `"status": "POLICY_OK"`와 `"runtime_python_files": 243`을 확인합니다.
> * 카메라 원본이 30 FPS가 아니라 **15 FPS**라면 `prepare_runtime.py`에 `--decoder-drop-frame-interval 2`를 추가합니다.

---

## 4단계: 신규 사이트 제어 인증서 및 3멤버 etcd 클러스터 초기화

### 4-1. 준비 호스트(보통 Jetson A)에서 4대 probe 취합 및 인증서·etcd 묶음 생성

```bash
# Jetson A에서 4대 probe JSON을 비공개 폴더(0700)로 수집
install -d -m 700 ~/field-probes
cp ~/jetson-a.json ~/field-probes/
scp sawwave@192.168.50.52:~/jetson-b.json ~/field-probes/
scp sawwave@192.168.50.53:~/jetson-c.json ~/field-probes/
scp sawwave@192.168.50.54:~/jetson-d.json ~/field-probes/

# 제어기 HTTPS CA + SROS2 키스토어 + etcd 3멤버(A/B/C) + 미니PC 관제 토큰 9개 일괄 생성
cd ~/field-setup
python3 -B field_setup.py prepare-control --env site.env --probes ~/field-probes --output ~/field-control
```

### 4-2. etcd 멤버 파일 전달 및 A·B·C 3대 기동

```bash
# Jetson A(준비 호스트)에서 A/B/C 각 장비로 자기 멤버 폴더 1개만 전달
cp -a ~/field-control/etcd/jetson-a-member ~/field-member
scp -rp ~/field-control/etcd/jetson-b-member sawwave@192.168.50.52:~/field-member
scp -rp ~/field-control/etcd/jetson-c-member sawwave@192.168.50.53:~/field-member
```

이제 **Jetson A(`pole=a`), B(`pole=b`), C(`pole=c`) 각각**에서 멤버 컨테이너를 기동합니다. *(D는 etcd 클라이언트이므로 기동하지 않음)*

```bash
cd ~/field-setup
pole=a   # B에서는 pole=b, C에서는 pole=c
python3 -B field_setup.py start-member --env site.env --pole "$pole" --member ~/field-member
```

> [!TIP]
> 일반 SSH 세션에서 Docker 권한 오류가 나면 `sudo -H -u sawwave -g docker -- /usr/bin/python3 -B field_setup.py start-member --env site.env --pole "$pole" --member ~/field-member`로 실행하세요.

### 4-3. 클러스터 초기화 및 인증서 4대 배포 · 바인딩

A·B·C 3멤버가 모두 기동된 뒤 **Jetson A(준비 호스트)**에서 초기화를 실행합니다.

```bash
cd ~/field-setup
python3 -B field_setup.py initialize-control --env site.env --output ~/field-control
```

**`FIELD_CONTROL_READY`**가 출력되면 각 Jetson(A·B·C·D)에 자기 인증 폴더만 배포합니다. *(CA 개인키와 etcd admin 계정은 준비 호스트에만 보관)*

```bash
# Jetson A 로컬 배치
install -d -m 700 ~/product-four-pole-auth-01/nodes
cp -p ~/field-control/auth/field-cluster.json ~/product-four-pole-auth-01/
cp -a ~/field-control/auth/nodes/jetson-a ~/product-four-pole-auth-01/nodes/

# Jetson B/C/D 원격 전달 예시
for pair in "b:192.168.50.52" "c:192.168.50.53" "d:192.168.50.54"; do
  p="${pair%%:*}"; ip="${pair##*:}"
  ssh sawwave@"$ip" "install -d -m 700 ~/product-four-pole-auth-01/nodes"
  scp -p ~/field-control/auth/field-cluster.json sawwave@"$ip":~/product-four-pole-auth-01/
  scp -rp ~/field-control/auth/nodes/jetson-"$p" sawwave@"$ip":~/product-four-pole-auth-01/nodes/
done
```

각 Jetson(A·B·C·D)에서 읽기 전용 etcd 바인딩을 수행합니다.

```bash
pole=a   # 각 장비에 맞게 a/b/c/d
python3 -B ~/four-pole-current/kit/bind_owner.py --node "jetson-$pole" \
  --client "$HOME/product-four-pole-auth-01/nodes/jetson-$pole/etcd-client"
```

**정상 출력:** `{"status": "ETCD_BOUND_READ_ONLY", ...}`

---

## 5단계: 미니PC 4대 설치 (관제 웹 · 로컬 4채널 WebRTC · 다중 제어기 페일오버)

### 5-1. 준비 호스트(Jetson A)에서 미니PC 4대로 관제 접근 파일 9개 전달

```bash
for pair in "sawwaveminipc1@192.168.50.61" "sawwaveminipc2@192.168.50.62" "sawwaveminipc3@192.168.50.63" "sawwaveminipc4@192.168.50.64"; do
  scp -rp ~/field-control/minipc-access "$pair:~/field-minipc-access"
done
```

### 5-2. 각 미니PC(1~4번)에서 카메라 입력 파일(`0600`) 작성 및 원클릭 설치

먼저 각 미니PC에서 자기 폴 카메라 4대의 RTSP 입력 파일(`~/field-camera-inputs.json`)을 만듭니다.

```bash
camera_file="$HOME/field-camera-inputs.json"
install -m 600 /dev/null "$camera_file"
nano "$camera_file"
sudo loginctl enable-linger "$USER"
```

**참고 예시 (`~/field-camera-inputs.json`, Pole A 기준 — B/C/D는 `b-1`~`b-4` 등과 IP만 변경):**

```json
{
  "sources": {
    "a-1": "rtsp://USER:PASS@192.168.50.10:554/media/1/1/Profile1",
    "a-2": "rtsp://USER:PASS@192.168.50.11:554/media/1/1/Profile1",
    "a-3": "rtsp://USER:PASS@192.168.50.12:554/media/1/1/Profile1",
    "a-4": "rtsp://USER:PASS@192.168.50.110:554/1/stream1/Profile1"
  },
  "grid_sources": {
    "a-1": "rtsp://USER:PASS@192.168.50.10:554/media/1/2/Profile2",
    "a-2": "rtsp://USER:PASS@192.168.50.11:554/media/1/2/Profile2",
    "a-3": "rtsp://USER:PASS@192.168.50.12:554/media/1/2/Profile2",
    "a-4": "rtsp://USER:PASS@192.168.50.110:554/1/stream3/Profile3"
  },
  "rotate_180": []
}
```

이제 각 미니PC에서 설치 및 다중 제어기 페일오버 설정을 실행합니다.

```bash
cd ~/field-setup
pole=a   # 미니PC 1=a, 2=b, 3=c, 4=d

access="$HOME/field-minipc-access"
secrets="$HOME/CCTV-Console-Secrets"
install -d -m 700 "$secrets"
install -m 600 "$access"/controller-*.token "$secrets/"

python3 -B field_setup.py install-minipc --env site.env --pole "$pole" \
  --jetson-ca "$access/controller-ca.crt" \
  --jetson-reader-token "$access/controller-$pole-reader.token" \
  --jetson-auto-token "$access/controller-$pole-auto.token" \
  --camera-inputs "$HOME/field-camera-inputs.json"

python3 -B field_setup.py render-minipc-failover --env site.env --pole "$pole" --write-active
systemctl --user restart cctv-minipc-console.service

# 3개 서비스 모두 active 확인
systemctl --user is-active cctv-minipc-mediamtx.service cctv-minipc-tls-proxy.service cctv-minipc-console.service
```

브라우저에서 **`https://192.168.50.61:8443/console`**(각 미니PC IP)을 열어 4분할 1080p 라이브 영상이 나오는지 확인합니다.

### 5-3. 로컬 LoRa Edge (`saw-enc` Docker) 및 센서 MQTT 브리지 설치 (미니PC 4대 공통)

현장 미니PC 4대는 출고 기준 Docker 엔진이 미설치 상태이므로, 반입 전 준비 PC(`.136` 등)에서 오프라인 이미지·설정 번들을 추출한 뒤 각 미니PC에 동일하게 배포합니다.

#### ① 반입 전 1회: 오프라인 `saw-enc` 이미지·번들 준비 (`.136` 기준)

```bash
# Docker 이미지 2종(saw-enc + redis:7)을 단일 오프라인 아카이브로 저장
docker save -o enc-images.tar saw-enc:latest redis:7
sha256sum enc-images.tar > enc-images.tar.sha256

# ~/enc 설정 디렉터리(docker-compose.yml, config/server.yml, 인증서, 초기 Redis 스냅샷 포함) 패키징
tar -czf enc-bundle.tar.gz -C "$HOME" enc
sha256sum enc-bundle.tar.gz > enc-bundle.tar.gz.sha256
```

> [!WARNING]
> **보안 주의**: `sensor-mqtt.password`(MQTT 비밀번호)와 `enc-bundle.tar.gz`(TLS 키/클러스터 키)는 `0600` 권한으로 관리하고 Git이나 공용 저장소에 올리지 마세요.

#### ② 각 현장 미니PC(1~4번)에서 `saw-enc` Docker 로드·기동

```bash
# 1) Docker Engine / Compose 플러그인 확인 (폐쇄망이면 사전에 준비한 .deb 번들로 설치)
docker --version && docker compose version

# 2) 오프라인 이미지 로드 및 번들 해제
sha256sum -c enc-images.tar.sha256 enc-bundle.tar.gz.sha256
docker load -i enc-images.tar
tar -xzf enc-bundle.tar.gz -C "$HOME"

# 3) 로컬 LoRa Edge(enc + redis) 기동 및 상태 확인
cd "$HOME/enc"
docker compose up -d
docker ps --format 'table {{.Names}}\t{{.Status}}\t{{.Ports}}'
ss -tuln | grep -E ':(1700|1883|8883) '
```

**정상 출력 기준:** `enc` 상태 `healthy`, `redis` 상태 `Up`, 호스트 포트 `0.0.0.0:1700/udp`, `0.0.0.0:1883/tcp` 리슨 확인.

#### ③ `site.env` + `field_setup.py`로 로컬 센서 MQTT 브리지(`127.0.0.1:1883`) 자동 연동

`~/field-setup/site.env`에 아래 4줄을 채우고 MQTT 비밀번호 파일(`0600`)과 장비명 매핑 파일(`sensor-devices.json`)을 준비한 뒤 `install-minipc`에 인자를 추가해 실행합니다.

```ini
# ~/field-setup/site.env (로컬 enc Docker 기준)
SENSOR_MQTT_HOST=127.0.0.1
SENSOR_MQTT_PORT=1883
SENSOR_MQTT_TOPICS=+/+/up
SENSOR_MQTT_USERNAME=a000000000000001,116de0a1425200d7
```

```bash
# MQTT 비밀번호를 0600 파일로 1회 저장 (CLI 인자로 직접 노출 금지)
install -m 600 /dev/null "$HOME/CCTV-Console-Secrets/sensor-mqtt.password"
nano "$HOME/CCTV-Console-Secrets/sensor-mqtt.password"

cd ~/field-setup
pole=a   # 미니PC 1=a, 2=b, 3=c, 4=d
access="$HOME/field-minipc-access"

python3 -B field_setup.py install-minipc --env site.env --pole "$pole" \
  --jetson-ca "$access/controller-ca.crt" \
  --jetson-reader-token "$access/controller-$pole-reader.token" \
  --jetson-auto-token "$access/controller-$pole-auto.token" \
  --camera-inputs "$HOME/field-camera-inputs.json" \
  --sensor-mqtt-password-file "$HOME/CCTV-Console-Secrets/sensor-mqtt.password" \
  --sensor-devices-file "$HOME/CCTV-Console-Secrets/sensor-devices.json"

# 4개 서비스 모두 active 확인 (센서 MQTT 브리지 포함)
systemctl --user is-active \
  cctv-minipc-mediamtx.service cctv-minipc-tls-proxy.service \
  cctv-minipc-console.service cctv-minipc-sensor-mqtt.service
```

#### ④ 함체 게이트웨이(`lab_GW_1_4`~`4_4`) 연결 확인
- 각 폴 함체 LoRa 게이트웨이의 Semtech UDP Packet Forwarder 목적지를 **해당 폴 미니PC 고정 IP:1700** (`예: 192.168.50.61:1700`)으로 설정합니다.
- 미니PC 웹(`https://<미니PC_IP>:8443/console` → `센서 수신 로그` 탭)에서 상단 장비 요약 카드와 측정값 칩(CO·O₂·온도·기울기)이 실시간 갱신되는지 확인합니다.
- `cctv-minipc-sensor-mqtt.service`는 1~30초 자동 재연결 백오프가 내장되어 있어, 미니PC 재부팅 직후 `enc` Docker가 늦게 기동되더라도 무인 복구됩니다.

---

## 6단계: Jetson → 미니PC 4대 SSH 송신 신뢰 등록

각 미니PC 4대의 Ed25519 호스트 공개키를 확인해 `~/field-minipc-hosts` 파일(4줄)을 만들고 4대 Jetson에 복사합니다.

**참고 예시 (`~/field-minipc-hosts`):**
```text
192.168.50.61 ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAI...minipc1...
192.168.50.62 ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAI...minipc2...
192.168.50.63 ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAI...minipc3...
192.168.50.64 ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAI...minipc4...
```
*(각 미니PC에서 `cat /etc/ssh/ssh_host_ed25519_key.pub` 앞 두 필드만 복사)*

**각 Jetson(A·B·C·D)**에서 실행합니다. *(송신 공개키가 아직 미니PC에 등록 안 됐으면 `--skip-copy-id`를 빼고 실행)*

```bash
cd ~/field-setup
python3 -B field_setup.py setup-ssh --env site.env --trusted-hosts ~/field-minipc-hosts
```

---

## 7단계: Jetson 4대 부팅 서비스(`systemd`) 설치 및 기동

**각 Jetson(A·B·C·D)**에서 자기 폴 문자로 부팅 유닛을 생성·검증·기동합니다.

```bash
cd ~/field-setup
pole=a   # 각 장비에 맞게 a/b/c/d
units="$HOME/field-units-$pole"

member_args=()
if [[ "$pole" != d ]]; then member_args=(--member "$HOME/field-member"); fi

python3 -B field_setup.py render-services --env site.env --pole "$pole" --output "$units" "${member_args[@]}"
systemd-analyze verify "$units"/*.service

# 시스템 유닛 설치 및 기동
sudo install -o root -g root -m 0644 "$units"/*.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now $(basename -a "$units"/*.service)

# 기동 상태 확인
systemctl is-active "cctv-edge-orchestration@jetson-$pole.service" "cctv-edge-auto@jetson-$pole.service"
```

---

## 8단계: 각 폴 카메라 4대 최초 담당 배정 및 현장 인수 확인

서비스가 모두 `active`가 된 뒤 **각 Jetson(A·B·C·D)**에서 아래 명령을 **1회만** 실행해 자기 폴 카메라 4대의 최초 담당을 배정합니다.

```bash
cd ~/field-setup
pole=a   # A에서는 a, B에서는 b, C에서는 c, D에서는 d
python3 -B field_setup.py assign-origin --env site.env --pole "$pole"
```

**정상 출력:** `{"status": "FIELD_ORIGINS_READY", "owners": [...]}`

### 최종 현장 인수 체크리스트

| # | 점검 항목 | 확인 방법 | 합격 기준 |
|---|---|---|---|
| 1 | 4폴 16채널 라이브 표시 | 각 미니PC `https://<미니PC_IP>:8443/console` | 4분할·확대 모두 1080p 정방향 재생, 표시 ≥10 FPS |
| 2 | 실시간 AI 추론·박스 오버레이 | 라이브 탭 `객체감시 ON` + 시스템 탭 | 채널별 추론 **≥6 FPS**, 사람/안전모/낙상/구역 박스 표시 |
| 3 | 원소속 미니PC 저장·검색 | 보관 사건 탭 필터 검색 → 상세·스냅샷 | 사건 ID·이미지 정상 조회, 중복·누락 없음 |
| 4 | 자동 오프로딩·장애 대피·복귀 | 시스템 탭 자동 모드 `ON` → 1노드 중지/부하 → 복구 | 타 폴 인계 후에도 **원소속 미니PC**에 저장, 복구 후 원소속 자동 복귀 |
| 5 | 재부팅 무인 복구 | A/B/C 중 2대 생존 상태에서 1대씩 재부팅 | 부팅 후 etcd·감독자·자동 판단기·웹 관제 자동 복구 |
| 6 | 로컬 LoRa Edge·센서 로그 | `docker ps`(`enc` healthy) + 웹 `센서 수신 로그` 탭 + 외부망 단절 재부팅 | 함체 GW `:1700/udp` → 로컬 `:1883` 수신, 장비 카드·측정값 정상 표시 및 재부팅 후 자동 재연결 |

---

## 9단계: 현장에서 자주 나오는 오류 빠른 대응

| 증상 / 오류 문구 | 원인 | 조치 방법 |
|---|---|---|
| `대상 장비 불일치` | 예비 보드로 교체했거나 보드 위치가 바뀜 | 해당 보드에서 `cat /etc/machine-id` 확인 후 `site.env`의 `JETSON_<폴>_MACHINE_ID`(필요 시 `VENV`·`TEMPLATE_DIR`) 입력 → `install-jetson` 재실행 |
| `중복된 Jetson machine_id` | 보드 스왑 시 한쪽 폴만 `MACHINE_ID`를 수정함 | 바뀐 양쪽 폴의 `JETSON_*_MACHINE_ID`를 모두 갱신 후 `field_setup.py show`로 확인 |
| 브라우저 라이브 4화면이 0 FPS | 폐쇄망 브라우저 프로필에 H.264(OpenH264) 코덱 없음 | `현장점검/03_관제브라우저_H264.html`로 코덱 지원 프로필 확인 후 해당 프로필 사용 |
| 특정 채널이 타 폴에 머무르고 복귀 안 됨 | 원소속 Jetson이 15초 연속 `GPU<80% / RAM<75%`를 못 채움 (`candidate_busy`) | 정상 핑퐁 방지 동작. 즉시 복귀가 필요하면 웹 콘솔 자동 모드 `OFF` 전환 시 원소속 자동 복귀 |
| `etcd` 정족수 오류 / 제어기 재시작 반복 | A·B·C 3멤버 중 2대 이상 연결 불가 | A·B·C 중 최소 2대 네트워크·전원 및 `cctv-field-etcd@jetson-{a,b,c}` 상태 확인 |
