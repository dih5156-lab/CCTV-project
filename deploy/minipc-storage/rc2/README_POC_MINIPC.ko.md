# 현장 4폴 미니PC (`sawwaveminpc1~4`) 오프라인 원클릭 설치 안내서

이 USB 묶음(`minipc-four-pole-poc-20261204-rc2.tar.gz`) 하나로 **인터넷 없이** 현장 미니PC 4대(`sawwaveminpc1`~`4`)에
수신기(`receive.py`), 30일 자동 정리 타이머(`prune_archive.py`), 관제 웹(`four-pole-web-20261204-rc2`, 단독 모드),
IP-SAN TLS 인증서, 로컬 WebRTC 중계(`mediamtx v1.18.2`), `systemd --user` 서비스 3종을 명령 1줄로 일괄 설치합니다.

## 1. 현장 카메라 입력 준비

설치 전에 미니PC에서 자기 폴의 카메라 4대에 직접 접근할 수 있는지 확인한다. 관리망과 카메라망이 다른 경우 카메라망 주소 또는 경로를 영구 네트워크 프로필에 등록한다. `field-camera-inputs.json`은 미니PC 설치 계정이 소유하는 권한 `0600` 파일이다. 장비에서 편집하고 USB 배포 묶음에는 넣지 않는다. 이 파일을 지정해 재설치하면 콘솔·영상 서비스가 새 설정을 읽으며 관제 화면이 잠시 재연결된다.

```bash
camera_file="$HOME/field-camera-inputs.json"
if [ ! -e "$camera_file" ]; then install -m 600 /dev/null "$camera_file"; fi
nano "$camera_file"
sudo loginctl enable-linger "$USER"
```

A폴의 입력 예시는 아래와 같다. 주소는 해당 카메라의 현장 RTSP 주소로 바꾼다. `sources`는 각 채널 원래 플레이어에서 사용할 H.264 영상이다. PTZ의 4분할에 다른 프로필이 필요할 때만 `grid_sources`에 추가한다. `rotate_180`에는 설치 방향을 보정할 기본 채널 ID를 넣는다. B/C/D는 카메라 ID의 폴 문자도 바꾼다.

```json
{
  "sources": {
    "a-1": "rtsp://camera-1.example.invalid/detail",
    "a-2": "rtsp://camera-2.example.invalid/detail",
    "a-3": "rtsp://camera-3.example.invalid/detail",
    "a-4": "rtsp://camera-4.example.invalid/detail"
  },
  "grid_sources": {"a-4": "rtsp://camera-4.example.invalid/grid"},
  "rotate_180": ["a-4"]
}
```

## 2. 미니PC별 1줄 설치 (각 계정 로그인 후 실행)

> 현장 AP 대역 확정 후 `<미니PC-IP>`, `<Jetson-IP>`, `<현장-대역CIDR>`만 실제 IP로 바꿔 실행하세요.

```bash
tar -xzf minipc-four-pole-poc-20261204-rc2.tar.gz
cd minipc-four-pole-poc-20261204-rc2

# 예: Pole A (sawwaveminpc1) — Pole B/C/D는 --pole b/c/d 및 해당 IP로 변경
python3 -B setup_poc_minipc.py \
  --pole a \
  --minipc-ip <미니PC-A-IP> \
  --jetson-ip <Jetson-A-IP> \
  --auto-session-cidr <현장-대역CIDR> \
  --camera-inputs "$HOME/field-camera-inputs.json"

# 재부팅 후 로그인 없이 자동 기동 허용 (최초 1회)
sudo loginctl enable-linger "$USER"
```

기존 RC1 콘솔을 제자리에서 갱신할 때는 해당 계정에서 아래 릴리스 전환 명령을 사용한다. 기존 사건·토큰·현장 설정은 유지된다.

```bash
sha256sum --strict -c USB_SHA256SUMS
( cd kit && sha256sum --strict -c SHA256SUMS )
python3 -B kit/deploy_minipc_console.py install --bundle kit/console.tar.gz \
  --install-base "$HOME/CCTV-Console-Releases" --current-link "$HOME/CCTV-Console-UI"
systemctl --user restart cctv-minipc-console.service cctv-minipc-tls-proxy.service
```

기존 RC1 장비의 4분할 프로필과 설치 방향을 추가할 때 위 링크 전환을 마친 뒤 현장 계정의 비공개 입력을 사용해 2절 설치 명령을 재실행한다. 기존 제어기 자격 파일과 접근 옵션도 기존 설치와 동일하게 지정한다. 기존 연결이 잠시 재접속된다.

## 3. 설치 확인

- 서비스 상태: `systemctl --user is-active cctv-minipc-console.service cctv-minipc-tls-proxy.service cctv-minipc-mediamtx.service`
- 30일 정리 타이머: `systemctl --user list-timers "cctv*"`
- 브라우저 접속: `https://<미니PC-IP>:8443/console`
- 조회 토큰 위치(자동연결 외 수동 접속 시): `cat ~/CCTV-Storage/reader.token`
