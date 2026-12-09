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

A폴의 입력 예시는 아래와 같다. 주소는 해당 카메라의 현장 RTSP 주소로 바꾼다. `sources`는 각 채널의 고화질(1080p) H.264 주 스트림을 입력한다. 저사양 미니PC 로컬 모니터용 4분할 경량 전환이 필요할 때만 `grid_sources`에 보조 프로필을 추가하며, 기본 4분할과 확대 화면은 `sources` 고화질을 사용한다. 현장 PTZ는 정방향으로 설치하므로 프로그램상 180도 회전을 적용하지 않고 `"rotate_180": []`로 비워 둔다. B/C/D는 카메라 ID의 폴 문자도 바꾼다.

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
