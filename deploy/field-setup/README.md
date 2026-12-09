# 4폴 설치 후보 사용법

현장 관리자가 예약한 VLAN·주소·게이트웨이를 실제 장비에 먼저 적용한다. 이 도구는 설치 파일의 주소를 생성한다. 장비 NIC, DHCP, 스위치 설정은 현장의 관리 대상이다. USB 원본의 무결성을 확인한 다음 장비에 복사한 `site.env`에 제원을 입력한다. 접속 자격은 일반 배포 묶음 밖에 둔다.

## AP와 PoE 망 배치

현장 전용 POC 망을 새로 구성할 수 있다면 네 폴의 PoE 스위치 업링크와 AP의 유선 연결을 한 VLAN에 둔다. AP는 브리지 모드로 연결하고 폴 간 단말 통신을 허용한다. 카메라 고정 주소와 Jetson·미니PC의 고정 또는 DHCP 예약 주소를 하나의 사이트 서브넷에 배정한다. DHCP는 해당 망의 지정 서버 한 곳에서 제공하고 고정 할당과 동적 풀의 중복을 피한다. 네 폴의 16개 카메라는 고유 IP를 사용한다.

기존 두 대역을 함께 쓸 때는 접속 방식을 먼저 확인한다. 같은 VLAN이면 시험 장비의 관리 주소를 유지하면서 예약한 카메라 대역 보조 주소를 부여할 수 있다. 이 보조 주소에는 기본 게이트웨이를 추가하지 않는다. VLAN으로 망을 분리한 현장에서는 관리망과 카메라망 간의 경로, 반환 경로, 필요한 RTSP 접근 정책을 설정한다. VLAN·트렁크가 구성된 포트에서는 해당 VLAN 인터페이스를 쓴다.

대표 시험은 미니PC가 자기 폴 카메라 4대에서 영상을 받고, 원소속 Jetson과 대기 Jetson 양쪽이 같은 카메라를 읽을 수 있어야 통과한다. 개발 중계기를 분리해도 이 경로가 유지되는지 확인한다. Jetson과 미니PC 모두 재부팅 후 실제 인터페이스에서 관리 주소와 카메라 경로를 확인한다. 같은 VLAN의 보조 주소는 현장에서 확인한 영구 NetworkManager 프로필에 저장한다. 설치 계정에서 `ip route get <카메라IP>`의 인터페이스와 출발 주소, 실제 RTSP 연결을 확인한다. `ip addr add`의 임시 주소는 재부팅하면 사라진다.

## Jetson 4대 준비

각 Jetson에서 해당 폴 문자로 실행한다. 아래의 `pole=a`는 A 예시다. 준비된 제품 소스와 모델 엔진, ROS·etcd 고정 ARM64 이미지, 송신 키가 있는 출고 장비를 대상으로 한다. 기존 서비스가 실행 중인 장비는 별도 설치 경로와 정비 창을 사용한다. 설치기는 결과를 `JETSON_CURRENT_LINK`에 연결한다.

```bash
cd ~/field-setup
pole=a
python3 -B field_setup.py show --env site.env
python3 -B field_setup.py install-jetson --env site.env --pole "$pole" --check-ports
```

기본 명령은 이 장비의 카메라별 manifest에 기록된 pose·헬멧 엔진 경로와 SHA-256을 검증해 사용한다. 준비 도구는 새 설정을 한 번만 생성한다. 아래 명령은 앞에서 `pole`을 지정한 셸에서 실행한다.

이 장비에서 새 헬멧 엔진을 생성해 적용할 때는 Jetson 패키지 `README.ko.md`의 ‘장비별 헬멧 엔진 생성과 적용’ 절에 따라 품질과 기동을 검증한다. 그 경우 아래 `prepare_runtime.py`를 처음 실행할 때 `--helmet-engine "$NEW_HELMET_ENGINE" --helmet-engine-sha256 "$NEW_HELMET_SHA256"`을 함께 지정한다. 두 변수에는 이 장비에서 검증한 엔진의 절대경로와 그 파일의 SHA-256을 넣는다.

```bash
python3 -B ~/four-pole-current/kit/prepare_runtime.py --node "jetson-$pole" \
  --site-dir "$HOME/poc-site-$pole-01"
python3 -B ~/four-pole-current/kit/vendor/node.py probe --node "jetson-$pole" > "$HOME/jetson-$pole.json"
```

상시 서비스는 `--continuous`와 그 노드에서 생성한 `poc-site-<폴>-01/minipc-storage.json`을 사용한다. 카메라별 모델 엔진은 원래 장비에 두고 현장용 manifest의 입력과 실행 코드만 검증한 설치본으로 연결한다. 16채널 런타임 준비는 실제 추론 기동과 별개다.

현장 직결 기본값은 30 FPS 원본에서 RTSP/TCP로 수신하고, 디코더가 3프레임당 1개를 전달하며, 주 모델은 전달된 매 프레임을 추론한다. 카메라의 원본 해상도와 헬멧 모델은 유지된다. 현장 원본이 15 FPS이면 위 `prepare_runtime.py` 명령에 `--decoder-drop-frame-interval 2`를 추가해 이론상 7.5 FPS로 시작할 수 있다. `0`은 디코더의 프레임 생략을 끈다. 최종값은 실제 4채널 동시 부하에서 각 채널의 10초당 주 모델 추론 증가량이 60회 이상인지 확인해 결정한다.

## 새 사이트의 제어 인증과 etcd

다음은 **신규 원장** 설치 절차다. 기존 원장의 IP 변경·데이터 이관은 별도 정비 작업이다. 준비 Jetson의 소유자 전용 `~/field-probes`에 A/B/C/D가 각각 출력한 `jetson-a.json`부터 `jetson-d.json`까지 모은다. 새 비공개 출력 폴더를 사용한다. A/B/C 각 장비에서 현장 IP로 포트 12379·12380을 바인딩할 수 있어야 한다.

```bash
cd ~/field-setup
python3 -B field_setup.py prepare-control --env site.env --probes ~/field-probes --output ~/field-control
```

준비 호스트에서 각 멤버의 `~/field-control/etcd/jetson-<폴>-member` 하나만 인증된 SSH로 해당 A/B/C 장비의 `~/field-member`로 전달한다. 소유자와 개인키 권한을 유지한다. 각 멤버에서 자기 폴 문자로 실행한다.

```bash
cd ~/field-setup
pole=a
python3 -B field_setup.py start-member --env site.env --pole "$pole" --member ~/field-member
```

세 멤버 기동 후 준비 호스트에서 실행한다.

위 최초 멤버 생성에는 설치 사용자에게 Docker 사용 권한이 필요하다. 기존 실장비처럼 일반 SSH 계정에서 Docker 조회가 거절되면 장비 터미널에서 해당 명령만 `sudo -H -u sawwave -g docker -- /usr/bin/python3 -B field_setup.py ...`로 실행한다. 이 방식은 멤버 DB와 기동 정보 파일을 설치 계정 소유로 생성한다.

```bash
cd ~/field-setup
python3 -B field_setup.py initialize-control --env site.env --output ~/field-control
```

`FIELD_CONTROL_READY`가 나오면 A/B/C/D 각각에 아래 파일만 보낸다. 기존 경로가 있다면 사이트와 생성 세대를 확인한 후 정비 창에서 전환한다.

| 준비 호스트 원본 | 해당 Jetson의 목적지 |
| --- | --- |
| `~/field-control/auth/field-cluster.json` | `~/product-four-pole-auth-01/field-cluster.json` |
| `~/field-control/auth/nodes/jetson-<폴>/` 전체 | `~/product-four-pole-auth-01/nodes/jetson-<폴>/` |

각 Jetson의 일반 사용자로 실행한다. 전체 CA 개인키와 etcd admin 계정은 준비 호스트에서만 보관한다.

```bash
pole=a
python3 -B ~/four-pole-current/kit/bind_owner.py --node "jetson-$pole" \
  --client "$HOME/product-four-pole-auth-01/nodes/jetson-$pole/etcd-client"
```

## 미니PC 4대 준비

각 폴의 브라우저에서 `https://<그 폴의 미니PC IP>:8443/console`을 연다. 미니PC의 MediaMTX가 자기 폴 카메라 4대의 RTSP를 직접 받고 같은 미니PC가 HTTPS로 영상을 제공한다. 상태·자동 모드는 자기 폴 Jetson이 주 제어기이며 설치한 다른 세 폴의 제어기가 대기한다. 장애로 분석 담당이 바뀌어도 사건의 저장 목적지는 그 카메라의 원소속 미니PC다.

현장 설치 시 개발용 운영 게이트웨이 연결을 해제한다. 영역·모델·얼굴 등 별도 게이트웨이 API가 필요한 운영 기능은 현장에 해당 서비스를 설치하고 별도로 검수할 대상이다. 시험실 카메라 ID나 기존 수신 경로가 현장 배정표와 다른 미니PC는 현장용 새 계정으로 설치하고 기존 사건 원본과 영수증을 보관한다. 기존 제어기 설정이 있는 장비는 해당 현장의 CA·조회·자동모드 자격 세 가지를 함께 지정한다. 제어기 HTTPS 포트는 18443이다. 같은 장비의 두 계정이 8443 포트를 동시에 쓸 수 없으므로, 기존 관제 서비스를 넘기는 시점은 정비 창에 잡는다.

폐쇄망 반입 전에 각 미니PC에서 **관제에 사용할 계정과 브라우저 프로필**로 H.264 WebRTC 수신을 확인한다. 배포 폴더의 `현장점검/03_관제브라우저_H264.html`을 해당 브라우저에서 열거나, 관제 페이지의 개발자 콘솔에서 아래 식을 실행한다.

```javascript
window.RTCRtpReceiver?.getCapabilities?.('video')?.codecs?.some(codec => codec.mimeType.toLowerCase() === 'video/h264')
```

`true`는 브라우저가 H.264 수신을 지원한다고 표시한 결과다. `false`이면 반입 전에 현장 사용이 허용된 브라우저 또는 코덱을 준비하고 같은 프로필로 다시 확인한다. 결과가 `undefined`이면 수신 기능 목록을 읽을 수 없으므로 실물 영상으로 판정한다. 설치 후에는 그 계정에서 직결 4화면이 실제로 재생되는지 확인한다. 시험 미니PC에서는 같은 Firefox에서 코덱이 없는 새 프로필은 4화면 모두 0프레임이었고, 코덱을 준비한 프로필은 네 화면이 재생됐다.

준비 호스트가 생성한 `field-control/minipc-access`의 관제용 파일 9개를 인증된 경로로 각 미니PC의 비공개 `~/field-minipc-access`에 전달한다. 기존 운영 자격을 보존해야 하는 경우 새 계정이나 격리 경로에서 먼저 설치한다. 새 미니PC의 자기 폴 문자를 사용한다.

설치 전에 미니PC에서 자기 폴의 카메라 4대에 직접 접근할 수 있는지 확인한다. 관리망과 카메라망이 다른 경우 카메라망 주소 또는 경로를 영구 네트워크 프로필에 등록한다. `field-camera-inputs.json`은 미니PC 설치 계정이 소유하는 권한 `0600` 파일이다. 장비에서 편집하고 USB 배포 묶음에는 넣지 않는다. 이 파일을 지정해 재설치하면 콘솔·영상 서비스가 새 설정을 읽으며 관제 화면이 잠시 재연결된다.

```bash
camera_file="$HOME/field-camera-inputs.json"
if [ ! -e "$camera_file" ]; then install -m 600 /dev/null "$camera_file"; fi
nano "$camera_file"
sudo loginctl enable-linger "$USER"
```

A폴의 입력 예시는 아래와 같다. 주소는 해당 카메라의 현장 RTSP 주소로 바꾼다. `sources`는 각 채널의 고화질(1080p) H.264 주 스트림을 입력한다. 저사양 미니PC 로컬 모니터에서 4분할 경량 전환이 필요할 때만 `grid_sources`에 보조 프로필을 추가하며, 기본 4분할과 확대 화면은 `sources` 고화질 스트림을 사용한다. 현장 PTZ는 정방향으로 설치하므로 프로그램상 180도 회전을 적용하지 않고 `"rotate_180": []`로 비워 둔다(이전 회전 drop-in이 남아 있어도 해제됨). B/C/D는 카메라 ID의 폴 문자도 바꾼다. 상세·격자 URL의 호스트에는 해당 채널의 현장 대장 IP를 입력한다. 기존 영상 설정이 있는 장비는 재설치 때 입력 파일을 다시 지정한다.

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

```bash
cd ~/field-setup
pole=a
access="$HOME/field-minipc-access"
secrets="$HOME/CCTV-Console-Secrets"
install -d -m 700 "$secrets"
install -m 600 "$access"/controller-*.token "$secrets/"
python3 -B field_setup.py install-minipc --env site.env --pole "$pole" \
  --jetson-ca "$access/controller-ca.crt" --jetson-reader-token "$access/controller-$pole-reader.token" \
  --jetson-auto-token "$access/controller-$pole-auto.token" --camera-inputs "$HOME/field-camera-inputs.json"
python3 -B field_setup.py render-minipc-failover --env site.env --pole "$pole" --write-active
systemctl --user restart cctv-minipc-console.service
```

설치 직후와 재부팅 후에 `systemctl --user is-active cctv-minipc-mediamtx.service cctv-minipc-tls-proxy.service cctv-minipc-console.service`로 세 서비스가 모두 `active`인지 확인하고 실제 4분할과 상세 화면을 연다.

각 미니PC 터미널에서 `ssh-keygen -E sha256 -lf /etc/ssh/ssh_host_ed25519_key.pub`를 실행해 실제 지문을 현장 대장과 대조한다. 같은 공개키 파일로 `실제IP ssh-ed25519 공개키` 형식 네 줄을 작성해 인증된 경로로 각 Jetson의 `~/field-minipc-hosts`에 전달한다. 각 Jetson에서 아래 명령을 실행한다. 송신 공개키를 등록할 때는 `--skip-copy-id`를 뺀다. 네 호스트가 이미 올바르게 고정된 설치는 대장 인자를 생략할 수 있다. 네 경로 모두 인증에 성공해야 송신용 신뢰 파일을 갱신한다.

```bash
cd ~/field-setup
python3 -B field_setup.py setup-ssh --env site.env --trusted-hosts ~/field-minipc-hosts --skip-copy-id
```

## Jetson 부팅 서비스 설치

최초 클러스터 초기화, 노드별 인증·엔진·미니PC 경로 준비 후 **각 Jetson에서** 실행한다. 기존 시험 스택이 실행 중인 장비는 먼저 해당 카메라의 인계·영수증 대조를 마치고 승인된 정비 창을 사용한다. 유닛은 폴별 실제 설치 링크, 16채널 송신 경로, 6 FPS 정책을 사용한다. A/B/C만 기존 etcd 멤버의 복구 유닛을 설치한다.

```bash
cd ~/field-setup
pole=a
units="$HOME/field-units-$pole"
member_args=()
if [[ "$pole" != d ]]; then member_args=(--member "$HOME/field-member"); fi
python3 -B field_setup.py render-services --env site.env --pole "$pole" --output "$units" "${member_args[@]}"
systemd-analyze verify "$units"/*.service
```

아래 블록은 검토한 신규 설치 유닛을 시스템에 복사한다. 기존 구체 유닛의 내용이 다르거나 실행 중인 스택·추가 설정(drop-in)이 있으면 중단한다. 운영 장비는 해당 경로와 실효 `ExecStart`를 확인하고 기존 설정을 보존한 후 별도 정비한다.

```bash
(
  set -eu
  for file in "$units"/*.service; do
    name=${file##*/}
    dst="/etc/systemd/system/$name"
    if systemctl is-active --quiet "$name" ||
       [ -n "$(systemctl show "$name" -p DropInPaths --value)" ] ||
       [ -L "$dst" ] || { [ -e "$dst" ] && ! cmp -s "$file" "$dst"; }; then
      echo "기존 서비스 확인 필요: $name" >&2
      exit 1
    fi
  done
  for file in "$units"/*.service; do sudo install -o root -g root -m 0644 "$file" /etc/systemd/system/; done
  sudo systemctl daemon-reload
  for file in "$units"/*.service; do
    name=${file##*/}
    [ "$(systemctl show "$name" -p FragmentPath --value)" = "/etc/systemd/system/$name" ]
    [ -z "$(systemctl show "$name" -p DropInPaths --value)" ]
    systemctl show "$name" -p User -p WorkingDirectory -p ExecStart
  done
  names=()
  for file in "$units"/*.service; do names+=("${file##*/}"); done
  sudo systemctl enable --now "${names[@]}"
)
```

프로그램이 호출하는 설치 경로와 `~/field-setup`, `site.env`, 멤버 디렉터리는 각 장비의 로컬 디스크에 보관한다. A/B/C에서 감독 유닛이 처음 기존 멤버를 검증하면 해당 컨테이너의 Docker 재시작 정책을 `no`로 넘겨받는다. 이후 부팅 때 관리 IP가 늦으면 다시 시도하며, 장비·클러스터 세대, 기존 컨테이너 ID·마운트·DB·WAL이 맞을 때만 동일 멤버를 시작한다. 계획 정지 시에는 먼저 `sudo systemctl stop cctv-field-etcd@jetson-$pole.service`로 감시를 멈추고 기존 멤버를 정지한다. 장기 정비에는 유닛도 disable한다. 재부팅 검수는 A/B/C 중 두 멤버가 계속 가동되고 있을 때 한 대씩 진행한다.

## 신규 설치의 최초 카메라 배정

제어기와 감독자 기동만으로 빈 원장의 카메라 담당이 생기지는 않는다. **4폴 장비가 준비된 뒤** 각 Jetson의 일반 설치 계정에서 자기 폴 문자로 아래 명령을 한 번 실행한다. 폴마다 자기 카메라 4개를 하나씩 배정해 실제 분석기와 중앙 담당을 대조한다. 중단됐다면 같은 장비·설치·작업 원장으로 재실행한다. 타 폴 담당이나 다른 작업의 준비 중 배정을 만나면 현재 담당을 확인한다. 이 명령은 부팅 서비스에 등록하지 않는다.

```bash
cd ~/field-setup
python3 -B field_setup.py assign-origin --env site.env --pole "$pole"
```

네 폴에서 각각 `FIELD_ORIGINS_READY`와 채널별 실행 세대를 확인하고, 해당 미니PC에 실제 사건과 영수증이 도착하는지 대조한다. B·D만 반입한 상태에서는 A/B/C 3멤버의 정족수를 만들 수 없으므로 신규 원장 초기화와 전체 채널 인수는 나머지 멤버 연결 뒤 진행한다.

## 대표 1폴 인수

관제 프록시는 WebRTC 연결에서 영상만 수신하도록 협상한다. 현장 카메라는 물리적으로 정방향 설치하며 프로그램상 180도 회전을 적용하지 않는다(`rotate_180: []`, Jetson `DS_ROTATE_180_CAMERAS=""`). 4분할과 상세 화면에서 고화질(1080p) 정방향 표시를 확인한다.

Jetson과 미니PC 양쪽에서 카메라 4대의 RTSP 접근 경로를 확인한다. 개발 중계 없이 브라우저 4분할의 실제 표시 프레임과 Jetson 채널별 실제 추론 증가량을 같은 구간에 기록한다. 인계 전·후와 원복 후에 중앙 원장의 카메라 ID, 담당 노드, 배정 ID·epoch·세션을 기록한다. 각 구간에 발생한 시험 사건의 송신 원장, 원소속 미니PC의 수신 영수증·실제 파일 해시, 관제 사건 상세의 처리 Jetson과 기록 ID를 대조한다. 취소된 인계도 시험한 경우에는 해당 후보의 배정 ID·epoch에서 생성된 사건이 일반 관제 목록에 0건이어야 한다. 지속 녹화는 이번 시험 범위에서 제외한다.
