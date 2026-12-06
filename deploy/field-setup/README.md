# 4폴 설치 후보 사용법

현장 관리자가 예약한 VLAN·주소·게이트웨이를 실제 장비에 먼저 적용한다. 이 도구는 설치 파일의 주소를 생성한다. 장비 NIC, DHCP, 스위치 설정은 현장의 관리 대상이다. USB 원본의 무결성을 확인한 다음 장비에 복사한 `site.env`에 제원을 입력한다. 접속 자격은 일반 배포 묶음 밖에 둔다.

## AP와 PoE 망 배치

현장 전용 POC 망을 새로 구성할 수 있다면 네 폴의 PoE 스위치 업링크와 AP의 유선 연결을 한 VLAN에 둔다. AP는 브리지 모드로 연결하고 폴 간 단말 통신을 허용한다. 카메라 고정 주소와 Jetson·미니PC의 고정 또는 DHCP 예약 주소를 하나의 사이트 서브넷에 배정한다. DHCP는 해당 망의 지정 서버 한 곳에서 제공하고 고정 할당과 동적 풀의 중복을 피한다. 네 폴의 16개 카메라는 고유 IP를 사용한다.

기존 두 대역을 함께 쓸 때는 접속 방식을 먼저 확인한다. 같은 VLAN이면 시험 장비의 관리 주소를 유지하면서 예약한 카메라 대역 보조 주소를 부여할 수 있다. 이 보조 주소에는 기본 게이트웨이를 추가하지 않는다. VLAN으로 망을 분리한 현장에서는 관리망과 카메라망 간의 경로, 반환 경로, 필요한 RTSP 접근 정책을 설정한다. VLAN·트렁크가 구성된 포트에서는 해당 VLAN 인터페이스를 쓴다.

대표 시험은 미니PC가 자기 폴 카메라 4대에서 영상을 받고, 원소속 Jetson과 대기 Jetson 양쪽이 같은 카메라를 읽을 수 있어야 통과한다. 개발 중계기를 분리해도 이 경로가 유지되는지 확인한다.

## Jetson 4대 준비

각 Jetson에서 해당 폴 문자로 실행한다. 아래의 `pole=a`는 A 예시다. 준비된 제품 소스와 모델 엔진, ROS·etcd 고정 ARM64 이미지, 송신 키가 있는 출고 장비를 대상으로 한다. 기존 서비스가 실행 중인 장비는 별도 설치 경로와 정비 창을 사용한다. 설치기는 결과를 `JETSON_CURRENT_LINK`에 연결한다.

```bash
cd ~/field-setup
pole=a
python3 -B field_setup.py show --env site.env
python3 -B field_setup.py install-jetson --env site.env --pole "$pole" --check-ports
```

같은 장비에서 압축을 푼 Jetson 패키지의 `README.ko.md` 중 ‘장비별 헬멧 엔진 생성과 적용’ 절을 따른다. 검증한 새 엔진의 절대경로를 `NEW_HELMET_ENGINE`, 검증 결과에 기록한 SHA-256을 `NEW_HELMET_SHA256`에 넣는다. 기존 운영 설정을 보존하도록 준비 도구는 새 설정을 한 번만 생성한다. 아래 명령은 앞서 `pole`을 지정한 같은 셸에서 실행한다.

```bash
python3 -B ~/four-pole-current/kit/prepare_runtime.py --node "jetson-$pole" \
  --site-dir "$HOME/poc-site-$pole-01" \
  --helmet-engine "${NEW_HELMET_ENGINE:?검증한 이 장비의 엔진 절대경로가 필요합니다}" \
  --helmet-engine-sha256 "${NEW_HELMET_SHA256:?검증 결과의 엔진 SHA-256이 필요합니다}"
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

준비 호스트가 생성한 `field-control/minipc-access`의 관제용 파일 9개를 인증된 경로로 각 미니PC의 비공개 `~/field-minipc-access`에 전달한다. 기존 운영 자격을 보존해야 하는 경우 새 계정이나 격리 경로에서 먼저 설치한다. 새 미니PC의 자기 폴 문자를 사용한다.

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

설치 직후와 재부팅 후에 `systemctl --user is-active cctv-minipc-mediamtx.service cctv-minipc-tls-proxy.service cctv-minipc-console.service`로 세 서비스가 모두 `active`인지 확인하고 실제 4분할과 상세 화면을 연다. 각 Jetson에서는 실제 미니PC SSH 호스트키를 현장 대장과 대조한 다음 `python3 -B field_setup.py setup-ssh --env site.env --skip-copy-id`로 4개 경로를 확인한다.

## 대표 1폴 인수

관제 프록시는 WebRTC 연결에서 영상만 수신하도록 협상한다. `rotate_180` 설정이 적용된 채널은 4분할과 상세 화면을 각각 열어 천장·바닥 위치를 확인한다. AI 프리뷰는 Jetson의 `DS_ROTATE_180_CAMERAS` 설정과 실제 추론 영상으로 별도 확인한다.

Jetson과 미니PC 양쪽에서 카메라 4대의 RTSP 접근 경로를 확인한다. 개발 중계 없이 브라우저 4분할의 실제 표시 프레임과 Jetson 채널별 실제 추론 증가량을 같은 구간에 기록한다. 인계 전·후와 원복 후에 중앙 원장의 카메라 ID, 담당 노드, 배정 ID·epoch·세션을 기록한다. 각 구간에 발생한 시험 사건의 송신 원장, 원소속 미니PC의 수신 영수증·실제 파일 해시, 관제 사건 상세의 처리 Jetson과 기록 ID를 대조한다. 취소된 인계도 시험한 경우에는 해당 후보의 배정 ID·epoch에서 생성된 사건이 일반 관제 목록에 0건이어야 한다. 지속 녹화는 이번 시험 범위에서 제외한다.
