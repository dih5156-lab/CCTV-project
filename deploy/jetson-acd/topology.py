"""A/B/C/D 4노드·네 채널 시험의 장비·카메라 주소를 한곳에서 정한다. 운영 설정은 변경하지 않는다."""

import json
import re
from pathlib import Path

# B(.191) 복구 완료에 따라 4노드 모두 네 채널 감독자를 준비하고 3멤버 256MiB etcd를 사용한다.
NODES = {
    'jetson-a': {'last_reported_ip': '192.168.88.147',
                 'machine_id': '0083100c0568429ea5d00c5a94d78708',
                 'client': 'etcd-b-address-04/clients/jetson-a-client'},
    'jetson-b': {'last_reported_ip': '192.168.88.191',
                 'machine_id': '4cf640793258424f8ac8ddfc0b1fe89f',
                 'client': 'b-address-191/limited-client'},
    'jetson-c': {'last_reported_ip': '192.168.88.121',
                 'machine_id': 'ea81b569259f4827a7b64ff9f1d74250',
                 'client': 'etcd-b-address-04-clients/jetson-c-client'},
    'jetson-d': {'last_reported_ip': '192.168.88.119',
                 'machine_id': '59be8f28d3464359bdff443a8a09da55',
                 'client': 'etcd-b-address-04-clients/jetson-d-client'},
}
MODEL_TEMPLATES = ('camera_100', 'camera_101', 'camera_102', 'camera_200')


def channel_layout(fleet):
    """감독 포트와 모델 슬롯이 재기동 때 바뀌지 않도록 장비 순서와 폴 내 슬롯 순서를 고정한다."""
    profile = fleet.get('camera_layout', 'test-4')
    if profile == 'test-4':
        return profile, dict.fromkeys(MODEL_TEMPLATES, 'jetson-a')
    poles = fleet.get('pole_cameras')
    if profile != 'four-pole' or not isinstance(poles, dict) or set(poles) != set(NODES):
        raise ValueError('4폴 카메라 소속 목록 필요')
    origins = {}
    for node in NODES:
        cameras = poles[node]
        if not isinstance(cameras, list) or len(cameras) != 4:
            raise ValueError('폴마다 슬롯 순서대로 카메라 4개 필요')
        for camera in cameras:
            if (not isinstance(camera, str) or not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}', camera)
                    or camera in origins or camera in MODEL_TEMPLATES):
                raise ValueError('기존 시험 채널과 겹치지 않는 고유 카메라 ID 필요')
            origins[camera] = node
    return profile, origins


def product_root(fleet):
    """현장 묶음이 운영 중인 시험 제품 사본을 덮지 않고 자기 application을 쓰도록 제품 경로를 고른다."""
    # 키가 없으면 기존 시험 장비 경로를 그대로 써서 운영 중인 test-4 묶음의 동작을 바꾸지 않는다.
    root = Path(fleet.get('product_root', '/home/sawwave/product-owner-current'))
    if not root.is_absolute() or '..' in root.parts:
        raise ValueError('product_root는 절대 경로여야 함')
    return root


_FLEET = json.loads(Path(__file__).with_name('fleet.json').read_text())
# 현장 AP 대역으로 Jetson IP가 바뀌어도 fleet.json 한 곳만 수정하면 etcd·DDS·인증 경로가 함께 전환된다.
for _node_name, _node_meta in (_FLEET.get('nodes') or {}).items():
    if _node_name in NODES and isinstance(_node_meta, dict) and _node_meta.get('last_reported_ip'):
        NODES[_node_name] = dict(NODES[_node_name], last_reported_ip=str(_node_meta['last_reported_ip']))
LAYOUT, CAMERA_ORIGINS = channel_layout(_FLEET)
CAMERAS = tuple(CAMERA_ORIGINS)
# 이전 3노드 인증·런타임 기록을 덮어쓰지 않고 4노드 전용 새 경로를 사용한다.
TARGET = Path('/home/sawwave/product-abcd-auth-01')
DOMAIN = 83
ENDPOINTS = [
    f"https://{NODES[name]['last_reported_ip']}:12379"
    for name in ('jetson-a', 'jetson-b', 'jetson-c')
]


def peer_ips():
    """FastDDS unicast initialPeersList에 넣을 현재 4노드 IP 목록을 반환한다."""
    return [NODES[name]['last_reported_ip'] for name in ('jetson-a', 'jetson-b', 'jetson-c', 'jetson-d')]
CURRENT = product_root(_FLEET)
# trial10(30/15) 런타임을 보존하고 30/10(DS_PRIMARY_INTERVAL=2) 시험은 새 격리 경로를 사용한다.
RUNTIME = Path('/home/sawwave/product-abcd-runtime-02')
if LAYOUT == 'four-pole':
    # 시험 채널의 기존 인증과 송신 기록을 보존할 별도 배포 경로다.
    TARGET = TARGET.with_name('product-four-pole-auth-01')
    RUNTIME = RUNTIME.with_name('product-four-pole-runtime-01')


# 출고본은 설치 시 검증한 제품과 새 클러스터의 세대를 참조한다.
def expected_product(node, home):
    if LAYOUT == "four-pole":
        return Path(__file__).resolve().parent.parent / "product"
    return home / ("product-owner-reader-" + node + "-v1")


def cluster_identity():
    if LAYOUT != "four-pole":
        # 시험 클러스터 ID는 장비별로 배포한 제한 계정의 cluster.json에서 확인한다.
        return None, "0f03050c-c839-43d0-9051-c1ee53181b46"
    pin = TARGET / "field-cluster.json"
    if not pin.exists():
        # 설치기의 정책 검사에서는 아직 etcd가 기동되기 전이다.
        return None, None
    data = json.loads(pin.read_text())
    return data["cluster_id"], data["controller_boot_id"]


if LAYOUT == "four-pole":
    for name in NODES:
        NODES[name]["client"] = str(TARGET / "nodes" / name / "etcd-client")


def camera_peers(ip, directory, node):
    """각 장비가 네 채널을 개별 감독자로 인계받게 한다. 등록이 GPU 시작을 뜻하지 않는다."""
    return {camera: {'url': f'https://{ip}:{18444 + index}',
                     'ca_file': str(directory / 'ca.crt'),
                     'credentials_file': str(directory / f'{node}-service-roles.json')}
            for index, camera in enumerate(CAMERAS)}


def service_queries(cameras, directory):
    """Agent에는 제어 토큰 대신 자기 감독자 조회 토큰 경로만 전달한다."""
    return {camera: {'url': item['url'], 'ca_file': str(directory / 'ca.crt'),
                     'token_file': str(directory / 'service-reader.token')}
            for camera, item in cameras.items()}
