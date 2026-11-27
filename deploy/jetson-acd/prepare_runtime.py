"""기존 네 채널 모델·추론 코드는 재사용하고 시험 입력·출력 설정만 분리한다."""

import argparse
import ipaddress
import json
import os
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

from prepare_auth import save
from topology import CAMERAS, CURRENT, LAYOUT, MODEL_TEMPLATES, NODES, RUNTIME


def reader_sources(data, now):
    """짧은 시험 중계만 허용한다. 만료된 입력으로 GPU를 기동하지 않는다."""
    if (not isinstance(data, dict) or set(data) != {'expires_at', 'sources'}
            or type(data['expires_at']) not in (int, float)
            or not now < data['expires_at'] <= now + 1800
            or not isinstance(data['sources'], dict) or set(data['sources']) != set(CAMERAS)):
        raise ValueError('네 채널의 유효한 제한시간 중계 설정 필요')
    for camera, source in data['sources'].items():
        if not isinstance(source, str):
            raise ValueError('RTSP 주소 형식 오류')
        url = urlsplit(source)
        address = ipaddress.IPv4Address(url.hostname)
        if (url.scheme != 'rtsp' or not address.is_private or address.is_loopback
                or address.is_link_local or address.is_unspecified or address.is_multicast
                or not url.port or not url.username or not url.password
                or url.query or url.fragment or url.path != '/' + camera):
            raise ValueError('인증된 사설 카메라 중계 주소 필요')
    return data['sources']


def runtime_configuration(origin, dest, manifest_data, environment, cameras, source, *, primary_interval=None,
                          channel_id=None, metrics_port=None):
    """검증된 모델·추론 경로는 유지하고 입력과 출력 폴더·승인된 주 모델 추론 주기만 새 시험에 고정한다."""
    if primary_interval is not None and str(primary_interval) not in ('1', '2'):
        raise ValueError('주 모델 추론 주기는 1(30/15) 또는 2(30/10)만 허용')
    cameras = [dict(camera) for camera in cameras]
    cameras[0]['source'] = source
    data = dict(manifest_data)
    data['argv'] = list(data['argv'])
    pos = data['argv'].index('--cameras') + 1
    if data['argv'][pos] != str(origin / 'cameras.json'):
        raise ValueError('원본 카메라 인자 불일치')
    data['argv'][pos] = str(dest / 'cameras.json')
    data['cwd'] = str(dest / 'work')
    data['environment_file'] = str(dest / 'environment.json')
    # 모델·추론 설정은 원본 경로를 유지하고 결과를 쓰는 work 경로만 분리한다.
    environment = {key: value.replace(str(origin / 'work'), str(dest / 'work'))
                   if isinstance(value, str) else value for key, value in environment.items()}
    if channel_id is not None:
        # 동일 모델을 쓰는 다른 폴 채널도 결과 ID·metrics·회전 적용 대상을 독립시킨다.
        old_id = cameras[0]['id']
        cameras[0]['id'] = data['camera_id'] = channel_id
        data['metrics_url'] = f'http://127.0.0.1:{metrics_port}/metrics'
        if environment.get('DS_ROTATE_180_CAMERAS'):
            rotated = environment['DS_ROTATE_180_CAMERAS'].split(',')
            environment['DS_ROTATE_180_CAMERAS'] = ','.join(
                channel_id if item.strip() == old_id else item for item in rotated)
    if primary_interval is not None:
        environment['DS_PRIMARY_INTERVAL'] = str(primary_interval)
    return data, environment, cameras


def prepare(node, reader, *, primary_interval='2'):
    home = Path.home()
    if (home != Path('/home/sawwave') or os.geteuid() == 0
            or Path('/etc/machine-id').read_text().strip() != NODES[node]['machine_id']):
        raise ValueError('장비/사용자 불일치')
    if str(primary_interval) not in ('1', '2'):
        raise ValueError('주 모델 추론 주기는 1 또는 2만 허용')
    sys.path.insert(0, str(CURRENT / 'application'))
    from src.services.edge_service import ServiceManifest, _private_json

    reader_data = _private_json(reader)
    sources = reader_sources(reader_data, time.time())
    output = RUNTIME
    if output.exists() or output.is_symlink():
        raise FileExistsError('기존 시험 설정을 덮지 않습니다')
    original_root = home / ('product-four-' + node[-1] + '-01')
    prepared = []
    for index, camera in enumerate(CAMERAS):
        template = MODEL_TEMPLATES[index % len(MODEL_TEMPLATES)]
        origin, dest = original_root / template, output / camera
        manifest = ServiceManifest(origin / 'manifest.json')
        manifest.verify_models()
        if manifest.data['camera_id'] != template or manifest.data['manifest_id'] != 'product-pose-helmet-v1':
            raise ValueError('원본 제품 manifest 불일치')
        environment = _private_json(origin / 'environment.json')
        if environment.get('DS_PRIMARY_INTERVAL') not in ('1', '2') or environment.get('DS_HELMET_INTERVAL') != '1':
            raise ValueError('기존 추론 주기 불일치')
        cameras = _private_json(origin / 'cameras.json')
        if len(cameras) != 1 or cameras[0]['id'] != template:
            raise ValueError('원본 카메라 구성 불일치')
        data, environment, cameras = runtime_configuration(
            origin, dest, manifest.data, environment, cameras, sources[camera],
            primary_interval=str(primary_interval),
            channel_id=camera if LAYOUT == 'four-pole' else None, metrics_port=18770 + index,
        )
        prepared.append((dest, data, environment, cameras))
    output.mkdir(mode=0o700)
    for dest, data, environment, cameras in prepared:
        dest.mkdir(mode=0o700)
        (dest / 'work').mkdir(mode=0o700)
        for name, value in [('manifest.json', data), ('environment.json', environment), ('cameras.json', cameras)]:
            save(dest / name, value)
        ServiceManifest(dest / 'manifest.json').verify_models()
    save(output / 'input-window.json', {'expires_at': reader_data['expires_at']})
    print(json.dumps({'status': ('FOUR_POLE_RUNTIMES_PREPARED_NOT_RUNNING' if LAYOUT == 'four-pole'
                                 else 'FOUR_RUNTIMES_PREPARED_NOT_RUNNING'), 'node': node,
                      'cameras': list(CAMERAS), 'primary_interval': str(primary_interval),
                      'gpu_started': False}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--node', choices=NODES, required=True)
    parser.add_argument('--reader', type=Path, required=True)
    parser.add_argument('--primary-interval', choices=('1', '2'), default='2',
                        help='30FPS 실시간 입력 대비 주 모델 추론 주기 (1=15FPS, 2=10FPS)')
    args = parser.parse_args()
    os.umask(0o077)
    prepare(args.node, args.reader, primary_interval=args.primary_interval)
