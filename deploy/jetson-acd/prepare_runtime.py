"""기존 네 채널 모델·추론 코드는 재사용하고 시험 입력·출력 설정만 분리한다."""

import argparse
import hashlib
import ipaddress
import json
import os
import re
import stat
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

from prepare_auth import save
from topology import (
    _SAFE_DIR_NAME_RE,
    CAMERAS,
    CURRENT,
    LAYOUT,
    MODEL_TEMPLATES,
    NODES,
    RUNTIME,
    node_python,
    node_template_root,
)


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
                          channel_id=None, metrics_port=None, product_main=None, direct_decoder_interval=None,
                          python_executable=None):
    """검증된 모델·추론 경로는 유지하고 입력과 출력 폴더·승인된 주 모델 추론 주기만 새 시험에 고정한다."""
    allowed_intervals = ('1', '2') if direct_decoder_interval is None else ('0', '1', '2')
    if primary_interval is not None and str(primary_interval) not in allowed_intervals:
        raise ValueError(f'주 모델 추론 주기는 {", ".join(allowed_intervals)}만 허용')
    if direct_decoder_interval is not None and (
        type(direct_decoder_interval) is not int or not 0 <= direct_decoder_interval <= 30
    ):
        raise ValueError('직결 디코더 간격은 0~30 정수만 허용')
    cameras = [dict(camera) for camera in cameras]
    cameras[0]['source'] = source
    data = dict(manifest_data)
    data['argv'] = list(data['argv'])
    if python_executable is not None:
        # 예비 보드나 스왑된 장비의 가상환경 이름이 템플릿 원본과 달라도 serve.py 검증 경로와 일치시킨다.
        py_path = Path(python_executable)
        if not py_path.is_absolute() or not py_path.is_file():
            raise ValueError(f'{channel_id or "runtime"}: 제품 전용 Python 실행 파일이 없습니다')
        data['argv'][0] = str(py_path)
    if product_main is not None:
        # 4폴의 모든 채널은 현장 모델을 유지하면서 같은 출고 코드로 기동한다.
        if data['argv'][1:3] != ['-B', str(origin / 'application/main.py')] or not product_main.is_file():
            raise ValueError(f'{channel_id}: 제품 실행 스크립트 경로 불일치')
        data['argv'][2] = str(product_main)
    pos = data['argv'].index('--cameras') + 1
    if data['argv'][pos] != str(origin / 'cameras.json'):
        raise ValueError('원본 카메라 인자 불일치')
    data['argv'][pos] = str(dest / 'cameras.json')
    data['cwd'] = str(dest / 'work')
    data['environment_file'] = str(dest / 'environment.json')
    # 모델·추론 설정은 원본 경로를 유지하고 결과를 쓰는 work 경로만 분리한다.
    environment = {key: value.replace(str(origin / 'work'), str(dest / 'work'))
                   if isinstance(value, str) else value for key, value in environment.items()}
    # 현장 PTZ는 정방향으로 설치되므로 시험실 템플릿의 임시 180도 회전 설정을 전파하지 않는다.
    if 'DS_ROTATE_180_CAMERAS' in environment:
        environment['DS_ROTATE_180_CAMERAS'] = ''
    if channel_id is not None:
        # 동일 모델을 쓰는 다른 폴 채널도 결과 ID와 metrics 포트를 독립시킨다.
        cameras[0]['id'] = data['camera_id'] = channel_id
        data['metrics_url'] = f'http://127.0.0.1:{metrics_port}/metrics'
    if primary_interval is not None:
        environment['DS_PRIMARY_INTERVAL'] = str(primary_interval)
    if direct_decoder_interval is not None:
        # 영상 원본은 유지하고 GPU에 넘기는 간격을 제한한다. 0은 저속 원본의 전체 프레임을 사용한다.
        environment.update(DS_RTSP_TCP_ONLY='1', DS_DECODER_DROP_FRAME_INTERVAL=str(direct_decoder_interval))
    else:
        # 중계 입력은 주 모델에서만 간격을 조정한다. 기존 TCP 전송 설정은 보존한다.
        environment.pop('DS_DECODER_DROP_FRAME_INTERVAL', None)
    return data, environment, cameras


def field_camera_file(site_dir, camera, read_private):
    """현장에서 생성한 채널 설정만 사용하고 다른 폴의 자격이나 주소를 로그에 남기지 않는다."""
    cameras = read_private(site_dir / camera / 'cameras.json')
    if not isinstance(cameras, list) or len(cameras) != 1 or not isinstance(cameras[0], dict):
        raise ValueError(f'{camera}: 현장 카메라 설정 한 건 필요')
    entry = cameras[0]
    if entry.get('id') != camera or entry.get('enabled') is not True or not isinstance(entry.get('source'), str):
        raise ValueError(f'{camera}: 현장 채널 ID·활성 상태·입력 확인 필요')
    url = urlsplit(entry['source'])
    if (url.scheme != 'rtsp' or not url.hostname or not url.port or not url.username or not url.password
            or not url.path.strip('/') or url.fragment or any(ord(c) < 32 for c in entry['source'])):
        raise ValueError(f'{camera}: 인증된 현장 RTSP 입력 필요')
    return cameras


def checked_helmet_engine(path, expected):
    """현장 장비에서 검증된 엔진 한 건의 경로와 지문을 준비 단계에서 묶는다."""
    if path is None and expected is None:
        return None
    if path is None or not isinstance(expected, str) or not re.fullmatch(r'[0-9a-f]{64}', expected):
        raise ValueError('헬멧 엔진 절대 경로와 SHA256을 함께 지정하세요')
    path = Path(path)
    if not path.is_absolute() or path.resolve(strict=True) != path:
        raise ValueError('헬멧 엔진은 링크가 없는 절대 경로여야 합니다')
    with path.open('rb') as source:
        info = os.fstat(source.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o022 or not info.st_size:
            raise ValueError('보호된 일반 헬멧 엔진 파일이 필요합니다')
        digest = hashlib.sha256()
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError('헬멧 엔진 실제 파일 SHA256 불일치')
    return str(path), expected


def select_helmet_engine(data, engine):
    """검증된 템플릿의 같은 헬멧 모델을 가리키는 두 경로만 한꺼번에 바꾼다."""
    argv = data['argv']
    if argv.count('--helmet-model') != 1 or argv[-1] == '--helmet-model':
        raise ValueError('헬멧 모델 인자 한 건이 필요합니다')
    index = argv.index('--helmet-model') + 1
    models = [dict(model) for model in data['models']]
    selected = [model for model in models if model['path'] == argv[index]]
    if len(selected) != 1 or selected[0]['model_id'] != 'helmet':
        raise ValueError('헬멧 모델 선언과 기동 인자 불일치')
    argv[index] = engine[0]
    selected[0].update(path=engine[0], sha256=engine[1])
    data['models'] = models


def prepare(node, reader=None, *, site_dir=None, primary_interval=None, direct_decoder_interval=None,
            helmet_engine=None, helmet_engine_sha256=None, template_dir=None):
    home = Path.home()
    if (home != Path('/home/sawwave') or os.geteuid() == 0
            or Path('/etc/machine-id').read_text().strip() != NODES[node]['machine_id']):
        raise ValueError('장비/사용자 불일치')
    if template_dir is not None and (
        not isinstance(template_dir, str) or not _SAFE_DIR_NAME_RE.fullmatch(template_dir)
    ):
        raise ValueError('템플릿 폴더 이름은 경로 구분자가 없는 단일 폴더명이어야 합니다')
    if primary_interval is None:
        primary_interval = '2' if site_dir is None else '0'
    if site_dir is not None and direct_decoder_interval is None:
        direct_decoder_interval = 3
    if site_dir is None and direct_decoder_interval is not None:
        raise ValueError('디코더 간격은 현장 직결 입력에서만 지정합니다')
    sys.path.insert(0, str(CURRENT / 'application'))
    from src.services.edge_service import ServiceManifest, _private_json

    if (reader is None) == (site_dir is None) or (site_dir is not None and LAYOUT != 'four-pole'):
        raise ValueError('시험 reader 또는 4폴 현장 설정이 필요합니다')
    replacement = checked_helmet_engine(helmet_engine, helmet_engine_sha256)
    if replacement is not None and site_dir is None:
        raise ValueError('장비별 헬멧 엔진은 현장 설정에서만 변경합니다')
    reader_data = _private_json(reader) if reader is not None else None
    sources = reader_sources(reader_data, time.time()) if reader is not None else {}
    output = RUNTIME
    if output.exists() or output.is_symlink():
        raise FileExistsError('기존 시험 설정을 덮지 않습니다')
    original_root = (home / template_dir) if template_dir is not None else node_template_root(node, home)
    selected_python = node_python(node, home) if LAYOUT == 'four-pole' else None
    prepared = []
    for index, camera in enumerate(CAMERAS):
        template = MODEL_TEMPLATES[index % len(MODEL_TEMPLATES)]
        origin, dest = original_root / template, output / camera
        manifest = ServiceManifest(origin / 'manifest.json')
        manifest.verify_models()
        if manifest.data['camera_id'] != template or manifest.data['manifest_id'] != 'product-pose-helmet-v1':
            raise ValueError('원본 제품 manifest 불일치')
        environment = _private_json(origin / 'environment.json')
        # 직결 템플릿의 0도 유효하며 실제 출력에는 위에서 선택한 주 모델 간격을 적용한다.
        if environment.get('DS_PRIMARY_INTERVAL') not in ('0', '1', '2') or environment.get('DS_HELMET_INTERVAL') != '1':
            raise ValueError('기존 추론 주기 불일치')
        cameras = _private_json(origin / 'cameras.json')
        if len(cameras) != 1 or cameras[0]['id'] != template:
            raise ValueError('원본 카메라 구성 불일치')
        site_cameras = field_camera_file(site_dir, camera, _private_json) if site_dir is not None else None
        source = site_cameras[0]['source'] if site_cameras is not None else sources[camera]
        data, environment, cameras = runtime_configuration(
            origin, dest, manifest.data, environment, cameras, source,
            primary_interval=str(primary_interval), direct_decoder_interval=direct_decoder_interval,
            channel_id=camera if LAYOUT == 'four-pole' else None, metrics_port=18770 + index,
            product_main=CURRENT / 'application/main.py' if LAYOUT == 'four-pole' else None,
            python_executable=selected_python,
        )
        if replacement is not None:
            select_helmet_engine(data, replacement)
        if site_cameras is not None:
            cameras = site_cameras
        prepared.append((dest, data, environment, cameras))
    output.mkdir(mode=0o700)
    for dest, data, environment, cameras in prepared:
        dest.mkdir(mode=0o700)
        (dest / 'work').mkdir(mode=0o700)
        for name, value in [('manifest.json', data), ('environment.json', environment), ('cameras.json', cameras)]:
            save(dest / name, value)
        ServiceManifest(dest / 'manifest.json').verify_models()
    if reader_data is not None:
        save(output / 'input-window.json', {'expires_at': reader_data['expires_at']})
    print(json.dumps({'status': ('FOUR_POLE_RUNTIMES_PREPARED_NOT_RUNNING' if LAYOUT == 'four-pole'
                                 else 'FOUR_RUNTIMES_PREPARED_NOT_RUNNING'), 'node': node,
                      'cameras': list(CAMERAS), 'primary_interval': str(primary_interval),
                      'direct_decoder_interval': direct_decoder_interval,
                      'gpu_started': False}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--node', choices=NODES, required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--reader', type=Path)
    inputs.add_argument('--site-dir', type=Path, help='configure_site.py가 만든 16채널 비공개 폴더')
    parser.add_argument('--primary-interval', choices=('0', '1', '2'),
                        help='디코더 출력 중 주 모델이 건너뛸 수. 기본 직결 0, 중계 2')
    parser.add_argument('--decoder-drop-frame-interval', type=int, metavar='0..30',
                        help='직결 디코더가 원본 N개당 1개 전달. 기본 3, 0은 생략 없음')
    parser.add_argument('--helmet-engine', type=Path, help='이 장비에서 검증한 새 헬멧 엔진 절대 경로')
    parser.add_argument('--helmet-engine-sha256', help='검증한 엔진과 한 쌍으로 적용할 SHA256')
    parser.add_argument('--template-dir', help='보드 스왑 시 참조할 홈 하위 템플릿 폴더명 (예: product-four-c-01)')
    args = parser.parse_args()
    os.umask(0o077)
    prepare(args.node, args.reader, site_dir=args.site_dir, primary_interval=args.primary_interval,
            direct_decoder_interval=args.decoder_drop_frame_interval, helmet_engine=args.helmet_engine,
            helmet_engine_sha256=args.helmet_engine_sha256, template_dir=args.template_dir)
