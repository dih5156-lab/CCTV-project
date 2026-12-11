import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import test from 'node:test';
import {drawDetectionsOnCanvas, formatDetectionLabel, mountLiveConsole} from '../deploy/minipc-storage/live-console.mjs';

const JPEG_BYTES = Buffer.from([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x02, 0xff, 0xd9]);
const JPEG_B64 = JPEG_BYTES.toString('base64');
const JPEG_SHA = crypto.createHash('sha256').update(JPEG_BYTES).digest('hex');

class FakeElement {
  constructor(tag = 'div', id = '') {
    this.tag = tag;
    this.id = id;
    this.textContent = '';
    this.className = '';
    this.value = '';
    this.hidden = false;
    this.disabled = false;
    this.open = false;
    this.focused = false;
    this.isConnected = true;
    this.dataset = {};
    this.attributes = {};
    this.children = [];
    this.listeners = {};
    this.navigations = [];
    this.classList = {
      classes: new Set(),
      add: name => this.classList.classes.add(name),
      remove: name => this.classList.classes.delete(name),
      contains: name => this.classList.classes.has(name),
    };
  }
  append(...items) { this.children.push(...items); }
  replaceChildren(...items) { this.children = [...items]; }
  setAttribute(k, v) { this.attributes[k] = String(v); }
  set src(value) { this._src = value; this.navigations.push(value); }
  get src() { return this._src; }
  removeAttribute(k) { delete this.attributes[k]; if (k === 'src') delete this._src; }
  addEventListener(name, fn) { (this.listeners[name] ??= []).push(fn); }
  dispatch(name, event = {}) { for (const fn of this.listeners[name] || []) fn(event); }
  showModal() { this.open = true; }
  close() { this.open = false; }
  focus() { this.focused = true; this._doc.activeElement = this; }
}

function buildDoc(nodeStatus = 'enabled') {
  const bySelector = new Map();
  const byId = new Map();
  const doc = {
    body: {dataset: {nodeStatus}},
    activeElement: null,
    defaultView: new FakeElement('window'),
    createElement(tag) {
      const node = new FakeElement(tag);
      node._doc = doc;
      return node;
    },
    getElementById(id) { return byId.get(id) || null; },
    querySelector(sel) { return bySelector.get(sel) || null; },
  };
  const register = (sel, id, tag = 'div') => {
    const node = doc.createElement(tag);
    node.id = id || '';
    if (sel) bySelector.set(sel, node);
    if (id) byId.set(id, node);
    return node;
  };
  register('[data-live-login]', '', 'form');
  register('[data-live-token]', '', 'input');
  register('[data-live-disconnect]', '', 'button');
  register('[data-live-status]', '', 'span');
  register('[data-live-message]', '', 'span');
  register('[data-live-mode-webrtc]', '', 'button');
  register('[data-live-mode-preview]', '', 'button');
  register('[data-live-layout="1ch"]', '', 'button');
  register('[data-live-layout="4ch"]', '', 'button');
  register('[data-live-quality-group]', '', 'div');
  register('[data-live-quality="hd"]', '', 'button');
  register('[data-live-quality="lite"]', '', 'button');
  register('', 'live-display-controls');
  register('[data-live-display-target]', '', 'select');
  register('[data-live-display="annotated"]', '', 'button');
  register('[data-live-display="raw"]', '', 'button');
  register('', 'camera-preview', 'div');
  register('', 'camera-modal-backdrop', 'dialog');
  register('', 'camera-modal-title', 'strong');
  register('', 'camera-modal-id', 'code');
  register('', 'camera-modal-frame', 'iframe');
  register('', 'camera-modal-preview-image', 'img');
  register('', 'camera-modal-close', 'button');
  register('', 'camera-modal-open-stream', 'button');
  return doc;
}

const tick = (ms = 25) => new Promise(resolve => setTimeout(resolve, ms));

test('4채널 기본 WebRTC 카드·담당 배지·스트림 오류 분리 및 추론 프리뷰 SHA-256 전환·해제 정리를 수행한다', async () => {
  const doc = buildDoc('enabled');
  const createdUrls = [];
  const revokedUrls = [];
  const urlApi = {
    createObjectURL: () => { const u = `blob:preview-${createdUrls.length + 1}`; createdUrls.push(u); return u; },
    revokeObjectURL: u => revokedUrls.push(u),
  };

  const fetcher = async url => {
    if (url === '/api/v1/live/cameras') {
      return {
        ok: true, status: 200,
        json: async () => ({
          preview_configured: true,
          cameras: [
            {camera_id: 'camera_100', name: '폴 100', origin_node: 'jetson-a', webrtc_path: '/webrtc/camera_100/'},
            {camera_id: 'camera_200', name: '폴 200', origin_node: 'jetson-a', webrtc_path: '/webrtc/camera_200/', grid_webrtc_path: '/webrtc/camera_200-grid/', raw_webrtc_path: '/webrtc/camera_200_raw/'},
          ],
        }),
      };
    }
    if (url === '/api/v1/system/nodes') {
      return {
        ok: true, status: 200,
        json: async () => ({
          expires_in_seconds: 5,
          processing_seconds: 0.01,
          nodes: [
            {
              node_id: 'jetson-b', freshness: 'online', simulation: false,
              cameras: [{camera_id: 'camera_200', freshness: 'online', reported_status: 'running', inference_fps: 9.5}],
            },
          ],
          ownerships: [
            {camera_id: 'camera_100', origin_node: 'jetson-a', assigned_node: 'jetson-a', executing_node: 'jetson-a', status: 'confirmed'},
            {camera_id: 'camera_200', origin_node: 'jetson-a', assigned_node: 'jetson-b', executing_node: 'jetson-b', status: 'confirmed'},
          ],
        }),
      };
    }
    if (url === '/api/v1/live/cameras/camera_200/inference-preview') {
      return {
        ok: true, status: 200,
        json: async () => ({
          camera_id: 'camera_200',
          preview_state: 'ok',
          assigned_node: 'jetson-b',
          epoch: 24,
          assignment_id: 'assign-24',
          frame: {generation: 1, frame_token: 5},
          age_seconds: 0.1,
          jpeg_base64: JPEG_B64,
          sha256: JPEG_SHA,
        }),
      };
    }
    throw new Error('unexpected url: ' + url);
  };

  const mounted = mountLiveConsole(doc, {
    fetcher,
    subtle: crypto.webcrypto.subtle,
    urlApi,
    nodePollMs: 60000,
    previewPollMs: 60000,
    streamTimeoutMs: 60000,
  });

  try {
    doc.querySelector('[data-live-token]').value = 'secret-reader-token';
    doc.querySelector('[data-live-login]').dispatch('submit', {preventDefault() {}});
    await tick();

    // 토큰 입력란은 즉시 비워져야 한다.
    assert.equal(doc.querySelector('[data-live-token]').value, '');
    const cards = doc.getElementById('camera-preview').children;
    assert.equal(cards.length, 2);

    const [card100, card200] = cards;
    const iframe100 = card100.children[0].children[0];
    const iframe200 = card200.children[0].children[0];
    // 기본 4분할은 고화질(webrtc_path)로 시작하고, 경량 버튼 전환 시에만 grid_webrtc_path를 사용한다.
    assert.equal(iframe100.src, '/webrtc/camera_100/');
    assert.equal(iframe200.src, '/webrtc/camera_200/');
    assert.equal(doc.querySelector('[data-live-quality-group]').hidden, false);
    doc.querySelector('[data-live-quality="lite"]').dispatch('click');
    assert.equal(iframe200.src, '/webrtc/camera_200-grid/');

    // camera_100에 video 없는 502 응답이 들어오면 정상 재생 대신 연결 실패 덮개를 표시한다.
    iframe100.contentDocument = {querySelector: () => null};
    iframe100.dispatch('load');
    assert.equal(iframe100.hidden, true);
    assert.equal(card100.children[0].children[2].hidden, false);

    // camera_200은 정상 video 준비 시 실시간 WebRTC로 전환되고 오프로딩 배지를 표시한다.
    iframe200.contentDocument = {querySelector: () => ({readyState: 4, videoWidth: 640, videoHeight: 480, addEventListener() {}})};
    iframe200.dispatch('load');
    assert.equal(card200.children[1].children[1].children[0].textContent, '탐지 영상');
    assert.match(card200.children[1].children[1].children[1].textContent, /대체 실행 \(A→B\).*추론 9\.5 FPS/);

    // 채널 화면 클릭(zoomSurface 단일 클릭) 및 확대 버튼 클릭 → 모달 열림 → 닫기 시 정리 및 포커스 복귀
    const zoomSurface200 = card200.children[0].children[3];
    const expand200 = card200.children[1].children[1].children[2];
    zoomSurface200.dispatch('click');
    assert.equal(doc.getElementById('camera-modal-backdrop').open, true);
    assert.equal(doc.getElementById('camera-modal-frame').src, '/webrtc/camera_200/');
    assert.equal(iframe100.src, undefined);
    assert.equal(iframe200.src, undefined);
    doc.querySelector('[data-live-display="raw"]').dispatch('click');
    assert.equal(doc.getElementById('camera-modal-frame').src, '/webrtc/camera_200_raw/');
    assert.equal(iframe200.src, undefined);
    doc.querySelector('[data-live-display="annotated"]').dispatch('click');
    assert.equal(doc.getElementById('camera-modal-frame').src, '/webrtc/camera_200/');
    doc.getElementById('camera-modal-close').dispatch('click');
    assert.equal(doc.getElementById('camera-modal-backdrop').open, false);
    assert.equal(doc.getElementById('camera-modal-frame').src, undefined);
    assert.equal(iframe100.src, '/webrtc/camera_100/');
    assert.equal(iframe200.src, '/webrtc/camera_200-grid/');
    doc.querySelector('[data-live-display="raw"]').dispatch('click');
    assert.equal(iframe200.src, '/webrtc/camera_200_raw/');
    doc.querySelector('[data-live-display="annotated"]').dispatch('click');
    assert.equal(iframe200.src, '/webrtc/camera_200-grid/');
    // 경량 모드에서도 1분할 전환 시 고화질 주 스트림으로 올라가고, 4분할 복귀 시 보조 경로로 돌아온다.
    doc.querySelector('[data-live-layout="1ch"]').dispatch('click');
    assert.equal(iframe200.src, '/webrtc/camera_200/');
    doc.querySelector('[data-live-layout="4ch"]').dispatch('click');
    assert.equal(iframe200.src, '/webrtc/camera_200-grid/');
    doc.querySelector('[data-live-quality="hd"]').dispatch('click');
    assert.equal(iframe200.src, '/webrtc/camera_200/');
    assert.equal(doc.activeElement, expand200);

    // camera_200을 담당 노드 추론 프리뷰로 전환하면 WebRTC iframe을 즉시 내리고 검증된 blob 이미지를 띄운다.
    const toggle200 = card200.children[1].children[1].children[3];
    toggle200.dispatch('click');
    await tick();
    assert.equal(iframe200.src, undefined);
    assert.equal(card200.children[0].children[1].src, 'blob:preview-1');
    assert.equal(card200.children[1].children[1].children[0].textContent, '추론 프리뷰 · JETSON-B (e24)');

    // 연결 해제 시 생성된 blob URL을 회수하고 카드를 정리한다.
    doc.querySelector('[data-live-disconnect]').dispatch('click');
    assert.deepEqual(revokedUrls, ['blob:preview-1']);
  } finally {
    mounted.stop();
  }
});

test('확대 종료 후 첫 프레임이 늦은 타일만 한 번 재접속하고 해제 후의 타이머와 이벤트는 무시한다', async t => {
  const doc = buildDoc('disabled');
  const timers = new Map();
  let nextTimer = 0;
  t.mock.method(globalThis, 'setTimeout', fn => { timers.set(++nextTimer, fn); return nextTimer; });
  t.mock.method(globalThis, 'clearTimeout', id => { timers.delete(id); });
  function advance() {
    // 새로 예약된 타이머는 다음 시간 구간에만 실행한다.
    for (const [id, fn] of [...timers]) {
      if (timers.delete(id)) fn();
    }
  }
  const cameras = ['a', 'b', 'c', 'd'].map(id => ({
    camera_id: id, name: id, webrtc_path: '/webrtc/' + id + '/',
  }));
  const app = mountLiveConsole(doc, {
    fetcher: async () => ({ok: true, json: async () => ({cameras})}),
  });
  await app.connect('test-token');
  const cards = [...doc.getElementById('camera-preview').children];
  const frames = cards.map(card => card.children[0].children[0]);
  const badges = cards.map(card => card.children[1].children[1].children[0]);
  const zoom = () => cards[3].children[0].children[3].dispatch('click');
  const close = () => doc.getElementById('camera-modal-close').dispatch('click');
  const starts = frame => frame.navigations.filter(url => url !== 'about:blank').length;
  const loadVideo = (frame, presented, width = 640) => {
    const video = new FakeElement('video');
    video.readyState = 4;
    video.videoWidth = width;
    video.videoHeight = width ? 480 : 0;
    video.getVideoPlaybackQuality = () => ({totalVideoFrames: presented, droppedVideoFrames: 0});
    video.requestVideoFrameCallback = fn => { video.onFrame = fn; return 1; };
    video.cancelVideoFrameCallback = () => { video.canceled = true; };
    frame.contentDocument = {URL: frame.src, querySelector: () => video};
    frame.dispatch('load');
    return video;
  };
  try {
    frames.forEach(frame => loadVideo(frame, 1));
    zoom();
    close();
    frames[0].contentDocument = {URL: 'about:blank', querySelector: () => null};
    frames[0].dispatch('load');
    assert.equal(badges[0].textContent, '스트림 확인 중');
    assert.equal(frames[0].hidden, false);

    const stalled = loadVideo(frames[0], 0, 0);
    stalled.dispatch('playing');
    const counted = loadVideo(frames[1], 0);
    counted.getVideoPlaybackQuality = () => ({totalVideoFrames: 5, droppedVideoFrames: 1});
    loadVideo(frames[2], 0).onFrame();
    loadVideo(frames[3], 1);
    advance();
    assert.deepEqual(frames.map(starts), [3, 2, 2, 2]);
    assert.equal(stalled.canceled, true);
    stalled.onFrame();
    assert.equal(badges[0].textContent, '스트림 확인 중');

    const retry = loadVideo(frames[0], 0);
    advance();
    assert.match(badges[0].textContent, /실패/);
    assert.equal(frames[0].hidden, false);
    assert.deepEqual(frames.map(starts), [3, 2, 2, 2]);
    retry.onFrame();
    assert.match(badges[0].textContent, /실시간 WebRTC/);
    zoom();
    close();
    zoom();
    advance();
    assert.deepEqual(frames.map(starts), [4, 3, 3, 3]);
    assert.ok(frames.every(frame => frame.src === undefined));
    close();
    app.stop();
    advance();
    assert.deepEqual(frames.map(starts), [5, 4, 4, 4]);
  } finally {
    app.stop();
  }
});

test('실시간 1080p WebRTC 위 객체감시 캔버스 오버레이와 ON/OFF 토글·확대창 동기화를 검증한다', async () => {
  assert.equal(formatDetectionLabel('fall_detected', 0.92), '낙상 감지 92%');
  assert.equal(formatDetectionLabel('head', 0.88), '헬멧 미착용 88%');
  assert.equal(formatDetectionLabel('helmet', 0.91), '헬멧 착용 91%');
  assert.equal(formatDetectionLabel('person', 0.86), '사람 86%');

  const doc = buildDoc('enabled');
  const overlayBtn = doc.createElement('button');
  const modalOverlay = doc.createElement('canvas');
  modalOverlay.id = 'camera-modal-overlay';
  const origQuery = doc.querySelector;
  const origById = doc.getElementById;
  doc.querySelector = sel => (sel === '[data-live-overlay-toggle]' ? overlayBtn : origQuery(sel));
  doc.getElementById = id => (id === 'camera-modal-overlay' ? modalOverlay : origById(id));

  const attachMockCanvas = canvas => {
    const ops = [];
    canvas._ops = ops;
    canvas.getBoundingClientRect = () => ({left: 0, top: 0, width: 640, height: 360});
    canvas.getContext = () => ({
      save() {},
      restore() {},
      setTransform() {},
      beginPath() { ops.push(['beginPath']); },
      moveTo(x, y) { ops.push(['moveTo', x, y]); },
      lineTo(x, y) { ops.push(['lineTo', x, y]); },
      closePath() { ops.push(['closePath']); },
      fill() { ops.push(['fill']); },
      stroke() { ops.push(['strokePath']); },
      clearRect(...a) { ops.push(['clear', ...a]); },
      strokeRect(...a) { ops.push(['stroke', ...a]); },
      fillRect(...a) { ops.push(['fillRect', ...a]); },
      fillText(t, x, y) { ops.push(['text', t, x, y]); },
      measureText: t => ({width: t.length * 7}),
    });
    return canvas;
  };
  attachMockCanvas(modalOverlay);

  let detCalls = 0;
  const fetcher = async url => {
    if (url === '/api/v1/live/cameras') {
      return {
        ok: true, status: 200,
        json: async () => ({
          cameras: [{camera_id: 'camera_100', name: '폴 100', origin_node: 'jetson-a', webrtc_path: '/webrtc/camera_100/'}],
        }),
      };
    }
    if (url === '/api/v1/system/nodes') {
      return {
        ok: true, status: 200,
        json: async () => ({
          expires_in_seconds: 5, processing_seconds: 0.01, nodes: [], ownerships: [],
        }),
      };
    }
    if (url === '/api/v1/live/zones') {
      return {
        ok: true, status: 200,
        json: async () => ({cameras: {}}),
      };
    }
    if (url === '/api/v1/live/detections') {
      detCalls++;
      return {
        ok: true, status: 200,
        json: async () => ({
          supported: true,
          cameras: {
            camera_100: {
              node_id: 'jetson-a',
              age_seconds: 0.2,
              frame_width: 1920,
              frame_height: 1080,
              detections: [{label: 'person', confidence: 0.86, box: [0.1, 0.2, 0.25, 0.5], object_id: 1}],
            },
          },
        }),
      };
    }
    throw new Error('unexpected url: ' + url);
  };

  const origCreate = doc.createElement;
  doc.createElement = tag => {
    const node = origCreate(tag);
    if (tag === 'canvas') attachMockCanvas(node);
    return node;
  };

  const mounted = mountLiveConsole(doc, {
    fetcher,
    nodePollMs: 60000,
    previewPollMs: 60000,
    detectionPollMs: 60000,
    streamTimeoutMs: 60000,
  });

  try {
    doc.querySelector('[data-live-token]').value = 'tok-123';
    doc.querySelector('[data-live-login]').dispatch('submit', {preventDefault() {}});
    await tick();

    assert.equal(overlayBtn.hidden, false);
    assert.equal(overlayBtn.attributes['aria-pressed'], 'true');
    assert.equal(overlayBtn.textContent, '객체감시 ON');
    assert.equal(detCalls, 1);

    const card100 = doc.getElementById('camera-preview').children[0];
    const cardCanvas = card100.children[0].children[4];
    assert.ok(cardCanvas._ops.some(op => op[0] === 'stroke'));
    assert.ok(cardCanvas._ops.some(op => op[0] === 'text' && op[1] === '사람 86%'));

    // 확대창을 열면 모달 오버레이 캔버스에도 즉시 그려진다.
    card100.children[0].children[3].dispatch('click');
    assert.ok(modalOverlay._ops.some(op => op[0] === 'stroke'));
    assert.ok(modalOverlay._ops.some(op => op[0] === 'text' && op[1] === '사람 86%'));

    // 객체감시 OFF 토글 시 그리드와 모달 캔버스가 모두 지워진다.
    cardCanvas._ops.length = 0;
    modalOverlay._ops.length = 0;
    overlayBtn.dispatch('click');
    assert.equal(overlayBtn.attributes['aria-pressed'], 'false');
    assert.equal(overlayBtn.textContent, '객체감시 OFF');
    assert.ok(cardCanvas._ops.some(op => op[0] === 'clear'));
    assert.ok(modalOverlay._ops.some(op => op[0] === 'clear'));
  } finally {
    mounted.stop();
  }
});

test('실시간 캔버스 오버레이는 위험구역·인파 카운트를 배경에 그리고 중요 경보 박스를 사람 위에 그린다', () => {
  const ops = [];
  const canvas = {
    width: 0,
    height: 0,
    getBoundingClientRect: () => ({left: 0, top: 0, width: 640, height: 360}),
    getContext: () => ({
      save() {},
      restore() {},
      setTransform() {},
      beginPath() { ops.push(['beginPath']); },
      moveTo(x, y) { ops.push(['moveTo', x, y]); },
      lineTo(x, y) { ops.push(['lineTo', x, y]); },
      closePath() { ops.push(['closePath']); },
      fill() { ops.push(['fill']); },
      stroke() { ops.push(['strokePath']); },
      clearRect(...a) { ops.push(['clear', ...a]); },
      strokeRect(...a) { ops.push(['strokeRect', ...a]); },
      fillRect(...a) { ops.push(['fillRect', ...a]); },
      fillText(t, x, y) { ops.push(['text', t, x, y]); },
      measureText: t => ({width: t.length * 7}),
    }),
  };

  const zones = [
    {
      id: 'zone_1',
      name: '출입금지',
      mode: 'danger',
      polygon: [[0, 0], [640, 0], [640, 360], [0, 360]],
      frame_width: 1920,
      frame_height: 1080,
    },
    {
      id: 'zone_2',
      name: '광장 인파',
      mode: 'crowd_count',
      count_threshold: 2,
      polygon: [[960, 0], [1920, 0], [1920, 1080], [960, 1080]],
      frame_width: 1920,
      frame_height: 1080,
    },
  ];
  const entry = {
    frame_width: 1920,
    frame_height: 1080,
    zone_counts: {zone_2: 3},
    detections: [
      {label: 'fall_detected', confidence: 0.95, box: [0.6, 0.4, 0.2, 0.3], object_id: 2},
      {label: 'person', confidence: 0.85, box: [0.55, 0.3, 0.2, 0.5], object_id: 1},
      {label: 'head', confidence: 0.9, box: [0.6, 0.3, 0.08, 0.08], object_id: 1},
    ],
  };

  drawDetectionsOnCanvas(canvas, null, entry, 1, zones);
  const texts = ops.filter(op => op[0] === 'text').map(op => op[1]);
  assert.equal(texts[0], '출입금지');
  assert.equal(texts[1], '광장 인파 · 3/2명');
  // 중요 경보(헬멧 미착용, 낙상 감지)가 일반 사람 라벨보다 나중에 그려져 가려지지 않는다.
  assert.ok(texts.indexOf('사람 85%') < texts.indexOf('헬멧 미착용 90%'));
  assert.ok(texts.indexOf('헬멧 미착용 90%') < texts.indexOf('낙상 감지 95%'));

  // Jetson zone_counts가 없어도 실시간 person 박스 위치로 보조 인원수를 표시한다.
  ops.length = 0;
  drawDetectionsOnCanvas(canvas, null, {...entry, zone_counts: undefined}, 1, zones);
  const fallbackTexts = ops.filter(op => op[0] === 'text').map(op => op[1]);
  assert.equal(fallbackTexts[1], '광장 인파 · 2/2명');
});
