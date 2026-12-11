import test from 'node:test';
import assert from 'node:assert/strict';
import {metric, nodeView, mountNodeStatus, remainingLifetime, ownershipText, ownershipTooltip, formatUptime} from '../deploy/minipc-storage/node-status.mjs';

test('표본 잔여시간에서 왕복 지연을 차감하고 만료 응답을 표시하지 않는다', () => {
  assert.equal(remainingLifetime({expires_in_seconds:1}, 250), 750);
  assert.equal(remainingLifetime({expires_in_seconds:1}, 1200), 0);
  for (const value of [null, NaN, '5', 10]) assert.equal(remainingLifetime({expires_in_seconds:value}, 0), 0);
});

test('서버 5초 대기를 중복 차감하지 않고 전송 지연은 차감한다', () => {
  assert.equal(remainingLifetime({expires_in_seconds:3, processing_seconds:5}, 5250), 2750);
  assert.equal(remainingLifetime({expires_in_seconds:3, processing_seconds:5}, 8500), 0);
  for (const processing_seconds of [-1, NaN, '5']) {
    assert.equal(remainingLifetime({expires_in_seconds:3, processing_seconds}, 5250), 0);
  }
});

test('실제 0과 미수집을 구분하고 지연·모형 수치를 숨긴다', () => {
  assert.equal(metric(0, '%'), '0.0%');
  for (const value of [null, undefined, '0', NaN, Infinity]) assert.equal(metric(value), '미확인');
  const node = {node_id: 'jetson-b', freshness: 'online', simulation: false,
    resources: {gpu_percent: 0}, cameras: [{camera_id:'camera_1', freshness:'online', inference_fps:15}]};
  assert.equal(nodeView(node).gpu, '0.0%');
  assert.equal(nodeView(node).cameras[0].fps, '15.0');
  assert.match(nodeView(node).cameras[0].status, /담당권 미확인/);
  for (const update of [{freshness:'stale'}, {simulation:true}]) {
    const view = nodeView({...node,...update});
    assert.equal(view.gpu, '미확인'); assert.equal(view.cameras[0].fps, '미확인');
  }
});

// 차트 범례의 색상과 텍스트 노드도 브라우저와 같은 경로로 렌더링한다.
class Element {
  constructor() { this.children = []; this.style = {}; this.dataset = {}; this.listeners = {}; this.value = ''; this.textContent = ''; }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
  addEventListener(name, fn) { this.listeners[name] = fn; }
  setAttribute() {}
}
function documentFixture() {
  const nodes = new Map();
  return {
    nodes, listeners:{}, defaultView:{addEventListener() {}},
    querySelector(selector) { if (!nodes.has(selector)) nodes.set(selector, new Element()); return nodes.get(selector); },
    createTextNode(text) { return {textContent:text}; },
    createElement() { return new Element(); },
    addEventListener(name, fn) { this.listeners[name] = fn; },
  };
}
const tick = () => new Promise(resolve => setImmediate(resolve));
const reply = {queried_at:'2026-11-16T00:00:00Z', expires_in_seconds:5, nodes:[{node_id:'jetson-a', freshness:'online', simulation:false,
  resources:{cpu_percent:12, gpu_percent:0, memory_percent:null}, cameras:[]}]};

test('고정 경로·메모리 토큰 연결 후 해제로 수치와 입력을 지운다', async () => {
  const doc = documentFixture(); let request;
  const mounted = mountNodeStatus(doc, {fetcher:async (...args) => { request = args; return {ok:true,json:async () => reply}; }});
  try {
    doc.querySelector('[data-node-token]').value = 'test-reader';
    doc.querySelector('[data-node-login]').listeners.submit({preventDefault(){}});
    await tick();
    assert.equal(request[0], '/api/v1/system/nodes');
    assert.equal(request[1].headers.Authorization, 'Bearer test-reader');
    assert.equal(doc.querySelector('[data-node-token]').value, '');
    assert.equal(doc.querySelector('[data-monitor-status]').textContent, '조회됨');
    assert.equal(doc.querySelector('[data-node-grid]').children[0].children[1].children[0].children[1].children[1].textContent, '0.0%');
    mounted.stop();
    assert.equal(doc.querySelector('[data-monitor-status]').textContent, '연결 전');
    assert.equal(doc.querySelector('[data-node-grid]').children[0].textContent, '연결 전');
  } finally { mounted.stop(); }
});

test('늦게 돌아온 해제 이전 응답을 버린다', async () => {
  const doc = documentFixture(); let resolve;
  const mounted = mountNodeStatus(doc, {fetcher:() => new Promise(done => {resolve = done;})});
  doc.querySelector('[data-node-token]').value = 'test-reader';
  doc.querySelector('[data-node-login]').listeners.submit({preventDefault(){}});
  mounted.stop();
  resolve({ok:true,json:async () => reply}); await tick();
  assert.equal(doc.querySelector('[data-monitor-status]').textContent, '연결 전');
});

test('상위 조회 실패시 이전 정상값을 남기지 않는다', async () => {
  const doc = documentFixture(); let count = 0, failed;
  const seen = new Promise(resolve => {failed = resolve;});
  const mounted = mountNodeStatus(doc, {interval:1, fetcher:async () => {
    if (++count === 1) return {ok:true,json:async () => reply};
    failed(); return {ok:false,status:401};
  }});
  try {
    doc.querySelector('[data-node-token]').value = 'test-reader';
    doc.querySelector('[data-node-login]').listeners.submit({preventDefault(){}});
    await seen; await tick();
    assert.equal(doc.querySelector('[data-monitor-status]').textContent, '조회 실패 · 현재 상태 미확인');
    assert.equal(doc.querySelector('[data-node-grid]').children[0].children.length, 0);
  } finally { mounted.stop(); }
});


test('원래 담당과 배정·실행 관측을 구분하고 다른 노드 보고는 완료로 표시하지 않는다', () => {
  const owner = {camera_id:'camera_1', origin_node:'jetson-a', assigned_node:'jetson-b', executing_node:'jetson-b', status:'confirmed'};
  assert.equal(ownershipText(owner, 'jetson-b'), '대체 실행 (A→B)');
  assert.equal(ownershipText({...owner, assigned_node:'jetson-a', executing_node:'jetson-a'}, 'jetson-a'), '정상 실행');
  assert.match(ownershipText(owner, 'jetson-a'), /불일치/);
  assert.match(ownershipText({...owner, origin_node:null}), /원래 미설정/);
  assert.equal(ownershipText({...owner, status:'execution_unverified', executing_node:null}), '대체 대기 (A→B)');
  assert.equal(ownershipText({...owner, assigned_node:'jetson-a', status:'execution_unverified', executing_node:null}), '실행 미확인');
  assert.match(ownershipTooltip(owner, 'jetson-b'), /원래 JETSON-A · 배정 JETSON-B · 실행 JETSON-B/);
  assert.equal(formatUptime(3665), '1시간 1분');
});

test('보고가 없는 설정 카메라도 담당 조회 실패를 표시한다', async () => {
  const doc = documentFixture();
  const data = {...reply, ownerships:[{camera_id:'camera_2', origin_node:'jetson-b', assigned_node:null, executing_node:null, status:'unknown', observed_at:reply.queried_at}]};
  const mounted = mountNodeStatus(doc, {fetcher:async () => ({ok:true,json:async () => data})});
  try {
    doc.querySelector('[data-node-token]').value = 'test-reader';
    doc.querySelector('[data-node-login]').listeners.submit({preventDefault(){}});
    await tick();
    const cells = doc.querySelector('[data-performance-rows]').children[0].children;
    assert.equal(cells[0].textContent, 'camera_2');
    assert.equal(cells[1].textContent, '보고 없음');
    assert.match(cells[2].children[0].textContent, /담당 조회 미확인/);
    mounted.stop();
    assert.equal(doc.querySelector('[data-performance-rows]').children[0].children[0].textContent, '현재 장비·카메라 상태 미확인');
  } finally { mounted.stop(); }
});

test('4노드 구성에서 비배정 노드의 정상 stopped 대기 슬롯은 숨기고 비정상 running 슬롯은 불일치로 노출한다', async () => {
  const doc = documentFixture();
  const data = {
    queried_at: '2026-11-19T00:00:00Z',
    expires_in_seconds: 5,
    nodes: [
      {
        node_id: 'jetson-a', freshness: 'online', simulation: false,
        resources: {cpu_percent: 25, gpu_percent: 40, memory_percent: 12},
        cameras: [
          {camera_id: 'camera_100', freshness: 'online', reported_status: 'running', inference_fps: 10.0, avg_frame_ms: 100.0, uptime_seconds: 125, observed_at: '2026-11-19T00:00:00Z'},
          {camera_id: 'camera_200', freshness: 'online', reported_status: 'stopped', inference_fps: null, observed_at: '2026-11-19T00:00:00Z'},
        ],
      },
      {
        node_id: 'jetson-b', freshness: 'online', simulation: false,
        resources: {cpu_percent: 8, gpu_percent: 12, memory_percent: 9},
        cameras: [
          {camera_id: 'camera_100', freshness: 'online', reported_status: 'running', inference_fps: 9.8, observed_at: '2026-11-19T00:00:00Z'},
          {camera_id: 'camera_200', freshness: 'online', reported_status: 'running', inference_fps: 10.0, observed_at: '2026-11-19T00:00:00Z'},
        ],
      },
    ],
    ownerships: [
      {camera_id: 'camera_100', origin_node: 'jetson-a', assigned_node: 'jetson-a', executing_node: 'jetson-a', status: 'confirmed', observed_at: '2026-11-19T00:00:00Z'},
      {camera_id: 'camera_200', origin_node: 'jetson-a', assigned_node: 'jetson-b', executing_node: 'jetson-b', status: 'confirmed', observed_at: '2026-11-19T00:00:00Z'},
    ],
  };
  const mounted = mountNodeStatus(doc, {fetcher: async () => ({ok: true, json: async () => data})});
  try {
    doc.querySelector('[data-node-token]').value = 'test-reader';
    doc.querySelector('[data-node-login]').listeners.submit({preventDefault(){}});
    await tick();
    const cellText = td => td.children.length ? td.children[0].textContent : td.textContent;
    const rendered = doc.querySelector('[data-performance-rows]').children.map(tr => tr.children.map(cellText));
    // jetson-a의 stopped camera_200은 숨겨지고, jetson-b의 비정상 running camera_100은 불일치로 노출되어야 한다.
    assert.equal(rendered.length, 3);
    assert.deepEqual(rendered.map(r => [r[0], r[1]]), [
      ['camera_100', 'JETSON-A'],
      ['camera_100', 'JETSON-B'],
      ['camera_200', 'JETSON-B'],
    ]);
    assert.equal(rendered[0][2], '정상 실행');
    assert.equal(rendered[0][4], '100.0 ms');
    assert.equal(rendered[0][5], '2분 5초');
    assert.match(rendered[1][2], /불일치/);
    assert.equal(rendered[2][2], '대체 실행 (A→B)');
  } finally { mounted.stop(); }
});
