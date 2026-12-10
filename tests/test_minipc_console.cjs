/* 실제 관제 스크립트가 보관 모드에서 운영 API·저장소·타이머를 쓰지 않는지 확인한다. */
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const html = fs.readFileSync(path.join(__dirname, '../deploy/minipc-storage/public-demo.html'), 'utf8');
const source = html.split('<script>')[1].split('</script>')[0];

class Element {
  constructor(id, classes = [], tab = '') {
    this.id = id; this.classes = new Set(classes); this.dataset = {tab}; this.events = {};
    this.attributes = {}; this.textContent = ''; this.disabled = false;
    this.classList = {
      contains: name => this.classes.has(name),
      add: name => this.classes.add(name),
      remove: name => this.classes.delete(name),
      toggle: (name, on) => on ? this.classes.add(name) : this.classes.delete(name),
    };
  }
  setAttribute(name, value) { this.attributes[name] = value; }
  closest(selector) { assert.equal(selector, '.nav-group'); return this.group; }
  addEventListener(name, callback) { this.events[name] = callback; }
}

function setup(nodesEnabled = false, extraDataset = {}) {
  const elements = new Map([...html.matchAll(/id="([^"]+)"/g)].map(match => [match[1], new Element(match[1])]));
  const nav = [...html.matchAll(/data-tab="([^"]+)"/g)].map(match => new Element('', [], match[1]));
  const group = new Element('test-nav');
  group.dataset.group = 'test-nav';
  group.querySelector = selector => { assert.equal(selector, 'summary'); return {textContent: '관제'}; };
  nav.forEach(button => { button.group = group; });
  const tabs = [...elements.values()].filter(element => element.id.startsWith('tab-'));
  const forbidden = () => { throw Error('운영 요청·브라우저 저장·타이머 금지'); };
  const context = {
    document: {
      body: new Element('body', ['archive-only']),
      getElementById: id => { assert(elements.has(id), 'missing ID: ' + id); return elements.get(id); },
      querySelector: selector => {
        if (selector === '#nav button.active') return nav.find(el => el.classList.contains('active'));
        throw Error('unexpected query: ' + selector);
      },
      querySelectorAll: selector => {
        if (selector === '#nav .nav-group') return [group];
        if (selector === '.tab') return tabs;
        if (selector === '#nav button' || selector === '.nav button') return nav;
        if (selector === '[data-jump]') return [];
        throw Error('unexpected query: ' + selector);
      },
    },
    window: {history: {state: {}, replaceState(state) { this.state = state; }}},
    fetch: forbidden, setInterval: forbidden, setTimeout: forbidden,
    localStorage: new Proxy({}, {get: forbidden}), sessionStorage: new Proxy({}, {get: forbidden}),
  };
  context.document.body.dataset.nodeStatus = nodesEnabled ? 'enabled' : undefined;
  Object.assign(context.document.body.dataset, extraDataset);
  // 동적 모듈 본체는 별도 시험하고 여기서는 메뉴 권한과 운영 요청 차단만 확인한다.
  const executable = source
    .replace("import('/node-status.mjs').then(m => m.mountNodeStatus(document))", 'Promise.resolve()')
    .replace("import('/live-console.mjs').then(m => m.mountLiveConsole(document))", 'Promise.resolve()')
    .replace("import('/automatic-console.mjs')", 'Promise.resolve()')
    .replace("import('/edge-console.mjs').then(m => m.mountEdgeConsole(document, window))", 'Promise.resolve()');
  vm.runInNewContext(executable, context);
  return {context, elements, nav, tabs};
}

test('기존 화면의 보관 메뉴만 활성화하고 iframe에 비밀 없는 동일 출처 경로를 연다', () => {
  const {elements, nav, tabs} = setup();
  assert.equal(elements.get('archive-frame').src, '/archive');
  assert.equal(elements.get('page-title').textContent, '보관 사건');
  assert.equal(elements.get('side-status').textContent, '보관 조회 전용');
  assert.match(elements.get('page-desc').textContent, /미니PC에 보관된 사건/);
  assert.deepEqual(tabs.filter(tab => tab.classList.contains('active')).map(tab => tab.id), ['tab-archive']);
  for (const button of nav) {
    assert.equal(button.disabled, button.dataset.tab !== 'archive');
    assert.equal(button.attributes['aria-selected'], button.dataset.tab === 'archive' ? 'true' : 'false');
  }
  assert.match(html, /id="archive-frame" title="[^"]+" referrerpolicy="no-referrer"/);
});

test('메뉴·갱신 경로로 라이브나 시연 이벤트를 불러오지 않는다', async () => {
  const {context, elements, nav} = setup();
  for (const name of ['live', 'events', 'control', 'cameras', 'system']) context.switchTab(name);
  await context.refreshAll();
  assert.equal(elements.get('page-title').textContent, '보관 사건');
  nav.find(button => button.dataset.tab === 'archive').events.click();
  assert.equal(elements.get('page-title').textContent, '보관 사건');
  assert.equal(vm.runInNewContext('state.events.length + state.demoEvents.length', context), 0);
});


test('노드 설정이 있을 때만 시스템 메뉴를 열고 다른 운영 메뉴는 차단한다', () => {
  const {context, nav, elements} = setup(true);
  const system = nav.find(button => button.dataset.tab === 'system');
  assert.equal(system.disabled, false);
  system.events.click();
  assert.equal(elements.get('tab-system').classList.contains('active'), true);
  for (const name of ['live', 'events', 'control', 'cameras']) context.switchTab(name);
  assert.equal(elements.get('tab-system').classList.contains('active'), true);
  assert.equal(nav.find(button => button.dataset.tab === 'live').disabled, true);
});

test('현장 단독 모드는 핵심 7개 탭(센서·카메라 구역 포함)만 열고 미구현·게이트웨이 메뉴를 차단한다', () => {
  const {context, nav, elements} = setup(true, {liveStreams: 'enabled', standaloneConsole: 'enabled'});
  assert.equal(elements.get('side-status').textContent, '현장 단독 관제');
  assert.equal(elements.get('tab-overview').classList.contains('active'), true);
  const enabledTabs = Array.from(new Set(nav.filter(b => !b.disabled).map(b => b.dataset.tab))).sort();
  assert.deepEqual(enabledTabs, ['archive', 'cameras', 'live', 'overview', 'sensors', 'settings', 'system']);
  for (const blocked of ['events', 'appearance', 'faces', 'control']) {
    context.switchTab(blocked);
    assert.equal(elements.get('tab-overview').classList.contains('active'), true);
  }
  context.switchTab('cameras');
  assert.equal(elements.get('tab-cameras').classList.contains('active'), true);
  context.switchTab('sensors');
  assert.equal(elements.get('tab-sensors').classList.contains('active'), true);
  context.switchTab('settings');
  assert.equal(elements.get('tab-settings').classList.contains('active'), true);
});

test('센서 수신 로그 가독성 UI는 장비 요약 카드·한글 측정값 칩·세부 접이식·상태 필터를 정상 렌더링한다', () => {
  const {context, elements} = setup(true, {liveStreams: 'enabled', standaloneConsole: 'enabled'});
  elements.get('sensor-device').value = '';
  elements.get('sensor-status-filter').value = '';
  const items = [
    {
      received_at: '2026-12-10T17:04:10+09:00',
      device_id: '0080e11505c9e579',
      device_name: 'factory-09',
      table: 't34959',
      status: 'alert',
      severity: 'critical',
      event_type: 'co_alert',
      reason: 'co_ppm=210 >= 200',
      data: {
        co_ppm: 210, co_status: 'ok', o2_pct: 20.9, o2_status: 'ok',
        temperature_c: 24.5, tilt_deg: 2.36, angle_x_deg: 0.52, angle_y_deg: 2.3,
        acc_x_g: 0.01, acc_y_g: 1.0, acc_z_g: 0.04, crc16: '0x0d0f',
      },
      payload: { f_port: 2, f_cnt_up: 97, rx_metadata: [{ gateway_info: { gw_eui: '0016c001f15671c5' }, rssi: -65, snr: 14 }] },
    },
    {
      received_at: '2026-12-10T17:03:26+09:00',
      device_id: '0080e11505c9dfe8',
      device_name: 'SNIOT-F-RVM-002',
      table: 't34959',
      status: 'normal',
      severity: 'normal',
      data: { co_status: 'timeout', o2_status: 'timeout', temperature_c: 23.72, tilt_deg: 2.75 },
      payload: {},
    },
  ];
  context.renderSensorWorkspace(items, 558);

  const cardsHtml = elements.get('sensor-device-cards').innerHTML;
  const kpiHtml = elements.get('sensor-kpi-strip').innerHTML;
  const rowsHtml = elements.get('sensor-rows').innerHTML;

  assert.match(cardsHtml, /factory-09/);
  assert.match(cardsHtml, /SNIOT-F-RVM-002/);
  assert.match(cardsHtml, /미연결/);
  assert.match(kpiHtml, /558/);
  assert.match(kpiHtml, /활성 장비.*<strong>2<\/strong>대/);
  assert.match(rowsHtml, /CO 210 ppm \(기준 ≥200 ppm\)/);
  assert.match(rowsHtml, /sensor-chip bad/);
  assert.match(rowsHtml, /210\.0.*ppm/);
  assert.match(rowsHtml, /sensor-detail-box/);
  assert.match(rowsHtml, /0016c001f15671c5/);
  assert.match(rowsHtml, /위험 · 일산화탄소 이상/);
  assert.doesNotMatch(rowsHtml, /co_status=timeout/);

  // 상태 필터(경고·위험만) 적용 시 정상 행은 숨기고 경고·위험 행만 남긴다.
  elements.get('sensor-status-filter').value = 'alert';
  context.renderSensorWorkspace(items, 558);
  assert.match(elements.get('sensor-rows').innerHTML, /factory-09/);
  assert.doesNotMatch(elements.get('sensor-rows').innerHTML, /SNIOT-F-RVM-002/);

  // 특정 장비 카드를 선택해 1대 결과만 내려와도 나머지 장비 요약 카드는 상단에 유지된다.
  elements.get('sensor-status-filter').value = '';
  elements.get('sensor-table').value = '';
  elements.get('sensor-device').value = '0080e11505c9e579';
  context.renderSensorWorkspace([items[0]], 476);
  const filteredCardsHtml = elements.get('sensor-device-cards').innerHTML;
  assert.match(filteredCardsHtml, /factory-09/);
  assert.match(filteredCardsHtml, /SNIOT-F-RVM-002/);
  assert.match(filteredCardsHtml, /is-selected/);
  assert.match(elements.get('sensor-kpi-strip').innerHTML, /활성 장비.*<strong>2<\/strong>대/);

  // 선택 해제 시에도 기존 캐시된 장비 카드가 사라지지 않는다.
  elements.get('sensor-device').value = '';
  context.renderSensorWorkspace([items[0]], 476);
  assert.match(elements.get('sensor-device-cards').innerHTML, /SNIOT-F-RVM-002/);

  // 개요 탭 센서 환경 현황(장비별 상태 + SVG 추이 차트)도 정상 렌더링된다.
  context.renderSensorOverview(items, 1002);
  assert.match(elements.get('overview-sensor-devices').innerHTML, /factory-09/);
  assert.match(elements.get('overview-sensor-devices').innerHTML, /SNIOT-F-RVM-002/);
  assert.match(elements.get('overview-sensor-chart').innerHTML, /<svg viewBox=/);
  assert.match(elements.get('overview-sensor-legend').innerHTML, /°C/);
});
