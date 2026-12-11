/* 네트워크·브라우저 저장소 없이 실제 화면 스크립트의 이벤트 흐름을 실행한다. */
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const {webcrypto, createHash} = require('node:crypto');
const source = fs.readFileSync(path.join(__dirname, '../deploy/minipc-storage/archive.js'), 'utf8');

class Element {
  constructor(tag = '') { this.tag = tag; this.children = []; this.events = {}; this.dataset = {}; this.value = ''; this.textContent = ''; }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
  addEventListener(type, callback) { this.events[type] = callback; }
  fire(type) { return this.events[type]?.({preventDefault() {}}); }
  focus() { this.focused = true; }
  remove() { this.removed = true; }
}
const id = 'a'.repeat(32) + ':1';
const item = {record_id: id, camera_id: 'camera_1', event_id: '<img src=x onerror=alert(1)>', event_type: 'person',
  stored_at: '2026-11-05T13:00:00+09:00', occurred_at: null, object_id: '18446744073709551615',
  storage_status: 'stored', source_file_sha256: 'b'.repeat(64), images: []};
const list = (items = [item], total = items.length) => ({success: true, items, total, scope: {truncated: false}});
const response = (data, status = 200) => ({ok: status === 200, status, json: async () => data, blob: async () => data});
const flush = async () => { for (let i = 0; i < 12; i++) await new Promise(setImmediate); };

function setup(fetcher, protocol = 'https:', hostname = 'poc.example') {
  const elements = new Map(), calls = [], urls = [], revoked = [], events = {};
  const element = (id) => { if (!elements.has(id)) elements.set(id, new Element()); return elements.get(id); };
  const context = {document: {getElementById: element, createElement: (tag) => new Element(tag)},
    window: {addEventListener: (name, callback) => { events[name] = callback; }}, location: {protocol, hostname},
    fetch: async (...args) => { calls.push(args); return fetcher(...args); }, AbortController, URLSearchParams,
    URL: {createObjectURL: () => { const url = 'blob:fixture/' + urls.length; urls.push(url); return url; }, revokeObjectURL: (url) => revoked.push(url)},
    crypto: webcrypto, Uint8Array, setTimeout, clearTimeout, Date,
    localStorage: new Proxy({}, {get() { throw Error('storage forbidden'); }}),
    sessionStorage: new Proxy({}, {get() { throw Error('storage forbidden'); }})};
  vm.runInNewContext(source, context);
  return {element, calls, urls, revoked, events,
    async connect() { element('token').value = 't'.repeat(32); element('connect-form').fire('submit'); await flush(); },
    async detail() { element('event-rows').children[0].children[4].children[0].fire('click'); await flush(); }};
}

test('token only in Authorization; untrusted event text is not HTML', async () => {
  const ui = setup(() => response(list())); await ui.connect();
  assert.equal(ui.element('token').value, '');
  assert.equal(ui.calls[0][1].headers.Authorization, 'Bearer ' + 't'.repeat(32));
  assert(!ui.calls[0][0].includes('t'.repeat(32)));
  assert.equal(ui.element('event-rows').children[0].children[3].textContent, item.event_id);
  assert.equal(ui.element('event-rows').children[0].children[3].children.length, 0);
  assert.match(ui.element('status').textContent, /조회 완료/);
});
test('remote plain HTTP refuses token transmission', async () => {
  const ui = setup(() => { throw Error('must not fetch'); }, 'http:', '192.0.2.1'); await ui.connect();
  assert.equal(ui.calls.length, 0); assert.match(ui.element('status').textContent, /HTTPS/);
});
test('localhost permits first POC and displays empty state', async () => {
  const ui = setup(() => response(list([])), 'http:', '127.0.0.1'); await ui.connect();
  assert.match(ui.element('empty').textContent, /없습니다/); assert.equal(ui.element('next').disabled, true);
});
test('401 clears records and asks for a new token', async () => {
  let fail = false; const ui = setup(() => fail ? response({}, 401) : response(list())); await ui.connect();
  fail = true; ui.element('filter-form').fire('submit'); await flush();
  assert.equal(ui.element('event-rows').children.length, 0); assert.equal(ui.element('refresh').disabled, true);
  assert.match(ui.element('status').textContent, /인증에 실패/);
});
test('failed refresh marks previous records stale and retains last success', async () => {
  let fail = false; const ui = setup(() => fail ? response({}, 503) : response(list())); await ui.connect();
  const previous = ui.element('last-success').textContent; fail = true;
  ui.element('filter-form').fire('submit'); await flush();
  assert.equal(ui.element('event-rows').children.length, 1); assert.equal(ui.element('last-success').textContent, previous);
  assert.match(ui.element('status').textContent, /최신 상태가 아닙니다/);
});
test('pagination and filter refresh reset offset', async () => {
  const ui = setup(() => response(list([item], 101))); await ui.connect();
  ui.element('next').fire('click'); await flush(); assert.match(ui.calls.at(-1)[0], /offset=50/);
  ui.element('camera-filter').value = 'camera_2'; ui.element('filter-form').fire('submit'); await flush();
  assert.match(ui.calls.at(-1)[0], /offset=0.*camera_id=camera_2/);
});
test('late reply after disconnect cannot restore old records', async () => {
  let resolve; const ui = setup(() => new Promise((done) => { resolve = done; }));
  ui.element('token').value = 't'.repeat(32); ui.element('connect-form').fire('submit');
  ui.element('disconnect').fire('click'); resolve(response(list())); await flush();
  assert.equal(ui.element('event-rows').children.length, 0); assert.equal(ui.calls[0][1].signal.aborted, true);
});
test('detail preserves unknown times, uint64 and delivery unknown', async () => {
  const ui = setup((url) => response(url.includes('?') ? list() : {success: true, data: item}));
  await ui.connect(); await ui.detail();
  const values = ui.element('detail-fields').children.map((e) => e.textContent);
  assert(values.includes('18446744073709551615')); assert(values.includes('미상')); assert(values.includes('미확인'));
  assert.match(ui.element('detail-status').textContent, /이미지가 없습니다/);
});
test('image uses authenticated fixed path and verified blob; logout revokes it', async () => {
  const bytes = Buffer.from([255,216,255,217]); const sha = createHash('sha256').update(bytes).digest('hex');
  const detail = {...item, images: [{image_name: sha + '.jpg', sha256: sha, bytes: bytes.length, url: 'https://evil.example/steal'}]};
  const ui = setup((url) => response(url.includes('/images/') ? new Blob([bytes], {type: 'image/jpeg'}) : url.includes('?') ? list() : {success: true, data: detail}));
  await ui.connect(); await ui.detail();
  for (let i = 0; i < 30 && ui.urls.length === 0; i++) await flush();
  assert.equal(ui.urls.length, 1); assert(ui.calls.every(([url]) => url.startsWith('/api/v1/archive/events')));
  assert(ui.calls.every(([,options]) => options.headers.Authorization));
  ui.element('images').children[0].children[0].fire('error');
  assert.match(ui.element('detail-status').textContent, /해석하지 못했습니다/);
  ui.events.pagehide(); assert.deepEqual(ui.revoked, ui.urls); assert.equal(ui.element('images').children.length, 0);
});
test('image hash mismatch clears detail and never creates a blob URL', async () => {
  const detail = {...item, images: [{image_name: 'f'.repeat(64) + '.jpg', sha256: 'f'.repeat(64), bytes: 3}]};
  const ui = setup((url) => response(url.includes('/images/') ? new Blob(['bad'], {type: 'image/jpeg'}) : url.includes('?') ? list() : {success: true, data: detail}));
  await ui.connect(); await ui.detail(); for (let i = 0; i < 30; i++) await flush();
  assert.equal(ui.urls.length, 0); assert.match(ui.element('detail-status').textContent, /SHA/);
});
test('Korean severity badges, quick date presets, download link, and safe CSV export', async () => {
  const fallItem = {...item, event_type: 'fall_detected', event_id: '=CMD()'};
  const bytes = Buffer.from([255,216,255,217]);
  const sha = createHash('sha256').update(bytes).digest('hex');
  const detail = {...fallItem, images: [{image_name: sha + '.jpg', sha256: sha, bytes: bytes.length}]};
  const blobs = [];
  const elements = new Map(), calls = [], urls = [], events = {};
  const element = (k) => { if (!elements.has(k)) elements.set(k, new Element()); return elements.get(k); };
  const context = {
    document: {getElementById: element, createElement: (tag) => { const el = new Element(tag); el.click = () => { el.clicked = true; }; return el; }},
    window: {addEventListener: (name, cb) => { events[name] = cb; }},
    location: {protocol: 'https:', hostname: 'poc.example', origin: 'https://poc.example'},
    fetch: async (...args) => { calls.push(args); const u = args[0]; return response(u.includes('/images/') ? new Blob([bytes], {type: 'image/jpeg'}) : u.includes('?') ? list([fallItem]) : {success: true, data: detail}); },
    AbortController, URLSearchParams, Blob,
    URL: {createObjectURL: (b) => { blobs.push(b); const u = 'blob:csv/' + urls.length; urls.push(u); return u; }, revokeObjectURL: () => {}},
    crypto: webcrypto, Uint8Array, setTimeout, clearTimeout, Date,
  };
  vm.runInNewContext(source, context);
  element('token').value = 't'.repeat(32); element('connect-form').fire('submit'); await flush();
  // 한글 위험 배지와 사건ID 원문 보존 확인
  const kindCell = element('event-rows').children[0].children[2];
  assert.equal(kindCell.children[0].textContent, '낙상');
  assert.equal(kindCell.children[0].className, 'ev-badge ev-danger');
  // CSV 내보내기 시 수식 주입(=CMD()) 방지 확인
  assert.equal(element('export-csv').disabled, false);
  element('export-csv').fire('click');
  assert.equal(blobs.length, 1);
  const csvText = await blobs[0].text();
  assert(csvText.includes('"\'=CMD()"'));
  // 오늘 빠른 기간 필터 클릭 확인
  element('preset-today').fire('click'); await flush();
  assert.match(calls.at(-1)[0], /stored_from=\d{4}-\d{2}-\d{2}&stored_to=\d{4}-\d{2}-\d{2}/);
  // 동일 출처 카메라 목록 메시지 수신 확인
  events.message({origin: 'https://poc.example', data: {type: 'set-cameras', cameras: ['a-1', 'b-2']}});
  assert.deepEqual(element('camera-options').children.map((o) => o.value), ['a-1', 'b-2']);
  // 상세 이미지에 원본 다운로드 링크 포함 및 figure.children[0] === img 유지 확인
  element('event-rows').children[0].children[4].children[0].fire('click');
  for (let i = 0; i < 30 && element('images').children.length === 0; i++) await flush();
  const fig = element('images').children[0];
  assert.equal(fig.children[0].tag, 'img');
  assert.equal(fig.children[2].tag, 'a');
  assert.equal(fig.children[2].download, 'camera_1_' + sha + '.jpg');
});
