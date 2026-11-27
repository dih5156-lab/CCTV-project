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
