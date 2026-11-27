import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {createAutomaticModeClient, sameOriginModeRequest} from '../deploy/minipc-storage/automatic-mode.mjs';
const boot = 'aaaaaaaa-aaaa-4aaa-aaaa-aaaaaaaaaaaa';
const state = {enabled:false,revision:'0',controller_boot_id:boot};
test('503 뒤 refresh해도 같은 POST ID와 본문으로만 재확인한다', async () => {
  const posts = [];
  const client = createAutomaticModeClient({newId:() => 'one', request:async (method, path, body) => {
    if (method === 'GET') return state;
    posts.push({...body});
    if (posts.length === 1) throw Object.assign(new Error('unknown'), {status:503});
    return {...state, enabled:true, revision:'1', acknowledged_request_id:body.request_id};
  }});
  await client.refresh();
  await assert.rejects(client.change(true));
  assert.equal(client.pending, true);
  await client.refresh();
  await assert.rejects(client.change(false));
  await client.retry();
  assert.deepEqual(posts[0], posts[1]);
  assert.equal(client.pending, false);
});
test('네트워크 오류는 pending 유지하고 409는 새 조회를 요구한다', async () => {
  for (const status of [undefined,409]) {
    const client = createAutomaticModeClient({newId:() => 'one', request:async method => {
      if (method === 'GET') return state;
      throw Object.assign(new Error('failure'), {status});
    }});
    await client.refresh();
    await assert.rejects(client.change(true));
    assert.equal(client.pending, status === undefined);
    assert.equal(client.snapshot, null);
  }
});
test('별도 운영자 토큰은 동일출처 헤더에만 전달하며 리다이렉트는 거부한다', async () => {
  let captured;
  const request = sameOriginModeRequest(() => 'operator-only', async (path, options) => {
    captured = {path,options}; return {ok:true,json:async () => state};
  });
  await request('GET','/v1/orchestration/automatic-mode');
  assert.equal(captured.options.headers.Authorization,'Bearer operator-only');
  assert.equal(captured.options.redirect,'error');
  assert.equal(captured.options.cache,'no-store');
  await assert.rejects(request('GET','https://evil.invalid/'));
});
test('실제 연결 모듈은 입력을 비우고 이탈 시 메모리 토큰을 폐기한다', async () => {
  const elements = new Map();
  const element = key => {
    if (!elements.has(key)) elements.set(key,{value:'',textContent:'',hidden:false,disabled:false});
    return elements.get(key);
  };
  const root = {innerHTML:'',querySelector:element};
  const events = new Map();
  const original = {document:globalThis.document,fetch:globalThis.fetch,addEventListener:globalThis.addEventListener};
  const calls = [];
  globalThis.document = {querySelector:key => key === '#automatic-mode-panel' ? root : element(key)};
  globalThis.addEventListener = (event, callback) => events.set(event,callback);
  globalThis.fetch = async (path, options) => {calls.push(options);return {ok:true,json:async () => state};};
  try {
    await import('../deploy/minipc-storage/automatic-console.mjs');
    assert.equal(calls.length,0);
    element('#automatic-operator-token').value='operator-memory';
    await element('#automatic-connect').onclick();
    assert.equal(element('#automatic-operator-token').value,'');
    assert.equal(calls[0].headers.Authorization,'Bearer operator-memory');
    events.get('pagehide')();
    await element('[data-mode-refresh]').onclick();
    assert.equal(calls.length,1);
    const source = await readFile(new URL('../deploy/minipc-storage/automatic-console.mjs',import.meta.url),'utf8');
    assert.doesNotMatch(source,/localStorage|sessionStorage/);
  } finally {Object.assign(globalThis,original);}
});
test('지정 관제PC 자동 인증 시 POST에 확인 헤더를 붙이고 취소하면 전송하지 않는다', async () => {
  const {mountAutomaticMode} = await import('../deploy/minipc-storage/automatic-mode.mjs');
  const sent = [];
  const request = sameOriginModeRequest(() => '', async (path, options) => {
    sent.push({path, options});
    const payload = options.method === 'POST'
      ? {...state, enabled:true, revision:'1', acknowledged_request_id:JSON.parse(options.body).request_id}
      : state;
    return {ok:true, json:async () => payload};
  }, {allowTrusted: () => true});
  const elements = new Map();
  const element = key => {
    if (!elements.has(key)) elements.set(key,{textContent:'',hidden:false,disabled:false});
    return elements.get(key);
  };
  const root = {innerHTML:'', querySelector:element};
  let allow = false;
  const client = createAutomaticModeClient({newId:() => 'confirm-1', request});
  const panel = mountAutomaticMode(root, client, {confirmChange: () => allow});
  await panel.refresh();
  assert.equal(sent.length, 1);
  assert.equal(sent[0].options.headers.Authorization, undefined);
  await element('[data-mode-on]').onclick();
  assert.equal(sent.length, 1);
  allow = true;
  await element('[data-mode-on]').onclick();
  assert.equal(sent.length, 2);
  assert.equal(sent[1].options.headers['X-Operator-Confirm'], 'confirmed');
});
