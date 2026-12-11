import {test} from 'node:test';
import assert from 'node:assert/strict';
import {createAutomaticModeClient, sameOriginModeRequest, mountAutomaticMode} from '../web/automatic-mode.mjs';
const state = (enabled=false, revision='0') => ({enabled,revision,controller_boot_id:'boot'});

test('조회 전/중복 쓰기 차단과 확인된 응답만 표시', async () => {
  let call;
  const client = createAutomaticModeClient({newId:()=> 'request-1', request:async (method,path,body) => {
    call={method,path,body};
    return body ? {...state(true,'3'),acknowledged_request_id:body.request_id} : state();
  }});
  await assert.rejects(client.change(true));
  await client.refresh();
  await client.change(true);
  assert.equal(call.body.expected_revision,'0');
  assert.equal(client.snapshot.enabled,true);
  assert.equal(client.pending,false);
});

test('응답 유실은 같은 요청을 유지하고 새 동작 금지', async () => {
  const bodies=[];
  const client=createAutomaticModeClient({newId:()=> 'same-id', request:async (method,path,body)=> {
    if (!body) return state();
    bodies.push(body);
    if (bodies.length===1) throw new Error('timeout');
    return {...state(true,'9'),acknowledged_request_id:body.request_id};
  }});
  await client.refresh();
  await assert.rejects(client.change(true));
  assert.equal(client.pending,true);
  assert.equal(client.snapshot,null);
  await client.refresh();
  await assert.rejects(client.change(false));
  await client.retry();
  assert.deepEqual(bodies[0],bodies[1]);
  assert.equal(client.pending,false);
});

test('409은 자동 덮어쓰기 없이 새 조회 요구', async () => {
  const client=createAutomaticModeClient({request:async (method)=> {
    if (method==='GET') return state(true,'5');
    throw Object.assign(new Error('conflict'),{status:409});
  },newId:()=> 'id'});
  await client.refresh();
  await assert.rejects(client.change(false));
  assert.equal(client.pending,false);
  assert.equal(client.snapshot,null);
});

test('미확정 요청의 인증 실패도 원 요청 ID를 보존', async () => {
  const bodies=[];
  const client=createAutomaticModeClient({newId:()=> 'preserved-id',request:async(method,path,body)=>{
    if (!body) return state();
    bodies.push(body);
    if (bodies.length<3) throw Object.assign(new Error('retry'),{status:bodies.length===1?503:401});
    return {...state(true,'4'),acknowledged_request_id:body.request_id};
  }});
  await client.refresh();
  await assert.rejects(client.change(true));
  await assert.rejects(client.retry());
  assert.equal(client.pending,true);
  await client.refresh();
  await assert.rejects(client.change(false));
  await client.retry();
  assert.equal(client.pending,false);
  assert.deepEqual(bodies,[bodies[0],bodies[0],bodies[0]]);
});

test('손상 응답과 잘못된 ACK는 성공 표시 금지', async () => {
  let reply=state();
  const client=createAutomaticModeClient({request:async()=>reply,newId:()=> 'id'});
  await client.refresh();
  reply={...state(true,'4'),acknowledged_request_id:'other'};
  await assert.rejects(client.change(true));
  assert.equal(client.pending,true);
  reply={enabled:'false',revision:'0',controller_boot_id:'boot'};
  await assert.rejects(client.refresh());
  assert.equal(client.snapshot,null);
});

test('동일 출처 모드 경로와 제한 토큰만 전송', async () => {
  let captured;
  const request=sameOriginModeRequest(()=> 'mode-only', async(path,options)=> {
    captured={path,options};return {ok:true,json:async()=>state()};
  });
  await request('GET','/v1/orchestration/automatic-mode');
  assert.equal(captured.options.headers.Authorization,'Bearer mode-only');
  assert.equal(captured.options.redirect,'error');
  assert.equal(captured.options.cache,'no-store');
  await assert.rejects(request('GET','https://other/'));
});

test('패널은 미확인 상태에서 비활성화, OFF를 영상 종료로 표시하지 않음',async()=>{
  const nodes={};
  const root={innerHTML:'',querySelector:key=>nodes[key]??=( {})};
  const client=createAutomaticModeClient({request:async()=>state()});
  const panel=mountAutomaticMode(root,client);
  assert.equal(nodes['[data-mode-on]'].disabled,true);
  await panel.refresh();
  assert.equal(nodes['[data-mode-on]'].disabled,false);
  assert.match(nodes['[data-mode-status]'].textContent,/미확인/);
  assert.match(root.innerHTML,/현재 영상 처리/);
});
