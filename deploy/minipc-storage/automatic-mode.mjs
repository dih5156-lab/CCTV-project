// 공용 모드만 조작하며 영상 정지나 실행기 적용 완료로 표시하지 않는다.
const endpoint = '/v1/orchestration/automatic-mode';

export function createAutomaticModeClient({request, newId = () => crypto.randomUUID()}) {
  let snapshot = null;
  let pending = null;
  function checked(value) {
    if (!value || typeof value.enabled !== 'boolean' || typeof value.revision !== 'string' ||
        !/^(0|[1-9][0-9]{0,18})$/.test(value.revision) ||
        typeof value.controller_boot_id !== 'string' || !value.controller_boot_id) {
      throw new Error('모드 응답을 확인할 수 없습니다.');
    }
    return value;
  }
  async function refresh() {
    snapshot = null;
    snapshot = checked(await request('GET', endpoint));
    return snapshot;
  }
  async function submit(rechecking = false) {
    const body = pending;
    try {
      const reply = checked(await request('POST', endpoint, body));
      if (reply.acknowledged_request_id !== body.request_id) throw new Error('요청 확인값이 다릅니다.');
      snapshot = reply;
      pending = null;
      return reply;
    } catch (error) {
      snapshot = null;
      // 미확정 요청의 재확인에서 인증이 실패해도 최초 저장 여부는 알 수 없다.
      if (!rechecking && error.status >= 400 && error.status < 500) pending = null;
      throw error;
    }
  }
  return {
    get snapshot() { return snapshot; },
    get pending() { return pending !== null; },
    refresh,
    async change(enabled) {
      if (typeof enabled !== 'boolean' || !snapshot || pending) throw new Error('상태 조회가 먼저 필요합니다.');
      pending = {request_id:newId(), controller_boot_id:snapshot.controller_boot_id,
                 expected_revision:snapshot.revision, enabled};
      return submit();
    },
    async retry() {
      if (!pending) throw new Error('재확인할 요청이 없습니다.');
      return submit(true);
    },
  };
}

// 토큰은 호출자가 메모리에서 제공한다. 저장소·URL·로그에 기록하지 않는다.
export function sameOriginModeRequest(getToken, fetcher = fetch, {allowTrusted = () => false} = {}) {
  return async (method, path, body) => {
    if (path !== endpoint || !['GET', 'POST'].includes(method)) throw new Error('허용되지 않은 경로입니다.');
    const token = getToken();
    const trusted = !token && Boolean(allowTrusted());
    if (!token && !trusted) throw new Error('모드 전용 인증이 필요합니다.');
    const headers = {'Content-Type':'application/json'};
    if (token) headers.Authorization = `Bearer ${token}`;
    else if (method === 'POST') headers['X-Operator-Confirm'] = 'confirmed';
    const response = await fetcher(path, {
      method, credentials:'same-origin', cache:'no-store', redirect:'error',
      signal:AbortSignal.timeout(8000),
      headers,
      ...(body ? {body:JSON.stringify(body)} : {}),
    });
    if (!response.ok) {
      const error = new Error(`모드 요청 실패 (HTTP ${response.status})`);
      error.status = response.status;
      throw error;
    }
    return response.json();
  };
}

export function mountAutomaticMode(root, client, {confirmChange} = {}) {
  root.innerHTML = `<fieldset><legend>자동 오케스트레이션</legend>
    <p data-mode-status role="status" aria-live="polite">상태 확인 전</p>
    <p>OFF는 새 자동 인계를 차단합니다. 현재 영상 처리와 이미 예약된 인계는 계속될 수 있습니다.</p>
    <button type="button" data-mode-refresh>상태 조회</button>
    <button type="button" data-mode-on disabled>자동 인계 ON</button>
    <button type="button" data-mode-off disabled>자동 인계 OFF</button>
    <button type="button" data-mode-retry hidden>같은 요청 재확인</button>
    <p data-mode-error role="alert"></p></fieldset>`;
  const find = key => root.querySelector(`[data-mode-${key}]`);
  let busy = false;
  function render() {
    const value = client.snapshot;
    find('status').textContent = value ? `공용 요청 모드: ${value.enabled ? 'ON' : 'OFF'} · 실행기 적용/정리 상태: 미확인` : '상태 미확인';
    find('on').disabled = busy || client.pending || !value || value.enabled;
    find('off').disabled = busy || client.pending || !value || !value.enabled;
    find('refresh').disabled = busy;
    find('retry').hidden = !client.pending;
    find('retry').disabled = busy;
  }
  async function run(action) {
    if (busy) return;
    busy = true;
    find('error').textContent = '';
    render();
    try { await action(); }
    catch (error) {
      find('error').textContent = client.pending ? '저장 여부 미확인입니다. 같은 요청을 재확인하세요.' : error.message;
    } finally { busy = false; render(); }
  }
  function requestChange(enabled) {
    if (typeof confirmChange === 'function' && !confirmChange(enabled)) return;
    return run(() => client.change(enabled));
  }
  find('refresh').onclick = () => run(() => client.refresh());
  find('on').onclick = () => requestChange(true);
  find('off').onclick = () => requestChange(false);
  find('retry').onclick = () => run(() => client.retry());
  render();
  return {refresh:() => run(() => client.refresh())};
}
