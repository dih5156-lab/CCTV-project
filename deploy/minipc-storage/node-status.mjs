// 실측 연결만 담당하며 디자인 v4의 구조·클래스를 재사용한다.
export function metric(value, suffix = '') {
  return typeof value === 'number' && Number.isFinite(value) ? `${value.toFixed(1)}${suffix}` : '미확인';
}

// 내부 식별자(jetson-a 등)는 API 계약대로 유지하고 화면 표기만 대문자(JETSON-A)로 통일한다.
export function formatNodeLabel(value) {
  if (!value || typeof value !== 'string') return value || '';
  return /^jetson-[a-z0-9_-]+$/i.test(value) ? value.toUpperCase() : value;
}

// 긴 장비명(jetson-a)을 담당 상태 배지에서는 짧은 약어(A)로 축약해 한 줄 가독성을 높인다.
function shortNodeLabel(value) {
  if (!value || typeof value !== 'string') return '미설정';
  const match = /^jetson-([a-z0-9_-]+)$/i.exec(value);
  return match ? match[1].toUpperCase() : value;
}

// 연속 가동 초(uptime_seconds)를 현장 운영자가 읽기 쉬운 한글 시간으로 변환한다.
export function formatUptime(seconds) {
  if (typeof seconds !== 'number' || !Number.isFinite(seconds) || seconds <= 0) return '-';
  const total = Math.floor(seconds);
  const days = Math.floor(total / 86400);
  const hours = Math.floor((total % 86400) / 3600);
  const mins = Math.floor((total % 3600) / 60);
  const secs = total % 60;
  if (days > 0) return `${days}일 ${hours}시간`;
  if (hours > 0) return `${hours}시간 ${mins}분`;
  if (mins > 0) return `${mins}분 ${secs}초`;
  return `${secs}초`;
}

// UTC ISO 시각을 한국 표준시(KST, Asia/Seoul) YYYY-MM-DD HH:mm:ss KST 형식으로 통일한다.
function formatKst(value, fallback = '미수신') {
  if (!value || typeof value !== 'string') return fallback;
  const parsed = Date.parse(value);
  if (!Number.isFinite(parsed)) return value;
  const parts = new Intl.DateTimeFormat('en-CA', {
    timeZone: 'Asia/Seoul',
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
    hour12: false,
  }).formatToParts(new Date(parsed));
  const pick = type => parts.find(item => item.type === type)?.value || '00';
  const hour = pick('hour') === '24' ? '00' : pick('hour');
  return `${pick('year')}-${pick('month')}-${pick('day')} ${hour}:${pick('minute')}:${pick('second')} KST`;
}

export function remainingLifetime(data, elapsedMs) {
  if (typeof data.expires_in_seconds !== 'number' || !Number.isFinite(data.expires_in_seconds) ||
      data.expires_in_seconds <= 0 || data.expires_in_seconds > 5) return 0;
  const processing = data.processing_seconds ?? 0;
  if (typeof processing !== 'number' || !Number.isFinite(processing) || processing < 0) return 0;
  // 서버는 조회 대기 후 수명을 계산한다. 시계 동기화 없이 나머지 왕복 지연만 차감한다.
  const networkMs = Math.max(0, elapsedMs - processing * 1000);
  return Math.max(0, data.expires_in_seconds * 1000 - networkMs);
}

export function nodeView(node) {
  const measured = node.freshness === 'online' && node.simulation === false;
  const status = node.simulation === true ? '모형 보고' :
    ({online: '최근 보고', stale: '보고 지연', pending: '미수신'})[node.freshness] || '미확인';
  return {id: node.node_id, status, freshness: node.freshness,
    cpu: metric(measured ? node.resources?.cpu_percent : null, '%'),
    gpu: metric(measured ? node.resources?.gpu_percent : null, '%'),
    memory: metric(measured ? node.resources?.memory_percent : null, '%'),
    cpuNum: measured && typeof node.resources?.cpu_percent === 'number' ? node.resources.cpu_percent : null,
    gpuNum: measured && typeof node.resources?.gpu_percent === 'number' ? node.resources.gpu_percent : null,
    memoryNum: measured && typeof node.resources?.memory_percent === 'number' ? node.resources.memory_percent : null,
    sampled: formatKst(node.sampled_at, '미수신'),
    cameras: (node.cameras || []).map(camera => {
      const online = measured && camera.freshness === 'online';
      const fpsNum = online && typeof camera.inference_fps === 'number' ? camera.inference_fps : null;
      const frameMsNum = online && typeof camera.avg_frame_ms === 'number'
        ? camera.avg_frame_ms
        : (fpsNum && fpsNum > 0 ? Math.round((1000 / fpsNum) * 10) / 10 : null);
      const uptimeNum = online && typeof camera.uptime_seconds === 'number' ? camera.uptime_seconds : null;
      return {
        id: camera.camera_id,
        reportedStatus: online ? (camera.reported_status || null) : null,
        status: online ? `${camera.reported_status || '미확인'} · 담당권 미확인` : '현재 상태 미확인',
        fps: online && camera.reported_status === 'stopped' && fpsNum === null ? '중지' : metric(online ? camera.inference_fps : null),
        fpsNum,
        frameMs: frameMsNum !== null ? `${frameMsNum.toFixed(1)} ms` : '-',
        uptime: uptimeNum !== null ? formatUptime(uptimeNum) : '-',
        observed: formatKst(camera.observed_at, '미수신'),
      };
    })};
}

// 담당 상태를 한 줄로 읽히도록 간결하게 요약한다. (전체 경로는 tooltip에 유지)
export function ownershipText(owner, reportingNode) {
  if (!owner) return '담당권 미확인';
  if (owner.executing_node && reportingNode && owner.executing_node !== reportingNode) {
    return '담당 불일치';
  }
  const hasOrigin = Boolean(owner.origin_node);
  const handoff = hasOrigin && owner.assigned_node && owner.origin_node !== owner.assigned_node;
  const route = handoff ? ` (${shortNodeLabel(owner.origin_node)}→${shortNodeLabel(owner.assigned_node)})` : '';
  switch (owner.status) {
    case 'confirmed':
      return handoff ? `대체 실행${route}` : (hasOrigin ? '정상 실행' : '실행 확인 (원래 미설정)');
    case 'switching':
      return `인계 중${route}`;
    case 'awaiting_results':
      return `결과 대기${route}`;
    case 'execution_unverified':
      return handoff ? `대체 대기${route}` : '실행 미확인';
    case 'preparing':
      return '준비 중';
    case 'unassigned':
      return '배정 없음';
    case 'unknown':
      return '담당 조회 미확인';
    default:
      return '미확인';
  }
}

export function ownershipTone(owner, reportingNode) {
  if (!owner) return '';
  if (owner.executing_node && reportingNode && owner.executing_node !== reportingNode) return 'bad';
  if (owner.status === 'confirmed') return 'good';
  if (owner.status === 'switching' || owner.status === 'preparing') return 'blue';
  return 'warn';
}

export function ownershipTooltip(owner, reportingNode) {
  if (!owner) return '';
  const origin = owner.origin_node ? formatNodeLabel(owner.origin_node) : '미설정';
  const assigned = owner.assigned_node ? formatNodeLabel(owner.assigned_node) : '미확인';
  const executing = owner.executing_node ? formatNodeLabel(owner.executing_node) : '미확인';
  const mismatch = owner.executing_node && reportingNode && owner.executing_node !== reportingNode ? ' · 보고 장비 불일치' : '';
  return `원래 ${origin} · 배정 ${assigned} · 실행 ${executing}${mismatch}`;
}

export function mountNodeStatus(doc, {fetcher = fetch, interval = 5000} = {}) {
  const form = doc.querySelector('[data-node-login]');
  if (!form) return;
  const input = doc.querySelector('[data-node-token]');
  const grid = doc.querySelector('[data-node-grid]');
  const rows = doc.querySelector('[data-performance-rows]');
  const status = doc.querySelector('[data-monitor-status]');
  const message = doc.querySelector('[data-monitor-message]');
  const updated = doc.querySelector('[data-monitor-updated]');
  const performanceStatus = doc.querySelector('[data-performance-status]');
  const trendCpu = doc.querySelector('[data-trend="cpu"]');
  const trendGpu = doc.querySelector('[data-trend="gpu"]');
  const trendFps = doc.querySelector('[data-trend="fps"]');
  let token = '', generation = 0, timer, expiry, controller;
  const history = [];
  const MAX_HISTORY = 30;
  const SERIES_COLORS = ['#0f766e', '#2563eb', '#d97706', '#dc2626', '#7c3aed', '#0891b2', '#be185d', '#4f46e5'];
  const element = (tag, text, className = '') => {
    const item = doc.createElement(tag);
    item.textContent = text;
    item.className = className;
    return item;
  };
  // 실측 CPU·GPU·카메라별 FPS 이력을 가벼운 인라인 SVG 추이 그래프로 렌더링한다.
  function renderTrendChart(figure, seriesList, {maxY = 100, unit = '%', emptyText = '실측 이력 연결 전'} = {}) {
    if (!figure) return;
    const caption = typeof figure.querySelector === 'function' ? figure.querySelector('figcaption') : null;
    const validSeries = seriesList.filter(s => s.alwaysShow || s.values.some(v => typeof v === 'number' && Number.isFinite(v)));
    figure.replaceChildren();
    if (!validSeries.length) {
      figure.append(element('div', emptyText, 'monitor-empty'));
      if (caption) figure.append(caption);
      return;
    }
    const legend = element('div', '', 'trend-legend');
    const W = 420, H = 160, padL = 34, padR = 12, padT = 12, padB = 22;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const n = Math.max(1, history.length);
    const svgParts = [
      `<svg class="trend-svg" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" role="img" aria-label="실시간 추이 그래프">`,
    ];
    for (const tick of [0, 0.5, 1]) {
      const y = (padT + plotH * (1 - tick)).toFixed(1);
      const label = Math.round(maxY * tick);
      svgParts.push(`<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#e2e8f0" stroke-width="1"/>`);
      svgParts.push(`<text x="${padL - 5}" y="${Number(y) + 4}" text-anchor="end" font-size="10" fill="#64748b">${label}</text>`);
    }
    validSeries.forEach((s, idx) => {
      const color = SERIES_COLORS[idx % SERIES_COLORS.length];
      const latest = [...s.values].reverse().find(v => typeof v === 'number' && Number.isFinite(v));
      const item = element('span', '', 'trend-legend-item');
      const sw = element('span', '', 'trend-legend-swatch');
      sw.style.background = color;
      const suffix = s.stopped ? ' (중지)' : '';
      item.append(sw, doc.createTextNode(`${s.label} ${latest != null ? `${latest.toFixed(1)}${unit}` : '-'}${suffix}`));
      legend.append(item);

      const pts = [];
      s.values.forEach((v, i) => {
        if (typeof v !== 'number' || !Number.isFinite(v)) return;
        const x = n === 1 ? padL + plotW / 2 : padL + (i / (n - 1)) * plotW;
        const clamped = Math.max(0, Math.min(maxY, v));
        const y = padT + plotH * (1 - clamped / maxY);
        pts.push([x.toFixed(1), y.toFixed(1)]);
      });
      if (pts.length >= 2) {
        const poly = pts.map(([x, y]) => `${x},${y}`).join(' ');
        const dash = s.stopped ? ' stroke-dasharray="4 3"' : '';
        svgParts.push(`<polyline fill="none" stroke="${color}" stroke-width="2.2"${dash} stroke-linejoin="round" stroke-linecap="round" points="${poly}"/>`);
      }
      if (pts.length >= 1) {
        const [lx, ly] = pts[pts.length - 1];
        svgParts.push(`<circle cx="${lx}" cy="${ly}" r="3.5" fill="${color}"/>`);
      }
    });
    svgParts.push('</svg>');
    const wrap = doc.createElement('div');
    wrap.innerHTML = svgParts.join('');
    figure.append(legend, wrap.firstChild);
    if (caption) figure.append(caption);
  }
  function renderTrends() {
    if (!history.length) {
      renderTrendChart(trendCpu, [], {maxY: 100, unit: '%'});
      renderTrendChart(trendGpu, [], {maxY: 100, unit: '%'});
      renderTrendChart(trendFps, [], {maxY: 30, unit: ' FPS'});
      return;
    }
    const nodeIds = [...new Set(history.flatMap(h => Object.keys(h.nodes)))];
    const camIds = [...new Set(history.flatMap(h => Object.keys(h.cameras)))].sort();
    const latestSample = history[history.length - 1];
    renderTrendChart(
      trendCpu,
      nodeIds.map(id => ({label: formatNodeLabel(id), values: history.map(h => h.nodes[id]?.cpu ?? null)})),
      {maxY: 100, unit: '%'}
    );
    renderTrendChart(
      trendGpu,
      nodeIds.map(id => ({label: formatNodeLabel(id), values: history.map(h => h.nodes[id]?.gpu ?? null)})),
      {maxY: 100, unit: '%'}
    );
    const maxFpsSeen = Math.max(15, ...history.flatMap(h => Object.values(h.cameras).filter(v => typeof v === 'number')));
    const fpsCeiling = Math.ceil(maxFpsSeen / 5) * 5;
    // 연결·배정된 모든 카메라가 중지 상태여도 범례와 그래프에서 누락되지 않고 0.0 FPS (중지)로 표시한다.
    renderTrendChart(
      trendFps,
      camIds.map(id => ({
        label: id,
        values: history.map(h => h.cameras[id] ?? null),
        alwaysShow: true,
        stopped: Boolean(latestSample?.stoppedCams?.[id]),
      })),
      {maxY: fpsCeiling, unit: ' FPS'}
    );
  }
  function clear(label) {
    grid.replaceChildren(element('div', label, 'panel monitor-empty'));
    const row = doc.createElement('tr'), cell = element('td', '현재 장비·카메라 상태 미확인');
    cell.colSpan = 7; row.append(cell); rows.replaceChildren(row);
    status.textContent = label;
    performanceStatus.textContent = '미확인';
  }
  function markDelayed(label) {
    if (!history.length) { clear(label); return; }
    // 마지막 표본의 수치와 시각은 보존하고 현재 유효성만 바꾼다.
    status.textContent = label;
    performanceStatus.textContent = '마지막 표본 · 갱신 지연';
    for (const badge of grid.querySelectorAll?.('.node-card .badge.good') || []) {
      badge.textContent = '마지막 측정';
      badge.className = 'badge warn';
    }
  }
  function syncModeReader(value) {
    const flags = doc.body?.dataset;
    if (flags?.automaticMode === 'enabled' && flags.edgeGateway !== 'enabled' && flags.standaloneConsole !== 'enabled') {
      import('./automatic-console.mjs').then(mode => { if (token === value) mode.setReaderToken(value); });
    }
  }
  function stop() {
    generation++; token = ''; input.value = ''; history.length = 0;
    clearTimeout(timer); clearTimeout(expiry); controller?.abort(); controller = null;
    syncModeReader('');
    clear('연결 전'); renderTrends(); updated.textContent = '현재 조회 없음';
  }
  function connect(nextToken) {
    const cleaned = String(nextToken || '').trim();
    if (!cleaned || cleaned === token) return;
    generation++;
    clearTimeout(timer); clearTimeout(expiry); controller?.abort(); controller = null;
    history.length = 0; renderTrends(); updated.textContent = '현재 조회 없음';
    token = cleaned;
    syncModeReader(cleaned);
    input.value = '';
    clear('조회 중');
    refresh(generation);
  }
  function render(data) {
    grid.replaceChildren(); rows.replaceChildren();
    const owners = new Map((data.ownerships || []).map(owner => [owner.camera_id, owner]));
    const seen = new Set();
    const sampleNodes = {};
    const sampleCams = {};
    const stoppedCams = {};
    for (const raw of data.nodes) {
      const node = nodeView(raw);
      sampleNodes[node.id] = {cpu: node.cpuNum, gpu: node.gpuNum, memory: node.memoryNum};
      const card = element('section', '', 'panel node-card');
      card.dataset.freshness = node.freshness;
      // 실측 카드에도 기존 v4의 제목·본문 간격과 시각 게이지(meter)를 적용한다.
      const head = element('div', '', 'panel-head'), body = element('div', '', 'panel-body');
      const badgeTone = node.freshness === 'online' ? 'badge good' : 'badge warn';
      head.append(element('h3', formatNodeLabel(node.id)), element('span', node.status, badgeTone));
      const metrics = element('dl', '');
      for (const [label, value, num] of [['CPU', node.cpu, node.cpuNum], ['GPU', node.gpu, node.gpuNum], ['메모리', node.memory, node.memoryNum]]) {
        const row = element('div', '');
        row.append(element('dt', label), element('dd', value));
        if (typeof num === 'number') {
          const meter = doc.createElement('meter');
          meter.min = 0; meter.max = 100; meter.low = 65; meter.high = 85; meter.optimum = 30;
          meter.value = Math.max(0, Math.min(100, num));
          row.append(meter);
        }
        metrics.append(row);
      }
      body.append(metrics, element('p', `측정 ${node.sampled}`, 'muted'));
      card.append(head, body);
      grid.append(card);
      for (const camera of node.cameras) {
        const owner = owners.get(camera.id);
        // 보고 지연 시 비배정 슬롯을 실행 행으로 오인하지 않되 실제 실행 장비는 보존한다.
        if (owner?.assigned_node && owner.assigned_node !== node.id && owner.executing_node !== node.id &&
            (camera.reportedStatus === null || camera.reportedStatus === 'stopped')) continue;
        seen.add(camera.id);
        if (typeof camera.fpsNum === 'number') {
          sampleCams[camera.id] = camera.fpsNum;
          stoppedCams[camera.id] = false;
        } else if (!(camera.id in sampleCams)) {
          // 배정되었지만 현재 중지(stopped)된 카메라도 추이 차트에 0.0 FPS(중지)로 표기해 4대 상태를 한눈에 확인하게 한다.
          sampleCams[camera.id] = 0;
          stoppedCams[camera.id] = true;
        }
        const row = doc.createElement('tr');
        const statusCell = doc.createElement('td');
        const statusText = owner ? ownershipText(owner, node.id) : camera.status;
        if (owner) {
          const pill = element('span', statusText, `badge ownership-pill ${ownershipTone(owner, node.id)}`.trim());
          pill.title = ownershipTooltip(owner, node.id);
          statusCell.append(pill);
        } else {
          statusCell.textContent = statusText;
        }
        row.append(
          element('td', camera.id),
          element('td', formatNodeLabel(node.id)),
          statusCell,
          element('td', camera.fps),
          element('td', camera.frameMs),
          element('td', camera.uptime),
          element('td', camera.observed),
        );
        rows.append(row);
      }
    }
    // 실행 보고가 없는 설정 카메라도 표와 추이 차트에서 누락되지 않게 표시한다.
    for (const owner of owners.values()) {
      if (seen.has(owner.camera_id)) continue;
      if (!(owner.camera_id in sampleCams)) {
        sampleCams[owner.camera_id] = 0;
        stoppedCams[owner.camera_id] = true;
      }
      const row = doc.createElement('tr');
      const statusCell = doc.createElement('td');
      const pill = element('span', ownershipText(owner), `badge ownership-pill ${ownershipTone(owner)}`.trim());
      pill.title = ownershipTooltip(owner);
      statusCell.append(pill);
      row.append(
        element('td', owner.camera_id),
        element('td', '보고 없음'),
        statusCell,
        element('td', '미확인'),
        element('td', '-'),
        element('td', '-'),
        element('td', formatKst(owner.observed_at, '미수신')),
      );
      rows.append(row);
    }
    history.push({nodes: sampleNodes, cameras: sampleCams, stoppedCams});
    if (history.length > MAX_HISTORY) history.shift();
    renderTrends();
    if (!rows.children.length) {
      const row = doc.createElement('tr'), cell = element('td', '보고된 카메라 없음 · 담당권 미확인');
      cell.colSpan = 7; row.append(cell); rows.append(row);
    }
    status.textContent = '조회됨'; performanceStatus.textContent = '노드 보고 기준';
    message.textContent = '원래 담당은 설정값이며 실행 확인은 조회 표본 기준입니다. 보고 지연은 통신 단절 확정이나 인계 완료를 뜻하지 않습니다.';
    updated.textContent = `마지막 조회 ${formatKst(data.queried_at, '미확인')}`;
    doc.defaultView?.__cctvOnNodeUpdate?.(data);
  }
  async function refresh(current) {
    if (!token || generation !== current || controller) return;
    const activeController = new AbortController();
    controller = activeController;
    const started = performance.now();
    const timeout = setTimeout(() => activeController.abort(), 6000);
    let retry = true, authFailed = false, nextDelay = interval;
    try {
      const response = await fetcher('/api/v1/system/nodes', {signal: activeController.signal, cache: 'no-store',
        credentials: 'same-origin', redirect: 'error', headers: {Authorization: `Bearer ${token}`}});
      if (generation !== current) return;
      if (!response.ok) {
        if ([401, 403].includes(response.status)) { retry = false; authFailed = true; }
        throw new Error('조회 실패 · 연결/권한 확인');
      }
      const data = await response.json();
      if (!Array.isArray(data.nodes) || typeof data.queried_at !== 'string') throw new Error('응답 확인 필요');
      if (generation !== current) return;
      clearTimeout(expiry);
      const lifetime = remainingLifetime(data, performance.now() - started);
      if (lifetime <= 0) { markDelayed('보고 지연'); return; }
      render(data);
      // 만료 타이머(<=5초)보다 먼저 다음 조회가 완료되도록 앞당겨 갱신 시 화면 깜빡임(지워짐)을 방지한다.
      nextDelay = Math.max(1000, Math.min(interval, lifetime - 1500));
      expiry = setTimeout(() => { if (generation === current) markDelayed('보고 지연'); }, lifetime);
    } catch {
      if (generation === current) {
        clearTimeout(expiry);
        if (authFailed) {
          stop();
          clear('조회 실패 · 현재 상태 미확인');
          message.textContent = '조회 권한을 확인한 뒤 다시 연결하세요.';
        } else {
          markDelayed('조회 지연');
        }
      }
    } finally {
      clearTimeout(timeout);
      if (controller === activeController) controller = null;
      if (retry && generation === current && token && !doc.hidden) timer = setTimeout(() => refresh(current), nextDelay);
    }
  }
  form.addEventListener('submit', event => {
    event.preventDefault();
    const entered = input.value.trim();
    if (entered) connect(entered);
    else stop();
  });
  doc.querySelector('[data-node-disconnect]').addEventListener('click', stop);
  doc.defaultView?.addEventListener('pagehide', stop);
  // 탭 전환 시에는 폴링만 일시 중지하고 복귀 시 자동 재조회해 '연결 전'으로 풀리지 않게 한다.
  doc.addEventListener('visibilitychange', () => {
    if (doc.hidden) {
      clearTimeout(timer);
    } else if (token) {
      clearTimeout(timer);
      refresh(generation);
    }
  });
  status.setAttribute('role', 'status');
  const api = {connect, stop, isConnected: () => Boolean(token)};
  if (doc.defaultView) doc.defaultView.__cctvNodeController = api;
  return api;
}
