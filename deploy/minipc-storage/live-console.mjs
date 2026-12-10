/* 미니PC 통합 관제용 4채널 실시간 WebRTC 및 담당 노드 추론 프리뷰 화면 모듈. */

import {formatNodeLabel, ownershipText} from './node-status.mjs';

const PREVIEW_STATE_LABELS = {
  not_configured: '추론 프리뷰 설정 없음 · 실시간 WebRTC 모드를 사용하세요.',
  unassigned: '현재 배정된 추론 노드가 없습니다.',
  awaiting_inference: '담당 노드 추론 준비 중입니다.',
  preview_disabled: '제어기 추론 프리뷰 비활성 · 실시간 WebRTC는 계속 시청할 수 있습니다.',
  awaiting_frame: '담당 노드의 새 추론 프레임을 기다리는 중입니다.',
};

function decodeBase64Bytes(b64) {
  const binary = atob(b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return bytes;
}

async function verifySha256Hex(bytes, expectedHex, subtle = globalThis.crypto?.subtle) {
  if (!/^[a-f0-9]{64}$/.test(String(expectedHex || ''))) return false;
  if (!subtle || typeof subtle.digest !== 'function') return false;
  const digestBuf = await subtle.digest('SHA-256', bytes);
  const hex = Array.from(new Uint8Array(digestBuf), b => b.toString(16).padStart(2, '0')).join('');
  return hex === expectedHex;
}

export function liveOwnershipSummary(owner, fpsValue = null) {
  if (!owner) return {text: '담당 미조회', tone: ''};
  const base = ownershipText(owner, owner.executing_node || owner.assigned_node || null);
  const fpsPart = typeof fpsValue === 'number' && Number.isFinite(fpsValue) ? ` · 추론 ${fpsValue.toFixed(1)} FPS` : '';
  const tone = owner.status === 'confirmed' ? 'good' : (owner.status === 'unassigned' || owner.status === 'unknown' ? 'warn' : 'blue');
  return {text: base + fpsPart, tone};
}

const DETECTION_STYLES = {
  fall_detected: {label: '낙상 감지', color: '#ff2d95', lineWidth: 3, priority: 4},
  head: {label: '헬멧 미착용', color: '#ff3b30', lineWidth: 2.5, priority: 3},
  helmet: {label: '헬멧 착용', color: '#22c55e', lineWidth: 2, priority: 2},
  person: {label: '사람', color: '#38bdf8', lineWidth: 2, priority: 0},
};

const ZONE_MODE_STYLES = {
  danger: {stroke: '#ef4444', fill: 'rgba(239, 68, 68, 0.16)', pillBg: '#dc2626'},
  object_watch: {stroke: '#f59e0b', fill: 'rgba(245, 158, 11, 0.16)', pillBg: '#d97706'},
  crowd_count: {
    stroke: '#c026d3',
    fill: 'rgba(192, 38, 211, 0.14)',
    pillBg: '#a21caf',
    alertStroke: '#dc2626',
    alertFill: 'rgba(220, 38, 38, 0.24)',
    alertPillBg: '#dc2626',
  },
};

export function detectionStyle(label) {
  const key = String(label || '').trim().toLowerCase();
  return DETECTION_STYLES[key] || {label: key || '객체', color: '#f59e0b', lineWidth: 2, priority: 1};
}

export function pointInNormalizedPolygon(px, py, points) {
  let inside = false;
  for (let i = 0, j = points.length - 1; i < points.length; j = i++) {
    const [xi, yi] = points[i];
    const [xj, yj] = points[j];
    const intersect = ((yi > py) !== (yj > py)) && (px < ((xj - xi) * (py - yi)) / ((yj - yi) || 1e-9) + xi);
    if (intersect) inside = !inside;
  }
  return inside;
}

export function formatDetectionLabel(label, confidence) {
  const style = detectionStyle(label);
  if (typeof confidence === 'number' && Number.isFinite(confidence)) {
    return `${style.label} ${Math.round(confidence * 100)}%`;
  }
  return style.label;
}

function resolveVideoDrawRect(iframe, canvas, fallbackW = 1920, fallbackH = 1080) {
  const cRect = canvas?.getBoundingClientRect?.();
  if (!cRect || cRect.width <= 0 || cRect.height <= 0) return null;
  let drawX = 0;
  let drawY = 0;
  let drawW = cRect.width;
  let drawH = cRect.height;
  let mediaRatio = fallbackW > 0 && fallbackH > 0 ? fallbackW / fallbackH : 16 / 9;
  try {
    const video = iframe?.contentDocument?.querySelector?.('video');
    if (video) {
      if (video.videoWidth > 0 && video.videoHeight > 0) {
        mediaRatio = video.videoWidth / video.videoHeight;
      }
      const iRect = iframe.getBoundingClientRect?.();
      const vRect = video.getBoundingClientRect?.();
      if (iRect && vRect && vRect.width > 0 && vRect.height > 0) {
        drawX = (iRect.left - cRect.left) + vRect.left;
        drawY = (iRect.top - cRect.top) + vRect.top;
        drawW = vRect.width;
        drawH = vRect.height;
      }
    }
  } catch {
    // 동일 출처 iframe 준비 전에는 캔버스 영역 기준 비율 맞춤으로 fallback 한다.
  }
  const boxRatio = drawW / Math.max(1, drawH);
  if (Math.abs(boxRatio - mediaRatio) > 0.01) {
    if (boxRatio > mediaRatio) {
      const fittedW = drawH * mediaRatio;
      drawX += (drawW - fittedW) / 2;
      drawW = fittedW;
    } else {
      const fittedH = drawW / mediaRatio;
      drawY += (drawH - fittedH) / 2;
      drawH = fittedH;
    }
  }
  return {x: drawX, y: drawY, w: drawW, h: drawH, cw: cRect.width, ch: cRect.height};
}

function clearOverlayCanvas(canvas) {
  if (!canvas || typeof canvas.getContext !== 'function') return;
  const ctx = canvas.getContext('2d');
  if (ctx) ctx.clearRect(0, 0, canvas.width || 0, canvas.height || 0);
}

export function drawDetectionsOnCanvas(canvas, iframe, entry, dpr = 1, zones = []) {
  if (!canvas || typeof canvas.getContext !== 'function') return;
  const list = Array.isArray(entry?.detections) ? entry.detections : [];
  const zoneList = Array.isArray(zones) ? zones : [];
  if (!list.length && !zoneList.length) {
    clearOverlayCanvas(canvas);
    return;
  }
  const fallbackW = Number(entry?.frame_width) > 0 ? Number(entry.frame_width) : 1920;
  const fallbackH = Number(entry?.frame_height) > 0 ? Number(entry.frame_height) : 1080;
  const rect = resolveVideoDrawRect(iframe, canvas, fallbackW, fallbackH);
  if (!rect) return;
  const scale = Math.max(1, Number(dpr) || 1);
  const pixelW = Math.max(1, Math.round(rect.cw * scale));
  const pixelH = Math.max(1, Math.round(rect.ch * scale));
  if (canvas.width !== pixelW || canvas.height !== pixelH) {
    canvas.width = pixelW;
    canvas.height = pixelH;
  }
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  ctx.save();
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  ctx.clearRect(0, 0, rect.cw, rect.ch);
  const fontSize = rect.cw >= 640 ? 13 : 11;
  ctx.font = `600 ${fontSize}px Pretendard, "Malgun Gothic", system-ui, sans-serif`;
  ctx.textBaseline = 'top';

  const zoneCounts = entry && typeof entry.zone_counts === 'object' && entry.zone_counts ? entry.zone_counts : {};
  // 구역 다각형과 인파 카운트를 배경 레이어로 먼저 그려 객체 탐지 박스가 가려지지 않게 한다.
  for (const zone of zoneList) {
    const rawPts = Array.isArray(zone?.polygon) ? zone.polygon : [];
    if (rawPts.length < 3) continue;
    const srcW = Number(zone.frame_width) > 0 ? Number(zone.frame_width) : fallbackW;
    const srcH = Number(zone.frame_height) > 0 ? Number(zone.frame_height) : fallbackH;
    const normPts = rawPts.map(pt => [Number(pt[0] || 0) / srcW, Number(pt[1] || 0) / srcH]);
    const canvasPts = normPts.map(([nx, ny]) => [rect.x + nx * rect.w, rect.y + ny * rect.h]);

    const mode = String(zone.mode || 'danger');
    const style = ZONE_MODE_STYLES[mode] || ZONE_MODE_STYLES.danger;
    let count = null;
    let exceeded = false;
    let labelText = String(zone.name || zone.id || '구역');
    if (mode === 'crowd_count') {
      const threshold = Math.max(1, Number(zone.count_threshold || 5));
      if (typeof zoneCounts[zone.id] === 'number' && Number.isFinite(zoneCounts[zone.id])) {
        count = zoneCounts[zone.id];
      } else {
        // 구버전 Jetson 혼용 구간에서는 실시간 사람 박스 하단 중심으로 대략 인원수를 보조 산출한다.
        count = list.reduce((acc, det) => {
          const lbl = String(det?.label || '').toLowerCase();
          if ((lbl !== 'person' && lbl !== 'fall_detected') || !Array.isArray(det?.box) || det.box.length !== 4) {
            return acc;
          }
          const cx = det.box[0] + det.box[2] / 2;
          const by = det.box[1] + det.box[3];
          return acc + (pointInNormalizedPolygon(cx, by, normPts) ? 1 : 0);
        }, 0);
      }
      exceeded = count >= threshold;
      labelText = `${labelText} · ${count}/${threshold}명`;
    }

    ctx.beginPath();
    ctx.moveTo(canvasPts[0][0], canvasPts[0][1]);
    for (let i = 1; i < canvasPts.length; i++) {
      ctx.lineTo(canvasPts[i][0], canvasPts[i][1]);
    }
    ctx.closePath();
    ctx.fillStyle = exceeded && style.alertFill ? style.alertFill : style.fill;
    ctx.fill();
    ctx.strokeStyle = exceeded && style.alertStroke ? style.alertStroke : style.stroke;
    ctx.lineWidth = exceeded ? 3 : 2;
    ctx.stroke();

    const padX = 6;
    const padY = 2;
    const textW = Math.ceil(ctx.measureText(labelText).width);
    const pillW = textW + padX * 2;
    const pillH = fontSize + padY * 2;
    const pillX = Math.max(rect.x, Math.min(rect.x + rect.w - pillW, canvasPts[0][0]));
    const pillY = Math.max(rect.y, Math.min(rect.y + rect.h - pillH, canvasPts[0][1] - pillH - 2));
    ctx.fillStyle = exceeded && style.alertPillBg ? style.alertPillBg : style.pillBg;
    ctx.fillRect(pillX, pillY, pillW, pillH);
    ctx.fillStyle = '#ffffff';
    ctx.fillText(labelText, pillX + padX, pillY + padY);
  }

  // 중요 경보(낙상·헬멧 미착용)가 일반 사람 박스 아래에 묻히지 않도록 낮은 우선순위부터 그린다.
  const ordered = [...list].sort(
    (a, b) => (detectionStyle(a?.label).priority ?? 1) - (detectionStyle(b?.label).priority ?? 1)
  );
  for (const det of ordered) {
    const box = det?.box;
    if (!Array.isArray(box) || box.length !== 4) continue;
    const x = rect.x + box[0] * rect.w;
    const y = rect.y + box[1] * rect.h;
    const w = box[2] * rect.w;
    const h = box[3] * rect.h;
    if (w < 2 || h < 2) continue;
    const style = detectionStyle(det.label);
    ctx.strokeStyle = style.color;
    ctx.lineWidth = style.lineWidth;
    ctx.strokeRect(x, y, w, h);

    const text = formatDetectionLabel(det.label, det.confidence);
    const padX = 5;
    const padY = 2;
    const textW = Math.ceil(ctx.measureText(text).width);
    const pillW = textW + padX * 2;
    const pillH = fontSize + padY * 2;
    const pillX = Math.max(rect.x, Math.min(rect.x + rect.w - pillW, x));
    const pillY = y >= rect.y + pillH + 2 ? y - pillH - 2 : y + 2;
    ctx.fillStyle = style.color;
    ctx.fillRect(pillX, pillY, pillW, pillH);
    ctx.fillStyle = det.label === 'helmet' ? '#041b0c' : '#ffffff';
    ctx.fillText(text, pillX + padX, pillY + padY);
  }
  ctx.restore();
}

export function mountLiveConsole(doc, {
  fetcher = fetch,
  subtle = globalThis.crypto?.subtle,
  urlApi = globalThis.URL,
  nodePollMs = 5000,
  previewPollMs = 2000,
  // 10 FPS 추론 박스가 실시간 영상 뒤에서 끊기지 않도록 120ms 주기로 조회한다(미지원 제어기는 3초 백오프 유지).
  detectionPollMs = 120,
  zonePollMs = 5000,
  streamTimeoutMs = 12000,
} = {}) {
  const form = doc.querySelector('[data-live-login]');
  const root = doc.getElementById('camera-preview');
  if (!form || !root) return;

  const input = doc.querySelector('[data-live-token]');
  const disconnectBtn = doc.querySelector('[data-live-disconnect]');
  const statusBadge = doc.querySelector('[data-live-status]');
  const messageEl = doc.querySelector('[data-live-message]');
  const allWebrtcBtn = doc.querySelector('[data-live-mode-webrtc]');
  const allPreviewBtn = doc.querySelector('[data-live-mode-preview]');
  const layout1Btn = doc.querySelector('[data-live-layout="1ch"]');
  const layout4Btn = doc.querySelector('[data-live-layout="4ch"]');
  const fullscreenBtn = doc.querySelector('[data-live-fullscreen]');
  const qualityGroup = doc.querySelector('[data-live-quality-group]');
  const qualityHdBtn = doc.querySelector('[data-live-quality="hd"]');
  const qualityLiteBtn = doc.querySelector('[data-live-quality="lite"]');
  const overlayToggleBtn = doc.querySelector('[data-live-overlay-toggle]');
  const liveStageEl = doc.querySelector('#tab-live .live-stage');
  const displayControls = doc.getElementById('live-display-controls');
  const displayTarget = doc.querySelector('[data-live-display-target]');
  const displayAnnotated = doc.querySelector('[data-live-display="annotated"]');
  const displayRaw = doc.querySelector('[data-live-display="raw"]');
  const displayNote = doc.querySelector('[data-live-display-note]');

  const dialog = doc.getElementById('camera-modal-backdrop');
  const modalTitle = doc.getElementById('camera-modal-title');
  const modalId = doc.getElementById('camera-modal-id');
  const modalFrame = doc.getElementById('camera-modal-frame');
  const modalOverlayCanvas = doc.getElementById('camera-modal-overlay');
  const modalPreviewImg = doc.getElementById('camera-modal-preview-image');
  const modalCloseBtn = doc.getElementById('camera-modal-close');
  const modalOpenBtn = doc.getElementById('camera-modal-open-stream');

  let token = '';
  let generation = 0;
  let cameras = [];
  let previewConfigured = false;
  let nodeTimer = null;
  let nodeExpiry = null;
  let detectionTimer = null;
  let detectionAbort = null;
  let zoneTimer = null;
  let zoneAbort = null;
  let activeAbort = null;
  let modalCameraId = '';
  let suspendedGridGeneration = null;
  let modalReturnFocus = null;
  let layoutMode = '4ch';
  const QUALITY_STORAGE_KEY = 'cctv.live.gridQuality';
  const OVERLAY_STORAGE_KEY = 'cctv.live.overlayEnabled';
  function readSavedQuality() {
    try {
      return doc.defaultView?.localStorage?.getItem?.(QUALITY_STORAGE_KEY) === 'lite' ? 'lite' : 'hd';
    } catch {
      return 'hd';
    }
  }
  function readSavedOverlay() {
    try {
      return doc.defaultView?.localStorage?.getItem?.(OVERLAY_STORAGE_KEY) !== 'off';
    } catch {
      return true;
    }
  }
  let gridQuality = readSavedQuality();
  let overlayEnabled = readSavedOverlay();
  let latestDetections = {};
  let latestZones = {};

  // 카메라별 상태(모드, 타이머, blob URL, 프레임 순번)를 분리 관리해 전환·해제 시 누수를 막는다.
  const cardStates = new Map();

  const el = (tag, text = '', className = '') => {
    const node = doc.createElement(tag);
    if (text !== '') node.textContent = text;
    if (className) node.className = className;
    return node;
  };

  function revokeCardBlob(camState) {
    if (camState?.blobUrl) {
      try { urlApi.revokeObjectURL(camState.blobUrl); } catch {}
      camState.blobUrl = '';
    }
  }

  function hasRawStream(camera) {
    return typeof camera.raw_webrtc_path === 'string' &&
      /^\/webrtc\/[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\/$/.test(camera.raw_webrtc_path) &&
      Boolean(camera.webrtc_path && camera.webrtc_path !== camera.raw_webrtc_path);
  }

  function displayPath(state, grid = false) {
    if (state.raw && hasRawStream(state.camera)) return state.camera.raw_webrtc_path;
    // 기본 4분할은 고화질(webrtc_path)로 재생하고, 저사양 로컬 미니PC에서 경량 모드를 선택했을 때만 보조 경로를 사용한다.
    if (grid && layoutMode !== '1ch' && gridQuality === 'lite' && state.camera.grid_webrtc_path) {
      return state.camera.grid_webrtc_path;
    }
    return state.camera.webrtc_path;
  }

  function syncQualityControls() {
    if (!qualityGroup) return;
    const hasGridOption = cameras.some(cam => Boolean(cam.grid_webrtc_path));
    qualityGroup.hidden = !token || !hasGridOption;
    qualityHdBtn?.setAttribute?.('aria-pressed', String(gridQuality !== 'lite'));
    qualityLiteBtn?.setAttribute?.('aria-pressed', String(gridQuality === 'lite'));
  }

  function clearAllOverlays() {
    for (const camState of cardStates.values()) {
      clearOverlayCanvas(camState.overlayCanvas);
    }
    clearOverlayCanvas(modalOverlayCanvas);
  }

  function overlaySupported() {
    return doc.body.dataset.nodeStatus === 'enabled' || doc.body.dataset.standaloneConsole === 'enabled';
  }

  function zonesForCamera(camId) {
    const entry = latestZones[camId];
    return Array.isArray(entry?.zones) ? entry.zones : [];
  }

  function renderAllOverlays() {
    const dpr = doc.defaultView?.devicePixelRatio || 1;
    if (!overlayEnabled || !token) {
      clearAllOverlays();
      return;
    }
    for (const [camId, camState] of cardStates.entries()) {
      const rawEntry = latestDetections[camId];
      const freshEntry = rawEntry && Number(rawEntry.age_seconds ?? 0) <= 2.5 ? rawEntry : null;
      const zones = zonesForCamera(camId);
      const canDraw = camState.mode === 'webrtc' && !camState.streamFailed && (freshEntry || zones.length > 0);
      if (canDraw && suspendedGridGeneration !== generation) {
        drawDetectionsOnCanvas(camState.overlayCanvas, camState.iframe, freshEntry, dpr, zones);
      } else {
        clearOverlayCanvas(camState.overlayCanvas);
      }
    }
    if (modalCameraId && modalOverlayCanvas) {
      const modalState = cardStates.get(modalCameraId);
      const rawEntry = latestDetections[modalCameraId];
      const freshEntry = rawEntry && Number(rawEntry.age_seconds ?? 0) <= 2.5 ? rawEntry : null;
      const zones = zonesForCamera(modalCameraId);
      if (modalState?.mode === 'webrtc' && (freshEntry || zones.length > 0)) {
        drawDetectionsOnCanvas(modalOverlayCanvas, modalFrame, freshEntry, dpr, zones);
      } else {
        clearOverlayCanvas(modalOverlayCanvas);
      }
    } else {
      clearOverlayCanvas(modalOverlayCanvas);
    }
  }

  function syncOverlayControls() {
    if (!overlayToggleBtn) return;
    const enabled = Boolean(token) && overlaySupported();
    overlayToggleBtn.hidden = !enabled;
    overlayToggleBtn.setAttribute('aria-pressed', String(overlayEnabled));
    overlayToggleBtn.textContent = overlayEnabled ? '객체감시 ON' : '객체감시 OFF';
  }

  function setOverlayEnabled(nextEnabled) {
    const next = Boolean(nextEnabled);
    overlayEnabled = next;
    try { doc.defaultView?.localStorage?.setItem?.(OVERLAY_STORAGE_KEY, next ? 'on' : 'off'); } catch {}
    syncOverlayControls();
    clearTimeout(detectionTimer);
    detectionTimer = null;
    detectionAbort?.abort();
    detectionAbort = null;
    clearTimeout(zoneTimer);
    zoneTimer = null;
    zoneAbort?.abort();
    zoneAbort = null;
    if (!next) {
      latestDetections = {};
      clearAllOverlays();
      return;
    }
    if (token && overlayToggleBtn && overlaySupported()) {
      pollLiveZones(generation);
      if (doc.body.dataset.nodeStatus === 'enabled') {
        pollLiveDetections(generation);
      }
    }
  }

  function setGridQuality(mode) {
    const next = mode === 'lite' ? 'lite' : 'hd';
    const changed = gridQuality !== next;
    gridQuality = next;
    try { doc.defaultView?.localStorage?.setItem?.(QUALITY_STORAGE_KEY, next); } catch {}
    syncQualityControls();
    if (!changed || !token || layoutMode === '1ch' || suspendedGridGeneration === generation) return;
    for (const camState of cardStates.values()) {
      if (camState.mode === 'webrtc' && !camState.raw && camState.camera.grid_webrtc_path) {
        applyCardMode(camState, 'webrtc', generation);
      }
    }
  }

  function clearCardTimers(camState) {
    if (!camState) return;
    camState.streamAttempt = null;
    camState.hasFirstFrame = null;
    camState.cancelFrameWatch?.();
    camState.cancelFrameWatch = null;
    clearTimeout(camState.streamTimer);
    clearTimeout(camState.previewTimer);
    clearTimeout(camState.previewExpiry);
    camState.abort?.abort();
    camState.streamTimer = null;
    camState.previewTimer = null;
    camState.previewExpiry = null;
    camState.abort = null;
  }

  function detachIframe(frame) {
    if (!frame) return;
    try { frame.src = 'about:blank'; } catch {}
    frame.removeAttribute('src');
  }

  function closeModal() {
    if (!dialog) return;
    dialog.classList.remove('show');
    if (dialog.open && typeof dialog.close === 'function') dialog.close();
    detachIframe(modalFrame);
    clearOverlayCanvas(modalOverlayCanvas);
    if (modalFrame) modalFrame.hidden = false;
    if (modalPreviewImg) {
      modalPreviewImg.hidden = true;
      modalPreviewImg.removeAttribute('src');
    }
    modalCameraId = '';
    if (modalReturnFocus?.isConnected && typeof modalReturnFocus.focus === 'function') {
      modalReturnFocus.focus();
    }
    modalReturnFocus = null;
    const resumeGrid = token && suspendedGridGeneration === generation;
    suspendedGridGeneration = null;
    if (resumeGrid) {
      for (const state of cardStates.values()) {
        if (state.mode === 'webrtc') applyCardMode(state, 'webrtc', generation, true);
      }
    }
  }

  function cleanupAllCards() {
    for (const camState of cardStates.values()) {
      clearCardTimers(camState);
      revokeCardBlob(camState);
      detachIframe(camState.iframe);
    }
    cardStates.clear();
  }

  function renderEmpty(title, detail, tone = '') {
    cleanupAllCards();
    const box = el('div', '', `empty-state ${tone}`.trim());
    box.append(el('strong', title));
    if (detail) box.append(el('span', detail));
    root.replaceChildren(box);
  }

  function setTopStatus(text, tone = '') {
    if (!statusBadge) return;
    statusBadge.textContent = text;
    statusBadge.className = `badge ${tone}`.trim();
  }

  function stop(label = '연결 전', detail = '조회 토큰을 입력하면 4채널 실시간 화면을 불러옵니다.') {
    generation++;
    token = '';
    if (input) input.value = '';
    if (displayControls) displayControls.hidden = true;
    if (qualityGroup) qualityGroup.hidden = true;
    if (overlayToggleBtn) overlayToggleBtn.hidden = true;
    clearTimeout(nodeTimer);
    clearTimeout(nodeExpiry);
    clearTimeout(detectionTimer);
    clearTimeout(zoneTimer);
    detectionAbort?.abort();
    zoneAbort?.abort();
    activeAbort?.abort();
    nodeTimer = null;
    nodeExpiry = null;
    detectionTimer = null;
    detectionAbort = null;
    zoneTimer = null;
    zoneAbort = null;
    activeAbort = null;
    latestDetections = {};
    latestZones = {};
    clearAllOverlays();
    closeModal();
    setTopStatus(label, label.includes('실패') ? 'bad' : '');
    if (messageEl) messageEl.textContent = detail;
    renderEmpty(label, detail, label.includes('실패') ? 'bad' : '');
  }

  function setWebrtcBadge(camState, status, hideFrame = true) {
    if (!camState) return;
    if (status === 'error') {
      camState.streamFailed = true;
      camState.modeBadge.className = 'badge bad';
      camState.modeBadge.textContent = camState.raw ? '원본 연결 실패' : '연결 실패';
      camState.errorBox.textContent = camState.raw
        ? '원본 영상을 불러오지 못했습니다. 원본을 다시 선택하거나 탐지 영상으로 전환해 주세요.'
        : '스트림 연결 실패 · MediaMTX 또는 카메라 RTSP 연결을 확인하세요.';
      camState.errorBox.hidden = false;
      camState.iframe.hidden = hideFrame;
      return;
    }
    if (status === 'playing') {
      camState.streamFailed = false;
      clearTimeout(camState.streamTimer);
      camState.modeBadge.className = 'badge good';
      camState.modeBadge.textContent = hasRawStream(camState.camera) ? (camState.raw ? '원본 영상' : '탐지 영상') : '실시간 WebRTC';
      camState.errorBox.hidden = true;
      camState.iframe.hidden = false;
    }
  }

  function inspectIframe(camState) {
    if (suspendedGridGeneration === generation) return;
    try {
      const fdoc = camState.iframe.contentDocument;
      const attempt = camState.streamAttempt;
      // 확대를 닫을 때 이전 iframe의 빈 중간 문서가 늦게 도착할 수 있다.
      if (!attempt || !fdoc || fdoc.URL === 'about:blank') return;
      const video = fdoc.querySelector('video');
      if (!video) {
        // 동일 출처 응답에 video 요소가 없으면 404/502 오류 응답이므로 정상 재생으로 표시하지 않는다.
        setWebrtcBadge(camState, 'error');
        return;
      }
      // 다른 스트림으로 전환한 뒤 이전 플레이어의 뒤늦은 이벤트가 현재 상태를 덮지 않게 한다.
      const report = status => {
        if (camState.streamAttempt === attempt && camState.iframe.contentDocument === fdoc) {
          setWebrtcBadge(camState, status);
        }
      };
      const hasFirstFrame = () => {
        if (camState.iframe.contentDocument !== fdoc || video.readyState < 2 ||
            !(video.videoWidth > 0 && video.videoHeight > 0)) return false;
        const quality = video.getVideoPlaybackQuality?.();
        return quality ? quality.totalVideoFrames > quality.droppedVideoFrames : !video.requestVideoFrameCallback;
      };
      camState.hasFirstFrame = hasFirstFrame;
      const checkFrame = () => { if (hasFirstFrame()) report('playing'); };
      const onErr = () => report('error');
      // 사용자 요청(2026-11-20): 채널 칸과 영상 크기를 맞추도록 동일 출처 재생 화면의 여백(레터박스)을 없앤다.
      if (video.style) {
        video.style.width = '100%';
        video.style.height = '100%';
        video.style.objectFit = 'fill';
        video.style.background = '#000';
      }
      if (fdoc.body?.style) {
        fdoc.body.style.margin = '0';
        fdoc.body.style.background = '#000';
      }
      video.addEventListener('loadeddata', checkFrame);
      video.addEventListener('playing', checkFrame);
      video.addEventListener('error', onErr);
      camState.cancelFrameWatch?.();
      if (video.requestVideoFrameCallback) {
        // WHEP 연결이나 playing 이벤트만으로는 실제 화면에 첫 프레임이 나온 것을 보장하지 않는다.
        const callback = video.requestVideoFrameCallback(() => report('playing'));
        camState.cancelFrameWatch = () => video.cancelVideoFrameCallback(callback);
      }
      checkFrame();
    } catch {
      // 교차 출처 프레임은 내부 접근을 생략한다.
    }
  }

  async function pollInferencePreview(camState, currentGen) {
    if (generation !== currentGen || camState.mode !== 'preview' || !token) return;
    const abort = new AbortController();
    camState.abort = abort;
    const started = performance.now();
    try {
      const resp = await fetcher(`/api/v1/live/cameras/${encodeURIComponent(camState.camera.camera_id)}/inference-preview`, {
        signal: abort.signal,
        cache: 'no-store',
        credentials: 'same-origin',
        redirect: 'error',
        headers: {Authorization: `Bearer ${token}`},
      });
      if (generation !== currentGen || camState.mode !== 'preview') return;
      if (resp.status === 401) {
        stop('인증 실패', '인증에 실패했습니다. 이전 화면을 지웠으며 조회 토큰을 다시 입력해야 합니다.');
        return;
      }
      if (!resp.ok) throw new Error('preview_http_' + resp.status);
      const payload = await resp.json();
      if (generation !== currentGen || camState.mode !== 'preview') return;

      if (payload.preview_state !== 'ok') {
        revokeCardBlob(camState);
        camState.previewImg.hidden = true;
        camState.previewImg.removeAttribute('src');
        camState.errorBox.textContent = PREVIEW_STATE_LABELS[payload.preview_state] || '추론 프리뷰 미확인';
        camState.errorBox.hidden = false;
        camState.modeBadge.className = 'badge warn';
        camState.modeBadge.textContent = payload.assigned_node
          ? `배정 ${formatNodeLabel(payload.assigned_node)} · 프리뷰 대기`
          : '추론 프리뷰 대기';
        return;
      }

      const bytes = decodeBase64Bytes(payload.jpeg_base64);
      const validHash = await verifySha256Hex(bytes, payload.sha256, subtle);
      if (!validHash) throw new Error('preview_sha256_mismatch');
      if (generation !== currentGen || camState.mode !== 'preview') return;

      const frameToken = payload.frame?.frame_token;
      const frameGen = payload.frame?.generation;
      if (
        camState.lastAssignment === payload.assignment_id
        && camState.lastFrameGen !== null
        && (frameGen < camState.lastFrameGen || (frameGen === camState.lastFrameGen && frameToken <= camState.lastFrameToken))
      ) {
        throw new Error('preview_not_advancing');
      }

      const remainingMs = 2000 - Number(payload.age_seconds || 0) * 1000 - (performance.now() - started);
      if (remainingMs <= 0) throw new Error('preview_expired');

      const nextBlobUrl = urlApi.createObjectURL(new Blob([bytes], {type: 'image/jpeg'}));
      revokeCardBlob(camState);
      camState.blobUrl = nextBlobUrl;
      camState.lastAssignment = payload.assignment_id;
      camState.lastFrameGen = frameGen;
      camState.lastFrameToken = frameToken;

      camState.errorBox.hidden = true;
      camState.previewImg.src = nextBlobUrl;
      camState.previewImg.hidden = false;
      camState.modeBadge.className = 'badge good';
      camState.modeBadge.textContent = `추론 프리뷰 · ${formatNodeLabel(payload.assigned_node)} (e${payload.epoch})`;
      if (modalCameraId === camState.camera.camera_id && modalPreviewImg && !modalPreviewImg.hidden) {
        modalPreviewImg.src = nextBlobUrl;
      }

      clearTimeout(camState.previewExpiry);
      camState.previewExpiry = setTimeout(() => {
        if (generation !== currentGen || camState.mode !== 'preview') return;
        revokeCardBlob(camState);
        camState.previewImg.hidden = true;
        camState.previewImg.removeAttribute('src');
        camState.errorBox.textContent = '새 추론 프레임 갱신 대기 중입니다.';
        camState.errorBox.hidden = false;
        camState.modeBadge.className = 'badge warn';
        camState.modeBadge.textContent = '프레임 갱신 대기';
      }, Math.max(120, remainingMs));
    } catch {
      if (generation === currentGen && camState.mode === 'preview') {
        revokeCardBlob(camState);
        camState.previewImg.hidden = true;
        camState.previewImg.removeAttribute('src');
        camState.errorBox.textContent = '담당 추론 프리뷰를 확인하지 못했습니다.';
        camState.errorBox.hidden = false;
        camState.modeBadge.className = 'badge bad';
        camState.modeBadge.textContent = '프리뷰 조회 실패';
      }
    } finally {
      if (generation === currentGen && camState.mode === 'preview' && token) {
        camState.previewTimer = setTimeout(() => pollInferencePreview(camState, currentGen), previewPollMs);
      }
    }
  }

  function applyCardMode(camState, nextMode, currentGen = generation, retryOnTimeout = false) {
    clearCardTimers(camState);
    revokeCardBlob(camState);
    camState.mode = nextMode;
    camState.lastAssignment = '';
    camState.lastFrameGen = null;
    camState.lastFrameToken = null;

    if (nextMode === 'preview') {
      detachIframe(camState.iframe);
      clearOverlayCanvas(camState.overlayCanvas);
      camState.iframe.hidden = true;
      camState.previewImg.hidden = true;
      camState.errorBox.textContent = '담당 노드의 추론 프리뷰를 조회하는 중입니다.';
      camState.errorBox.hidden = false;
      camState.modeBadge.className = 'badge blue';
      camState.modeBadge.textContent = '추론 프리뷰 조회 중';
      camState.toggleBtn.textContent = '실시간 WebRTC';
      pollInferencePreview(camState, currentGen);
      return;
    }

    camState.previewImg.hidden = true;
    camState.previewImg.removeAttribute('src');
    camState.toggleBtn.textContent = '추론 프리뷰';
    if (!camState.camera.webrtc_path) {
      camState.iframe.hidden = true;
      camState.errorBox.textContent = '스트림 미설정 · WebRTC 경로가 지정되지 않았습니다.';
      camState.errorBox.hidden = false;
      camState.modeBadge.className = 'badge warn';
      camState.modeBadge.textContent = '스트림 미설정';
      return;
    }

    camState.streamFailed = false;
    camState.errorBox.hidden = true;
    camState.iframe.hidden = false;
    camState.modeBadge.className = 'badge warn';
    camState.modeBadge.textContent = '스트림 확인 중';
    // 4분할 보조 영상은 일반 보기에서만 사용하고, 운영자가 선택한 원본 경로는 유지한다.
    if (suspendedGridGeneration === generation) return;
    const attempt = {};
    camState.streamAttempt = attempt;
    camState.iframe.src = displayPath(camState, true);
    camState.streamTimer = setTimeout(() => {
      if (generation !== currentGen || camState.streamAttempt !== attempt) return;
      // 정상 타일은 첫 프레임에 타이머를 해제한다. 확대 복귀에서 지연된 타일만 한 번 다시 연결한다.
      if (camState.hasFirstFrame?.()) {
        setWebrtcBadge(camState, 'playing');
      } else if (retryOnTimeout) {
        applyCardMode(camState, 'webrtc', currentGen);
      } else {
        setWebrtcBadge(camState, 'error', false);
      }
    }, streamTimeoutMs);
  }

  function openModalForCamera(cameraId, trigger) {
    const camState = cardStates.get(cameraId);
    if (!camState || !dialog) return;
    if (camState.mode === 'webrtc' && (!camState.camera.webrtc_path || camState.streamFailed)) {
      if (messageEl) messageEl.textContent = `${cameraId}: 현재 연결된 실시간 스트림이 없어 확대할 수 없습니다.`;
      return;
    }
    if (camState.mode === 'preview' && !camState.blobUrl) {
      if (messageEl) messageEl.textContent = `${cameraId}: 표시 가능한 추론 프리뷰 프레임이 없습니다.`;
      return;
    }
    modalReturnFocus = trigger || doc.activeElement;
    modalCameraId = cameraId;
    if (modalTitle) modalTitle.textContent = camState.camera.name || cameraId;
    if (modalId) modalId.textContent = cameraId;
    if (!dialog.open && typeof dialog.showModal === 'function') dialog.showModal();
    dialog.classList.add('show');

    if (camState.mode === 'preview') {
      detachIframe(modalFrame);
      if (modalFrame) modalFrame.hidden = true;
      if (modalPreviewImg) {
        modalPreviewImg.src = camState.blobUrl;
        modalPreviewImg.hidden = false;
      }
      if (modalOpenBtn) modalOpenBtn.hidden = true;
    } else {
      if (modalPreviewImg) {
        modalPreviewImg.hidden = true;
        modalPreviewImg.removeAttribute('src');
      }
      if (modalOpenBtn) modalOpenBtn.hidden = false;
      if (modalFrame) {
        // 확대 중에는 뒤에 가려진 디코더를 쉬게 해 다섯 번째 스트림의 지연을 막는다.
        suspendedGridGeneration = generation;
        for (const state of cardStates.values()) {
          if (state.mode === 'webrtc') {
            clearCardTimers(state);
            detachIframe(state.iframe);
          }
        }
        modalFrame.hidden = false;
        modalFrame.src = displayPath(camState);
        renderAllOverlays();
      }
    }
    modalCloseBtn?.focus();
  }

  function renderCards(currentGen) {
    cleanupAllCards();
    root.replaceChildren();
    if (!cameras.length) {
      renderEmpty('등록된 라이브 채널이 없습니다.', 'live-config.json의 카메라 목록을 확인하세요.', 'warn');
      return;
    }
    for (const camera of cameras) {
      const card = el('div', '', 'camera-card');
      card.dataset.cameraModal = camera.camera_id;
      card.title = '채널 화면을 클릭하면 크게 확대합니다';

      const viewport = el('div', '', 'camera-viewport');
      const iframe = el('iframe', '');
      iframe.title = `${camera.name || camera.camera_id} 실시간 WebRTC`;
      iframe.setAttribute('allow', 'autoplay; fullscreen; picture-in-picture');
      iframe.tabIndex = -1;

      const previewImg = el('img', '', 'live-inference-preview');
      previewImg.alt = `${camera.name || camera.camera_id} 담당 노드 추론 프리뷰`;
      previewImg.hidden = true;

      const errorBox = el('div', '스트림 확인 중', 'camera-error');
      errorBox.hidden = true;

      const zoomSurface = el('div', '', 'camera-zoom-surface');
      zoomSurface.setAttribute('aria-hidden', 'true');
      zoomSurface.title = '클릭하여 채널 확대';

      const overlayCanvas = el('canvas', '', 'live-detection-overlay');
      overlayCanvas.setAttribute('aria-hidden', 'true');
      // 기존 카드 하위 인덱스(iframe=0, previewImg=1, errorBox=2, zoomSurface=3)를 유지하고 오버레이 캔버스를 뒤에 둔다.
      viewport.append(iframe, previewImg, errorBox, zoomSurface, overlayCanvas);

      const caption = el('div', '', 'camera-caption');
      const titleWrap = el('div', '', 'camera-title-wrap');
      const nameEl = el('strong', camera.name || camera.camera_id, 'camera-title-name');
      const locText = camera.location ? `${camera.location} · ${camera.camera_id}` : camera.camera_id;
      const locEl = el('span', locText, 'camera-title-location');
      titleWrap.append(nameEl, locEl);
      const metaWrap = el('div', '', 'camera-meta');
      const modeBadge = el('span', '스트림 확인 중', 'badge warn');
      const ownerBadge = el('span', camera.origin_node ? `원래 ${formatNodeLabel(camera.origin_node)} · 담당 미조회` : '담당 미조회', 'badge');
      const expandBtn = el('button', '확대');
      expandBtn.type = 'button';
      expandBtn.dataset.liveExpand = camera.camera_id;
      expandBtn.setAttribute('aria-label', `${camera.name || camera.camera_id} 영상 확대`);
      expandBtn.setAttribute('aria-haspopup', 'dialog');

      const toggleBtn = el('button', '추론 프리뷰');
      toggleBtn.type = 'button';
      toggleBtn.dataset.liveToggleMode = camera.camera_id;
      toggleBtn.disabled = !previewConfigured;
      if (!previewConfigured) toggleBtn.title = '제어기 추론 프리뷰 설정 전';
      // 사용자 요청(2026-11-20): 화면이 나오지 않는 추론 프리뷰 버튼은 노출하지 않는다(기능 코드는 비활성 보존).
      toggleBtn.hidden = true;

      metaWrap.append(modeBadge, ownerBadge, expandBtn, toggleBtn);
      caption.append(titleWrap, metaWrap);
      card.append(viewport, caption);
      root.append(card);

      const camState = {
        camera,
        card,
        nameEl,
        locEl,
        iframe,
        previewImg,
        errorBox,
        overlayCanvas,
        modeBadge,
        ownerBadge,
        expandBtn,
        toggleBtn,
        mode: 'webrtc',
        raw: false,
        streamFailed: false,
        streamTimer: null,
        streamAttempt: null,
        hasFirstFrame: null,
        cancelFrameWatch: null,
        previewTimer: null,
        previewExpiry: null,
        abort: null,
        blobUrl: '',
        lastAssignment: '',
        lastFrameGen: null,
        lastFrameToken: null,
      };
      iframe.addEventListener('error', () => {
        if (camState.streamAttempt) setWebrtcBadge(camState, 'error');
      });
      iframe.addEventListener('load', () => inspectIframe(camState));
      expandBtn.addEventListener('click', () => openModalForCamera(camera.camera_id, expandBtn));
      toggleBtn.addEventListener('click', () => {
        applyCardMode(camState, camState.mode === 'webrtc' ? 'preview' : 'webrtc', currentGen);
      });
      // 채널 영상 영역 클릭(단일 클릭·더블클릭 모두 지원) 시 즉시 전체 확대창을 연다.
      zoomSurface.addEventListener('click', event => {
        event?.preventDefault?.();
        openModalForCamera(camera.camera_id, expandBtn);
      });
      card.addEventListener('dblclick', event => {
        if (event?.target?.closest?.('button, a, input, select, summary, .camera-tools')) return;
        event?.preventDefault?.();
        openModalForCamera(camera.camera_id, expandBtn);
      });

      cardStates.set(camera.camera_id, camState);
      applyCardMode(camState, 'webrtc', currentGen);
    }
  }

  function displayTargets() {
    return [...cardStates.values()].filter(state =>
      displayTarget?.value === '__all__' || displayTarget?.value === state.camera.camera_id);
  }

  function syncDisplayControls() {
    if (!displayControls || !displayTarget || !displayAnnotated || !displayRaw) return;
    const targets = displayTargets();
    const switchable = targets.filter(state => hasRawStream(state.camera));
    for (const [button, raw] of [[displayAnnotated, false], [displayRaw, true]]) {
      button.disabled = !switchable.length;
      button.setAttribute('aria-pressed', String(switchable.length > 0 && switchable.every(state => state.raw === raw)));
    }
    if (displayNote) displayNote.textContent = switchable.length === targets.length
      ? '' : switchable.length ? `전환 가능 ${switchable.length}/${targets.length}채널` : '이 채널에는 전환할 영상이 없습니다.';
  }

  function switchDisplay(raw) {
    // 관제 브라우저가 재생할 경로만 바꾼다. Jetson의 추론 및 사건 수집은 기존 상태를 유지한다.
    for (const state of displayTargets()) {
      if (!hasRawStream(state.camera) || (state.raw === raw && state.mode === 'webrtc' && !state.streamFailed)) continue;
      state.raw = raw;
      applyCardMode(state, 'webrtc');
      if (modalCameraId === state.camera.camera_id) openModalForCamera(modalCameraId, modalReturnFocus);
    }
    syncDisplayControls();
  }
  displayTarget?.addEventListener('change', syncDisplayControls);
  displayAnnotated?.addEventListener('click', () => switchDisplay(false));
  displayRaw?.addEventListener('click', () => switchDisplay(true));

  function clearOwnershipBadges(label = '담당 상태 미확인') {
    for (const camState of cardStates.values()) {
      camState.ownerBadge.className = 'badge warn';
      camState.ownerBadge.textContent = label;
    }
  }

  async function pollLiveZones(currentGen) {
    if (generation !== currentGen || !token || !overlayEnabled || !overlayToggleBtn || !overlaySupported()) {
      return;
    }
    const abort = new AbortController();
    zoneAbort = abort;
    try {
      const resp = await fetcher('/api/v1/live/zones', {
        signal: abort.signal,
        cache: 'no-store',
        credentials: 'same-origin',
        redirect: 'error',
        headers: {Authorization: `Bearer ${token}`},
      });
      if (generation !== currentGen) return;
      if (resp.status === 401) {
        stop('인증 실패', '인증에 실패했습니다. 조회 토큰을 다시 입력해야 합니다.');
        return;
      }
      if (resp.ok) {
        const data = await resp.json();
        if (generation !== currentGen) return;
        latestZones = data && typeof data.cameras === 'object' && data.cameras ? data.cameras : {};
        renderAllOverlays();
      }
    } catch {
      // 구역 조회 실패 시 직전 캐시를 유지하고 다음 주기에 재시도한다.
    } finally {
      if (zoneAbort === abort) zoneAbort = null;
      if (generation === currentGen && token && overlayEnabled && overlayToggleBtn && overlaySupported()) {
        zoneTimer = setTimeout(() => pollLiveZones(currentGen), zonePollMs);
      }
    }
  }

  async function pollLiveDetections(currentGen) {
    if (generation !== currentGen || !token || !overlayEnabled || !overlayToggleBtn || doc.body.dataset.nodeStatus !== 'enabled') {
      return;
    }
    const liveTab = doc.getElementById('tab-live');
    const liveVisible = !doc.hidden && (!liveTab || liveTab.classList?.contains?.('active') !== false);
    if (!liveVisible) {
      detectionTimer = setTimeout(() => pollLiveDetections(currentGen), Math.max(detectionPollMs, 800));
      return;
    }
    const abort = new AbortController();
    detectionAbort = abort;
    let nextDelay = detectionPollMs;
    try {
      const resp = await fetcher('/api/v1/live/detections', {
        signal: abort.signal,
        cache: 'no-store',
        credentials: 'same-origin',
        redirect: 'error',
        headers: {Authorization: `Bearer ${token}`},
      });
      if (generation !== currentGen) return;
      if (resp.status === 401) {
        stop('인증 실패', '인증에 실패했습니다. 조회 토큰을 다시 입력해야 합니다.');
        return;
      }
      if (!resp.ok) throw new Error('detections_failed');
      const data = await resp.json();
      if (generation !== currentGen) return;
      // 구버전 제어기 혼합 구간에서는 300ms 재요청을 피하고 3초 간격으로 지원 전환을 감지한다.
      if (data?.supported === false) {
        nextDelay = Math.max(detectionPollMs, 3000);
      }
      latestDetections = data && typeof data.cameras === 'object' && data.cameras ? data.cameras : {};
      renderAllOverlays();
    } catch {
      if (generation === currentGen) {
        latestDetections = {};
        renderAllOverlays();
      }
    } finally {
      if (detectionAbort === abort) detectionAbort = null;
      if (generation === currentGen && token && overlayEnabled && overlayToggleBtn && doc.body.dataset.nodeStatus === 'enabled') {
        detectionTimer = setTimeout(() => pollLiveDetections(currentGen), nextDelay);
      }
    }
  }

  async function pollNodeOwnership(currentGen) {
    if (generation !== currentGen || !token || doc.body.dataset.nodeStatus !== 'enabled') return;
    const started = performance.now();
    try {
      const resp = await fetcher('/api/v1/system/nodes', {
        cache: 'no-store',
        credentials: 'same-origin',
        redirect: 'error',
        headers: {Authorization: `Bearer ${token}`},
      });
      if (generation !== currentGen) return;
      if (resp.status === 401) {
        stop('인증 실패', '인증에 실패했습니다. 조회 토큰을 다시 입력해야 합니다.');
        return;
      }
      if (!resp.ok) throw new Error('nodes_failed');
      const data = await resp.json();
      if (generation !== currentGen) return;

      const serverWaitMs = Math.max(0, Number(data.processing_seconds || 0) * 1000);
      const rttMs = Math.max(0, performance.now() - started - serverWaitMs);
      const lifetimeMs = Number(data.expires_in_seconds || 0) * 1000 - rttMs;
      if (lifetimeMs <= 0) {
        clearOwnershipBadges('담당 표본 만료');
        return;
      }

      const fpsByCamera = new Map();
      for (const node of data.nodes || []) {
        if (node.freshness !== 'online' || node.simulation !== false) continue;
        for (const cam of node.cameras || []) {
          if (cam.freshness === 'online' && cam.reported_status === 'running' && typeof cam.inference_fps === 'number') {
            fpsByCamera.set(cam.camera_id, cam.inference_fps);
          }
        }
      }
      const owners = new Map((data.ownerships || []).map(item => [item.camera_id, item]));
      for (const [camId, camState] of cardStates.entries()) {
        const summary = liveOwnershipSummary(owners.get(camId), fpsByCamera.get(camId) ?? null);
        camState.ownerBadge.className = `badge ${summary.tone}`.trim();
        camState.ownerBadge.textContent = summary.text;
      }
      clearTimeout(nodeExpiry);
      nodeExpiry = setTimeout(() => {
        if (generation === currentGen) clearOwnershipBadges('담당 갱신 대기');
      }, lifetimeMs);
    } catch {
      if (generation === currentGen) clearOwnershipBadges('담당 조회 실패');
    } finally {
      if (generation === currentGen && token && doc.body.dataset.nodeStatus === 'enabled') {
        nodeTimer = setTimeout(() => pollNodeOwnership(currentGen), nodePollMs);
      }
    }
  }

  async function connect(nextToken) {
    const currentGen = ++generation;
    if (modalCameraId) closeModal();
    token = nextToken;
    activeAbort?.abort();
    const abort = new AbortController();
    activeAbort = abort;
    setTopStatus('연결 중', 'blue');
    if (messageEl) messageEl.textContent = '4채널 카메라 구성을 확인하고 있습니다.';
    try {
      const resp = await fetcher('/api/v1/live/cameras', {
        signal: abort.signal,
        cache: 'no-store',
        credentials: 'same-origin',
        redirect: 'error',
        headers: {Authorization: `Bearer ${token}`},
      });
      if (generation !== currentGen) return;
      if (resp.status === 401) {
        stop('인증 실패', '인증에 실패했습니다. 이전 화면을 지웠으며 조회 토큰을 다시 입력해야 합니다.');
        return;
      }
      if (!resp.ok) throw new Error('live_cameras_failed');
      const data = await resp.json();
      if (generation !== currentGen) return;
      cameras = Array.isArray(data.cameras) ? data.cameras : [];
      previewConfigured = Boolean(data.preview_configured);
      if (allPreviewBtn) allPreviewBtn.disabled = !previewConfigured;
      setTopStatus(`${cameras.length}채널 연결됨`, 'good');
      if (messageEl) {
        messageEl.textContent = '채널을 선택하면 영상을 확대합니다.';
      }
      renderCards(currentGen);
      syncQualityControls();
      syncOverlayControls();
      if (displayControls && displayTarget) {
        const all = el('option', '전체 채널');
        all.value = '__all__';
        displayTarget.replaceChildren(all);
        for (const camera of cameras) {
          const option = el('option', camera.name || camera.camera_id);
          option.value = camera.camera_id;
          displayTarget.append(option);
        }
        displayTarget.value = '__all__';
        displayControls.hidden = cameras.length === 0;
        syncDisplayControls();
      }
      if (doc.body.dataset.nodeStatus === 'enabled') {
        pollNodeOwnership(currentGen);
        if (overlayToggleBtn && overlayEnabled) {
          pollLiveDetections(currentGen);
        }
      }
      if (overlayToggleBtn && overlayEnabled && overlaySupported()) {
        pollLiveZones(currentGen);
      }
    } catch {
      if (generation === currentGen) {
        stop('조회 실패', '라이브 채널 구성을 불러오지 못했습니다. 서버 설정과 네트워크를 확인하세요.');
      }
    }
  }

  form.addEventListener('submit', event => {
    event.preventDefault();
    const candidate = input?.value.trim() || '';
    if (input) input.value = '';
    if (!candidate) {
      stop('연결 전', '조회 토큰을 입력하세요.');
      return;
    }
    connect(candidate);
  });

  disconnectBtn?.addEventListener('click', () => stop());
  allWebrtcBtn?.addEventListener('click', () => {
    for (const camState of cardStates.values()) applyCardMode(camState, 'webrtc', generation);
  });
  allPreviewBtn?.addEventListener('click', () => {
    if (!previewConfigured) return;
    for (const camState of cardStates.values()) applyCardMode(camState, 'preview', generation);
  });

  // 현장 관제 화면의 1분할/4분할 레이아웃 전환과 전체화면 토글을 지원한다.
  function setLiveLayout(mode) {
    const next = mode === '1ch' ? '1ch' : '4ch';
    const changed = layoutMode !== next;
    layoutMode = next;
    const isOne = next === '1ch';
    root.classList?.toggle?.('grid-1ch', isOne);
    root.classList?.toggle?.('grid-4ch', !isOne);
    layout1Btn?.setAttribute?.('aria-pressed', String(isOne));
    layout4Btn?.setAttribute?.('aria-pressed', String(!isOne));
    // 경량 4분할에서 1분할로 전환하면 고화질 주 스트림으로, 4분할 복귀 시 다시 보조 경로로 맞춘다.
    if (changed && token && gridQuality === 'lite' && suspendedGridGeneration !== generation) {
      for (const camState of cardStates.values()) {
        if (camState.mode === 'webrtc' && !camState.raw && camState.camera.grid_webrtc_path) {
          applyCardMode(camState, 'webrtc', generation);
        }
      }
    }
  }
  layout1Btn?.addEventListener('click', () => setLiveLayout('1ch'));
  layout4Btn?.addEventListener('click', () => setLiveLayout('4ch'));
  qualityHdBtn?.addEventListener('click', () => setGridQuality('hd'));
  qualityLiteBtn?.addEventListener('click', () => setGridQuality('lite'));
  overlayToggleBtn?.addEventListener('click', () => setOverlayEnabled(!overlayEnabled));
  fullscreenBtn?.addEventListener('click', () => {
    const target = liveStageEl || root;
    if (doc.fullscreenElement && typeof doc.exitFullscreen === 'function') {
      doc.exitFullscreen().catch?.(() => {});
    } else if (target && typeof target.requestFullscreen === 'function') {
      target.requestFullscreen().catch?.(() => {});
    }
  });

  modalCloseBtn?.addEventListener('click', closeModal);
  dialog?.addEventListener('cancel', event => {
    event.preventDefault();
    closeModal();
  });
  dialog?.addEventListener('click', event => {
    if (event.target === dialog) closeModal();
  });
  modalOpenBtn?.addEventListener('click', () => {
    const camState = cardStates.get(modalCameraId);
    if (camState?.camera?.webrtc_path && doc.defaultView?.open) {
      doc.defaultView.open(displayPath(camState), '_blank', 'noopener,noreferrer');
    }
  });
  doc.defaultView?.addEventListener('pagehide', () => stop());

  function updateCameraLocation(cameraId, nextName, nextLocation) {
    const camState = cardStates.get(cameraId);
    if (!camState) return;
    if (nextName) camState.camera.name = nextName;
    camState.camera.location = nextLocation || '';
    if (camState.nameEl) camState.nameEl.textContent = camState.camera.name || cameraId;
    if (camState.locEl) {
      camState.locEl.textContent = camState.camera.location
        ? `${camState.camera.location} · ${cameraId}`
        : cameraId;
    }
  }

  function refreshZones() {
    if (!token || !overlayEnabled || !overlayToggleBtn || !overlaySupported()) return;
    clearTimeout(zoneTimer);
    zoneTimer = null;
    zoneAbort?.abort();
    zoneAbort = null;
    pollLiveZones(generation);
  }

  renderEmpty('연결 전', '상단 관제 인증에 조회 토큰을 입력하면 4채널 실시간 화면을 불러옵니다.');
  const api = {connect, stop, updateCameraLocation, refreshZones};
  if (doc.defaultView) doc.defaultView.__cctvLiveController = api;
  return api;
}
