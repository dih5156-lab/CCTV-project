/**
 * 미니PC 통합 관제 상단 단일 인증 바, 전체 메뉴 자동 등록 및 라이브 AI 모델 ON/OFF 스위치 모듈.
 *
 * 조회 토큰을 상단에서 단 1회 입력하면 메모리에서만 관리하면서
 * 4채널 라이브·시스템·보관 사건 iframe·7개 운영 탭 및 실시간 AI 모델 토글에 자동 전파한다.
 */

// 현장 4폴 카메라 ID(a-1~d-4 등)는 /api/v1/live/cameras와 /api/v1/archive/summary에서 동적으로 적재한다.
const DEFAULT_CAMERA_SPEC = { ip_label: "", resolution: "1280x720", target_fps: 25 };
const ARCHIVE_EVENT_META = {
  fall_detected: { label: "낙상", level: "위험", tone: "bad", color: "#c93b4b" },
  head: { label: "안전모 미착용", level: "주의", tone: "warn", color: "#d98a1c" },
  helmet: { label: "안전모 착용", level: "일반", tone: "good", color: "#1b8a5a" },
  person: { label: "사람", level: "일반", tone: "blue", color: "#2d68c4" },
};
// 현장 스마트폴 실장비 기준 기본 제원 (개발용 Jetson .126 제외, 실제 함체 A=.147 / B=.191 / C=.121 / D=.119 반영)
const DEFAULT_HARDWARE_DEVICES = [
  { device_id: "minipc-main", name: "미니PC 관제·보관 서버", device_type: "MiniPC", model: "x86_64 Linux MiniPC", ip: "192.168.88.136", cpu_ram: "미입력", storage: "미입력", location: "관제실", note: "통합 웹관제·보관함·TLS 프록시" },
  { device_id: "jetson-a", name: "JETSON-A (함체 A · 주 AI 노드)", device_type: "Jetson", model: "Jetson AGX Orin 64GB", ip: "192.168.88.147", cpu_ram: "12-Core ARM / 64GB", storage: "NVMe / eMMC", location: "현장 함체 A", note: "4채널 DeepStream AI 추론 · etcd 멤버 A" },
  { device_id: "jetson-b", name: "JETSON-B (함체 B · AI 노드)", device_type: "Jetson", model: "Jetson AGX Orin 64GB", ip: "192.168.88.191", cpu_ram: "12-Core ARM / 64GB", storage: "NVMe / eMMC", location: "현장 함체 B", note: "분산 오케스트레이션 · etcd 멤버 B" },
  { device_id: "jetson-c", name: "JETSON-C (함체 C · AI 노드)", device_type: "Jetson", model: "Jetson AGX Orin 64GB", ip: "192.168.88.121", cpu_ram: "12-Core ARM / 64GB", storage: "NVMe / eMMC", location: "현장 함체 C", note: "분산 오케스트레이션 · etcd 멤버 C" },
  { device_id: "jetson-d", name: "JETSON-D (함체 D · AI 노드)", device_type: "Jetson", model: "Jetson AGX Orin 64GB", ip: "192.168.88.119", cpu_ram: "12-Core ARM / 64GB", storage: "NVMe / eMMC", location: "현장 함체 D", note: "분산 오케스트레이션 AI 노드" },
];

const MODEL_SWITCH_DEFS = [
  { key: "use_helmet", label: "안전모(헬멧)", wip: false },
  { key: "use_pose", label: "낙상·자세", wip: false },
  { key: "use_person", label: "사람 객체", wip: false },
  { key: "use_face", label: "얼굴인식 (작업중)", wip: true },
  { key: "use_appearance", label: "외형분석 (작업중)", wip: true },
];
const WIP_MODEL_KEYS = new Set(MODEL_SWITCH_DEFS.filter((m) => m.wip).map((m) => m.key));

export function mountEdgeConsole(doc = document, win = globalThis) {
  const mainEl = doc.querySelector(".main");
  const topbar = doc.querySelector(".topbar");
  const hooks = win.__cctvEdgeHooks;
  if (!mainEl || !hooks) return null;

  const edgeEnabled = doc.body.dataset.edgeGateway === "enabled";
  const standaloneEnabled = doc.body.dataset.standaloneConsole === "enabled";

  if (edgeEnabled) {
    hooks.initializeUrls();
    hooks.bindEvents();
  }

  // 1. 상단 단일 인증 바 (전체 앱에서 유일한 토큰 입력창)
  const bar = doc.createElement("form");
  bar.id = "console-unified-auth";
  bar.className = "console-auth-bar";
  bar.autocomplete = "off";
  bar.innerHTML = `
    <label for="unified-reader-token">통합 인증
      <input id="unified-reader-token" data-unified-token-input type="password" autocomplete="off" spellcheck="false" placeholder="조회 토큰 1회 입력 (전체 탭·보관함·시스템 자동 연결)">
    </label>
    <details>
      <summary>운영자 토큰(자동모드 변경용)</summary>
      <input id="unified-operator-token" data-unified-operator-input type="password" autocomplete="off" spellcheck="false" placeholder="선택 입력">
    </details>
    <button type="submit" class="primary" data-unified-connect>통합 연결</button>
    <button type="button" data-unified-disconnect hidden>연결 해제</button>
    <span class="badge warn" data-unified-status aria-live="polite">미연결 — 토큰을 한 번 입력하면 라이브·보관함·시스템이 모두 자동 연결됩니다</span>
  `;

  // 1-b. 실시간 위험 사건(낙상·안전모 미착용) 상단 경보 배너 및 알림음 토글
  const alertBanner = doc.createElement("div");
  alertBanner.id = "live-alert-banner";
  alertBanner.className = "live-alert-banner";
  alertBanner.setAttribute("role", "status");
  alertBanner.setAttribute("aria-live", "polite");
  alertBanner.dataset.alertActive = "false";
  alertBanner.hidden = true;
  alertBanner.innerHTML = `
    <div class="live-alert-main">
      <span class="badge" data-alert-badge>실시간 감시</span>
      <strong data-alert-text>위험 사건 감시 대기 중</strong>
      <small class="muted" data-alert-meta></small>
    </div>
    <div class="live-alert-actions">
      <button type="button" class="primary" data-alert-open hidden>상세 확인</button>
      <button type="button" data-alert-dismiss hidden>확인</button>
      <button type="button" data-alert-sound aria-pressed="true">알림음 켜짐</button>
    </div>
  `;

  if (topbar && topbar.nextSibling) {
    mainEl.insertBefore(bar, topbar.nextSibling);
    mainEl.insertBefore(alertBanner, bar.nextSibling);
  } else {
    mainEl.prepend(alertBanner);
    mainEl.prepend(bar);
  }

  // 2. 라이브 화면 상단 실시간 AI 모델 ON/OFF 토글 스위치 바 (엣지 게이트웨이 활성 시)
  const liveBody = doc.querySelector("#tab-live .live-stage > .panel-body");
  const cameraPreviewEl = doc.getElementById("camera-preview");
  let modelBar = null;
  let modelChannelSelect = null;
  let modelStatusBadge = null;
  const modelButtons = new Map();
  let currentModelFlags = {
    use_helmet: true,
    use_pose: true,
    use_person: true,
    use_face: false,
    use_appearance: false,
  };
  let modelManaged = false;

  if (edgeEnabled && liveBody && cameraPreviewEl) {
    modelBar = doc.createElement("div");
    modelBar.id = "live-model-bar";
    modelBar.className = "live-model-bar";
    modelBar.innerHTML = `
      <strong style="font-size:12px">실시간 AI 모델 ON/OFF</strong>
      <select data-live-model-camera aria-label="모델 제어 대상 채널">
        <option value="__all__" selected>전체 채널 일괄 제어</option>
      </select>
      ${MODEL_SWITCH_DEFS.map(
        (m) => `
        <button type="button" class="pill-switch${m.wip ? " wip" : ""}" role="switch" aria-checked="false"${m.wip ? ' data-wip="true" aria-disabled="true" title="개발 작업중"' : ""} data-live-model-key="${m.key}" disabled>
          <span class="pill-switch-dot" aria-hidden="true"></span>
          <span>${m.label}</span>
        </button>`
      ).join("")}
      <span class="badge" data-live-model-status>인증 후 활성화</span>
    `;
    liveBody.insertBefore(modelBar, cameraPreviewEl);
    modelChannelSelect = modelBar.querySelector("[data-live-model-camera]");
    modelStatusBadge = modelBar.querySelector("[data-live-model-status]");
    for (const def of MODEL_SWITCH_DEFS) {
      const btn = modelBar.querySelector(`[data-live-model-key="${def.key}"]`);
      if (btn) modelButtons.set(def.key, btn);
    }
  }

  const tokenInput = bar.querySelector("[data-unified-token-input]");
  const operatorInput = bar.querySelector("[data-unified-operator-input]");
  const connectBtn = bar.querySelector("[data-unified-connect]");
  const disconnectBtn = bar.querySelector("[data-unified-disconnect]");
  const statusEl = bar.querySelector("[data-unified-status]");
  const archiveFrame = doc.getElementById("archive-frame");

  let activeToken = "";
  let refreshTimer = null;
  let alertPollTimer = null;
  let archiveSynced = false;
  let latestSummary = null;
  let latestStorageHealth = null;
  let hourlyMode = "all";
  let alertInitialized = false;
  const seenAlertIds = new Set();
  let activeAlertRecord = null;
  let unreadAlertCount = 0;
  let soundEnabled = true;

  const alertBadgeEl = alertBanner.querySelector("[data-alert-badge]");
  const alertTextEl = alertBanner.querySelector("[data-alert-text]");
  const alertMetaEl = alertBanner.querySelector("[data-alert-meta]");
  const alertOpenBtn = alertBanner.querySelector("[data-alert-open]");
  const alertDismissBtn = alertBanner.querySelector("[data-alert-dismiss]");
  const alertSoundBtn = alertBanner.querySelector("[data-alert-sound]");

  function getKnownCameraIds() {
    const ids = new Set();
    for (const cam of overviewCameras) {
      const id = cam.camera_id || cam.id;
      if (id) ids.add(String(id));
    }
    for (const id of latestSummary?.cameras || []) {
      if (id) ids.add(String(id));
    }
    return Array.from(ids);
  }

  function syncModelChannelOptions() {
    if (!modelChannelSelect) return;
    const prev = modelChannelSelect.value || "__all__";
    const opts = [doc.createElement("option")];
    opts[0].value = "__all__";
    opts[0].textContent = `전체 ${overviewCameras.length || ""}채널 일괄 제어`;
    for (const cam of overviewCameras) {
      const id = cam.camera_id || cam.id;
      if (!id) continue;
      const opt = doc.createElement("option");
      opt.value = id;
      opt.textContent = cam.name ? `${cam.name} (${id})` : id;
      opts.push(opt);
    }
    modelChannelSelect.replaceChildren(...opts);
    if (opts.some((o) => o.value === prev)) modelChannelSelect.value = prev;
  }

  function syncArchiveCameras() {
    if (!archiveFrame?.contentWindow || !win.location?.origin) return;
    const cameras = getKnownCameraIds();
    if (!cameras.length) return;
    try {
      archiveFrame.contentWindow.postMessage({ type: "set-cameras", cameras }, win.location.origin);
    } catch {
      // 동일 출처 iframe 준비 전에는 load 이벤트에서 다시 동기화한다.
    }
  }

  function jumpToArchiveRecord(recordId) {
    if (!recordId) return;
    hooks.switchTab?.("archive");
    if (activeToken && !archiveSynced) syncArchiveFrame(activeToken);
    if (archiveFrame?.contentWindow && win.location?.origin) {
      try {
        archiveFrame.contentWindow.postMessage({ type: "open-record", record_id: recordId }, win.location.origin);
      } catch {
        // iframe 로드 지연 시 무시
      }
    }
  }

  function playAlertChime(isCritical = true) {
    if (!soundEnabled) return;
    const AudioCtor = win.AudioContext || win.webkitAudioContext;
    if (typeof AudioCtor !== "function") return;
    try {
      const ctx = new AudioCtor();
      const now = ctx.currentTime;
      const freqs = isCritical ? [880, 1174] : [660, 880];
      freqs.forEach((freq, idx) => {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = "sine";
        osc.frequency.setValueAtTime(freq, now + idx * 0.16);
        gain.gain.setValueAtTime(0.08, now + idx * 0.16);
        gain.gain.exponentialRampToValueAtTime(0.0001, now + idx * 0.16 + 0.14);
        osc.connect(gain);
        gain.connect(ctx.destination);
        osc.start(now + idx * 0.16);
        osc.stop(now + idx * 0.16 + 0.15);
      });
      setTimeout(() => ctx.close?.().catch?.(() => {}), 600);
    } catch {
      // 브라우저 자동재생 정책으로 오디오 컨텍스트가 차단되어도 UI 경보는 유지한다.
    }
  }

  function renderAlertBanner() {
    if (!activeToken) {
      alertBanner.hidden = true;
      return;
    }
    alertBanner.hidden = false;
    if (activeAlertRecord) {
      const meta = ARCHIVE_EVENT_META[activeAlertRecord.event_type] || { label: activeAlertRecord.event_type, tone: "warn" };
      alertBanner.dataset.alertActive = "true";
      alertBanner.dataset.alertTone = meta.tone === "bad" ? "bad" : "warn";
      alertBadgeEl.className = `badge ${meta.tone}`;
      alertBadgeEl.textContent = unreadAlertCount > 1 ? `${meta.label} +${unreadAlertCount - 1}` : meta.label;
      alertTextEl.textContent = `[긴급 알림] ${activeAlertRecord.camera_id}에서 ${meta.label} 사건이 감지되었습니다.`;
      alertMetaEl.textContent = hooks.fmtTime ? hooks.fmtTime(activeAlertRecord.stored_at) : (activeAlertRecord.stored_at || "");
      alertOpenBtn.hidden = false;
      alertDismissBtn.hidden = false;
    } else {
      alertBanner.dataset.alertActive = "false";
      delete alertBanner.dataset.alertTone;
      const todayCrit = Number(latestSummary?.today_critical || 0);
      alertBadgeEl.className = todayCrit > 0 ? "badge warn" : "badge good";
      alertBadgeEl.textContent = todayCrit > 0 ? `오늘 위험 ${todayCrit}건` : "위험 감시 정상";
      alertTextEl.textContent = todayCrit > 0
        ? "신규 위험 경보는 모두 확인했습니다. 보관 사건 탭에서 이전 기록을 조회할 수 있습니다."
        : "실시간 낙상·안전모 미착용 위험 사건을 감시하고 있습니다.";
      alertMetaEl.textContent = latestSummary?.latest_stored_at
        ? `최근 보관 ${hooks.fmtTime ? hooks.fmtTime(latestSummary.latest_stored_at) : latestSummary.latest_stored_at}`
        : "";
      alertOpenBtn.hidden = true;
      alertDismissBtn.hidden = true;
    }
  }

  alertSoundBtn?.addEventListener("click", () => {
    soundEnabled = !soundEnabled;
    alertSoundBtn.setAttribute("aria-pressed", String(soundEnabled));
    alertSoundBtn.textContent = soundEnabled ? "알림음 켜짐" : "알림음 음소거";
  });
  alertOpenBtn?.addEventListener("click", () => {
    const targetId = activeAlertRecord?.record_id;
    activeAlertRecord = null;
    unreadAlertCount = 0;
    renderAlertBanner();
    if (targetId) jumpToArchiveRecord(targetId);
  });
  alertDismissBtn?.addEventListener("click", () => {
    activeAlertRecord = null;
    unreadAlertCount = 0;
    renderAlertBanner();
  });

  function setStatus(tone, text) {
    statusEl.className = `badge ${tone}`;
    statusEl.textContent = text;
  }

  function renderModelSwitches() {
    for (const [key, btn] of modelButtons.entries()) {
      // 개발 작업중(얼굴인식·외형분석) 모델은 항상 비활성으로 표시하고 클릭을 막는다.
      if (WIP_MODEL_KEYS.has(key)) {
        btn.setAttribute("aria-checked", "false");
        btn.setAttribute("aria-disabled", "true");
        btn.disabled = true;
        continue;
      }
      const on = Boolean(currentModelFlags[key]) && modelManaged;
      btn.setAttribute("aria-checked", on ? "true" : "false");
      btn.disabled = !activeToken || !modelManaged;
    }
  }

  async function loadLiveModelSettings() {
    if (!edgeEnabled || !activeToken || !modelChannelSelect || !modelStatusBadge) return;
    const known = getKnownCameraIds();
    const rawSelection = modelChannelSelect.value || "__all__";
    const camId = rawSelection === "__all__" ? (known[0] || "") : rawSelection;
    if (!camId) {
      modelManaged = false;
      renderModelSwitches();
      modelStatusBadge.className = "badge";
      modelStatusBadge.textContent = "연결된 카메라 없음";
      return;
    }
    modelStatusBadge.className = "badge blue";
    modelStatusBadge.textContent = "모델 상태 확인 중...";
    try {
      const resp = await fetch(`/model-api/cameras/${encodeURIComponent(camId)}/models`, {
        headers: { Authorization: `Bearer ${activeToken}` },
        cache: "no-store",
      });
      if (!resp.ok) throw new Error(String(resp.status));
      const body = await resp.json();
      if (body.managed_by === "orchestration") {
        modelManaged = false;
        renderModelSwitches();
        modelStatusBadge.className = "badge warn";
        modelStatusBadge.textContent = "현재 원본 스트림 전용 (AI 엔진 미배정 채널)";
        return;
      }
      currentModelFlags = { ...currentModelFlags, ...(body.model_settings || {}) };
      modelManaged = true;
      renderModelSwitches();
      modelStatusBadge.className = "badge good";
      modelStatusBadge.textContent = rawSelection === "__all__"
        ? `${known.length}채널 AI 탐지 활성 (클릭 시 전체 채널 즉시 ON/OFF)`
        : "실시간 AI 탐지 활성 (클릭 시 즉시 ON/OFF)";
    } catch {
      modelManaged = false;
      renderModelSwitches();
      modelStatusBadge.className = "badge bad";
      modelStatusBadge.textContent = "모델 API 연결 확인 필요";
    }
  }

  async function toggleLiveModelFlag(flagKey) {
    if (!edgeEnabled || WIP_MODEL_KEYS.has(flagKey)) return;
    if (!activeToken || !modelManaged || !modelChannelSelect || !modelStatusBadge) return;
    const known = getKnownCameraIds();
    const rawSelection = modelChannelSelect.value || "__all__";
    const targetIds = rawSelection === "__all__" ? known : [rawSelection];
    if (!targetIds.length) return;
    const nextFlags = {
      ...currentModelFlags,
      [flagKey]: !currentModelFlags[flagKey],
      use_face: false,
      use_appearance: false,
    };
    for (const btn of modelButtons.values()) btn.disabled = true;
    modelStatusBadge.className = "badge blue";
    modelStatusBadge.textContent = "모델 설정 반영 중...";
    try {
      const results = await Promise.all(
        targetIds.map(async (camId) => {
          const resp = await fetch(`/model-api/cameras/${encodeURIComponent(camId)}/models`, {
            method: "POST",
            headers: {
              Authorization: `Bearer ${activeToken}`,
              "Content-Type": "application/json",
            },
            body: JSON.stringify(nextFlags),
          });
          if (!resp.ok) throw new Error(String(resp.status));
          return resp.json();
        })
      );
      const firstBody = results[0] || {};
      currentModelFlags = { ...nextFlags, ...(firstBody.model_settings || {}) };
      renderModelSwitches();
      if (results.some((r) => r && r.pipeline_restarting)) {
        modelStatusBadge.className = "badge warn";
        modelStatusBadge.textContent = "새 모델 활성화로 파이프라인 재시작 중 (~25초)";
      } else {
        modelStatusBadge.className = "badge good";
        modelStatusBadge.textContent = targetIds.length > 1
          ? "전체 4채널 라이브 화면에 즉시 반영됨"
          : "라이브 화면에 즉시 반영됨";
      }
    } catch {
      renderModelSwitches();
      modelStatusBadge.className = "badge bad";
      modelStatusBadge.textContent = "모델 설정 변경 실패";
    }
  }

  // 2-b. 개요 탭 연결 카메라 현황(읽기 전용 요약) + 좌측 4채널별 실시간 이벤트 스택 + 전용 설정 탭
  const overviewCamGrid = doc.getElementById("overview-cameras-grid");
  const overviewCamCount = doc.getElementById("overview-cameras-count");
  const settingsHardwareGrid = doc.getElementById("settings-hardware-grid");
  const settingsMinipcGrid = doc.getElementById("settings-minipc-grid");
  const settingsJetsonGrid = doc.getElementById("settings-jetson-grid");
  const settingsCamGrid = doc.getElementById("settings-cameras-grid");
  const settingsRefreshBtn = doc.getElementById("settings-refresh-btn");
  // 설정 탭 세부 항목(미니PC · Jetson · CCTV)을 독립된 하위 창으로 전환한다.
  const settingsSubBtns = Array.from(doc.querySelectorAll?.("[data-settings-tab]") || []);
  const settingsPanes = Array.from(doc.querySelectorAll?.("[data-settings-panel]") || []);
  function setSettingsPane(paneId) {
    for (const btn of settingsSubBtns) {
      btn.setAttribute("aria-selected", btn.dataset.settingsTab === paneId ? "true" : "false");
    }
    for (const pane of settingsPanes) {
      pane.classList?.toggle?.("active", pane.dataset.settingsPanel === paneId);
    }
  }
  for (const btn of settingsSubBtns) {
    btn.addEventListener("click", () => setSettingsPane(btn.dataset.settingsTab));
  }
  let overviewCameras = [];
  let hardwareSpecs = {};
  let cameraModelMap = new Map();
  let cameraOnlineMap = new Map();


  // 노드 실측 보고가 갱신될 때마다 카메라별 ON/OFF 상태를 개요 카드에 반영하고,
  // 4폴 현장 카메라(a-1~d-4 등)가 동적으로 연결된 경우에도 자동으로 목록에 병합한다.
  function mergeDiscoveredCameras(extraIds) {
    if (!Array.isArray(extraIds) || !extraIds.length) return false;
    const known = new Set(overviewCameras.map((c) => String(c.camera_id || c.id || "")));
    let added = false;
    for (const rawId of extraIds) {
      const cid = String(rawId || "").trim();
      if (!cid || known.has(cid)) continue;
      known.add(cid);
      overviewCameras.push({
        camera_id: cid,
        name: cid,
        location: "",
        ip_label: "",
        resolution: "",
        target_fps: null,
        note: "",
      });
      added = true;
    }
    if (added) {
      overviewCameras.sort((a, b) => String(a.camera_id || a.id || "").localeCompare(String(b.camera_id || b.id || "")));
      syncModelChannelOptions();
      syncArchiveCameras();
    }
    return added;
  }

  win.__cctvOnNodeUpdate = (data) => {
    const nextMap = new Map();
    const discovered = [];
    // 여러 노드 중 한 노드라도 정상 running으로 보고하면 ON으로 유지해, 비배정 피어의 stopped가 덮어쓰지 못하게 한다.
    for (const node of data?.nodes || []) {
      const nodeOnline = node.freshness === "online" && node.simulation === false;
      for (const cam of node.cameras || []) {
        if (!cam?.camera_id) continue;
        discovered.push(cam.camera_id);
        const isRunning = nodeOnline && cam.freshness === "online" && cam.reported_status === "running";
        if (isRunning) {
          nextMap.set(cam.camera_id, true);
        } else if (!nextMap.has(cam.camera_id)) {
          nextMap.set(cam.camera_id, false);
        }
      }
    }
    for (const owner of data?.ownerships || []) {
      if (!owner?.camera_id) continue;
      discovered.push(owner.camera_id);
      if (owner.status === "confirmed" && owner.executing_node) {
        nextMap.set(owner.camera_id, true);
      } else if (!nextMap.has(owner.camera_id)) {
        nextMap.set(owner.camera_id, false);
      }
    }
    mergeDiscoveredCameras(discovered);
    cameraOnlineMap = nextMap;
    renderOverviewCameras();
  };

  function renderOverviewCameras() {
    if (!overviewCamGrid) return;
    const onlineCount = overviewCameras.filter((cam) => {
      const cid = cam.camera_id || cam.id || "";
      return cameraOnlineMap.has(cid) ? cameraOnlineMap.get(cid) : Boolean(activeToken);
    }).length;
    if (overviewCamCount) {
      overviewCamCount.textContent = overviewCameras.length ? `ON ${onlineCount} / ${overviewCameras.length}대` : "-";
      overviewCamCount.className = overviewCameras.length && onlineCount > 0 ? "badge good" : "badge";
    }
    overviewCamGrid.replaceChildren?.();
    if (!overviewCameras.length) {
      const empty = doc.createElement("div");
      empty.className = "muted";
      empty.textContent = activeToken ? "표시할 카메라가 없습니다." : "연결 후 전체 카메라 목록과 상세 위치를 표시합니다.";
      overviewCamGrid.append?.(empty);
      return;
    }
    for (const cam of overviewCameras) {
      const camId = cam.camera_id || cam.id || "";
      const isOn = cameraOnlineMap.has(camId) ? cameraOnlineMap.get(camId) : Boolean(activeToken);
      const card = doc.createElement("div");
      card.className = "overview-cam-card";

      const head = doc.createElement("div");
      head.className = "overview-cam-head";
      const titleBox = doc.createElement("div");
      const nameEl = doc.createElement("strong");
      nameEl.className = "camera-title-name";
      nameEl.textContent = cam.name || camId;
      const locEl = doc.createElement("span");
      locEl.className = "camera-title-location";
      locEl.textContent = cam.location || "상세 위치 미설정";
      titleBox.append(nameEl, locEl);

      card.dataset.flowCamera = String(camId);
      const badge = doc.createElement("span");
      badge.className = isOn ? "badge good" : "badge bad";
      badge.textContent = isOn ? "ON" : "OFF";
      head.append(titleBox, badge);

      card.append(head);
      overviewCamGrid.append?.(card);
    }
    hooks.renderCameraInflows?.();
  }

  // 전용 설정 탭: 카메라별 이름(16px)·상세위치(12px)·제원값(IP/해상도/FPS/메모) 및 개별 AI 모델 스위치 관리
  function renderSettingsCameras() {
    if (!settingsCamGrid) return;
    settingsCamGrid.replaceChildren?.();
    if (!overviewCameras.length) {
      const empty = doc.createElement("div");
      empty.className = "muted";
      empty.textContent = activeToken ? "설정할 카메라가 없습니다." : "연결 후 카메라 제원 및 설정 항목을 표시합니다.";
      settingsCamGrid.append?.(empty);
      return;
    }

    for (const cam of overviewCameras) {
      const camId = cam.camera_id || cam.id || "";
      const defaults = DEFAULT_CAMERA_SPEC;
      const card = doc.createElement("div");
      card.className = "settings-cam-card";
      card.dataset.settingsCamera = camId;

      const head = doc.createElement("div");
      head.className = "settings-cam-head";
      const titleBox = doc.createElement("div");
      const namePreview = doc.createElement("strong");
      namePreview.className = "camera-title-name";
      namePreview.textContent = cam.name || camId;
      const locPreview = doc.createElement("span");
      locPreview.className = "camera-title-location";
      locPreview.textContent = cam.location || "상세 위치 미설정 (예: 야탑교 1번 스마트폴)";
      titleBox.append(namePreview, locPreview);
      const idBadge = doc.createElement("span");
      idBadge.className = "badge good";
      idBadge.textContent = camId;
      head.append(titleBox, idBadge);

      const form = doc.createElement("form");
      form.className = "settings-spec-grid";

      const mkField = (labelText, inputEl, full = false) => {
        const wrap = doc.createElement("div");
        wrap.className = full ? "field full" : "field";
        const lbl = doc.createElement("label");
        lbl.textContent = labelText;
        wrap.append(lbl, inputEl);
        return wrap;
      };

      const nameInput = doc.createElement("input");
      nameInput.type = "text";
      nameInput.maxLength = 64;
      nameInput.value = cam.name || "";
      nameInput.placeholder = "예: 1번 폴 정문 카메라";

      const locInput = doc.createElement("input");
      locInput.type = "text";
      locInput.maxLength = 96;
      locInput.value = cam.location || "";
      locInput.placeholder = "예: 현장 1번 스마트폴";

      const ipInput = doc.createElement("input");
      ipInput.type = "text";
      ipInput.maxLength = 64;
      ipInput.value = cam.ip_label || defaults.ip_label;
      ipInput.placeholder = "예: 카메라 IP 또는 RTSP 주소";

      const resSelect = doc.createElement("select");
      for (const optVal of ["", "1280x720", "1920x1080", "2560x1440", "3840x2160", "640x480"]) {
        const opt = doc.createElement("option");
        opt.value = optVal;
        opt.textContent = optVal || "자동 (카메라 원본)";
        if ((cam.resolution || "") === optVal) opt.selected = true;
        resSelect.append(opt);
      }

      const fpsInput = doc.createElement("input");
      fpsInput.type = "number";
      fpsInput.min = "1";
      fpsInput.max = "60";
      fpsInput.placeholder = "자동";
      fpsInput.value = cam.target_fps ? String(cam.target_fps) : "";

      const noteInput = doc.createElement("input");
      noteInput.type = "text";
      noteInput.maxLength = 120;
      noteInput.value = cam.note || "";
      noteInput.placeholder = "설치 각도·조명·현장 메모 (선택)";

      const foot = doc.createElement("div");
      foot.className = "settings-card-foot field full";
      const saveStatus = doc.createElement("span");
      saveStatus.className = "badge";
      saveStatus.textContent = "저장 대기";
      const saveBtn = doc.createElement("button");
      saveBtn.type = "submit";
      saveBtn.className = "primary";
      saveBtn.textContent = "제원·위치 저장";
      foot.append(saveStatus, saveBtn);

      form.append(
        mkField("카메라 이름 (16px)", nameInput),
        mkField("상세 위치 (12px)", locInput),
        mkField("카메라 IP / 스트림", ipInput),
        mkField("해상도", resSelect),
        mkField("목표 FPS", fpsInput),
        mkField("설치 메모", noteInput),
        foot,
      );

      form.addEventListener("submit", async (ev) => {
        ev.preventDefault();
        if (!activeToken) return;
        const payload = {
          camera_id: camId,
          name: nameInput.value.trim() || cam.name || camId,
          location: locInput.value.trim(),
          ip_label: ipInput.value.trim(),
          resolution: resSelect.value,
          target_fps: fpsInput.value.trim() ? Math.max(1, Math.min(60, Number(fpsInput.value) || 25)) : null,
          note: noteInput.value.trim(),
        };
        saveBtn.disabled = true;
        saveStatus.className = "badge blue";
        saveStatus.textContent = "저장 중...";
        try {
          const resp = await fetch("/api/v1/live/camera-locations", {
            method: "POST",
            headers: {
              Authorization: `Bearer ${activeToken}`,
              "Content-Type": "application/json",
            },
            body: JSON.stringify(payload),
          });
          if (!resp.ok) throw new Error(String(resp.status));
          Object.assign(cam, payload);
          namePreview.textContent = payload.name;
          locPreview.textContent = payload.location || "상세 위치 미설정 (예: 야탑교 1번 스마트폴)";
          saveStatus.className = "badge good";
          saveStatus.textContent = "저장 완료";
          renderOverviewCameras();
          win.__cctvLiveController?.updateCameraLocation?.(camId, payload.name, payload.location);
        } catch {
          saveStatus.className = "badge bad";
          saveStatus.textContent = "저장 실패";
        } finally {
          saveBtn.disabled = false;
        }
      });

      // 엣지 게이트웨이 활성 시에만 채널별 개별 AI 모델 ON/OFF 스위치를 노출한다.
      if (edgeEnabled) {
        const modelRow = doc.createElement("div");
        modelRow.className = "settings-model-row";
        const flags = cameraModelMap.get(camId) || { ...currentModelFlags };
        for (const def of MODEL_SWITCH_DEFS) {
          const btn = doc.createElement("button");
          btn.type = "button";
          btn.className = `pill-switch${def.wip ? " wip" : ""}`;
          btn.setAttribute("role", "switch");
          const checked = !def.wip && Boolean(flags[def.key]);
          btn.setAttribute("aria-checked", checked ? "true" : "false");
          if (def.wip) {
            btn.setAttribute("aria-disabled", "true");
            btn.disabled = true;
            btn.title = "개발 작업중";
          } else {
            btn.disabled = !activeToken;
            btn.addEventListener("click", async () => {
              if (!activeToken) return;
              const cur = cameraModelMap.get(camId) || { ...currentModelFlags };
              const next = { ...cur, [def.key]: !cur[def.key], use_face: false, use_appearance: false };
              btn.disabled = true;
              try {
                const resp = await fetch(`/model-api/cameras/${encodeURIComponent(camId)}/models`, {
                  method: "POST",
                  headers: { Authorization: `Bearer ${activeToken}`, "Content-Type": "application/json" },
                  body: JSON.stringify(next),
                });
                if (!resp.ok) throw new Error(String(resp.status));
                const body = await resp.json();
                const updated = { ...next, ...(body.model_settings || {}) };
                cameraModelMap.set(camId, updated);
                btn.setAttribute("aria-checked", updated[def.key] ? "true" : "false");
                saveStatus.className = "badge good";
                saveStatus.textContent = `${def.label} ${updated[def.key] ? "ON" : "OFF"} 반영`;
                loadLiveModelSettings();
              } catch {
                saveStatus.className = "badge bad";
                saveStatus.textContent = "모델 변경 실패";
              } finally {
                btn.disabled = false;
              }
            });
          }
          const dot = doc.createElement("span");
          dot.className = "pill-switch-dot";
          dot.setAttribute("aria-hidden", "true");
          const labelSpan = doc.createElement("span");
          labelSpan.textContent = def.label;
          btn.append(dot, labelSpan);
          modelRow.append(btn);
        }
        card.append(head, form, modelRow);
      } else {
        card.append(head, form);
      }
      settingsCamGrid.append?.(card);
    }
  }

  async function loadOverviewCameras() {
    if (!activeToken) return;
    try {
      const resp = await fetch("/api/v1/live/cameras", {
        headers: { Authorization: `Bearer ${activeToken}` },
        cache: "no-store",
      });
      if (resp.ok) {
        const body = await resp.json();
        overviewCameras = Array.isArray(body.cameras) ? body.cameras : [];
      } else {
        overviewCameras = [];
      }
    } catch {
      overviewCameras = [];
    }
    syncModelChannelOptions();
    syncArchiveCameras();
    renderOverviewCameras();
  }

  // 연결 장비(미니PC · Jetson A~D) 제원 설정 카드를 세부 분류별(미니PC / Jetson) 그리드에 분리 렌더링한다.
  function renderSettingsHardware() {
    const grids = [settingsMinipcGrid, settingsJetsonGrid, settingsHardwareGrid].filter(Boolean);
    if (!grids.length) return;
    for (const g of grids) g.replaceChildren?.();
    if (!activeToken) {
      for (const g of grids) {
        const empty = doc.createElement("div");
        empty.className = "muted";
        empty.textContent = "연결 후 장비 제원 항목을 표시합니다.";
        g.append?.(empty);
      }
      return;
    }
    for (const def of DEFAULT_HARDWARE_DEVICES) {
      const targetGrid =
        def.device_type === "MiniPC"
          ? settingsMinipcGrid || settingsHardwareGrid
          : settingsJetsonGrid || settingsHardwareGrid;
      if (!targetGrid) continue;
      const saved = hardwareSpecs[def.device_id] || {};
      const item = { ...def, ...Object.fromEntries(Object.entries(saved).filter(([, v]) => v !== "")) };
      const card = doc.createElement("div");
      card.className = "settings-cam-card";
      card.dataset.settingsDevice = item.device_id;

      const head = doc.createElement("div");
      head.className = "settings-cam-head";
      const titleBox = doc.createElement("div");
      const namePreview = doc.createElement("strong");
      namePreview.className = "camera-title-name";
      namePreview.textContent = item.name || item.device_id;
      const locPreview = doc.createElement("span");
      locPreview.className = "camera-title-location";
      locPreview.textContent = [item.device_type, item.location || "설치 위치 미설정"].filter(Boolean).join(" · ");
      titleBox.append(namePreview, locPreview);
      const idBadge = doc.createElement("span");
      idBadge.className = item.device_type === "MiniPC" ? "badge blue" : "badge good";
      idBadge.textContent = item.device_type === "Jetson" ? item.device_id.toUpperCase() : item.device_id;
      head.append(titleBox, idBadge);

      const form = doc.createElement("form");
      form.className = "settings-spec-grid";
      const mkField = (labelText, inputEl, full = false) => {
        const wrap = doc.createElement("div");
        wrap.className = full ? "field full" : "field";
        const lbl = doc.createElement("label");
        lbl.textContent = labelText;
        wrap.append(lbl, inputEl);
        return wrap;
      };
      const mkInput = (val, maxLen, placeholder) => {
        const el = doc.createElement("input");
        el.type = "text";
        el.maxLength = maxLen;
        el.value = val || "";
        el.placeholder = placeholder;
        return el;
      };

      const nameInput = mkInput(item.name, 64, "장비 이름");
      const modelInput = mkInput(item.model, 64, "예: Jetson Orin AGX 64GB");
      const ipInput = mkInput(item.ip, 64, "예: 192.168.88.147");
      const cpuRamInput = mkInput(item.cpu_ram, 64, "예: 12-Core ARM / 64GB");
      const storageInput = mkInput(item.storage, 64, "예: NVMe 1TB");
      const locInput = mkInput(item.location, 96, "예: 현장 함체 A");
      const noteInput = mkInput(item.note, 128, "담당 역할·운영 메모");

      const foot = doc.createElement("div");
      foot.className = "settings-card-foot field full";
      const saveStatus = doc.createElement("span");
      saveStatus.className = "badge";
      saveStatus.textContent = "저장 대기";
      const saveBtn = doc.createElement("button");
      saveBtn.type = "submit";
      saveBtn.className = "primary";
      saveBtn.textContent = "장비 제원 저장";
      foot.append(saveStatus, saveBtn);

      form.append(
        mkField("장비 이름", nameInput),
        mkField("모델명", modelInput),
        mkField("IP 주소", ipInput),
        mkField("CPU / 메모리", cpuRamInput),
        mkField("저장소", storageInput),
        mkField("설치 위치", locInput),
        mkField("운영 메모", noteInput, true),
        foot,
      );

      form.addEventListener("submit", async (ev) => {
        ev.preventDefault();
        if (!activeToken) return;
        const payload = {
          device_id: item.device_id,
          device_type: item.device_type,
          name: nameInput.value.trim() || def.name,
          model: modelInput.value.trim(),
          ip: ipInput.value.trim(),
          cpu_ram: cpuRamInput.value.trim(),
          storage: storageInput.value.trim(),
          location: locInput.value.trim(),
          note: noteInput.value.trim(),
        };
        saveBtn.disabled = true;
        saveStatus.className = "badge blue";
        saveStatus.textContent = "저장 중...";
        try {
          const resp = await fetch("/api/v1/system/hardware-specs", {
            method: "POST",
            headers: { Authorization: `Bearer ${activeToken}`, "Content-Type": "application/json" },
            body: JSON.stringify(payload),
          });
          if (!resp.ok) throw new Error(String(resp.status));
          hardwareSpecs[item.device_id] = payload;
          namePreview.textContent = payload.name;
          locPreview.textContent = [payload.device_type, payload.location || "설치 위치 미설정"].filter(Boolean).join(" · ");
          saveStatus.className = "badge good";
          saveStatus.textContent = "저장 완료";
        } catch {
          saveStatus.className = "badge bad";
          saveStatus.textContent = "저장 실패";
        } finally {
          saveBtn.disabled = false;
        }
      });

      card.append(head, form);
      targetGrid.append?.(card);
    }
  }

  async function loadSettingsHardware() {
    if (!activeToken || (!settingsMinipcGrid && !settingsJetsonGrid && !settingsHardwareGrid)) return;
    try {
      const resp = await fetch("/api/v1/system/hardware-specs", {
        headers: { Authorization: `Bearer ${activeToken}` },
        cache: "no-store",
      });
      if (resp.ok) {
        const body = await resp.json();
        hardwareSpecs = body && typeof body.devices === "object" && body.devices ? body.devices : {};
      }
    } catch {
      // 저장된 제원이 아직 없거나 일시 오류면 기본 장비 목록을 표시한다.
    }
    renderSettingsHardware();
  }

  function formatGiB(bytes) {
    if (!Number.isFinite(bytes) || bytes < 0) return "-";
    return (bytes / (1024 ** 3)).toFixed(1) + " GiB";
  }

  function niceAxisMax(peak) {
    if (!Number.isFinite(peak) || peak <= 4) return 4;
    const exp = 10 ** Math.floor(Math.log10(peak));
    const norm = peak / exp;
    const step = norm <= 1.2 ? 1.2 : norm <= 2 ? 2 : norm <= 3 ? 3 : norm <= 4 ? 4 : norm <= 5 ? 5 : norm <= 6 ? 6 : norm <= 8 ? 8 : 10;
    return Math.max(4, Math.ceil(step * exp));
  }

  function fmtCompactNum(n) {
    const val = Number(n || 0);
    if (val >= 1000) {
      const k = (val / 1000).toFixed(1).replace(/\.0$/, "");
      return `${k}k`;
    }
    return String(val);
  }

  function fmtSharePct(count, total) {
    if (!total || !count) return "0%";
    const ratio = (count / total) * 100;
    if (ratio < 0.1) return "<0.1%";
    return ratio < 1 ? `${ratio.toFixed(1)}%` : `${Math.round(ratio)}%`;
  }

  function svgEl(tag, attrs = {}) {
    const el = typeof doc.createElementNS === "function"
      ? doc.createElementNS("http://www.w3.org/2000/svg", tag)
      : doc.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      el.setAttribute(k, String(v));
    }
    return el;
  }

  // 오늘(KST) 시간대별 위험(낙상)·경고(안전모 미착용)·일반 통계를 스택 막대 차트와 요약 칩으로 렌더링한다.
  function renderHourlySeverityChart(summary) {
    const flowEl = doc.getElementById("event-flow");
    if (!flowEl || !summary || !Array.isArray(summary.hourly_today)) return false;

    const head = flowEl.parentElement?.querySelector?.(".chart-head");
    if (head) {
      const h3 = head.querySelector("h3");
      const sub = head.querySelector("small");
      if (h3) h3.textContent = "시간별 위험단계 통계";
      if (sub) sub.textContent = `${summary.today_kst || "오늘"} · 위험(낙상) · 경고(미착용) · 일반 (한국 시각)`;
    }

    const buckets = summary.hourly_today.map((b) => ({
      hour: String(b.hour ?? "00").padStart(2, "0"),
      critical: Math.max(0, Number(b.critical || 0)),
      warning: Math.max(0, Number(b.warning || 0)),
      normal: Math.max(0, Number(b.normal || 0)),
      total: Math.max(0, Number(b.total || 0)),
    }));
    const todayTotal = Number(summary.today_total ?? buckets.reduce((a, b) => a + b.total, 0));
    const todayFall = Number(summary.today_fall ?? buckets.reduce((a, b) => a + b.critical, 0));
    const todayWarn = Number(summary.today_warning ?? buckets.reduce((a, b) => a + b.warning, 0));
    const todayNormal = Number(summary.today_normal ?? Math.max(0, todayTotal - todayFall - todayWarn));

    const wrap = doc.createElement("div");
    wrap.className = "hourly-analytics";

    // 상단: 오늘 누적 위험단계 요약 칩 + 보기 전환(전체 누적 / 위험·경고만)
    const toolbar = doc.createElement("div");
    toolbar.className = "hourly-toolbar";
    const chips = doc.createElement("div");
    chips.className = "hourly-chips";
    const addChip = (label, count, color, extraClass = "", showPct = false) => {
      const chip = doc.createElement("span");
      chip.className = `hourly-chip ${extraClass}`.trim();
      if (color) {
        const dot = doc.createElement("i");
        dot.style.background = color;
        chip.append(dot);
      }
      const lbl = doc.createElement("span");
      lbl.textContent = label;
      const num = doc.createElement("strong");
      const pctText = showPct && todayTotal > 0 ? ` (${fmtSharePct(count, todayTotal)})` : "";
      num.textContent = `${count.toLocaleString("ko-KR")}건${pctText}`;
      chip.append(lbl, num);
      chips.append(chip);
    };
    addChip("오늘 전체", todayTotal, "", "");
    addChip("위험·낙상", todayFall, "#c93b4b", todayFall > 0 ? "chip-bad" : "", todayFall > 0);
    addChip("경고·미착용", todayWarn, "#d98a1c", todayWarn > 0 ? "chip-warn" : "", todayWarn > 0);
    addChip("일반", todayNormal, "#3670c7", "");

    const modeGroup = doc.createElement("div");
    modeGroup.className = "hourly-mode-group";
    modeGroup.setAttribute("role", "group");
    modeGroup.setAttribute("aria-label", "시간별 차트 보기 기준");
    for (const [modeKey, modeLabel] of [["all", "전체 누적"], ["alerts", "위험·경고만"]]) {
      const btn = doc.createElement("button");
      btn.type = "button";
      btn.dataset.hourlyMode = modeKey;
      btn.setAttribute("aria-pressed", String(hourlyMode === modeKey));
      btn.textContent = modeLabel;
      btn.addEventListener("click", () => {
        if (hourlyMode === modeKey) return;
        hourlyMode = modeKey;
        renderHourlySeverityChart(latestSummary);
      });
      modeGroup.append(btn);
    }
    toolbar.append(chips, modeGroup);
    wrap.append(toolbar);

    // 본문: SVG 스택 막대 그래프
    const alertsOnly = hourlyMode === "alerts";
    const seriesVals = buckets.map((b) => (alertsOnly ? b.critical + b.warning : b.total));
    const peakVal = Math.max(...seriesVals, 0);
    const yMax = niceAxisMax(peakVal);
    const leftPad = 40;
    const rightEdge = 528;
    const topY = 16;
    const baseY = 132;
    const plotH = baseY - topY;
    const plotW = rightEdge - leftPad;

    const svg = svgEl("svg", {
      class: "hourly-svg",
      viewBox: "0 0 540 162",
      role: "img",
      "aria-label": alertsOnly ? "오늘 시간대별 위험 및 경고 사건 추이" : "오늘 시간대별 전체 및 위험단계 사건 추이",
    });

    // Y축 눈금선(상/중/하)
    for (const [ratio, labelVal] of [[0, 0], [0.5, Math.round(yMax / 2)], [1, yMax]]) {
      const y = baseY - ratio * plotH;
      svg.append(svgEl("line", {
        x1: leftPad, y1: y.toFixed(1), x2: rightEdge, y2: y.toFixed(1),
        stroke: ratio === 0 ? "#cbd6e2" : "#e6ecf4",
        "stroke-width": ratio === 0 ? "1.2" : "1",
      }));
      const txt = svgEl("text", {
        x: leftPad - 6, y: (y + 3.5).toFixed(1),
        "text-anchor": "end", fill: "#607185", "font-size": "10",
      });
      txt.textContent = fmtCompactNum(labelVal);
      svg.append(txt);
    }

    const n = Math.max(buckets.length, 1);
    const slotW = plotW / n;
    const barW = Math.max(8, Math.min(28, slotW * 0.62));
    const tickStep = n <= 12 ? 1 : n <= 18 ? 2 : 3;

    let peakAll = null;
    let peakAlert = null;
    for (const b of buckets) {
      if (b.total > 0 && (!peakAll || b.total > peakAll.total)) peakAll = b;
      const alertSum = b.critical + b.warning;
      if (alertSum > 0 && (!peakAlert || alertSum > (peakAlert.critical + peakAlert.warning))) peakAlert = b;
    }

    buckets.forEach((b, idx) => {
      const cx = leftPad + (idx + 0.5) * slotW;
      const bx = cx - barW / 2;
      const g = svgEl("g", { class: "hourly-bar" });
      const title = svgEl("title");
      title.textContent = `${b.hour}시 · 전체 ${b.total.toLocaleString("ko-KR")}건 (위험·낙상 ${b.critical.toLocaleString("ko-KR")}건 / 경고·미착용 ${b.warning.toLocaleString("ko-KR")}건 / 일반 ${b.normal.toLocaleString("ko-KR")}건)`;
      g.append(title);

      // hover 영역을 컬럼 전체로 넓혀 0건/소량 막대에서도 툴팁을 쉽게 읽게 한다.
      g.append(svgEl("rect", {
        x: (leftPad + idx * slotW).toFixed(1),
        y: topY,
        width: slotW.toFixed(1),
        height: plotH,
        fill: "transparent",
      }));

      const val = alertsOnly ? (b.critical + b.warning) : b.total;
      if (val > 0) {
        const rawTotalH = Math.min(plotH, (val / yMax) * plotH);
        // 전체 보기에서 일반 건수가 많아도 위험·경고가 발생한 시간대는 최소 3px 이상 뚜렷하게 표시한다.
        let hCrit = b.critical > 0 ? Math.max(3, (b.critical / yMax) * plotH) : 0;
        let hWarn = b.warning > 0 ? Math.max(3, (b.warning / yMax) * plotH) : 0;
        let hNorm = !alertsOnly && b.normal > 0 ? Math.max(2, rawTotalH - hCrit - hWarn) : 0;
        const sumH = hCrit + hWarn + hNorm;
        if (sumH > plotH) {
          const scale = plotH / sumH;
          hCrit *= scale;
          hWarn *= scale;
          hNorm *= scale;
        }
        let curY = baseY;
        const segs = alertsOnly
          ? [[hWarn, "#d98a1c"], [hCrit, "#c93b4b"]]
          : [[hNorm, "#3670c7"], [hWarn, "#d98a1c"], [hCrit, "#c93b4b"]];
        const activeSegs = segs.filter(([h]) => h > 0);
        activeSegs.forEach(([h, fill], sIdx) => {
          curY -= h;
          const isTop = sIdx === activeSegs.length - 1;
          g.append(svgEl("rect", {
            x: bx.toFixed(1),
            y: curY.toFixed(1),
            width: barW.toFixed(1),
            height: Math.max(1, h).toFixed(1),
            fill,
            rx: isTop ? "2" : "0",
          }));
        });

        const isPeak = alertsOnly ? (peakAlert && b.hour === peakAlert.hour) : (peakAll && b.hour === peakAll.hour);
        if ((alertsOnly && n <= 14) || isPeak) {
          const lbl = svgEl("text", {
            x: cx.toFixed(1),
            y: Math.max(11, curY - 4).toFixed(1),
            "text-anchor": "middle",
            fill: isPeak && alertsOnly ? "#c93b4b" : "#3a4a5e",
            "font-size": "9.5",
            "font-weight": isPeak ? "700" : "500",
          });
          lbl.textContent = fmtCompactNum(val);
          g.append(lbl);
        }
      }

      if (idx % tickStep === 0 || idx === buckets.length - 1) {
        const xTxt = svgEl("text", {
          x: cx.toFixed(1),
          y: "150",
          "text-anchor": "middle",
          fill: "#607185",
          "font-size": "10",
        });
        xTxt.textContent = `${b.hour}시`;
        g.append(xTxt);
      }
      svg.append(g);
    });

    if (peakVal === 0) {
      const emptyTxt = svgEl("text", {
        x: String(leftPad + plotW / 2),
        y: String(topY + plotH / 2 + 4),
        "text-anchor": "middle",
        fill: "#607185",
        "font-size": "12",
      });
      emptyTxt.textContent = alertsOnly
        ? "오늘 시간대별 위험(낙상)·경고(미착용) 사건이 없습니다."
        : "오늘 보관된 시간대별 사건이 없습니다.";
      svg.append(emptyTxt);
    }

    wrap.append(svg);

    // 하단: 범례 + 피크 시간대 요약
    const footer = doc.createElement("div");
    footer.className = "hourly-footer";
    const legend = doc.createElement("div");
    legend.className = "hourly-legend";
    const legendItems = alertsOnly
      ? [["#c93b4b", "위험(낙상)"], ["#d98a1c", "경고(안전모 미착용)"]]
      : [["#c93b4b", "위험(낙상)"], ["#d98a1c", "경고(미착용)"], ["#3670c7", "일반(착용·사람)"]];
    for (const [color, text] of legendItems) {
      const item = doc.createElement("span");
      const box = doc.createElement("i");
      box.style.background = color;
      item.append(box, text);
      legend.append(item);
    }
    const peakNote = doc.createElement("span");
    const peakParts = [];
    if (peakAll) peakParts.push(`최다 유입 ${peakAll.hour}시 (${peakAll.total.toLocaleString("ko-KR")}건)`);
    if (peakAlert) {
      peakParts.push(`위험·경고 최다 ${peakAlert.hour}시 (${(peakAlert.critical + peakAlert.warning).toLocaleString("ko-KR")}건)`);
    } else {
      peakParts.push("오늘 위험·경고 없음");
    }
    peakNote.textContent = peakParts.join(" · ");
    footer.append(legend, peakNote);
    wrap.append(footer);

    flowEl.replaceChildren(wrap);
    return true;
  }

  // 개요 탭 상단 누적 KPI·유형별 도넛·시간별 위험단계 차트를 모두 오늘(KST) 미니PC 보관 집계 기준으로 통일한다.
  function renderOverviewTodayAnalytics(summary) {
    if (!summary || !Array.isArray(summary.hourly_today)) return false;

    const todayTotal = Number(summary.today_total || 0);
    const todayFall = Number(summary.today_fall ?? (summary.today_by_type?.fall_detected || 0));
    const todayWarn = Number(summary.today_warning ?? (summary.today_by_type?.head || 0));

    // 상단 KPI #2를 오늘(KST) 누적 보관 건수와 위험/경고 요약으로 일치시킨다.
    const statEvents = doc.getElementById("stat-events");
    if (statEvents) {
      statEvents.textContent = `${todayTotal.toLocaleString("ko-KR")}건`;
      const statCard = statEvents.closest?.(".stat") || statEvents.parentElement?.parentElement;
      const statLabel = statCard?.querySelector?.(".stat-label");
      const statSub = statCard?.querySelector?.(".stat-sub");
      if (statLabel) statLabel.textContent = "오늘 누적 사건";
      if (statSub) {
        statSub.textContent = `위험·낙상 ${todayFall.toLocaleString("ko-KR")}건 · 경고·미착용 ${todayWarn.toLocaleString("ko-KR")}건`;
      }
    }

    const chartScope = doc.getElementById("chart-scope");
    if (chartScope) {
      const indexed = Number(summary.total_indexed_events || 0);
      chartScope.textContent = `${summary.today_kst || "오늘"} (한국 시각) 미니PC 오늘 전체 집계 · 누적 색인 ${indexed.toLocaleString("ko-KR")}건`;
    }

    // 왼쪽 '유형별 분포' 도넛 차트와 부제 라벨도 오늘(KST) 전체 기준으로 통일한다.
    const mixEl = doc.getElementById("event-mix");
    const mixCount = doc.getElementById("mix-count");
    const mixLegend = doc.getElementById("mix-legend");
    if (mixEl) {
      const mixCard = mixEl.closest?.("article") || mixEl.parentElement?.parentElement;
      const mixSubHead = mixCard?.querySelector?.(".chart-head small");
      if (mixSubHead) mixSubHead.textContent = "오늘 전체 · 한국 시각";
      const mixCenterSub = mixEl.querySelector?.("small");
      if (mixCenterSub) mixCenterSub.textContent = "오늘 전체 사건";
    }
    const byType = summary.today_by_type || {};
    const entries = Object.entries(byType).filter(([, n]) => n > 0).sort((a, b) => b[1] - a[1]);
    const total = entries.reduce((acc, [, n]) => acc + n, 0);
    if (mixCount) mixCount.textContent = total.toLocaleString("ko-KR");
    if (mixEl) {
      if (!total) {
        mixEl.style.background = "#e6ecf4";
      } else {
        let cursor = 0;
        const stops = entries.map(([kind, count]) => {
          const color = ARCHIVE_EVENT_META[kind]?.color || "#6c87a4";
          const start = cursor;
          cursor += (count / total) * 360;
          return `${color} ${start.toFixed(1)}deg ${cursor.toFixed(1)}deg`;
        });
        mixEl.style.background = `conic-gradient(${stops.join(", ")})`;
      }
    }
    if (mixLegend) {
      mixLegend.replaceChildren();
      if (!entries.length) {
        const li = doc.createElement("li");
        li.className = "chart-empty";
        li.textContent = "오늘 보관된 사건이 없습니다.";
        mixLegend.append(li);
      } else {
        for (const [kind, count] of entries) {
          const li = doc.createElement("li");
          const dot = doc.createElement("i");
          dot.style.background = ARCHIVE_EVENT_META[kind]?.color || "#6c87a4";
          const name = doc.createElement("span");
          name.textContent = ARCHIVE_EVENT_META[kind]?.label || kind;
          const num = doc.createElement("strong");
          num.textContent = `${Number(count).toLocaleString("ko-KR")}건`;
          const pct = doc.createElement("small");
          pct.textContent = fmtSharePct(count, total);
          li.append(dot, name, num, pct);
          mixLegend.append(li);
        }
      }
    }

    return renderHourlySeverityChart(summary);
  }

  win.__cctvRenderHourlyChart = () => renderOverviewTodayAnalytics(latestSummary);

  function renderStorageHealth(health) {
    const badgeEl = doc.getElementById("storage-health-badge");
    const pctEl = doc.getElementById("storage-disk-pct");
    const meterEl = doc.getElementById("storage-disk-meter");
    const detailEl = doc.getElementById("storage-disk-detail");
    const batchEl = doc.getElementById("storage-batch-count");
    const eventEl = doc.getElementById("storage-event-count");
    const retentionEl = doc.getElementById("storage-retention");
    const releaseEl = doc.getElementById("storage-release-id");
    if (!badgeEl) return;
    if (!health) {
      badgeEl.className = "badge";
      badgeEl.textContent = activeToken ? "조회 대기" : "연결 대기";
      if (pctEl) pctEl.textContent = "-";
      if (meterEl) meterEl.value = 0;
      if (detailEl) detailEl.textContent = "연결 후 확인";
      if (batchEl) batchEl.textContent = "-";
      if (eventEl) eventEl.textContent = "최근 보관 시각 확인 대기";
      if (retentionEl) retentionEl.textContent = "-";
      if (releaseEl) releaseEl.textContent = "-";
      return;
    }
    const pct = Number(health.disk_used_pct || 0);
    const tone = pct >= 88 ? "bad" : (pct >= 75 ? "warn" : "good");
    badgeEl.className = `badge ${tone}`;
    badgeEl.textContent = tone === "good" ? "저장소 정상" : (tone === "warn" ? "용량 주의" : "용량 경고");
    if (pctEl) {
      pctEl.textContent = `${pct.toFixed(1)}%`;
      if (pctEl.parentElement) pctEl.parentElement.dataset.tone = tone;
    }
    if (meterEl) meterEl.value = Math.max(0, Math.min(100, pct));
    if (detailEl) {
      detailEl.textContent = `여유 ${formatGiB(health.disk_free_bytes)} / 전체 ${formatGiB(health.disk_total_bytes)}`;
    }
    if (batchEl) batchEl.textContent = `${Number(health.stored_batches || 0).toLocaleString("ko-KR")} 묶음`;
    if (eventEl) {
      const latest = health.latest_stored_at && hooks.fmtTime ? ` · 최근 ${hooks.fmtTime(health.latest_stored_at)}` : "";
      eventEl.textContent = `색인 사건 ${Number(health.indexed_events || 0).toLocaleString("ko-KR")}건${latest}`;
    }
    if (retentionEl) retentionEl.textContent = `최근 ${health.retention_days || 30}일`;
    if (releaseEl) releaseEl.textContent = health.release_id || "로컬 개발본";
  }

  function renderStandaloneOverview() {
    if (edgeEnabled || !activeToken) return;
    const summary = latestSummary;
    const health = latestStorageHealth;
    const camCount = overviewCameras.length || (summary?.cameras?.length || 0);
    const statCams = doc.getElementById("stat-cameras");
    const statEvents = doc.getElementById("stat-events");
    const lastReceipt = doc.getElementById("last-receipt");
    const receiptCam = doc.getElementById("receipt-camera");
    const chartScope = doc.getElementById("chart-scope");
    const mixEl = doc.getElementById("event-mix");
    const mixCount = doc.getElementById("mix-count");
    const mixLegend = doc.getElementById("mix-legend");
    const flowEl = doc.getElementById("event-flow");
    const overviewEventsEl = doc.getElementById("overview-events");
    const opsSummary = doc.getElementById("ops-summary");
    const opsTitle = doc.getElementById("ops-title");
    const opsDetail = doc.getElementById("ops-detail");
    const opsNext = doc.getElementById("ops-next");
    const lastRefreshEl = doc.getElementById("last-refresh");

    if (statCams) statCams.textContent = camCount ? `${camCount}대` : "-";
    if (summary) {
      if (statEvents) statEvents.textContent = `${Number(summary.today_total || 0).toLocaleString("ko-KR")}건`;
      if (lastReceipt) {
        lastReceipt.textContent = summary.latest_stored_at && hooks.fmtTime
          ? hooks.fmtTime(summary.latest_stored_at)
          : "보관 없음";
      }
      if (receiptCam) {
        receiptCam.textContent = `오늘 위험 ${summary.today_critical || 0}건 · 색인 ${Number(summary.total_indexed_events || 0).toLocaleString("ko-KR")}건`;
      }
      if (chartScope) chartScope.textContent = `${summary.today_kst} (한국 시각) 미니PC 보관 집계`;
      if (lastRefreshEl && hooks.fmtTime) lastRefreshEl.textContent = hooks.fmtTime(new Date().toISOString());

      // 유형별 분포 도넛 차트
      const byType = summary.today_by_type || {};
      const entries = Object.entries(byType).filter(([, n]) => n > 0).sort((a, b) => b[1] - a[1]);
      const total = entries.reduce((acc, [, n]) => acc + n, 0);
      if (mixCount) mixCount.textContent = String(total);
      if (mixEl) {
        if (!total) {
          mixEl.style.background = "#e6ecf4";
        } else {
          let cursor = 0;
          const stops = entries.map(([kind, count]) => {
            const color = ARCHIVE_EVENT_META[kind]?.color || "#6c87a4";
            const start = cursor;
            cursor += (count / total) * 360;
            return `${color} ${start.toFixed(1)}deg ${cursor.toFixed(1)}deg`;
          });
          mixEl.style.background = `conic-gradient(${stops.join(", ")})`;
        }
      }
      if (mixLegend) {
        mixLegend.replaceChildren();
        if (!entries.length) {
          const li = doc.createElement("li");
          li.className = "chart-empty";
          li.textContent = "오늘 보관된 사건이 없습니다.";
          mixLegend.append(li);
        } else {
          for (const [kind, count] of entries) {
            const li = doc.createElement("li");
            const dot = doc.createElement("i");
            dot.style.background = ARCHIVE_EVENT_META[kind]?.color || "#6c87a4";
            const name = doc.createElement("span");
            name.textContent = ARCHIVE_EVENT_META[kind]?.label || kind;
            const num = doc.createElement("strong");
            num.textContent = `${count}건`;
            const pct = doc.createElement("small");
            pct.textContent = `${Math.round((count / total) * 100)}%`;
            li.append(dot, name, num, pct);
            mixLegend.append(li);
          }
        }
      }

      // 시간대별 위험단계 통계 차트 (hourly_today가 없을 때만 기존 카메라별 막대로 폴백한다.)
      if (flowEl && !renderHourlySeverityChart(summary)) {
        const byCam = summary.today_by_camera || {};
        const camEntries = Object.entries(byCam);
        flowEl.replaceChildren();
        if (!camEntries.length) {
          flowEl.textContent = "오늘 시간대별 보관 유입이 없습니다.";
        } else {
          const maxVal = Math.max(...camEntries.map(([, n]) => n), 1);
          const list = doc.createElement("div");
          list.className = "standalone-flow-list";
          for (const [cid, cnt] of camEntries.slice(0, 8)) {
            const row = doc.createElement("div");
            row.className = "standalone-flow-row";
            const lbl = doc.createElement("code");
            lbl.textContent = cid;
            const track = doc.createElement("div");
            track.className = "standalone-flow-bar";
            const fill = doc.createElement("i");
            fill.style.width = `${Math.max(4, Math.round((cnt / maxVal) * 100))}%`;
            track.append(fill);
            const val = doc.createElement("strong");
            val.textContent = `${cnt}건`;
            row.append(lbl, track, val);
            list.append(row);
          }
          flowEl.append(list);
        }
      }

      // 최근 위험 사건 표 (클릭 시 보관 사건 상세로 바로 이동)
      if (overviewEventsEl) {
        const alerts = Array.isArray(summary.recent_alerts) ? summary.recent_alerts : [];
        overviewEventsEl.replaceChildren();
        if (!alerts.length) {
          const tr = doc.createElement("tr");
          const td = doc.createElement("td");
          td.colSpan = 4;
          td.className = "muted";
          td.textContent = "최근 낙상·안전모 미착용 위험 사건이 없습니다.";
          tr.append(td);
          overviewEventsEl.append(tr);
        } else {
          for (const item of alerts.slice(0, 8)) {
            const meta = ARCHIVE_EVENT_META[item.event_type] || { label: item.event_type, tone: "warn" };
            const tr = doc.createElement("tr");
            tr.className = "overview-alert-row";
            tr.title = "클릭하여 보관 사건 상세 및 스냅샷 확인";
            const tdTime = doc.createElement("td");
            tdTime.textContent = hooks.fmtTime ? hooks.fmtTime(item.stored_at) : (item.stored_at || "-");
            const tdType = doc.createElement("td");
            const badgeEl = doc.createElement("span");
            badgeEl.className = `badge ${meta.tone}`;
            badgeEl.textContent = meta.label;
            tdType.append(badgeEl);
            const tdCam = doc.createElement("td");
            const codeEl = doc.createElement("code");
            codeEl.textContent = item.camera_id || "-";
            tdCam.append(codeEl);
            const tdAction = doc.createElement("td");
            const btn = doc.createElement("button");
            btn.type = "button";
            btn.textContent = "상세";
            btn.addEventListener("click", (ev) => {
              ev.stopPropagation();
              jumpToArchiveRecord(item.record_id);
            });
            tdAction.append(btn);
            tr.append(tdTime, tdType, tdCam, tdAction);
            tr.addEventListener("click", () => jumpToArchiveRecord(item.record_id));
            overviewEventsEl.append(tr);
          }
        }
      }

      // 하단 운영 요약 배너
      if (opsSummary && opsTitle && opsDetail) {
        const crit = Number(summary.today_critical || 0);
        const diskPct = health ? Number(health.disk_used_pct || 0) : null;
        const isWarn = crit > 0 || (diskPct !== null && diskPct >= 80);
        opsSummary.className = `panel pad ops-summary ${isWarn ? "warn" : "good"}`;
        opsTitle.textContent = crit > 0
          ? `오늘 위험 사건 ${crit}건 확인 필요`
          : "미니PC 현장 단독 관제 정상 동작 중";
        const diskPart = health
          ? `디스크 ${diskPct.toFixed(1)}% 사용 (여유 ${formatGiB(health.disk_free_bytes)}) · 버전 ${health.release_id || "로컬"}`
          : "저장소 상태 조회 중";
        opsDetail.textContent = `오늘 보관 ${summary.today_total || 0}건 · 전체 ${summary.total_indexed_batches || 0}묶음 · ${diskPart}`;
        if (opsNext) {
          opsNext.textContent = crit > 0
            ? "최근 위험 사건을 클릭하거나 보관 사건 탭에서 스냅샷과 상세 내역을 확인하세요."
            : "라이브 화면과 시스템 탭에서 4노드 오케스트레이션 상태를 실시간으로 확인할 수 있습니다.";
        }
      }
    }
  }

  async function loadArchiveSummary({ checkAlerts = true } = {}) {
    if (!activeToken) return null;
    try {
      const resp = await fetch("/api/v1/archive/summary", {
        headers: { Authorization: `Bearer ${activeToken}` },
        cache: "no-store",
      });
      if (!resp.ok) return null;
      const body = await resp.json();
      if (!body || body.success !== true) return null;
      latestSummary = body;
      if (checkAlerts && Array.isArray(body.recent_alerts)) {
        if (!alertInitialized) {
          for (const item of body.recent_alerts) {
            if (item?.record_id) seenAlertIds.add(item.record_id);
          }
          alertInitialized = true;
        } else {
          const fresh = body.recent_alerts.filter((item) => item?.record_id && !seenAlertIds.has(item.record_id));
          if (fresh.length) {
            for (const item of fresh) seenAlertIds.add(item.record_id);
            activeAlertRecord = fresh[0];
            unreadAlertCount += fresh.length;
            playAlertChime(fresh.some((item) => item.event_type === "fall_detected"));
          }
        }
      }
      if (!overviewCameras.length && Array.isArray(body.cameras) && body.cameras.length) {
        mergeDiscoveredCameras(body.cameras);
        renderOverviewCameras();
      }
      renderAlertBanner();
      syncArchiveCameras();
      renderOverviewTodayAnalytics(body);
      renderStandaloneOverview();
      return body;
    } catch {
      return null;
    }
  }

  async function loadStorageHealth() {
    if (!activeToken) return null;
    try {
      const resp = await fetch("/api/v1/system/storage-health", {
        headers: { Authorization: `Bearer ${activeToken}` },
        cache: "no-store",
      });
      if (!resp.ok) return null;
      const body = await resp.json();
      if (!body || body.success !== true) return null;
      latestStorageHealth = body;
      renderStorageHealth(body);
      renderStandaloneOverview();
      return body;
    } catch {
      return null;
    }
  }

  async function refreshStandaloneData() {
    if (!activeToken) return;
    await Promise.allSettled([
      loadOverviewCameras(),
      loadArchiveSummary({ checkAlerts: true }),
      loadStorageHealth(),
      hooks.__refreshLog?.(),
    ]);
  }

  async function loadSettingsCameras() {
    if (!activeToken || !settingsCamGrid) return;
    await Promise.allSettled([loadSettingsHardware(), loadOverviewCameras()]);
    if (edgeEnabled) {
      await Promise.allSettled(
        overviewCameras.map(async (cam) => {
          const camId = cam.camera_id || cam.id;
          if (!camId) return;
          const resp = await fetch(`/model-api/cameras/${encodeURIComponent(camId)}/models`, {
            headers: { Authorization: `Bearer ${activeToken}` },
            cache: "no-store",
          });
          if (!resp.ok) return;
          const body = await resp.json();
          if (body.model_settings) cameraModelMap.set(camId, body.model_settings);
        })
      );
    }
    renderSettingsCameras();
  }

  const overviewNavBtn = doc.querySelector('#nav button[data-tab="overview"]');
  if (overviewNavBtn) {
    overviewNavBtn.addEventListener("click", () => {
      if (activeToken) {
        loadOverviewCameras();
        loadArchiveSummary({ checkAlerts: false });
        hooks.__refreshLog?.();
      }
    });
  }
  const systemNavBtn = doc.querySelector('#nav button[data-tab="system"]');
  if (systemNavBtn) {
    systemNavBtn.addEventListener("click", () => {
      if (activeToken) {
        loadStorageHealth();
        if (!win.__cctvNodeController?.isConnected?.()) {
          connectNodeModule(activeToken, "");
        }
      }
    });
  }
  const topRefreshBtn = doc.getElementById("refresh");
  if (topRefreshBtn && !edgeEnabled) {
    topRefreshBtn.addEventListener("click", () => {
      if (activeToken) refreshStandaloneData();
    });
  }
  // 단독 모드 하단 요약 버튼(라이브 보기 · 보관 사건 · 시스템 상태) 연결
  if (!edgeEnabled) {
    doc.querySelectorAll("[data-jump]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.jump;
        if (target) hooks.switchTab?.(target);
      });
    });
    const opsActions = doc.querySelector("#ops-summary .ops-actions");
    if (opsActions && !opsActions.querySelector('[data-jump="archive"]')) {
      const archBtn = doc.createElement("button");
      archBtn.type = "button";
      archBtn.dataset.jump = "archive";
      archBtn.textContent = "보관 사건 확인";
      archBtn.addEventListener("click", () => hooks.switchTab?.("archive"));
      const sysBtn = doc.createElement("button");
      sysBtn.type = "button";
      sysBtn.dataset.jump = "system";
      sysBtn.textContent = "시스템 상태";
      sysBtn.addEventListener("click", () => hooks.switchTab?.("system"));
      opsActions.append(archBtn, sysBtn);
    }
  }
  const settingsNavBtn = doc.querySelector('#nav button[data-tab="settings"]');
  if (settingsNavBtn) {
    settingsNavBtn.addEventListener("click", () => {
      if (activeToken) loadSettingsCameras();
    });
  }
  if (settingsRefreshBtn) {
    settingsRefreshBtn.addEventListener("click", () => {
      if (activeToken) loadSettingsCameras();
    });
  }

  if (modelChannelSelect) {
    modelChannelSelect.addEventListener("change", () => {
      loadLiveModelSettings();
    });
  }
  for (const [key, btn] of modelButtons.entries()) {
    btn.addEventListener("click", () => {
      toggleLiveModelFlag(key);
    });
  }

  function syncArchiveFrame(token) {
    if (!archiveFrame) return false;
    try {
      const frameDoc = archiveFrame.contentDocument;
      const frameWin = archiveFrame.contentWindow || win;
      if (!frameDoc) return false;
      const frameToken = frameDoc.getElementById("token");
      const connectForm = frameDoc.getElementById("connect-form");
      const disconnectInside = frameDoc.getElementById("disconnect");
      const authDetails = frameDoc.querySelector(".connection details");

      if (!token) {
        archiveSynced = false;
        if (frameToken) frameToken.value = "";
        if (disconnectInside) disconnectInside.click();
        if (authDetails) authDetails.hidden = false;
        return true;
      }
      if (!frameToken || !connectForm) return false;
      frameToken.value = token;
      const EvCtor = frameWin.Event || Event;
      connectForm.dispatchEvent(new EvCtor("submit", { bubbles: true, cancelable: true }));
      if (authDetails) {
        authDetails.open = false;
        authDetails.hidden = true;
      }
      archiveSynced = true;
      syncArchiveCameras();
      return true;
    } catch {
      return false;
    }
  }

  if (archiveFrame) {
    archiveFrame.addEventListener("load", () => {
      archiveSynced = false;
      if (activeToken) {
        syncArchiveFrame(activeToken);
        syncArchiveCameras();
      }
    });
  }

  // 보관 사건 탭으로 이동할 때 아직 동기화 전이면 즉시 자동 연결한다.
  const archiveNavBtn = doc.querySelector('#nav button[data-tab="archive"]');
  if (archiveNavBtn) {
    archiveNavBtn.addEventListener("click", () => {
      if (activeToken && !archiveSynced) syncArchiveFrame(activeToken);
    });
  }

  function connectLiveModule(token, retries = 8) {
    if (win.__cctvLiveController && typeof win.__cctvLiveController.connect === "function") {
      win.__cctvLiveController.connect(token);
      return;
    }
    const liveForm = doc.querySelector("[data-live-login]");
    const liveInput = doc.querySelector("[data-live-token]");
    if (liveForm && liveInput && retries <= 0) {
      liveInput.value = token;
      const EvCtor = win.Event || Event;
      liveForm.dispatchEvent(new EvCtor("submit", { bubbles: true, cancelable: true }));
      return;
    }
    if (retries > 0) {
      setTimeout(() => {
        if (activeToken === token) connectLiveModule(token, retries - 1);
      }, 80);
    }
  }

  function connectNodeModule(token, operatorToken, retries = 25) {
    // node-status.mjs 컨트롤러가 준비됐으면 직접 연결하고, 아직 로드 전이면 form 제출 후 컨트롤러 로드를 기다려 보강 연결한다.
    if (win.__cctvNodeController && typeof win.__cctvNodeController.connect === "function") {
      if (!win.__cctvNodeController.isConnected?.()) {
        win.__cctvNodeController.connect(token);
      }
    } else {
      if (retries === 25) {
        const nodeForm = doc.querySelector("[data-node-login]");
        const nodeInput = doc.getElementById("node-status-token");
        if (nodeForm && nodeInput) {
          nodeInput.value = token;
          const EvCtor = win.Event || Event;
          nodeForm.dispatchEvent(new EvCtor("submit", { bubbles: true, cancelable: true }));
        }
      }
      if (retries > 0) {
        setTimeout(() => {
          if (activeToken === token) connectNodeModule(token, "", retries - 1);
        }, 80);
      }
    }

    if (operatorToken) {
      const opInput = doc.getElementById("automatic-operator-token");
      const opConnect = doc.getElementById("automatic-connect");
      if (opInput && opConnect) {
        opInput.value = operatorToken;
        opConnect.click();
      }
    }
  }

  function disconnectAll(reasonText = "연결 해제됨 — 메모리에서 인증 토큰을 비웠습니다") {
    activeToken = "";
    modelManaged = false;
    overviewCameras = [];
    cameraModelMap.clear();
    latestSummary = null;
    latestStorageHealth = null;
    hourlyMode = "all";
    alertInitialized = false;
    seenAlertIds.clear();
    activeAlertRecord = null;
    unreadAlertCount = 0;
    const flowEl = doc.getElementById("event-flow");
    if (flowEl) flowEl.textContent = "사건 조회 대기";
    renderAlertBanner();
    renderStorageHealth(null);
    renderOverviewCameras();
    renderSettingsCameras();
    renderModelSwitches();
    if (modelStatusBadge) {
      modelStatusBadge.className = "badge";
      modelStatusBadge.textContent = "인증 후 활성화";
    }
    if (refreshTimer) {
      clearInterval(refreshTimer);
      refreshTimer = null;
    }
    if (alertPollTimer) {
      clearInterval(alertPollTimer);
      alertPollTimer = null;
    }
    tokenInput.value = "";
    operatorInput.value = "";
    hooks.setToken("");
    hooks.clearAuthViews();
    doc.body.classList.remove("console-unified-connected");
    disconnectBtn.hidden = true;

    if (win.__cctvLiveController && typeof win.__cctvLiveController.stop === "function") {
      win.__cctvLiveController.stop();
    } else {
      const liveDisconnect = doc.querySelector("[data-live-disconnect]");
      if (liveDisconnect) liveDisconnect.click();
    }
    const nodeDisconnect = doc.getElementById("node-status-disconnect");
    if (nodeDisconnect) nodeDisconnect.click();
    syncArchiveFrame("");
    setStatus("warn", reasonText);
  }

  async function connectAll(event) {
    if (event) event.preventDefault();
    const token = tokenInput.value.trim();
    const operatorToken = operatorInput.value.trim();
    if (!token) {
      setStatus("bad", "조회 토큰을 입력하세요");
      tokenInput.focus();
      return;
    }

    connectBtn.disabled = true;
    setStatus("blue", edgeEnabled ? "인증 확인 및 전체 메뉴 자동 연결 중..." : "인증 확인 및 현장 단독 관제 연결 중...");
    try {
      // 사건 조회가 느려도 라이브 관제는 같은 조회 토큰으로 먼저 연결할 수 있어야 한다.
      const verifyUrl = doc.body.dataset.liveStreams === "enabled"
        ? "/api/v1/live/cameras"
        : "/api/v1/archive/events?limit=1";
      const verifyResp = await fetch(verifyUrl, {
        method: "GET",
        headers: { Authorization: `Bearer ${token}` },
        cache: "no-store",
      });
      if (verifyResp.status === 401 || verifyResp.status === 403) {
        disconnectAll("인증 실패 (HTTP 401) — 조회 토큰을 확인하세요");
        setStatus("bad", "인증 실패 (HTTP 401) — 조회 토큰을 확인하세요");
        return;
      }
      if (!verifyResp.ok) {
        setStatus("bad", `관제 연결 확인 실패 (HTTP ${verifyResp.status})`);
        return;
      }

      activeToken = token;
      tokenInput.value = "";
      operatorInput.value = "";
      hooks.setToken(token);
      doc.body.classList.add("console-unified-connected");
      disconnectBtn.hidden = false;
      setStatus(
        "good",
        edgeEnabled
          ? "통합 연결됨 · 4채널 라이브 · 보관함 · 시스템 · 운영 탭 자동 등록 완료"
          : "현장 단독 연결됨 · 개요 · 라이브 · 보관함 · 시스템 · 설정 자동 등록 완료"
      );

      if (doc.body.dataset.liveStreams === "enabled") connectLiveModule(token);
      if (doc.body.dataset.nodeStatus === "enabled" || doc.body.dataset.automaticMode === "enabled") {
        connectNodeModule(token, operatorToken);
      }
      syncArchiveFrame(token);
      if (edgeEnabled) {
        await Promise.allSettled([
          hooks.refreshOverview({ silent: true }),
          loadOverviewCameras().then(() => loadLiveModelSettings()),
          loadArchiveSummary({ checkAlerts: true }),
          loadStorageHealth(),
        ]);
      } else {
        await refreshStandaloneData();
      }

      const activeNav = doc.querySelector("#nav button.active");
      if (edgeEnabled && activeNav && activeNav.dataset.tab && activeNav.dataset.tab !== "live" && activeNav.dataset.tab !== "archive") {
        hooks.switchTab(activeNav.dataset.tab);
      }

      if (refreshTimer) clearInterval(refreshTimer);
      refreshTimer = setInterval(() => {
        if (!activeToken) return;
        if (edgeEnabled) {
          hooks.refreshOverview({ silent: true });
          loadStorageHealth();
        } else {
          loadStorageHealth();
        }
      }, 30000);

      // 미니PC WAL 색인 기반 경량 요약 API를 5초 간격으로 확인해 신규 낙상·안전모 미착용을 즉시 경보한다.
      if (alertPollTimer) clearInterval(alertPollTimer);
      alertPollTimer = setInterval(() => {
        if (activeToken) loadArchiveSummary({ checkAlerts: true });
      }, 5000);
    } catch {
      setStatus("bad", "네트워크 오류 — 미니PC 서버 연결을 확인하세요");
    } finally {
      connectBtn.disabled = false;
    }
  }

  bar.addEventListener("submit", connectAll);
  disconnectBtn.addEventListener("click", () => disconnectAll());
  if (typeof win.addEventListener === "function") {
    win.addEventListener("pagehide", () => disconnectAll());
  }

  // 3. 라이브 좌측 경고 기록창 (위험·주의·일반·미확인)
  const LOG_LEVELS = { 긴급: ["위험", "bad"], 경고: ["주의", "warn"], 일반: ["일반", "blue"], 미분류: ["미확인", ""] };
  const layout = doc.querySelector("#tab-live .monitoring-layout");
  let logList = null;
  let logFilter = "all";
  let logItems = [];
  let logTimer = null;
  if (layout && hooks.request) {
    const aside = doc.createElement("aside");
    aside.className = "live-event-log";
    aside.setAttribute("aria-label", "실시간 경고 기록");
    aside.innerHTML = `
      <header><strong>경고 기록</strong><span class="badge" data-log-count>-</span></header>
      <div class="log-filters">
        <button type="button" data-log-filter="all" aria-pressed="true">전체</button>
        <button type="button" data-log-filter="위험" aria-pressed="false">위험</button>
        <button type="button" data-log-filter="주의" aria-pressed="false">주의</button>
        <button type="button" data-log-filter="일반" aria-pressed="false">일반</button>
        <button type="button" data-log-filter="미확인" aria-pressed="false">미확인</button>
      </div>
      <ol data-log-list><li class="log-empty">연결 후 최근 사건을 표시합니다.</li></ol>
    `;
    layout.insertBefore(aside, layout.firstChild);
    logList = aside.querySelector("[data-log-list]");
    const countEl = aside.querySelector("[data-log-count]");
    const renderLog = () => {
      const rows = logItems.filter((it) => logFilter === "all" || it.level === logFilter);
      countEl.textContent = `${rows.length}건`;
      logList.replaceChildren();
      if (!rows.length) {
        const li = doc.createElement("li");
        li.className = "log-empty";
        li.textContent = activeToken ? "해당 단계 기록이 없습니다." : "연결 후 최근 사건을 표시합니다.";
        logList.append(li);
        return;
      }
      for (const it of rows.slice(0, 60)) {
        const li = doc.createElement("li");
        li.title = it.recordId ? "클릭하여 보관 사건 상세 확인" : "클릭하여 이벤트 탭에서 상세 확인";
        const badge = doc.createElement("span");
        badge.className = `badge ${it.tone}`.trim();
        badge.textContent = it.level;
        const title = doc.createElement("span");
        title.textContent = `${it.label} · ${it.camera}`;
        const meta = doc.createElement("small");
        meta.textContent = it.time;
        li.append(badge, title, meta);
        li.addEventListener("click", () => {
          if (it.recordId) {
            jumpToArchiveRecord(it.recordId);
          } else {
            hooks.switchTab?.("events");
          }
        });
        logList.append(li);
      }
    };
    aside.querySelectorAll("[data-log-filter]").forEach((btn) => {
      btn.addEventListener("click", () => {
        logFilter = btn.dataset.logFilter;
        aside.querySelectorAll("[data-log-filter]").forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
        renderLog();
      });
    });
    hooks.__refreshLog = async () => {
      if (!activeToken) { logItems = []; renderLog(); return; }
      try {
        if (edgeEnabled) {
          const body = await hooks.request("/api/v1/events?limit=80");
          const rawItems = Array.isArray(body.items) ? body.items : [];
          logItems = rawItems.map((ev) => {
            const lvl = hooks.eventWarningLevel(ev).label;
            const [level, tone] = LOG_LEVELS[lvl] || ["미확인", ""];
            return { level, tone, label: hooks.eventLabel(ev), camera: hooks.eventCameraId(ev) || "-", time: hooks.fmtTime(ev.received_at || ev.timestamp) };
          });
        } else {
          // 현장 단독 모드에서는 미니PC 자체 보관 사건 API로 라이브 좌측 경고 기록을 채운다.
          const resp = await fetch("/api/v1/archive/events?limit=40&view=incidents", {
            headers: { Authorization: `Bearer ${activeToken}` },
            cache: "no-store",
          });
          if (!resp.ok) throw new Error(String(resp.status));
          const body = await resp.json();
          const rawItems = Array.isArray(body.items) ? body.items : [];
          logItems = rawItems.map((ev) => {
            const meta = ARCHIVE_EVENT_META[ev.event_type] || { label: ev.event_type || "미확인", level: "미확인", tone: "" };
            return {
              level: meta.level,
              tone: meta.tone,
              label: meta.label,
              camera: ev.camera_id || "-",
              time: hooks.fmtTime ? hooks.fmtTime(ev.stored_at) : (ev.stored_at || "-"),
              recordId: ev.record_id || "",
            };
          });
        }
      } catch {
        logItems = [];
      }
      renderLog();
    };
  }
  const startLog = () => {
    if (!hooks.__refreshLog) return;
    hooks.__refreshLog();
    clearInterval(logTimer);
    logTimer = setInterval(() => { if (activeToken) hooks.__refreshLog(); }, 6000);
  };
  const stopLog = () => { clearInterval(logTimer); logTimer = null; hooks.__refreshLog?.(); };

  // 4. 허용된 관제 LAN에서는 토큰 입력창 노출 없이 자동 세션으로 즉시 연결한다.
  async function tryAutoSession() {
    try {
      const resp = await fetch("/api/v1/console/session", { cache: "no-store", credentials: "same-origin" });
      if (!resp.ok) return false;
      const body = await resp.json();
      if (!body || typeof body.token !== "string" || !body.token) return false;
      tokenInput.value = body.token;
      await connectAll();
      return Boolean(activeToken);
    } catch {
      return false;
    }
  }

  const origConnect = connectAll;
  const origDisconnect = disconnectAll;
  const api = {
    connectAll: async (ev) => { await origConnect(ev); if (activeToken) startLog(); },
    disconnectAll: (reason) => {
      origDisconnect(reason);
      stopLog();
      bar.hidden = false;
      bar.querySelector("label")?.removeAttribute("hidden");
      bar.querySelector("details")?.removeAttribute("hidden");
      connectBtn.hidden = false;
    },
    loadLiveModelSettings,
    toggleLiveModelFlag,
    tryAutoSession,
  };
  bar.removeEventListener?.("submit", connectAll);
  bar.addEventListener("submit", api.connectAll);
  disconnectBtn.removeEventListener?.("click", disconnectAll);
  disconnectBtn.addEventListener("click", () => api.disconnectAll());
  if (!win.__cctvSkipAutoSession) {
    bar.hidden = true;
    tryAutoSession().then((ok) => {
      if (ok) {
        startLog();
      } else {
        bar.hidden = false;
      }
    });
  }
  return api;
}
