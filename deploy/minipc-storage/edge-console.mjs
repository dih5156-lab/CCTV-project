/**
 * 미니PC 통합 관제 상단 단일 인증 바, 전체 메뉴 자동 등록 및 라이브 AI 모델 ON/OFF 스위치 모듈.
 *
 * 조회 토큰을 상단에서 단 1회 입력하면 메모리에서만 관리하면서
 * 4채널 라이브·시스템·보관 사건 iframe·7개 운영 탭 및 실시간 AI 모델 토글에 자동 전파한다.
 */

const ALL_CAMERA_IDS = ["camera_100", "camera_101", "camera_102", "camera_200"];
const DEFAULT_CAMERA_SPECS = {
  camera_100: { ip_label: "192.168.0.100", resolution: "1280x720", target_fps: 25 },
  camera_101: { ip_label: "192.168.0.101", resolution: "1280x720", target_fps: 25 },
  camera_102: { ip_label: "192.168.0.102", resolution: "1280x720", target_fps: 25 },
  camera_200: { ip_label: "192.168.0.200", resolution: "1280x720", target_fps: 25 },
};
// 현장 스마트폴 실장비 기준 기본 제원 (개발용 Jetson .126 제외, 실제 함체 A=.147 / B=.191 / C=.121 / D=.119 반영)
const DEFAULT_HARDWARE_DEVICES = [
  { device_id: "minipc-main", name: "미니PC 관제·보관 서버", device_type: "MiniPC", model: "x86_64 Linux MiniPC", ip: "192.168.88.136", cpu_ram: "미입력", storage: "미입력", location: "관제실", note: "통합 웹관제·보관함·TLS 프록시" },
  { device_id: "jetson-a", name: "JETSON-A (함체 A · 주 AI 노드)", device_type: "Jetson", model: "Jetson AGX Orin 64GB", ip: "192.168.88.147", cpu_ram: "12-Core ARM / 64GB", storage: "NVMe / eMMC", location: "현장 함체 A", note: "4채널 DeepStream AI 추론 · etcd 멤버 A" },
  { device_id: "jetson-b", name: "JETSON-B (함체 B · AI 노드)", device_type: "Jetson", model: "Jetson AGX Orin 64GB", ip: "192.168.88.191", cpu_ram: "12-Core ARM / 64GB", storage: "NVMe / eMMC", location: "현장 함체 B", note: "분산 오케스트레이션 · etcd 멤버 B" },
  { device_id: "jetson-c", name: "JETSON-C (함체 C · AI 노드)", device_type: "Jetson", model: "Jetson AGX Orin 64GB", ip: "192.168.88.121", cpu_ram: "12-Core ARM / 64GB", storage: "NVMe / eMMC", location: "현장 함체 C", note: "분산 오케스트레이션 · etcd 멤버 C" },
  { device_id: "jetson-d", name: "JETSON-D (함체 D · AI 노드)", device_type: "Jetson", model: "Jetson AGX Orin 64GB", ip: "192.168.88.119", cpu_ram: "12-Core ARM / 64GB", storage: "NVMe / eMMC", location: "현장 함체 D", note: "분산 오케스트레이션 AI 노드" },
];
const WARNING_RANK = { 긴급: 4, 경고: 3, 일반: 2, 미분류: 1 };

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

  hooks.initializeUrls();
  hooks.bindEvents();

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
    <span class="badge warn" data-unified-status aria-live="polite">미연결 — 토큰을 한 번 입력하면 4채널 라이브·보관함·시스템이 모두 자동 연결됩니다</span>
  `;

  if (topbar && topbar.nextSibling) {
    mainEl.insertBefore(bar, topbar.nextSibling);
  } else {
    mainEl.prepend(bar);
  }

  // 2. 라이브 화면 상단 실시간 AI 모델 ON/OFF 토글 스위치 바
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

  if (liveBody && cameraPreviewEl) {
    modelBar = doc.createElement("div");
    modelBar.id = "live-model-bar";
    modelBar.className = "live-model-bar";
    modelBar.innerHTML = `
      <strong style="font-size:12px">실시간 AI 모델 ON/OFF</strong>
      <select data-live-model-camera aria-label="모델 제어 대상 채널">
        <option value="__all__" selected>전체 4채널 일괄 제어</option>
        <option value="camera_100">CH1 · 스마트폴 100 (0.100)</option>
        <option value="camera_101">CH2 · 스마트폴 101 (0.101)</option>
        <option value="camera_102">CH3 · 스마트폴 102 (0.102)</option>
        <option value="camera_200">CH4 · 스마트폴 200 (0.200)</option>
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
  let archiveSynced = false;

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
    if (!activeToken || !modelChannelSelect || !modelStatusBadge) return;
    const rawSelection = modelChannelSelect.value || "camera_100";
    const camId = rawSelection === "__all__" ? "camera_100" : rawSelection;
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
        ? "4채널 AI 탐지 활성 (클릭 시 전체 채널 즉시 ON/OFF)"
        : "실시간 AI 탐지 활성 (클릭 시 즉시 ON/OFF)";
    } catch {
      modelManaged = false;
      renderModelSwitches();
      modelStatusBadge.className = "badge bad";
      modelStatusBadge.textContent = "모델 API 연결 확인 필요";
    }
  }

  async function toggleLiveModelFlag(flagKey) {
    if (WIP_MODEL_KEYS.has(flagKey)) return;
    if (!activeToken || !modelManaged || !modelChannelSelect || !modelStatusBadge) return;
    const rawSelection = modelChannelSelect.value || "camera_100";
    const targetIds = rawSelection === "__all__" ? ALL_CAMERA_IDS : [rawSelection];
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
  const priorityEventEl = doc.getElementById("priority-event");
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
  let latestRawEvents = [];
  let cameraModelMap = new Map();
  let cameraOnlineMap = new Map();

  function getCameraById(camId) {
    return overviewCameras.find((c) => (c.camera_id || c.id) === camId) || null;
  }

  // 노드 실측 보고가 갱신될 때마다 카메라별 ON/OFF 상태를 개요 카드에 반영한다.
  win.__cctvOnNodeUpdate = (data) => {
    const nextMap = new Map();
    for (const node of data?.nodes || []) {
      const nodeOnline = node.freshness === "online" && node.simulation === false;
      for (const cam of node.cameras || []) {
        const isRunning = nodeOnline && cam.freshness === "online" && cam.reported_status === "running";
        nextMap.set(cam.camera_id, isRunning);
      }
    }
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

      // 사용자 요청(2026-11-20): 개요 카드는 이름·상세위치·ON/OFF 상태만 간결하게 표시한다.
      const badge = doc.createElement("span");
      badge.className = isOn ? "badge good" : "badge bad";
      badge.textContent = isOn ? "ON" : "OFF";
      head.append(titleBox, badge);

      card.append(head);
      overviewCamGrid.append?.(card);
    }
  }

  // 개요 좌측 이벤트 패널을 단일 카드 대신 4채널(100·101·102·200) 세로 스택으로 표시한다.
  function renderOverviewCameraEvents(rawEvents = latestRawEvents) {
    if (!priorityEventEl || !hooks.eventWarningLevel || !hooks.eventLabel || !hooks.eventCameraId) return;
    if (Array.isArray(rawEvents)) latestRawEvents = rawEvents;
    const cameraIds = [...ALL_CAMERA_IDS];
    for (const cam of overviewCameras) {
      const id = cam.camera_id || cam.id;
      if (id && !cameraIds.includes(id)) cameraIds.push(id);
    }

    // 카메라별 최우선(위험도 우선, 동률 시 최신) 사건 1건을 추출한다.
    const bestByCam = new Map();
    for (const ev of latestRawEvents) {
      const cid = hooks.eventCameraId(ev);
      if (!cid) continue;
      const lvl = hooks.eventWarningLevel(ev);
      const rank = WARNING_RANK[lvl?.label] || 0;
      const prev = bestByCam.get(cid);
      if (!prev || rank > prev.rank) {
        bestByCam.set(cid, { ev, lvl, rank });
      }
    }

    priorityEventEl.className = "priority-event priority-camera-stack";
    priorityEventEl.replaceChildren?.();
    for (const camId of cameraIds) {
      const cam = getCameraById(camId);
      const picked = bestByCam.get(camId);
      const tone = picked ? (picked.lvl?.tone || "") : "";
      const row = doc.createElement("div");
      row.className = `priority-cam-row ${tone}`.trim();
      row.dataset.cameraId = camId;

      const info = doc.createElement("div");
      info.className = "priority-cam-info";

      const badges = doc.createElement("div");
      badges.className = "priority-cam-badges";
      if (picked) {
        const typeBadge = doc.createElement("span");
        typeBadge.className = `badge ${tone}`.trim();
        typeBadge.textContent = hooks.eventLabel(picked.ev);
        const lvlBadge = doc.createElement("span");
        lvlBadge.className = `badge ${tone}`.trim();
        lvlBadge.textContent = picked.lvl?.label || "미분류";
        badges.append(typeBadge, lvlBadge);
      } else {
        const okBadge = doc.createElement("span");
        okBadge.className = "badge good";
        okBadge.textContent = activeToken ? "정상" : "대기";
        badges.append(okBadge);
      }

      const nameEl = doc.createElement("strong");
      nameEl.className = "camera-title-name";
      nameEl.textContent = cam?.name || camId;

      const locEl = doc.createElement("span");
      locEl.className = "camera-title-location";
      locEl.textContent = cam?.location ? `${cam.location} · ${camId}` : camId;

      const meta = doc.createElement("div");
      meta.className = "priority-cam-meta";
      if (picked) {
        const conf = picked.ev.confidence != null ? `신뢰도 ${Math.round(Number(picked.ev.confidence) * 100)}%` : "";
        const timeStr = hooks.fmtTime ? hooks.fmtTime(picked.ev.received_at || picked.ev.timestamp) : "";
        meta.textContent = [timeStr, conf].filter(Boolean).join(" · ") || "최근 감지됨";
      } else {
        meta.textContent = activeToken ? "최근 이상 이벤트 없음" : "인증 후 카메라별 이벤트를 표시합니다.";
      }

      info.append(badges, nameEl, locEl, meta);

      const jumpBtn = doc.createElement("button");
      jumpBtn.type = "button";
      jumpBtn.textContent = "카메라 이벤트";
      jumpBtn.addEventListener("click", () => {
        const filterSel = doc.getElementById("event-camera");
        if (filterSel) {
          filterSel.value = camId;
          const EvCtor = win.Event || Event;
          filterSel.dispatchEvent(new EvCtor("change", { bubbles: true }));
        }
        hooks.switchTab?.("events");
      });

      row.append(info, jumpBtn);
      priorityEventEl.append?.(row);
    }
  }
  // public-demo.html의 renderPriorityEvent가 단일 카드로 덮어쓰지 못하도록 1×4 스택 렌더러를 등록한다.
  win.__cctvRenderPriorityStack = renderOverviewCameraEvents;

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
      const defaults = DEFAULT_CAMERA_SPECS[camId] || { ip_label: "", resolution: "1280x720", target_fps: 25 };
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
      nameInput.placeholder = "예: 스마트폴 카메라 100";

      const locInput = doc.createElement("input");
      locInput.type = "text";
      locInput.maxLength = 96;
      locInput.value = cam.location || "";
      locInput.placeholder = "예: 야탑교 1번 스마트폴";

      const ipInput = doc.createElement("input");
      ipInput.type = "text";
      ipInput.maxLength = 64;
      ipInput.value = cam.ip_label || defaults.ip_label;
      ipInput.placeholder = "예: 192.168.0.100";

      const resSelect = doc.createElement("select");
      for (const optVal of ["1280x720", "1920x1080", "2560x1440", "640x480"]) {
        const opt = doc.createElement("option");
        opt.value = optVal;
        opt.textContent = optVal;
        if ((cam.resolution || defaults.resolution) === optVal) opt.selected = true;
        resSelect.append(opt);
      }

      const fpsInput = doc.createElement("input");
      fpsInput.type = "number";
      fpsInput.min = "1";
      fpsInput.max = "60";
      fpsInput.value = String(cam.target_fps || defaults.target_fps);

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
          target_fps: Math.max(1, Math.min(60, Number(fpsInput.value) || 25)),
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
          renderOverviewCameraEvents();
          win.__cctvLiveController?.updateCameraLocation?.(camId, payload.name, payload.location);
        } catch {
          saveStatus.className = "badge bad";
          saveStatus.textContent = "저장 실패";
        } finally {
          saveBtn.disabled = false;
        }
      });

      // 채널별 개별 AI 모델 ON/OFF 스위치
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
      if (!resp.ok) return;
      const body = await resp.json();
      overviewCameras = Array.isArray(body.cameras) ? body.cameras : [];
    } catch {
      overviewCameras = [];
    }
    renderOverviewCameras();
    renderOverviewCameraEvents();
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

  async function loadSettingsCameras() {
    if (!activeToken || !settingsCamGrid) return;
    await Promise.allSettled([loadSettingsHardware(), loadOverviewCameras()]);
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
    renderSettingsCameras();
  }

  const overviewNavBtn = doc.querySelector('#nav button[data-tab="overview"]');
  if (overviewNavBtn) {
    overviewNavBtn.addEventListener("click", () => {
      if (activeToken) {
        loadOverviewCameras();
        hooks.__refreshLog?.();
      }
    });
  }
  const systemNavBtn = doc.querySelector('#nav button[data-tab="system"]');
  if (systemNavBtn) {
    systemNavBtn.addEventListener("click", () => {
      if (activeToken && !win.__cctvNodeController?.isConnected?.()) {
        connectNodeModule(activeToken, "");
      }
    });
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
      return true;
    } catch {
      return false;
    }
  }

  if (archiveFrame) {
    archiveFrame.addEventListener("load", () => {
      archiveSynced = false;
      if (activeToken) syncArchiveFrame(activeToken);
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
    latestRawEvents = [];
    cameraModelMap.clear();
    renderOverviewCameras();
    renderOverviewCameraEvents([]);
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
    setStatus("blue", "인증 확인 및 10개 전체 메뉴 자동 연결 중...");
    try {
      const verifyResp = await fetch("/api/v1/archive/events?limit=1", {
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
        setStatus("bad", `보관 서버 확인 실패 (HTTP ${verifyResp.status})`);
        return;
      }

      activeToken = token;
      tokenInput.value = "";
      operatorInput.value = "";
      hooks.setToken(token);
      doc.body.classList.add("console-unified-connected");
      disconnectBtn.hidden = false;
      setStatus("good", "통합 연결됨 · 4채널 라이브 · 보관함 · 시스템 · 운영 탭 자동 등록 완료");

      connectLiveModule(token);
      connectNodeModule(token, operatorToken);
      syncArchiveFrame(token);
      await Promise.allSettled([
        hooks.refreshOverview({ silent: true }),
        loadLiveModelSettings(),
        loadOverviewCameras(),
      ]);
      renderOverviewCameraEvents();

      const activeNav = doc.querySelector("#nav button.active");
      if (activeNav && activeNav.dataset.tab && activeNav.dataset.tab !== "live" && activeNav.dataset.tab !== "archive") {
        hooks.switchTab(activeNav.dataset.tab);
      }

      if (refreshTimer) clearInterval(refreshTimer);
      refreshTimer = setInterval(() => {
        if (activeToken) {
          Promise.resolve(hooks.refreshOverview({ silent: true })).finally(() => renderOverviewCameraEvents());
        }
      }, 30000);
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
        li.title = "클릭하여 이벤트 탭에서 상세 확인";
        const badge = doc.createElement("span");
        badge.className = `badge ${it.tone}`.trim();
        badge.textContent = it.level;
        const title = doc.createElement("span");
        title.textContent = `${it.label} · ${it.camera}`;
        const meta = doc.createElement("small");
        meta.textContent = it.time;
        li.append(badge, title, meta);
        li.addEventListener("click", () => {
          hooks.switchTab?.("events");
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
      if (!activeToken) { logItems = []; renderLog(); renderOverviewCameraEvents([]); return; }
      try {
        const body = await hooks.request("/api/v1/events?limit=80");
        const rawItems = Array.isArray(body.items) ? body.items : [];
        logItems = rawItems.map((ev) => {
          const lvl = hooks.eventWarningLevel(ev).label;
          const [level, tone] = LOG_LEVELS[lvl] || ["미확인", ""];
          return { level, tone, label: hooks.eventLabel(ev), camera: hooks.eventCameraId(ev) || "-", time: hooks.fmtTime(ev.received_at || ev.timestamp) };
        });
        renderOverviewCameraEvents(rawItems);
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
