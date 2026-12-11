/* 원문은 textContent로만 표시하고 토큰·이미지는 페이지 수명 안에서만 보관한다. */
(() => {
  "use strict";
  const byId = (id) => document.getElementById(id);
  const prefix = "/api/v1/archive/events";
  const recordPattern = /^[a-f0-9]{32}:[1-9][0-9]{0,9}$/;
  // 현장 운영자가 사건 중요도를 즉시 식별할 수 있도록 영문 사건 코드를 한글 배지와 톤으로 매핑한다.
  const EVENT_META = {
    fall_detected: {label: "낙상", tone: "danger"},
    head: {label: "안전모 미착용", tone: "warn"},
    helmet: {label: "안전모 착용", tone: "good"},
    person: {label: "사람", tone: "neutral"},
    zone_entered: {label: "위험구역 진입", tone: "danger"},
    zone_dwelling: {label: "위험구역 체류", tone: "danger"},
    zone_exited: {label: "위험구역 이탈", tone: "neutral"},
    zone_object_detected: {label: "객체감시 경보", tone: "warn"},
    crowd_warning: {label: "인파 경고", tone: "danger"},
  };
  let token = "", offset = 0, total = 0, generation = 0, controller = null, busy = false;
  let filters = {camera: "", type: ""};
  let currentItems = [], pendingRecordId = "";
  function readFilters() {
    return {camera: byId("camera-filter").value.trim(), type: byId("type-filter").value,
      from: byId("date-from").value, to: byId("date-to").value};
  }
  const imageURLs = new Set();
  const text = (value) => value === null || value === undefined || value === "" ? "미상" : String(value);
  const eventMeta = (kind) => EVENT_META[kind] || {label: text(kind), tone: "neutral"};
  const date = (value) => {
    if (!value) return "미상";
    const parsed = new Date(value);
    return Number.isNaN(parsed.getTime()) ? "미상" : parsed.toLocaleString("ko-KR", {timeZone: "Asia/Seoul", hour12: false});
  };
  function kstDateString(daysAgo = 0) {
    // 브라우저 ICU 로케일 차이를 피하기 위해 UTC+9 고정 오프셋으로 KST 날짜(YYYY-MM-DD)를 계산한다.
    const ms = Date.now() + 9 * 3600 * 1000 - daysAgo * 86400 * 1000;
    return new Date(ms).toISOString().slice(0, 10);
  }
  function node(tag, value) {
    const element = document.createElement(tag);
    if (value !== undefined) element.textContent = text(value);
    return element;
  }
  function status(message, error = false) {
    byId("status").textContent = message;
    byId("status").dataset.error = String(error);
  }
  function controls() {
    byId("refresh").disabled = busy || !token;
    byId("previous").disabled = busy || !token || offset === 0;
    byId("next").disabled = busy || !token || offset + 50 >= total;
    const exportBtn = byId("export-csv");
    if (exportBtn) exportBtn.disabled = busy || !token || currentItems.length === 0;
  }
  function clearDetail() {
    for (const url of imageURLs) URL.revokeObjectURL(url);
    imageURLs.clear();
    byId("images").replaceChildren();
    byId("detail-fields").replaceChildren();
    byId("detail-status").textContent = "목록에서 사건을 선택하세요.";
  }
  function disconnect(message = "연결을 해제했습니다. 화면의 보관 자료를 지웠습니다.", error = false) {
    generation++;
    if (controller) controller.abort();
    controller = null; token = ""; busy = false; offset = 0; total = 0; currentItems = []; pendingRecordId = "";
    byId("token").value = "";
    byId("event-rows").replaceChildren();
    byId("empty").textContent = "연결 후 다시 조회하세요.";
    byId("scope").textContent = "보관 사건 검색";
    byId("page").textContent = "—";
    byId("last-success").textContent = "마지막 목록 조회: 없음";
    clearDetail(); controls(); status(message, error);
  }
  function begin() {
    if (controller) controller.abort();
    controller = new AbortController(); busy = true; controls();
    return {id: ++generation, signal: controller.signal};
  }
  async function request(path, operation, image = false) {
    // timeout은 본문 수신까지 포함한다. 대용량 기간/유형 필터 조회까지 여유를 두되 무한 대기는 막는다.
    const timer = setTimeout(() => { if (operation.id === generation) controller.abort(); }, 25000);
    try {
      const response = await fetch(path, {headers: {Authorization: "Bearer " + token}, signal: operation.signal,
        cache: "no-store", credentials: "omit", redirect: "error"});
      if (response.status === 401) {
        if (operation.id === generation) disconnect("인증에 실패했습니다. 토큰을 다시 입력하세요.", true);
        throw new Error("인증 실패");
      }
      if (!response.ok) throw new Error(response.status === 503 ? "저장소가 사용 중이거나 조회 한도를 넘었습니다. 잠시 후 수동으로 다시 조회하세요." : "조회 실패 (HTTP " + response.status + ")");
      if (image) {
        const blob = await response.blob();
        if (!["image/jpeg", "image/png"].includes(blob.type) || blob.size > 2097152) throw new Error("이미지 형식 또는 크기 오류");
        return blob;
      }
      const data = await response.json();
      if (data.success !== true) throw new Error("조회 응답 오류");
      return data;
    } finally { clearTimeout(timer); }
  }
  function csvCell(value) {
    // 스프레드시트 수식 주입(=,+,-,@)을 방지하고 RFC-4180 형식으로 인용한다.
    let s = String(value === null || value === undefined ? "" : value);
    if (/^[=+\-@\t\r]/.test(s)) s = "'" + s;
    return '"' + s.replace(/"/g, '""') + '"';
  }
  function exportCsv() {
    if (!currentItems.length || typeof Blob !== "function") return;
    const header = ["보관시각(한국)", "카메라", "사건종류", "원본종류코드", "사건ID", "기록ID"].map(csvCell).join(",");
    const lines = [header];
    for (const item of currentItems) {
      const meta = eventMeta(item.event_type);
      lines.push([
        date(item.stored_at),
        text(item.camera_id),
        meta.label,
        text(item.event_type),
        text(item.event_id),
        text(item.record_id),
      ].map(csvCell).join(","));
    }
    const blob = new Blob(["\uFEFF" + lines.join("\r\n")], {type: "text/csv;charset=utf-8"});
    const url = URL.createObjectURL(blob);
    const link = node("a");
    const stamp = kstDateString(0).replace(/-/g, "");
    link.href = url;
    link.download = "cctv-archive-" + stamp + ".csv";
    if (typeof link.click === "function") link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  function setCameraOptions(cameras) {
    const datalist = byId("camera-options");
    if (!datalist || !Array.isArray(cameras)) return;
    const unique = Array.from(new Set(cameras.filter((c) => typeof c === "string" && c.trim() && c.length <= 64))).sort();
    const opts = unique.map((cam) => {
      const option = node("option");
      option.value = cam;
      return option;
    });
    datalist.replaceChildren(...opts);
  }
  async function loadList(nextOffset = 0) {
    if (!token) return;
    if (filters.from && filters.to && filters.from > filters.to) {
      status("보관 종료일을 시작일 이후로 선택하세요.", true); return;
    }
    const operation = begin(); clearDetail(); status("보관 자료를 조회하고 있습니다…");
    const query = new URLSearchParams({limit: "50", offset: String(nextOffset), view: "incidents"});
    if (filters.from) query.set("stored_from", filters.from);
    if (filters.to) query.set("stored_to", filters.to);
    if (filters.camera) query.set("camera_id", filters.camera);
    if (filters.type) query.set("event_type", filters.type);
    let openAfter = "";
    try {
      const data = await request(prefix + "?" + query, operation);
      if (operation.id !== generation) return;
      if (!Array.isArray(data.items) || data.items.length > 50 || !Number.isSafeInteger(data.total) || data.total < 0 ||
          !data.scope || typeof data.scope.truncated !== "boolean") throw new Error("목록 형식 오류");
      const rows = data.items.map((item) => {
        if (!recordPattern.test(item.record_id)) throw new Error("사건 식별자 오류");
        const row = node("tr");
        // 기존 열 순서(보관시각·카메라·종류·사건ID·조회)와 사건ID 평문(textContent) 계약을 유지한다.
        row.append(node("td", date(item.stored_at)));
        row.append(node("td", item.camera_id));
        const kindCell = node("td");
        const meta = eventMeta(item.event_type);
        const badge = node("span", meta.label);
        badge.className = "ev-badge ev-" + meta.tone;
        kindCell.append(badge);
        row.append(kindCell);
        row.append(node("td", item.event_id));
        const cell = node("td"), button = node("button", "상세");
        button.type = "button"; button.className = "secondary";
        button.addEventListener("click", () => loadDetail(item.record_id, item.incident));
        cell.append(button); row.append(cell); return row;
      });
      offset = nextOffset; total = data.total; currentItems = data.items;
      byId("event-rows").replaceChildren(...rows);
      byId("empty").textContent = rows.length ? "" : "이 조회 범위에 보관된 사건이 없습니다.";
      byId("scope").textContent = "사건 기준 검색 결과 " + total + "건 · 기간은 대표 기록의 보관일 기준";
      byId("page").textContent = total ? (offset + 1) + "–" + (offset + rows.length) + " / " + total : "0건";
      byId("last-success").textContent = "마지막 목록 조회: " + date(new Date().toISOString());
      status("목록 조회 완료 · 보관 확인과 알림 전달은 별개입니다.");
      if (pendingRecordId && recordPattern.test(pendingRecordId)) {
        openAfter = pendingRecordId;
        pendingRecordId = "";
      }
    } catch (error) {
      if (operation.id === generation) status((error.name === "AbortError" ? "조회 시간이 초과되었습니다." : error.message) + " 이전 목록은 최신 상태가 아닙니다.", true);
    } finally { if (operation.id === generation) { busy = false; controls(); } }
    if (openAfter && token) loadDetail(openAfter, null);
  }
  async function loadDetail(recordId, incident) {
    if (!token || !recordPattern.test(recordId)) return;
    const operation = begin(); clearDetail();
    byId("detail-status").textContent = "상세 정보를 조회하고 있습니다…";
    try {
      const response = await request(prefix + "/" + recordId, operation);
      if (operation.id !== generation) return;
      const item = response.data;
      if (!item || item.record_id !== recordId || item.storage_status !== "stored" || !Array.isArray(item.images) || item.images.length > 32) throw new Error("상세 식별자 또는 형식 오류");
      const meta = eventMeta(item.event_type);
      const kindLabel = item.event_type ? meta.label + " (" + item.event_type + ")" : "미상";
      const fields = [["카메라", item.camera_id], ["사건 종류", kindLabel], ["사건 ID", item.event_id],
        ["신뢰도", item.confidence], ["추적 ID", item.object_id], ["발생시각 (한국)", date(item.occurred_at)], ["수신시각 (한국)", date(item.received_at)],
        ["보관시각 (한국)", date(item.stored_at)], ["저장 상태", "보관 확인"], ["알림 전달", "미확인"],
        ["원소속", item.origin_id], ["처리 Jetson", item.processing_node],
        ["기록 종류", ({detection: "검출 원본", rule_result: "규칙 판정"})[item.record_kind] || "미확인"],
        ["연결된 보관 기록", incident?.record_count], ["연결된 규칙", incident?.rules?.join(", ")],
        ["검출 원본 충돌", incident?.conflict ? "서로 다른 검출 본문 있음" : "발견되지 않음"],
        ["조회용 기록 ID", item.record_id], ["원문 파일 SHA256", item.source_file_sha256]];
      for (const [label, value] of fields) byId("detail-fields").append(node("dt", label), node("dd", value));
      for (const entry of incident?.related || []) {
        if (entry.record_id === recordId || !recordPattern.test(entry.record_id)) continue;
        const button = node("button", entry.rule_id || "검출 원본");
        button.type = "button";
        button.addEventListener("click", () => loadDetail(entry.record_id, incident));
        const cell = node("dd"); cell.append(button);
        byId("detail-fields").append(node("dt", "관련 기록"), cell);
      }
      byId("detail-status").textContent = item.images.length ? "상세 조회 완료 · 이미지를 확인하고 있습니다…" : "상세 조회 완료 · 연결된 이미지가 없습니다.";
      byId("detail").focus();
      let imageDecodeFailed = false;
      for (const image of item.images) {
        if (!/^[a-f0-9]{64}\.(jpg|jpeg|png)$/.test(image.image_name) || image.sha256 !== image.image_name.split(".")[0]) throw new Error("이미지 식별자 오류");
        // 응답의 임의 URL 대신 검증한 record/name으로 경로를 조합한다.
        const blob = await request(prefix + "/" + recordId + "/images/" + image.image_name, operation, true);
        if (operation.id !== generation) return;
        const digest = Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", await blob.arrayBuffer())), x => x.toString(16).padStart(2, "0")).join("");
        if (operation.id !== generation) return;
        if (digest !== image.sha256 || blob.size !== image.bytes) throw new Error("이미지 SHA 또는 크기가 일치하지 않습니다.");
        const url = URL.createObjectURL(blob); imageURLs.add(url);
        const figure = node("figure"), img = node("img");
        img.alt = text(item.camera_id) + " 보관 사건 이미지"; img.src = url;
        img.addEventListener("error", () => { if (operation.id === generation) { imageDecodeFailed = true; img.remove(); byId("detail-status").textContent = "이미지 바이트는 일치하지만 브라우저가 해석하지 못했습니다."; } });
        const safeCam = String(item.camera_id || "camera").replace(/[^A-Za-z0-9_.-]/g, "_").slice(0, 48);
        const download = node("a", "원본 이미지 다운로드");
        download.className = "img-download";
        download.href = url;
        download.download = safeCam + "_" + image.image_name;
        // figure.children[0]이 img인 기존 DOM 계약은 유지하고 다운로드는 캡션 뒤에 배치한다.
        figure.append(img, node("figcaption", image.image_name), download);
        byId("images").append(figure);
      }
      if (item.images.length && !imageDecodeFailed) byId("detail-status").textContent = "상세·이미지 SHA 확인 완료 · 현재 실시간 영상이 아닙니다.";
    } catch (error) {
      if (operation.id === generation) {
        clearDetail(); byId("detail-status").textContent = error.name === "AbortError" ? "상세 조회 시간이 초과되었습니다." : error.message;
      }
    } finally { if (operation.id === generation) { busy = false; controls(); } }
  }
  function applyPreset(daysAgo) {
    if (daysAgo === null) {
      byId("date-from").value = "";
      byId("date-to").value = "";
    } else {
      byId("date-from").value = kstDateString(daysAgo);
      byId("date-to").value = kstDateString(0);
    }
    filters = readFilters();
    if (token) loadList(0);
  }
  byId("connect-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const candidate = byId("token").value.trim();
    const savedPending = pendingRecordId;
    disconnect();
    pendingRecordId = savedPending;
    if (location.protocol !== "https:" && !["localhost", "127.0.0.1", "[::1]"].includes(location.hostname)) {
      status("원격 조회는 HTTPS 연결에서만 사용할 수 있습니다.", true); return;
    }
    if (!/^[A-Za-z0-9_-]{32,256}$/.test(candidate)) { status("올바른 조회 토큰을 입력하세요.", true); return; }
    token = candidate; filters = readFilters(); loadList(0);
  });
  byId("filter-form").addEventListener("submit", (event) => {
    event.preventDefault(); filters = readFilters(); loadList(0);
  });
  byId("preset-today")?.addEventListener("click", () => applyPreset(0));
  byId("preset-3d")?.addEventListener("click", () => applyPreset(2));
  byId("preset-7d")?.addEventListener("click", () => applyPreset(6));
  byId("preset-all")?.addEventListener("click", () => applyPreset(null));
  byId("export-csv")?.addEventListener("click", () => exportCsv());
  byId("disconnect").addEventListener("click", () => { disconnect(); byId("token").focus(); });
  byId("previous").addEventListener("click", () => loadList(Math.max(0, offset - 50)));
  byId("next").addEventListener("click", () => loadList(offset + 50));
  // 상위 콘솔의 동일 출처 메시지(카메라 목록 동기화·위험 알림 바로가기)만 수용한다.
  window.addEventListener("message", (event) => {
    if (!event || !location.origin || event.origin !== location.origin) return;
    const msg = event.data;
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "set-cameras") {
      setCameraOptions(msg.cameras);
    } else if (msg.type === "open-record" && typeof msg.record_id === "string" && recordPattern.test(msg.record_id)) {
      if (token && !busy) {
        loadDetail(msg.record_id, null);
      } else {
        pendingRecordId = msg.record_id;
      }
    }
  });
  window.addEventListener("pagehide", () => disconnect());
})();
