/* 원문은 textContent로만 표시하고 토큰·이미지는 페이지 수명 안에서만 보관한다. */
(() => {
  "use strict";
  const byId = (id) => document.getElementById(id);
  const prefix = "/api/v1/archive/events";
  const recordPattern = /^[a-f0-9]{32}:[1-9][0-9]{0,9}$/;
  let token = "", offset = 0, total = 0, generation = 0, controller = null, busy = false;
  let filters = {camera: "", type: ""};
  function readFilters() {
    return {camera: byId("camera-filter").value.trim(), type: byId("type-filter").value,
      from: byId("date-from").value, to: byId("date-to").value};
  }
  const imageURLs = new Set();
  const text = (value) => value === null || value === undefined || value === "" ? "미상" : String(value);
  const date = (value) => {
    if (!value) return "미상";
    const parsed = new Date(value);
    return Number.isNaN(parsed.getTime()) ? "미상" : parsed.toLocaleString("ko-KR", {timeZone: "Asia/Seoul", hour12: false});
  };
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
    controller = null; token = ""; busy = false; offset = 0; total = 0;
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
    // timeout은 본문 수신까지 포함한다. 모든 요청은 동일 출처·고정 경로만 사용한다.
    const timer = setTimeout(() => { if (operation.id === generation) controller.abort(); }, 10000);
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
    try {
      const data = await request(prefix + "?" + query, operation);
      if (operation.id !== generation) return;
      if (!Array.isArray(data.items) || data.items.length > 50 || !Number.isSafeInteger(data.total) || data.total < 0 ||
          !data.scope || typeof data.scope.truncated !== "boolean") throw new Error("목록 형식 오류");
      const rows = data.items.map((item) => {
        if (!recordPattern.test(item.record_id)) throw new Error("사건 식별자 오류");
        const row = node("tr");
        for (const value of [date(item.stored_at), item.camera_id, item.event_type, item.event_id]) row.append(node("td", value));
        const cell = node("td"), button = node("button", "상세");
        button.type = "button"; button.className = "secondary";
        button.addEventListener("click", () => loadDetail(item.record_id, item.incident));
        cell.append(button); row.append(cell); return row;
      });
      offset = nextOffset; total = data.total;
      byId("event-rows").replaceChildren(...rows);
      byId("empty").textContent = rows.length ? "" : "이 조회 범위에 보관된 사건이 없습니다.";
      byId("scope").textContent = "사건 기준 검색 결과 " + total + "건 · 기간은 대표 기록의 보관일 기준";
      byId("page").textContent = total ? (offset + 1) + "–" + (offset + rows.length) + " / " + total : "0건";
      byId("last-success").textContent = "마지막 목록 조회: " + date(new Date().toISOString());
      status("목록 조회 완료 · 보관 확인과 알림 전달은 별개입니다.");
    } catch (error) {
      if (operation.id === generation) status((error.name === "AbortError" ? "조회 시간이 초과되었습니다." : error.message) + " 이전 목록은 최신 상태가 아닙니다.", true);
    } finally { if (operation.id === generation) { busy = false; controls(); } }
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
      const fields = [["카메라", item.camera_id], ["사건 종류", item.event_type], ["사건 ID", item.event_id],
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
        figure.append(img, node("figcaption", image.image_name)); byId("images").append(figure);
      }
      if (item.images.length && !imageDecodeFailed) byId("detail-status").textContent = "상세·이미지 SHA 확인 완료 · 현재 실시간 영상이 아닙니다.";
    } catch (error) {
      if (operation.id === generation) {
        clearDetail(); byId("detail-status").textContent = error.name === "AbortError" ? "상세 조회 시간이 초과되었습니다." : error.message;
      }
    } finally { if (operation.id === generation) { busy = false; controls(); } }
  }
  byId("connect-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const candidate = byId("token").value.trim(); disconnect();
    if (location.protocol !== "https:" && !["localhost", "127.0.0.1", "[::1]"].includes(location.hostname)) {
      status("원격 조회는 HTTPS 연결에서만 사용할 수 있습니다.", true); return;
    }
    if (!/^[A-Za-z0-9_-]{32,256}$/.test(candidate)) { status("올바른 조회 토큰을 입력하세요.", true); return; }
    token = candidate; filters = readFilters(); loadList(0);
  });
  byId("filter-form").addEventListener("submit", (event) => {
    event.preventDefault(); filters = readFilters(); loadList(0);
  });
  byId("disconnect").addEventListener("click", () => { disconnect(); byId("token").focus(); });
  byId("previous").addEventListener("click", () => loadList(Math.max(0, offset - 50)));
  byId("next").addEventListener("click", () => loadList(offset + 50));
  window.addEventListener("pagehide", () => disconnect());
})();
