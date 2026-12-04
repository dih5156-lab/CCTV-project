import {createAutomaticModeClient, mountAutomaticMode, sameOriginModeRequest} from './automatic-mode.mjs';
// 브라우저에는 별도 운영자 토큰만 두고 제어기 비밀은 서버에서만 사용한다.
// 지정 관제PC CIDR(data-operator-auto="enabled")에서는 수동 토큰 대신 확인 창으로 오조작을 방지한다.
let token = '';
const input = document.querySelector('#automatic-operator-token');
const connectButton = document.querySelector('#automatic-connect');
const isTrustedOperator = () => document.body?.dataset?.operatorAuto === 'enabled';
const client = createAutomaticModeClient({
  request: sameOriginModeRequest(() => token, fetch, {allowTrusted: isTrustedOperator}),
});
const panel = mountAutomaticMode(document.querySelector('#automatic-mode-panel'), client, {
  confirmChange(enabled) {
    if (typeof globalThis.confirm !== 'function') return true;
    const label = enabled ? 'ON(자동 인계 활성화)' : 'OFF(신규 자동 인계 차단)';
    return globalThis.confirm(`공용 자동 오케스트레이션을 ${label} 상태로 전환하시겠습니까?`);
  },
});
if (isTrustedOperator()) {
  if (input) input.placeholder = '지정 관제PC 자동 인증 (토큰 불필요)';
  if (connectButton) connectButton.textContent = '상태 조회 (자동 인증)';
}
connectButton.onclick = async () => {
  token = input.value;
  input.value = '';
  await panel.refresh();
};
addEventListener('pagehide', () => { token = ''; input.value = ''; });
