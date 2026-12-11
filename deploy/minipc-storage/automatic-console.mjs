import {createAutomaticModeClient, mountAutomaticMode, sameOriginModeRequest} from './automatic-mode.mjs';

const input = document.querySelector('#automatic-operator-token');
const summary = document.querySelector('#automatic-mode-summary');
const disclosure = document.querySelector('#automatic-mode-disclosure');
const trusted = () => document.body?.dataset?.operatorAuto === 'enabled';
let reader = '', operator = '', generation = 0;

function mount() {
  const current = ++generation;
  const client = createAutomaticModeClient({
    request: sameOriginModeRequest(() => trusted() ? '' : operator || reader, fetch, {allowTrusted: trusted}),
  });
  return mountAutomaticMode(document.querySelector('#automatic-mode-panel'), client, {
    canChange: () => trusted() || Boolean(operator),
    onStatus(label, style) {
      if (generation === current) { summary.textContent = label; summary.className = style; }
    },
    confirmChange(enabled) {
      return globalThis.confirm?.(`공용 자동 인계를 ${enabled ? 'ON' : 'OFF'} 상태로 전환하시겠습니까?`) === true;
    },
  });
}

let panel = mount();
if (trusted()) panel.refresh();
disclosure.ontoggle = () => { if (disclosure.open && (trusted() || operator || reader)) panel.refresh(); };

// 조회 세션을 교체하면 이전 운영 권한과 지연 응답도 함께 폐기한다.
export function setReaderToken(next) {
  if (next && next === reader) return;
  reader = next;
  operator = '';
  input.value = '';
  panel = mount();
  if (next) return panel.refresh();
}
document.querySelector('#automatic-connect').onclick = () => {
  operator = input.value.trim();
  input.value = '';
  return panel.refresh();
};
addEventListener('pagehide', () => setReaderToken(''));
