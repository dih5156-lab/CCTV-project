import {createAutomaticModeClient, mountAutomaticMode, sameOriginModeRequest} from './automatic-mode.mjs';
// 브라우저에는 별도 운영자 토큰만 두고 제어기 비밀은 서버에서만 사용한다.
let token = '';
const input = document.querySelector('#automatic-operator-token');
const client = createAutomaticModeClient({request:sameOriginModeRequest(() => token)});
const panel = mountAutomaticMode(document.querySelector('#automatic-mode-panel'), client);
document.querySelector('#automatic-connect').onclick = async () => {
  token = input.value;
  input.value = '';
  await panel.refresh();
};
addEventListener('pagehide', () => { token = ''; input.value = ''; });
