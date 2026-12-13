// EP02 본 녹화: 새 프로필 VS Code를 띄워 대본 실습 ②~④를 실제로 진행하고, 창 화면을 프레임(JPEG)+시각으로 기록한다.
// 사용: node take.mjs <출력폴더>
import { createRequire } from 'node:module';
import { mkdirSync, writeFileSync, copyFileSync, readFileSync, existsSync, rmSync } from 'node:fs';
import { createHash } from 'node:crypto';
import path from 'node:path';
const S = 'C:/Users/yenini/AppData/Local/Temp/claude/C--Users-yenini/09dc4f70-2f13-4211-aad3-c1e8c0736512/scratchpad';
const { _electron } = createRequire(S + '/rec/x.js')('playwright');
const OUT = path.resolve(process.argv[2] || 'take');
const DIR = 'C:\\Users\\yenini\\OneDrive\\바탕 화면\\my-portfolio';
const FILE = DIR + '\\index.html';
const PROMPT = '자기소개 맨 끝에 "요즘은 AI와 함께 이 포트폴리오를 조금씩 키우고 있습니다." 한 문장만 추가해줘. 다른 데는 건드리지 마.';
rmSync(OUT, { recursive: true, force: true });
mkdirSync(OUT + '/frames', { recursive: true }); mkdirSync(OUT + '/snaps', { recursive: true });
const UD = OUT + '/ud', EXT = OUT + '/ext';
mkdirSync(UD + '/User', { recursive: true });
// 화면에 안 보이는 설정만: 확대(글자 크게), 터미널 프로필(claude 함수), 업데이트·텔레메트리 끔, 터미널 DOM 렌더러(글자 읽기용)
writeFileSync(UD + '/User/settings.json', JSON.stringify({
  'window.zoomLevel': 1,
  'update.mode': 'none',
  'window.commandCenter': false,
  'workbench.startupEditor': 'none',
  'workbench.welcomePage.walkthroughs.openOnInstall': false,
  'workbench.tips.enabled': false,
  'editor.stickyScroll.enabled': false,
  'telemetry.telemetryLevel': 'off',
  'terminal.integrated.gpuAcceleration': 'off',
  'terminal.integrated.defaultProfile.windows': 'PowerShell EP',
  'terminal.integrated.profiles.windows': { 'PowerShell EP': { path: 'powershell.exe', args: ['-NoLogo', '-NoExit', '-ExecutionPolicy', 'Bypass', '-File', S + '/rec/init.ps1'] } },
}, null, 2));

const env = Object.fromEntries(Object.entries(process.env).filter(([k]) => !/^CLAUDE_?CODE|^ELECTRON_RUN_AS_NODE|^VSCODE_|^TERM_PROGRAM/.test(k)));
const app = await _electron.launch({ executablePath: 'C:/Users/yenini/AppData/Local/Programs/Microsoft VS Code/Code.exe',
  args: [`--user-data-dir=${UD}`, `--extensions-dir=${EXT}`], env, timeout: 90000 });
let win = await app.firstWindow();
const T0 = Date.now() / 1000;
const marks = []; const frames = [];
const mark = n => { const t = Date.now() / 1000 - T0; marks.push([n, +t.toFixed(3)]); console.log(t.toFixed(2), n); };
const sleep = ms => new Promise(r => setTimeout(r, ms));

/* 프레임 기록: 화면이 바뀔 때마다 JPEG 한 장 */
let fn = 0;
async function cast(page){
  const cdp = await page.context().newCDPSession(page);
  cdp.on('Page.screencastFrame', async f => {
    const name = `f${String(fn++).padStart(6, '0')}.jpg`;
    writeFileSync(`${OUT}/frames/${name}`, Buffer.from(f.data, 'base64'));
    frames.push([+(f.metadata.timestamp - T0).toFixed(4), name]);
    cdp.send('Page.screencastFrameAck', { sessionId: f.sessionId }).catch(() => {});
  });
  await cdp.send('Page.startScreencast', { format: 'jpeg', quality: 92, maxWidth: 2400, maxHeight: 1350, everyNthFrame: 1 });
  return cdp;
}
/* 화면에 보이는 마우스 포인터(스크린캐스트엔 OS 포인터가 안 찍힘) */
// 터미널에 나오면 가릴 단어(회사 조직명 등). 저장소에 적지 않으려고 환경변수 REDACT_WORDS(쉼표로 구분)에서 읽는다
const RW = (process.env.REDACT_WORDS || '').split(',').map(x => x.trim()).filter(Boolean).sort((a, b) => b.length - a.length)
  .map(x => '(?<![A-Za-z])' + x.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + '(?![A-Za-z])');
const CURSOR = `(() => { if (document.getElementById('ep-cur')) return;
  const d = document.createElement('div'); d.id = 'ep-cur';
  /* VS Code는 Trusted Types를 켜 둬서 innerHTML을 못 쓴다 → 요소를 직접 만든다 */
  const NS = 'http://www.w3.org/2000/svg', sv = document.createElementNS(NS, 'svg'), pa = document.createElementNS(NS, 'path');
  [['width', '26'], ['height', '34'], ['viewBox', '0 0 44 56']].forEach(([k, v]) => sv.setAttribute(k, v));
  [['d', 'M4 3l0 42 11-10 8 17 8-4-8-16 15-1z'], ['fill', '#fff'], ['stroke', '#111'], ['stroke-width', '3'], ['stroke-linejoin', 'round']].forEach(([k, v]) => pa.setAttribute(k, v));
  sv.appendChild(pa); d.appendChild(sv);
  Object.assign(d.style, { position: 'fixed', left: '-100px', top: '-100px', zIndex: 2147483647, pointerEvents: 'none', transition: 'none', filter: 'drop-shadow(0 2px 3px rgba(0,0,0,.5))' });
  document.documentElement.appendChild(d);
  const RW = ${JSON.stringify(RW)}.map(x => new RegExp(x, 'g'));
  const red = n => { let v = n.nodeValue, w = v; for (const r of RW) w = w.replace(r, m => '░'.repeat(m.length)); if (w !== v) n.nodeValue = w; };
  const walk = r => { const it = document.createTreeWalker(r, NodeFilter.SHOW_TEXT); let n; while ((n = it.nextNode())) red(n); };
  new MutationObserver(ms => { for (const m of ms){ const t = m.target; if (!(t.nodeType === 3 ? t.parentElement : t)?.closest?.('.xterm-rows, .xterm-accessibility')) continue; if (t.nodeType === 3) red(t); else walk(t); } }).observe(document.documentElement, { subtree: true, childList: true, characterData: true });
  addEventListener('mousemove', e => { d.style.left = (e.clientX - 3) + 'px'; d.style.top = (e.clientY - 2) + 'px'; }, true);
})()`;
async function prepPage(page){ await page.waitForLoadState('domcontentloaded'); await page.evaluate(CURSOR).catch(() => {}); }
let mx = 700, my = 420;
async function moveTo(loc, o = {}){
  let b = null; for (let k = 0; k < 15 && !b; k++){ b = await loc.boundingBox().catch(() => null); if (!b) await sleep(200); } if (!b) throw new Error('no box');
  const x = b.x + (o.dx ?? b.width / 2), y = b.y + (o.dy ?? b.height / 2);
  await win.mouse.move(x, y, { steps: o.steps || 22 }); mx = x; my = y; await sleep(o.pause ?? 250);
}
async function click(loc, o){ await moveTo(loc, o); await win.mouse.down(); await sleep(70); await win.mouse.up(); }
const mi = re => win.locator('.monaco-menu .action-menu-item:visible').filter({ hasText: re }).first();
/* 위쪽 메뉴: 버튼 클릭 → 아래로 먼저 내려간 뒤 옆으로(대각선으로 가면 옆 메뉴가 열린다) */
async function menuPick(label, re, o = {}){
  const btn = win.locator(`.menubar-menu-button[aria-label="${label}"]`).first();
  await click(btn); await sleep(1000);
  const bb = await btn.boundingBox();
  const it = mi(re); const ib = await it.boundingBox();
  const y = ib.y + ib.height / 2;
  await win.mouse.move(bb.x + bb.width / 2, y, { steps: 10 }); await sleep(150);
  await win.mouse.move(ib.x + Math.min(90, ib.width / 2), y, { steps: 14 }); mx = ib.x + Math.min(90, ib.width / 2); my = y;
  await sleep(o.hover ?? 600);
  if (o.mark) mark(o.mark);
  await win.mouse.down(); await sleep(70); await win.mouse.up();
}
const rows = async () => (await win.locator('.terminal-wrapper.active .xterm-rows, .xterm-rows').last().innerText().catch(() => '')).replace(/\u00a0/g, ' ');
async function waitRows(re, ms = 60000){ const t = Date.now(); while (Date.now() - t < ms){ const r = await rows(); if (re.test(r)) return r; await sleep(300); } throw new Error('timeout ' + re); }
const hash = () => createHash('md5').update(readFileSync(FILE)).digest('hex');
function snap(name){ mkdirSync(`${OUT}/snaps/${name}`, { recursive: true }); copyFileSync(FILE, `${OUT}/snaps/${name}/index.html`); }

async function main(){
  await app.evaluate(({ BrowserWindow }) => { const w = BrowserWindow.getAllWindows()[0]; w.setContentSize(1600, 900); w.center(); });
  await win.addInitScript(`addEventListener('DOMContentLoaded', () => ${CURSOR.replace(/^\(\(\) => /, '(() => ')})`).catch(e => console.log('init fail', e.message));
  await prepPage(win); await cast(win);
  /* 다시 로드(폴더 열기 등)되면 포인터·기록을 다시 붙인다 */
  win.on('load', async () => { await prepPage(win); await cast(win); await win.mouse.move(mx, my); });
  app.on('window', async p => { mark('new_window'); win = p; await prepPage(p); await cast(p); });
  // 파일 선택 창(운영체제 창이라 기록에 안 찍힘)은 고를 경로를 바로 돌려주게 한다
  await app.evaluate(({ dialog }, p) => { globalThis.__ep_pick = p; dialog.showOpenDialog = async () => ({ canceled: false, filePaths: [globalThis.__ep_pick] }); }, DIR);
  await sleep(3000); await win.mouse.move(mx, my, { steps: 5 });
  mark('vscode_first'); await sleep(5000);
  /* 첫 실행 안내 창들: 로그인 권유 → 건너뛰기, 테마 고르기(Make It Yours) → 닫기 */
  for (let i = 0, quiet = 0; i < 40 && quiet < 8; i++){
    const skip = win.getByText('Continue without Signing In').first();
    const mk = win.getByText('Make It Yours').first();
    if (await skip.isVisible().catch(() => false)){ await sleep(1500); await click(skip); mark('skip_signin'); await sleep(1800); quiet = 0; continue; }
    if (await mk.isVisible().catch(() => false)){ await sleep(2500); mark('make_it_yours_esc'); await win.keyboard.press('Escape'); await sleep(1500); quiet = 0; continue; }
    quiet++; await sleep(400);
  }

  /* 오른쪽 Chat 창 닫기 */
  const chatX = win.locator('.part.auxiliarybar .action-label[aria-label*="Hide"], .part.auxiliarybar .action-label[aria-label*="Close"]').first();
  if (await chatX.count()){ await click(chatX); mark('chat_closed'); } else { await win.keyboard.press('Control+Alt+B'); mark('chat_closed_key'); }
  await sleep(1500);

  /* ③ File → Open Folder... */
  mark('file_menu');
  for (let k = 0; k < 3; k++){
    await menuPick('File', /^Open Folder/, { hover: 700, mark: 'open_folder' });
    const ok = await win.getByRole('treeitem', { name: /index\.html/ }).first().waitFor({ timeout: 12000 }).then(() => true).catch(() => false);
    if (ok) break; mark('open_folder_retry'); await win.keyboard.press('Escape'); await sleep(1500);
  }
  await win.waitForEvent('load', { timeout: 30000 }).catch(() => {});
  await sleep(2500);
  const item = win.getByRole('treeitem', { name: /index\.html/ }).first();
  await item.waitFor({ timeout: 30000 });
  await prepPage(win); await win.mouse.move(mx + 1, my); console.log('cursor', await win.evaluate(() => !!document.getElementById('ep-cur')));
  mark('folder_opened'); await sleep(3000);
  const chatX2 = win.locator('.part.auxiliarybar .action-label[aria-label*="Hide"]:visible, .part.auxiliarybar .action-label[aria-label*="Close"]:visible').first();
  if (await chatX2.isVisible().catch(() => false)){ try { await click(chatX2); mark('chat_closed2'); await sleep(1500); } catch { await win.keyboard.press('Control+Alt+B'); mark('chat2_key'); } }
  await sleep(2000);
  mark('click_index'); await click(item, { pause: 400 }); await sleep(800);
  await win.locator('.monaco-editor .view-lines').first().waitFor();
  mark('editor_open'); await sleep(6000);

  /* 찾기 → 보기 → 구경하기 */
  mark('find'); await win.keyboard.press('Control+F'); await sleep(900);
  await win.keyboard.type('프로젝트 보기', { delay: 160 }); await sleep(1800);
  mark('found'); await win.keyboard.press('Escape'); await sleep(900);
  await win.keyboard.press('ArrowRight'); await sleep(500);
  mark('edit'); await win.keyboard.press('Backspace'); await sleep(260); await win.keyboard.press('Backspace'); await sleep(500);
  await win.keyboard.type('구경하기', { delay: 190 });
  mark('edited'); await sleep(3500);
  mark('save'); await win.keyboard.press('Control+S'); await sleep(1500);
  if (!readFileSync(FILE, 'utf-8').includes('프로젝트 구경하기')) throw new Error('save failed');
  snap('step01'); mark('saved'); await sleep(3000);

  /* ④ Terminal → New Terminal */
  mark('term_menu');
  await menuPick('Terminal', /^New Terminal\s*Ctrl/, { hover: 700, mark: 'new_terminal' });
  await sleep(2500);
  if (!(await win.locator('.monaco-dialog-box').count()) && !(await win.locator('.xterm').count())){ mark('new_terminal_key'); await win.keyboard.press('Control+Shift+Backquote'); }
  /* VS Code 폴더 신뢰 창 */
  const trustBtn = win.locator('.monaco-dialog-box .monaco-button', { hasText: /Trust/ }).first();
  try { await trustBtn.waitFor({ timeout: 6000 }); mark('vsc_trust_dialog');
    writeFileSync(OUT + '/vsc_trust.txt', await win.locator('.monaco-dialog-box').first().innerText());
    await sleep(4500); await moveTo(trustBtn); await sleep(900); mark('vsc_trust_click'); await win.mouse.down(); await sleep(70); await win.mouse.up();
  } catch { mark('vsc_trust_none'); }
  await waitRows(/my-portfolio>/, 40000); mark('term_ready'); await sleep(2000);
  const pb = await win.locator('.part.panel').first().boundingBox();
  const sy = await win.evaluate(py => { const c = [...document.querySelectorAll('.monaco-sash.horizontal')].map(e => e.getBoundingClientRect()).filter(r => r.width > 200 && Math.abs(r.y + r.height / 2 - py) < 8); return c.length ? c[0].y + c[0].height / 2 : null; }, pb ? pb.y : 0);
  console.log('sash', sy, pb && pb.y);
  if (pb && sy){ const x = pb.x + pb.width * .55; await win.mouse.move(x, sy, { steps: 18 }); await sleep(400); await win.mouse.down();
    await win.mouse.move(x, 395, { steps: 26 }); await win.mouse.up(); mx = x; my = 395; mark('panel_resized'); }
  await sleep(800);
  /* 편집 화면을 버튼 줄(213)과 자기소개 끝(226)이 함께 보이게 한 줄씩 내린다 */
  const topLine = () => win.evaluate(() => { const ed = document.querySelector('.part.editor .monaco-editor .overflow-guard'); if (!ed) return -1; const R = ed.getBoundingClientRect();
    const ns = [...ed.querySelectorAll('.margin .line-numbers')].map(e => [e.getBoundingClientRect(), +e.textContent.trim()]).filter(([r, n]) => n && r.y >= R.y - 2 && r.bottom <= R.bottom + 2).sort((a, b) => a[0].y - b[0].y); return ns.length ? ns[0][1] : -1; });
  await win.keyboard.press('Control+1'); await sleep(500);   // 편집 화면으로 초점(커서 위치는 그대로)
  console.log('top before', await topLine());
  for (let k = 0, tl; k < 40 && (tl = await topLine()) >= 0 && tl < 211; k++){ await win.keyboard.press('Control+ArrowDown'); await sleep(90); }
  console.log('top line', await topLine());
  mark('editor_scrolled'); await sleep(2000);
  await win.locator('.xterm-helper-textarea').last().focus();
  mark('type_claude'); await win.keyboard.type('claude', { delay: 170 }); await sleep(600);
  mark('claude_enter'); await win.keyboard.press('Enter');
  /* Claude Code 첫 화면들 */
  const t0 = Date.now(); let trusted = false;
  while (Date.now() - t0 < 60000){
    const r = await rows();
    if (/terminal setup/i.test(r) && !marks.find(m => m[0] === 'term_setup')){
      writeFileSync(OUT + '/term_setup.txt', r); mark('term_setup'); await sleep(3500);
      // 1번(추천 설정)은 이 PC의 실제 VS Code 설정 파일을 바꾸므로 2번을 고른다(decision.md)
      await win.keyboard.press('ArrowDown'); await sleep(900); await win.keyboard.press('Enter'); mark('term_setup_no'); await sleep(2000); continue;
    }
    if (/trust this folder/i.test(r)){ writeFileSync(OUT + '/claude_trust.txt', r); mark('claude_trust'); await sleep(5500);
      mark('trust_down'); await win.keyboard.press('ArrowDown'); await sleep(1500);
      mark('trust_yes'); await win.keyboard.press('Enter'); trusted = true; break; }
    if (/auto mode|for shortcuts|\? for/i.test(r)) { mark('no_trust_screen'); break; }
    await sleep(300);
  }
  await waitRows(/auto mode|for shortcuts/i, 60000); mark('claude_ready');
  console.log('cursor', await win.evaluate(() => !!document.getElementById('ep-cur')), 'redacted', /░/.test(await rows()));
  writeFileSync(OUT + '/claude_ready.txt', await rows()); await sleep(5000);

  /* 부탁 붙여 넣기 */
  await app.evaluate(({ clipboard }, t) => clipboard.writeText(t), PROMPT);
  mark('paste'); await win.keyboard.press('Control+V'); await sleep(3500);
  const h0 = hash();
  mark('prompt_sent'); await win.keyboard.press('Enter');
  const t1 = Date.now(); let changed = null;
  while (Date.now() - t1 < 300000){
    if (!changed && hash() !== h0){ changed = Date.now(); mark('file_changed'); }
    const r = await rows();
    if (changed && /\S+ed for \d+(m \d+)?s/.test(r) ){ mark('claude_done'); break; }
    await sleep(400);
  }
  writeFileSync(OUT + '/claude_done.txt', await rows());
  await sleep(6000); snap('final'); mark('after_done');

  /* 1편 하신 분(A): 다시 켜면 바로 입력칸 */
  await win.keyboard.type('/exit', { delay: 140 }); await sleep(500); await win.keyboard.press('Enter'); mark('exit1');
  await waitRows(/my-portfolio>\s*$/m, 20000).catch(() => {}); await sleep(2000);
  await win.keyboard.type('claude', { delay: 150 }); await sleep(500); mark('claude2_enter'); await win.keyboard.press('Enter');
  await waitRows(/auto mode|for shortcuts/i, 60000).catch(() => {}); mark('claude2_ready'); await sleep(5000);
  await win.keyboard.type('/exit', { delay: 140 }); await sleep(500); await win.keyboard.press('Enter'); mark('exit2'); await sleep(3000);

  /* 막히는 곳 3: 파일만 열었을 때 터미널 위치 */
  await app.evaluate(({}, p) => { globalThis.__ep_pick = p; }, FILE);
  mark('close_folder');
  await menuPick('File', /^Close Folder/);
  await win.waitForEvent('load', { timeout: 30000 }).catch(() => {}); await sleep(3500);
  await prepPage(win); await win.mouse.move(mx + 1, my);
  mark('open_file');
  await menuPick('File', /^Open File/); await sleep(3500);
  mark('file_only'); await sleep(3000);
  await menuPick('Terminal', /^New Terminal\s*Ctrl/);
  await sleep(6000); writeFileSync(OUT + '/fileonly_term.txt', await rows()); mark('file_only_term'); await sleep(4000);

  /* VS Code 확장 검색(설치는 안 누름) */
  mark('ext_view'); await win.keyboard.press('Control+Shift+X'); await sleep(1500);
  await win.keyboard.type('Claude Code', { delay: 120 }); await sleep(7000); mark('ext_result'); await sleep(2500);
}
try { await main(); mark('end'); }
catch (e) { console.error('ERR', e.message); mark('error'); await win.screenshot({ path: OUT + '/error.png' }).catch(() => {}); }
finally {
  frames.sort((a, b) => a[0] - b[0]);
  writeFileSync(OUT + '/events.json', JSON.stringify({ marks, frames }, null, 1));
  await app.close().catch(() => {});
}
