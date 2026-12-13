/* EP02 롱폼 v1 — 장면별 연출. 시각은 멘트 자리(ls/le/lm) 기준, 녹화 시각은 rec2/take_final/events.json 기준(초) */
'use strict';
window.SCENES = {};
const SC = window.SCENES;
const PNL = { x: 160, y: 100, w: 1600, h: 900 };          // 녹화 창 기본 자리(16:9)
const BRW = { x: 250, y: 100, w: 1420, h: 756 };
const persp = e => gsap.set(e, { transformPerspective: 2200 });
function shellLine(parent, o = {}){       // EP01 장면에서 가져옴
  const s = el('div', 'shell', `<span class="dir">my-portfolio</span><span class="sym"> $ </span><span class="cmd"></span><i class="blk"></i>`, parent);
  if (o.top != null) s.style.top = o.top + 'px';
  return { root: s, cmd: $('.cmd', s), blk: $('.blk', s) };
}
const FULL = [1200, 675, 1];                              // 녹화 화면 전체
/* 녹화 좌표(2400×1350) — 화면에서 잰 값 */
const B = {
  fileMenu: [92, 4, 120, 50], openFolder: [110, 292, 495, 40], explorerRoot: [104, 120, 175, 36], explorerIndex: [96, 163, 520, 40],
  sidebar: [86, 62, 538, 1232], editorTop: [636, 150, 1760, 560], terminal: [630, 722, 1764, 568], editorFull: [636, 150, 1760, 1140],
  tab: [636, 62, 210, 44], line213pre: [838, 702, 700, 32], btnText213pre: [1274, 702, 214, 32],
  line213: [838, 224, 700, 32], line226: [858, 669, 682, 32],
  termBtn: [520, 2, 122, 52], newTerm: [520, 56, 560, 44],
  trustRead: [676, 1004, 856, 32], trustPath: [678, 910, 660, 32], noExit: [676, 1096, 154, 32], yesTrust: [676, 1127, 340, 32],
  hdrPath: [818, 880, 460, 30], hdrMy: [1108, 880, 170, 30], prompt: [664, 1001, 1680, 32], promptTail: [2034, 1001, 304, 32],
  autoPre: [700, 1066, 214, 32], autoPost: [700, 1188, 214, 32], psFolder: [664, 786, 752, 32], psHome: [120, 786, 286, 32],
  extTop: [104, 186, 510, 128], signinSkip: [1676, 1100, 320, 52],
};
const C = b => [b[0] + b[2] / 2, b[1] + b[3] / 2];
/* 공통: 녹화 창 */
function rec(o){ return makeRec(Object.assign({}, PNL, o)); }
function tag(html, x, y, cls = '', parent = W){ const e = el('div', 'tag ' + cls, html, parent); css(e, { left: x + 'px', top: y + 'px' }); gsap.set(e, { opacity: 0 }); return e; }
function tagIn(e, at, out){ ft(e, { opacity: 0, y: 18, scale: .94 }, { opacity: 1, y: 0, scale: 1 }, at, .4, 'back.out(1.7)'); if (out != null) ft(e, { opacity: 1 }, { opacity: 0 }, out, .3, 'power1.in'); }
function keyset(groups, x, y, parent = HUD){ const k = makeKeys(parent, { x, y, groups }); gsap.set(k.root, { opacity: 0 }); return k; }
function keyShow(k, at, dur){ fadeIn(k.root, at, .35, { dy: 20 }); if (dur) fadeOut(k.root, at + dur, .3, { dy: 10 }); }
/* 브라우저: 레이어를 겹쳐 두고 투명도로 바꾼다 */
function browser(o){
  const b = makeBrowser(W, Object.assign({ mode: 'fade' }, o));
  b.layers.forEach((l, i) => { if (i > 0) gsap.set(l, { opacity: 0 }); });
  b.swap = (i, at) => ft(b.layers[i], { opacity: 0 }, { opacity: 1 }, at + .35, .25, 'none');
  return b;
}
/* 브라우저 카드 안 페이지 좌표 → 화면 좌표 (보기 상태 V를 고정했을 때) */
function pagePt(b, V, x, y){ const s = b.k * V.z; return [b.x + b.vw / 2 - V.cx * s + x * s, b.y + 78 - V.top * s + y * s, s]; }
function ringAt(b, V, box, at, out, cls = ''){
  const [x, y, s] = pagePt(b, V, box[0], box[1]);
  const r = el('div', 'rring ' + cls, null, W);
  css(r, { position: 'absolute', left: (x - 14) + 'px', top: (y - 12) + 'px', width: (box[2] * s + 28) + 'px', height: (box[3] * s + 24) + 'px',
    border: '5px solid #E2825A', borderRadius: '18px', boxShadow: '0 0 24px rgba(226,130,90,.55)' });
  ft(r, { opacity: 0, scale: 1.12 }, { opacity: 1, scale: 1 }, at, .4, 'back.out(1.6)');
  if (out != null) ft(r, { opacity: 1 }, { opacity: 0 }, out, .3, 'none');
  return r;
}

/* ===================== 0:00 훅 ===================== */
SC.e01 = () => {
  const R = makeRec({ x: 64, y: 150, w: 1232, h: 693, map: [
      [0, 84.9], [2.5, 87.2], [2.51, 89.7], [3.7, 90.9],            // 내 손: '구경하기' 타이핑 → 저장
      [ls(1) - .5, 90.9], [ls(1) - .49, 135.0], [ls(1) + .5, 136.1], [ls(1) + .51, 138.6], [ls(1) + .9, 139.0],   // AI: 붙여 넣기 → 엔터
      [ls(2) - .6, 147.6], [D, 148.4]],
    cam: [[0, 1180, 715, 1.55], [3.9, 1180, 715, 1.55], [ls(1) - .4, 1360, 720, 1.05], [ls(2) - 1.0, 1360, 720, 1.05], [ls(2) - .2, 1200, 470, 1.35]] });
  R.show(.05, .7);
  R.hl(.9, ls(1) - .7, B.btnText213pre);
  R.label(1.2, ls(1) - .7, C(B.btnText213pre).map((v, i) => i ? v - 26 : v), '내 손으로 한 줄');
  R.hl(ls(2) - .5, null, B.line226);
  R.label(ls(2) - .3, null, [C(B.line226)[0], B.line226[1] - 8], 'AI가 한 줄', { peri: true });
  const b = browser({ x: 1336, y: 200, w: 540, h: 590, pages: ['start', 'step01', 'final'] });
  persp(b.root); const bm = M(b.root, { opacity: 0, x: 40, rotationY: -12 });
  bm.to({ opacity: 1, x: 0, rotationY: -6 }, .3, 1.0, 'power3.out');
  b.viewInit({ cx: 640, top: 200, z: 2.0 });
  b.reload(3.75); b.swap(1, 3.75);
  b.view({ cx: 520, top: 470, z: 1.75 }, ls(2) - .8, .9);
  b.reload(ls(2) - .2); b.swap(2, ls(2) - .2);
  camInit({ s: 1 }); camTo({ s: 1.03 }, 0, D, 'sine.inOut');
};
SC.e02 = () => {
  const a = big('^IDE^가 뭔데?|뭐부터 깔아야 해?', { y: 400, size: 120 });
  bigIn(a, ls(0) - .1, { stagger: .1 });
  ft(a.el, { y: 0, scale: 1 }, { y: -120, scale: .7 }, ls(1) - .2, .8, 'power3.inOut');
  const s1 = big('설치에서 멈췄다면,|이 화면까지 *같이*', { y: 600, size: 70 });
  bigIn(s1, ls(1) + .2, { stagger: .07 });
  const s2 = big('설치도 처음부터', { y: 800, size: 46 }); s2.el.style.color = 'rgba(246,238,231,.62)'; s2.el.style.fontWeight = 500;
  bigIn(s2, ls(2), { stagger: .05 });
  camInit({ s: 1 }); camTo({ s: 1.04 }, 0, D, 'sine.inOut');
};

/* ===================== 0:30 오늘 배울 것 ===================== */
SC.e03 = () => {
  const b = browser(Object.assign({}, BRW, { pages: ['start'] }));
  persp(b.root); const m = M(b.root, { opacity: 0, scale: .92, rotationX: 10, y: 40 });
  m.to({ opacity: 1, scale: 1, rotationX: 0, y: 0 }, .05, 1.2, 'power3.out');
  const vh = b.vh / b.k, Hp = BOX.start.H;
  b.view({ top: Hp - vh }, 1.2, ls(1) - 1.4, 'sine.inOut');
  b.view({ top: 0 }, ls(1) - .2, 1.2, 'power2.inOut');
  ringAt(b, { cx: 640, top: 0, z: 1 }, BOX.start.btn, ls(1) + 1.3);
  const fc = el('span', 'fchip', ICON.fileSm + 'index.html <b style="color:var(--coral-l);margin-left:6px">한 장</b>', W);
  css(fc, { position: 'absolute', left: '1330px', top: '880px', zIndex: 6 }); gsap.set(fc, { opacity: 0 });
  ft(fc, { opacity: 0, y: 30, scale: .9 }, { opacity: 1, y: 0, scale: 1 }, ls(1) + .1, .5, 'back.out(1.7)');
  camInit({ s: 1.02 }); camTo({ s: 1 }, 0, 2.5, 'power2.out');
};
SC.e04 = () => {
  const ttl = big('오늘 배울 것', { x: 470, y: 230, size: 52, align: 'left' }); ttl.el.style.color = 'rgba(246,238,231,.62)'; ttl.el.style.fontWeight = 500;
  bigIn(ttl, ls(0) - .1);
  const L3 = makeList({ x: 470, y: 300, items: ['IDE와 터미널', '폴더와 파일', '설치하고 직접 고치기'], size: 68, rowH: 140 });
  L3.show(0, ls(1) + .05); L3.show(1, ls(2) + .05); L3.show(2, ls(3) + .05);
  camInit({ s: 1, x: 0, y: 10 }); camTo({ s: 1.05, y: -10 }, 0, D, 'sine.inOut');
};

/* ===================== 개념: VS Code = 작업실 ===================== */
SC.e08 = () => {
  const R = rec({ map: [[0, 119.6], [D, 119.6]] });
  R.show(.05, .7);
  const t1 = lm(1, .12), t2 = lm(1, .45), t3 = lm(1, .75);
  R.hl(t1, t2 - .1, B.sidebar, { pad: 0 }); R.label(t1 + .1, t2 - .1, [C(B.sidebar)[0], 560], '선반<small>파일 목록</small>', { side: 'bottom' });
  R.hl(t2, t3 - .1, B.editorTop, { pad: 0 }); R.label(t2 + .1, t3 - .1, [C(B.editorTop)[0], 430], '책상<small>보고 고치기</small>', { side: 'bottom' });
  R.hl(t3, null, B.terminal, { pad: 0, peri: true }); R.label(t3 + .1, null, [C(B.terminal)[0], 980], '창구<small>직원한테 말 걸기</small>', { side: 'bottom', peri: true });
  const t = tag('VS Code', 1640, 40, 'p'); tagIn(t, ls(0) + .3);
};
SC.e11 = () => {
  const f = makeFolder(W, { x: 460, y: 170, w: 1000, h: 560, name: 'my-portfolio' });
  const fm = M(f.root, { opacity: 0, scale: .94, y: 30 }); fm.to({ opacity: 1, scale: 1, y: 0 }, .05, .8, 'power3.out');
  const fi = f.addFile('index<b style="color:var(--coral-l)">.html</b>', 415, 120);
  const ext = $('b', fi);
  const tg1 = tag('종이 한 장 = 파일', 230, 760, 'c'); tagIn(tg1, lm(0, .25));
  const tg2 = tag('파일철 = 폴더', 1130, 90, 'p'); tagIn(tg2, lm(0, .6));
  ft(ext, { backgroundColor: 'rgba(226,130,90,0)', boxShadow: '0 0 0 0 rgba(226,130,90,0)' }, { backgroundColor: 'rgba(226,130,90,.25)', boxShadow: '0 0 0 4px rgba(226,130,90,.9)' }, ls(1) + .3, .4, 'power2.out');
  const tg3 = tag('꼬리표(확장자) = 브라우저용 설계도 표시', 960, 790, 'c'); gsap.set(tg3, { xPercent: -50 }); tagIn(tg3, ls(1) + .6);
  camInit({ s: 1 }); camTo({ s: 1.06, y: -10 }, 0, D, 'sine.inOut');
};
SC.e12 = () => {
  const R = rec({ map: [[0, 123.6], [D, 126.0]], cam: [[0, 1200, 900, 1.15], [ls(0) + .4, 1150, 980, 1.7]] });
  R.show(.05, .6);
  R.hl(ls(1) - .1, null, B.trustRead, { spot: true });
  R.label(ls(1) + .2, ls(2) - .1, [C(B.trustRead)[0], B.trustRead[1] - 4], '이 폴더의 파일을 읽고, 고치고, 실행할 수 있어요');
  R.hl(ls(2), null, B.trustPath, { peri: true });
};

/* ===================== 실습 ① Claude Code 설치 ===================== */
SC.e14 = () => {
  const a = big('준비물', { y: 380, size: 120 }); bigIn(a, ls(0) - .1); bigOut(a, ls(1) - .3);
  const lst = makeList({ x: 300, y: 210, items: ['무료 플랜으로는 못 써요', '유료 구독 · Console 계정<span class="s2">Pro, Max, Ultra, Team, Enterprise</span>', 'macOS 13+ · Windows 10(1809)+ · RAM 4GB+'], size: 54, rowH: 150 });
  lst.show(0, ls(1) + .05); lst.show(1, ls(2) + .05); lst.show(2, lm(2, .85));
  camInit({ s: 1.02 }); camTo({ s: 1.06, y: -10 }, 0, D, 'sine.inOut');
};
SC.e15 = () => {
  const a = big('터미널 열기', { y: 170, size: 64 }); bigIn(a, ls(0) - .1);
  el('div', 'split', null, W).style.left = '959px';
  const mac = el('div', 'oscol', '<div class="ttl">Mac</div>', W); css(mac, { left: '140px', top: '330px', width: '680px' });
  const win = el('div', 'oscol', '<div class="ttl">Windows</div>', W); css(win, { left: '1100px', top: '330px', width: '680px' });
  gsap.set([mac, win], { opacity: 0 });
  fadeIn(mac, ls(1) - .2); fadeIn(win, ls(2) - .2);
  const km = keyset([{ keys: ['Cmd', 'Space'] }], 250, 450, W);
  const km2 = keyset([{ keys: ['Terminal'], id: 'tm' }, { keys: ['Enter'], id: 'en' }], 210, 610, W);
  keyShow(km, ls(1) + .1); km.press('Cmd', lm(1, .3)); km.press('Space', lm(1, .32));
  keyShow(km2, lm(1, .55)); km2.press(km2.keys.en0, lm(1, .9));
  const kw = keyset([{ keys: ['Win', 'X'] }], 1270, 450, W);
  const kw2 = keyset([{ keys: ['Windows PowerShell'] }], 1170, 610, W);
  keyShow(kw, ls(2) + .1); kw.press('Win', lm(2, .3)); kw.press('X', lm(2, .32));
  keyShow(kw2, lm(2, .6)); kw2.press('Windows PowerShell', lm(2, .85));
  const n = tag('관리자 권한 필요 없어요', 1250, 790, 'p'); tagIn(n, lm(2, .9));
  camInit({ s: 1 }); camTo({ s: 1.03 }, 0, D, 'sine.inOut');
};
SC.e16 = () => {
  const a = big('설치 명령 한 줄', { y: 170, size: 64 }); bigIn(a, ls(0) - .1);
  const c1 = el('div', 'cmdcard', '<div class="os">Mac · 터미널</div><div class="cmd"><span class="p">$</span> curl -fsSL https://claude.ai/install.sh | bash</div>', W);
  const c2 = el('div', 'cmdcard', '<div class="os">Windows · PowerShell</div><div class="cmd"><span class="p">&gt;</span> irm https://claude.ai/install.ps1 | iex</div>', W);
  css(c1, { left: '300px', top: '300px', width: '1320px' }); css(c2, { left: '300px', top: '520px', width: '1320px' });
  gsap.set([c1, c2], { opacity: 0 });
  fadeIn(c1, ls(0) + .4); fadeIn(c2, ls(0) + .8);
  const t1 = tag('공식 문서에서만 복사', 960, 770, 'c'); gsap.set(t1, { xPercent: -50 }); tagIn(t1, ls(1));
  const t2 = tag('설명란 · code.claude.com/docs/ko/terminal-guide', 960, 860, 'p'); gsap.set(t2, { xPercent: -50 }); tagIn(t2, ls(2) + .2);
  camInit({ s: 1 }); camTo({ s: 1.04 }, 0, D, 'sine.inOut');
};
SC.e17 = () => {
  /* 설치 중(그림) → 완료 문구 → 새 창에서 실제 버전 확인(녹화) */
  const t = makeTerm(W, { x: 360, y: 190, w: 1200, h: 520, shell: true, title: 'Windows PowerShell', path: ' ', status: null });
  const fm = M(t.root, { opacity: 0, y: 30 }); fm.to({ opacity: 1, y: 0 }, .05, .6, 'power3.out');
  const sh = shellLine(t.body); sh.root.querySelector('.dir').textContent = 'PS C:\\Users\\you'; sh.root.querySelector('.sym').textContent = '> ';
  sh.cmd.textContent = 'irm https://claude.ai/install.ps1 | iex'; sh.cmd.style.fontSize = '34px'; sh.blk.style.display = 'none';
  const pr = progRow(t.body, 150, '설치 중 · 빨리감기'); css(pr.row, { left: '44px', right: '44px' }); gsap.set(pr.row, { opacity: 0 });
  fadeIn(pr.row, .5); progress(pr.fill, .7, le(0) + .6);
  const ok = el('div', 'shell', '<span style="color:#9BE39B">✔</span>&nbsp;Claude Code successfully installed!', t.body);
  css(ok, { top: '260px', fontSize: '36px' }); gsap.set(ok, { opacity: 0 }); fadeIn(ok, le(0) + .7, .4, { dy: 10 });
  const close = tag('창 닫기 → 새 창 열기', 960, 780, 'p'); gsap.set(close, { xPercent: -50 }); tagIn(close, lm(1, .55), ls(2) - .2);
  fm.to({ opacity: 0, y: -30, filter: 'blur(8px)' }, ls(2) - .4, .45, 'power2.in');
  const v = makeRec({ src: 'ver', x: 281, y: 250, w: 1358, h: 537, map: [[ls(2) - .3, 1.6], [ls(2) + 3.2, 7.2], [D, 9.0]], cam: [[0, 566, 224, 1], [ls(2) + .4, 566, 224, 1], [ls(2) + 1.4, 430, 150, 1.5]] });
  v.show(ls(2) - .3, .6);
  v.hl(lm(2, .75), null, [20, 108, 330, 34]);
  const lg = tag('로그인은 VS Code 안에서', 960, 850, 'c'); gsap.set(lg, { xPercent: -50 }); tagIn(lg, ls(3));
  camInit({ s: 1 }); camTo({ s: 1.03 }, 0, D, 'sine.inOut');
};

/* ===================== 실습 ② VS Code 설치 ===================== */
SC.e18 = () => {
  const a = big('1편 보신 분|*여기서 합류*', { y: 420, size: 110 }); bigIn(a, ls(0) - .1, { stagger: .08 }); bigOut(a, ls(1) - .3);
  /* 공식 다운로드 페이지(실제 캡처) */
  const c = makeCard(W, { x: 300, y: 110, w: 1320, h: 903 });
  el('div', 'addr', ICON.doc + 'code.visualstudio.com/download', c.bar).style.flex = '1';
  const vp = el('div', 'vp', '<img src="../pages/vscode-download.jpg" style="width:100%;display:block">', c.skin);
  const cm = M(c.root, { opacity: 0, y: 40, scale: .96 }); cm.to({ opacity: 1, y: 0, scale: 1 }, ls(1) - .1, .8, 'power3.out');
  const dl = el('div', null, null, c.root); css(dl, { position: 'absolute', left: (246 * 1.03125 - 10) + 'px', top: (78 + 421 * 1.03125 - 10) + 'px', width: (215 * 1.03125 + 20) + 'px', height: (55 * 1.03125 + 20) + 'px', border: '5px solid #E2825A', borderRadius: '16px' });
  ft(dl, { opacity: 0, scale: 1.1 }, { opacity: 1, scale: 1 }, lm(2, .35), .4, 'back.out(1.6)');
  const fr = tag('무료 · Windows 10/11 · macOS 12+', 1620, 1040, 'p'); gsap.set(fr, { xPercent: -100 }); tagIn(fr, lm(2, .5));
  cm.to({ opacity: 0, scale: .96, filter: 'blur(8px)' }, ls(3) - .5, .45, 'power2.in');
  ft(fr, { opacity: 1 }, { opacity: 0 }, ls(3) - .5, .3, 'none');
  /* 처음 실행(실제 녹화): 로그인 권유 → Continue without Signing In → 테마 고르기 → 닫기 → 오른쪽 Chat 닫기 */
  const R = rec({ map: [[ls(3) - .4, 8.6], [lm(3, .7), 13.4], [ls(4) - .2, 15.6], [ls(4) + .01, 16.9], [D - .4, 24.2], [D, 24.3]],
    cam: [[0, 1200, 675, 1]] });
  R.show(ls(3) - .4, .6);
  R.hl(lm(3, .45), lm(3, .75), B.signinSkip);
  R.label(lm(3, .5), lm(3, .75), [C(B.signinSkip)[0], B.signinSkip[1] - 6], '로그인 없이 계속');
  const ff = tag('테마 고르기 · Chat 창은 닫아도 돼요', 960, 1028, 'p'); gsap.set(ff, { xPercent: -50 }); tagIn(ff, ls(4) + .3);
};
SC.e19 = () => {
  el('div', 'split', null, W).style.left = '959px';
  const ta = big('A · 1편 하신 분', { x: 480, y: 170, size: 48 }); bigIn(ta, ls(1) - .2);
  const tb = big('B · 처음 오신 분', { x: 1440, y: 170, size: 48 }); bigIn(tb, ls(2) - .2);
  const fa = makeFolder(W, { x: 140, y: 260, w: 680, h: 420, name: 'my-portfolio' });
  const ia = fa.addFile('index.html', 255, 90);
  const am = M(fa.root, { opacity: 0, y: 30 }); am.to({ opacity: 1, y: 0 }, ls(1), .6, 'power3.out');
  const sa = tag('1편 파일 그대로 OK', 480, 720, 'p'); gsap.set(sa, { xPercent: -50 }); tagIn(sa, lm(1, .6));
  const steps = ['설명란 자료에서 index.html 받기', '바탕화면에 my-portfolio 폴더 만들기', '그 폴더에 index.html 한 장 넣기'];
  steps.forEach((s, i) => { const e = tag(`<b style="color:var(--coral-l)">${i + 1}</b>&nbsp; ${s}`, 1050, 290 + i * 100); tagIn(e, lm(2, .1 + i * .25)); });
  const sb = tag('영상과 똑같이 하려면 설명란 파일로', 1440, 620, 'c'); gsap.set(sb, { xPercent: -50 }); tagIn(sb, lm(2, .85));
  /* 더블클릭 → 브라우저 */
  const cur = makeCursor(W, 700, 560); cur.to({ opacity: 1 }, ls(3) - .4, .3); cur.to({ x: 470, y: 470 }, ls(3) - .3, .6);
  cur.click(ls(3) + .4, true);
  const b = browser({ x: 560, y: 260, w: 1200, h: 700, pages: ['start'] });
  persp(b.root); const bm = M(b.root, { opacity: 0, scale: .9, y: 40 }); bm.to({ opacity: 1, scale: 1, y: 0 }, ls(3) + .9, .7, 'power3.out');
  const keep = tag('이 브라우저 창은 열어 두기', 1160, 990, 'c'); gsap.set(keep, { xPercent: -50 }); tagIn(keep, ls(3) + 1.4);
  cur.to({ opacity: 0 }, ls(3) + 1.0, .3);
  camInit({ s: 1 }); camTo({ s: 1.02 }, 0, D, 'sine.inOut');
};

/* ===================== 실습 ③ 폴더 열고 내 손으로 고치기 ===================== */
SC.e20 = () => {
  const a = big('여기서부터 *다 같이*', { y: 470, size: 100 }); bigIn(a, ls(0) - .1); bigOut(a, le(0) + .1);
  const t1 = ls(1) - .2;
  const R = rec({ map: [[t1, 24.4], [t1 + 3.4, 27.65], [t1 + 3.41, 29.3], [D, 31.0]],
    cam: [[0, 600, 420, 1.6], [t1 + 3.3, 600, 420, 1.6], [t1 + 3.8, 1200, 675, 1]] });
  R.show(t1, .6);
  R.hl(t1 + .6, t1 + 1.4, B.fileMenu);
  R.hl(t1 + 1.6, t1 + 3.4, B.openFolder);
  R.label(t1 + 1.7, t1 + 3.4, [B.openFolder[0] + B.openFolder[2] + 10, C(B.openFolder)[1]], 'File → Open Folder...', { side: 'right' });
  const pick = tag(ICON.folder.replace('<svg', '<svg width="40" height="32"') + ' my-portfolio 폴더 고르기', 960, 520, 'c'); gsap.set(pick, { xPercent: -50 }); tagIn(pick, t1 + 3.4, t1 + 4.6);
  R.hl(ls(2) + .3, null, B.explorerRoot);
  const n = tag('파일 X · 폴더 O', 960, 1030, 'p'); gsap.set(n, { xPercent: -50 }); tagIn(n, ls(2) + .1);
};
SC.e21 = () => {
  const R = rec({ map: [[0, 66.4], [3.6, 70.0], [5.2, 73.4], [D, 77.5]],
    cam: [[0, 1200, 675, 1], [lm(0, .6), 900, 500, 1.35], [ls(2) - .2, 900, 500, 1.35], [ls(2) + .4, 1500, 620, 1.3]] });
  R.show(.05, .6);
  R.hl(.6, ls(1) + 1.5, B.explorerIndex);
  R.label(.8, ls(1) + 1.5, [C(B.explorerIndex)[0], B.explorerIndex[1] + B.explorerIndex[3] + 6], '선반 · 설계도 한 장', { side: 'bottom' });
  const k = tag('꺾쇠 &lt; &gt; 안 = 브라우저용 기호 → 4편에서', 960, 1030, 'p'); gsap.set(k, { xPercent: -50 }); tagIn(k, ls(2) + .2);
};
SC.e22 = () => {
  const R = rec({ map: [[0, 78.6], [lm(0, .9), 83.7], [ls(1) - .2, 84.6], [ls(1) + .6, 85.2], [ls(1) + 2.4, 87.0], [D, 88.0]],
    cam: [[0, 1500, 420, 1.45], [ls(1) - .3, 1500, 420, 1.45], [ls(1) + .2, 1180, 715, 1.9]] });
  R.show(.05, .6);
  const kf = keyset([{ keys: ['Ctrl', 'F'], label: 'Windows' }, { keys: ['Cmd', 'F'], label: 'Mac', id: 'm' }], 1180, 860);
  keyShow(kf, lm(0, .35), ls(1) - lm(0, .35) - .2); kf.press('F', lm(0, .45));
  R.hl(ls(1) + .3, null, B.btnText213pre);
  R.label(ls(1) + 2.6, null, [C(B.btnText213pre)[0], B.btnText213pre[1] - 6], '보기 → 구경하기');
};
SC.e23 = () => {
  const R = rec({ map: [[0, 87.2], [ls(1) + .4, 90.2], [ls(1) + 1.2, 91.0], [D, 91.4]],
    cam: [[0, 900, 300, 2.1], [ls(2), 900, 300, 2.1]] });
  R.show(.05, .5);
  R.hl(.5, ls(1) + .9, [B.tab[0] + 150, B.tab[1] + 2, 56, 40]);
  R.label(.7, ls(1) + .9, [B.tab[0] + 178, B.tab[1] + 46], '● = 아직 저장 안 함', { side: 'bottom' });
  const ks = keyset([{ keys: ['Ctrl', 'S'], label: 'Windows' }, { keys: ['Cmd', 'S'], label: 'Mac', id: 'm' }], 1180, 860);
  keyShow(ks, ls(1) - .1, 2.2); ks.press('S', ls(1) + .4);
  R.hide(ls(3) - .5);
  const b = browser(Object.assign({}, BRW, { pages: ['start', 'step01'] }));
  persp(b.root); const bm = M(b.root, { opacity: 0, scale: .94, y: 40 }); bm.to({ opacity: 1, scale: 1, y: 0 }, ls(3) - .3, .7, 'power3.out');
  b.viewInit({ cx: 640, top: 140, z: 1.7 });
  const kr = keyset([{ keys: ['F5'], label: 'Windows' }, { keys: ['Cmd', 'R'], label: 'Mac', id: 'm' }], 1260, 880);
  keyShow(kr, lm(3, .3), 1.6); kr.press('F5', le(3));
  b.reload(le(3)); b.swap(1, le(3));
  ringAt(b, { cx: 640, top: 140, z: 1.7 }, BOX.step01.btn, ls(4) + .2);
  const a = big('내 손으로 *고쳤다*', { y: 960, size: 64 }); bigIn(a, ls(5) - .1);
  camInit({ s: 1 }); camTo({ s: 1.03 }, 0, D, 'sine.inOut');
};

/* ===================== 실습 ④ VS Code 안에서 Claude Code ===================== */
SC.e24 = () => {
  const tt = ls(1) - .2;
  const R = rec({ map: [[0, 94.3], [tt, 95.6], [tt + 3.4, 99.3], [tt + 3.41, 100.6], [ls(2) + 1.2, 101.6], [ls(2) + 1.21, 109.8], [ls(3) - .4, 114.4], [ls(3) - .39, 119.7], [ls(3) + 2.2, 122.0], [D, 122.6]],
    cam: [[0, 900, 400, 1.5], [tt + 3.3, 900, 400, 1.5], [tt + 3.9, 1200, 675, 1], [ls(3) - .4, 1200, 675, 1], [ls(3), 1100, 900, 1.6]] });
  R.show(.05, .6);
  R.hl(tt + .2, tt + 1.4, B.termBtn);
  R.hl(tt + 1.6, tt + 3.4, B.newTerm);
  R.label(tt + 1.7, tt + 3.4, [B.newTerm[0] + B.newTerm[2] + 10, C(B.newTerm)[1]], 'Terminal → New Terminal', { side: 'right' });
  R.label(tt + 3.9, ls(2) + 1.2, [1500, 1150], '작업실 벽에 붙은 창구', { peri: true });
  R.hl(ls(3) + .2, null, B.psFolder);
};
SC.e25 = () => {
  /* A: 이미 믿은 폴더 → 바로 입력칸(실제 녹화: 같은 폴더에서 다시 켬) */
  const RA = rec({ map: [[0, 159.6], [2.2, 161.8], [le(1) + .4, 163.6]], cam: [[0, 1100, 950, 1.5]] });
  RA.show(.05, .5); RA.hide(le(1) + .3);
  const ta = tag('1편 하신 분 · 바로 입력칸', 960, 1030, 'p'); gsap.set(ta, { xPercent: -50 }); tagIn(ta, ls(0) + .2, le(1) + .2);
  /* B: 처음 한 번만 나오는 화면들(이 PC에선 이미 끝나 있어 그림으로) */
  const t0 = ls(2) - .1;
  const lab = big('처음 한 번만 나오는 화면', { y: 170, size: 52 }); lab.el.style.color = 'rgba(246,238,231,.62)'; bigIn(lab, t0); bigOut(lab, ls(4) - .5);
  const cards = [['화면 색', ['Dark mode', 'Light mode'], 0, 0], ['로그인 방법', ['1. Claude account with subscription', '2. Anthropic Console account'], 0, 0], ['Security notes', ['Press Enter to continue…'], 0, 0]];
  cards.forEach(([q, opts], i) => {
    const t = makeTerm(W, { x: 120 + i * 580, y: 300, w: 540, h: 420, title: 'Claude Code', path: ' ', status: null });
    const ch = makeChoice(t.body, { top: 34, q: q, opts: opts.map(o => `<span style="font-size:${o.length > 20 ? 24 : 30}px">${o}</span>`) });
    gsap.set(t.root, { opacity: 0 });
    const at = lm(3, .05 + i * .3);
    ft(t.root, { opacity: 0, y: 40, scale: .94 }, { opacity: 1, y: 0, scale: 1 }, at, .45, 'back.out(1.5)');
    ch.confirm(at + .9);
    const k = tag(i === 1 ? '1번 → 엔터' : '그냥 엔터', 0, 0, 'c', t.root); css(k, { left: '50%', top: '440px' }); gsap.set(k, { xPercent: -50 }); tagIn(k, at + .7);
    ft(t.root, { opacity: 1, y: 0 }, { opacity: 0, y: -30 }, ls(4) - .5, .4, 'power2.in');
  });
  /* 폴더 신뢰 화면(실제 녹화) */
  const t4 = ls(4) - .3;
  const R = rec({ map: [[t4, 122.4], [t4 + 1.2, 123.6], [ls(6) - .2, 127.9], [ls(6) + 2.6, 130.6], [D, 131.0]],
    cam: [[t4, 1200, 675, 1], [t4 + 1.4, 1150, 1010, 1.75]] });
  R.show(t4, .6);
  R.hl(ls(5), ls(6) + .55, B.noExit, { spot: true });
  R.label(ls(5) + .2, ls(6) + .55, [B.noExit[0] + B.noExit[2] + 14, C(B.noExit)[1]], '그냥 엔터 = 꺼짐', { side: 'right' });
  R.hl(ls(6) + .6, null, B.yesTrust, { spot: true });
  R.label(ls(6) + .7, null, [B.yesTrust[0] + B.yesTrust[2] + 14, C(B.yesTrust)[1]], '↓ 한 번 → Yes → 엔터', { side: 'right', peri: true });
  const kd = keyset([{ keys: ['↓'] }, { keys: ['Enter'], id: 'e' }], 1440, 880);
  keyShow(kd, ls(6) - .3, 3.0); kd.press('↓', ls(6) + .3); kd.press(kd.keys.e0, ls(6) + 1.9);
};
SC.e26 = () => {
  const R = rec({ map: [[0, 130.6], [D, 134.6]], cam: [[0, 1150, 900, 1.6], [1.2, 1080, 890, 2.1]] });
  R.show(.05, .5);
  R.hl(ls(0) + .4, null, B.hdrPath);
  R.hl(lm(0, .6), null, B.hdrMy, { spot: true });
  R.label(lm(0, .65), null, [C(B.hdrMy)[0], B.hdrMy[1] + B.hdrMy[3] + 6], '끝이 my-portfolio면 OK', { side: 'bottom' });
};
SC.e27 = () => {
  const R = rec({ map: [[0, 134.6], [1.6, 136.2], [ls(2) - .4, 138.5], [ls(2) + .6, 139.5], [D, 140.4]],
    cam: [[0, 1450, 1000, 1.5], [ls(2) - .2, 1450, 1000, 1.5], [ls(2) + .4, 1350, 1060, 1.45]] });
  R.show(.05, .5);
  R.hl(.9, ls(1), B.prompt);
  R.hl(ls(1) + .1, ls(2) - .3, B.promptTail, { spot: true });
  R.label(ls(1) + .2, ls(2) - .3, [C(B.promptTail)[0], B.promptTail[1] - 6], '범위 정하기');
  R.hl(ls(2) + .9, null, B.autoPost, { peri: true });
  R.label(ls(2) + 1.0, null, [B.autoPost[0] + B.autoPost[2] + 14, C(B.autoPost)[1]], '오토 모드 · 이 폴더 안은 묻지 않고 고쳐요', { side: 'right', peri: true });
};
SC.e28 = () => {
  const R = rec({ map: [[0, 139.2], [ls(0) - .5, 147.7], [D, 149.0]],
    cam: [[0, 1300, 900, 1.1], [ls(0) - .6, 1300, 900, 1.1], [ls(0), 1200, 520, 1.45]] });
  R.show(.05, .5);
  R.hl(ls(0) + .1, null, B.line226, { spot: true });
  R.label(ls(0) + .3, null, [C(B.line226)[0], B.line226[1] - 6], 'Claude가 넣은 한 줄', { peri: true });
  R.hide(ls(1) - .5);
  const b = browser(Object.assign({}, BRW, { pages: ['step01', 'final'] }));
  persp(b.root); const bm = M(b.root, { opacity: 0, scale: .94, y: 40 }); bm.to({ opacity: 1, scale: 1, y: 0 }, ls(1) - .3, .7, 'power3.out');
  b.viewInit({ cx: 520, top: 470, z: 1.55 });
  b.reload(ls(1) + .6); b.swap(1, ls(1) + .6);
  ringAt(b, { cx: 520, top: 470, z: 1.55 }, BOX.final.aiLine, ls(1) + 1.2, ls(2) - .1);
  b.view({ cx: 640, top: 150, z: 1.55 }, ls(2) - .1, .9);
  ringAt(b, { cx: 640, top: 150, z: 1.55 }, BOX.final.btn, ls(2) + .9);
  camInit({ s: 1 }); camTo({ s: 1.02 }, 0, D, 'sine.inOut');
};
SC.e29 = () => {
  const b = browser(Object.assign({}, BRW, { pages: ['final'] }));
  persp(b.root); const bm = M(b.root, { opacity: 0, scale: .94 }); bm.to({ opacity: 1, scale: 1 }, .05, .8, 'power3.out');
  const V = { cx: 640, top: 0, z: .86 }; b.viewInit(V);
  const r1 = ringAt(b, V, BOX.final.btn, ls(1) + .1);
  const r2 = ringAt(b, V, BOX.final.aiLine, lm(1, .55), null, 'p');
  r2.style.borderColor = '#B3BCFA'; r2.style.boxShadow = '0 0 24px rgba(140,152,242,.55)';
  const [x1, y1] = pagePt(b, V, BOX.final.btn[0] + BOX.final.btn[2], BOX.final.btn[1]);
  const l1 = tag('내 손으로', x1 + 30, y1 - 4, 'c'); tagIn(l1, ls(1) + .3);
  const [x2, y2] = pagePt(b, V, BOX.final.aiLine[0] + BOX.final.aiLine[2], BOX.final.aiLine[1]);
  const l2 = tag('Claude가', x2 + 30, y2 - 4, 'p'); tagIn(l2, lm(1, .6));
  const a = big('오늘 포트폴리오에 *생긴 것*', { y: 975, size: 56 }); bigIn(a, ls(0) - .1);
  camInit({ s: 1 }); camTo({ s: 1.03 }, 0, D, 'sine.inOut');
};

/* ===================== 막히는 곳 ===================== */
SC.e30 = () => {
  const a = big('막히는 게 *정상*', { y: 410, size: 116 }); bigIn(a, ls(0) - .05); bigOut(a, ls(1) - .3);
  const lst = makeList({ x: 330, y: 250, items: ['claude를 켰더니 바로 꺼졌어요', '고쳤는데 브라우저가 그대로예요', 'Claude가 내 파일을 못 찾아요'], size: 60, rowH: 140 });
  lst.show(0, lm(1, 0)); lst.show(1, lm(1, .33)); lst.show(2, lm(1, .66));
  camInit({ s: 1.02 }); camTo({ s: 1.06, y: -10 }, 0, D, 'sine.inOut');
};
SC.e31 = () => {
  const R = rec({ map: [[0, 123.4], [ls(3) + .3, 127.9], [ls(3) + 3.2, 130.6], [D, 131.0]], cam: [[0, 1150, 1010, 1.75]] });
  R.show(.05, .5);
  R.hl(ls(1) + .1, ls(3) + .85, B.noExit, { spot: true });
  R.label(ls(1) + .3, ls(3) + .85, [B.noExit[0] + B.noExit[2] + 14, C(B.noExit)[1]], 'No, exit = 아니요, 종료', { side: 'right' });
  R.hl(ls(3) + .9, null, B.yesTrust, { spot: true });
  R.label(ls(3) + 1.0, null, [B.yesTrust[0] + B.yesTrust[2] + 14, C(B.yesTrust)[1]], 'Yes, I trust this folder = 네, 이 폴더를 믿어요', { side: 'right', peri: true });
  const kd = keyset([{ keys: ['↓'] }, { keys: ['Enter'], id: 'e' }], 1440, 880);
  keyShow(kd, ls(3), 3.2); kd.press('↓', ls(3) + .6); kd.press(kd.keys.e0, ls(3) + 2.2);
  const m = tag('터미널에선 마우스 클릭 X · 화살표 + 엔터', 960, 1030, 'p'); gsap.set(m, { xPercent: -50 }); tagIn(m, ls(3) + 1.2);
};
SC.e32 = () => {
  const R = rec({ map: [[0, 87.4], [ls(3) - .2, 90.2], [ls(3) + .6, 91.0], [D, 91.4]], cam: [[0, 900, 300, 2.1]] });
  R.show(.05, .5);
  R.hl(ls(2) - .1, ls(3) + .5, [B.tab[0] + 150, B.tab[1] + 2, 56, 40]);
  R.label(ls(2), ls(3) + .5, [B.tab[0] + 178, B.tab[1] + 46], '저장 안 됨 표시', { side: 'bottom' });
  const ks = keyset([{ keys: ['Ctrl', 'S'], label: 'Windows' }, { keys: ['Cmd', 'S'], label: 'Mac', id: 'm' }], 1180, 860);
  keyShow(ks, lm(2, .5), 2.4); ks.press('S', ls(3) + .2);
  const s = tag('저장 안 한 종이 = 아직 파일철 밖', 960, 1030, 'p'); gsap.set(s, { xPercent: -50 }); tagIn(s, ls(1) + .1, ls(2) - .2);
  const r = tag('저장 → 새로고침', 960, 1030, 'c'); gsap.set(r, { xPercent: -50 }); tagIn(r, ls(3) + .8);
};
SC.e33 = () => {
  /* 파일만 연 창: 터미널이 사용자 폴더에서 열림(실제 녹화) */
  const R1 = rec({ x: 70, y: 190, w: 880, h: 495, map: [[0, 196.5], [D, 206.0]], cam: [[0, 1200, 675, 1], [lm(1, .4), 1200, 675, 1], [lm(1, .5), 520, 760, 2.2]] });
  const R2 = rec({ x: 970, y: 190, w: 880, h: 495, map: [[0, 119.6], [D, 119.6]], cam: [[0, 1200, 675, 1], [lm(2, .1), 1200, 675, 1], [lm(2, .2), 1040, 800, 2.0]] });
  R1.show(ls(1) - .3, .6); R2.show(ls(2) - .2, .6);
  R1.hl(lm(1, .55), null, B.psHome, { spot: true });
  R2.hl(lm(2, .25), null, B.psFolder, { spot: true });
  const x1 = tag('파일만 연 것 X', 510, 720, 'c'); gsap.set(x1, { xPercent: -50 }); tagIn(x1, lm(1, .3));
  const x2 = tag('폴더를 연 것 O', 1410, 720, 'p'); gsap.set(x2, { xPercent: -50 }); tagIn(x2, lm(2, .2));
  const k = tag('Claude Code는 내가 켠 폴더 안에서 일해요', 960, 860, ''); gsap.set(k, { xPercent: -50 }); tagIn(k, lm(2, .6));
  const a = big('셋. Claude가 내 파일을 못 찾아요', { y: 110, size: 54 }); bigIn(a, ls(0) - .1);
  camInit({ s: 1 }); camTo({ s: 1.02 }, 0, D, 'sine.inOut');
};
SC.e34 = () => {
  const R = rec({ map: [[0, 211.0], [lm(0, .9), 222.0], [D, 230.6]], cam: [[0, 700, 500, 1.6]] });
  R.show(.05, .5);
  R.hl(ls(1) - .3, null, B.extTop, { spot: true });
  R.label(ls(1) - .1, null, [B.extTop[0] + B.extTop[2] + 14, C(B.extTop)[1]], '공식 확장 · 18편에서<small>유료 구독 필요 · 오늘은 설치 안 해요</small>', { side: 'right' });
};
SC.e35 = () => {
  const a = big('나머지는|*설명란* 실습 안내에', { y: 420, size: 96 }); bigIn(a, ls(0) - .1, { stagger: .08 });
  const s = tag('되돌리기 · 확장자 · 꺾쇠를 지웠을 때 …', 960, 640, 'p'); gsap.set(s, { xPercent: -50 }); tagIn(s, lm(0, .5));
  camInit({ s: 1 }); camTo({ s: 1.05 }, 0, D, 'sine.inOut');
};

/* ===================== 정리·예고 ===================== */
SC.e36 = () => {
  const b = browser({ x: 860, y: 110, w: 980, h: 700, pages: ['final'] });
  persp(b.root); const m = M(b.root, { opacity: 0, rotationY: -14, x: 80, scale: .95 }); m.to({ opacity: 1, rotationY: -8, x: 0, scale: 1 }, .05, 1.2, 'power3.out');
  m.to({ rotationY: -3 }, 1.3, D - 1.3, 'sine.inOut');
  b.viewInit({ cx: 640, top: 0, z: 1 });
  const a = big('작업실을 차리면|내 손으로 *고친다*', { x: 120, y: 420, size: 92, align: 'left' });
  bigIn(a, ls(1) + .1, { stagger: .12 });
  const s = big('숙제: 이름·한 줄 소개를 내 정보로', { x: 124, y: 640, size: 40, align: 'left' }); s.el.style.color = 'rgba(246,238,231,.62)'; s.el.style.fontWeight = 500;
  bigIn(s, lm(1, .7), { stagger: .05 });
  camInit({ s: 1 }); camTo({ s: 1.04 }, 0, D, 'sine.inOut');
};
SC.e37 = () => {
  const lab = big('다음 편 · EP.3', { y: 220, size: 44 }); lab.el.style.color = 'rgba(246,238,231,.62)'; lab.el.style.fontWeight = 500;
  bigIn(lab, ls(0) - .3, { stagger: .05 });
  const a = big('웹사이트는 ^식당^이에요', { y: 400, size: 124 }); bigIn(a, ls(0) + .05, { stagger: .1 });
  const q = ['?', '?', '?', '?'].map((c, i) => { const e = el('div', 'tag', c, W); css(e, { left: (560 + i * 220) + 'px', top: '600px', fontSize: '44px', width: '120px', justifyContent: 'center', height: '120px' }); gsap.set(e, { opacity: 0 }); return e; });
  q.forEach((e, i) => ft(e, { opacity: 0, y: 30 }, { opacity: 1, y: 0 }, ls(1) + .2 + i * .15, .45, 'back.out(1.7)'));
  const fc = el('span', 'fchip', ICON.fileSm + 'index.html', W); css(fc, { position: 'absolute', left: '840px', top: '800px' }); gsap.set(fc, { opacity: 0 });
  ft(fc, { opacity: 0, y: 30, scale: .9 }, { opacity: 1, y: 0, scale: 1 }, lm(1, .5), .5, 'back.out(1.7)');
  camInit({ s: 1 }); camTo({ s: 1.05 }, 0, D, 'sine.inOut');
};
SC.e38 = () => {
  const a = big('*3편*에서 만나요', { y: 420, size: 124 }); bigIn(a, ls(0) - .1);
  const s = tag('구독 버튼 자리(편집 때 추가)', 960, 600, 'p'); gsap.set(s, { xPercent: -50 }); tagIn(s, lm(0, .5));
  camInit({ s: 1 }); camTo({ s: 1.05 }, 0, D, 'sine.inOut');
};
