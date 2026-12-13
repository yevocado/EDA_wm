/* EP01 롱폼 v2 — 장면별 연출. 시각은 모두 멘트 시각(ls/le/lm) 기준 */
'use strict';
window.SCENES = {};
const SC = window.SCENES;
const TERM = { x: 300, y: 100, w: 1320, h: 700 };
const BRW = { x: 250, y: 100, w: 1420, h: 756 };
const persp = e => gsap.set(e, { transformPerspective: 2200 });

/* 공통: 셸 → Claude Code로 바뀌는 터미널 */
function termWithMorph(o){
  const c = makeTerm(W, Object.assign({ title: false }, o));
  const ttBox = el('span', null, null, null); css(ttBox, { position: 'relative', width: (o.claude ? 178 : 92) + 'px', height: '34px', flex: 'none' });
  c.bar.insertBefore(ttBox, $('.path', c.bar));
  const t1 = el('span', 'tt', o.t1 || '터미널', ttBox), t2 = el('span', 'tt', 'Claude Code', ttBox);
  css(t1, { position: 'absolute', left: 0, top: 0 }); css(t2, { position: 'absolute', left: 0, top: 0 });
  gsap.set(o.claude ? t1 : t2, { opacity: 0 });
  c.morph = at => { ft(t1, { opacity: 1, y: 0 }, { opacity: 0, y: -14 }, at, .3, 'power2.in'); ft(t2, { opacity: 0, y: 14 }, { opacity: 1, y: 0 }, at + .15, .4, 'power3.out');
    ft(ttBox, { width: 92 }, { width: 178 }, at, .45, 'power2.inOut');
  };
  return c;
}
function shellLine(parent, o = {}){
  const s = el('div', 'shell', `<span class="dir">my-portfolio</span><span class="sym"> $ </span><span class="cmd"></span><i class="blk"></i>`, parent);
  if (o.top != null) s.style.top = o.top + 'px';
  return { root: s, cmd: $('.cmd', s), blk: $('.blk', s) };
}
function enterKey(x = 1690, y = 770){ const k = makeKeys(HUD, { x, y, groups: [{ keys: ['Enter'] }] }); gsap.set(k.root, { opacity: 0 }); return k; }
function downKey(){ const k = makeKeys(HUD, { x: 1570, y: 770, groups: [{ keys: ['↓'] }] }); gsap.set(k.root, { opacity: 0 }); return k; }
function keyShow(k, at, dur){ fadeIn(k.root, at, .35, { dy: 20 }); if (dur) fadeOut(k.root, at + dur, .3, { dy: 10 }); }
function toggleEl(parent, top){
  const r = el('div', 'row', `<span style="position:relative;width:76px;height:42px;border-radius:99px;background:rgba(140,152,242,.25);border:1.5px solid rgba(140,152,242,.8);flex:none"><i class="knob" style="position:absolute;left:4px;top:4px;width:31px;height:31px;border-radius:50%;background:#C9CFFA;box-shadow:0 0 14px rgba(140,152,242,.8)"></i></span><span style="font:700 30px/1 var(--kr);color:var(--cream)">auto mode</span><span class="note" style="font-size:28px">오토 모드</span>`, parent);
  css(r, { top: top + 'px', height: '50px' });
  return { row: r, knob: $('.knob', r) };
}
function pageWire(parent, x, y){   // 설계도 → 화면 (선 그림)
  const s = el('div', null, `<svg viewBox="0 0 360 260" width="360" height="260"><g fill="none" stroke="#B3BCFA" stroke-width="4" stroke-linecap="round" stroke-linejoin="round">
    <rect pathLength="1" class="wd" x="4" y="4" width="352" height="252" rx="18"/>
    <path pathLength="1" class="wd" d="M4 44h352"/><path pathLength="1" class="wd" d="M120 84h120M90 112h180"/>
    <rect pathLength="1" class="wd" x="30" y="148" width="90" height="80" rx="10"/><rect pathLength="1" class="wd" x="135" y="148" width="90" height="80" rx="10"/><rect pathLength="1" class="wd" x="240" y="148" width="90" height="80" rx="10"/></g>
    <circle cx="24" cy="24" r="6" fill="#E2825A"/><circle cx="44" cy="24" r="6" fill="rgba(246,238,231,.4)"/></svg>`, parent);
  css(s, { position: 'absolute', left: x + 'px', top: y + 'px' });
  const paths = $$('.wd', s); gsap.set(paths, { strokeDasharray: '1 1', strokeDashoffset: 1 });
  gsap.set(s, { opacity: 0 });
  return { root: s, draw: at => { ft(s, { opacity: 0 }, { opacity: 1 }, at, .2, 'none'); ft(paths, { strokeDashoffset: 1 }, { strokeDashoffset: 0, stagger: .08 }, at, .6, 'power2.out'); } };
}
function arrowSvg(parent, x, y, w = 160){
  const s = el('div', null, `<svg viewBox="0 0 ${w} 40" width="${w}" height="40"><path pathLength="1" d="M4 20H${w - 14}M${w - 30} 6l16 14-16 14" fill="none" stroke="#E2825A" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="1 1" stroke-dashoffset="1"/></svg>`, parent);
  css(s, { position: 'absolute', left: x + 'px', top: y + 'px' });
  return { root: s, draw: at => ft($('path', s), { strokeDashoffset: 1 }, { strokeDashoffset: 0 }, at, .5, 'power2.out') };
}
function checkBadge(parent, x, y, size = 64){
  const b = el('div', null, ICON.check, parent); css(b, { position: 'absolute', left: x + 'px', top: y + 'px', width: size + 'px', height: size + 'px' });
  $('svg', b).style.width = '100%'; $('svg', b).style.height = '100%';
  gsap.set(b, { scale: 0 });
  return { root: b, pop: at => { ft(b, { scale: 0 }, { scale: 1 }, at, .45, 'back.out(2.4)'); ft($('path', b), { strokeDashoffset: 1 }, { strokeDashoffset: 0 }, at + .15, .35, 'power2.out'); } };
}
function dial(parent, cx, cy, r, digits){
  const d = el('div', null, `<svg viewBox="0 0 ${2 * r + 40} ${2 * r + 40}" width="${2 * r + 40}" height="${2 * r + 40}">
    <circle cx="${r + 20}" cy="${r + 20}" r="${r}" fill="rgba(28,21,23,.6)" stroke="rgba(246,238,231,.14)" stroke-width="10"/>
    <circle class="arc" cx="${r + 20}" cy="${r + 20}" r="${r}" fill="none" stroke="#E2825A" stroke-width="10" stroke-linecap="round" pathLength="100" stroke-dasharray="0 100" transform="rotate(-90 ${r + 20} ${r + 20})" style="filter:drop-shadow(0 0 10px rgba(226,130,90,.6))"/>
    <path d="M${r + 4} 6h32" stroke="rgba(246,238,231,.5)" stroke-width="8" stroke-linecap="round"/></svg>
    <div class="dg" style="position:absolute;left:0;right:0;top:50%;transform:translateY(-50%);text-align:center;font:700 ${Math.round(r * .56)}px/1 var(--kr);font-variant-numeric:tabular-nums;color:#fff;letter-spacing:.01em">${digits}</div>`, parent);
  css(d, { position: 'absolute', left: (cx - r - 20) + 'px', top: (cy - r - 20) + 'px', width: (2 * r + 40) + 'px', height: (2 * r + 40) + 'px' });
  return { root: d, arc: $('.arc', d), dg: $('.dg', d) };
}

/* ===================== 훅 ===================== */
SC.s01 = () => {
  const b = makeBrowser(W, Object.assign({}, BRW, { pages: ['final'] }));
  persp(b.root);
  const m = M(b.root, { opacity: 0, scale: .92, rotationX: 10, y: 40 });
  m.to({ opacity: 1, scale: 1, rotationX: 0, y: 0 }, .05, 1.3, 'power3.out');
  const vh = b.vh / b.k, Hp = BOX.final.H;
  b.view({ top: Hp - vh }, 1.3, ls(1) + 1.6 - 1.3, 'sine.inOut');
  b.view({ top: 0 }, ls(1) + 1.9, D - ls(1) - 1.6, 'power2.inOut');
  /* 말로 부탁한 게 전부 → 작은 터미널 카드 */
  const t = makeTerm(W, { x: 120, y: 560, w: 760, h: 220, title: 'Claude Code', status: null });
  t.root.style.zIndex = 5;
  const bub = el('div', 'ubub', '내 포트폴리오 홈페이지 만들어줘', t.body); css(bub, { top: '30px', right: '40px' });
  gsap.set(t.root, { opacity: 0 });
  ft(t.root, { opacity: 0, x: -60, y: 40, scale: .94, filter: 'blur(8px)' }, { opacity: 1, x: 0, y: 0, scale: 1, filter: 'blur(0px)' }, ls(1) - .1, .7, 'power3.out');
  ft(bub, { opacity: 0, y: 30, scale: .92 }, { opacity: 1, y: 0, scale: 1 }, ls(1) + .3, .5, 'back.out(1.6)');
  m.to({ x: 140, scale: .94 }, ls(1) - .2, 1.0);
  camInit({ s: 1.02, x: 0, y: 0 });
  camTo({ s: 1 }, 0, 2.5, 'power2.out');
};

/* ===================== 얼굴 캠 구간 ===================== */
SC.s02 = () => {
  const a = big('썸네일의 *5분*', { y: 400, size: 128 });
  bigIn(a, ls(0) - .1);
  bigOut(a, ls(1) - .25);
  const d = dial(W, 720, 410, 150, '00:00');
  gsap.set(d.root, { opacity: 0 });
  ft(d.root, { opacity: 0, scale: .8, filter: 'blur(10px)' }, { opacity: 1, scale: 1, filter: 'blur(0px)' }, ls(1) + .05, .6, 'power3.out');
  const b = big('처음부터|다시', { x: 940, y: 410, size: 112, align: 'left' });
  bigIn(b, ls(1) + .3);
  ft(d.arc, { attr: { 'stroke-dasharray': '0 100' } }, { attr: { 'stroke-dasharray': '100 100' } }, lm(1, .45), 1.6, 'power2.inOut');
  ft(d.root, { scale: 1 }, { scale: 1.04 }, lm(1, .45) + 1.6, .25, 'power2.out'); ft(d.root, { scale: 1.04 }, { scale: 1 }, lm(1, .45) + 1.85, .5, 'power2.inOut');
  ft([d.root, b.el], { opacity: 1, y: 0, filter: 'blur(0px)' }, { opacity: 0, y: -50, filter: 'blur(10px)' }, ls(2) - .25, .45, 'power2.in');
  const c = big('말로 시키면 *포트폴리오*', { y: 410, size: 112 });
  bigIn(c, ls(2) + .1);
  camInit({ s: 1 }); camTo({ s: 1.04 }, 0, D, 'sine.inOut');
};
SC.s03 = () => {
  const ttl = big('오늘 배울 것', { x: 470, y: 230, size: 52, align: 'left' }); ttl.el.style.color = 'rgba(246,238,231,.62)'; ttl.el.style.fontWeight = 500;
  bigIn(ttl, ls(0) - .1);
  const L3 = makeList({ x: 470, y: 300, items: ['Claude Code가 뭔지', '말로 시켜서 만들기', '말로 고치기'], size: 68, rowH: 140 });
  L3.show(0, ls(1) + .05); L3.show(1, ls(2) + .05); L3.show(2, ls(3) + .05);
  camInit({ s: 1, x: 0, y: 10 }); camTo({ s: 1.05, y: -10 }, 0, D, 'sine.inOut');
};
SC.s13 = () => {
  const a = big('오늘은 *보기만* 하셔도 돼요', { y: 410, size: 100 });
  bigIn(a, ls(0) - .05); bigOut(a, ls(1) - .3);
  const lst = makeList({ x: 330, y: 220, items: ['설치는 2편에서 같이', '설명란 · 공식 터미널 가이드', '무료 플랜으로는 못 써요', '유료 구독 · Console 계정<span class="s2">Pro, Max, Ultra, Team, Enterprise</span>'], size: 58, rowH: 128 });
  lst.show(0, ls(1) + .05); lst.show(1, ls(2) + .05); lst.show(2, ls(3) + .05); lst.show(3, ls(4) + .05);
  camInit({ s: 1.02 }); camTo({ s: 1.06, y: -12 }, 0, D, 'sine.inOut');
};
SC.s28 = () => {
  const a = big('막히는 게 *정상*', { y: 410, size: 116 });
  bigIn(a, ls(0) - .05); bigOut(a, ls(1) - .3);
  const lst = makeList({ x: 330, y: 250, items: ['claude를 켰는데 바로 꺼졌어요', '제 화면은 영상이랑 달라요', '고쳤다는데 화면이 그대로예요'], size: 60, rowH: 140 });
  lst.show(0, lm(1, 0)); lst.show(1, lm(1, .33)); lst.show(2, lm(1, .66));
  camInit({ s: 1.02 }); camTo({ s: 1.06, y: -10 }, 0, D, 'sine.inOut');
};
SC.s34 = () => {
  const a = big('*2편*에서 만나요', { y: 420, size: 124 });
  bigIn(a, ls(0) - .1);
  camInit({ s: 1 }); camTo({ s: 1.05 }, 0, D, 'sine.inOut');
};

/* ===================== 개념 ===================== */
SC.s06 = () => {
  /* 가게 선 그림 */
  const shop = el('div', null, `<svg viewBox="0 0 700 420" width="700" height="420"><g fill="none" stroke="rgba(246,238,231,.55)" stroke-width="5" stroke-linecap="round" stroke-linejoin="round">
    <path class="sd" pathLength="1" d="M40 120h620v290H40z"/>
    <path class="sd" pathLength="1" d="M20 120l40-80h580l40 80"/>
    <path class="sd" pathLength="1" d="M20 120q36 44 72 0q36 44 72 0q36 44 72 0q36 44 72 0q36 44 72 0q36 44 72 0q36 44 72 0q36 44 72 0q36 44 72 0" stroke="#E2825A"/>
    <path class="sd" pathLength="1" d="M90 230h220v180H90z"/><path class="sd" pathLength="1" d="M400 210h200v130H400z"/></g>
    <g class="furn" fill="none" stroke="rgba(140,152,242,.7)" stroke-width="4" stroke-dasharray="10 10" stroke-linecap="round">
    <path d="M420 390h70M455 390v-30M520 390h60M550 390v-40"/><circle cx="200" cy="320" r="26"/></g></svg>`, W);
  css(shop, { position: 'absolute', left: '610px', top: '300px' });
  const sd = $$('.sd', shop); gsap.set(sd, { strokeDasharray: '1 1', strokeDashoffset: 1 });
  ft(sd, { strokeDashoffset: 1 }, { strokeDashoffset: 0, stagger: .12 }, ls(0) - .2, 1.0, 'power2.out');
  const furn = $('.furn', shop); gsap.set(furn, { opacity: 0 });
  ft(furn, { opacity: 0 }, { opacity: 1 }, ls(1) + .5, .6, 'power1.out');
  const a = big('가게를 하나 *차린다면*', { y: 190, size: 96 });
  bigIn(a, ls(0)); bigOut(a, ls(1) - .3);
  const b = big('인테리어, *몰라도* 괜찮아요', { y: 190, size: 96 });
  bigIn(b, ls(1) + .05); bigOut(b, ls(2) - .2);
  const sm = M(shop, {});
  sm.to({ x: -380, scale: .78, opacity: .45 }, ls(2) - .1, 1.1);
  /* 말로 부탁 → 터미널 카드 + "말씀만 하세요" */
  const t = makeTerm(W, { x: 900, y: 230, w: 820, h: 470, title: false, path: '~/my-portfolio', status: 'ready' });
  const tm = M(t.root, { opacity: 0, x: 120, scale: .94 });
  tm.to({ opacity: 1, x: 0, scale: 1 }, ls(2) + .1, .9, 'power3.out');
  const ab = el('div', 'abub', '말씀만 하세요', t.body); css(ab, { top: '44px' }); gsap.set(ab, { opacity: 0 });
  ft(ab, { opacity: 0, y: 30, scale: .9 }, { opacity: 1, y: 0, scale: 1 }, lm(2, .55), .55, 'back.out(1.7)');
  const inp = makeInput(t.body, { top: 250 }); typer(inp.typed, '', 0, 1, Infinity, inp.caret);
  ft(t.halo, { opacity: 0 }, { opacity: 1 }, ls(3), .5, 'power1.out');
  camInit({ s: 1 });
  camFocus(1310, 465, 1.16, ls(3) - .1, 1.4);
};
SC.s07 = () => {
  const a = big('Claude Code ~=~ *AI 직원*', { y: 175, size: 104 });
  bigIn(a, ls(0) - .05);
  const t = makeTerm(W, { x: 410, y: 320, w: 1100, h: 480, title: 'Claude Code', status: 'ready' });
  fadeIn(t.root, .05, .8, { dy: 60 });
  const r1 = el('div', 'row', `<span style="width:58px;height:46px;display:inline-block">${ICON.folder}</span><span style="font:700 32px/1 var(--kr)">my-portfolio</span>`, t.body);
  css(r1, { top: '40px', height: '60px' });
  const bub = el('div', 'ubub', '홈페이지 만들어줘', t.body); css(bub, { top: '130px' }); gsap.set(bub, { opacity: 0 });
  const fc = el('span', 'fchip', ICON.fileSm + 'index.html<span class="ic" style="position:relative;width:30px;height:30px"></span>', r1);
  const ic = $('.ic', fc); const pen = el('span', null, ICON.pencil, ic), chk = el('span', null, ICON.check, ic);
  [pen, chk].forEach(e => css(e, { position: 'absolute', inset: 0 }));
  gsap.set(fc, { opacity: 0, scale: .8 }); gsap.set(chk, { scale: 0 }); gsap.set(pen, { opacity: 0 });
  ft(bub, { opacity: 0, y: 40, scale: .92 }, { opacity: 1, y: 0, scale: 1 }, lm(1, .08), .5, 'back.out(1.6)');
  t.status('sent', lm(1, .2));
  const pr = progRow(t.body, 236, '작업 중'); gsap.set(pr.row, { opacity: 0 });
  fadeIn(pr.row, lm(1, .25), .4, { dy: 16 }); progress(pr.fill, lm(1, .28), lm(1, .78));
  ft(fc, { opacity: 0, scale: .8 }, { opacity: 1, scale: 1 }, lm(1, .42), .45, 'back.out(2)');
  ft(pen, { opacity: 0 }, { opacity: 1 }, lm(1, .45), .3, 'none');
  ft(pen, { opacity: 1 }, { opacity: 0 }, lm(1, .8), .2, 'none');
  ft(chk, { scale: 0 }, { scale: 1 }, lm(1, .82), .4, 'back.out(2.4)');
  t.status('done', lm(1, .82));
  fadeOut(pr.row, lm(1, .9), .4);
  const inp = makeInput(t.body, { top: 300 }); typer(inp.typed, '', 0, 1, Infinity, inp.caret);
  camInit({ s: 1.02 }); camTo({ s: 1 }, 0, 2, 'power2.out');
  camTo({ s: 1.04, y: 14 }, lm(1, .35), 2.2);
};
SC.s08 = () => {
  const f = makeFolder(W, { x: 170, y: 130, w: 900, h: 620, name: 'my-portfolio' });
  fadeIn(f.root, .05, .8, { dy: 50 });
  const emp = el('div', 'empty', '비어 있음', f.grid); emp.style.top = '250px';
  const t = makeTerm(W, { x: 1130, y: 250, w: 640, h: 360, title: 'Claude Code', path: ' ', status: 'ready' });
  fadeIn(t.root, .3, .8, { dy: 50 });
  const inp = makeInput(t.body, { top: 160 }); inp.typed.style.fontSize = '30px';
  const sendAt = lm(0, .42);
  typer(inp.typed, '홈페이지 만들어줘', lm(0, .08), 7.5, sendAt, inp.caret);
  t.status('sent', sendAt);
  const bub = el('div', 'ubub', '홈페이지 만들어줘', t.body); css(bub, { top: '36px', fontSize: '30px' }); gsap.set(bub, { opacity: 0 });
  ft(bub, { opacity: 0, y: 120, scale: .94 }, { opacity: 1, y: 0, scale: 1 }, sendAt, .5, 'power3.out');
  /* 빛 점이 카드에서 폴더로 */
  const dot = el('div', null, null, W); css(dot, { position: 'absolute', left: 0, top: 0, width: '34px', height: '34px', marginLeft: '-17px', marginTop: '-17px', borderRadius: '50%',
    background: 'radial-gradient(circle,#fff,#F4A584 40%,rgba(226,130,90,0) 70%)', opacity: 0 });
  const P0 = { u: 0 };
  ft(P0, { u: 0 }, { u: 1 }, sendAt + .3, 1.0, 'power2.inOut');
  onTick(tt => { const u = P0.u; const x = 1140 + (620 - 1140) * u, y = 330 - 260 * Math.sin(Math.PI * u) + (420 - 330) * u;
    dot.style.transform = `translate(${x}px,${y}px)`; dot.style.opacity = (u > 0 && u < 1) ? 1 : 0; });
  const file = f.addFile('index.html', 365, 150); gsap.set(file, { opacity: 0 });
  const fileAt = lm(0, .62);
  ft(emp, { opacity: 1 }, { opacity: 0 }, fileAt - .2, .3, 'none');
  ft(file, { opacity: 0, scale: .4, y: 30 }, { opacity: 1, scale: 1, y: 0 }, fileAt, .6, 'back.out(1.8)');
  ft(f.halo, { opacity: 0 }, { opacity: 1 }, fileAt + .2, .4, 'power1.out'); ft(f.halo, { opacity: 1 }, { opacity: 0 }, fileAt + 1.2, .8, 'power1.in');
  t.status('done', fileAt + .1);
  const ck = checkBadge(f.grid, 500, 140, 60);
  ck.pop(ls(1) + 1.0);
  camInit({ s: 1 });
  camFocus(620, 450, 1.22, ls(1) + .1, 1.6);
};
SC.s10 = () => {
  const a = big('할 일은 *딱 하나*', { y: 120, size: 84 });
  bigIn(a, ls(0) - .05); bigOut(a, ls(1) - .2);
  const t = termWithMorph({ x: 410, y: 210, w: 1100, h: 540, shell: true, path: 'my-portfolio' });
  fadeIn(t.root, .02, .8, { dy: 50 });
  const sh = shellLine(t.body);
  const tEnd = typer(sh.cmd, 'claude', lm(1, .08), 1 / (lm(1, .4) - lm(1, .08)) * 5, Infinity);
  softBlink(sh.blk, 0, lm(1, .08)); ft(sh.blk, { opacity: 1 }, { opacity: 1 }, lm(1, .08), .01);
  const k = enterKey(); keyShow(k, lm(1, .35), 1.6); k.press('Enter', lm(1, .75));
  const go = lm(1, .75) + .35;
  ft(sh.root, { opacity: 1, y: 0 }, { opacity: .35, y: -6 }, go, .4, 'power2.out');
  t.morph(go + .2);
  t.status('ready', go + .5);
  const inp = makeInput(t.body, { top: 330 }); gsap.set(inp.root, { opacity: 0 });
  fadeIn(inp.root, go + .55, .5, { dy: 24 }); typer(inp.typed, '', 0, 1, Infinity, inp.caret);
  ft(t.halo, { opacity: 0 }, { opacity: 1 }, go + .6, .5, 'power1.out'); ft(t.halo, { opacity: 1 }, { opacity: 0 }, go + 1.6, .8, 'power1.in');
  const n = el('div', 'note', '자세한 건 2편', W); css(n, { position: 'absolute', left: '1310px', top: '770px', fontSize: '28px' }); gsap.set(n, { opacity: 0 });
  ft(n, { opacity: 0 }, { opacity: .8 }, ls(2) + .6, .5, 'power1.out');
  camInit({ s: 1 }); camFocus(820, 330, 1.1, ls(1) - .1, 1.2); camFocus(960, 480, 1.0, go, 1.3);
};
SC.s11 = () => {
  const t = makeTerm(W, { x: 410, y: 300, w: 1100, h: 500, title: 'Claude Code', status: 'ready' });
  fadeIn(t.root, .02, .8, { dy: 50 });
  const inp = makeInput(t.body, { top: 300 });
  ft(inp.glow, { opacity: 0 }, { opacity: 1 }, ls(0) + .2, .5, 'power1.out');
  const sendAt = lm(2, .62);
  typer(inp.typed, '내 포트폴리오 홈페이지 만들어줘', ls(2) + .05, 8, sendAt, inp.caret);
  ft(inp.glow, { opacity: 1 }, { opacity: 0 }, sendAt, .3, 'power1.in');
  t.status('sent', sendAt);
  const bub = el('div', 'ubub', '내 포트폴리오 홈페이지 만들어줘', t.body); css(bub, { top: '50px' }); gsap.set(bub, { opacity: 0 });
  ft(bub, { opacity: 0, y: 250, scale: .94 }, { opacity: 1, y: 0, scale: 1 }, sendAt, .55, 'power3.out');
  const a = big('프롬프트 ~=~ *부탁 한마디*', { y: 170, size: 96 });
  bigIn(a, ls(1) + .05);
  camInit({ s: 1.04, y: 20 }); camTo({ s: 1, y: 0 }, 0, 2.2, 'power2.out');
};
SC.s12 = () => {
  const b = makeBrowser(W, { x: 380, y: 80, w: 1160, h: 640, pages: ['step02', 'final'] });
  persp(b.root);
  const m = M(b.root, { opacity: 0, y: 50, rotationX: 8 }); m.to({ opacity: 1, y: 0, rotationX: 0 }, .02, 1.0, 'power3.out');
  b.viewInit({ top: 40, z: 1.05 });
  const bub = el('div', 'ubub', '벽 색만 바꿔 주세요', W); css(bub, { position: 'absolute', right: 'auto', left: '1170px', top: '600px', zIndex: 5, background: 'rgba(52,36,36,.96)' }); gsap.set(bub, { opacity: 0 });
  ft(bub, { opacity: 0, y: 30, scale: .9 }, { opacity: 1, y: 0, scale: 1 }, lm(1, .3), .5, 'back.out(1.7)');
  const swAt = lm(1, .6);
  ft(b.V, { sw: 0 }, { sw: 1 }, swAt, 1.1, 'power2.inOut');
  ft(P.bg, { cool: .3 }, { cool: .9 }, swAt, 1.4, 'sine.inOut');
  ft(b.halo, { opacity: 0 }, { opacity: 1 }, swAt + .9, .4, 'power1.out'); ft(b.halo, { opacity: 1 }, { opacity: 0 }, swAt + 1.5, .8, 'power1.in');
  fadeOut(bub, ls(2) + .1, .4);
  /* 만들고 → 보고 → 다시 말하기 */
  const words = [['만들고', 0], ['→', .1], ['보고', .18], ['→', .28], ['다시 말하기', .36]];
  const row = el('div', 'big', null, W); css(row, { left: '960px', top: '800px', fontSize: '68px', display: 'flex', gap: '28px', alignItems: 'center' });
  gsap.set(row, { xPercent: -50, yPercent: -50 });
  words.forEach(([w, f], i) => {
    const s = el('span', 'w' + (i === 4 ? ' c' : i % 2 ? ' dim' : ''), w, row);
    gsap.set(s, { opacity: 0 });
    ft(s, { opacity: 0, y: 40, filter: 'blur(10px)' }, { opacity: 1, y: 0, filter: 'blur(0px)' }, lm(3, f), .5, 'power3.out');
  });
  camInit({ s: 1 }); camFocus(960, 400, 1.08, ls(1), 2.0); camFocus(960, 470, .97, ls(3) - .3, 1.2);
};

/* ===================== 실습 ===================== */
SC.s14 = () => {
  const d = dial(W, 960, 400, 170, '00:00');
  gsap.set(d.root, { opacity: 0 });
  ft(d.root, { opacity: 0, scale: .8, filter: 'blur(10px)' }, { opacity: 1, scale: 1, filter: 'blur(0px)' }, ls(0) - .2, .6, 'power3.out');
  const P1 = { r: 0, a: 0 };
  ft(P1, { a: 0 }, { a: 22 }, le(0) - .1, .5, 'power2.out');
  const f0 = ls(1) + 1.0;
  ft(P1, { r: 0 }, { r: (f0 - le(0)) * 30 }, le(0), f0 - le(0), 'none');
  ft(P1, { r: (f0 - le(0)) * 30 }, { r: (f0 - le(0)) * 30 + 900 }, f0, 2.6, 'power1.inOut');
  onTick(() => { d.arc.setAttribute('stroke-dasharray', `${P1.a.toFixed(2)} 100`); d.arc.setAttribute('transform', `rotate(${(-90 + P1.r).toFixed(1)} 190 190)`); });
  const ff = el('span', 'chip ff', FF + '기다리는 장면만 빨리감기', W); css(ff, { position: 'absolute', left: '960px', top: '650px' }); gsap.set(ff, { xPercent: -50, opacity: 0 });
  ft(ff, { opacity: 0, y: 20 }, { opacity: 1, y: 0 }, ls(1) + .6, .45, 'back.out(1.8)');
  ft(ff, { opacity: 1 }, { opacity: 0 }, D - 1.1, .35, 'power1.in');
  /* 끝: 오른쪽 위 작은 타이머 자리로 */
  const dm = M(d.root, {});
  dm.to({ x: 1795 - 960, y: 63 - 400 - 30, scale: .17, opacity: 0 }, D - .9, .9, 'power3.inOut');
  camInit({ s: 1 }); camTo({ s: 1.05 }, 0, D - 1, 'sine.inOut');
};
SC.s15 = () => {
  const f = makeCard(W, { x: 250, y: 100, w: 1420, h: 700 });
  f.bar.insertAdjacentHTML('beforeend', '<span class="tt">바탕화면</span>');
  const g = el('div', 'fgrid', null, f.skin);
  const mk = (n, x, y, k) => { const e = el('div', 'ficon', (k === 'f' ? ICON.folderBig : ICON.file) + `<span>${n}</span>`, g); css(e, { left: x + 'px', top: y + 'px', opacity: .45 }); return e; };
  mk('사진', 60, 40, 'f'); mk('메모', 60, 290, 'x');
  fadeIn(f.root, .02, .8, { dy: 50 });
  const cur = makeCursor(W, 1300, 640);
  cur.to({ opacity: 1 }, .4, .3, 'none');
  cur.to({ x: 760, y: 360 }, .7, .9, 'power2.inOut');
  const rc = lm(0, .3);
  cur.click(rc);
  const menu = makeMenu(W, { x: 772, y: 372, w: 360, items: ['새 폴더', '-', '붙여넣기', '정보 보기'] }); gsap.set(menu.root, { opacity: 0 });
  ft(menu.root, { opacity: 0, scale: .94, y: -10 }, { opacity: 1, scale: 1, y: 0 }, rc + .1, .25, 'power2.out');
  cur.to({ x: 830, y: 400 }, rc + .4, .45, 'power2.inOut');
  menu.hl(0, rc + .7);
  cur.click(rc + 1.1);
  fadeOut(menu.root, rc + 1.2, .25, { dy: 0 });
  const nf = el('div', 'ficon', ICON.folderBig + '<span class="nm" style="background:rgba(226,130,90,.28);border:1.5px solid rgba(226,130,90,.8);min-width:150px;text-align:center;font-weight:700"></span>', g);
  css(nf, { left: '470px', top: '200px' }); gsap.set(nf, { opacity: 0 });
  ft(nf, { opacity: 0, scale: .5 }, { opacity: 1, scale: 1 }, rc + 1.3, .5, 'back.out(1.8)');
  cur.to({ x: 1100, y: 560, opacity: 0 }, rc + 1.4, .6, 'power2.in');
  const nm = $('.nm', nf);
  const tA = ls(1) + .2;
  typer(nm, 'my-portfolio', tA, 9, Infinity);
  onTick(tt => { if (tt < tA) nm.textContent = '새 폴더'; });
  ft(nm, { backgroundColor: 'rgba(226,130,90,.28)' }, { backgroundColor: 'rgba(0,0,0,0)', borderColor: 'rgba(0,0,0,0)' }, tA + 2.0, .4, 'none');
  const note = el('div', 'note', '폴더 얘기는 2편에서', f.skin); css(note, { position: 'absolute', left: '40px', bottom: '28px', fontSize: '28px' }); gsap.set(note, { opacity: 0 });
  ft(note, { opacity: 0 }, { opacity: .85 }, ls(1) + 1.6, .5, 'power1.out');
  camInit({ s: 1 }); camFocus(855, 460, 1.16, tA - .3, 1.3);
};
SC.s16 = () => {
  const mkWin = (x, label) => {
    const c = makeCard(W, { x, y: 120, w: 780, h: 600 });
    c.bar.insertAdjacentHTML('beforeend', `<span class="tt">${label}</span>`);
    const g = el('div', 'fgrid', null, c.skin);
    const fi = el('div', 'ficon', ICON.folderBig + '<span>my-portfolio</span>', g); css(fi, { left: '70px', top: '60px' });
    return c;
  };
  const wl = mkWin(150, 'Windows'), wr = mkWin(990, 'Mac');
  fadeIn(wl.root, .02, .7, { dy: 50 }); fadeIn(wr.root, .15, .7, { dy: 50 });
  /* 윈도우: 폴더 안 빈 곳 오른쪽 클릭 → 터미널에서 열기 */
  const c1 = makeCursor(W, 700, 700); const r1 = ls(1) + .4;
  c1.to({ opacity: 1 }, ls(1) - .2, .3, 'none'); c1.to({ x: 520, y: 470 }, ls(1) - .1, .6, 'power2.inOut');
  c1.click(r1);
  const m1 = makeMenu(W, { x: 532, y: 482, w: 360, items: ['새로 만들기', '터미널에서 열기', '속성'] }); gsap.set(m1.root, { opacity: 0 });
  ft(m1.root, { opacity: 0, scale: .94 }, { opacity: 1, scale: 1 }, r1 + .1, .25, 'power2.out');
  c1.to({ x: 640, y: 568 }, r1 + .5, .5, 'power2.inOut'); m1.hl(1, r1 + 1.0); c1.click(lm(1, .85));
  c1.to({ opacity: 0 }, lm(1, .95), .3, 'none');
  /* 맥: 폴더 오른쪽 클릭 → 서비스 → 폴더에서 새로운 터미널 열기 */
  const c2 = makeCursor(W, 1500, 700); const r2 = ls(2) + .4;
  c2.to({ opacity: 1 }, ls(2) - .2, .3, 'none'); c2.to({ x: 1130, y: 330 }, ls(2) - .1, .6, 'power2.inOut');
  c2.click(r2);
  const m2 = makeMenu(W, { x: 1142, y: 342, w: 330, items: ['정보 가져오기', '서비스'], arrows: ['서비스'] }); gsap.set(m2.root, { opacity: 0 });
  ft(m2.root, { opacity: 0, scale: .94 }, { opacity: 1, scale: 1 }, r2 + .1, .25, 'power2.out');
  c2.to({ x: 1260, y: 438 }, r2 + .5, .5, 'power2.inOut'); m2.hl(1, r2 + .9);
  const m3 = makeMenu(W, { x: 1290, y: 470, w: 470, items: ['폴더에서 새로운 터미널 열기'] }); gsap.set(m3.root, { opacity: 0 });
  ft(m3.root, { opacity: 0, x: -14 }, { opacity: 1, x: 0 }, lm(2, .45), .3, 'power2.out');
  c2.to({ x: 1420, y: 505 }, lm(2, .55), .5, 'power2.inOut'); m3.hl(0, lm(2, .65)); c2.click(lm(2, .88));
  c2.to({ opacity: 0 }, lm(2, .95), .3, 'none');
  camInit({ s: 1 }); camFocus(540, 430, 1.14, ls(1) - .2, 1.0); camFocus(1380, 430, 1.14, ls(2) - .2, 1.1);
  /* 까만 창이 떴어요 */
  const op = ls(3) - .5;
  camFocus(960, 470, 1, op, .9);
  [wl, wr].forEach(c => { ft(c.shade, { opacity: 0 }, { opacity: .7 }, op, .6, 'power1.inOut'); ft(c.root, { scale: 1, opacity: 1 }, { scale: .92, opacity: .35 }, op, .8, 'power2.inOut'); });
  [m1.root, m2.root, m3.root].forEach(e => ft(e, { opacity: 1 }, { opacity: 0 }, op, .3, 'none'));
  const t = makeTerm(W, { x: 460, y: 250, w: 1000, h: 470, shell: true, title: '터미널', path: 'my-portfolio' });
  t.root.style.zIndex = 10;
  ft(t.root, { opacity: 0, scale: .8, y: 40, filter: 'blur(10px)' }, { opacity: 1, scale: 1, y: 0, filter: 'blur(0px)' }, op + .25, .7, 'power3.out');
  const sh = shellLine(t.body); softBlink(sh.blk);
  const a = big('^해킹^ 아니에요', { y: 150, size: 84 });
  bigPop(a, ls(3) + .5);
};
SC.s17 = () => {
  const t = termWithMorph(Object.assign({ shell: true, path: 'my-portfolio' }, TERM));
  const sh = shellLine(t.body);
  const tA = ls(0) + .3;
  typer(sh.cmd, 'claude', tA, 7, Infinity);
  softBlink(sh.blk, 0, tA);
  const ek = enterKey(); const dk = downKey();
  keyShow(ek, tA + .6, 1.4); ek.press('Enter', tA + 1.15);
  const go = tA + 1.4;
  fadeOut(sh.root, go, .4, { dy: -20 });
  t.morph(go + .1);
  /* 1) 화면 색 */
  const step = (q, opts, top = 50) => { const c = makeChoice(t.body, { top, q, opts }); gsap.set(c.root, { opacity: 0 }); return c; };
  const c1 = step('화면 색을 골라 주세요', ['어두운 화면', '밝은 화면']);
  fadeIn(c1.root, ls(1) - .1, .5);
  keyShow(ek, lm(1, .6), 1.2); ek.press('Enter', lm(1, .85)); c1.confirm(lm(1, .85));
  fadeOut(c1.root, le(1) + .2, .35);
  /* 2) 로그인 → 브라우저 로그인 빨리감기 */
  const c2 = step('로그인 방법을 골라 주세요', ['1. 구독 계정으로 로그인', '2. Console 계정으로 로그인']);
  fadeIn(c2.root, ls(2) - .1, .5);
  c2.confirm(lm(2, .7));
  const pr = progRow(t.body, 400); gsap.set(pr.row, { opacity: 0 });
  const ln = el('div', 'note', '브라우저에서 로그인', t.body); css(ln, { position: 'absolute', left: '40px', top: '346px' }); gsap.set(ln, { opacity: 0 });
  const fs = le(2) + .2, fe = ls(3) - 1.0;
  fadeIn(pr.row, fs, .4, { dy: 16 }); fadeIn(ln, fs + .1, .4, { dy: 16 }); progress(pr.fill, fs + .2, fe);
  const ck = checkBadge(t.body, 1180, 342, 56); ck.pop(fe);
  fadeOut([c2.root, pr.row, ln, ck.root], ls(3) - .5, .35);
  /* 3) 폴더 신뢰 */
  const c3 = step('이 폴더를 믿나요?', ['No, exit', 'Yes, I trust this folder']);
  const pth = el('div', 'note', '~/Desktop/my-portfolio', c3.root); css(pth, { position: 'absolute', right: 0, top: '6px', fontSize: '28px', color: 'rgba(246,238,231,.4)' });
  fadeIn(c3.root, ls(3) - .1, .5);
  const exitNote = el('div', 'note', '그냥 엔터 → 꺼짐', c3.root); css(exitNote, { position: 'absolute', left: '560px', top: '86px', color: '#F4A584' }); gsap.set(exitNote, { opacity: 0 });
  ft(exitNote, { opacity: 0, x: -16 }, { opacity: 1, x: 0 }, ls(4) + .2, .4, 'power3.out');
  ft(exitNote, { opacity: 1 }, { opacity: 0 }, ls(5) + .1, .3, 'none');
  ft(c3.sel.el, { borderColor: 'rgba(226,130,90,.55)' }, { borderColor: 'rgba(226,130,90,1)' }, ls(4) + .1, .3, 'none');
  ft(c3.sel.el, { borderColor: 'rgba(226,130,90,1)' }, { borderColor: 'rgba(226,130,90,.55)' }, ls(5), .3, 'none');
  fadeIn(dk.root, ls(5) + .1, .35, { dy: 20 }); dk.press('↓', lm(5, .35)); c3.select(1, lm(5, .38));
  keyShow(ek, ls(5) + .1, 2.6); ek.press('Enter', lm(5, .85)); c3.confirm(lm(5, .85));
  fadeOut(dk.root, ls(5) + 2.7, .3, { dy: 10 });
  fadeOut(c3.root, ls(6) - .2, .35);
  /* 4) 입력칸 → 준비 끝 */
  const inp = makeInput(t.body, { top: 420 }); gsap.set(inp.root, { opacity: 0 });
  fadeIn(inp.root, ls(6) + .05, .5, { dy: 24 }); typer(inp.typed, '', 0, 1, Infinity, inp.caret);
  ft(inp.glow, { opacity: 0 }, { opacity: 1 }, ls(6) + .4, .4, 'power1.out');
  t.status('ready', ls(6) + .3);
  camInit({ s: 1 });
  camFocus(840, 330, 1.08, ls(0) - .2, 1.0);
  camFocus(960, 430, 1.0, go + .2, 1.2);
  camFocus(900, 360, 1.08, ls(3) - .2, 1.2);
  camFocus(960, 580, 1.06, ls(6) + .1, 1.2);
};
function promptTerm(o = {}){
  const t = makeTerm(W, Object.assign({ title: 'Claude Code', status: o.status || 'ready' }, TERM));
  return t;
}
SC.s18 = () => {
  const t = promptTerm();
  const inp = makeInput(t.body, { top: 420, tall: true, h: 160 });
  ft(inp.glow, { opacity: 0 }, { opacity: 1 }, ls(0) + .2, .4, 'power1.out');
  const P1 = '내 포트폴리오 홈페이지 만들어줘. 자기소개랑 프로젝트 3개 넣어서 깔끔하게!';
  const sendAt = ls(3) + .1;
  typer(inp.typed, P1, ls(1) + .5, 6.4, sendAt, inp.caret);
  ft(inp.glow, { opacity: 1 }, { opacity: 0 }, sendAt, .3, 'power1.in');
  ft(inp.root, { scale: 1 }, { scale: .985 }, sendAt - .08, .08, 'power1.in'); ft(inp.root, { scale: .985 }, { scale: 1 }, sendAt, .25, 'back.out(3)');
  t.status('sent', sendAt);
  const ek = enterKey(); keyShow(ek, sendAt - .5, 1.3); ek.press('Enter', sendAt - .05);
  const bub = el('div', 'ubub', P1, t.body); css(bub, { top: '40px', maxWidth: '900px' }); gsap.set(bub, { opacity: 0 });
  ft(bub, { opacity: 0, y: 330, scale: .94 }, { opacity: 1, y: 0, scale: 1 }, sendAt, .6, 'power3.out');
  camInit({ s: 1 }); camFocus(960, 560, 1.07, ls(0), 1.4); camFocus(960, 470, 1.0, sendAt - .1, 1.0);
};
function workingLog(t, o){
  const bub = el('div', 'ubub', o.bubble, t.body); css(bub, { top: '30px', maxWidth: '900px', fontSize: '30px' });
  const row = el('div', 'row', null, t.body); css(row, { top: (o.rowTop || 200) + 'px', height: '60px' });
  const fc = el('span', 'fchip', ICON.fileSm + 'index.html<span class="ic" style="position:relative;width:30px;height:30px"></span>', row);
  const ic = $('.ic', fc); const pen = el('span', null, ICON.pencil, ic), chk = el('span', null, ICON.check, ic);
  [pen, chk].forEach(e => css(e, { position: 'absolute', inset: 0 }));
  const lab = el('span', 'note', o.label || '만드는 중', row);
  gsap.set(chk, { scale: 0 });
  return { bub, row, fc, pen, chk, lab };
}
SC.s19 = () => {
  const t = promptTerm({ status: 'sent' });
  const w = workingLog(t, { bubble: '내 포트폴리오 홈페이지 만들어줘. 자기소개랑 프로젝트 3개 넣어서 깔끔하게!', rowTop: 210 });
  gsap.set([w.row], { opacity: 0 });
  fadeIn(w.row, ls(2) + .1, .45, { dy: 16 });
  onTick(tt => { w.pen.style.opacity = tt > ls(2) ? (.4 + .6 * (.5 + .5 * Math.cos(2 * Math.PI * (tt - ls(2)) * .8))).toFixed(3) : 0; });
  const tg = toggleEl(t.body, 540);
  ft(tg.row, { opacity: .55 }, { opacity: 1 }, ls(0), .4, 'none');
  ft(tg.knob, { x: 0 }, { x: 34 }, ls(0) + .3, .4, 'back.out(2)');
  ft(tg.row, { scale: 1 }, { scale: 1.06 }, ls(0) + .3, .3, 'power2.out'); ft(tg.row, { scale: 1.06 }, { scale: 1 }, ls(0) + .8, .5, 'power2.inOut');
  /* 확인 창 */
  const dlg = makeCard(W, { x: 1010, y: 300, w: 620, h: 380, haloC: true });
  dlg.root.style.zIndex = 8;
  dlg.bar.insertAdjacentHTML('beforeend', '<span class="tt">확인 창</span>');
  const db = el('div', 'tbody', null, dlg.skin);
  const ch = makeChoice(db, { top: 34, q: '이 작업을 해도 될까요?', opts: ['Yes', 'No'] });
  gsap.set(dlg.root, { opacity: 0 });
  ft(dlg.root, { opacity: 0, scale: .9, y: 30 }, { opacity: 1, scale: 1, y: 0 }, ls(3) + .2, .5, 'back.out(1.5)');
  ft(dlg.halo, { opacity: 0 }, { opacity: 1 }, ls(3) + .5, .4, 'power1.out'); ft(dlg.halo, { opacity: 1 }, { opacity: .35 }, ls(3) + 1.3, .8, 'power1.inOut');
  ch.confirm(lm(4, .72));
  ft(dlg.root, { opacity: 1, scale: 1 }, { opacity: 0, scale: .96 }, lm(4, .72) + .5, .4, 'power2.in');
  ft(t.shade, { opacity: 0 }, { opacity: .45 }, ls(3) + .2, .5, 'power1.inOut'); ft(t.shade, { opacity: .45 }, { opacity: 0 }, lm(4, .72) + .5, .5, 'power1.inOut');
  camInit({ s: 1 }); camFocus(780, 600, 1.1, ls(0) - .1, 1.2); camFocus(960, 470, 1.0, ls(1) + .3, 1.3);
  camFocus(1100, 470, 1.04, ls(3) + .1, 1.2); camFocus(960, 470, 1.0, lm(4, .8), 1.0);
};
SC.s20 = () => {
  const t = promptTerm({ status: 'sent' });
  const w = workingLog(t, { bubble: '내 포트폴리오 홈페이지 만들어줘. 자기소개랑 프로젝트 3개 넣어서 깔끔하게!', rowTop: 210 });
  const pr = progRow(t.body, 330); gsap.set(pr.row, { opacity: 0 });
  fadeIn(pr.row, .3, .4, { dy: 16 });
  const done = D - 1.1;
  progress(pr.fill, .5, done);
  onTick(tt => { w.pen.style.opacity = tt < done ? (.4 + .6 * (.5 + .5 * Math.cos(2 * Math.PI * tt * .8))).toFixed(3) : 0; });
  ft(w.chk, { scale: 0 }, { scale: 1 }, done, .4, 'back.out(2.4)');
  t.status('done', done);
  const lab2 = el('span', 'note', '완료', w.row); gsap.set(lab2, { opacity: 0, position: 'absolute', left: '262px' });
  ft(w.lab, { opacity: 1 }, { opacity: 0 }, done, .2, 'none'); ft(lab2, { opacity: 0 }, { opacity: 1 }, done + .1, .3, 'none');
  const lines = el('div', null, null, t.body); css(lines, { position: 'absolute', left: '40px', top: '420px', width: '900px' });
  ['자기소개 섹션', '프로젝트 카드 3개', '연락처'].forEach((s, i) => {
    const r = el('div', 'note', `<span style="color:#B3BCFA;margin-right:14px">+</span>${s}`, lines); css(r, { height: '50px' });
    gsap.set(r, { opacity: 0 }); fadeIn(r, 1.4 + i * 1.6, .4, { dy: 14 });
  });
  camInit({ s: 1.05 }); camTo({ s: 1 }, 0, D, 'sine.inOut');
};
SC.s21 = () => {
  const t = promptTerm({ status: 'done' });
  const tm = M(t.root, {});
  const w = workingLog(t, { bubble: '내 포트폴리오 홈페이지 만들어줘. 자기소개랑 프로젝트 3개 넣어서 깔끔하게!', rowTop: 210, label: '완료' });
  gsap.set(w.chk, { scale: 1 }); gsap.set(w.pen, { opacity: 0 });
  ft(t.halo, { opacity: 0 }, { opacity: 1 }, ls(0), .4, 'power1.out');
  const out = ls(1) - .4;
  tm.to({ scale: .9, y: -40, opacity: .0 }, out, .8);
  const f = makeFolder(W, { x: 360, y: 250, w: 1200, h: 570, name: 'my-portfolio' });
  const fm = M(f.root, { opacity: 0, y: 60, scale: .96 }); fm.to({ opacity: 1, y: 0, scale: 1 }, out + .1, .8, 'power3.out');
  const file = f.addFile('index.html', 150, 130);
  gsap.set(file, { opacity: 0 });
  ft(file, { opacity: 0, scale: .5 }, { opacity: 1, scale: 1 }, out + .6, .55, 'back.out(1.8)');
  /* HTML = 웹페이지 설계도 */
  const ar = arrowSvg(f.grid, 400, 230, 200); ar.draw(lm(2, .25));
  const wf = pageWire(f.grid, 680, 100); wf.draw(lm(2, .4));
  const a = big('HTML ~=~ 웹페이지 *설계도*', { y: 140, size: 88 });
  bigIn(a, ls(2) + .1);
  bigOut(a, ls(3) - .3);
  ft([ar.root, wf.root], { opacity: 1 }, { opacity: 0 }, ls(3) - .3, .4, 'none');
  const cur = makeCursor(W, 1200, 760);
  cur.to({ opacity: 1 }, ls(3) - .5, .3, 'none'); cur.to({ x: 600, y: 520 }, ls(3) - .4, .55, 'power2.inOut');
  cur.click(ls(3) + .15, true);
  camInit({ s: 1 }); camFocus(595, 470, 1.3, ls(1) + .2, 1.3); camFocus(960, 470, 1.0, ls(2), 1.0); camFocus(620, 480, 1.18, ls(3) - .4, 1.0);
};
SC.s22 = () => {
  const a = big('^짠^', { y: 420, size: 180 });
  bigPop(a, ls(0) - .1);
  ft(a.el, { opacity: 1, y: 0, scale: 1 }, { opacity: 0, y: -120, scale: .8 }, ls(0) + 1.05, .5, 'power2.in');
  const b = makeBrowser(W, Object.assign({}, BRW, { pages: ['step01'] }));
  const bm = M(b.root, { opacity: 0, scale: .4 });
  bm.to({ opacity: 1, scale: 1 }, ls(0) + .95, .8, 'power3.out');
  ft(b.loadline, { width: '0%', opacity: 1 }, { width: '100%', opacity: 1 }, ls(0) + 1.0, .6, 'power1.inOut');
  ft(b.loadline, { opacity: 1 }, { opacity: 0 }, ls(0) + 1.6, .2, 'none');
  b.focus('step01', 'name', 1.9, ls(1) - .1, 1.1);
  b.focus('step01', 'contact', 1.35, lm(1, .55), 1.2);
  b.view({ cx: 640, top: 0, z: 1 }, ls(2), 1.3);
  camInit({ s: 1 }); camTo({ s: 1.03 }, ls(0) + 1, 3, 'sine.inOut');
};
const PROMPT2 = ['내 정보로 바꿔줘.', '이름은 김하늘이고 데이터 분석가야. 한 줄 소개는 "숫자 속에서 이야기를 찾는 데이터 분석가"로 해줘. 이메일은 hello@example.com이야.',
  '프로젝트 3개는 이거야.', '1. 매출 대시보드: 동네 카페 1년 치 매출로 요일·시간대별 인기 메뉴를 찾았어. 엑셀, 피벗 테이블 사용.',
  '2. 고객 이탈 분석: 온라인 쇼핑몰 주문 기록에서 발길이 끊기기 쉬운 고객 특징을 찾아서 쿠폰 대상을 정했어. SQL 사용.',
  '3. 설문 리포트: 고객 설문 500건에서 만족도에 영향을 주는 요인 3가지를 찾았어. 구글 시트, 파이썬 사용.', '그리고 파일 하나로 만들어줘. 더블클릭하면 바로 열리게.'];
const BIGTERM = { x: 230, y: 100, w: 1460, h: 756 };
SC.s23 = () => {
  /* 빈칸 템플릿 (가상 인물) */
  const tp = makeCard(W, { x: 510, y: 110, w: 900, h: 640 });
  tp.bar.insertAdjacentHTML('beforeend', '<span class="tt">내 정보 빈칸</span>');
  const tb = el('div', 'tbody', null, tp.skin); tb.style.padding = '40px 50px';
  const rows = [['이름', '김하늘'], ['하는 일', '데이터 분석가'], ['한 줄 소개', '숫자 속에서 이야기를 찾는…'], ['이메일', 'hello@example.com'], ['프로젝트', '3개']];
  rows.forEach(([k, v], i) => {
    const r = el('div', null, `<span style="display:inline-block;width:220px;font:500 32px/1 var(--kr);color:rgba(246,238,231,.55)">${k}</span><span class="v" style="font:700 34px/1 var(--kr);color:#fff"></span><i style="display:block;margin:14px 0 0 220px;height:2px;width:520px;background:rgba(246,238,231,.18)"></i>`, tb);
    css(r, { height: '100px' });
    typer($('.v', r), v, .9 + i * .55 + (i > 0 ? ls(0) - 1.2 : 0), 14, Infinity);
  });
  fadeIn(tp.root, .1, .7, { dy: 50 });
  const tpm = M(tp.root, {}); tpm.to({ x: -380, scale: .7, opacity: 0 }, ls(1) - .3, .8, 'power3.inOut');
  /* 프롬프트 2 붙여 넣기 */
  const t = makeTerm(W, Object.assign({ title: 'Claude Code', status: 'ready' }, BIGTERM));
  const tm = M(t.root, { opacity: 0, x: 200, scale: .96 }); tm.to({ opacity: 1, x: 0, scale: 1 }, ls(1) - .2, .8, 'power3.out');
  const inp = makeInput(t.body, { top: 24, tall: true, h: 630 }); inp.root.style.alignItems = 'flex-start';
  const box = inp.typed.parentNode; inp.typed.remove(); inp.caret.remove(); box.style.width = '1290px';
  const lineEls = PROMPT2.map((s, i) => { const d = el('div', null, null, box); css(d, { font: '500 29px/1.52 var(--kr)', color: 'rgba(246,238,231,.92)', marginBottom: '4px', position: 'relative' });
    if (i === PROMPT2.length - 1){ d.innerHTML = `<span class="mk" style="position:absolute;left:-8px;right:auto;width:0;top:2px;bottom:2px;border-radius:8px;background:rgba(226,130,90,.34)"></span><span style="position:relative;font-weight:700;color:#fff">${s}</span>`; }
    else d.textContent = s; return d; });
  const pasteAt = ls(1) + .5;
  ft(lineEls, { opacity: 0, y: 14 }, { opacity: 1, y: 0, stagger: .05 }, pasteAt, .35, 'power2.out');
  ft(inp.glow, { opacity: 0 }, { opacity: 1 }, pasteAt, .3, 'power1.out'); ft(inp.glow, { opacity: 1 }, { opacity: .4 }, pasteAt + .8, .6, 'power1.inOut');
  /* 전화번호·집 주소 ✕ */
  tm.to({ x: -230, scale: .78 }, ls(3) - .2, .9);
  const a = big('전화번호|집 주소 ^✕^', { x: 1560, y: 430, size: 76 });
  bigIn(a, ls(3) + .2); bigOut(a, ls(4) - .35);
  tm.to({ x: 0, scale: 1 }, ls(4) - .3, .9);
  /* 마지막 줄 */
  const mk = $('.mk', lineEls[lineEls.length - 1]);
  ft(mk, { width: 0 }, { width: 880 }, ls(4) + .5, .8, 'power2.out');
  camInit({ s: 1 });
  camFocus(900, 600, 1.15, ls(4) + .2, 1.3, 'power2.inOut', 960, 470);
  if (SPEC.timer) SPEC.timer.hide = [[ls(4) + .1, ls(6) + .3]]; camFocus(960, 470, 1.0, ls(6) + .1, 1.3);
};
SC.s24 = () => {
  /* 0~3초: 빨리감기 → DONE */
  const t = makeTerm(W, Object.assign({ title: 'Claude Code', status: 'sent' }, TERM));
  const w = workingLog(t, { bubble: '내 정보로 바꿔줘. 이름은 김하늘이고 … 파일 하나로 만들어줘.', rowTop: 200, label: '고치는 중' });
  const pr = progRow(t.body, 320);
  const done = ls(0) - .6;
  progress(pr.fill, .1, done);
  onTick(tt => { w.pen.style.opacity = tt < done ? (.4 + .6 * (.5 + .5 * Math.cos(2 * Math.PI * tt * .8))).toFixed(3) : 0; });
  ft(w.chk, { scale: 0 }, { scale: 1 }, done, .4, 'back.out(2.4)');
  t.status('done', done);
  ft(t.root, { opacity: 1, scale: 1 }, { opacity: 0, scale: .92 }, ls(0) - .15, .6, 'power2.in');
  /* 브라우저 새로고침 */
  const b = makeBrowser(W, Object.assign({}, BRW, { pages: ['step01', 'step02'], mode: 'fade' }));
  gsap.set(b.layers[1], { opacity: 0 });
  const bm = M(b.root, { opacity: 0, scale: 1.04 }); bm.to({ opacity: 1, scale: 1 }, ls(0) - .1, .7, 'power3.out');
  const keys = makeKeys(W, { x: 960, y: 330, groups: [{ keys: ['F5'], label: '윈도우' }, { keys: ['Cmd', 'R'], label: '맥', id: 'm' }] });
  gsap.set(keys.root, { xPercent: -50, opacity: 0 }); keys.root.style.zIndex = 12;
  css(keys.root, { padding: '30px 42px 24px', borderRadius: '30px', background: 'rgba(28,21,23,.94)', border: '1.5px solid rgba(246,238,231,.16)', boxShadow: '0 30px 70px rgba(0,0,0,.55)' });
  ft(b.shade, { opacity: 0 }, { opacity: .55 }, ls(1) - .2, .4, 'power1.inOut');
  ft(keys.root, { opacity: 0, y: 20, scale: .94 }, { opacity: 1, y: 0, scale: 1 }, ls(1) - .15, .45, 'power3.out');
  keys.press('F5', lm(1, .3)); keys.press('m0', lm(1, .72)); keys.press('m1', lm(1, .72));
  ft(keys.root, { opacity: 1 }, { opacity: 0 }, le(1) + .1, .3, 'power2.in');
  ft(b.shade, { opacity: .55 }, { opacity: 0 }, le(1) + .1, .4, 'power1.inOut');
  b.reload(lm(1, .33));
  ft(b.layers[1], { opacity: 0 }, { opacity: 1 }, lm(1, .33) + .45, .35, 'power1.inOut');
  b.focus('step02', 'name', 1.55, ls(2) - .1, 1.2);
  b.focus('step02', 'projects', 1.05, ls(3) - .1, 1.3);
  b.view({ cx: 640, top: 0, z: 1 }, ls(4) - .1, 1.2);
  /* 있던 파일을 고친 것 → 주소 막대에 연필 */
  const addr = $('.addr', b.bar); const pn = el('span', null, ICON.pencil, addr); css(pn, { width: '30px', height: '30px', marginLeft: '6px' });
  gsap.set(pn, { scale: 0 });
  ft(pn, { scale: 0 }, { scale: 1 }, lm(4, .55), .4, 'back.out(2.4)');
  ft(addr, { boxShadow: '0 0 0 0px rgba(226,130,90,0)' }, { boxShadow: '0 0 0 3px rgba(226,130,90,.8)' }, lm(4, .5), .4, 'power1.out');
  camInit({ s: 1 }); camTo({ s: 1.02, y: 8 }, lm(4, .45), 1.4);
};
SC.s25 = () => {
  const b = makeBrowser(W, Object.assign({}, BRW, { pages: ['step02'] }));
  b.viewInit({ top: 0, z: 1 });
  const bm = M(b.root, {});
  b.view({ top: 60, z: 1.08 }, .2, ls(1), 'sine.inOut');
  bm.to({ scale: .9, y: -30 }, ls(1) - .1, .9);
  ft(b.shade, { opacity: 0 }, { opacity: .6 }, ls(1) - .1, .6, 'power1.inOut');
  const t = makeTerm(W, Object.assign({ title: 'Claude Code', status: 'ready' }, TERM)); t.root.style.zIndex = 5;
  const tm = M(t.root, { opacity: 0, y: 80, scale: .96 }); tm.to({ opacity: 1, y: 0, scale: 1 }, ls(1) - .05, .8, 'power3.out');
  const old = workingLog(t, { bubble: '내 정보로 바꿔줘. 이름은 김하늘이고 … 파일 하나로 만들어줘.', rowTop: 140, label: '완료' });
  gsap.set(old.chk, { scale: 1 }); gsap.set(old.pen, { opacity: 0 }); gsap.set([old.bub, old.row], { opacity: .45 });
  const inp = makeInput(t.body, { top: 480 });
  const sendAt = lm(2, .62);
  typer(inp.typed, '색을 파스텔톤으로 바꿔줘', ls(2) + .1, 7, sendAt, inp.caret);
  ft(inp.glow, { opacity: 0 }, { opacity: 1 }, ls(2), .3, 'power1.out'); ft(inp.glow, { opacity: 1 }, { opacity: 0 }, sendAt, .3, 'power1.in');
  const ek = enterKey(); keyShow(ek, sendAt - .5, 1.2); ek.press('Enter', sendAt - .05);
  t.status('sent', sendAt);
  ft([old.bub, old.row], { opacity: .45 }, { opacity: 0 }, sendAt, .3, 'none');
  const bub = el('div', 'ubub', '색을 파스텔톤으로 바꿔줘', t.body); css(bub, { top: '30px' }); gsap.set(bub, { opacity: 0 });
  ft(bub, { opacity: 0, y: 400, scale: .94 }, { opacity: 1, y: 0, scale: 1 }, sendAt, .6, 'power3.out');
  const pr = progRow(t.body, 160); gsap.set(pr.row, { opacity: 0 });
  fadeIn(pr.row, sendAt + .4, .4, { dy: 16 });
  const done = D - .7;
  progress(pr.fill, sendAt + .5, done);
  t.status('done', done);
  camInit({ s: 1 }); camFocus(960, 470, 1.0, 0, .1); camFocus(960, 560, 1.05, ls(2), 1.0); camFocus(960, 470, 1.0, sendAt + .2, 1.0);
};
SC.s26 = () => {
  const b = makeBrowser(W, Object.assign({}, BRW, { pages: ['step02', 'final'] }));
  const bm = M(b.root, { opacity: 0, scale: 1.04 }); bm.to({ opacity: 1, scale: 1 }, 0, .6, 'power3.out');
  b.reload(ls(0) + .1);
  const swAt = ls(0) + .55;
  ft(b.V, { sw: 0 }, { sw: 1 }, swAt, 1.1, 'power2.inOut');
  ft(P.bg, { cool: .35 }, { cool: 1 }, swAt, 1.5, 'sine.inOut');
  ft(b.halo, { opacity: 0 }, { opacity: 1 }, swAt + .9, .4, 'power1.out'); ft(b.halo, { opacity: 1 }, { opacity: 0 }, swAt + 1.6, .8, 'power1.in');
  /* 전후 비교 */
  const b2 = makeBrowser(W, Object.assign({}, BRW, { pages: ['step02'] }));
  b2.root.style.zIndex = 0; b.root.style.zIndex = 1;
  const S = .48;
  const b2m = M(b2.root, { opacity: 0, scale: S, x: 0, y: -60 });
  const cmp = ls(1) - .3;
  bm.to({ scale: S, x: 400, y: -60 }, cmp, 1.0, 'power3.inOut');
  ft(b2.root, { opacity: 0 }, { opacity: 1 }, cmp + .1, .3, 'none');
  b2m.to({ x: -400 }, cmp, 1.0, 'power3.inOut');
  const lab = (txt, x, dotc) => { const c = el('span', 'chip', `<span class="d" style="background:${dotc};box-shadow:0 0 12px ${dotc}"></span>${txt}`, W); css(c, { position: 'absolute', left: x + 'px', top: '150px' }); gsap.set(c, { xPercent: -50, opacity: 0 }); return c; };
  const la = lab('수정 전', 560, '#E2825A'), lb = lab('수정 후', 1360, '#8C98F2');
  fadeIn(la, cmp + .8, .4, { dy: 16 }); fadeIn(lb, cmp + .9, .4, { dy: 16 });
  const a = big('수정도 ^말로^', { y: 770, size: 80 });
  bigIn(a, ls(2) + .05);
  camInit({ s: 1 }); camTo({ s: 1.03 }, cmp + 1, D - cmp - 1, 'sine.inOut');
};
SC.s27 = () => {
  const d = dial(W, 960, 400, 170, SPEC.finalTime || '--:--');
  const dm = M(d.root, { x: 1795 - 960, y: 63 - 400 - 30, scale: .17, opacity: 0 });
  d.arc.setAttribute('stroke-dasharray', '22 100');
  dm.to({ opacity: 1 }, 0, .3, 'none');
  dm.to({ x: 0, y: 0, scale: 1 }, ls(0) - .2, 1.0, 'power3.inOut');
  const stopAt = lm(0, .6);
  onTick(tt => { const rot = tt < stopAt ? tt * 14 : stopAt * 14; d.arc.setAttribute('transform', `rotate(${(-90 + rot).toFixed(1)} 190 190)`); });
  ft(d.root, { scale: 1 }, { scale: 1.05 }, stopAt, .12, 'power2.out'); ft(d.root, { scale: 1.05 }, { scale: 1 }, stopAt + .14, .4, 'power2.inOut');
  ft(d.arc, { stroke: '#E2825A' }, { stroke: '#8C98F2' }, stopAt, .4, 'none');
  /* 실측 시간 자리 (말 사이 빈칸) */
  const gapT = L[1].g != null ? ls(1) + L[1].g : lm(1, .5);
  ft(d.dg, { scale: 1, color: '#ffffff' }, { scale: 1.08, color: '#F4A584' }, gapT, .3, 'power2.out');
  ft(d.dg, { scale: 1.08, color: '#F4A584' }, { scale: 1, color: '#ffffff' }, gapT + 1.2, .4, 'power2.inOut');
  dm.to({ y: -60, scale: .6, opacity: 0 }, ls(2) - .4, .7, 'power2.in');
  const f = makeFolder(W, { x: 460, y: 170, w: 1000, h: 560, name: 'my-portfolio' });
  const fm = M(f.root, { opacity: 0, y: 60 }); fm.to({ opacity: 1, y: 0 }, ls(2) - .2, .8, 'power3.out');
  const file = f.addFile('index.html', 415, 120);
  const ck = checkBadge(f.grid, 550, 110, 64); ck.pop(lm(2, .6));
  ft(f.halo, { opacity: 0 }, { opacity: 1 }, lm(2, .6), .4, 'power1.out'); ft(f.halo, { opacity: 1 }, { opacity: .3 }, lm(2, .6) + .8, .8, 'power1.inOut');
  camInit({ s: 1 }); camTo({ s: 1.06 }, ls(0), ls(2) - ls(0), 'sine.inOut'); camTo({ s: 1.0 }, ls(2) - .4, 1, 'power2.inOut');
};

/* ===================== 막히는 곳 ===================== */
SC.s29 = () => {
  const t = termWithMorph(Object.assign({ shell: true, path: 'my-portfolio' }, TERM));
  const sh = shellLine(t.body);
  typer(sh.cmd, 'claude', .3, 8, Infinity); softBlink(sh.blk);
  const ek = enterKey(); const dk = downKey();
  keyShow(ek, .7, 1.0); ek.press('Enter', 1.2);
  const go = 1.45;
  fadeOut(sh.root, go, .3, { dy: -20 }); t.morph(go + .05);
  const c = makeChoice(t.body, { top: 50, q: '이 폴더를 믿나요?', opts: ['No, exit', 'Yes, I trust this folder'] }); gsap.set(c.root, { opacity: 0 });
  fadeIn(c.root, go + .3, .45);
  /* 그냥 엔터 → 꺼짐 */
  const xA = lm(1, .55);
  keyShow(ek, ls(1) + .2, 2.2); ek.press('Enter', xA); c.confirm(xA);
  ft(t.shade, { opacity: 0 }, { opacity: .55 }, xA + .3, .5, 'power1.inOut');
  const off = el('div', 'note', '종료됨', t.body); css(off, { position: 'absolute', left: '44px', top: '440px', fontSize: '34px', zIndex: 10 }); gsap.set(off, { opacity: 0 });
  ft(off, { opacity: 0 }, { opacity: 1 }, xA + .4, .4, 'none');
  /* No, exit = 끝내기 */
  const eq = el('div', 'note', '= 끝내기', c.root); css(eq, { position: 'absolute', left: '360px', top: '86px', color: '#F4A584', fontWeight: 700, fontSize: '36px' }); gsap.set(eq, { opacity: 0 });
  ft(eq, { opacity: 0, x: -20, scale: .9 }, { opacity: 1, x: 0, scale: 1 }, lm(2, .45), .45, 'back.out(1.8)');
  ft(t.shade, { opacity: .55 }, { opacity: .15 }, ls(2), .4, 'none');
  /* 다시 켜고 ↓ Yes 엔터 */
  ft(t.shade, { opacity: .15 }, { opacity: 0 }, ls(3) - .1, .3, 'none');
  ft([off, eq], { opacity: 1 }, { opacity: 0 }, ls(3) - .1, .3, 'none');
  fadeIn(dk.root, ls(3) + .2, .35, { dy: 20 }); dk.press('↓', lm(3, .45)); c.select(1, lm(3, .48));
  keyShow(ek, ls(3) + .2, 5.0); ek.press('Enter', lm(3, .85)); c.confirm(lm(3, .85));
  /* 마우스 클릭 ✕ */
  const cur = makeCursor(W, 1300, 760);
  cur.to({ opacity: 1 }, ls(4) - .1, .3, 'none'); cur.to({ x: 760, y: 330 }, ls(4), .6, 'power2.inOut'); cur.click(ls(4) + .7);
  const xm = el('div', null, '<svg viewBox="0 0 40 40" width="40" height="40"><path d="M8 8l24 24M32 8L8 32" stroke="#E2825A" stroke-width="6" stroke-linecap="round"/></svg>', W);
  css(xm, { position: 'absolute', left: '800px', top: '300px' }); gsap.set(xm, { opacity: 0 });
  ft(xm, { opacity: 0, scale: .4 }, { opacity: 1, scale: 1 }, ls(4) + .8, .35, 'back.out(2.4)');
  cur.to({ opacity: 0 }, ls(5) - .1, .3, 'none'); ft(xm, { opacity: 1 }, { opacity: 0 }, ls(5) - .1, .3, 'none');
  fadeOut(dk.root, ls(5), .3, { dy: 10 });
  camInit({ s: 1 }); camFocus(900, 360, 1.08, ls(1), 1.2); camFocus(960, 470, 1.0, ls(5) - .2, 1.2);
};
SC.s30 = () => {
  const mk = (page, x) => { const b = makeBrowser(W, Object.assign({}, BRW, { pages: [page] })); persp(b.root); const m = M(b.root, { opacity: 0, scale: .48, x, y: -100, rotationY: x < 0 ? 10 : -10 }); return { b, m }; };
  const A = mk('step01', -400), B = mk('final', 400);
  A.m.to({ opacity: 1 }, .05, .6, 'power1.out'); B.m.to({ opacity: 1 }, .2, .6, 'power1.out');
  A.b.view({ top: 200 }, .3, ls(3) - .5, 'sine.inOut'); B.b.view({ top: 200 }, .3, ls(3) - .5, 'sine.inOut');
  const a = big('달라도 *정상*', { y: 700, size: 92 });
  bigIn(a, ls(1) + .1);
  const bub = el('div', 'ubub', '버튼 색만 더 진하게', W); css(bub, { position: 'absolute', left: '960px', right: 'auto', top: '640px' }); gsap.set(bub, { xPercent: -50, opacity: 0 });
  bigOut(a, ls(2) - .2);
  ft(bub, { opacity: 0, y: 40, scale: .9 }, { opacity: 1, y: 0, scale: 1 }, ls(2) + .1, .5, 'back.out(1.7)');
  /* /undo */
  const u0 = ls(3) - .3;
  A.m.to({ opacity: 0, x: -700 }, u0, .7, 'power2.in'); B.m.to({ opacity: 0, x: 700 }, u0, .7, 'power2.in');
  fadeOut(bub, u0, .3);
  const t = makeTerm(W, Object.assign({ title: 'Claude Code', status: 'ready' }, TERM));
  const tm = M(t.root, { opacity: 0, y: 60, scale: .96 }); tm.to({ opacity: 1, y: 0, scale: 1 }, u0 + .3, .7, 'power3.out');
  const inp = makeInput(t.body, { top: 480 }); inp.typed.style.fontFamily = 'var(--mono)';
  const sendAt = lm(3, .8);
  typer(inp.typed, '/undo', lm(3, .35), 8, sendAt, inp.caret);
  const ek = enterKey(); keyShow(ek, lm(3, .5), 1.3); ek.press('Enter', sendAt - .05);
  const c1 = makeChoice(t.body, { top: 40, q: '어느 부탁 전으로 되돌릴까요?', opts: ['색을 파스텔톤으로 바꿔줘', '내 정보로 바꿔줘. 이름은 김하늘이고 …', '내 포트폴리오 홈페이지 만들어줘. …'] });
  gsap.set(c1.root, { opacity: 0 }); fadeIn(c1.root, sendAt + .2, .45);
  ft(inp.root, { opacity: 1 }, { opacity: 0 }, sendAt + .2, .3, 'none');
  c1.confirm(lm(4, .2));
  fadeOut(c1.root, lm(4, .26), .3);
  const c2 = makeChoice(t.body, { top: 40, q: '무엇을 되돌릴까요?', opts: ['Restore code and conversation', 'Restore conversation', 'Restore code', 'Never mind'] });
  gsap.set(c2.root, { opacity: 0 }); fadeIn(c2.root, lm(4, .3), .45);
  c2.select(1, lm(4, .45)); c2.select(2, lm(4, .55)); c2.confirm(lm(4, .66));
  const rw = el('div', 'row', `<span class="fchip">${ICON.fileSm}index.html<span style="color:#B3BCFA;font-weight:700">↺</span></span><span class="note">부탁 전 파일로</span>`, t.body);
  css(rw, { top: '470px', height: '60px' }); gsap.set(rw, { opacity: 0 });
  fadeIn(rw, lm(4, .74), .45, { dy: 16 });
  /* 설명란의 완성본 → 2편 */
  const f0 = ls(5) - .3;
  tm.to({ opacity: 0, scale: .94, y: -30 }, f0, .6, 'power2.in');
  const fi = el('div', 'ficon', ICON.file + '<span>완성본 index.html</span>', W); css(fi, { left: '875px', top: '300px', width: '170px' }); gsap.set(fi, { opacity: 0 });
  ft(fi, { opacity: 0, y: -80, scale: .8 }, { opacity: 1, y: 0, scale: 1 }, f0 + .4, .6, 'back.out(1.6)');
  const ep = el('span', 'chip', '<span class="d" style="background:#E2825A;box-shadow:0 0 12px #E2825A"></span>EP.2', W); css(ep, { position: 'absolute', left: '1240px', top: '380px' }); gsap.set(ep, { opacity: 0 });
  const ar = arrowSvg(W, 1060, 384, 160);
  ar.draw(ls(6) + .2); fadeIn(ep, ls(6) + .55, .4, { dy: 16 });
  camInit({ s: 1 }); camFocus(960, 450, 1.04, ls(4), 1.2); camFocus(1060, 400, 1.06, ls(6), 1.2);
};
SC.s31 = () => {
  const b = makeBrowser(W, Object.assign({}, BRW, { pages: ['step02'] }));
  const bm = M(b.root, { opacity: 0, scale: 1.03 }); bm.to({ opacity: 1, scale: 1 }, 0, .6, 'power3.out');
  b.reload(ls(1) + .2);
  ft(b.rl.parentNode, { scale: 1 }, { scale: 1.3 }, ls(1) + .1, .3, 'power2.out'); ft(b.rl.parentNode, { scale: 1.3 }, { scale: 1 }, ls(1) + .7, .4, 'power2.inOut');
  bm.to({ scale: .88, y: -30, x: -80 }, ls(2) - .3, .8);
  ft(b.shade, { opacity: 0 }, { opacity: .6 }, ls(2) - .3, .6, 'power1.inOut');
  const t = makeTerm(W, Object.assign({ title: 'Claude Code', status: 'ready' }, TERM)); t.root.style.zIndex = 5;
  const tm = M(t.root, { opacity: 0, y: 80, scale: .96 }); tm.to({ opacity: 1, y: 0, scale: 1 }, ls(2) - .2, .8, 'power3.out');
  const inp = makeInput(t.body, { top: 480 });
  const Qs = '방금 만든 파일 어디 있어? 어떻게 열어?';
  const sendAt = lm(2, .82);
  typer(inp.typed, Qs, lm(2, .12), 9, sendAt, inp.caret);
  t.status('sent', sendAt);
  const bub = el('div', 'ubub', Qs, t.body); css(bub, { top: '30px' }); gsap.set(bub, { opacity: 0 });
  ft(bub, { opacity: 0, y: 400, scale: .94 }, { opacity: 1, y: 0, scale: 1 }, sendAt, .6, 'power3.out');
  const ab = el('div', 'abub', `<span style="display:inline-flex;width:40px;height:32px;margin-right:14px">${ICON.folder}</span>바탕화면 › my-portfolio › index.html`, t.body); css(ab, { top: '150px' }); gsap.set(ab, { opacity: 0 });
  ft(ab, { opacity: 0, y: 30 }, { opacity: 1, y: 0 }, sendAt + 1.0, .5, 'power3.out');
  t.status('done', sendAt + 1.0);
  const a = big('이것도 *프롬프트*', { x: 960, y: 540, size: 76 }); a.el.style.zIndex = 6;
  ft(bub, { scale: 1 }, { scale: 1.05 }, ls(3), .3, 'power2.out'); ft(bub, { scale: 1.05 }, { scale: 1 }, ls(3) + .4, .5, 'power2.inOut');
  bigIn(a, ls(3) + .1);
camInit({ s: 1 }); camTo({ s: 1.03 }, ls(2), 2.0, 'sine.inOut');
};

/* ===================== 정리·예고 ===================== */
SC.s32 = () => {
  const b = makeBrowser(W, { x: 860, y: 110, w: 980, h: 700, pages: ['final'] });
  persp(b.root);
  const m = M(b.root, { opacity: 0, rotationY: -14, x: 80, scale: .95 }); m.to({ opacity: 1, rotationY: -8, x: 0, scale: 1 }, .05, 1.2, 'power3.out');
  m.to({ rotationY: -3 }, 1.3, D - 1.3, 'sine.inOut');
  const Hp = BOX.final.H, vh = b.vh / b.k;
  b.view({ top: Hp - vh }, .8, D - 1.2, 'sine.inOut');
  const a = big('말로 부탁하고|말로 *고치면*', { x: 120, y: 420, size: 96, align: 'left' });
  bigIn(a, ls(1) + .1, { stagger: .12 });
  const s = big('포트폴리오가 생겨요', { x: 124, y: 620, size: 46, align: 'left' }); s.el.style.color = 'rgba(246,238,231,.62)'; s.el.style.fontWeight = 500;
  bigIn(s, lm(1, .7), { stagger: .06 });
  camInit({ s: 1 }); camTo({ s: 1.04 }, 0, D, 'sine.inOut');
};
SC.s33 = () => {
  const t = makeTerm(W, { x: 460, y: 300, w: 1000, h: 430, shell: true, title: '터미널', path: 'my-portfolio', status: null });
  const sh = shellLine(t.body); softBlink(sh.blk);
  const tm = M(t.root, { opacity: .3, scale: .9, filter: 'blur(8px)', y: 60 });
  const lab = big('다음 편 · EP.2', { y: 200, size: 44 }); lab.el.style.color = 'rgba(246,238,231,.62)'; lab.el.style.fontWeight = 500;
  bigIn(lab, ls(0) - .3, { stagger: .05 });
  const a = big('^IDE^가 뭔데?', { y: 360, size: 150 });
  bigIn(a, ls(0) + .05, { stagger: .12 });
  /* 까만 창 → 앞으로 */
  ft(lab.el, { opacity: 1 }, { opacity: 0 }, ls(1) - .2, .4, 'none');
  ft(a.el, { y: 0, scale: 1 }, { y: -190, scale: .62 }, ls(1) - .2, 1.0, 'power3.inOut');
  tm.to({ opacity: 1, scale: 1, filter: 'blur(0px)', y: 0 }, ls(1) - .1, 1.1, 'power3.out');
  const fc = el('span', 'fchip', ICON.fileSm + 'index.html', W); css(fc, { position: 'absolute', left: '1240px', top: '650px' }); gsap.set(fc, { opacity: 0 });
  ft(fc, { opacity: 0, y: 30, scale: .9 }, { opacity: 1, y: 0, scale: 1 }, ls(2) + .2, .5, 'back.out(1.7)');
  camInit({ s: 1 }); camTo({ s: 1.05 }, 0, D, 'sine.inOut');
};
