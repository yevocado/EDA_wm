/* EP01 롱폼 v2 — 공통 엔진
   - 모든 그림은 시간 t의 순수 함수 (Date.now / Math.random 없음)
   - window.SCENE = { seek(t), ready, total }  ← 프레임 내보내기용 (window.OPENER도 같은 객체) */
'use strict';
const SPEC = window.SPEC;
const Q = new URLSearchParams(location.search);
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const smooth = (a, b, v) => { const x = clamp((v - a) / (b - a), 0, 1); return x * x * (3 - 2 * x); };
const D = SPEC.D, TAIL = SPEC.tail || 0, TT = D + TAIL;
const L = SPEC.lines;                                   // [{s,e,text}]  장면 안 시각(초)
const ls = i => L[i].s, le = i => L[i].e;
const lm = (i, f) => L[i].s + f * (L[i].e - L[i].s);

function el(tag, cls, html, parent){
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (html != null) e.innerHTML = html;
  if (parent) parent.appendChild(e);
  return e;
}
function css(e, o){ Object.assign(e.style, o); return e; }

/* ---------- 무대 ---------- */
const stage = $('#stage');
stage.innerHTML = `
<div id="bg"><div class="glow" id="gC"></div><div class="glow" id="gP"></div><div class="glow" id="gW"></div>
  <div class="ring" id="ring1"></div><div class="ring" id="ring2"></div></div>
<div id="shift"><div id="world"></div><div id="hud" style="position:absolute;inset:0"></div></div>
<div id="vig"></div><div id="grain"></div>
<div id="ov"><div id="subs"></div><div id="chap"></div><div id="recm">실제 녹화로 교체</div>
  <div id="timer"><svg viewBox="0 0 50 50"><circle cx="25" cy="25" r="20" fill="none" stroke="rgba(246,238,231,.16)" stroke-width="4"/>
    <circle id="tarc" cx="25" cy="25" r="20" fill="none" stroke="#E2825A" stroke-width="4" stroke-linecap="round" pathLength="100" stroke-dasharray="22 100" transform="rotate(-90 25 25)"/>
    <path d="M20 4h10" stroke="rgba(246,238,231,.5)" stroke-width="3" stroke-linecap="round"/></svg><span class="dg" id="tdg">--:--</span></div>
  <div id="pip"><div class="ring"></div><div class="cam"><i></i>CAM</div><div class="wv"></div></div>
</div>`;
const W = $('#world'); const HUD = $('#hud');

/* ---------- 타임라인 ---------- */
const tl = gsap.timeline({ paused: true });
const _seen = new WeakSet();
const ft = (target, from, to, at, dur, ease = 'power2.inOut') => {
  const arr = (Array.isArray(target) ? target : [target]).filter(x => x instanceof Element);
  arr.forEach(x => { if (!_seen.has(x)){ _seen.add(x); if (from.opacity === 0) gsap.set(x, { opacity: 0 }); } });
  return tl.fromTo(target, from, Object.assign({}, to, { duration: dur, ease, immediateRender: false }), at);
};
const setAt = (target, props, at) => tl.set(target, props, at);
const ticks = [];
const onTick = fn => ticks.push(fn);

/* 상태 추적 이동: 어느 시점으로 점프해도 같은 그림 */
function M(e, init){
  _seen.add(e);
  const cur = Object.assign({ x: 0, y: 0, scale: 1, opacity: 1 }, init);
  gsap.set(e, cur);
  return {
    el: e, cur,
    to(props, at, dur = .7, ease = 'power3.inOut'){
      const from = {}, to = {};
      for (const k in props){ from[k] = cur[k] !== undefined ? cur[k] : (k === 'filter' ? 'blur(0px)' : 0); to[k] = props[k]; }
      ft(e, from, to, at, dur, ease);
      Object.assign(cur, props);
      return this;
    },
  };
}
/* 카메라 */
const P = { cam: { s: 1, x: 0, y: 0 } };
const camCur = { s: 1, x: 0, y: 0 };
function camTo(to, at, dur = 1.2, ease = 'power2.inOut'){
  const f = Object.assign({}, camCur), t = Object.assign({}, camCur, to);
  ft(P.cam, f, t, at, dur, ease); Object.assign(camCur, t);
}
const OX = 960, OY = 470;
/* (px,py) 점을 화면의 (tx,ty)로 가져오며 배율 s */
function camFocus(px, py, s, at, dur = 1.2, ease = 'power2.inOut', tx = 960, ty = 450){
  camTo({ s, x: tx - OX - s * (px - OX), y: ty - OY - s * (py - OY) }, at, dur, ease);
}
function camInit(o){ Object.assign(camCur, o); Object.assign(P.cam, o); }

/* ---------- 글자 ---------- */
/* 표기: *낱말* = 코랄 밑줄, ^낱말^ = 코랄 글자, ~낱말~ = 흐린 글자, | = 줄바꿈 */
function big(markup, o = {}){
  const parent = o.parent || W;
  const e = el('div', 'big', null, parent);
  css(e, { left: (o.x ?? 960) + 'px', top: (o.y ?? 420) + 'px', fontSize: (o.size || 96) + 'px', textAlign: o.align || 'center' });
  if (o.weight) e.style.fontWeight = o.weight;
  const lines = markup.split('|');
  let ul = null;
  lines.forEach((ln, li) => {
    const lineEl = el('div', null, null, e);
    const toks = ln.trim().match(/\*[^*]+\*|\^[^^]+\^|~[^~]+~|\S+/g) || [];
    toks.forEach((tok, k) => {
      let cls = 'w', txt = tok, under = false;
      if (/^\*.*\*$/.test(tok)){ txt = tok.slice(1, -1); under = true; }
      else if (/^\^.*\^$/.test(tok)){ txt = tok.slice(1, -1); cls += ' c'; }
      else if (/^~.*~$/.test(tok)){ txt = tok.slice(1, -1); cls += ' dim'; }
      const glue = /^[가-힣]/.test(txt) && k > 0 && /[\*\^]$/.test(toks[k - 1]) && !/\s$/.test(ln.split(tok)[0]);
      const w = el('span', cls, null, lineEl);
      if (under){ w.classList.add('u'); w.textContent = txt; ul = el('i', 'ul', null, w); }
      else w.textContent = txt;
      if (k > 0 && !glue) w.style.marginLeft = '.26em';
    });
  });
  const ax = o.align === 'left' ? '0%' : o.align === 'right' ? '-100%' : '-50%';
  gsap.set(e, { xPercent: parseFloat(ax), yPercent: -50 });
  const words = $$('.w', e);
  gsap.set(words, { opacity: 0 });
  return { el: e, words, ul };
}
function bigIn(b, at, o = {}){
  ft(b.words, { opacity: 0, y: o.dy ?? 46, filter: 'blur(12px)' }, { opacity: 1, y: 0, filter: 'blur(0px)', stagger: o.stagger ?? .09 }, at, o.dur ?? .55, 'power3.out');
  if (b.ul && o.ul !== false) ft(b.ul, { scaleX: 0 }, { scaleX: 1 }, o.ulAt ?? at + .35 + b.words.length * (o.stagger ?? .09), .5, 'power2.out');
}
function bigPop(b, at){
  gsap.set(b.words, { opacity: 1 }); gsap.set(b.el, { opacity: 0 });
  ft(b.el, { opacity: 0, scale: .84, filter: 'blur(10px)' }, { opacity: 1, scale: 1, filter: 'blur(0px)' }, at, .55, 'back.out(1.7)');
  if (b.ul) ft(b.ul, { scaleX: 0 }, { scaleX: 1 }, at + .35, .45, 'power2.out');
}
function bigOut(b, at, o = {}){
  ft(b.el, { opacity: 1, y: 0, filter: 'blur(0px)' }, { opacity: 0, y: o.dy ?? -50, filter: 'blur(10px)' }, at, o.dur ?? .45, 'power2.in');
}
function fadeIn(e, at, dur = .5, o = {}){
  ft(e, { opacity: 0, y: o.dy ?? 30, filter: 'blur(8px)' }, { opacity: 1, y: 0, filter: 'blur(0px)' }, at, dur, 'power3.out');
}
function fadeOut(e, at, dur = .4, o = {}){
  ft(e, { opacity: 1, y: 0 }, { opacity: 0, y: o.dy ?? -24 }, at, dur, 'power2.in');
}

/* ---------- 카드 ---------- */
function makeCard(parent, o){
  const root = el('div', 'card' + (o.cls ? ' ' + o.cls : ''), null, parent || W);
  css(root, { left: o.x + 'px', top: o.y + 'px', width: o.w + 'px', height: o.h + 'px' });
  const halo = el('div', 'halo' + (o.haloC ? ' c' : ''), null, root);
  const skin = el('div', 'skin' + (o.dark ? ' dark' : ''), null, root);
  const bar = el('div', 'bar', '<div class="dots"><i></i><i></i><i></i></div>', skin);
  const shade = el('div', 'shade', null, root);
  return { root, halo, skin, bar, shade, w: o.w, h: o.h, x: o.x, y: o.y };
}
const CHECK = '<svg viewBox="0 0 24 24"><path d="M4 12.5l5 5L20 6.5" fill="none" stroke="#8C98F2" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/></svg>';
const FF = '<svg viewBox="0 0 30 24"><path d="M3 4l11 8-11 8zM16 4l11 8-11 8z" fill="#8C98F2"/></svg>';
function makeTerm(parent, o){
  const c = makeCard(parent, Object.assign({ dark: o.shell }, o));
  if (o.title !== false) el('span', 'tt', o.title || 'Claude Code', c.bar);
  el('span', 'path', o.path || '~/my-portfolio', c.bar);
  const st = el('div', 'status', null, c.bar);
  c.chips = {
    ready: el('span', 'chip', '<span class="d"></span>READY', st),
    sent: el('span', 'chip sent', 'SENT', st),
    done: el('span', 'chip done', CHECK + 'DONE', st),
  };
  c.body = el('div', 'tbody', null, c.skin);
  let curChip = o.status || null;
  if (curChip) gsap.set(c.chips[curChip], { opacity: 1 });
  c.status = (kind, at) => {
    if (curChip) ft(c.chips[curChip], { opacity: 1, y: 0 }, { opacity: 0, y: -16 }, at, .25, 'power2.in');
    if (kind) ft(c.chips[kind], { opacity: 0, y: 16 }, { opacity: 1, y: 0 }, at + .1, .32, 'back.out(2)');
    curChip = kind;
  };
  return c;
}
function makeInput(parent, o){
  const root = el('div', 'input' + (o.tall ? ' tall' : ''), null, parent);
  css(root, { top: o.top + 'px' });
  if (o.h) root.style.height = o.h + 'px';
  el('span', 'gt', '&gt;', root);
  const box = el('div', null, null, root);
  const typed = el('span', 'typed', null, box);
  if (o.size) typed.style.fontSize = o.size + 'px';
  const caret = el('i', 'caret', null, box);
  const glow = el('span', 'iglow', null, root);
  return { root, typed, caret, glow };
}
/* 타이핑: t0부터 초당 cps자, clearAt에 비움 */
function typer(span, text, t0, cps, clearAt = Infinity, caret = null){
  const chars = Array.from(text); let last = -1;
  onTick(t => {
    let n = 0;
    if (t >= t0 && t < clearAt) n = clamp(Math.floor((t - t0) * cps) + 1, 0, chars.length);
    if (n !== last){ span.textContent = chars.slice(0, n).join(''); last = n; }
    if (caret){
      const typing = t >= t0 && t < t0 + chars.length / cps + .15 && t < clearAt;
      caret.style.opacity = typing ? 1 : (.55 + .45 * Math.cos(2 * Math.PI * t)).toFixed(3);   // 1초에 1번, 부드럽게
    }
  });
  return t0 + chars.length / cps;
}
function softBlink(e, from = 0, to = Infinity){
  onTick(t => { if (t >= from && t < to) e.style.opacity = (.55 + .45 * Math.cos(2 * Math.PI * t)).toFixed(3); });
}
/* 진행 막대: 속도가 오락가락하는 단조 증가 */
function progress(fill, t0, t1){
  onTick(t => {
    const u = clamp((t - t0) / (t1 - t0), 0, 1);
    const v = clamp(u - Math.sin(2 * Math.PI * u * 3) / (2 * Math.PI * 3) * .6, 0, 1);
    fill.style.width = (v * 100).toFixed(2) + '%';
  });
}
function progRow(parent, top, label = '빨리감기'){
  const row = el('div', 'row', null, parent); css(row, { top: top + 'px', height: '52px' });
  const pb = el('div', 'pbar', '<i></i>', row);
  const chip = el('span', 'chip ff', FF + label, row);
  return { row, fill: pb.firstChild, chip };
}

/* 아이콘 */
const ICON = {
  folder: '<svg viewBox="0 0 58 46"><path d="M3 9a5 5 0 0 1 5-5h13l6 6h23a5 5 0 0 1 5 5v24a5 5 0 0 1-5 5H8a5 5 0 0 1-5-5z" fill="rgba(226,130,90,.22)" stroke="#E2825A" stroke-width="2.6" stroke-linejoin="round"/><path d="M3 17h52" stroke="#E2825A" stroke-width="2.6" opacity=".6"/></svg>',
  folderBig: '<svg viewBox="0 0 120 100"><path d="M6 18a10 10 0 0 1 10-10h26l12 12h50a10 10 0 0 1 10 10v52a10 10 0 0 1-10 10H16A10 10 0 0 1 6 82z" fill="rgba(226,130,90,.24)" stroke="#E2825A" stroke-width="4" stroke-linejoin="round"/><path d="M6 36h108" stroke="#E2825A" stroke-width="4" opacity=".55"/></svg>',
  file: '<svg viewBox="0 0 120 140"><path d="M14 8h62l30 30v88a8 8 0 0 1-8 8H14a8 8 0 0 1-8-8V16a8 8 0 0 1 8-8z" fill="#F6EEE7" stroke="rgba(246,238,231,.9)" stroke-width="3"/><path d="M76 8v22a8 8 0 0 0 8 8h22" fill="#E7D9CD"/><rect x="6" y="86" width="100" height="30" fill="#E2825A"/><text x="56" y="108" text-anchor="middle" font-family="JetBrains Mono" font-weight="700" font-size="20" fill="#2A1A14">HTML</text><path d="M24 52h52M24 66h40" stroke="#C9B9AC" stroke-width="5" stroke-linecap="round"/></svg>',
  fileSm: '<svg viewBox="0 0 30 30"><path d="M7 3h11l6 6v16a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z" fill="none" stroke="#F6EEE7" stroke-width="2.2" stroke-linejoin="round"/><path d="M18 3v6h6" fill="none" stroke="#F6EEE7" stroke-width="2.2"/></svg>',
  pencil: '<svg viewBox="0 0 28 28"><path d="M6 22l2-6 11-11 4 4-11 11z" fill="rgba(226,130,90,.25)" stroke="#E2825A" stroke-width="2.4" stroke-linejoin="round"/><path d="M16.5 7.5l4 4" stroke="#E2825A" stroke-width="2.4"/></svg>',
  check: '<svg viewBox="0 0 28 28"><circle cx="14" cy="14" r="12" fill="rgba(140,152,242,.22)" stroke="#8C98F2" stroke-width="2.2"/><path pathLength="1" d="M8.5 14.5l4 4 7-8" fill="none" stroke="#8C98F2" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  chev: '<svg viewBox="0 0 32 32"><path d="M10 6l10 10-10 10" fill="none" stroke="#E2825A" stroke-width="4.2" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  cursor: '<svg viewBox="0 0 44 56"><path d="M4 3l0 42 11-10 8 17 8-4-8-16 15-1z" fill="#F6EEE7" stroke="#1C1517" stroke-width="3" stroke-linejoin="round"/></svg>',
  doc: '<svg viewBox="0 0 22 22"><path d="M4 3h9l5 5v11H4z" fill="none" stroke="rgba(246,238,231,.55)" stroke-width="2" stroke-linejoin="round"/><path d="M13 3v5h5" fill="none" stroke="rgba(246,238,231,.55)" stroke-width="2"/></svg>',
  reload: '<svg class="reload" viewBox="0 0 40 40"><g class="rl" style="transform-origin:20px 20px"><path d="M30 20a10 10 0 1 1-3-7.1" fill="none" stroke="rgba(246,238,231,.6)" stroke-width="3" stroke-linecap="round"/><path d="M28.5 6.5v7h-7" fill="none" stroke="rgba(246,238,231,.6)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/></g></svg>',
};

/* 브라우저 카드: 실제 demo 페이지 스크린샷(1280px 폭) */
const BOX = window.BOXES || {};
function makeBrowser(parent, o){
  const c = makeCard(parent, o);
  el('div', 'addr', ICON.doc + 'my-portfolio/index.html', c.bar).style.flex = '1';
  c.bar.insertAdjacentHTML('beforeend', ICON.reload);
  c.rl = $('.rl', c.bar);
  c.vp = el('div', 'vp', null, c.skin);
  const vw = o.w, vh = o.h - 78, k = vw / 1280;
  c.vw = vw; c.vh = vh; c.k = k;
  c.layers = (o.pages || ['final']).map((p, i) => {
    const wrap = el('div', 'pg', `<img src="../pages/${p}.jpg">`, c.vp);
    if (i > 0 && o.mode !== 'fade') wrap.style.clipPath = 'inset(0 100% 0 0)';
    return wrap;
  });
  c.sweepEl = el('div', 'sweep', null, c.vp); c.seam = el('div', 'seam', null, c.vp);
  c.loadline = el('div', 'loadline', null, c.vp);
  c.V = { cx: 640, top: 0, z: 1, sw: 0, rl: 0 };
  const vcur = Object.assign({}, c.V);
  c.view = (to, at, dur = 1.2, ease = 'power2.inOut') => { const f = Object.assign({}, vcur), t = Object.assign({}, vcur, to); ft(c.V, f, t, at, dur, ease); Object.assign(vcur, t); };
  c.viewInit = o2 => { Object.assign(vcur, o2); Object.assign(c.V, o2); };
  /* 페이지 상자(이름·카드 등)에 맞춰 보기 */
  c.focus = (page, key, z, at, dur = 1.2, pad = 0) => {
    const b = BOX[page][key];
    c.view({ cx: b[0] + b[2] / 2, top: b[1] + b[3] / 2 - vh / (2 * k * z) + pad, z }, at, dur);
  };
  c.reload = (at) => {
    ft(c.V, { rl: 0 }, { rl: 360 }, at, .65, 'power2.inOut');
    ft(c.loadline, { width: '0%', opacity: 1 }, { width: '100%', opacity: 1 }, at, .5, 'power1.inOut');
    ft(c.loadline, { opacity: 1 }, { opacity: 0 }, at + .5, .2, 'none');
  };
  onTick(() => {
    const V = c.V, s = k * V.z;
    const tx = vw / 2 - V.cx * s, ty = -V.top * s;
    const tf = `translate(${tx.toFixed(2)}px,${ty.toFixed(2)}px) scale(${s.toFixed(5)})`;
    c.layers.forEach(l => l.style.transform = tf);
    if (c.layers[1] && o.mode !== 'fade'){
      const p = V.sw;
      c.layers[1].style.clipPath = `inset(0 ${((1 - p) * 100).toFixed(3)}% 0 0)`;
      const live = Math.sin(Math.PI * clamp(p, 0, 1));
      c.seam.style.left = (p * 100) + '%'; c.seam.style.opacity = live.toFixed(3);
      c.sweepEl.style.left = (p * 100) + '%'; c.sweepEl.style.opacity = (live * .9).toFixed(3);
    }
    c.rl.style.transform = `rotate(${V.rl}deg)`;
  });
  return c;
}
/* 폴더 창 */
function makeFolder(parent, o){
  const c = makeCard(parent, o);
  c.bar.insertAdjacentHTML('beforeend', `<span style="width:40px;height:32px;display:inline-block">${ICON.folder}</span><span class="tt">${o.name || 'my-portfolio'}</span>`);
  c.grid = el('div', 'fgrid', null, c.skin);
  c.addFile = (name, x, y, kind = 'file') => {
    const f = el('div', 'ficon', (kind === 'folder' ? ICON.folderBig : ICON.file) + `<span>${name}</span>`, c.grid);
    css(f, { left: x + 'px', top: y + 'px' });
    return f;
  };
  return c;
}
function makeMenu(parent, o){
  const root = el('div', 'menu', null, parent); css(root, { left: o.x + 'px', top: o.y + 'px', width: (o.w || 420) + 'px' });
  const items = o.items.map(it => {
    if (it === '-') { el('div', 'sep', null, root); return null; }
    const e = el('div', 'it', `<i class="hl"></i><span>${it}</span>` + (o.arrows && o.arrows.includes(it) ? '<span class="arr">›</span>' : ''), root);
    return e;
  }).filter(Boolean);
  return { root, items, hl: (i, at) => ft($('.hl', items[i]), { opacity: 0 }, { opacity: 1 }, at, .25, 'power2.out'),
    unhl: (i, at) => ft($('.hl', items[i]), { opacity: 1 }, { opacity: 0 }, at, .2, 'power1.in') };
}
function makeCursor(parent, x, y){
  const e = el('div', 'cursor', ICON.cursor, parent || W);
  const m = M(e, { x, y, opacity: 0 });
  const rip = el('div', 'ripple', null, parent || W);
  m.click = (at, double = false) => {
    ft(e, { scale: 1 }, { scale: .88 }, at, .08, 'power2.in'); ft(e, { scale: .88 }, { scale: 1 }, at + .1, .15, 'power2.out');
    ft(rip, { x: m.cur.x + 4, y: m.cur.y + 4, opacity: .9, scale: .3 }, { x: m.cur.x + 4, y: m.cur.y + 4, opacity: 0, scale: 1.3 }, at, .5, 'power2.out');
    if (double){
      ft(e, { scale: 1 }, { scale: .88 }, at + .38, .08, 'power2.in'); ft(e, { scale: .88 }, { scale: 1 }, at + .48, .15, 'power2.out');
    }
  };
  return m;
}
function makeKeys(parent, o){
  const root = el('div', 'keys', null, parent || W); css(root, { left: o.x + 'px', top: o.y + 'px' });
  const keys = {};
  o.groups.forEach((g, gi) => {
    if (gi > 0) el('span', 'kplus', '/', root);
    const grp = el('div', 'kgrp', null, root); const row = el('div', 'krow', null, grp);
    g.keys.forEach((k, ki) => { if (ki > 0) el('span', 'kplus', '+', row); keys[g.id ? g.id + ki : k] = el('span', 'key', k, row); });
    if (g.label) el('span', 'kos', g.label, grp);
  });
  const press = (k, at) => {
    const e = typeof k === 'string' ? keys[k] : k;
    ft(e, { y: 0, boxShadow: '0 8px 0 #0E0A0B, 0 0 0 0 rgba(226,130,90,0)' }, { y: 6, boxShadow: '0 2px 0 #0E0A0B, 0 0 0 4px rgba(226,130,90,.85)' }, at, .1, 'power2.in');
    ft(e, { y: 6, boxShadow: '0 2px 0 #0E0A0B, 0 0 0 4px rgba(226,130,90,.85)' }, { y: 0, boxShadow: '0 8px 0 #0E0A0B, 0 0 0 0 rgba(226,130,90,0)' }, at + .22, .3, 'power2.out');
  };
  return { root, keys, press };
}
/* 질문 한 줄 + 선택지 (코랄 선택 표시) */
function makeChoice(parent, o){
  const root = el('div', 'choice', null, parent); css(root, { top: o.top + 'px' });
  el('div', 'q', o.q, root);
  const box = el('div', null, null, root); box.style.position = 'relative';
  const sel = el('div', 'sel', ICON.chev, box);
  const opts = o.opts.map(t => el('div', 'opt', t, box));
  const m = M(sel, { y: (o.sel || 0) * 72 });
  let cur = o.sel || 0; opts[cur].classList.add('on');
  return { root, sel: m, opts,
    select(i, at){ m.to({ y: i * 72 }, at, .35, 'power3.inOut');
      ft(opts[cur], { color: 'rgba(246,238,231,1)' }, { color: 'rgba(246,238,231,.62)' }, at, .3, 'none');
      ft(opts[i], { color: 'rgba(246,238,231,.62)' }, { color: 'rgba(246,238,231,1)' }, at, .3, 'none'); cur = i; },
    confirm(at){ ft(sel, { scale: 1 }, { scale: 1.03 }, at, .1, 'power2.out'); ft(sel, { scale: 1.03 }, { scale: 1 }, at + .12, .3, 'power2.out');
      ft(sel, { backgroundColor: 'rgba(226,130,90,.13)' }, { backgroundColor: 'rgba(226,130,90,.32)' }, at, .12, 'none');
      ft(sel, { backgroundColor: 'rgba(226,130,90,.32)' }, { backgroundColor: 'rgba(226,130,90,.13)' }, at + .2, .5, 'power1.out'); },
  };
}
/* 목록 (얼굴 캠 구간) */
function makeList(o){
  const root = el('div', 'lst', null, o.parent || W); css(root, { left: o.x + 'px', top: o.y + 'px' });
  const rows = o.items.map((it, i) => {
    const r = el('div', 'li', `<span class="n">${o.nums === false ? '' : i + 1}</span><span class="tx">${it}<i class="ul"></i></span>`, root);
    if (o.size) $('.tx', r).style.fontSize = o.size + 'px';
    if (o.rowH) r.style.height = o.rowH + 'px';
    gsap.set(r, { opacity: 0 });
    return r;
  });
  let active = -1;
  return { root, rows,
    show(i, at){
      ft(rows[i], { opacity: 0, y: 50, filter: 'blur(10px)' }, { opacity: 1, y: 0, filter: 'blur(0px)' }, at, .55, 'power3.out');
      this.focus(i, at + .2);
    },
    focus(i, at){
      if (active >= 0){ ft($('.ul', rows[active]), { scaleX: 1 }, { scaleX: 0 }, at, .3, 'power2.in');
        ft(rows[active], { opacity: 1 }, { opacity: .42 }, at, .4, 'power1.inOut'); }
      if (i >= 0){ ft($('.ul', rows[i]), { scaleX: 0 }, { scaleX: 1 }, at + .25, .5, 'power2.out');
        if (active >= 0 && i !== active && rows[i].dataset.dim) ft(rows[i], { opacity: .42 }, { opacity: 1 }, at, .4, 'power1.inOut'); }
      if (active >= 0) rows[active].dataset.dim = 1;
      active = i;
    },
  };
}

/* ---------- 오버레이: 자막·챕터·녹화 표시·타이머·PiP ---------- */
const subEls = (SPEC.cues || []).map(([a, b, lines]) => {
  const e = el('div', 'sub', lines.join('<br>'), $('#subs'));
  return { e, a, b };
});
if (SPEC.chapter){
  $('#chap').innerHTML = `<b>${String(SPEC.chapter.no).padStart(2, '0')}</b><i></i>${SPEC.chapter.title}`;
}
const pipBars = [];
if (SPEC.pip){ for (let i = 0; i < 17; i++) pipBars.push(el('i', null, null, $('.wv', $('#pip')))); }

/* 타이머 실측값: clock = [[장면 시각, 경과 초], ...] 사이를 직선으로 잇는다 */
function interp(pts, t){
  if (t <= pts[0][0]) return pts[0][1];
  for (let i = 1; i < pts.length; i++) if (t <= pts[i][0]){ const [a, va] = pts[i - 1], [b, vb] = pts[i]; return va + (vb - va) * (t - a) / Math.max(b - a, 1e-6); }
  return pts[pts.length - 1][1];
}
const mmss = s => { s = Math.max(0, Math.floor(s + 1e-6)); return String(Math.floor(s / 60)).padStart(2, '0') + ':' + String(s % 60).padStart(2, '0'); };

/* 실제 녹화 구간: 이 시간 동안 장면 그림을 감추고, 녹화 화면이 얹힐 자리에 그림자만 깐다(녹화는 편집 단계에서 얹는다) */
const recWin = SPEC.recWin || [];
const recFade = .35;
const recAlpha = t => recWin.reduce((m, [a, b, fi, fo]) => (t < a || t > b) ? m :
  Math.max(m, Math.min(fi ? smooth(a, a + recFade, t) : 1, fo ? 1 - smooth(b - recFade, b, t) : 1)), 0);
let recShadow = null;
if (recWin.length){
  const R = SPEC.recPanel;
  recShadow = el('div', null, null, stage);
  css(recShadow, { position: 'absolute', left: R.x + 'px', top: R.y + 'px', width: R.w + 'px', height: R.h + 'px', borderRadius: '22px',
    background: '#161112', boxShadow: '0 40px 90px rgba(0,0,0,.55), 0 0 0 1px rgba(246,238,231,.06)', opacity: 0 });
  stage.insertBefore(recShadow, $('#vig'));
}

function renderOverlay(t){
  subEls.forEach(({ e, a, b }) => {
    const o = Math.min(smooth(a, a + .14, t), 1 - smooth(b - .14, b, t));
    e.style.opacity = o.toFixed(3);
    e.style.transform = `translate(-50%,${((1 - smooth(a, a + .2, t)) * 8).toFixed(2)}px)`;
  });
  if (SPEC.chapter){
    const a = .2, b = 3.4;
    const o = Math.min(smooth(a, a + .4, t), 1 - smooth(b, b + .4, t));
    const ch = $('#chap'); ch.style.opacity = o.toFixed(3); ch.style.transform = `translateX(${((1 - o) * -14).toFixed(2)}px)`;
  }
  if (SPEC.rec) $('#recm').style.opacity = (.5 * smooth(.1, .5, t)).toFixed(3);
  const tm = SPEC.timer;
  if (tm){
    const tE = $('#timer');
    const a = tm.inAt ?? 0, b = tm.outAt ?? 1e9;
    let o = Math.min(tm.fadeIn === false ? 1 : smooth(a, a + .4, t), 1 - smooth(b, b + .4, t));
    (tm.hide || []).forEach(([h0, h1]) => { o *= 1 - (smooth(h0, h0 + .35, t) - smooth(h1, h1 + .35, t)); });
    tE.style.opacity = o.toFixed(3);
    const sp = tm.mode === 'ff' ? 90 : tm.mode === 'stop' ? 0 : 14;
    const rot = tm.mode === 'stop' ? (tm.stopRot || 0) : t * sp + (tm.rot0 || 0);
    $('#tarc').setAttribute('transform', `rotate(${(rot - 90).toFixed(2)} 25 25)`);
    $('#tdg').textContent = tm.clock ? mmss(interp(tm.clock, t)) : (tm.digits || '--:--');
  }
  if (SPEC.pip){
    const pe = $('#pip');
    pe.style.opacity = smooth(.05, .45, t).toFixed(3);
    const f = clamp(Math.round(t * 30), 0, SPEC.env.length - 1);
    const a = SPEC.env[f] || 0;
    pipBars.forEach((bE, i) => {
      const shape = Math.sin(Math.PI * (i + .5) / pipBars.length);
      const wob = .55 + .45 * Math.sin(i * 1.73 + t * 8.3) * Math.cos(i * .61 - t * 5.1);
      bE.style.height = (6 + 84 * a * shape * (.35 + .65 * Math.abs(wob))).toFixed(1) + 'px';
      bE.style.opacity = (.45 + .55 * shape).toFixed(2);
    });
  }
}

/* ---------- 매 프레임 그리기 ---------- */
const bgEls = { gC: $('#gC'), gP: $('#gP'), gW: $('#gW'), r1: $('#ring1'), r2: $('#ring2'), grain: $('#grain'), shift: $('#shift') };
const BGT = SPEC.t0 || 0;    // 전체 영상 기준 시각 → 장면이 바뀌어도 배경 빛이 이어진다
P.bg = { cool: SPEC.cool ?? .3 };
function render(t){
  const g = t + BGT;
  const cool = P.bg.cool;
  bgEls.gC.style.transform = `translate(${(60 * Math.sin(g * .21)).toFixed(1)}px,${(40 * Math.cos(g * .17)).toFixed(1)}px) scale(${(1 + .08 * Math.sin(g * .29)).toFixed(4)})`;
  bgEls.gC.style.opacity = (1 - .55 * cool).toFixed(3);
  bgEls.gP.style.transform = `translate(${(-56 * Math.sin(g * .19 + 1)).toFixed(1)}px,${(44 * Math.sin(g * .15)).toFixed(1)}px) scale(${(1 + .08 * Math.cos(g * .25)).toFixed(4)})`;
  bgEls.gP.style.opacity = (.55 + .45 * cool).toFixed(3);
  bgEls.gW.style.transform = `translate(${(80 * Math.sin(g * .11)).toFixed(1)}px,0)`;
  bgEls.r1.style.transform = `translate(-50%,-50%) rotate(${(g * 3).toFixed(2)}deg)`;
  bgEls.r2.style.transform = `translate(-50%,-50%) rotate(${(-g * 7).toFixed(2)}deg)`;
  const gs = Math.floor(g * 8);
  bgEls.grain.style.backgroundPosition = `${(gs * 67) % 240}px ${(gs * 113) % 240}px`;

  /* 카메라: 트윈 + 아주 느린 접근 + 숨쉬기 */
  const drift = 1 + .028 * (t / TT);
  const s = P.cam.s * drift * (1 + .003 * Math.sin(t * 1.05));
  const x = P.cam.x + 7 * Math.sin(t * .23 + BGT), y = P.cam.y + 5 * Math.sin(t * .31 + 1.3 + BGT);
  W.style.transform = `translate(${x.toFixed(2)}px,${y.toFixed(2)}px) scale(${s.toFixed(5)})`;

  /* 장면 들어오기/나가기 (영상 편집 단계에서 0.4초 크로스페이드와 겹침) */
  const en = SPEC.enter || 'push', ex = SPEC.exit || 'push';
  const ui = 1 - smooth(0, .6, t), uo = TAIL > 0 ? smooth(D - .05, D + TAIL, t) : 0;
  let sx = 0, sy = 0, sb = 0, ss = 1;
  if (en === 'push') sx += 70 * ui * ui; else if (en === 'rise') sy += 50 * ui * ui; else if (en === 'blur'){ sb += 12 * ui; ss *= 1 + .025 * ui; }
  if (ex === 'push') sx -= 70 * uo * uo; else if (ex === 'rise') sy -= 40 * uo * uo; else if (ex === 'blur'){ sb += 12 * uo; ss *= 1 + .02 * uo; }
  bgEls.shift.style.transform = `translate(${sx.toFixed(2)}px,${sy.toFixed(2)}px) scale(${ss.toFixed(4)})`;
  bgEls.shift.style.filter = sb > .05 ? `blur(${sb.toFixed(2)}px)` : 'none';

  ticks.forEach(fn => fn(t));
  if (recShadow){ const a = recAlpha(t); recShadow.style.opacity = a.toFixed(3); bgEls.shift.style.opacity = (1 - a).toFixed(3); }
  renderOverlay(t);
}

/* ---------- 부팅 ---------- */
function boot(){
  const build = window.SCENES[SPEC.build || SPEC.id];
  if (!build) throw new Error('no scene ' + SPEC.id);
  build();
  tl.to({}, { duration: .01 }, TT - .01);
  const seek = t => { tl.pause(); tl.time(t, false); render(t); };
  window.SCENE = window.OPENER = { tl, DURATION: TT, seek, ready: false };
  const ALL = stage.textContent + (SPEC.cues || []).map(c => c[2].join('')).join('') + (SPEC.extraText || '') + 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789:-';
  Promise.all([
    ...['500', '700'].map(w => document.fonts.load(`${w} 40px "Noto Sans KR"`, ALL)),
    ...['500', '700'].map(w => document.fonts.load(`${w} 40px "JetBrains Mono"`, ALL)),
    ...$$('img').map(i => i.decode().catch(() => 0)),
  ]).catch(() => {}).then(() => document.fonts.ready).then(() => {
    seek(0);
    window.SCENE.ready = true;
    if (Q.has('t')){ seek(parseFloat(Q.get('t')) || 0); return; }
    if (!Q.has('clean')){                                    // 브라우저에서 열면 바로 재생, 끝나면 반복
      tl.eventCallback('onComplete', () => tl.play(0));
      tl.play(0);
      (function loop(){ render(tl.time()); requestAnimationFrame(loop); })();
    }
  });
}
