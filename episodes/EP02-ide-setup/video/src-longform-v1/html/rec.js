/* EP02 — 실제 녹화 프레임 재생기
   녹화(VS Code 창 화면을 바뀔 때마다 찍은 JPEG + 시각)를 장면 시각 t에 맞춰 보여준다.
   - map: [[장면 시각, 녹화 시각], ...] 사이를 직선으로 잇는다(같은 녹화 시각 = 멈춤, 기울기 > 1.6 = 빨리감기 표시)
   - cam: [[장면 시각, 중심 x, 중심 y, 배율], ...] 녹화 화면 좌표(px). 키 사이를 부드럽게 옮긴다
   - hl / label: 녹화 화면 좌표의 형광펜 상자·이름표(확대를 따라간다) */
'use strict';
window.__dec = [];
window.__settle = () => Promise.all(window.__dec.splice(0));
function bsearch(a, v){ let lo = 0, hi = a.length - 1; if (v < a[0]) return 0; while (lo < hi){ const m = (lo + hi + 1) >> 1; if (a[m] <= v) lo = m; else hi = m - 1; } return lo; }
function camAt(keys, t){
  if (t <= keys[0][0]) return keys[0].slice(1);
  for (let i = 1; i < keys.length; i++) if (t <= keys[i][0]){
    const a = keys[i - 1], b = keys[i], u = smooth(a[0], b[0], t);
    return [1, 2, 3].map(k => a[k] + (b[k] - a[k]) * u);
  }
  return keys[keys.length - 1].slice(1);
}
function makeRec(o){
  const S = FR[o.src || 'take'];
  const root = el('div', 'recp', null, o.parent || W);
  css(root, { left: o.x + 'px', top: o.y + 'px', width: o.w + 'px', height: o.h + 'px' });
  const inner = el('div', 'recin', null, root); css(inner, { width: S.W + 'px', height: S.H + 'px' });
  const img = el('img', null, null, inner);
  const hlL = el('div', null, null, root); css(hlL, { position: 'absolute', inset: 0, pointerEvents: 'none' });   // 확대 레이어 밖(화면 좌표)에 그린다
  const labL = el('div', null, null, root); css(labL, { position: 'absolute', inset: 0, pointerEvents: 'none' });
  const badge = el('span', 'chip ff recff', FF + '<b>×2</b>', o.parent || W);
  css(badge, { left: (o.x + o.w - 20) + 'px', top: (o.y - 64) + 'px' });
  const map = o.map, cam = o.cam || [[0, S.W / 2, S.H / 2, 1]];
  const k0 = o.w / S.W;
  let cur = -1, view = { s: k0, tx: 0, ty: 0 };
  const hls = [], labs = [];
  const srcAt = t => interp(map, t);
  const slopeAt = t => { for (let i = 1; i < map.length; i++) if (t < map[i][0]) return (map[i][1] - map[i - 1][1]) / Math.max(1e-6, map[i][0] - map[i - 1][0]); return 0; };
  gsap.set(root, { opacity: 0 }); gsap.set(badge, { opacity: 0 });
  let badgeOn = 0;
  onTick(t => {
    const st = srcAt(t);
    const i = bsearch(S.ts, st), n = S.n[i];
    if (n !== cur){ cur = n; img.src = S.base + S.pf + String(n).padStart(S.pad, '0') + '.jpg'; window.__dec.push(img.decode().catch(() => 0)); }
    const [cx, cy, z] = camAt(cam, t);
    const s = k0 * z;
    let tx = o.w / 2 - cx * s, ty = o.h / 2 - cy * s;
    tx = Math.min(0, Math.max(o.w - S.W * s, tx)); ty = Math.min(0, Math.max(o.h - S.H * s, ty));
    view = { s, tx, ty };
    inner.style.transform = `translate(${tx.toFixed(2)}px,${ty.toFixed(2)}px) scale(${s.toFixed(5)})`;
    hls.forEach(h => { const [X0, Y0, X1, Y1] = h.r.map((v, k) => (k % 2 ? ty : tx) + v * s);
      Object.assign(h.el.style, { left: X0.toFixed(1) + 'px', top: Y0.toFixed(1) + 'px', width: (X1 - X0).toFixed(1) + 'px', height: (Y1 - Y0).toFixed(1) + 'px' });
      if (h.dim){ const [a, b, c, d] = h.dim, f = v => v.toFixed(1) + 'px';   // 상자 둘레 네 조각(위·아래·왼쪽·오른쪽)
        Object.assign(a.style, { left: 0, top: 0, width: f(o.w), height: f(Math.max(0, Y0)) });
        Object.assign(b.style, { left: 0, top: f(Y1), width: f(o.w), height: f(Math.max(0, o.h - Y1)) });
        Object.assign(c.style, { left: 0, top: f(Y0), width: f(Math.max(0, X0)), height: f(Y1 - Y0) });
        Object.assign(d.style, { left: f(X1), top: f(Y0), width: f(Math.max(0, o.w - X1)), height: f(Y1 - Y0) }); } });
    labs.forEach(l => { const px = tx + l.x * s, py = ty + l.y * s; l.el.style.left = px.toFixed(1) + 'px'; l.el.style.top = py.toFixed(1) + 'px'; });
    /* 빨리감기 배지 */
    const sl = slopeAt(t), on = sl > 1.6 && root.style.opacity > .5;
    if (on) $('b', badge).textContent = '×' + (sl >= 7 ? Math.round(sl / 5) * 5 : Math.round(sl));
    badgeOn += ((on ? 1 : 0) - badgeOn) * .35; if (Math.abs(badgeOn) < .01) badgeOn = 0;
    badge.style.opacity = (on ? 1 : 0) * (+root.style.opacity || 0);
  });
  const R = {
    root, inner, badge, view: () => view,
    show(at, dur = .6, from = {}){ ft(root, Object.assign({ opacity: 0, y: 30, scale: .97, filter: 'blur(8px)' }, from), { opacity: 1, y: 0, scale: 1, filter: 'blur(0px)' }, at, dur, 'power3.out'); return R; },
    hide(at, dur = .45){ ft(root, { opacity: 1, scale: 1, filter: 'blur(0px)' }, { opacity: 0, scale: .98, filter: 'blur(6px)' }, at, dur, 'power2.in'); return R; },
    /* 형광펜 상자: spot = 나머지를 어둡게 */
    hl(a, b, [x, y, w, h], opt = {}){
      const e = el('div', 'rhl' + (opt.peri ? ' peri' : ''), null, hlL);
      const pad = opt.pad ?? 4;
      const h_ = { el: e, r: [x - pad, y - pad, x + w + pad, y + h + pad] };
      ft(e, { opacity: 0, scale: 1.08 }, { opacity: 1, scale: 1 }, a, .35, 'back.out(1.6)');
      if (b != null) ft(e, { opacity: 1 }, { opacity: 0 }, b, .3, 'power1.in');
      if (opt.spot){   /* 나머지를 어둡게: 상자 자리만 뚫린 덮개 */
        h_.dim = [0, 1, 2, 3].map(() => { const d = el('div', 'rdim', null, hlL); hlL.insertBefore(d, hlL.firstChild); return d; });
        ft(h_.dim, { opacity: 0 }, { opacity: 1 }, a, .35, 'power2.out');
        if (b != null) ft(h_.dim, { opacity: 1 }, { opacity: 0 }, b, .3, 'power1.in');
      }
      hls.push(h_);
      return e;
    },
    /* 이름표: 녹화 좌표 (x,y)에 붙는다. side: 'top'|'bottom'|'left'|'right' */
    label(a, b, [x, y], html, opt = {}){
      const e = el('div', 'rlab ' + (opt.side || 'top') + (opt.peri ? ' peri' : ''), html, labL);
      labs.push({ el: e, x, y });
      ft(e, { opacity: 0 }, { opacity: 1 }, a, .35, 'power2.out');
      if (b != null) ft(e, { opacity: 1 }, { opacity: 0 }, b, .3, 'power1.in');
      return e;
    },
  };
  return R;
}
/* 녹화 시각 표 → 이름으로 쓰기 */
const RT = {};
(window.REC_MARKS || []).forEach(([n, t]) => RT[n] = t);
