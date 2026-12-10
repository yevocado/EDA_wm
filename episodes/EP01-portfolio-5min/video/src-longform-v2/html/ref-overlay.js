/* 기존 롱폼 장면(01·02·03)에 v2 자막·시간 늘이기·들고나기를 얹는다 */
(function(){
  const S = window.SPEC;
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const smooth = (a, b, v) => { const x = clamp((v - a) / (b - a), 0, 1); return x * x * (3 - 2 * x); };
  const warp = t => { const W = S.warp; for (let i = 1; i < W.length; i++){ if (t <= W[i][0]){ const [a, A] = W[i - 1], [b, B] = W[i]; return A + (B - A) * (t - a) / Math.max(1e-6, b - a); } } return W[W.length - 1][1]; };
  const stage = document.getElementById('stage');
  const ov = document.createElement('div'); ov.id = 'ovr'; stage.appendChild(ov);
  const subs = S.cues.map(([a, b, lines]) => { const e = document.createElement('div'); e.className = 'sub'; e.innerHTML = lines.join('<br>'); ov.appendChild(e); return { e, a, b }; });
  const world = document.getElementById('world');
  const D = S.D, TT = S.D + S.tail;
  function ovr(t){
    subs.forEach(({ e, a, b }) => {
      const o = Math.min(smooth(a, a + .14, t), 1 - smooth(b - .14, b, t));
      e.style.opacity = o.toFixed(3); e.style.transform = `translate(-50%,${((1 - smooth(a, a + .2, t)) * 8).toFixed(2)}px)`;
    });
    const ui = 1 - smooth(0, .6, t), uo = S.tail > 0 ? smooth(D - .05, TT, t) : 0;
    const b = 12 * ui + (S.exit === 'none' ? 0 : 12 * uo);
    world.style.filter = b > .05 ? `blur(${b.toFixed(2)}px)` : 'none';
  }
  const iv = setInterval(() => {
    if (window.OPENER && window.OPENER.ready){
      clearInterval(iv);
      const base = window.OPENER.seek;
      window.SCENE = { ready: true, total: TT, seek(t){ base(warp(t)); ovr(t); } };
      window.SCENE.seek(0);
    }
  }, 20);
})();
