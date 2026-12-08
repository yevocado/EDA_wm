// 안전영역 검사: 화면에 보이는 글자가 Reels 금지 구역(위 250px, 아래 420px, 오른쪽 120px)에 들어가는지 STEP초마다 확인
// (사용: node tools/check-safe.mjs, STEP=0.05 로 더 촘촘히)
import { openPage } from './_browser.mjs';

const STEP = Number(process.env.STEP || 0.1);
const { browser, page, seek, problems, duration } = await openPage();
const found = new Map();
for (let i = 0; i * STEP <= duration; i++){
  const t = +(i * STEP).toFixed(3);
  await seek(t);
  const hits = await page.evaluate(() => {
    const out = [], r = document.createRange();
    const walker = document.createTreeWalker(document.getElementById('stage'), NodeFilter.SHOW_TEXT);
    let n;
    while ((n = walker.nextNode())){
      const text = n.textContent.trim();
      if (!text) continue;
      let o = 1, hidden = false, clip = { top: -1e9, bottom: 1e9, left: -1e9, right: 1e9 };
      for (let e = n.parentElement; e && e !== document.body; e = e.parentElement){
        const cs = getComputedStyle(e);
        if (cs.display === 'none' || cs.visibility === 'hidden'){ hidden = true; break; }
        o *= parseFloat(cs.opacity);
        if (cs.overflow !== 'visible' && e.id !== 'stage'){   // overflow:hidden 상자 밖으로 나간 글자는 안 보이므로 잘라서 본다
          const c = e.getBoundingClientRect();
          clip = { top: Math.max(clip.top, c.top), bottom: Math.min(clip.bottom, c.bottom), left: Math.max(clip.left, c.left), right: Math.min(clip.right, c.right) };
        }
      }
      if (hidden || o < .05) continue;
      r.selectNodeContents(n);
      let rects = Array.from(r.getClientRects());
      if (!rects.length) rects = [n.parentElement.getBoundingClientRect()];
      for (const r0 of rects){
        const b = { top: Math.max(r0.top, clip.top), bottom: Math.min(r0.bottom, clip.bottom), left: Math.max(r0.left, clip.left), right: Math.min(r0.right, clip.right) };
        if (b.right - b.left < 1 || b.bottom - b.top < 1) continue;
        const why = [];
        if (b.top < 250) why.push(`위 ${b.top.toFixed(0)}px`);
        if (b.bottom > 1500) why.push(`아래 ${b.bottom.toFixed(0)}px`);
        if (b.right > 960) why.push(`오른쪽 ${b.right.toFixed(0)}px`);
        if (b.left < 0) why.push(`왼쪽 ${b.left.toFixed(0)}px`);
        if (why.length) out.push([text.slice(0, 30), why.join(', ')]);
      }
    }
    return out;
  });
  for (const [text, why] of hits){
    const k = text;
    if (!found.has(k)) found.set(k, { first: t, last: t, why });
    else found.get(k).last = t;
  }
}
await browser.close();
if (!found.size) console.log(`안전영역 침범 없음 (0~${duration}s, ${STEP}s 간격)`);
else for (const [text, v] of found) console.log(`"${text}" ${v.first}s~${v.last}s: ${v.why}`);
console.log(problems.length ? `문제 ${problems.length}건:\n` + problems.join('\n') : '콘솔 에러·경고 없음');
