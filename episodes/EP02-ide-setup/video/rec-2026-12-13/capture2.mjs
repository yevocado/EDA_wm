// EP02 브라우저 장면용: 시작·직접 고친 뒤·Claude가 고친 뒤 페이지(1280px 전체) + VS Code 공식 다운로드 페이지
import { createRequire } from 'node:module';
import { writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
const S = 'C:/Users/yenini/AppData/Local/Temp/claude/C--Users-yenini/09dc4f70-2f13-4211-aad3-c1e8c0736512/scratchpad';
const { chromium } = createRequire(S + '/rec/x.js')('playwright');
const OUT = S + '/build2/pages';
const src = { start: S + '/EDA_wm/episodes/EP02-ide-setup/demo/start/index.html', step01: S + '/rec2/take_final/snaps/step01/index.html', final: S + '/rec2/take_final/snaps/final/index.html' };
const b = await chromium.launch();
const boxes = {};
for (const [name, file] of Object.entries(src)) {
  const pg = await b.newPage({ viewport: { width: 1280, height: 720 }, deviceScaleFactor: 1, reducedMotion: 'reduce' });
  await pg.goto(pathToFileURL(file).href, { waitUntil: 'networkidle' });
  await pg.evaluate(async () => { await document.fonts.ready; for (let y = 0; y < document.body.scrollHeight; y += 300) { scrollTo(0, y); await new Promise(r => setTimeout(r, 50)); } scrollTo(0, 0); });
  await pg.addStyleTag({ content: '*,*::before,*::after{transition:none!important;animation:none!important}' });
  await pg.waitForTimeout(600);
  await pg.screenshot({ path: `${OUT}/${name}.jpg`, fullPage: true, type: 'jpeg', quality: 92 });
  boxes[name] = await pg.evaluate(() => {
    const r = e => { if (!e) return null; const b = e.getBoundingClientRect(); return [b.x, b.y + scrollY, b.width, b.height].map(v => Math.round(v)); };
    const about = document.querySelector('#about p, .about p');
    const rng = document.createRange(); let last = null;
    if (about){ const t = [...about.childNodes].filter(n => n.nodeType === 3 && n.textContent.trim()).pop(); if (t){ const s = t.textContent; const i = s.lastIndexOf('요즘은'); if (i >= 0){ rng.setStart(t, i); rng.setEnd(t, s.length); const b = rng.getBoundingClientRect(); last = [b.x, b.y + scrollY, b.width, b.height].map(Math.round); } } }
    return { W: document.documentElement.scrollWidth, H: document.documentElement.scrollHeight, name: r(document.querySelector('h1')), btn: r(document.querySelector('a.btn')), hero: r(document.querySelector('header.hero, .hero')), about: r(about), aiLine: last };
  });
  await pg.close();
}
writeFileSync(`${OUT}/boxes.json`, JSON.stringify(boxes));
console.log(JSON.stringify(boxes));
const pg = await b.newPage({ viewport: { width: 1280, height: 800 }, deviceScaleFactor: 1 });
await pg.goto('https://code.visualstudio.com/download', { waitUntil: 'networkidle', timeout: 60000 }).catch(e => console.log('dl', e.message));
await pg.waitForTimeout(1500);
await pg.screenshot({ path: `${OUT}/vscode-download.jpg`, type: 'jpeg', quality: 92 });
console.log('title', await pg.title());
await b.close();
