// 단계별 폴더 사본(take/snaps/*)의 index.html을 1280px 폭 전체 페이지로 찍는다 → build/v2/pages
import { chromium } from 'playwright';
import { writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
const [,, SNAPS, OUT] = process.argv;
const pages = { step01: 'p1', step02: 'p2', final: 'p3' };
const b = await chromium.launch();
const boxes = {};
for (const [name, dir] of Object.entries(pages)) {
  for (const [dsf, ext, scheme] of [[2, 'png', 'light'], [1, 'jpg', 'light']]) {
    const pg = await b.newPage({ viewport: { width: 1280, height: 720 }, deviceScaleFactor: dsf, colorScheme: scheme, reducedMotion: 'reduce' });
    await pg.goto(pathToFileURL(`${SNAPS}/${dir}/index.html`).href, { waitUntil: 'networkidle' });
    await pg.evaluate(async () => { await document.fonts.ready; });
    // 스크롤하면 나타나는 효과가 있으면 끝까지 한 번 내렸다가 올린다
    await pg.evaluate(async () => { for (let y = 0; y < document.body.scrollHeight; y += 300) { scrollTo(0, y); await new Promise(r => setTimeout(r, 60)); } scrollTo(0, 0); });
    await pg.addStyleTag({ content: '*,*::before,*::after{transition:none!important;animation:none!important}' });
    await pg.evaluate(() => document.querySelectorAll('*').forEach(e => { const cs = getComputedStyle(e); if (cs.opacity === '0' && e.closest('section,header,main,footer')) e.style.opacity = 1; }));
    await pg.waitForTimeout(800);
    await pg.screenshot({ path: `${OUT}/${name}.${ext}`, fullPage: true, type: ext === 'jpg' ? 'jpeg' : 'png', quality: ext === 'jpg' ? 92 : undefined });
    if (dsf === 1) boxes[name] = await pg.evaluate(() => {
      const r = e => { if (!e) return null; const b = e.getBoundingClientRect(); return [b.x, b.y + scrollY, b.width, b.height]; };
      const all = [...document.querySelectorAll('h1,h2,h3,p,span,a,div')];
      const byText = (re, sel = 'h1,h2,h3,p,span,a,div') => [...document.querySelectorAll(sel)].filter(e => re.test(e.textContent) && e.children.length <= 3).sort((a, b) => a.textContent.length - b.textContent.length)[0];
      const secOf = e => e && (e.closest('section,footer,header') || e);
      const nameEl = byText(/김하늘|홍길동/, 'h1,h2,.name,span,p,a');
      const heroEl = document.querySelector('header.hero,section.hero,#hero,.hero') || secOf(document.querySelector('h1'));
      const projH = byText(/^\s*(\d+\s*)?(프로젝트|Projects?)\s*$/i, 'h2,h3,p,span') || byText(/프로젝트|Projects/i, 'h2');
      const contactEl = document.querySelector('a[href^="mailto"]');
      return { W: document.documentElement.scrollWidth, H: document.documentElement.scrollHeight,
        hero: r(heroEl), name: r(nameEl), tagline: r(document.querySelector('h1')), projects: r(secOf(projH)), contact: r(secOf(contactEl)) };
    });
    await pg.close();
  }
}
writeFileSync(`${OUT}/boxes.json`, JSON.stringify(boxes));
await b.close();
console.log(JSON.stringify(boxes, null, 1));
