import { createRequire } from 'node:module'; import { execSync } from 'node:child_process';
const { chromium } = createRequire(execSync('npm root -g').toString().trim() + '/x.js')('playwright');
import { writeFileSync } from 'node:fs';
const D = '/home/user/EDA_wm/episodes/EP01-portfolio-5min/demo';
const F = '/tmp/claude-0/s/873724833975/scratchpad/longform/fonts';
const OUT = '/tmp/claude-0/s/873724833975/scratchpad/longform/v2/pages';
const css = [400,500,700,900].map(w => `@font-face{font-family:'Noto Sans KR';font-weight:${w};src:url(file://${F}/NotoSansKR-${w}.ttf)}`).join('\n');
const pages = { step01: 'steps/01-first-prompt', step02: 'steps/02-my-info', final: 'final' };
const b = await chromium.launch();
const boxes = {};
for (const [name, p] of Object.entries(pages)) {
  const pg = await b.newPage({ viewport: { width: 1280, height: 720 }, deviceScaleFactor: 2 });
  await pg.goto(`file://${D}/${p}/index.html`, { waitUntil: 'load' });
  await pg.addStyleTag({ content: css });
  await pg.evaluate(async () => { await document.fonts.load('800 56px "Noto Sans KR"'); await document.fonts.load('400 20px "Noto Sans KR"'); await document.fonts.load('700 20px "Noto Sans KR"'); await document.fonts.ready; });
  await pg.waitForTimeout(400);
  await pg.screenshot({ path: `${OUT}/${name}.png`, fullPage: true });
  boxes[name] = await pg.evaluate(() => {
    const r = s => { const e = document.querySelector(s); if (!e) return null; const b = e.getBoundingClientRect(); return [b.x, b.y + scrollY, b.width, b.height]; };
    return { W: document.documentElement.scrollWidth, H: document.documentElement.scrollHeight, hero: r('header.hero'), name: r('h1'), tagline: r('.tagline'), projects: r('.projects'), contact: r('.contact-box') };
  });
  await pg.close();
}
writeFileSync(`${OUT}/boxes.json`, JSON.stringify(boxes));
await b.close();
console.log(JSON.stringify(boxes));
