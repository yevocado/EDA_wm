import { join } from 'node:path';
const T = '/home/user/EDA_wm/episodes/EP01-portfolio-5min/motion/short02-color/tools/_browser.mjs';
const { openPage } = await import(T);
const FPS = 30, OUT = process.argv[2], FROM = Number(process.argv[3]), TO = Number(process.argv[4]);
const { browser, page, seek, problems, duration } = await openPage({ query: 'clean=1&noundo=1' });
const end = Math.min(TO, duration);
for (let i = Math.round(FROM*FPS); i < Math.ceil(end*FPS); i++){
  await seek(i / FPS);
  await page.screenshot({ path: join(OUT, `f${String(i).padStart(5,'0')}.png`) });
}
await browser.close();
console.log('done', FROM, end, duration, problems.join('|'));
