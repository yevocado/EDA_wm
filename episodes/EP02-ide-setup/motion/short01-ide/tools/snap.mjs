// 주요 시점 스틸 → ../screens/  (사용: node tools/snap.mjs [초 초 ...])
import { mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { openPage, ROOT } from './_browser.mjs';

const DEFAULT = [[3.2, '01-hook-ide-workroom-3.2s'], [9.8, '02-window-terminal-9.8s'], [24.2, '03-desk-shelf-window-24.2s'], [31.4, '04-ide-name-31.4s']];
const args = process.argv.slice(2).map(Number).filter(n => !Number.isNaN(n));
const shots = args.length ? args.map(t => [t, `t${t.toFixed(2)}s`]) : DEFAULT;
const OUT = process.env.OUT || join(ROOT, 'screens');
mkdirSync(OUT, { recursive: true });

const { browser, page, seek, problems } = await openPage();
for (const [t, name] of shots){
  await seek(t);
  await page.screenshot({ path: join(OUT, `${name}.png`) });
  console.log(`${name}.png`);
}
await browser.close();
console.log(problems.length ? `문제 ${problems.length}건:\n` + problems.join('\n') : '콘솔 에러·경고 없음');
