// 프레임 단위 PNG 내보내기 (사용: SCENE=06-ab-split FPS=30 node tools/export-frames.mjs → ffmpeg으로 합치기, README 참고)
import { mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { openScene, sceneDir } from './_browser.mjs';

const dir = sceneDir(process.env.SCENE || process.argv[2] || '');
const FPS = Number(process.env.FPS || 30);
const OUT = process.env.OUT || join(dir, 'frames');
const FROM = Number(process.env.FROM || 0), TO = process.env.TO ? Number(process.env.TO) : null;
mkdirSync(OUT, { recursive: true });

const { browser, page, seek, problems, duration } = await openScene(dir);
const end = TO ?? duration, first = Math.round(FROM * FPS), last = Math.ceil(end * FPS);
console.log(`${last - first} frame @ ${FPS}fps (${FROM}s~${end}s) → ${OUT}`);
for (let i = first; i < last; i++){
  await seek(i / FPS);
  await page.screenshot({ path: join(OUT, `f${String(i).padStart(5, '0')}.png`) });
  if (i % FPS === 0) process.stdout.write(`\r${(i / FPS).toFixed(0)}s`);
}
await browser.close();
console.log('\n완료' + (problems.length ? `, 문제 ${problems.length}건:\n` + problems.join('\n') : ''));
