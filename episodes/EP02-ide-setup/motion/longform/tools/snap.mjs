// 장면 스틸 → <장면>/screens/
// 사용: node tools/snap.mjs 03-workshop         (기본: 중간·끝 2장)
//       node tools/snap.mjs 02 3.5 7.25          (원하는 시점)
//       node tools/snap.mjs all                  (전체 장면 기본 2장씩)
import { mkdirSync } from 'node:fs';
import { join, basename } from 'node:path';
import { openScene, sceneDir, SCENES } from './_browser.mjs';

const [which = 'all', ...rest] = process.argv.slice(2);
const times = rest.map(Number).filter(n => !Number.isNaN(n));
let bad = 0;
for (const name of which === 'all' ? SCENES : [which]){
  const dir = sceneDir(name);
  const OUT = process.env.OUT || join(dir, 'screens');
  mkdirSync(OUT, { recursive: true });
  const { browser, page, seek, problems, duration } = await openScene(dir);
  const shots = times.length ? times.map(t => [t, `t${t.toFixed(2)}s`])
    : [[duration / 2, `mid-${(duration / 2).toFixed(1)}s`], [duration - .05, `end-${(duration - .05).toFixed(2)}s`]];
  for (const [t, label] of shots){
    await seek(t);
    await page.screenshot({ path: join(OUT, `${label}.png`) });
    console.log(`${basename(dir)}/screens/${label}.png`);
  }
  await browser.close();
  console.log(problems.length ? `  문제 ${problems.length}건:\n  ` + problems.join('\n  ') : '  콘솔 에러·경고 없음');
  bad += problems.length;
}
process.exitCode = bad ? 1 : 0;
