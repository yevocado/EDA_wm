// 사용: node snap.mjs out_dir id:t1,t2 id:t3 ...   (t는 장면 안 초, 'e'=끝 직전)
import { createRequire } from 'node:module'; import { execSync } from 'node:child_process';
const { chromium } = createRequire(execSync('npm root -g').toString().trim() + '/x.js')('playwright');
const H = '/tmp/claude-0/s/873724833975/scratchpad/longform/v2/html';
const [out, ...args] = process.argv.slice(2);
const b = await chromium.launch({ args: ['--allow-file-access-from-files'] });
const p = await b.newPage({ viewport: { width: 1920, height: 1080 } });
const errs = [];
p.on('pageerror', e => errs.push(e.message)); p.on('console', m => { if (m.type() === 'error') errs.push(m.text()); });
p.on('requestfailed', r => errs.push('reqfail ' + r.url()));
for (const a of args){
  const [id, ts] = a.split(':');
  await p.goto(`file://${H}/${id}.html?clean=1`);
  await p.waitForFunction(() => window.SCENE && window.SCENE.ready, null, { timeout: 20000 });
  const T = await p.evaluate(() => window.SCENE.tl ? window.SCENE.tl.duration() : window.SCENE.total);
  for (const tsx of ts.split(',')){
    const t = tsx === 'e' ? T - 0.5 : parseFloat(tsx);
    await p.evaluate(t => window.SCENE.seek(t), t);
    await p.screenshot({ path: `${out}/${id}_${t.toFixed(2)}.png` });
  }
}
await b.close();
console.log('errors', errs.length, errs.slice(0, 8).join(' | '));
