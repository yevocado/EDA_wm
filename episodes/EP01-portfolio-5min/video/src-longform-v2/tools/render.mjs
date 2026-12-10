// 사용: node render.mjs jobs.json [정규식] [작업자 수]
import { createRequire } from 'node:module'; import { execSync, spawn } from 'node:child_process'; import { readFileSync, existsSync, statSync } from 'node:fs';
const { chromium } = createRequire(execSync('npm root -g').toString().trim() + '/x.js')('playwright');
const jobs = JSON.parse(readFileSync(process.argv[2]));
const only = process.argv[3] && process.argv[3] !== '-' ? new RegExp(process.argv[3]) : null;
const NW = parseInt(process.argv[4] || '3');
const todo = jobs.filter(j => (!only || only.test(j.id)) && (process.env.FORCE || !existsSync(j.out))).sort((a, b) => b.frames - a.frames);
const BUDGET = parseFloat(process.env.BUDGET || '1e9') * 1000;
const b = await chromium.launch({ args: ['--allow-file-access-from-files'] });
let qi = 0; const t0 = Date.now();
async function one(j){
  const ctx = await b.newContext({ viewport: { width: 1920, height: 1080 }, deviceScaleFactor: 1 });
  const p = await ctx.newPage();
  const errs = []; const cdp = await ctx.newCDPSession(p);
  p.on('pageerror', e => errs.push(e.message));
  await p.goto(`file://${j.html}?clean=1`);
  await p.waitForFunction(() => window.SCENE && window.SCENE.ready, null, { timeout: 30000 });
  const ff = spawn('ffmpeg', ['-v', 'error', '-y', '-f', 'image2pipe', '-framerate', '30', '-c:v', 'mjpeg', '-i', '-',
    '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '14', '-pix_fmt', 'yuv420p', '-r', '30', j.out + '.tmp.mp4'], { stdio: ['pipe', 'inherit', 'inherit'] });
  const done = new Promise((res, rej) => ff.on('close', c => c === 0 ? res() : rej(new Error('ffmpeg ' + c))));
  for (let f = 0; f < j.frames; f++){
    await p.evaluate(t => window.SCENE.seek(t), f / 30);
    const { data } = await cdp.send('Page.captureScreenshot', { format: 'jpeg', quality: 93, optimizeForSpeed: true });
    const buf = Buffer.from(data, 'base64');
    if (!ff.stdin.write(buf)) await new Promise(r => ff.stdin.once('drain', r));
  }
  ff.stdin.end(); await done;
  execSync(`mv '${j.out}.tmp.mp4' '${j.out}'`);
  await ctx.close();
  console.log(`done ${j.id} ${j.frames}f ${((Date.now() - t0) / 1000).toFixed(0)}s ${errs.length ? 'ERR ' + errs[0] : ''}`);
}
async function worker(){ while (qi < todo.length && Date.now() - t0 < BUDGET){ const j = todo[qi++]; await one(j); } }
await Promise.all(Array.from({ length: NW }, worker));
await b.close();
console.log('ALL', todo.length, ((Date.now() - t0) / 1000).toFixed(0) + 's');
