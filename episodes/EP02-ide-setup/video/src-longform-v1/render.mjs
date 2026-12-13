// EP02 장면 HTML(+ 저장소 모션그래픽) → 프레임 단위 MP4
// 사용: node render.mjs [정규식] [작업자 수]      스틸만: SNAP="e01:3,e22:5.5" node render.mjs
import { createRequire } from 'node:module';
import { spawn } from 'node:child_process';
import { readFileSync, existsSync, renameSync, mkdirSync } from 'node:fs';
import { pathToFileURL, fileURLToPath } from 'node:url';
import path from 'node:path';
const HERE = path.dirname(fileURLToPath(import.meta.url));
const { chromium } = createRequire(path.join(HERE, '..', 'rec', 'x.js'))('playwright');
const FF = path.join(HERE, '..', 'bin', 'ffmpeg.exe');
const jobs = JSON.parse(readFileSync(path.join(HERE, 'jobs.json')));
const b = await chromium.launch({ args: ['--allow-file-access-from-files'] });
async function open(ctx, j) {
  const p = await ctx.newPage();
  const errs = []; p.on('pageerror', e => errs.push(e.message));
  await p.goto(pathToFileURL(j.html).href + '?clean=1');
  await p.waitForFunction(() => (window.SCENE && window.SCENE.ready) || (window.OPENER && window.OPENER.ready), null, { timeout: 60000 }).catch(e => { throw new Error(j.id + ' not ready: ' + errs.join(' | ')); });
  const seek = t => p.evaluate(async t => { const S = window.SCENE || window.OPENER; S.seek(t); if (window.__settle) await window.__settle(); }, t);
  return { p, errs, seek };
}
if (process.env.SNAP) {
  mkdirSync(path.join(HERE, 'snaps'), { recursive: true });
  const ctx = await b.newContext({ viewport: { width: 1920, height: 1080 } });
  for (const it of process.env.SNAP.split(',')) {
    const [id, t] = it.split(':');
    const { p, errs, seek } = await open(ctx, jobs.find(j => j.id === id));
    await seek(parseFloat(t)); await p.waitForTimeout(50);
    await p.screenshot({ path: path.join(HERE, 'snaps', `${id}-${t}.jpg`), type: 'jpeg', quality: 85 });
    console.log('snap', id, t, errs.join(' | '));
    await p.close();
  }
  await b.close(); process.exit(0);
}
const only = process.argv[2] && process.argv[2] !== '-' ? new RegExp(process.argv[2]) : null;
const NW = parseInt(process.argv[3] || '2');
const todo = jobs.filter(j => (!only || only.test(j.id)) && (process.env.FORCE || !existsSync(j.out))).sort((a, b) => b.frames - a.frames);
let qi = 0; const t0 = Date.now();
async function one(j) {
  const ctx = await b.newContext({ viewport: { width: 1920, height: 1080 }, deviceScaleFactor: 1 });
  const { p, errs, seek } = await open(ctx, j);
  const cdp = await ctx.newCDPSession(p);
  const ff = spawn(FF, ['-v', 'error', '-y', '-f', 'image2pipe', '-framerate', '30', '-c:v', 'mjpeg', '-i', '-',
    '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '14', '-pix_fmt', 'yuv420p', '-r', '30', j.out + '.tmp.mp4'], { stdio: ['pipe', 'inherit', 'inherit'] });
  const done = new Promise((res, rej) => ff.on('close', c => c === 0 ? res() : rej(new Error('ffmpeg ' + c))));
  for (let f = 0; f < j.frames; f++) {
    await seek(f / 30);
    const { data } = await cdp.send('Page.captureScreenshot', { format: 'jpeg', quality: 93, optimizeForSpeed: true });
    const buf = Buffer.from(data, 'base64');
    if (!ff.stdin.write(buf)) await new Promise(r => ff.stdin.once('drain', r));
  }
  ff.stdin.end(); await done;
  renameSync(j.out + '.tmp.mp4', j.out);
  await ctx.close();
  console.log(`done ${j.id} ${j.frames}f ${((Date.now() - t0) / 1000).toFixed(0)}s ${errs.length ? 'ERR ' + errs[0] : ''}`);
}
async function worker() { while (qi < todo.length) { const j = todo[qi++]; await one(j); } }
await Promise.all(Array.from({ length: NW }, worker));
await b.close();
console.log('ALL', todo.length, ((Date.now() - t0) / 1000).toFixed(0) + 's');
