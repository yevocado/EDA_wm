// 장면 HTML → 프레임 단위 MP4 (원본 tools/render.mjs를 이 PC 경로에 맞춘 것)
// 사용: node render_scenes.mjs [정규식] [작업자 수]     스틸만: SNAP="s17:16,s22:5" node render_scenes.mjs
import { createRequire } from 'node:module';
import { spawn } from 'node:child_process';
import { readFileSync, existsSync, renameSync } from 'node:fs';
import { pathToFileURL, fileURLToPath } from 'node:url';
import path from 'node:path';
const HERE = path.dirname(fileURLToPath(import.meta.url));
const { chromium } = createRequire(path.join(HERE, '..', 'rec', 'x.js'))('playwright');
const FF = path.join(HERE, '..', 'bin', 'ffmpeg.exe');
const jobs = JSON.parse(readFileSync(path.join(HERE, 'v2', 'jobs.json'))).map(j => ({
  id: j.id, frames: j.frames, html: path.join(HERE, 'v2', 'html', j.id + '.html'), out: path.join(HERE, 'seg', j.id + '.mp4') }));
const b = await chromium.launch({ args: ['--allow-file-access-from-files'] });
if (process.env.SNAP) {
  for (const it of process.env.SNAP.split(',')) {
    const [id, t] = it.split(':');
    const p = await b.newPage({ viewport: { width: 1920, height: 1080 } });
    const errs = []; p.on('pageerror', e => errs.push(e.message));
    await p.goto(pathToFileURL(path.join(HERE, 'v2', 'html', id + '.html')).href + '?clean=1');
    await p.waitForFunction(() => window.SCENE && window.SCENE.ready, null, { timeout: 30000 });
    await p.evaluate(t => window.SCENE.seek(t), parseFloat(t));
    await p.screenshot({ path: path.join(HERE, 'snaps', `${id}-${t}.png`) });
    console.log('snap', id, t, errs.join(' | '));
    await p.close();
  }
  await b.close(); process.exit(0);
}
const only = process.argv[2] && process.argv[2] !== '-' ? new RegExp(process.argv[2]) : null;
const NW = parseInt(process.argv[3] || '3');
const todo = jobs.filter(j => (!only || only.test(j.id)) && (process.env.FORCE || !existsSync(j.out))).sort((a, b) => b.frames - a.frames);
let qi = 0; const t0 = Date.now();
async function one(j) {
  const ctx = await b.newContext({ viewport: { width: 1920, height: 1080 }, deviceScaleFactor: 1 });
  const p = await ctx.newPage();
  const errs = []; const cdp = await ctx.newCDPSession(p);
  p.on('pageerror', e => errs.push(e.message));
  await p.goto(pathToFileURL(j.html).href + '?clean=1');
  await p.waitForFunction(() => window.SCENE && window.SCENE.ready, null, { timeout: 30000 });
  const ff = spawn(FF, ['-v', 'error', '-y', '-f', 'image2pipe', '-framerate', '30', '-c:v', 'mjpeg', '-i', '-',
    '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '14', '-pix_fmt', 'yuv420p', '-r', '30', j.out + '.tmp.mp4'], { stdio: ['pipe', 'inherit', 'inherit'] });
  const done = new Promise((res, rej) => ff.on('close', c => c === 0 ? res() : rej(new Error('ffmpeg ' + c))));
  for (let f = 0; f < j.frames; f++) {
    await p.evaluate(t => window.SCENE.seek(t), f / 30);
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
