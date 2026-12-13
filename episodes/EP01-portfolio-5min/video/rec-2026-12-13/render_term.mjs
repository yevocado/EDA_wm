// 사용: node render_term.mjs take/session.cast clips.json [글자크기]
import { chromium } from 'playwright';
import { readFileSync, renameSync } from 'node:fs';
import { spawn } from 'node:child_process';
import { pathToFileURL, fileURLToPath } from 'node:url';
import path from 'node:path';
const HERE = path.dirname(fileURLToPath(import.meta.url));
const FF = path.join(HERE, '..', 'bin', 'ffmpeg.exe');
const cast = readFileSync(process.argv[2], 'utf8');
const clips = JSON.parse(readFileSync(process.argv[3], 'utf8'));
const FS = parseFloat(process.argv[4] || '28');
const b = await chromium.launch({ args: ['--allow-file-access-from-files'] });
const ONLY = process.env.ONLY ? new RegExp(process.env.ONLY) : null;
for (const c of clips.filter(c => !ONLY || ONLY.test(c.id))) {
  const p = await b.newPage({ viewport: { width: 1600, height: 900 }, deviceScaleFactor: 1 });
  await p.goto(pathToFileURL(path.join(HERE, 'term.html')).href);
  const dim = await p.evaluate(([c, f]) => setup(c, f), [cast, FS]);
  const VW = Math.ceil(dim.w + 52) + (Math.ceil(dim.w + 52) % 2), VH = Math.ceil(dim.h + 74 + 24) + (Math.ceil(dim.h + 98) % 2);
  await p.setViewportSize({ width: VW, height: VH });
  const ff = spawn(FF, ['-v', 'error', '-y', '-f', 'image2pipe', '-framerate', '30', '-c:v', 'mjpeg', '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '15', '-pix_fmt', 'yuv420p', '-r', '30', c.out + '.tmp.mp4'], { stdio: ['pipe', 'inherit', 'inherit'] });
  const done = new Promise((res, rej) => ff.on('close', k => k === 0 ? res() : rej(new Error('ffmpeg ' + k))));
  for (const [t, x] of c.frames) {
    await p.evaluate(([t, x]) => feedTo(t, x), [t, x]);
    const buf = await p.screenshot({ type: 'jpeg', quality: 94 });
    if (!ff.stdin.write(buf)) await new Promise(r => ff.stdin.once('drain', r));
  }
  ff.stdin.end(); await done; renameSync(c.out + '.tmp.mp4', c.out);
  console.log('done', c.id, c.frames.length, JSON.stringify(dim));
  await p.close();
}
await b.close();
