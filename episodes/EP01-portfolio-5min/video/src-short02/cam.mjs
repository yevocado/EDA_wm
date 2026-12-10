import { createRequire } from 'node:module'; import { execSync } from 'node:child_process'; import { join } from 'node:path';
let pw; try { pw = await import('playwright'); } catch { pw = createRequire(join(execSync('npm root -g').toString().trim(),'x.js'))('playwright'); }
const proxy = process.env.HTTPS_PROXY || process.env.https_proxy;
const b = await pw.chromium.launch(proxy ? { proxy: { server: proxy } } : {});
const p = await b.newPage({ viewport: { width: 1080, height: 1920 } });
await p.goto('file://' + process.argv[2], { waitUntil: 'networkidle' }); await p.evaluate(() => document.fonts.ready);
await p.screenshot({ path: process.argv[3], omitBackground: true }); await b.close();
