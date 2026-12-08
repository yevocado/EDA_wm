// 공통: Playwright 불러오기 + 장면 페이지 열기 (snap.mjs, export-frames.mjs가 같이 씀)
import { createRequire } from 'node:module';
import { execSync } from 'node:child_process';
import { readFileSync, existsSync } from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { dirname, join, resolve } from 'node:path';

export const HERE = dirname(fileURLToPath(import.meta.url));
export const ROOT = resolve(HERE, '..');                 // longform/
export const SCENES = ['01-hall-blueprint', '02-terminal-window', '03-workshop', '04-workshop-outside', '05-file-folder', '06-ab-split'];

export function sceneDir(name){
  const hit = SCENES.find(s => s === name || s.startsWith(name));
  if (!hit || !existsSync(join(ROOT, hit, 'index.html'))) throw new Error(`장면을 찾을 수 없음: ${name} (가능: ${SCENES.join(', ')})`);
  return join(ROOT, hit);
}

async function loadPlaywright(){
  try { return await import('playwright'); } catch {}
  const g = execSync('npm root -g').toString().trim();   // 전역 설치(npm i -g playwright)도 찾아 본다
  return createRequire(join(g, 'noop.js'))('playwright');
}

/* 열기: 1920×1080, deviceScaleFactor 1, ?clean=1(자동 재생 없음)
   GSAP_LOCAL=/경로/gsap.min.js 를 주면 CDN 대신 그 파일을 쓴다(CDN이 막힌 환경에서 검수할 때만). */
export async function openScene(dir, { scale = 1, query = 'clean=1' } = {}){
  const { chromium } = await loadPlaywright();
  const proxy = process.env.HTTPS_PROXY || process.env.https_proxy;
  const browser = await chromium.launch(proxy ? { proxy: { server: proxy } } : {});
  const page = await browser.newPage({ viewport: { width: 1920, height: 1080 }, deviceScaleFactor: scale });
  const problems = [];
  page.on('console', m => { if (m.type() === 'error' || m.type() === 'warning') problems.push(`console.${m.type()}: ${m.text()}`); });
  page.on('pageerror', e => problems.push(`pageerror: ${e.message}`));
  page.on('requestfailed', r => problems.push(`requestfailed: ${r.url()} (${r.failure()?.errorText})`));
  if (process.env.GSAP_LOCAL){
    const body = readFileSync(process.env.GSAP_LOCAL);
    await page.route(/gsap(\.min)?\.js$/, route => route.fulfill({ body, contentType: 'application/javascript' }));
  }
  const url = pathToFileURL(join(dir, 'index.html')).href + '?' + query;
  await page.goto(url, { waitUntil: 'networkidle' });
  await page.waitForFunction(() => window.OPENER && window.OPENER.ready, null, { timeout: 60000 });
  const seek = t => page.evaluate(async time => {
    window.OPENER.seek(time);
    await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
  }, t);
  return { browser, page, seek, problems, duration: await page.evaluate(() => window.OPENER.DURATION) };
}
