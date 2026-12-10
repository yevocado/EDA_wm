import { createRequire } from 'node:module'; import { execSync } from 'node:child_process';
const { chromium } = createRequire(execSync('npm root -g').toString().trim() + '/x.js')('playwright');
const b = await chromium.launch({ args: ['--allow-file-access-from-files'] });
const p = await b.newPage({ viewport: { width: 1920, height: 1080 } });
const cdp = await p.context().newCDPSession(p);
await p.goto(`file:///tmp/claude-0/s/873724833975/scratchpad/longform/v2/html/${process.argv[2]}.html?clean=1`);
await p.waitForFunction(() => window.SCENE && window.SCENE.ready);
for (const [name, css] of [['base', ''], ['nograin', '#grain{display:none}'], ['noglow', '#grain{display:none}.glow{display:none}'], ['novig', '#grain{display:none}.glow{display:none}#vig{display:none}']]){
  if (css) await p.addStyleTag({ content: css });
  const t0 = Date.now();
  for (let f = 0; f < 40; f++){ await p.evaluate(t => window.SCENE.seek(t), 3 + f / 30); await cdp.send('Page.captureScreenshot', { format: 'jpeg', quality: 93, optimizeForSpeed: true }); }
  console.log(name, ((Date.now() - t0) / 40).toFixed(0), 'ms/frame');
}
await b.close();
