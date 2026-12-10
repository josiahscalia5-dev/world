// usage: node shoot.js <html file or url> <out prefix> <dsf> [sizes...]
//   sizes: desk laptop tablet phone pane (default: all)
// env:
//   FONTS="500 20px Albert Sans;400 16px Figtree"  font specs to check; default: list every webfont and its status
//   TILES=1        also write viewport-height tiles of the full page: <prefix>-<size>-t<i>.png
//   PW_CHANNEL=chrome|msedge   browser to drive when Playwright's own Chromium is not installed
// Works with the 'playwright' or the 'playwright-core' package (point NODE_PATH at its node_modules if needed).
// On Windows, file paths are turned into proper file:/// URLs.
const path = require('path');
const { pathToFileURL } = require('url');
let pw;
try { pw = require('playwright'); } catch (e) { pw = require('playwright-core'); }
const { chromium } = pw;
const [file, prefix, dsf = '1', ...sizes] = process.argv.slice(2);
const all = { desk: [1440, 900], laptop: [1280, 800], tablet: [834, 1112], phone: [390, 844], pane: [720, 900] };

async function launch() {
  if (process.env.PW_CHANNEL) return chromium.launch({ channel: process.env.PW_CHANNEL });
  try { return await chromium.launch(); } catch (e) {
    for (const channel of ['chrome', 'msedge']) {
      try { return await chromium.launch({ channel }); } catch (e2) { /* try the next one */ }
    }
    throw e;
  }
}

(async () => {
  const url = /^[a-z][a-z0-9+.-]*:\/\//i.test(file) ? file : pathToFileURL(path.resolve(file)).href;
  const b = await launch();
  for (const n of (sizes.length ? sizes : Object.keys(all))) {
    if (!all[n]) { console.log(n, 'unknown size'); continue; }
    const [w, h] = all[n];
    const touch = n === 'phone' || n === 'tablet';
    const ctx = await b.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: +dsf, isMobile: n === 'phone', hasTouch: touch });
    const p = await ctx.newPage();
    const errs = [];
    p.on('console', m => { if (m.type() === 'error') errs.push(m.text()); });
    p.on('pageerror', e => errs.push(String(e)));
    p.on('requestfailed', r => errs.push('request failed: ' + r.url().split('/').slice(-2).join('/') + ' ' + ((r.failure() || {}).errorText || '')));
    await p.goto(url, { waitUntil: 'networkidle' });
    await p.evaluate(() => document.fonts.ready);
    await p.waitForTimeout(1200);
    await p.screenshot({ path: `${prefix}-${n}.png` });
    await p.screenshot({ path: `${prefix}-${n}-full.png`, fullPage: true });
    const H = await p.evaluate(() => document.documentElement.scrollHeight);
    if (process.env.TILES) {
      for (let i = 0, y = 0; y < H; i++, y += h) {
        await p.screenshot({ path: `${prefix}-${n}-t${i}.png`, fullPage: true, clip: { x: 0, y, width: w, height: Math.min(h, H - y) } });
      }
    }
    const ov = await p.evaluate(() => document.documentElement.scrollWidth - innerWidth);
    const specs = (process.env.FONTS || '').split(';').map(s => s.trim()).filter(Boolean);
    const fonts = await p.evaluate(specs => specs.length
      ? specs.map(s => s + ' ' + document.fonts.check(s))
      : [...new Set([...document.fonts].filter(f => f.status !== 'unloaded').map(f => f.family.replace(/"/g, '') + ' ' + f.weight + ' ' + f.status))], specs);
    const vid = await p.evaluate(() => { const v = document.querySelector('video'); return v ? [v.readyState, v.currentSrc.split('/').pop(), v.paused] : null; });
    console.log(n, `${w}x${h}`, 'pageHeight', H, 'overflowX', ov, 'fonts', JSON.stringify(fonts), 'video', JSON.stringify(vid), errs.length ? 'ERR ' + errs.join(' | ') : 'no errors');
    await ctx.close();
  }
  await b.close();
})().catch(e => { console.error(e); process.exit(1); });
