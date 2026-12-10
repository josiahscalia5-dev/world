// usage: node shoot.js <html file> <out prefix> <dsf> [sizes...]
const { chromium } = require('playwright');
const [file, prefix, dsf = '1', ...sizes] = process.argv.slice(2);
const all = { desk: [1440, 900], laptop: [1280, 800], tablet: [834, 1112], phone: [390, 844], pane: [720, 900] };
(async () => {
  const b = await chromium.launch();
  for (const n of (sizes.length ? sizes : Object.keys(all))) {
    const [w, h] = all[n];
    const p = await b.newPage({ viewport: { width: w, height: h }, deviceScaleFactor: +dsf });
    const errs = [];
    p.on('console', m => { if (m.type() === 'error') errs.push(m.text()); });
    p.on('pageerror', e => errs.push(String(e)));
    await p.goto('file://' + file, { waitUntil: 'networkidle' });
    await p.evaluate(() => document.fonts.ready);
    await p.waitForTimeout(1200);
    await p.screenshot({ path: `${prefix}-${n}.png` });
    await p.screenshot({ path: `${prefix}-${n}-full.png`, fullPage: true });
    const ov = await p.evaluate(() => document.documentElement.scrollWidth - innerWidth);
    const font = await p.evaluate(() => document.fonts.check('500 20px Jost'));
    const vid = await p.evaluate(() => { const v = document.querySelector('video'); return v ? [v.readyState, v.currentSrc.split('/').pop(), v.paused] : null; });
    console.log(n, 'overflowX', ov, 'jost', font, 'video', JSON.stringify(vid), errs.length ? 'ERR ' + errs.join(' | ') : 'no errors');
    await p.close();
  }
  await b.close();
})();
