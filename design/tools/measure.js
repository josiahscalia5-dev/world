const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch();
  for (const [w, h] of [[1440, 900], [1280, 800], [1180, 820], [1024, 768]]) {
    const p = await b.newPage({ viewport: { width: w, height: h } });
    await p.goto('file://' + process.argv[2]);
    await p.evaluate(() => document.fonts.ready);
    const r = await p.evaluate(() => {
      const h2 = document.querySelector('.feature h2'), orb = document.querySelector('.feature .orb-lg');
      const a = h2.getBoundingClientRect(), o = orb.getBoundingClientRect();
      const lh = parseFloat(getComputedStyle(h2).lineHeight) || parseFloat(getComputedStyle(h2).fontSize) * 1.06;
      return { lines: Math.round(a.height / lh), h2Right: Math.round(a.right), orbLeft: Math.round(o.left), font: getComputedStyle(h2).fontSize };
    });
    console.log(w, JSON.stringify(r));
    await p.close();
  }
  await b.close();
})();
