// Full-page captures at 1440 wide. Concept B's dock is fixed to the screen, so for a whole-page picture it is
// placed at the foot of the page (where it would sit once you scroll to the end) instead of mid-page.
const { chromium } = require('playwright');
(async () => {
  const [, , html, out, docked] = process.argv;
  const b = await chromium.launch();
  const p = await b.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });
  await p.goto('file://' + html);
  await p.evaluate(() => document.fonts.ready);
  await p.waitForTimeout(800);
  if (docked === 'dock') await p.addStyleTag({ content: 'body{position:relative}.scrim{display:none}.dock,.concept-tag{position:absolute!important}' });
  await p.screenshot({ path: out, fullPage: true });
  await b.close();
})();
