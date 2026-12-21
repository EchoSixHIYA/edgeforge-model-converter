// Read-only visual smoke test. Supply EDGEFORGE_UI_URL for an existing workbench.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { chromium } = require('playwright');

const output = process.env.EDGEFORGE_UI_OUTPUT || path.join(os.tmpdir(), 'edgeforge-layout');
const baseURL = process.env.EDGEFORGE_UI_URL || 'http://127.0.0.1:5127';
fs.mkdirSync(output, {recursive: true});

(async () => {
  const browser = await chromium.launch({executablePath: process.env.CHROMIUM_PATH || undefined});
  try {
    const page = await browser.newPage();
    page.setDefaultTimeout(10000);
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.goto(baseURL, {waitUntil: 'networkidle', timeout: 45000});
    const sizes = [[1440, 900], [1280, 720], [820, 1024], [390, 844], [320, 680]];
    async function capture(name, width) {
      await page.mouse.move(0, 0);
      await page.evaluate(() => window.scrollTo(0, 0));
      await page.screenshot({path: path.join(output, `${name}-${width}.png`), animations: 'disabled'});
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth), 0, `${name} at ${width}`);
    }
    await page.selectOption('#architecture', 'mobilenet');
    assert.match(await page.locator('#inputShape').innerText(), /224, 224/);
    for (const [width, height] of sizes) {
      await page.setViewportSize({width, height});
      const metrics = await page.evaluate(() => ({
        submitBottom: Math.ceil(document.querySelector('#submitButton').getBoundingClientRect().bottom),
        jobsTop: Math.round(document.querySelector('#jobs').getBoundingClientRect().top),
        overflow: document.documentElement.scrollWidth - innerWidth,
        navVisible: document.querySelector('nav').offsetHeight > 0,
      }));
      console.log(width, metrics);
      await capture('cv', width);
      assert.equal(metrics.overflow, 0);
      assert.ok(metrics.navVisible);
      if (width >= 390) assert.ok(metrics.submitBottom <= height);
    }
    await page.selectOption('#architecture', 'yolov8');
    assert.equal(await page.inputValue('#inputWidth'), '640');
    await page.selectOption('#platform', 'rk3588');
    await page.fill('#inputWidth', '1920');
    await page.fill('#inputHeight', '1088');
    for (const [width, height] of sizes) {
      await page.setViewportSize({width, height});
      for (const name of ['jobs', 'catalog', 'delivery', 'converter']) {
        await page.locator(`nav a[href="#${name}"]`).click();
        await page.waitForSelector(`nav a[href="#${name}"][aria-current="page"]`);
        assert.ok(await page.isVisible('#' + name));
        assert.equal(await page.evaluate(() => window.scrollY), 0);
        await capture(name, width);
      }
      assert.equal(await page.inputValue('#platform'), 'rk3588');
      assert.equal(await page.inputValue('#inputWidth'), '1920');
      assert.match(await page.locator('#inputShape').innerText(), /1088, 1920/);
    }
    await page.selectOption('#vendor', 'sophon');
    await page.selectOption('#platform', 'bm1684');
    assert.equal(await page.inputValue('#precision'), 'f32');
    await page.fill('#inputWidth', '1920');
    await page.fill('#inputHeight', '1088');
    await page.locator('#inputHeight').blur();
    await page.setViewportSize({width: 1440, height: 900});
    await capture('sophon', 1440);
    await page.selectOption('#platform', 'bm1684x');
    await page.selectOption('#architecture', 'cosmos_reason2_2b');
    for (const [width, height] of sizes) {
      await page.setViewportSize({width, height});
      await capture('cosmos', width);
    }
    assert.deepEqual(errors, []);
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
