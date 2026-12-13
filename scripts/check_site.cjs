'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {chromium} = require('playwright-core');

const site = fs.realpathSync(path.join(__dirname, '..', 'site'));
const origin = 'https://poseguard.test';
const measurements = require('../docs/measurements/cpu-4.json');

async function check() {
  const browser = await chromium.launch({executablePath: process.env.CHROME_PATH, headless: true});
  try {
    const page = await browser.newPage({viewport: {width: 1440, height: 900}, reducedMotion: 'reduce'});
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.route('**/*', route => {
      const url = new URL(route.request().url());
      const file = path.join(site, url.pathname === '/' ? 'index.html' : url.pathname);
      const local = url.origin === origin && fs.existsSync(file) && fs.realpathSync(file).startsWith(site + path.sep);
      if (!local || !fs.statSync(file).isFile()) {
        errors.push(url.href);
        return route.abort();
      }
      return route.fulfill({path: file});
    });
    await page.goto(origin);
    await page.evaluate(async () => {
      const icon = new Image();
      icon.src = document.querySelector('link[rel="icon"]').href;
      await Promise.all([document.fonts.ready, icon.decode(), ...[...document.images].map(img => img.decode())]);
    });
    assert.deepEqual(errors, []);
    assert.ok(await page.evaluate(() => document.styleSheets.length));
    const fonts = await page.evaluate(() => [...document.fonts].filter(font => font.status === 'loaded').length);
    assert.ok(fonts >= 3, 'Expected the heading, body and monospace fonts to load');

    const slider = page.locator('#position');
    const score = page.locator('#score');
    await slider.press('Home');
    assert.equal(await slider.inputValue(), '0');
    assert.doesNotMatch(await score.innerText(), /%/);
    // The five complete windows end on samples 30, 40, 50, 60 and 70.
    const scores = ['81.7%', '81.2%', '87.6%', '85.8%', '80.8%'];
    for (let sample = 2; sample <= 70; sample++) {
      await page.keyboard.press('ArrowRight');
      if (sample === 29) assert.doesNotMatch(await score.innerText(), /%/);
      if (sample >= 30 && sample % 10 === 0) assert.equal(await score.innerText(), scores[sample / 10 - 3]);
    }
    await slider.press('End');
    assert.equal(await slider.inputValue(), '75');
    assert.equal(await score.innerText(), scores.at(-1));

    const trail = page.locator('#trail');
    const poses = page.locator('#plot > g');
    const count = await poses.count();
    assert.ok(count > 1);
    await trail.click();
    assert.equal(await trail.getAttribute('aria-pressed'), 'false');
    assert.equal(await poses.count(), 1);
    assert.ok(await page.locator('#plot .now').isVisible());
    await trail.click();
    assert.equal(await trail.getAttribute('aria-pressed'), 'true');
    assert.equal(await poses.count(), count);

    const clients = page.locator('[data-workers="4"]');
    await clients.click();
    assert.equal(await clients.getAttribute('aria-pressed'), 'true');
    assert.equal(await page.locator('[data-workers="1"]').getAttribute('aria-pressed'), 'false');
    const p95 = await page.locator('#numbers tr td:nth-of-type(2)').allTextContents();
    const expected = measurements.results.filter(r => r.batch_size === 1).map(r => r.p95_ms.toFixed(3));
    assert.deepEqual(p95, expected);

    for (const width of [1440, 810, 390, 320]) {
      await page.setViewportSize({width, height: 900});
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width);
    }
    assert.deepEqual(errors, []);
    console.log('Site assets, replay controls, benchmark and responsive layout passed.');
  } finally {
    await browser.close();
  }
}

check().catch(error => { console.error(error); process.exitCode = 1; });
