'use strict';

// Regenerates docs/project-page.png from site/ with the same offline routing as check_site.cjs.
// Usage: CHROME_PATH=/path/to/chrome node scripts/capture_site.cjs [output.png]
const fs = require('node:fs');
const path = require('node:path');
const {chromium} = require('playwright-core');

const site = fs.realpathSync(path.join(__dirname, '..', 'site'));
const origin = 'https://poseguard.test';
const output = path.resolve(process.argv[2] || path.join(__dirname, '..', 'docs', 'project-page.png'));
// Sample 51 shows the third scored window, the first point where three consecutive windows are at or above 0.50.
const shownSample = 51;

async function capture() {
  const browser = await chromium.launch({executablePath: process.env.CHROME_PATH, headless: true});
  try {
    const page = await browser.newPage({viewport: {width: 1440, height: 820}, reducedMotion: 'reduce'});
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
    await page.evaluate(() => document.fonts.ready);
    const slider = page.locator('#position');
    await slider.press('Home');
    for (let sample = 1; sample < shownSample; sample++) await slider.press('ArrowRight');
    await page.evaluate(() => document.activeElement.blur());
    if (errors.length) throw new Error('Unexpected requests or errors: ' + errors.join(', '));
    await page.screenshot({path: output});
    console.log('Wrote ' + path.relative(process.cwd(), output));
  } finally {
    await browser.close();
  }
}

capture().catch(error => { console.error(error); process.exitCode = 1; });
