'use strict';

// Regenerates docs/reviewer.png from the Reviewer console of a running local demo during a real replay.
// Start the replay command in the README with a fresh --events-db (a new file), so the first pass of the clip gives one
// pending event, then run while it plays:
// CHROME_PATH=/path/to/chrome node scripts/capture_reviewer.cjs [output.png]
// The capture waits for the event state Confirmed and refuses to run when more than two events are pending.
// Nothing is written to the backend: the page only reads status, events and the WebSocket stream.
const fs = require('node:fs');
const path = require('node:path');
const {chromium} = require('playwright-core');

const port = Number(process.env.POSEGUARD_PORT || 8010);
const endpoint = 'http://127.0.0.1:' + port;
const output = path.resolve(process.argv[2] || path.join(__dirname, '..', 'docs', 'reviewer.png'));

async function capture() {
  const browser = await chromium.launch({executablePath: process.env.CHROME_PATH, headless: true});
  try {
    // Motion allowed, so the trail shows earlier poses; the load sequence ends well before the capture.
    const page = await browser.newPage({
      viewport: {width: 1360, height: 1214}, colorScheme: 'dark', locale: 'en-US', reducedMotion: 'no-preference',
    });
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.route('**/api/v1/events/*/*', route => route.request().method() === 'POST' ? route.abort() : route.continue());
    await page.goto(endpoint + '/reviewer/');
    await page.evaluate(() => document.fonts.ready);
    await page.waitForFunction(() => document.getElementById('modelVersion').textContent !== '—', null, {timeout: 30000});
    // A confirmed event waiting for review, and a live score at or above the threshold with several windows drawn.
    await page.locator('#alarmTile[data-lit="alarm"]').waitFor({timeout: 120000});
    const pending = Number(await page.locator('#pendingCount').textContent());
    if (!(pending <= 2)) throw new Error(pending + ' events are pending: start the replay with a fresh --events-db');
    const confirmed = () => {
      const windows = parseInt(document.getElementById('historyLabel').textContent, 10);
      const score = parseFloat(document.getElementById('probabilityValue').textContent);
      return windows >= 4 && score >= 50 && document.getElementById('eventStateBadge').textContent.trim() === 'Confirmed' &&
        Number(document.getElementById('pendingCount').textContent) <= 2;
    };
    const ready = () => page.evaluate(`(${confirmed})() && !document.getElementById('canvasEmpty').checkVisibility()`);
    // The replay loops, so keep a frame only if the state still holds once it has been taken.
    for (let attempt = 0; ; attempt++) {
      if (attempt === 20) throw new Error('No stable replay state with a confirmed event');
      if (Number(await page.locator('#pendingCount').textContent()) > 2) throw new Error('More than two events are pending');
      await page.waitForFunction(confirmed, null, {timeout: 120000, polling: 100});
      await page.waitForTimeout(150);
      if (!await ready()) continue;
      const image = await page.screenshot();
      if (!await ready()) continue;
      fs.writeFileSync(output, image);
      break;
    }
    if (errors.length) throw new Error('Page errors: ' + errors.join(', '));
    console.log('Wrote ' + path.relative(process.cwd(), output));
  } finally {
    await browser.close();
  }
}

capture().catch(error => { console.error(error); process.exitCode = 1; });
