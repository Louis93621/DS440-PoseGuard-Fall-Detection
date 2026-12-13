'use strict';

// Runs against the disposable local demo. Intercept review writes to leave events intact.
const assert = require('node:assert/strict');
const {chromium} = require('playwright-core');

async function check() {
  const port = Number(process.env.POSEGUARD_PORT || 8010);
  const browser = await chromium.launch({executablePath: process.env.CHROME_PATH, headless: true});
  try {
    const page = await browser.newPage({viewport: {width: 1360, height: 900}, colorScheme: 'light'});
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    const endpoint = 'http://127.0.0.1:' + port;
    const model = await (await page.request.get(endpoint + '/api/v1/model')).json();
    assert.equal(model.model_version, 'demo-v1');
    let writes = 0;
    await page.route('**/api/v1/events/*/*', async route => {
      if (route.request().method() !== 'POST') return route.continue();
      writes++;
      if (writes === 1) return route.fulfill({status: 503, json: {}});
      const parts = route.request().url().split('/');
      const ack_status = parts.at(-1) === 'ack' ? 'ACKNOWLEDGED' : 'DISMISSED';
      return route.fulfill({json: {event_id: decodeURIComponent(parts.at(-2)), ack_status}});
    });
    await page.goto(endpoint + '/reviewer/');
    await page.waitForFunction(() => document.getElementById('modelVersion').textContent === 'demo-v1');
    await page.locator('#canvasEmpty').waitFor({state: 'hidden'});
    await page.locator('#chartEmpty').waitFor({state: 'hidden'});
    await page.locator('#probabilityCanvas').press('ArrowLeft');
    await page.locator('#chartTip').waitFor({state: 'visible'});
    await page.locator('#focusButton').click();
    assert.equal(await page.locator('#viewMode').textContent(), 'Full frame');
    await page.locator('#themeButton').click();
    assert.equal(await page.locator('html').getAttribute('data-theme'), 'dark');
    for (const width of [1360, 960, 390, 320]) {
      await page.setViewportSize({width, height: 860});
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width);
    }
    await page.locator('#pendingOnly').check();
    await page.locator('.event-link').first().click();
    const dialog = page.getByRole('dialog');
    assert.ok((await dialog.innerText()).includes(model.model_sha256));
    await page.locator('#confirmEvent').click();
    await page.getByText(/Acknowledgment failed/).waitFor();
    await page.locator('#confirmEvent').click();
    await dialog.waitFor({state: 'hidden'});
    await page.locator('#eventFeedback').filter({hasText: 'Acknowledged'}).waitFor();
    await page.locator('#refreshEventsBtn').click();
    await page.locator('.event-link').first().click();
    await page.locator('#dismissEvent').click();
    assert.equal(writes, 2);
    await page.locator('#dismissEvent').click();
    await dialog.waitFor({state: 'hidden'});
    assert.equal(writes, 3);
    assert.deepEqual(errors, []);
    console.log('Reviewer passed on desktop and mobile with simulated review writes.');
  } finally {
    await browser.close();
  }
}

check().catch(error => { console.error(error); process.exitCode = 1; });
