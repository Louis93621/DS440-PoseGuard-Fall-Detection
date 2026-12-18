'use strict';

// Runs against the disposable local demo. Intercept review writes to leave events intact.
const assert = require('node:assert/strict');
const {chromium} = require('playwright-core');

// Control the order of frames to cover a replay boundary and a stalled model
// without delaying the live smoke test or posting to the backend.
async function checkTimeline(browser, endpoint, errors) {
  const page = await browser.newPage();
  page.on('pageerror', error => errors.push(error.message));
  const start = Date.now();
  const pose = {camera_id: 'test', replay_id: 0};
  const result = i => ({...pose, ts_ms: start + i, window_index: i, fall_probability: .25});
  const snapshot = {
    started_at: start, latest_pose: pose, last_pose_received_at_ms: start,
    inference_worker: {runtime: 'onnxruntime', last_model_ms: 2},
    event_manager: {current_event: {peak_probability: .6}},
  };
  let socket;
  let failEvents = false;
  const events = [{event_id: 'original', ack_status: 'PENDING'}];
  await page.route('**/api/v1/**', route => route.request().url().endsWith('/status') ?
    route.fulfill({json: snapshot}) : failEvents ? route.fulfill({status: 503, json: {}}) : route.fulfill({json: {items: events}}));
  await page.routeWebSocket('**/ws/status', ws => {
    socket = ws;
    ws.send(JSON.stringify({type: 'hello', data: snapshot, ts_ms: start}));
  });
  await page.goto(endpoint + '/reviewer/');
  await page.getByText('Connected', {exact: true}).waitFor();
  // A pending confirmed fall lights the alarm tile, which says in words what is waiting.
  await page.locator('#alarmTile[data-lit="alarm"]').filter({hasText: 'Pending review'}).waitFor();
  const send = (type, data, offset) => socket.send(JSON.stringify({type, data, ts_ms: start + offset}));
  const chart = page.locator('#probabilityCanvas');
  const tip = page.locator('#chartTip');
  const limit = page.locator('#historyLimit');
  assert.equal(await limit.inputValue(), '80');
  await limit.selectOption('10');
  for (let i = 1; i <= 11; i++) send('inference_result', result(i), i);
  await page.getByText('Window 11', {exact: true}).waitFor();
  assert.equal(await page.locator('#historyLabel').innerText(), '10 windows');
  await chart.press('ArrowLeft');
  send('inference_result', result(12), 12);
  await page.getByText('Window 12', {exact: true}).waitFor();
  assert.equal(await tip.innerText(), 'Window 10 · 25.0%');
  assert.equal(await page.locator('#chartSelection').textContent(), await tip.innerText());
  await chart.press('Escape');
  assert.ok(await tip.isHidden());
  await limit.selectOption('30');
  assert.equal(await page.locator('#historyLabel').innerText(), '12 windows');
  await limit.selectOption('10');
  await chart.press('Home');
  assert.equal(await tip.innerText(), 'Window 3 · 25.0%');
  send('pose_frame', {...pose, replay_id: 1}, 13);
  await page.locator('#chartEmpty').waitFor({state: 'visible'});
  assert.ok(await tip.isHidden());
  assert.equal(await page.locator('#probabilityValue').textContent(), '—');
  send('inference_result', {...result(14), replay_id: 1}, 14);
  await page.getByText('1 window', {exact: true}).waitFor();
  send('heartbeat', {...snapshot, latest_pose: {...pose, replay_id: 1},
    last_pose_received_at_ms: start + 12000, latest_inference: {...result(14), replay_id: 1},
    last_inference_received_at_ms: start + 14}, 12000);
  await page.getByText('No recent predictions', {exact: true}).waitFor();
  for (const id of ['probabilityValue', 'eventPeakValue', 'modelLatency']) {
    assert.equal(await page.locator('#' + id).textContent(), '—');
  }

  // An automatic refresh can replace the opener while the dialog is open.
  const original = page.getByRole('button', {name: 'original', exact: true});
  await original.focus();
  events.unshift({event_id: 'second', ack_status: 'PENDING'});
  send('fall_event', {event: events[0]}, 12001);
  await page.getByRole('link', {name: /2 pending among 2 recent/}).waitFor();
  assert.ok(await original.evaluate(el => el === document.activeElement));
  await page.keyboard.press('Enter');
  await page.getByRole('dialog').waitFor();
  events.unshift({event_id: 'third', ack_status: 'PENDING'});
  send('fall_event', {event: events[0]}, 12002);
  await page.locator('tr[data-event-id="third"]').waitFor();
  await page.keyboard.press('Escape');
  await page.waitForFunction(() => document.activeElement.matches('tr[data-event-id="original"] .event-link'));

  // A failed refresh shows a fault with its own retry beside the table and keeps the loaded list.
  failEvents = true;
  await page.locator('#refreshEventsBtn').click();
  await page.locator('#eventsError').waitFor();
  assert.equal(await page.locator('tr[data-event-id="original"]').count(), 1);
  failEvents = false;
  await page.locator('#retryEvents').click();
  await page.locator('#eventsError').waitFor({state: 'hidden'});
  await page.close();
}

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
    assert.equal(await page.locator('html').getAttribute('data-theme'), 'dark');
    const loadedFonts = await page.evaluate(async () => {
      await document.fonts.ready;
      return [...document.fonts].filter(font => font.status === 'loaded').length;
    });
    assert.ok(loadedFonts >= 3, 'Expected the reviewer to serve and load its fonts');
    await page.locator('#trailButton').click();
    assert.equal(await page.locator('#trailButton').getAttribute('aria-pressed'), 'false');
    await page.locator('#focusButton').click();
    assert.equal(await page.locator('#viewMode').textContent(), 'Full frame');
    await page.locator('#themeButton').click();
    assert.equal(await page.locator('html').getAttribute('data-theme'), 'light');
    await page.locator('#themeButton').click();
    for (const width of [1360, 960, 390, 320]) {
      await page.setViewportSize({width, height: 860});
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width);
      assert.ok(await page.locator('#connectionBadge').evaluate(el => parseFloat(getComputedStyle(el).fontSize) > 0));
    }
    await page.locator('#pendingOnly').check();
    // Rows never acknowledge directly: every decision goes through the evidence dialog.
    assert.equal(await page.locator('#eventsTableBody button').filter({hasText: /Acknowledg/}).count(), 0);
    await page.locator('.event-link').first().press('Enter');
    const dialog = page.getByRole('dialog');
    assert.ok((await dialog.innerText()).includes(model.model_sha256));
    await page.keyboard.press('Escape');
    await page.waitForFunction(() => document.activeElement.matches('.event-link'));
    await page.keyboard.press('Enter');
    await page.locator('#confirmEvent').click();
    await page.getByText(/Acknowledgment failed/).waitFor();
    await page.locator('#confirmEvent').click();
    await dialog.waitFor({state: 'hidden'});
    await page.locator('#eventFeedback').filter({hasText: 'Acknowledged'}).waitFor();
    await page.locator('#refreshEventsBtn').click();
    // Clicking an event ID also opens the evidence and writes nothing.
    await page.locator('.event-link').first().click();
    await dialog.waitFor();
    assert.equal(writes, 2);
    await page.keyboard.press('Escape');
    await dialog.waitFor({state: 'hidden'});
    await page.locator('tr[data-pending] .row-action').first().click();
    await dialog.waitFor();
    assert.equal(writes, 2);
    await page.locator('#dismissEvent').click();
    assert.equal(writes, 2);
    await page.locator('#dismissEvent').click();
    await dialog.waitFor({state: 'hidden'});
    assert.equal(writes, 3);
    await checkTimeline(browser, endpoint, errors);
    assert.deepEqual(errors, []);
    console.log('Reviewer passed on desktop and mobile with simulated review writes.');
  } finally {
    await browser.close();
  }
}

check().catch(error => { console.error(error); process.exitCode = 1; });
