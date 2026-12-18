'use strict';

// Regenerates docs/analysis.png from the Analysis console with the included bed sequence.
// Start the console from the repository root after training the sample model:
//   python -m streamlit run poseguard_product/app.py --server.address 127.0.0.1 --server.headless true
// then run: CHROME_PATH=/path/to/chrome node scripts/capture_analysis.cjs [output.png]
const path = require('node:path');
const {chromium} = require('playwright-core');

const port = Number(process.env.CONSOLE_PORT || 8501);
const output = path.resolve(process.argv[2] || path.join(__dirname, '..', 'docs', 'analysis.png'));

async function capture() {
  const browser = await chromium.launch({executablePath: process.env.CHROME_PATH, headless: true});
  try {
    const page = await browser.newPage({
      viewport: {width: 1360, height: 878}, colorScheme: 'dark', locale: 'en-US', reducedMotion: 'reduce',
    });
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.goto('http://127.0.0.1:' + port + '/');
    await page.getByRole('button', {name: 'Run analysis'}).waitFor({timeout: 60000});
    await page.evaluate(() => document.fonts.ready);
    // The default selection is the included bed sequence (Fall / Bed / B_D_0001).
    await page.getByRole('button', {name: 'Run analysis'}).click();
    await page.getByText('Analysis results').waitFor({timeout: 60000});
    // The Overview tab: the probability chart with its threshold and alert window, and the decision in words.
    await page.locator('.js-plotly-plot').first().waitFor();
    // Move the pointer off the button so the image shows controls at rest, not hovered.
    await page.mouse.move(4, 870);
    await page.waitForTimeout(1200);
    if (errors.length) throw new Error('Page errors: ' + errors.join(', '));
    await page.screenshot({path: output});
    console.log('Wrote ' + path.relative(process.cwd(), output));
  } finally {
    await browser.close();
  }
}

capture().catch(error => { console.error(error); process.exitCode = 1; });
