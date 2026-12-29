import { chromium } from 'playwright-core';
import { pathToFileURL } from 'node:url';
const browser = await chromium.launch({
  executablePath: process.env.CHROMIUM || '/usr/lib64/chromium-browser/chromium-browser',
  chromiumSandbox: true
});
try {
  const page = await browser.newPage();
  await page.goto(pathToFileURL('watch.html').href);
  await page.locator('video').click();
  await page.waitForFunction(() => document.querySelector('video').currentTime > 1, null, {timeout:6000});
  const test = await page.locator('video').evaluate(v => ({
    source:v.currentSrc.split('/').pop(), duration:v.duration,
    audioBytes:v.webkitAudioDecodedByteCount, muted:v.muted, volume:v.volume
  }));
  console.log(test);
  if(test.muted || test.volume===0 || !test.audioBytes) throw Error('No decoded audio');
} finally { await browser.close() }
