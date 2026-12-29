import { chromium } from 'playwright-core';
import { writeFileSync, readFileSync } from 'node:fs';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
const strip = process.argv.includes('--strip'),
  video = process.argv.includes('--clip'),
  width = strip ? 576 : video ? 960 : 1280;
const browser = await chromium.launch({
  executablePath: process.env.CHROMIUM || '/usr/lib64/chromium-browser/chromium-browser',
  chromiumSandbox: true,
  args: ['--use-gl=angle', '--use-angle=swiftshader', '--disable-dev-shm-usage'],
});
try {
  const page = await browser.newPage();
  page.on('pageerror', (e) => console.error(e.message));
  await page.route('**/*', (route) => {
    const u = new URL(route.request().url());
    const path = decodeURIComponent(u.pathname.slice(1));
    if (u.host !== 'studio.local' || path.includes('..') || !path.match(/^[\w./-]+\.(js|html)$/))
      return route.abort();
    return route.fulfill({
      body: readFileSync(path),
      contentType: path.endsWith('.js') ? 'application/javascript' : 'text/html',
    });
  });
  await page.goto('http://studio.local/index.html?w=' + width);
  await page.waitForFunction(() => !!window.draw, null, { timeout: 10000 });
  async function shot(t) {
    const data = await page.evaluate((t) => {
      draw(t);
      return document.querySelector('canvas').toDataURL('image/jpeg', 0.965).split(',')[1];
    }, t);
    return Buffer.from(data, 'base64');
  }
  if (process.argv.includes('--check')) {
    await page.locator('input').fill('3.22');
    await page.waitForFunction(() => document.querySelector('output').value === '3.22 s');
    await page.locator('button').click();
    await page.waitForFunction(() => Number(document.querySelector('input').value) > 3.22);
    await page.locator('button').click();
    console.log('Scrub, play and pause passed');
  } else if (strip) {
    for (let i = 0; i <= 14; i++)
      writeFileSync('/tmp/drivearm-test' + String(i).padStart(2, '0') + '.jpg', await shot(i * 0.5));
  } else if (!video) {
    for (const [n, t] of [
      ['ordinary', 1],
      ['assembly', 3.22],
      ['complete', 6.85],
    ])
      writeFileSync('preview/' + n + '.jpg', await shot(t));
  } else {
    const ff = spawn(
      'ffmpeg',
      [
        '-v',
        'error',
        '-y',
        '-f',
        'image2pipe',
        '-framerate',
        '30',
        '-i',
        '-',
        '-c:v',
        'libx264',
        '-threads',
        '2',
        '-pix_fmt',
        'yuv420p',
        '-crf',
        '17',
        '-movflags',
        '+faststart',
        'preview/assembly.mp4',
      ],
      { stdio: ['pipe', 'inherit', 'inherit'] },
    );
    const done = once(ff, 'close');
    for (let i = 0; i < 210; i++) {
      if (!ff.stdin.write(await shot(i / 30))) await once(ff.stdin, 'drain');
      if (i % 30 === 0) console.log(i, 'of 210 frames', Date.now());
    }
    ff.stdin.end();
    if ((await done)[0]) throw Error('Encoding failed');
  }
} finally {
  await browser.close();
}
