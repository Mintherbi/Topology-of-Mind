import { writeFile } from 'node:fs/promises';
import { chromium } from '@playwright/test';
import { preview } from 'vite';

const site = await preview({ preview: { host: '127.0.0.1', port: 0 } });
let browser;
try {
  browser = await chromium.launch({
    channel: process.env.BROWSER_CHANNEL || (process.platform === 'win32' ? 'msedge' : undefined),
    args: ['--enable-unsafe-swiftshader']
  });
  const page = await browser.newPage({ viewport: { width: 1600, height: 1040 }, reducedMotion: 'reduce' });
  await page.route('**/api/visitor/**', route => route.abort());
  await page.goto(site.resolvedUrls.local[0] + '#studio');
  await page.addStyleTag({ content: '.studio-field .studio-graph { width: 900px; height: 700px; }' });
  const areas = page.getByRole('group', { name: 'Visual area' }).getByRole('button');
  await areas.first().waitFor();
  const names = await areas.evaluateAll(rows => rows.map(row => row.getAttribute('aria-label')));
  const sheet = await page.evaluateHandle(count => {
    const canvas = document.createElement('canvas');
    canvas.width = 180;
    canvas.height = 140 * count;
    return canvas;
  }, names.length);
  for (const [index, name] of names.entries()) {
    await areas.nth(index).click();
    await page.getByRole('heading', { name, exact: true }).waitFor();
    await page.locator('.studio-graph canvas').first().evaluate(async (surface, { sheet, index }) => {
      await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
      const context = sheet.getContext('2d');
      context.imageSmoothingQuality = 'high';
      const top = index * 140;
      context.drawImage(surface, 0, top, 180, 140);
      const tile = context.getImageData(0, top, 180, 140);
      let visible = 0;
      for (let pixel = 3; pixel < tile.data.length; pixel += 4) {
        const opacity = tile.data[pixel];
        if (opacity > 8) visible++;
        tile.data[pixel] = Math.min(255, Math.round(opacity / 14) * 17);
      }
      if (visible < 1000) throw new Error(`Missing glass in tile ${index}`);
      context.putImageData(tile, 0, top);
    }, { sheet, index });
  }
  const encoded = await sheet.evaluate(canvas => canvas.toDataURL('image/webp', .84));
  const pixels = Buffer.from(encoded.split(',')[1], 'base64');
  await writeFile(new URL('../img/studio-drops.webp', import.meta.url), pixels);
  console.log(`${names.join(', ')}: ${pixels.length} bytes`);
} finally {
  await browser?.close();
  await site.close();
}