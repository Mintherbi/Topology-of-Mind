import { readFile } from 'node:fs/promises';
import { expect, test } from '@playwright/test';
import { createServer, preview } from 'vite';

const assetRoot = new URL('../public/visp-visitor-v1/', import.meta.url);
const atlas = JSON.parse(await readFile(new URL('manifest.json', assetRoot), 'utf8'));
const studyRoot = new URL('../public/photo-response-v1/', import.meta.url);
const data = JSON.parse(await readFile(new URL('manifest.json', studyRoot), 'utf8'));
let site, development;

test.use({ launchOptions: {
  channel: process.env.BROWSER_CHANNEL || (process.platform === 'win32' ? 'msedge' : undefined),
  args: ['--enable-unsafe-swiftshader']
} });

test.beforeAll(async () => {
  development = await createServer({ mode: 'jetson', server: { host: '127.0.0.1', port: 5198, hmr: false } });
  await development.listen();
  expect(development.config.env.DEV).toBe(true);
  site = await preview({ base: '/Topology-of-Mind/', preview: { host: '127.0.0.1', port: 4180 } });
});

test.afterAll(async () => {
  await development?.close();
  await site?.close();
});

async function midpoint(page) {
  await page.getByRole('slider', { name: 'Position along response path' }).evaluate(slider => {
    const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
    setter.call(slider, '5000');
    slider.dispatchEvent(new Event('input', { bubbles: true }));
  });
  await expect(page.getByText('Nearest #096')).toBeVisible();
}

for (const [width, height] of [[1440, 900], [390, 844], [320, 640]]) {
  test(`static Studio at ${width}px with no model`, async ({ browser }, info) => {
    const page = await browser.newPage({ viewport: { width, height }, hasTouch: width < 500 });
    const calls = [], errors = [];
    page.on('pageerror', error => errors.push(error.message));
    page.on('request', request => {
      if (/\/api\/|\/data\/site_manifest/.test(request.url()) || request.method() === 'POST') calls.push(request.url());
    });
    await page.goto(site.resolvedUrls.local[0] + '#studio');
    await expect(page.getByText('Precomputed #061')).toBeVisible();
    await expect(page.getByText('Static atlas')).toBeVisible();
    await page.evaluate(() => document.fonts.ready);
    const layout = await page.evaluate(() => {
      const tabs = [...document.querySelectorAll('.tab-button span')].filter(tab => tab.offsetWidth);
      const rects = tabs.map(tab => tab.getBoundingClientRect());
      return [document.documentElement.scrollWidth, document.documentElement.scrollHeight,
        rects.some((rect, index) => index && rect.left < rects[index - 1].right)];
    });
    expect(layout).toEqual([width, height, false]);
    const pixels = await page.locator('.studio-graph canvas').first().evaluate(async volume => {
      const read = () => new Promise(resolve => requestAnimationFrame(() => {
        const frame = document.createElement('canvas');
        const context = frame.getContext('2d');
        context.drawImage(volume, 0, 0, 160, 100);
        resolve(context.getImageData(0, 0, 160, 100).data);
      }));
      const first = await read(), second = await read();
      return [first.filter((value, index) => index % 4 === 3 && value > 0).length,
        first.filter((value, index) => value !== second[index]).length];
    });
    expect(pixels[0]).toBeGreaterThan(1000);
    expect(pixels[1]).toBeGreaterThan(100);
    await page.screenshot({ path: info.outputPath('studio.png') });
    const graph = page.getByRole('slider', { name: 'Target photo state' });
    const bounds = await graph.boundingBox();
    const left = bounds.x + bounds.width * .4, top = bounds.y + bounds.height * .45;
    if (width < 500) await page.touchscreen.tap(left, top);
    else await page.mouse.click(left, top);
    await expect(graph).not.toHaveAttribute('aria-valuenow', '61');
    await page.getByTitle('Reset studio').click();
    await expect(page.locator('.studio-stop')).toHaveText(['002', '067', '096', '030', '061']);
    await midpoint(page);
    await expect(page.getByText('Render position')).toHaveCount(0);
    await page.getByTitle('Compare with reference').click();
    await page.getByRole('slider', { name: 'Comparison split' }).press('ArrowRight');
    await expect(page.getByRole('slider', { name: 'Comparison split' })).toHaveValue('51');
    await page.getByRole('button', { name: /Film/ }).click();
    const film = page.locator('.studio-film img');
    await film.evaluate(image => image.decode());
    expect(await film.evaluate(image => image.naturalWidth)).toBe(256);
    await page.getByTitle('Close film').click();
    await page.getByTitle('Play response path').click();
    await expect(page.getByRole('slider', { name: 'Position along response path' })).not.toHaveValue('5000');
    await page.getByTitle('Pause response path').click();
    expect(calls).toEqual([]);
    expect(errors).toEqual([]);
    await page.close();
  });
}

test('home, Studio and photo decoding retain independent routes', async ({ page }) => {
  const assets = [];
  page.on('request', request => { if (request.url().includes('/visp-visitor-v1/')) assets.push(request.url()); });
  await page.goto(site.resolvedUrls.local[0]);
  const launch = page.getByRole('link', { name: 'Open Studio' });
  await expect(launch).toBeVisible();
  expect(assets).toEqual([]);
  await launch.click();
  await expect(page.getByText('Precomputed #061')).toBeVisible();
  await page.getByRole('navigation').getByRole('button', { name: 'DECODING' }).click();
  await expect(page.getByRole('region', { name: 'Photo decoding' })).toBeVisible();
  await expect(page.locator('.studio-page')).toHaveCount(0);
  await page.goBack();
  await expect(page.getByText('Precomputed #061')).toBeVisible();
  await page.goBack();
  await expect(launch).toBeVisible();
});

for (const width of [1440, 390, 320]) {
  test(`photo study at ${width}px with no private inputs or inference`, async ({ page }, info) => {
    const calls = [], errors = [];
    page.on('pageerror', error => errors.push(error.message));
    page.on('request', request => {
      if (/\/api\/|\/data\/site_manifest/.test(request.url()) || request.method() === 'POST') calls.push(request.url());
    });
    await page.setViewportSize({ width, height: width === 320 ? 640 : 900 });
    await page.goto(site.resolvedUrls.local[0] + '#encoding');
    await expect(page.locator('button.photo-rate')).toHaveCount(14);
    await expect(page.locator('button.photo-rate').first()).toContainText('10.07');
    await expect(page.locator('button.photo-rate').first()).toContainText('9.88');
    await expect(page.locator('input[type=file],video')).toHaveCount(0);
    await expect(page.locator('.photo-pcs strong').first()).toHaveText('-0.279');
    await page.screenshot({ path: info.outputPath('encoding.png'), fullPage: true });
    await page.getByLabel('Brain region').selectOption('CA1');
    await expect(page.locator('.photo-scatter circle')).toHaveCount(119);
    await page.getByRole('link', { name: 'Decode' }).click();
    await expect(page.getByRole('button', { name: 'Synthesis' })).toBeDisabled();
    await expect(page.getByRole('button', { name: 'Local edit' })).toHaveCount(0);
    await expect(page.locator('.photo-frame img')).toHaveAttribute('src', /held_out_002\.png$/);
    await expect(page.getByText('104 / 118')).toBeVisible();
    await page.getByRole('button', { name: 'Next scene' }).click();
    await page.getByLabel('Brain region').selectOption('VISp');
    await page.getByRole('link', { name: 'Encoding', exact: true }).click();
    await expect(page.getByLabel('Scene', { exact: true })).toHaveValue('3');
    await page.getByRole('button', { name: 'Previous scene' }).click();
    await page.getByRole('link', { name: 'Decode' }).click();
    await page.getByRole('button', { name: 'Synthesis' }).click();
    await expect(page.locator('.photo-pcs strong').first()).toHaveText('-0.519');
    await expect(page.locator('.photo-frame img')).toHaveAttribute('alt', 'Precomputed VISp / #002');
    await page.locator('.photo-frame img').evaluate(image => image.decode());
    expect(await page.locator('.photo-frame img').evaluate(image => image.naturalWidth)).toBe(32);
    await page.screenshot({ path: info.outputPath('decoding.png'), fullPage: true });
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(width);
    await page.getByRole('button', { name: 'Open in Studio' }).click();
    await expect(page.getByText('Precomputed #002')).toBeVisible();
    expect(calls).toEqual([]);
    expect(errors).toEqual([]);
  });
}

test('all six regional controls use their own sheet, measured graph and weighted path', async ({ page }) => {
  const calls = [], images = new Set();
  page.on('request', request => {
    if (request.url().includes('/api/') || request.method() === 'POST') calls.push(request.url());
  });
  await page.goto(site.resolvedUrls.local[0] + '#studio');
  const areas = page.getByRole('group', { name: 'Visual area' });
  await expect(areas.getByRole('button')).toHaveCount(6);
  for (const region of data.graphRegions) {
    const dir = region === 'VISp' ? assetRoot : new URL(`${region}/`, studyRoot);
    const manifest = JSON.parse(await readFile(new URL('manifest.json', dir), 'utf8'));
    expect(manifest.region).toBe(region);
    expect(manifest.atlasId).toBe(data.atlasId);
    expect(manifest.edges).toEqual(data.graphs[region].edges);
    await areas.getByRole('button', { name: region, exact: true }).click();
    await expect(areas.getByRole('button', { name: region, exact: true })).toHaveAttribute('aria-pressed', 'true');
    await expect(page.locator('.studio-stop')).toHaveText(manifest.nodes[61].route.ids.map(id => String(id).padStart(3, '0')));
    await expect(page.locator('.studio-legend')).toContainText(`${manifest.edges.length} edges`);
    const image = await page.getByRole('img', { name: 'Selected synthetic image' }).evaluate(canvas => canvas.toDataURL());
    images.add(image);
    if (region !== 'VISp') await expect(page.getByRole('button', { name: /Film/ })).toHaveCount(0);
  }
  expect(images.size).toEqual(6);
  await page.getByTitle('Next target').click();
  await areas.getByRole('button', { name: 'VISam', exact: true }).click();
  await page.getByRole('button', { name: 'Response #062' }).click();
  await expect(page.getByLabel('Brain region')).toHaveValue('VISam');
  await expect(page.getByLabel('Scene', { exact: true })).toHaveValue('62');
  await page.getByLabel('Brain region').selectOption('VISpm');
  await page.getByRole('navigation').getByRole('button', { name: 'STUDIO' }).click();
  await expect(areas.getByRole('button', { name: 'VISpm' })).toHaveAttribute('aria-pressed', 'true');
  await expect(page.getByText('Precomputed #062')).toBeVisible();
  expect(calls).toEqual([]);
});

test('invalid calibration refuses mixed charts and unrelated visitor results', async ({ page }) => {
  await page.route('**/photo-response-v1/manifest.json', route => {
    const invalid = structuredClone(data);
    invalid.graphs.VISam.nodes[0].pcs[1] += 1;
    return route.fulfill({ json: invalid });
  });
  await page.goto(site.resolvedUrls.local[0] + '#encoding');
  await expect(page.getByText('Photo data unavailable')).toBeVisible();
  await page.unroute('**/photo-response-v1/manifest.json');
  await page.getByRole('button', { name: 'Retry' }).click();
  await expect(page.getByLabel('Brain region')).toHaveValue('VISp');
  await page.route('**/photo-response-v1/VISam/manifest.json', route => route.fulfill({ json: atlas }));
  await page.getByRole('navigation').getByRole('button', { name: 'STUDIO' }).click();
  await page.getByRole('button', { name: 'VISam', exact: true }).click();
  await expect(page.getByText('VISam data unavailable')).toBeVisible();
  await expect(page.getByRole('img', { name: 'Selected synthetic image' })).toHaveCount(0);
});

async function mockLocalModels(page) {
  await page.route('**/api/encoding/model', route => route.fulfill({ json: data.model }));
  await page.route('**/api/topology/model', route => route.fulfill({ json: {
    experimentName: data.atlasExperiment, baseSpace: data.dataVersion, atlasId: data.atlasId,
    conditionColumns: data.model.conditionColumns, domains: { photo: { enabledRegions: data.graphRegions } },
    selectiveEdit: { experimentName: 'selective-edit-v1', available: true }, resolution: 32
  } }));
}

test('private camera stops on capture, cancel and disconnection without automatic posts', async ({ page }) => {
  const posts = [];
  page.on('request', request => { if (request.method() === 'POST') posts.push(request.url()); });
  await mockLocalModels(page);
  await page.addInitScript(() => {
    window.testTracks = [];
    navigator.mediaDevices.getUserMedia = async () => {
      const canvas = document.createElement('canvas');
      const draw = canvas.getContext('2d');
      const stream = canvas.captureStream(10);
      window.testTracks.push(stream.getVideoTracks()[0]);
      const frame = () => {
        if (!stream.active) return;
        draw.fillRect(10, 10, 70, 80);
        requestAnimationFrame(frame);
      };
      frame();
      return stream;
    };
  });
  await page.goto(development.resolvedUrls.local[0] + '#encoding');
  for (const action of ['capture', 'cancel', 'disconnect']) {
    await page.getByRole('button', { name: 'Open camera' }).click();
    const capture = page.getByRole('button', { name: 'Capture frame' });
    await expect(capture).toBeEnabled();
    if (action === 'capture') {
      await capture.click();
      await expect(page.getByRole('button', { name: 'Predict locally' })).toBeVisible();
      expect(await page.evaluate(() => window.testTracks.at(-1).readyState)).toBe('ended');
    } else if (action === 'disconnect') {
      await page.evaluate(() => window.testTracks.at(-1).dispatchEvent(new Event('ended')));
      await expect(page.getByRole('alert')).toHaveText('Camera disconnected');
      await expect(capture).toBeDisabled();
    }
    await page.keyboard.press('Escape');
    await expect(page.locator('.photo-input')).toBeHidden();
    await expect.poll(() => page.evaluate(() => window.testTracks.every(track => track.readyState === 'ended'))).toBe(true);
  }
  expect(posts).toEqual([]);
});

test('local photo prediction passes 42 PCs and six protected-base controls without a scene ID', async ({ page }) => {
  await mockLocalModels(page);
  const { coordinates, predictedHz } = data.observations[2];
  const predictions = data.model.regions.map(region => ({ region, meanRateHz: predictedHz[region] }));
  const baseControls = {}, estimates = {};
  for (const area of data.graphRegions) {
    const graph = data.graphs[area];
    const { fromId, toId } = graph.edges[0];
    baseControls[area] = { ids: [fromId, toId], position: .25 };
    estimates[area] = { diffusion: graph.nodes[fromId].diffusion, projectionRmse: .2 };
  }
  const editBase = { experimentName: 'selective-edit-v1', atlasId: data.atlasId, domain: 'photo', coordinates, baseControls };
  const png = `data:image/png;base64,${(await readFile(new URL('images/002.png', assetRoot))).toString('base64')}`;
  const posts = [];
  await page.route('**/api/**', route => {
    const request = route.request();
    if (request.method() !== 'POST') return route.fallback();
    const url = new URL(request.url()), body = request.postDataJSON();
    posts.push({ origin: url.origin, path: url.pathname, body });
    const replies = {
      '/api/encoding': { experimentName: data.dataVersion, coordinates, predictions },
      '/api/topology/encoding': { experimentName: data.atlasExperiment, estimates, editBase },
      '/api/decoding': { experimentName: data.dataVersion, imageKind: 'linear_luminance_estimate', imageDataUrl: png },
      '/api/topology/edit': { experimentName: 'selective-edit-v1', request: body, resolution: 32,
        imageKind: 'synthetic_selective_edit', editedRegions: ['VISam'], protectedRegions: data.graphRegions.filter(area => area !== 'VISam'),
        frames: [{ coordinates, imageDataUrl: png, proposalImageDataUrl: png, referenceImageDataUrl: png }] }
    };
    return route.fulfill({ json: replies[url.pathname], headers: { 'Access-Control-Allow-Origin': development.resolvedUrls.local[0].replace(/\/$/, '') } });
  });
  await page.goto(development.resolvedUrls.local[0] + '#encoding');
  await page.getByLabel('Brain region').selectOption('VISam');
  await page.getByLabel('Local photo', { exact: true }).setInputFiles({ name: 'private-name.png', mimeType: 'image/png',
    buffer: await readFile(new URL('held_out_002.png', studyRoot)) });
  const button = name => page.getByRole('button', { name, exact: true });
  await expect(button('Predict locally')).toBeVisible();
  expect(posts).toEqual([]);
  await button('Predict locally').click();
  await expect(page.getByText('Predicted PCs', { exact: true })).toBeVisible();
  await page.getByRole('link', { name: 'Decode' }).click();
  await button('Estimate luminance').click();
  await expect(page.getByAltText('Local luminance estimate')).toBeVisible();
  expect(posts.at(-1).body).toEqual({ coordinates, samplePrior: false });
  await button('Local edit').click();
  await page.getByLabel('Edge position').press('ArrowLeft');
  await button('Generate edit').click();
  await expect(page.getByAltText('VISam / Selective edit')).toBeVisible();
  expect(posts).toHaveLength(4);
  expect(posts.every(item => item.origin === 'http://127.0.0.1:8007')).toBe(true);
  expect(JSON.stringify(posts)).not.toContain('private-name.png');
  const request = posts.at(-1).body;
  expect(request.baseId).toBeUndefined();
  expect(request).toMatchObject({ ...editBase, lockPcs: true, count: 1, seed: 44, steps: 32 });
  expect(Object.keys(request.controls)).toEqual(['VISam']);
  expect(request.controls.VISam.position).toBe(.99);
  await button('Clear prediction').click();
  await expect(page.getByAltText('VISam / Selective edit')).toHaveCount(0);
  await expect(button('Generate edit')).toBeVisible();
  expect(new URL(page.url()).hash).toBe('#decoding');
});

test('a mismatched renderer is never used', async ({ page }) => {
  await page.route('**/api/visitor/model', route => route.fulfill({ json: { ...atlas, presetId: 'stale' } }));
  const checked = page.waitForResponse('**/api/visitor/model');
  await page.goto(development.resolvedUrls.local[0] + '#studio');
  await checked;
  await midpoint(page);
  await expect(page.getByText('Static atlas')).toBeVisible();
  await expect(page.getByText('Render position')).toHaveCount(0);
});

test('only confirmed edges render; stale and busy responses preserve previews', async ({ page }) => {
  const requests = [];
  const png = async name => `data:image/png;base64,${(await readFile(new URL(`images/${name}.png`, assetRoot))).toString('base64')}`;
  const imageDataUrl = await png('061'), referenceImageDataUrl = await png('002');
  let release;
  const pending = new Promise(resolve => { release = resolve; });
  await page.route('**/api/visitor/model', route => route.fulfill({ json: atlas }));
  await page.route('**/api/visitor/edit', async route => {
    const body = route.request().postDataJSON();
    requests.push(body);
    if (requests.length === 1) await pending;
    else if (requests.length === 2) return route.fulfill({ status: 429 });
    return route.fulfill({ json: { ...body, experimentName: atlas.experimentName, rendererId: atlas.rendererId,
      source: 'live', imageDataUrl, referenceImageDataUrl } });
  });
  await page.goto(development.resolvedUrls.local[0] + '#studio');
  await expect(page.getByText('Model online')).toBeVisible();
  await midpoint(page);
  expect(requests).toEqual([]);
  const started = page.waitForRequest('**/api/visitor/edit');
  await page.getByText('Render position').click();
  await started;
  await page.getByTitle('Next target').click();
  release();
  await expect(page.getByText('Precomputed #062')).toBeVisible();
  await page.getByTitle('Reset studio').click();
  await midpoint(page);
  await page.getByText('Render position').click();
  await expect(page.getByText('Model busy / preview')).toBeVisible();
  await page.getByText('Retry render').click();
  await expect(page.getByText('Live render')).toBeVisible();
  expect(requests).toHaveLength(3);
  expect(requests[2]).toEqual({ atlasId: atlas.atlasId, presetId: atlas.presetId,
    region: 'VISp', fromId: 67, toId: 96, position: expect.closeTo(.926844, 5) });
  const download = page.waitForEvent('download');
  await page.getByTitle('Save PNG').click();
  expect((await download).suggestedFilename()).toMatch(/^VISp-67-96-/);
});