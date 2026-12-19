import { readFile } from 'node:fs/promises';
import { expect, test } from '@playwright/test';
import { createServer, preview } from 'vite';

const assetRoot = new URL('../public/visp-visitor-v1/', import.meta.url);
const atlas = JSON.parse(await readFile(new URL('manifest.json', assetRoot), 'utf8'));
const studyRoot = new URL('../public/photo-response-v1/', import.meta.url);
const data = JSON.parse(await readFile(new URL('manifest.json', studyRoot), 'utf8'));
const geometry = JSON.parse(await readFile(new URL('geometry.json', studyRoot), 'utf8'));
let site, development;

test.use({ launchOptions: {
  channel: process.env.BROWSER_CHANNEL || (process.platform === 'win32' ? 'msedge' : undefined),
  args: ['--enable-unsafe-swiftshader']
} });

test.beforeAll(async () => {
  development = await createServer({
    mode: 'jetson', cacheDir: 'node_modules/.vite-studio-tests',
    optimizeDeps: { include: ['react', 'react-dom/client', '@dagrejs/graphlib'] },
    server: { host: '127.0.0.1', port: 5198, hmr: false }
  });
  await development.listen();
  expect(development.config.env.DEV).toBe(true);
  site = await preview({ base: '/Topology-of-Mind/', preview: { host: '127.0.0.1', port: 4180 } });
});

test.afterAll(async () => {
  await development?.close();
  await site?.close();
});

test('glass follows graph branches and fills only complete triangles at fixed point positions', async () => {
  const { responseSurface } = await development.ssrLoadModule('/src/utils/responseSurface.ts');
  const { Vector3, Raycaster, Mesh, MeshBasicMaterial, DoubleSide } = await development.ssrLoadModule('three');
  const points = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([left, top]) => new Vector3(left, top, 0));
  const link = (fromId, toId) => ({ fromId, toId, length: 1 });
  const loop = [link(0, 1), link(1, 2), link(2, 3), link(0, 3)];
  const material = new MeshBasicMaterial({ side: DoubleSide });
  const covered = (links, left, top) => {
    const surface = responseSurface(points, links);
    const ray = new Raycaster(new Vector3(left, top, 2), new Vector3(0, 0, -1));
    const result = ray.intersectObject(new Mesh(surface, material)).length > 0;
    surface.dispose();
    return result;
  };
  expect(covered(loop, 0, 0)).toBe(false);
  expect(covered(loop, 0, 1)).toBe(true);
  expect(covered(loop.filter(edge => edge.fromId !== 2), 0, 1)).toBe(false);
  expect(covered(loop, -.4, .32)).toBe(false);
  expect(covered([...loop, link(0, 2)], -.4, .32)).toBe(true);
  material.dispose();
});

test('noisy tilted triangles form one smooth sheet with a round rim without moving measured states', async () => {
  const { responseSurface } = await development.ssrLoadModule('/src/utils/responseSurface.ts');
  const { Vector3, Euler, Raycaster, Mesh, MeshBasicMaterial, DoubleSide } = await development.ssrLoadModule('three');
  const tilt = new Euler(.58, -.74, .19);
  const normal = new Vector3(0, 0, 1).applyEuler(tilt);
  const points = [], links = [];
  for (let row = 0; row < 8; row++) {
    for (let column = 0; column < 8; column++) {
      const id = points.length;
      points.push(new Vector3(column * .24, row * .24, .028 * Math.sin(2.1 * id)).applyEuler(tilt));
      if (column) links.push({ fromId: id - 1, toId: id, length: .8 });
      if (row) links.push({ fromId: id - 8, toId: id, length: .8 });
      if (column && row) links.push({ fromId: id - 9, toId: id, length: .8 });
    }
  }
  const original = points.map(point => point.toArray());
  const average = values => values.reduce((total, value) => total + value, 0) / values.length;
  const rawError = average(points.map(point => point.dot(normal) ** 2));
  const material = new MeshBasicMaterial({ side: DoubleSide });
  let previous = 0;
  for (const thickness of [.65, 1, 1.45]) {
    const geometry = responseSurface(points, links, thickness);
    const sheet = new Mesh(geometry, material);
    const depths = [], errors = [];
    const sample = (left, top) => {
      const origin = new Vector3(left, top, 3).applyEuler(tilt);
      return new Raycaster(origin, normal.clone().negate()).intersectObject(sheet).map(hit => hit.distance);
    };
    for (let row = 0; row < 7; row++) {
      for (let column = 0; column < 7; column++) {
        const hits = sample(.113 + column * .24, .118 + row * .24);
        expect(hits).toHaveLength(2);
        depths.push(hits[1] - hits[0]);
        errors.push((3 - (hits[0] + hits[1]) / 2) ** 2);
      }
    }
    const depth = average(depths);
    expect(average(errors)).toBeLessThan(rawError * .5);
    expect(Math.max(...depths) - Math.min(...depths)).toBeLessThan(depth * .25);
    expect(depth).toBeGreaterThan(previous);
    const rim = sample(-depth * .28, .85);
    expect(rim).toHaveLength(2);
    expect(rim[1] - rim[0]).toBeLessThan(depth);
    previous = depth;
    geometry.dispose();
  }
  material.dispose();
  expect(points.map(point => point.toArray())).toEqual(original);
});

test('thin branches, isolated points and volumetric junctions are not flattened', async () => {
  const { fitResponseSheet } = await development.ssrLoadModule('/src/utils/responseSurface.ts');
  const { Vector3 } = await development.ssrLoadModule('three');
  const points = [[-1, -1, -1], [1, 1, -1], [-1, 1, 1], [1, -1, 1]].map(coords => new Vector3(...coords));
  const links = points.flatMap((_, fromId) => points.slice(0, fromId).map((_, toId) => ({ fromId, toId, length: 1 })));
  points.push(new Vector3(3, 0, 1), new Vector3(4, 2, 0));
  links.push({ fromId: 3, toId: 4, length: 1 });
  const fit = fitResponseSheet(points, links);
  expect(fit.vertices).toEqual(points);
  expect(fit.planar.every(value => value === 0)).toBe(true);
  const line = points.map((_, index) => new Vector3(index, 0, 0));
  expect(fitResponseSheet(line, links).planar.every(value => value === 0)).toBe(true);
});

test('Topology is determined by measured response distances, not region labels or the displayed projection', async () => {
  const { checkGeometry, checkResearch } = await development.ssrLoadModule('/src/photoResearch.ts');
  const { buildTopologyStepLayouts } = await development.ssrLoadModule('/src/utils/topologyLayouts.ts');
  const areas = checkGeometry(checkResearch(data), geometry);
  for (const [region, area] of Object.entries(areas)) {
    const options = { study: data, region, geometry: area, projectionMode: 'pca', epsilon: area.radius, repeatedOnly: false };
    const { topology, vr, projection } = buildTopologyStepLayouts(options);
    const repeated = buildTopologyStepLayouts({ ...options, projectionMode: 'umap', repeatedOnly: true });
    const empty = buildTopologyStepLayouts({ ...options, epsilon: 0 });
    expect(empty.vr.edges).toHaveLength(0);
    expect(empty.vr.triangles).toHaveLength(0);
    expect(vr.edges.length).toEqual(area.distances.filter(value => value <= area.radius).length);
    expect(repeated.vr.edges).toEqual(vr.edges);
    expect(repeated.projection.points).not.toEqual(projection.points);
    expect(repeated.topology.points).toEqual(topology.points);
    expect(repeated.topology.edges).toEqual(topology.edges.filter(edge => edge.repeated));
    expect(repeated.topology.edges).toHaveLength(area.sharedLinks.length);

    const distances = area.displayXYZ.map(() => []);
    let index = 0;
    for (let from = 0; from < distances.length; from++) {
      for (let to = from + 1; to < distances.length; to++) {
        const weight = area.distances[index++];
        distances[from].push({ id: to, weight });
        distances[to].push({ id: from, weight });
      }
    }
    const neighbors = new Set(distances.flatMap((pairs, id) => pairs.sort((first, second) => first.weight - second.weight)
      .slice(0, area.neighbors).map(pair => `${Math.min(id, pair.id)}:${Math.max(id, pair.id)}`)));
    expect(new Set(topology.edges.map(edge => `${edge.a}:${edge.b}`))).toEqual(neighbors);
    const scaled = topology.points.map(point => [point.x, point.y, point.z]);
    const difference = (rows, id) => rows[id].map((value, axis) => value - rows[0][axis]);
    const scale = Math.hypot(...difference(scaled, 1)) / Math.hypot(...difference(area.displayXYZ, 1));
    expect(scaled.every((_, id) => difference(scaled, id).every((value, axis) =>
      Math.abs(value - scale * difference(area.displayXYZ, id)[axis]) < 1e-7))).toBe(true);
  }
});

for (const width of [1440, 390, 320]) {
  test(`measured Topology at ${width}px keeps the selected photo and real graph`, async ({ page }, info) => {
    const requests = [], errors = [];
    page.on('request', request => {
      if (/\/api\/|topology_samples|site_manifest/.test(request.url()) || request.method() === 'POST') requests.push(request.url());
    });
    page.on('pageerror', error => errors.push(error.message));
    await page.setViewportSize({ width, height: width === 320 ? 640 : 900 });
    await page.goto(site.resolvedUrls.local[0] + '#topology');
    const region = page.getByLabel('Brain region');
    const scene = page.getByLabel('Photo ID', { exact: true });
    const details = page.locator('.response-detail');
    const steps = page.locator('.topology-axis-step');
    const canvas = page.locator('.topology-morph-scene canvas');
    await expect(region.locator('option')).toHaveCount(14);
    await expect(details).toContainText('118 states / 485 links');
    const pixels = await canvas.evaluate(async surface => {
      const capture = () => new Promise(resolve => requestAnimationFrame(() => {
        const screen = document.createElement('canvas');
        const context = screen.getContext('2d');
        context.drawImage(surface, 0, 0, 240, 140);
        resolve(context.getImageData(0, 0, 240, 140).data);
      }));
      const first = await capture(), second = await capture();
      return [first.filter((value, index) => index % 4 === 3 && value).length,
        first.filter((value, index) => value !== second[index]).length];
    });
    expect(pixels[0]).toBeGreaterThan(250);
    expect(pixels[1]).toBeGreaterThan(35);
    await page.screenshot({ path: info.outputPath('topology.png'), fullPage: true });
    const glass = page.getByRole('button', { name: 'Glass surface' });
    await expect(glass).toHaveAttribute('aria-pressed', 'true');
    await glass.click();
    await expect(glass).toHaveAttribute('aria-pressed', 'false');
    await expect(details).toContainText('118 states / 485 links');
    await glass.click();
    await page.getByRole('button', { name: 'Repeated', exact: true }).click();
    await expect(details).toContainText('254 links');
    await region.selectOption('CA1');
    await expect(details).toContainText('42 links');
    await expect(page.locator('.response-area strong')).toHaveText('Exploratory');
    await expect(page.getByRole('link', { name: 'Open in Studio' })).toHaveCount(0);
    await page.getByRole('button', { name: 'How this shape was derived' }).click();
    const dialog = page.getByRole('dialog');
    await expect(dialog.locator('dt')).toHaveCount(14);
    await expect(dialog.locator('[aria-current] dt')).toHaveText('CA1');
    await expect(dialog).toContainText('42 recur');
    await page.keyboard.press('Escape');
    await steps.first().click();
    await expect(page.locator('.response-rates circle')).toHaveCount(3 * 118);
    await page.locator('.response-rates svg').first().locator('circle').nth(37).click({ force: true });
    await expect(scene).toHaveValue('37');
    await steps.nth(1).click();
    await expect(details).toContainText('Distances');
    await region.selectOption('VISrl');
    await steps.nth(2).click();
    await page.getByRole('button', { name: 'UMAP', exact: true }).click();
    await steps.nth(3).click();
    await expect(glass).toHaveCount(0);
    const threshold = page.getByLabel('Response distance threshold');
    await threshold.press('Home');
    await expect(details).toContainText('0 edges / 0 faces');
    await threshold.press('End');
    await expect(details).toContainText('6903 edges');
    await steps.last().click();
    await expect(scene).toHaveValue('37');
    await expect(details).toContainText('192 links');
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(width);
    await page.getByRole('link', { name: 'Open in Studio' }).click();
    await expect(page.getByText('Precomputed #037')).toBeVisible();
    await expect(page.getByRole('button', { name: 'VISrl', exact: true })).toHaveAttribute('aria-pressed', 'true');
    expect(requests).toEqual([]);
    expect(errors).toEqual([]);
  });
}

test('Topology never substitutes artificial geometry when the release is inconsistent', async ({ page }) => {
  const invalid = structuredClone(geometry);
  invalid.regions.VISpm.displayXYZ[0][0] += .5;
  await page.route('**/photo-response-v1/geometry.json', route => route.fulfill({ json: invalid }));
  await page.goto(site.resolvedUrls.local[0] + '#topology');
  await expect(page.getByText('Response geometry unavailable')).toBeVisible();
  await expect(page.locator('canvas')).toHaveCount(0);
  await page.unroute('**/photo-response-v1/geometry.json');
  await page.getByRole('button', { name: 'Retry' }).click();
  await expect(page.locator('.response-detail')).toContainText('485 links');
});

test('Studio routes and pooled measurements agree with every measured regional state', async () => {
  const { createRouteBuilder } = await development.ssrLoadModule('/src/utils/studioRoutes.ts');
  const { checkSignals } = await development.ssrLoadModule('/src/components/StudioSignal.tsx');
  for (const region of data.graphRegions) {
    const chart = region === 'VISp' ? atlas : JSON.parse(await readFile(new URL(`${region}/manifest.json`, studyRoot), 'utf8'));
    const file = JSON.parse(await readFile(new URL(`signals/${region}.json`, studyRoot), 'utf8'));
    const samples = checkSignals(file, chart);
    expect(file.unitsPerGroup).toBe(20);
    expect(samples.every(({ bins, mean }, index) => bins.length === 3 && bins.every(row => row.length === chart.mice)
      && Math.abs(mean - geometry.regions[region].earlyHz[index]) < 1e-6)).toBe(true);
    expect(() => checkSignals({ ...file, atlasId: 'stale' }, chart)).toThrow();
    expect(() => checkSignals({ ...file, sceneIds: file.sceneIds.toReversed() }, chart)).toThrow();
    const routeFor = createRouteBuilder(chart);
    for (const { id, route } of chart.nodes) {
      const built = routeFor([2, id]);
      expect(built.ids).toEqual(route.ids);
      expect(built.offsets.every((value, index) => Math.abs(value - route.offsets[index]) < 1e-7)).toBe(true);
    }
    const loop = routeFor([10, 10, 61, 10]);
    expect(loop.ids).toEqual([...routeFor([10, 61]).ids, ...routeFor([61, 10]).ids.slice(1)]);
    expect(loop.offsets.slice(1).every((value, index) => value > loop.offsets[index])).toBe(true);
  }
});

async function selectPath(page, start, end) {
  await page.getByRole('button', { name: 'Path', exact: true }).click();
  await page.getByLabel('Path start').selectOption(String(start));
  await page.getByLabel('Path end').selectOption(String(end));
}

async function midpoint(page) {
  await selectPath(page, 2, 61);
  await page.getByRole('slider', { name: 'Position along response path' }).evaluate(slider => {
    const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
    setter.call(slider, '5000');
    slider.dispatchEvent(new Event('input', { bubbles: true }));
  });
  await expect(page.getByText('Nearest #096')).toBeVisible();
  await expect(page.getByText('Nearest measured #096', { exact: true }).first()).toBeVisible();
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
    await expect(page.getByRole('button', { name: 'Point', exact: true })).toHaveAttribute('aria-pressed', 'true');
    await expect(page.locator('.studio-path')).toHaveCount(0);
    const inspect = page.getByRole('button', { name: 'Inspect neural response' });
    await expect(inspect).toContainText(`${geometry.regions.VISp.earlyHz[61].toFixed(2)} Hz`);
    if (width < 500) await inspect.tap();
    else await inspect.click();
    const response = page.getByRole('dialog', { name: 'Measured firing rates' });
    const group = response.getByRole('slider', { name: 'Response group' });
    await group.press('End');
    await expect(group).toHaveValue('29');
    const measured = JSON.parse(await readFile(new URL('signals/VISp.json', studyRoot), 'utf8'));
    await expect(response.locator('tbody td:last-child')).toHaveText(measured.ratesHz[61].map(bin => bin.at(-1).toFixed(2)));
    await response.getByRole('button', { name: 'Close response' }).click();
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
    const membrane = page.getByRole('button', { name: 'Glass surface' });
    const thickness = page.getByRole('slider', { name: 'Glass thickness' });
    const image = page.getByRole('img', { name: 'Selected synthetic image' });
    const original = await image.evaluate(canvas => canvas.toDataURL());
    expect((await thickness.boundingBox()).width).toBeGreaterThan(50);
    await thickness.press('Home');
    await expect(thickness).toHaveAttribute('aria-valuetext', '65%');
    await membrane.click();
    await expect(thickness).toBeDisabled();
    await membrane.click();
    await expect(thickness).toBeEnabled();
    await expect(page.getByText('Precomputed #061')).toBeVisible();
    expect(await image.evaluate(canvas => canvas.toDataURL())).toEqual(original);
    const graph = page.getByRole('slider', { name: 'Target photo state' });
    const bounds = await graph.boundingBox();
    const left = bounds.x + bounds.width * .4, top = bounds.y + bounds.height * .45;
    if (width < 500) await page.touchscreen.tap(left, top);
    else await page.mouse.click(left, top);
    await expect(graph).not.toHaveAttribute('aria-valuenow', '61');
    await expect(page.locator('.studio-stop')).toHaveCount(0);
    await page.getByTitle('Reset studio').click();
    await expect(thickness).toHaveValue('100');
    await midpoint(page);
    await expect(page.locator('.studio-stop')).toHaveText(['002', '067', '096', '030', '061']);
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

for (const width of [1366, 390]) {
  test(`study theme at ${width}px preserves Home selections and About chapters`, async ({ page }, info) => {
    await page.setViewportSize({ width, height: 844 });
    await page.emulateMedia({ reducedMotion: 'reduce' });
    const calls = [];
    page.on('request', request => {
      if (/\/api\/|\/data\/(site_manifest|brain_units|unit_signal_traces)|\/visp-visitor-v1\//.test(request.url())) calls.push(request.url());
    });
    await page.goto(site.resolvedUrls.local[0]);
    await expect(page.locator('.home-cohort dd')).toHaveText(['31', '4,700', '14', '118']);
    await page.getByTitle('Next region').click();
    await page.getByRole('slider', { name: 'Target photo state' }).press('ArrowRight');
    await expect(page.locator('.home-sample')).toContainText('Photo #062');
    await page.screenshot({ path: info.outputPath('home.png') });
    await page.getByRole('link', { name: 'Explore Topology' }).click();
    await expect(page.getByLabel('Brain region')).toHaveValue('VISam');
    await expect(page.getByLabel('Photo ID', { exact: true })).toHaveValue('62');
    await page.getByRole('navigation', { name: 'Primary navigation' }).getByRole('button', { name: 'ABOUT' }).click();
    await expect(page.locator('.project-content h2')).toHaveCount(9);
    await expect(page.locator('.project-content img')).toHaveCount(16);
    await expect(page.locator('.tom-math-display')).toHaveCount(9);
    const chapters = page.getByRole('navigation', { name: 'Essay chapters' });
    if (width < 861) await chapters.getByRole('combobox').selectOption('scenes');
    else await chapters.getByRole('button', { name: /Natural scenes study/ }).click();
    await expect(page.locator('#scenes')).toBeInViewport();
    await expect(chapters.locator('[aria-current]')).toHaveAttribute('aria-controls', 'scenes');
    await expect(page).toHaveURL(/#about$/);
    await page.getByTitle('Back to introduction').click();
    await expect(chapters.locator('[aria-current]')).toHaveAttribute('aria-controls', 'introduction');
    await expect(page.locator('#introduction')).toBeInViewport();
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(width);
    expect(calls).toEqual([]);
  });

  test(`study theme at ${width}px frames real Dataset meshes and interactive signals`, async ({ page }, info) => {
    await page.setViewportSize({ width, height: 844 });
    const mesh = page.waitForResponse(response => response.url().endsWith('/models/allen_ccf/VISp_385.obj') && response.ok());
    await page.goto(site.resolvedUrls.local[0] + '#dataset');
    await mesh;
    const canvas = page.locator('.recording-scene canvas');
    const ink = () => canvas.evaluate(node => new Promise(resolve => requestAnimationFrame(() => {
      const copy = document.createElement('canvas');
      const context = copy.getContext('2d');
      context.drawImage(node, 0, 0, 260, 140);
      resolve(context.getImageData(0, 0, 260, 140).data.filter((value, index) => index % 4 === 3 && value > 24).length);
    })));
    await expect(page.getByLabel('Stimulus selector').locator('option')).toHaveCount(7);
    await expect(page.locator('.recording-stats dd').nth(1)).toHaveText('900');
    await page.getByTitle('Auto-rotate').click();
    await expect.poll(ink).toBeGreaterThan(1800);
    const initial = await ink();
    await page.screenshot({ path: info.outputPath('dataset.png'), fullPage: true });
    await page.getByTitle('Zoom in').click();
    await expect.poll(ink).toBeGreaterThan(initial * 1.1);
    await page.getByTitle('Reset view').click();
    await expect.poll(ink).toBeLessThan(initial * 1.1);
    await page.getByRole('button', { name: 'Pause unit signal playback' }).click();
    const scrubber = page.getByLabel('Unit signal playback frame');
    await scrubber.press('Home');
    await scrubber.press('ArrowRight');
    await expect(scrubber).toHaveAttribute('aria-valuetext', '0.5 ms');
    const first = page.getByRole('group', { name: 'Unit activity heatmap' }).getByRole('button').first();
    await expect(first).toHaveAttribute('aria-pressed', 'true');
    await first.press('Space');
    await expect(first).toHaveAttribute('aria-pressed', 'false');
    await page.getByLabel('Stimulus selector').selectOption('flashes');
    await page.getByTitle('Next condition').click();
    await expect(page.getByLabel('Stimulus condition or frame')).toHaveValue('1');
    await page.getByLabel('Region filter').selectOption('LP');
    await expect(page.locator('.dataset-signal-title')).toContainText('Simulated');
    await page.getByLabel('Region filter').selectOption('VISp');
    await expect(page.locator('.dataset-signal-title')).toContainText('Recorded');
    await page.getByLabel('3D render quality').selectOption('fallback');
    await expect(page.locator('.recording-stats dd').nth(1)).toHaveText('450');
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(width);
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

test('Studio keeps user endpoints and freehand paths in the left region list', async ({ page }) => {
  const posts = [], charts = [], sheets = [];
  page.on('request', request => {
    const path = new URL(request.url()).pathname;
    if (request.method() === 'POST') posts.push(path);
    if (path.endsWith('/manifest.json')) charts.push(path.split('/').at(-2));
    if (path.includes('studio-drops') && request.resourceType() === 'image') sheets.push(path);
  });
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.goto(site.resolvedUrls.local[0] + '#studio');
  const button = name => page.getByRole('button', { name, exact: true });
  const graph = page.getByRole('slider', { name: 'Target photo state' });
  await expect(page.getByText('Precomputed #061')).toBeVisible();
  const drops = page.locator('.studio-regions img');
  await expect(drops).toHaveCount(6);
  await expect(page.locator('.studio-regions canvas, .studio-regions svg')).toHaveCount(0);
  const tiles = await drops.evaluateAll(async images => {
    await Promise.all(images.map(image => image.decode()));
    return images.map(image => getComputedStyle(image).objectPosition);
  });
  expect(new Set(tiles).size).toBe(6);
  expect(charts).toEqual(['visp-visitor-v1']);
  expect(sheets).toHaveLength(1);
  const rail = await page.locator('.studio-regions button').evaluateAll(nodes => nodes.map(node => node.getBoundingClientRect()));
  expect(rail.every((box, index) => !index || box.top >= rail[index - 1].bottom - 1)).toBe(true);
  expect(rail[0].right).toBeLessThan((await graph.boundingBox()).x);
  await button('Path').click();
  const bounds = await graph.boundingBox();
  await graph.click({ position: { x: bounds.width * .42, y: bounds.height * .45 } });
  await expect(page.locator('.studio-stop')).toHaveCount(1);
  await graph.click({ position: { x: bounds.width * .67, y: bounds.height * .55 } });
  await expect(button('Play response path')).toBeEnabled();
  await selectPath(page, 10, 61);
  await expect(page.locator('.studio-stop')).toHaveText(['010', '049', '000', '061']);
  await button('Reverse path').click();
  await expect(page.locator('.studio-stop')).toHaveText(['061', '000', '049', '010']);
  await expect(page.locator('.studio-signal-summary')).toContainText('vs #061');
  await button('VISam').click();
  await expect(button('Point')).toHaveAttribute('aria-pressed', 'true');
  await button('Draw').click();
  const area = await graph.boundingBox();
  await page.mouse.move(area.x + area.width * .38, area.y + area.height * .42);
  await page.mouse.down();
  await page.mouse.move(area.x + area.width * .68, area.y + area.height * .56, { steps: 6 });
  await page.mouse.up();
  const count = page.locator('.studio-path-title span');
  const stops = parseInt(await count.innerText(), 10);
  expect(stops).toBeGreaterThan(2);
  await button('Undo last stop').click();
  await expect(count).toHaveText(`${stops - 1} stops`);
  const drawn = await page.locator('.studio-stop').allTextContents();
  await expect(button('VISp')).toContainText('#010');
  await button('VISp').click();
  await expect(page.getByLabel('Path start')).toHaveValue('61');
  await expect(page.getByLabel('Path end')).toHaveValue('10');
  await expect(page.getByText('Precomputed #010')).toBeVisible();
  await button('VISam').click();
  await expect(button('Draw')).toHaveAttribute('aria-pressed', 'true');
  await expect(page.locator('.studio-stop')).toHaveText(drawn);
  await button('Clear path').click();
  await expect(button('Play response path')).toBeDisabled();
  await button('Point').click();
  await expect(page.locator('.studio-path')).toHaveCount(0);
  expect(charts).toEqual(['visp-visitor-v1', 'VISam']);
  expect(sheets).toHaveLength(1);
  expect(posts).toEqual([]);
});

test('Studio rejects measurements from another region for a selected point', async ({ page }) => {
  const wrong = await readFile(new URL('signals/VISam.json', studyRoot), 'utf8');
  await page.route('**/signals/VISp.json', route => route.fulfill({ body: wrong, contentType: 'application/json' }));
  await page.goto(site.resolvedUrls.local[0] + '#studio');
  await expect(page.getByText('Signal unavailable')).toBeVisible();
  await expect(page.getByText('Precomputed #061')).toBeVisible();
  await expect(page.locator('.studio-rate-map')).toHaveCount(0);
  await page.unroute('**/signals/VISp.json');
  await page.getByRole('button', { name: 'Retry measurements' }).click();
  await expect(page.locator('.studio-signal-summary')).toContainText('Measured #061');
});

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
    await selectPath(page, 2, 61);
    await expect(page.locator('.studio-stop')).toHaveText(manifest.nodes[61].route.ids.map(id => String(id).padStart(3, '0')));
    await expect(page.locator('.studio-legend')).toContainText(`${manifest.edges.length} edges`);
    await expect(page.locator('.studio-signal-summary strong')).toHaveText(`${geometry.regions[region].earlyHz[61].toFixed(2)} Hz`);
    const image = await page.getByRole('img', { name: 'Selected synthetic image' }).evaluate(canvas => canvas.toDataURL());
    images.add(image);
    if (region !== 'VISp') await expect(page.getByRole('button', { name: /Film/ })).toHaveCount(0);
  }
  expect(images.size).toEqual(6);
  await page.getByTitle('Next target').click();
  await areas.getByRole('button', { name: 'VISam', exact: true }).click();
  await expect(page.getByText('Precomputed #061')).toBeVisible();
  await page.getByTitle('Next target').click();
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