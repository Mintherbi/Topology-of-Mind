import { getPublicAssetUrl } from './dataClient';

const profile = 'visp-visitor-v1';
export const graphAreas: Record<string, string> = {
  VISp: 'Primary visual cortex',
  VISam: 'Anteromedial visual area',
  VISrl: 'Rostrolateral visual area',
  VISl: 'Lateral visual area',
  VISpm: 'Posteromedial visual area',
  VISal: 'Anterolateral visual area'
};

export interface StudySelection {
  region: string;
  scene: number;
}

export interface SelectionProps {
  selection: StudySelection | null;
  onSelection: (pick: StudySelection) => void;
}

export interface Route {
  ids: number[];
  offsets: number[];
}

interface VisitorNode {
  id: number;
  displayXYZ: [number, number, number];
  tile: number;
  route: Route;
}

interface Identity {
  experimentName: string;
  atlasId: string;
  presetId: string;
  region: string;
}

export interface VisitorAtlas extends Identity {
  nodes: VisitorNode[];
  edges: { fromId: number; toId: number; length: number }[];
  mice: number;
  units: number;
  resolution: number;
  recipe: { baseId: number; seed: number; steps: number; lockPcs: boolean; atlasId: string };
  sprite: { columns: number; tileSize: number; url: string };
  example: { target: number; animationUrl?: string; resolution?: number };
}

export interface Position {
  fromId: number;
  toId: number;
  position: number;
  distance: number;
  nearest: number;
}

interface LiveModel extends Identity {
  rendererId: string;
  resolution: number;
}

interface RenderResult extends Identity {
  rendererId: string;
  fromId: number;
  toId: number;
  position: number;
  imageDataUrl: string;
  referenceImageDataUrl: string;
  source: 'live' | 'cached' | 'shared';
}

export function checkAtlas(data: VisitorAtlas, region = 'VISp'): VisitorAtlas {
  const visitor = region === 'VISp';
  if (!Object.hasOwnProperty.call(graphAreas, region) || data.region !== region || data.nodes.length !== 118 ||
      data.experimentName !== (visitor ? profile : 'regional-studio-v1') ||
      data.recipe.baseId !== 2 || data.recipe.seed !== 44 || data.recipe.steps !== 32 || data.recipe.lockPcs ||
      data.resolution !== 32 || !data.atlasId || !data.presetId || data.atlasId !== data.recipe.atlasId ||
      data.sprite.tileSize !== data.resolution || data.sprite.columns !== 12 || data.sprite.url !== 'previews.png' ||
      data.example.target !== 61 || data.example.animationUrl !== (visitor ? 'path_256.webp' : undefined)) {
    throw new Error('Incompatible regional atlas');
  }
  const lengths = new Map<string, number>();
  for (const { fromId, toId, length } of data.edges) {
    if (!data.nodes[fromId] || !data.nodes[toId] || fromId >= toId || !Number.isFinite(length) || length <= 0) {
      throw new Error('Invalid regional edge');
    }
    lengths.set(`${fromId}:${toId}`, length);
    lengths.set(`${toId}:${fromId}`, length);
  }
  data.nodes.forEach(({ id, tile, displayXYZ, route: { ids, offsets } }, index) => {
    if (id !== index || tile !== index || displayXYZ.length !== 3 || !displayXYZ.every(Number.isFinite) ||
        ids[0] !== data.recipe.baseId || ids[ids.length - 1] !== id || ids.length !== offsets.length || offsets[0] !== 0) {
      throw new Error('Invalid regional node');
    }
    for (let step = 1; step < ids.length; step++) {
      const length = lengths.get(`${ids[step - 1]}:${ids[step]}`);
      if (!length || !Number.isFinite(offsets[step]) || Math.abs(offsets[step] - offsets[step - 1] - length) > 1e-7) {
        throw new Error('Invalid regional route');
      }
    }
  });
  return data;
}

export function locate({ ids, offsets }: Route, progress: number): Position {
  const distance = offsets[offsets.length - 1] * Math.max(0, Math.min(1, progress));
  const end = offsets.findIndex(offset => offset >= distance);
  const fromId = ids[Math.max(0, end - 1)];
  const toId = ids[end];
  const position = end === 0 ? 1 : (distance - offsets[end - 1]) / (offsets[end] - offsets[end - 1]);
  const nearest = position < .5 ? fromId : toId;
  if (position < .000001 || position > .999999) {
    return { fromId: nearest, toId: nearest, position: 0, nearest, distance };
  }
  return { fromId, toId, position, distance, nearest };
}

async function decode(url: string) {
  const image = new Image();
  image.src = url;
  await image.decode();
  return image;
}

function visitorAsset(region: string, file: string) {
  if (!Object.hasOwnProperty.call(graphAreas, region)) throw new Error('Unknown chart');
  const directory = region === 'VISp' ? profile : `photo-response-v1/${region}`;
  return getPublicAssetUrl(`/${directory}/${file}`)!;
}

export async function loadVisitorAtlas(signal: AbortSignal, region: string) {
  const response = await fetch(visitorAsset(region, 'manifest.json'), { signal, cache: 'no-cache' });
  if (!response.ok) throw new Error('Missing regional data');
  return checkAtlas(await response.json(), region);
}

export async function loadVisitor(signal: AbortSignal, region = 'VISp', loaded?: VisitorAtlas) {
  const atlas = loaded ? checkAtlas(loaded, region) : await loadVisitorAtlas(signal, region);
  const { columns, tileSize, url } = atlas.sprite;
  const sheet = await decode(visitorAsset(region, url));
  if (sheet.naturalWidth !== columns * tileSize || sheet.naturalHeight !== Math.ceil(atlas.nodes.length / columns) * tileSize) {
    throw new Error('Invalid regional image sheet');
  }
  return { atlas, sheet, film: atlas.example.animationUrl ? visitorAsset(region, atlas.example.animationUrl) : null };
}

function visitorEndpoint(): string | null {
  if (import.meta.env.DEV && import.meta.env.MODE === 'jetson') return '/api/visitor';
  const configured = import.meta.env.VITE_VISITOR_API_BASE_URL?.trim();
  if (!configured || configured === 'off') return null;
  const url = new URL(configured);
  if (url.protocol !== 'https:' || url.username || url.password || url.pathname !== '/' || url.search || url.hash) return null;
  return `${url.origin}/api/visitor`;
}

export async function connectVisitor(atlas: VisitorAtlas, signal: AbortSignal) {
  if (atlas.region !== 'VISp' || atlas.experimentName !== profile) return null;
  const endpoint = visitorEndpoint();
  if (!endpoint) return null;
  const matches = (data: Identity) => data.experimentName === profile && data.region === atlas.region &&
    data.atlasId === atlas.atlasId && data.presetId === atlas.presetId;
  const response = await fetch(`${endpoint}/model`, {
    signal, cache: 'no-store', credentials: 'omit', redirect: 'error', referrerPolicy: 'no-referrer'
  });
  if (!response.ok) return null;
  const model: LiveModel = await response.json();
  if (!matches(model) || !model.rendererId || model.resolution !== atlas.resolution) return null;

  return async ({ fromId, toId, position }: Position, signal: AbortSignal) => {
    if (fromId === toId) throw new Error('Use the saved vertex');
    const request = { atlasId: atlas.atlasId, presetId: atlas.presetId, region: atlas.region, fromId, toId, position };
    const reply = await fetch(`${endpoint}/edit`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(request), signal,
      credentials: 'omit', redirect: 'error', referrerPolicy: 'no-referrer'
    });
    if (!reply.ok) throw new Error(reply.status === 429 ? 'Busy' : 'Unavailable');
    const result: RenderResult = await reply.json();
    if (!matches(result) || result.rendererId !== model.rendererId || result.fromId !== Math.min(fromId, toId) ||
        result.toId !== Math.max(fromId, toId) || !Number.isFinite(result.position) ||
        Math.abs(result.position - (fromId < toId ? position : 1 - position)) > .000001 ||
        ![result.imageDataUrl, result.referenceImageDataUrl].every(value => value?.startsWith('data:image/png;base64,'))) {
      throw new Error('Incompatible VISp result');
    }
    const [image, reference] = await Promise.all([decode(result.imageDataUrl), decode(result.referenceImageDataUrl)]);
    if ([image, reference].some(item => item.naturalWidth !== atlas.resolution || item.naturalHeight !== atlas.resolution)) {
      throw new Error('Invalid render size');
    }
    return { image, reference, cached: result.source === 'cached' };
  };
}