import { fallbackSiteData } from './fallbackData';
import type {
  BrainUnit,
  DecodingModelMetadata,
  EncodingCustomPrediction,
  DecodingRegionSchema,
  EncodingMetric,
  EncodingPredictionSample,
  HomePointCloud,
  ProbeTrack,
  RegionSummary,
  SiteData,
  SiteManifest,
  StimulusCondition,
  UnitSignalTrace,
  TopologyRegion
} from './types';

const MAX_TOPOLOGY_POINTS = 900;
const MAX_TOPOLOGY_TRAJECTORY = 900;
const ABSOLUTE_URL_PATTERN = /^(?:[a-z][a-z0-9+.-]*:|\/\/)/i;

export function getPublicAssetUrl(path: string | null | undefined): string | null {
  const normalizedPath = path?.trim().replaceAll('\\', '/');
  if (!normalizedPath) return null;
  if (ABSOLUTE_URL_PATTERN.test(normalizedPath)) return normalizedPath;

  const relativePath = normalizedPath.replace(/^\/+/, '');
  const basePath = import.meta.env.BASE_URL || '/';
  if (typeof window === 'undefined') {
    return `${basePath.endsWith('/') ? basePath : `${basePath}/`}${relativePath}`;
  }

  return new URL(relativePath, new URL(basePath, window.location.href)).toString();
}

export function getPublicAssetUrlMap(paths: Record<string, string>): Record<string, string> {
  return Object.fromEntries(Object.entries(paths).map(([key, value]) => [key, getPublicAssetUrl(value) ?? value]));
}

function isLoopbackHost(hostname: string): boolean {
  return hostname === 'localhost' || hostname === '127.0.0.1' || hostname === '0.0.0.0' || hostname === '[::1]';
}

function isLoopbackUrl(url: string): boolean {
  if (typeof window === 'undefined') return false;
  try {
    return isLoopbackHost(new URL(url, window.location.origin).hostname);
  } catch {
    return false;
  }
}

function isRunningOnLoopback(): boolean {
  return typeof window !== 'undefined' && isLoopbackHost(window.location.hostname);
}

async function fetchJson<T>(path: string): Promise<T | null> {
  try {
    const response = await fetch(path, { cache: 'no-cache' });
    if (!response.ok) return null;
    return (await response.json()) as T;
  } catch {
    return null;
  }
}

function withFallback<T>(value: T[] | null, fallback: T[]): T[] {
  return Array.isArray(value) && value.length > 0 ? value : fallback;
}

function sampleEvenly<T>(items: T[] | undefined, maxItems: number): T[] | undefined {
  if (!Array.isArray(items)) return undefined;
  if (items.length <= maxItems) return items;
  if (maxItems <= 1) return items.slice(0, Math.max(0, maxItems));

  const lastIndex = items.length - 1;
  return Array.from({ length: maxItems }, (_, index) => {
    const sourceIndex = Math.round((index / (maxItems - 1)) * lastIndex);
    return items[sourceIndex];
  });
}

function compactTopologyPayload(topology: TopologyRegion[] | null): TopologyRegion[] | null {
  if (!Array.isArray(topology) || topology.length === 0) return topology;

  return topology.map((item) => {
    const sampledTrajectory = sampleEvenly(item.trajectory, MAX_TOPOLOGY_TRAJECTORY);
    const sampledPoints = sampleEvenly(item.points, MAX_TOPOLOGY_POINTS) ?? sampledTrajectory ?? [];

    return {
      ...item,
      points: sampledPoints,
      ...(sampledTrajectory ? { trajectory: sampledTrajectory } : {})
    };
  });
}

export async function loadSiteData(): Promise<SiteData> {
  const [manifest, regions, encoding, pointClouds, units, probeTracks, stimuli, unitSignalTraces, topology, decoding, decodingModel, encodingPredictions, encodingCustomPredictions] = await Promise.all([
    fetchJson<SiteManifest>(getPublicAssetUrl('/data/site_manifest.json') ?? '/data/site_manifest.json'),
    fetchJson<RegionSummary[]>(getPublicAssetUrl('/data/region_summary.json') ?? '/data/region_summary.json'),
    fetchJson<EncodingMetric[]>(getPublicAssetUrl('/data/encoding_summary.json') ?? '/data/encoding_summary.json'),
    fetchJson<HomePointCloud[]>(getPublicAssetUrl('/data/home_point_clouds.json') ?? '/data/home_point_clouds.json'),
    fetchJson<BrainUnit[]>(getPublicAssetUrl('/data/brain_units.json') ?? '/data/brain_units.json'),
    fetchJson<ProbeTrack[]>(getPublicAssetUrl('/data/probe_tracks.json') ?? '/data/probe_tracks.json'),
    fetchJson<StimulusCondition[]>(getPublicAssetUrl('/data/stimuli.json') ?? '/data/stimuli.json'),
    fetchJson<UnitSignalTrace[]>(getPublicAssetUrl('/data/unit_signal_traces.json') ?? '/data/unit_signal_traces.json'),
    fetchJson<TopologyRegion[]>(getPublicAssetUrl('/data/topology_samples.json') ?? '/data/topology_samples.json'),
    fetchJson<DecodingRegionSchema[]>(getPublicAssetUrl('/data/decoding_schema.json') ?? '/data/decoding_schema.json'),
    fetchJson<DecodingModelMetadata>(getPublicAssetUrl('/data/decoding_model.json') ?? '/data/decoding_model.json'),
    fetchJson<EncodingPredictionSample[]>(getPublicAssetUrl('/data/encoding_predictions.json') ?? '/data/encoding_predictions.json'),
    fetchJson<EncodingCustomPrediction[]>(getPublicAssetUrl('/data/encoding_custom_predictions.json') ?? '/data/encoding_custom_predictions.json')
  ]);

  return {
    manifest: manifest ?? fallbackSiteData.manifest,
    regions: withFallback(regions, fallbackSiteData.regions),
    encoding: withFallback(encoding, fallbackSiteData.encoding),
    pointClouds: withFallback(pointClouds, fallbackSiteData.pointClouds),
    units: withFallback(units, fallbackSiteData.units),
    probeTracks: withFallback(probeTracks, fallbackSiteData.probeTracks),
    stimuli: withFallback(stimuli, fallbackSiteData.stimuli),
    unitSignalTraces: Array.isArray(unitSignalTraces) ? unitSignalTraces : fallbackSiteData.unitSignalTraces,
    topology: withFallback(compactTopologyPayload(topology), fallbackSiteData.topology),
    decoding: withFallback(decoding, fallbackSiteData.decoding),
    decodingModel: decodingModel ?? fallbackSiteData.decodingModel,
    encodingPredictions: withFallback(encodingPredictions, fallbackSiteData.encodingPredictions),
    encodingCustomPredictions: withFallback(encodingCustomPredictions, fallbackSiteData.encodingCustomPredictions)
  };
}

export function getApiBaseUrl(manifest: SiteManifest | null): string | null {
  const fromEnv = import.meta.env.VITE_TOPOLOGY_API_BASE_URL as string | undefined;
  const candidate = fromEnv && fromEnv.trim()
    ? fromEnv.trim()
    : import.meta.env.DEV
      ? 'http://127.0.0.1:8000'
      : manifest?.api.baseUrl;
  if (!candidate) return null;

  const normalized = candidate.replace(/\/$/, '');
  if (!import.meta.env.DEV && !isRunningOnLoopback() && isLoopbackUrl(normalized)) return null;
  return normalized;
}