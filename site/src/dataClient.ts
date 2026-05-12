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
    fetchJson<SiteManifest>('/data/site_manifest.json'),
    fetchJson<RegionSummary[]>('/data/region_summary.json'),
    fetchJson<EncodingMetric[]>('/data/encoding_summary.json'),
    fetchJson<HomePointCloud[]>('/data/home_point_clouds.json'),
    fetchJson<BrainUnit[]>('/data/brain_units.json'),
    fetchJson<ProbeTrack[]>('/data/probe_tracks.json'),
    fetchJson<StimulusCondition[]>('/data/stimuli.json'),
    fetchJson<UnitSignalTrace[]>('/data/unit_signal_traces.json'),
    fetchJson<TopologyRegion[]>('/data/topology_samples.json'),
    fetchJson<DecodingRegionSchema[]>('/data/decoding_schema.json'),
    fetchJson<DecodingModelMetadata>('/data/decoding_model.json'),
    fetchJson<EncodingPredictionSample[]>('/data/encoding_predictions.json'),
    fetchJson<EncodingCustomPrediction[]>('/data/encoding_custom_predictions.json')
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
  if (fromEnv && fromEnv.trim()) return fromEnv.trim().replace(/\/$/, '');
  if (import.meta.env.DEV) return 'http://127.0.0.1:8000';
  return manifest?.api.baseUrl ?? null;
}