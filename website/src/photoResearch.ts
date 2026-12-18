import { getPublicAssetUrl } from './dataClient';
import { graphAreas } from './visitorClient';

export type Values = Record<string, number>;
export type Triple = [number, number, number];

export interface PhotoGraph {
  nodes: { id: number; displayXYZ: Triple; diffusion: number[]; pcs: Triple }[];
  edges: { fromId: number; toId: number; length: number }[];
}

export interface Observation {
  sceneId: number;
  coordinates: Values;
  measuredHz: Values;
  predictedHz: Values;
  heldOutEstimateUrl: string;
  visualGalleryTop5: number[];
  allGalleryMatch: number;
}

export interface PhotoResearch {
  dataVersion: string;
  release: string;
  atlasExperiment: string;
  atlasId: string;
  model: {
    experimentName: string;
    regions: string[];
    defaultRegions: string[];
    conditionColumns: string[];
    conditionGroups: {
      region: string;
      mice: number;
      baselineHz: number;
      dimensions: { id: string; label: string; min: number; max: number }[];
    }[];
    responseWindowMs: number[];
  };
  metrics: { mice: number; units: number; photos: number; test_repeats: number; unseen_pixel_skill: number };
  encoding: { region: string; hz_pearson: number; hz_mae: number; pc_pearson: number }[];
  retrieval: { group: string; top1_hits: number; top1: number }[];
  observations: Observation[];
  anchors: number[][];
  graphRegions: string[];
  eligibility: Record<string, { enabled: boolean; mice: number; units: number }>;
  graphs: Record<string, PhotoGraph>;
}

const release = 'photo-response-v1';
export const sceneLabel = (id: number) => String(id).padStart(3, '0');
export const photoAsset = (file: string) => getPublicAssetUrl(`/${release}/${file}`)!;

export function validVector(values: number[], size: number) {
  return Array.isArray(values) && values.length === size && values.every(Number.isFinite);
}

export function validValues(values: Values, keys: string[]) {
  return values && Object.keys(values).length === keys.length && keys.every(key => Number.isFinite(values[key]));
}

export function checkResearch(data: PhotoResearch) {
  const { model, metrics, observations, anchors, graphRegions, graphs, eligibility } = data;
  const { regions, conditionColumns: columns, conditionGroups: groups } = model;
  if (data.release !== release || data.dataVersion !== 'natural-scenes-v1' || model.experimentName !== data.dataVersion ||
      data.atlasExperiment !== 'regional-topology-v1' || !/^[a-f0-9]{64}$/.test(data.atlasId) ||
      metrics.mice !== 31 || metrics.photos !== 118 || observations.length !== metrics.photos || anchors.length !== metrics.photos ||
      regions.length !== 14 || new Set(regions).size !== 14 || columns.length !== 42 || groups.length !== regions.length ||
      graphRegions.join() !== Object.keys(graphAreas).join() || !data.retrieval.some(row => row.group === 'visual_cortex')) {
    throw new Error('Incompatible photo research release');
  }
  regions.forEach((region, index) => {
    const group = groups[index];
    if (group.region !== region || group.dimensions.length !== 3 || group.dimensions.some(({ id }, axis) =>
      id !== `${region}__pc${axis + 1}` || id !== columns[3 * index + axis]) ||
      !data.encoding.some(row => row.region === region && Number.isFinite(row.hz_pearson)) ||
      eligibility[region].enabled !== graphRegions.includes(region)) throw new Error('Invalid regional calibration');
  });
  observations.forEach((row, index) => {
    if (row.sceneId !== index || row.heldOutEstimateUrl !== `held_out_${sceneLabel(index)}.png` ||
        !validValues(row.coordinates, columns) || !validVector(anchors[index], columns.length) ||
        !validValues(row.measuredHz, regions) || !validValues(row.predictedHz, regions) ||
        row.visualGalleryTop5.length !== 5 || !row.visualGalleryTop5.every(id => observations[id])) {
      throw new Error('Invalid photo observation');
    }
  });
  for (const region of graphRegions) {
    const { nodes, edges } = graphs[region];
    const offset = regions.indexOf(region) * 3;
    if (nodes.length !== observations.length || !edges.length || nodes.some((node, index) =>
      node.id !== index || !validVector(node.displayXYZ, 3) || !validVector(node.diffusion, 8) ||
      !validVector(node.pcs, 3) || node.pcs.some((value, axis) => Math.abs(value - anchors[index][offset + axis]) > 1e-6)) ||
      edges.some(({ fromId, toId, length }) => !nodes[fromId] || !nodes[toId] || fromId >= toId || !Number.isFinite(length) || length <= 0)) {
      throw new Error('Invalid regional graph');
    }
  }
  return data;
}

export async function loadResearch(signal: AbortSignal) {
  const response = await fetch(photoAsset('manifest.json'), { signal, cache: 'no-cache' });
  if (!response.ok) throw new Error('Photo data unavailable');
  return checkResearch(await response.json());
}