import type { Point3D, TopologyFrame } from '../types';

export type TopologyStepKey = 'signal' | 'state' | 'projection' | 'vr' | 'topology';
export type ProjectionMode = 'pca' | 'umap';

export interface MorphPoint {
  x: number;
  y: number;
  z: number;
  value: number;
  region: string;
  sourceIndex: number;
}

export interface TopologyEdge {
  a: number;
  b: number;
  weight?: number;
}

export interface TopologyTriangle {
  a: number;
  b: number;
  c: number;
}

export interface StepLayout {
  key: TopologyStepKey;
  points: MorphPoint[];
  edges?: TopologyEdge[];
  triangles?: TopologyTriangle[];
}

interface SignalChannelLike {
  values: number[];
}

interface BuildTopologyLayoutsOptions {
  frames: TopologyFrame[];
  topologyPoints: Point3D[];
  signalChannels: SignalChannelLike[];
  projectionMode?: ProjectionMode;
  policy?: string;
  region: string;
  epsilon: number;
  vrOriginalIndices?: number[];
}

interface BuildTopologyPolicyLayoutOptions {
  frames?: TopologyFrame[];
  topologyPoints: Point3D[];
  policy?: string;
  region: string;
}

const NODE_CAP = 180;
const EDGE_CAP = 780;
const TRIANGLE_CAP = 160;
const SCENE_SPAN = 2.78;

function finiteNumber(value: number | undefined, fallback = 0): number {
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback;
}

function deterministicJitter(index: number, salt = 0): number {
  const value = Math.sin(index * 12.9898 + salt * 78.233) * 43758.5453;
  return value - Math.floor(value) - 0.5;
}

function sampleIndex(sourceLength: number, index: number, count: number): number {
  if (sourceLength <= 1 || count <= 1) return 0;
  return Math.max(0, Math.min(sourceLength - 1, Math.round((index / (count - 1)) * (sourceLength - 1))));
}

function sampleEvenly<T>(items: T[], maxItems: number): T[] {
  if (items.length <= maxItems) return items;
  if (maxItems <= 1) return items.slice(0, Math.max(0, maxItems));
  const lastIndex = items.length - 1;
  return Array.from({ length: maxItems }, (_, index) => items[Math.round((index / (maxItems - 1)) * lastIndex)]);
}

function normalizeSeries(values: number[], count: number): number[] {
  const sampled = Array.from({ length: count }, (_, index) => finiteNumber(values[sampleIndex(values.length, index, count)], 0));
  if (sampled.length === 0) return [];
  const min = Math.min(...sampled);
  const max = Math.max(...sampled);
  const range = max - min || 1;
  return sampled.map((value) => (value - min) / range);
}

function normalizeValues(values: number[]): number[] {
  if (values.length === 0) return [];
  const min = Math.min(...values);
  const max = Math.max(...values);
  const range = max - min || 1;
  return values.map((value) => (value - min) / range);
}

function fitMorphPoints(points: MorphPoint[], span = SCENE_SPAN): MorphPoint[] {
  if (points.length === 0) return points;
  const minX = Math.min(...points.map((point) => point.x));
  const maxX = Math.max(...points.map((point) => point.x));
  const minY = Math.min(...points.map((point) => point.y));
  const maxY = Math.max(...points.map((point) => point.y));
  const minZ = Math.min(...points.map((point) => point.z));
  const maxZ = Math.max(...points.map((point) => point.z));
  const centerX = (minX + maxX) / 2;
  const centerY = (minY + maxY) / 2;
  const centerZ = (minZ + maxZ) / 2;
  const maxSpan = Math.max(maxX - minX, maxY - minY, maxZ - minZ, 1e-6);
  const scale = span / maxSpan;
  return points.map((point) => ({
    ...point,
    x: (point.x - centerX) * scale,
    y: (point.y - centerY) * scale,
    z: (point.z - centerZ) * scale
  }));
}

function normalizedPointLayout(source: Point3D[], count: number, region: string): MorphPoint[] {
  const fallbackCount = Math.max(count, 1);
  const raw = Array.from({ length: fallbackCount }, (_, index) => {
    const progress = fallbackCount <= 1 ? 0 : index / (fallbackCount - 1);
    const sourcePoint = source.length > 0 ? source[sampleIndex(source.length, index, fallbackCount)] : null;
    const angle = progress * Math.PI * 2;
    return {
      x: finiteNumber(sourcePoint?.x, Math.cos(angle) * (0.6 + progress * 0.28)),
      y: finiteNumber(sourcePoint?.y, Math.sin(angle * 1.4) * 0.72),
      z: finiteNumber(sourcePoint?.z, Math.sin(angle * 2.1) * 0.36),
      value: finiteNumber(sourcePoint?.value, progress),
      region: sourcePoint?.region ?? region,
      sourceIndex: index
    };
  });
  return fitMorphPoints(raw);
}

function buildSignalLayout(frames: TopologyFrame[], signalChannels: SignalChannelLike[], count: number, region: string): MorphPoint[] {
  const normalizedChannels = signalChannels.length > 0
    ? signalChannels.slice(0, 6).map((channel) => normalizeSeries(channel.values, count))
    : [normalizeSeries(frames.map((point, index) => finiteNumber(point.signal ?? point.value, index / Math.max(frames.length - 1, 1))), count)];

  const points = Array.from({ length: count }, (_, index) => {
    const progress = count <= 1 ? 0 : index / (count - 1);
    const values = normalizedChannels.map((channel) => channel[index] ?? 0.5);
    const primary = values.reduce((sum, value) => sum + value, 0) / Math.max(values.length, 1);
    const secondary = values[1] ?? primary;
    return {
      x: -1.48 + progress * 2.96,
      y: (primary - 0.5) * 1.38,
      z: (secondary - 0.5) * 0.34 + Math.sin(progress * Math.PI * 6) * 0.035,
      value: primary,
      region,
      sourceIndex: index
    };
  });

  return fitMorphPoints(points, 2.92);
}

function buildProjectionLayout(base: MorphPoint[], mode: ProjectionMode): MorphPoint[] {
  if (mode === 'umap') {
    const points = base.map((point, index) => {
      const radial = Math.sqrt(point.x * point.x + point.y * point.y);
      const angle = Math.atan2(point.y, point.x) + Math.sin(point.z * 1.7 + index * 0.019) * 0.46;
      const localRadius = 0.72 + radial * 0.58 + Math.sin(index * 0.041) * 0.08;
      return {
        ...point,
        x: Math.cos(angle) * localRadius + Math.sin(point.y * 2.4) * 0.18,
        y: Math.sin(angle * 1.12) * localRadius + Math.cos(point.x * 2.1) * 0.14,
        z: Math.sin(point.x * 1.8 + point.y * 1.2) * 0.34 + point.z * 0.16 + deterministicJitter(index, 13) * 0.04
      };
    });
    return fitMorphPoints(points, 2.84);
  }

  const points = base.map((point, index) => ({
    ...point,
    x: point.x * 1.08 + deterministicJitter(index, 2) * 0.02,
    y: point.y * 1.08 + deterministicJitter(index, 3) * 0.02,
    z: point.z * 0.2 + Math.sin(index * 0.031) * 0.028
  }));
  return fitMorphPoints(points);
}

function buildStateLayout(base: MorphPoint[]): MorphPoint[] {
  return fitMorphPoints(base.map((point, index) => ({
    ...point,
    x: point.x + deterministicJitter(index, 4) * 0.018,
    y: point.y + deterministicJitter(index, 5) * 0.018,
    z: point.z + deterministicJitter(index, 6) * 0.018
  })));
}

function buildCircularTopology(base: MorphPoint[], region: string): MorphPoint[] {
  const order = base
    .map((point, index) => ({ index, value: finiteNumber(point.value, index / Math.max(base.length - 1, 1)) }))
    .sort((first, second) => first.value - second.value || first.index - second.index);
  const points = new Array<MorphPoint>(base.length);
  order.forEach(({ index }, rank) => {
    const progress = order.length <= 1 ? 0 : rank / order.length;
    const angle = progress * Math.PI * 2;
    const radius = 1.08 + Math.sin(angle * 3) * 0.045 + deterministicJitter(index, 7) * 0.025;
    points[index] = {
      ...base[index],
      x: Math.cos(angle) * radius,
      y: Math.sin(angle) * radius,
      z: Math.sin(angle * 2) * 0.18,
      value: progress,
      region
    };
  });
  return points;
}

function buildTransitionTopology(base: MorphPoint[], region: string): MorphPoint[] {
  const points = base.map((point, index) => {
    const progress = base.length <= 1 ? 0 : index / (base.length - 1);
    const flowX = -1.22 + progress * 2.44;
    const flowY = Math.sin(progress * Math.PI * 1.35 - 0.2) * 0.42;
    const sheetY = point.y * 0.74 + flowY;
    return {
      ...point,
      x: point.x * 0.76 + flowX * 0.38,
      y: sheetY,
      z: point.z * 0.2 + Math.sin(progress * Math.PI * 2.2) * 0.23,
      value: progress,
      region
    };
  });
  return fitMorphPoints(points, 2.82);
}

function buildDensityTopology(base: MorphPoint[], region: string): MorphPoint[] {
  const order = base
    .map((point, index) => ({ index, value: finiteNumber(point.value, point.x) }))
    .sort((first, second) => first.value - second.value || first.index - second.index);
  const points = new Array<MorphPoint>(base.length);
  order.forEach(({ index }, rank) => {
    const progress = order.length <= 1 ? 0 : rank / (order.length - 1);
    points[index] = {
      ...base[index],
      x: -1.34 + progress * 2.68,
      y: Math.sin(progress * Math.PI * 4) * 0.18 + deterministicJitter(index, 8) * 0.075,
      z: Math.cos(progress * Math.PI * 2.6) * 0.14 + deterministicJitter(index, 9) * 0.045,
      value: progress,
      region
    };
  });
  return points;
}

function buildPcTopology(base: MorphPoint[], region: string): MorphPoint[] {
  const coordinateValues = normalizeValues(base.map((point, index) => finiteNumber(point.value, index / Math.max(base.length - 1, 1))));
  const points = base.map((point, index) => ({
    ...point,
    x: point.x * 1.04 + deterministicJitter(index, 10) * 0.045,
    y: point.y * 1.04 + deterministicJitter(index, 11) * 0.045,
    z: point.z * 0.9 + deterministicJitter(index, 12) * 0.055,
    value: coordinateValues[index] ?? 0,
    region
  }));
  return fitMorphPoints(points, 2.74);
}

function buildPolicyTopologyLayout(base: MorphPoint[], policy: string | undefined, region: string): MorphPoint[] {
  if (policy === 'circular') return buildCircularTopology(base, region);
  if (policy === 'transition_diffusion_2d') return buildTransitionTopology(base, region);
  if (policy === 'density_diffusion_1d') return buildDensityTopology(base, region);
  return buildPcTopology(base, region);
}

export function buildTopologyPolicyLayout({ frames = [], topologyPoints, policy, region }: BuildTopologyPolicyLayoutOptions): MorphPoint[] {
  const canonicalCount = Math.max(frames.length || 0, topologyPoints.length || 0, 1);
  const topologyBase = normalizedPointLayout(topologyPoints.length > 0 ? topologyPoints : frames, canonicalCount, region);
  return buildPolicyTopologyLayout(topologyBase, policy, region);
}

function sanitizeVrIndices(indices: number[] | undefined, pointCount: number): number[] {
  const requested = Array.isArray(indices) && indices.length > 0 ? indices : Array.from({ length: pointCount }, (_, index) => index);
  const unique = Array.from(new Set(requested.map((index) => Math.floor(index)).filter((index) => index >= 0 && index < pointCount))).sort((a, b) => a - b);
  return sampleEvenly(unique, NODE_CAP);
}

function buildVrComplex(points: MorphPoint[], epsilon: number, originalIndices: number[] | undefined): { edges: TopologyEdge[]; triangles: TopologyTriangle[] } {
  const nodeIndices = sanitizeVrIndices(originalIndices, points.length);
  const threshold = 0.15 + Math.max(0.05, epsilon) * 1.18;
  const edgeCandidates: Array<TopologyEdge & { distance: number }> = [];

  for (let outer = 0; outer < nodeIndices.length; outer += 1) {
    for (let inner = outer + 1; inner < nodeIndices.length; inner += 1) {
      const firstIndex = nodeIndices[outer];
      const secondIndex = nodeIndices[inner];
      const first = points[firstIndex];
      const second = points[secondIndex];
      const deltaX = first.x - second.x;
      const deltaY = first.y - second.y;
      const deltaZ = first.z - second.z;
      const distance = Math.sqrt(deltaX * deltaX + deltaY * deltaY + deltaZ * deltaZ);
      if (distance <= threshold) edgeCandidates.push({ a: firstIndex, b: secondIndex, weight: distance, distance });
    }
  }

  if (edgeCandidates.length === 0) {
    for (let index = 1; index < nodeIndices.length && edgeCandidates.length < Math.min(96, EDGE_CAP); index += 1) {
      edgeCandidates.push({ a: nodeIndices[index - 1], b: nodeIndices[index], weight: 0, distance: 0 });
    }
  }

  const edges = edgeCandidates
    .sort((first, second) => first.distance - second.distance || first.a - second.a || first.b - second.b)
    .slice(0, EDGE_CAP)
    .map(({ a, b, weight }) => ({ a, b, weight }));

  const adjacency = new Map<number, Set<number>>();
  nodeIndices.forEach((index) => adjacency.set(index, new Set<number>()));
  edges.forEach(({ a, b }) => {
    adjacency.get(a)?.add(b);
    adjacency.get(b)?.add(a);
  });

  const triangles: TopologyTriangle[] = [];
  for (const first of nodeIndices) {
    if (triangles.length >= TRIANGLE_CAP) break;
    const neighbors = Array.from(adjacency.get(first) ?? []).filter((neighbor) => neighbor > first).sort((a, b) => a - b);
    for (let outer = 0; outer < neighbors.length && triangles.length < TRIANGLE_CAP; outer += 1) {
      for (let inner = outer + 1; inner < neighbors.length && triangles.length < TRIANGLE_CAP; inner += 1) {
        const second = neighbors[outer];
        const third = neighbors[inner];
        if (adjacency.get(second)?.has(third)) triangles.push({ a: first, b: second, c: third });
      }
    }
  }

  return { edges, triangles };
}

export function buildTopologyStepLayouts({
  frames,
  topologyPoints,
  signalChannels,
  projectionMode = 'pca',
  policy,
  region,
  epsilon,
  vrOriginalIndices
}: BuildTopologyLayoutsOptions): Record<TopologyStepKey, StepLayout> {
  const canonicalCount = Math.max(frames.length || 0, topologyPoints.length || 0, 1);
  const stateBase = normalizedPointLayout(frames.length > 0 ? frames : topologyPoints, canonicalCount, region);
  const topologyBase = normalizedPointLayout(topologyPoints.length > 0 ? topologyPoints : frames, canonicalCount, region);

  const signalPoints = buildSignalLayout(frames, signalChannels, canonicalCount, region);
  const statePoints = buildStateLayout(stateBase);
  const projectionPoints = buildProjectionLayout(topologyBase, projectionMode);
  const vrPoints = fitMorphPoints(projectionPoints.map((point, index) => ({
    ...point,
    x: point.x * 1.02,
    y: point.y * 1.02,
    z: point.z * 0.55 + Math.sin(index * 0.045) * 0.12
  })));
  const topologyPolicyPoints = buildPolicyTopologyLayout(topologyBase, policy, region);
  const complex = buildVrComplex(vrPoints, epsilon, vrOriginalIndices);

  return {
    signal: { key: 'signal', points: signalPoints },
    state: { key: 'state', points: statePoints },
    projection: { key: 'projection', points: projectionPoints },
    vr: { key: 'vr', points: vrPoints, edges: complex.edges, triangles: complex.triangles },
    topology: { key: 'topology', points: topologyPolicyPoints }
  };
}