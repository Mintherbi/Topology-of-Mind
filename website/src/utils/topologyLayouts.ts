import type { Point3D, TopologyFrame } from '../types';
import { pairIndex, sceneLabel, type PhotoResearch, type ResponseGeometry, type Triple } from '../photoResearch';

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
  weight: number;
  repeated: boolean;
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
  axes?: string[];
  references?: number[];
}

interface BuildTopologyLayoutsOptions {
  study: PhotoResearch;
  geometry: ResponseGeometry;
  projectionMode: ProjectionMode;
  region: string;
  epsilon: number;
  repeatedOnly: boolean;
}

interface BuildTopologyPolicyLayoutOptions {
  frames?: TopologyFrame[];
  topologyPoints: Point3D[];
  policy?: string;
  region: string;
}

export const TRIANGLE_CAP = 160;
const SCENE_SPAN = 2.78;

function finiteNumber(value: number | undefined, fallback = 0): number {
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback;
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
  const radius = Math.max(...points.map(point => Math.hypot(point.x - centerX, point.y - centerY, point.z - centerZ)));
  const scale = Math.min(span / maxSpan, 1.64 / Math.max(1e-6, radius));
  return points.map((point) => ({
    ...point,
    x: (point.x - centerX) * scale,
    y: (point.y - centerY) * scale,
    z: (point.z - centerZ) * scale
  }));
}

export function buildTopologyPolicyLayout({ frames = [], topologyPoints, region }: BuildTopologyPolicyLayoutOptions): MorphPoint[] {
  const source = topologyPoints.length ? topologyPoints : frames;
  const values = normalizeValues(source.map(point => finiteNumber(point.value, 0.5)));
  return fitMorphPoints(source.map((point, sourceIndex) => ({
    ...point, region: point.region ?? region, sourceIndex, value: values[sourceIndex]
  })));
}

export function responseDistance(geometry: ResponseGeometry, first: number, second: number) {
  return first === second ? 0 : geometry.distances[pairIndex(geometry.displayXYZ.length, first, second)];
}

function visibleFaces(edges: TopologyEdge[], count: number) {
  const adjacency = Array.from({ length: count }, () => new Set<number>());
  const triangles: TopologyTriangle[] = [];
  for (const edge of edges) {
    for (const other of adjacency[edge.a]) {
      if (adjacency[edge.b].has(other)) {
        triangles.push({ a: edge.a, b: edge.b, c: other });
        if (triangles.length === TRIANGLE_CAP) return triangles;
      }
    }
    adjacency[edge.a].add(edge.b);
    adjacency[edge.b].add(edge.a);
  }
  return triangles;
}

export function buildTopologyStepLayouts({
  study, geometry, region, projectionMode, epsilon, repeatedOnly
}: BuildTopologyLayoutsOptions): Record<TopologyStepKey, StepLayout> {
  const count = geometry.displayXYZ.length;
  const links = new Set(geometry.links);
  const repeated = new Set(geometry.sharedLinks);
  const degree = new Uint16Array(count);
  const sharedDegree = new Uint16Array(count);
  const network: TopologyEdge[] = [];
  const complex: TopologyEdge[] = [];
  let farthest = -1;
  let references: number[] = [];
  for (let first = 0; first < count; first++) {
    for (let second = first + 1; second < count; second++) {
      const id = pairIndex(count, first, second);
      const weight = geometry.distances[id];
      if (weight > farthest) {
        references = [first, second];
        farthest = weight;
      }
      if (weight <= epsilon) complex.push({ a: first, b: second, weight, repeated: false });
      if (!links.has(id)) continue;
      const shared = repeated.has(id);
      degree[first]++;
      degree[second]++;
      if (shared) {
        sharedDegree[first]++;
        sharedDegree[second]++;
      }
      if (!repeatedOnly || shared) network.push({ a: first, b: second, weight, repeated: shared });
    }
  }
  complex.sort((first, second) => first.weight - second.weight);
  const separation = geometry.displayXYZ.map((_, id) => Math.min(...references.map(anchor => responseDistance(geometry, id, anchor))));
  references.push(separation.indexOf(Math.max(...separation)));
  const rate = normalizeValues(geometry.earlyHz);
  const points = (coordinates: number[][], values = rate) => fitMorphPoints(coordinates.map(([x, y, z], sourceIndex) => ({
    x, y, z, sourceIndex, region, value: values[sourceIndex]
  })));
  const offset = study.model.regions.indexOf(region) * 3;
  const projection = projectionMode === 'pca' ? study.anchors.map(row => row.slice(offset, offset + 3)) : geometry.umap;
  const projected = points(projection);
  const fractions = geometry.displayXYZ.map((_, index) => sharedDegree[index] / Math.max(1, degree[index]));
  const state = geometry.displayXYZ.map((_, id) => references.map(anchor => responseDistance(geometry, id, anchor)));
  const signal: Triple[] = rate.map((value, id) => [id / (count - 1), value, 0]);

  return {
    signal: { key: 'signal', points: points(signal) },
    state: { key: 'state', points: points(state), axes: references.map(id => `#${sceneLabel(id)}`), references },
    projection: { key: 'projection', points: projected, axes: projectionMode === 'pca' ? ['PC1', 'PC2', 'PC3'] : ['U1', 'U2', 'U3'] },
    vr: { key: 'vr', points: projected, edges: complex, triangles: visibleFaces(complex, count) },
    topology: { key: 'topology', points: points(geometry.displayXYZ, fractions), edges: network }
  };
}