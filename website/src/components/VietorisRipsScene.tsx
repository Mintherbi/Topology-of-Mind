import { useEffect, useMemo, useRef } from 'react';
import * as THREE from 'three';
import type { Point3D } from '../types';

interface VietorisRipsSceneProps {
  points: Point3D[];
  eps: number;
  currentFrame?: number;
  activeOriginalIndex?: number;
  originalIndices?: number[];
  color?: string;
  className?: string;
}

interface NormalizedPoint {
  x: number;
  y: number;
  z: number;
  value: number;
  sourceIndex: number;
}

interface ComplexData {
  pointPositions: Float32Array;
  pointColors: Float32Array;
  edgePositions: Float32Array;
  trianglePositions: Float32Array;
  trailPositions: Float32Array;
  activePosition: [number, number, number] | null;
  pointCount: number;
  edgeCount: number;
  triangleCount: number;
}

interface SceneObjects {
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  renderer: THREE.WebGLRenderer;
  group: THREE.Group;
  points: THREE.Points;
  edges: THREE.LineSegments;
  triangles: THREE.Mesh;
  trail: THREE.Line;
  highlight: THREE.Mesh;
  pointMaterial: THREE.PointsMaterial;
  edgeMaterial: THREE.LineBasicMaterial;
  triangleMaterial: THREE.MeshBasicMaterial;
  trailMaterial: THREE.LineBasicMaterial;
  highlightMaterial: THREE.MeshBasicMaterial;
}

const NODE_CAP = 180;
const EDGE_CAP = 760;
const TRIANGLE_CAP = 180;
const TRAIL_CAP = 72;

function finiteNumber(value: number | undefined, fallback = 0): number {
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback;
}

function clampIndex(value: number | undefined, length: number): number | null {
  if (typeof value !== 'number' || !Number.isFinite(value) || length <= 0) return null;
  return Math.max(0, Math.min(length - 1, Math.floor(value)));
}

function sampleWindowIndices(length: number, activeIndex: number | null): number[] {
  if (length <= NODE_CAP) return Array.from({ length }, (_, index) => index);

  const indices = new Set<number>();
  const hasActiveIndex = activeIndex !== null && activeIndex >= 0 && activeIndex < length;
  const slots = hasActiveIndex ? NODE_CAP - 1 : NODE_CAP;
  if (hasActiveIndex) indices.add(activeIndex);

  for (let sampleIndex = 0; sampleIndex < slots; sampleIndex += 1) {
    const fraction = slots <= 1 ? 0 : sampleIndex / (slots - 1);
    indices.add(Math.round(fraction * (length - 1)));
  }

  for (let index = 0; indices.size < NODE_CAP && index < length; index += 1) {
    indices.add(index);
  }

  return Array.from(indices).sort((first, second) => first - second).slice(0, NODE_CAP);
}

function colorForPoint(baseColor: string, value: number, index: number): THREE.Color {
  const color = new THREE.Color(baseColor);
  const intensity = 0.82 + Math.max(0, Math.min(1, value)) * 0.28;
  const phase = (index % 9) / 9;
  return color.lerp(new THREE.Color(0xf8f9f8), 0.1 + phase * 0.08).multiplyScalar(intensity);
}

function buildComplexData(
  points: Point3D[],
  eps: number,
  activeWindowIndex: number | null,
  activeOriginalIndex: number | undefined,
  originalIndices: number[] | undefined,
  color: string
): ComplexData {
  const sourceIndices = originalIndices?.length === points.length ? originalIndices : points.map((_, index) => index);
  const activeFromOriginal = clampIndex(activeOriginalIndex, Number.MAX_SAFE_INTEGER);
  const fallbackActiveIndex = activeFromOriginal === null ? null : sourceIndices.findIndex((sourceIndex) => sourceIndex === activeFromOriginal);
  const requestedActiveIndex = activeWindowIndex ?? (fallbackActiveIndex !== null && fallbackActiveIndex >= 0 ? fallbackActiveIndex : null);
  const sampledIndices = sampleWindowIndices(points.length, requestedActiveIndex);

  if (sampledIndices.length === 0) {
    return {
      pointPositions: new Float32Array(0),
      pointColors: new Float32Array(0),
      edgePositions: new Float32Array(0),
      trianglePositions: new Float32Array(0),
      trailPositions: new Float32Array(0),
      activePosition: null,
      pointCount: 0,
      edgeCount: 0,
      triangleCount: 0
    };
  }

  const raw = sampledIndices.map((index) => ({
    x: finiteNumber(points[index].x),
    y: finiteNumber(points[index].y),
    z: finiteNumber(points[index].z),
    value: finiteNumber(points[index].value, index / Math.max(points.length - 1, 1)),
    sourceIndex: sourceIndices[index]
  }));

  const minX = Math.min(...raw.map((point) => point.x));
  const maxX = Math.max(...raw.map((point) => point.x));
  const minY = Math.min(...raw.map((point) => point.y));
  const maxY = Math.max(...raw.map((point) => point.y));
  const minZ = Math.min(...raw.map((point) => point.z));
  const maxZ = Math.max(...raw.map((point) => point.z));
  const centerX = (minX + maxX) / 2;
  const centerY = (minY + maxY) / 2;
  const centerZ = (minZ + maxZ) / 2;
  const maxSpan = Math.max(maxX - minX, maxY - minY, maxZ - minZ, 1e-6);
  const sceneScale = 2.3 / maxSpan;

  const normalized: NormalizedPoint[] = raw.map((point) => ({
    x: (point.x - centerX) * sceneScale,
    y: (point.y - centerY) * sceneScale,
    z: (point.z - centerZ) * sceneScale,
    value: point.value,
    sourceIndex: point.sourceIndex
  }));

  const pointPositions = new Float32Array(normalized.length * 3);
  const pointColors = new Float32Array(normalized.length * 3);
  normalized.forEach((point, index) => {
    pointPositions[index * 3] = point.x;
    pointPositions[index * 3 + 1] = point.y;
    pointPositions[index * 3 + 2] = point.z;
    const pointColor = colorForPoint(color, point.value, index);
    pointColors[index * 3] = pointColor.r;
    pointColors[index * 3 + 1] = pointColor.g;
    pointColors[index * 3 + 2] = pointColor.b;
  });

  const threshold = Math.max(0.02, eps) * 1.22;
  const edgeCandidates: Array<{ first: number; second: number; distance: number }> = [];
  for (let first = 0; first < normalized.length; first += 1) {
    for (let second = first + 1; second < normalized.length; second += 1) {
      const deltaX = normalized[first].x - normalized[second].x;
      const deltaY = normalized[first].y - normalized[second].y;
      const deltaZ = normalized[first].z - normalized[second].z;
      const distance = Math.sqrt(deltaX * deltaX + deltaY * deltaY + deltaZ * deltaZ);
      if (distance <= threshold) edgeCandidates.push({ first, second, distance });
    }
  }
  const edges = edgeCandidates
    .sort((first, second) => first.distance - second.distance || first.first - second.first || first.second - second.second)
    .slice(0, EDGE_CAP);

  const edgePositions = new Float32Array(edges.length * 6);
  const adjacency = Array.from({ length: normalized.length }, () => new Set<number>());
  edges.forEach(({ first, second }, edgeIndex) => {
    const firstPoint = normalized[first];
    const secondPoint = normalized[second];
    edgePositions[edgeIndex * 6] = firstPoint.x;
    edgePositions[edgeIndex * 6 + 1] = firstPoint.y;
    edgePositions[edgeIndex * 6 + 2] = firstPoint.z;
    edgePositions[edgeIndex * 6 + 3] = secondPoint.x;
    edgePositions[edgeIndex * 6 + 4] = secondPoint.y;
    edgePositions[edgeIndex * 6 + 5] = secondPoint.z;
    adjacency[first].add(second);
    adjacency[second].add(first);
  });

  const triangleVertices: number[] = [];
  for (let first = 0; first < normalized.length && triangleVertices.length / 9 < TRIANGLE_CAP; first += 1) {
    const neighbors = Array.from(adjacency[first]).filter((neighbor) => neighbor > first).sort((a, b) => a - b);
    for (let outer = 0; outer < neighbors.length && triangleVertices.length / 9 < TRIANGLE_CAP; outer += 1) {
      for (let inner = outer + 1; inner < neighbors.length && triangleVertices.length / 9 < TRIANGLE_CAP; inner += 1) {
        const second = neighbors[outer];
        const third = neighbors[inner];
        if (!adjacency[second].has(third)) continue;
        [normalized[first], normalized[second], normalized[third]].forEach((point) => {
          triangleVertices.push(point.x, point.y, point.z);
        });
      }
    }
  }

  const activeSampleIndex = requestedActiveIndex === null ? -1 : sampledIndices.indexOf(requestedActiveIndex);
  const activePosition =
    activeSampleIndex >= 0
      ? ([normalized[activeSampleIndex].x, normalized[activeSampleIndex].y, normalized[activeSampleIndex].z] as [number, number, number])
      : null;

  const trailStart = activeSampleIndex >= 0 ? Math.max(0, activeSampleIndex - TRAIL_CAP + 1) : -1;
  const trailPoints = activeSampleIndex >= 0 ? normalized.slice(trailStart, activeSampleIndex + 1) : [];
  const trailPositions = new Float32Array(trailPoints.length * 3);
  trailPoints.forEach((point, index) => {
    trailPositions[index * 3] = point.x;
    trailPositions[index * 3 + 1] = point.y;
    trailPositions[index * 3 + 2] = point.z;
  });

  return {
    pointPositions,
    pointColors,
    edgePositions,
    trianglePositions: new Float32Array(triangleVertices),
    trailPositions,
    activePosition,
    pointCount: normalized.length,
    edgeCount: edges.length,
    triangleCount: triangleVertices.length / 9
  };
}

function replaceGeometry(target: THREE.Points | THREE.LineSegments | THREE.Line | THREE.Mesh, geometry: THREE.BufferGeometry): void {
  target.geometry.dispose();
  target.geometry = geometry;
}

export default function VietorisRipsScene({
  points,
  eps,
  currentFrame,
  activeOriginalIndex,
  originalIndices,
  color = '#29465a',
  className
}: VietorisRipsSceneProps) {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const sceneRef = useRef<SceneObjects | null>(null);
  const activeWindowIndex = clampIndex(currentFrame, points.length);
  const complex = useMemo(
    () => buildComplexData(points, eps, activeWindowIndex, activeOriginalIndex, originalIndices, color),
    [points, eps, activeWindowIndex, activeOriginalIndex, originalIndices, color]
  );

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(48, 1, 0.1, 100);
    camera.position.set(0.18, 0.12, 4.25);

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setClearColor(0xf8f9f8, 0);
    container.appendChild(renderer.domElement);

    const group = new THREE.Group();
    scene.add(group);

    const pointMaterial = new THREE.PointsMaterial({
      vertexColors: true,
      size: 0.047,
      transparent: true,
      opacity: 0.92,
      depthWrite: false
    });
    const edgeMaterial = new THREE.LineBasicMaterial({
      color: new THREE.Color(color).lerp(new THREE.Color(0x8fa4af), 0.42),
      transparent: true,
      opacity: 0.26
    });
    const triangleMaterial = new THREE.MeshBasicMaterial({
      color: new THREE.Color(color),
      transparent: true,
      opacity: 0.08,
      side: THREE.DoubleSide,
      depthWrite: false
    });
    const trailMaterial = new THREE.LineBasicMaterial({ color: new THREE.Color(color), transparent: true, opacity: 0.54 });
    const highlightMaterial = new THREE.MeshBasicMaterial({ color: new THREE.Color(color), transparent: true, opacity: 0.96 });

    const pointsMesh = new THREE.Points(new THREE.BufferGeometry(), pointMaterial);
    const edgesMesh = new THREE.LineSegments(new THREE.BufferGeometry(), edgeMaterial);
    const triangleMesh = new THREE.Mesh(new THREE.BufferGeometry(), triangleMaterial);
    const trail = new THREE.Line(new THREE.BufferGeometry(), trailMaterial);
    const highlight = new THREE.Mesh(new THREE.SphereGeometry(0.075, 24, 24), highlightMaterial);
    highlight.visible = false;

    group.add(triangleMesh);
    group.add(edgesMesh);
    group.add(trail);
    group.add(pointsMesh);
    group.add(highlight);

    sceneRef.current = {
      scene,
      camera,
      renderer,
      group,
      points: pointsMesh,
      edges: edgesMesh,
      triangles: triangleMesh,
      trail,
      highlight,
      pointMaterial,
      edgeMaterial,
      triangleMaterial,
      trailMaterial,
      highlightMaterial
    };

    const resize = () => {
      const width = Math.max(container.clientWidth, 1);
      const height = Math.max(container.clientHeight, 1);
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
      renderer.setSize(width, height, false);
    };
    resize();
    window.addEventListener('resize', resize);

    let frameId = 0;
    const clock = new THREE.Clock();
    const animate = () => {
      frameId = window.requestAnimationFrame(animate);
      const time = clock.getElapsedTime();
      group.rotation.y = time * 0.09;
      group.rotation.x = Math.sin(time * 0.14) * 0.18;
      highlight.scale.setScalar(1.05 + Math.sin(time * 4.8) * 0.2);
      renderer.render(scene, camera);
    };
    animate();

    return () => {
      window.cancelAnimationFrame(frameId);
      window.removeEventListener('resize', resize);
      pointsMesh.geometry.dispose();
      edgesMesh.geometry.dispose();
      triangleMesh.geometry.dispose();
      trail.geometry.dispose();
      pointMaterial.dispose();
      edgeMaterial.dispose();
      triangleMaterial.dispose();
      trailMaterial.dispose();
      highlight.geometry.dispose();
      highlightMaterial.dispose();
      renderer.dispose();
      renderer.domElement.remove();
      sceneRef.current = null;
    };
  }, []);

  useEffect(() => {
    const objects = sceneRef.current;
    if (!objects) return;

    const pointGeometry = new THREE.BufferGeometry();
    pointGeometry.setAttribute('position', new THREE.BufferAttribute(complex.pointPositions, 3));
    pointGeometry.setAttribute('color', new THREE.BufferAttribute(complex.pointColors, 3));
    replaceGeometry(objects.points, pointGeometry);
    objects.points.visible = complex.pointCount > 0;

    const edgeGeometry = new THREE.BufferGeometry();
    edgeGeometry.setAttribute('position', new THREE.BufferAttribute(complex.edgePositions, 3));
    replaceGeometry(objects.edges, edgeGeometry);
    objects.edges.visible = complex.edgeCount > 0;

    const triangleGeometry = new THREE.BufferGeometry();
    triangleGeometry.setAttribute('position', new THREE.BufferAttribute(complex.trianglePositions, 3));
    replaceGeometry(objects.triangles, triangleGeometry);
    objects.triangles.visible = complex.triangleCount > 0;

    const trailGeometry = new THREE.BufferGeometry();
    trailGeometry.setAttribute('position', new THREE.BufferAttribute(complex.trailPositions, 3));
    replaceGeometry(objects.trail, trailGeometry);
    objects.trail.visible = complex.trailPositions.length > 3;

    const baseColor = new THREE.Color(color);
    objects.edgeMaterial.color.copy(baseColor.clone().lerp(new THREE.Color(0x8fa4af), 0.42));
    objects.triangleMaterial.color.copy(baseColor);
    objects.trailMaterial.color.copy(baseColor);
    objects.highlightMaterial.color.copy(baseColor);

    if (complex.activePosition) {
      objects.highlight.visible = true;
      objects.highlight.position.set(...complex.activePosition);
    } else {
      objects.highlight.visible = false;
    }
  }, [complex, color]);

  return <div ref={mountRef} className={className ?? 'scene-fill'} aria-label="Time-windowed 3D Vietoris-Rips complex" />;
}