import { useEffect, useMemo, useRef } from 'react';
import * as THREE from 'three';
import type { Point3D } from '../types';
import { createCircularPointTexture } from '../utils/threePointTexture';

interface StateSpaceScene3DProps {
  points: Point3D[];
  currentFrame?: number;
  color?: string;
  axisLabels?: [string, string, string];
  className?: string;
}

interface NormalizedPoint {
  x: number;
  y: number;
  z: number;
  value: number;
}

interface SceneData {
  normalized: NormalizedPoint[];
  pointPositions: Float32Array;
  pointColors: Float32Array;
  trajectoryPositions: Float32Array;
}

interface AxisLabelSprite {
  sprite: THREE.Sprite;
  material: THREE.SpriteMaterial;
  texture: THREE.CanvasTexture;
}

interface SceneObjects {
  camera: THREE.PerspectiveCamera;
  renderer: THREE.WebGLRenderer;
  group: THREE.Group;
  pointCloud: THREE.Points;
  trajectory: THREE.Line;
  trail: THREE.Line;
  highlight: THREE.Mesh;
  axisLine: THREE.LineSegments;
  labelGroup: THREE.Group;
  pointMaterial: THREE.PointsMaterial;
  trajectoryMaterial: THREE.LineBasicMaterial;
  trailMaterial: THREE.LineBasicMaterial;
  highlightMaterial: THREE.MeshBasicMaterial;
  axisMaterial: THREE.LineBasicMaterial;
  labels: AxisLabelSprite[];
}

const DEFAULT_AXIS_LABELS: [string, string, string] = ['signal 1', 'signal 2', 'signal 3'];
const TRAIL_CAP = 96;
const AXIS_LENGTH = 1.48;

function finiteNumber(value: number | undefined, fallback = 0): number {
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback;
}

function clampIndex(value: number | undefined, length: number): number | null {
  if (typeof value !== 'number' || !Number.isFinite(value) || length <= 0) return null;
  return Math.max(0, Math.min(length - 1, Math.floor(value)));
}

function colorForPoint(baseColor: string, value: number, index: number): THREE.Color {
  const normalizedValue = Math.max(0, Math.min(1, value));
  const phase = (index % 13) / 13;
  return new THREE.Color(baseColor).lerp(new THREE.Color(0xf8f9f8), 0.1 + normalizedValue * 0.16 + phase * 0.04);
}

function buildSceneData(points: Point3D[], color: string): SceneData {
  const raw = points.map((point, index) => ({
    x: finiteNumber(point.x),
    y: finiteNumber(point.y),
    z: finiteNumber(point.z),
    value: finiteNumber(point.value, index / Math.max(points.length - 1, 1))
  }));

  if (raw.length === 0) {
    return {
      normalized: [],
      pointPositions: new Float32Array(0),
      pointColors: new Float32Array(0),
      trajectoryPositions: new Float32Array(0)
    };
  }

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
  const sceneScale = 2.36 / maxSpan;

  const normalized = raw.map((point) => ({
    x: (point.x - centerX) * sceneScale,
    y: (point.y - centerY) * sceneScale,
    z: (point.z - centerZ) * sceneScale,
    value: point.value
  }));

  const pointPositions = new Float32Array(normalized.length * 3);
  const pointColors = new Float32Array(normalized.length * 3);
  const trajectoryPositions = new Float32Array(normalized.length * 3);

  normalized.forEach((point, index) => {
    const positionOffset = index * 3;
    pointPositions[positionOffset] = point.x;
    pointPositions[positionOffset + 1] = point.y;
    pointPositions[positionOffset + 2] = point.z;
    trajectoryPositions[positionOffset] = point.x;
    trajectoryPositions[positionOffset + 1] = point.y;
    trajectoryPositions[positionOffset + 2] = point.z;

    const pointColor = colorForPoint(color, point.value, index);
    pointColors[positionOffset] = pointColor.r;
    pointColors[positionOffset + 1] = pointColor.g;
    pointColors[positionOffset + 2] = pointColor.b;
  });

  return { normalized, pointPositions, pointColors, trajectoryPositions };
}

function replaceGeometry(object: THREE.Points | THREE.Line, geometry: THREE.BufferGeometry): void {
  object.geometry.dispose();
  object.geometry = geometry;
}

function drawRoundedRect(context: CanvasRenderingContext2D, x: number, y: number, width: number, height: number, radius: number): void {
  context.beginPath();
  context.moveTo(x + radius, y);
  context.lineTo(x + width - radius, y);
  context.quadraticCurveTo(x + width, y, x + width, y + radius);
  context.lineTo(x + width, y + height - radius);
  context.quadraticCurveTo(x + width, y + height, x + width - radius, y + height);
  context.lineTo(x + radius, y + height);
  context.quadraticCurveTo(x, y + height, x, y + height - radius);
  context.lineTo(x, y + radius);
  context.quadraticCurveTo(x, y, x + radius, y);
  context.closePath();
}

function createLabelSprite(text: string, color: string, position: THREE.Vector3): AxisLabelSprite {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 92;
  const context = canvas.getContext('2d');

  if (context) {
    context.clearRect(0, 0, canvas.width, canvas.height);
    drawRoundedRect(context, 14, 18, canvas.width - 28, canvas.height - 36, 18);
    context.fillStyle = 'rgba(255, 255, 255, 0.76)';
    context.fill();
    context.strokeStyle = 'rgba(184, 195, 200, 0.72)';
    context.lineWidth = 2;
    context.stroke();
    context.fillStyle = color;
    context.font = '700 30px "Instrument Sans", Arial, sans-serif';
    context.textAlign = 'center';
    context.textBaseline = 'middle';
    context.fillText(text, canvas.width / 2, canvas.height / 2 + 1);
  }

  const texture = new THREE.CanvasTexture(canvas);
  texture.minFilter = THREE.LinearFilter;
  texture.magFilter = THREE.LinearFilter;
  texture.needsUpdate = true;

  const material = new THREE.SpriteMaterial({ map: texture, transparent: true, depthTest: false, depthWrite: false });
  const sprite = new THREE.Sprite(material);
  sprite.position.copy(position);
  sprite.scale.set(0.64, 0.23, 1);

  return { sprite, material, texture };
}

function disposeLabels(objects: SceneObjects): void {
  objects.labels.forEach(({ sprite, material, texture }) => {
    objects.labelGroup.remove(sprite);
    material.dispose();
    texture.dispose();
  });
  objects.labels = [];
}

function buildAxisGeometry(): THREE.BufferGeometry {
  const positions = new Float32Array([
    -AXIS_LENGTH, 0, 0, AXIS_LENGTH, 0, 0,
    0, -AXIS_LENGTH, 0, 0, AXIS_LENGTH, 0,
    0, 0, -AXIS_LENGTH, 0, 0, AXIS_LENGTH
  ]);
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  return geometry;
}

export default function StateSpaceScene3D({
  points,
  currentFrame,
  color = '#4f7f9d',
  axisLabels = DEFAULT_AXIS_LABELS,
  className
}: StateSpaceScene3DProps) {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const sceneRef = useRef<SceneObjects | null>(null);
  const sceneData = useMemo(() => buildSceneData(points, color), [points, color]);
  const axisLabelKey = axisLabels.join('|');

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(46, 1, 0.1, 100);
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setClearColor(0xf8f9f8, 0);
    container.appendChild(renderer.domElement);

    const group = new THREE.Group();
    scene.add(group);

    const axisMaterial = new THREE.LineBasicMaterial({ color: 0x8fa4af, transparent: true, opacity: 0.58 });
    const axisLine = new THREE.LineSegments(buildAxisGeometry(), axisMaterial);
    const labelGroup = new THREE.Group();

    const trajectoryMaterial = new THREE.LineBasicMaterial({ color: new THREE.Color(color), transparent: true, opacity: 0.24 });
    const trailMaterial = new THREE.LineBasicMaterial({ color: new THREE.Color(color), transparent: true, opacity: 0.72 });
    const highlightMaterial = new THREE.MeshBasicMaterial({ color: new THREE.Color(color), transparent: true, opacity: 0.96 });
    const pointTexture = createCircularPointTexture();
    const pointMaterial = new THREE.PointsMaterial({
      vertexColors: true,
      size: 0.03,
      map: pointTexture,
      alphaTest: 0.1,
      transparent: true,
      opacity: 0.72,
      depthWrite: false
    });

    const pointCloud = new THREE.Points(new THREE.BufferGeometry(), pointMaterial);
    const trajectory = new THREE.Line(new THREE.BufferGeometry(), trajectoryMaterial);
    const trailGeometry = new THREE.BufferGeometry();
    trailGeometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(TRAIL_CAP * 3), 3));
    trailGeometry.setDrawRange(0, 0);
    const trail = new THREE.Line(trailGeometry, trailMaterial);
    const highlight = new THREE.Mesh(new THREE.SphereGeometry(0.082, 24, 24), highlightMaterial);
    highlight.visible = false;

    group.add(axisLine);
    group.add(labelGroup);
    group.add(trajectory);
    group.add(trail);
    group.add(pointCloud);
    group.add(highlight);

    sceneRef.current = {
      camera,
      renderer,
      group,
      pointCloud,
      trajectory,
      trail,
      highlight,
      axisLine,
      labelGroup,
      pointMaterial,
      trajectoryMaterial,
      trailMaterial,
      highlightMaterial,
      axisMaterial,
      labels: []
    };

    const resize = () => {
      const width = Math.max(container.clientWidth, 1);
      const height = Math.max(container.clientHeight, 1);
      const aspect = width / height;
      camera.aspect = aspect;
      camera.position.set(2.08, 1.34, aspect < 0.85 ? 5.0 : 4.35);
      camera.lookAt(0, 0, 0);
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
      group.rotation.y = -0.45 + time * 0.08;
      group.rotation.x = -0.14 + Math.sin(time * 0.14) * 0.1;
      highlight.scale.setScalar(1.06 + Math.sin(time * 4.8) * 0.18);
      renderer.render(scene, camera);
    };
    animate();

    return () => {
      window.cancelAnimationFrame(frameId);
      window.removeEventListener('resize', resize);
      const objects = sceneRef.current;
      if (objects) {
        disposeLabels(objects);
        objects.pointCloud.geometry.dispose();
        objects.trajectory.geometry.dispose();
        objects.trail.geometry.dispose();
        objects.highlight.geometry.dispose();
        objects.axisLine.geometry.dispose();
        objects.pointMaterial.dispose();
        objects.trajectoryMaterial.dispose();
        objects.trailMaterial.dispose();
        objects.highlightMaterial.dispose();
        objects.axisMaterial.dispose();
      }
      pointTexture.dispose();
      renderer.dispose();
      renderer.domElement.remove();
      sceneRef.current = null;
    };
  }, []);

  useEffect(() => {
    const objects = sceneRef.current;
    if (!objects) return;

    const pointGeometry = new THREE.BufferGeometry();
    pointGeometry.setAttribute('position', new THREE.BufferAttribute(sceneData.pointPositions, 3));
    pointGeometry.setAttribute('color', new THREE.BufferAttribute(sceneData.pointColors, 3));
    replaceGeometry(objects.pointCloud, pointGeometry);
    objects.pointCloud.visible = sceneData.normalized.length > 0;

    const trajectoryGeometry = new THREE.BufferGeometry();
    trajectoryGeometry.setAttribute('position', new THREE.BufferAttribute(sceneData.trajectoryPositions, 3));
    replaceGeometry(objects.trajectory, trajectoryGeometry);
    objects.trajectory.visible = sceneData.normalized.length > 1;

    const baseColor = new THREE.Color(color);
    objects.trajectoryMaterial.color.copy(baseColor);
    objects.trailMaterial.color.copy(baseColor);
    objects.highlightMaterial.color.copy(baseColor);
  }, [sceneData, color]);

  useEffect(() => {
    const objects = sceneRef.current;
    if (!objects) return;

    disposeLabels(objects);
    const labelColor = new THREE.Color(color).lerp(new THREE.Color(0x151719), 0.34).getStyle();
    const labelPositions = [
      new THREE.Vector3(AXIS_LENGTH + 0.22, 0, 0),
      new THREE.Vector3(0, AXIS_LENGTH + 0.22, 0),
      new THREE.Vector3(0, 0, AXIS_LENGTH + 0.22)
    ];
    objects.labels = axisLabels.map((label, index) => createLabelSprite(label, labelColor, labelPositions[index]));
    objects.labels.forEach(({ sprite }) => objects.labelGroup.add(sprite));
  }, [axisLabelKey, color]);

  useEffect(() => {
    const objects = sceneRef.current;
    if (!objects) return;

    const activeIndex = clampIndex(currentFrame, sceneData.normalized.length);
    if (activeIndex === null) {
      objects.highlight.visible = false;
      objects.trail.geometry.setDrawRange(0, 0);
      return;
    }

    const activePoint = sceneData.normalized[activeIndex];
    objects.highlight.visible = true;
    objects.highlight.position.set(activePoint.x, activePoint.y, activePoint.z);

    const trailStart = Math.max(0, activeIndex - TRAIL_CAP + 1);
    const trailLength = activeIndex - trailStart + 1;
    const positionAttribute = objects.trail.geometry.getAttribute('position') as THREE.BufferAttribute;
    for (let trailIndex = 0; trailIndex < trailLength; trailIndex += 1) {
      const point = sceneData.normalized[trailStart + trailIndex];
      positionAttribute.setXYZ(trailIndex, point.x, point.y, point.z);
    }
    positionAttribute.needsUpdate = true;
    objects.trail.geometry.setDrawRange(0, trailLength);
  }, [currentFrame, sceneData]);

  return <div ref={mountRef} className={className ?? 'state-space-scene'} aria-label="3D neural state space trajectory" />;
}