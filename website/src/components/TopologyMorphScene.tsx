import { useEffect, useEffectEvent, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { Droplet, Minus, Orbit, Plus, RotateCcw } from 'lucide-react';
import { glassMaterial, responseSurface } from '../utils/responseSurface';
import { TRIANGLE_CAP, type StepLayout, type TopologyStepKey } from '../utils/topologyLayouts';
import { createCircularPointTexture } from '../utils/threePointTexture';

interface TopologyMorphSceneProps {
  layouts: Record<TopologyStepKey, StepLayout>;
  activeStep: TopologyStepKey;
  currentFrame: number;
  onSelect: (id: number) => void;
  paused: boolean;
  color: string;
  className?: string;
  transitionDurationMs?: number;
}

interface TransitionState {
  active: boolean;
  startTime: number;
  duration: number;
  fromKey: TopologyStepKey;
  targetKey: TopologyStepKey;
}

interface AxisLabelSprite {
  sprite: THREE.Sprite;
  material: THREE.SpriteMaterial;
  texture: THREE.CanvasTexture;
  canvas: HTMLCanvasElement;
  context: CanvasRenderingContext2D | null;
}

interface PcAxisVisual {
  line: THREE.Line;
  lineGeometry: THREE.BufferGeometry;
  lineMaterial: THREE.LineBasicMaterial;
  head: THREE.Mesh;
  headGeometry: THREE.ConeGeometry;
  headMaterial: THREE.MeshBasicMaterial;
  label: AxisLabelSprite;
}

interface SceneObjects {
  scene: THREE.Scene;
  camera: THREE.OrthographicCamera;
  renderer: THREE.WebGLRenderer;
  group: THREE.Group;
  axisGroup: THREE.Group;
  axisLine: THREE.LineSegments;
  axisGeometry: THREE.BufferGeometry;
  axisMaterial: THREE.LineBasicMaterial;
  axisLabels: AxisLabelSprite[];
  pcAxisGroup: THREE.Group;
  pcAxes: PcAxisVisual[];
  pointCloud: THREE.Points;
  pointsGeometry: THREE.BufferGeometry;
  pointMaterial: THREE.PointsMaterial;
  edges: THREE.LineSegments;
  edgeGeometry: THREE.BufferGeometry;
  edgeMaterial: THREE.LineBasicMaterial;
  triangles: THREE.Mesh;
  triangleGeometry: THREE.BufferGeometry;
  triangleMaterial: THREE.MeshBasicMaterial;
  highlight: THREE.Mesh;
  highlightMaterial: THREE.MeshBasicMaterial;
  highlightGeometry: THREE.SphereGeometry;
}

const STATE_AXIS_LENGTH = 1.46;
const PC_AXIS_LENGTH = 1.42;
const PC_HEAD_HEIGHT = 0.14;
const PC_AXIS_DIRECTIONS = [
  new THREE.Vector3(1, 0, 0),
  new THREE.Vector3(0, 1, 0),
  new THREE.Vector3(0, 0, 1)
];
const PC_AXIS_COLORS = [0x29465a, 0x8c7760, 0x5f7c68];
const TOPOLOGY_COORDINATE_STOPS = [
  { at: 0, color: 0x29465a },
  { at: 0.25, color: 0x4f7f9d },
  { at: 0.5, color: 0x5f7c68 },
  { at: 0.75, color: 0xc2a15f },
  { at: 1, color: 0x9a5f55 }
];

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function easeInOut(value: number): number {
  return value < 0.5 ? 4 * value * value * value : 1 - Math.pow(-2 * value + 2, 3) / 2;
}

function layoutSignature(layout: StepLayout): string {
  return JSON.stringify([layout.key, layout.axes, layout.points]);
}

function positionsFromLayout(layout: StepLayout): Float32Array {
  const positions = new Float32Array(layout.points.length * 3);
  layout.points.forEach((point, index) => {
    const offset = index * 3;
    positions[offset] = point.x;
    positions[offset + 1] = point.y;
    positions[offset + 2] = point.z;
  });
  return positions;
}

function coordinateGradientColor(value: number): THREE.Color {
  const normalizedValue = clamp(value, 0, 1);
  let lowerStop = TOPOLOGY_COORDINATE_STOPS[0];
  for (let stopIndex = 1; stopIndex < TOPOLOGY_COORDINATE_STOPS.length; stopIndex += 1) {
    const upperStop = TOPOLOGY_COORDINATE_STOPS[stopIndex];
    if (normalizedValue <= upperStop.at) {
      const localProgress = (normalizedValue - lowerStop.at) / Math.max(upperStop.at - lowerStop.at, 1e-6);
      return new THREE.Color(lowerStop.color).lerp(new THREE.Color(upperStop.color), localProgress);
    }
    lowerStop = upperStop;
  }
  return new THREE.Color(TOPOLOGY_COORDINATE_STOPS[TOPOLOGY_COORDINATE_STOPS.length - 1].color);
}

function colorForPoint(baseColor: string, value: number, layoutKey: TopologyStepKey): THREE.Color {
  if (layoutKey === 'topology') return coordinateGradientColor(value);
  return new THREE.Color(baseColor).lerp(new THREE.Color(0x66c9bb), clamp(value, 0, 1));
}

function createPointGeometry(layout: StepLayout, color: string): THREE.BufferGeometry {
  const geometry = new THREE.BufferGeometry();
  const positions = positionsFromLayout(layout);
  const colors = new Float32Array(layout.points.length * 3);
  const sizes = new Float32Array(layout.points.length);

  layout.points.forEach((point, index) => {
    const pointColor = colorForPoint(color, point.value, layout.key);
    const offset = index * 3;
    colors[offset] = pointColor.r;
    colors[offset + 1] = pointColor.g;
    colors[offset + 2] = pointColor.b;
    sizes[index] = 1;
  });

  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geometry.setAttribute('size', new THREE.BufferAttribute(sizes, 1));
  return geometry;
}

function updatePointColors(objects: SceneObjects, layout: StepLayout, color: string): void {
  const colorAttr = objects.pointCloud.geometry.getAttribute('color') as THREE.BufferAttribute | undefined;
  if (!colorAttr || colorAttr.count !== layout.points.length) return;
  layout.points.forEach((point, index) => {
    const pointColor = colorForPoint(color, point.value, layout.key);
    colorAttr.setXYZ(index, pointColor.r, pointColor.g, pointColor.b);
  });
  colorAttr.needsUpdate = true;
}

function replacePointGeometry(objects: SceneObjects, layout: StepLayout, color: string): void {
  const geometry = createPointGeometry(layout, color);
  objects.pointCloud.geometry.dispose();
  objects.pointCloud.geometry = geometry;
  objects.pointsGeometry = geometry;
}

function indexGeometry(capacity: number) {
  const geometry = new THREE.BufferGeometry();
  geometry.setIndex(new THREE.BufferAttribute(new Uint16Array(capacity), 1).setUsage(THREE.DynamicDrawUsage));
  geometry.setDrawRange(0, 0);
  return geometry;
}

function buildStateAxisGeometry(): THREE.BufferGeometry {
  const length = STATE_AXIS_LENGTH;
  const positions = new Float32Array([
    -length, 0, 0, length, 0, 0,
    0, -length, 0, 0, length, 0,
    0, 0, -length, 0, 0, length
  ]);
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  return geometry;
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

function drawAxisLabel(canvas: HTMLCanvasElement, text: string) {
  const context = canvas.getContext('2d');
  if (context) {
    context.clearRect(0, 0, canvas.width, canvas.height);
    drawRoundedRect(context, 14, 16, canvas.width - 28, canvas.height - 32, 16);
    context.fillStyle = 'rgba(248, 249, 248, 0.74)';
    context.fill();
    context.strokeStyle = 'rgba(95, 127, 146, 0.22)';
    context.lineWidth = 1;
    context.stroke();
    context.fillStyle = '#29465a';
    context.font = '700 34px "Instrument Sans", sans-serif';
    context.textAlign = 'center';
    context.textBaseline = 'middle';
    context.fillText(text, canvas.width / 2, canvas.height / 2 + 1);
  }
}

function createAxisLabelSprite(text: string, position: THREE.Vector3): AxisLabelSprite {
  const canvas = document.createElement('canvas');
  canvas.width = 192;
  canvas.height = 72;
  const context = canvas.getContext('2d');
  drawAxisLabel(canvas, text);
  const texture = new THREE.CanvasTexture(canvas);
  texture.minFilter = THREE.LinearFilter;
  texture.magFilter = THREE.LinearFilter;
  texture.needsUpdate = true;

  const material = new THREE.SpriteMaterial({ map: texture, transparent: true, opacity: 0, depthTest: false, depthWrite: false });
  const sprite = new THREE.Sprite(material);
  sprite.position.copy(position);
  sprite.scale.set(0.42, 0.16, 1);

  return { sprite, material, texture, canvas, context };
}

function createStateAxisLabels(labels: string[]): AxisLabelSprite[] {
  const offset = STATE_AXIS_LENGTH + 0.18;
  return [
    createAxisLabelSprite(labels[0], new THREE.Vector3(offset, 0, 0)),
    createAxisLabelSprite(labels[1], new THREE.Vector3(0, offset, 0)),
    createAxisLabelSprite(labels[2], new THREE.Vector3(0, 0, offset))
  ];
}

function createPcAxisVisual(text: string, colorHex: number): PcAxisVisual {
  const lineGeometry = new THREE.BufferGeometry();
  lineGeometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(6), 3));
  const lineMaterial = new THREE.LineBasicMaterial({ color: colorHex, transparent: true, opacity: 0, depthTest: false, depthWrite: false });
  const line = new THREE.Line(lineGeometry, lineMaterial);

  const headGeometry = new THREE.ConeGeometry(0.046, PC_HEAD_HEIGHT, 24);
  const headMaterial = new THREE.MeshBasicMaterial({ color: colorHex, transparent: true, opacity: 0, depthTest: false, depthWrite: false });
  const head = new THREE.Mesh(headGeometry, headMaterial);

  const label = createAxisLabelSprite(text, new THREE.Vector3());
  label.sprite.scale.set(0.36, 0.14, 1);
  return { line, lineGeometry, lineMaterial, head, headGeometry, headMaterial, label };
}

function createPcAxes(labels: string[]): PcAxisVisual[] {
  return labels.map((label, index) => createPcAxisVisual(label, PC_AXIS_COLORS[index]));
}

function updatePcAxes(objects: SceneObjects, opacity: number): void {
  const visibleOpacity = clamp(opacity, 0, 1);
  objects.pcAxisGroup.visible = visibleOpacity > 0.01;
  if (!objects.pcAxisGroup.visible) return;

  objects.pcAxes.forEach((axis, index) => {
    const direction = PC_AXIS_DIRECTIONS[index];
    const start = direction.clone().multiplyScalar(-PC_AXIS_LENGTH);
    const end = direction.clone().multiplyScalar(PC_AXIS_LENGTH);
    const positionAttr = axis.line.geometry.getAttribute('position') as THREE.BufferAttribute;
    positionAttr.setXYZ(0, start.x, start.y, start.z);
    positionAttr.setXYZ(1, end.x, end.y, end.z);
    positionAttr.needsUpdate = true;

    axis.lineMaterial.opacity = visibleOpacity * 0.72;
    axis.headMaterial.opacity = visibleOpacity * 0.88;
    axis.head.visible = visibleOpacity > 0.01;
    axis.head.position.copy(end).addScaledVector(direction, -PC_HEAD_HEIGHT * 0.5);
    axis.head.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), direction);
    axis.label.sprite.position.copy(end).addScaledVector(direction, 0.18);
    axis.label.material.opacity = visibleOpacity * 0.94;
  });
}

function updateStateAxes(objects: SceneObjects, opacity: number): void {
  const visibleOpacity = clamp(opacity, 0, 1);
  objects.axisGroup.visible = visibleOpacity > 0.01;
  objects.axisMaterial.opacity = visibleOpacity * 0.46;
  objects.axisLabels.forEach(({ material }) => {
    material.opacity = visibleOpacity * 0.92;
  });
}

export default function TopologyMorphScene({
  layouts,
  activeStep,
  currentFrame,
  onSelect,
  paused,
  color,
  className,
  transitionDurationMs = 520
}: TopologyMorphSceneProps) {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const glassRef = useRef<THREE.Mesh<THREE.BufferGeometry, THREE.ShaderMaterial> | null>(null);
  const [showGlass, setShowGlass] = useState(true);
  const [rotating, setRotating] = useState(() => !window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  const [zoom, setZoom] = useState(1);
  const view = useEffectEvent(() => ({ rotating, paused, zoom, onSelect }));
  const sceneRef = useRef<SceneObjects | null>(null);
  const layoutsRef = useRef(layouts);
  const activeStepRef = useRef<TopologyStepKey>(activeStep);
  const currentFrameRef = useRef(currentFrame);
  const colorRef = useRef(color);
  const currentPositionsRef = useRef<Float32Array>(positionsFromLayout(layouts[activeStep]));
  const startPositionsRef = useRef<Float32Array>(currentPositionsRef.current.slice());
  const targetPositionsRef = useRef<Float32Array>(currentPositionsRef.current.slice());
  const lastSignatureRef = useRef(layoutSignature(layouts[activeStep]));
  const transitionRef = useRef<TransitionState>({
    active: false,
    startTime: 0,
    duration: transitionDurationMs,
    fromKey: activeStep,
    targetKey: activeStep
  });

  const beginTransition = (nextStep: TopologyStepKey, layout: StepLayout) => {
    const objects = sceneRef.current;
    const nextPositions = positionsFromLayout(layout);
    const previousPositions = currentPositionsRef.current.length === nextPositions.length ? currentPositionsRef.current.slice() : nextPositions.slice();

    if (objects && objects.pointCloud.geometry.getAttribute('position')?.count !== layout.points.length) {
      replacePointGeometry(objects, layout, colorRef.current);
    } else if (objects) {
      updatePointColors(objects, layout, colorRef.current);
    }

    startPositionsRef.current = previousPositions;
    targetPositionsRef.current = nextPositions;
    if (currentPositionsRef.current.length !== nextPositions.length) currentPositionsRef.current = nextPositions.slice();
    transitionRef.current = {
      active: true,
      startTime: performance.now(),
      duration: transitionDurationMs,
      fromKey: activeStepRef.current,
      targetKey: nextStep
    };
    activeStepRef.current = nextStep;
  };

  useEffect(() => {
    currentFrameRef.current = currentFrame;
  }, [currentFrame]);

  useEffect(() => {
    colorRef.current = color;
    const objects = sceneRef.current;
    if (objects) {
      updatePointColors(objects, layoutsRef.current[activeStepRef.current], color);
      const baseColor = new THREE.Color(color);
      objects.edgeMaterial.color.copy(baseColor.clone().lerp(new THREE.Color(0x8fa4af), 0.42));
      objects.triangleMaterial.color.copy(baseColor);
      objects.axisMaterial.color.copy(baseColor.clone().lerp(new THREE.Color(0x2f3e46), 0.5));
    }
  }, [color]);

  useEffect(() => {
    const previous = layoutsRef.current;
    const objects = sceneRef.current;
    if (objects) {
      for (const step of ['state', 'projection'] as const) {
        const labels = step === 'state' ? objects.axisLabels : objects.pcAxes.map(axis => axis.label);
        layouts[step].axes?.forEach((text, index) => {
          if (text !== previous[step].axes?.[index]) {
            drawAxisLabel(labels[index].canvas, text);
            labels[index].texture.needsUpdate = true;
          }
        });
      }
    }
    layoutsRef.current = layouts;
    const activeLayout = layouts[activeStep];
    const signature = layoutSignature(activeLayout);
    if (signature !== lastSignatureRef.current) {
      lastSignatureRef.current = signature;
      beginTransition(activeStep, activeLayout);
    }
  }, [layouts, activeStep]);

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const initialLayout = layoutsRef.current[activeStepRef.current];
    const scene = new THREE.Scene();
    const camera = new THREE.OrthographicCamera(-2, 2, 2, -2, 0.1, 100);
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'low-power' });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setClearColor(0xf8f9f8, 0);
    container.appendChild(renderer.domElement);
    const surface = renderer.domElement;
    camera.position.set(2.4, 1.2, 6);
    const controls = new OrbitControls(camera, surface);
    controlsRef.current = controls;
    controls.enablePan = false;
    controls.enableZoom = false;
    controls.enableDamping = true;
    controls.autoRotateSpeed = .5;
    controls.saveState();

    const group = new THREE.Group();
    scene.add(group);

    const axisGroup = new THREE.Group();
    axisGroup.visible = false;
    const axisGeometry = buildStateAxisGeometry();
    const axisMaterial = new THREE.LineBasicMaterial({
      color: new THREE.Color(colorRef.current).lerp(new THREE.Color(0x2f3e46), 0.5),
      transparent: true,
      opacity: 0,
      depthTest: false,
      depthWrite: false
    });
    const axisLine = new THREE.LineSegments(axisGeometry, axisMaterial);
    const axisLabels = createStateAxisLabels(layoutsRef.current.state.axes!);
    axisGroup.add(axisLine);
    axisLabels.forEach(({ sprite }) => axisGroup.add(sprite));

    const pcAxisGroup = new THREE.Group();
    pcAxisGroup.visible = false;
    const pcAxes = createPcAxes(layoutsRef.current.projection.axes!);
    pcAxes.forEach(({ line, head, label }) => {
      pcAxisGroup.add(line);
      pcAxisGroup.add(head);
      pcAxisGroup.add(label.sprite);
    });

    const pointsGeometry = createPointGeometry(initialLayout, colorRef.current);
    const pointTexture = createCircularPointTexture();
    const pointMaterial = new THREE.PointsMaterial({
      vertexColors: true,
      size: 9,
      sizeAttenuation: false,
      map: pointTexture,
      alphaTest: 0.1,
      transparent: true,
      opacity: 0.88,
      depthWrite: false
    });
    const pointCloud = new THREE.Points(pointsGeometry, pointMaterial);

    const count = initialLayout.points.length;
    const edgeGeometry = indexGeometry(count * (count - 1));
    const edgeMaterial = new THREE.LineBasicMaterial({
      color: new THREE.Color(colorRef.current).lerp(new THREE.Color(0x8fa4af), 0.42),
      transparent: true,
      opacity: 0
    });
    const edges = new THREE.LineSegments(edgeGeometry, edgeMaterial);
    const focusEdges = new THREE.LineSegments(indexGeometry(2 * count), new THREE.LineBasicMaterial({
      color: 0xdb5327, transparent: true, opacity: .92, depthTest: false, depthWrite: false
    }));
    focusEdges.renderOrder = 1;
    group.add(focusEdges);

    const triangleGeometry = indexGeometry(3 * TRIANGLE_CAP);
    const triangleMaterial = new THREE.MeshBasicMaterial({
      color: new THREE.Color(colorRef.current),
      transparent: true,
      opacity: 0,
      side: THREE.DoubleSide,
      depthWrite: false
    });
    const triangles = new THREE.Mesh(triangleGeometry, triangleMaterial);

    const highlightGeometry = new THREE.SphereGeometry(0.066, 24, 24);
    const highlightMaterial = new THREE.MeshBasicMaterial({ color: 0xe45025, transparent: true, depthTest: false, opacity: 0.96 });
    const highlight = new THREE.Mesh(highlightGeometry, highlightMaterial);
    highlight.renderOrder = 2;
    highlight.visible = false;

    group.add(triangles);
    group.add(edges);
    group.add(axisGroup);
    group.add(pcAxisGroup);
    group.add(pointCloud);
    group.add(highlight);

    sceneRef.current = {
      scene,
      camera,
      renderer,
      group,
      axisGroup,
      axisLine,
      axisGeometry,
      axisMaterial,
      axisLabels,
      pcAxisGroup,
      pcAxes,
      pointCloud,
      pointsGeometry,
      pointMaterial,
      edges,
      edgeGeometry,
      edgeMaterial,
      triangles,
      triangleGeometry,
      triangleMaterial,
      highlight,
      highlightMaterial,
      highlightGeometry
    };

    const resize = () => {
      const width = Math.max(container.clientWidth, 1);
      const height = Math.max(container.clientHeight, 1);
      const aspect = width / height;
      const extent = 1.86 / Math.min(1, aspect);
      Object.assign(camera, { left: -extent * aspect, right: extent * aspect, top: extent, bottom: -extent });
      camera.updateProjectionMatrix();
      const pixel = 2 * extent / height;
      for (const label of [...axisLabels, ...pcAxes.map(axis => axis.label)]) {
        label.sprite.scale.set(62 * pixel, 23.25 * pixel, 1);
        label.sprite.position.setLength(Math.min(1.62, Math.max(1.3, 1.86 - 31 * pixel)));
      }
      pointMaterial.size = Math.max(6.5, Math.min(11, Math.min(width, height) / 51));
      renderer.setSize(width, height, false);
    };
    resize();
    const observer = new ResizeObserver(resize);
    observer.observe(container);

    let down: PointerEvent | null = null;
    surface.onpointerdown = event => {
      down = event.isPrimary && event.button === 0 ? event : null;
    };
    surface.onpointercancel = () => { down = null; };
    surface.onpointerup = event => {
      const start = down;
      down = null;
      if (!start || start.pointerId !== event.pointerId) return;
      if (Math.hypot(start.clientX - event.clientX, start.clientY - event.clientY) > 5) {
        setRotating(false);
        return;
      }
      const rect = surface.getBoundingClientRect();
      const projected = new THREE.Vector3();
      let nearest = -1;
      let limit = event.pointerType === 'touch' ? 22 : 14;
      const positions = currentPositionsRef.current;
      for (let offset = 0; offset < positions.length; offset += 3) {
        projected.fromArray(positions, offset).project(camera);
        const distance = Math.hypot(rect.left + (1 + projected.x) * rect.width / 2 - event.clientX,
          rect.top + (1 - projected.y) * rect.height / 2 - event.clientY);
        if (distance < limit) {
          nearest = offset / 3;
          limit = distance;
        }
      }
      if (nearest !== -1) view().onSelect(layoutsRef.current[activeStepRef.current].points[nearest].sourceIndex);
    };

    let frameId = 0;
    const clock = new THREE.Clock();

    let displayed: StepLayout | undefined;
    let focused = -1;
    const setIndices = (geometry: THREE.BufferGeometry, indices: number[]) => {
      geometry.setAttribute('position', pointCloud.geometry.getAttribute('position'));
      const buffer = geometry.getIndex()!;
      buffer.array.set(indices);
      buffer.needsUpdate = true;
      geometry.setDrawRange(0, indices.length);
    };
    const updateComplex = (objects: SceneObjects, layout: StepLayout, opacity: number) => {
      const selected = currentFrameRef.current;
      const links = layout.edges ?? [];
      const faces = layout.triangles ?? [];
      if (displayed !== layout) {
        setIndices(objects.edgeGeometry, links.flatMap(edge => [edge.a, edge.b]));
        setIndices(objects.triangleGeometry, faces.flatMap(face => [face.a, face.b, face.c]));
      }
      if (displayed !== layout || focused !== selected) {
        const neighbors = links.filter(edge => edge.a === selected || edge.b === selected);
        setIndices(focusEdges.geometry, neighbors.flatMap(edge => [edge.a, edge.b]));
        displayed = layout;
        focused = selected;
      }
      objects.edges.visible = links.length > 0 && opacity > 0;
      focusEdges.visible = objects.edges.visible;
      objects.triangles.visible = faces.length > 0 && opacity > 0;
      objects.edgeMaterial.opacity = opacity * Math.min(.42, 170 / Math.max(1, links.length));
      objects.triangleMaterial.opacity = opacity * .09;
      focusEdges.material.opacity = opacity * .92;
    };

    const updatePointOpacity = (objects: SceneObjects) => {
      const transition = transitionRef.current;
      let visibility = activeStepRef.current === 'signal' ? 0 : 1;
      if (transition.active) {
        const progress = clamp((performance.now() - transition.startTime) / transition.duration, 0, 1);
        const eased = easeInOut(progress);
        if (transition.fromKey === 'signal') visibility = eased;
        else if (transition.targetKey === 'signal') visibility = 1 - eased;
      }
      objects.pointMaterial.opacity = 0.88 * visibility;
      objects.highlightMaterial.opacity = 0.96 * visibility;
    };

    const updateHighlight = (objects: SceneObjects, elapsedTime: number) => {
      const pointCount = currentPositionsRef.current.length / 3;
      if (pointCount <= 0) {
        objects.highlight.visible = false;
        return;
      }

      const activeIndex = clamp(Math.floor(currentFrameRef.current), 0, pointCount - 1);
      const activeOffset = activeIndex * 3;
      objects.highlight.visible = true;
      objects.highlight.position.fromArray(currentPositionsRef.current, activeOffset);
      objects.highlight.scale.setScalar((1 + Math.sin(elapsedTime * 4.8) * 0.08) / camera.zoom);
    };

    let previousFrameTime = performance.now();
    const animate = () => {
      frameId = window.requestAnimationFrame(animate);
      const objects = sceneRef.current;
      if (!objects) return;

        const state = view();
        if (document.hidden || state.paused) return;
        const now = performance.now();
        const deltaSeconds = clamp((now - previousFrameTime) / 1000, 0, 0.1);
        previousFrameTime = now;
      const transition = transitionRef.current;
        let layout = layoutsRef.current[activeStepRef.current];
        let linkOpacity = layout.edges ? 1 : 0;
      let stateAxisOpacity = activeStepRef.current === 'state' ? 1 : 0;
        let pcAxisOpacity = activeStepRef.current === 'projection' ? 1 : 0;

      if (transition.active) {
        const progress = clamp((now - transition.startTime) / transition.duration, 0, 1);
        const eased = easeInOut(progress);
        const positionAttr = objects.pointCloud.geometry.getAttribute('position') as THREE.BufferAttribute;
        for (let index = 0; index < targetPositionsRef.current.length; index += 1) {
          const value = THREE.MathUtils.lerp(startPositionsRef.current[index], targetPositionsRef.current[index], eased);
          currentPositionsRef.current[index] = value;
          positionAttr.array[index] = value;
        }
        positionAttr.needsUpdate = true;

        if (layout.edges) linkOpacity = eased;
        else if (layoutsRef.current[transition.fromKey].edges) {
          layout = layoutsRef.current[transition.fromKey];
          linkOpacity = 1 - eased;
        }

        if (transition.targetKey === 'state') stateAxisOpacity = eased;
        else if (transition.fromKey === 'state') stateAxisOpacity = 1 - eased;
        else stateAxisOpacity = 0;

        if (transition.targetKey === 'projection') pcAxisOpacity = eased;
        else if (transition.fromKey === 'projection') pcAxisOpacity = 1 - eased;

        if (progress >= 1) {
          transitionRef.current = { ...transition, active: false };
          currentPositionsRef.current = targetPositionsRef.current.slice();
          activeStepRef.current = transition.targetKey;
        }
      }

      const elapsed = clock.getElapsedTime();
      const glass = glassRef.current;
      if (glass) {
        glass.visible = activeStepRef.current === 'topology' && !transitionRef.current.active;
        glass.material.uniforms.time.value = state.rotating ? elapsed : 0;
      }
      if (state.zoom !== camera.zoom) {
        camera.zoom = state.zoom;
        camera.updateProjectionMatrix();
      }
      controls.autoRotate = state.rotating;
      controls.update(deltaSeconds);
      updatePointOpacity(objects);
      updateComplex(objects, layout, linkOpacity);
      updateStateAxes(objects, stateAxisOpacity);
      updatePcAxes(objects, pcAxisOpacity);
      updateHighlight(objects, elapsed);
      renderer.render(scene, camera);
    };
    animate();

    return () => {
      window.cancelAnimationFrame(frameId);
      observer.disconnect();
      controls.dispose();
      controlsRef.current = null;
      surface.onpointerdown = surface.onpointercancel = surface.onpointerup = null;
      focusEdges.geometry.dispose();
      focusEdges.material.dispose();
      const objects = sceneRef.current;
      if (objects) {
        objects.pointCloud.geometry.dispose();
        objects.pointMaterial.dispose();
        objects.axisGeometry.dispose();
        objects.axisMaterial.dispose();
        objects.axisLabels.forEach(({ material, texture }) => {
          material.dispose();
          texture.dispose();
        });
        objects.pcAxes.forEach(({ lineGeometry, lineMaterial, headGeometry, headMaterial, label }) => {
          lineGeometry.dispose();
          lineMaterial.dispose();
          headGeometry.dispose();
          headMaterial.dispose();
          label.material.dispose();
          label.texture.dispose();
        });
        objects.edges.geometry.dispose();
        objects.edgeMaterial.dispose();
        objects.triangles.geometry.dispose();
        objects.triangleMaterial.dispose();
        objects.highlight.geometry.dispose();
        objects.highlightMaterial.dispose();
      }
      pointTexture.dispose();
      renderer.dispose();
      renderer.forceContextLoss();
      renderer.domElement.remove();
      sceneRef.current = null;
    };
  }, []);

  useEffect(() => {
    const objects = sceneRef.current;
    const { points, edges } = layouts.topology;
    if (!objects || activeStep !== 'topology' || !showGlass || !edges?.length) return;
    const geometry = responseSurface(points.map(point => new THREE.Vector3(point.x, point.y, point.z)),
      edges.map(edge => ({ fromId: edge.a, toId: edge.b, length: edge.weight })), .8);
    const glass = new THREE.Mesh(geometry, glassMaterial(.74));
    glass.renderOrder = -2;
    objects.group.add(glass);
    glassRef.current = glass;
    return () => {
      glassRef.current = null;
      objects.group.remove(glass);
      geometry.dispose();
      glass.material.dispose();
    };
  }, [activeStep, layouts.topology, showGlass]);

  return <>
    <div ref={mountRef} className={className ?? 'topology-morph-scene'} role="img" aria-label="Regional response geometry" />
    <div className="response-controls response-view-tools" role="group" aria-label="Graph view">
      {activeStep === 'topology' && <button title="Glass surface" aria-label="Glass surface" aria-pressed={showGlass}
        onClick={() => setShowGlass(!showGlass)}><Droplet /></button>}
      <button title="Auto-rotate" aria-label="Auto-rotate" aria-pressed={rotating} onClick={() => setRotating(!rotating)}><Orbit /></button>
      <button title="Zoom out" aria-label="Zoom out" disabled={zoom <= .7} onClick={() => setZoom(Math.max(.7, zoom / 1.2))}><Minus /></button>
      <button title="Zoom in" aria-label="Zoom in" disabled={zoom >= 2.5} onClick={() => setZoom(Math.min(2.5, zoom * 1.2))}><Plus /></button>
      <button title="Reset view" aria-label="Reset view" onClick={() => { controlsRef.current?.reset(); setZoom(1); setRotating(false); }}><RotateCcw /></button>
    </div>
  </>;
}