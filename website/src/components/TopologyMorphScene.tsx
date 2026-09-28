import { useEffect, useRef } from 'react';
import * as THREE from 'three';
import type { StepLayout, TopologyStepKey } from '../utils/topologyLayouts';

interface TopologyMorphSceneProps {
  layouts: Record<TopologyStepKey, StepLayout>;
  activeStep: TopologyStepKey;
  currentFrame: number;
  color: string;
  stateCoordinateText?: string;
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
  camera: THREE.PerspectiveCamera;
  renderer: THREE.WebGLRenderer;
  group: THREE.Group;
  axisGroup: THREE.Group;
  axisLine: THREE.LineSegments;
  axisGeometry: THREE.BufferGeometry;
  axisMaterial: THREE.LineBasicMaterial;
  axisLabels: AxisLabelSprite[];
  pcAxisGroup: THREE.Group;
  pcAxes: PcAxisVisual[];
  coordinateLabel: AxisLabelSprite;
  pointCloud: THREE.Points;
  pointsGeometry: THREE.BufferGeometry;
  pointMaterial: THREE.PointsMaterial;
  edges: THREE.LineSegments;
  edgeGeometry: THREE.BufferGeometry;
  edgeMaterial: THREE.LineBasicMaterial;
  triangles: THREE.Mesh;
  triangleGeometry: THREE.BufferGeometry;
  triangleMaterial: THREE.MeshBasicMaterial;
  trail: THREE.Line;
  trailGeometry: THREE.BufferGeometry;
  trailMaterial: THREE.LineBasicMaterial;
  highlight: THREE.Mesh;
  highlightMaterial: THREE.MeshBasicMaterial;
  highlightGeometry: THREE.SphereGeometry;
  edgeCount: number;
  triangleCount: number;
}

const TRAIL_CAP = 36;
const STATE_AXIS_LENGTH = 1.46;
const PC_VECTOR_LENGTH = 1.12;
const PC_AXIS_LENGTH = 1.42;
const PC_HEAD_HEIGHT = 0.14;
const PC_VECTOR_DIRECTIONS = [
  new THREE.Vector3(1.02, 0.36, 0.18).normalize(),
  new THREE.Vector3(-0.3, 0.96, 0.28).normalize(),
  new THREE.Vector3(-0.2, -0.26, 1.04).normalize()
];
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
  const first = layout.points[0];
  const middle = layout.points[Math.floor(layout.points.length / 2)];
  const last = layout.points[layout.points.length - 1];
  const parts = [first, middle, last].filter(Boolean).map((point) => `${point.x.toFixed(3)},${point.y.toFixed(3)},${point.z.toFixed(3)}`);
  return `${layout.key}:${layout.points.length}:${parts.join('|')}`;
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

function colorForPoint(baseColor: string, value: number, index: number, layoutKey: TopologyStepKey): THREE.Color {
  if (layoutKey === 'topology') return coordinateGradientColor(value);
  const normalizedValue = clamp(value, 0, 1);
  const phase = (index % 17) / 17;
  return new THREE.Color(baseColor).lerp(new THREE.Color(0xf8f9f8), 0.08 + normalizedValue * 0.18 + phase * 0.05);
}

function createPointGeometry(layout: StepLayout, color: string): THREE.BufferGeometry {
  const geometry = new THREE.BufferGeometry();
  const positions = positionsFromLayout(layout);
  const colors = new Float32Array(layout.points.length * 3);
  const sizes = new Float32Array(layout.points.length);

  layout.points.forEach((point, index) => {
    const pointColor = colorForPoint(color, point.value, index, layout.key);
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
    const pointColor = colorForPoint(color, point.value, index, layout.key);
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

function replaceLineGeometry(target: THREE.LineSegments | THREE.Line, geometry: THREE.BufferGeometry): void {
  target.geometry.dispose();
  target.geometry = geometry;
}

function replaceMeshGeometry(target: THREE.Mesh, geometry: THREE.BufferGeometry): void {
  target.geometry.dispose();
  target.geometry = geometry;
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

function createAxisLabelSprite(text: string, position: THREE.Vector3): AxisLabelSprite {
  const canvas = document.createElement('canvas');
  canvas.width = 192;
  canvas.height = 72;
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
    context.font = '800 28px "Instrument Sans", Arial, sans-serif';
    context.textAlign = 'center';
    context.textBaseline = 'middle';
    context.fillText(text, canvas.width / 2, canvas.height / 2 + 1);
  }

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

function createStateAxisLabels(): AxisLabelSprite[] {
  const offset = STATE_AXIS_LENGTH + 0.18;
  return [
    createAxisLabelSprite('Ch 1', new THREE.Vector3(offset, 0, 0)),
    createAxisLabelSprite('Ch 2', new THREE.Vector3(0, offset, 0)),
    createAxisLabelSprite('Ch 3', new THREE.Vector3(0, 0, offset))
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

function createPcAxes(): PcAxisVisual[] {
  return ['PC1', 'PC2', 'PC3'].map((label, index) => createPcAxisVisual(label, PC_AXIS_COLORS[index]));
}

function updatePcAxes(objects: SceneObjects, blend: number, opacity: number): void {
  const visibleOpacity = clamp(opacity, 0, 1);
  const projectionBlend = clamp(blend, 0, 1);
  objects.pcAxisGroup.visible = visibleOpacity > 0.01;

  objects.pcAxes.forEach((axis, index) => {
    const direction = PC_VECTOR_DIRECTIONS[index].clone().lerp(PC_AXIS_DIRECTIONS[index], projectionBlend).normalize();
    const positiveLength = THREE.MathUtils.lerp(PC_VECTOR_LENGTH, PC_AXIS_LENGTH, projectionBlend);
    const negativeLength = PC_AXIS_LENGTH * projectionBlend;
    const start = direction.clone().multiplyScalar(-negativeLength);
    const end = direction.clone().multiplyScalar(positiveLength);
    const positionAttr = axis.line.geometry.getAttribute('position') as THREE.BufferAttribute;
    positionAttr.setXYZ(0, start.x, start.y, start.z);
    positionAttr.setXYZ(1, end.x, end.y, end.z);
    positionAttr.needsUpdate = true;

    axis.lineMaterial.opacity = visibleOpacity * THREE.MathUtils.lerp(0.58, 0.72, projectionBlend);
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
  objects.coordinateLabel.material.opacity = visibleOpacity * 0.96;
}

function createCoordinateLabelSprite(text: string): AxisLabelSprite {
  const canvas = document.createElement('canvas');
  canvas.width = 720;
  canvas.height = 104;
  const context = canvas.getContext('2d');
  const texture = new THREE.CanvasTexture(canvas);
  texture.minFilter = THREE.LinearFilter;
  texture.magFilter = THREE.LinearFilter;
  const material = new THREE.SpriteMaterial({ map: texture, transparent: true, opacity: 0, depthTest: false, depthWrite: false });
  const sprite = new THREE.Sprite(material);
  sprite.scale.set(1.04, 0.15, 1);
  const label = { sprite, material, texture, canvas, context };
  updateCoordinateLabelSprite(label, text);
  return label;
}

function updateCoordinateLabelSprite(label: AxisLabelSprite, text: string): void {
  const { canvas, context, texture } = label;
  if (!context) return;

  context.clearRect(0, 0, canvas.width, canvas.height);
  drawRoundedRect(context, 18, 18, canvas.width - 36, canvas.height - 36, 20);
  context.fillStyle = 'rgba(248, 249, 248, 0.8)';
  context.fill();
  context.strokeStyle = 'rgba(95, 127, 146, 0.2)';
  context.lineWidth = 1;
  context.stroke();
  context.fillStyle = '#29465a';
  context.font = '800 31px "Instrument Sans", Arial, sans-serif';
  context.textAlign = 'center';
  context.textBaseline = 'middle';
  context.fillText(text, canvas.width / 2, canvas.height / 2 + 1);
  texture.needsUpdate = true;
}

export default function TopologyMorphScene({
  layouts,
  activeStep,
  currentFrame,
  color,
  stateCoordinateText = '',
  className,
  transitionDurationMs = 520
}: TopologyMorphSceneProps) {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const sceneRef = useRef<SceneObjects | null>(null);
  const layoutsRef = useRef(layouts);
  const activeStepRef = useRef<TopologyStepKey>(activeStep);
  const currentFrameRef = useRef(currentFrame);
  const colorRef = useRef(color);
  const stateCoordinateTextRef = useRef(stateCoordinateText);
  const lastStateCoordinateTextRef = useRef('');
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
    stateCoordinateTextRef.current = stateCoordinateText;
  }, [stateCoordinateText]);

  useEffect(() => {
    colorRef.current = color;
    const objects = sceneRef.current;
    if (objects) {
      updatePointColors(objects, layoutsRef.current[activeStepRef.current], color);
      const baseColor = new THREE.Color(color);
      objects.edgeMaterial.color.copy(baseColor.clone().lerp(new THREE.Color(0x8fa4af), 0.42));
      objects.triangleMaterial.color.copy(baseColor);
      objects.trailMaterial.color.copy(baseColor);
      objects.highlightMaterial.color.copy(baseColor);
      objects.axisMaterial.color.copy(baseColor.clone().lerp(new THREE.Color(0x2f3e46), 0.5));
    }
  }, [color]);

  useEffect(() => {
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
    const camera = new THREE.PerspectiveCamera(46, 1, 0.1, 100);
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'low-power' });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setClearColor(0xf8f9f8, 0);
    container.appendChild(renderer.domElement);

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
    const axisLabels = createStateAxisLabels();
    const coordinateLabel = createCoordinateLabelSprite(stateCoordinateTextRef.current);
    coordinateLabel.sprite.visible = false;
    axisGroup.add(axisLine);
    axisLabels.forEach(({ sprite }) => axisGroup.add(sprite));

    const pcAxisGroup = new THREE.Group();
    pcAxisGroup.visible = false;
    const pcAxes = createPcAxes();
    pcAxes.forEach(({ line, head, label }) => {
      pcAxisGroup.add(line);
      pcAxisGroup.add(head);
      pcAxisGroup.add(label.sprite);
    });

    const pointsGeometry = createPointGeometry(initialLayout, colorRef.current);
    const pointMaterial = new THREE.PointsMaterial({
      vertexColors: true,
      size: 0.043,
      transparent: true,
      opacity: 0.88,
      depthWrite: false
    });
    const pointCloud = new THREE.Points(pointsGeometry, pointMaterial);

    const edgeGeometry = new THREE.BufferGeometry();
    const edgeMaterial = new THREE.LineBasicMaterial({
      color: new THREE.Color(colorRef.current).lerp(new THREE.Color(0x8fa4af), 0.42),
      transparent: true,
      opacity: 0
    });
    const edges = new THREE.LineSegments(edgeGeometry, edgeMaterial);

    const triangleGeometry = new THREE.BufferGeometry();
    const triangleMaterial = new THREE.MeshBasicMaterial({
      color: new THREE.Color(colorRef.current),
      transparent: true,
      opacity: 0,
      side: THREE.DoubleSide,
      depthWrite: false
    });
    const triangles = new THREE.Mesh(triangleGeometry, triangleMaterial);

    const trailGeometry = new THREE.BufferGeometry();
    trailGeometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(TRAIL_CAP * 3), 3));
    trailGeometry.setDrawRange(0, 0);
    const trailMaterial = new THREE.LineBasicMaterial({ color: new THREE.Color(colorRef.current), transparent: true, opacity: 0.3 });
    const trail = new THREE.Line(trailGeometry, trailMaterial);

    const highlightGeometry = new THREE.SphereGeometry(0.078, 24, 24);
    const highlightMaterial = new THREE.MeshBasicMaterial({ color: new THREE.Color(colorRef.current), transparent: true, opacity: 0.96 });
    const highlight = new THREE.Mesh(highlightGeometry, highlightMaterial);
    highlight.visible = false;

    group.add(triangles);
    group.add(edges);
    group.add(axisGroup);
    group.add(pcAxisGroup);
    group.add(trail);
    group.add(pointCloud);
    group.add(highlight);
    group.add(coordinateLabel.sprite);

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
      coordinateLabel,
      pointCloud,
      pointsGeometry,
      pointMaterial,
      edges,
      edgeGeometry,
      edgeMaterial,
      triangles,
      triangleGeometry,
      triangleMaterial,
      trail,
      trailGeometry,
      trailMaterial,
      highlight,
      highlightMaterial,
      highlightGeometry,
      edgeCount: 0,
      triangleCount: 0
    };

    const resize = () => {
      const width = Math.max(container.clientWidth, 1);
      const height = Math.max(container.clientHeight, 1);
      const aspect = width / height;
      camera.aspect = aspect;
      camera.position.set(aspect < 0.88 ? 0.22 : 0.34, 0.12, aspect < 0.88 ? 4.55 : 4.15);
      camera.lookAt(0, 0, 0);
      camera.updateProjectionMatrix();
      renderer.setSize(width, height, false);
    };
    resize();
    window.addEventListener('resize', resize);

    let frameId = 0;
    const clock = new THREE.Clock();

    const updateComplex = (objects: SceneObjects, opacity: number) => {
      const vrLayout = layoutsRef.current.vr;
      const edgesToRender = opacity > 0.002 ? vrLayout.edges ?? [] : [];
      const trianglesToRender = opacity > 0.002 ? vrLayout.triangles ?? [] : [];

      if (edgesToRender.length !== objects.edgeCount) {
        const geometry = new THREE.BufferGeometry();
        geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(edgesToRender.length * 6), 3));
        replaceLineGeometry(objects.edges, geometry);
        objects.edgeGeometry = geometry;
        objects.edgeCount = edgesToRender.length;
      }

      if (trianglesToRender.length !== objects.triangleCount) {
        const geometry = new THREE.BufferGeometry();
        geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(trianglesToRender.length * 9), 3));
        replaceMeshGeometry(objects.triangles, geometry);
        objects.triangleGeometry = geometry;
        objects.triangleCount = trianglesToRender.length;
      }

      const edgePositionAttr = objects.edges.geometry.getAttribute('position') as THREE.BufferAttribute | undefined;
      edgesToRender.forEach(({ a, b }, index) => {
        const edgeOffset = index * 2;
        const firstOffset = a * 3;
        const secondOffset = b * 3;
        edgePositionAttr?.setXYZ(edgeOffset, currentPositionsRef.current[firstOffset], currentPositionsRef.current[firstOffset + 1], currentPositionsRef.current[firstOffset + 2]);
        edgePositionAttr?.setXYZ(edgeOffset + 1, currentPositionsRef.current[secondOffset], currentPositionsRef.current[secondOffset + 1], currentPositionsRef.current[secondOffset + 2]);
      });
      if (edgePositionAttr) edgePositionAttr.needsUpdate = true;

      const trianglePositionAttr = objects.triangles.geometry.getAttribute('position') as THREE.BufferAttribute | undefined;
      trianglesToRender.forEach(({ a, b, c }, index) => {
        [a, b, c].forEach((pointIndex, vertexIndex) => {
          const targetIndex = index * 3 + vertexIndex;
          const sourceOffset = pointIndex * 3;
          trianglePositionAttr?.setXYZ(
            targetIndex,
            currentPositionsRef.current[sourceOffset],
            currentPositionsRef.current[sourceOffset + 1],
            currentPositionsRef.current[sourceOffset + 2]
          );
        });
      });
      if (trianglePositionAttr) trianglePositionAttr.needsUpdate = true;

      objects.edges.visible = edgesToRender.length > 0 && opacity > 0.002;
      objects.triangles.visible = trianglesToRender.length > 0 && opacity > 0.002;
      objects.edgeMaterial.opacity = opacity * 0.24;
      objects.triangleMaterial.opacity = opacity * 0.09;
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
      objects.trailMaterial.opacity = 0.3 * visibility;
      objects.highlightMaterial.opacity = 0.96 * visibility;
    };

    const updateHighlightAndTrail = (objects: SceneObjects, elapsedTime: number) => {
      const pointCount = currentPositionsRef.current.length / 3;
      if (pointCount <= 0) {
        objects.highlight.visible = false;
        objects.trail.geometry.setDrawRange(0, 0);
        return;
      }

      const activeIndex = clamp(Math.floor(currentFrameRef.current), 0, pointCount - 1);
      const activeOffset = activeIndex * 3;
      objects.highlight.visible = true;
      objects.highlight.position.set(
        currentPositionsRef.current[activeOffset],
        currentPositionsRef.current[activeOffset + 1],
        currentPositionsRef.current[activeOffset + 2]
      );
      const activeLayout = layoutsRef.current[activeStepRef.current];
      const activePoint = activeLayout.points[activeIndex];
      objects.highlightMaterial.color.copy(colorForPoint(colorRef.current, activePoint?.value ?? 0, activeIndex, activeLayout.key));
      objects.highlight.scale.setScalar(1.06 + Math.sin(elapsedTime * 4.8) * 0.18);
      objects.coordinateLabel.sprite.visible = objects.coordinateLabel.material.opacity > 0.01 && Boolean(stateCoordinateTextRef.current);
      objects.coordinateLabel.sprite.position.set(
        currentPositionsRef.current[activeOffset] + 0.58,
        currentPositionsRef.current[activeOffset + 1] + 0.2,
        currentPositionsRef.current[activeOffset + 2] + 0.08
      );

      const trailStart = Math.max(0, activeIndex - TRAIL_CAP + 1);
      const trailLength = activeIndex - trailStart + 1;
      const trailPositionAttr = objects.trail.geometry.getAttribute('position') as THREE.BufferAttribute;
      for (let trailIndex = 0; trailIndex < trailLength; trailIndex += 1) {
        const pointOffset = (trailStart + trailIndex) * 3;
        trailPositionAttr.setXYZ(
          trailIndex,
          currentPositionsRef.current[pointOffset],
          currentPositionsRef.current[pointOffset + 1],
          currentPositionsRef.current[pointOffset + 2]
        );
      }
      trailPositionAttr.needsUpdate = true;
      objects.trail.geometry.setDrawRange(0, trailLength);
    };

    const animate = () => {
      frameId = window.requestAnimationFrame(animate);
      const objects = sceneRef.current;
      if (!objects) return;

      const now = performance.now();
      const transition = transitionRef.current;
      let vrOpacity = activeStepRef.current === 'vr' ? 1 : 0;
      let stateAxisOpacity = activeStepRef.current === 'state' ? 1 : 0;
      let pcAxisBlend = activeStepRef.current === 'projection' ? 1 : 0;
      let pcAxisOpacity = activeStepRef.current === 'state' || activeStepRef.current === 'projection' ? 1 : 0;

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

        if (transition.targetKey === 'vr') vrOpacity = eased;
        else if (transition.fromKey === 'vr') vrOpacity = 1 - eased;
        else vrOpacity = 0;

        if (transition.targetKey === 'state') stateAxisOpacity = eased;
        else if (transition.fromKey === 'state') stateAxisOpacity = 1 - eased;
        else stateAxisOpacity = 0;

        if (transition.targetKey === 'projection') {
          pcAxisBlend = transition.fromKey === 'state' ? eased : 1;
          pcAxisOpacity = transition.fromKey === 'state' ? 1 : eased;
        } else if (transition.fromKey === 'projection') {
          pcAxisBlend = transition.targetKey === 'state' ? 1 - eased : 1;
          pcAxisOpacity = transition.targetKey === 'state' ? 1 : 1 - eased;
        } else if (transition.targetKey === 'state') {
          pcAxisBlend = 0;
          pcAxisOpacity = eased;
        } else if (transition.fromKey === 'state') {
          pcAxisBlend = 0;
          pcAxisOpacity = 1 - eased;
        } else {
          pcAxisBlend = 0;
          pcAxisOpacity = 0;
        }

        if (progress >= 1) {
          transitionRef.current = { ...transition, active: false };
          currentPositionsRef.current = targetPositionsRef.current.slice();
          activeStepRef.current = transition.targetKey;
        }
      } else {
        const positionAttr = objects.pointCloud.geometry.getAttribute('position') as THREE.BufferAttribute;
        for (let index = 0; index < currentPositionsRef.current.length; index += 1) {
          positionAttr.array[index] = currentPositionsRef.current[index];
        }
        positionAttr.needsUpdate = true;
      }

      const elapsed = clock.getElapsedTime();
      objects.group.rotation.y = -0.36 + Math.sin(elapsed * 0.12) * 0.12 + elapsed * 0.025;
      objects.group.rotation.x = -0.1 + Math.sin(elapsed * 0.17) * 0.055;
      updatePointOpacity(objects);
      updateComplex(objects, vrOpacity);
      updateStateAxes(objects, stateAxisOpacity);
      updatePcAxes(objects, pcAxisBlend, pcAxisOpacity);
      if (stateCoordinateTextRef.current !== lastStateCoordinateTextRef.current) {
        updateCoordinateLabelSprite(objects.coordinateLabel, stateCoordinateTextRef.current);
        lastStateCoordinateTextRef.current = stateCoordinateTextRef.current;
      }
      updateHighlightAndTrail(objects, elapsed);
      renderer.render(scene, camera);
    };
    animate();

    return () => {
      window.cancelAnimationFrame(frameId);
      window.removeEventListener('resize', resize);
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
        objects.coordinateLabel.material.dispose();
        objects.coordinateLabel.texture.dispose();
        objects.edges.geometry.dispose();
        objects.edgeMaterial.dispose();
        objects.triangles.geometry.dispose();
        objects.triangleMaterial.dispose();
        objects.trail.geometry.dispose();
        objects.trailMaterial.dispose();
        objects.highlight.geometry.dispose();
        objects.highlightMaterial.dispose();
      }
      renderer.dispose();
      renderer.forceContextLoss();
      renderer.domElement.remove();
      sceneRef.current = null;
    };
  }, []);

  return <div ref={mountRef} className={className ?? 'topology-morph-scene'} aria-label="Morphing topology analysis scene" />;
}