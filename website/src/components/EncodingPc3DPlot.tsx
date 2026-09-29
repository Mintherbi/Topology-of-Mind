import { useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { createCircularPointTexture } from '../utils/threePointTexture';

interface PcAxis {
  id: string;
  label: string;
  value: number;
  min: number;
  max: number;
}

interface EncodingPc3DPlotProps {
  region: string;
  axes: PcAxis[];
  samples: Record<string, number>[];
  color: string;
}

interface PcPoint {
  x: number;
  y: number;
  z: number;
}

interface NormalizedScene {
  points: PcPoint[];
  current: PcPoint;
}

const SCENE_SPAN = 2.35;
const AXIS_LENGTH = 1.45;

function formatValue(axis: PcAxis): string {
  const span = Math.abs(axis.max - axis.min);
  return axis.value.toFixed(span < 0.05 ? 5 : Math.abs(axis.value) >= 10 ? 1 : 2);
}

function normalizeScene(axes: PcAxis[], samples: Record<string, number>[]): NormalizedScene | null {
  if (axes.length < 3) return null;
  const points = samples.flatMap((sample) => {
    const values = axes.slice(0, 3).map((axis) => sample[axis.id]);
    return values.every(Number.isFinite) ? [{ x: values[0], y: values[1], z: values[2] }] : [];
  });
  const current = { x: axes[0].value, y: axes[1].value, z: axes[2].value };
  if (![current.x, current.y, current.z].every(Number.isFinite)) return null;

  const allPoints = [...points, current];
  const minX = Math.min(...allPoints.map((point) => point.x));
  const maxX = Math.max(...allPoints.map((point) => point.x));
  const minY = Math.min(...allPoints.map((point) => point.y));
  const maxY = Math.max(...allPoints.map((point) => point.y));
  const minZ = Math.min(...allPoints.map((point) => point.z));
  const maxZ = Math.max(...allPoints.map((point) => point.z));
  const centerX = (minX + maxX) / 2;
  const centerY = (minY + maxY) / 2;
  const centerZ = (minZ + maxZ) / 2;
  const maxSpan = Math.max(maxX - minX, maxY - minY, maxZ - minZ, 1e-6);
  const scale = SCENE_SPAN / maxSpan;
  const normalize = (point: PcPoint): PcPoint => ({
    x: (point.x - centerX) * scale,
    y: (point.y - centerY) * scale,
    z: (point.z - centerZ) * scale
  });
  return { points: points.map(normalize), current: normalize(current) };
}

function createLabelSprite(text: string, color: string, position: THREE.Vector3): { sprite: THREE.Sprite; texture: THREE.CanvasTexture; material: THREE.SpriteMaterial } {
  const canvas = document.createElement('canvas');
  canvas.width = 192;
  canvas.height = 72;
  const context = canvas.getContext('2d');
  if (context) {
    context.clearRect(0, 0, canvas.width, canvas.height);
    context.fillStyle = 'rgba(255, 255, 255, 0.82)';
    context.fillRect(18, 12, canvas.width - 36, canvas.height - 24);
    context.fillStyle = color;
    context.font = '700 27px "Instrument Sans", sans-serif';
    context.textAlign = 'center';
    context.textBaseline = 'middle';
    context.fillText(text, canvas.width / 2, canvas.height / 2);
  }
  const texture = new THREE.CanvasTexture(canvas);
  texture.minFilter = THREE.LinearFilter;
  texture.magFilter = THREE.LinearFilter;
  const material = new THREE.SpriteMaterial({ map: texture, transparent: true, depthTest: false, depthWrite: false });
  const sprite = new THREE.Sprite(material);
  sprite.position.copy(position);
  sprite.scale.set(0.58, 0.22, 1);
  return { sprite, texture, material };
}

export default function EncodingPc3DPlot({ region, axes, samples, color }: EncodingPc3DPlotProps) {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const [renderError, setRenderError] = useState(false);
  const axisKey = axes.slice(0, 3).map((axis) => `${axis.id}:${axis.label}:${axis.value}:${axis.min}:${axis.max}`).join('|');
  const sampleKey = samples.map((sample) => axes.slice(0, 3).map((axis) => sample[axis.id]).join(',')).join(';');
  const sceneData = useMemo(() => normalizeScene(axes, samples), [axisKey, sampleKey]);

  useEffect(() => {
    const container = mountRef.current;
    if (!container || !sceneData) return;
    setRenderError(false);

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
    } catch {
      setRenderError(true);
      return;
    }

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 100);
    camera.position.set(2.05, 1.55, 2.8);
    camera.lookAt(0, 0, 0);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setClearColor(0xf8f9f8, 0);
    container.appendChild(renderer.domElement);

    const group = new THREE.Group();
    group.rotation.set(-0.08, -0.28, 0);
    scene.add(group);

    const pointTexture = createCircularPointTexture();
    const positions = new Float32Array(sceneData.points.length * 3);
    const colors = new Float32Array(sceneData.points.length * 3);
    const baseColor = new THREE.Color(color);
    sceneData.points.forEach((point, index) => {
      positions.set([point.x, point.y, point.z], index * 3);
      const pointColor = baseColor.clone().lerp(new THREE.Color(0xffffff), 0.08 + (index % 7) * 0.025);
      colors.set([pointColor.r, pointColor.g, pointColor.b], index * 3);
    });
    const pointGeometry = new THREE.BufferGeometry();
    pointGeometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    pointGeometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    const pointMaterial = new THREE.PointsMaterial({
      vertexColors: true,
      size: 0.082,
      map: pointTexture,
      alphaTest: 0.1,
      transparent: true,
      opacity: 0.9,
      depthWrite: false
    });
    const pointCloud = new THREE.Points(pointGeometry, pointMaterial);
    group.add(pointCloud);

    const axisGeometry = new THREE.BufferGeometry();
    axisGeometry.setAttribute('position', new THREE.Float32BufferAttribute([
      -AXIS_LENGTH, 0, 0, AXIS_LENGTH, 0, 0,
      0, -AXIS_LENGTH, 0, 0, AXIS_LENGTH, 0,
      0, 0, -AXIS_LENGTH, 0, 0, AXIS_LENGTH
    ], 3));
    const axisMaterial = new THREE.LineBasicMaterial({ color: 0x53636b, transparent: true, opacity: 0.72 });
    const axisLines = new THREE.LineSegments(axisGeometry, axisMaterial);
    group.add(axisLines);

    const labelColor = baseColor.clone().lerp(new THREE.Color(0x151719), 0.38).getStyle();
    const labels = axes.slice(0, 3).map((axis, index) => createLabelSprite(
      axis.label.toUpperCase(),
      labelColor,
      [
        new THREE.Vector3(AXIS_LENGTH + 0.2, 0, 0),
        new THREE.Vector3(0, AXIS_LENGTH + 0.2, 0),
        new THREE.Vector3(0, 0, AXIS_LENGTH + 0.2)
      ][index]
    ));
    labels.forEach(({ sprite }) => group.add(sprite));

    const markerOuterMaterial = new THREE.MeshBasicMaterial({ color: 0xffffff, depthTest: false });
    const markerInnerMaterial = new THREE.MeshBasicMaterial({ color: baseColor, depthTest: false });
    const markerOuterGeometry = new THREE.SphereGeometry(0.13, 20, 20);
    const markerInnerGeometry = new THREE.SphereGeometry(0.083, 20, 20);
    const markerOuter = new THREE.Mesh(markerOuterGeometry, markerOuterMaterial);
    const markerInner = new THREE.Mesh(markerInnerGeometry, markerInnerMaterial);
    markerOuter.position.set(sceneData.current.x, sceneData.current.y, sceneData.current.z);
    markerInner.position.copy(markerOuter.position);
    markerOuter.renderOrder = 4;
    markerInner.renderOrder = 5;
    group.add(markerOuter, markerInner);

    const resize = () => {
      const width = Math.max(container.clientWidth, 1);
      const height = Math.max(container.clientHeight, 1);
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
      renderer.setSize(width, height, false);
      renderer.render(scene, camera);
    };
    const resizeObserver = new ResizeObserver(resize);
    resizeObserver.observe(container);
    resize();

    return () => {
      resizeObserver.disconnect();
      pointGeometry.dispose();
      pointMaterial.dispose();
      pointTexture.dispose();
      axisGeometry.dispose();
      axisMaterial.dispose();
      markerOuterGeometry.dispose();
      markerInnerGeometry.dispose();
      markerOuterMaterial.dispose();
      markerInnerMaterial.dispose();
      labels.forEach(({ texture, material }) => {
        texture.dispose();
        material.dispose();
      });
      renderer.forceContextLoss();
      renderer.dispose();
      renderer.domElement.remove();
    };
  }, [axisKey, color, sceneData]);

  if (!sceneData || renderError) {
    return (
      <div className="encoding-pc-3d-fallback" role="img" aria-label={`${region} PC coordinate plot unavailable`}>
        <span>PC coordinate plot unavailable</span>
      </div>
    );
  }

  return (
    <div className="encoding-pc-3d-plot">
      <div className="coordinate-plot-readout encoding-pc-3d-readout">
        <strong>PC1 / PC2 / PC3</strong>
        <span>{axes.slice(0, 3).map(formatValue).join(' · ')}</span>
      </div>
      <div
        ref={mountRef}
        className="encoding-pc-3d-canvas"
        role="img"
        aria-label={`${region} PC1 PC2 PC3 validation point cloud with current prediction`}
        data-point-count={sceneData.points.length}
      />
    </div>
  );
}
