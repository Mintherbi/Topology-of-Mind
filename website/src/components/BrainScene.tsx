import { memo, useEffect, useMemo, useRef, useState } from 'react';
import { Minus, Orbit, Plus, RotateCcw } from 'lucide-react';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { OBJLoader } from 'three/examples/jsm/loaders/OBJLoader.js';
import type { BrainUnit, ProbeTrack, RenderQuality } from '../types';
import { REGION_COLORS } from '../fallbackData';
import { createCircularPointTexture } from '../utils/threePointTexture';

const DEFAULT_UNIT_RENDER_LIMIT = 1400;
const COMPACT_UNIT_RENDER_LIMIT = 500;
const DEFAULT_TRACK_RENDER_LIMIT = 96;
const COMPACT_TRACK_RENDER_LIMIT = 42;

const QUALITY_SETTINGS: Record<RenderQuality, { unitLimit: number; trackLimit: number; pixelRatio: number; cameraZ: number; pointSize: number; shellSegments: [number, number]; loadModel: boolean }> = {
  fallback: { unitLimit: 700, trackLimit: 42, pixelRatio: 1, cameraZ: 5.15, pointSize: 0.044, shellSegments: [32, 20], loadModel: true },
  balanced: { unitLimit: DEFAULT_UNIT_RENDER_LIMIT, trackLimit: DEFAULT_TRACK_RENDER_LIMIT, pixelRatio: 1.5, cameraZ: 4.55, pointSize: 0.038, shellSegments: [48, 32], loadModel: true },
  high: { unitLimit: 3600, trackLimit: 136, pixelRatio: 2, cameraZ: 4.05, pointSize: 0.034, shellSegments: [64, 40], loadModel: true }
};

interface BrainSceneProps {
  units: BrainUnit[];
  probeTracks?: ProbeTrack[];
  selectedRegion: string;
  stimulusKey?: string;
  compact?: boolean;
  renderLimit?: number;
  renderQuality?: RenderQuality;
  highlightedUnitIds?: string[];
  brainModelUrl?: string | null;
  regionModelUrls?: Record<string, string>;
  regionActivity?: Record<string, number>;
  sceneScale?: number;
  sceneOffsetX?: number;
  sceneOffsetY?: number;
  sceneViewportOffsetX?: number;
  sceneViewportOffsetY?: number;
  sceneOverscan?: number;
  sceneOverscanX?: number;
  sceneOverscanY?: number;
  hideFallbackShellOnModelLoad?: boolean;
  autoReduceQuality?: boolean;
  autoRotate?: boolean;
  focusOnUnitCluster?: boolean;
  focusOnProbeCluster?: boolean;
  emphasizeRelevantProbes?: boolean;
  unitPointScale?: number;
  anatomyOpacityScale?: number;
  enableUnitHover?: boolean;
  inspectAnatomy?: boolean;
  onRenderedUnitCountChange?: (count: number) => void;
}

interface ModelTransform {
  center: THREE.Vector3;
  scale: number;
}

interface RegionMaterialState {
  region: string;
  material: THREE.MeshPhongMaterial;
  edgeMaterial: THREE.LineBasicMaterial;
  baseColor: THREE.Color;
}

const EMPTY_REGION_MODEL_URLS: Record<string, string> = {};
const EMPTY_REGION_ACTIVITY: Record<string, number> = {};
const EMPTY_HIGHLIGHTED_UNIT_IDS: string[] = [];

function isFinitePoint(point: { x: number; y: number; z: number }): boolean {
  return Number.isFinite(point.x) && Number.isFinite(point.y) && Number.isFinite(point.z);
}

function fallbackProbePath(probe: number): THREE.Vector3[] {
  const angle = (probe / 6) * Math.PI * 2;
  const startX = Math.cos(angle) * 0.75;
  const startZ = Math.sin(angle) * 0.56;
  return Array.from({ length: 10 }, (_, index) => {
    const depth = index / 9;
    return new THREE.Vector3(
      startX + Math.cos(angle) * (depth - 0.5) * 0.08,
      1.15 - depth * 2.3,
      startZ + Math.sin(angle) * (depth - 0.5) * 0.08
    );
  });
}

function firingIntensity(unit: BrainUnit, index: number, stimulusKey = 'baseline', time = 0, highlighted = false): number {
  const hash = stimulusKey.split('').reduce((accumulator, char) => accumulator + char.charCodeAt(0), 0);
  const rate = 0.9 + (hash % 7) * 0.1;
  const phase = time * rate + index * 0.17 + hash * 0.03;
  const wave = (Math.sin(phase) + 1) * 0.5;
  const secondaryWave = (Math.sin(phase * 2.31 + hash * 0.011) + 1) * 0.5;
  const spike = Math.pow(wave, 12) + Math.pow(secondaryWave, 20) * 0.42;
  const baseline = Math.min(unit.firingRate / 18, 1);
  const signalBoost = highlighted ? 0.24 : 0;
  return Math.max(0.06, Math.min(1, baseline * 0.28 + spike * (0.72 + baseline * 0.22) + signalBoost));
}

function lowerQuality(quality: RenderQuality): RenderQuality {
  if (quality === 'high') return 'balanced';
  if (quality === 'balanced') return 'fallback';
  return 'fallback';
}

function disposeMaterial(material: THREE.Material | THREE.Material[]): void {
  if (Array.isArray(material)) {
    material.forEach((item) => item.dispose());
    return;
  }
  material.dispose();
}

function transformAllenMeshGeometry(geometry: THREE.BufferGeometry): void {
  const position = geometry.getAttribute('position') as THREE.BufferAttribute | undefined;
  if (!position) return;

  for (let vertexIndex = 0; vertexIndex < position.count; vertexIndex += 1) {
    const rawAnteriorPosterior = position.getX(vertexIndex);
    const rawDorsalVentral = position.getY(vertexIndex);
    const rawLeftRight = position.getZ(vertexIndex);
    position.setXYZ(vertexIndex, rawLeftRight, -rawDorsalVentral, rawAnteriorPosterior);
  }
  position.needsUpdate = true;
  geometry.computeBoundingBox();
  geometry.computeBoundingSphere();
  geometry.computeVertexNormals();
}

function normalizeModelObject(object: THREE.Object3D): ModelTransform {
  const box = new THREE.Box3().setFromObject(object);
  const center = box.getCenter(new THREE.Vector3());
  const size = box.getSize(new THREE.Vector3());
  const maxDimension = Math.max(size.x, size.y, size.z, 1e-6);
  const scale = 2.72 / maxDimension;
  applyModelTransform(object, { center, scale });
  return { center, scale };
}

function applyModelTransform(object: THREE.Object3D, transform: ModelTransform): void {
  object.scale.setScalar(transform.scale);
  object.position.set(-transform.center.x * transform.scale, -transform.center.y * transform.scale, -transform.center.z * transform.scale);
}

function clamp01(value: number | undefined): number {
  return typeof value === 'number' && Number.isFinite(value) ? Math.max(0, Math.min(1, value)) : 0;
}

function escapeTooltipText(value: string | number | null | undefined): string {
  return String(value ?? 'n/a')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;');
}

function clusterCenter(units: BrainUnit[], probeTracks: ProbeTrack[]): THREE.Vector3 {
  const min = new THREE.Vector3(Number.POSITIVE_INFINITY, Number.POSITIVE_INFINITY, Number.POSITIVE_INFINITY);
  const max = new THREE.Vector3(Number.NEGATIVE_INFINITY, Number.NEGATIVE_INFINITY, Number.NEGATIVE_INFINITY);
  let pointCount = 0;

  const expand = (point: { x: number; y: number; z: number }) => {
    min.x = Math.min(min.x, point.x);
    min.y = Math.min(min.y, point.y);
    min.z = Math.min(min.z, point.z);
    max.x = Math.max(max.x, point.x);
    max.y = Math.max(max.y, point.y);
    max.z = Math.max(max.z, point.z);
    pointCount += 1;
  };

  units.forEach((unit) => {
    if (!isFinitePoint(unit)) return;
    expand(unit);
  });

  probeTracks.forEach((track) => {
    track.points.forEach((point) => {
      if (!isFinitePoint(point)) return;
      expand(point);
    });
  });

  return pointCount > 0 ? min.add(max).multiplyScalar(0.5) : new THREE.Vector3();
}

function probeClusterCenter(probeTracks: ProbeTrack[], fallbackUnits: BrainUnit[]): THREE.Vector3 {
  return probeTracks.length > 0 ? clusterCenter([], probeTracks) : clusterCenter(fallbackUnits, []);
}

function BrainScene({
  units,
  probeTracks = [],
  selectedRegion,
  stimulusKey = 'baseline',
  compact = false,
  renderLimit,
  renderQuality = 'balanced',
  highlightedUnitIds = EMPTY_HIGHLIGHTED_UNIT_IDS,
  brainModelUrl,
  regionModelUrls,
  regionActivity,
  sceneScale = 1,
  sceneOffsetX = 0,
  sceneOffsetY = 0,
  sceneViewportOffsetX = 0,
  sceneViewportOffsetY = 0,
  sceneOverscan = 0,
  sceneOverscanX,
  sceneOverscanY,
  hideFallbackShellOnModelLoad = false,
  autoReduceQuality = true,
  autoRotate = true,
  focusOnUnitCluster = false,
  focusOnProbeCluster = false,
  emphasizeRelevantProbes = false,
  unitPointScale = 1,
  anatomyOpacityScale = 1,
  enableUnitHover = false,
  inspectAnatomy = false,
  onRenderedUnitCountChange
}: BrainSceneProps) {
  const requestedQuality = compact ? 'balanced' : renderQuality;
  const [effectiveQuality, setEffectiveQuality] = useState<RenderQuality>(requestedQuality);
  const [webglFailed, setWebglFailed] = useState(false);
  const mountRef = useRef<HTMLDivElement | null>(null);
  const tooltipRef = useRef<HTMLDivElement | null>(null);
  const orbit = useRef<OrbitControls | null>(null);
  const [rotating, setRotating] = useState(() => autoRotate && !window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  const [zoom, setZoom] = useState(1);

  useEffect(() => {
    setEffectiveQuality(requestedQuality);
  }, [requestedQuality]);

  const settings = QUALITY_SETTINGS[effectiveQuality];
  const anatomyOpacity = Math.max(0, Math.min(1, anatomyOpacityScale));
  const effectiveRegionModelUrls = regionModelUrls ?? EMPTY_REGION_MODEL_URLS;
  const effectiveRegionActivity = regionActivity ?? EMPTY_REGION_ACTIVITY;
  const unitRenderLimit = renderLimit ?? (compact ? COMPACT_UNIT_RENDER_LIMIT : settings.unitLimit);
  const highlightedUnitIdSet = useMemo(() => new Set(highlightedUnitIds), [highlightedUnitIds]);
  const regionUnits = useMemo(() => units.filter((unit) => selectedRegion === 'ALL' || unit.region === selectedRegion), [selectedRegion, units]);
  const visibleUnits = useMemo(() => regionUnits.slice(0, unitRenderLimit), [regionUnits, unitRenderLimit]);
  const regionProbeIds = useMemo(() => new Set(regionUnits.map((unit) => unit.probeId).filter((probeId): probeId is string => Boolean(probeId))), [regionUnits]);
  const visibleProbeIds = useMemo(() => new Set(visibleUnits.map((unit) => unit.probeId).filter((probeId): probeId is string => Boolean(probeId))), [visibleUnits]);
  const sceneProbeTracks = useMemo(() => {
    if (!probeTracks.length) return [];
    const limit = compact ? COMPACT_TRACK_RENDER_LIMIT : settings.trackLimit;
    const relevantTracks = probeTracks.filter((track) => visibleProbeIds.has(track.id));
    const contextTracks = probeTracks.filter((track) => !visibleProbeIds.has(track.id)).slice(0, Math.max(8, limit - relevantTracks.length));
    return [...relevantTracks, ...contextTracks].slice(0, Math.max(limit, relevantTracks.length));
  }, [compact, probeTracks, settings.trackLimit, visibleProbeIds]);
  const focusProbeTracks = useMemo(() => probeTracks.filter((track) => regionProbeIds.has(track.id)), [probeTracks, regionProbeIds]);
  const focusCenter = useMemo(
    () => focusOnProbeCluster
      ? probeClusterCenter(focusProbeTracks, regionUnits)
      : focusOnUnitCluster
        ? clusterCenter(regionUnits, sceneProbeTracks)
        : new THREE.Vector3(),
    [focusOnProbeCluster, focusOnUnitCluster, focusProbeTracks, regionUnits, sceneProbeTracks]
  );
  const propsRef = useRef({ units: visibleUnits, selectedRegion, stimulusKey, highlightedUnitIds: highlightedUnitIdSet, regionActivity: effectiveRegionActivity, rotating, zoom });

  useEffect(() => {
    onRenderedUnitCountChange?.(visibleUnits.length);
  }, [onRenderedUnitCountChange, visibleUnits.length]);

  useEffect(() => {
    propsRef.current = { units: visibleUnits, selectedRegion, stimulusKey, highlightedUnitIds: highlightedUnitIdSet, regionActivity: effectiveRegionActivity, rotating, zoom };
  }, [effectiveRegionActivity, highlightedUnitIdSet, selectedRegion, stimulusKey, visibleUnits, rotating, zoom]);

  useEffect(() => {
    const container = mountRef.current;
    if (!container || webglFailed) return;

    const scene = new THREE.Scene();
    const disposableGeometries: THREE.BufferGeometry[] = [];
    const disposableMaterials: THREE.Material[] = [];
    const baseCameraFov = 46;
    const camera = new THREE.PerspectiveCamera(baseCameraFov, 1, 0.1, 100);
    camera.position.set(0, 0.32, compact ? 4.4 : settings.cameraZ);

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: effectiveQuality !== 'fallback', alpha: true, powerPreference: 'high-performance' });
    } catch {
      setWebglFailed(true);
      return;
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, settings.pixelRatio));
    renderer.setClearColor(0xf8f9f8, 0);
    container.appendChild(renderer.domElement);
    const pointTexture = createCircularPointTexture();

    const ambient = new THREE.AmbientLight(0xffffff, 1.32);
    scene.add(ambient);
    const light = new THREE.DirectionalLight(0xf5fbff, 1.45);
    light.position.set(2, 3, 4);
    scene.add(light);
    const backLight = new THREE.DirectionalLight(0xffffff, 0.48);
    backLight.position.set(-3, 0.5, -2);
    scene.add(backLight);

    const rotatingGroup = new THREE.Group();
    const scaledSceneScale = (effectiveQuality === 'high' ? 1.08 : 1) * sceneScale;
    rotatingGroup.scale.setScalar(scaledSceneScale);
    const controls = inspectAnatomy ? new OrbitControls(camera, renderer.domElement) : null;
    if (controls) {
      orbit.current = controls;
      controls.target.set(sceneOffsetX, sceneOffsetY, 0);
      controls.enablePan = false;
      controls.enableZoom = false;
      controls.enableDamping = true;
      controls.autoRotateSpeed = .55;
      controls.addEventListener('start', () => setRotating(false));
    }
    let viewportOffsetWorldX = 0;
    let viewportOffsetWorldY = 0;
    const applySceneFocus = () => {
      if (!focusOnUnitCluster && !focusOnProbeCluster) {
        rotatingGroup.position.set(sceneOffsetX + viewportOffsetWorldX, sceneOffsetY + viewportOffsetWorldY, 0);
        return;
      }
      const rotatedFocus = focusCenter.clone().applyEuler(rotatingGroup.rotation).multiplyScalar(scaledSceneScale);
      rotatingGroup.position.set(
        sceneOffsetX + viewportOffsetWorldX - rotatedFocus.x,
        sceneOffsetY + viewportOffsetWorldY - rotatedFocus.y,
        0
      );
    };
    applySceneFocus();
    scene.add(rotatingGroup);

    const anatomicalGroup = new THREE.Group();
    anatomicalGroup.renderOrder = 0;
    rotatingGroup.add(anatomicalGroup);

    const regionGroup = new THREE.Group();
    regionGroup.renderOrder = 2;
    rotatingGroup.add(regionGroup);

    const [widthSegments, heightSegments] = settings.shellSegments;
    const brainShellGeometry = new THREE.SphereGeometry(1.55, widthSegments, heightSegments);
    const brainShellMaterial = new THREE.MeshPhysicalMaterial({
      color: 0xd9e2e7,
      transparent: true,
      opacity: (effectiveQuality === 'fallback' ? 0.36 : 0.26) * anatomyOpacity,
      roughness: 0.78,
      metalness: 0,
      transmission: 0.04,
      depthWrite: false
    });
    disposableGeometries.push(brainShellGeometry);
    disposableMaterials.push(brainShellMaterial);
    const brainShell = new THREE.Mesh(brainShellGeometry, brainShellMaterial);
    brainShell.visible = !inspectAnatomy;
    brainShell.scale.set(1.1, 0.82, 0.9);
    brainShell.renderOrder = 1;
    rotatingGroup.add(brainShell);

    const probeGroup = new THREE.Group();
    probeGroup.renderOrder = 3;
    rotatingGroup.add(probeGroup);

    const addProbeTrack = (points: THREE.Vector3[], relevant: boolean, fallback = false) => {
      if (points.length < 2) return;
      const curve = new THREE.CatmullRomCurve3(points);
      const activeProbe = relevant && emphasizeRelevantProbes;
      const trackColor = activeProbe ? (inspectAnatomy ? 0x006e66 : 0x123f55) : relevant ? 0x315f73 : fallback ? 0x74858d : 0x9caaaf;
      const opacity = activeProbe ? 0.96 : relevant ? 0.74 : fallback ? 0.34 : 0.18;
      const radius = activeProbe ? 0.018 : relevant ? 0.011 : 0.006;
      const tubeGeometry = new THREE.TubeGeometry(curve, Math.max(8, points.length * 4), radius, activeProbe ? 10 : 8, false);
      const tubeMaterial = new THREE.MeshBasicMaterial({ color: trackColor, transparent: true, opacity, depthWrite: false });
      disposableGeometries.push(tubeGeometry);
      disposableMaterials.push(tubeMaterial);
      const tubeMesh = new THREE.Mesh(tubeGeometry, tubeMaterial);
      tubeMesh.renderOrder = relevant ? 5 : 4;
      probeGroup.add(tubeMesh);

      const pointGeometry = new THREE.BufferGeometry();
      const positions = new Float32Array(points.length * 3);
      points.forEach((point, index) => {
        positions[index * 3] = point.x;
        positions[index * 3 + 1] = point.y;
        positions[index * 3 + 2] = point.z;
      });
      pointGeometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
      const pointMaterial = new THREE.PointsMaterial({ color: trackColor, size: activeProbe ? 0.039 : relevant ? 0.0225 : 0.0135, map: pointTexture, alphaTest: 0.1, transparent: true, opacity: activeProbe ? 0.98 : relevant ? 0.82 : 0.24, depthWrite: false });
      disposableGeometries.push(pointGeometry);
      disposableMaterials.push(pointMaterial);
      const probePoints = new THREE.Points(pointGeometry, pointMaterial);
      probePoints.renderOrder = relevant ? 6 : 4;
      probeGroup.add(probePoints);
    };

    if (sceneProbeTracks.length) {
      sceneProbeTracks.forEach((track) => {
        const points = track.points.filter(isFinitePoint).map((point) => new THREE.Vector3(point.x, point.y, point.z));
        addProbeTrack(points, visibleProbeIds.has(track.id));
      });
    } else {
      for (let probe = 0; probe < 6; probe += 1) {
        addProbeTrack(fallbackProbePath(probe), true, true);
      }
    }

    const maxUnits = Math.max(visibleUnits.length, 1);
    const geometry = new THREE.BufferGeometry();
    const positions = new Float32Array(maxUnits * 3);
    const colors = new Float32Array(maxUnits * 3);
    for (let index = 0; index < maxUnits; index += 1) {
      const unit = visibleUnits[index] ?? { x: 0, y: 0, z: 0, region: 'Other', firingRate: 0, id: 'empty' };
      positions[index * 3] = unit.x;
      positions[index * 3 + 1] = unit.y;
      positions[index * 3 + 2] = unit.z;
      const unitColor = new THREE.Color(REGION_COLORS[unit.region] ?? REGION_COLORS.Other);
      if (inspectAnatomy) unitColor.multiplyScalar(.55 + .45 * clamp01(unit.firingRate / 18));
      colors[index * 3] = unitColor.r;
      colors[index * 3 + 1] = unitColor.g;
      colors[index * 3 + 2] = unitColor.b;
    }
    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    disposableGeometries.push(geometry);

    const material = new THREE.PointsMaterial({
      vertexColors: true,
      size: (compact ? 0.044 : settings.pointSize) * unitPointScale * 0.75,
      map: pointTexture,
      alphaTest: 0.1,
      transparent: true,
      opacity: 0.96,
      blending: THREE.NormalBlending,
      depthWrite: false
    });
    disposableMaterials.push(material);
    const pointMesh = new THREE.Points(geometry, material);
    pointMesh.renderOrder = 8;
    rotatingGroup.add(pointMesh);

    const markers = inspectAnatomy ? new THREE.BufferGeometry() : null;
    let marked: Set<string> | undefined;
    if (markers) {
      markers.setAttribute('position', geometry.getAttribute('position'));
      markers.setIndex(new THREE.BufferAttribute(new Uint16Array(maxUnits), 1));
      markers.setDrawRange(0, 0);
      const markerMaterial = new THREE.PointsMaterial({
        size: 6.5, sizeAttenuation: false, color: 0xd9471a, map: pointTexture, alphaTest: .2,
        transparent: true, depthTest: false, depthWrite: false
      });
      const selection = new THREE.Points(markers, markerMaterial);
      selection.renderOrder = 10;
      rotatingGroup.add(selection);
      disposableGeometries.push(markers);
      disposableMaterials.push(markerMaterial);
    }

    const raycaster = new THREE.Raycaster();
    raycaster.params.Points = { threshold: Math.max(0.045, material.size * 1.6) };
    const pointer = new THREE.Vector2();
    let hoveredUnitId: string | null = null;
    const hideUnitTooltip = () => {
      hoveredUnitId = null;
      const tooltip = tooltipRef.current;
      if (!tooltip) return;
      tooltip.classList.remove('visible');
      tooltip.setAttribute('aria-hidden', 'true');
    };
    const showUnitTooltip = (unit: BrainUnit, event: PointerEvent) => {
      const tooltip = tooltipRef.current;
      if (!tooltip) return;
      const rect = container.getBoundingClientRect();
      tooltip.style.setProperty('--tooltip-x', `${Math.min(Math.max(event.clientX - rect.left, 0), rect.width - 234)}px`);
      tooltip.style.setProperty('--tooltip-y', `${Math.min(Math.max(event.clientY - rect.top, 62), rect.height - 62)}px`);
      if (hoveredUnitId !== unit.id) {
        tooltip.innerHTML = `
          <strong>${escapeTooltipText(unit.id)}</strong>
          <span>${escapeTooltipText(unit.region)} · ${escapeTooltipText(unit.probeId ?? 'probe n/a')}</span>
          <span>firing ${escapeTooltipText(unit.firingRate.toFixed(2))} Hz</span>
          ${unit.channelId ? `<span>channel ${escapeTooltipText(unit.channelId)}</span>` : ''}
          ${unit.quality ? `<span>quality ${escapeTooltipText(unit.quality)}</span>` : ''}
        `;
        hoveredUnitId = unit.id;
      }
      tooltip.classList.add('visible');
      tooltip.setAttribute('aria-hidden', 'false');
    };
    const handlePointerMove = (event: PointerEvent) => {
      if (!enableUnitHover) return;
      if (controls && event.buttons) return hideUnitTooltip();
      const rect = renderer.domElement.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const hit = raycaster.intersectObject(pointMesh, false)[0];
      const unitIndex = typeof hit?.index === 'number' ? hit.index : -1;
      const unit = propsRef.current.units[unitIndex];
      if (!unit) {
        hideUnitTooltip();
        return;
      }
      showUnitTooltip(unit, event);
    };
    if (enableUnitHover) {
      renderer.domElement.addEventListener('pointermove', handlePointerMove);
      renderer.domElement.addEventListener('pointerleave', hideUnitTooltip);
    }

    let disposed = false;
    const regionMaterialStates: RegionMaterialState[] = [];
    const loadRegionMeshes = (loader: OBJLoader, modelTransform: ModelTransform) => {
      Object.entries(effectiveRegionModelUrls).forEach(([region, url]) => {
        if (!url) return;
        loader.load(
          url,
          (object) => {
            if (disposed) return;
            const baseColor = new THREE.Color(REGION_COLORS[region] ?? REGION_COLORS.Other);
            let meshCount = 0;
            object.traverse((child) => {
              if (!(child instanceof THREE.Mesh)) return;
              meshCount += 1;
              const meshGeometry = child.geometry as THREE.BufferGeometry;
              transformAllenMeshGeometry(meshGeometry);
              disposableGeometries.push(meshGeometry);
              disposeMaterial(child.material);

              const meshMaterial = new THREE.MeshPhongMaterial({
                color: baseColor.clone().lerp(new THREE.Color(0xffffff), 0.2),
                emissive: baseColor.clone(),
                emissiveIntensity: 0.08,
                transparent: true,
                opacity: 0.16 * anatomyOpacity,
                shininess: 42,
                side: THREE.DoubleSide,
                depthWrite: false,
                depthTest: true,
                blending: THREE.AdditiveBlending
              });
              child.material = meshMaterial;
              child.renderOrder = 3;
              disposableMaterials.push(meshMaterial);

              const edgeGeometry = new THREE.EdgesGeometry(meshGeometry, 30);
              const edgeMaterial = new THREE.LineBasicMaterial({
                color: baseColor.clone().lerp(new THREE.Color(0xffffff), 0.18),
                transparent: true,
                opacity: 0.12 * anatomyOpacity,
                depthWrite: false,
                depthTest: true,
                blending: THREE.AdditiveBlending
              });
              const edgeLines = new THREE.LineSegments(edgeGeometry, edgeMaterial);
              edgeLines.renderOrder = 4;
              child.add(edgeLines);
              disposableGeometries.push(edgeGeometry);
              disposableMaterials.push(edgeMaterial);
              regionMaterialStates.push({ region, material: meshMaterial, edgeMaterial, baseColor });
            });
            if (meshCount === 0) return;
            applyModelTransform(object, modelTransform);
            regionGroup.add(object);
          },
          undefined,
          () => undefined
        );
      });
    };

    if (brainModelUrl && settings.loadModel) {
      const loader = new OBJLoader();
      loader.load(
        brainModelUrl,
        (object) => {
          if (disposed) return;
          let meshCount = 0;
          object.traverse((child) => {
            if (!(child instanceof THREE.Mesh)) return;
            meshCount += 1;
            const meshGeometry = child.geometry as THREE.BufferGeometry;
            transformAllenMeshGeometry(meshGeometry);
            disposableGeometries.push(meshGeometry);
            disposeMaterial(child.material);
            const meshMaterial = new THREE.MeshPhongMaterial({
              color: inspectAnatomy ? 0x8bcfc8 : 0xb6c7ce,
              emissive: inspectAnatomy ? 0x2a8f88 : 0x5f7f92,
              emissiveIntensity: 0.08,
              transparent: true,
              opacity: (inspectAnatomy ? 0.18 : effectiveQuality === 'high' ? 0.32 : 0.26) * anatomyOpacity,
              shininess: 22,
              side: THREE.DoubleSide,
              depthWrite: false,
              depthTest: true
            });
            child.material = meshMaterial;
            child.renderOrder = 0;
            disposableMaterials.push(meshMaterial);

            const edgeGeometry = new THREE.EdgesGeometry(meshGeometry, 28);
            const edgeMaterial = new THREE.LineBasicMaterial({
              color: 0x6d8794,
              transparent: true,
              opacity: (effectiveQuality === 'high' ? 0.18 : 0.12) * anatomyOpacity,
              depthWrite: false,
              depthTest: true
            });
            const edgeLines = new THREE.LineSegments(edgeGeometry, edgeMaterial);
            edgeLines.renderOrder = 2;
            child.add(edgeLines);
            disposableGeometries.push(edgeGeometry);
            disposableMaterials.push(edgeMaterial);
          });
          if (meshCount === 0) return;
          const modelTransform = normalizeModelObject(object);
          if (hideFallbackShellOnModelLoad) brainShell.visible = false;
          else brainShellMaterial.opacity = 0.055 * anatomyOpacity;
          anatomicalGroup.add(object);
          loadRegionMeshes(loader, modelTransform);
        },
        undefined,
        () => {
          if (!disposed && effectiveQuality === 'high') setEffectiveQuality('balanced');
        }
      );
    }

    let frameId = 0;
    let slowFrameCount = 0;
    let lastFrameTime = performance.now();
    const clock = new THREE.Clock();
    const startDirection = new THREE.Vector3(-.58, .65, .82).normalize();
    const paperWhite = new THREE.Color(0xfffdf8);
    const unitColor = new THREE.Color();
    const resize = () => {
      const width = Math.max(container.clientWidth, 1);
      const height = Math.max(container.clientHeight, 1);
      const overscanX = width * Math.max(0, sceneOverscanX ?? sceneOverscan);
      const overscanY = height * Math.max(0, sceneOverscanY ?? sceneOverscan);
      const renderWidth = Math.max(Math.round(width + overscanX * 2), 1);
      const renderHeight = Math.max(Math.round(height + overscanY * 2), 1);
      camera.aspect = renderWidth / renderHeight;
      camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(Math.tan(THREE.MathUtils.degToRad(baseCameraFov) / 2) * (renderHeight / height)));
      if (controls) {
        const halfAngle = Math.atan(Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * Math.min(camera.aspect, 1));
        const distance = 1.61 * scaledSceneScale / Math.sin(halfAngle);
        camera.position.copy(startDirection).multiplyScalar(distance).add(controls.target);
        camera.lookAt(controls.target);
        controls.saveState();
      }
      camera.updateProjectionMatrix();
      const visibleWorldHeight = 2 * camera.position.z * Math.tan(THREE.MathUtils.degToRad(baseCameraFov) / 2);
      const visibleWorldWidth = visibleWorldHeight * (width / height);
      viewportOffsetWorldX = sceneViewportOffsetX * visibleWorldWidth;
      viewportOffsetWorldY = -sceneViewportOffsetY * visibleWorldHeight;
      applySceneFocus();
      renderer.setSize(renderWidth, renderHeight, false);
      renderer.domElement.style.position = 'absolute';
      renderer.domElement.style.left = `${-overscanX}px`;
      renderer.domElement.style.top = `${-overscanY}px`;
      renderer.domElement.style.width = `${renderWidth}px`;
      renderer.domElement.style.height = `${renderHeight}px`;
    };
    const handleContextLost = (event: Event) => {
      event.preventDefault();
      setEffectiveQuality('fallback');
    };
    resize();
    const observer = new ResizeObserver(resize);
    observer.observe(container);
    renderer.domElement.addEventListener('webglcontextlost', handleContextLost, false);

    const animate = () => {
      frameId = window.requestAnimationFrame(animate);
      if (document.hidden) return;
      const now = performance.now();
      const frameDuration = now - lastFrameTime;
      lastFrameTime = now;
      if (frameDuration > 46 && clock.elapsedTime > 1.5) slowFrameCount += 1;
      else slowFrameCount = Math.max(0, slowFrameCount - 1);
      if (autoReduceQuality && slowFrameCount > 54 && effectiveQuality !== 'fallback') {
        setEffectiveQuality((quality) => lowerQuality(quality));
        slowFrameCount = -999;
        return;
      }

      const time = clock.getElapsedTime();
      const { units: activeUnits, stimulusKey: activeStimulus, highlightedUnitIds: activeHighlightedUnits, regionActivity: activeRegionActivity, selectedRegion: activeSelectedRegion } = propsRef.current;
      regionMaterialStates.forEach(({ region, material: regionMaterial, edgeMaterial, baseColor }, index) => {
        const state = clamp01(activeRegionActivity[region]);
        const selectedBoost = activeSelectedRegion === region || activeSelectedRegion === 'ALL' ? 0.24 : 0;
        const pulse = 0.52 + 0.48 * Math.sin(time * (1.4 + state * 1.8) + index * 0.9);
        const glow = clamp01(0.04 + state * (0.44 + pulse * 0.46) + selectedBoost);
        regionMaterial.opacity = (0.08 + glow * 0.38) * anatomyOpacity;
        regionMaterial.emissiveIntensity = 0.08 + glow * 1.25;
        regionMaterial.color.copy(baseColor).lerp(new THREE.Color(0xffffff), 0.12 + glow * 0.34);
        regionMaterial.emissive.copy(baseColor).lerp(new THREE.Color(0xfffdf8), glow * 0.22);
        edgeMaterial.opacity = (0.08 + glow * 0.36) * anatomyOpacity;
      });
      const colorAttr = geometry.getAttribute('color') as THREE.BufferAttribute;
      const positionAttr = geometry.getAttribute('position') as THREE.BufferAttribute;
      if (markers && marked !== activeHighlightedUnits) {
        const indices = markers.getIndex()!;
        let count = 0;
        activeUnits.forEach((unit, index) => {
          if (activeHighlightedUnits.has(unit.id)) indices.setX(count++, index);
        });
        indices.needsUpdate = true;
        markers.setDrawRange(0, count);
        marked = activeHighlightedUnits;
      }
      for (let index = 0; !inspectAnatomy && index < maxUnits; index += 1) {
        const unit = activeUnits[index % Math.max(activeUnits.length, 1)];
        if (!unit) continue;
        const highlighted = activeHighlightedUnits.has(unit.id);
        const intensity = firingIntensity(unit, index, activeStimulus, time, highlighted);
        const spike = Math.pow(intensity, 2.15);
        const regionColor = REGION_COLORS[unit.region] ?? REGION_COLORS.Other;
        unitColor
          .set(regionColor)
          .lerp(paperWhite, highlighted ? 0.28 + spike * 0.16 : 0.1 + spike * 0.2)
          .multiplyScalar(highlighted ? 0.86 + spike * 1.05 : 0.66 + spike * 0.94);
        colorAttr.setXYZ(index, unitColor.r, unitColor.g, unitColor.b);
        positionAttr.setXYZ(
          index,
          unit.x + Math.sin(time * 1.4 + index) * 0.003 * intensity,
          unit.y + Math.cos(time * 1.1 + index * 0.4) * 0.005 * intensity,
          unit.z
        );
      }
      if (controls) {
        const state = propsRef.current;
        if (camera.zoom !== state.zoom) {
          camera.zoom = state.zoom;
          camera.updateProjectionMatrix();
        }
        controls.autoRotate = state.rotating;
        controls.update(Math.min(frameDuration / 1000, .1));
      } else {
        colorAttr.needsUpdate = true;
        positionAttr.needsUpdate = true;
        rotatingGroup.rotation.y = autoRotate ? time * 0.055 : 0;
      }
      applySceneFocus();
      renderer.render(scene, camera);
    };
    animate();

    return () => {
      disposed = true;
      window.cancelAnimationFrame(frameId);
      observer.disconnect();
      controls?.dispose();
      orbit.current = null;
      renderer.domElement.removeEventListener('webglcontextlost', handleContextLost, false);
      renderer.domElement.removeEventListener('pointermove', handlePointerMove);
      renderer.domElement.removeEventListener('pointerleave', hideUnitTooltip);
      hideUnitTooltip();
      disposableGeometries.forEach((item) => item.dispose());
      disposableMaterials.forEach((item) => item.dispose());
      pointTexture.dispose();
      renderer.dispose();
      renderer.forceContextLoss();
      renderer.domElement.remove();
    };
  }, [anatomyOpacity, autoReduceQuality, autoRotate, brainModelUrl, compact, effectiveQuality, effectiveRegionModelUrls, emphasizeRelevantProbes, enableUnitHover, focusCenter, focusOnProbeCluster, focusOnUnitCluster, hideFallbackShellOnModelLoad, inspectAnatomy, sceneOffsetX, sceneOffsetY, sceneOverscan, sceneOverscanX, sceneOverscanY, sceneProbeTracks, sceneScale, sceneViewportOffsetX, sceneViewportOffsetY, settings, settings.cameraZ, settings.loadModel, settings.pixelRatio, settings.pointSize, settings.shellSegments, unitPointScale, visibleProbeIds, visibleUnits, webglFailed]);

  if (webglFailed) {
    return (
      <div className="brain-scene brain-scene-static-fallback" aria-label="3D brain visualization fallback">
        <span>3D view unavailable</span>
      </div>
    );
  }

  return (
    <>
      <div ref={mountRef} className={`brain-scene ${enableUnitHover ? 'interactive' : ''}`} aria-label="3D brain, probe, and unit activity visualization">
        {enableUnitHover ? <div ref={tooltipRef} className="brain-unit-tooltip" aria-hidden="true" /> : null}
      </div>
      {inspectAnatomy && <div className="recording-tools" role="group" aria-label="Anatomy view">
        <button className="study-icon" title="Auto-rotate" aria-label="Auto-rotate" aria-pressed={rotating} onClick={() => setRotating(!rotating)}><Orbit /></button>
        <button className="study-icon" title="Zoom out" aria-label="Zoom out" disabled={zoom <= .7} onClick={() => setZoom(Math.max(.7, zoom / 1.2))}><Minus /></button>
        <button className="study-icon" title="Zoom in" aria-label="Zoom in" disabled={zoom >= 2.5} onClick={() => setZoom(Math.min(2.5, zoom * 1.2))}><Plus /></button>
        <button className="study-icon" title="Reset view" aria-label="Reset view" onClick={() => { orbit.current?.reset(); setZoom(1); setRotating(false); }}><RotateCcw /></button>
      </div>}
    </>
  );
}

export default memo(BrainScene);
