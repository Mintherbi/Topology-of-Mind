import { useEffect, useMemo, useRef } from 'react';
import * as THREE from 'three';
import type { HomePointCloud, Point3D } from '../types';
import { REGION_COLORS } from '../fallbackData';

const MAX_RENDERED_POINTS_PER_CLOUD = 2400;

interface PointCloudSceneProps {
  clouds: HomePointCloud[];
  activeIndex?: number;
  className?: string;
  interactive?: boolean;
  highlightIndex?: number;
  highlightColor?: string;
  showPlaybackTrail?: boolean;
}

function colorForPoint(point: Point3D, index: number): THREE.Color {
  const color = REGION_COLORS[point.region ?? 'Other'] ?? REGION_COLORS.Other;
  const base = new THREE.Color(color);
  const intensity = 0.88 + ((point.value ?? (index % 100) / 100) * 0.18);
  return base.lerp(new THREE.Color(0x172026), 0.08).multiplyScalar(intensity);
}

function samplePoints(points: Point3D[], maxPoints: number): Point3D[] {
  if (points.length <= maxPoints) return points;
  if (maxPoints <= 1) return points.slice(0, Math.max(0, maxPoints));

  const lastIndex = points.length - 1;
  return Array.from({ length: maxPoints }, (_, index) => {
    const sourceIndex = Math.round((index / (maxPoints - 1)) * lastIndex);
    return points[sourceIndex];
  });
}

export default function PointCloudScene({
  clouds,
  activeIndex = 0,
  className,
  interactive = false,
  highlightIndex,
  highlightColor = '#29465a',
  showPlaybackTrail = false
}: PointCloudSceneProps) {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const cloudsRef = useRef(clouds);
  const activeRef = useRef(activeIndex);
  const highlightRef = useRef<number | undefined>(highlightIndex);
  const highlightColorRef = useRef(highlightColor);
  const showPlaybackTrailRef = useRef(showPlaybackTrail);

  const normalizedClouds = useMemo(
    () =>
      clouds
        .map((cloud) => ({
          ...cloud,
          points: samplePoints(cloud.points, MAX_RENDERED_POINTS_PER_CLOUD)
        }))
        .filter((cloud) => cloud.points.length > 0),
    [clouds]
  );

  useEffect(() => {
    cloudsRef.current = normalizedClouds;
  }, [normalizedClouds]);

  useEffect(() => {
    activeRef.current = activeIndex;
  }, [activeIndex]);

  useEffect(() => {
    highlightRef.current = highlightIndex;
  }, [highlightIndex]);

  useEffect(() => {
    highlightColorRef.current = highlightColor;
  }, [highlightColor]);

  useEffect(() => {
    showPlaybackTrailRef.current = showPlaybackTrail;
  }, [showPlaybackTrail]);

  useEffect(() => {
    const container = mountRef.current;
    if (!container || normalizedClouds.length === 0) return;

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(50, 1, 0.1, 100);
    camera.position.set(0, 0, 4.3);

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setClearColor(0xf8f9f8, 0);
    container.appendChild(renderer.domElement);

    const maxPoints = Math.max(...normalizedClouds.map((cloud) => cloud.points.length));
    const geometry = new THREE.BufferGeometry();
    const positions = new Float32Array(maxPoints * 3);
    const colors = new Float32Array(maxPoints * 3);
    const sizes = new Float32Array(maxPoints);

    for (let index = 0; index < maxPoints; index += 1) {
      const point = normalizedClouds[0].points[index % normalizedClouds[0].points.length];
      positions[index * 3] = point.x;
      positions[index * 3 + 1] = point.y;
      positions[index * 3 + 2] = point.z;
      const color = colorForPoint(point, index);
      colors[index * 3] = color.r;
      colors[index * 3 + 1] = color.g;
      colors[index * 3 + 2] = color.b;
      sizes[index] = 2.4 + ((point.value ?? 0.4) * 2.6);
    }

    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    geometry.setAttribute('size', new THREE.BufferAttribute(sizes, 1));

    const material = new THREE.PointsMaterial({
      vertexColors: true,
      size: interactive ? 0.035 : 0.022,
      transparent: true,
      opacity: interactive ? 0.92 : 0.74,
      blending: THREE.NormalBlending,
      depthWrite: false
    });
    const points = new THREE.Points(geometry, material);

    const pointGroup = new THREE.Group();
    scene.add(pointGroup);
    pointGroup.add(points);

    const highlightGeometry = new THREE.SphereGeometry(interactive ? 0.052 : 0.038, 18, 18);
    const highlightMaterial = new THREE.MeshBasicMaterial({ color: new THREE.Color(highlightColorRef.current), transparent: true, opacity: 0.94 });
    const highlight = new THREE.Mesh(highlightGeometry, highlightMaterial);
    highlight.visible = false;
    pointGroup.add(highlight);

    const trailPositions = new Float32Array(maxPoints * 3);
    const trailGeometry = new THREE.BufferGeometry();
    trailGeometry.setAttribute('position', new THREE.BufferAttribute(trailPositions, 3));
    trailGeometry.setDrawRange(0, 0);
    const trailMaterial = new THREE.LineBasicMaterial({ color: new THREE.Color(highlightColorRef.current), transparent: true, opacity: 0.42 });
    const trail = new THREE.Line(trailGeometry, trailMaterial);
    pointGroup.add(trail);

    const wireGeometry = new THREE.TorusKnotGeometry(1.18, 0.006, 180, 8, 2, 3);
    const wireMaterial = new THREE.MeshBasicMaterial({ color: 0x8fa4af, transparent: true, opacity: 0.16 });
    const wire = new THREE.Mesh(wireGeometry, wireMaterial);
    scene.add(wire);

    let frameId = 0;
    const clock = new THREE.Clock();
    const resize = () => {
      const width = Math.max(container.clientWidth, 1);
      const height = Math.max(container.clientHeight, 1);
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
      renderer.setSize(width, height, false);
    };
    resize();
    window.addEventListener('resize', resize);

    const animate = () => {
      frameId = window.requestAnimationFrame(animate);
      const time = clock.getElapsedTime();
      const activeClouds = cloudsRef.current;
      if (activeClouds.length > 0) {
        const current = activeClouds[activeRef.current % activeClouds.length];
        const next = activeClouds[(activeRef.current + 1) % activeClouds.length];
        const morph = (Math.sin(time * 0.22) + 1) / 2;
        const positionAttr = geometry.getAttribute('position') as THREE.BufferAttribute;
        const colorAttr = geometry.getAttribute('color') as THREE.BufferAttribute;
        for (let index = 0; index < maxPoints; index += 1) {
          const a = current.points[index % current.points.length];
          const b = next.points[index % next.points.length];
          const drift = Math.sin(time * 0.8 + index * 0.019) * 0.012;
          positionAttr.setXYZ(
            index,
            THREE.MathUtils.lerp(a.x, b.x, morph) + drift,
            THREE.MathUtils.lerp(a.y, b.y, morph) + Math.cos(time * 0.6 + index * 0.013) * 0.01,
            THREE.MathUtils.lerp(a.z, b.z, morph)
          );
          const color = colorForPoint(morph > 0.5 ? b : a, index);
          colorAttr.setXYZ(index, color.r, color.g, color.b);
        }
        positionAttr.needsUpdate = true;
        colorAttr.needsUpdate = true;

        const activeHighlightIndex = highlightRef.current;
        if (typeof activeHighlightIndex === 'number' && current.points.length > 0) {
          const clampedHighlightIndex = Math.max(0, Math.floor(activeHighlightIndex)) % current.points.length;
          const activePoint = current.points[clampedHighlightIndex];
          const activeColor = new THREE.Color(highlightColorRef.current);
          highlight.visible = true;
          highlight.position.set(activePoint.x, activePoint.y, activePoint.z);
          highlight.scale.setScalar(1 + Math.sin(time * 4.2) * 0.16);
          highlightMaterial.color.copy(activeColor);
          trailMaterial.color.copy(activeColor);

          if (showPlaybackTrailRef.current) {
            const trailStart = Math.max(0, clampedHighlightIndex - Math.min(80, current.points.length - 1));
            const trailLength = clampedHighlightIndex - trailStart + 1;
            for (let trailIndex = 0; trailIndex < trailLength; trailIndex += 1) {
              const trailPoint = current.points[trailStart + trailIndex];
              trailPositions[trailIndex * 3] = trailPoint.x;
              trailPositions[trailIndex * 3 + 1] = trailPoint.y;
              trailPositions[trailIndex * 3 + 2] = trailPoint.z;
            }
            trailGeometry.setDrawRange(0, trailLength);
            trailGeometry.attributes.position.needsUpdate = true;
          } else {
            trailGeometry.setDrawRange(0, 0);
          }
        } else {
          highlight.visible = false;
          trailGeometry.setDrawRange(0, 0);
        }
      }
      pointGroup.rotation.y = time * 0.08;
      pointGroup.rotation.x = Math.sin(time * 0.12) * 0.2;
      wire.rotation.x = time * 0.05;
      wire.rotation.y = time * 0.07;
      renderer.render(scene, camera);
    };
    animate();

    return () => {
      window.cancelAnimationFrame(frameId);
      window.removeEventListener('resize', resize);
      geometry.dispose();
      material.dispose();
      highlightGeometry.dispose();
      highlightMaterial.dispose();
      trailGeometry.dispose();
      trailMaterial.dispose();
      wireGeometry.dispose();
      wireMaterial.dispose();
      renderer.dispose();
      renderer.domElement.remove();
    };
  }, [normalizedClouds, interactive]);

  return <div ref={mountRef} className={className ?? 'scene-fill'} aria-label="Animated neural point cloud" />;
}