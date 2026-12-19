import { useEffect, useEffectEvent, useRef } from 'react';
import * as THREE from 'three';
import { glassMaterial, responseSurface } from '../utils/responseSurface';
import type { StudioMode } from '../utils/studioRoutes';
import type { Position, Route } from '../visitorClient';

interface DisplayGraph {
  nodes: { displayXYZ: [number, number, number] }[];
  edges: { fromId: number; toId: number; length: number }[];
}

interface StudioGraphProps {
  atlas: DisplayGraph;
  route: Route;
  position: Position;
  rotate: boolean;
  mode?: StudioMode;
  readOnly?: boolean;
  thickness?: number;
  zoom: number;
  onSelect: (id: number, stroke?: number[]) => void;
}

const defaultView = new THREE.Euler(-.24, .65, -.1, 'YXZ');

function projection(atlas: DisplayGraph) {
  const vertices = atlas.nodes.map(node => new THREE.Vector3(...node.displayXYZ));
  const points = vertices.map(() => new THREE.Vector3());
  const bounds = new THREE.Box3();
  const center = new THREE.Vector3();
  const extent = new THREE.Vector3();
  function update(rotation: THREE.Quaternion, width: number, height: number, zoom = 1, margin = 0) {
    points.forEach((point, index) => point.copy(vertices[index]).applyQuaternion(rotation));
    bounds.setFromPoints(points).expandByScalar(margin);
    bounds.getCenter(center);
    bounds.getSize(extent);
    const scale = zoom * Math.min((width - 40) / extent.x, (height - 38) / extent.y);
    for (const point of points) {
      point.sub(center);
      point.set(width / 2 + point.x * scale, height / 2 - point.y * scale, point.z);
    }
    return scale;
  }
  return { points, center, update };
}

function drawNetwork(context: CanvasRenderingContext2D, atlas: DisplayGraph, points: THREE.Vector3[],
                     route: Route, selection: Position, hover: number, width: number, height: number) {
  const dot = (point: THREE.Vector3, radius: number, fill: string, stroke: string, lineWidth: number) => {
    context.beginPath();
    context.arc(point.x, point.y, radius, 0, Math.PI * 2);
    context.fillStyle = fill;
    context.fill();
    context.lineWidth = lineWidth;
    context.strokeStyle = stroke;
    context.stroke();
  };
  context.clearRect(0, 0, width, height);
  context.beginPath();
  for (const { fromId, toId } of atlas.edges) {
    context.moveTo(points[fromId].x, points[fromId].y);
    context.lineTo(points[toId].x, points[toId].y);
  }
  context.lineWidth = .9;
  context.strokeStyle = 'rgba(14,92,102,.3)';
  context.stroke();
  const radius = width < 520 ? 2.5 : 3.6;
  for (const point of points) {
    dot(point, radius * (1 + point.z * .45), point.z > 0 ? '#0d5964' : '#177d89bd', '#e1ffffbf', .85);
  }
  if (route.ids.length > 1) {
    const origin = points[route.ids[0]];
    context.beginPath();
    context.moveTo(origin.x, origin.y);
    for (const id of route.ids) context.lineTo(points[id].x, points[id].y);
    context.lineJoin = 'round';
    context.lineWidth = 6;
    context.strokeStyle = '#ffffffcf';
    context.stroke();
    context.lineWidth = 3.5;
    context.strokeStyle = '#eb522c';
    context.stroke();
    for (const id of route.ids) dot(points[id], radius + 1.6, '#ed5329', '#fff', 1.5);
    dot(origin, 6.5, '#113941', 'white', 2.5);
  }
  const cursor = new THREE.Vector3().lerpVectors(points[selection.fromId], points[selection.toId], selection.position);
  dot(cursor, 14, '#fd612d24', '#ff603a', 1.5);
  dot(cursor, 7.5, '#ed5022', 'white', 2.5);
  if (hover >= 0) dot(points[hover], 6, '#fff', '#163e47', 2);
  const point = hover >= 0 ? points[hover] : cursor;
  const left = THREE.MathUtils.clamp(point.x + (point.x > width * .72 ? -87 : 26), 4, width - 66);
  const top = THREE.MathUtils.clamp(point.y - 52, 5, height - 32);
  const label = hover >= 0 ? hover : selection.nearest;
  const tag = hover >= 0 || selection.fromId === selection.toId ? `#${String(label).padStart(3, '0')}`
    : `${Math.round(selection.position * 100)}%`;
  context.beginPath();
  context.moveTo(point.x, point.y - 12);
  context.lineTo(left + 31, top + 13);
  context.strokeStyle = '#163a42';
  context.lineWidth = 1;
  context.stroke();
  context.fillStyle = '#163a42';
  context.beginPath();
  context.roundRect(left, top, 62, 27, 5);
  context.fill();
  context.font = 'bold 13px monospace';
  context.fillStyle = '#fff';
  context.textAlign = 'center';
  context.fillText(tag, left + 31, top + 18);
}

export default function StudioGraph({ atlas, route, position, rotate, mode = 'point', readOnly, thickness = 1, zoom, onSelect }: StudioGraphProps) {
  const surface = useRef<HTMLCanvasElement>(null);
  const network = useRef<HTMLCanvasElement>(null);
  const membrane = useRef<THREE.Mesh<THREE.BufferGeometry, THREE.ShaderMaterial> | null>(null);
  const current = useEffectEvent(() => ({ route, position, rotate, mode, zoom, onSelect }));
  const targetId = route.ids[route.ids.length - 1];

  useEffect(() => {
    const volume = surface.current!;
    const plot = network.current!;
    const context = plot.getContext('2d')!;
    const webgl = volume.getContext('webgl2', { alpha: true, antialias: true });
    const renderer = webgl && new THREE.WebGLRenderer({ canvas: volume, context: webgl, alpha: true, antialias: true });
    const scene = new THREE.Scene();
    const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, .1, 20);
    const chart = projection(atlas);
    const shell = new THREE.Mesh(new THREE.BufferGeometry(), glassMaterial());
    shell.visible = false;
    membrane.current = shell;
    scene.add(shell);
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)');
    let width = 0, height = 0, yaw = defaultView.y, pitch = defaultView.x, hover = -1;
    let elapsed = 0, previous = 0, animation = 0;
    let drag: { rotate: boolean; left: number; top: number; yaw: number; pitch: number;
      stroke?: { ids: number[]; trace: Path2D } } | null = null;
    const resize = new ResizeObserver(() => {
      width = plot.clientWidth;
      height = plot.clientHeight;
      const density = Math.min(2, window.devicePixelRatio);
      renderer?.setPixelRatio(density);
      renderer?.setSize(width, height, false);
      plot.width = width * density;
      plot.height = height * density;
      context.setTransform(density, 0, 0, density, 0, 0);
    });
    resize.observe(plot);

    function draw(now: number) {
      animation = window.requestAnimationFrame(draw);
      if (document.hidden || width < 46 || height < 46) return;
      const state = current();
      if (!reduced.matches && !drag && hover < 0) elapsed += Math.min(50, now - previous) / 1000;
      previous = now;
      shell.rotation.set(pitch + .04 * Math.sin(elapsed * .5), yaw + .12 * Math.sin(elapsed * .34), -.1, 'YXZ');
      shell.material.uniforms.time.value = elapsed;
      const scale = chart.update(shell.quaternion, width, height, state.zoom, shell.geometry.userData.margin);
      const halfWidth = width / (2 * scale), halfHeight = height / (2 * scale);
      Object.assign(camera, { left: -halfWidth, right: halfWidth, top: halfHeight, bottom: -halfHeight });
      camera.position.set(chart.center.x, chart.center.y, 6);
      camera.updateProjectionMatrix();
      renderer?.render(scene, camera);
      drawNetwork(context, atlas, chart.points, state.route, state.position, hover, width, height);
      if (drag?.stroke) {
        context.lineWidth = 2;
        context.strokeStyle = '#e9572b99';
        context.stroke(drag.stroke.trace);
      }
    }
    animation = window.requestAnimationFrame(draw);

    function nearest(left: number, top: number) {
      let best = -1, distance = Math.max(25, Math.min(width, height) * .11);
      chart.points.forEach((point, index) => {
        const separation = Math.hypot(point.x - left, point.y - top);
        if (separation < distance) {
          distance = separation;
          best = index;
        }
      });
      return best;
    }
    function traceTo(left: number, top: number, finish = false) {
      if (!drag?.stroke) return;
      const { ids, trace } = drag.stroke;
      const distance = Math.hypot(left - drag.left, top - drag.top);
      const spacing = Math.max(6, Math.min(width, height) * .018);
      if (distance < spacing && !finish) return;
      const steps = Math.ceil(distance / spacing);
      const count = ids.length;
      for (let step = 1; step <= steps; step++) {
        const id = nearest(THREE.MathUtils.lerp(drag.left, left, step / steps), THREE.MathUtils.lerp(drag.top, top, step / steps));
        if (id >= 0 && id !== ids[ids.length - 1]) ids.push(id);
      }
      trace.lineTo(left, top);
      drag.left = left;
      drag.top = top;
      if (count !== ids.length) current().onSelect(ids[ids.length - 1], ids.slice());
    }
    plot.onpointerdown = event => {
      if (!event.isPrimary || event.button !== 0) return;
      const state = current();
      const left = event.offsetX, top = event.offsetY;
      const id = nearest(left, top);
      drag = { rotate: state.rotate || (id < 0 && state.mode !== 'draw'), left, top, yaw, pitch };
      plot.setPointerCapture(event.pointerId);
      if (!drag.rotate && state.mode === 'draw') {
        drag.stroke = { ids: id < 0 ? [] : [id], trace: new Path2D() };
        drag.stroke.trace.moveTo(left, top);
      }
      if (!drag.rotate && id >= 0) state.onSelect(id, drag.stroke?.ids.slice());
      hover = -1;
    };
    plot.onpointermove = event => {
      if (!event.isPrimary) return;
      if (drag?.rotate) {
        yaw = drag.yaw + (event.offsetX - drag.left) * .009;
        pitch = THREE.MathUtils.clamp(drag.pitch + (event.offsetY - drag.top) * .009, -1.45, 1.45);
      } else if (drag?.stroke) {
        traceTo(event.offsetX, event.offsetY);
      } else {
        const state = current();
        const id = state.rotate ? -1 : nearest(event.offsetX, event.offsetY);
        if (drag && state.mode === 'point' && id >= 0 && id !== hover) state.onSelect(id);
        hover = id;
        plot.style.cursor = state.rotate || (id < 0 && state.mode !== 'draw') ? 'grab' : 'crosshair';
      }
    };
    plot.onpointerup = event => { if (event.isPrimary) traceTo(event.offsetX, event.offsetY, true); };
    plot.onlostpointercapture = () => { drag = null; hover = -1; };
    plot.onpointerleave = () => { hover = -1; };
    return () => {
      window.cancelAnimationFrame(animation);
      resize.disconnect();
      plot.onpointerdown = plot.onpointermove = plot.onpointerup = plot.onpointerleave = plot.onlostpointercapture = null;
      membrane.current = null;
      shell.geometry.dispose();
      shell.material.dispose();
      renderer?.dispose();
    };
  }, [atlas]);

  useEffect(() => {
    const shell = membrane.current;
    if (!shell) return;
    shell.visible = thickness > 0;
    if (!thickness || shell.geometry.userData.thickness === thickness) return;
    const rebuild = () => {
      const points = atlas.nodes.map(node => new THREE.Vector3(...node.displayXYZ));
      const geometry = responseSurface(points, atlas.edges, thickness);
      shell.geometry.dispose();
      shell.geometry = geometry;
    };
    if (!shell.geometry.hasAttribute('position')) return rebuild();
    const timer = window.setTimeout(rebuild, 85);
    return () => window.clearTimeout(timer);
  }, [atlas, thickness]);

  return (
    <div className="studio-graph">
      <canvas ref={surface} aria-hidden="true" />
      <canvas ref={network} role={readOnly ? 'img' : 'slider'} tabIndex={readOnly ? undefined : 0}
        aria-label={readOnly ? 'Projected photo state' : 'Target photo state'} aria-valuemin={readOnly ? undefined : 0}
        aria-valuemax={readOnly ? undefined : atlas.nodes.length - 1} aria-valuenow={readOnly ? undefined : targetId} onKeyDown={event => {
          if (readOnly) return;
          const keys: Record<string, number> = {
            ArrowLeft: targetId - 1, ArrowDown: targetId - 1, ArrowUp: targetId + 1, ArrowRight: targetId + 1,
            Home: 0, End: atlas.nodes.length - 1
          };
          if (Object.hasOwnProperty.call(keys, event.key)) {
            event.preventDefault();
            onSelect(THREE.MathUtils.clamp(keys[event.key], 0, atlas.nodes.length - 1));
          }
        }} />
    </div>
  );
}