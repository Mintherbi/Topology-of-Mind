import { useEffect, useEffectEvent, useRef } from 'react';
import * as THREE from 'three';
import { ConvexHull } from 'three/addons/math/ConvexHull.js';
import type { Position, Route } from '../visitorClient';

interface DisplayGraph {
  nodes: { displayXYZ: [number, number, number] }[];
  edges: { fromId: number; toId: number }[];
}

interface StudioGraphProps {
  atlas: DisplayGraph;
  route: Route;
  position: Position;
  rotate: boolean;
  readOnly?: boolean;
  zoom: number;
  onSelect: (id: number) => void;
}

function membrane(points: THREE.Vector3[]) {
  const { faces } = new ConvexHull().setFromPoints(points);
  const geometry = new THREE.SphereGeometry(1, 144, 96);
  const vertices = geometry.attributes.position;
  const direction = new THREE.Vector3();
  for (let index = 0; index < vertices.count; index++) {
    direction.fromBufferAttribute(vertices, index).normalize();
    let support = 0;
    for (const face of faces) {
      support += Math.max(0, direction.dot(face.normal) / (face.constant + .024)) ** 5;
    }
    const radius = (support / faces.length) ** (-1 / 5);
    const wave = Math.sin(3.7 * direction.x + direction.y) * Math.sin(3.1 * direction.y + direction.z);
    direction.multiplyScalar(radius * (.92 + .055 * wave));
    vertices.setXYZ(index, direction.x, direction.y, direction.z);
  }
  geometry.computeVertexNormals();
  const material = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    uniforms: { time: { value: 0 } },
    vertexShader: `
      varying vec3 facing, local;
      uniform float time;
      void main() {
        local = position;
        facing = normalMatrix * normal;
        float ripple = .015 * sin(6. * position.x + time) * cos(position.y * 5. - time);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position + normal * ripple, 1.);
      }`,
    fragmentShader: `
      varying vec3 facing, local;
      uniform float time;
      float ribbon(float distance, float width) { return exp(-distance * distance / width); }
      void main() {
        vec3 norm = normalize(facing);
        vec3 ray = reflect(vec3(0., 0., -1.), norm);
        float rim = pow(1. - abs(norm.z), 1.65);
        float flow = ray.y - ray.x * .25 + .23 * sin(local.y * 6. + local.z * 4. + time * .5);
        float light = ribbon(flow - .63, .024) * smoothstep(-.15, .7, -ray.x);
        light += .68 * ribbon(flow + .72, .002) + .4 * ribbon(flow + .64, .00075);
        light += .86 * ribbon(norm.z - .185, .006) + pow(max(0., dot(ray, normalize(vec3(-.6,.48,.7)))), 20.);
        float curve = local.y * 10. + 1.9 * sin(local.x * 4. - local.z * 3. + time * .15);
        float lines = ribbon(sin(curve * 4.), .009) * .27;
        vec3 tint = mix(vec3(.18,.74,.78), vec3(.71,1.,.83), .5 + .45 * sin(local.x * 5. + local.z * 3.));
        tint = mix(tint, vec3(.2,.38,.66), smoothstep(.24,.95, -norm.y + .27 * norm.x) * .8);
        tint = mix(tint, vec3(.06,.31,.41), rim);
        tint = mix(tint, vec3(1.,.73,.61), .55 * ribbon(norm.z - .30, .015) * abs(norm.x));
        tint = mix(tint, vec3(1.), clamp(light + lines, 0., 1.));
        gl_FragColor = vec4(tint, clamp(.36 + .53 * rim + .52 * light + .6 * lines, 0., 1.));
      }`
  });
  return new THREE.Mesh(geometry, material);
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

export default function StudioGraph({ atlas, route, position, rotate, readOnly, zoom, onSelect }: StudioGraphProps) {
  const surface = useRef<HTMLCanvasElement>(null);
  const network = useRef<HTMLCanvasElement>(null);
  const current = useEffectEvent(() => ({ route, position, rotate, zoom, onSelect }));
  const targetId = route.ids[route.ids.length - 1];

  useEffect(() => {
    const volume = surface.current!;
    const plot = network.current!;
    const context = plot.getContext('2d')!;
    const webgl = volume.getContext('webgl2', { alpha: true, antialias: true });
    const renderer = webgl && new THREE.WebGLRenderer({ canvas: volume, context: webgl, alpha: true, antialias: true });
    const scene = new THREE.Scene();
    const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, .1, 20);
    const points = atlas.nodes.map(node => new THREE.Vector3(...node.displayXYZ));
    const shell = membrane(points);
    scene.add(shell);
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)');
    const bounds = new THREE.Box3();
    const samples: THREE.Vector3[] = [];
    const vertices = shell.geometry.attributes.position;
    for (let index = 0; index < vertices.count; index += 7) {
      samples.push(new THREE.Vector3().fromBufferAttribute(vertices, index));
    }
    const projected = points.map(() => new THREE.Vector3());
    const rotated = new THREE.Vector3();
    const center = new THREE.Vector3();
    const extent = new THREE.Vector3();
    let width = 0, height = 0, yaw = .65, pitch = -.24, hover = -1;
    let elapsed = 0, previous = 0, animation = 0;
    let drag: { rotate: boolean; left: number; top: number; yaw: number; pitch: number } | null = null;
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
      bounds.makeEmpty();
      for (const point of samples) bounds.expandByPoint(rotated.copy(point).applyQuaternion(shell.quaternion));
      bounds.getCenter(center);
      bounds.getSize(extent);
      const scale = state.zoom * Math.min((width - 40) / extent.x, (height - 38) / extent.y);
      const halfWidth = width / (2 * scale), halfHeight = height / (2 * scale);
      Object.assign(camera, { left: -halfWidth, right: halfWidth, top: halfHeight, bottom: -halfHeight });
      camera.position.set(center.x, center.y, 6);
      camera.updateProjectionMatrix();
      projected.forEach((point, index) => {
        point.copy(points[index]).applyQuaternion(shell.quaternion).sub(center);
        point.set(width / 2 + point.x * scale, height / 2 - point.y * scale, point.z);
      });
      renderer?.render(scene, camera);
      drawNetwork(context, atlas, projected, state.route, state.position, hover, width, height);
    }
    animation = window.requestAnimationFrame(draw);

    function nearest(event: PointerEvent) {
      const rect = plot.getBoundingClientRect();
      let best = -1, distance = Math.max(25, Math.min(width, height) * .11);
      projected.forEach((point, index) => {
        const separation = Math.hypot(point.x - (event.clientX - rect.left), point.y - (event.clientY - rect.top));
        if (separation < distance) {
          distance = separation;
          best = index;
        }
      });
      return best;
    }
    plot.onpointerdown = event => {
      if (!event.isPrimary || event.button !== 0) return;
      const id = nearest(event);
      drag = { rotate: current().rotate || id < 0, left: event.clientX, top: event.clientY, yaw, pitch };
      plot.setPointerCapture(event.pointerId);
      if (!drag.rotate) current().onSelect(id);
      hover = -1;
    };
    plot.onpointermove = event => {
      if (!event.isPrimary) return;
      if (drag?.rotate) {
        yaw = drag.yaw + (event.clientX - drag.left) * .009;
        pitch = THREE.MathUtils.clamp(drag.pitch + (event.clientY - drag.top) * .009, -1.45, 1.45);
      } else {
        const id = current().rotate ? -1 : nearest(event);
        if (drag && id >= 0 && id !== hover) current().onSelect(id);
        hover = id;
        plot.style.cursor = id < 0 ? 'grab' : 'crosshair';
      }
    };
    plot.onlostpointercapture = () => { drag = null; hover = -1; };
    plot.onpointerleave = () => { hover = -1; };
    return () => {
      window.cancelAnimationFrame(animation);
      resize.disconnect();
      plot.onpointerdown = plot.onpointermove = plot.onpointerleave = plot.onlostpointercapture = null;
      shell.geometry.dispose();
      shell.material.dispose();
      renderer?.dispose();
    };
  }, [atlas]);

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