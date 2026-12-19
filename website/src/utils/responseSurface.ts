import * as THREE from 'three';
import { MarchingCubes } from 'three/addons/objects/MarchingCubes.js';
import { EigenvalueDecomposition, Matrix } from 'ml-matrix';

interface Link {
  fromId: number;
  toId: number;
  length: number;
}

const resolution = 72;
const maxTriangles = 64000;

export function fitResponseSheet(points: THREE.Vector3[], links: Link[]) {
  const adjacent = points.map(() => new Set<number>());
  const fans = points.map(() => new Set<number>());
  const faces: [number, number, number][] = [];
  for (const { fromId, toId } of links) {
    adjacent[fromId].add(toId);
    adjacent[toId].add(fromId);
  }
  for (const { fromId, toId } of links) {
    for (const other of adjacent[fromId]) {
      if (other <= Math.max(fromId, toId) || !adjacent[toId].has(other)) continue;
      faces.push([fromId, toId, other]);
      fans[fromId].add(toId).add(other);
      fans[toId].add(fromId).add(other);
      fans[other].add(fromId).add(toId);
    }
  }

  const shifts = points.map(() => new THREE.Vector3());
  const votes = new Float64Array(points.length);
  const planar = new Float64Array(points.length);
  for (const [index, fan] of fans.entries()) {
    if (fan.size < 3) continue;
    const ids = [index, ...fan];
    const sample = new Matrix(ids.map(id => points[id].toArray()));
    const mean = new THREE.Vector3(...sample.mean('column'));
    sample.center('column');
    const fit = new EigenvalueDecomposition(sample.transpose().mmul(sample), { assumeSymmetric: true });
    const [normalVariance, middle, major] = fit.realEigenvalues;
    if (middle <= Number.EPSILON || major <= Number.EPSILON) continue;
    const flatness = 1 - THREE.MathUtils.smoothstep(normalVariance / middle, .025, .26);
    const breadth = THREE.MathUtils.smoothstep(middle / major, .055, .23);
    const confidence = flatness * breadth;
    const normal = new THREE.Vector3(...fit.eigenvectorMatrix.getColumn(0));
    const limit = .5 * Math.sqrt(middle / ids.length);
    for (const id of ids) {
      const influence = id === index ? 2 : 1;
      const offset = THREE.MathUtils.clamp(normal.dot(mean) - normal.dot(points[id]), -limit, limit);
      shifts[id].addScaledVector(normal, confidence * influence * offset);
      planar[id] += confidence * influence;
      votes[id] += influence;
    }
  }
  const vertices = points.map((point, id) => {
    const divisor = votes[id] || 1;
    planar[id] /= divisor;
    return point.clone().addScaledVector(shifts[id], 1 / divisor);
  });
  return { vertices, planar, faces, adjacent };
}

export function responseSurface(points: THREE.Vector3[], links: Link[], thickness = 1) {
  const box = new THREE.Box3().setFromPoints(points);
  const center = box.getCenter(new THREE.Vector3());
  const size = box.getSize(new THREE.Vector3());
  const span = Math.max(size.x, size.y, size.z);
  if (!span || !Number.isFinite(span)) throw new Error('Missing response coordinates');
  const radius = span * .073 * THREE.MathUtils.clamp(thickness, .65, 1.45);
  const half = (span / 2 + 1.5 * radius) / (1 - 8 / resolution);
  const spacing = 2 * half / resolution;
  const origin = center.clone().addScalar(-half);
  const { vertices, faces, adjacent, planar } = fitResponseSheet(points, links);
  const displacement = Math.max(...vertices.map((point, id) => point.distanceTo(points[id])));
  const grid = vertices.map(point => point.sub(origin).divideScalar(spacing));
  const width = radius / spacing;
  const material = new THREE.MeshBasicMaterial();
  const volume = new MarchingCubes(resolution, material, false, false, maxTriangles);
  const field = volume.field;
  volume.isolation = 0;
  field.fill(-3);

  const strength = new Float64Array(points.length);
  for (const { fromId, toId, length } of links) {
    const weight = 1 / (1 + length * length);
    strength[fromId] += weight;
    strength[toId] += weight;
  }
  const depths = adjacent.map((neighbors, id) => {
    const density = Math.min(1, neighbors.size / 12);
    const branch = .58 + .46 * strength[id] / Math.max(1, neighbors.size) + .19 * density;
    const sheet = .5 + .1 * Math.min(1, neighbors.size / 6);
    return width * THREE.MathUtils.lerp(branch, sheet, THREE.MathUtils.smoothstep(planar[id], .08, .78));
  });

  const bounds = new THREE.Box3();
  const offset = new THREE.Vector3();
  const delta = new THREE.Vector3();
  const side = new THREE.Vector3();
  const normal = new THREE.Vector3();
  const along = new THREE.Vector3();
  const across = new THREE.Vector3();
  function fillBand(from: number, to: number, third?: number) {
    const first = grid[from], last = grid[to];
    const startDepth = depths[from];
    const depthChange = depths[to] - startDepth;
    const faceChange = third === undefined ? 0 : depths[third] - startDepth;
    bounds.makeEmpty().expandByPoint(first).expandByPoint(last);
    delta.subVectors(last, first);
    if (third === undefined) {
      along.copy(delta).divideScalar(delta.lengthSq() || 1);
    } else {
      bounds.expandByPoint(grid[third]);
      side.subVectors(grid[third], first);
      normal.crossVectors(delta, side);
      const areaSquared = normal.lengthSq();
      if (areaSquared < 1e-12) return;
      along.crossVectors(side, normal).divideScalar(areaSquared);
      across.crossVectors(normal, delta).divideScalar(areaSquared);
      normal.normalize();
    }
    bounds.expandByScalar(Math.max(startDepth, depths[to], depths[third ?? from]) + 3);
    const min = bounds.min.ceil().clampScalar(1, resolution - 2);
    const max = bounds.max.floor().clampScalar(1, resolution - 2);
    for (let layer = min.z; layer <= max.z; layer++) {
      for (let row = min.y; row <= max.y; row++) {
        const base = resolution * (row + resolution * layer);
        for (let column = min.x; column <= max.x; column++) {
          offset.set(column - first.x, row - first.y, layer - first.z);
          const longitudinal = offset.dot(along);
          let distance: number;
          if (third === undefined) {
            const position = THREE.MathUtils.clamp(longitudinal, 0, 1);
            distance = startDepth + position * depthChange - offset.addScaledVector(delta, -position).length();
          } else {
            const transverse = offset.dot(across);
            if (longitudinal < 0 || transverse < 0 || longitudinal + transverse > 1) continue;
            distance = startDepth + longitudinal * depthChange + transverse * faceChange - Math.abs(offset.dot(normal));
          }
          const sample = base + column;
          field[sample] = Math.max(field[sample], distance);
        }
      }
    }
  }
  for (const { fromId, toId } of links) fillBand(fromId, toId);
  for (const [first, second, third] of faces) fillBand(first, second, third);
  const smoothing = THREE.MathUtils.smoothstep(width, 2.75, 4);
  volume.blur(.15 + .5 * smoothing);
  if (smoothing > 0) volume.blur(.65 * smoothing);
  volume.update();
  const count = volume.geometry.drawRange.count;
  volume.geometry.dispose();
  material.dispose();
  if (!count || count > maxTriangles * 3) throw new Error('Incomplete response surface');
  const surface = new THREE.BufferGeometry();
  for (const name of ['position', 'normal']) {
    const values = volume.geometry.getAttribute(name).array.slice(0, count * 3);
    surface.setAttribute(name, new THREE.BufferAttribute(values, 3));
  }
  surface.scale(half, half, half);
  surface.translate(center.x, center.y, center.z);
  surface.userData.margin = Math.max(...depths) * spacing + displacement;
  surface.userData.thickness = thickness;
  return surface;
}

export function glassMaterial(opacity = 1) {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    uniforms: { time: { value: 0 }, opacity: { value: opacity } },
    vertexShader: `
      varying vec3 facing, local;
      void main() {
        local = position;
        facing = normalMatrix * normal;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.);
      }`,
    fragmentShader: `
      varying vec3 facing, local;
      uniform float time, opacity;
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
        gl_FragColor = vec4(tint, opacity * clamp(.32 + .53 * rim + .52 * light + .6 * lines, 0., 1.));
      }`
  });
}