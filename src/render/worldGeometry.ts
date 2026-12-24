import * as THREE from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import type { AtlasRect } from "./textures.js";

// Shared procedural geometry for the Karang Selatan world: a vertex colored
// batch builder plus original vegetation and prop shapes. Vegetation is
// built from branched trunks and clustered, noise displaced canopy masses.
// There are no plain cone trees anywhere in this file.

export function mulberry(seed: number): () => number {
  let value = seed >>> 0;
  return () => {
    value += 0x6d2b79f5;
    let t = value;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export const clamp = (v: number, min: number, max: number): number => Math.max(min, Math.min(max, v));
export const lerp = (a: number, b: number, t: number): number => a + (b - a) * t;
export const smoothstep = (a: number, b: number, v: number): number => {
  const t = clamp((v - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
};

function hash2(x: number, y: number): number {
  const s = Math.sin(x * 127.1 + y * 311.7) * 43758.5453;
  return s - Math.floor(s);
}

export function valueNoise2(x: number, y: number): number {
  const xi = Math.floor(x);
  const yi = Math.floor(y);
  const xf = x - xi;
  const yf = y - yi;
  const u = xf * xf * (3 - 2 * xf);
  const v = yf * yf * (3 - 2 * yf);
  return lerp(
    lerp(hash2(xi, yi), hash2(xi + 1, yi), u),
    lerp(hash2(xi, yi + 1), hash2(xi + 1, yi + 1), u),
    v
  );
}

export function fbm2(x: number, y: number, octaves = 3): number {
  let sum = 0;
  let amp = 0.55;
  let freq = 1;
  for (let i = 0; i < octaves; i++) {
    sum += amp * valueNoise2(x * freq, y * freq);
    freq *= 2.13;
    amp *= 0.5;
  }
  return sum;
}

const _euler = new THREE.Euler();
const _quat = new THREE.Quaternion();
const _pos = new THREE.Vector3();
const _scale = new THREE.Vector3();

export function composeMatrix(
  x: number,
  y: number,
  z: number,
  rotY = 0,
  scale = 1,
  scaleY?: number,
  rotX = 0,
  rotZ = 0
): THREE.Matrix4 {
  _euler.set(rotX, rotY, rotZ);
  _quat.setFromEuler(_euler);
  _pos.set(x, y, z);
  _scale.set(scale, scaleY ?? scale, scale);
  return new THREE.Matrix4().compose(_pos, _quat, _scale);
}

function ensureColor(geo: THREE.BufferGeometry, color: THREE.Color): void {
  const count = (geo.attributes.position as THREE.BufferAttribute).count;
  const existing = geo.attributes.color as THREE.BufferAttribute | undefined;
  if (existing) {
    for (let i = 0; i < count; i++) {
      existing.setXYZ(i, existing.getX(i) * color.r, existing.getY(i) * color.g, existing.getZ(i) * color.b);
    }
    return;
  }
  const colors = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) {
    colors[i * 3] = color.r;
    colors[i * 3 + 1] = color.g;
    colors[i * 3 + 2] = color.b;
  }
  geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
}

function remapUv(geo: THREE.BufferGeometry, rect: AtlasRect): void {
  const uv = geo.attributes.uv as THREE.BufferAttribute;
  for (let i = 0; i < uv.count; i++) {
    uv.setXY(i, rect.u0 + uv.getX(i) * (rect.u1 - rect.u0), rect.v0 + uv.getY(i) * (rect.v1 - rect.v0));
  }
}

// Collects transformed, vertex colored parts and merges them into one
// geometry, so a whole chunk of props or a building cluster is one draw.
export class GeoBatch {
  private parts: THREE.BufferGeometry[] = [];
  private white = new THREE.Color(1, 1, 1);

  get empty(): boolean {
    return this.parts.length === 0;
  }

  add(geo: THREE.BufferGeometry, matrix?: THREE.Matrix4, color?: THREE.Color, uvRect?: AtlasRect): this {
    let part = geo.index ? geo.toNonIndexed() : geo.clone();
    if (!part.attributes.uv) {
      const count = (part.attributes.position as THREE.BufferAttribute).count;
      part.setAttribute("uv", new THREE.BufferAttribute(new Float32Array(count * 2), 2));
    }
    if (uvRect) remapUv(part, uvRect);
    ensureColor(part, color ?? this.white);
    if (matrix) part.applyMatrix4(matrix);
    // Keep only the attributes every part shares so merging never fails.
    for (const name of Object.keys(part.attributes)) {
      if (name !== "position" && name !== "normal" && name !== "uv" && name !== "color") {
        part.deleteAttribute(name);
      }
    }
    this.parts.push(part);
    return this;
  }

  addBox(
    w: number,
    h: number,
    d: number,
    x: number,
    y: number,
    z: number,
    color: THREE.Color,
    rotY = 0,
    rotX = 0,
    rotZ = 0
  ): this {
    return this.add(new THREE.BoxGeometry(w, h, d), composeMatrix(x, y, z, rotY, 1, 1, rotX, rotZ), color);
  }

  // Box whose side faces sample one atlas cell and whose top samples another.
  addAtlasBox(
    w: number,
    h: number,
    d: number,
    x: number,
    y: number,
    z: number,
    side: AtlasRect,
    top: AtlasRect,
    tint: THREE.Color,
    rotY = 0
  ): this {
    const geo = new THREE.BoxGeometry(w, h, d);
    const uv = geo.attributes.uv as THREE.BufferAttribute;
    // BoxGeometry face order: +x, -x, +y, -y, +z, -z, four verts each.
    for (let face = 0; face < 6; face++) {
      const rect = face === 2 || face === 3 ? top : side;
      for (let v = 0; v < 4; v++) {
        const i = face * 4 + v;
        uv.setXY(i, rect.u0 + uv.getX(i) * (rect.u1 - rect.u0), rect.v0 + uv.getY(i) * (rect.v1 - rect.v0));
      }
    }
    return this.add(geo, composeMatrix(x, y, z, rotY), tint);
  }

  addCylinderBetween(
    a: THREE.Vector3,
    b: THREE.Vector3,
    r1: number,
    r2: number,
    color: THREE.Color,
    segments = 6
  ): this {
    return this.add(cylinderBetweenGeo(a, b, r1, r2, segments), undefined, color);
  }

  build(): THREE.BufferGeometry {
    const merged = mergeGeometries(this.parts, false) as THREE.BufferGeometry;
    for (const part of this.parts) part.dispose();
    this.parts = [];
    merged.computeBoundingSphere();
    return merged;
  }
}

const _dir = new THREE.Vector3();
const _mid = new THREE.Vector3();
const _up = new THREE.Vector3(0, 1, 0);
const _q = new THREE.Quaternion();

export function cylinderBetweenGeo(
  a: THREE.Vector3,
  b: THREE.Vector3,
  r1: number,
  r2: number,
  segments = 6
): THREE.BufferGeometry {
  _dir.subVectors(b, a);
  const length = Math.max(0.001, _dir.length());
  const geo = new THREE.CylinderGeometry(r2, r1, length, segments, 1);
  _q.setFromUnitVectors(_up, _dir.normalize());
  _mid.addVectors(a, b).multiplyScalar(0.5);
  geo.applyMatrix4(new THREE.Matrix4().compose(_mid, _q, new THREE.Vector3(1, 1, 1)));
  return geo;
}

// Noise displaced icosahedron: the canopy and rock workhorse. Displacement is
// a pure function of direction so duplicated face verts stay welded.
export function displacedBlob(
  radius: number,
  detail: number,
  seed: number,
  flattenY: number,
  jitter: number
): THREE.BufferGeometry {
  const geo = new THREE.IcosahedronGeometry(radius, detail);
  const pos = geo.attributes.position as THREE.BufferAttribute;
  const v = new THREE.Vector3();
  for (let i = 0; i < pos.count; i++) {
    v.fromBufferAttribute(pos, i);
    const n = fbm2(v.x / radius * 1.6 + seed * 7.3, (v.y + v.z) / radius * 1.6 - seed * 3.1, 3);
    const scale = 1 + (n - 0.5) * 2 * jitter;
    v.multiplyScalar(scale);
    v.y *= flattenY;
    pos.setXYZ(i, v.x, v.y, v.z);
  }
  geo.computeVertexNormals();
  return geo;
}

function paintCanopy(geo: THREE.BufferGeometry, base: THREE.Color, rng: () => number, topLight: number): void {
  const pos = geo.attributes.position as THREE.BufferAttribute;
  let minY = Number.POSITIVE_INFINITY;
  let maxY = Number.NEGATIVE_INFINITY;
  for (let i = 0; i < pos.count; i++) {
    minY = Math.min(minY, pos.getY(i));
    maxY = Math.max(maxY, pos.getY(i));
  }
  const colors = new Float32Array(pos.count * 3);
  const c = new THREE.Color();
  for (let i = 0; i < pos.count; i++) {
    const t = (pos.getY(i) - minY) / Math.max(0.001, maxY - minY);
    const shade = 0.52 + t * topLight + (rng() - 0.5) * 0.10;
    c.copy(base).multiplyScalar(shade);
    colors[i * 3] = c.r;
    colors[i * 3 + 1] = c.g;
    colors[i * 3 + 2] = c.b;
  }
  geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
}

const TRUNK = new THREE.Color(0x5d4630);
const TRUNK_DARK = new THREE.Color(0x4a3826);
const PALM_TRUNK = new THREE.Color(0x7d6547);

// Broadleaf: bent trunk, three to four structural branches, clustered canopy
// blobs with a darker underside. Roughly 8 m tall at scale 1.
export function broadleafGeo(seed: number): THREE.BufferGeometry {
  const rng = mulberry(seed);
  const batch = new GeoBatch();
  const lean = (rng() - 0.5) * 0.9;
  const base = new THREE.Vector3(0, -0.3, 0);
  const mid = new THREE.Vector3(lean * 0.4, 2.4, (rng() - 0.5) * 0.5);
  const crown = new THREE.Vector3(lean, 4.1 + rng() * 0.7, (rng() - 0.5) * 0.6);
  batch.addCylinderBetween(base, mid, 0.34, 0.24, TRUNK, 7);
  batch.addCylinderBetween(mid, crown, 0.24, 0.13, TRUNK, 6);
  // Root flare.
  for (let i = 0; i < 4; i++) {
    const a = (i / 4) * Math.PI * 2 + rng();
    batch.addCylinderBetween(
      new THREE.Vector3(0, 0.55, 0),
      new THREE.Vector3(Math.cos(a) * 0.85, -0.25, Math.sin(a) * 0.85),
      0.13,
      0.05,
      TRUNK_DARK,
      5
    );
  }
  const green = new THREE.Color().setHSL(0.27 + rng() * 0.04, 0.38, 0.22 + rng() * 0.05);
  const blobs = 5;
  for (let i = 0; i < blobs; i++) {
    const angle = (i / blobs) * Math.PI * 2 + rng() * 0.8;
    const dist = i === 0 ? 0 : 1.15 + rng() * 1.15;
    const center = new THREE.Vector3(
      crown.x + Math.cos(angle) * dist,
      crown.y + 1.15 + rng() * 1.5 - dist * 0.22,
      crown.z + Math.sin(angle) * dist
    );
    if (i > 0) {
      batch.addCylinderBetween(crown, center.clone().add(new THREE.Vector3(0, -0.5, 0)), 0.11, 0.045, TRUNK_DARK, 5);
    }
    const radius = (i === 0 ? 2.15 : 1.35 + rng() * 0.75);
    const blob = displacedBlob(radius, i < 2 ? 1 : 0, seed + i * 13, 0.78, 0.30);
    paintCanopy(blob, green, rng, 0.75);
    batch.add(blob, composeMatrix(center.x, center.y, center.z, rng() * Math.PI));
  }
  return batch.build();
}

// Highland pine: tall straight trunk with layered, irregular branch whorls.
// Each whorl is a flattened displaced disc that droops at the rim, never a
// single cone. Roughly 11 m tall at scale 1.
export function pineGeo(seed: number): THREE.BufferGeometry {
  const rng = mulberry(seed);
  const batch = new GeoBatch();
  const leanX = (rng() - 0.5) * 0.7;
  const leanZ = (rng() - 0.5) * 0.7;
  const top = new THREE.Vector3(leanX, 10.6, leanZ);
  batch.addCylinderBetween(new THREE.Vector3(0, -0.3, 0), new THREE.Vector3(leanX * 0.4, 4.5, leanZ * 0.4), 0.30, 0.20, TRUNK_DARK, 7);
  batch.addCylinderBetween(new THREE.Vector3(leanX * 0.4, 4.5, leanZ * 0.4), top, 0.20, 0.05, TRUNK_DARK, 6);
  const green = new THREE.Color().setHSL(0.33 + rng() * 0.03, 0.40, 0.22 + rng() * 0.05);
  const whorls = 6;
  for (let i = 0; i < whorls; i++) {
    const t = i / (whorls - 1);
    const y = 3.4 + t * 6.6;
    const radius = lerp(2.55, 0.55, Math.pow(t, 0.85)) * (0.9 + rng() * 0.25);
    const cx = leanX * (y / 10.6);
    const cz = leanZ * (y / 10.6);
    const disc = new THREE.CylinderGeometry(radius * 0.34, radius, 0.62, 8, 1, true);
    const pos = disc.attributes.position as THREE.BufferAttribute;
    for (let vIdx = 0; vIdx < pos.count; vIdx++) {
      const px = pos.getX(vIdx);
      const pz = pos.getZ(vIdx);
      const rim = Math.hypot(px, pz) / radius;
      const n = fbm2(px * 0.9 + seed, pz * 0.9 - i * 3.7, 2);
      const grow = 1 + (n - 0.5) * 0.55 * rim;
      pos.setX(vIdx, px * grow);
      pos.setZ(vIdx, pz * grow);
      if (pos.getY(vIdx) < 0) pos.setY(vIdx, pos.getY(vIdx) - rim * rim * 0.55);
    }
    disc.computeVertexNormals();
    paintCanopy(disc, green, rng, 0.85);
    batch.add(disc, composeMatrix(cx, y, cz, rng() * Math.PI, 1, 1, (rng() - 0.5) * 0.07, (rng() - 0.5) * 0.07));
    // A few bare branch stubs under the lowest whorls.
    if (i < 2) {
      for (let b = 0; b < 3; b++) {
        const a = rng() * Math.PI * 2;
        batch.addCylinderBetween(
          new THREE.Vector3(cx, y - 0.4, cz),
          new THREE.Vector3(cx + Math.cos(a) * radius * 0.8, y - 0.85, cz + Math.sin(a) * radius * 0.8),
          0.05,
          0.02,
          TRUNK_DARK,
          4
        );
      }
    }
  }
  // Leader tuft.
  const tip = displacedBlob(0.55, 0, seed + 99, 1.35, 0.3);
  paintCanopy(tip, green, rng, 0.9);
  batch.add(tip, composeMatrix(top.x, top.y + 0.35, top.z));
  return batch.build();
}

// Coastal palm: curved segmented trunk, drooping frond ribbons, nut cluster.
export function palmGeo(seed: number): THREE.BufferGeometry {
  const rng = mulberry(seed);
  const batch = new GeoBatch();
  const lean = 0.9 + rng() * 0.9;
  let prev = new THREE.Vector3(0, -0.3, 0);
  const segments = 5;
  let crown = prev.clone();
  for (let i = 1; i <= segments; i++) {
    const t = i / segments;
    crown = new THREE.Vector3(lean * t * t * 2.2, t * 6.4, Math.sin(t * 2.2 + seed) * 0.35);
    batch.addCylinderBetween(prev, crown, lerp(0.30, 0.16, t), lerp(0.27, 0.14, t), PALM_TRUNK, 7);
    // Ring scar at each joint.
    const ring = new THREE.CylinderGeometry(lerp(0.32, 0.19, t), lerp(0.32, 0.19, t), 0.09, 7, 1, true);
    batch.add(ring, composeMatrix(crown.x, crown.y, crown.z), TRUNK_DARK);
    prev = crown.clone();
  }
  const green = new THREE.Color().setHSL(0.29 + rng() * 0.04, 0.46, 0.30);
  const fronds = 9;
  for (let i = 0; i < fronds; i++) {
    const angle = (i / fronds) * Math.PI * 2 + rng() * 0.5;
    const length = 3.1 + rng() * 1.1;
    const lift = 0.55 + rng() * 0.75;
    // Tapered ribbon of four quads that arcs up then droops.
    const positions: number[] = [];
    const colors: number[] = [];
    const uvs: number[] = [];
    const c = new THREE.Color();
    const dirX = Math.cos(angle);
    const dirZ = Math.sin(angle);
    const sideX = -dirZ;
    const sideZ = dirX;
    let prevL: number[] | null = null;
    let prevR: number[] | null = null;
    for (let sIdx = 0; sIdx <= 4; sIdx++) {
      const t = sIdx / 4;
      const dist = t * length;
      const y = crown.y + Math.sin(t * Math.PI * 0.62) * lift - t * t * 1.65;
      const width = 0.34 * (1 - t * 0.82) + 0.03;
      const cx = crown.x + dirX * dist;
      const cz = crown.z + dirZ * dist;
      const left = [cx + sideX * width, y - width * 0.35, cz + sideZ * width];
      const right = [cx - sideX * width, y - width * 0.35, cz - sideZ * width];
      if (prevL && prevR) {
        positions.push(...prevL, ...prevR, ...left, ...prevR, ...right, ...left);
        for (let k = 0; k < 6; k++) {
          c.copy(green).multiplyScalar(0.72 + t * 0.5);
          colors.push(c.r, c.g, c.b);
          uvs.push(0, 0);
        }
      }
      prevL = left;
      prevR = right;
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(positions), 3));
    geo.setAttribute("color", new THREE.BufferAttribute(new Float32Array(colors), 3));
    geo.setAttribute("uv", new THREE.BufferAttribute(new Float32Array(uvs), 2));
    geo.computeVertexNormals();
    batch.add(geo);
  }
  for (let i = 0; i < 4; i++) {
    const nut = new THREE.IcosahedronGeometry(0.17, 0);
    const a = rng() * Math.PI * 2;
    batch.add(
      nut,
      composeMatrix(crown.x + Math.cos(a) * 0.32, crown.y - 0.28 - rng() * 0.2, crown.z + Math.sin(a) * 0.32),
      new THREE.Color(0x6d7f3a)
    );
  }
  // Dead skirt under the crown.
  const skirt = new THREE.CylinderGeometry(0.55, 0.28, 0.8, 8, 1, true);
  batch.add(skirt, composeMatrix(crown.x, crown.y - 0.45, crown.z), new THREE.Color(0x8a6f45));
  return batch.build();
}

export function shrubGeo(seed: number): THREE.BufferGeometry {
  const rng = mulberry(seed);
  const batch = new GeoBatch();
  const green = new THREE.Color().setHSL(0.27 + rng() * 0.06, 0.40, 0.27 + rng() * 0.07);
  for (let i = 0; i < 4; i++) {
    const a = (i / 4) * Math.PI * 2 + rng();
    const dist = i === 0 ? 0 : 0.55 + rng() * 0.4;
    const blob = displacedBlob(i === 0 ? 0.95 : 0.6 + rng() * 0.3, 0, seed + i * 7, 0.72, 0.34);
    paintCanopy(blob, green, rng, 0.8);
    batch.add(blob, composeMatrix(Math.cos(a) * dist, 0.62 + rng() * 0.35, Math.sin(a) * dist, rng() * Math.PI));
  }
  return batch.build();
}

// Coffee hedge segment: a long clipped row mass with a rounded top, planted
// in contour rows. Local +X runs along the row.
export function coffeeHedgeGeo(seed: number): THREE.BufferGeometry {
  const rng = mulberry(seed);
  const batch = new GeoBatch();
  const green = new THREE.Color().setHSL(0.30 + rng() * 0.03, 0.44, 0.24 + rng() * 0.05);
  for (let i = 0; i < 4; i++) {
    const blob = displacedBlob(1.08, 0, seed + i * 11, 0.68, 0.30);
    paintCanopy(blob, green, rng, 0.85);
    batch.add(blob, composeMatrix(-2.4 + i * 1.6, 0.85, (rng() - 0.5) * 0.3, rng() * Math.PI, 1.15, 1));
  }
  // Trunklets showing under the hedge line.
  for (const tx of [-1.8, 1.8]) {
    batch.addCylinderBetween(
      new THREE.Vector3(tx, -0.2, 0),
      new THREE.Vector3(tx, 0.55, 0),
      0.07,
      0.05,
      TRUNK_DARK,
      4
    );
  }
  return batch.build();
}

// Grass tuft of bent tapered blades, colored dark at the root to pale at the
// tip. Seven triangles, double sided material does the rest.
export function grassTuftGeo(seed: number): THREE.BufferGeometry {
  const rng = mulberry(seed);
  const positions: number[] = [];
  const colors: number[] = [];
  const uvs: number[] = [];
  const root = new THREE.Color(0x3d5a2e);
  const tip = new THREE.Color(0x8aa653);
  const c = new THREE.Color();
  const blades = 7;
  for (let i = 0; i < blades; i++) {
    const a = (i / blades) * Math.PI * 2 + rng() * 0.7;
    const bx = Math.cos(a) * 0.16 * rng();
    const bz = Math.sin(a) * 0.16 * rng();
    const height = 0.55 + rng() * 0.5;
    const lean = 0.18 + rng() * 0.3;
    const width = 0.055 + rng() * 0.03;
    const sideX = -Math.sin(a);
    const sideZ = Math.cos(a);
    const tipX = bx + Math.cos(a) * lean;
    const tipZ = bz + Math.sin(a) * lean;
    positions.push(
      bx - sideX * width, 0, bz - sideZ * width,
      bx + sideX * width, 0, bz + sideZ * width,
      tipX, height, tipZ
    );
    c.copy(root);
    colors.push(c.r, c.g, c.b, c.r, c.g, c.b);
    c.copy(tip).multiplyScalar(0.85 + rng() * 0.3);
    colors.push(c.r, c.g, c.b);
    uvs.push(0, 0, 1, 0, 0.5, 1);
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(positions), 3));
  geo.setAttribute("color", new THREE.BufferAttribute(new Float32Array(colors), 3));
  geo.setAttribute("uv", new THREE.BufferAttribute(new Float32Array(uvs), 2));
  geo.computeVertexNormals();
  return geo;
}

export function flowerGeo(): THREE.BufferGeometry {
  const batch = new GeoBatch();
  batch.addCylinderBetween(new THREE.Vector3(0, 0, 0), new THREE.Vector3(0.04, 0.42, 0), 0.018, 0.012, new THREE.Color(0x46603a), 4);
  const head = new THREE.IcosahedronGeometry(0.12, 0);
  batch.add(head, composeMatrix(0.05, 0.5, 0, 0, 1, 0.66), new THREE.Color(0xffffff));
  return batch.build();
}

export function rockGeo(seed: number): THREE.BufferGeometry {
  const rng = mulberry(seed);
  const batch = new GeoBatch();
  const tone = new THREE.Color().setHSL(0.08, 0.10, 0.30 + rng() * 0.10);
  const main = displacedBlob(1, 1, seed, 0.72, 0.42);
  paintCanopy(main, tone, rng, 0.55);
  batch.add(main, composeMatrix(0, 0.32, 0, rng() * Math.PI));
  const side = displacedBlob(0.55, 0, seed + 5, 0.7, 0.4);
  paintCanopy(side, tone, rng, 0.5);
  batch.add(side, composeMatrix(0.85, 0.18, 0.3, rng() * Math.PI));
  return batch.build();
}

// Cluster of hexagonal basalt columns, the volcanic signature of the coast.
export function basaltClusterGeo(seed: number): THREE.BufferGeometry {
  const rng = mulberry(seed);
  const batch = new GeoBatch();
  const columns = 6;
  for (let i = 0; i < columns; i++) {
    const a = (i / columns) * Math.PI * 2 + rng() * 0.6;
    const dist = i === 0 ? 0 : 0.55 + rng() * 0.55;
    const height = 1.6 + rng() * 2.4 - dist * 0.7;
    const tone = new THREE.Color().setHSL(0.07, 0.08 + rng() * 0.06, 0.24 + rng() * 0.10);
    const prism = new THREE.CylinderGeometry(0.34 + rng() * 0.16, 0.42 + rng() * 0.18, height, 6);
    batch.add(
      prism,
      composeMatrix(Math.cos(a) * dist, height / 2 - 0.4, Math.sin(a) * dist, rng() * Math.PI, 1, 1, (rng() - 0.5) * 0.10, (rng() - 0.5) * 0.10),
      tone
    );
  }
  return batch.build();
}

// Far LOD canopy: trunk plus two low masses. Reads as a tree silhouette at
// 400 m and beyond for a fraction of the near geometry cost.
export function farCanopyGeo(seed: number): THREE.BufferGeometry {
  const rng = mulberry(seed);
  const batch = new GeoBatch();
  batch.addCylinderBetween(new THREE.Vector3(0, -0.3, 0), new THREE.Vector3(0.2, 3.6, 0), 0.26, 0.12, TRUNK_DARK, 5);
  const green = new THREE.Color().setHSL(0.29, 0.38, 0.27);
  const main = displacedBlob(2.3, 0, seed, 0.95, 0.3);
  paintCanopy(main, green, rng, 0.7);
  batch.add(main, composeMatrix(0.2, 5.6, 0));
  const top = displacedBlob(1.45, 0, seed + 3, 1.1, 0.3);
  paintCanopy(top, green, rng, 0.8);
  batch.add(top, composeMatrix(0.35, 7.6, 0.2));
  return batch.build();
}

// Guardrail segment, 4 m along local +X: two W-beam rails on a post with a
// reflector. Local +Z faces the road when placed on the left side.
export function guardrailGeo(): THREE.BufferGeometry {
  const batch = new GeoBatch();
  const steel = new THREE.Color(0xb9bcba);
  const steelDark = new THREE.Color(0x8d9291);
  for (const y of [0.62, 0.38]) {
    batch.addBox(4.06, 0.17, 0.05, 0, y, 0, steel);
    batch.addBox(4.06, 0.05, 0.10, 0, y - 0.10, -0.02, steelDark);
  }
  batch.addBox(0.16, 0.78, 0.16, -1.6, 0.32, -0.10, new THREE.Color(0x5d5148));
  batch.addBox(0.16, 0.78, 0.16, 1.6, 0.32, -0.10, new THREE.Color(0x5d5148));
  batch.addBox(0.10, 0.14, 0.03, 0, 0.62, 0.045, new THREE.Color(0xe8e2d2));
  return batch.build();
}

export function tireStackGeo(): THREE.BufferGeometry {
  const batch = new GeoBatch();
  const colors = [new THREE.Color(0xe6e0d0), new THREE.Color(0xb84a3c), new THREE.Color(0x2c2e30)];
  for (let i = 0; i < 3; i++) {
    const tire = new THREE.TorusGeometry(0.42, 0.21, 5, 10);
    batch.add(tire, composeMatrix(0, 0.24 + i * 0.40, 0, i * 0.4, 1, 1, Math.PI / 2), colors[i % 3]);
  }
  return batch.build();
}

export function coneGeo(): THREE.BufferGeometry {
  const batch = new GeoBatch();
  batch.addBox(0.52, 0.06, 0.52, 0, 0.03, 0, new THREE.Color(0xc65a34));
  const body = new THREE.CylinderGeometry(0.07, 0.26, 0.72, 10);
  batch.add(body, composeMatrix(0, 0.42, 0), new THREE.Color(0xd86a3a));
  const band = new THREE.CylinderGeometry(0.155, 0.20, 0.18, 10, 1, true);
  batch.add(band, composeMatrix(0, 0.46, 0), new THREE.Color(0xf0ead8));
  return batch.build();
}

export function lampGeo(): THREE.BufferGeometry {
  const batch = new GeoBatch();
  const steel = new THREE.Color(0x3d4a4e);
  batch.addCylinderBetween(new THREE.Vector3(0, 0, 0), new THREE.Vector3(0, 5.6, 0), 0.09, 0.06, steel, 6);
  batch.addCylinderBetween(new THREE.Vector3(0, 5.6, 0), new THREE.Vector3(0, 6.05, 1.5), 0.05, 0.04, steel, 5);
  batch.addBox(0.34, 0.5, 0.34, 0, 0.25, 0, new THREE.Color(0x6b6259));
  return batch.build();
}

export function barrelGeo(): THREE.BufferGeometry {
  const batch = new GeoBatch();
  const body = new THREE.CylinderGeometry(0.32, 0.32, 0.92, 11);
  batch.add(body, composeMatrix(0, 0.46, 0), new THREE.Color(0xffffff));
  for (const y of [0.18, 0.5, 0.82]) {
    const rib = new THREE.TorusGeometry(0.325, 0.022, 4, 14);
    batch.add(rib, composeMatrix(0, y, 0, 0, 1, 1, Math.PI / 2), new THREE.Color(0xd8d8d8));
  }
  return batch.build();
}

// Triangular prism roof, ridge along local X, uv mapped into an atlas cell.
export function prismGeo(w: number, h: number, d: number): THREE.BufferGeometry {
  const hw = w / 2;
  const hd = d / 2;
  const a = [-hw, 0, -hd];
  const b = [hw, 0, -hd];
  const c = [hw, 0, hd];
  const e = [-hw, 0, hd];
  const f = [-hw, h, 0];
  const g = [hw, h, 0];
  const quads: number[][][] = [
    [a, b, g, f], // north slope
    [c, e, f, g], // south slope
    [e, a, f, f], // west gable
    [b, c, g, g], // east gable
    [a, e, c, b] // underside
  ];
  const positions: number[] = [];
  const uvs: number[] = [];
  for (const [p0, p1, p2, p3] of quads) {
    positions.push(...p0, ...p1, ...p2, ...p0, ...p2, ...p3);
    uvs.push(0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1);
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(positions), 3));
  geo.setAttribute("uv", new THREE.BufferAttribute(new Float32Array(uvs), 2));
  geo.computeVertexNormals();
  return geo;
}

// Fishing boat hull lofted from cross sections: pointed bow, flat transom,
// flared sides, deck cap. Local +X is the bow, waterline near y 0.
export function hullGeo(length: number, width: number, depth: number): THREE.BufferGeometry {
  const sections = 7;
  const ring: Array<[number, number]> = [
    [-0.5, 1], [-0.52, 0.55], [-0.38, 0.08], [0, -0.06], [0.38, 0.08], [0.52, 0.55], [0.5, 1]
  ];
  const profile = (t: number): { w: number; rise: number } => {
    // t 0 at stern, 1 at bow.
    const w = t > 0.72 ? Math.max(0.04, 1 - (t - 0.72) * 3.1) : 0.82 + t * 0.25;
    const rise = Math.pow(Math.max(0, t - 0.62) / 0.38, 2) * depth * 0.85 + Math.pow(Math.max(0, 0.14 - t) / 0.14, 2) * depth * 0.3;
    return { w, rise };
  };
  const positions: number[] = [];
  const uvs: number[] = [];
  const pointAt = (t: number, r: number): number[] => {
    const { w, rise } = profile(t);
    const [rz, ry] = ring[r];
    return [
      (t - 0.5) * length,
      ry * depth - depth * 0.42 + rise,
      rz * width * w
    ];
  };
  for (let sIdx = 0; sIdx < sections - 1; sIdx++) {
    const t0 = sIdx / (sections - 1);
    const t1 = (sIdx + 1) / (sections - 1);
    for (let r = 0; r < ring.length - 1; r++) {
      const p00 = pointAt(t0, r);
      const p01 = pointAt(t0, r + 1);
      const p10 = pointAt(t1, r);
      const p11 = pointAt(t1, r + 1);
      positions.push(...p00, ...p10, ...p11, ...p00, ...p11, ...p01);
      uvs.push(t0, r / 6, t1, r / 6, t1, (r + 1) / 6, t0, r / 6, t1, (r + 1) / 6, t0, (r + 1) / 6);
    }
    // Deck strip between the two gunwales.
    const d00 = pointAt(t0, 0);
    const d01 = pointAt(t0, ring.length - 1);
    const d10 = pointAt(t1, 0);
    const d11 = pointAt(t1, ring.length - 1);
    d00[1] -= 0.10;
    d01[1] -= 0.10;
    d10[1] -= 0.10;
    d11[1] -= 0.10;
    positions.push(...d00, ...d01, ...d11, ...d00, ...d11, ...d10);
    uvs.push(t0, 0, t0, 1, t1, 1, t0, 0, t1, 1, t1, 0);
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(positions), 3));
  geo.setAttribute("uv", new THREE.BufferAttribute(new Float32Array(uvs), 2));
  geo.computeVertexNormals();
  return geo;
}

// Irregular flat disc for puddles and contact shade.
export function discGeo(radius: number, seed: number, wobble = 0.35): THREE.BufferGeometry {
  const rng = mulberry(seed);
  const segments = 9;
  const positions: number[] = [];
  const uvs: number[] = [];
  const rim: Array<[number, number]> = [];
  for (let i = 0; i < segments; i++) {
    const a = (i / segments) * Math.PI * 2;
    const r = radius * (1 - wobble / 2 + rng() * wobble);
    rim.push([Math.cos(a) * r, Math.sin(a) * r]);
  }
  for (let i = 0; i < segments; i++) {
    const [x0, z0] = rim[i];
    const [x1, z1] = rim[(i + 1) % segments];
    positions.push(0, 0, 0, x1, 0, z1, x0, 0, z0);
    uvs.push(0.5, 0.5, 0.5 + x1 / (radius * 2), 0.5 + z1 / (radius * 2), 0.5 + x0 / (radius * 2), 0.5 + z0 / (radius * 2));
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(positions), 3));
  geo.setAttribute("uv", new THREE.BufferAttribute(new Float32Array(uvs), 2));
  geo.computeVertexNormals();
  return geo;
}
