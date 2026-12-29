import * as THREE from "three";
import { sampleRoadHeight } from "../sim/surfaceHeight.js";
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

// ---------------------------------------------------------------------------
// Road surface conforming decals. A flat quad placed at the centre height
// with yaw only is a wedge on this circuit: grade reaches 0.235 and bank
// 0.085, so an 8.2 m marking segment floats almost a metre at one end and
// buries the other, and the visible intersection with the asphalt reads as
// a huge tilted triangle. Every road paint, patch, crack and puddle vertex
// therefore samples the spline at its own station and reads its height
// from sampleRoadHeight, the same formula physics and the ribbon use, so
// pitch, roll, crown, ruts and hairpin curvature are followed exactly.
// ---------------------------------------------------------------------------

/** Structural subset of TrackSample the road decal helpers need. */
export interface RoadFrameSample {
  x: number;
  y: number;
  z: number;
  tx: number;
  tz: number;
  nx: number;
  nz: number;
  bank: number;
  slope?: number;
}

/** World point on the road surface at a station sample and lateral offset. */
export function roadSurfacePoint(
  sample: RoadFrameSample, offset: number, lift = 0
): THREE.Vector3 {
  return new THREE.Vector3(
    sample.x + sample.nx * offset,
    sampleRoadHeight(sample, offset) + lift,
    sample.z + sample.nz * offset
  );
}

/**
 * Matrix whose local X runs along the road tangent pitched by the grade,
 * local Z across the road rolled by the bank, and local Y along the road
 * surface normal. For boxes that must sit on the surface (curb blocks, red
 * braking strips) instead of hovering level over a slope.
 */
export function roadFrameMatrix(
  sample: RoadFrameSample, offset: number, lift = 0, slopeOverride?: number
): THREE.Matrix4 {
  const slope = slopeOverride ?? sample.slope ?? 0;
  const tangent = new THREE.Vector3(sample.tx, slope, sample.tz).normalize();
  const lateralApprox = new THREE.Vector3(sample.nx, -sample.bank, sample.nz);
  const up = new THREE.Vector3().crossVectors(lateralApprox, tangent).normalize();
  const lateral = new THREE.Vector3().crossVectors(tangent, up).normalize();
  const matrix = new THREE.Matrix4().makeBasis(tangent, up, lateral);
  matrix.setPosition(roadSurfacePoint(sample, offset, lift));
  return matrix;
}

export interface RoadQuadOptions {
  /** Rotation inside the road plane, radians. */
  yaw?: number;
  /** Atlas cell the quad UVs map into. */
  uvRect?: AtlasRect;
  /** UV multiplier when no atlas cell is given, for tiled textures. */
  uvScale?: [number, number];
}

/**
 * Ground hugging quad centred at a station and lateral offset, subdivided
 * roughly every 1.1 m so the interior follows crests and hairpins instead
 * of chord cutting across them. Length runs along the road, width across.
 */
export function segmentedRoadQuadGeo(
  sampleAt: (distance: number) => RoadFrameSample,
  station: number,
  offset: number,
  length: number,
  width: number,
  lift: number,
  options: RoadQuadOptions = {}
): THREE.BufferGeometry {
  const yaw = options.yaw ?? 0;
  const cos = Math.cos(yaw);
  const sin = Math.sin(yaw);
  const alongSegs = Math.max(1, Math.min(24, Math.ceil(length / 1.1)));
  const acrossSegs = Math.max(1, Math.min(16, Math.ceil(width / 1.1)));
  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];
  for (let i = 0; i <= alongSegs; i++) {
    const a = (i / alongSegs - 0.5) * length;
    for (let j = 0; j <= acrossSegs; j++) {
      const b = (j / acrossSegs - 0.5) * width;
      const ds = a * cos - b * sin;
      const doff = a * sin + b * cos;
      const sample = sampleAt(station + ds);
      const point = roadSurfacePoint(sample, offset + doff, lift);
      positions.push(point.x, point.y, point.z);
      let u = i / alongSegs;
      let v = 1 - j / acrossSegs;
      if (options.uvRect) {
        u = options.uvRect.u0 + u * (options.uvRect.u1 - options.uvRect.u0);
        v = options.uvRect.v0 + v * (options.uvRect.v1 - options.uvRect.v0);
      } else if (options.uvScale) {
        u *= options.uvScale[0];
        v *= options.uvScale[1];
      }
      uvs.push(u, v);
    }
  }
  const stride = acrossSegs + 1;
  for (let i = 0; i < alongSegs; i++) {
    for (let j = 0; j < acrossSegs; j++) {
      const a = i * stride + j;
      const b = a + 1;
      const c = a + stride;
      const d = c + 1;
      // b across, c along: across cross along faces up.
      indices.push(a, b, c, b, d, c);
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(positions), 3));
  geo.setAttribute("uv", new THREE.BufferAttribute(new Float32Array(uvs), 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

/**
 * Bend a flat local decal geometry onto the road. Local X is metres along
 * the road from the centre station, local Z metres across from the centre
 * offset, local Y a height delta over the surface (puddle dish, halo).
 * Vertex colors, including RGBA feather alpha, pass through untouched.
 */
export function conformRoadDecalGeo(
  geo: THREE.BufferGeometry,
  sampleAt: (distance: number) => RoadFrameSample,
  station: number,
  offset: number,
  lift: number
): THREE.BufferGeometry {
  const out = geo.clone();
  const pos = out.attributes.position as THREE.BufferAttribute;
  for (let i = 0; i < pos.count; i++) {
    const ds = pos.getX(i);
    const doff = pos.getZ(i);
    const dy = pos.getY(i);
    const sample = sampleAt(station + ds);
    const point = roadSurfacePoint(sample, offset + doff, lift + dy);
    pos.setXYZ(i, point.x, point.y, point.z);
  }
  pos.needsUpdate = true;
  out.computeVertexNormals();
  out.computeBoundingSphere();
  return out;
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
//
// The merge keeps parts indexed. The old path ran toNonIndexed on
// every part, tripling the vertex count of every box, cylinder and
// card batch in the world: more vertex memory, more vertex shader
// work with no index cache reuse, and a full copy of every part at
// startup. Triangles, shading and draw count are unchanged; only
// duplicated vertices are gone. Non indexed parts (displaced
// blobs, prisms) get a sequential index in the same merge.
export class GeoBatch {
  private parts: THREE.BufferGeometry[] = [];
  private white = new THREE.Color(1, 1, 1);

  get empty(): boolean {
    return this.parts.length === 0;
  }

  add(geo: THREE.BufferGeometry, matrix?: THREE.Matrix4, color?: THREE.Color, uvRect?: AtlasRect): this {
    const part = geo.clone();
    const count = (part.attributes.position as THREE.BufferAttribute).count;
    if (!part.attributes.uv) {
      part.setAttribute("uv", new THREE.BufferAttribute(new Float32Array(count * 2), 2));
    }
    if (!part.attributes.normal) part.computeVertexNormals();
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
    segments = 6,
    openEnded = false
  ): this {
    return this.add(cylinderBetweenGeo(a, b, r1, r2, segments, openEnded), undefined, color);
  }

  build(): THREE.BufferGeometry {
    let vertexCount = 0;
    let indexCount = 0;
    for (const part of this.parts) {
      vertexCount += (part.attributes.position as THREE.BufferAttribute).count;
      indexCount += part.index
        ? part.index.count
        : (part.attributes.position as THREE.BufferAttribute).count;
    }
    const positions = new Float32Array(vertexCount * 3);
    const normals = new Float32Array(vertexCount * 3);
    const uvs = new Float32Array(vertexCount * 2);
    // RGBA parts (puddle feather alpha) keep their alpha channel. The
    // old merge always wrote RGB and linear copied count * 3 floats out
    // of an RGBA stream, rotating the channels every vertex: alpha 0.82
    // landed in red, near black halo values landed in green and blue,
    // and every puddle rendered as a saturated rainbow fan with a hard
    // opaque rim. Batches with any RGBA part now merge as RGBA, RGB
    // parts filling alpha 1, so three enables vertex alpha for them.
    const colorComponents = this.parts.some(
      (part) => (part.attributes.color as THREE.BufferAttribute).itemSize === 4
    ) ? 4 : 3;
    const colors = new Float32Array(vertexCount * colorComponents);
    const indices = new Uint32Array(indexCount);
    let vertexBase = 0;
    let indexBase = 0;
    for (const part of this.parts) {
      const count = (part.attributes.position as THREE.BufferAttribute).count;
      const copy = (
        target: Float32Array, attribute: THREE.BufferAttribute, itemSize: number
      ): void => {
        const source = attribute.array as ArrayLike<number>;
        const scale = attribute.normalized
          ? (source instanceof Uint8Array || source instanceof Uint8ClampedArray
            ? 1 / 255
            : source instanceof Uint16Array ? 1 / 65535 : 1)
          : 1;
        if (scale === 1 && source instanceof Float32Array &&
          attribute.itemSize === itemSize) {
          target.set(source.subarray(0, count * itemSize), vertexBase * itemSize);
          return;
        }
        // Stride aware: never linear copy across a component mismatch,
        // that shifts every following vertex into the wrong channels.
        // Missing trailing components fill with 1 (opaque alpha).
        const shared = Math.min(itemSize, attribute.itemSize);
        for (let v = 0; v < count; v++) {
          for (let c = 0; c < itemSize; c++) {
            target[(vertexBase + v) * itemSize + c] = c < shared
              ? source[v * attribute.itemSize + c] * scale
              : 1;
          }
        }
      };
      copy(positions, part.attributes.position as THREE.BufferAttribute, 3);
      copy(normals, part.attributes.normal as THREE.BufferAttribute, 3);
      copy(uvs, part.attributes.uv as THREE.BufferAttribute, 2);
      copy(colors, part.attributes.color as THREE.BufferAttribute, colorComponents);
      if (part.index) {
        const source = part.index.array as ArrayLike<number>;
        for (let i = 0; i < part.index.count; i++) {
          indices[indexBase + i] = vertexBase + source[i];
        }
        indexBase += part.index.count;
      } else {
        for (let i = 0; i < count; i++) {
          indices[indexBase + i] = vertexBase + i;
        }
        indexBase += count;
      }
      vertexBase += count;
      part.dispose();
    }
    this.parts = [];
    const merged = new THREE.BufferGeometry();
    merged.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    merged.setAttribute("normal", new THREE.BufferAttribute(normals, 3));
    merged.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
    merged.setAttribute("color", new THREE.BufferAttribute(colors, colorComponents));
    merged.setIndex(new THREE.BufferAttribute(indices, 1));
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
  segments = 6,
  openEnded = false
): THREE.BufferGeometry {
  _dir.subVectors(b, a);
  const length = Math.max(0.001, _dir.length());
  const geo = new THREE.CylinderGeometry(r2, r1, length, segments, 1, openEnded);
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
  batch.addCylinderBetween(new THREE.Vector3(0, 0, 0), new THREE.Vector3(0.03, 0.34, 0), 0.014, 0.010, new THREE.Color(0x46603a), 3, true);
  const head = new THREE.IcosahedronGeometry(0.055, 0);
  batch.add(head, composeMatrix(0.04, 0.40, 0, 0, 1, 0.66), new THREE.Color(0xffffff));
  return batch.build();
}

export function rockGeo(seed: number): THREE.BufferGeometry {
  const rng = mulberry(seed);
  const batch = new GeoBatch();
  const tone = new THREE.Color().setHSL(0.08, 0.08, 0.35 + rng() * 0.10);
  const main = displacedBlob(1, 0, seed, 0.72, 0.42);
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
    const tone = new THREE.Color().setHSL(0.07, 0.07 + rng() * 0.05, 0.28 + rng() * 0.10);
    const prism = new THREE.CylinderGeometry(0.34 + rng() * 0.16, 0.42 + rng() * 0.18, height, 5);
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

// Legacy alias. The old two rail segment read as stacked planks and
// nothing places it any more; it now returns the single W beam panel
// so no second guardrail source can creep back into the frame.
export function guardrailGeo(): THREE.BufferGeometry {
  return wBeamGuardrailGeo();
}

export function tireStackGeo(): THREE.BufferGeometry {
  const batch = new GeoBatch();
  // Weathered painted tires: chalky cream and brick red knocked well
  // down so stacks read as dark rubber furniture, not toy rings.
  const colors = [new THREE.Color(0x7d7666), new THREE.Color(0x54291f), new THREE.Color(0x1a1c1e)];
  for (let i = 0; i < 3; i++) {
    const tire = new THREE.TorusGeometry(0.42, 0.21, 4, 8);
    batch.add(tire, composeMatrix(0, 0.24 + i * 0.40, 0, i * 0.4, 1, 1, Math.PI / 2), colors[i % 3]);
  }
  return batch.build();
}

export function coneGeo(): THREE.BufferGeometry {
  const batch = new GeoBatch();
  batch.addBox(0.52, 0.06, 0.52, 0, 0.03, 0, new THREE.Color(0xc65a34));
  const body = new THREE.CylinderGeometry(0.07, 0.26, 0.72, 8);
  batch.add(body, composeMatrix(0, 0.42, 0), new THREE.Color(0xd86a3a));
  const band = new THREE.CylinderGeometry(0.155, 0.20, 0.18, 8, 1, true);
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
  const body = new THREE.CylinderGeometry(0.32, 0.32, 0.92, 9);
  batch.add(body, composeMatrix(0, 0.46, 0), new THREE.Color(0xffffff));
  // Ribs as open cylinder bands at the torus outer radius: same
  // silhouette and highlight line for 18 triangles a rib instead
  // of 60, on a prop nobody inspects at chase distance.
  for (const y of [0.18, 0.5, 0.82]) {
    const rib = new THREE.CylinderGeometry(0.347, 0.347, 0.044, 9, 1, true);
    batch.add(rib, composeMatrix(0, y, 0), new THREE.Color(0xd8d8d8));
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
  const segments = 20;
  const phaseA = rng() * Math.PI * 2;
  const phaseB = rng() * Math.PI * 2;
  const positions: number[] = [];
  const uvs: number[] = [];
  const rim: Array<[number, number]> = [];
  for (let i = 0; i < segments; i++) {
    const a = (i / segments) * Math.PI * 2;
    const r = radius * (1 + Math.sin(a * 3 + phaseA) * wobble * 0.32 + Math.sin(a * 5 + phaseB) * wobble * 0.18);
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

// Proper puddle: irregular elongated outline following a shallow
// depression, dished centre, dark wet halo ring outside the water
// edge, and vertex alpha so the rim feathers into the asphalt
// instead of ending in a hard half round fan. Centre carries a
// pale sky tint for the environment reflection to work on; the
// halo is near black wet asphalt. Elongated along local X, which
// callers align with the road direction.
export function puddleGeo(radius: number, seed: number): THREE.BufferGeometry {
  const rng = mulberry(seed);
  const segments = 26;
  const phaseA = rng() * Math.PI * 2;
  const phaseB = rng() * Math.PI * 2;
  const phaseC = rng() * Math.PI * 2;
  // Ring radii as fractions, with per ring height and RGBA.
  const rings: Array<{ f: number; y: number; c: [number, number, number, number] }> = [
    { f: 0.0, y: -0.008, c: [0.42, 0.55, 0.66, 0.82] },
    { f: 0.52, y: -0.006, c: [0.34, 0.47, 0.58, 0.78] },
    { f: 0.80, y: -0.003, c: [0.20, 0.30, 0.38, 0.66] },
    { f: 1.0, y: 0.0, c: [0.08, 0.11, 0.13, 0.42] },
    { f: 1.22, y: 0.001, c: [0.03, 0.035, 0.04, 0.20] },
    { f: 1.45, y: 0.002, c: [0.03, 0.035, 0.04, 0.0] }
  ];
  const outline = (a: number): number =>
    radius * (1
      + Math.sin(a * 2 + phaseA) * 0.20
      + Math.sin(a * 3 + phaseB) * 0.14
      + Math.sin(a * 5 + phaseC) * 0.07);
  const positions: number[] = [];
  const colors: number[] = [];
  const uvs: number[] = [];
  const vertex = (ring: number, i: number): void => {
    const a = (i / segments) * Math.PI * 2;
    const r = outline(a) * rings[ring].f;
    // Elongate along the road, narrow across it.
    const x = Math.cos(a) * r * 1.65;
    const z = Math.sin(a) * r * 0.72;
    positions.push(x, rings[ring].y, z);
    colors.push(...rings[ring].c);
    uvs.push(0.5 + x / (radius * 3.4), 0.5 + z / (radius * 3.4));
  };
  for (let ring = 0; ring < rings.length - 1; ring++) {
    for (let i = 0; i < segments; i++) {
      const next = (i + 1) % segments;
      if (ring === 0) {
        vertex(0, 0); vertex(ring + 1, next); vertex(ring + 1, i);
      } else {
        vertex(ring, i); vertex(ring, next); vertex(ring + 1, next);
        vertex(ring, i); vertex(ring + 1, next); vertex(ring + 1, i);
      }
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(positions), 3));
  geo.setAttribute("color", new THREE.BufferAttribute(new Float32Array(colors), 4));
  geo.setAttribute("uv", new THREE.BufferAttribute(new Float32Array(uvs), 2));
  geo.computeVertexNormals();
  return geo;
}

// ---------------------------------------------------------------------------
// Alpha card vegetation. Trunks are real branched cylinders with bark
// texture; crowns are layered cutout cards with a fake up facing normal and
// a baked shade gradient, dark at the underside and warm at the lit top.
// There are no blob canopies and no layered cone pines in this section.
// Card vertex colors stay near neutral because the alpha textures already
// carry leaf color; instance color adds per tree variation on top.
// ---------------------------------------------------------------------------

const BARK_TINT = new THREE.Color(0.84, 0.76, 0.66);
const BARK_TINT_DARK = new THREE.Color(0.68, 0.60, 0.52);
const PALM_TINT = new THREE.Color(0.88, 0.80, 0.68);

function cardMatrix(
  x: number, y: number, z: number,
  yaw: number, pitch: number, roll = 0
): THREE.Matrix4 {
  const euler = new THREE.Euler(pitch, yaw, roll, "YXZ");
  const quat = new THREE.Quaternion().setFromEuler(euler);
  return new THREE.Matrix4().compose(
    new THREE.Vector3(x, y, z), quat, new THREE.Vector3(1, 1, 1)
  );
}

interface CardOptions {
  shadeBottom: number;
  shadeTop: number;
  warm?: number;
  flip?: boolean;
  bend?: number;
  segmentsX?: number;
  uvRect?: [number, number, number, number];
}

// One cutout card, origin at its center, width along local X, height along
// local Y. The normal is faked toward the sky so crossed cards light like a
// volume instead of flashing black edge on.
function foliageCard(w: number, h: number, options: CardOptions): THREE.BufferGeometry {
  // Two columns keep the horizontal bend and shade falloff; one
  // row is enough vertically because shade and normal already
  // interpolate linearly from skirt to top. The old 2 by 2 card
  // paid 8 triangles for that linear ramp, this pays 4, across
  // every procedural canopy, shrub and coffee card instance.
  const segX = options.segmentsX === 0 ? 1 : 2;
  const geo = new THREE.PlaneGeometry(w, h, segX, 1);
  const pos = geo.attributes.position as THREE.BufferAttribute;
  const uv = geo.attributes.uv as THREE.BufferAttribute;
  const colors = new Float32Array(pos.count * 3);
  const warm = options.warm ?? 0;
  const bend = options.bend ?? 0.14;
  for (let i = 0; i < pos.count; i++) {
    const px = pos.getX(i);
    const py = pos.getY(i);
    const t = py / h + 0.5;
    const across = px / Math.max(0.001, w / 2);
    pos.setZ(i, (1 - across * across) * bend * Math.min(w, h)
      + Math.sin((px * 2.7 + py * 3.9) * 1.7) * 0.035 * Math.min(w, h));
    const hash = Math.sin(px * 12.9898 + py * 78.233) * 43758.5453;
    const grain = 0.80 + 0.34 * (hash - Math.floor(hash));
    const shade = lerp(options.shadeBottom, options.shadeTop, t)
      * grain * (1 - 0.20 * across * across);
    colors[i * 3] = shade * (1 + warm * t);
    colors[i * 3 + 1] = shade;
    colors[i * 3 + 2] = shade * (1 - warm * 0.7 * t);
    let u = uv.getX(i);
    let v = uv.getY(i);
    if (options.flip) u = 1 - u;
    if (options.uvRect) {
      const [u0, v0, u1, v1] = options.uvRect;
      u = u0 + u * (u1 - u0);
      v = v0 + v * (v1 - v0);
    }
    uv.setXY(i, u, v);
  }
  geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  const normals = new Float32Array(pos.count * 3);
  for (let i = 0; i < pos.count; i++) {
    const px = pos.getX(i);
    const py = pos.getY(i);
    const across = px / Math.max(0.001, w / 2);
    const up = py / Math.max(0.001, h / 2);
    const nx = across * 0.58;
    const ny = 0.72 + up * 0.18;
    const nz = 0.68 - Math.abs(across) * 0.22;
    const len = Math.hypot(nx, ny, nz) || 1;
    normals[i * 3] = nx / len;
    normals[i * 3 + 1] = ny / len;
    normals[i * 3 + 2] = nz / len;
  }
  geo.setAttribute("normal", new THREE.BufferAttribute(normals, 3));
  return geo;
}

function addCard(
  batch: GeoBatch,
  w: number, h: number,
  x: number, y: number, z: number,
  yaw: number, pitch: number,
  options: CardOptions,
  roll = 0
): void {
  batch.add(foliageCard(w, h, options), cardMatrix(x, y, z, yaw, pitch, roll));
}

// Broadleaf trunk with root flare and structural branches reaching into the
// crown card layers. Roughly 4.6 m of trunk at scale 1, crown to about 8 m.
export function broadleafTrunkGeo(seed: number): THREE.BufferGeometry {
  const rng = mulberry(seed);
  const batch = new GeoBatch();
  const lean = (rng() - 0.5) * 0.9;
  const base = new THREE.Vector3(0, -0.35, 0);
  const mid = new THREE.Vector3(lean * 0.4, 2.3, (rng() - 0.5) * 0.5);
  const crown = new THREE.Vector3(lean, 3.15 + rng() * 0.45, (rng() - 0.5) * 0.6);
  batch.addCylinderBetween(base, mid, 0.30, 0.20, BARK_TINT, 7, true);
  batch.addCylinderBetween(mid, crown, 0.20, 0.10, BARK_TINT, 6, true);
  for (let i = 0; i < 4; i++) {
    const a = (i / 4) * Math.PI * 2 + rng();
    batch.addCylinderBetween(
      new THREE.Vector3(0, 0.6, 0),
      new THREE.Vector3(Math.cos(a) * 0.9, -0.28, Math.sin(a) * 0.9),
      0.15, 0.05, BARK_TINT_DARK, 3, true
    );
  }
  for (let i = 0; i < 5; i++) {
    const a = (i / 5) * Math.PI * 2 + rng() * 0.7;
    const dist = 1.5 + rng() * 1.1;
    batch.addCylinderBetween(
      crown,
      new THREE.Vector3(
        crown.x + Math.cos(a) * dist,
        crown.y + 0.9 + rng() * 1.1,
        crown.z + Math.sin(a) * dist
      ),
      0.13, 0.045, BARK_TINT_DARK, 3, true
    );
  }
  batch.addCylinderBetween(
    crown,
    new THREE.Vector3(crown.x + (rng() - 0.5) * 0.8, crown.y + 2.3, crown.z + (rng() - 0.5) * 0.8),
    0.11, 0.035, BARK_TINT_DARK, 3, true
  );
  return batch.build();
}

// Eleven canopy cards in three layers: a crossed lit top, a mid ring and a
// darker drooping skirt. The skirt is what shades the road edge.
export function broadleafCanopyGeo(seed: number): THREE.BufferGeometry {
  const rng = mulberry(seed + 7);
  const batch = new GeoBatch();
  const lean = (mulberry(seed)() - 0.5) * 0.9;
  const cx = lean;
  const topY = 5.20 + rng() * 0.4;
  for (const yaw of [rng() * 0.6, rng() * 0.6 + Math.PI / 2]) {
    addCard(batch, 5.7 + rng() * 0.9, 3.1 + rng() * 0.45, cx + (rng() - 0.5) * 0.7, topY, (rng() - 0.5) * 0.7, yaw, 0.12, {
      shadeBottom: 0.58, shadeTop: 0.92, warm: 0.07, flip: rng() < 0.5, segmentsX: 1, uvRect: [0, 0.16, 1, 1]
    });
  }
  const midCards = 5;
  for (let i = 0; i < midCards; i++) {
    const a = (i / midCards) * Math.PI * 2 + rng() * 0.55;
    const dist = 1.55 + rng() * 0.6;
    addCard(
      batch, 4.1 + rng() * 0.8, 2.6 + rng() * 0.4,
      cx + Math.cos(a) * dist, 4.20 + rng() * 0.45, Math.sin(a) * dist,
      Math.PI / 2 - a, 0.38 + rng() * 0.16,
      { shadeBottom: 0.52, shadeTop: 0.82, warm: 0.06, flip: rng() < 0.5, segmentsX: 1, uvRect: [0, 0.16, 1, 1] }
    );
  }
  const skirtCards = 4;
  for (let i = 0; i < skirtCards; i++) {
    const a = (i / skirtCards) * Math.PI * 2 + 0.4 + rng() * 0.6;
    const dist = 2.0 + rng() * 0.5;
    addCard(
      batch, 3.7 + rng() * 0.7, 2.3 + rng() * 0.35,
      cx + Math.cos(a) * dist, 3.30 + rng() * 0.4, Math.sin(a) * dist,
      Math.PI / 2 - a, 0.62 + rng() * 0.18,
      { shadeBottom: 0.47, shadeTop: 0.70, warm: 0.04, flip: rng() < 0.5, segmentsX: 1, uvRect: [0, 0.16, 1, 1] }
    );
  }
  return batch.build();
}

// Highland pine trunk with bare lower branch stubs under the whorls.
export function pineTrunkGeo(seed: number): THREE.BufferGeometry {
  const rng = mulberry(seed);
  const batch = new GeoBatch();
  const leanX = (rng() - 0.5) * 0.7;
  const leanZ = (rng() - 0.5) * 0.7;
  const mid = new THREE.Vector3(leanX * 0.4, 4.6, leanZ * 0.4);
  const top = new THREE.Vector3(leanX, 10.7, leanZ);
  batch.addCylinderBetween(new THREE.Vector3(0, -0.35, 0), mid, 0.27, 0.17, BARK_TINT_DARK, 7, true);
  batch.addCylinderBetween(mid, top, 0.17, 0.045, BARK_TINT_DARK, 6, true);
  for (let i = 0; i < 4; i++) {
    const a = (i / 4) * Math.PI * 2 + rng();
    batch.addCylinderBetween(
      new THREE.Vector3(0, 0.5, 0),
      new THREE.Vector3(Math.cos(a) * 0.75, -0.28, Math.sin(a) * 0.75),
      0.13, 0.045, BARK_TINT_DARK, 3, true
    );
  }
  // Branch arms reaching into each whorl card ring.
  for (let whorl = 0; whorl < 5; whorl++) {
    const t = whorl / 5;
    const y = 3.3 + t * 6.2;
    const radius = lerp(2.5, 0.8, Math.pow(t, 0.85));
    const arms = whorl < 3 ? 2 : 1;
    for (let i = 0; i < arms; i++) {
      const a = rng() * Math.PI * 2;
      batch.addCylinderBetween(
        new THREE.Vector3(leanX * (y / 10.7), y - 0.25, leanZ * (y / 10.7)),
        new THREE.Vector3(
          leanX * (y / 10.7) + Math.cos(a) * radius * 0.92,
          y - 0.55 - rng() * 0.3,
          leanZ * (y / 10.7) + Math.sin(a) * radius * 0.92
        ),
        0.06, 0.02, BARK_TINT_DARK, 3, true
      );
    }
  }
  return batch.build();
}

// The pine alpha texture is a whole whorled tree, so the crown is three
// crossed whole cards over the real trunk and branch arms, plus a skirt of
// drooping cards sampling the lower whorl band of the texture. Crossed
// cards at 60 degree steps keep the conical silhouette from every chase
// angle without repeating a mini tree per whorl.
export function pineCanopyGeo(seed: number): THREE.BufferGeometry {
  const rng = mulberry(seed + 11);
  const batch = new GeoBatch();
  const leanRng = mulberry(seed);
  const leanX = (leanRng() - 0.5) * 0.7;
  const leanZ = (leanRng() - 0.5) * 0.7;
  const baseYaw = rng() * Math.PI;
  for (let i = 0; i < 3; i++) {
    addCard(
      batch, 6.05, 7.65, leanX * 0.55, 5.30, leanZ * 0.55,
      baseYaw + (i / 3) * Math.PI, 0.02,
      {
        shadeBottom: 0.56, shadeTop: 0.92, warm: 0.04,
        flip: i % 2 === 1, segmentsX: 1, bend: 0.05
      }
    );
  }
  // Skirt cards from the lower whorl band, left and right halves so no
  // trunk stripe floats in the middle of a card.
  for (let i = 0; i < 5; i++) {
    const a = (i / 5) * Math.PI * 2 + rng() * 0.5;
    const left = i % 2 === 0;
    addCard(
      batch, 4.35, 2.15,
      leanX * 0.3 + Math.cos(a) * 1.85, 3.45 + rng() * 0.5, leanZ * 0.3 + Math.sin(a) * 1.85,
      Math.PI / 2 - a, 0.58 + rng() * 0.2,
      {
        shadeBottom: 0.50, shadeTop: 0.69, warm: 0.03, segmentsX: 1, bend: 0.08,
        uvRect: left ? [0.02, 0.10, 0.47, 0.44] : [0.53, 0.10, 0.98, 0.44]
      }
    );
  }
  return batch.build();
}

// Curved segmented palm trunk with ring scars. Crown sits near x 2.0 at
// scale 1; the frond geometry shares the same lean so they meet.
function palmCrown(seed: number): THREE.Vector3 {
  const rng = mulberry(seed);
  const lean = 0.35 + rng() * 0.45;
  return new THREE.Vector3(lean * 1.7, 6.4, Math.sin(2.2 + seed) * 0.35);
}

export function palmTrunkGeo(seed: number): THREE.BufferGeometry {
  const rng = mulberry(seed);
  const lean = 0.35 + rng() * 0.45;
  const batch = new GeoBatch();
  let prev = new THREE.Vector3(0, -0.35, 0);
  const segments = 5;
  for (let i = 1; i <= segments; i++) {
    const t = i / segments;
    const point = new THREE.Vector3(lean * t * t * 1.7, t * 6.4, Math.sin(t * 2.2 + seed) * 0.35);
    batch.addCylinderBetween(prev, point, lerp(0.24, 0.13, t), lerp(0.21, 0.115, t), PALM_TINT, 7, true);
    prev = point.clone();
  }
  // Nut cluster and dead skirt under the crown.
  const crown = palmCrown(seed);
  for (let i = 0; i < 3; i++) {
    const a = rng() * Math.PI * 2;
    const nut = new THREE.IcosahedronGeometry(0.17, 0);
    batch.add(
      nut,
      composeMatrix(crown.x + Math.cos(a) * 0.34, crown.y - 0.30 - rng() * 0.2, crown.z + Math.sin(a) * 0.34),
      new THREE.Color(0.55, 0.58, 0.34)
    );
  }
  const skirt = new THREE.CylinderGeometry(0.58, 0.30, 0.85, 8, 1, true);
  batch.add(skirt, composeMatrix(crown.x, crown.y - 0.48, crown.z), new THREE.Color(0.72, 0.60, 0.42));
  return batch.build();
}

// The palm alpha texture is a whole crown with coconuts and a dead skirt,
// so the crown is three crossed whole cards centered on the trunk top,
// plus drooping cards sampling the green frond band for parallax.
export function palmFrondGeo(seed: number): THREE.BufferGeometry {
  const rng = mulberry(seed + 13);
  const batch = new GeoBatch();
  const crown = palmCrown(seed);
  const baseYaw = rng() * Math.PI;
  for (let i = 0; i < 3; i++) {
    addCard(
      batch, 5.6, 4.6, crown.x, crown.y + 0.70, crown.z,
      baseYaw + (i / 3) * Math.PI, 0.03,
      {
        shadeBottom: 0.66, shadeTop: 0.96, warm: 0.06,
        flip: i % 2 === 1, segmentsX: 1, bend: 0.05
      }
    );
  }
  for (let i = 0; i < 5; i++) {
    const a = (i / 5) * Math.PI * 2 + rng() * 0.5;
    const left = i % 2 === 0;
    addCard(
      batch, 3.4, 1.9,
      crown.x + Math.cos(a) * 1.9, crown.y + 0.55 + rng() * 0.5, crown.z + Math.sin(a) * 1.9,
      Math.PI / 2 - a, 0.52 + rng() * 0.22,
      {
        shadeBottom: 0.62, shadeTop: 0.84, warm: 0.05, segmentsX: 1, bend: 0.07,
        uvRect: left ? [0.02, 0.40, 0.46, 0.94] : [0.54, 0.40, 0.98, 0.94]
      }
    );
  }
  return batch.build();
}

// Shrub and fern mass: ring cards, a crossed core and a near horizontal top
// card so the plant has coverage from the chase camera above as well.
export function shrubCardGeo(seed: number): THREE.BufferGeometry {
  const rng = mulberry(seed);
  const batch = new GeoBatch();
  for (let i = 0; i < 4; i++) {
    const a = (i / 4) * Math.PI * 2 + rng() * 0.6;
    addCard(
      batch, 1.98, 1.20,
      Math.cos(a) * 0.38, 0.50 + rng() * 0.12, Math.sin(a) * 0.38,
      Math.PI / 2 - a, 0.36 + rng() * 0.18,
      { shadeBottom: 0.56, shadeTop: 0.86, warm: 0.05, flip: rng() < 0.5, segmentsX: 1, uvRect: [0, 0.20, 1, 1] }
    );
  }
  for (const yaw of [rng(), rng() + Math.PI / 2]) {
    addCard(batch, 1.82, 1.30, 0, 0.62, 0, yaw, 0.10, {
      shadeBottom: 0.60, shadeTop: 0.92, warm: 0.06, flip: rng() < 0.5, segmentsX: 1, uvRect: [0, 0.20, 1, 1]
    });
  }
  addCard(batch, 1.58, 1.58, 0, 0.90, 0, rng() * Math.PI, 1.18, {
    shadeBottom: 0.68, shadeTop: 0.96, warm: 0.06, flip: rng() < 0.5, segmentsX: 1, uvRect: [0, 0.24, 1, 1]
  });
  return batch.build();
}

// Coffee hedge row from shrub cards along local X with a lit top layer.
export function coffeeCardGeo(seed: number): THREE.BufferGeometry {
  const rng = mulberry(seed);
  const batch = new GeoBatch();
  for (let i = 0; i < 4; i++) {
    const x = -2.4 + i * 1.6;
    addCard(batch, 2.3, 1.35, x, 0.80, (rng() - 0.5) * 0.25, (rng() - 0.5) * 0.35, 0.14, {
      shadeBottom: 0.56, shadeTop: 0.86, warm: 0.04, flip: rng() < 0.5, segmentsX: 1, uvRect: [0, 0.24, 1, 0.96]
    });
    addCard(batch, 2.1, 1.18, x + 0.5, 0.88, (rng() - 0.5) * 0.3, Math.PI / 2 + (rng() - 0.5) * 0.35, 0.24, {
      shadeBottom: 0.60, shadeTop: 0.90, warm: 0.05, flip: rng() < 0.5, segmentsX: 1, uvRect: [0, 0.24, 1, 0.96]
    });
  }
  addCard(batch, 5.6, 1.8, 0, 1.30, 0, rng() * 0.4, 1.22, {
    shadeBottom: 0.68, shadeTop: 0.92, warm: 0.06, segmentsX: 1, uvRect: [0, 0.28, 1, 0.96]
  });
  return batch.build();
}

// Dense grass clump: three crossed alpha cards, root dark to straw tip.
export function grassCardGeo(seed: number): THREE.BufferGeometry {
  const rng = mulberry(seed);
  const batch = new GeoBatch();
  for (let i = 0; i < 3; i++) {
    addCard(
      batch, 0.80, 0.56, 0, 0.25, 0,
      (i / 3) * Math.PI + rng() * 0.35, 0.06 + rng() * 0.10,
      { shadeBottom: 0.68, shadeTop: 0.90, warm: 0.05, flip: rng() < 0.5, segmentsX: 0, bend: 0.08 }
    );
  }
  return batch.build();
}

// Far LOD impostor: two crossed cutout cards plus a dark trunk strip cut
// from the same texture. Brightness is matched to the near crown shade so
// the LOD swap does not pop lighter or darker.
export function farImpostorGeo(kind: "broadleaf" | "pine" | "palm", seed: number): THREE.BufferGeometry {
  const rng = mulberry(seed);
  const batch = new GeoBatch();
  const dims = {
    broadleaf: { w: 7.0, h: 5.4, y: 5.2, trunkH: 3.6 },
    pine: { w: 5.6, h: 7.6, y: 5.5, trunkH: 3.2 },
    palm: { w: 5.9, h: 4.5, y: 5.7, trunkH: 5.6 }
  }[kind];
  // Three crown cards at 60 degree steps: two crossed cards read as a
  // flat X pasted on the backdrop slope from chase angles, the third
  // card gives the silhouette a shoulder. Shade sits well under the
  // near crown so distant trees match the slope they stand on instead
  // of glowing light green against it. The trunk strip is wider and
  // darker so the crown visibly roots into the hillside.
  const baseYaw = rng() * 0.7;
  for (let i = 0; i < 3; i++) {
    addCard(batch, dims.w, dims.h, 0, dims.y, 0, baseYaw + (i / 3) * Math.PI, 0.03, {
      shadeBottom: 0.48, shadeTop: 0.76, warm: 0.05, flip: rng() < 0.5, segmentsX: 1, bend: 0.05
    });
  }
  for (const yaw of [baseYaw, baseYaw + Math.PI / 2]) {
    addCard(batch, 0.85, dims.trunkH, 0, dims.trunkH / 2 - 0.2, 0, yaw, 0, {
      shadeBottom: 0.34, shadeTop: 0.32, segmentsX: 1, bend: 0,
      uvRect: [0.42, 0.02, 0.58, 0.55]
    });
  }
  return batch.build();
}

// Tire wall segment, 3.4 m along local X and only about 1.1 m tall. The
// texture is cropped to its three dark rows (the painted top row made
// the wall read as a patterned fence) and repeated 1.6 times across the
// segment so individual tires stay small. A dark cap closes the top.
export function tireWallGeo(): THREE.BufferGeometry {
  const batch = new GeoBatch();
  const white = new THREE.Color(1, 1, 1);
  batch.add(
    new THREE.BoxGeometry(3.4, 1.02, 0.78),
    composeMatrix(0, 0.51, 0),
    white,
    { u0: 0, v0: 0.03, u1: 1.6, v1: 0.72 }
  );
  batch.add(
    new THREE.BoxGeometry(3.44, 0.10, 0.82),
    composeMatrix(0, 1.06, 0),
    new THREE.Color(0x1e2022),
    { u0: 0.40, v0: 0.42, u1: 0.60, v1: 0.58 }
  );
  return batch.build();
}

// W beam guardrail panel for the sectors outside the continuous
// ribbon ranges in brutalRoadside.ts. Local +X runs along the road,
// local +Z faces the road. One extruded W profile prism: top fold,
// upper valley, proud center rib, lower valley and bottom fold carry
// baked galvanized shading, the rib alone catches the highlight.
//
// Segment length contract: track samples sit 1.338 m apart, so the
// instanced panels in world.ts step two samples, 2.676 m of centerline
// arc. The rail arc on the outside of a curve stretches by
// 1 + curvature * offset, so a 2.74 m panel left real gaps on curves
// and the yaw only instances stair stepped on grades. Inside the gate
// ranges brutalRoadside.ts now builds a continuous ribbon instead and
// these panels must be suppressed there. For the remaining sectors
// this panel is 3.30 m long with recessed splice laps at both ends:
// the lap steps the profile back 18 mm over the last 0.35 m, so the
// overlap against the next panel reads as a lapped splice instead of
// two coplanar faces fighting, and curve stretch up to curvature
// 0.025 at a 9.35 m offset stays covered. Posts are slim sections
// with timber blockouts and a reflector, run to
// y -0.78 so they stay buried on falling banks. Beam bottom sits at
// y 0.40 and top at y 0.76 in instance space.
export const GUARDRAIL_SEGMENT_LENGTH = 3.30;

export function wBeamGuardrailGeo(): THREE.BufferGeometry {
  const batch = new GeoBatch();
  const post = new THREE.Color(0.16, 0.17, 0.19);
  const blockout = new THREE.Color(0.30, 0.23, 0.16);
  const reflector = new THREE.Color(0.85, 0.16, 0.07);
  const half = GUARDRAIL_SEGMENT_LENGTH / 2;
  // W profile, top to bottom: y, z toward road, baked fold shade.
  // Values are linear and mid gray; the instance tint in world.ts
  // multiplies on top, so these must not start near black.
  const profile: Array<[number, number, THREE.Color]> = [
    [0.760, -0.010, new THREE.Color(0.30, 0.32, 0.35)],
    [0.735, 0.045, new THREE.Color(0.44, 0.47, 0.50)],
    [0.685, 0.018, new THREE.Color(0.24, 0.26, 0.29)],
    [0.635, 0.082, new THREE.Color(0.52, 0.55, 0.58)],
    [0.580, 0.098, new THREE.Color(0.60, 0.63, 0.66)],
    [0.525, 0.082, new THREE.Color(0.50, 0.53, 0.56)],
    [0.475, 0.018, new THREE.Color(0.23, 0.25, 0.28)],
    [0.425, 0.045, new THREE.Color(0.40, 0.42, 0.45)],
    [0.400, -0.010, new THREE.Color(0.28, 0.27, 0.25)]
  ];
  const backZ = -0.058;
  const backColor = new THREE.Color(0.17, 0.18, 0.20);
  // Length stations with galvanized panel shade drift, darker splice
  // ends and the recessed lap step at both panel ends.
  const stations: Array<[number, number, number]> = [
    [-half, 0.88, -0.018],
    [-half + 0.35, 0.97, 0],
    [-0.55, 1.0, 0],
    [0.55, 1.04, 0],
    [half - 0.35, 0.97, 0],
    [half, 0.90, -0.018]
  ];
  const positions: number[] = [];
  const colors: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];
  const push = (x: number, y: number, z: number, c: THREE.Color, shade: number): number => {
    const i = positions.length / 3;
    positions.push(x, y, z);
    colors.push(c.r * shade, c.g * shade, c.b * shade);
    uvs.push(x / 3.81 + 0.5, (y - 0.40) / 0.36);
    return i;
  };
  const quad = (a: number, b: number, c: number, d: number): void => {
    indices.push(a, b, c, b, d, c);
  };
  const front: number[][] = stations.map(([x, shade, lap]) =>
    profile.map(([y, z, c]) => push(x, y, z + lap, c, shade)));
  for (let sIdx = 0; sIdx < stations.length - 1; sIdx++) {
    for (let band = 0; band < profile.length - 1; band++) {
      const a = front[sIdx][band];
      const b = front[sIdx + 1][band];
      const c = front[sIdx][band + 1];
      const d = front[sIdx + 1][band + 1];
      indices.push(a, c, b, b, c, d);
    }
  }
  const topY = profile[0][0];
  const bottomY = profile[profile.length - 1][0];
  const backTop = stations.map(([x, shade, lap]) => push(x, topY, backZ + lap, backColor, shade));
  const backBottom = stations.map(([x, shade, lap]) => push(x, bottomY, backZ + lap, backColor, shade));
  for (let sIdx = 0; sIdx < stations.length - 1; sIdx++) {
    quad(backTop[sIdx], backTop[sIdx + 1], backBottom[sIdx], backBottom[sIdx + 1]);
    quad(front[sIdx][0], front[sIdx + 1][0], backTop[sIdx], backTop[sIdx + 1]);
    const last = profile.length - 1;
    const a = front[sIdx][last];
    const b = front[sIdx + 1][last];
    indices.push(a, backBottom[sIdx], b, b, backBottom[sIdx], backBottom[sIdx + 1]);
  }
  for (const endIdx of [0, stations.length - 1]) {
    const ring = [...front[endIdx], backBottom[endIdx], backTop[endIdx]];
    for (let i = 1; i < ring.length - 1; i++) {
      if (endIdx === 0) indices.push(ring[0], ring[i + 1], ring[i]);
      else indices.push(ring[0], ring[i], ring[i + 1]);
    }
  }
  const beam = new THREE.BufferGeometry();
  beam.setAttribute("position", new THREE.BufferAttribute(new Float32Array(positions), 3));
  beam.setAttribute("color", new THREE.BufferAttribute(new Float32Array(colors), 3));
  beam.setAttribute("uv", new THREE.BufferAttribute(new Float32Array(uvs), 2));
  beam.setIndex(indices);
  beam.computeVertexNormals();
  batch.add(beam, undefined, new THREE.Color(1, 1, 1));
  // Two posts with blockouts. Post spacing inside the panel is
  // 1.34 m, matching the two sample instance step so posts land
  // on an even rhythm along the run. One box per post at the C
  // channel outer dimensions: the inner flanges and 6 cm bolt
  // heads never resolve from the road, and they cost about a
  // third of this panel's triangles on every instanced copy.
  for (const px of [-0.67, 0.67]) {
    batch.addBox(0.15, 1.52, 0.135, px, -0.02, -0.165, post);
    batch.addBox(0.15, 0.30, 0.13, px, 0.58, -0.115, blockout);
  }
  batch.addBox(0.11, 0.085, 0.03, 0.67, 0.685, 0.052, reflector);
  return batch.build();
}

// ---------------------------------------------------------------------------
// Cliff face break-up pieces for the hairpin cut. Local +X runs along the
// road, local +Z faces the road when the instance yaw is minus heading, so
// fins protrude toward +Z at the base and lean back into the face at the
// top. Vertex colors carry strata bands; the cliff texture and instance
// tint multiply on top.
// ---------------------------------------------------------------------------

// Tall tapered rock fin: a displaced mass stretched vertically, narrowed
// toward the top and sheared back into the slope. About 4 m wide, 4.4 m
// tall and 2.2 m deep at scale 1, 80 triangles.
export function rockFinGeo(seed: number): THREE.BufferGeometry {
  const rng = mulberry(seed);
  const geo = displacedBlob(1, 1, seed, 1, 0.38);
  const pos = geo.attributes.position as THREE.BufferAttribute;
  const colors = new Float32Array(pos.count * 3);
  const bandA = new THREE.Color(0.66, 0.65, 0.60);
  const bandB = new THREE.Color(0.88, 0.86, 0.78);
  const moss = new THREE.Color(0.48, 0.64, 0.38);
  const c = new THREE.Color();
  for (let i = 0; i < pos.count; i++) {
    let x = pos.getX(i);
    let y = pos.getY(i);
    let z = pos.getZ(i);
    const t = clamp((y / 1.3 + 1) / 2, 0, 1);
    x *= 1.55 * (1 - t * 0.42);
    z = z * 0.82 * (1 - t * 0.30) - t * 0.62 + (1 - t) * 0.30;
    y = y * 1.9 + 1.9;
    pos.setXYZ(i, x, y, z);
    const band = Math.floor(t * 5.2 + rng() * 0.15) % 2;
    c.copy(band === 0 ? bandA : bandB);
    // Moss creeps over the damp base and the road facing shoulder.
    const mossAmt = clamp((0.30 - t) * 1.6, 0, 0.55) * clamp(z * 0.8 + 0.45, 0, 1);
    c.lerp(moss, mossAmt);
    const shade = 0.82 + rng() * 0.30;
    colors[i * 3] = c.r * shade;
    colors[i * 3 + 1] = c.g * shade;
    colors[i * 3 + 2] = c.b * shade;
  }
  geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  geo.computeVertexNormals();
  return geo;
}

// Strata ledge slab: one long bench segment that instances follow along a
// contour line. The top face is lit pale, the underside dark, so a row of
// slabs reads as a stepped bench with a shadow seam under it.
export function strataSlabGeo(seed: number): THREE.BufferGeometry {
  const rng = mulberry(seed);
  const batch = new GeoBatch();
  const geo = new THREE.BoxGeometry(5.6, 0.62, 1.75);
  const pos = geo.attributes.position as THREE.BufferAttribute;
  const uv = geo.attributes.uv as THREE.BufferAttribute;
  const colors = new Float32Array(pos.count * 3);
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    // Ends pinch back so neighbouring slabs meet at a notch, not a seam.
    const pinch = 1 - Math.pow(Math.abs(x) / 2.8, 3) * 0.38;
    pos.setZ(i, pos.getZ(i) * pinch + (y > 0 ? -0.14 : 0.10));
    pos.setY(i, y + (rng() - 0.5) * 0.05);
    uv.setXY(i, uv.getX(i) * 2.6, uv.getY(i) * 0.55);
    const top = y > 0;
    const shade = top ? 1.06 : 0.58;
    colors[i * 3] = shade;
    colors[i * 3 + 1] = shade * 0.97;
    colors[i * 3 + 2] = shade * 0.90;
  }
  geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  geo.computeVertexNormals();
  batch.add(geo);
  return batch.build();
}

// Talus cone: scree fan piled at the cliff foot, rim displaced so the
// silhouette is a fan of fallen rock rather than a party hat.
export function talusConeGeo(seed: number): THREE.BufferGeometry {
  const rng = mulberry(seed);
  const geo = new THREE.ConeGeometry(1, 1, 8, 2);
  const pos = geo.attributes.position as THREE.BufferAttribute;
  const colors = new Float32Array(pos.count * 3);
  const low = new THREE.Color(0.56, 0.55, 0.50);
  const high = new THREE.Color(0.82, 0.80, 0.72);
  const moss = new THREE.Color(0.50, 0.65, 0.40);
  const c = new THREE.Color();
  for (let i = 0; i < pos.count; i++) {
    let x = pos.getX(i);
    const y = pos.getY(i);
    let z = pos.getZ(i);
    const t = clamp(y + 0.5, 0, 1);
    const rim = Math.hypot(x, z);
    if (rim > 0.05) {
      const grow = 1 + (fbm2(x * 2.4 + seed, z * 2.4 - seed, 2) - 0.5) * 0.55 * (1 - t);
      x *= grow;
      z *= grow * 0.82;
    }
    pos.setXYZ(i, x, y + 0.5, z);
    c.copy(low).lerp(high, t);
    if (t < 0.35 && rng() < 0.4) c.lerp(moss, 0.45);
    const shade = 0.85 + rng() * 0.26;
    colors[i * 3] = c.r * shade;
    colors[i * 3 + 1] = c.g * shade;
    colors[i * 3 + 2] = c.b * shade;
  }
  geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  geo.computeVertexNormals();
  return geo;
}
