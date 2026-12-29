import * as THREE from "three";
import {
  TRACK_LENGTH,
  sampleAtDistance,
  type TrackSample
} from "../sim/track.js";
import type { QualityName } from "../sim/quality.js";
import {
  WindField,
  applyWindSway,
  resolveWindField,
  windSwayChunk,
  WIND_GUST_GLSL
} from "./windField.js";
import {
  compressedTexturePlaceholder,
  loadCompressedTextureInto
} from "./textures.js";

// Branch geometry vegetation, class change system 1.
//
// Real branch skeleton geometry per species (broadleaf, pine, palm,
// coffee shrub) with photographic leaf cluster cards from the CC0
// jp-v1 vegetation pack (tools/generate_leaf_textures.py, provenance in
// public/assets/jp-v1/vegetation/manifest.json). This replaces the
// bright flat far canopy read: crowns are layered shells of alpha
// cluster cards over visible twig geometry, with sky holes between
// lobes, dark interiors, per instance colour variation, sun direction
// translucency in the leaf shader and wind sway weighted by uv.y
// (card base 0, tip 1, same convention as the authored GLB kit).
//
// Structure: three authored skeleton variants per species, each merged
// into one bark geometry and one leaf geometry per LOD. Placements are
// instanced per species, variant, part and world XZ chunk, so frustum
// culling cuts submitted triangles away from the camera. LOD bands are
// switched per chunk in update(): near is full branch plus cluster
// cards, mid drops twig depth and card count, far is crossed impostor
// silhouette cards from the same atlas, graded dark to match the near
// crown mean brightness instead of a bright flat mass. Alpha cards are
// cutout with alphaTest 0.36, never blended, so overdraw is bounded by
// card area times measured atlas coverage (about 0.55 to 0.70).
//
// Integration contract for the coordinator: pass heightAt from
// world.ts (terrainHeight) and either explicit placements or the
// seeded coffee and garage corridor scatter. Textures load from
// textureBaseUrl by default; pass preloaded textures to avoid the
// async pop or to share the world texture cache. Drive wind and LOD
// with group.update(elapsedSeconds, cameraPosition) once per frame, or
// pass the shared scenery windField (preferred) or windUniform clock
// and call group.updateLod(cameraPosition). Leaf sway and trunk bend
// read the field gust front, so crowns lean with grass and sea. The
// group is a plain THREE.Group
// augmented with stats, update and dispose, matching the
// brutalVegetation return pattern.

export type BranchSpecies = "broadleaf" | "pine" | "palm" | "coffee";
export type BranchLod = "near" | "mid" | "far";

export interface BranchPlacement {
  species: BranchSpecies;
  x: number;
  y: number;
  z: number;
  /** Uniform scale. Species base heights: broadleaf 9.3 m, pine 11.4 m,
   * palm 8.2 m trunk, coffee 1.3 m. Default 1. */
  scale?: number;
  rotationY?: number;
  /** Skeleton variant 0 to 2. Default: hashed from position. */
  variant?: number;
  /** Per instance colour multiplier, linear RGB around 1. */
  tint?: readonly [number, number, number];
}

export interface BranchVegetationTextures {
  /** 2048 leaf cluster atlas, jp-v1/vegetation/leaf-cluster-atlas.webp. */
  atlas?: THREE.Texture;
  barkBroadleaf?: THREE.Texture;
  barkBroadleafNormal?: THREE.Texture;
  barkPine?: THREE.Texture;
  barkPineNormal?: THREE.Texture;
  barkPalm?: THREE.Texture;
  barkPalmNormal?: THREE.Texture;
}

export interface BranchVegetationOptions {
  /** Explicit placements. When present, scatter is off unless enabled. */
  placements?: BranchPlacement[];
  /** Seeded corridor scatter. Default true when no placements given. */
  scatter?: boolean;
  sectors?: { coffee?: boolean; garage?: boolean };
  /** Terrain height probe, pass terrainHeight from world.ts. */
  heightAt?: (x: number, z: number) => number;
  /** Track sampler by lap fraction. Defaults to track.ts sampling. */
  sampleAt?: (fraction: number) => TrackSample;
  trackLength?: number;
  quality?: QualityName | string;
  /** Scatter density multiplier relative to High. */
  density?: number;
  seed?: number;
  textures?: BranchVegetationTextures;
  /** Base URL for the jp-v1 vegetation pack when textures are not
   * preloaded. Default "assets/jp-v1/vegetation/". */
  textureBaseUrl?: string;
  /** Shared wind clock uniform, same pattern as brutalVegetation.
   * Adopted as the field clock when windField is absent. */
  windUniform?: { value: number };
  /** Shared scenery wind field. Preferred over windUniform: leaf sway
   * and trunk bend then gust in phase with grass, sea, and leaves. */
  windField?: WindField;
  windStrength?: number;
  /** Sun direction pointing from scene toward the sun, for leaf
   * translucency. Pass ENV_SUN_DIRECTION from textures.ts. */
  sunDirection?: readonly [number, number, number];
  /** World XZ chunk size in metres for culling and LOD. Default 56. */
  chunkSize?: number;
  /** Chunk centre distance bands in metres. Default near 60, mid 140. */
  lodDistances?: { near?: number; mid?: number };
  /** Leaf and bark cast shadows. Default true for near and mid chunks;
   * far impostors never cast. Coordinator may disable wholesale. */
  castShadow?: boolean;
  anisotropy?: number;
}

export interface BranchSpeciesStats {
  instances: number;
  /** Triangles if every instance of this species were at that LOD. */
  trianglesNear: number;
  trianglesMid: number;
  trianglesFar: number;
  /** Leaf cluster cards per near instance, averaged over variants. */
  cardsPerNearInstance: number;
}

export interface BranchVegetationStats {
  instances: number;
  /** Potential draw calls: chunk meshes across all LOD bands. Visible
   * draws are about a third of this after LOD switching, less after
   * frustum culling. */
  draws: number;
  chunkMeshes: number;
  chunks: number;
  /** Triangle totals if all instances sat in one LOD band. Real frames
   * mix bands by chunk distance; see trianglesAtCamera after update. */
  triangles: number;
  trianglesNear: number;
  trianglesMid: number;
  trianglesFar: number;
  /** Last LOD assignment total, updated by update and updateLod. */
  trianglesAtCamera: number;
  drawsAtCamera: number;
  cardInstancesNear: number;
  bySpecies: Record<BranchSpecies, BranchSpeciesStats>;
  quality: string;
  density: number;
  seed: number;
}

export interface BranchVegetationGroup extends THREE.Group {
  group: BranchVegetationGroup;
  stats: BranchVegetationStats;
  windUniform: { value: number };
  windField: WindField;
  /** Per frame: wind clock plus chunk LOD switching. */
  update: (elapsedSeconds: number, cameraPosition?: THREE.Vector3) => void;
  updateWind: (elapsedSeconds: number) => void;
  updateLod: (cameraPosition: THREE.Vector3) => void;
  dispose: () => void;
}

// ---------------------------------------------------------------------------
// Deterministic helpers
// ---------------------------------------------------------------------------

function mulberry(seed: number): () => number {
  let value = seed >>> 0;
  return () => {
    value += 0x6d2b79f5;
    let t = value;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const clamp = (v: number, min: number, max: number): number =>
  Math.max(min, Math.min(max, v));
const lerp = (a: number, b: number, t: number): number => a + (b - a) * t;
const smoothstep = (a: number, b: number, v: number): number => {
  const t = clamp((v - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
};

type V3 = [number, number, number];
const vadd = (a: V3, b: V3): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const vsub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const vmul = (a: V3, s: number): V3 => [a[0] * s, a[1] * s, a[2] * s];
const vlen = (a: V3): number => Math.hypot(a[0], a[1], a[2]);
const vnorm = (a: V3): V3 => {
  const l = vlen(a) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
};
const vcross = (a: V3, b: V3): V3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0]
];
const vlerp = (a: V3, b: V3, t: number): V3 => [
  lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)
];
const UP: V3 = [0, 1, 0];

function randDir(rng: () => number): V3 {
  const z = rng() * 2 - 1;
  const ang = rng() * Math.PI * 2;
  const r = Math.sqrt(Math.max(0, 1 - z * z));
  return [Math.cos(ang) * r, z, Math.sin(ang) * r];
}

function spreadDir(rng: () => number, dir: V3, angle: number): V3 {
  const axis = vnorm(vcross(dir, Math.abs(dir[1]) < 0.9 ? UP : [1, 0, 0]));
  const side = vcross(axis, dir);
  const roll = rng() * Math.PI * 2;
  const tilt: V3 = [
    axis[0] * Math.cos(roll) + side[0] * Math.sin(roll),
    axis[1] * Math.cos(roll) + side[1] * Math.sin(roll),
    axis[2] * Math.cos(roll) + side[2] * Math.sin(roll)
  ];
  return vnorm(vadd(vmul(dir, Math.cos(angle)), vmul(tilt, Math.sin(angle))));
}

// Atlas tile UV rects, matching tools/generate_leaf_textures.py order.
// Rects are inset by the faded margin band so card borders sample
// transparent padding, never a neighbour tile.
const TILE = 0.25;
const INSET = 0.012;
function tileRect(index: number): [number, number, number, number] {
  const tx = (index % 4) * TILE;
  const ty = 1 - (Math.floor(index / 4) + 1) * TILE;
  return [tx + INSET, ty + INSET, tx + TILE - INSET, ty + TILE - INSET];
}
const ATLAS_TILES = {
  broadleaf: [tileRect(0), tileRect(1), tileRect(10), tileRect(13)],
  pine: [tileRect(2), tileRect(11)],
  palm: [tileRect(3), tileRect(15)],
  coffee: [tileRect(4), tileRect(12)],
  shrub: [tileRect(5), tileRect(14)],
  impostorBroadleaf: [tileRect(6), tileRect(9)],
  impostorPine: [tileRect(7)],
  impostorPalm: [tileRect(8)]
} as const;

// ---------------------------------------------------------------------------
// Geometry builder: merged arrays, position normal colour uv index.
// Y up, metres, origin at ground centre, roots below zero for slopes.
// ---------------------------------------------------------------------------

interface PartArrays {
  pos: number[];
  nor: number[];
  col: number[];
  uv: number[];
  /** Card growth weight, base 0 to tip 1. Atlas uv.y is a tile rect,
   * so wind weight rides its own attribute, never the uv. */
  cv: number[];
  idx: number[];
  cards: number;
}

const newParts = (): PartArrays => ({ pos: [], nor: [], col: [], uv: [], cv: [], idx: [], cards: 0 });

function pushVert(
  p: PartArrays, pos: V3, nor: V3, col: V3, uv: [number, number], cv = 0
): number {
  p.pos.push(pos[0], pos[1], pos[2]);
  p.nor.push(nor[0], nor[1], nor[2]);
  p.col.push(col[0], col[1], col[2]);
  p.uv.push(uv[0], uv[1]);
  p.cv.push(cv);
  return p.pos.length / 3 - 1;
}

/** Tapered tube along a spine: trunk, limb, twig, root flare, rachis. */
function tube(
  p: PartArrays,
  spine: V3[],
  radii: number[],
  radial: number,
  colorFn: (t: number, ang: number) => V3,
  uvURepeat = 1.5,
  uvVScale = 0.45
): void {
  const rings: number[][] = [];
  let vAcc = 0;
  for (let i = 0; i < spine.length; i++) {
    const t = i / Math.max(1, spine.length - 1);
    if (i > 0) vAcc += vlen(vsub(spine[i], spine[i - 1])) * uvVScale;
    const tangent = vnorm(vsub(
      spine[Math.min(i + 1, spine.length - 1)],
      spine[Math.max(i - 1, 0)]
    ));
    const ref: V3 = Math.abs(tangent[1]) < 0.92 ? UP : [1, 0, 0];
    const side = vnorm(vcross(tangent, ref));
    const up2 = vcross(side, tangent);
    const ring: number[] = [];
    for (let j = 0; j <= radial; j++) {
      const ang = (j / radial) * Math.PI * 2;
      const dir: V3 = [
        side[0] * Math.cos(ang) + up2[0] * Math.sin(ang),
        side[1] * Math.cos(ang) + up2[1] * Math.sin(ang),
        side[2] * Math.cos(ang) + up2[2] * Math.sin(ang)
      ];
      ring.push(pushVert(
        p,
        vadd(spine[i], vmul(dir, radii[i])),
        dir,
        colorFn(t, ang),
        [(j / radial) * uvURepeat, vAcc]
      ));
    }
    rings.push(ring);
  }
  for (let i = 0; i < rings.length - 1; i++) {
    for (let j = 0; j < radial; j++) {
      const a = rings[i][j], b = rings[i][j + 1];
      const c = rings[i + 1][j], d = rings[i + 1][j + 1];
      p.idx.push(a, c, b, b, c, d);
    }
  }
}

/** Bent alpha cluster card. Growth axis is card up, uv v base 0 tip 1. */
function card(
  p: PartArrays,
  center: V3,
  growth: V3,
  normalHint: V3,
  width: number,
  height: number,
  uvRect: readonly [number, number, number, number],
  tint: V3,
  bend = 0.12,
  rows = 2
): void {
  const up = vnorm(growth);
  let right = vcross(up, normalHint);
  if (vlen(right) < 0.05) right = vcross(up, [1, 0, 0]);
  right = vnorm(right);
  const normal = vnorm(vadd(vmul(vcross(right, up), 0.62), vmul(UP, 0.55)));
  const grid: number[][] = [];
  for (let r = 0; r <= rows; r++) {
    const v = r / rows;
    const row: number[] = [];
    for (let c = 0; c <= 2; c++) {
      const u = c / 2;
      // Tapered silhouette: narrow at the fan base and tip, full at
      // mid card, so the quad border never reads as a rectangle.
      const taper = 0.52 + 0.62 * Math.sin(Math.PI * (0.12 + 0.76 * v));
      const across = (u - 0.5) * width * taper;
      const along = (v - 0.42) * height;
      const bow = bend * height * (0.25 - (u - 0.5) * (u - 0.5)) * (0.4 + v);
      const pos = vadd(
        vadd(center, vmul(right, across)),
        vadd(vmul(up, along), vmul(normal, bow))
      );
      const shade = 0.82 + v * 0.26;
      row.push(pushVert(
        p, pos, normal,
        [tint[0] * shade, tint[1] * shade, tint[2] * shade],
        [lerp(uvRect[0], uvRect[2], u), lerp(uvRect[1], uvRect[3], v)],
        v
      ));
    }
    grid.push(row);
  }
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < 2; c++) {
      const a = grid[r][c], b = grid[r][c + 1];
      const d = grid[r + 1][c], e = grid[r + 1][c + 1];
      p.idx.push(a, d, b, b, d, e);
    }
  }
  p.cards++;
}

/** Tapered ribbon strip: palm leaflets, fern fronds. */
function strip(
  p: PartArrays,
  spine: V3[],
  widths: number[],
  side: V3,
  colorFn: (t: number) => V3,
  normal: V3
): void {
  const rows: number[][] = [];
  for (let i = 0; i < spine.length; i++) {
    const t = i / Math.max(1, spine.length - 1);
    const half = widths[i] / 2;
    rows.push([
      pushVert(p, vadd(spine[i], vmul(side, -half)), normal, colorFn(t), [0.3, t], t),
      pushVert(p, vadd(spine[i], vmul(side, half)), normal, colorFn(t), [0.7, t], t)
    ]);
  }
  for (let i = 0; i < rows.length - 1; i++) {
    const [a, b] = rows[i];
    const [c, d] = rows[i + 1];
    p.idx.push(a, c, b, b, c, d);
  }
}

function sphere(
  p: PartArrays, center: V3, radii: V3, seg: number, rings: number,
  colorFn: (dir: V3) => V3
): void {
  const grid: number[][] = [];
  for (let r = 0; r <= rings; r++) {
    const phi = (r / rings) * Math.PI;
    const row: number[] = [];
    for (let s = 0; s <= seg; s++) {
      const theta = (s / seg) * Math.PI * 2;
      const dir: V3 = [
        Math.sin(phi) * Math.cos(theta), Math.cos(phi), Math.sin(phi) * Math.sin(theta)
      ];
      row.push(pushVert(
        p,
        [center[0] + dir[0] * radii[0], center[1] + dir[1] * radii[1],
         center[2] + dir[2] * radii[2]],
        dir, colorFn(dir), [0.4, 0.4]
      ));
    }
    grid.push(row);
  }
  for (let r = 0; r < rings; r++) {
    for (let s = 0; s < seg; s++) {
      const a = grid[r][s], b = grid[r][s + 1];
      const c = grid[r + 1][s], d = grid[r + 1][s + 1];
      p.idx.push(a, c, b, b, c, d);
    }
  }
}

function toGeometry(p: PartArrays): THREE.BufferGeometry {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(p.pos, 3));
  geo.setAttribute("normal", new THREE.Float32BufferAttribute(p.nor, 3));
  geo.setAttribute("color", new THREE.Float32BufferAttribute(p.col, 3));
  geo.setAttribute("uv", new THREE.Float32BufferAttribute(p.uv, 2));
  geo.setAttribute("cardV", new THREE.Float32BufferAttribute(p.cv, 1));
  geo.setIndex(p.idx);
  geo.computeBoundingSphere();
  return geo;
}

const triCount = (p: PartArrays): number => p.idx.length / 3;

// ---------------------------------------------------------------------------
// Species skeletons. Same proportions as the authored GLB kit so runtime
// trees and authored trees sit in one family: broadleaf crown about
// 8.9 m wide, pine 11.4 m, palm trunk 8.2 m, coffee mound 1.3 m.
// ---------------------------------------------------------------------------

interface SpeciesGeometry {
  bark: PartArrays;
  leaf: PartArrays;
}

const barkTint = (base: V3, top: V3) => (t: number, ang: number): V3 => {
  const streak = 0.88 + 0.12 * Math.sin(ang * 7 + t * 11);
  const c = vlerp(base, top, t);
  return [c[0] * streak, c[1] * streak, c[2] * streak];
};

function buildBroadleaf(lod: BranchLod, seed: number, variant: number): SpeciesGeometry {
  const rng = mulberry(seed + variant * 7919);
  const bark = newParts();
  const leaf = newParts();
  if (lod === "far") {
    tube(bark, [[0, -0.2, 0], [0.1, 2.0, 0], [0.2, 4.0, 0]], [0.34, 0.24, 0.15], 6,
      barkTint([0.30, 0.26, 0.22], [0.48, 0.42, 0.36]), 2, 0.3);
    const rect = ATLAS_TILES.impostorBroadleaf[variant % 2];
    for (const deg of [0, 60, 120]) {
      const ang = (deg * Math.PI) / 180;
      // Three planes, not four: the fourth plane only added a second
      // visible cross seam. Card shrunk toward the measured near
      // crown spread so the far silhouette stops ballooning past the
      // mid crown it replaces, tint held at the near crown mean.
      card(leaf, [0.2, 5.9, 0], UP, [Math.sin(ang), 0, Math.cos(ang)],
        7.6, 5.6, rect, [0.60, 0.68, 0.60], 0.10, 3);
    }
    return { bark, leaf };
  }
  const detail = lod === "near" ? 1 : 0.52;
  const lean: V3 = [rng() * 0.2 - 0.1 + (variant === 2 ? 0.17 : 0), 0, rng() * 0.2 - 0.1];
  const heights = [0, 0.35, 0.9, 1.6, 2.4, 3.1, 3.75].map(
    (z) => z * (variant === 1 ? 1.10 : variant === 2 ? 0.92 : 1.0));
  const radii = [0.44, 0.335, 0.27, 0.225, 0.19, 0.165, 0.135];
  const trunkPts: V3[] = heights.map((z) => [
    lean[0] * z + Math.sin(z * 0.55) * 0.10, z, lean[2] * z
  ]);
  tube(bark, trunkPts, radii, lod === "near" ? 8 : 7,
    barkTint([0.33, 0.29, 0.26], [0.64, 0.58, 0.52]), 3, 0.45);
  // Root flare diving into the ground.
  for (let i = 0; i < 5; i++) {
    const ang = (i / 5) * Math.PI * 2 + rng() * 0.5 - 0.25;
    const out: V3 = [Math.cos(ang), 0, Math.sin(ang)];
    const base: V3 = [trunkPts[1][0], 0.45, trunkPts[1][2]];
    tube(bark, [
      base,
      vadd(base, vadd(vmul(out, 0.24), [0, -0.22, 0])),
      vadd(base, vadd(vmul(out, 0.50 + rng() * 0.18), [0, -0.64, 0]))
    ], [0.17, 0.12, 0.06], 4, barkTint([0.32, 0.28, 0.25], [0.46, 0.42, 0.37]), 1.5, 0.4);
  }
  const tips: Array<{ pos: V3; dir: V3; depth: number }> = [];
  const grow = (start: V3, direction: V3, length: number, radius: number, depth: number): void => {
    const segs = depth >= 2 ? 3 : 4;
    const spine: V3[] = [start];
    let pos = start;
    let d = direction;
    for (let i = 0; i < segs; i++) {
      const f = i / segs;
      const lift = 0.20 - 0.13 * depth - 0.22 * f;
      d = vnorm(vadd(d, vadd(vmul(UP, lift), vmul(randDir(rng), 0.13))));
      pos = vadd(pos, vmul(d, length / segs));
      spine.push(pos);
    }
    const rads = spine.map((_, i) => radius * (1 - 0.74 * (i / segs)));
    const radial = lod === "near" ? [6, 4, 3, 3, 3][depth] ?? 3 : [5, 4, 3, 3, 3][depth] ?? 3;
    if (!(lod === "mid" && depth >= 4)) {
      tube(bark, spine, rads, radial,
        barkTint([0.38, 0.34, 0.30], [0.62, 0.57, 0.51]), 1.5, 0.45);
    }
    tips.push({ pos, dir: d, depth });
    if (depth >= 3) {
      for (let bi = 0; bi < 2; bi++) {
        const nd = spreadDir(rng, d, 0.35 + rng() * 0.45);
        const mid = vadd(pos, vmul(nd, length * 0.15));
        const end = vadd(mid, vmul(vnorm(vadd(nd, vmul(UP, 0.12))), length * 0.15));
        if (lod === "near") {
          tube(bark, [pos, mid, end], [radius * 0.4, radius * 0.24, radius * 0.07], 3,
            barkTint([0.42, 0.38, 0.33], [0.58, 0.53, 0.46]), 1, 0.4);
        }
        tips.push({ pos: end, dir: nd, depth: 4 });
      }
      return;
    }
    const kids = depth === 1 && rng() < 0.55 ? 3 : 2;
    for (let k = 0; k < kids; k++) {
      const spread = k === 0 ? 0.38 : 0.55 + rng() * 0.40;
      const nd = vnorm(vadd(spreadDir(rng, d, spread), vmul(UP, 0.05 + rng() * 0.25)));
      grow(pos, nd, length * (0.58 + rng() * 0.10), radius * (0.55 + rng() * 0.11), depth + 1);
    }
  };
  const primaries = variant === 1 ? 5 : 6;
  for (let i = 0; i < primaries; i++) {
    const ang = (i / primaries) * Math.PI * 2 + rng() * 0.9 - 0.45;
    const startY = 2.90 + rng() * 1.15;
    const start: V3 = [
      lean[0] * startY + Math.sin(startY * 0.55) * 0.10 + Math.cos(ang) * 0.13,
      startY,
      lean[2] * startY + Math.sin(ang) * 0.13
    ];
    const upBias = variant === 1 ? 0.80 + rng() * 0.60 : 0.50 + rng() * 0.65;
    grow(start, vnorm([Math.cos(ang), upBias, Math.sin(ang)]),
      1.65 + rng() * 0.50, 0.145 + rng() * 0.04, 1);
  }
  grow(trunkPts[trunkPts.length - 1],
    vnorm([rng() * 0.5 - 0.25, 1, rng() * 0.5 - 0.25]), 2.1, 0.14, 1);

  // Crown lobes from branch tips, kept separated for sky holes.
  const anchors = tips.filter((t) => t.depth >= 2 && t.depth <= 3 && t.pos[1] > 3.1);
  const lobes: Array<{ center: V3; weight: number }> = [];
  for (const a of anchors) {
    const found = lobes.find((l) => vlen(vsub(a.pos, l.center)) < 1.45);
    if (found) {
      found.center = vlerp(found.center, a.pos, 1 / (found.weight + 1));
      found.weight++;
    } else {
      lobes.push({ center: a.pos, weight: 1 });
    }
  }
  const dark: V3 = [0.48, 0.56, 0.46];
  const mid: V3 = [0.70, 0.78, 0.64];
  const sun: V3 = [0.88, 0.90, 0.80];
  const totalCards = Math.round(400 * detail);
  const weights = lobes.map((l) => l.weight);
  const wsum = weights.reduce((a, b) => a + b, 0) || 1;
  lobes.forEach((lobe, li) => {
    const r = clamp(0.80 + 0.10 * lobe.weight, 0.88, 1.28);
    const spreadXZ = variant === 1 ? 0.88 : variant === 0 ? 1.08 : 1.0;
    const radiiL: V3 = [r * spreadXZ * (0.95 + rng() * 0.2), r * (0.66 + rng() * 0.2), r * spreadXZ * (0.95 + rng() * 0.2)];
    const center = vadd(lobe.center, [variant === 2 ? 0.30 : 0, rng() * 0.5 - 0.05, 0]);
    const count = Math.max(8, Math.round((totalCards * weights[li]) / wsum));
    for (let i = 0; i < count; i++) {
      let d = randDir(rng);
      const underside = d[1] < -0.18;
      if (d[1] < -0.38 && rng() < 0.58) {
        d = vnorm([d[0], -0.30 + rng() * 0.32, d[2]]);
      }
      const shell = rng() < 0.24 ? 0.26 + rng() * 0.30 : 0.56 + 0.46 * Math.pow(rng(), 0.55);
      const pos: V3 = [
        center[0] + d[0] * radiiL[0] * shell,
        center[1] + d[1] * radiiL[1] * shell,
        center[2] + d[2] * radiiL[2] * shell
      ];
      if (pos[1] < 2.60) continue;
      const exterior = shell > 0.80;
      let width = exterior ? 0.66 + rng() * 0.42 : 0.58 + rng() * 0.34;
      if (underside) width *= 0.82;
      if (lod === "mid") width *= 1.22;
      const growth = vadd(
        vadd(vmul(d, 0.72), vmul(UP, underside ? -0.42 : 0.62)),
        vmul(randDir(rng), 0.42));
      const light = clamp(0.10 + 0.52 * shell + 0.26 * Math.max(0, d[1]) + rng() * 0.18 - 0.10, 0, 0.92);
      let tint = light < 0.62
        ? vlerp(dark, mid, light * 1.55)
        : vlerp(mid, sun, (light - 0.62) * 2.2);
      const hue = rng() * 0.08 - 0.035;
      tint = [clamp(tint[0] + hue, 0, 1.05), tint[1], clamp(tint[2] - hue * 0.7, 0, 1)];
      if (underside) tint = vlerp(tint, [0.60, 0.66, 0.54], 0.38);
      const rect = ATLAS_TILES.broadleaf[Math.floor(rng() * ATLAS_TILES.broadleaf.length)];
      card(leaf, pos, growth,
        vadd(vadd(vmul(d, 0.85), vmul(UP, 0.22)), vmul(randDir(rng), 0.62)),
        width, width * (1.02 + rng() * 0.20), rect, tint, 0.08 + rng() * 0.12,
        1);
    }
  });
  // Hanging fringe below lobe rims.
  const fringe = Math.round(46 * detail);
  for (let i = 0; i < fringe && lobes.length > 0; i++) {
    const lobe = lobes[Math.floor(rng() * lobes.length)];
    const ang = rng() * Math.PI * 2;
    const out: V3 = [Math.cos(ang), 0, Math.sin(ang)];
    const pos = vadd(lobe.center, [
      out[0] * (0.72 + rng() * 0.26), -(0.45 + rng() * 0.35), out[2] * (0.72 + rng() * 0.26)
    ]);
    if (pos[1] < 2.45) continue;
    const width = (0.60 + rng() * 0.34) * (lod === "mid" ? 1.3 : 1);
    const rect = ATLAS_TILES.broadleaf[Math.floor(rng() * ATLAS_TILES.broadleaf.length)];
    card(leaf, pos, vadd(vmul(out, 0.75), [0, -0.55, 0]),
      vadd(vmul(out, 0.9), [0, 0.25, 0]), width, width * 1.10, rect,
      vlerp(vlerp(dark, mid, 0.3 + rng() * 0.4), [0.58, 0.64, 0.52], 0.28),
      0.10, 1);
  }
  return { bark, leaf };
}

function buildPine(lod: BranchLod, seed: number, variant: number): SpeciesGeometry {
  const rng = mulberry(seed + 2201 + variant * 104729);
  const bark = newParts();
  const leaf = newParts();
  const height = variant === 1 ? 10.2 : variant === 2 ? 12.4 : 11.4;
  if (lod === "far") {
    tube(bark, [[0, -0.2, 0], [0, 1.6, 0], [0, 3.2, 0]], [0.30, 0.22, 0.15], 6,
      barkTint([0.30, 0.26, 0.22], [0.48, 0.42, 0.36]), 2, 0.3);
    for (const deg of [0, 60, 120]) {
      const ang = (deg * Math.PI) / 180;
      card(leaf, [0, height * 0.63, 0], UP, [Math.sin(ang), 0, Math.cos(ang)],
        6.8, height * 0.78, ATLAS_TILES.impostorPine[0], [0.57, 0.65, 0.58], 0.08, 3);
    }
    return { bark, leaf };
  }
  const leanAng = rng() * Math.PI * 2;
  const leanAmt = 0.10 + rng() * 0.16;
  const trunkPts: V3[] = [];
  const trunkR: number[] = [];
  for (let i = 0; i <= 8; i++) {
    const t = i / 8;
    trunkPts.push([
      Math.cos(leanAng) * leanAmt * height * t * t, height * t,
      Math.sin(leanAng) * leanAmt * height * t * t
    ]);
    trunkR.push(0.30 * (1 - t * 0.74) + 0.025);
  }
  tube(bark, trunkPts, trunkR, lod === "near" ? 7 : 6,
    barkTint([0.32, 0.28, 0.25], [0.62, 0.55, 0.49]), 3, 0.45);
  for (let i = 0; i < 5; i++) {
    const ang = (i / 5) * Math.PI * 2 + rng() * 0.4 - 0.2;
    const out: V3 = [Math.cos(ang), 0, Math.sin(ang)];
    const base: V3 = [0, 0.66, 0];
    tube(bark, [base,
      vadd(base, vadd(vmul(out, 0.28), [0, -0.34, 0])),
      vadd(base, vadd(vmul(out, 0.60), [0, -0.80, 0]))],
      [0.16, 0.11, 0.05], 5, barkTint([0.40, 0.35, 0.31], [0.58, 0.51, 0.44]), 1.5, 0.4);
  }
  // Dead stubs low on the trunk.
  for (let i = 0; i < 4; i++) {
    const ang = rng() * Math.PI * 2;
    const y = 1.4 + rng() * 2.2;
    const base: V3 = [Math.cos(leanAng) * leanAmt * y * y / height, y,
      Math.sin(leanAng) * leanAmt * y * y / height];
    const end = vadd(base, [Math.cos(ang) * 0.7, -0.18, Math.sin(ang) * 0.7]);
    tube(bark, [base, vlerp(base, end, 0.55), end], [0.045, 0.03, 0.012], 4,
      barkTint([0.64, 0.61, 0.58], [0.90, 0.88, 0.84]), 1, 0.3);
  }
  const dark: V3 = [0.44, 0.53, 0.46];
  const mid: V3 = [0.64, 0.74, 0.62];
  const sun: V3 = [0.84, 0.88, 0.78];
  const whorls = (lod === "near" ? 9 : 8) + (variant === 2 ? 1 : variant === 1 ? -1 : 0);
  for (let w = 0; w < whorls; w++) {
    const t = w / (whorls - 1);
    const y = height * (0.30 + t * 0.62);
    const branchLen = (3.6 - t * 2.5) * (0.9 + rng() * 0.25);
    const branchesHere = 4;
    for (let b = 0; b < branchesHere; b++) {
      // Broken whorls: a missing limb and wide angle jitter stop the
      // stacked umbrella read a regular 4 by 9 grid produces.
      if (w > 0 && w < whorls - 1 && rng() < 0.16) continue;
      const ang = (b / branchesHere) * Math.PI * 2 + w * 0.85 + rng() * 0.85;
      const out: V3 = [Math.cos(ang), 0, Math.sin(ang)];
      const side: V3 = [-Math.sin(ang), 0, Math.cos(ang)];
      const origin: V3 = [
        Math.cos(leanAng) * leanAmt * y * y / height, y,
        Math.sin(leanAng) * leanAmt * y * y / height
      ];
      const droop = (0.55 - t * 0.30) * (0.8 + rng() * 0.45);
      const spine: V3[] = [];
      for (let s = 0; s <= 4; s++) {
        const f = s / 4;
        spine.push(vadd(origin, [
          out[0] * branchLen * f,
          -droop * branchLen * f * f * 0.42 + f * 0.22,
          out[2] * branchLen * f
        ]));
      }
      const radius = 0.085 * (1 - t * 0.4);
      tube(bark, spine, spine.map((_, i) => radius * (1 - 0.75 * (i / 4))), 4,
        barkTint([0.44, 0.39, 0.34], [0.74, 0.67, 0.58]), 1.5, 0.4);
      const paths: Array<{ spine: V3[]; scale: number }> = [{ spine, scale: 1 }];
      if (lod === "near") {
        for (const f of [0.52, 0.80]) {
          for (const sgn of [-1, 1]) {
            if (rng() < 0.40) continue;
            const base = spine[Math.min(4, Math.round(f * 4))];
            const tang = ang + sgn * (0.55 + rng() * 0.40);
            const tl = branchLen * (0.20 + rng() * 0.14) * (1.1 - f * 0.5);
            const end: V3 = [
              base[0] + Math.cos(tang) * tl,
              base[1] - tl * (0.05 + rng() * 0.23),
              base[2] + Math.sin(tang) * tl
            ];
            const midP = vlerp(base, end, 0.55);
            midP[1] -= tl * 0.10;
            tube(bark, [base, midP, end], [0.026, 0.017, 0.007], 3,
              barkTint([0.48, 0.43, 0.38], [0.70, 0.64, 0.55]), 1, 0.4);
            paths.push({ spine: [base, midP, end], scale: 0.78 });
          }
        }
      }
      // Dark filler at the branch base hides the trunk pole.
      const fillerPos = vadd(origin, vadd(vmul(out, 0.4 + rng() * 0.45),
        [0, -0.05 + rng() * 0.45, 0]));
      const fillerSize = (0.92 + rng() * 0.42) * (lod === "mid" ? 1.3 : 1);
      card(leaf, fillerPos, vadd(vmul(out, 0.8), [0, 0.45, 0]),
        vadd(vmul(out, 0.8), [0, 0.5, 0]), fillerSize * 0.82, fillerSize,
        ATLAS_TILES.pine[0], [dark[0] * 0.92, dark[1] * 0.92, dark[2] * 0.92],
        0.10, 1);
      for (const path of paths) {
        const stations = lod === "near" ? (path.scale === 1 ? 5 : 4) : 5;
        for (let s = 0; s < stations; s++) {
          const f = 0.16 + 0.84 * (s / Math.max(1, stations - 1));
          const seg = Math.min(path.spine.length - 2,
            Math.floor(f * (path.spine.length - 1)));
          const local = f * (path.spine.length - 1) - seg;
          const pos = vlerp(path.spine[seg], path.spine[seg + 1], local);
          const cardsHere = lod === "near" ? (path.scale === 1 ? 2 : 1) : 2;
          for (let c = 0; c < cardsHere; c++) {
            const jitter = vadd(vmul(side, (rng() - 0.5) * 0.28 * path.scale),
              [0, -0.16 + rng() * 0.40, 0]);
            const cardLen = (0.80 + rng() * 0.32) * path.scale *
              (1 - t * 0.16) * (0.82 + 0.35 * f) * (lod === "mid" ? 1.28 : 1);
            const growth = vnorm(vadd(
              vadd(out, vmul(side, rng() * 0.72 - 0.36)),
              [0, -(c === 1 ? 0.10 + rng() * 0.20 : 0.28 + rng() * 0.30), 0]));
            const normalHint = c === 0
              ? vadd(vadd(vmul(UP, 0.85), vmul(out, 0.35)), vmul(randDir(rng), 0.32))
              : c === 2
                ? vadd(vadd(vmul(UP, 0.70), vmul(side, rng() < 0.5 ? -0.7 : 0.7)),
                    vmul(randDir(rng), 0.30))
                : vadd(vmul(side, rng() < 0.5 ? -1 : 1), vmul(UP, 0.40));
            const light = clamp(0.08 + 0.52 * f + 0.24 * Math.max(0, normalHint[1]) +
              rng() * 0.22 - 0.12, 0, 0.92);
            let tint = light < 0.6
              ? vlerp(dark, mid, light * 1.6)
              : vlerp(mid, sun, (light - 0.6) * 2.1);
            if (c === 1) tint = vlerp(
              [tint[0] * 0.88, tint[1] * 0.88, tint[2] * 0.88], [0.60, 0.67, 0.56], 0.22);
            const rect = ATLAS_TILES.pine[Math.floor(rng() * ATLAS_TILES.pine.length)];
            card(leaf, vadd(pos, jitter), growth, normalHint,
              cardLen * (0.34 + rng() * 0.17), cardLen, rect, tint,
              0.05 + rng() * 0.09, 1);
          }
        }
      }
      if (lod === "near" && t < 0.72 && rng() < 0.5) {
        const pos = vadd(spine[3], [rng() * 0.3 - 0.15, -0.30, rng() * 0.3 - 0.15]);
        sphere(bark, pos, [0.055, 0.11, 0.055], 4, 3,
          (d) => vlerp([0.32, 0.22, 0.15], [0.58, 0.42, 0.27], clamp(d[1] * 0.5 + 0.5, 0, 1)));
      }
    }
  }
  // Leader tip sprays.
  const top = trunkPts[trunkPts.length - 1];
  const leaderCards = lod === "near" ? 14 : 8;
  for (let i = 0; i < leaderCards; i++) {
    const f = i / Math.max(1, leaderCards - 1);
    const ang = i * 2.4;
    const pos: V3 = [
      top[0] + Math.cos(ang) * 0.36 * (1 - f),
      top[1] - 0.85 + f * 0.95,
      top[2] + Math.sin(ang) * 0.36 * (1 - f)
    ];
    const size = (0.85 + rng() * 0.30) * (lod === "mid" ? 1.3 : 1);
    card(leaf, pos, [Math.cos(ang) * 0.55, 0.85, Math.sin(ang) * 0.55],
      [Math.cos(ang), 0.55, Math.sin(ang)], size * 0.72, size,
      ATLAS_TILES.pine[0], vlerp(mid, sun, 0.3 + rng() * 0.6), 0.07, 1);
  }
  return { bark, leaf };
}

function buildPalm(lod: BranchLod, seed: number, variant: number): SpeciesGeometry {
  const rng = mulberry(seed + 3301 + variant * 15485863);
  const bark = newParts();
  const leaf = newParts();
  const height = variant === 1 ? 7.2 : variant === 2 ? 9.0 : 8.2;
  const leanAng = rng() * Math.PI * 2;
  const leanAmt = variant === 1 ? 0.34 + rng() * 0.10 : 0.24 + rng() * 0.10;
  const crown: V3 = [Math.cos(leanAng) * leanAmt * height, height,
    Math.sin(leanAng) * leanAmt * height];
  if (lod === "far") {
    tube(bark, [[0, -0.2, 0], vmul(crown, 0.5), crown], [0.26, 0.18, 0.14], 6,
      barkTint([0.32, 0.28, 0.24], [0.50, 0.44, 0.38]), 2, 0.4);
    for (const deg of [0, 90]) {
      const ang = (deg * Math.PI) / 180;
      card(leaf, [crown[0], crown[1] + 0.9, crown[2]], UP,
        [Math.sin(ang), 0, Math.cos(ang)], 7.4, 3.4,
        ATLAS_TILES.impostorPalm[0], [0.60, 0.68, 0.59], 0.08, 3);
    }
    return { bark, leaf };
  }
  const steps = lod === "near" ? 20 : 14;
  const trunkPts: V3[] = [];
  const trunkR: number[] = [];
  for (let i = 0; i <= steps; i++) {
    const t = i / steps;
    const y = height * t;
    const off = leanAmt * height * t * t;
    trunkPts.push([Math.cos(leanAng) * off, y, Math.sin(leanAng) * off]);
    const ring = 1 + 0.06 * Math.sin(y * 20) -
      0.04 * Math.pow(Math.max(0, Math.sin(y * 20 + 1.2)), 3);
    trunkR.push(i === 0 ? 0.34 : i === steps ? 0.17 : (0.235 * (1 - t * 0.45) + 0.015) * ring);
  }
  tube(bark, trunkPts, trunkR, lod === "near" ? 8 : 7, (t, ang) => {
    const groove = 0.62 + 0.38 * (0.5 + 0.5 * Math.sin(t * height * 20));
    const fibre = 0.90 + 0.10 * Math.sin(ang * 11 + t * 6);
    const base = vlerp([0.44, 0.39, 0.34], [0.68, 0.62, 0.54], t);
    const c = t > 0.9 ? vlerp(base, [0.54, 0.62, 0.42], (t - 0.9) * 6) : base;
    return [c[0] * groove * fibre, c[1] * groove * fibre, c[2] * groove * fibre];
  }, 3, 0.55);
  for (let i = 0; i < 6; i++) {
    const ang = (i / 6) * Math.PI * 2 + rng() * 0.4 - 0.2;
    const out: V3 = [Math.cos(ang), 0, Math.sin(ang)];
    const base: V3 = [0, 0.34, 0];
    tube(bark, [base,
      vadd(base, vadd(vmul(out, 0.20), [0, -0.17, 0])),
      vadd(base, vadd(vmul(out, 0.36), [0, -0.34, 0]))],
      [0.10, 0.07, 0.04], 5, barkTint([0.42, 0.37, 0.32], [0.56, 0.50, 0.43]), 1.5, 0.4);
  }
  // Fibre husk and coconuts under the crown heart.
  tube(bark, [
    vadd(crown, [0, -0.42, 0]), vadd(crown, [0, -0.13, 0]), vadd(crown, [0, 0.16, 0])
  ], [0.16, 0.26, 0.18], lod === "near" ? 7 : 5,
    barkTint([0.46, 0.37, 0.26], [0.64, 0.52, 0.36]), 2, 1.4);
  const nuts = lod === "near" ? 7 : 5;
  for (let i = 0; i < nuts; i++) {
    const ang = (i / nuts) * Math.PI * 2 + rng() * 0.6 - 0.3;
    const r = 0.16 + rng() * 0.14;
    const rad = 0.13 + rng() * 0.045;
    const green = rng() < 0.65;
    sphere(bark,
      [crown[0] + Math.cos(ang) * r, crown[1] - 0.36 - rng() * 0.28,
       crown[2] + Math.sin(ang) * r],
      [rad, rad * 1.12, rad], 7, 5,
      (d) => green
        ? vlerp([0.32, 0.46, 0.20], [0.54, 0.68, 0.34], clamp(d[1] * 0.5 + 0.5, 0, 1))
        : vlerp([0.48, 0.38, 0.24], [0.68, 0.56, 0.38], clamp(d[1] * 0.5 + 0.5, 0, 1)));
  }
  interface Frond { ang: number; pitch: number; length: number; droop: number; dead: boolean; roll: number; yellow: number }
  const fronds: Frond[] = [];
  const live = 26;
  for (let i = 0; i < live; i++) {
    const tier = i / live;
    fronds.push({
      ang: i * 2.39996 + rng() * 0.28 - 0.14,
      pitch: -0.18 + rng() * 0.24 + tier * (0.60 + rng() * 0.30),
      length: (3.9 + rng() * 0.9) * (1 - tier * 0.14),
      droop: (0.95 + rng() * 0.40) * (1.18 - tier * 0.55),
      dead: false, roll: rng() * 0.7 - 0.35,
      yellow: tier < 0.25 ? 0.15 + rng() * 0.30 : rng() * 0.12
    });
  }
  for (let i = 0; i < 3; i++) {
    fronds.push({
      ang: rng() * Math.PI * 2, pitch: 1.0 + rng() * 0.25,
      length: 2.0 + rng() * 0.5, droop: 0.35, dead: false,
      roll: rng() * 0.4 - 0.2, yellow: 0
    });
  }
  for (let i = 0; i < 11; i++) {
    fronds.push({
      ang: (i / 11) * Math.PI * 2 + rng() * 0.6 - 0.3,
      pitch: -1.25 + rng() * 0.40, length: 1.6 + rng() * 0.8,
      droop: 1.6, dead: true, roll: rng() * 1.2 - 0.6, yellow: 0
    });
  }
  let deadSeen = 0;
  for (const frond of fronds) {
    if (lod === "mid" && frond.dead && ++deadSeen % 2 === 0) continue;
    const segs = lod === "near" ? 5 : 4;
    const spine: V3[] = [crown];
    let pos = crown;
    for (let i = 1; i <= segs; i++) {
      const f = i / segs;
      const p = frond.pitch - frond.droop * f * f;
      const step = frond.length / segs;
      pos = [pos[0] + Math.cos(frond.ang) * Math.cos(p) * step,
             pos[1] + Math.sin(p) * step,
             pos[2] + Math.sin(frond.ang) * Math.cos(p) * step];
      spine.push(pos);
    }
    tube(bark, spine, spine.map((_, i) =>
      (0.052 * (1 - 0.8 * (i / segs)) + 0.007) * (frond.dead ? 0.7 : 1)),
      3,
      frond.dead
        ? barkTint([0.56, 0.44, 0.28], [0.76, 0.62, 0.42])
        : barkTint([0.42, 0.50, 0.28], [0.62, 0.70, 0.40]), 1, 0.5);
    if (frond.dead) {
      // Dead skirt: dry geometry leaflet ribbons, no photographic card.
      const sideBase: V3 = [-Math.sin(frond.ang), 0, Math.cos(frond.ang)];
      const pairs = lod === "near" ? 7 : 5;
      for (let i = 0; i < pairs; i++) {
        const f = 0.15 + 0.85 * (i / Math.max(1, pairs - 1));
        const seg = Math.min(segs - 1, Math.floor(f * segs));
        const base = vlerp(spine[seg], spine[seg + 1], f * segs - seg);
        for (const sgn of [-1, 1]) {
          if (rng() < 0.16) continue;
          const dir = vnorm(vadd(vmul(sideBase, sgn * 0.8), [0, -0.85, 0]));
          const llen = 0.55 + rng() * 0.4;
          const pts: V3[] = [base,
            vadd(base, vadd(vmul(dir, llen * 0.5), [0, -0.12, 0])),
            vadd(base, vadd(vmul(dir, llen), [0, -0.42, 0]))];
          const side = vnorm(vcross(dir, UP));
          strip(leaf, pts, [0.10, 0.07, 0.01], side,
            (t) => vlerp([0.30, 0.22, 0.12], [0.52, 0.40, 0.23], t),
            vnorm(vadd(vcross(side, dir), vmul(UP, 0.5))));
        }
      }
      continue;
    }
    // Live frond: two photographic frond cards along the rachis plus a
    // sparse geometry leaflet fringe so the silhouette breaks up.
    const growth = vnorm(vsub(spine[segs], spine[0]));
    const sideBase: V3 = [-Math.sin(frond.ang), 0, Math.cos(frond.ang)];
    const tintBase: V3 = frond.yellow > 0.1
      ? vlerp([0.60, 0.68, 0.57], [0.74, 0.72, 0.50], frond.yellow)
      : [0.60, 0.68, 0.57];
    const cardStations = lod === "near" ? [0.38, 0.72] : [0.52];
    for (const f of cardStations) {
      const seg = Math.min(segs - 1, Math.floor(f * segs));
      const center = vlerp(spine[seg], spine[seg + 1], f * segs - seg);
      const rect = ATLAS_TILES.palm[Math.floor(rng() * ATLAS_TILES.palm.length)];
      card(leaf, center, growth, vadd(sideBase, vmul(UP, 0.55)),
        frond.length * 0.40, frond.length * 0.50, rect, tintBase, 0.10,
        1);
    }
    const pairs = lod === "near" ? 9 : 6;
    for (let i = 0; i < pairs; i++) {
      const f = 0.12 + 0.88 * (i / Math.max(1, pairs - 1));
      const seg = Math.min(segs - 1, Math.floor(f * segs));
      const base = vlerp(spine[seg], spine[seg + 1], f * segs - seg);
      const prof = Math.pow(Math.sin(Math.PI * clamp(0.12 + 0.80 * f, 0, 1)), 0.7);
      const llen = (0.36 + 0.92 * prof) * (0.88 + rng() * 0.22);
      for (const sgn of [-1, 1]) {
        const fwd: V3 = [Math.cos(frond.ang), 0, Math.sin(frond.ang)];
        const vfold = 0.45 + frond.roll * sgn * 0.7;
        const direction = vnorm(vadd(
          vadd(vmul(sideBase, sgn * Math.cos(vfold)), vmul(fwd, 0.25 + rng() * 0.20)),
          [0, Math.sin(vfold) * (0.45 + rng() * 0.30), 0]));
        const droopAmt = 0.42 + rng() * 0.30 + f * 0.30;
        const pts: V3[] = [];
        const widths: number[] = [];
        for (let g = 0; g <= 2; g++) {
          const gg = g / 2;
          const p = vadd(base, vmul(direction, llen * gg));
          pts.push([p[0], p[1] - droopAmt * llen * gg * gg, p[2]]);
          widths.push(0.15 * (1 - gg * 0.90) * (0.55 + 0.45 * prof));
        }
        const side = vnorm(vcross(direction, UP));
        const c0: V3 = [0.10, 0.20, 0.09];
        const c1: V3 = frond.yellow > 0.1
          ? vlerp([0.28, 0.42, 0.17], [0.44, 0.46, 0.14], frond.yellow)
          : [0.28, 0.42, 0.17];
        strip(leaf, pts, widths, side, (t) => vlerp(c0, c1, t),
          vnorm(vadd(vcross(side, direction), vmul(UP, 0.85))));
      }
    }
  }
  return { bark, leaf };
}

function buildCoffee(lod: BranchLod, seed: number, variant: number): SpeciesGeometry {
  const rng = mulberry(seed + 7701 + variant * 32452843);
  const bark = newParts();
  const leaf = newParts();
  const mounds: Array<{ center: V3; radii: V3 }> = [
    { center: [0, 0.52, 0], radii: [0.62, 0.44, 0.56] },
    { center: [-0.55, 0.40, 0.22], radii: [0.46, 0.36, 0.42] },
    { center: [0.55, 0.42, -0.20], radii: [0.48, 0.37, 0.44] }
  ];
  if (variant === 1) mounds.forEach((m) => { m.center[1] *= 1.18; });
  if (variant === 2) mounds.forEach((m) => { m.radii[0] *= 1.15; m.radii[2] *= 1.15; });
  const dark: V3 = [0.34, 0.44, 0.37];
  const mid: V3 = [0.52, 0.64, 0.49];
  const sun: V3 = [0.72, 0.82, 0.65];
  if (lod === "far") {
    // One crossed silhouette per shrub, not 24 mound cards: at far
    // range the mound cards cost 96 triangles and still read as a
    // dark blob, the cross reads the same for 12.
    tube(bark, [[0, -0.05, 0], [0, 0.45, 0]], [0.07, 0.04], 4,
      barkTint([0.30, 0.25, 0.21], [0.46, 0.40, 0.34]), 1, 0.5);
    for (const deg of [0, 60, 120]) {
      const ang = (deg * Math.PI) / 180;
      const rect = ATLAS_TILES.coffee[variant % 2];
      card(leaf, [0, 0.66, 0], UP, [Math.sin(ang), 0, Math.cos(ang)],
        2.15, 1.30, rect, [0.55, 0.63, 0.56], 0.06, 1);
    }
    return { bark, leaf };
  }
  for (const mound of mounds) {
    for (let i = 0; i < 4; i++) {
      const ang = rng() * Math.PI * 2;
      const base: V3 = [mound.center[0] * 0.55, -0.02, mound.center[2] * 0.55];
      const end: V3 = [
        mound.center[0] + Math.cos(ang) * mound.radii[0] * 0.45,
        mound.center[1] * 0.92,
        mound.center[2] + Math.sin(ang) * mound.radii[2] * 0.45
      ];
      tube(bark, [base, vlerp(base, end, 0.5), end], [0.036, 0.024, 0.011], 4,
        barkTint([0.30, 0.25, 0.21], [0.50, 0.43, 0.36]), 1, 0.5);
    }
    const count = lod === "mid" ? 26 : Math.round(44 * mound.radii[0] / 0.6);
    for (let i = 0; i < count; i++) {
      let d = randDir(rng);
      if (d[1] < -0.30) d = vnorm([d[0], -0.08, d[2]]);
      const shell = 0.42 + 0.58 * Math.pow(rng(), 0.55);
      const pos: V3 = [
        mound.center[0] + d[0] * mound.radii[0] * shell,
        Math.max(0.12, mound.center[1] + d[1] * mound.radii[1] * shell),
        mound.center[2] + d[2] * mound.radii[2] * shell
      ];
      const size = (0.29 + rng() * 0.17) * (1.12 - shell * 0.28) *
        (lod === "mid" ? 1.25 : 1);
      const light = clamp(0.26 + 0.48 * shell + 0.34 * Math.max(0, d[1]) + rng() * 0.3 - 0.15, 0, 1);
      const tint = light < 0.62
        ? vlerp(dark, mid, light * 1.55)
        : vlerp(mid, sun, (light - 0.62) * 2.2);
      const rect = ATLAS_TILES.coffee[Math.floor(rng() * ATLAS_TILES.coffee.length)];
      card(leaf, pos, vadd(vmul(d, 0.60), vmul(UP, 0.80)),
        vadd(vadd(vmul(d, 0.7), vmul(UP, 0.65)), vmul(randDir(rng), 0.4)),
        size * 1.18, size * 1.18 * (0.95 + rng() * 0.20), rect, tint, 0.05, 1);
    }
    if (lod === "near") {
      for (let i = 0; i < 5; i++) {
        let d = randDir(rng);
        if (d[1] < -0.15) d = vnorm([d[0], 0.05, d[2]]);
        const shell = 0.82 + rng() * 0.18;
        const pos: V3 = [
          mound.center[0] + d[0] * mound.radii[0] * shell,
          Math.max(0.16, mound.center[1] + d[1] * mound.radii[1] * shell),
          mound.center[2] + d[2] * mound.radii[2] * shell
        ];
        const ripe = rng() < 0.68;
        const r = 0.021 + rng() * 0.011;
        sphere(bark, pos, [r, r * 1.12, r], 3, 2,
          (dd) => ripe
            ? vlerp([0.42, 0.055, 0.04], [0.62, 0.11, 0.07], clamp(dd[1] * 0.5 + 0.5, 0, 1))
            : vlerp([0.10, 0.20, 0.05], [0.18, 0.30, 0.08], clamp(dd[1] * 0.5 + 0.5, 0, 1)));
      }
    }
  }
  return { bark, leaf };
}

const BUILDERS: Record<BranchSpecies,
  (lod: BranchLod, seed: number, variant: number) => SpeciesGeometry> = {
  broadleaf: buildBroadleaf,
  pine: buildPine,
  palm: buildPalm,
  coffee: buildCoffee
};

// ---------------------------------------------------------------------------
// Materials: photographic atlas leaf with wind and translucency, species
// bark PBR. One leaf material for every species and LOD keeps program
// count at one; bark differs only by map.
// ---------------------------------------------------------------------------

interface SharedUniforms {
  uBranchSunDir: { value: THREE.Vector3 };
}

function enhanceLeafMaterial(
  material: THREE.MeshStandardMaterial,
  shared: SharedUniforms,
  field: WindField,
  windStrength: number
): void {
  // One leaf material serves near, mid, and far impostor LOD, so the
  // shared wind chunk lands on every band at once and LOD switching
  // logic stays untouched. Weight is uv.y squared, card base planted,
  // tip free, same convention as before. What changes: the gust is
  // the scenery field gust front, the bend runs downwind with the
  // direction corrected into instance local space, and amplitude
  // tuning (0.055 at strength 1) is preserved.
  const sway = windSwayChunk({
    // cardV, not uv: uv.y here is an atlas tile rect, so the old uv
    // weight made sway depend on which tile a card sampled and moved
    // whole cards rigidly instead of bending base to tip.
    weight: "cardV",
    power: 2,
    amp: 0.045 * windStrength,
    flutter: 0.013 * windStrength
  });
  material.onBeforeCompile = (shader) => {
    shader.uniforms.uWindTime = field.uniforms.uWindTime;
    shader.uniforms.uWindDir = field.uniforms.uWindDir;
    shader.uniforms.uWindGust = field.uniforms.uWindGust;
    shader.uniforms.uBranchSunDir = shared.uBranchSunDir;
    shader.vertexShader = shader.vertexShader
      .replace("#include <common>", `#include <common>
        attribute float cardV;
        ${WIND_GUST_GLSL}
        varying vec3 vBranchWorldPos;
        varying vec3 vBranchWorldNormal;`)
      .replace("#include <begin_vertex>", `#include <begin_vertex>
        ${sway}`)
      .replace("#include <worldpos_vertex>", `#include <worldpos_vertex>
        vBranchWorldPos = (modelMatrix *
          #ifdef USE_INSTANCING
            instanceMatrix *
          #endif
          vec4(transformed, 1.0)).xyz;
        vBranchWorldNormal = normalize(mat3(modelMatrix) *
          #ifdef USE_INSTANCING
            mat3(instanceMatrix) *
          #endif
          objectNormal);`);
    shader.fragmentShader = shader.fragmentShader
      .replace("#include <common>", `#include <common>
        uniform vec3 uBranchSunDir;
        varying vec3 vBranchWorldPos;
        varying vec3 vBranchWorldNormal;
        float branchHash(vec3 p) {
          vec3 p3 = fract(p * 0.1031);
          p3 += dot(p3, p3.yzx + 33.33);
          return fract((p3.x + p3.y) * p3.z);
        }
        float branchNoise(vec3 p) {
          vec3 i = floor(p);
          vec3 f = fract(p);
          f = f * f * (3.0 - 2.0 * f);
          return mix(
            mix(mix(branchHash(i), branchHash(i + vec3(1.0, 0.0, 0.0)), f.x),
                mix(branchHash(i + vec3(0.0, 1.0, 0.0)),
                    branchHash(i + vec3(1.0, 1.0, 0.0)), f.x), f.y),
            mix(mix(branchHash(i + vec3(0.0, 0.0, 1.0)),
                    branchHash(i + vec3(1.0, 0.0, 1.0)), f.x),
                mix(branchHash(i + vec3(0.0, 1.0, 1.0)),
                    branchHash(i + vec3(1.0, 1.0, 1.0)), f.x), f.y), f.z);
        }`)
      .replace("#include <color_fragment>", `#include <color_fragment>
        {
          // Cluster grade as continuous value noise, not floor
          // cells. The old 2.6 m hash cells stepped value by up to
          // 36 percent across a hard world axis boundary, invisible
          // on small near cards but printed as square patches on
          // the 8.6 m far impostor cards, and the 1.35 m alpha cell
          // chopped the same silhouette into blocks. Two smooth
          // octaves now carry the variation: a 2.8 m crown pocket
          // field for hue and value, a 0.95 m leaf clump field for
          // local depth, both continuous across every LOD band so
          // near, mid and far crowns share one brightness register.
          float branchPocket = branchNoise(
            vBranchWorldPos / 2.8 + 17.0);
          float branchClump = branchNoise(
            vBranchWorldPos / 0.95 + 41.0);
          float branchLum = dot(diffuseColor.rgb,
            vec3(0.2126, 0.7152, 0.0722));
          // The atlas blue channel sits near zero, so saturated
          // texels get extra desaturation on top of the base 0.28
          // instead of one flat mix for the whole crown.
          float branchSat = (max(diffuseColor.r,
              max(diffuseColor.g, diffuseColor.b))
            - min(diffuseColor.r,
              min(diffuseColor.g, diffuseColor.b)))
            / max(max(diffuseColor.r,
              max(diffuseColor.g, diffuseColor.b)), 0.001);
          diffuseColor.rgb = mix(diffuseColor.rgb,
            vec3(branchLum) * vec3(0.96, 1.0, 1.08),
            0.38 + smoothstep(0.55, 0.85, branchSat) * 0.30);
          vec3 branchHue = mix(vec3(0.93, 1.00, 0.94),
            vec3(1.04, 1.00, 0.86), branchPocket);
          branchHue = mix(branchHue, vec3(0.86, 0.96, 1.00),
            smoothstep(0.62, 0.88, branchClump) * 0.45);
          diffuseColor.rgb *= branchHue
            * (0.86 + branchPocket * 0.20)
            * (0.92 + branchClump * 0.16);
          float branchDepth = clamp(
            vBranchWorldNormal.y * 0.5 + 0.5, 0.0, 1.0);
          diffuseColor.rgb *= mix(vec3(0.78, 0.84, 0.80),
            vec3(1.02, 1.01, 0.97), branchDepth);
          // Alpha erosion fades in with distance: near cards keep
          // their authored sky holes, far impostors gain smooth
          // holes inside the silhouette instead of a solid slab.
          float branchDist = length(
            vBranchWorldPos - cameraPosition);
          float branchErode = smoothstep(35.0, 90.0, branchDist);
          diffuseColor.a *= mix(1.0,
            0.84 + branchClump * 0.28, branchErode);
          // Coverage edge: soften the alphaTest cliff over one
          // pixel footprint so alphaToCoverage can antialias leaf
          // borders instead of stair stepping them. The 0.36
          // crossing stays put, coverage at the border changes.
          float branchEdge = clamp(0.5 * fwidth(diffuseColor.a),
            0.001, 0.18);
          diffuseColor.a = smoothstep(0.36 - branchEdge,
            0.36 + branchEdge, diffuseColor.a);
        }`)
      .replace("#include <emissivemap_fragment>", `#include <emissivemap_fragment>
        {
          // Sun direction translucency matched to the authored
          // crown term (about 0.30 of diffuse at full backlight):
          // leaves glow warm looking through the crown toward the
          // sun, undersides strongest, far canopy stays dark.
          vec3 branchView = normalize(vBranchWorldPos - cameraPosition);
          float branchBack = pow(max(dot(branchView, uBranchSunDir), 0.0), 2.6);
          float branchUnder = clamp(0.50 - vBranchWorldNormal.y * 0.40, 0.12, 0.9);
          totalEmissiveRadiance += diffuseColor.rgb * branchBack
            * branchUnder * vec3(0.26, 0.30, 0.16);
          // Leaf sheen: a tight sun glint on the lamina so crowns
          // sparkle at glancing angles instead of reading matte
          // card. Kept small, this is wax, not plastic.
          vec3 branchHalf = normalize(uBranchSunDir - branchView);
          float branchSheen = pow(max(dot(
            normalize(vBranchWorldNormal), branchHalf), 0.0), 18.0);
          totalEmissiveRadiance += diffuseColor.rgb
            * branchSheen * 0.10;
        }`);
  };
  material.customProgramCacheKey = () =>
    `branch-vegetation-leaf-v5-wind-${windStrength.toFixed(3)}`;
}

// ---------------------------------------------------------------------------
// Seeded corridor scatter, same sector grammar as brutalVegetation:
// coffee fraction 0.375 to 0.4805, garage 0.98 to 1.06. Coffee right is
// terraced coffee rows with a pine wall behind, coffee left a broadleaf
// forest slope with farmhouse clearings kept open. Garage left street
// crowns and palms, garage right lower and open.
// ---------------------------------------------------------------------------

const SECTORS = {
  coffee: { start: 0.375, end: 0.4805 },
  garage: { start: 0.98, end: 1.06 }
} as const;

const CLEARINGS = [
  { sector: "coffee", fraction: 0.398, lateral: -22, along: 16, lat: 11 },
  { sector: "coffee", fraction: 0.445, lateral: -21, along: 30, lat: 13 },
  { sector: "coffee", fraction: 0.464, lateral: -24, along: 15, lat: 10 },
  { sector: "garage", fraction: 0.988, lateral: -44, along: 16, lat: 12 },
  { sector: "garage", fraction: 1.030, lateral: -43, along: 16, lat: 12 }
] as const;

interface ScatterSpec {
  species: BranchSpecies;
  target: number;
  sectorWeights: Partial<Record<"coffee" | "garage", number>>;
  sideWeights: Partial<Record<"coffee" | "garage", [number, number]>>;
  bands: Partial<Record<"coffee" | "garage", Array<[number, number, number]>>>;
  scale: [number, number];
  salt: number;
}

const SCATTER_SPECS: ScatterSpec[] = [
  {
    species: "broadleaf", target: 140,
    sectorWeights: { coffee: 0.80, garage: 0.20 },
    sideWeights: { coffee: [0.78, 0.22], garage: [0.62, 0.38] },
    bands: {
      coffee: [[13, 30, 3], [30, 58, 2]],
      garage: [[14, 30, 3], [30, 52, 1.4]]
    },
    scale: [0.82, 1.28], salt: 11
  },
  {
    species: "pine", target: 100,
    sectorWeights: { coffee: 0.82, garage: 0.18 },
    sideWeights: { coffee: [0.38, 0.62], garage: [0.55, 0.45] },
    bands: {
      coffee: [[26, 44, 2.4], [44, 68, 2]],
      garage: [[30, 58, 1]]
    },
    scale: [0.85, 1.30], salt: 23
  },
  {
    // Japan identity: no palm scatter. Village crowns are broadleaf
    // and maple toned through the shared leaf atlas.
    species: "broadleaf", target: 44,
    sectorWeights: { coffee: 0, garage: 1 },
    sideWeights: { coffee: [0.45, 0.55], garage: [0.58, 0.42] },
    bands: {
      coffee: [[12, 26, 2], [26, 44, 1]],
      garage: [[13, 28, 2.4], [28, 46, 1]]
    },
    scale: [0.80, 1.18], salt: 37
  },
  {
    // Japan identity: no coffee rows. The terrace tread layer is
    // young cedar and cypress saplings at shrub height.
    species: "pine", target: 70,
    sectorWeights: { coffee: 0.94, garage: 0.06 },
    sideWeights: { coffee: [0.06, 0.94], garage: [0.7, 0.3] },
    bands: {
      coffee: [[12.5, 20, 3], [20, 30, 2.6], [30, 38, 1.4]],
      garage: [[13, 24, 1]]
    },
    scale: [0.34, 0.52], salt: 41
  }
];

// Absolute density caps per tier, matched to the world.ts call site
// (high 0.28, ultra 0.45). The old relative table let Medium, which
// the caller leaves undefined, plant 0.58 against High 0.28, so
// Medium carried twice the trees of High.
const QUALITY_DENSITY: Record<string, number> = {
  low: 0.10, medium: 0.19, high: 0.28, ultra: 0.45
};

// ---------------------------------------------------------------------------
// Main entry
// ---------------------------------------------------------------------------

export function createBranchVegetation(
  options: BranchVegetationOptions = {}
): BranchVegetationGroup {
  const seed = options.seed ?? 20261226;
  const quality = String(options.quality ?? "high").toLowerCase();
  const densityCap = QUALITY_DENSITY[quality] ?? 0.28;
  const density = clamp(
    options.quality !== undefined
      ? Math.min(options.density ?? densityCap, densityCap)
      : (options.density ?? densityCap),
    0.03, 1.6);
  const trackLength = options.trackLength ?? TRACK_LENGTH;
  const windField = resolveWindField(options);
  const windUniform = windField.uniforms.uWindTime;
  const windStrength = options.windStrength ?? 1;
  const chunkSize = options.chunkSize ?? 56;
  const nearDist = options.lodDistances?.near ?? 36;
  const midDist = options.lodDistances?.mid ?? 112;
  const castShadow = options.castShadow ?? true;
  const anisotropy = options.anisotropy ?? 8;
  const sampleAt = options.sampleAt ??
    ((fraction: number) => sampleAtDistance(fraction * trackLength));
  const heightAt = options.heightAt;
  // Grounding on the gate terrain overlay surface in the coffee
  // corridor, mirroring brutalVegetation groundY: terrace profile on
  // the right wall, forest skin profile on the left. Raw terrainHeight
  // behind the overlay floated branch trunks over benches and buried
  // them in risers.
  const TERRACE_PROFILE: Array<[number, number]> = [
    [10.0, -0.012], [11.7, 0.028], [12.5, 0.06], [13.7, 0.125],
    [15.3, 0.165], [16.0, 0.185], [17.4, 0.24], [19.2, 0.285],
    [19.9, 0.305], [21.5, 0.355], [23.4, 0.395], [24.1, 0.415],
    [25.8, 0.465], [27.7, 0.51], [28.4, 0.53], [30.0, 0.58],
    [31.9, 0.62], [33.7, 0.68], [36.8, 0.74]
  ];
  const FOREST_PROFILE: Array<[number, number]> = [
    [9.8, -0.35], [12.5, 0.05], [16, 0.65], [21, 1.5], [27, 2.7],
    [35, 4.5], [46, 7.1], [60, 10.6], [79, 15.2]
  ];
  const profileAt = (
    profile: Array<[number, number]>, d: number
  ): number => {
    if (d <= profile[0][0]) return profile[0][1];
    for (let i = 0; i < profile.length - 1; i++) {
      const [d0, v0] = profile[i];
      const [d1, v1] = profile[i + 1];
      if (d <= d1) return lerp(v0, v1, smoothstep(d0, d1, d));
    }
    return profile[profile.length - 1][1];
  };
  const groundedY = (
    sector: "coffee" | "garage", fraction: number,
    sample: TrackSample, lateral: number, x: number, z: number
  ): number => {
    if (!heightAt) return sample.y - 0.25;
    const base = heightAt(x, z);
    if (sector !== "coffee") return base;
    const fade = smoothstep(0.368, 0.384, fraction) *
      smoothstep(0.487, 0.473, fraction);
    if (fade <= 0.01) return base;
    const d = Math.abs(lateral);
    if (lateral > 9.8 && lateral < 37) {
      const probeX = sample.x + sample.nx * 38;
      const probeZ = sample.z + sample.nz * 38;
      const topRel = clamp(heightAt(probeX, probeZ) - sample.y, 0, 17);
      const scale = fade * smoothstep(5, 11, topRel);
      if (scale <= 0.01) return base;
      const profileY = sample.y - 0.3 + profileAt(TERRACE_PROFILE, d) * topRel;
      let y = lerp(base + 0.09, profileY, scale);
      if (d <= 12.5) y = Math.max(y, base - 0.09);
      return y;
    }
    if (lateral < -9.8 && lateral > -60) {
      let rel = profileAt(FOREST_PROFILE, d);
      const pads: Array<[number, number]> = [
        [0.398, 1.0], [0.445, 1.1], [0.464, 1.7]
      ];
      for (const [padFraction, padRel] of pads) {
        const along = (fraction - padFraction) * trackLength;
        const w = Math.exp(-((along / 30) ** 2)) *
          smoothstep(40, 27, d) * smoothstep(9, 14, d);
        if (w > 0.01) rel = lerp(rel, padRel + (d - 21) * 0.05, w * 0.86);
      }
      return Math.max(lerp(base + 0.09, sample.y + rel, fade), base + 0.05);
    }
    return base;
  };
  const sectors = {
    coffee: options.sectors?.coffee ?? true,
    garage: options.sectors?.garage ?? true
  };

  const group = new THREE.Group() as BranchVegetationGroup;
  group.name = "BranchVegetation";

  // --- textures ---------------------------------------------------------
  const ownedTextures: THREE.Texture[] = [];
  const loader = typeof document !== "undefined" ? new THREE.TextureLoader() : null;
  const baseUrl = options.textureBaseUrl ?? "assets/jp-v1/vegetation/";
  const loadTex = (
    provided: THREE.Texture | undefined, file: string, srgb: boolean
  ): THREE.Texture | undefined => {
    if (provided) return provided;
    if (!loader) return undefined;
    if (file.endsWith(".ktx2")) {
      const tex = compressedTexturePlaceholder(srgb, !file.includes("atlas"), anisotropy);
      void loadCompressedTextureInto(tex, baseUrl + file, {
        srgb, repeat: !file.includes("atlas"), anisotropy
      });
      ownedTextures.push(tex);
      return tex;
    }
    const tex = loader.load(baseUrl + file);
    tex.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    tex.anisotropy = anisotropy;
    tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
    ownedTextures.push(tex);
    return tex;
  };
  const tex = options.textures ?? {};
  const atlas = loadTex(tex.atlas, "leaf-cluster-atlas.ktx2", true);
  if (atlas) {
    atlas.wrapS = atlas.wrapT = THREE.ClampToEdgeWrapping;
    atlas.generateMipmaps = true;
    atlas.minFilter = THREE.LinearMipmapLinearFilter;
  }
  const barkMaps: Record<BranchSpecies, { map?: THREE.Texture; normal?: THREE.Texture }> = {
    broadleaf: {
      map: loadTex(tex.barkBroadleaf, "../nature/bark-color.ktx2", true),
      normal: loadTex(tex.barkBroadleafNormal, "../nature/bark-normal.webp", false)
    },
    pine: {
      map: loadTex(tex.barkPine, "bark-pine-color.ktx2", true),
      normal: loadTex(tex.barkPineNormal, "bark-pine-normal.webp", false)
    },
    palm: {
      map: loadTex(tex.barkBroadleaf, "../nature/bark-color.ktx2", true),
      normal: loadTex(tex.barkBroadleafNormal, "../nature/bark-normal.webp", false)
    },
    coffee: {
      map: loadTex(tex.barkBroadleaf, "../nature/bark-color.ktx2", true),
      normal: undefined
    }
  };

  // --- materials --------------------------------------------------------
  const shared: SharedUniforms = {
    uBranchSunDir: {
      value: new THREE.Vector3(...(options.sunDirection ?? [-0.58, 0.47, 0.37])).normalize()
    }
  };
  const leafMaterial = new THREE.MeshStandardMaterial({
    ...(atlas ? { map: atlas } : {}),
    alphaTest: 0.36,
    alphaToCoverage: true,
    side: THREE.DoubleSide,
    vertexColors: true,
    roughness: 0.94,
    metalness: 0,
    envMapIntensity: 0.28
  });
  // Grade matched to the authored GLB crown stack in
  // authoredAssets.ts (material multiply near 0.83, 0.90, 0.80 over
  // the same photographic tiles, then cluster desaturation in the
  // shader below). Without this the branch crowns read pale yellow
  // green against the darker authored trees in the same corridor.
  leafMaterial.color.setRGB(0.82, 0.88, 0.82);
  leafMaterial.name = "LeafBranchCluster";
  enhanceLeafMaterial(leafMaterial, shared, windField, windStrength);
  const leafDepthMaterial = new THREE.MeshDepthMaterial({
    depthPacking: THREE.RGBADepthPacking,
    ...(atlas ? { map: atlas } : {}),
    alphaTest: 0.36
  });
  const barkMaterials = {} as Record<BranchSpecies, THREE.MeshStandardMaterial>;
  (Object.keys(barkMaps) as BranchSpecies[]).forEach((species) => {
    const mat = new THREE.MeshStandardMaterial({
      ...(barkMaps[species].map ? { map: barkMaps[species].map } : {}),
      ...(barkMaps[species].normal ? { normalMap: barkMaps[species].normal } : {}),
      normalScale: new THREE.Vector2(0.85, 0.85),
      vertexColors: true,
      roughness: 0.96,
      metalness: 0,
      envMapIntensity: 0.38
    });
    mat.name = `Bark${species[0].toUpperCase()}${species.slice(1)}Branch`;
    // Trunk bend, deliberately small against the leaf amp: the whole
    // skeleton leans a couple of centimetres at crown height under a
    // gust front, roots planted by the squared height weight. Coffee
    // shrubs sit near the base of the curve and barely move. The
    // depth material is left unswayed; castShadow is off for this
    // layer in world.ts, and a 2 cm shadow lag would not read anyway.
    applyWindSway(mat, windField, {
      weight: "height",
      baseHeight: 0.4,
      topHeight: 6.5,
      power: 2,
      amp: 0.022 * windStrength,
      flutter: 0,
      cacheKey: `bark-${species}`
    });
    barkMaterials[species] = mat;
  });

  // --- placements -------------------------------------------------------
  const placements: BranchPlacement[] = [...(options.placements ?? [])];
  const doScatter = options.scatter ?? placements.length === 0;
  if (doScatter) {
    for (const spec of SCATTER_SPECS) {
      const rng = mulberry(seed ^ (spec.salt * 2654435761));
      const target = Math.round(spec.target * density);
      const sectorEntries = (Object.keys(spec.sectorWeights) as Array<"coffee" | "garage">)
        .filter((s) => sectors[s])
        .map((s) => [s, spec.sectorWeights[s] ?? 0] as const)
        .filter(([, w]) => w > 0);
      if (sectorEntries.length === 0) continue;
      const pickWeighted = <T,>(entries: ReadonlyArray<readonly [T, number]>): T => {
        let total = 0;
        for (const [, w] of entries) total += w;
        let roll = rng() * total;
        for (const [value, w] of entries) {
          roll -= w;
          if (roll <= 0) return value;
        }
        return entries[entries.length - 1][0];
      };
      let placed = 0;
      const minSpacing = spec.species === "coffee" ? 1.8 : 6.0;
      const accepted: Array<[number, number]> = [];
      for (let attempt = 0; attempt < target * 40 + 200 && placed < target; attempt++) {
        const sector = pickWeighted(sectorEntries);
        const range = SECTORS[sector];
        const fraction = range.start + rng() * (range.end - range.start);
        const sides = spec.sideWeights[sector] ?? [0.5, 0.5];
        const side = rng() < sides[0] / (sides[0] + sides[1]) ? -1 : 1;
        const bands = spec.bands[sector] ?? [[12, 32, 1] as [number, number, number]];
        const band = pickWeighted(bands.map((b) => [b, b[2]] as const));
        const absLat = band[0] + (band[1] - band[0]) * Math.pow(rng(), 0.85);
        const lateral = side * absLat;
        // Farmhouse and garage clearings stay open for tall growth.
        if (spec.species !== "coffee") {
          let blocked = false;
          for (const c of CLEARINGS) {
            if (c.sector !== sector) continue;
            let df = fraction - c.fraction;
            if (df > 0.5) df -= 1;
            if (df < -0.5) df += 1;
            const along = (df * trackLength) / c.along;
            const lat = (lateral - c.lateral) / c.lat;
            if (along * along + lat * lat < 1) { blocked = true; break; }
          }
          if (blocked) continue;
          // Coffee left farmhouse sight wedge: frame, do not wall off.
          if (sector === "coffee" && lateral < -11 && lateral > -36 &&
              fraction > 0.426 && fraction < 0.464 &&
              rng() > clamp(Math.abs(fraction - 0.445) * trackLength / 30, 0.10, 1)) {
            continue;
          }
          if (sector === "garage" && Math.abs(lateral) < 21 &&
              fraction > 0.986 && fraction < 1.022 && rng() > 0.32) {
            continue;
          }
        }
        const sample = sampleAt(fraction);
        const x = sample.x + sample.nx * lateral;
        const z = sample.z + sample.nz * lateral;
        const y = groundedY(sector, fraction, sample, lateral, x, z);
        if (y < sample.y - 9 || y > sample.y + 34) continue;
        // Water and steep faces reject. Slope probes the grounded
        // surface laterally, so terrace treads pass and risers fail.
        if (heightAt && y < 1.1) continue;
        if (heightAt) {
          const step = 2.4;
          const yA = groundedY(sector, fraction, sample, lateral + step,
            x + sample.nx * step, z + sample.nz * step);
          const yB = groundedY(sector, fraction, sample, lateral - step,
            x - sample.nx * step, z - sample.nz * step);
          const maxSlope = spec.scale[1] < 0.6 ? 1.0 : 0.88;
          if (Math.abs(yA - yB) / (2 * step) > maxSlope) continue;
        }
        if (accepted.some(([ax, az]) =>
          (ax - x) * (ax - x) + (az - z) * (az - z) < minSpacing * minSpacing)) {
          continue;
        }
        accepted.push([x, z]);
        const v = 0.84 + rng() * 0.16;
        const dryRoll = rng();
        const dry = dryRoll < 0.08 ? 1 : dryRoll < 0.17 ? -1 : 0;
        placements.push({
          species: spec.species,
          x, y: y - 0.12, z,
          scale: spec.scale[0] + rng() * (spec.scale[1] - spec.scale[0]),
          rotationY: rng() * Math.PI * 2,
          // No variant: grouped() hashes variant per chunk and species
          // so one chunk draws one skeleton per species, not three.
          tint: [v * (1 + dry * 0.09), v, v * (1 - dry * 0.07)]
        });
        placed++;
      }
    }
  }

  // --- species geometry variants ---------------------------------------
  const lods: BranchLod[] = ["near", "mid", "far"];
  interface VariantGeo {
    bark: THREE.BufferGeometry;
    leaf: THREE.BufferGeometry;
    barkTris: number;
    leafTris: number;
    cards: number;
  }
  const variantGeos = new Map<string, VariantGeo>();
  // Only build geometry for species actually placed. Palm and
  // coffee variants cost build time and shader programs for zero
  // instances in the Japan world.
  const placedSpecies = new Set(placements.map((pl) => pl.species));
  const speciesList = (Object.keys(BUILDERS) as BranchSpecies[])
    .filter((species) => placedSpecies.has(species));
  for (const species of speciesList) {
    for (const lod of lods) {
      for (let variant = 0; variant < 3; variant++) {
        const built = BUILDERS[species](lod, seed, variant);
        variantGeos.set(`${species}:${lod}:${variant}`, {
          bark: toGeometry(built.bark),
          leaf: toGeometry(built.leaf),
          barkTris: triCount(built.bark),
          leafTris: triCount(built.leaf),
          cards: built.leaf.cards
        });
      }
    }
  }

  // --- chunked instancing ----------------------------------------------
  interface ChunkBucket {
    centerX: number;
    centerZ: number;
    meshes: Record<BranchLod, THREE.InstancedMesh[]>;
    triangles: Record<BranchLod, number>;
  }
  const buckets = new Map<string, ChunkBucket>();
  const bySpecies = {} as Record<BranchSpecies, BranchSpeciesStats>;
  for (const species of Object.keys(BUILDERS) as BranchSpecies[]) {
    bySpecies[species] = {
      instances: 0, trianglesNear: 0, trianglesMid: 0, trianglesFar: 0,
      cardsPerNearInstance: 0
    };
  }
  const cardTotals: Record<string, number> = {};

  // Group placements by chunk, species and variant first.
  interface GroupKey { chunk: string; species: BranchSpecies; variant: number }
  const grouped = new Map<string, { key: GroupKey; items: BranchPlacement[] }>();
  for (const placement of placements) {
    const cx = Math.floor(placement.x / chunkSize);
    const cz = Math.floor(placement.z / chunkSize);
    const chunk = `${cx},${cz}`;
    let chunkHash = 0;
    for (const ch of chunk + placement.species) {
      chunkHash = (chunkHash * 31 + ch.charCodeAt(0)) | 0;
    }
    const variant = placement.variant !== undefined
      ? ((placement.variant % 3) + 3) % 3
      : Math.abs(chunkHash) % 3;
    const id = `${chunk}:${placement.species}:${variant}`;
    let entry = grouped.get(id);
    if (!entry) {
      entry = { key: { chunk, species: placement.species, variant }, items: [] };
      grouped.set(id, entry);
    }
    entry.items.push({ ...placement, variant });
  }

  const matrix = new THREE.Matrix4();
  const quaternion = new THREE.Quaternion();
  const euler = new THREE.Euler();
  const scaleVec = new THREE.Vector3();
  const posVec = new THREE.Vector3();
  const color = new THREE.Color();
  let chunkMeshes = 0;

  for (const { key, items } of grouped.values()) {
    let bucket = buckets.get(key.chunk);
    if (!bucket) {
      const [cx, cz] = key.chunk.split(",").map(Number);
      bucket = {
        centerX: (cx + 0.5) * chunkSize,
        centerZ: (cz + 0.5) * chunkSize,
        meshes: { near: [], mid: [], far: [] },
        triangles: { near: 0, mid: 0, far: 0 }
      };
      buckets.set(key.chunk, bucket);
    }
    const stats = bySpecies[key.species];
    stats.instances += items.length;
    for (const lod of lods) {
      const geo = variantGeos.get(`${key.species}:${lod}:${key.variant}`)!;
      const tris = ((lod === "far" ? 0 : geo.barkTris) + geo.leafTris) * items.length;
      bucket.triangles[lod] += tris;
      if (lod === "near") {
        stats.trianglesNear += tris;
        cardTotals[key.species] = (cardTotals[key.species] ?? 0) + geo.cards * items.length;
      } else if (lod === "mid") {
        stats.trianglesMid += tris;
      } else {
        stats.trianglesFar += tris;
      }
      const parts: Array<{
        geometry: THREE.BufferGeometry;
        material: THREE.Material;
        part: string;
      }> = lod === "far"
        ? [{ geometry: geo.leaf, material: leafMaterial, part: "leaf" }]
        : [
          { geometry: geo.bark, material: barkMaterials[key.species], part: "bark" },
          { geometry: geo.leaf, material: leafMaterial, part: "leaf" }
        ];
      for (const part of parts) {
        const mesh = new THREE.InstancedMesh(part.geometry, part.material, items.length);
        mesh.name = `Branch-${key.species}-${key.variant}-${lod}-${part.part}-${key.chunk}`;
        items.forEach((placement, i) => {
          const s = placement.scale ?? 1;
          euler.set(0, placement.rotationY ?? 0, 0);
          quaternion.setFromEuler(euler);
          posVec.set(placement.x, placement.y, placement.z);
          scaleVec.set(s, s * (0.94 + ((i * 37) % 10) * 0.012), s);
          matrix.compose(posVec, quaternion, scaleVec);
          mesh.setMatrixAt(i, matrix);
          const tint = placement.tint ?? [1, 1, 1];
          color.setRGB(tint[0], tint[1], tint[2]);
          mesh.setColorAt(i, color);
        });
        mesh.instanceMatrix.needsUpdate = true;
        if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
        mesh.castShadow = castShadow && lod !== "far";
        mesh.receiveShadow = lod !== "far";
        if (part.part === "leaf") mesh.customDepthMaterial = leafDepthMaterial;
        mesh.computeBoundingSphere();
        mesh.visible = lod === "near";
        bucket.meshes[lod].push(mesh);
        group.add(mesh);
        chunkMeshes++;
      }
    }
  }
  for (const species of speciesList) {
    const stats = bySpecies[species];
    stats.cardsPerNearInstance = stats.instances > 0
      ? Math.round(((cardTotals[species] ?? 0) / stats.instances) * 10) / 10
      : 0;
  }

  const trianglesNear = speciesList.reduce((a, s) => a + bySpecies[s].trianglesNear, 0);
  const trianglesMid = speciesList.reduce((a, s) => a + bySpecies[s].trianglesMid, 0);
  const trianglesFar = speciesList.reduce((a, s) => a + bySpecies[s].trianglesFar, 0);

  const stats: BranchVegetationStats = {
    instances: placements.length,
    draws: chunkMeshes,
    chunkMeshes,
    chunks: buckets.size,
    triangles: trianglesNear,
    trianglesNear,
    trianglesMid,
    trianglesFar,
    trianglesAtCamera: trianglesNear,
    drawsAtCamera: Math.round(chunkMeshes / 3),
    cardInstancesNear: speciesList.reduce(
      (a, s) => a + (cardTotals[s] ?? 0), 0),
    bySpecies,
    quality,
    density,
    seed
  };

  // --- LOD switching with hysteresis ------------------------------------
  const chunkLod = new Map<string, BranchLod | "hidden">();
  const farHideDist = 430;
  const updateLod = (cameraPosition: THREE.Vector3): void => {
    let tris = 0;
    let draws = 0;
    for (const [chunk, bucket] of buckets) {
      // Nearest point of the chunk rect, not centre distance. The
      // old 96 m chunks with centre minus 18 put roadside trees in
      // the far impostor band while they filled the chase frame,
      // because the chunk centre sat 130 m away. Chunks are 56 m
      // now and the rect distance is honest: a tree beside the road
      // is near, whatever corner of its chunk the camera is in.
      const dx = Math.max(Math.abs(bucket.centerX - cameraPosition.x)
        - chunkSize / 2, 0);
      const dz = Math.max(Math.abs(bucket.centerZ - cameraPosition.z)
        - chunkSize / 2, 0);
      const dist = Math.hypot(dx, dz);
      const current = chunkLod.get(chunk) ?? "near";
      let next: BranchLod | "hidden";
      if (dist > farHideDist) next = "hidden";
      else if (current === "near") {
        next = dist > midDist * 1.08 ? "far" : dist > nearDist * 1.10 ? "mid" : "near";
      } else if (current === "mid") {
        next = dist < nearDist * 0.92 ? "near" : dist > midDist * 1.08 ? "far" : "mid";
      } else {
        next = dist < nearDist * 0.92 ? "near" : dist < midDist * 0.92 ? "mid" : "far";
      }
      if (next !== current || !chunkLod.has(chunk)) {
        chunkLod.set(chunk, next);
        for (const lod of lods) {
          for (const mesh of bucket.meshes[lod]) mesh.visible = lod === next;
        }
      }
      if (next !== "hidden") {
        tris += bucket.triangles[next];
        draws += bucket.meshes[next].length;
      }
    }
    stats.trianglesAtCamera = tris;
    stats.drawsAtCamera = draws;
  };

  group.group = group;
  group.stats = stats;
  group.windUniform = windUniform;
  group.windField = windField;
  group.updateWind = (elapsedSeconds: number) => {
    windField.update(elapsedSeconds);
  };
  group.updateLod = updateLod;
  group.update = (elapsedSeconds: number, cameraPosition?: THREE.Vector3) => {
    windField.update(elapsedSeconds);
    if (cameraPosition) updateLod(cameraPosition);
  };
  group.dispose = () => {
    for (const geo of variantGeos.values()) {
      geo.bark.dispose();
      geo.leaf.dispose();
    }
    leafMaterial.dispose();
    leafDepthMaterial.dispose();
    for (const mat of Object.values(barkMaterials)) mat.dispose();
    for (const texOwned of ownedTextures) texOwned.dispose();
    group.clear();
  };
  return group;
}
