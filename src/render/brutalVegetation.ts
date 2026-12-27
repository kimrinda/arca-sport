import * as THREE from "three";
import {
  ROAD_HALF_WIDTH,
  TRACK_LENGTH,
  sampleAtDistance,
  type TrackSample
} from "../sim/track.js";
import type { QualityName } from "../sim/quality.js";
import {
  WindField,
  applyWindSway,
  resolveWindField
} from "./windField.js";

/** Structural subset of the textures.ts SurfaceSet, kept local so this
 * module never pulls the texture builders into its import graph. */
export interface BrutalBarkTextureSet {
  map: THREE.Texture;
}

// Production vegetation layer v4 for the two hero corridors:
// coffee (fraction 0.375 to 0.4805) and garage/spawn (0.98 to 0.06).
//
// Original procedural geometry only. No external assets. Foliage mass is
// built from oriented leaf cluster alpha cards with real transparent sky
// holes, never solid lobe shells: the v3 icosphere shrub and canopy
// volumes read as lime faceted rocks in the hero frame and are gone.
// Card textures are original canvas painters in this file (four spray
// variants per atlas quadrant set, stems painted in, muted olive palette
// with no channel above 1). Grass field v5: the foreground is real
// blade clump geometry, never alpha cross cards. The v4 cross cards
// (2 planes, dense painted roots, straight bottom edge) plus the
// authored groundcover discs scaled 3 to 5 m wide in world.ts read as
// tall lime blades over rectangular mats with black sides in the
// coffee foreground. Blades carry dirt olive root to muted olive or
// straw tip vertex colour, so there is no alpha fringe, no card edge
// and no lime channel. The caller grassTexture slot (CC0 photographic
// grass alpha, docs/LICENSES.md grass_medium_01 and 02) is used only
// for sparse far cards past 13 m lateral, UV cropped to the sparse
// blade tops so its near solid base rows never form a mat. The flat
// leafTexture slot stays ignored: it is a dark canopy albedo.
//
// Everything is instanced and chunked by world XZ cell per kind, so
// frustum culling actually cuts submitted triangles away from the
// camera instead of one corridor spanning mesh per kind:
//
//   grass blade clumps plus far grass cards and dirt litter discs,
//   fern cross cards, frond understory, shrub leaf
//   clusters, coffee shrub rows, canopy leaf clusters over twig
//   skeletons, branch/trunk cylinders, hanging fringe cards, leaf
//   litter discs, fallen logs.
//
// Placement grammar is asymmetric on purpose. Coffee right is a terraced
// massif: contour coffee rows on the gate terrain treads, shrub infill,
// pine form canopy wall behind. Coffee left is a low forest slope:
// taller broadleaf crowns, fern and litter forest floor, logs, and
// farmhouse clearings kept open with framing trees at the edges instead
// of a solid wall across the sight line. Garage left is a village street
// edge with hedges and street crowns; garage right stays lower and
// wind pruned so the spawn view keeps its sky.
//
// Ground height: pass terrainHeight from world.ts as heightAt. Importing
// world.ts here would be circular, so height and track sampling arrive
// as callbacks, with track.ts defaults for sampling. When heightAt is
// present the module also mirrors the gateTerrain coffee profiles
// (terrace treads on the right, forest skin on the left) so planting
// sits on the overlay surface instead of the raw terrain under it.
// Set matchGateTerrain false if the overlay ever changes shape.
//
// Density is capped per quality inside this module, so a caller that
// passes an explicit High density and leaves Medium undefined can no
// longer make Medium cost more than High (the v3 Medium bug: 0.62
// default against 0.42 explicit High). Caps: low 0.16, medium 0.30,
// high 0.45, ultra 0.78. Alpha cards are cutout, not blended, so
// overdraw is bounded by card area times alpha coverage. Cards do not
// receive shadows, thin cards acne badly under a 4096 shadow map and
// the litter layer below them carries the contact shadow read.
//
// The return value is the THREE.Group itself, augmented with stats and
// a group self reference, so both add(buildBrutalVegetation(opts)) and
// the existing world.ts pattern of vegetation.group / vegetation.stats
// work without changes.

export interface BrutalVegetationTextures {
  /** Existing grass alpha card, for example sliceTextures.grass. */
  grass?: THREE.Texture;
  /** Existing shrub alpha card, used for fern tinting. */
  shrub?: THREE.Texture;
  /** Existing canopy leaf texture, used as speckle on solid volumes. */
  canopy?: THREE.Texture;
  /** Fern alpha card. Falls back to shrub, then a procedural painter. */
  fern?: THREE.Texture;
  /** Bark surface set or plain texture for branch and log cylinders. */
  bark?: THREE.Texture | BrutalBarkTextureSet;
  /** Leaf litter texture with soft alpha edge. Procedural if absent. */
  litter?: THREE.Texture;
}

export interface BrutalVegetationOptions {
  /** Terrain height probe, pass terrainHeight from world.ts. */
  heightAt?: (x: number, z: number) => number;
  /** Track sampler by lap fraction. Defaults to track.ts sampling. */
  sampleAt?: (fraction: number) => TrackSample;
  /** Track length in metres. Defaults to TRACK_LENGTH. */
  trackLength?: number;
  /** Quality tier name. Scales density, High is the budget reference. */
  quality?: QualityName | string;
  /** Density multiplier relative to High. Overrides quality scaling. */
  density?: number;
  /** Deterministic seed. Same seed and options, same forest. */
  seed?: number;
  /** Existing textures to reuse. Every entry is optional. */
  textures?: BrutalVegetationTextures;
  /** Flat texture slots matching the current world.ts call site. */
  grassTexture?: THREE.Texture | null;
  leafTexture?: THREE.Texture | null;
  /**
   * Shared wind clock uniform, pass the world wind uniform object so
   * this layer sways in phase with the existing vegetation. When
   * absent the group carries its own uniform, drive it with
   * group.updateWind(elapsedSeconds) or group.windUniform.value.
   */
  windUniform?: { value: number };
  /**
   * Shared scenery wind field. Preferred over windUniform: grass,
   * fern, frond, shrub, coffee, canopy, and fringe then bend under
   * the same gust fronts as branch crowns, sea ripple, and falling
   * leaves. When neither is passed the layer owns a field and the
   * caller must drive group.updateWind(elapsedSeconds) per frame,
   * otherwise the layer stands still.
   */
  windField?: WindField;
  /** Wind amplitude multiplier. 0 stills the layer. Default 1. */
  windStrength?: number;
  /** Anisotropy for procedural fallback textures. Default 4. */
  anisotropy?: number;
  /** Mirror gateTerrain coffee profiles for ground height. Default true. */
  matchGateTerrain?: boolean;
  /** Sector toggles. Density concentrates in enabled sectors. */
  sectors?: { coffee?: boolean; garage?: boolean };
}

export interface BrutalVegetationKindStats {
  instances: number;
  triangles: number;
  /** Spatial chunk meshes for this kind, each frustum culled. */
  chunks: number;
}

export interface BrutalVegetationGrassFieldStats {
  /** Blade clump instances, both variants. */
  clumpInstances: number;
  bladesPerClump: number;
  clumpTriangles: number;
  /** Sparse photographic alpha cards past 13 m lateral only. */
  farCardInstances: number;
  farCardTriangles: number;
  /** Dirt and leaf litter transition discs under clumps. */
  litterInstances: number;
  litterTriangles: number;
  totalTriangles: number;
  chunks: number;
  /** GPU bytes estimate for the far card texture, mips included.
   * Blade clumps have no texture at all. */
  textureBytesEstimate: number;
  /** Covered pixel proxy in square metres of alpha coverage, far
   * cards only. Blade geometry has no transparent overdraw. */
  cardCoverageAreaProxy: number;
}

export interface BrutalVegetationStats {
  instances: number;
  trianglesEstimate: number;
  /** Total chunk meshes. Visible draws are lower after frustum culling. */
  draws: number;
  chunkMeshes: number;
  grassInstances: number;
  grassField: BrutalVegetationGrassFieldStats;
  /** Own procedural texture GPU bytes estimate, mips included. */
  textureBytesEstimate: number;
  canopyInstances: number;
  byKind: Record<string, BrutalVegetationKindStats>;
  quality: string;
  density: number;
  seed: number;
}

export interface BrutalVegetationGroup extends THREE.Group {
  /** Self reference for call sites expecting a { group, stats } pair. */
  group: BrutalVegetationGroup;
  stats: BrutalVegetationStats;
  windUniform: { value: number };
  windField: WindField;
  updateWind: (elapsedSeconds: number) => void;
  /** Disposes geometry, materials and procedural textures owned here. */
  dispose: () => void;
}

// ---------------------------------------------------------------------------
// Small deterministic helpers, kept local so the module stays disjoint.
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

function hash2(x: number, y: number): number {
  const s = Math.sin(x * 127.1 + y * 311.7) * 43758.5453;
  return s - Math.floor(s);
}

function valueNoise2(x: number, y: number): number {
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

function fbm2(x: number, y: number, octaves = 3): number {
  let sum = 0;
  let amp = 0.55;
  let freq = 1;
  for (let i = 0; i < octaves; i++) {
    sum += amp * valueNoise2(x * freq, y * freq);
    freq *= 2.13;
    amp *= 0.5;
  }
  return sum / 1.07;
}

type RGB = [number, number, number];
const mixRgb = (a: RGB, b: RGB, t: number): RGB => [
  lerp(a[0], b[0], t),
  lerp(a[1], b[1], t),
  lerp(a[2], b[2], t)
];

// ---------------------------------------------------------------------------
// Geometry builders. Every geometry carries position, normal, color, uv.
// Card normals point up so cutout foliage lights like a volume with a
// baked root to tip gradient instead of flashing dark edge on.
// ---------------------------------------------------------------------------

interface PartArrays {
  pos: number[];
  nor: number[];
  col: number[];
  uv: number[];
  idx: number[];
}

function newParts(): PartArrays {
  return { pos: [], nor: [], col: [], uv: [], idx: [] };
}

function pushVert(
  p: PartArrays,
  x: number, y: number, z: number,
  nx: number, ny: number, nz: number,
  c: RGB, u: number, v: number
): number {
  p.pos.push(x, y, z);
  p.nor.push(nx, ny, nz);
  p.col.push(c[0], c[1], c[2]);
  p.uv.push(u, v);
  return p.pos.length / 3 - 1;
}

function partsToGeometry(p: PartArrays): THREE.BufferGeometry {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(p.pos, 3));
  geo.setAttribute("normal", new THREE.Float32BufferAttribute(p.nor, 3));
  geo.setAttribute("color", new THREE.Float32BufferAttribute(p.col, 3));
  geo.setAttribute("uv", new THREE.Float32BufferAttribute(p.uv, 2));
  geo.setIndex(p.idx);
  return geo;
}

/**
 * Crossed alpha cards, unit width and height, origin at the root.
 * The hang variant extends downward with root uv at the top, so a grass
 * texture reads as moss strands gripping the crown edge.
 */
function crossCardGeo(
  planes: number,
  topWidth: number,
  root: RGB,
  tip: RGB,
  hang = false,
  uvCrop?: [number, number]
): THREE.BufferGeometry {
  const vRoot = uvCrop ? uvCrop[0] : 0;
  const vTip = uvCrop ? uvCrop[1] : 1;
  const p = newParts();
  for (let i = 0; i < planes; i++) {
    const angle = (i / planes) * Math.PI;
    const dx = Math.cos(angle) * 0.5;
    const dz = Math.sin(angle) * 0.5;
    const shade = 0.9 + i * 0.07;
    const rootC: RGB = [root[0] * shade, root[1] * shade, root[2] * shade];
    const tipC: RGB = [tip[0] * shade, tip[1] * shade, tip[2] * shade];
    const tipY = hang ? -1 : 1;
    const a = pushVert(p, -dx, 0, -dz, 0, 1, 0, rootC, 0, vRoot);
    const b = pushVert(p, dx, 0, dz, 0, 1, 0, rootC, 1, vRoot);
    const c = pushVert(p, -dx * topWidth, tipY, -dz * topWidth, 0, 1, 0, tipC, 0, vTip);
    const d = pushVert(p, dx * topWidth, tipY, dz * topWidth, 0, 1, 0, tipC, 1, vTip);
    p.idx.push(a, b, c, b, d, c);
  }
  return partsToGeometry(p);
}

/**
 * Grass blade clump, unit footprint about 1.1 wide and 1 tall, origin
 * at the root plane. Five to seven irregular sub tufts with real gaps
 * between them, each blade one tapered triangle leaning outward, root
 * dirt olive to muted olive or straw tip. No alpha texture, so no
 * card rectangle, no black card side and no fringe at any distance.
 * A low skirt ring of outward leaning blades feathers the footprint
 * edge into the ground splat instead of ending at a ruled border.
 * One triangle per blade keeps the field affordable instanced: the
 * silhouette and colour gradient carry the read at chase distance,
 * and per instance rotation, nonuniform scale and biome tint break
 * repetition between the two variants.
 */
function grassClumpGeo(seed: number, bladeCount: number): THREE.BufferGeometry {
  const rng = mulberry(seed);
  const p = newParts();
  const tufts: Array<{ x: number; z: number; w: number }> = [
    { x: 0, z: 0, w: 1.25 }
  ];
  const ringTufts = 5 + Math.floor(rng() * 2);
  let angle = rng() * Math.PI * 2;
  for (let i = 0; i < ringTufts; i++) {
    angle += (Math.PI * 2 / ringTufts) * (0.55 + rng() * 0.9);
    const r = 0.26 + rng() * 0.24;
    tufts.push({
      x: Math.cos(angle) * r, z: Math.sin(angle) * r,
      w: 0.65 + rng() * 0.6
    });
  }
  const totalWeight = tufts.reduce((sum, t) => sum + t.w, 0);
  const pickTuft = (): { x: number; z: number; w: number } => {
    let roll = rng() * totalWeight;
    for (const t of tufts) {
      roll -= t.w;
      if (roll <= 0) return t;
    }
    return tufts[0];
  };
  for (let i = 0; i < bladeCount; i++) {
    const tuft = pickTuft();
    const skirt = rng() < 0.20;
    const bx = tuft.x + (rng() + rng() - 1) * 0.10;
    const bz = tuft.z + (rng() + rng() - 1) * 0.10;
    const outAngle = Math.atan2(bz, bx) + (rng() - 0.5) * 1.5;
    const leanAngle = skirt ? outAngle : rng() * Math.PI * 2;
    const height = skirt
      ? 0.30 + rng() * 0.24
      : 0.52 + Math.pow(rng(), 1.4) * 0.52;
    const lean = skirt ? 0.34 + rng() * 0.34 : 0.08 + rng() * 0.30;
    const width = 0.013 + rng() * 0.014;
    const sideAngle = rng() * Math.PI;
    const sx = Math.cos(sideAngle) * width;
    const sz = Math.sin(sideAngle) * width;
    const tipX = bx + Math.cos(leanAngle) * lean * height;
    const tipZ = bz + Math.sin(leanAngle) * lean * height;
    const tipY = height * (1 - lean * lean * 0.35);
    const dry = rng() < 0.24;
    const seedHead = rng() < 0.045;
    const tone = 0.82 + rng() * 0.38;
    const rootC: RGB = [
      0.052 * tone, 0.072 * tone, 0.034 * tone
    ];
    let tipC: RGB = dry
      ? [0.30 * tone, 0.28 * tone, 0.15 * tone]
      : [0.150 * tone, 0.225 * tone, 0.110 * tone];
    if (seedHead) tipC = [0.36 * tone, 0.31 * tone, 0.17 * tone];
    const nx = Math.cos(leanAngle) * 0.45;
    const nz = Math.sin(leanAngle) * 0.45;
    const a = pushVert(p, bx - sx, -0.02, bz - sz, nx, 0.89, nz, rootC, 0, 0);
    const b = pushVert(p, bx + sx, -0.02, bz + sz, nx, 0.89, nz, rootC, 1, 0);
    const c = pushVert(p, tipX, tipY, tipZ, nx, 0.89, nz, tipC, 0.5, 1);
    p.idx.push(a, b, c);
  }
  return partsToGeometry(p);
}

/** Solid frond understory: arcing tapered strips, no texture needed. */
function frondGeo(seed: number): THREE.BufferGeometry {
  const rng = mulberry(seed);
  const p = newParts();
  const fronds = 7;
  // Linear space greens, matched to the map multiplied card layers.
  const root: RGB = [0.05, 0.11, 0.045];
  const tip: RGB = [0.18, 0.30, 0.16];
  for (let i = 0; i < fronds; i++) {
    const az = (i / fronds) * Math.PI * 2 + rng() * 0.5;
    const dirX = Math.cos(az);
    const dirZ = Math.sin(az);
    const sideX = -dirZ;
    const sideZ = dirX;
    const reach = 0.82 + rng() * 0.3;
    const lift = 0.62 + rng() * 0.3;
    const rows: Array<[number, number, number, number]> = [
      // t, radius, height, half width
      [0, 0.05, 0.30, 0.085],
      [0.5, reach * 0.55, 0.30 + lift * 0.62, 0.11],
      [1, reach, 0.30 + lift * 0.30, 0.012]
    ];
    const verts: number[] = [];
    for (const [t, r, y, w] of rows) {
      const c = mixRgb(root, tip, t);
      const edge: RGB = [c[0] * 0.82, c[1] * 0.86, c[2] * 0.82];
      verts.push(pushVert(p,
        dirX * r + sideX * w, y, dirZ * r + sideZ * w,
        sideX * 0.4, 0.9, sideZ * 0.4, edge, 0, t));
      verts.push(pushVert(p,
        dirX * r - sideX * w, y, dirZ * r - sideZ * w,
        -sideX * 0.4, 0.9, -sideZ * 0.4, edge, 1, t));
    }
    for (let s = 0; s < 2; s++) {
      const a = verts[s * 2];
      const b = verts[s * 2 + 1];
      const c = verts[s * 2 + 2];
      const d = verts[s * 2 + 3];
      p.idx.push(a, b, c, b, d, c);
    }
  }
  // Central spear leaves so the crown center never reads hollow.
  for (let i = 0; i < 3; i++) {
    const az = rng() * Math.PI * 2;
    const dx = Math.cos(az) * 0.05;
    const dz = Math.sin(az) * 0.05;
    const c0 = mixRgb(root, tip, 0.35);
    const c1 = mixRgb(root, tip, 0.95);
    const a = pushVert(p, -dz, 0.3, dx, 0, 1, 0, c0, 0, 0);
    const b = pushVert(p, dz, 0.3, -dx, 0, 1, 0, c0, 1, 0);
    const c = pushVert(p, dx * 4, 1.05 + rng() * 0.25, dz * 4, 0, 1, 0, c1, 0.5, 1);
    p.idx.push(a, b, c);
  }
  return partsToGeometry(p);
}

interface LobeSpec {
  x: number; y: number; z: number;
  r: number;
  flat: number;
  /** Leaf cluster cards distributed over this lobe. */
  cards: number;
}

interface ClusterPalette {
  /** Interior shade, linear space, muted olive. */
  dark: RGB;
  /** Sunlit rim. Keep every channel at or below 1: no lime. */
  lit: RGB;
  /** Card size relative to lobe radius. */
  cardScale: number;
  /** Woody stems from the base point into each lobe, UV mapped to the
   * painted twig patch of the leaf atlas so stems read through holes. */
  stemsFrom?: [number, number, number];
  groundBase?: number;
  /** Berry octahedra on the lobe shell, UV pinned to the berry patch
   * painted in the coffee atlas corner. Coffee rows only. */
  berriesPerLobe?: number;
}

/**
 * Leaf cluster volume: oriented bent alpha cards distributed over
 * separated lobes, shell biased with a shaded inner layer, real sky
 * holes between cards and between lobes. This replaces the v3 noise
 * displaced icosphere shells, which read as faceted lime rocks in the
 * foreground and flat green mass in the canopy. Each card samples one
 * quadrant of the four variant leaf atlas, growth axis pointing out of
 * the lobe and up, uv v base 0 to tip 1 for the wind weight. Vertex
 * colour runs dark cool interior to muted warm rim. Card normals blend
 * lobe outward with up so the cluster shades as a volume.
 */
function leafClusterGeo(
  lobes: LobeSpec[],
  seed: number,
  palette: ClusterPalette
): THREE.BufferGeometry {
  const rng = mulberry(seed);
  const p = newParts();
  const up = new THREE.Vector3(0, 1, 0);
  for (const lobe of lobes) {
    if (palette.stemsFrom) {
      const base = new THREE.Vector3(...palette.stemsFrom);
      const tip = new THREE.Vector3(lobe.x, lobe.y, lobe.z);
      stemBetween(p, base, tip, 0.030, 0.010);
      for (let t = 0; t < 1; t++) {
        const az = rng() * Math.PI * 2;
        const twigTip = new THREE.Vector3(
          lobe.x + Math.cos(az) * lobe.r * 0.72,
          lobe.y + (rng() - 0.25) * lobe.r * 0.8,
          lobe.z + Math.sin(az) * lobe.r * 0.72);
        stemBetween(p, tip, twigTip, 0.009, 0.004);
      }
    }
    if (palette.berriesPerLobe) {
      for (let i = 0; i < palette.berriesPerLobe; i++) {
        let dx = rng() * 2 - 1;
        let dy = rng() * 2 - 1;
        let dz = rng() * 2 - 1;
        const len = Math.hypot(dx, dy, dz) || 1;
        dx /= len; dy /= len; dz /= len;
        if (dy < -0.2) dy = -0.2 + rng() * 0.4;
        const shell = 0.86 + rng() * 0.18;
        const cx = lobe.x + dx * lobe.r * shell;
        const cy = Math.max(
          lobe.y + dy * lobe.r * lobe.flat * shell, 0.16);
        const cz = lobe.z + dz * lobe.r * shell;
        const r = 0.026 + rng() * 0.016;
        const ripe = rng() < 0.68;
        const col: RGB = ripe ? [1.05, 0.95, 0.9] : [0.42, 0.78, 0.36];
        const top = pushVert(p, cx, cy + r * 1.15, cz, 0, 1, 0, col, 0.99, 0.01);
        const bottom = pushVert(p, cx, cy - r * 1.15, cz, 0, -1, 0, col, 0.99, 0.01);
        const ring: number[] = [];
        for (let k = 0; k < 3; k++) {
          const a = (k / 3) * Math.PI * 2 + rng() * 0.4;
          ring.push(pushVert(p,
            cx + Math.cos(a) * r, cy, cz + Math.sin(a) * r,
            Math.cos(a), 0.25, Math.sin(a), col, 0.99, 0.01));
        }
        for (let k = 0; k < 3; k++) {
          const j = (k + 1) % 3;
          p.idx.push(top, ring[k], ring[j]);
        }
        p.idx.push(bottom, ring[1], ring[0], bottom, ring[2], ring[1],
          bottom, ring[0], ring[2]);
      }
    }
    for (let i = 0; i < lobe.cards; i++) {
      // Random direction, underside thinned so stems and sky show below.
      let dx = rng() * 2 - 1;
      let dy = rng() * 2 - 1;
      let dz = rng() * 2 - 1;
      const len = Math.hypot(dx, dy, dz) || 1;
      dx /= len; dy /= len; dz /= len;
      if (dy < -0.45 && rng() < 0.65) dy = -0.45 + rng() * 0.3;
      const inner = rng() < 0.30;
      const shell = inner
        ? 0.30 + rng() * 0.34
        : 0.62 + 0.40 * Math.pow(rng(), 0.6);
      const cx = lobe.x + dx * lobe.r * shell;
      let cy = lobe.y + dy * lobe.r * lobe.flat * shell;
      const cz = lobe.z + dz * lobe.r * shell;
      if (palette.groundBase !== undefined) {
        cy = Math.max(cy, palette.groundBase + lobe.r * 0.34);
      }
      const size = lobe.r * palette.cardScale *
        (inner ? 0.82 : 1) * (0.78 + rng() * 0.5);
      // Growth axis out of the lobe and up, jittered. Card right is
      // perpendicular, normal completes the frame.
      const growth = new THREE.Vector3(
        dx * 0.75 + (rng() - 0.5) * 0.55,
        Math.abs(dy) * 0.35 + 0.72 + (rng() - 0.5) * 0.4,
        dz * 0.75 + (rng() - 0.5) * 0.55).normalize();
      const normalHint = new THREE.Vector3(dx, dy * 0.6 + 0.55, dz)
        .normalize();
      const right = new THREE.Vector3().crossVectors(growth, normalHint);
      if (right.lengthSq() < 1e-5) right.set(1, 0, 0);
      right.normalize();
      const normal = new THREE.Vector3().crossVectors(right, growth)
        .normalize();
      const shadeNormal = normal.clone().multiplyScalar(0.55)
        .addScaledVector(up, 0.65).normalize();
      const light = clamp(
        0.12 + 0.58 * shell + 0.30 * Math.max(0, dy) +
        (rng() - 0.5) * 0.22, 0, 1);
      let c = mixRgb(palette.dark, palette.lit, Math.pow(light, 1.25));
      const hue = (rng() - 0.5) * 0.07;
      c = [c[0] + hue, c[1], Math.max(0.02, c[2] - hue * 0.6)];
      const rootC: RGB = [c[0] * 0.70, c[1] * 0.73, c[2] * 0.70];
      // Atlas quadrant, inset so mips never bleed a neighbour variant.
      const quad = Math.floor(rng() * 4);
      const qu = (quad % 2) * 0.5;
      const qv = Math.floor(quad / 2) * 0.5;
      const flip = rng() < 0.5;
      const u0 = qu + (flip ? 0.472 : 0.028);
      const u1 = qu + (flip ? 0.028 : 0.472);
      const v0 = qv + 0.028;
      const v1 = qv + 0.472;
      // Tapered quad, tip pulled back along the normal and root row
      // narrower, so the silhouette breaks without a bent mid row.
      // Two triangles per card is the overdraw and triangle budget.
      const halfW = size * 0.5;
      const bend = size * (0.08 + rng() * 0.16);
      const tipC: RGB = [
        Math.min(1, c[0] * 1.10), Math.min(1, c[1] * 1.08), c[2]];
      const rows: Array<[number, number, number, RGB, number]> = [
        // along growth, half width factor, normal offset, colour, v
        [-0.42, 0.70, 0, rootC, v0],
        [0.58, 0.86, bend, tipC, v1]
      ];
      const verts: number[] = [];
      for (const [along, widthF, nOff, col, v] of rows) {
        const center = new THREE.Vector3(cx, cy, cz)
          .addScaledVector(growth, along * size)
          .addScaledVector(normal, nOff);
        for (const sideSign of [-1, 1]) {
          const pos = center.clone()
            .addScaledVector(right, sideSign * halfW * widthF);
          verts.push(pushVert(p, pos.x, pos.y, pos.z,
            shadeNormal.x, shadeNormal.y, shadeNormal.z,
            col, sideSign < 0 ? u0 : u1, v));
        }
      }
      p.idx.push(verts[0], verts[1], verts[2], verts[1], verts[3], verts[2]);
    }
  }
  return partsToGeometry(p);
}

/** Thin woody stem, UV pinned to the twig brown patch painted at the
 * leaf atlas corner, vertex colour near white so the patch carries it. */
function stemBetween(
  p: PartArrays,
  a: THREE.Vector3,
  b: THREE.Vector3,
  r0: number,
  r1: number
): void {
  const axis = new THREE.Vector3().subVectors(b, a).normalize();
  const helper = Math.abs(axis.y) > 0.9
    ? new THREE.Vector3(1, 0, 0) : new THREE.Vector3(0, 1, 0);
  const side = new THREE.Vector3().crossVectors(axis, helper).normalize();
  const upv = new THREE.Vector3().crossVectors(side, axis).normalize();
  const rings: number[][] = [];
  const ends: Array<[THREE.Vector3, number]> = [[a, r0], [b, r1]];
  for (const [center, radius] of ends) {
    const verts: number[] = [];
    for (let i = 0; i < 3; i++) {
      const ang = (i / 3) * Math.PI * 2 + 0.4;
      const nx = side.x * Math.cos(ang) + upv.x * Math.sin(ang);
      const ny = side.y * Math.cos(ang) + upv.y * Math.sin(ang);
      const nz = side.z * Math.cos(ang) + upv.z * Math.sin(ang);
      verts.push(pushVert(p,
        center.x + nx * radius, center.y + ny * radius,
        center.z + nz * radius,
        nx, ny, nz, [0.92, 0.88, 0.84], 0.99, 0.99));
    }
    rings.push(verts);
  }
  for (let i = 0; i < 3; i++) {
    const j = (i + 1) % 3;
    p.idx.push(rings[0][i], rings[1][i], rings[0][j]);
    p.idx.push(rings[0][j], rings[1][i], rings[1][j]);
  }
}

/** Tapered cylinder between two points with bark stripe vertex color. */
function cylinderBetween(
  p: PartArrays,
  a: THREE.Vector3,
  b: THREE.Vector3,
  r0: number,
  r1: number,
  radial: number,
  seed: number,
  mossTop = false
): void {
  const axis = new THREE.Vector3().subVectors(b, a);
  const len = Math.max(0.0001, axis.length());
  axis.divideScalar(len);
  const helper = Math.abs(axis.y) > 0.9
    ? new THREE.Vector3(1, 0, 0)
    : new THREE.Vector3(0, 1, 0);
  const side = new THREE.Vector3().crossVectors(axis, helper).normalize();
  const up = new THREE.Vector3().crossVectors(side, axis).normalize();
  const rings: number[][] = [];
  const ringCount = 1;
  for (let ring = 0; ring <= ringCount; ring++) {
    const t = ring / ringCount;
    const center = new THREE.Vector3().lerpVectors(a, b, t);
    const radius = lerp(r0, r1, t) * (1 + (valueNoise2(seed + t * 3, seed) - 0.5) * 0.16);
    const verts: number[] = [];
    for (let i = 0; i < radial; i++) {
      const ang = (i / radial) * Math.PI * 2;
      const nx = side.x * Math.cos(ang) + up.x * Math.sin(ang);
      const ny = side.y * Math.cos(ang) + up.y * Math.sin(ang);
      const nz = side.z * Math.cos(ang) + up.z * Math.sin(ang);
      const stripe = 0.72 + hash2(i * 3.7, seed) * 0.5;
      let c: RGB = [0.30 * stripe, 0.23 * stripe, 0.16 * stripe];
      if (mossTop && ny > 0.35) {
        c = mixRgb(c, [0.10, 0.22, 0.09], (ny - 0.35) * 1.1);
      }
      verts.push(pushVert(p,
        center.x + nx * radius, center.y + ny * radius, center.z + nz * radius,
        nx, ny, nz, c, i / radial, t * len * 0.35));
    }
    rings.push(verts);
  }
  for (let ring = 0; ring < ringCount; ring++) {
    for (let i = 0; i < radial; i++) {
      const j = (i + 1) % radial;
      const a0 = rings[ring][i];
      const b0 = rings[ring][j];
      const c0 = rings[ring + 1][i];
      const d0 = rings[ring + 1][j];
      p.idx.push(a0, c0, b0, b0, c0, d0);
    }
  }
}

/**
 * Trunk plus four branches at real scale, about 7 m tall, leaning so
 * crowns can overhang the verge while trunks stay behind the rail.
 * Instance scale stays near uniform so branch spread survives.
 */
function branchGeo(seed: number): THREE.BufferGeometry {
  const rng = mulberry(seed);
  const p = newParts();
  const trunkPoints = [
    new THREE.Vector3(0, -0.25, 0),
    new THREE.Vector3(0.10, 2.3, 0.04),
    new THREE.Vector3(0.42, 4.7, -0.03),
    new THREE.Vector3(0.88, 7.0, 0.06)
  ];
  const trunkRadii = [0.34, 0.24, 0.16, 0.09];
  for (let i = 0; i < trunkPoints.length - 1; i++) {
    cylinderBetween(p, trunkPoints[i], trunkPoints[i + 1],
      trunkRadii[i], trunkRadii[i + 1], 6, seed + i * 3.1);
  }
  // Root flare stubs so the base reads anchored on banks.
  for (let i = 0; i < 3; i++) {
    const az = rng() * Math.PI * 2;
    cylinderBetween(p,
      new THREE.Vector3(0, 0.42, 0),
      new THREE.Vector3(Math.cos(az) * 0.62, -0.22, Math.sin(az) * 0.62),
      0.13, 0.05, 4, seed + 40 + i);
  }
  const branchStarts = [0.55, 0.68, 0.80, 0.90];
  branchStarts.forEach((t, i) => {
    const start = new THREE.Vector3().lerpVectors(
      trunkPoints[1], trunkPoints[3], (t - 0.33) / 0.67);
    const az = i * 1.72 + rng() * 0.9;
    const reach = 2.5 - i * 0.38 + rng() * 0.5;
    const end = new THREE.Vector3(
      start.x + Math.cos(az) * reach * 0.78,
      start.y + reach * (0.52 + rng() * 0.22),
      start.z + Math.sin(az) * reach * 0.78
    );
    cylinderBetween(p, start, end, 0.11 - i * 0.016, 0.028, 5, seed + 80 + i * 7);
    // Twig spray off each branch end, reaching into the crown lobes so
    // branch structure reads through the leaf card sky holes instead of
    // a green mass floating over four bare limbs.
    for (let twig = 0; twig < 2; twig++) {
      const twigAz = az + (rng() - 0.5) * 1.5;
      const twigReach = 1.05 + rng() * 0.85;
      const mid = new THREE.Vector3(
        end.x + Math.cos(twigAz) * twigReach * 0.55,
        end.y + twigReach * (0.30 + rng() * 0.25),
        end.z + Math.sin(twigAz) * twigReach * 0.55);
      const tip = new THREE.Vector3(
        end.x + Math.cos(twigAz) * twigReach,
        end.y + twigReach * (0.48 + rng() * 0.34),
        end.z + Math.sin(twigAz) * twigReach);
      cylinderBetween(p, end, mid, 0.026, 0.015, 3, seed + 200 + i * 13 + twig);
      cylinderBetween(p, mid, tip, 0.015, 0.006, 3, seed + 300 + i * 13 + twig);
    }
  });
  // Two low side limbs so the silhouette forks below the crown too.
  for (let i = 0; i < 2; i++) {
    const az = rng() * Math.PI * 2;
    const start = new THREE.Vector3(0.16, 3.1 + i * 0.7, 0.02);
    const end = new THREE.Vector3(
      start.x + Math.cos(az) * (1.5 + rng() * 0.6),
      start.y + 0.85 + rng() * 0.5,
      start.z + Math.sin(az) * (1.5 + rng() * 0.6));
    cylinderBetween(p, start, end, 0.085, 0.024, 5, seed + 420 + i * 7);
  }
  return partsToGeometry(p);
}

/** Fallen log: unit length along X, radius 0.5, mossy top, pale caps. */
function logGeo(seed: number): THREE.BufferGeometry {
  const p = newParts();
  const radial = 8;
  const ringX = [-0.5, -0.26, 0, 0.26, 0.5];
  const ringR = [0.40, 0.49, 0.52, 0.47, 0.37];
  const rings: number[][] = [];
  ringX.forEach((x, ring) => {
    const verts: number[] = [];
    const bendY = Math.sin((x + 0.5) * Math.PI) * 0.05;
    for (let i = 0; i < radial; i++) {
      const ang = (i / radial) * Math.PI * 2;
      const ny = Math.cos(ang);
      const nz = Math.sin(ang);
      const wobble = 1 + (valueNoise2(seed + ring * 2.2, i * 1.7) - 0.5) * 0.14;
      const stripe = 0.68 + hash2(i * 2.9, seed) * 0.55;
      let c: RGB = [0.32 * stripe, 0.25 * stripe, 0.17 * stripe];
      if (ny > 0.3) c = mixRgb(c, [0.11, 0.24, 0.10], (ny - 0.3) * 1.05);
      verts.push(pushVert(p, x, bendY + ny * ringR[ring] * wobble, nz * ringR[ring] * wobble,
        0, ny, nz, c, (x + 0.5) * 2.2, i / radial));
    }
    rings.push(verts);
  });
  for (let ring = 0; ring < rings.length - 1; ring++) {
    for (let i = 0; i < radial; i++) {
      const j = (i + 1) % radial;
      p.idx.push(rings[ring][i], rings[ring + 1][i], rings[ring][j]);
      p.idx.push(rings[ring][j], rings[ring + 1][i], rings[ring + 1][j]);
    }
  }
  // End caps with pale cut wood color.
  const capColor: RGB = [0.52, 0.42, 0.30];
  const leftCenter = pushVert(p, -0.505, 0, 0, -1, 0, 0, capColor, 0.5, 0.5);
  const rightCenter = pushVert(p, 0.505, 0, 0, 1, 0, 0, capColor, 0.5, 0.5);
  for (let i = 0; i < radial; i++) {
    const j = (i + 1) % radial;
    p.idx.push(leftCenter, rings[0][j], rings[0][i]);
    p.idx.push(rightCenter, rings[rings.length - 1][i], rings[rings.length - 1][j]);
  }
  return partsToGeometry(p);
}

/** Irregular leaf litter disc, radius 0.5, damp center, dry rim. */
function litterGeo(seed: number): THREE.BufferGeometry {
  const rng = mulberry(seed);
  const p = newParts();
  const rim = 9;
  // Near white tints: the speckle map carries the leaf color.
  const center = pushVert(p, 0, 0.012, 0, 0, 1, 0, [0.60, 0.54, 0.46], 0.5, 0.5);
  const verts: number[] = [];
  for (let i = 0; i < rim; i++) {
    const ang = (i / rim) * Math.PI * 2;
    const r = 0.5 * (0.78 + rng() * 0.34);
    const x = Math.cos(ang) * r;
    const z = Math.sin(ang) * r;
    const dry = rng();
    const c = mixRgb([0.88, 0.80, 0.66], [1.16, 1.02, 0.80], dry);
    verts.push(pushVert(p, x, 0, z, 0, 1, 0, c, 0.5 + x, 0.5 + z));
  }
  for (let i = 0; i < rim; i++) {
    p.idx.push(center, verts[(i + 1) % rim], verts[i]);
  }
  return partsToGeometry(p);
}

// ---------------------------------------------------------------------------
// Procedural fallback textures, original painters, browser only. When the
// caller passes existing slice textures these never run.
// ---------------------------------------------------------------------------

function canvasTexture(
  size: number,
  paint: (ctx: CanvasRenderingContext2D, rng: () => number) => void,
  seed: number,
  anisotropy: number,
  repeat = false
): THREE.Texture | undefined {
  if (typeof document === "undefined") return undefined;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");
  if (!ctx) return undefined;
  paint(ctx, mulberry(seed));
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = anisotropy;
  texture.wrapS = repeat ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
  texture.wrapT = repeat ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
  return texture;
}

function paintGrass(ctx: CanvasRenderingContext2D, rng: () => number): void {
  // Sparse original fallback for the far grass cards only, used when
  // the caller passes no photographic CC0 grass alpha. The geometry
  // UV crops to v 0.42 to 1, so roots painted here stay below ground
  // and only separated blade tops show. Muted olive and straw, green
  // never more than about 1.5 times red: no lime.
  const size = 256;
  ctx.clearRect(0, 0, size, size);
  for (let i = 0; i < 340; i++) {
    const rootX = size * (0.04 + rng() * 0.92);
    const height = size * (0.55 + rng() * 0.44);
    const lean = (rootX - size / 2) * 0.30 + (rng() - 0.5) * 54;
    const width = 1.1 + rng() * 1.5;
    const dry = rng() < 0.26;
    const lit = rng();
    const r = Math.round(dry ? 112 + lit * 30 : 62 + lit * 34);
    const g = Math.round(dry ? 104 + lit * 26 : 88 + lit * 34);
    const b = Math.round(dry ? 62 + lit * 20 : 44 + lit * 22);
    ctx.fillStyle = `rgb(${r},${g},${b})`;
    ctx.beginPath();
    ctx.moveTo(rootX - width, size);
    ctx.quadraticCurveTo(rootX - width * 0.4 + lean * 0.4, size - height * 0.6,
      rootX + lean, size - height);
    ctx.quadraticCurveTo(rootX + width * 0.4 + lean * 0.4, size - height * 0.6,
      rootX + width, size);
    ctx.closePath();
    ctx.fill();
  }
}

function paintFern(ctx: CanvasRenderingContext2D, rng: () => number): void {
  const size = 256;
  ctx.clearRect(0, 0, size, size);
  for (let frond = 0; frond < 11; frond++) {
    const spread = (frond / 10 - 0.5) * 2;
    const tipX = size / 2 + spread * size * 0.46;
    const tipY = size * (0.30 + Math.abs(spread) * 0.34) + rng() * 18;
    const midX = size / 2 + spread * size * 0.20;
    const midY = size * 0.52;
    for (let s = 0; s <= 22; s++) {
      const t = s / 22;
      const x = (1 - t) * (1 - t) * (size / 2) + 2 * (1 - t) * t * midX + t * t * tipX;
      const y = (1 - t) * (1 - t) * size + 2 * (1 - t) * t * midY + t * t * tipY;
      const leafLen = (1 - t * 0.78) * size * 0.13;
      const lit = 0.3 + t * 0.55 + rng() * 0.15;
      const r = Math.round(40 + lit * 38);
      const g = Math.round(68 + lit * 48);
      const b = Math.round(36 + lit * 26);
      ctx.strokeStyle = `rgb(${r},${g},${b})`;
      ctx.lineWidth = 3.4 - t * 1.8;
      for (const dir of [-1, 1]) {
        ctx.beginPath();
        ctx.moveTo(x, y);
        ctx.quadraticCurveTo(
          x + dir * leafLen * 0.55, y - leafLen * 0.34,
          x + dir * leafLen, y - leafLen * 0.10 + t * 10
        );
        ctx.stroke();
      }
    }
  }
}

/**
 * Four variant leaf spray atlas, transparent background, real sky holes.
 * Each quadrant fans branchlet stems from its base and hangs pointed
 * leaves along them, dark interior first, muted lit leaves last. The
 * coffee variant is darker and glossier with sparse red berries. A twig
 * brown patch sits in the top right corner for stem geometry UVs.
 * Palette rule: olive, warm, no lime. Green never runs more than about
 * 1.45 times red in the lit leaves.
 */
function paintLeafAtlas(coffee: boolean) {
  return (ctx: CanvasRenderingContext2D, rng: () => number): void => {
    const size = 512;
    const quad = size / 2;
    ctx.clearRect(0, 0, size, size);
    const deep: Array<[number, number, number]> = coffee
      ? [[36, 60, 38], [44, 72, 42]]
      : [[50, 72, 40], [58, 82, 44]];
    const mid: Array<[number, number, number]> = coffee
      ? [[52, 86, 48], [62, 98, 54]]
      : [[72, 100, 52], [82, 110, 58]];
    const lit: Array<[number, number, number]> = coffee
      ? [[80, 114, 62], [94, 126, 68]]
      : [[102, 130, 68], [118, 140, 76], [128, 142, 82]];
    const pick = (arr: Array<[number, number, number]>) =>
      arr[Math.floor(rng() * arr.length)];
    for (let q = 0; q < 4; q++) {
      const ox = (q % 2) * quad;
      const oy = Math.floor(q / 2) * quad;
      ctx.save();
      ctx.beginPath();
      ctx.rect(ox + 7, oy + 7, quad - 14, quad - 14);
      ctx.clip();
      ctx.translate(ox, oy);
      // Branchlet stems fanning from the base.
      const stems: Array<{ x: number; y: number; ang: number; len: number }> = [];
      const stemCount = 10;
      for (let i = 0; i < stemCount; i++) {
        const frac = i / (stemCount - 1) - 0.5;
        const ang = frac * 1.7 + (rng() - 0.5) * 0.22;
        const len = quad * (0.86 - Math.abs(frac) * 0.34) * (0.9 + rng() * 0.18);
        stems.push({ x: quad / 2, y: quad * 0.97, ang, len });
        ctx.strokeStyle = coffee ? "rgb(74,58,42)" : "rgb(88,68,48)";
        ctx.lineWidth = 3.2;
        ctx.beginPath();
        ctx.moveTo(quad / 2, quad * 0.97);
        ctx.quadraticCurveTo(
          quad / 2 + Math.sin(ang) * len * 0.5,
          quad * 0.97 - Math.cos(ang) * len * 0.55,
          quad / 2 + Math.sin(ang) * len,
          quad * 0.97 - Math.cos(ang) * len);
        ctx.stroke();
      }
      // Leaves dark to lit, seated along stems with scatter jitter so
      // coverage lands near half the card and holes stay open.
      const layers: Array<[Array<[number, number, number]>, number]> = [
        [deep, 240], [mid, 260], [lit, 190]
      ];
      for (const [palette, count] of layers) {
        for (let i = 0; i < count; i++) {
          const stem = stems[Math.floor(rng() * stems.length)];
          const t = Math.pow(rng(), 0.8);
          const spread = (rng() - 0.5) * quad * (0.10 + t * 0.30);
          const x = stem.x + Math.sin(stem.ang) * stem.len * t +
            Math.cos(stem.ang) * spread;
          const y = stem.y - Math.cos(stem.ang) * stem.len * t +
            Math.sin(stem.ang) * spread;
          const leafLen = (coffee ? 15 : 13) + rng() * 13;
          const leafWid = leafLen * (0.36 + rng() * 0.14);
          const ang = stem.ang + (rng() - 0.5) * 1.9;
          const col = pick(palette);
          const jitter = 0.86 + rng() * 0.28;
          ctx.fillStyle = `rgb(${Math.round(col[0] * jitter)},` +
            `${Math.round(col[1] * jitter)},${Math.round(col[2] * jitter)})`;
          ctx.save();
          ctx.translate(x, y);
          ctx.rotate(ang);
          ctx.beginPath();
          ctx.moveTo(0, -leafLen / 2);
          ctx.quadraticCurveTo(leafWid / 2, -leafLen * 0.12, 0, leafLen / 2);
          ctx.quadraticCurveTo(-leafWid / 2, -leafLen * 0.12, 0, -leafLen / 2);
          ctx.fill();
          ctx.strokeStyle = "rgba(30,44,26,0.35)";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(0, -leafLen / 2);
          ctx.lineTo(0, leafLen / 2);
          ctx.stroke();
          ctx.restore();
        }
      }
      if (coffee) {
        for (let i = 0; i < 30; i++) {
          const stem = stems[Math.floor(rng() * stems.length)];
          const t = 0.35 + rng() * 0.6;
          const x = stem.x + Math.sin(stem.ang) * stem.len * t +
            (rng() - 0.5) * 34;
          const y = stem.y - Math.cos(stem.ang) * stem.len * t +
            (rng() - 0.5) * 34;
          ctx.fillStyle = rng() < 0.3 ? "rgb(96,120,52)" : "rgb(158,54,44)";
          ctx.beginPath();
          ctx.arc(x, y, 2.4 + rng() * 1.8, 0, Math.PI * 2);
          ctx.fill();
        }
      }
      ctx.restore();
    }
    if (coffee) {
      // Berry patch for berry octahedra UVs, canvas bottom right maps
      // to uv near (1, 0), outside every card quadrant inset.
      ctx.fillStyle = "rgb(146,48,40)";
      ctx.fillRect(size - 16, size - 16, 16, 16);
      ctx.fillStyle = "rgb(178,70,52)";
      ctx.fillRect(size - 13, size - 13, 6, 5);
    }
    // Twig patch for stem UVs, canvas top right maps to uv near (1, 1).
    ctx.fillStyle = "rgb(94,72,50)";
    ctx.fillRect(size - 16, 0, 16, 16);
    ctx.fillStyle = "rgb(74,56,40)";
    ctx.fillRect(size - 16, 5, 16, 2);
    ctx.fillRect(size - 16, 11, 16, 2);
  };
}

function paintLitter(ctx: CanvasRenderingContext2D, rng: () => number): void {
  const size = 128;
  ctx.clearRect(0, 0, size, size);
  for (let i = 0; i < 900; i++) {
    const ang = rng() * Math.PI * 2;
    const dist = Math.sqrt(rng()) * size * 0.5;
    const x = size / 2 + Math.cos(ang) * dist;
    const y = size / 2 + Math.sin(ang) * dist;
    const alpha = clamp(1.15 - dist / (size * 0.5), 0, 1);
    const pick = rng();
    const base = pick < 0.45 ? [104, 80, 46] : pick < 0.75 ? [82, 66, 38] : [76, 88, 44];
    const jitter = 0.8 + rng() * 0.45;
    ctx.fillStyle = `rgba(${Math.round(base[0] * jitter)},${Math.round(base[1] * jitter)},${Math.round(base[2] * jitter)},${alpha.toFixed(3)})`;
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(rng() * Math.PI);
    ctx.beginPath();
    ctx.ellipse(0, 0, 3 + rng() * 6, 2 + rng() * 3.4, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }
}

// ---------------------------------------------------------------------------
// Sector grammar data.
// ---------------------------------------------------------------------------

type SectorName = "coffee" | "garage";

const SECTORS: Record<SectorName, { start: number; end: number }> = {
  coffee: { start: 0.375, end: 0.4805 },
  garage: { start: 0.98, end: 1.06 }
};

interface Clearing {
  sector: SectorName;
  fraction: number;
  lateral: number;
  along: number;
  lat: number;
}

// Building pads mirrored from world.ts authored placement so crowns frame
// the farmhouses and village houses instead of growing through them.
const CLEARINGS: Clearing[] = [
  { sector: "coffee", fraction: 0.388, lateral: 23, along: 15, lat: 10 },
  { sector: "coffee", fraction: 0.398, lateral: -22, along: 16, lat: 11 },
  { sector: "coffee", fraction: 0.414, lateral: 21, along: 15, lat: 10 },
  { sector: "coffee", fraction: 0.436, lateral: -27, along: 15, lat: 10 },
  { sector: "coffee", fraction: 0.445, lateral: -21, along: 30, lat: 13 },
  { sector: "coffee", fraction: 0.449, lateral: -20.5, along: 16, lat: 11 },
  { sector: "coffee", fraction: 0.450, lateral: 24, along: 14, lat: 10 },
  { sector: "coffee", fraction: 0.462, lateral: 20, along: 15, lat: 10 },
  { sector: "coffee", fraction: 0.464, lateral: -24, along: 15, lat: 10 },
  { sector: "coffee", fraction: 0.476, lateral: 23, along: 14, lat: 10 },
  { sector: "garage", fraction: 0.968, lateral: -39, along: 15, lat: 11 },
  { sector: "garage", fraction: 0.988, lateral: -44, along: 16, lat: 12 },
  { sector: "garage", fraction: 1.008, lateral: -38, along: 15, lat: 11 },
  { sector: "garage", fraction: 1.030, lateral: -43, along: 16, lat: 12 },
  { sector: "garage", fraction: 0.982, lateral: -24, along: 10, lat: 8 },
  { sector: "garage", fraction: 1.020, lateral: -25, along: 10, lat: 8 },
  { sector: "garage", fraction: 1.042, lateral: -22, along: 10, lat: 8 }
];

// gateTerrain coffee terrace profile columns: distance, height fraction
// of the probed wall height. Tread centers land near 13.7, 17.4, 21.5,
// 25.8, 30.0 and 33.7 metres, coffee rows plant on those treads.
const TERRACE_PROFILE: Array<[number, number]> = [
  [10.0, -0.012], [11.7, 0.028], [12.5, 0.06], [13.7, 0.125],
  [15.3, 0.165], [16.0, 0.185], [17.4, 0.24], [19.2, 0.285],
  [19.9, 0.305], [21.5, 0.355], [23.4, 0.395], [24.1, 0.415],
  [25.8, 0.465], [27.7, 0.51], [28.4, 0.53], [30.0, 0.58],
  [31.9, 0.62], [33.7, 0.68], [36.8, 0.74]
];

// gateTerrain coffee forest skin, left side: distance, height relative
// to the road sample.
const FOREST_PROFILE: Array<[number, number]> = [
  [9.8, -0.35], [12.5, 0.05], [16, 0.65], [21, 1.5], [27, 2.7],
  [35, 4.5], [46, 7.1], [60, 10.6], [79, 15.2]
];

function profileAt(profile: Array<[number, number]>, d: number): number {
  if (d <= profile[0][0]) return profile[0][1];
  for (let i = 0; i < profile.length - 1; i++) {
    const [d0, v0] = profile[i];
    const [d1, v1] = profile[i + 1];
    if (d <= d1) return lerp(v0, v1, smoothstep(d0, d1, d));
  }
  return profile[profile.length - 1][1];
}

// ---------------------------------------------------------------------------
// Placement records.
// ---------------------------------------------------------------------------

interface Placement {
  matrix: THREE.Matrix4;
  tint: THREE.Color;
}

const _euler = new THREE.Euler();
const _quat = new THREE.Quaternion();
const _pos = new THREE.Vector3();
const _scale = new THREE.Vector3();

function makePlacement(
  x: number, y: number, z: number,
  rotY: number, sx: number, sy: number, sz: number,
  tint: THREE.Color,
  tiltX = 0, tiltZ = 0
): Placement {
  _euler.set(tiltX, rotY, tiltZ, "YXZ");
  _quat.setFromEuler(_euler);
  _pos.set(x, y, z);
  _scale.set(sx, sy, sz);
  return { matrix: new THREE.Matrix4().compose(_pos, _quat, _scale), tint };
}

interface Candidate {
  sector: SectorName;
  fraction: number;
  lateral: number;
  sample: TrackSample;
  x: number;
  z: number;
  y: number;
}

// ---------------------------------------------------------------------------
// Main builder.
// ---------------------------------------------------------------------------

// Hard caps per quality. Density targets below are authored at cap 1
// reference counts, so effective instances scale by these numbers. The
// cap wins over a caller density whenever quality is named: Medium must
// drop materially below High in instances, triangles and overdraw.
const QUALITY_DENSITY_CAP: Record<string, number> = {
  low: 0.16,
  medium: 0.30,
  high: 0.45,
  ultra: 0.78
};

export function buildBrutalVegetation(
  options: BrutalVegetationOptions = {}
): BrutalVegetationGroup {
  const seed = options.seed ?? 20261226;
  const quality = String(options.quality ?? "high").toLowerCase();
  const densityCap = QUALITY_DENSITY_CAP[quality] ?? 0.45;
  const density = clamp(
    options.quality !== undefined
      ? Math.min(options.density ?? densityCap, densityCap)
      : (options.density ?? densityCap),
    0.03, 1.2);
  const trackLength = options.trackLength ?? TRACK_LENGTH;
  const windField = resolveWindField(options);
  const windUniform = windField.uniforms.uWindTime;
  const windStrength = options.windStrength ?? 1;
  const anisotropy = options.anisotropy ?? 4;
  const matchGate = options.matchGateTerrain ?? true;
  const enabled: Record<SectorName, boolean> = {
    coffee: options.sectors?.coffee ?? true,
    garage: options.sectors?.garage ?? true
  };
  const sampleAt = options.sampleAt ??
    ((fraction: number) => sampleAtDistance(fraction * trackLength));
  const heightAt = options.heightAt;

  // --- ground height -------------------------------------------------------
  const topRelCache = new Map<number, number>();
  const coffeeFade = (fraction: number): number =>
    smoothstep(0.368, 0.384, fraction) * smoothstep(0.487, 0.473, fraction);

  const fallbackGround = (
    sector: SectorName, sample: TrackSample, lateral: number
  ): number => {
    const d = Math.abs(lateral);
    if (sector === "coffee" && lateral > 9.8) {
      return sample.y - 0.3 + profileAt(TERRACE_PROFILE, d) * 14;
    }
    if (sector === "coffee" && lateral < -9.8) {
      return sample.y + profileAt(FOREST_PROFILE, d);
    }
    if (sector === "garage") {
      return sample.y - 0.25 + (lateral < 0
        ? Math.max(0, d - 12) * 0.07
        : -Math.max(0, d - 14) * 0.05);
    }
    return sample.y - 0.25;
  };

  const groundY = (
    sector: SectorName,
    fraction: number,
    sample: TrackSample,
    lateral: number,
    x: number,
    z: number
  ): number => {
    if (!heightAt) return fallbackGround(sector, sample, lateral);
    const base = heightAt(x, z);
    if (!matchGate || sector !== "coffee") return base;
    const d = Math.abs(lateral);
    if (lateral > 9.8 && lateral < 37) {
      // Terrace overlay surface on the right wall.
      const bucket = Math.round(fraction * 900);
      let topRel = topRelCache.get(bucket);
      if (topRel === undefined) {
        const probeX = sample.x + sample.nx * 38;
        const probeZ = sample.z + sample.nz * 38;
        topRel = clamp(heightAt(probeX, probeZ) - sample.y, 0, 17);
        topRelCache.set(bucket, topRel);
      }
      const scale = coffeeFade(fraction) * smoothstep(5, 11, topRel);
      if (scale <= 0.01) return base;
      const profileY = sample.y - 0.3 + profileAt(TERRACE_PROFILE, d) * topRel;
      let y = lerp(base + 0.09, profileY, scale);
      if (d <= 12.5) y = Math.max(y, base - 0.09);
      return y;
    }
    if (lateral < -9.8 && lateral > -60) {
      // Forest skin on the left slope, farmhouse pads flattened.
      let rel = profileAt(FOREST_PROFILE, d);
      const pads: Array<[number, number]> = [[0.398, 1.0], [0.445, 1.1], [0.464, 1.7]];
      for (const [padFraction, padRel] of pads) {
        const along = (fraction - padFraction) * trackLength;
        const w = Math.exp(-((along / 30) ** 2)) *
          smoothstep(40, 27, d) * smoothstep(9, 14, d);
        if (w > 0.01) rel = lerp(rel, padRel + (d - 21) * 0.05, w * 0.86);
      }
      const fade = coffeeFade(fraction);
      return Math.max(lerp(base + 0.09, sample.y + rel, fade), base + 0.05);
    }
    return base;
  };

  /** Lateral ground gradient, enough to reject riser faces and banks. */
  const lateralSlope = (c: Candidate): number => {
    const step = 1.3;
    const yA = groundY(c.sector, c.fraction, c.sample, c.lateral + step,
      c.x + c.sample.nx * step, c.z + c.sample.nz * step);
    const yB = groundY(c.sector, c.fraction, c.sample, c.lateral - step,
      c.x - c.sample.nx * step, c.z - c.sample.nz * step);
    return Math.abs(yA - yB) / (2 * step);
  };

  // --- clearing and sight line grammar ------------------------------------
  const clearingDepth = (
    sector: SectorName, fraction: number, lateral: number, margin: number
  ): number => {
    let depth = 0;
    for (const c of CLEARINGS) {
      if (c.sector !== sector) continue;
      let df = fraction - c.fraction;
      if (df > 0.5) df -= 1;
      if (df < -0.5) df += 1;
      const along = (df * trackLength) / (c.along * margin);
      const lat = (lateral - c.lateral) / (c.lat * margin);
      const e = along * along + lat * lat;
      if (e < 1) depth = Math.max(depth, 1 - e);
    }
    return depth;
  };

  /** Acceptance probability multiplier for tall growth. */
  const tallGate = (
    sector: SectorName, fraction: number, lateral: number, margin: number
  ): number => {
    if (clearingDepth(sector, fraction, lateral, margin) > 0) return 0;
    // Farmhouse lead sight wedge, coffee left: frame the house, do not
    // wall it off. Growth returns toward the wedge edges.
    if (sector === "coffee" && lateral < -11 && lateral > -36 &&
      fraction > 0.426 && fraction < 0.464) {
      const along = Math.abs(fraction - 0.445) * trackLength;
      return clamp(along / 30, 0.10, 1);
    }
    // Spawn and garage view stays open near the start line.
    if (sector === "garage" && Math.abs(lateral) < 21 &&
      fraction > 0.986 && fraction < 1.022) {
      return 0.32;
    }
    return 1;
  };

  const groveNoise = (x: number, z: number, salt: number): number =>
    fbm2(x * 0.020 + salt, z * 0.020 - salt * 0.7, 3);

  // --- candidate sampling ---------------------------------------------------
  type Band = [number, number, number]; // min, max, weight, absolute lateral
  interface ScatterSpec {
    target: number;
    sectorWeights: Partial<Record<SectorName, number>>;
    /** Per sector side weights: [leftWeight, rightWeight]. */
    sideWeights: Partial<Record<SectorName, [number, number]>>;
    bands: Partial<Record<SectorName, Band[]>>;
    /** Lateral falloff exponent, above 1 biases toward the road. */
    bias: number;
    salt: number;
    accept: (c: Candidate, rng: () => number) => boolean;
    emit: (c: Candidate, rng: () => number) => void;
  }

  const pickWeighted = <T,>(rng: () => number, entries: Array<[T, number]>): T => {
    let total = 0;
    for (const [, w] of entries) total += w;
    let roll = rng() * total;
    for (const [value, w] of entries) {
      roll -= w;
      if (roll <= 0) return value;
    }
    return entries[entries.length - 1][0];
  };

  const scatter = (spec: ScatterSpec): void => {
    const rng = mulberry(seed ^ (spec.salt * 2654435761));
    const target = Math.round(spec.target * density);
    const sectorEntries = (Object.keys(spec.sectorWeights) as SectorName[])
      .filter((s) => enabled[s])
      .map((s) => [s, spec.sectorWeights[s] ?? 0] as [SectorName, number])
      .filter(([, w]) => w > 0);
    if (sectorEntries.length === 0 || target <= 0) return;
    let placed = 0;
    const maxAttempts = target * 18 + 200;
    for (let attempt = 0; attempt < maxAttempts && placed < target; attempt++) {
      const sector = pickWeighted(rng, sectorEntries);
      const range = SECTORS[sector];
      const fraction = range.start + rng() * (range.end - range.start);
      const sides = spec.sideWeights[sector] ?? [0.5, 0.5];
      const side = rng() < sides[0] / (sides[0] + sides[1]) ? -1 : 1;
      const bands = spec.bands[sector] ?? [[10, 30, 1]];
      const band = pickWeighted(rng, bands.map((b) => [b, b[2]] as [Band, number]));
      const absLat = band[0] + (band[1] - band[0]) * Math.pow(rng(), spec.bias);
      const lateral = side * absLat;
      const sample = sampleAt(fraction);
      const x = sample.x + sample.nx * lateral;
      const z = sample.z + sample.nz * lateral;
      const candidate: Candidate = {
        sector, fraction, lateral, sample, x, z,
        y: groundY(sector, fraction, sample, lateral, x, z)
      };
      // Never plant in the sea or on a cliff face far from road grade.
      if (candidate.y < sample.y - 9 || candidate.y > sample.y + 34) continue;
      if (!spec.accept(candidate, rng)) continue;
      spec.emit(candidate, rng);
      placed++;
    }
  };

  const tintFor = (
    rng: () => number,
    sector: SectorName,
    warm = 0
  ): THREE.Color => {
    const v = 0.86 + rng() * 0.22;
    const dry = rng() < 0.14 ? 1 : 0;
    const coffeeCool = sector === "coffee" ? 0.94 : 1.04;
    return new THREE.Color(
      v * coffeeCool * (1 + warm * 0.10 + dry * 0.14),
      v * (1 + warm * 0.03 - dry * 0.02),
      v * (sector === "coffee" ? 1.02 : 0.92) * (1 - warm * 0.08 - dry * 0.16)
    );
  };

  // --- placement collections ------------------------------------------------
  const grass: Placement[] = [];
  const grassB: Placement[] = [];
  const grassFar: Placement[] = [];
  const grassLitter: Placement[] = [];
  const fern: Placement[] = [];
  const frond: Placement[] = [];
  const shrub: Placement[] = [];
  const coffee: Placement[] = [];
  const canopy: Placement[] = [];
  const branch: Placement[] = [];
  const fringe: Placement[] = [];
  const litter: Placement[] = [];
  const logs: Placement[] = [];

  const vergeMin = ROAD_HALF_WIDTH + 0.6;

  // Grass field: blade clumps, not cards. Verge band short and
  // patchy with bare dirt gaps, bank band taller, far band sparse
  // and dry. Height, tint and density follow road distance and
  // biome: coffee left forest floor cool and dark, coffee right
  // terrace tread warm olive, garage verge warm with dirt wear near
  // the asphalt. Patch noise at two scales breaks the carpet into
  // growth islands the ground splat shows through.
  const grassTint = (
    c: Candidate, rng: () => number, patch: number
  ): THREE.Color => {
    const dist = Math.abs(c.lateral);
    const nearRoad = clamp(1 - (dist - 6.2) / 7, 0, 1);
    const dry = clamp(patch * 0.75 + nearRoad * 0.38 + (rng() - 0.5) * 0.3, 0, 1);
    const v = 0.82 + rng() * 0.26;
    let r = v * lerp(0.92, 1.16, dry);
    let g = v * lerp(1.02, 1.02, dry);
    let b = v * lerp(0.88, 0.72, dry);
    if (c.sector === "coffee" && c.lateral < 0) {
      r *= 0.88; g *= 0.97; b *= 1.04;
    } else if (c.sector === "coffee") {
      r *= 1.03; b *= 0.94;
    } else {
      r *= 1.06; g *= 1.0; b *= 0.88;
    }
    return new THREE.Color(r, g, b);
  };
  const emitGrassLitter = (
    c: Candidate, rng: () => number, width: number, patch: number
  ): void => {
    const warm = rng();
    const tint = new THREE.Color(
      lerp(0.62, 1.02, warm) * (0.8 + patch * 0.3),
      lerp(0.60, 0.92, warm) * (0.8 + patch * 0.3),
      lerp(0.44, 0.66, warm));
    grassLitter.push(makePlacement(c.x, c.y + 0.035, c.z,
      rng() * Math.PI * 2, width * (0.85 + rng() * 0.5), 1,
      width * (0.62 + rng() * 0.45), tint,
      (rng() - 0.5) * 0.10, (rng() - 0.5) * 0.10));
  };
  scatter({
    target: 8200,
    sectorWeights: { coffee: 0.62, garage: 0.38 },
    sideWeights: { coffee: [0.46, 0.54], garage: [0.52, 0.48] },
    bands: {
      coffee: [[vergeMin, 9.6, 0.44], [9.6, 19, 0.34], [19, 42, 0.22]],
      garage: [[vergeMin, 9.6, 0.50], [9.6, 17, 0.34], [17, 27, 0.16]]
    },
    bias: 1.35,
    salt: 11,
    accept: (c, rng) => {
      const patch = groveNoise(c.x, c.z, 3.1);
      const fine = fbm2(c.x * 0.11 + 7.7, c.z * 0.11 - 2.2, 2);
      const cover = patch * 0.72 + fine * 0.38;
      // Bare dirt islands, including on the verge: continuous carpet
      // is what made the old field read as mown mats.
      if (cover < 0.30 && rng() < 0.78) return false;
      if (Math.abs(c.lateral) >= 9.6 && rng() > 0.42 + cover * 0.75) {
        return false;
      }
      const clearing = clearingDepth(c.sector, c.fraction, c.lateral, 1);
      return clearing <= 0 || rng() < 0.30;
    },
    emit: (c, rng) => {
      const dist = Math.abs(c.lateral);
      const patch = groveNoise(c.x, c.z, 3.1);
      const near = dist < 9.6;
      const far = dist >= 19;
      const w = (near ? 1.12 : far ? 1.55 : 1.32) + rng() * 0.62;
      const h = (near ? 0.23 : far ? 0.35 : 0.29) +
        rng() * (near ? 0.13 : 0.17) + patch * 0.05;
      const placement = makePlacement(c.x, c.y - 0.04, c.z,
        rng() * Math.PI * 2, w, h, w * (0.72 + rng() * 0.46),
        grassTint(c, rng, patch),
        (rng() - 0.5) * 0.07, (rng() - 0.5) * 0.07);
      (rng() < 0.5 ? grass : grassB).push(placement);
      if (rng() < 0.42) emitGrassLitter(c, rng, w, patch);
    }
  });

  // Far grass cards: sparse photographic alpha past 13 m lateral,
  // where blade triangles stop resolving. UV cropped to blade tops,
  // root sunk below ground, tapered silhouette. Never in the
  // foreground verge where the mat read lived.
  scatter({
    target: 2600,
    sectorWeights: { coffee: 0.64, garage: 0.36 },
    sideWeights: { coffee: [0.48, 0.52], garage: [0.52, 0.48] },
    bands: {
      coffee: [[13, 22, 0.55], [22, 44, 0.45]],
      garage: [[13, 20, 0.65], [20, 30, 0.35]]
    },
    bias: 1.2,
    salt: 97,
    accept: (c, rng) => {
      const patch = groveNoise(c.x, c.z, 4.6);
      if (rng() > 0.30 + patch * 0.85) return false;
      const clearing = clearingDepth(c.sector, c.fraction, c.lateral, 0.9);
      return clearing <= 0 || rng() < 0.25;
    },
    emit: (c, rng) => {
      const patch = groveNoise(c.x, c.z, 4.6);
      const w = 1.0 + rng() * 0.65;
      grassFar.push(makePlacement(c.x, c.y - 0.10, c.z,
        rng() * Math.PI * 2, w, 0.30 + rng() * 0.22, w,
        grassTint(c, rng, patch)));
      if (rng() < 0.28) emitGrassLitter(c, rng, w, patch);
    }
  });

  // Fern understory: heavy on the coffee forest floor, lighter garage.
  scatter({
    target: 3000,
    sectorWeights: { coffee: 0.74, garage: 0.26 },
    sideWeights: { coffee: [0.62, 0.38], garage: [0.55, 0.45] },
    bands: {
      coffee: [[10.2, 20, 0.55], [20, 34, 0.45]],
      garage: [[10.2, 18, 0.7], [18, 26, 0.3]]
    },
    bias: 1.25,
    salt: 23,
    accept: (c, rng) => {
      const grove = groveNoise(c.x, c.z, 5.3);
      if (rng() > 0.34 + grove * 0.85) return false;
      const clearing = clearingDepth(c.sector, c.fraction, c.lateral, 0.9);
      return clearing <= 0 || rng() < 0.22;
    },
    emit: (c, rng) => {
      const w = 0.78 + rng() * 0.72;
      fern.push(makePlacement(c.x, c.y - 0.04, c.z,
        rng() * Math.PI * 2, w, 0.40 + rng() * 0.42, w,
        tintFor(rng, c.sector, -0.2)));
    }
  });

  // Frond understory: coastal accent at garage, sparse coffee left.
  scatter({
    target: 240,
    sectorWeights: { coffee: 0.34, garage: 0.66 },
    sideWeights: { coffee: [0.8, 0.2], garage: [0.42, 0.58] },
    bands: {
      coffee: [[11, 24, 1]],
      garage: [[10.8, 20, 0.72], [20, 30, 0.28]]
    },
    bias: 1.2,
    salt: 37,
    accept: (c, rng) => rng() < tallGate(c.sector, c.fraction, c.lateral, 0.85) &&
      rng() < 0.45 + groveNoise(c.x, c.z, 8.9) * 0.7,
    emit: (c, rng) => {
      const s = 0.70 + rng() * 0.62;
      frond.push(makePlacement(c.x, c.y - 0.05, c.z,
        rng() * Math.PI * 2, s, s * (0.75 + rng() * 0.45), s,
        tintFor(rng, c.sector, 0.25)));
    }
  });

  // Shrub volume: tread edge infill coffee right, forest floor clumps
  // left, broken hedge line along the garage village edge.
  scatter({
    target: 760,
    sectorWeights: { coffee: 0.66, garage: 0.34 },
    sideWeights: { coffee: [0.48, 0.52], garage: [0.62, 0.38] },
    bands: {
      coffee: [[10.6, 19, 0.42], [19, 36, 0.58]],
      garage: [[10.8, 15.5, 0.46], [15.5, 28, 0.54]]
    },
    bias: 1.15,
    salt: 41,
    accept: (c, rng) => rng() < tallGate(c.sector, c.fraction, c.lateral, 0.9) &&
      rng() < 0.38 + groveNoise(c.x, c.z, 12.7) * 0.85,
    emit: (c, rng) => {
      const s = 1.05 + rng() * 1.2;
      shrub.push(makePlacement(c.x, c.y - 0.10, c.z,
        rng() * Math.PI * 2, s, s * (0.72 + rng() * 0.5), s * (0.85 + rng() * 0.3),
        tintFor(rng, c.sector)));
    }
  });

  // Coffee garden clumps on the forest side near the clearings.
  // The terrace tread rows this layer used to plant are suppressed:
  // authored coffeeShrub rows and branch coffee mounds already carry
  // the same laterals with photographic leaf, and stacking this
  // painted row generation on top tripled coffee density, draws and
  // alpha overdraw in the coffee frame for no extra read.
  if (enabled.coffee) {
    scatter({
      target: 85,
      sectorWeights: { coffee: 1 },
      sideWeights: { coffee: [1, 0] },
      bands: { coffee: [[12.5, 20, 1]] },
      bias: 1.1,
      salt: 53,
      accept: (c, rng) => rng() < tallGate(c.sector, c.fraction, c.lateral, 0.75),
      emit: (c, rng) => {
        const s = 0.9 + rng() * 0.5;
        coffee.push(makePlacement(c.x, c.y - 0.12, c.z,
          rng() * Math.PI * 2, s * 1.1, s * 1.05, s,
          tintFor(rng, "coffee", 0.1)));
      }
    });
  }

  // Canopy wall suppressed: branchVegetation branch skeletons with
  // photographic cluster cards plus authored hero and mid trees now
  // carry the crown wall in both corridors this module plants. The
  // painted crown, trunk and fringe generation that stood here was
  // the pale flat mass between the two photographic generations and
  // paid its own chunk draws in every coffee and garage frame.
  // Grass field, fern, shrub, litter and logs below stay: they are
  // the ground layer the photographic crowns root into.

  // Leaf litter: forest floor register under crowns and coffee rows.
  scatter({
    target: 2600,
    sectorWeights: { coffee: 0.72, garage: 0.28 },
    sideWeights: { coffee: [0.58, 0.42], garage: [0.6, 0.4] },
    bands: {
      coffee: [[8.6, 20, 0.5], [20, 40, 0.5]],
      garage: [[8.6, 18, 0.65], [18, 27, 0.35]]
    },
    bias: 1.2,
    salt: 71,
    accept: (c, rng) => {
      const grove = groveNoise(c.x, c.z, 23.9);
      if (rng() > 0.30 + grove * 0.9) return false;
      return lateralSlope(c) < 1.05;
    },
    emit: (c, rng) => {
      const s = 1.5 + rng() * 2.3;
      const warm = rng();
      const tint = new THREE.Color(
        0.82 + warm * 0.4, 0.78 + rng() * 0.3, 0.62 + rng() * 0.3);
      litter.push(makePlacement(c.x, c.y + 0.045, c.z,
        rng() * Math.PI * 2, s, 1, s * (0.75 + rng() * 0.4), tint,
        (rng() - 0.5) * 0.16, (rng() - 0.5) * 0.16));
    }
  });

  // Fallen logs: contour aligned on coffee benches and forest floor.
  scatter({
    target: 150,
    sectorWeights: { coffee: 0.78, garage: 0.22 },
    sideWeights: { coffee: [0.58, 0.42], garage: [0.7, 0.3] },
    bands: {
      coffee: [[11.5, 24, 0.6], [24, 38, 0.4]],
      garage: [[11.5, 26, 1]]
    },
    bias: 1.15,
    salt: 83,
    accept: (c, rng) => rng() < tallGate(c.sector, c.fraction, c.lateral, 0.7) &&
      lateralSlope(c) < 0.85,
    emit: (c, rng) => {
      const len = 2.6 + rng() * 3.1;
      const diam = 0.34 + rng() * 0.36;
      const contour = c.sector === "coffee" && c.lateral > 0;
      const rotY = contour
        ? -c.sample.heading + (rng() - 0.5) * 0.7
        : rng() * Math.PI * 2;
      logs.push(makePlacement(c.x, c.y + diam * 0.34, c.z, rotY,
        len, diam, diam, tintFor(rng, c.sector),
        0, (rng() - 0.5) * 0.10));
    }
  });

  // --- textures -------------------------------------------------------------
  const ownTextures: THREE.Texture[] = [];
  const own = (t: THREE.Texture | undefined): THREE.Texture | undefined => {
    if (t) ownTextures.push(t);
    return t;
  };
  const tex = options.textures ?? {};
  // The flat leafTexture slot stays ignored: it is a dark canopy
  // albedo. The flat grassTexture slot is the CC0 photographic grass
  // alpha (grass_medium_01 and 02, docs/LICENSES.md) and is used only
  // for the sparse far cards with cropped UV, never foreground.
  const grassTex = tex.grass ?? options.grassTexture ??
    own(canvasTexture(256, paintGrass, seed + 101, anisotropy));
  const fernTex = tex.fern ?? tex.shrub ??
    own(canvasTexture(256, paintFern, seed + 202, anisotropy));
  const leafTex = tex.canopy ??
    own(canvasTexture(512, paintLeafAtlas(false), seed + 303, anisotropy));
  const coffeeTex = own(
    canvasTexture(512, paintLeafAtlas(true), seed + 707, anisotropy));
  const litterTex = tex.litter ??
    own(canvasTexture(128, paintLitter, seed + 404, anisotropy));
  const barkTex = tex.bark
    ? (tex.bark instanceof THREE.Texture ? tex.bark : tex.bark.map)
    : undefined;

  // --- materials --------------------------------------------------------------
  const allMaterials: THREE.Material[] = [];
  // Sway now comes from the shared scenery wind field: same gust
  // fronts, same downwind direction corrected into instance local
  // space, same per material amp and flutter tuning as the old local
  // sine pair. Height weight for upright kinds, hang weight for
  // fringe cards that droop below their origin. Litter and ground
  // discs get no sway on purpose, they are the planted layer.
  const applyWind = (
    material: THREE.MeshStandardMaterial,
    strength: number,
    topY: number,
    mode: "up" | "hang",
    flutter: number
  ): THREE.MeshStandardMaterial => {
    applyWindSway(material, windField, {
      weight: mode === "hang" ? "hang" : "height",
      baseHeight: 0.08,
      topHeight: topY,
      amp: strength * windStrength,
      flutter: flutter * windStrength,
      cacheKey: `brutal-${material.map ? "map" : "plain"}`
    });
    allMaterials.push(material);
    return material;
  };

  const cardMaterial = (
    map: THREE.Texture | undefined,
    color: [number, number, number],
    alphaTest: number,
    strength: number,
    topY: number,
    mode: "up" | "hang" = "up",
    flutter = 0
  ): THREE.MeshStandardMaterial => {
    const material = new THREE.MeshStandardMaterial({
      ...(map ? { map } : {}),
      alphaTest: map ? alphaTest : 0,
      side: THREE.DoubleSide,
      vertexColors: true,
      roughness: 0.97,
      metalness: 0,
      envMapIntensity: 0.24
    });
    material.color.setRGB(color[0], color[1], color[2]);
    material.emissive.setRGB(0.006, 0.010, 0.005);
    return applyWind(material, strength, topY, mode, flutter);
  };

  const clusterMaterial = (
    map: THREE.Texture | undefined,
    color: [number, number, number],
    roughness: number,
    strength: number,
    topY: number,
    flutter = 0
  ): THREE.MeshStandardMaterial => {
    // Leaf cluster cutout: alphaTest keeps sky holes real and depth
    // write on, so clusters sort against themselves with no blending
    // overdraw beyond covered pixels. No flat shading, cards carry
    // volume normals.
    const material = new THREE.MeshStandardMaterial({
      ...(map ? { map } : {}),
      alphaTest: map ? 0.46 : 0,
      side: THREE.DoubleSide,
      vertexColors: true,
      roughness,
      metalness: 0,
      envMapIntensity: 0.30
    });
    material.color.setRGB(color[0], color[1], color[2]);
    material.emissive.setRGB(0.004, 0.007, 0.004);
    return applyWind(material, strength, topY, "up", flutter);
  };

  // Blade clumps: no map, no alpha test, vertex colour carries the
  // dirt to olive gradient. Medium and Low drop blades per clump in
  // the geometry below, so material cost falls with the tier too.
  const grassMaterial = applyWind(new THREE.MeshStandardMaterial({
    side: THREE.DoubleSide,
    vertexColors: true,
    roughness: 0.96,
    metalness: 0,
    envMapIntensity: 0.22
  }), 0.045, 1, "up", 0.010);
  grassMaterial.color.setRGB(1.02, 1.0, 0.92);
  grassMaterial.emissive.setRGB(0.004, 0.007, 0.004);
  const grassFarMaterial = cardMaterial(
    grassTex, [0.70, 0.78, 0.62], 0.48, 0.05, 1);
  const fernMaterial = cardMaterial(fernTex, [0.76, 0.86, 0.72], 0.44, 0.07, 1);
  const fringeMaterial = cardMaterial(leafTex, [0.78, 0.87, 0.72], 0.42, 0.10, 1, "hang");
  const frondMaterial = applyWind(new THREE.MeshStandardMaterial({
    side: THREE.DoubleSide,
    vertexColors: true,
    roughness: 0.94,
    metalness: 0,
    envMapIntensity: 0.28
  }), 0.05, 1.1, "up", 0.008);
  frondMaterial.color.setRGB(0.90, 0.96, 0.86);
  const shrubMaterial = clusterMaterial(leafTex, [0.80, 0.87, 0.74], 0.94, 0.026, 0.85, 0.006);
  const coffeeMaterial = clusterMaterial(coffeeTex, [0.82, 0.89, 0.78], 0.58, 0.018, 0.8, 0.005);
  const canopyMaterial = clusterMaterial(leafTex, [0.78, 0.85, 0.72], 0.94, 0.034, 1.15, 0.012);
  const barkMaterial = new THREE.MeshStandardMaterial({
    ...(barkTex ? { map: barkTex } : {}),
    vertexColors: true,
    roughness: 0.97,
    metalness: 0,
    envMapIntensity: 0.20
  });
  barkMaterial.color.setRGB(0.92, 0.85, 0.76);
  // Trunk and branch cylinders lean a little under the same gust
  // front as their canopy clusters, squared height weight so the
  // base and fallen logs stay planted. Amp is half the canopy amp.
  applyWindSway(barkMaterial, windField, {
    weight: "height",
    baseHeight: 0.3,
    topHeight: 5.5,
    power: 2,
    amp: 0.018 * windStrength,
    flutter: 0,
    cacheKey: "brutal-bark"
  });
  allMaterials.push(barkMaterial);
  const litterMaterial = new THREE.MeshStandardMaterial({
    ...(litterTex ? { map: litterTex } : {}),
    alphaTest: litterTex ? 0.24 : 0,
    vertexColors: true,
    roughness: 1,
    metalness: 0,
    envMapIntensity: 0.14,
    polygonOffset: true,
    polygonOffsetFactor: -2,
    polygonOffsetUnits: -2
  });
  litterMaterial.color.setRGB(1.02, 0.98, 0.90);
  allMaterials.push(litterMaterial);

  // --- geometries -------------------------------------------------------------
  const bladesPerClump = quality === "ultra" ? 56
    : quality === "high" ? 48
    : quality === "medium" ? 32 : 22;
  const grassGeo = grassClumpGeo(seed + 1313, bladesPerClump - 4);
  const grassGeoB = grassClumpGeo(seed + 1414, bladesPerClump + 4);
  const grassFarGeo = crossCardGeo(
    2, 0.58, [0.56, 0.58, 0.48], [0.92, 0.95, 0.82], false, [0.42, 1]);
  const grassLitterGeo = litterGeo(seed + 1515);
  const fernGeo = crossCardGeo(2, 0.78, [0.46, 0.54, 0.42], [0.80, 0.89, 0.72]);
  const fringeGeo = crossCardGeo(2, 0.7, [0.52, 0.62, 0.46], [0.84, 0.94, 0.72], true);
  const frondGeometry = frondGeo(seed + 505);
  // Shrub: four separated leaf cluster lobes over visible stems.
  // 29 cards plus stems is about 106 triangles per instance against the
  // 60 triangle solid shell it replaces, and holes let ground show.
  const shrubGeo = leafClusterGeo([
    { x: 0, y: 0.40, z: 0, r: 0.52, flat: 0.74, cards: 11 },
    { x: 0.44, y: 0.30, z: 0.20, r: 0.38, flat: 0.70, cards: 7 },
    { x: -0.42, y: 0.33, z: -0.18, r: 0.40, flat: 0.72, cards: 7 },
    { x: 0.06, y: 0.52, z: -0.34, r: 0.34, flat: 0.68, cards: 4 }
  ], seed + 606, {
    dark: [0.26, 0.37, 0.27], lit: [0.68, 0.80, 0.58],
    cardScale: 0.88, stemsFrom: [0, -0.04, 0], groundBase: 0.02
  });
  // Coffee shrub: denser, darker, glossier clusters with berries in the
  // atlas, planted in terrace rows. Still cards and stems, no blob.
  const coffeeGeo = leafClusterGeo([
    { x: -0.42, y: 0.38, z: 0.05, r: 0.40, flat: 0.76, cards: 8 },
    { x: 0.02, y: 0.50, z: -0.10, r: 0.46, flat: 0.78, cards: 10 },
    { x: 0.46, y: 0.36, z: 0.10, r: 0.38, flat: 0.74, cards: 7 },
    { x: 0.05, y: 0.30, z: 0.36, r: 0.34, flat: 0.70, cards: 5 }
  ], seed + 707, {
    dark: [0.22, 0.34, 0.26], lit: [0.58, 0.74, 0.54],
    cardScale: 0.84, stemsFrom: [0, -0.04, 0], groundBase: 0.02,
    berriesPerLobe: 4
  });
  // Canopy: five separated lobes, gaps between them are sky. 76 cards
  // is 152 triangles, under the 160 triangle solid shell, and the twig
  // skeleton from branchGeo shows through the holes.
  const canopyGeo = leafClusterGeo([
    { x: 0, y: 0.12, z: 0, r: 0.72, flat: 0.80, cards: 24 },
    { x: 0.62, y: 0.36, z: 0.24, r: 0.48, flat: 0.76, cards: 15 },
    { x: -0.60, y: 0.30, z: -0.22, r: 0.50, flat: 0.78, cards: 15 },
    { x: 0.20, y: 0.62, z: -0.44, r: 0.44, flat: 0.74, cards: 12 },
    { x: -0.24, y: -0.16, z: 0.52, r: 0.46, flat: 0.70, cards: 10 }
  ], seed + 808, {
    dark: [0.28, 0.39, 0.29], lit: [0.78, 0.88, 0.63],
    cardScale: 0.86
  });
  const branchGeometry = branchGeo(seed + 909);
  const litterGeometry = litterGeo(seed + 1111);
  const logGeometry = logGeo(seed + 1212);

  // --- assemble instanced meshes ---------------------------------------------
  const group = new THREE.Group() as BrutalVegetationGroup;
  group.name = "BrutalVegetation";
  const byKind: Record<string, BrutalVegetationKindStats> = {};
  let totalInstances = 0;
  let totalTriangles = 0;
  let draws = 0;

  // Chunked instancing: placements split by world XZ cell per kind so
  // frustum culling cuts submitted triangles outside the view. Cell
  // size trades draw count against culling grain: small dense kinds
  // chunk finer, canopy and branch coarser because their instances are
  // large and sparse. Bounding spheres are computed from the actual
  // instance matrices, then expanded by the geometry radius so crown
  // overhang never clips at a cell edge.
  const addKind = (
    name: string,
    geo: THREE.BufferGeometry,
    material: THREE.Material,
    placements: Placement[],
    castShadow: boolean,
    receiveShadow: boolean,
    cellSize: number
  ): void => {
    const geoTris = (geo.index ? geo.index.count : geo.attributes.position.count) / 3;
    if (placements.length === 0) {
      geo.dispose();
      byKind[name] = { instances: 0, triangles: 0, chunks: 0 };
      return;
    }
    const cells = new Map<string, Placement[]>();
    for (const placement of placements) {
      const e = placement.matrix.elements;
      const key = `${Math.floor(e[12] / cellSize)}:${Math.floor(e[14] / cellSize)}`;
      const cell = cells.get(key);
      if (cell) cell.push(placement);
      else cells.set(key, [placement]);
    }
    geo.computeBoundingSphere();
    const geoRadius = geo.boundingSphere ? geo.boundingSphere.radius : 1;
    let chunkIndex = 0;
    for (const cell of cells.values()) {
      const mesh = new THREE.InstancedMesh(geo, material, cell.length);
      mesh.name = `Brutal${name}_${chunkIndex++}`;
      cell.forEach((placement, i) => {
        mesh.setMatrixAt(i, placement.matrix);
        mesh.setColorAt(i, placement.tint);
      });
      mesh.instanceMatrix.needsUpdate = true;
      if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
      mesh.castShadow = castShadow;
      mesh.receiveShadow = receiveShadow;
      mesh.computeBoundingSphere();
      if (mesh.boundingSphere) {
        // Instance scale can stretch geometry past the unit radius the
        // matrix sphere accounts for at the origin; pad by the largest
        // scale in the cell so crowns never pop at frustum edges.
        let maxScale = 1;
        for (const placement of cell) {
          const e = placement.matrix.elements;
          maxScale = Math.max(maxScale,
            Math.hypot(e[0], e[1], e[2]),
            Math.hypot(e[4], e[5], e[6]),
            Math.hypot(e[8], e[9], e[10]));
        }
        mesh.boundingSphere.radius += geoRadius * maxScale;
      }
      mesh.frustumCulled = true;
      group.add(mesh);
      draws++;
    }
    const triangles = Math.round(geoTris * placements.length);
    byKind[name] = {
      instances: placements.length, triangles, chunks: cells.size
    };
    totalInstances += placements.length;
    totalTriangles += triangles;
  };

  // Grass A and B placements share one instanced kind: the two
  // blade count variants were paying separate chunk draws in every
  // frame for variety no chase camera resolves. Instance count,
  // tint variation and density are unchanged.
  addKind("Grass", grassGeo, grassMaterial, [...grass, ...grassB], false, false, 128);
  addKind("GrassB", grassGeoB, grassMaterial, [], false, false, 128);
  addKind("GrassFar", grassFarGeo, grassFarMaterial, grassFar, false, false, 160);
  addKind("GrassLitter", grassLitterGeo, litterMaterial, grassLitter, false, true, 160);
  addKind("Fern", fernGeo, fernMaterial, fern, false, false, 168);
  addKind("Frond", frondGeometry, frondMaterial, frond, false, false, 134);
  addKind("Shrub", shrubGeo, shrubMaterial, shrub, false, false, 168);
  addKind("Coffee", coffeeGeo, coffeeMaterial, coffee, false, false, 118);
  addKind("Canopy", canopyGeo, canopyMaterial, canopy, true, false, 168);
  addKind("Branch", branchGeometry, barkMaterial, branch, true, true, 168);
  addKind("Fringe", fringeGeo, fringeMaterial, fringe, false, false, 134);
  addKind("Litter", litterGeometry, litterMaterial, litter, false, true, 168);
  addKind("Log", logGeometry, barkMaterial, logs, false, true, 134);

  const textureBytes = (
    t: THREE.Texture | undefined, fallbackSize = 256
  ): number => {
    if (!t) return 0;
    const image = t.image as { width?: number; height?: number } | undefined;
    const w = image?.width ?? fallbackSize;
    const h = image?.height ?? fallbackSize;
    return Math.round(w * h * 4 * 1.34);
  };
  const grassField: BrutalVegetationGrassFieldStats = {
    clumpInstances: grass.length + grassB.length,
    bladesPerClump,
    clumpTriangles: (byKind.Grass?.triangles ?? 0) +
      (byKind.GrassB?.triangles ?? 0),
    farCardInstances: grassFar.length,
    farCardTriangles: byKind.GrassFar?.triangles ?? 0,
    litterInstances: grassLitter.length,
    litterTriangles: byKind.GrassLitter?.triangles ?? 0,
    totalTriangles: 0,
    chunks: (byKind.Grass?.chunks ?? 0) + (byKind.GrassB?.chunks ?? 0) +
      (byKind.GrassFar?.chunks ?? 0) + (byKind.GrassLitter?.chunks ?? 0),
    // Caller CC0 grass alpha is 512 square once streamed in.
    textureBytesEstimate: textureBytes(grassTex, 512),
    // Mean far card 1.32 m wide, 0.41 m tall, 2 planes, cropped
    // photographic coverage about 0.26 of the quad.
    cardCoverageAreaProxy: Math.round(grassFar.length * 1.32 * 0.41 * 2 * 0.26)
  };
  grassField.totalTriangles = grassField.clumpTriangles +
    grassField.farCardTriangles + grassField.litterTriangles;
  const stats: BrutalVegetationStats = {
    instances: totalInstances,
    trianglesEstimate: totalTriangles,
    draws,
    chunkMeshes: draws,
    grassInstances: grassField.clumpInstances,
    grassField,
    textureBytesEstimate: ownTextures.reduce(
      (sum, t) => sum + textureBytes(t), 0),
    canopyInstances: canopy.length,
    byKind,
    quality,
    density,
    seed
  };
  group.group = group;
  group.stats = stats;
  group.windUniform = windUniform;
  group.windField = windField;
  group.updateWind = (elapsedSeconds: number) => {
    windField.update(elapsedSeconds);
  };
  group.userData.brutalVegetationStats = stats;
  group.dispose = () => {
    group.traverse((object) => {
      if (object instanceof THREE.InstancedMesh) object.geometry.dispose();
    });
    for (const material of new Set(allMaterials)) material.dispose();
    for (const texture of ownTextures) texture.dispose();
  };
  return group;
}
