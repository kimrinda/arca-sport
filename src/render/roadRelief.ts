import * as THREE from "three";
import {
  ROAD_HALF_WIDTH,
  TRACK_LENGTH,
  TRACK_SAMPLES,
  heightOnTrack,
  type TrackSample
} from "../sim/track.js";
import { roadProfileDelta } from "../sim/surfaceHeight.js";
import type { QualityName } from "../sim/quality.js";
import { loadCompressedTextureInto } from "./textures.js";

// Road relief mesh with baked AO for the authored gate corridors.
//
// Why this module exists: the blocker rebuild checkpoint scored terrain
// and road at about 7.4 with the road still reading as a wide flat
// plane. The old ribbon has 21 fixed offsets every 2.676 m, one tiled
// texture with baked paint, and vertex shade that cannot carry ruts,
// edge breakup, drainage or canopy dapple at frame scale. This module
// is the class change for that blocker: an authored cross section
// swept along the spline with real crown, two lane wheel ruts, broken
// edges, a gravel shoulder, a drainage channel, a guardrail contact
// bench and a splat blend into dirt and grass, all shaded by baked
// vertex AO plus a three layer splat shader over photographic CC0
// derived textures in public/assets/jp-v1/nature/.
//
// Integration contract for the coordinator:
// - Call createRoadRelief({ quality, heightAt: terrainHeight }) and add
//   result.group to the world group. Nothing else is wired here; this
//   module never edits world.ts, brutalRoadside.ts or gateTerrain.ts.
// - The relief overlays the existing ribbon inside its corridors and
//   sits a few centimetres above the physics height, so driving feel
//   and collision heights do not change. Suppress the old road decals
//   and the apron inner strip inside the corridors if double detail
//   shows; the relief carries its own markings, decals and shoulder.
// - The continuous guardrail from brutalRoadside.ts is untouched. The
//   relief only bakes its contact shadow at the rail line
//   (corridorHalf + 0.55, matching the roadside module).
// - Await result.ready before a scored capture so textures are in.
// - Call result.dispose() when the world is torn down. result.update
//   is optional and only breathes the puddle reflection.
//
// Original work only: geometry, shader and painted decals are original,
// photographic bases are CC0 derivations recorded in the
// jp-v1 nature manifest. No reference game or brand material is used.

export interface RoadReliefCorridor {
  /** Label used in stats, for example "coffee". */
  name: string;
  /** Start of the corridor as a track fraction. May be negative. */
  startFraction: number;
  /** End of the corridor as a track fraction. May exceed 1 to wrap. */
  endFraction: number;
  /** Canopy dapple strength 0 to 1. Coffee forest is 1, garage 0.45. */
  canopy?: number;
}

export interface RoadReliefOptions {
  /** Track samples in arc length order. Defaults to TRACK_SAMPLES. */
  samples?: readonly TrackSample[];
  /** Track length in metres. Defaults to TRACK_LENGTH. */
  trackLength?: number;
  /** Quality tier name. Scales rows, columns, decals and anisotropy. */
  quality?: QualityName | string;
  /** Corridors to build. Defaults to coffee plus garage approach. */
  corridors?: RoadReliefCorridor[];
  /**
   * Base URL the assets folder hangs from. Defaults to the Vite base,
   * matching textures.ts. Textures load from
   * `${baseUrl}assets/jp-v1/nature/`.
   */
  baseUrl?: string;
  /** Texture anisotropy override. Defaults from the quality tier. */
  anisotropy?: number;
  /**
   * World terrain height, for example terrainHeight from world.ts.
   * When supplied, outer columns ground onto the terrain so the
   * shoulder and blend strip never float over a cut bank or fill.
   */
  heightAt?: (x: number, z: number) => number;
  /**
   * Optional canopy shade override returning 0 (full shade) to 1 (full
   * sun) for a station and lateral offset. Replaces the baked dapple
   * noise when supplied.
   */
  canopyShade?: (fraction: number, offset: number, s: number) => number;
  /** Extra lift above the physics height in metres. Default 0.015. */
  lift?: number;
  /** Deterministic seed for decals and breakup. Default fixed. */
  seed?: number;
}

export interface RoadReliefStats {
  quality: string;
  corridors: Array<{ name: string; meters: number; rows: number }>;
  /** Cross section columns at this tier. High is 37, minimum 13 met. */
  columns: number;
  /** Row spacing along the spline in metres. */
  rowStepMeters: number;
  /** One draw per mesh, shadow pass excluded. Budget is 12 a corridor. */
  draws: number;
  drawsPerCorridor: number;
  triangles: number;
  trianglesByPart: Record<string, number>;
  decals: { cracks: number; patches: number; tarSeams: number;
    tireMarks: number; edgeFragments: number; puddles: number };
  /** Worn start checker squares and grid slots painted on the relief. */
  startPaint: { checkerSquares: number; gridSlots: number };
  curbBlocks: number;
  rumbleRidges: number;
  /** Download bytes of the road texture set. */
  textureBytes: number;
  /** Estimated GPU bytes with mipmaps for the loaded set. */
  textureGpuBytes: number;
}

export interface RoadRelief {
  group: THREE.Group;
  stats: RoadReliefStats;
  /** Resolves when every texture has loaded or fallen back. */
  ready: Promise<void>;
  /** Per frame hook: puddle breathing plus corridor distance gate. */
  update: (dtSeconds: number, focus?: { x: number; z: number }) => void;
  dispose: () => void;
}

export const ROAD_RELIEF_DEFAULT_CORRIDORS: RoadReliefCorridor[] = [
  // Coffee gate corridor, ending where the gravel sector begins.
  { name: "cedarPass", startFraction: 0.368, endFraction: 0.4705, canopy: 1 },
  // Garage and spawn approach across the start line wrap.
  { name: "garageApproach", startFraction: -0.045, endFraction: 0.062,
    canopy: 0.45 }
];

/**
 * True when a track fraction sits inside a relief corridor. The older
 * decal systems (world road decals, brutal roadside wear) use this to
 * suppress their flat square patches where the relief carries its own
 * ground hugging wear, so the two generations never stack.
 */
export function inRoadReliefCorridor(fraction: number): boolean {
  const f = ((fraction % 1) + 1) % 1;
  for (const corridor of ROAD_RELIEF_DEFAULT_CORRIDORS) {
    const start = ((corridor.startFraction % 1) + 1) % 1;
    const span = corridor.endFraction - corridor.startFraction;
    const rel = (((f - start) % 1) + 1) % 1;
    if (rel < span) return true;
  }
  return false;
}

// Download bytes from the jp-v1 nature and road manifests,
// kept in sync by tools/generate_road_textures.py output. GPU estimate
// assumes RGBA8 with a full mip chain, a factor of 4/3.
const TEXTURE_FILES = [
  { file: "asphalt-color.ktx2", srgb: true, bytes: 726235, w: 2048, h: 2048 },
  { file: "asphalt-normal.webp", srgb: false, bytes: 362820, w: 1024, h: 1024 },
  { file: "asphalt-rough.webp", srgb: false, bytes: 236878, w: 1024, h: 1024 },
  { file: "shoulder-color.ktx2", srgb: true, bytes: 198496, w: 1024, h: 1024 },
  { file: "shoulder-normal.webp", srgb: false, bytes: 85750, w: 512, h: 512 },
  { file: "grassdirt-color.ktx2", srgb: true, bytes: 188205, w: 1024, h: 1024 },
  { file: "decal-atlas.ktx2", srgb: true, bytes: 102256, w: 1024, h: 1024 },
  { file: "marking-worn.ktx2", srgb: true, bytes: 63128, w: 256, h: 1024 }
] as const;

interface TierSpec {
  rowStep: number;
  columns: number[];
  decalScale: number;
  rumble: boolean;
  anisotropy: number;
}

// Cross section offsets from the centerline, mirrored. The profile
// carries crown, lane ridges, four wheel ruts (two lanes), edge line
// zone, broken edge, gravel shoulder, drainage channel, guardrail
// bench and the dirt grass blend strip.
const HALF_PROFILE_HIGH = [
  0, 0.7, 1.35, 1.95, 2.75, 3.6, 4.35, 4.95, 5.35, ROAD_HALF_WIDTH,
  5.85, 6.4, 7.0, 7.6, 8.15, 8.7, 9.35, 10.2, 11.2
];
const HALF_PROFILE_MEDIUM = [
  0, 1.35, 1.95, 2.75, 3.6, 4.95, ROAD_HALF_WIDTH, 6.4, 7.6, 8.15,
  9.35, 11.2
];
const HALF_PROFILE_LOW = [
  0, 1.95, 2.75, 3.6, ROAD_HALF_WIDTH, 6.4, 8.15, 9.35, 11.2
];

function tierSpec(quality: string): TierSpec {
  switch (quality) {
    case "ultra":
      return { rowStep: 0.55, columns: HALF_PROFILE_HIGH,
        decalScale: 1.15, rumble: true, anisotropy: 16 };
    case "medium":
      return { rowStep: 1.4, columns: HALF_PROFILE_MEDIUM,
        decalScale: 0.55, rumble: true, anisotropy: 8 };
    case "low":
      return { rowStep: 2.7, columns: HALF_PROFILE_LOW,
        decalScale: 0.3, rumble: false, anisotropy: 4 };
    default:
      return { rowStep: 0.7, columns: HALF_PROFILE_HIGH,
        decalScale: 1, rumble: true, anisotropy: 16 };
  }
}

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function smoothstep(a: number, b: number, v: number): number {
  const t = clamp((v - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
}

function gauss(v: number, width: number): number {
  const t = v / width;
  return Math.exp(-t * t);
}

function hash2(x: number, y: number): number {
  const s = Math.sin(x * 127.1 + y * 311.7) * 43758.5453;
  return s - Math.floor(s);
}

function valueNoise(x: number, y: number): number {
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

function fbm(x: number, y: number): number {
  return valueNoise(x, y) * 0.62 + valueNoise(x * 2.3 + 7.1, y * 2.3 - 3.4) * 0.38;
}

function mulberry(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

interface Frame {
  s: number;
  fraction: number;
  x: number;
  y: number;
  z: number;
  tx: number;
  tz: number;
  nx: number;
  nz: number;
  bank: number;
  curvature: number;
  corridorHalf: number;
}

class Spline {
  private readonly samples: readonly TrackSample[];
  private readonly spacing: number;
  readonly length: number;

  constructor(samples: readonly TrackSample[], length: number) {
    this.samples = samples;
    this.length = length;
    this.spacing = length / samples.length;
  }

  at(s: number): Frame {
    const count = this.samples.length;
    const wrapped = ((s % this.length) + this.length) % this.length;
    const pos = wrapped / this.spacing;
    const i0 = Math.floor(pos) % count;
    const i1 = (i0 + 1) % count;
    const t = pos - Math.floor(pos);
    const a = this.samples[i0];
    const b = this.samples[i1];
    let tx = lerp(a.tx, b.tx, t);
    let tz = lerp(a.tz, b.tz, t);
    const mag = Math.max(0.0001, Math.hypot(tx, tz));
    tx /= mag;
    tz /= mag;
    return {
      s,
      fraction: wrapped / this.length,
      x: lerp(a.x, b.x, t),
      y: lerp(a.y, b.y, t),
      z: lerp(a.z, b.z, t),
      tx,
      tz,
      nx: -tz,
      nz: tx,
      bank: lerp(a.bank, b.bank, t),
      curvature: lerp(a.curvature, b.curvature, t),
      corridorHalf: lerp(a.corridorHalf, b.corridorHalf, t)
    };
  }
}

// Height of the relief surface at a station and lateral offset. The
// base is the physics height from heightOnTrack, so tires stay glued;
// the profile delta adds crown, ruts and the shoulder fall, all inside
// a few centimetres on the driven surface.
function profileDelta(abs: number, s: number, curvature: number): number {
  if (abs <= ROAD_HALF_WIDTH + 0.6) {
    // Drivable surface delta is zero relative to sampleRoadHeight.
    // Crown and ruts live in the single source formula; shading and
    // texture carry settlement read without sinking tyres.
    return 0;
  }
  if (false) {
    // Amplitude budget: the physics height is the spline plus
    // 0.04 m and the tyre bottom sits near spline plus 0.06 m, so
    // the whole driven profile must stay inside about plus or
    // minus 0.02 m or tyres visibly sink into the crown and float
    // over the ruts. Crown, ruts and settlement are halved from
    // the first relief pass for exactly that reason; the shading
    // carries the read, not the geometry depth.
    let y = 0.028 * (1 - (abs / ROAD_HALF_WIDTH) ** 2);
    const rutDepth = 0.75 + fbm(s * 0.045, 3.7) * 0.55
      + Math.min(0.35, Math.abs(curvature) * 9);
    y -= 0.020 * rutDepth * gauss(abs - 1.95, 0.38);
    y -= 0.020 * rutDepth * gauss(abs - 3.6, 0.38);
    y -= 0.024 * smoothstep(4.95, ROAD_HALF_WIDTH, abs);
    // Settlement undulation: long dips and heaves per lane so the
    // foreground catches light in runs instead of one flat plane.
    y += (fbm(s * 0.055, abs * 0.85 + 4.2) - 0.5) * 0.020;
    y += (fbm(s * 0.21, abs * 1.3 - 2.0) - 0.5) * 0.010;
    y += (fbm(s * 0.85, abs * 1.9) - 0.5) * 0.006;
    // Edge crumble: the outer half metre breaks up and down.
    y += (fbm(s * 0.65, abs * 2.4 + 8.0) - 0.5) * 0.024
      * smoothstep(4.8, ROAD_HALF_WIDTH, abs);
    return y;
  }
  // Shoulder crest, gravel fall, drainage channel, rail bench, blend.
  const stops: Array<[number, number]> = [
    [ROAD_HALF_WIDTH, -0.05],
    [5.85, -0.075],
    [6.4, -0.11],
    [7.0, -0.17],
    [7.6, -0.26],
    [8.15, -0.40],
    [8.7, -0.22],
    [9.35, -0.13],
    [10.2, -0.20],
    [11.2, -0.42]
  ];
  for (let i = 1; i < stops.length; i++) {
    if (abs <= stops[i][0]) {
      const t = smoothstep(stops[i - 1][0], stops[i][0], abs);
      let y = lerp(stops[i - 1][1], stops[i][1], t);
      y += (fbm(s * 0.55, abs * 1.4) - 0.5) * 0.05
        * smoothstep(ROAD_HALF_WIDTH, 6.6, abs);
      return y;
    }
  }
  return -0.42;
}

interface SurfacePoint {
  x: number;
  y: number;
  z: number;
}

class RoadReliefBuilder {
  private readonly spline: Spline;
  private readonly options: RoadReliefOptions;
  private readonly lift: number;

  constructor(spline: Spline, options: RoadReliefOptions) {
    this.spline = spline;
    this.options = options;
    this.lift = options.lift ?? 0.004;
  }

  // World position on the relief surface. Feather fades the profile
  // delta at corridor ends so the mesh lands on the old ribbon instead
  // of ending in a shell edge.
  point(frame: Frame, offset: number, feather = 1, extraLift = 0): SurfacePoint {
    const abs = Math.abs(offset);
    const baseSample: TrackSample = {
      s: frame.s, x: frame.x, y: frame.y, z: frame.z,
      tx: frame.tx, tz: frame.tz, nx: frame.nx, nz: frame.nz,
      heading: Math.atan2(frame.tz, frame.tx),
      curvature: frame.curvature, bank: frame.bank, slope: 0,
      corridorHalf: frame.corridorHalf, surface: "asphalt"
    };
    const drivable = abs <= ROAD_HALF_WIDTH + 0.6;
    let y = heightOnTrack(baseSample, clamp(offset, -7.4, 7.4))
      + (drivable ? 0 : (profileDelta(abs, frame.s, frame.curvature) - roadProfileDelta(offset)) * feather)
      + (drivable ? 0 : this.lift) + extraLift;
    const x = frame.x + frame.nx * offset;
    const z = frame.z + frame.nz * offset;
    if (this.options.heightAt && abs > 8.6) {
      // Ground the outer strip onto real terrain. The drainage carve
      // only wins where the terrain is low; on a cut bank the strip
      // rides the bank instead of slicing through it.
      const ground = this.options.heightAt(x, z) + 0.04;
      const blend = smoothstep(8.6, 11.0, abs);
      y = lerp(y, Math.max(y, ground), blend);
      if (abs > 10.6) y = lerp(y, ground - 0.30, smoothstep(10.6, 11.2, abs));
    }
    return { x, y, z };
  }

  frameAt(s: number): Frame {
    return this.spline.at(s);
  }
}

// ---------------------------------------------------------------------
// Geometry accumulation helpers. Everything merges into one mesh per
// part per corridor, so a corridor costs five draws in total.
// ---------------------------------------------------------------------

class GeoAccum {
  positions: number[] = [];
  uvs: number[] = [];
  colors: number[] = [];
  splat: number[] = [];
  indices: number[] = [];
  readonly colorComponents: number;
  private readonly withSplat: boolean;

  constructor(colorComponents: 3 | 4, withSplat = false) {
    this.colorComponents = colorComponents;
    this.withSplat = withSplat;
  }

  vertex(
    p: SurfacePoint, u: number, v: number,
    color: [number, number, number, number?],
    splat?: [number, number, number, number]
  ): number {
    const index = this.positions.length / 3;
    this.positions.push(p.x, p.y, p.z);
    this.uvs.push(u, v);
    this.colors.push(color[0], color[1], color[2]);
    if (this.colorComponents === 4) this.colors.push(color[3] ?? 1);
    if (this.withSplat) {
      const w = splat ?? [1, 0, 0, 0];
      this.splat.push(w[0], w[1], w[2], w[3]);
    }
    return index;
  }

  tri(a: number, b: number, c: number): void {
    this.indices.push(a, b, c);
  }

  quad(a: number, b: number, c: number, d: number): void {
    // a b / c d grid order: b is across (+offset), c is along (+s).
    // Across cross along faces up for the track frame, where the
    // lateral normal is (-tz, tx).
    this.indices.push(a, b, c, b, d, c);
  }

  get triangles(): number {
    return this.indices.length / 3;
  }

  build(): THREE.BufferGeometry {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position",
      new THREE.Float32BufferAttribute(this.positions, 3));
    geometry.setAttribute("uv",
      new THREE.Float32BufferAttribute(this.uvs, 2));
    geometry.setAttribute("color",
      new THREE.Float32BufferAttribute(this.colors, this.colorComponents));
    if (this.withSplat) {
      geometry.setAttribute("aSplat",
        new THREE.Float32BufferAttribute(this.splat, 4));
    }
    geometry.setIndex(this.indices);
    geometry.computeVertexNormals();
    geometry.computeBoundingSphere();
    return geometry;
  }
}

// Baked AO and tint for one relief vertex. Rut darkening, edge AO,
// drainage wet shade, guardrail contact shadow with post rhythm, and
// canopy dapple all live here, so the mesh reads shaded even before
// the sun shadow map lands.
function bakedShade(
  frame: Frame, offset: number, canopyStrength: number,
  canopyShade: RoadReliefOptions["canopyShade"]
): [number, number, number] {
  const abs = Math.abs(offset);
  const s = frame.s;
  let shade = 1;
  // Wheel rut polish darkening, stronger on the loaded outside wheels.
  const load = 1 + clamp(frame.curvature * 14, -0.4, 0.4)
    * (offset > 0 ? 1 : -1);
  shade *= 1 - 0.22 * load * gauss(abs - 1.95, 0.44);
  shade *= 1 - 0.22 * load * gauss(abs - 3.6, 0.44);
  // Lane center and crown catch the light between the ruts, worn
  // pale where tires rarely run.
  shade *= 1 + 0.07 * gauss(abs - 2.75, 0.55);
  shade *= 1 + 0.05 * gauss(abs, 0.6);
  // Oil and rubber staining down lane centers, patchy along s.
  const stain = fbm(s * 0.09, offset > 0 ? 6.4 : -6.4);
  shade *= 1 - smoothstep(0.52, 0.82, stain) * 0.16
    * gauss(abs - 2.75, 1.15);
  // Dust and gravel wash creeping in from both edges.
  const wash = fbm(s * 0.13 + 3.0, offset > 0 ? 9.2 : -9.2);
  shade *= 1 + smoothstep(4.2, 5.5, abs)
    * smoothstep(0.45, 0.8, wash) * 0.10;
  // Edge AO and shoulder crease.
  shade *= 1 - 0.24 * gauss(abs - ROAD_HALF_WIDTH, 0.34);
  shade *= 1 - 0.10 * gauss(abs - 6.4, 0.5);
  // Drainage channel: wet dark bottom, damp outer lip.
  shade *= 1 - 0.30 * gauss(abs - 8.15, 0.46);
  shade *= 1 - 0.14 * gauss(abs - 8.7, 0.4);
  // Guardrail contact shadow at the rail line, with a darker pulse at
  // every post (2.676 m rhythm, matching the roadside module spacing).
  const railOffset = frame.corridorHalf + 0.55;
  const railBand = gauss(abs - railOffset, 0.62);
  const postPhase = Math.abs(((s / 2.676) % 1) - 0.5) * 2.676;
  shade *= 1 - railBand * (0.25 + 0.22 * gauss(postPhase, 0.30));
  // Long patch tint drift so the lap never reads as one pour.
  shade *= 0.95 + fbm(s * 0.035, offset * 0.22) * 0.09;
  // Canopy dapple: elongated light pools along the corridor.
  if (canopyStrength > 0) {
    let sun: number;
    if (canopyShade) {
      sun = clamp(canopyShade(frame.fraction, offset, s), 0, 1);
    } else {
      const dapple = fbm(s * 0.14 + 11.3, offset * 0.30 - 4.1);
      sun = smoothstep(0.34, 0.78, dapple);
    }
    shade *= lerp(1, 0.83 + sun * 0.25, canopyStrength);
  }
  // Slight warm dust on the shoulder, cool damp in the channel.
  const warm = smoothstep(5.6, 7.2, abs) * (1 - smoothstep(7.6, 8.6, abs));
  const damp = gauss(abs - 8.15, 0.7);
  return [
    shade * (1 + warm * 0.07 - damp * 0.03),
    shade * (1 + warm * 0.03),
    shade * (1 - warm * 0.05 + damp * 0.05)
  ];
}

// Splat weights: x asphalt, y gravel shoulder, z dirt grass, w wet.
// The asphalt boundary wanders with noise so the edge breaks into the
// shoulder instead of ending on a ruled line.
function splatWeights(
  frame: Frame, offset: number
): [number, number, number, number] {
  const abs = Math.abs(offset);
  const wander = (fbm(frame.s * 0.22, offset > 0 ? 8.8 : -8.8) - 0.5) * 0.55;
  const edge = ROAD_HALF_WIDTH + 0.18 + wander;
  let asphalt = 1 - smoothstep(edge - 0.22, edge + 0.42, abs);
  let grass = smoothstep(7.4, 9.9, abs)
    * (0.75 + fbm(frame.s * 0.16, offset * 0.4) * 0.45);
  grass = clamp(grass, 0, 1);
  let shoulder = clamp(1 - asphalt - grass, 0, 1);
  const total = Math.max(0.0001, asphalt + shoulder + grass);
  asphalt /= total;
  shoulder /= total;
  grass /= total;
  const wet = clamp(
    gauss(abs - 8.15, 0.55) * 0.9
    + gauss(abs - 1.95, 0.5) * fbm(frame.s * 0.05, 1.2) * 0.35
    + gauss(abs - 3.6, 0.5) * fbm(frame.s * 0.05, 5.6) * 0.35,
    0, 1
  );
  return [asphalt, shoulder, grass, wet];
}

interface CorridorParts {
  relief: GeoAccum;
  decals: GeoAccum;
  markings: GeoAccum;
  polish: GeoAccum;
  curb: GeoAccum;
  rows: number;
  meters: number;
  counts: RoadReliefStats["decals"];
  startPaint: RoadReliefStats["startPaint"];
  curbBlocks: number;
  rumbleRidges: number;
}

function buildReliefMesh(
  builder: RoadReliefBuilder, corridor: RoadReliefCorridor,
  tier: TierSpec, trackLength: number, parts: CorridorParts,
  canopyShade: RoadReliefOptions["canopyShade"]
): void {
  const startS = corridor.startFraction * trackLength;
  const endS = corridor.endFraction * trackLength;
  const meters = endS - startS;
  const rows = Math.max(2, Math.round(meters / tier.rowStep) + 1);
  const half = tier.columns;
  const offsets: number[] = [];
  for (let i = half.length - 1; i >= 1; i--) offsets.push(-half[i]);
  for (const o of half) offsets.push(o);
  const cols = offsets.length;
  const canopy = corridor.canopy ?? 0.6;
  const firstVertex = parts.relief.positions.length / 3;
  for (let r = 0; r < rows; r++) {
    const s = startS + (r / (rows - 1)) * meters;
    const frame = builder.frameAt(s);
    const endDistance = Math.min(s - startS, endS - s);
    const feather = smoothstep(0, 7, endDistance);
    for (let c = 0; c < cols; c++) {
      let offset = offsets[c];
      const abs = Math.abs(offset);
      // Edge breakup: the broken edge and shoulder columns wander
      // laterally along the corridor, driven surface stays true.
      if (abs > ROAD_HALF_WIDTH - 0.01 && abs < 7.2) {
        const wander = (fbm(s * 0.30, offset > 0 ? 4.4 : -4.4) - 0.5)
          * 0.20 * smoothstep(ROAD_HALF_WIDTH, 6.4, abs);
        offset += Math.sign(offset) * wander * feather;
      }
      const p = builder.point(frame, offset, feather);
      const shade = bakedShade(frame, offset, canopy * feather, canopyShade);
      const splat = splatWeights(frame, offset);
      parts.relief.vertex(
        p, offset / ROAD_HALF_WIDTH, s / ROAD_HALF_WIDTH, shade, splat
      );
    }
  }
  for (let r = 0; r < rows - 1; r++) {
    for (let c = 0; c < cols - 1; c++) {
      const a = firstVertex + r * cols + c;
      parts.relief.quad(a, a + 1, a + cols, a + cols + 1);
    }
  }
  parts.rows = rows;
  parts.meters = meters;
}

// Decal atlas cells, matching tools/generate_road_textures.py.
const ATLAS = {
  crack: [0, 0.5, 0.5, 1],
  patch: [0.5, 0.5, 1, 1],
  tarSeam: [0, 0, 0.5, 0.5],
  tireMark: [0.5, 0, 1, 0.5]
} as const;

// One ground hugging quad on the relief surface, subdivided roughly
// every 1.4 m with every vertex sampling its own station. Four corners
// alone chord cut crests and hairpins: a 17 m tire mark quad floated
// at the middle or buried its ends even with sampled corners.
function groundQuad(
  builder: RoadReliefBuilder, accum: GeoAccum,
  s: number, offset: number, length: number, width: number,
  yaw: number, uvRect: readonly number[],
  color: [number, number, number, number], lift = 0.012
): void {
  const cos = Math.cos(yaw);
  const sin = Math.sin(yaw);
  const alongSegs = Math.max(1, Math.min(16, Math.ceil(length / 1.4)));
  const acrossSegs = Math.max(1, Math.min(10, Math.ceil(width / 1.4)));
  const ids: number[][] = [];
  for (let i = 0; i <= alongSegs; i++) {
    ids.push([]);
    const along = (i / alongSegs - 0.5) * length;
    for (let j = 0; j <= acrossSegs; j++) {
      const across = (j / acrossSegs - 0.5) * width;
      const ds = along * cos - across * sin;
      const doff = along * sin + across * cos;
      const frame = builder.frameAt(s + ds);
      const p = builder.point(frame, offset + doff, 1, lift);
      const u = uvRect[0] + (i / alongSegs) * (uvRect[2] - uvRect[0]);
      const v = uvRect[1] + (j / acrossSegs) * (uvRect[3] - uvRect[1]);
      ids[i].push(accum.vertex(p, u, v, color));
    }
  }
  for (let i = 0; i < alongSegs; i++) {
    for (let j = 0; j < acrossSegs; j++) {
      accum.quad(ids[i][j], ids[i][j + 1], ids[i + 1][j], ids[i + 1][j + 1]);
    }
  }
}

// Irregular ground blob: a wobbled rim ring around a center vertex,
// UVs mapped as an ellipse inside the atlas cell and vertex alpha
// fading to zero at the rim. Repair patches, cracks and edge spill
// use this instead of a rectangle, so no decal ever reads as a square
// card with a hard border in the foreground.
function groundBlob(
  builder: RoadReliefBuilder, accum: GeoAccum,
  s: number, offset: number, length: number, width: number,
  yaw: number, uvRect: readonly number[],
  color: [number, number, number, number], seed: number, lift = 0.012
): void {
  const cos = Math.cos(yaw);
  const sin = Math.sin(yaw);
  const place = (along: number, across: number): SurfacePoint => {
    const ds = along * cos - across * sin;
    const doff = along * sin + across * cos;
    const frame = builder.frameAt(s + ds);
    return builder.point(frame, offset + doff, 1, lift);
  };
  const uMid = (uvRect[0] + uvRect[2]) / 2;
  const vMid = (uvRect[1] + uvRect[3]) / 2;
  const uHalf = (uvRect[2] - uvRect[0]) / 2;
  const vHalf = (uvRect[3] - uvRect[1]) / 2;
  const centerId = accum.vertex(place(0, 0), uMid, vMid, color);
  const segments = 12;
  // Mid ring at half radius: a centre to rim fan chord cuts a crest
  // or bank change across a 6 m patch, the mid vertices sample the
  // surface halfway out and carry half the alpha feather.
  const rings: number[][] = [];
  for (const ringF of [0.52, 1]) {
    const ring: number[] = [];
    for (let k = 0; k < segments; k++) {
      const angle = (k / segments) * Math.PI * 2;
      const wobble = 0.68 + fbm(
        Math.cos(angle) * 1.9 + seed * 7.3,
        Math.sin(angle) * 1.9 - seed * 3.1
      ) * 0.55;
      const along = Math.cos(angle) * length * 0.5 * wobble * ringF;
      const across = Math.sin(angle) * width * 0.5 * wobble * ringF;
      ring.push(accum.vertex(
        place(along, across),
        uMid + Math.cos(angle) * uHalf * 0.92 * ringF,
        vMid + Math.sin(angle) * vHalf * 0.92 * ringF,
        [color[0], color[1], color[2], color[3] * (1 - ringF)]
      ));
    }
    rings.push(ring);
  }
  for (let k = 0; k < segments; k++) {
    const next = (k + 1) % segments;
    accum.tri(centerId, rings[0][next], rings[0][k]);
    accum.quad(rings[0][k], rings[0][next], rings[1][k], rings[1][next]);
  }
}

function buildDecals(
  builder: RoadReliefBuilder, corridor: RoadReliefCorridor,
  tier: TierSpec, trackLength: number, rng: () => number,
  parts: CorridorParts
): void {
  const startS = corridor.startFraction * trackLength + 8;
  const endS = corridor.endFraction * trackLength - 8;
  const meters = endS - startS;
  const per100 = tier.decalScale;
  const place = (count: number, fn: (s: number) => void): void => {
    for (let i = 0; i < count; i++) fn(startS + rng() * meters);
  };
  // Cracks, denser near the edges where the shoulder lets go.
  const cracks = Math.round(meters / 100 * 44 * per100);
  place(cracks, (s) => {
    const edgeBias = rng() < 0.55;
    const offset = edgeBias
      ? Math.sign(rng() - 0.5) * (3.9 + rng() * 1.5)
      : (rng() - 0.5) * 8.4;
    const size = 1.8 + rng() * 2.8;
    groundBlob(builder, parts.decals, s, offset, size, size * 0.72,
      rng() * Math.PI, ATLAS.crack,
      [0.16, 0.16, 0.16, 0.62 + rng() * 0.32], rng() * 40);
    parts.counts.cracks++;
  });
  // Repair patches: elongated resurfacing blobs with feathered rims,
  // never rectangles. The old square patch read was the foreground
  // defect in the garage frame, so aspect, alpha and silhouette all
  // stay irregular and the tint stays close to the surrounding pour.
  const patches = Math.round(meters / 100 * 22 * per100);
  place(patches, (s) => {
    const offset = (rng() - 0.5) * 7.6;
    groundBlob(builder, parts.decals, s, offset,
      2.8 + rng() * 3.2, 1.3 + rng() * 1.3,
      (rng() - 0.5) * 0.4, ATLAS.patch,
      [0.62, 0.62, 0.62, 0.34 + rng() * 0.26], rng() * 40);
    parts.counts.patches++;
  });
  // Longitudinal tar seams along the lane joints plus transverse
  // construction joints, the lines a real resurfacing crew leaves.
  const tarLong = Math.round(meters / 100 * 16 * per100);
  place(tarLong, (s) => {
    const joint = [0, 2.75, -2.75, 5.1, -5.1][Math.floor(rng() * 5)];
    groundQuad(builder, parts.decals, s, joint + (rng() - 0.5) * 0.2,
      5 + rng() * 9, 0.55, 0, ATLAS.tarSeam,
      [1, 1, 1, 0.6 + rng() * 0.35]);
    parts.counts.tarSeams++;
  });
  for (let s = startS + 9; s < endS; s += 17 + rng() * 7) {
    groundQuad(builder, parts.decals, s, (rng() - 0.5) * 2,
      0.6, 9.6, Math.PI / 2, ATLAS.tarSeam, [1, 1, 1, 0.5]);
    parts.counts.tarSeams++;
  }
  // Tire marks where the curvature loads the car, following the ruts.
  const marks = Math.round(meters / 100 * 30 * per100);
  place(marks, (s) => {
    const frame = builder.frameAt(s);
    const side = frame.curvature >= 0 ? 1 : -1;
    const offset = side * (1.95 + rng() * 1.65);
    const markLen = 6 + rng() * 11;
    const markYaw = (rng() - 0.5) * 0.22;
    const markAlpha = 0.42 + rng() * 0.42;
    groundQuad(builder, parts.decals, s, offset,
      markLen, 1.15, markYaw, ATLAS.tireMark,
      [1, 1, 1, markAlpha]);
    // Paired stripe from the other axle track, slightly faded.
    groundQuad(builder, parts.decals, s + 0.4,
      offset + side * 1.55, markLen * 0.92, 1.05, markYaw,
      ATLAS.tireMark, [1, 1, 1, markAlpha * 0.72]);
    parts.counts.tireMarks += 2;
  });
  // Broken edge fragments: dark asphalt chunks spilled into the gravel.
  const fragments = Math.round(meters / 100 * 26 * per100);
  place(fragments, (s) => {
    const side = rng() < 0.5 ? -1 : 1;
    const offset = side * (ROAD_HALF_WIDTH + 0.15 + rng() * 0.85);
    const size = 0.4 + rng() * 0.9;
    groundBlob(builder, parts.decals, s, offset, size, size * 0.7,
      rng() * Math.PI, ATLAS.patch,
      [0.55, 0.53, 0.5, 0.55 + rng() * 0.3], rng() * 40, 0.008);
    parts.counts.edgeFragments++;
  });
}

// Worn paint as geometry: continuous edge lines and a dashed center
// line, alpha eroded by noise along their length so the paint reads
// driven over, not freshly sprayed.
function buildMarkings(
  builder: RoadReliefBuilder, corridor: RoadReliefCorridor,
  tier: TierSpec, trackLength: number, parts: CorridorParts
): void {
  const startS = corridor.startFraction * trackLength;
  const endS = corridor.endFraction * trackLength;
  const step = Math.max(0.7, tier.rowStep);
  const strip = (
    offset: number, width: number, dashOn: number, dashPeriod: number,
    tint: [number, number, number]
  ): void => {
    let prev: [number, number] | null = null;
    for (let s = startS; s <= endS; s += step) {
      const frame = builder.frameAt(s);
      const inDash = dashPeriod <= 0
        || ((s % dashPeriod) + dashPeriod) % dashPeriod < dashOn;
      const wear = 0.18 + fbm(s * 0.35, offset * 3.1) * 0.95
        + fbm(s * 0.045, offset * 7.0) * 0.35;
      const alpha = inDash ? clamp(wear, 0, 1) * 0.88 : 0;
      const ids: [number, number] = [0, 0];
      for (let side = 0; side < 2; side++) {
        const o = offset + (side === 0 ? -width / 2 : width / 2);
        const p = builder.point(frame, o, 1, 0.014);
        ids[side] = parts.markings.vertex(
          p, side === 0 ? 0.16 : 0.84, s / 3.2, [tint[0], tint[1], tint[2], alpha]
        );
      }
      if (prev) parts.markings.quad(prev[0], prev[1], ids[0], ids[1]);
      prev = ids;
    }
  };
  strip(-5.18, 0.15, 0, 0, [0.82, 0.81, 0.76]);
  strip(5.18, 0.15, 0, 0, [0.82, 0.81, 0.76]);
  // Japanese prefectural road centre line: solid yellow no passing
  // through the touge pass corridor, dashed white on the village
  // straight.
  if (corridor.name === "cedarPass") {
    strip(0, 0.15, 0, 0, [0.85, 0.62, 0.16]);
  } else {
    strip(0, 0.15, 3, 7.5, [0.82, 0.81, 0.76]);
  }

  // Start checker and grid slots, only on the corridor that wraps the
  // start line. This replaces the old world.ts flat opaque squares,
  // which floated over the crown and read as a checker patch in the
  // garage foreground. Paint here hugs the relief profile, each square
  // is subdivided with per vertex alpha erosion and feathered edges,
  // contrast is worn down toward the asphalt, and a few squares are
  // nearly gone, so it reads as old paint driven over for years.
  if (corridor.startFraction < 0 && corridor.endFraction > 0) {
    const rng = mulberry(777001);
    const square = 0.45;
    const subS = 3;
    const subO = 3;
    for (let row = 0; row < 2; row++) {
      const sCenter = (row - 1) * square;
      for (let cIdx = 0; cIdx < 24; cIdx++) {
        const oCenter = -5.175 + cIdx * square;
        const light = (row + cIdx) % 2 === 0;
        const tint: [number, number, number] = light
          ? [0.48, 0.47, 0.43] : [0.11, 0.11, 0.12];
        // Per square wear: most squares hold, some are nearly erased.
        const hold = rng() < 0.14 ? 0.16 + rng() * 0.18 : 0.46 + rng() * 0.32;
        const ids: number[][] = [];
        for (let a = 0; a <= subS; a++) {
          ids.push([]);
          for (let b = 0; b <= subO; b++) {
            const ds = (a / subS - 0.5) * square;
            const doff = (b / subO - 0.5) * square;
            const frame = builder.frameAt(sCenter + ds);
            const p = builder.point(frame, oCenter + doff, 1, 0.013);
            const edge = Math.min(
              a, subS - a, b, subO - b) / (Math.min(subS, subO) / 2);
            const feather = 0.35 + 0.65 * clamp(edge, 0, 1);
            const erosion = 0.45 + fbm(
              (sCenter + ds) * 6.5 + cIdx * 3.7,
              (oCenter + doff) * 6.5 - row * 5.1) * 0.85;
            const alpha = clamp(hold * feather * erosion, 0, 0.72);
            ids[a].push(parts.markings.vertex(
              p, 0.22 + (b / subO) * 0.56,
              0.3 + ((sCenter + ds) % 1) * 0.4,
              [tint[0], tint[1], tint[2], alpha]
            ));
          }
        }
        for (let a = 0; a < subS; a++) {
          for (let b = 0; b < subO; b++) {
            parts.markings.quad(
              ids[a][b], ids[a][b + 1], ids[a + 1][b], ids[a + 1][b + 1]);
          }
        }
        parts.startPaint.checkerSquares++;
      }
    }
    // Grid slots behind the line: worn outline strips on the profile.
    const slotStrip = (
      s0: number, s1: number, offset: number, width: number
    ): void => {
      let prev: [number, number] | null = null;
      const steps = Math.max(2, Math.round(Math.abs(s1 - s0) / 0.65));
      for (let i = 0; i <= steps; i++) {
        const s = s0 + (s1 - s0) * (i / steps);
        const frame = builder.frameAt(s);
        const wear = 0.3 + fbm(s * 0.8, offset * 4.3) * 0.55;
        const ids: [number, number] = [0, 0];
        for (let side = 0; side < 2; side++) {
          const o = offset + (side === 0 ? -width / 2 : width / 2);
          const p = builder.point(frame, o, 1, 0.013);
          ids[side] = parts.markings.vertex(
            p, side === 0 ? 0.25 : 0.75, s / 3.2,
            [0.56, 0.55, 0.50, clamp(wear, 0, 0.68)]
          );
        }
        if (prev) parts.markings.quad(prev[0], prev[1], ids[0], ids[1]);
        prev = ids;
      }
    };
    for (let slot = 0; slot < 6; slot++) {
      const sBack = -9 - slot * 7.5;
      const offset = slot % 2 ? 2.1 : -2.1;
      slotStrip(sBack - 2.6, sBack + 2.6, offset - 1.15, 0.12);
      slotStrip(sBack - 2.6, sBack + 2.6, offset + 1.15, 0.12);
      // Front bar across the slot, segmented over the crown.
      let prev: [number, number] | null = null;
      for (let i = 0; i <= 8; i++) {
        const o = offset - 1.22 + (i / 8) * 2.44;
        const wear = 0.3 + fbm(o * 2.1, slot * 7.7) * 0.55;
        const ids: [number, number] = [0, 0];
        for (let side = 0; side < 2; side++) {
          const s = sBack + 2.6 + (side === 0 ? -0.07 : 0.07);
          const frame = builder.frameAt(s);
          const p = builder.point(frame, o, 1, 0.013);
          ids[side] = parts.markings.vertex(
            p, 0.25 + side * 0.5, o / 3.2,
            [0.56, 0.55, 0.50, clamp(wear, 0, 0.68)]
          );
        }
        // Across step is the outer loop here, so quad order swaps to
        // keep the normal up: b across, c along.
        if (prev) parts.markings.quad(prev[0], ids[0], prev[1], ids[1]);
        prev = ids;
      }
      parts.startPaint.gridSlots++;
    }
  }
}

// Tire polish bands in the ruts plus puddles in the low spots. One
// glossy material: polish is dark and semi reflective, puddles are
// near mirror with a sky tint, both pick up the scene environment.
function buildPolish(
  builder: RoadReliefBuilder, corridor: RoadReliefCorridor,
  tier: TierSpec, trackLength: number, rng: () => number,
  parts: CorridorParts
): void {
  const startS = corridor.startFraction * trackLength;
  const endS = corridor.endFraction * trackLength;
  const step = Math.max(1.4, tier.rowStep * 2);
  for (const rut of [-3.6, -1.95, 1.95, 3.6]) {
    let prev: [number, number] | null = null;
    for (let s = startS; s <= endS; s += step) {
      const frame = builder.frameAt(s);
      // The polished line migrates toward the apex in a curve.
      const shift = clamp(frame.curvature * 26, -0.55, 0.55)
        * Math.sign(rut);
      const center = rut + shift;
      const strength = 0.10 + fbm(s * 0.06, rut * 2.2) * 0.20
        + Math.min(0.12, Math.abs(frame.curvature) * 3.2);
      const ids: [number, number] = [0, 0];
      for (let side = 0; side < 2; side++) {
        const o = center + (side === 0 ? -0.46 : 0.46);
        const p = builder.point(frame, o, 1, 0.010);
        ids[side] = parts.polish.vertex(
          p, side, s / 4, [0.05, 0.055, 0.06, strength]
        );
      }
      if (prev) parts.polish.quad(prev[0], prev[1], ids[0], ids[1]);
      prev = ids;
    }
  }
  // Wet drainage sheen along the channel bottom.
  for (const sideSign of [-1, 1]) {
    let prev: [number, number] | null = null;
    for (let s = startS; s <= endS; s += step) {
      const frame = builder.frameAt(s);
      const ids: [number, number] = [0, 0];
      for (let side = 0; side < 2; side++) {
        const o = sideSign * (8.15 + (side === 0 ? -0.34 : 0.34));
        const p = builder.point(frame, o, 1, 0.010);
        const alpha = 0.16 + fbm(s * 0.09, sideSign * 6.1) * 0.30;
        ids[side] = parts.polish.vertex(
          p, side, s / 4, [0.04, 0.05, 0.055, alpha]
        );
      }
      if (prev) parts.polish.quad(prev[0], prev[1], ids[0], ids[1]);
      prev = ids;
    }
  }
  // Puddles seated in rut and edge low spots. Small, elongated
  // along the rut, dished centre, dark wet halo feathering into
  // the asphalt. The old pass was a 14 segment fan up to 12 m long
  // with a pale opaque centre, which read as a floating half round
  // shape from the chase camera.
  const puddles = Math.max(3, Math.round((endS - startS) / 42));
  const rings: Array<{ f: number; lift: number; c: [number, number, number, number] }> = [
    { f: 0.0, lift: 0.004, c: [0.40, 0.53, 0.64, 0.80] },
    { f: 0.52, lift: 0.005, c: [0.32, 0.45, 0.56, 0.76] },
    { f: 0.80, lift: 0.007, c: [0.18, 0.28, 0.36, 0.64] },
    { f: 1.0, lift: 0.009, c: [0.07, 0.10, 0.12, 0.40] },
    { f: 1.24, lift: 0.010, c: [0.03, 0.035, 0.04, 0.18] },
    { f: 1.48, lift: 0.011, c: [0.03, 0.035, 0.04, 0.0] }
  ];
  for (let i = 0; i < puddles; i++) {
    const s = startS + 14 + rng() * (endS - startS - 28);
    const rut = [-3.6, -1.95, 1.95, 3.6, -4.9, 4.9][Math.floor(rng() * 6)];
    const radius = 0.42 + rng() * 0.5;
    const stretch = 1.5 + rng() * 0.9;
    const phaseA = rng() * Math.PI * 2;
    const phaseB = rng() * Math.PI * 2;
    const segments = 22;
    const ringIds: number[][] = [];
    for (let ring = 0; ring < rings.length; ring++) {
      const ids: number[] = [];
      for (let k = 0; k < segments; k++) {
        const angle = (k / segments) * Math.PI * 2;
        const wobble = 1 + Math.sin(angle * 2 + phaseA) * 0.20
          + Math.sin(angle * 3 + phaseB) * 0.13;
        const ds = Math.cos(angle) * radius * stretch * wobble * rings[ring].f;
        const doff = Math.sin(angle) * radius * 0.72 * wobble * rings[ring].f;
        const f2 = builder.frameAt(s + ds);
        const p = builder.point(f2, rut + doff, 1, rings[ring].lift);
        ids.push(parts.polish.vertex(
          p, 0.5 + Math.cos(angle) * 0.5 * rings[ring].f,
          0.5 + Math.sin(angle) * 0.5 * rings[ring].f, rings[ring].c));
      }
      ringIds.push(ids);
    }
    for (let ring = 0; ring < rings.length - 1; ring++) {
      for (let k = 0; k < segments; k++) {
        const next = (k + 1) % segments;
        if (ring === 0) {
          parts.polish.tri(ringIds[0][0], ringIds[1][next], ringIds[1][k]);
        } else {
          parts.polish.quad(
            ringIds[ring][k], ringIds[ring][next],
            ringIds[ring + 1][next], ringIds[ring + 1][k]);
        }
      }
    }
    parts.counts.puddles++;
  }
}

// Curb blocks on the loaded side of real curves and rumble ridges on
// the shoulder where drivers run wide. Both are merged boxes with
// weathered vertex color, grounded on the shoulder profile.
function buildCurb(
  builder: RoadReliefBuilder, corridor: RoadReliefCorridor,
  tier: TierSpec, trackLength: number, parts: CorridorParts
): void {
  if (!tier.rumble) return;
  const startS = corridor.startFraction * trackLength + 6;
  const endS = corridor.endFraction * trackLength - 6;
  const box = (
    s: number, offset: number, length: number, width: number,
    height: number, color: [number, number, number]
  ): void => {
    const corners: Array<[number, number]> = [
      [-length / 2, -width / 2], [-length / 2, width / 2],
      [length / 2, -width / 2], [length / 2, width / 2]
    ];
    const bottom: number[] = [];
    const top: number[] = [];
    for (const [ds, doff] of corners) {
      const frame = builder.frameAt(s + ds);
      const p = builder.point(frame, offset + doff, 1, -0.03);
      bottom.push(parts.curb.vertex(p, 0, 0,
        [color[0] * 0.55, color[1] * 0.55, color[2] * 0.55]));
      top.push(parts.curb.vertex(
        { x: p.x, y: p.y + height, z: p.z }, 0, 1, color
      ));
    }
    parts.curb.quad(top[0], top[1], top[2], top[3]);
    parts.curb.quad(bottom[0], top[0], bottom[2], top[2]);
    parts.curb.quad(top[1], bottom[1], top[3], bottom[3]);
    parts.curb.quad(bottom[0], bottom[1], top[0], top[1]);
    parts.curb.quad(top[2], top[3], bottom[2], bottom[3]);
  };
  let blockIndex = 0;
  for (let s = startS; s < endS; s += 1.25) {
    const frame = builder.frameAt(s);
    const curve = Math.abs(frame.curvature);
    if (curve < 0.0055) continue;
    const outside = frame.curvature >= 0 ? -1 : 1;
    if (curve >= 0.010) {
      // Apex curb on the outside, faded red and weathered white blocks.
      const red = blockIndex % 2 === 0;
      const fade = 0.72 + fbm(s * 0.4, 2.2) * 0.42
        + hash2(blockIndex * 3.7, 8.1) * 0.14;
      // Per block hue drift and moss creep on the shaded end, so
      // the curb run reads as weathered individual blocks instead
      // of alternating toy bricks.
      const moss = hash2(blockIndex * 7.9, 2.4) * 0.16;
      const color: [number, number, number] = red
        ? [0.50 * fade, (0.16 + moss * 0.4) * fade, 0.12 * fade]
        : [0.76 * fade, (0.74 + moss * 0.3) * fade, 0.68 * fade];
      box(s, outside * 5.88, 1.22, 0.30, 0.095, color);
      parts.curbBlocks++;
      blockIndex++;
    } else {
      // Rumble ridges both shoulders on the approach to a curve.
      for (const side of [-1, 1]) {
        const shade = 0.30 + fbm(s * 0.8, side * 3.3) * 0.12;
        box(s, side * 5.92, 0.34, 0.52, 0.028,
          [shade, shade * 0.97, shade * 0.92]);
        parts.rumbleRidges++;
      }
    }
  }
}

// ---------------------------------------------------------------------
// Materials. The relief material is a MeshStandardMaterial with a
// three layer splat injected: photographic asphalt by spline UV,
// gravel shoulder and dirt grass by world XZ, wetness from the splat
// alpha channel pulling roughness down in the drainage and ruts.
// ---------------------------------------------------------------------

function placeholderTexture(r: number, g: number, b: number): THREE.Texture {
  // A canvas backed Texture, not a DataTexture: the loader swaps the
  // real image into this texture when it arrives, and the DataTexture
  // upload path would keep reading the 1x1 data buffer instead.
  if (typeof document !== "undefined") {
    const canvas = document.createElement("canvas");
    canvas.width = 4;
    canvas.height = 4;
    const ctx = canvas.getContext("2d");
    if (ctx) {
      ctx.fillStyle = `rgb(${r},${g},${b})`;
      ctx.fillRect(0, 0, 4, 4);
    }
    const texture = new THREE.CanvasTexture(canvas);
    texture.wrapS = THREE.RepeatWrapping;
    texture.wrapT = THREE.RepeatWrapping;
    return texture;
  }
  const data = new Uint8Array([r, g, b, 255]);
  const texture = new THREE.DataTexture(data, 1, 1);
  texture.wrapS = THREE.RepeatWrapping;
  texture.wrapT = THREE.RepeatWrapping;
  texture.needsUpdate = true;
  return texture;
}

interface RoadTextures {
  asphaltColor: THREE.Texture;
  asphaltNormal: THREE.Texture;
  asphaltRough: THREE.Texture;
  shoulderColor: THREE.Texture;
  shoulderNormal: THREE.Texture;
  grassDirtColor: THREE.Texture;
  decalAtlas: THREE.Texture;
  marking: THREE.Texture;
  all: THREE.Texture[];
  ready: Promise<void>;
}

function loadRoadTextures(baseUrl: string, anisotropy: number): RoadTextures {
  const loader = new THREE.TextureLoader();
  const jobs: Array<Promise<void>> = [];
  // Surface photographs come from the seamless jp-v1 nature
  // pack; the painted decal atlas and marking strip stay in
  // jp-v1 road, where their authored cells already tile cleanly.
  const make = (
    file: string, srgb: boolean, placeholder: THREE.Texture,
    pack = "jp-v1/nature"
  ): THREE.Texture => {
    const texture: THREE.Texture = placeholder;
    texture.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    texture.anisotropy = anisotropy;
    jobs.push(new Promise<void>((resolve) => {
      if (file.endsWith(".ktx2")) {
        void loadCompressedTextureInto(
          texture, `${baseUrl}assets/${pack}/${file}`,
          { srgb, repeat: !file.includes("atlas"), anisotropy }
        ).then(() => resolve());
        return;
      }
      loader.load(
        `${baseUrl}assets/${pack}/${file}`,
        (loaded) => {
          texture.image = loaded.image;
          texture.needsUpdate = true;
          resolve();
        },
        undefined,
        () => resolve()
      );
    }));
    return texture;
  };
  const asphaltColor = make("asphalt-color.ktx2", true,
    placeholderTexture(52, 54, 56));
  const asphaltNormal = make("asphalt-normal.webp", false,
    placeholderTexture(128, 128, 255));
  const asphaltRough = make("asphalt-rough.webp", false,
    placeholderTexture(235, 235, 235));
  const shoulderColor = make("shoulder-color.ktx2", true,
    placeholderTexture(112, 96, 74));
  const shoulderNormal = make("shoulder-normal.webp", false,
    placeholderTexture(128, 128, 255));
  const grassDirtColor = make("grassdirt-color.ktx2", true,
    placeholderTexture(74, 88, 52));
  const decalAtlas = make("decal-atlas.ktx2", true,
    placeholderTexture(0, 0, 0), "jp-v1/road");
  decalAtlas.wrapS = THREE.ClampToEdgeWrapping;
  decalAtlas.wrapT = THREE.ClampToEdgeWrapping;
  const marking = make("marking-worn.ktx2", true,
    placeholderTexture(220, 216, 200), "jp-v1/road");
  return {
    asphaltColor, asphaltNormal, asphaltRough, shoulderColor,
    shoulderNormal, grassDirtColor, decalAtlas, marking,
    all: [asphaltColor, asphaltNormal, asphaltRough, shoulderColor,
      shoulderNormal, grassDirtColor, decalAtlas, marking],
    ready: Promise.all(jobs).then(() => undefined)
  };
}

function reliefMaterial(textures: RoadTextures): THREE.MeshStandardMaterial {
  const material = new THREE.MeshStandardMaterial({
    map: textures.asphaltColor,
    normalMap: textures.asphaltNormal,
    roughnessMap: textures.asphaltRough,
    roughness: 1,
    metalness: 0,
    vertexColors: true,
    envMapIntensity: 0.42,
    polygonOffset: true,
    polygonOffsetFactor: -2,
    polygonOffsetUnits: -2
  });
  material.normalScale.set(0.85, 0.85);
  material.onBeforeCompile = (shader) => {
    shader.uniforms.uShoulderMap = { value: textures.shoulderColor };
    shader.uniforms.uShoulderNormalMap = { value: textures.shoulderNormal };
    shader.uniforms.uGrassDirtMap = { value: textures.grassDirtColor };
    shader.vertexShader = shader.vertexShader
      .replace(
        "#include <common>",
        `#include <common>
         attribute vec4 aSplat;
         varying vec4 vSplat;
         varying vec3 vRoadWorld;`
      )
      .replace(
        "#include <begin_vertex>",
        `#include <begin_vertex>
         vSplat = aSplat;
         vRoadWorld = (modelMatrix * vec4(position, 1.0)).xyz;`
      );
    shader.fragmentShader = shader.fragmentShader
      .replace(
        "#include <common>",
        `#include <common>
         uniform sampler2D uShoulderMap;
         uniform sampler2D uShoulderNormalMap;
         uniform sampler2D uGrassDirtMap;
         varying vec4 vSplat;
         varying vec3 vRoadWorld;
         float arcaRoadHash(vec2 p) {
           return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
         }
         float arcaRoadNoise(vec2 p) {
           vec2 i = floor(p);
           vec2 f = fract(p);
           vec2 u = f * f * (3.0 - 2.0 * f);
           return mix(mix(arcaRoadHash(i), arcaRoadHash(i + vec2(1.0, 0.0)), u.x),
             mix(arcaRoadHash(i + vec2(0.0, 1.0)),
               arcaRoadHash(i + vec2(1.0, 1.0)), u.x), u.y);
         }
         float arcaRoadFbm(vec2 p) {
           return arcaRoadNoise(p) * 0.62
             + arcaRoadNoise(p * 2.37 + 5.1) * 0.38;
         }
         // Mirrored repeat sampling with explicit derivatives.
         // Loose surfaces tile by mirror so no seam can rule a
         // line down the shoulder, and the derivative sign flips
         // with the mirror parity so mip selection and anisotropy
         // stay correct across the mirror axis instead of
         // collapsing to the coarsest level there.
         vec2 arcaMirrorUv(vec2 uv) {
           vec2 m = mod(uv, 2.0);
           return mix(m, 2.0 - m, step(1.0, m));
         }
         vec4 arcaMirrorSample(sampler2D tex, vec2 uv) {
           vec2 signFlip = 1.0 - 2.0 * mod(floor(uv), 2.0);
           return textureGrad(tex, arcaMirrorUv(uv),
             dFdx(uv) * signFlip, dFdy(uv) * signFlip);
         }`
      )
      .replace(
        "#include <map_fragment>",
        `#ifdef USE_MAP
           vec4 asphaltTexel = texture2D(map, vMapUv);
           vec4 shoulderTexel = arcaMirrorSample(uShoulderMap, vRoadWorld.xz / 3.1);
           vec4 grassTexel = arcaMirrorSample(uGrassDirtMap, vRoadWorld.xz / 4.3);
           // Per layer gains match the game exposure chain: the CC0
           // photographic bases sit dark in linear space, shoulder
           // and grass need the most lift to read at chase distance.
           vec3 shoulderColor = mix(shoulderTexel.rgb,
             vec3(dot(shoulderTexel.rgb, vec3(0.333))), 0.38);
           // Second rotated asphalt scale breaks the 11 m tile
           // repeat that made the foreground one smooth plane.
           vec2 roadUv2 = vec2(vMapUv.x * 0.83 - vMapUv.y * 0.55,
             vMapUv.x * 0.55 + vMapUv.y * 0.83) * 2.63 + 0.37;
           vec3 asphalt2 = texture2D(map, roadUv2).rgb;
           vec3 asphaltCol = mix(asphaltTexel.rgb, asphalt2, 0.42) * 1.12;
           float roadS = vMapUv.y * 5.55;
           float roadOff = abs(vMapUv.x * 5.55);
           float roadCam = length(cameraPosition - vRoadWorld);
           // Pour bands and resurfacing runs along the corridor,
           // feathered over metres, never a hard transverse line.
           float pour = arcaRoadFbm(vec2(roadS * 0.028, vMapUv.x * 1.7));
           asphaltCol *= 0.88 + pour * 0.26;
           asphaltCol = mix(asphaltCol, asphaltCol * vec3(1.05, 1.0, 0.92),
             smoothstep(0.58, 0.82, pour) * 0.35);
           // Elongated wear patches and tar rich repairs.
           float wearPatch = arcaRoadFbm(vec2(roadS * 0.11,
             vMapUv.x * 2.9 + 4.0));
           asphaltCol *= 1.0 - smoothstep(0.56, 0.86, wearPatch) * 0.24;
           asphaltCol *= 1.0 + smoothstep(0.40, 0.18, wearPatch) * 0.10;
           // Hairline crack network, near and mid distance only.
           float crackField = arcaRoadNoise(vec2(roadS * 0.85,
             vMapUv.x * 7.5));
           float crackLine = smoothstep(0.035, 0.0,
             abs(crackField - 0.52)) * smoothstep(85.0, 30.0, roadCam);
           asphaltCol *= 1.0 - crackLine * 0.38;
           float crackField2 = arcaRoadNoise(vec2(roadS * 0.34 + 9.0,
             vMapUv.x * 3.1 - 6.0));
           asphaltCol *= 1.0 - smoothstep(0.025, 0.0,
             abs(crackField2 - 0.47)) * smoothstep(120.0, 45.0, roadCam) * 0.30;
           // Aggregate speckle in the foreground, fading with range
           // so it never shimmers at distance.
           float agg = arcaRoadNoise(vRoadWorld.xz * 14.0);
           float aggAmt = smoothstep(42.0, 12.0, roadCam);
           asphaltCol *= 1.0 + (agg - 0.5) * 0.30 * aggAmt;
           asphaltCol = mix(asphaltCol,
             asphaltCol * vec3(1.10, 1.05, 0.94),
             smoothstep(0.78, 0.95, agg) * aggAmt * 0.5);
           // Rut polish darkening plus damp sheen pools in the
           // wheel tracks, registered to the profile ruts.
           float rutBand = exp(-pow((roadOff - 1.95) / 0.48, 2.0))
             + exp(-pow((roadOff - 3.6) / 0.48, 2.0));
           float dampPool = smoothstep(0.55, 0.85,
             arcaRoadFbm(vec2(roadS * 0.07, vMapUv.x * 2.2 + 11.0)));
           asphaltCol *= 1.0 - clamp(rutBand, 0.0, 1.0)
             * (0.10 + dampPool * 0.20);
           // Dust wash and gravel spill streaks across the edge
           // into the shoulder, so the blend is a gradient with
           // direction, not a ruled boundary.
           float spill = arcaRoadFbm(vec2(roadS * 0.16,
             vMapUv.x * 4.5 - 3.0));
           float edgeZone = smoothstep(4.3, 5.6, roadOff)
             * smoothstep(7.6, 6.0, roadOff);
           vec3 spillCol = mix(asphaltCol,
             vec3(0.30, 0.25, 0.18), 0.55);
           asphaltCol = mix(asphaltCol, spillCol,
             edgeZone * smoothstep(0.48, 0.82, spill) * 0.55);
           shoulderColor *= 0.86 + arcaRoadFbm(vRoadWorld.xz * 0.22) * 0.34;
           shoulderColor = mix(shoulderColor,
             shoulderColor * vec3(0.82, 0.94, 0.76),
             smoothstep(0.55, 0.85,
               arcaRoadFbm(vRoadWorld.xz * 0.09 + 7.0)) * 0.45);
           // Micro aggregate grain on the loose registers,
           // footprint faded like the terrain grade so stones
           // model at chase distance and vanish before aliasing.
           float roadFoot = max(length(dFdx(vRoadWorld.xz)),
             length(dFdy(vRoadWorld.xz)));
           float roadGrainFade = smoothstep(0.5, 0.14, roadFoot)
             * smoothstep(80.0, 28.0, roadCam);
           float roadGrain = arcaRoadNoise(vRoadWorld.xz * 8.9 + 3.3) * 0.62
             + arcaRoadNoise(vRoadWorld.xz * 23.7 - 6.1) * 0.38;
           shoulderColor *= 1.0 + (roadGrain - 0.5) * 0.34 * roadGrainFade;
           // Sand and silt spill washed across the shoulder crest,
           // elongated along travel, pale but never a clean band.
           float silt = smoothstep(0.56, 0.86,
             arcaRoadFbm(vec2(roadS * 0.13, vMapUv.x * 3.4 + 8.8)))
             * smoothstep(5.4, 6.6, roadOff)
             * smoothstep(9.2, 7.4, roadOff);
           shoulderColor = mix(shoulderColor,
             vec3(0.34, 0.29, 0.21) * (0.85 + roadGrain * 0.3),
             silt * 0.42);
           // Leaf litter flecks drifted onto the grass dirt blend
           // and the drainage lip, denser where canopy closes in.
           float litterFleck = smoothstep(0.84, 0.97,
               arcaRoadNoise(vRoadWorld.xz * 10.3 + 17.7))
             * roadGrainFade;
           vec3 grassCol = grassTexel.rgb * 1.45;
           grassCol *= 1.0 + (roadGrain - 0.5) * 0.22 * roadGrainFade;
           grassCol = mix(grassCol, vec3(0.26, 0.19, 0.09),
             litterFleck * 0.5);
           shoulderColor = mix(shoulderColor, vec3(0.24, 0.18, 0.09),
             litterFleck * smoothstep(7.2, 8.6, roadOff) * 0.45);
           vec3 splatColor = asphaltCol * vSplat.x
             + shoulderColor * 1.28 * vSplat.y
             + grassCol * vSplat.z;
           diffuseColor.rgb *= splatColor;
         #endif`
      )
      .replace(
        "#include <roughnessmap_fragment>",
        `float roughnessFactor = roughness;
         #ifdef USE_ROUGHNESSMAP
           vec4 texelRoughness = texture2D(roughnessMap, vRoughnessMapUv);
           roughnessFactor *= texelRoughness.g;
         #endif
         roughnessFactor = mix(roughnessFactor, 0.97,
           clamp(vSplat.y + vSplat.z, 0.0, 1.0));
         float roadRutR = exp(-pow((abs(vMapUv.x * 5.55) - 1.95) / 0.5, 2.0))
           + exp(-pow((abs(vMapUv.x * 5.55) - 3.6) / 0.5, 2.0));
         float roadDampR = smoothstep(0.55, 0.85,
           arcaRoadFbm(vec2(vMapUv.y * 5.55 * 0.07, vMapUv.x * 2.2 + 11.0)));
         roughnessFactor = clamp(
           roughnessFactor - vSplat.w * 0.34
             - clamp(roadRutR, 0.0, 1.0) * (0.10 + roadDampR * 0.38)
             * vSplat.x, 0.22, 1.0);`
      )
      .replace(
        "#include <normal_fragment_maps>",
        `#ifdef USE_NORMALMAP_TANGENTSPACE
           vec3 asphaltN = texture2D(normalMap, vNormalMapUv).xyz * 2.0 - 1.0;
           vec3 shoulderN = arcaMirrorSample(uShoulderNormalMap,
             vRoadWorld.xz / 3.1).xyz * 2.0 - 1.0;
           // Mirror parity flips the tangent slope sign; without
           // this every second shoulder tile lights from the
           // wrong side and the mirror axis prints as a crease.
           vec2 shoulderParity = 1.0
             - 2.0 * mod(floor(vRoadWorld.xz / 3.1), 2.0);
           shoulderN.xy *= shoulderParity;
           vec3 mapN = asphaltN * vSplat.x + shoulderN * vSplat.y
             + vec3(0.0, 0.0, 1.0) * vSplat.z;
           mapN.xy *= normalScale * (0.28 + 0.72 * max(vSplat.x, vSplat.y));
           normal = normalize(tbn * mapN);
         #endif`
      );
  };
  material.customProgramCacheKey = () => "arca-road-relief-splat-v3";
  return material;
}

export function createRoadRelief(
  options: RoadReliefOptions = {}
): RoadRelief {
  const quality = options.quality ?? "high";
  const tier = tierSpec(quality);
  const samples = options.samples ?? TRACK_SAMPLES;
  const trackLength = options.trackLength ?? TRACK_LENGTH;
  const corridors = options.corridors ?? ROAD_RELIEF_DEFAULT_CORRIDORS;
  const base = options.baseUrl
    ?? (import.meta.env.BASE_URL.endsWith("/")
      ? import.meta.env.BASE_URL
      : `${import.meta.env.BASE_URL}/`);
  // The road is the one surface always seen at a grazing angle,
  // so it keeps a 12x anisotropy floor on High and Ultra even
  // when the world tier passes 8 for the general texture set.
  // Grazing asphalt and shoulder at 8x smeared into one smooth
  // plane past about 30 m, which read as flat plastic.
  const anisotropy = Math.max(options.anisotropy ?? 0,
    quality === "ultra" ? 16 : quality === "high" ? 12
      : tier.anisotropy);
  const spline = new Spline(samples, trackLength);
  const builder = new RoadReliefBuilder(spline, options);
  const textures = loadRoadTextures(base, anisotropy);
  const rng = mulberry(options.seed ?? 20261226);

  const materials = {
    relief: reliefMaterial(textures),
    decals: new THREE.MeshStandardMaterial({
      map: textures.decalAtlas, transparent: true, depthWrite: false,
      vertexColors: true, roughness: 0.92, metalness: 0,
      envMapIntensity: 0.4,
      polygonOffset: true, polygonOffsetFactor: -4, polygonOffsetUnits: -4
    }),
    markings: new THREE.MeshStandardMaterial({
      map: textures.marking, transparent: true, depthWrite: false,
      vertexColors: true, roughness: 0.78, metalness: 0,
      envMapIntensity: 0.45,
      polygonOffset: true, polygonOffsetFactor: -3, polygonOffsetUnits: -3
    }),
    polish: new THREE.MeshStandardMaterial({
      transparent: true, depthWrite: false, vertexColors: true,
      roughness: 0.30, metalness: 0, envMapIntensity: 0.95,
      polygonOffset: true, polygonOffsetFactor: -5, polygonOffsetUnits: -5
    }),
    curb: new THREE.MeshStandardMaterial({
      vertexColors: true, roughness: 0.88, metalness: 0,
      envMapIntensity: 0.4, side: THREE.DoubleSide
    })
  };

  const group = new THREE.Group();
  group.name = "roadRelief";
  const geometries: THREE.BufferGeometry[] = [];
  const trianglesByPart: Record<string, number> = {
    relief: 0, decals: 0, markings: 0, polish: 0, curb: 0
  };
  const totalCounts: RoadReliefStats["decals"] = {
    cracks: 0, patches: 0, tarSeams: 0, tireMarks: 0,
    edgeFragments: 0, puddles: 0
  };
  let curbBlocks = 0;
  let rumbleRidges = 0;
  const startPaint: RoadReliefStats["startPaint"] = {
    checkerSquares: 0, gridSlots: 0
  };
  let draws = 0;
  const corridorStats: RoadReliefStats["corridors"] = [];
  const cullMeshes: Array<{
    mesh: THREE.Mesh; center: THREE.Vector3; radius: number;
  }> = [];

  for (const corridor of corridors) {
    const parts: CorridorParts = {
      relief: new GeoAccum(3, true),
      decals: new GeoAccum(4),
      markings: new GeoAccum(4),
      polish: new GeoAccum(4),
      curb: new GeoAccum(3),
      rows: 0,
      meters: 0,
      counts: { cracks: 0, patches: 0, tarSeams: 0, tireMarks: 0,
        edgeFragments: 0, puddles: 0 },
      startPaint: { checkerSquares: 0, gridSlots: 0 },
      curbBlocks: 0,
      rumbleRidges: 0
    };
    buildReliefMesh(builder, corridor, tier, trackLength, parts,
      options.canopyShade);
    buildDecals(builder, corridor, tier, trackLength, rng, parts);
    buildMarkings(builder, corridor, tier, trackLength, parts);
    buildPolish(builder, corridor, tier, trackLength, rng, parts);
    buildCurb(builder, corridor, tier, trackLength, parts);
    corridorStats.push({
      name: corridor.name, meters: parts.meters, rows: parts.rows
    });
    for (const key of Object.keys(totalCounts) as Array<
      keyof RoadReliefStats["decals"]>) {
      totalCounts[key] += parts.counts[key];
    }
    curbBlocks += parts.curbBlocks;
    rumbleRidges += parts.rumbleRidges;
    startPaint.checkerSquares += parts.startPaint.checkerSquares;
    startPaint.gridSlots += parts.startPaint.gridSlots;
    const partList: Array<[string, GeoAccum, THREE.Material, number]> = [
      ["relief", parts.relief, materials.relief, 0],
      ["decals", parts.decals, materials.decals, 2],
      ["markings", parts.markings, materials.markings, 2],
      ["polish", parts.polish, materials.polish, 3],
      ["curb", parts.curb, materials.curb, 0]
    ];
    for (const [name, accum, material, renderOrder] of partList) {
      if (accum.triangles === 0) continue;
      const geometry = accum.build();
      geometries.push(geometry);
      const mesh = new THREE.Mesh(geometry, material);
      mesh.name = `roadRelief-${corridor.name}-${name}`;
      mesh.receiveShadow = true;
      mesh.castShadow = false;
      mesh.renderOrder = renderOrder;
      mesh.matrixAutoUpdate = false;
      mesh.frustumCulled = true;
      group.add(mesh);
      if (geometry.boundingSphere) {
        cullMeshes.push({
          mesh, center: geometry.boundingSphere.center.clone(),
          radius: geometry.boundingSphere.radius
        });
      }
      trianglesByPart[name] += accum.triangles;
      draws++;
    }
  }

  const textureBytes = TEXTURE_FILES.reduce((sum, t) => sum + t.bytes, 0);
  const textureGpuBytes = Math.round(TEXTURE_FILES.reduce(
    (sum, t) => sum + t.w * t.h * 4 * 4 / 3, 0));
  const stats: RoadReliefStats = {
    quality,
    corridors: corridorStats,
    columns: tier.columns.length * 2 - 1,
    rowStepMeters: tier.rowStep,
    draws,
    drawsPerCorridor: corridors.length ? draws / corridors.length : 0,
    triangles: Object.values(trianglesByPart)
      .reduce((sum, v) => sum + v, 0),
    trianglesByPart,
    decals: totalCounts,
    startPaint,
    curbBlocks,
    rumbleRidges,
    textureBytes,
    textureGpuBytes
  };

  let time = 0;
  return {
    group,
    stats,
    ready: textures.ready,
    update: (dtSeconds: number, focus?: { x: number; z: number }) => {
      time += dtSeconds;
      materials.polish.envMapIntensity = 0.92 + Math.sin(time * 0.7) * 0.08;
      if (focus) {
        for (const entry of cullMeshes) {
          const dist = Math.hypot(focus.x - entry.center.x,
            focus.z - entry.center.z) - entry.radius;
          entry.mesh.visible = dist < 430;
        }
      }
    },
    dispose: () => {
      for (const geometry of geometries) geometry.dispose();
      for (const material of Object.values(materials)) material.dispose();
      for (const texture of textures.all) texture.dispose();
      group.clear();
    }
  };
}
