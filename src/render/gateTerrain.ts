import * as THREE from "three";
import { TRACK_LENGTH, TRACK_SAMPLES, type TrackSample } from "../sim/track.js";
import type { QualityName } from "../sim/quality.js";
import {
  applyGroundBlend,
  type GroundKind,
  type SliceTextures,
  type SurfaceSet,
  type WorldTextures
} from "./textures.js";
import { clamp, fbm2, lerp, mulberry, smoothstep, valueNoise2 } from "./worldGeometry.js";

// Gate sector terrain overlay for Karang Selatan.
//
// The authored gate sectors (spawn, harbor, coffee, hairpin) replaced old
// procedural dressing with placed models, but the landform itself stayed
// smooth: a tan olive wall behind the coffee rows, a dark smooth slope over
// the hairpin, an empty harbor foreground and a flat spawn. This module
// dresses that landform with original procedural geometry only:
//
// - spline following cut bank terraces on both coffee walls, with ledged
//   strata risers, grass treads, soil rows and a plateau skin that carries
//   coffee row striping into backdrop relief;
// - a bench quantized relief skin over the hairpin inland slope plus
//   outcrop ribs, and a patchwork skin down the falling coast bank;
// - harbor and spawn foreground patchwork (concrete, dirt, gravel, grass),
//   drainage channels, slab joints and quay edge detail;
// - erosion gullies as dark inset ribbons with sediment fans, talus and
//   scree rocks, retaining wall cap blocks and grass tufts, all instanced.
//
// Everything merges into a handful of meshes per sector and material class.
// No external assets. Vertex colors carry the registers, so the module works
// with the existing texture sets, with caller supplied materials, or bare.
//
// Winding note: profile columns run away from the road. For the right side
// (positive lateral) triangles wind a, b, c so normals face up and toward
// the road; the left side flips. Materials are double sided as a safety net
// for terrace undersides seen from the plateau, not as a substitute for
// correct winding.

export interface GateTerrainTextureSets {
  cliff?: SurfaceSet;
  ground?: SurfaceSet;
  rock?: SurfaceSet;
  basalt?: SurfaceSet;
  concrete?: SurfaceSet;
  dirt?: SurfaceSet;
  gravel?: SurfaceSet;
  grassAlpha?: THREE.Texture;
}

export interface GateTerrainMaterials {
  cliff?: THREE.Material;
  ground?: THREE.Material;
  dirt?: THREE.Material;
  basalt?: THREE.Material;
  dark?: THREE.Material;
  rock?: THREE.Material;
  block?: THREE.Material;
  grass?: THREE.Material;
}

export interface GateTerrainDeps {
  /** World terrain height function, for example terrainHeight from world.ts. */
  terrainHeight: (x: number, z: number) => number;
  /** Track samples in arc length order. Defaults to TRACK_SAMPLES. */
  samples?: readonly TrackSample[];
  /** Track length in metres. Defaults to TRACK_LENGTH. */
  trackLength?: number;
  /** Quality tier name. Scales instance density and ribbon step. */
  quality?: QualityName | string;
  /** Individual texture sets. Takes precedence over the bundles below. */
  textures?: GateTerrainTextureSets;
  worldTextures?: WorldTextures;
  sliceTextures?: SliceTextures;
  /**
   * Optional material overrides. Supplied materials should use vertexColors
   * (the existing cliff and slice ground materials already do). When a
   * material carries a map, vertex colors act as tints near 1; without a map
   * they carry the full surface color.
   */
  materials?: GateTerrainMaterials;
}

export interface GateTerrainSectorStats {
  meshes: number;
  triangles: number;
}

export interface GateTerrainStats {
  meshes: number;
  /** Merged triangles plus instanced geometry triangles times count. */
  triangles: number;
  instances: number;
  /** One draw per mesh, shadow pass excluded. */
  drawCalls: number;
  quality: string;
  sectors: Record<string, GateTerrainSectorStats>;
}

export interface GateTerrainOverlay {
  group: THREE.Group;
  stats: GateTerrainStats;
}

// Gate sector fractions, matching the authored gate inventory in world.ts.
// Ribbons feather a little past the cores so terrace height morphs back
// into the plain terrain skin instead of ending in a shell edge.
const SECTORS = {
  spawnHarbor: { start: -0.058, end: 0.142 },
  coffee: { start: 0.368, end: 0.487 },
  hairpin: { start: 0.474, end: 0.737 }
} as const;

type RGB = [number, number, number];
type BuilderKind = "cliff" | "ground" | "dirt" | "basalt" | "dark";
type BuilderSet = Record<BuilderKind, GeoBuilder>;

interface Pal {
  /** Tint multiplier used when the material has a color map. */
  t: RGB;
  /** Full surface color used when the material has no map. */
  h: number;
}

const PAL = {
  strataLight: { t: [1.12, 1.1, 0.98], h: 0x8a7f68 },
  strataMid: { t: [0.96, 0.96, 0.88], h: 0x71685a },
  strataDark: { t: [0.76, 0.74, 0.7], h: 0x5d554b },
  moss: { t: [0.58, 0.88, 0.52], h: 0x4d6b3a },
  benchGrass: { t: [0.8, 1.0, 0.68], h: 0x55763c },
  coffeeRow: { t: [0.52, 0.84, 0.52], h: 0x33582f },
  soil: { t: [0.76, 0.68, 0.56], h: 0x5f4f3a },
  talus: { t: [0.98, 0.92, 0.82], h: 0x857763 },
  groveDark: { t: [0.52, 0.78, 0.52], h: 0x2f5230 },
  groveOlive: { t: [0.72, 0.94, 0.6], h: 0x4f7038 },
  scrub: { t: [0.94, 1.0, 0.68], h: 0x71804a },
  rockOutcrop: { t: [0.96, 0.94, 0.88], h: 0x6f6a5e },
  concrete: { t: [1.04, 1.02, 0.98], h: 0x8f8b7f },
  concreteDark: { t: [0.8, 0.8, 0.78], h: 0x6d6a61 },
  gravel: { t: [0.94, 0.9, 0.82], h: 0x7a7060 },
  dirtPatch: { t: [0.78, 0.72, 0.6], h: 0x655741 },
  grassPatch: { t: [0.84, 1.02, 0.7], h: 0x5c7f3e },
  dryGrass: { t: [1.02, 1.04, 0.72], h: 0x7d8448 },
  basalt: { t: [0.98, 0.98, 0.98], h: 0x55504a },
  darkWet: { t: [0.34, 0.38, 0.32], h: 0x2c2f26 },
  sediment: { t: [1.04, 0.94, 0.76], h: 0x8a7558 }
} as const satisfies Record<string, Pal>;

const _tmpColor = new THREE.Color();
function hexRgb(hex: number): RGB {
  _tmpColor.setHex(hex);
  return [_tmpColor.r, _tmpColor.g, _tmpColor.b];
}

function resolvePal(pal: Pal, textured: boolean): RGB {
  return textured ? [pal.t[0], pal.t[1], pal.t[2]] : hexRgb(pal.h);
}

function mixRgb(a: RGB, b: RGB, t: number): RGB {
  return [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)];
}

function scaleRgb(a: RGB, k: number): RGB {
  return [a[0] * k, a[1] * k, a[2] * k];
}

function hash2(x: number, y: number): number {
  const v = Math.sin(x * 127.1 + y * 311.7) * 43758.5453;
  return v - Math.floor(v);
}

interface Vtx {
  x: number;
  y: number;
  z: number;
  c: RGB;
  u: number;
  v: number;
  /**
   * Ground blend data: road distance metres, moisture 0..1, baked
   * AO, layer bias (+1 scree lead, -1 planted lead). Sites that do
   * not set it get a neutral far from road default in GeoBuilder.
   */
  g?: readonly [number, number, number, number];
}

/** Merged indexed geometry accumulator with vertex colors and uvs. */
class GeoBuilder {
  private pos: number[] = [];
  private col: number[] = [];
  private uv: number[] = [];
  private gnd: number[] = [];
  private idx: number[] = [];

  get empty(): boolean {
    return this.idx.length === 0;
  }

  get triangles(): number {
    return this.idx.length / 3;
  }

  private push(v: Vtx): number {
    const i = this.pos.length / 3;
    this.pos.push(v.x, v.y, v.z);
    this.col.push(v.c[0], v.c[1], v.c[2]);
    this.uv.push(v.u, v.v);
    const g = v.g ?? [40, 0.45, 1, 0];
    this.gnd.push(g[0], g[1], g[2], g[3]);
    return i;
  }

  /** One quad, own vertices, flat normal. a and b near edge, c and d far. */
  addQuad(a: Vtx, b: Vtx, c: Vtx, d: Vtx, flip: boolean): void {
    const ia = this.push(a);
    const ib = this.push(b);
    const ic = this.push(c);
    const id = this.push(d);
    if (flip) this.idx.push(ia, ic, ib, ib, ic, id);
    else this.idx.push(ia, ib, ic, ib, id, ic);
  }

  /**
   * Smooth strip: rows along the spline, columns across the profile.
   * Vertices are shared along the strip but not with neighbouring bands,
   * so terrace ledges keep a crisp normal break across the profile while
   * the surface stays smooth along the road.
   */
  addStrip(rows: Vtx[][], flip: boolean): void {
    if (rows.length < 2 || rows[0].length < 2) return;
    const cols = rows[0].length;
    const base: number[] = [];
    for (const row of rows) {
      for (const v of row) base.push(this.push(v));
    }
    for (let r = 0; r < rows.length - 1; r++) {
      for (let c = 0; c < cols - 1; c++) {
        const a = base[r * cols + c];
        const b = base[r * cols + c + 1];
        const cNext = base[(r + 1) * cols + c];
        const d = base[(r + 1) * cols + c + 1];
        if (flip) this.idx.push(a, cNext, b, b, cNext, d);
        else this.idx.push(a, b, cNext, b, d, cNext);
      }
    }
  }

  build(): THREE.BufferGeometry | null {
    if (this.empty) return null;
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(this.pos), 3));
    geo.setAttribute("color", new THREE.BufferAttribute(new Float32Array(this.col), 3));
    geo.setAttribute("uv", new THREE.BufferAttribute(new Float32Array(this.uv), 2));
    geo.setAttribute("aGround", new THREE.BufferAttribute(new Float32Array(this.gnd), 4));
    geo.setIndex(this.idx);
    geo.computeVertexNormals();
    geo.computeBoundingSphere();
    return geo;
  }
}

interface Station {
  s: number;
  frac: number;
  x: number;
  y: number;
  z: number;
  tx: number;
  tz: number;
  nx: number;
  nz: number;
  corridorHalf: number;
}

interface InstanceSpec {
  x: number;
  y: number;
  z: number;
  rotY: number;
  scale: number;
  scaleY: number;
  tiltX: number;
  tiltZ: number;
  color: RGB;
}

interface QualityScale {
  step: number;
  density: number;
}

function qualityScale(name: string): QualityScale {
  switch (name) {
    case "low": return { step: 1.6, density: 0.4 };
    case "medium": return { step: 1.25, density: 0.7 };
    case "ultra": return { step: 0.85, density: 1.3 };
    default: return { step: 1, density: 1 };
  }
}

export function buildGateTerrainOverlay(deps: GateTerrainDeps): GateTerrainOverlay {
  const terrainHeight = deps.terrainHeight;
  const samples = deps.samples && deps.samples.length > 8 ? deps.samples : TRACK_SAMPLES;
  const trackLength = deps.trackLength && deps.trackLength > 100 ? deps.trackLength : TRACK_LENGTH;
  const qualityName = (deps.quality ?? "high").toString();
  const q = qualityScale(qualityName);
  const rng = mulberry(20261225);

  // Texture set resolution: explicit sets win, then slice, then world.
  const tex = deps.textures ?? {};
  const world = deps.worldTextures;
  const slice = deps.sliceTextures;
  const sets: Record<string, SurfaceSet | undefined> = {
    cliff: tex.cliff ?? slice?.cliff ?? world?.rock,
    ground: tex.ground ?? slice?.ground ?? world?.ground,
    dirt: tex.dirt ?? world?.dirt ?? world?.gravel,
    basalt: tex.basalt ?? tex.concrete ?? world?.basalt ?? world?.concrete,
    rock: tex.rock ?? world?.rock ?? slice?.cliff,
    block: tex.basalt ?? world?.basalt ?? world?.concrete
  };
  const grassAlpha = tex.grassAlpha ?? slice?.grass;

  const groundLayers = slice?.groundLayers;
  const makeMaterial = (
    override: THREE.Material | undefined,
    set: SurfaceSet | undefined,
    tint: RGB,
    options: {
      roughness: number; normalScale?: number; polygonOffset?: number;
      flatShading?: boolean; groundKind?: GroundKind; groundData?: boolean;
    }
  ): { material: THREE.Material; textured: boolean } => {
    if (override) {
      const textured = Boolean((override as THREE.MeshStandardMaterial).map);
      return { material: override, textured };
    }
    const material = new THREE.MeshStandardMaterial({
      ...(set ? { map: set.map, roughnessMap: set.roughnessMap, normalMap: set.normalMap } : {}),
      normalScale: new THREE.Vector2(options.normalScale ?? 1, options.normalScale ?? 1),
      vertexColors: true,
      roughness: options.roughness,
      metalness: 0,
      envMapIntensity: 0.24,
      side: THREE.DoubleSide,
      flatShading: options.flatShading ?? false
    });
    if (set) material.color.setRGB(tint[0], tint[1], tint[2]);
    // Photographic ground blend replaces the single map read. The
    // set above stays as the no layers fallback and keeps the
    // textured flag honest for palette resolution.
    if (groundLayers && options.groundKind) {
      applyGroundBlend(material, groundLayers, {
        kind: options.groundKind,
        mode: "tint",
        data: options.groundData ?? true
      });
    }
    if (options.polygonOffset) {
      material.polygonOffset = true;
      material.polygonOffsetFactor = options.polygonOffset;
      material.polygonOffsetUnits = options.polygonOffset;
    }
    return { material, textured: Boolean(set) };
  };

  const cliffMat = makeMaterial(deps.materials?.cliff, sets.cliff, [0.72, 0.76, 0.66],
    { roughness: 0.97, normalScale: 1.45, polygonOffset: -1, groundKind: "cliff" });
  const groundMat = makeMaterial(deps.materials?.ground, sets.ground, [0.92, 1.02, 0.8],
    { roughness: 0.98, normalScale: 0.8, polygonOffset: -2, groundKind: "ground" });
  const dirtMat = makeMaterial(deps.materials?.dirt, sets.dirt, [0.95, 0.9, 0.85],
    { roughness: 0.98, normalScale: 0.9, polygonOffset: -2, groundKind: "dirt" });
  const basaltMat = makeMaterial(deps.materials?.basalt, sets.basalt, [0.92, 0.92, 0.9],
    { roughness: 0.95, normalScale: 1.2, polygonOffset: -1, groundKind: "basalt" });
  const darkMat = makeMaterial(deps.materials?.dark, sets.dirt, [1, 1, 1],
    { roughness: 1, polygonOffset: -4, groundKind: "dark" });
  // Instanced scatter has no aGround attribute; world position,
  // slope and vertex tint still drive the blend, so rocks stop
  // sampling one texel through zero UVs and blocks read as jointed
  // stone or concrete instead of stretched rock photograph.
  const rockMat = makeMaterial(deps.materials?.rock, sets.rock, [0.78, 0.8, 0.72],
    { roughness: 0.97, normalScale: 1.2, flatShading: true, groundKind: "cliff", groundData: false });
  const blockMat = makeMaterial(deps.materials?.block, sets.block, [0.9, 0.9, 0.88],
    { roughness: 0.95, normalScale: 1.1, groundKind: "basalt", groundData: false });
  const logMat = makeMaterial(undefined, sets.rock, [0.8, 0.72, 0.62],
    { roughness: 0.98, normalScale: 1.0, groundKind: "dirt", groundData: false });
  const grassMat = (() => {
    if (deps.materials?.grass) {
      return { material: deps.materials.grass, textured: Boolean((deps.materials.grass as THREE.MeshStandardMaterial).map) };
    }
    const material = new THREE.MeshStandardMaterial({
      ...(grassAlpha ? { map: grassAlpha, alphaTest: 0.42 } : {}),
      vertexColors: true,
      roughness: 0.98,
      metalness: 0,
      envMapIntensity: 0.22,
      side: THREE.DoubleSide
    });
    if (grassAlpha) material.color.setRGB(0.82, 0.96, 0.72);
    return { material, textured: Boolean(grassAlpha) };
  })();

  const materials: Record<BuilderKind, { material: THREE.Material; textured: boolean }> = {
    cliff: cliffMat,
    ground: groundMat,
    dirt: dirtMat,
    basalt: basaltMat,
    dark: darkMat
  };
  const pal = (p: Pal, kind: BuilderKind): RGB => resolvePal(p, materials[kind].textured);

  // Station sampling with interpolation between the arc length samples, so
  // ribbon rows at any step stay smooth through curves.
  const stationAt = (sDist: number): Station => {
    const wrapped = ((sDist % trackLength) + trackLength) % trackLength;
    const floatIndex = (wrapped / trackLength) * samples.length;
    const i0 = Math.floor(floatIndex) % samples.length;
    const i1 = (i0 + 1) % samples.length;
    const t = floatIndex - Math.floor(floatIndex);
    const a = samples[i0];
    const b = samples[i1];
    let nx = lerp(a.nx, b.nx, t);
    let nz = lerp(a.nz, b.nz, t);
    let tx = lerp(a.tx, b.tx, t);
    let tz = lerp(a.tz, b.tz, t);
    const nLen = Math.max(0.0001, Math.hypot(nx, nz));
    const tLen = Math.max(0.0001, Math.hypot(tx, tz));
    nx /= nLen; nz /= nLen; tx /= tLen; tz /= tLen;
    return {
      s: sDist,
      frac: sDist / trackLength,
      x: lerp(a.x, b.x, t),
      y: lerp(a.y, b.y, t),
      z: lerp(a.z, b.z, t),
      tx, tz, nx, nz,
      corridorHalf: lerp(a.corridorHalf, b.corridorHalf, t)
    };
  };

  const stationsIn = (f0: number, f1: number, stepMeters: number): Station[] => {
    const startS = f0 * trackLength;
    const endS = f1 * trackLength;
    const rows = Math.max(2, Math.round((endS - startS) / (stepMeters * q.step)) + 1);
    const out: Station[] = [];
    for (let i = 0; i < rows; i++) out.push(stationAt(startS + ((endS - startS) * i) / (rows - 1)));
    return out;
  };

  const pointXZ = (st: Station, side: number, dist: number): { x: number; z: number } => ({
    x: st.x + st.nx * side * dist,
    z: st.z + st.nz * side * dist
  });

  const newBuilderSet = (): BuilderSet => ({
    cliff: new GeoBuilder(),
    ground: new GeoBuilder(),
    dirt: new GeoBuilder(),
    basalt: new GeoBuilder(),
    dark: new GeoBuilder()
  });
  const builders: Record<string, BuilderSet> = {
    spawnHarbor: newBuilderSet(),
    coffee: newBuilderSet(),
    hairpin: newBuilderSet()
  };

  const rocks: InstanceSpec[] = [];
  const blocks: InstanceSpec[] = [];
  const tufts: InstanceSpec[] = [];
  const logs: InstanceSpec[] = [];

  const rockColor = (): RGB => {
    const k = 0.78 + rng() * 0.42;
    if (rockMat.textured) return [k * 1.04, k, k * 0.9];
    return scaleRgb(hexRgb(0x776c5e), k);
  };
  const blockColor = (): RGB => {
    const k = 0.8 + rng() * 0.36;
    if (blockMat.textured) return [k, k * 0.99, k * 0.96];
    return scaleRgb(hexRgb(0x5d5850), k);
  };
  const tuftColor = (): RGB => {
    const dry = rng();
    if (grassMat.textured) {
      const k = 0.78 + rng() * 0.4;
      return [k * lerp(0.82, 1.12, dry), k, k * lerp(0.66, 0.8, dry)];
    }
    return mixRgb(hexRgb(0x44682f), hexRgb(0x7d8a42), dry);
  };

  const addRock = (x: number, y: number, z: number, scale: number): void => {
    rocks.push({
      x, y, z,
      rotY: rng() * Math.PI * 2,
      scale,
      scaleY: scale * (0.62 + rng() * 0.5),
      tiltX: (rng() - 0.5) * 0.7,
      tiltZ: (rng() - 0.5) * 0.7,
      color: rockColor()
    });
  };
  const addBlock = (x: number, y: number, z: number, rotY: number, scale = 1): void => {
    blocks.push({
      x, y, z, rotY,
      scale,
      scaleY: scale * (0.9 + rng() * 0.25),
      tiltX: (rng() - 0.5) * 0.06,
      tiltZ: (rng() - 0.5) * 0.06,
      color: blockColor()
    });
  };
  const addLog = (x: number, y: number, z: number, rotY: number, scale: number): void => {
    logs.push({
      x, y, z, rotY,
      scale,
      scaleY: scale * (0.8 + rng() * 0.4),
      tiltX: (rng() - 0.5) * 0.14,
      tiltZ: (rng() - 0.5) * 0.2,
      color: rockMat.textured
        ? [0.62 + rng() * 0.2, 0.52 + rng() * 0.16, 0.4 + rng() * 0.12]
        : scaleRgb(hexRgb(0x5d4630), 0.8 + rng() * 0.45)
    });
  };
  const addTuft = (x: number, y: number, z: number, scale: number): void => {
    tufts.push({
      x, y, z,
      rotY: rng() * Math.PI * 2,
      scale,
      scaleY: scale * (0.8 + rng() * 0.55),
      tiltX: (rng() - 0.5) * 0.16,
      tiltZ: (rng() - 0.5) * 0.16,
      color: tuftColor()
    });
  };

  // ---------------------------------------------------------------------
  // Coffee cut terraces. The terrain function caps height within 27 m of
  // the road and releases the massif beyond it, so both coffee walls are
  // one smooth steep face between roughly 26 and 34 m out, 24 to 52 m
  // tall. The overlay stands a ledged terrace profile in front of that
  // face: retaining wall at the toe, alternating strata risers and grass
  // treads with soil rows, a lip, then a plateau skin with coffee row
  // striping and backdrop relief. Height comes from a smoothed terrain
  // probe at 38 m, so the profile tracks the real wall on both sides and
  // morphs back to the terrain skin at the sector feather.
  // ---------------------------------------------------------------------

  interface ProfileColumn {
    d: number;
    /** Height as a fraction of the probed wall height, or -1 for terrain skin. */
    f: number;
    /** Material class of the band from this column to the next. */
    kind: BuilderKind;
    role: "toe" | "retain" | "cap" | "riser" | "tread" | "soil" | "lip" | "plateau" | "backdrop";
    wiggle: number;
  }

  const COFFEE_PROFILE: ProfileColumn[] = [
    { d: 10.0, f: -0.012, kind: "dirt", role: "toe", wiggle: 0.3 },
    { d: 11.7, f: 0.028, kind: "basalt", role: "retain", wiggle: 0.6 },
    { d: 12.05, f: 0.045, kind: "basalt", role: "cap", wiggle: 0.6 },
    { d: 12.5, f: 0.06, kind: "ground", role: "riser", wiggle: 0.5 },
    { d: 13.7, f: 0.125, kind: "ground", role: "tread", wiggle: 0.8 },
    { d: 15.3, f: 0.165, kind: "dirt", role: "soil", wiggle: 0.8 },
    { d: 16.0, f: 0.185, kind: "ground", role: "riser", wiggle: 0.9 },
    { d: 17.4, f: 0.24, kind: "ground", role: "tread", wiggle: 1.0 },
    { d: 19.2, f: 0.285, kind: "dirt", role: "soil", wiggle: 1.0 },
    { d: 19.9, f: 0.305, kind: "ground", role: "riser", wiggle: 1.0 },
    { d: 21.5, f: 0.355, kind: "ground", role: "tread", wiggle: 1.0 },
    { d: 23.4, f: 0.395, kind: "dirt", role: "soil", wiggle: 1.0 },
    { d: 24.1, f: 0.415, kind: "ground", role: "riser", wiggle: 0.9 },
    { d: 25.8, f: 0.465, kind: "ground", role: "tread", wiggle: 0.85 },
    { d: 27.7, f: 0.51, kind: "dirt", role: "soil", wiggle: 0.8 },
    { d: 28.4, f: 0.53, kind: "ground", role: "riser", wiggle: 0.7 },
    { d: 30.0, f: 0.58, kind: "ground", role: "tread", wiggle: 0.6 },
    { d: 31.9, f: 0.62, kind: "ground", role: "lip", wiggle: 0.5 },
    { d: 33.7, f: 0.68, kind: "ground", role: "tread", wiggle: 0.4 },
    { d: 36.8, f: -1, kind: "ground", role: "plateau", wiggle: 0.3 },
    { d: 43, f: -1, kind: "ground", role: "plateau", wiggle: 0.4 },
    { d: 52, f: -1, kind: "ground", role: "backdrop", wiggle: 0.8 },
    { d: 64, f: -1, kind: "ground", role: "backdrop", wiggle: 1.2 },
    { d: 79, f: -1, kind: "ground", role: "backdrop", wiggle: 1.6 },
    { d: 97, f: -1, kind: "ground", role: "backdrop", wiggle: 2.0 }
  ];

  const profileDistAtF = (f: number): number => {
    for (let i = 0; i < COFFEE_PROFILE.length - 1; i++) {
      const a = COFFEE_PROFILE[i];
      const b = COFFEE_PROFILE[i + 1];
      if (a.f >= 0 && b.f >= 0 && f >= a.f && f <= b.f) {
        return lerp(a.d, b.d, (f - a.f) / Math.max(0.0001, b.f - a.f));
      }
    }
    return 33.7;
  };

  interface TerraceFrame {
    st: Station;
    topRel: number;
    scale: number;
  }

  const buildCoffeeSide = (side: number): TerraceFrame[] => {
    const set = builders.coffee;
    const stations = stationsIn(SECTORS.coffee.start, SECTORS.coffee.end, 2.6);
    // Smoothed wall height probe. The wide window keeps bench levels from
    // stepping every few metres where the massif probe wobbles.
    const rawTop = stations.map((st) => {
      const p = pointXZ(st, side, 38);
      // Cap at the designed corridor height. The probe point can sit
      // nearest a different track segment where the old massif still
      // stands, and an uncapped probe floated the whole terrace
      // profile metres over the regraded slope as one tan cliff band.
      return clamp(terrainHeight(p.x, p.z) - st.y, 0, 17);
    });
    const frames: TerraceFrame[] = stations.map((st, i) => {
      let sum = 0;
      let weight = 0;
      for (let k = -6; k <= 6; k++) {
        const j = clamp(i + k, 0, stations.length - 1);
        const w = 7 - Math.abs(k);
        sum += rawTop[j] * w;
        weight += w;
      }
      const topRel = sum / weight;
      const fade = smoothstep(SECTORS.coffee.start, SECTORS.coffee.start + 0.016, st.frac) *
        smoothstep(SECTORS.coffee.end, SECTORS.coffee.end - 0.014, st.frac);
      const gate = smoothstep(5, 11, topRel);
      return { st, topRel, scale: fade * gate };
    });

    // Per station profile points, shared by every band strip.
    const grid = frames.map((frame) => {
      const { st, topRel, scale } = frame;
      const wiggleBase = (valueNoise2(st.s * 0.045, side * 3.7) - 0.5) * 1.7 +
        (valueNoise2(st.s * 0.16, side * 9.1) - 0.5) * 0.5;
      const streak = valueNoise2(st.s * 0.42, side * 3.1);
      // Irregular benches: each column drifts in distance and height on
      // its own noise field, so tread width and riser height vary along
      // the corridor and neighbouring benches merge and split instead
      // of running as one ruled register. Monotonic clamp keeps the
      // profile from folding where two columns drift together.
      let lastF = -0.02;
      return COFFEE_PROFILE.map((col, colIndex) => {
        const colDrift = (valueNoise2(st.s * 0.021, colIndex * 3.7 + side * 11) - 0.5) *
            3.1 * col.wiggle +
          (valueNoise2(st.s * 0.085, colIndex * 13.1 + side * 3) - 0.5) *
            1.5 * col.wiggle;
        const dist = col.d + (wiggleBase + colDrift) * col.wiggle * scale;
        let fEff = col.f;
        if (col.f >= 0 && col.role !== "toe" && col.role !== "retain" && col.role !== "cap") {
          fEff = col.f + (valueNoise2(st.s * 0.017, colIndex * 5.3 + side * 7) - 0.5) * 0.055;
          // Bench merge gate: stretches where a tread sinks to the riser
          // below it read as a slumped, planted bank, not a staircase.
          if (col.role === "tread" &&
            valueNoise2(st.s * 0.008, colIndex * 9.1) < 0.30) {
            fEff -= 0.045;
          }
          fEff = Math.max(fEff, lastF + 0.004);
          lastF = fEff;
        }
        const { x, z } = pointXZ(st, side, dist);
        const skinY = terrainHeight(x, z) + 0.09;
        let y: number;
        if (col.f < 0) {
          // Plateau and backdrop skin. Relief only lifts above the terrain
          // so the silhouette gains ridges without opening holes, and it
          // fades with the sector feather.
          const reliefAmp = smoothstep(46, 97, col.d) * 7.5 * scale;
          const relief = Math.max(0, fbm2(x * 0.02 + side * 4, z * 0.02 - 2, 3) - 0.46) * reliefAmp;
          y = skinY + relief;
        } else {
          const profileY = st.y - 0.3 + fEff * topRel;
          y = lerp(skinY, profileY, scale);
          // Ground the toe and retaining base into the bank. Higher columns
          // must not chase the terrain function across its 27 m cap jump.
          if (col.d <= 12.5) y = Math.max(y, skinY - 0.18);
        }
        // Vertex color by role, strata band and erosion streak.
        let color: RGB;
        const grain = 0.9 + valueNoise2(x * 0.14, z * 0.14) * 0.2;
        if (col.role === "riser" || col.role === "lip") {
          // Moss and soil lead, strata only as flecks: the old strata
          // first register multiplied by the tan ground map read as
          // one orange cliff band along the whole corridor.
          color = mixRgb(pal(PAL.moss, "ground"), pal(PAL.groveDark, "ground"),
            valueNoise2(x * 0.06 + 8, z * 0.06) * 0.7);
          // Sun facing risers multiplied by the tan ground map still
          // read orange at chase distance; pull the tint deep olive so
          // the face reads shaded planted bank, not cliff.
          color = scaleRgb(color, 0.58);
          const fleck = fbm2(x * 0.09 - 2, z * 0.09 + 5, 2);
          if (fleck > 0.62) {
            color = mixRgb(color, pal(PAL.strataMid, "ground"),
              clamp((fleck - 0.62) * 2.4, 0, 0.55));
          }
          const soilAmt = clamp((fbm2(x * 0.035 - 4, z * 0.035 + 6, 2) - 0.48) * 2.2, 0, 0.75);
          color = mixRgb(color, pal(PAL.soil, "ground"), soilAmt * 0.6);
          if (streak > 0.7) color = scaleRgb(color, 0.8);
          color = scaleRgb(color, grain);
        } else if (col.role === "tread") {
          const dry = valueNoise2(x * 0.04, z * 0.04);
          color = mixRgb(pal(PAL.benchGrass, "ground"), pal(PAL.dryGrass, "ground"), dry * 0.4);
          // Planted register: coffee row green and grove shadow patches
          // break the tread so it never reads as mown lawn on a ramp.
          const planted = fbm2(x * 0.028 + 13, z * 0.028 - 9, 3);
          color = mixRgb(color, pal(PAL.coffeeRow, "ground"),
            clamp((planted - 0.42) * 1.7, 0, 0.72));
          color = mixRgb(color, pal(PAL.groveDark, "ground"),
            clamp((0.40 - planted) * 1.5, 0, 0.5));
          const edgeBreak = valueNoise2(x * 0.22, z * 0.22);
          if (edgeBreak > 0.78) color = mixRgb(color, pal(PAL.soil, "ground"), 0.45);
          color = scaleRgb(color, grain);
        } else if (col.role === "soil") {
          // Coffee row register: dark green planting strip with soil
          // showing through, not a bare dirt band.
          color = mixRgb(pal(PAL.coffeeRow, "dirt"), pal(PAL.soil, "dirt"),
            0.35 + streak * 0.4);
          color = scaleRgb(color, grain * 1.05);
        } else if (col.role === "toe") {
          color = scaleRgb(pal(PAL.talus, "dirt"), grain * 0.82);
        } else if (col.role === "retain" || col.role === "cap") {
          // Broken retaining register: basalt darkened by moss and soil
          // streaks running down the face, never one tan cliff band.
          color = scaleRgb(pal(PAL.basalt, "basalt"), grain * (col.role === "cap" ? 0.62 : 0.48));
          const streakAmt = clamp((valueNoise2(st.s * 0.55, side * 5.7) - 0.24) * 1.9, 0, 0.9);
          color = mixRgb(color, scaleRgb(pal(PAL.moss, "basalt"), 0.62), streakAmt * 0.78);
          color = mixRgb(color, pal(PAL.soil, "basalt"),
            clamp((fbm2(x * 0.05 + 3, z * 0.05, 2) - 0.5) * 1.9, 0, 0.65) * 0.6);
        } else if (col.role === "plateau") {
          // Coffee row striping along the contour, broken by noise so the
          // rows read planted rather than ruled.
          const rowPhase = 0.5 + 0.5 * Math.sin(col.d * 1.15 + valueNoise2(st.s * 0.02, side) * 2.4);
          color = mixRgb(pal(PAL.coffeeRow, "ground"), pal(PAL.soil, "ground"), smoothstep(0.35, 0.75, rowPhase) * 0.65);
          color = scaleRgb(color, grain);
        } else {
          const grove = fbm2(x * 0.016 + 21, z * 0.016 - 13, 3);
          color = grove < 0.5
            ? mixRgb(pal(PAL.groveDark, "ground"), pal(PAL.groveOlive, "ground"), grove * 2)
            : mixRgb(pal(PAL.groveOlive, "ground"), pal(PAL.scrub, "ground"), (grove - 0.5) * 2);
          color = scaleRgb(color, grain * (0.82 + fbm2(x * 0.045, z * 0.045, 2) * 0.4));
        }
        return { x, y, z, dist, color, col };
      });
    });

    for (let band = 0; band < COFFEE_PROFILE.length - 1; band++) {
      const kind = COFFEE_PROFILE[band].kind;
      const rows: Vtx[][] = grid.map((row, r) => {
        const st = frames[r].st;
        return [row[band], row[band + 1]].map((p) => {
          const uv = kind === "cliff" || kind === "basalt"
            ? { u: st.s / 3.4, v: p.y / 3.4 }
            : { u: p.x / 5.2, v: p.z / 5.2 };
          const role = p.col.role;
          const g: readonly [number, number, number, number] =
            role === "toe" ? [p.dist, 0.68, 0.72, 1.0]
            : role === "retain" || role === "cap" ? [p.dist, 0.52, 0.78, 0.2]
            : role === "riser" || role === "lip" ? [p.dist, 0.62, 0.80, 0.25]
            : role === "soil" ? [p.dist, 0.58, 0.86, -0.6]
            : role === "tread" ? [p.dist, 0.52, 0.92, -0.4]
            : [p.dist, 0.62, 0.82, -0.5];
          return { x: p.x, y: p.y, z: p.z, c: p.color, u: uv.u, v: uv.v, g };
        });
      });
      set[kind].addStrip(rows, side < 0);
    }

    // Drainage channel at the retaining toe: dark inset ribbon with a
    // basalt edge strip on the road side.
    const channelRows: Vtx[][] = frames.map(({ st, scale }) => {
      const lift = 0.05 + scale * 0.03;
      return [10.55, 11.35].map((d) => {
        const { x, z } = pointXZ(st, side, d);
        return {
          x, z, y: terrainHeight(x, z) + lift,
          c: scaleRgb(pal(PAL.darkWet, "dark"), 0.9 + valueNoise2(st.s * 0.2, side) * 0.2),
          u: st.s / 4, v: d / 4, g: [d, 0.95, 0.58, 0.0] as const
        };
      });
    });
    set.dark.addStrip(channelRows, side < 0);

    return frames;
  };


  // Coffee forest slope, left side. The terrace profile only builds on
  // the right now; the left is a low canopy slope skin that follows the
  // regraded terrain (world.ts terrainHeight), with forest floor, leaf
  // litter and coffee patch registers and flattened building clearings
  // at the farmhouse fractions. Absolute heights, not fractions of a
  // wall probe, so the slope stays gentle even where the massif behind
  // it is tall. Overhang shadow comes from the authored canopy rows
  // plus the dark root register at the toe.
  const FOREST_PROFILE: Array<{ d: number; rel: number; kind: BuilderKind }> = [
    { d: 9.8, rel: -0.35, kind: "dirt" },
    { d: 12.5, rel: 0.05, kind: "dirt" },
    { d: 16, rel: 0.65, kind: "ground" },
    { d: 21, rel: 1.5, kind: "ground" },
    { d: 27, rel: 2.7, kind: "ground" },
    { d: 35, rel: 4.5, kind: "ground" },
    { d: 46, rel: 7.1, kind: "ground" },
    { d: 60, rel: 10.6, kind: "ground" },
    { d: 79, rel: 15.2, kind: "ground" },
    { d: 102, rel: 20.5, kind: "ground" },
    { d: 128, rel: 26.5, kind: "ground" }
  ];
  const buildCoffeeForestSide = (): TerraceFrame[] => {
    const side = -1;
    const set = builders.coffee;
    const stations = stationsIn(SECTORS.coffee.start, SECTORS.coffee.end, 2.8);
    const frames: TerraceFrame[] = stations.map((st) => {
      const fade = smoothstep(SECTORS.coffee.start, SECTORS.coffee.start + 0.016, st.frac) *
        smoothstep(SECTORS.coffee.end, SECTORS.coffee.end - 0.014, st.frac);
      return { st, topRel: 12, scale: fade };
    });
    const clearings: Array<[number, number]> = [[0.398, 1.0], [0.445, 1.1], [0.464, 1.7]];
    const grid = frames.map((frame) => {
      const { st, scale } = frame;
      return FOREST_PROFILE.map((col, colIndex) => {
        const drift = (valueNoise2(st.s * 0.019, colIndex * 4.3 + 31) - 0.5) *
          3.4 * smoothstep(12, 40, col.d);
        const dist = col.d + drift * scale;
        const { x, z } = pointXZ(st, side, dist);
        const skinY = terrainHeight(x, z) + 0.09;
        let rel = col.rel +
          (fbm2(x * 0.02 - 5, z * 0.02 + 8, 3) - 0.5) * 2.2 * smoothstep(16, 48, col.d);
        for (const [fraction, padRel] of clearings) {
          const along = st.s - fraction * trackLength;
          const w = Math.exp(-((along / 30) ** 2)) *
            smoothstep(40, 27, col.d) * smoothstep(9, 14, col.d);
          if (w > 0.01) rel = lerp(rel, padRel + (col.d - 21) * 0.05, w * 0.86);
        }
        const y = Math.max(lerp(skinY, st.y + rel, scale), skinY + 0.02);
        const grain = 0.86 + valueNoise2(x * 0.15, z * 0.15) * 0.28;
        const grove = fbm2(x * 0.024 + 17, z * 0.024 - 11, 3);
        let color = grove < 0.5
          ? mixRgb(pal(PAL.groveDark, "ground"), pal(PAL.moss, "ground"), grove * 2)
          : mixRgb(pal(PAL.moss, "ground"), pal(PAL.groveOlive, "ground"), (grove - 0.5) * 2);
        // Leaf litter and soil patches under the canopy, coffee row
        // green where the slope is planted near the clearings.
        const litter = fbm2(x * 0.045 - 8, z * 0.045 + 4, 2);
        color = mixRgb(color, pal(PAL.soil, "ground"),
          clamp((litter - 0.56) * 2.0, 0, 0.62));
        if (col.d > 18 && col.d < 46) {
          const rowPhase = 0.5 + 0.5 * Math.sin(col.d * 1.05 +
            valueNoise2(st.s * 0.02, 4) * 2.6);
          color = mixRgb(color, pal(PAL.coffeeRow, "ground"),
            smoothstep(0.55, 0.85, rowPhase) * 0.42 *
            clamp((grove - 0.34) * 1.8, 0, 1));
        }
        // Dark root register at the toe: overhang shadow the canopy
        // rows cast in spirit, baked where the slope meets the rail.
        const toeShade = 0.72 + smoothstep(10, 26, col.d) * 0.28;
        color = scaleRgb(color, grain * toeShade);
        return { x, y, z, color, dist: col.d, ao: 0.66 + smoothstep(10, 30, col.d) * 0.32 };
      });
    });
    for (let band = 0; band < FOREST_PROFILE.length - 1; band++) {
      const kind = FOREST_PROFILE[band].kind;
      const rows: Vtx[][] = grid.map((row) => [row[band], row[band + 1]].map((pt) => ({
        x: pt.x, y: pt.y, z: pt.z, c: pt.color, u: pt.x / 5.2, v: pt.z / 5.2,
        g: [pt.dist, 0.74, pt.ao, -0.8] as const
      })));
      set[kind].addStrip(rows, true);
    }
    return frames;
  };

  const coffeeFrames: Record<string, TerraceFrame[]> = {
    right: buildCoffeeSide(1),
    left: buildCoffeeForestSide()
  };

  // Coffee dressing: gullies down the face, talus at the toe, cap blocks,
  // bench edge blocks and tuft rows on the treads. All placement reuses the
  // terrace frames so props sit on the profile, not on the raw terrain.
  const dressCoffeeSide = (side: number, frames: TerraceFrame[]): void => {
    const set = builders.coffee;
    const frameAt = (sDist: number): TerraceFrame => {
      let best = frames[0];
      let bestDelta = Number.POSITIVE_INFINITY;
      for (const frame of frames) {
        const delta = Math.abs(frame.st.s - sDist);
        if (delta < bestDelta) { bestDelta = delta; best = frame; }
      }
      return best;
    };
    const profilePoint = (frame: TerraceFrame, f: number, inset: number): { x: number; y: number; z: number } => {
      const dist = profileDistAtF(f) - inset;
      const { x, z } = pointXZ(frame.st, side, dist);
      const y = lerp(terrainHeight(x, z) + 0.12, frame.st.y - 0.3 + f * frame.topRel + 0.07, frame.scale);
      return { x, y, z };
    };

    // Erosion gullies: dark ribbons following the profile from lip to toe,
    // wandering along the face, with a sediment fan where they land.
    const gullyCount = Math.round(12 * q.density);
    for (let g = 0; g < gullyCount; g++) {
      const s0 = lerp(SECTORS.coffee.start + 0.012, SECTORS.coffee.end - 0.012, (g + rng()) / gullyCount) * trackLength;
      const frame = frameAt(s0);
      if (frame.scale < 0.45) continue;
      const wanderPhase = rng() * Math.PI * 2;
      const widthTop = 0.26 + rng() * 0.3;
      const rows: Vtx[][] = [];
      const steps = 9;
      for (let i = 0; i <= steps; i++) {
        const f = lerp(0.97, 0.05, i / steps);
        const sHere = s0 + Math.sin(wanderPhase + f * 5.2) * 1.6 * (1 - f);
        const here = frameAt(sHere);
        const center = profilePoint(here, f, 0.14);
        const halfWidth = (widthTop + (1 - f) * 0.75) / 2;
        const shade = scaleRgb(pal(PAL.darkWet, "dark"), 1.85 + f * 0.4);
        rows.push([-1, 1].map((dir) => ({
          x: center.x + here.st.tx * dir * halfWidth,
          y: center.y,
          z: center.z + here.st.tz * dir * halfWidth,
          c: shade,
          u: sHere / 4,
          v: f * 8
        })));
      }
      set.dark.addStrip(rows, side < 0);
      // Sediment fan at the mouth.
      const fanHalf = 1.1 + rng() * 0.9;
      const fanColor = scaleRgb(pal(PAL.sediment, "dirt"), 0.85 + rng() * 0.25);
      const fanVtx = (along: number, out: number): Vtx => {
        const dist = 10.9 + out;
        const { x, z } = pointXZ(frame.st, side, dist);
        return {
          x: x + frame.st.tx * along,
          y: terrainHeight(x, z) + 0.14,
          z: z + frame.st.tz * along,
          c: fanColor,
          u: x / 5.2,
          v: z / 5.2
        };
      };
      set.dirt.addQuad(fanVtx(-fanHalf, 0.9), fanVtx(fanHalf, 0.9), fanVtx(-fanHalf * 0.45, -0.9), fanVtx(fanHalf * 0.45, -0.9), side < 0);
      if (rng() < 0.7) {
        const p = pointXZ(frame.st, side, 10.6 + rng() * 0.8);
        addRock(p.x, terrainHeight(p.x, p.z) + 0.12, p.z, 0.35 + rng() * 0.7);
      }
    }

    // Talus line, cap blocks, tread tufts and bench blocks per frame.
    for (const frame of frames) {
      const { st, scale } = frame;
      if (scale < 0.25) continue;
      const toeTufts = Math.round(2.6 * q.density * scale);
      for (let i = 0; i < toeTufts; i++) {
        if (rng() > 0.85) continue;
        const dist = 10.3 + rng() * 1.6;
        const { x, z } = pointXZ(st, side, dist);
        const px = x + st.tx * (rng() - 0.5) * 3.0;
        const pz = z + st.tz * (rng() - 0.5) * 3.0;
        addTuft(px, terrainHeight(px, pz) + 0.12, pz, 1.15 + rng() * 1.0);
      }
      const talusN = Math.round(2.2 * q.density * scale);
      for (let i = 0; i < talusN; i++) {
        if (rng() > 0.82) continue;
        const dist = 10.45 + Math.pow(rng(), 1.4) * 1.3;
        const along = (rng() - 0.5) * 3.2;
        const { x, z } = pointXZ(st, side, dist);
        const px = x + st.tx * along;
        const pz = z + st.tz * along;
        addRock(px, terrainHeight(px, pz) + 0.1, pz, 0.22 + Math.pow(rng(), 1.6) * 0.95);
      }
      // Retaining cap blocks along the wall top.
      if (scale > 0.5 && rng() < 0.55) {
        const p = profilePoint(frame, 0.048, -0.05);
        addBlock(p.x, p.y + 0.13, p.z, Math.atan2(st.tx, st.tz) + Math.PI / 2 + (rng() - 0.5) * 0.24, 0.72 + rng() * 0.4);
      }
      // Tuft rows on each tread, denser where the bench is wide and lit.
      for (const f of [0.14, 0.25, 0.37, 0.48, 0.60]) {
        const n = Math.round(2.4 * q.density);
        for (let i = 0; i < n; i++) {
          if (rng() > 0.78 * scale) continue;
          const along = (rng() - 0.5) * 3.4;
          const p = profilePoint(frame, f + (rng() - 0.5) * 0.012, (rng() - 0.5) * 0.7);
          addTuft(p.x + st.tx * along, p.y - 0.04, p.z + st.tz * along, 0.85 + rng() * 0.85);
        }
        // Fallen logs and root plates on the tread edge, understory
        // tufts at double scale where the bench is planted.
        if (rng() < 0.10 * q.density * scale) {
          const p = profilePoint(frame, f + 0.012, 0.3);
          addLog(p.x, p.y + 0.16, p.z,
            Math.atan2(st.tx, st.tz) + Math.PI / 2 + (rng() - 0.5) * 0.7,
            0.8 + rng() * 0.9);
        }
        if (rng() < 0.4 * q.density * scale) {
          const p = profilePoint(frame, f - 0.01, -0.2);
          addTuft(p.x, p.y - 0.02, p.z, 1.5 + rng() * 1.1);
        }
        // Sparse bench edge blocks and ledge rocks break the ruled lines.
        if (rng() < 0.16 * q.density * scale) {
          const p = profilePoint(frame, f - 0.018, 0.1);
          addBlock(p.x, p.y + 0.12, p.z, Math.atan2(st.tx, st.tz) + Math.PI / 2 + (rng() - 0.5) * 0.2, 0.8 + rng() * 0.35);
        }
        if (rng() < 0.2 * q.density * scale) {
          const p = profilePoint(frame, f + 0.03, 0.2);
          addRock(p.x, p.y + 0.05, p.z, 0.3 + rng() * 0.8);
        }
      }
    }
  };
  dressCoffeeSide(1, coffeeFrames.right);
  // Forest slope dressing: understory tufts, rocks, fallen logs and
  // root plates on the terrain skin, shallow gully ribbons. No cap
  // blocks or retaining register on this side.
  {
    const side = -1;
    const set = builders.coffee;
    for (const frame of coffeeFrames.left) {
      const { st, scale } = frame;
      if (scale < 0.25) continue;
      const tuftN = Math.round(6.4 * q.density);
      for (let i = 0; i < tuftN; i++) {
        if (rng() > 0.85 * scale) continue;
        const dist = 12.5 + Math.pow(rng(), 1.25) * 38;
        const { x, z } = pointXZ(st, side, dist);
        const px = x + st.tx * (rng() - 0.5) * 3.2;
        const pz = z + st.tz * (rng() - 0.5) * 3.2;
        addTuft(px, terrainHeight(px, pz) + 0.16, pz, 1.25 + rng() * 1.5);
      }
      if (rng() < 0.5 * q.density * scale) {
        const dist = 12 + Math.pow(rng(), 1.4) * 26;
        const { x, z } = pointXZ(st, side, dist);
        addRock(x, terrainHeight(x, z) + 0.14, z, 0.3 + Math.pow(rng(), 1.5) * 1.1);
      }
      if (rng() < 0.16 * q.density * scale) {
        const dist = 14 + rng() * 26;
        const { x, z } = pointXZ(st, side, dist);
        addLog(x, terrainHeight(x, z) + 0.22, z,
          Math.atan2(st.tx, st.tz) + Math.PI / 2 + (rng() - 0.5) * 0.9,
          0.9 + rng() * 1.2);
      }
      // Root plate at the toe where hero trunks lean over the rail.
      if (rng() < 0.18 * q.density * scale) {
        const dist = 13.8 + rng() * 3.4;
        const { x, z } = pointXZ(st, side, dist);
        addLog(x, terrainHeight(x, z) + 0.16, z,
          Math.atan2(st.tx, st.tz) + (rng() - 0.5) * 0.6,
          0.34 + rng() * 0.3);
      }
    }
    const gullyCount = Math.round(9 * q.density);
    for (let g = 0; g < gullyCount; g++) {
      const s0 = lerp(SECTORS.coffee.start + 0.014, SECTORS.coffee.end - 0.014,
        (g + rng()) / gullyCount) * trackLength;
      const wander = rng() * Math.PI * 2;
      const rows: Vtx[][] = [];
      const steps = 8;
      for (let i = 0; i <= steps; i++) {
        const t = i / steps;
        const dist = lerp(38, 11.5, t);
        const st = stationAt(s0 + Math.sin(wander + t * 4.4) * 1.8 * t);
        const { x, z } = pointXZ(st, side, dist);
        const halfWidth = (0.35 + t * 0.8) / 2;
        const shade = scaleRgb(pal(PAL.darkWet, "dark"), 1.5 + t * 0.5);
        rows.push([-1, 1].map((dir) => ({
          x: x + st.tx * dir * halfWidth,
          y: terrainHeight(x, z) + 0.22,
          z: z + st.tz * dir * halfWidth,
          c: shade,
          u: s0 / 4,
          v: dist / 4
        })));
      }
      set.dark.addStrip(rows, true);
    }
  }

  // ---------------------------------------------------------------------
  // Hairpin inland slope. The slice cliff already dresses the first 8 m
  // over the guardrail; above its apron the hill was one smooth dark
  // slope. This skin quantizes the terrain into broad benches, adds
  // ridged relief that grows with distance, grove mottling with contour
  // strata shading, cliff outcrop ribs, gullies, contour retaining blocks,
  // talus and tufts. The falling coast bank gets a patchwork skin with
  // its own gullies so the right side of the frame is not bare either.
  // ---------------------------------------------------------------------

  const hairpinFade = (frac: number): number =>
    smoothstep(SECTORS.hairpin.start, SECTORS.hairpin.start + 0.018, frac) *
    smoothstep(SECTORS.hairpin.end, SECTORS.hairpin.end - 0.018, frac);

  const buildHairpinSkin = (
    side: number,
    columns: number[],
    kind: BuilderKind,
    colorAt: (st: Station, dist: number, x: number, y: number, z: number, slope: number) => RGB,
    heightAt: (st: Station, dist: number, x: number, z: number, fade: number) => number
  ): void => {
    const set = builders.hairpin;
    const stations = stationsIn(SECTORS.hairpin.start, SECTORS.hairpin.end, 3.4);
    const grid = stations.map((st) => {
      const fade = hairpinFade(st.frac);
      const pts = columns.map((dist) => {
        const { x, z } = pointXZ(st, side, dist);
        const y = heightAt(st, dist, x, z, fade);
        return { x, y, z, dist };
      });
      return pts.map((p, i) => {
        const prev = pts[Math.max(0, i - 1)];
        const next = pts[Math.min(pts.length - 1, i + 1)];
        const slope = Math.abs(next.y - prev.y) / Math.max(1, next.dist - prev.dist);
        return { ...p, color: colorAt(st, p.dist, p.x, p.y, p.z, slope) };
      });
    });
    for (let band = 0; band < columns.length - 1; band++) {
      const rows: Vtx[][] = grid.map((row) => [row[band], row[band + 1]].map((p) => ({
        x: p.x, y: p.y, z: p.z, c: p.color, u: p.x / 5.2, v: p.z / 5.2,
        g: [p.dist, side < 0 ? 0.60 : 0.50,
          0.78 + smoothstep(19, 64, p.dist) * 0.22, 0.0] as const
      })));
      set[kind].addStrip(rows, side < 0);
    }
  };

  // Inland bench skin, starting just past the slice cliff apron.
  buildHairpinSkin(
    -1,
    [21, 25, 29, 34, 40, 47, 55, 64, 75, 88, 103, 120],
    "ground",
    (st, dist, x, y, z, slope) => {
      const grove = fbm2(x * 0.016 + 21, z * 0.016 - 13, 3);
      let color = grove < 0.5
        ? mixRgb(pal(PAL.groveDark, "ground"), pal(PAL.groveOlive, "ground"), grove * 2)
        : mixRgb(pal(PAL.groveOlive, "ground"), pal(PAL.scrub, "ground"), (grove - 0.5) * 2);
      // Contour strata shading: a dark seam at each bench level.
      const contour = ((y - st.y) / 3.4) % 1;
      const seam = smoothstep(0, 0.16, contour < 0 ? contour + 1 : contour);
      color = scaleRgb(color, 0.78 + seam * 0.24);
      // Rock register on the steep risers between benches.
      const rockAmt = clamp((slope - 0.42) * 1.5, 0, 0.72);
      if (rockAmt > 0) color = mixRgb(color, pal(PAL.rockOutcrop, "ground"), rockAmt);
      const mossAmt = clamp((valueNoise2(x * 0.05 + 8, z * 0.05) - 0.46) * 1.7, 0, 0.6);
      color = mixRgb(color, pal(PAL.moss, "ground"), mossAmt * 0.5);
      const grain = 0.88 + valueNoise2(x * 0.13, z * 0.13) * 0.24;
      const farLift = 1 + smoothstep(55, 120, dist) * 0.1;
      return scaleRgb(color, grain * farLift);
    },
    (st, dist, x, z, fade) => {
      const ground = terrainHeight(x, z);
      const bench = st.y + Math.floor((ground - st.y) / 3.4) * 3.4 + 0.55;
      let y = lerp(ground + 0.12, clamp(bench, ground + 0.08, ground + 1.9), 0.58 * fade);
      const reliefAmp = smoothstep(34, 110, dist) * 5.2 * fade;
      y += Math.max(0, fbm2(x * 0.021 - 6, z * 0.021 + 9, 3) - 0.45) * reliefAmp;
      y += (valueNoise2(x * 0.09, z * 0.09) - 0.5) * 0.35 * fade;
      return Math.max(y, ground + 0.07);
    }
  );

  // Outcrop ribs: narrow raised strata bands along three contour lines,
  // gated by noise so they surface and dive like real rock ribs.
  for (const ribDist of [31.5, 44, 60]) {
    const stations = stationsIn(SECTORS.hairpin.start + 0.01, SECTORS.hairpin.end - 0.01, 3.4);
    const rows: Vtx[][] = stations.map((st) => {
      const gate = smoothstep(0.42, 0.72, fbm2(st.s * 0.012, ribDist * 0.37, 2)) * hairpinFade(st.frac);
      return [ribDist - 1.3, ribDist, ribDist + 1.5].map((dist, i) => {
        const { x, z } = pointXZ(st, -1, dist);
        const ground = terrainHeight(x, z);
        const lift = (i === 1 ? 0.85 : 0.18) * gate;
        const band = Math.floor((ground - st.y) / 1.5);
        let color = pal(band % 2 === 0 ? PAL.strataMid : PAL.strataLight, "ground");
        color = scaleRgb(color, (0.8 + valueNoise2(x * 0.16, z * 0.16) * 0.35) * (i === 1 ? 1.05 : 0.82));
        return {
          x, y: ground + 0.14 + lift, z, c: color, u: st.s / 3.4,
          v: (ground + lift) / 3.4, g: [dist, 0.44, 0.84, 0.35] as const
        };
      });
    });
    builders.hairpin.cliff.addStrip(rows, true);
  }

  // Coast bank patchwork skin, from past the slice bank ribbon outward.
  buildHairpinSkin(
    1,
    [19, 24, 30, 37, 45, 54, 65, 78, 92],
    "ground",
    (st, dist, x, y, z, slope) => {
      const cell = hash2(Math.floor(st.s / 16), Math.floor(dist / 9));
      const grove = fbm2(x * 0.02 + 5, z * 0.02 - 8, 2);
      let color: RGB;
      if (cell < 0.18) color = pal(PAL.dirtPatch, "ground");
      else if (cell < 0.3) color = pal(PAL.dryGrass, "ground");
      else {
        color = mixRgb(pal(PAL.groveOlive, "ground"), pal(PAL.grassPatch, "ground"), grove);
      }
      const rockAmt = clamp((slope - 0.5) * 1.4, 0, 0.65);
      if (rockAmt > 0) color = mixRgb(color, pal(PAL.rockOutcrop, "ground"), rockAmt);
      // Damp toe shading where the bank meets the slice ribbon.
      const toeShade = 0.8 + smoothstep(19, 34, dist) * 0.2;
      return scaleRgb(color, toeShade * (0.88 + valueNoise2(x * 0.13, z * 0.13) * 0.24));
    },
    (st, dist, x, z, fade) => {
      const ground = terrainHeight(x, z);
      const relief = Math.max(0, fbm2(x * 0.024 + 3, z * 0.024, 2) - 0.48) *
        smoothstep(40, 92, dist) * 3.4 * fade;
      void st;
      return ground + 0.11 + relief;
    }
  );

  // Hairpin gullies on both slopes plus contour blocks, talus and tufts.
  const hairpinGully = (side: number, s0: number, dTop: number, dBottom: number): void => {
    const set = builders.hairpin;
    const wanderPhase = rng() * Math.PI * 2;
    const rows: Vtx[][] = [];
    const steps = 10;
    for (let i = 0; i <= steps; i++) {
      const t = i / steps;
      const dist = lerp(dTop, dBottom, t);
      const sHere = s0 + Math.sin(wanderPhase + t * 4.6) * 2.4 * t;
      const st = stationAt(sHere);
      const { x, z } = pointXZ(st, side, dist);
      const y = terrainHeight(x, z) + 0.2;
      const halfWidth = (0.45 + t * 1.05) / 2;
      const shade = scaleRgb(pal(PAL.darkWet, "dark"), 0.8 + t * 0.25);
      rows.push([-1, 1].map((dir) => ({
        x: x + st.tx * dir * halfWidth,
        y,
        z: z + st.tz * dir * halfWidth,
        c: shade,
        u: sHere / 4,
        v: dist / 4
      })));
    }
    set.dark.addStrip(rows, side < 0);
    // Sediment fan and a rock or two at the mouth.
    const st = stationAt(s0);
    const fanHalf = 1.2 + rng() * 1.1;
    const fanColor = scaleRgb(pal(PAL.sediment, "dirt"), 0.82 + rng() * 0.28);
    const fanVtx = (along: number, dist: number): Vtx => {
      const p = pointXZ(st, side, dist);
      const px = p.x + st.tx * along;
      const pz = p.z + st.tz * along;
      return { x: px, y: terrainHeight(px, pz) + 0.17, z: pz, c: fanColor, u: px / 5.2, v: pz / 5.2 };
    };
    set.dirt.addQuad(
      fanVtx(-fanHalf, dBottom + 1.2), fanVtx(fanHalf, dBottom + 1.2),
      fanVtx(-fanHalf * 0.4, dBottom - 1.6), fanVtx(fanHalf * 0.4, dBottom - 1.6),
      side < 0
    );
    if (rng() < 0.65) {
      const p = pointXZ(st, side, dBottom + rng() * 1.5);
      addRock(p.x, terrainHeight(p.x, p.z) + 0.14, p.z, 0.4 + rng() * 0.9);
    }
  };

  const hairpinLength = (SECTORS.hairpin.end - SECTORS.hairpin.start) * trackLength;
  const inlandGullies = Math.round(36 * q.density);
  for (let g = 0; g < inlandGullies; g++) {
    const s0 = SECTORS.hairpin.start * trackLength + ((g + rng()) / inlandGullies) * hairpinLength;
    if (hairpinFade(s0 / trackLength) < 0.4) continue;
    hairpinGully(-1, s0, 62 + rng() * 26, 22.5);
  }
  const coastGullies = Math.round(24 * q.density);
  for (let g = 0; g < coastGullies; g++) {
    const s0 = SECTORS.hairpin.start * trackLength + ((g + rng()) / coastGullies) * hairpinLength;
    if (hairpinFade(s0 / trackLength) < 0.4) continue;
    hairpinGully(1, s0, 52 + rng() * 22, 13.5);
  }

  {
    const stations = stationsIn(SECTORS.hairpin.start + 0.008, SECTORS.hairpin.end - 0.008, 2.6);
    for (const st of stations) {
      const fade = hairpinFade(st.frac);
      if (fade < 0.3) continue;
      // Contour retaining blocks on the inland benches, noise gated so
      // they gather where a bench edge would need holding.
      for (const dist of [28.5, 39.5, 54]) {
        if (rng() > 0.34 * q.density * fade) continue;
        if (fbm2(st.s * 0.014, dist * 0.41, 2) < 0.44) continue;
        const { x, z } = pointXZ(st, -1, dist + (rng() - 0.5) * 0.8);
        addBlock(x, terrainHeight(x, z) + 0.42, z,
          Math.atan2(st.tx, st.tz) + Math.PI / 2 + (rng() - 0.5) * 0.24, 0.9 + rng() * 0.5);
      }
      // Talus at the inland toe and scattered slope rocks.
      if (rng() < 0.85 * q.density) {
        const dist = 21.5 + Math.pow(rng(), 1.5) * 5;
        const { x, z } = pointXZ(st, -1, dist);
        const px = x + st.tx * (rng() - 0.5) * 3;
        const pz = z + st.tz * (rng() - 0.5) * 3;
        addRock(px, terrainHeight(px, pz) + 0.16, pz, 0.25 + Math.pow(rng(), 1.5) * 1.15);
      }
      if (rng() < 0.5 * q.density) {
        const dist = 26 + Math.pow(rng(), 1.3) * 58;
        const { x, z } = pointXZ(st, -1, dist);
        if (fbm2(x * 0.03, z * 0.03, 2) > 0.42) {
          addRock(x, terrainHeight(x, z) + 0.2, z, 0.35 + Math.pow(rng(), 1.4) * 1.5);
        }
      }
      if (rng() < 0.45 * q.density) {
        const dist = 13 + Math.pow(rng(), 1.3) * 44;
        const { x, z } = pointXZ(st, 1, dist);
        addRock(x, terrainHeight(x, z) + 0.14, z, 0.25 + Math.pow(rng(), 1.5) * 1.0);
      }
      // Tufts on inland benches and the coast bank.
      const tuftN = Math.round(3.2 * q.density);
      for (let i = 0; i < tuftN; i++) {
        if (rng() > 0.8 * fade) continue;
        const side = rng() < 0.58 ? -1 : 1;
        const dist = side < 0 ? 23 + Math.pow(rng(), 1.25) * 52 : 14 + Math.pow(rng(), 1.3) * 42;
        const { x, z } = pointXZ(st, side, dist);
        const px = x + st.tx * (rng() - 0.5) * 3.4;
        const pz = z + st.tz * (rng() - 0.5) * 3.4;
        addTuft(px, terrainHeight(px, pz) + 0.1, pz, 0.8 + rng() * 0.95);
      }
    }
  }

  // ---------------------------------------------------------------------
  // Spawn and harbor foreground. One continuous straight, so one patchwork
  // build: concrete, dirt, gravel and grass cells on the quay side,
  // village ground and a low berm on the inland side, drainage channels
  // behind both guardrails, slab joints, curb blocks and quay edge detail
  // where the spline normal reaches the quay line.
  // ---------------------------------------------------------------------

  type PatchKind = "concrete" | "dirt" | "gravel" | "grass";
  const patchBuilder: Record<PatchKind, BuilderKind> = {
    concrete: "basalt",
    dirt: "dirt",
    gravel: "dirt",
    grass: "ground"
  };
  const patchPal: Record<PatchKind, Pal> = {
    concrete: PAL.concrete,
    dirt: PAL.dirtPatch,
    gravel: PAL.gravel,
    grass: PAL.grassPatch
  };
  const patchLift: Record<PatchKind, number> = {
    concrete: 0.05, gravel: 0.035, dirt: 0.02, grass: 0.01
  };

  const buildPatchwork = (side: number, bands: number[], berm: boolean): void => {
    const set = builders.spawnHarbor;
    const step = 7;
    const stations = stationsIn(SECTORS.spawnHarbor.start, SECTORS.spawnHarbor.end, step);
    // Grid points shared by cells; per cell lift is applied per quad.
    const grid = stations.map((st) => bands.map((dist) => {
      const { x, z } = pointXZ(st, side, dist);
      let y = terrainHeight(x, z) + 0.09;
      if (berm) {
        const bermProfile = Math.exp(-(((dist - 24) / 7.5) ** 2));
        y += bermProfile * (0.35 + valueNoise2(st.s * 0.03, side * 6.1) * 0.55);
      }
      return { x, y, z };
    }));
    for (let r = 0; r < stations.length - 1; r++) {
      for (let b = 0; b < bands.length - 1; b++) {
        const distMid = (bands[b] + bands[b + 1]) / 2;
        const roll = hash2(r * 3.7 + side * 19.3, b * 7.9 + side * 5.1);
        let kind: PatchKind;
        if (side > 0) {
          // Quay side: working apron near the road, mixed ground beyond.
          if (distMid < 16) kind = roll < 0.45 ? "gravel" : roll < 0.8 ? "dirt" : "grass";
          else if (distMid < 42) kind = roll < 0.48 ? "concrete" : roll < 0.68 ? "dirt" : roll < 0.86 ? "grass" : "gravel";
          else kind = roll < 0.34 ? "grass" : roll < 0.58 ? "concrete" : roll < 0.8 ? "dirt" : "gravel";
        } else {
          // Inland village slope: grass and grove lead. Dirt only as a
          // near road apron register, concrete only as path fragments
          // close in, or the hillside reads as plowed brown stripes.
          if (distMid < 16) kind = roll < 0.52 ? "grass" : roll < 0.78 ? "dirt" : "gravel";
          else if (distMid < 34) kind = roll < 0.78 ? "grass" : roll < 0.9 ? "dirt" : "concrete";
          else kind = roll < 0.92 ? "grass" : "dirt";
        }
        const cellCenterX = (grid[r][b].x + grid[r + 1][b + 1].x) / 2;
        const cellCenterZ = (grid[r][b].z + grid[r + 1][b + 1].z) / 2;
        if (terrainHeight(cellCenterX, cellCenterZ) < 0.35) continue;
        const builderKind = patchBuilder[kind];
        const lift = patchLift[kind];
        const cellShade = 0.9 + hash2(r * 9.1, b * 4.3 + side) * 0.18;
        let color = scaleRgb(pal(patchPal[kind], builderKind), cellShade);
        if (kind === "concrete" && roll > 0.9) color = scaleRgb(pal(PAL.concreteDark, builderKind), cellShade);
        if (kind === "grass" && roll > 0.82) color = scaleRgb(pal(PAL.dryGrass, builderKind), cellShade);
        const corner = (rr: number, bb: number): Vtx => {
          const p = grid[rr][bb];
          const grain = 0.94 + valueNoise2(p.x * 0.16, p.z * 0.16) * 0.12;
          const g: readonly [number, number, number, number] =
            kind === "gravel" ? [distMid, 0.42, 0.94, 1.0]
            : kind === "dirt" ? [distMid, 0.52, 0.94, 0.15]
            : kind === "concrete" ? [distMid, 0.40, 0.96, 0.0]
            : [distMid, 0.56, 0.94, -0.7];
          return {
            x: p.x, y: p.y + lift, z: p.z,
            c: scaleRgb(color, grain),
            u: p.x / 5.2, v: p.z / 5.2, g
          };
        };
        set[builderKind].addQuad(
          corner(r, b), corner(r, b + 1), corner(r + 1, b), corner(r + 1, b + 1),
          side < 0
        );
        // Dress the cell so patch color is not the only signal.
        const cx = (grid[r][b].x + grid[r + 1][b + 1].x) / 2;
        const cz = (grid[r][b].z + grid[r + 1][b + 1].z) / 2;
        if (kind === "grass") {
          const n = Math.round((7 + rng() * 7) * q.density);
          for (let i = 0; i < n; i++) {
            const px = cx + (rng() - 0.5) * step * 0.9;
            const pz = cz + (rng() - 0.5) * (bands[b + 1] - bands[b]) * 0.9;
            addTuft(px, terrainHeight(px, pz) + 0.1, pz, 0.75 + rng() * 0.8);
          }
        } else if (kind === "dirt" && rng() < 0.5) {
          const n = Math.round(3 * q.density);
          for (let i = 0; i < n; i++) {
            const px = cx + (rng() - 0.5) * step;
            const pz = cz + (rng() - 0.5) * (bands[b + 1] - bands[b]);
            addTuft(px, terrainHeight(px, pz) + 0.1, pz, 0.65 + rng() * 0.6);
          }
          if (rng() < 0.35) addRock(cx, terrainHeight(cx, cz) + 0.1, cz, 0.25 + rng() * 0.55);
        } else if (kind === "gravel" && rng() < 0.4) {
          addRock(cx + (rng() - 0.5) * 3, terrainHeight(cx, cz) + 0.09, cz + (rng() - 0.5) * 3, 0.2 + rng() * 0.45);
        }
      }
    }

    // Slab joints: longitudinal seams plus cross joints every third cell,
    // dark inset strips floating a hair over the patchwork.
    const jointColor = scaleRgb(pal(PAL.darkWet, "dark"), 1.05);
    if (side > 0) {
      for (const jointDist of [23, 38, 57]) {
        const rows: Vtx[][] = stations.map((st) => [jointDist - 0.09, jointDist + 0.09].map((dist) => {
          const { x, z } = pointXZ(st, side, dist);
          return {
            x, y: terrainHeight(x, z) + 0.17, z, c: jointColor,
            u: st.s / 4, v: dist / 4, g: [dist, 0.72, 0.62, 0.0] as const
          };
        }));
        set.dark.addStrip(rows, false);
      }
      for (let r = 0; r < stations.length - 1; r += 3) {
        const st = stations[r];
        const quad = (dist: number, along: number): Vtx => {
          const { x, z } = pointXZ(st, side, dist);
          const px = x + st.tx * along;
          const pz = z + st.tz * along;
          return {
            x: px, y: terrainHeight(px, pz) + 0.17, z: pz, c: jointColor,
            u: px / 4, v: pz / 4, g: [dist, 0.72, 0.62, 0.0] as const
          };
        };
        set.dark.addQuad(quad(13, -0.09), quad(68, -0.09), quad(13, 0.09), quad(68, 0.09), false);
      }
    }

    // Drainage channel behind the guardrail, with culvert blocks crossing
    // it at intervals and curb blocks on the apron edge.
    const channelRows: Vtx[][] = stations.map((st) => [10.7, 11.55].map((dist) => {
      const { x, z } = pointXZ(st, side, dist);
      return {
        x, y: terrainHeight(x, z) + 0.13, z,
        c: scaleRgb(pal(PAL.darkWet, "dark"), 0.85 + valueNoise2(st.s * 0.18, side * 2) * 0.25),
        u: st.s / 4, v: dist / 4, g: [dist, 0.95, 0.58, 0.0] as const
      };
    }));
    set.dark.addStrip(channelRows, side < 0);
    const edgeRows: Vtx[][] = stations.map((st) => [11.55, 11.95].map((dist) => {
      const { x, z } = pointXZ(st, side, dist);
      return {
        x, y: terrainHeight(x, z) + 0.16, z,
        c: scaleRgb(pal(PAL.concreteDark, "basalt"), 0.92 + valueNoise2(st.s * 0.3, side) * 0.16),
        u: st.s / 3.4, v: dist / 3.4, g: [dist, 0.44, 0.90, 0.0] as const
      };
    }));
    set.basalt.addStrip(edgeRows, side < 0);

    for (let s = SECTORS.spawnHarbor.start * trackLength + 26; s < SECTORS.spawnHarbor.end * trackLength - 10; s += 52 + rng() * 26) {
      const st = stationAt(s);
      const { x, z } = pointXZ(st, side, 11.1);
      addBlock(x, terrainHeight(x, z) + 0.22, z, Math.atan2(-st.nz * side, st.nx * side), 1.15);
    }
    const curbStations = stationsIn(SECTORS.spawnHarbor.start + 0.004, SECTORS.spawnHarbor.end - 0.004, 4.6);
    for (const st of curbStations) {
      if (rng() > 0.62 * q.density + 0.2) continue;
      const { x, z } = pointXZ(st, side, 12.6);
      addBlock(x, terrainHeight(x, z) + 0.2, z,
        Math.atan2(st.tx, st.tz) + Math.PI / 2 + (rng() - 0.5) * 0.1, 0.85);
    }
  };

  buildPatchwork(1, [9.6, 13, 17.5, 23, 30, 38, 47, 57, 68, 80, 93], false);
  buildPatchwork(-1, [9.6, 14, 20, 28, 38, 50, 64, 80], true);

  // Quay edge detail. The quay face runs along z 346 to 354 south of the
  // harbor straight; follow it from the spline by solving the lateral
  // distance that lands on that line, so the edge strip, dark seam, curb
  // blocks and riprap stay registered with the existing quay furniture.
  {
    const set = builders.spawnHarbor;
    const stations = stationsIn(-0.012, 0.14, 6);
    interface QuayPoint { st: Station; dist: number }
    const quay: QuayPoint[] = [];
    for (const st of stations) {
      if (st.nz < 0.3) continue;
      const dist = (346 - st.z) / st.nz;
      if (dist < 68 || dist > 165) continue;
      quay.push({ st, dist });
    }
    if (quay.length > 2) {
      const edgeRows: Vtx[][] = quay.map(({ st, dist }) => [dist - 1.5, dist + 0.5].map((d) => {
        const { x, z } = pointXZ(st, 1, d);
        return {
          x, y: Math.max(terrainHeight(x, z) + 0.14, 1.14), z,
          c: scaleRgb(pal(PAL.concreteDark, "basalt"), 0.9 + valueNoise2(st.s * 0.22, 7) * 0.2),
          u: st.s / 3.4, v: d / 3.4, g: [d, 0.48, 0.90, 0.0] as const
        };
      }));
      set.basalt.addStrip(edgeRows, false);
      const seamRows: Vtx[][] = quay.map(({ st, dist }) => [dist - 1.85, dist - 1.55].map((d) => {
        const { x, z } = pointXZ(st, 1, d);
        return {
          x, y: Math.max(terrainHeight(x, z) + 0.16, 1.16), z,
          c: pal(PAL.darkWet, "dark"),
          u: st.s / 4, v: d / 4, g: [d, 0.88, 0.60, 0.0] as const
        };
      }));
      set.dark.addStrip(seamRows, false);
      for (const { st, dist } of quay) {
        if (rng() < 0.85) {
          const { x, z } = pointXZ(st, 1, dist - 0.55);
          addBlock(x, Math.max(terrainHeight(x, z), 1.05) + 0.24, z,
            Math.atan2(st.tx, st.tz) + Math.PI / 2, 0.95);
        }
        const riprapN = Math.round(2.4 * q.density);
        for (let i = 0; i < riprapN; i++) {
          if (rng() > 0.75) continue;
          const d = dist + 2.2 + rng() * 3.4;
          const { x, z } = pointXZ(st, 1, d);
          const px = x + st.tx * (rng() - 0.5) * 6;
          const pz = z + st.tz * (rng() - 0.5) * 6;
          addRock(px, Math.max(terrainHeight(px, pz), -0.6) + 0.25, pz, 0.55 + rng() * 1.25);
        }
      }
    }
  }

  // Spawn berm rocks and tufts: the start straight gets a planted edge
  // instead of flat mown ground on both sides.
  {
    const stations = stationsIn(-0.05, 0.03, 3.2);
    for (const st of stations) {
      for (const side of [-1, 1]) {
        if (rng() < 0.55 * q.density) {
          const dist = 14 + rng() * 16;
          const { x, z } = pointXZ(st, side, dist);
          const px = x + st.tx * (rng() - 0.5) * 3;
          const pz = z + st.tz * (rng() - 0.5) * 3;
          addTuft(px, terrainHeight(px, pz) + 0.12, pz, 0.85 + rng() * 0.8);
        }
        if (rng() < 0.2 * q.density) {
          const dist = 12.5 + rng() * 10;
          const { x, z } = pointXZ(st, side, dist);
          addRock(x, terrainHeight(x, z) + 0.12, z, 0.3 + rng() * 0.8);
        }
      }
    }
  }

  // ---------------------------------------------------------------------
  // Instanced geometry: displaced icosahedron rocks, basalt blocks and
  // grass tufts (alpha cross cards when the slice grass map is supplied,
  // otherwise an original blade fan).
  // ---------------------------------------------------------------------

  const rockGeometry = (): THREE.BufferGeometry => {
    const geo = new THREE.IcosahedronGeometry(0.62, 0);
    const pos = geo.attributes.position as THREE.BufferAttribute;
    const colors = new Float32Array(pos.count * 3);
    const v = new THREE.Vector3();
    for (let i = 0; i < pos.count; i++) {
      v.fromBufferAttribute(pos, i);
      // Displacement keyed on rounded position so duplicated polyhedron
      // vertices move together and faces stay welded.
      const key = hash2(Math.round(v.x * 40) * 3.1, Math.round(v.y * 40) * 7.7 + Math.round(v.z * 40));
      const k = 0.78 + key * 0.48;
      v.multiplyScalar(k);
      v.y *= 0.74;
      pos.setXYZ(i, v.x, v.y, v.z);
      const shade = 0.72 + key * 0.4 + clamp(v.y, -0.4, 0.5) * 0.22;
      const base = rockMat.textured ? [1.02, 0.98, 0.9] : hexRgb(0x8a7f6e);
      colors[i * 3] = base[0] * shade;
      colors[i * 3 + 1] = base[1] * shade;
      colors[i * 3 + 2] = base[2] * shade;
    }
    geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    if (!geo.attributes.uv) {
      geo.setAttribute("uv", new THREE.BufferAttribute(new Float32Array(pos.count * 2), 2));
    }
    geo.computeVertexNormals();
    geo.computeBoundingSphere();
    return geo;
  };

  const blockGeometry = (): THREE.BufferGeometry => {
    const geo = new THREE.BoxGeometry(1.7, 0.55, 0.78);
    const pos = geo.attributes.position as THREE.BufferAttribute;
    const uv = geo.attributes.uv as THREE.BufferAttribute;
    const colors = new Float32Array(pos.count * 3);
    for (let i = 0; i < pos.count; i++) {
      const y = pos.getY(i);
      const shade = y > 0.2 ? 1.1 : y < -0.2 ? 0.62 : 0.88;
      const base = blockMat.textured ? [1, 0.99, 0.96] : hexRgb(0x6a655c);
      colors[i * 3] = base[0] * shade;
      colors[i * 3 + 1] = base[1] * shade;
      colors[i * 3 + 2] = base[2] * shade;
      uv.setXY(i, uv.getX(i) * 0.55, uv.getY(i) * 0.55);
    }
    geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    geo.computeBoundingSphere();
    return geo;
  };

  const tuftGeometry = (): THREE.BufferGeometry => {
    const pos: number[] = [];
    const col: number[] = [];
    const uv: number[] = [];
    const idx: number[] = [];
    const push = (x: number, y: number, z: number, shade: number, u: number, v: number): number => {
      const i = pos.length / 3;
      pos.push(x, y, z);
      const base = grassMat.textured ? [1, 1, 1] : hexRgb(0x5d7f3c);
      col.push(base[0] * shade, base[1] * shade, base[2] * shade);
      uv.push(u, v);
      return i;
    };
    if (grassMat.textured) {
      // Two crossed alpha cards, origin at the root line.
      for (const angle of [0, Math.PI / 2]) {
        const dx = Math.cos(angle) * 0.55;
        const dz = Math.sin(angle) * 0.55;
        const a = push(-dx, 0, -dz, 0.55, 0, 0);
        const b = push(dx, 0, dz, 0.55, 1, 0);
        const c = push(-dx * 0.82, 1, -dz * 0.82, 1.08, 0, 1);
        const d = push(dx * 0.82, 1, dz * 0.82, 1.08, 1, 1);
        idx.push(a, b, c, b, d, c);
      }
    } else {
      // Blade fan: seven tapered blades leaning out from a root point.
      const bladeRng = mulberry(4242);
      for (let blade = 0; blade < 7; blade++) {
        const angle = (blade / 7) * Math.PI * 2 + bladeRng() * 0.5;
        const lean = 0.22 + bladeRng() * 0.3;
        const height = 0.78 + bladeRng() * 0.42;
        const width = 0.075;
        const px = Math.cos(angle + Math.PI / 2) * width;
        const pz = Math.sin(angle + Math.PI / 2) * width;
        const tipX = Math.cos(angle) * lean;
        const tipZ = Math.sin(angle) * lean;
        const a = push(-px, 0, -pz, 0.5, 0, 0);
        const b = push(px, 0, pz, 0.5, 1, 0);
        const c = push(tipX, height, tipZ, 1.15, 0.5, 1);
        idx.push(a, b, c);
      }
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(pos), 3));
    geo.setAttribute("color", new THREE.BufferAttribute(new Float32Array(col), 3));
    geo.setAttribute("uv", new THREE.BufferAttribute(new Float32Array(uv), 2));
    geo.setIndex(idx);
    geo.computeVertexNormals();
    geo.computeBoundingSphere();
    return geo;
  };

  const group = new THREE.Group();
  group.name = "GateTerrainOverlay";

  const stats: GateTerrainStats = {
    meshes: 0,
    triangles: 0,
    instances: 0,
    drawCalls: 0,
    quality: qualityName,
    sectors: {}
  };

  const renderOrder: Record<BuilderKind, number> = {
    cliff: 0, basalt: 0, ground: 1, dirt: 1, dark: 2
  };

  // One mesh per material kind across all sectors. Per sector meshes
  // paid 12 to 15 draws with bounding spheres so large that frustum
  // culling rarely dropped the far sectors; merged kinds draw 5.
  const sectorGeometries: Record<string, Partial<Record<BuilderKind, THREE.BufferGeometry>>> = {};
  for (const [sectorName, set] of Object.entries(builders)) {
    const sectorStats: GateTerrainSectorStats = { meshes: 0, triangles: 0 };
    sectorGeometries[sectorName] = {};
    for (const kind of Object.keys(set) as BuilderKind[]) {
      const geometry = set[kind].build();
      if (!geometry) continue;
      sectorGeometries[sectorName][kind] = geometry;
      sectorStats.meshes += 1;
      sectorStats.triangles += set[kind].triangles;
    }
    stats.sectors[sectorName] = sectorStats;
    stats.triangles += sectorStats.triangles;
  }
  for (const kind of Object.keys(materials) as BuilderKind[]) {
    const parts = Object.values(sectorGeometries)
      .map((entry) => entry[kind])
      .filter((entry): entry is THREE.BufferGeometry => Boolean(entry));
    if (parts.length === 0) continue;
    let geometry = parts[0];
    if (parts.length > 1) {
      const positions: number[] = [];
      const colors: number[] = [];
      const uvs: number[] = [];
      const grounds: number[] = [];
      const indices: number[] = [];
      for (const part of parts) {
        const base = positions.length / 3;
        const pos = part.attributes.position as THREE.BufferAttribute;
        const col = part.attributes.color as THREE.BufferAttribute;
        const uv = part.attributes.uv as THREE.BufferAttribute;
        const gnd = part.attributes.aGround as THREE.BufferAttribute;
        for (let i = 0; i < pos.count; i++) {
          positions.push(pos.getX(i), pos.getY(i), pos.getZ(i));
          colors.push(col.getX(i), col.getY(i), col.getZ(i));
          uvs.push(uv.getX(i), uv.getY(i));
          grounds.push(gnd.getX(i), gnd.getY(i), gnd.getZ(i), gnd.getW(i));
        }
        const index = part.index as THREE.BufferAttribute;
        for (let i = 0; i < index.count; i++) indices.push(base + index.getX(i));
        part.dispose();
      }
      geometry = new THREE.BufferGeometry();
      geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(positions), 3));
      geometry.setAttribute("color", new THREE.BufferAttribute(new Float32Array(colors), 3));
      geometry.setAttribute("uv", new THREE.BufferAttribute(new Float32Array(uvs), 2));
      geometry.setAttribute("aGround", new THREE.BufferAttribute(new Float32Array(grounds), 4));
      geometry.setIndex(indices);
      geometry.computeVertexNormals();
      geometry.computeBoundingSphere();
    }
    const mesh = new THREE.Mesh(geometry, materials[kind].material);
    mesh.name = `GateTerrain:${kind}`;
    mesh.receiveShadow = true;
    mesh.castShadow = false;
    mesh.renderOrder = renderOrder[kind];
    group.add(mesh);
    stats.meshes += 1;
  }

  const addInstanced = (
    name: string,
    geometry: THREE.BufferGeometry,
    material: THREE.Material,
    specs: InstanceSpec[],
    castShadow: boolean
  ): void => {
    if (specs.length === 0) return;
    const mesh = new THREE.InstancedMesh(geometry, material, specs.length);
    mesh.name = name;
    const matrix = new THREE.Matrix4();
    const quat = new THREE.Quaternion();
    const euler = new THREE.Euler();
    const pos = new THREE.Vector3();
    const scale = new THREE.Vector3();
    const color = new THREE.Color();
    specs.forEach((spec, i) => {
      euler.set(spec.tiltX, spec.rotY, spec.tiltZ, "YXZ");
      quat.setFromEuler(euler);
      pos.set(spec.x, spec.y, spec.z);
      scale.set(spec.scale, spec.scaleY, spec.scale);
      matrix.compose(pos, quat, scale);
      mesh.setMatrixAt(i, matrix);
      color.setRGB(spec.color[0], spec.color[1], spec.color[2]);
      mesh.setColorAt(i, color);
    });
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    mesh.castShadow = castShadow;
    mesh.receiveShadow = castShadow;
    mesh.computeBoundingSphere();
    group.add(mesh);
    const geoTris = (geometry.index ? geometry.index.count : geometry.attributes.position.count) / 3;
    stats.meshes += 1;
    stats.instances += specs.length;
    stats.triangles += geoTris * specs.length;
  };

  const logGeometry = (): THREE.BufferGeometry => {
    const geo = new THREE.CylinderGeometry(0.17, 0.26, 3.4, 7, 3);
    geo.rotateZ(Math.PI / 2);
    const pos = geo.attributes.position as THREE.BufferAttribute;
    const colors = new Float32Array(pos.count * 3);
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i);
      const end = smoothstep(1.35, 1.7, Math.abs(x));
      const shade = 0.72 + valueNoise2(x * 2.4, pos.getY(i) * 3.1) * 0.4;
      const base = rockMat.textured ? [0.9, 0.8, 0.66] : hexRgb(0x6b4e33);
      const cut = rockMat.textured ? [1.25, 1.1, 0.88] : hexRgb(0xa8895e);
      colors[i * 3] = lerp(base[0] * shade, cut[0], end);
      colors[i * 3 + 1] = lerp(base[1] * shade, cut[1], end);
      colors[i * 3 + 2] = lerp(base[2] * shade, cut[2], end);
    }
    geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    geo.computeVertexNormals();
    geo.computeBoundingSphere();
    return geo;
  };

  // No shadow casting for overlay scatter: one instanced mesh spans
  // every sector, so its bounding sphere always intersects the shadow
  // camera and small rocks replayed into every shadow map. Contact
  // shading and terrain AO carry the grounding at this scale.
  addInstanced("GateTerrain:logs", logGeometry(), logMat.material, logs, false);
  addInstanced("GateTerrain:rocks", rockGeometry(), rockMat.material, rocks, false);
  addInstanced("GateTerrain:blocks", blockGeometry(), blockMat.material, blocks, false);
  addInstanced("GateTerrain:grassTufts", tuftGeometry(), grassMat.material, tufts, false);

  stats.drawCalls = stats.meshes;
  stats.triangles = Math.round(stats.triangles);
  group.userData.gateTerrainStats = stats;
  return { group, stats };
}
