import * as THREE from "three";
import {
  MOUNTAIN_PASS,
  TRACK_LENGTH,
  TRACK_SAMPLES,
  mountainPassCliffSide,
  mountainPassWeight,
  type TrackSample
} from "../sim/track.js";
import type { QualityName } from "../sim/quality.js";
import {
  applyGroundBlend,
  type GroundKind,
  type SliceTextures,
  type SurfaceSet,
  type WorldTextures
} from "./textures.js";
import { clamp, fbm2, lerp, mulberry, smoothstep, valueNoise2 } from "./worldGeometry.js";
import { applyTerrainSplatGrade, type SplatData } from "./terrainSplat.js";
import { inRoadReliefCorridor } from "./roadRelief.js";

// Gate sector terrain overlay for the Hakone Valley circuit.
//
// The authored gate sectors (village, cedar pass, hairpin) replaced old
// procedural dressing with placed models, but the landform itself stayed
// smooth: a tan olive wall behind the coffee rows, a dark smooth slope over
// the hairpin, an empty harbor foreground and a flat spawn. This module
// dresses that landform with original procedural geometry only:
//
// - authored coffee corridor, asymmetric cut bank terraces with
//   fractured strata risers, selective retaining, carved gullies and
//   ridged backdrop on the right, forest slope with farmhouse
//   clearings on the left, graded shoulder and drainage ditch behind
//   both guardrails, worn road edge detail, and per vertex curvature,
//   canopy, strata and clearing data for the splat grade;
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
  /** Scatter instances pushed out to the placement margin. */
  marginPushOuts: number;
  visibleDraws: number;
  visibleTriangles: number;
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
  /** Distance gate per mesh by kind. Call with the car focus. */
  update: (focus: { x: number; z: number }) => void;
}

// Gate sector fractions, matching the authored gate inventory in world.ts.
// Ribbons feather a little past the cores so terrace height morphs back
// into the plain terrain skin instead of ending in a shell edge.
const SECTORS = {
  village: { start: -0.058, end: 0.142 },
  cedarPass: { start: 0.368, end: 0.487 },
  hairpin: { start: 0.474, end: 0.737 },
  mountainPass: {
    start: MOUNTAIN_PASS.startFraction,
    end: MOUNTAIN_PASS.endFraction
  }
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

// Tint values are register steers over photographic layers that
// already carry biome hue, not surface colors. The green entries
// used to sit near [0.52, 0.84, 0.52], which squared the photo
// saturation into flat canopy green. They now stay within about
// 0.75 to 1.05 per channel; luminance still carries the register.
const PAL = {
  strataLight: { t: [0.86, 0.85, 0.80], h: 0x8a7f68 },
  strataMid: { t: [0.89, 0.89, 0.84], h: 0x71685a },
  strataDark: { t: [0.78, 0.77, 0.74], h: 0x5d554b },
  moss: { t: [0.70, 0.88, 0.66], h: 0x4d6b3a },
  benchGrass: { t: [0.78, 0.90, 0.70], h: 0x55763c },
  coffeeRow: { t: [0.66, 0.86, 0.66], h: 0x33582f },
  soil: { t: [0.76, 0.70, 0.60], h: 0x5f4f3a },
  talus: { t: [0.82, 0.79, 0.72], h: 0x857763 },
  groveDark: { t: [0.66, 0.86, 0.66], h: 0x2f5230 },
  groveOlive: { t: [0.80, 0.93, 0.72], h: 0x4f7038 },
  scrub: { t: [0.82, 0.87, 0.70], h: 0x71804a },
  rockOutcrop: { t: [0.86, 0.84, 0.78], h: 0x6f6a5e },
  concrete: { t: [0.82, 0.81, 0.78], h: 0x8f8b7f },
  concreteDark: { t: [0.72, 0.72, 0.70], h: 0x6d6a61 },
  gravel: { t: [0.78, 0.75, 0.68], h: 0x7a7060 },
  dirtPatch: { t: [0.70, 0.64, 0.54], h: 0x655741 },
  grassPatch: { t: [0.78, 0.90, 0.70], h: 0x5c7f3e },
  dryGrass: { t: [0.86, 0.88, 0.70], h: 0x7d8448 },
  basalt: { t: [0.98, 0.98, 0.98], h: 0x55504a },
  darkWet: { t: [0.34, 0.38, 0.32], h: 0x2c2f26 },
  sediment: { t: [0.88, 0.80, 0.64], h: 0x8a7558 }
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
  /**
   * Splat grade data: curvature -1..1, baked canopy shade,
   * strata phase, building clearing mask. See terrainSplat.ts.
   * Sites that do not set it get a neutral default in GeoBuilder.
   */
  sp?: SplatData;
}

/** Merged indexed geometry accumulator with vertex colors and uvs. */
class GeoBuilder {
  private pos: number[] = [];
  private col: number[] = [];
  private uv: number[] = [];
  private gnd: number[] = [];
  private spl: number[] = [];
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
    const sp = v.sp ?? [0, 0, 0, 0];
    this.spl.push(sp[0], sp[1], sp[2], sp[3]);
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
   * One quad fanned around a raised or settled centre offset
   * by position hash. The plain addQuad cell
   * was a flat plate with one normal; a field of them at 2.3 m
   * printed faceted tiles across the harbor foreground and garage
   * slope, the literal block read. Bilinear colour, uv and data
   * keep the registers registered while the surface breaks light
   * at half cell scale. Amplitude in metres, signed by hash so
   * neighbouring cells hummock and settle independently.
   */
  addQuadRelief(a: Vtx, b: Vtx, c: Vtx, d: Vtx, flip: boolean,
    amplitude = 0.055): void {
    const mixVtx = (p: Vtx, q: Vtx, t: number, lift: number): Vtx => {
      const g = p.g && q.g
        ? [lerp(p.g[0], q.g[0], t), lerp(p.g[1], q.g[1], t),
          lerp(p.g[2], q.g[2], t), lerp(p.g[3], q.g[3], t)] as const
        : p.g ?? q.g;
      const sp = p.sp && q.sp
        ? [lerp(p.sp[0], q.sp[0], t), lerp(p.sp[1], q.sp[1], t),
          lerp(p.sp[2], q.sp[2], t), lerp(p.sp[3], q.sp[3], t)] as const
        : p.sp ?? q.sp;
      return {
        x: lerp(p.x, q.x, t), y: lerp(p.y, q.y, t) + lift,
        z: lerp(p.z, q.z, t),
        c: mixRgb(p.c, q.c, t),
        u: lerp(p.u, q.u, t), v: lerp(p.v, q.v, t), g, sp
      };
    };
    const liftAt = (x: number, z: number, scale: number): number =>
      (hash2(Math.round(x * 7.3) * 1.7, Math.round(z * 7.3) * 2.9) - 0.42)
      * amplitude * scale;
    // Centre fan, four triangles: the 2 by 2 grid version cost
    // six extra triangles per cell across about eight thousand
    // patchwork cells, which spent the frame budget on foreground
    // nobody drives over. The fan breaks the single flat normal
    // into four at a third of that cost.
    const mid = mixVtx(mixVtx(a, b, 0.5, 0), mixVtx(c, d, 0.5, 0), 0.5, 0);
    mid.y += liftAt(mid.x, mid.z, 1.0);
    // Centre shade follows its lift: settled centres sit in their
    // own contact shade, hummocks catch light. Without this the
    // relief is geometry the eye cannot see under flat sun.
    const midShade = 0.94 + clamp(mid.y
      - (a.y + b.y + c.y + d.y) / 4, -0.08, 0.08) * 0.9;
    mid.c = scaleRgb(mid.c, midShade);
    const ia = this.push(a);
    const ib = this.push(b);
    const ic = this.push(c);
    const id = this.push(d);
    const im = this.push(mid);
    if (flip) {
      this.idx.push(ia, im, ib, ib, im, id, id, im, ic, ic, im, ia);
    } else {
      this.idx.push(ia, ib, im, ib, id, im, id, ic, im, ic, ia, im);
    }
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
    geo.setAttribute("aSplat", new THREE.BufferAttribute(new Float32Array(this.spl), 4));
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
  bank: number;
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
      // Authored splat grade over the photographic stack, merged
      // corridor meshes only: they carry the aSplat attribute.
      // Instanced scatter (groundData false) keeps the plain blend.
      if (options.groundData ?? true) {
        applyTerrainSplatGrade(material, options.groundKind);
      }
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
  const groundMat = makeMaterial(deps.materials?.ground, sets.ground, [0.86, 0.96, 0.76],
    { roughness: 0.98, normalScale: 0.8, polygonOffset: -2, groundKind: "ground" });
  const dirtMat = makeMaterial(deps.materials?.dirt, sets.dirt, [0.88, 0.84, 0.78],
    { roughness: 0.98, normalScale: 0.9, polygonOffset: -2, groundKind: "dirt" });
  const basaltMat = makeMaterial(deps.materials?.basalt, sets.basalt, [0.84, 0.84, 0.82],
    { roughness: 0.95, normalScale: 1.2, polygonOffset: -1, groundKind: "basalt" });
  const darkMat = makeMaterial(deps.materials?.dark, sets.dirt, [1, 1, 1],
    { roughness: 1, polygonOffset: -4, groundKind: "dark" });
  // Instanced scatter has no aGround attribute; world position,
  // slope and vertex tint still drive the blend, so rocks stop
  // sampling one texel through zero UVs and blocks read as jointed
  // stone or concrete instead of stretched rock photograph.
  const rockMat = makeMaterial(deps.materials?.rock, sets.rock, [0.72, 0.74, 0.68],
    { roughness: 0.97, normalScale: 1.2, flatShading: true, groundKind: "cliff", groundData: false });
  const blockMat = makeMaterial(deps.materials?.block, sets.block, [0.82, 0.82, 0.80],
    { roughness: 0.95, normalScale: 1.1, groundKind: "basalt", groundData: false });
  const logMat = makeMaterial(undefined, sets.rock, [0.8, 0.72, 0.62],
    { roughness: 0.98, normalScale: 1.0, groundKind: "dirt", groundData: false });
  const litterMat = makeMaterial(undefined, sets.dirt, [0.86, 0.82, 0.74],
    { roughness: 1, normalScale: 0.7, polygonOffset: -3, groundKind: "dark", groundData: false });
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
    if (grassAlpha) material.color.setRGB(0.74, 0.86, 0.66);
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
      corridorHalf: lerp(a.corridorHalf, b.corridorHalf, t),
      bank: lerp(a.bank, b.bank, t)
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
    village: newBuilderSet(),
    cedarPass: newBuilderSet(),
    hairpin: newBuilderSet(),
    mountainPass: newBuilderSet()
  };

  const rocks: InstanceSpec[] = [];
  const blocks: InstanceSpec[] = [];
  const tufts: InstanceSpec[] = [];
  const logs: InstanceSpec[] = [];
  // Leaf litter and root mat patches: flattened irregular discs
  // that carry the forest floor register as geometry, so the
  // ground under canopy and along the road edge has a physical
  // layer with silhouette and contact shade, not only a shader
  // tint on a smooth bank.
  const litter: InstanceSpec[] = [];

  const rockColor = (): RGB => {
    const k = 0.60 + rng() * 0.30;
    if (rockMat.textured) return [k * 1.04, k, k * 0.9];
    return scaleRgb(hexRgb(0x776c5e), k);
  };
  const blockColor = (): RGB => {
    const k = 0.66 + rng() * 0.28;
    if (blockMat.textured) return [k, k * 0.99, k * 0.96];
    return scaleRgb(hexRgb(0x5d5850), k);
  };
  const tuftColor = (): RGB => {
    const dry = rng();
    if (grassMat.textured) {
      const k = 0.70 + rng() * 0.22;
      return [k * lerp(0.88, 1.04, dry), k, k * lerp(0.72, 0.82, dry)];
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
  const addLitter = (x: number, y: number, z: number, scale: number): void => {
    // Thin by position hash: about seven thousand mats submitted
    // as one all sector instanced mesh, and the surplus read as
    // slope dots. The splat litter register carries continuity
    // between the mats that stay.
    const hash = Math.sin(x * 127.1 + z * 311.7) * 43758.5453;
    if (hash - Math.floor(hash) < 0.42) return;
    const wet = rng();
    litter.push({
      x, y, z,
      rotY: rng() * Math.PI * 2,
      scale,
      // Elongated along one axis so mats read as drifted litter
      // runs, not round dots stamped on the slope.
      scaleY: scale * (0.42 + rng() * 0.34),
      tiltX: (rng() - 0.5) * 0.22,
      tiltZ: (rng() - 0.5) * 0.22,
      // Register tint over the dirt and forest photo layers:
      // wet litter dark and cool, dry litter warm. Near neutral
      // channels, the photograph carries the hue.
      color: [
        lerp(0.50, 0.74, wet) * (0.88 + rng() * 0.22),
        lerp(0.54, 0.70, wet) * (0.88 + rng() * 0.22),
        lerp(0.48, 0.58, wet) * (0.88 + rng() * 0.22)
      ]
    });
  };
  const addTuft = (x: number, y: number, z: number, scale: number): void => {
    // Tufts stay ground cover: capped scale and never in water, so a
    // ledge tuft cannot read as a mini cone tree on the cliff face.
    if (y < 1.0) return;
    const capped = Math.min(scale, 1.05);
    tufts.push({
      x, y, z,
      rotY: rng() * Math.PI * 2,
      scale: capped,
      scaleY: capped * (0.8 + rng() * 0.4),
      tiltX: (rng() - 0.5) * 0.16,
      tiltZ: (rng() - 0.5) * 0.16,
      color: tuftColor()
    });
  };

  // ---------------------------------------------------------------------
  // Coffee authored corridor, approach to farmhouse. Asymmetric by
  // design: the right side is a high cut bank of irregular terraces
  // with fractured strata risers, selective retaining, gully carves
  // and a ridged backdrop slope; the left side is a low forest slope
  // with root mounds, leaf litter registers and flattened farmhouse
  // clearings. Both sides share a graded shoulder and drainage ditch
  // strip behind the guardrail and worn road edge detail.
  //
  // The mesh is authored at corridor density, stations every 1.35 to
  // 1.6 m and profile columns subdivided so no band is a smooth
  // ruled ribbon: risers carry fracture displacement and strata
  // course ledges, treads drift and merge, gullies are carved into
  // the grid itself (the dark ribbon then sits in the carve), and
  // every vertex bakes curvature, canopy shade, strata phase,
  // clearing mask, moisture, AO and layer bias for the splat grade
  // in terrainSplat.ts over the photographic layers in textures.ts.
  // Height still probes the world terrain function, so the corridor
  // tracks the regraded landform and feathers back to the terrain
  // skin at the sector ends instead of ending in a shell edge.
  // ---------------------------------------------------------------------

  interface ProfileColumn {
    d: number;
    /** Height as a fraction of the probed wall height, or -1 for terrain skin. */
    f: number;
    /** Material class of the band from this column to the next. */
    kind: BuilderKind;
    role: "toe" | "retain" | "cap" | "riser" | "tread" | "soil" | "lip" | "plateau" | "backdrop";
    wiggle: number;
    /** Base profile band this column was subdivided from. */
    band: number;
  }

  const COFFEE_PROFILE_BASE: Array<Omit<ProfileColumn, "band">> = [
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

  // Subdivide every base band so fracture displacement, gully carve
  // and curvature have vertices to live on. Risers get three slices
  // for strata ledges, backdrop bands slice to roughly 5 m columns
  // so the silhouette ridges instead of doming.
  const COFFEE_PROFILE: ProfileColumn[] = (() => {
    const out: ProfileColumn[] = [];
    for (let band = 0; band < COFFEE_PROFILE_BASE.length - 1; band++) {
      const a = COFFEE_PROFILE_BASE[band];
      const b = COFFEE_PROFILE_BASE[band + 1];
      const subdiv = a.role === "riser" || a.role === "lip" ? 3
        : a.role === "backdrop" || a.role === "plateau"
          ? clamp(Math.round((b.d - a.d) / 3.1), 3, 7)
          : 2;
      for (let k = 0; k < subdiv; k++) {
        const t = k / subdiv;
        out.push({
          d: lerp(a.d, b.d, t),
          f: a.f < 0 || b.f < 0 ? a.f : lerp(a.f, b.f, t),
          kind: a.kind,
          role: a.role,
          wiggle: lerp(a.wiggle, b.wiggle, t),
          band
        });
      }
    }
    const last = COFFEE_PROFILE_BASE[COFFEE_PROFILE_BASE.length - 1];
    out.push({ ...last, band: COFFEE_PROFILE_BASE.length - 2 });
    return out;
  })();

  const profileDistAtF = (f: number): number => {
    for (let i = 0; i < COFFEE_PROFILE_BASE.length - 1; i++) {
      const a = COFFEE_PROFILE_BASE[i];
      const b = COFFEE_PROFILE_BASE[i + 1];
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

  interface CorridorPoint {
    x: number; y: number; z: number;
    dist: number;
    color: RGB;
    col: ProfileColumn;
    ao: number;
    moist: number;
    bias: number;
    canopy: number;
    clearing: number;
    strata: number;
    curv: number;
    slope: number;
    wet: number;
  }

  // Erosion gullies shared by the grid carve, the dark channel
  // ribbon, the sediment fan and the talus cluster at the mouth, so
  // every register agrees on where the water runs.
  interface Gully { s0: number; width: number; depth: number; phase: number }
  const makeGullies = (count: number, depthMin: number, depthMax: number): Gully[] => {
    const out: Gully[] = [];
    for (let g = 0; g < count; g++) {
      const frac = lerp(SECTORS.cedarPass.start + 0.014, SECTORS.cedarPass.end - 0.014,
        (g + 0.15 + rng() * 0.7) / count);
      out.push({
        s0: frac * trackLength,
        width: 0.8 + rng() * 0.85,
        depth: lerp(depthMin, depthMax, rng()),
        phase: rng() * Math.PI * 2
      });
    }
    return out;
  };
  const gullyAt = (
    gullies: Gully[], s: number, dist: number, dTop: number, dBottom: number
  ): { carve: number; wet: number } => {
    let carve = 0;
    let wet = 0;
    const t = clamp((dist - dBottom) / Math.max(1, dTop - dBottom), 0, 1);
    const depthProfile = Math.pow(Math.sin(Math.PI * clamp(t, 0.02, 0.98)), 0.65);
    for (const g of gullies) {
      const center = g.s0 + Math.sin(g.phase + dist * 0.15) * 2.3 * t;
      const ds = s - center;
      if (Math.abs(ds) > g.width * 3.2) continue;
      const w = g.width * (0.6 + 0.8 * (1 - t));
      const infl = Math.exp(-((ds / w) ** 2)) * depthProfile;
      carve = Math.max(carve, g.depth * infl);
      wet = Math.max(wet, infl);
    }
    return { carve, wet };
  };

  // Selective retaining: long stretches of the toe are a planted
  // grass bank, stone retaining only where the gate field says the
  // cut needs holding. One continuous wall read as a canal edge.
  const retainGateAt = (s: number): number =>
    smoothstep(0.36, 0.58, fbm2(s * 0.0075 + 3.1, 17.3, 2));
  // Fracture gate per riser band: some risers expose cliff strata,
  // neighbours stay planted soil and moss, so the face alternates
  // rock and vegetation instead of one register down the corridor.
  const fractureGateAt = (s: number, band: number): number =>
    smoothstep(0.44, 0.62, fbm2(s * 0.009 + band * 2.9, band * 5.7 + 8.2, 2));

  const coffeeFade = (frac: number): number =>
    smoothstep(SECTORS.cedarPass.start, SECTORS.cedarPass.start + 0.016, frac) *
    smoothstep(SECTORS.cedarPass.end, SECTORS.cedarPass.end - 0.014, frac);

  // Curvature and slope from the finished grid, then AO and bias
  // respond to them: concave corners darken and collect scree and
  // litter, steep faces bias toward cliff and scree layers.
  const finalizeGrid = (grid: CorridorPoint[][]): void => {
    for (const row of grid) {
      for (let i = 0; i < row.length; i++) {
        const p = row[i];
        const prev = row[Math.max(0, i - 1)];
        const next = row[Math.min(row.length - 1, i + 1)];
        const slopePrev = (p.y - prev.y) / Math.max(0.4, p.dist - prev.dist);
        const slopeNext = (next.y - p.y) / Math.max(0.4, next.dist - p.dist);
        p.slope = Math.abs(next.y - prev.y) / Math.max(0.8, next.dist - prev.dist);
        p.curv = clamp((slopePrev - slopeNext) * 1.35, -1, 1);
      }
      for (let i = 0; i < row.length; i++) {
        const p = row[i];
        const a = row[Math.max(0, i - 1)].curv;
        const b = row[Math.min(row.length - 1, i + 1)].curv;
        p.curv = clamp((a + p.curv * 2 + b) / 4, -1, 1);
        p.ao = clamp(p.ao * (1 - Math.max(0, -p.curv) * 0.16)
          * (1 - p.wet * 0.30) * (1 - p.canopy * 0.15), 0.40, 1.02);
        p.moist = clamp(p.moist + p.wet * 0.38 + p.canopy * 0.12
          + Math.max(0, -p.curv) * 0.14, 0.05, 1);
        p.bias = clamp(p.bias + p.wet * 0.40
          + smoothstep(0.55, 1.1, p.slope) * 0.45, -1, 1);
      }
    }
  };

  // Emit profile bands into the merged builders, splitting each
  // band into runs where the material class changes along the
  // corridor (retaining stone against grass bank, cliff riser
  // against planted riser). Runs share the boundary row, so no
  // cracks open at a register change.
  const emitCorridorBands = (
    set: BuilderSet,
    grid: CorridorPoint[][],
    frames: TerraceFrame[],
    profile: ProfileColumn[],
    side: number,
    kindFor: (band: number, frame: TerraceFrame, row: CorridorPoint[]) => BuilderKind
  ): void => {
    for (let band = 0; band < profile.length - 1; band++) {
      let runStart = 0;
      let runKind = kindFor(band, frames[0], grid[0]);
      const flush = (endRow: number): void => {
        if (endRow <= runStart) return;
        const rows: Vtx[][] = [];
        for (let r = runStart; r <= endRow; r++) {
          const st = frames[r].st;
          rows.push([grid[r][band], grid[r][band + 1]].map((p) => {
            const uv = runKind === "cliff" || runKind === "basalt"
              ? { u: st.s / 3.4, v: p.y / 3.4 }
              : { u: p.x / 5.2, v: p.z / 5.2 };
            return {
              x: p.x, y: p.y, z: p.z, c: p.color, u: uv.u, v: uv.v,
              g: [p.dist, p.moist, p.ao, p.bias] as const,
              sp: [p.curv, p.canopy, p.strata, p.clearing] as const
            };
          }));
        }
        set[runKind].addStrip(rows, side < 0);
      };
      for (let r = 1; r < frames.length; r++) {
        const kind = kindFor(band, frames[r], grid[r]);
        if (kind !== runKind) {
          flush(r);
          runStart = r;
          runKind = kind;
        }
      }
      flush(frames.length - 1);
    }
  };

  const rightGullies = makeGullies(Math.round(23 * q.density) + 5, 0.42, 0.92);
  const leftGullies = makeGullies(Math.round(18 * q.density) + 4, 0.34, 0.72);

  const buildCoffeeSide = (side: number): TerraceFrame[] => {
    const set = builders.cedarPass;
    const stations = stationsIn(SECTORS.cedarPass.start, SECTORS.cedarPass.end, 1.35);
    // Smoothed wall height probe, capped at the designed corridor
    // height so a probe landing nearest another track segment
    // cannot float the profile over the regraded slope.
    const rawTop = stations.map((st) => {
      const p = pointXZ(st, side, 38);
      return clamp(terrainHeight(p.x, p.z) - st.y, 0, 17);
    });
    const frames: TerraceFrame[] = stations.map((st, i) => {
      let sum = 0;
      let weight = 0;
      for (let k = -9; k <= 9; k++) {
        const j = clamp(i + k, 0, stations.length - 1);
        const w = 10 - Math.abs(k);
        sum += rawTop[j] * w;
        weight += w;
      }
      const topRel = sum / weight;
      const gate = smoothstep(5, 11, topRel);
      return { st, topRel, scale: coffeeFade(st.frac) * gate };
    });

    const rightClearings = [0.388, 0.414, 0.462, 0.476];
    const grid: CorridorPoint[][] = frames.map((frame) => {
      const { st, topRel, scale } = frame;
      const wiggleBase = (valueNoise2(st.s * 0.045, side * 3.7) - 0.5) * 1.7 +
        (valueNoise2(st.s * 0.16, side * 9.1) - 0.5) * 0.5;
      const streak = valueNoise2(st.s * 0.42, side * 3.1);
      const retainGate = retainGateAt(st.s);
      // Parcel register per bench band: long field parcels along the
      // contour, phase offset per band so boundaries never align into
      // one ruled stripe down the slope. 0 coffee, 1 dry fallow,
      // 2 scrub, 3 worked soil. Feathered in the color code below.
      const parcelAt = (band: number): number =>
        clamp((fbm2(st.s * 0.016 + band * 7.31, band * 3.17 + side * 5.0, 2) * 0.55
          + fbm2(st.s * 0.045 + band * 3.9, band * 8.3 + side * 2.0, 2) * 0.45)
          / 0.825, 0, 1);
      // Bench merge gate per band: stretches where a tread collapses
      // toward the riser below it, so the six bench rhythm breaks
      // into merged slopes and split ledges at frame distance.
      const mergeAt = (band: number): number =>
        smoothstep(0.58, 0.78, fbm2(st.s * 0.0075 + band * 4.7, band * 6.1 + 2.0, 2));
      let lastF = -0.02;
      return COFFEE_PROFILE.map((col, colIndex) => {
        const colDrift = (valueNoise2(st.s * 0.021, colIndex * 3.7 + side * 11) - 0.5) *
            3.1 * col.wiggle +
          (valueNoise2(st.s * 0.085, colIndex * 13.1 + side * 3) - 0.5) *
            1.5 * col.wiggle;
        let dist = col.d + (wiggleBase + colDrift) * col.wiggle * scale;
        let fEff = col.f;
        if (col.f >= 0 && col.role !== "toe" && col.role !== "retain" && col.role !== "cap") {
          fEff = col.f + (valueNoise2(st.s * 0.017, colIndex * 5.3 + side * 7) - 0.5) * 0.055;
          if (col.role === "tread" &&
            valueNoise2(st.s * 0.008, colIndex * 9.1) < 0.30) {
            fEff -= 0.045;
          }
          if (col.role === "tread" || col.role === "soil") {
            fEff -= mergeAt(col.band) * 0.038;
            dist += mergeAt(col.band) * 0.9 * scale;
          }
          if (col.role === "riser") {
            fEff += mergeAt(col.band) * 0.012;
          }
          fEff = Math.max(fEff, lastF + 0.003);
          lastF = fEff;
        }
        // Selective retaining morph: where the gate is closed the
        // wall lays back into a grass bank, lower and wider.
        if (col.role === "retain") {
          fEff = lerp(0.010, col.f, retainGate);
          dist += (1 - retainGate) * 1.1 * scale;
        } else if (col.role === "cap") {
          fEff = lerp(0.032, col.f, retainGate);
          dist += (1 - retainGate) * 0.8 * scale;
        }
        // Fracture displacement: risers and lip jut and recess in
        // strata courses, treads undulate, so no band is a smooth
        // ribbon even before the splat layers land.
        const fracture = fractureGateAt(st.s, col.band);
        if (col.role === "riser" || col.role === "lip") {
          const course = Math.floor((fEff * topRel) / 0.55);
          dist += ((fbm2(st.s * 0.13, colIndex * 1.7 + side * 5, 2) - 0.5) * 0.85
            + (hash2(course * 3.1, Math.floor(st.s / 6.5)) - 0.5) * 0.34)
            * (0.35 + fracture * 0.85) * scale;
        } else if (col.role === "retain" || col.role === "cap") {
          dist += (valueNoise2(st.s * 0.34, colIndex * 2.2) - 0.5) * 0.16 * retainGate * scale;
        }
        const { x, z } = pointXZ(st, side, dist);
        const skinY = terrainHeight(x, z) + 0.09;
        const gully = col.d > 11 && col.d < 66
          ? gullyAt(rightGullies, st.s, col.d, 60, 10.5)
          : { carve: 0, wet: 0 };
        let y: number;
        if (col.f < 0) {
          // Plateau and backdrop: ridged relief over the terrain
          // skin at three scales. The broad ridge lifts the
          // silhouette, a 7 to 12 m hummock field and a 3 m
          // root mound grain break the face so no band of the
          // hill is a smooth ruled surface at chase distance.
          const ridge = Math.pow(1 - Math.abs(fbm2(x * 0.018 + side * 4, z * 0.018 - 2, 3) * 2 - 1), 2);
          const reliefAmp = smoothstep(38, 97, col.d) * 9.5 * scale;
          const mound = (fbm2(x * 0.045, z * 0.045, 2) - 0.5) * 0.8
            * smoothstep(34, 52, col.d) * scale;
          const hummock = (fbm2(x * 0.11 + 7, z * 0.11 - 3, 2) - 0.5)
            * 0.85 * smoothstep(33, 58, col.d) * scale;
          const rootGrain = (valueNoise2(x * 0.34, z * 0.34) - 0.5)
            * 0.20 * smoothstep(33, 46, col.d) * scale;
          y = Math.max(skinY + ridge * reliefAmp + mound + hummock
            + rootGrain - gully.carve * 0.9, skinY + 0.03);
        } else {
          const profileY = st.y - 0.3 + fEff * topRel;
          y = lerp(skinY, profileY, scale);
          if (col.d <= 12.5) y = Math.max(y, skinY - 0.18);
          // Bench undulation and talus berm at the toe. Two
          // scales: 9 m bench drift plus 3 m hummocks, so treads
          // catch light in patches instead of one flat shelf.
          if (col.role === "tread" || col.role === "soil") {
            y += (valueNoise2(x * 0.11 + 4, z * 0.11) - 0.5) * 0.30 * scale;
            y += (fbm2(x * 0.30 - 6, z * 0.30 + 2, 2) - 0.5) * 0.16 * scale;
          }
          if (col.role === "toe") {
            y += Math.exp(-(((col.d - 10.6) / 1.1) ** 2))
              * (0.10 + valueNoise2(st.s * 0.23, 4.4) * 0.16) * scale;
          }
          y -= gully.carve * scale;
          y = Math.max(y, skinY - 0.55);
        }
        // Vertex color by role, strata band and erosion streak.
        let color: RGB;
        const grain = 0.9 + valueNoise2(x * 0.14, z * 0.14) * 0.2;
        if (col.role === "riser" || col.role === "lip") {
          color = mixRgb(pal(PAL.moss, "ground"), pal(PAL.groveDark, "ground"),
            valueNoise2(x * 0.06 + 8, z * 0.06) * 0.7);
          color = scaleRgb(color, 0.58);
          const fleck = fbm2(x * 0.09 - 2, z * 0.09 + 5, 2);
          if (fleck > 0.62) {
            color = mixRgb(color, pal(PAL.strataMid, "ground"),
              clamp((fleck - 0.62) * 2.4, 0, 0.55));
          }
          // Exposed fracture stretches read cool strata, not moss:
          // the tint cools as the cliff layer takes over in shader.
          color = mixRgb(color, scaleRgb(pal(PAL.strataMid, "cliff"), 0.66),
            fracture * 0.62);
          // Vegetation drape: whole riser stretches stay planted
          // dark where the parcel above is coffee, exposed strata
          // where it is fallow, so risers alternate in long runs.
          const drape = smoothstep(0.40, 0.22, parcelAt(col.band));
          color = mixRgb(color, scaleRgb(pal(PAL.groveDark, "ground"), 0.72),
            drape * 0.55 * (1 - fracture * 0.5));
          const soilAmt = clamp((fbm2(x * 0.035 - 4, z * 0.035 + 6, 2) - 0.48) * 2.2, 0, 0.75);
          color = mixRgb(color, pal(PAL.soil, "ground"), soilAmt * 0.6 * (1 - fracture * 0.6));
          if (streak > 0.7) color = scaleRgb(color, 0.8);
          color = scaleRgb(color, grain);
        } else if (col.role === "tread") {
          const dry = valueNoise2(x * 0.04, z * 0.04);
          color = mixRgb(pal(PAL.benchGrass, "ground"), pal(PAL.dryGrass, "ground"), dry * 0.4);
          const planted = fbm2(x * 0.028 + 13, z * 0.028 - 9, 3);
          color = mixRgb(color, pal(PAL.coffeeRow, "ground"),
            clamp((planted - 0.42) * 1.7, 0, 0.72));
          color = mixRgb(color, pal(PAL.groveDark, "ground"),
            clamp((0.40 - planted) * 1.5, 0, 0.5));
          const edgeBreak = valueNoise2(x * 0.22, z * 0.22);
          if (edgeBreak > 0.78) color = mixRgb(color, pal(PAL.soil, "ground"), 0.45);
          // Parcel planting register: the tread stops being one
          // bench grass stripe and becomes field parcels whose
          // boundaries sit at different stations on every bench.
          const parcel = parcelAt(col.band);
          color = mixRgb(color, pal(PAL.coffeeRow, "ground"),
            smoothstep(0.34, 0.20, parcel) * 0.62);
          color = mixRgb(color, pal(PAL.dryGrass, "ground"),
            smoothstep(0.52, 0.66, parcel) * smoothstep(0.80, 0.68, parcel) * 0.58);
          color = mixRgb(color, pal(PAL.scrub, "ground"),
            smoothstep(0.74, 0.88, parcel) * 0.55);
          // Bench band contrast is not constant: where the merge
          // gate collapses this tread, its colour also slides
          // toward the soil register below, so the tread, soil,
          // riser stripe rhythm breaks into merged planted slope
          // stretches instead of ruling the whole corridor.
          color = mixRgb(color, pal(PAL.soil, "ground"),
            mergeAt(col.band) * 0.42);
          color = scaleRgb(color, grain * (0.86 + parcel * 0.28));
        } else if (col.role === "soil") {
          const parcel = parcelAt(col.band);
          color = mixRgb(pal(PAL.coffeeRow, "dirt"), pal(PAL.soil, "dirt"),
            clamp(0.15 + parcel * 0.75 + streak * 0.25, 0, 1));
          color = mixRgb(color, pal(PAL.groveDark, "dirt"),
            smoothstep(0.36, 0.20, parcel) * 0.55);
          color = scaleRgb(color, grain * (0.92 + parcel * 0.22));
        } else if (col.role === "toe") {
          // Talus register kept dark and cool: the old pale tint
          // multiplied by scree read as tan plates behind the rail.
          color = scaleRgb(pal(PAL.talus, "dirt"), grain * 0.62);
          color = mixRgb(color, pal(PAL.moss, "dirt"),
            clamp((valueNoise2(st.s * 0.09, 2.2) - 0.42) * 1.6, 0, 0.55));
        } else if (col.role === "retain" || col.role === "cap") {
          color = scaleRgb(pal(PAL.basalt, "basalt"), grain * (col.role === "cap" ? 0.62 : 0.48));
          const streakAmt = clamp((valueNoise2(st.s * 0.55, side * 5.7) - 0.24) * 1.9, 0, 0.9);
          color = mixRgb(color, scaleRgb(pal(PAL.moss, "basalt"), 0.62), streakAmt * 0.78);
          color = mixRgb(color, pal(PAL.soil, "basalt"),
            clamp((fbm2(x * 0.05 + 3, z * 0.05, 2) - 0.5) * 1.9, 0, 0.65) * 0.6);
          // Grass bank register where retaining is gated off.
          const bank = mixRgb(pal(PAL.benchGrass, "ground"), pal(PAL.moss, "ground"),
            valueNoise2(x * 0.07, z * 0.07));
          color = mixRgb(scaleRgb(bank, 0.82), color, retainGate);
        } else if (col.role === "plateau") {
          const rowPhase = 0.5 + 0.5 * Math.sin(col.d * 1.15
            + valueNoise2(st.s * 0.03, side) * 4.5);
          const rowAmt = 0.25 + valueNoise2(st.s * 0.021, side * 3.0) * 0.45;
          color = mixRgb(pal(PAL.coffeeRow, "ground"), pal(PAL.soil, "ground"),
            smoothstep(0.35, 0.75, rowPhase) * rowAmt);
          color = scaleRgb(color, grain);
        } else {
          const grove = fbm2(x * 0.016 + 21, z * 0.016 - 13, 3);
          color = grove < 0.5
            ? mixRgb(pal(PAL.groveDark, "ground"), pal(PAL.groveOlive, "ground"), grove * 2)
            : mixRgb(pal(PAL.groveOlive, "ground"), pal(PAL.scrub, "ground"), (grove - 0.5) * 2);
          // Mid scale soil and rock patches steer the splat
          // layers on the backdrop hill; broad grove noise alone
          // left one green register over tens of metres.
          // Patch registers run at 14 to 22 m with a wide feather:
          // the old 9 m hard threshold blobs read as dots from the
          // chase camera once the photo layers mipped flat.
          const patch = fbm2(x * 0.042 - 11, z * 0.042 + 6, 2);
          color = mixRgb(color, pal(PAL.soil, "ground"),
            clamp((patch - 0.50) * 1.5, 0, 0.42));
          const rockPatch = fbm2(x * 0.058 + 4, z * 0.058 - 9, 2);
          color = mixRgb(color, pal(PAL.rockOutcrop, "ground"),
            clamp((rockPatch - 0.58) * 1.6, 0, 0.38));
          // Crown cluster mass: 8 to 12 m dark pockets and lit
          // crown tops under the far canopy, so the backdrop hill
          // has canopy depth instead of one smooth grove wash.
          const crown = fbm2(x * 0.095 + 6, z * 0.095 - 4, 2);
          color = mixRgb(color, scaleRgb(pal(PAL.groveDark, "ground"), 0.70),
            smoothstep(0.42, 0.24, crown) * 0.45);
          color = mixRgb(color, pal(PAL.groveOlive, "ground"),
            smoothstep(0.62, 0.82, crown) * 0.40);
          color = scaleRgb(color, grain * (0.80 + fbm2(x * 0.045, z * 0.045, 2) * 0.30
            + crown * 0.16));
        }
        if (gully.wet > 0.03) {
          color = mixRgb(color, scaleRgb(pal(PAL.darkWet, "dark"), 1.6),
            clamp(gully.wet * 0.85, 0, 0.72));
        }
        // Baked registers for the splat grade.
        let clearing = 0;
        for (const fraction of rightClearings) {
          const along = st.s - fraction * trackLength;
          clearing = Math.max(clearing,
            Math.exp(-((along / 17) ** 2)) * smoothstep(31, 23, col.d)
            * smoothstep(12, 17, col.d));
        }
        const canopyBase = clamp((fbm2(x * 0.02 + 31, z * 0.02, 2) - 0.34) * 1.5
          + (fbm2(x * 0.095 + 6, z * 0.095 - 4, 2) - 0.5) * 0.55
          + (0.5 - parcelAt(col.band)) * 0.30, 0, 0.88);
        const canopy = canopyBase
          * (col.role === "tread" || col.role === "soil" || col.role === "plateau" || col.role === "backdrop" ? 1 : 0.35)
          * (1 - clearing * 0.8);
        const roleData: Record<ProfileColumn["role"], [number, number, number]> = {
          // moisture, AO, layer bias per role before wet and canopy
          toe: [0.68, 0.66, 0.85],
          retain: [0.52, 0.74, 0.2],
          cap: [0.46, 0.88, 0.1],
          riser: [0.60, 0.78, 0.30],
          tread: [0.52, 0.94, -0.45],
          soil: [0.58, 0.88, -0.55],
          lip: [0.48, 0.92, 0.35],
          plateau: [0.58, 0.86, -0.5],
          backdrop: [0.62, 0.84, -0.45]
        };
        const [moist, ao, bias] = roleData[col.role];
        return {
          x, y, z, dist: col.d, color, col,
          ao, moist,
          bias: bias + (col.role === "riser" || col.role === "lip" ? fracture * 0.55 : 0),
          canopy, clearing,
          strata: (col.band * 0.618 + valueNoise2(st.s * 0.01, col.band) * 0.5) % 1,
          curv: 0, slope: 0, wet: gully.wet
        };
      });
    });
    finalizeGrid(grid);
    emitCorridorBands(set, grid, frames, COFFEE_PROFILE, side, (band, frame) => {
      const col = COFFEE_PROFILE[band];
      if (col.role === "retain" || col.role === "cap") {
        return retainGateAt(frame.st.s) > 0.45 ? "basalt" : "ground";
      }
      if (col.role === "riser" || col.role === "lip") {
        return fractureGateAt(frame.st.s, col.band) > 0.5 ? "cliff" : "ground";
      }
      return col.kind;
    });
    return frames;
  };

  // Coffee forest slope, left side: low canopy slope with root
  // mounds, gully carves, leaf litter and coffee patch registers,
  // flattened building clearings at the farmhouse fractions and a
  // ridged backdrop. Absolute heights, not wall fractions, so the
  // slope stays gentle and asymmetric against the right cut bank.
  const FOREST_BASE: Array<{ d: number; rel: number }> = [
    { d: 9.8, rel: -0.35 }, { d: 11.2, rel: -0.12 }, { d: 12.5, rel: 0.05 },
    { d: 14.2, rel: 0.34 }, { d: 16, rel: 0.65 }, { d: 18.5, rel: 1.05 },
    { d: 21, rel: 1.5 }, { d: 24, rel: 2.05 }, { d: 27, rel: 2.7 },
    { d: 31, rel: 3.55 }, { d: 35, rel: 4.5 }, { d: 40, rel: 5.75 },
    { d: 46, rel: 7.1 }, { d: 53, rel: 8.75 }, { d: 60, rel: 10.6 },
    { d: 69, rel: 12.8 }, { d: 79, rel: 15.2 }, { d: 90, rel: 17.7 },
    { d: 102, rel: 20.5 }, { d: 115, rel: 23.4 }, { d: 128, rel: 26.5 }
  ];
  // Expanded forest profile: the authored 21 columns to 128 m
  // left 6 to 13 m smooth bands on the backdrop, which is the
  // smooth hill in the frame. Subdivide to about 2.2 m near the
  // road and 4 m far out so hummock relief, gully carve and
  // curvature have vertices to live on at every distance.
  const FOREST_POINTS: Array<{ d: number; rel: number }> = (() => {
    const out: Array<{ d: number; rel: number }> = [];
    for (let i = 0; i < FOREST_BASE.length - 1; i++) {
      const a = FOREST_BASE[i];
      const b = FOREST_BASE[i + 1];
      const step = a.d < 30 ? 2.2 : a.d < 60 ? 3.2 : 4.4;
      const subdiv = clamp(Math.round((b.d - a.d) / step), 1, 5);
      for (let k = 0; k < subdiv; k++) {
        const t = k / subdiv;
        out.push({ d: lerp(a.d, b.d, t), rel: lerp(a.rel, b.rel, t) });
      }
    }
    out.push(FOREST_BASE[FOREST_BASE.length - 1]);
    return out;
  })();
  const FOREST_PROFILE: ProfileColumn[] = FOREST_POINTS.map((col, i) => ({
    d: col.d,
    f: -1,
    kind: col.d < 13 ? "dirt" : "ground",
    role: col.d < 12 ? "toe" : col.d > 60 ? "backdrop" : "plateau",
    wiggle: 1,
    band: i
  }));

  const buildCoffeeForestSide = (): TerraceFrame[] => {
    const side = -1;
    const set = builders.cedarPass;
    const stations = stationsIn(SECTORS.cedarPass.start, SECTORS.cedarPass.end, 1.4);
    const frames: TerraceFrame[] = stations.map((st) => ({
      st, topRel: 12, scale: coffeeFade(st.frac)
    }));
    // Farmhouse clearings: fraction, pad height relative to road.
    // 0.398, 0.436, 0.449 and 0.464 carry authored coffee houses.
    const clearings: Array<[number, number]> = [
      [0.398, 1.0], [0.436, 1.35], [0.449, 1.1], [0.464, 1.7]
    ];
    const grid: CorridorPoint[][] = frames.map((frame) => {
      const { st, scale } = frame;
      return FOREST_POINTS.map((base, colIndex) => {
        const col = FOREST_PROFILE[colIndex];
        const drift = (valueNoise2(st.s * 0.019, colIndex * 4.3 + 31) - 0.5) *
          3.4 * smoothstep(12, 40, base.d);
        const dist = base.d + drift * scale;
        const { x, z } = pointXZ(st, side, dist);
        const skinY = terrainHeight(x, z) + 0.09;
        let clearing = 0;
        let padRel = base.rel;
        for (const [fraction, pad] of clearings) {
          const along = st.s - fraction * trackLength;
          const w = Math.exp(-((along / 27) ** 2)) *
            smoothstep(42, 28, base.d) * smoothstep(9, 14, base.d);
          if (w > clearing) { clearing = w; padRel = pad + (base.d - 21) * 0.05; }
        }
        let rel = base.rel +
          (fbm2(x * 0.02 - 5, z * 0.02 + 8, 3) - 0.5) * 2.2 * smoothstep(16, 48, base.d);
        rel = lerp(rel, padRel, clearing * 0.88);
        const gully = base.d > 11 && base.d < 72
          ? gullyAt(leftGullies, st.s, base.d, 66, 10.5)
          : { carve: 0, wet: 0 };
        // Authored relief over the skin at three scales: ridged
        // backdrop, 8 m hummock field, 3 m root mound grain, plus
        // the toe root mound line. Clearing pads suppress relief
        // so foundations sit on calm ground.
        const ridge = Math.pow(1 - Math.abs(fbm2(x * 0.016 - 7, z * 0.016 + 5, 3) * 2 - 1), 2);
        let relief = ridge * smoothstep(34, 110, base.d) * 6.5
          + (fbm2(x * 0.045 - 3, z * 0.045 + 6, 2) - 0.5) * 0.65
            * smoothstep(13, 30, base.d)
          + (fbm2(x * 0.12 + 9, z * 0.12 - 4, 2) - 0.5) * 0.72
            * smoothstep(13, 34, base.d)
          + (valueNoise2(x * 0.36 + 2, z * 0.36) - 0.5) * 0.18
            * smoothstep(12, 26, base.d)
          + Math.exp(-(((base.d - 13.6) / 2.4) ** 2))
            * (0.14 + valueNoise2(st.s * 0.19, 8.8) * 0.30);
        relief *= (1 - clearing * 0.9) * scale;
        const y = Math.max(
          lerp(skinY, st.y + rel, scale) + relief - gully.carve * scale,
          skinY + 0.03
        );
        const grain = 0.86 + valueNoise2(x * 0.15, z * 0.15) * 0.28;
        const grove = fbm2(x * 0.024 + 17, z * 0.024 - 11, 3);
        let color = grove < 0.5
          ? mixRgb(pal(PAL.groveDark, "ground"), pal(PAL.moss, "ground"), grove * 2)
          : mixRgb(pal(PAL.moss, "ground"), pal(PAL.groveOlive, "ground"), (grove - 0.5) * 2);
        const litter = fbm2(x * 0.032 - 8, z * 0.032 + 4, 2);
        color = mixRgb(color, pal(PAL.soil, "ground"),
          clamp((litter - 0.48) * 1.4, 0, 0.46));
        const soilPatch = fbm2(x * 0.052 + 14, z * 0.052 - 7, 2);
        color = mixRgb(color, pal(PAL.dirtPatch, "ground"),
          clamp((soilPatch - 0.52) * 1.5, 0, 0.40) * (1 - clearing));
        const rockPatch = fbm2(x * 0.072 - 3, z * 0.072 + 11, 2);
        color = mixRgb(color, pal(PAL.rockOutcrop, "ground"),
          clamp((rockPatch - 0.60) * 1.7, 0, 0.34));
        if (base.d > 18 && base.d < 46) {
          const rowPhase = 0.5 + 0.5 * Math.sin(base.d * 1.05 +
            valueNoise2(st.s * 0.02, 4) * 2.6);
          color = mixRgb(color, pal(PAL.coffeeRow, "ground"),
            smoothstep(0.55, 0.85, rowPhase) * 0.42 *
            clamp((grove - 0.34) * 1.8, 0, 1) * (1 - clearing));
        }
        // Clearing apron register: worn dirt around the pads,
        // grass reclaiming the feathered edge.
        color = mixRgb(color, scaleRgb(pal(PAL.dirtPatch, "dirt"), 0.92),
          clearing * 0.55);
        // Crown cluster depth on the forest backdrop, matched to
        // the right bank field so both far masses share one grade.
        const crown = fbm2(x * 0.095 - 8, z * 0.095 + 7, 2);
        const crownAmt = smoothstep(24, 60, base.d);
        color = mixRgb(color, scaleRgb(pal(PAL.groveDark, "ground"), 0.68),
          smoothstep(0.42, 0.24, crown) * 0.44 * crownAmt);
        color = mixRgb(color, pal(PAL.groveOlive, "ground"),
          smoothstep(0.62, 0.82, crown) * 0.42 * crownAmt);
        const toeShade = 0.70 + smoothstep(10, 26, base.d) * 0.30;
        color = scaleRgb(color, grain * toeShade * (0.90 + crown * 0.20 * crownAmt));
        if (gully.wet > 0.03) {
          color = mixRgb(color, scaleRgb(pal(PAL.darkWet, "dark"), 1.5),
            clamp(gully.wet * 0.8, 0, 0.68));
        }
        const canopy = clamp(0.42 + fbm2(x * 0.022 + 9, z * 0.022, 2) * 0.62
          + (fbm2(x * 0.095 - 8, z * 0.095 + 7, 2) - 0.5) * 0.50, 0, 0.97)
          * (1 - clearing * 0.85)
          * (0.55 + smoothstep(10, 24, base.d) * 0.45);
        return {
          x, y, z, dist: base.d, color, col,
          ao: 0.64 + smoothstep(10, 32, base.d) * 0.34,
          moist: 0.72,
          bias: -0.8 + clearing * 0.55,
          canopy,
          clearing,
          strata: (colIndex * 0.618 + valueNoise2(st.s * 0.01, colIndex) * 0.5) % 1,
          curv: 0, slope: 0, wet: gully.wet
        };
      });
    });
    finalizeGrid(grid);
    emitCorridorBands(set, grid, frames, FOREST_PROFILE, side, (band, frame, row) => {
      const col = FOREST_PROFILE[band];
      // Rock ribs surface through the forest slope where the gate
      // field and local steepness agree, then dive back under.
      if (col.d > 23 && row[band].slope > 0.34
        && fbm2(frame.st.s * 0.01 + band, band * 3.3, 2) > 0.60) {
        return "cliff";
      }
      return col.kind;
    });
    return frames;
  };

  // Graded shoulder, drainage ditch and berm behind the guardrail,
  // both coffee sides. The strip rides a few centimetres over the
  // world apron formula so it never clips the coarse apron rows,
  // and its registers run gravel edge, contact shadow under the
  // rail, wet ditch, grass berm into the corridor toe. Edge columns
  // jitter along the corridor so the shoulder line breaks up.
  const buildCoffeeShoulder = (side: number): void => {
    const set = builders.cedarPass;
    const stations = stationsIn(SECTORS.cedarPass.start, SECTORS.cedarPass.end, 1.35);
    const columns: Array<{
      d: number; lift: number; kind: BuilderKind;
      moist: number; ao: number; bias: number; curv: number;
    }> = [
      { d: 8.15, lift: 0.10, kind: "dirt", moist: 0.42, ao: 0.88, bias: 0.75, curv: 0.25 },
      { d: 8.75, lift: 0.085, kind: "dirt", moist: 0.48, ao: 0.80, bias: 0.65, curv: 0.1 },
      { d: 9.35, lift: 0.10, kind: "ground", moist: 0.58, ao: 0.64, bias: 0.15, curv: -0.2 },
      { d: 9.85, lift: 0.065, kind: "dark", moist: 0.92, ao: 0.58, bias: 0.25, curv: -0.75 },
      { d: 10.15, lift: 0.045, kind: "dark", moist: 0.98, ao: 0.54, bias: 0.30, curv: -0.9 },
      { d: 10.55, lift: 0.075, kind: "ground", moist: 0.78, ao: 0.66, bias: -0.1, curv: -0.3 },
      { d: 11.15, lift: 0.11, kind: "ground", moist: 0.62, ao: 0.78, bias: -0.45, curv: 0.35 },
      { d: 11.9, lift: 0.13, kind: "ground", moist: 0.58, ao: 0.86, bias: -0.55, curv: 0.2 }
    ];
    const apronY = (st: Station, d: number): number => {
      const { x, z } = pointXZ(st, side, d);
      const roadY = st.y - st.bank * side * Math.min(d, 8);
      const groundY = terrainHeight(x, z);
      if (d < 9) return clamp(groundY + 0.05, roadY - 0.42, roadY - 0.10);
      if (d < 11) return clamp(groundY + 0.05, roadY - 0.85, roadY + 0.22);
      return groundY + 0.05;
    };
    const grid: CorridorPoint[][] = stations.map((st) => {
      const fade = coffeeFade(st.frac);
      return columns.map((colDef, colIndex) => {
        const jitter = (valueNoise2(st.s * 0.21, side * 7 + colDef.d) - 0.5)
          * (colIndex === 0 || colIndex === columns.length - 1 ? 0.30 : 0.12);
        const dist = colDef.d + jitter * fade;
        const { x, z } = pointXZ(st, side, dist);
        let y = apronY(st, dist) + lerp(0.03, colDef.lift, fade)
          + (valueNoise2(st.s * 0.3, colDef.d * 3.1) - 0.5) * 0.035 * fade;
        // Inner columns stay under the ribbon edge line so the
        // strip reads as graded shoulder, never a dirt lip floating
        // over the road fringe.
        if (colIndex === 0) y = Math.min(y, roadSurfaceY(st, side * dist) + 0.04);
        if (colIndex === 1) y = Math.min(y, roadSurfaceY(st, side * dist) + 0.12);
        const fleck = fbm2(x * 0.09 + 6, z * 0.09, 2);
        let color: RGB;
        if (colDef.kind === "dark") {
          color = scaleRgb(pal(PAL.darkWet, "dark"),
            1.35 + valueNoise2(st.s * 0.24, side * 3) * 0.5);
        } else if (colDef.kind === "dirt") {
          color = mixRgb(scaleRgb(pal(PAL.gravel, "dirt"), 0.72),
            pal(PAL.dirtPatch, "dirt"), clamp((fleck - 0.38) * 1.8, 0, 0.8));
          color = mixRgb(color, pal(PAL.moss, "dirt"),
            clamp((fleck - 0.66) * 2.2, 0, 0.5));
        } else {
          color = mixRgb(pal(PAL.benchGrass, "ground"), pal(PAL.moss, "ground"),
            valueNoise2(x * 0.08, z * 0.08));
          color = scaleRgb(color, 0.78);
          color = mixRgb(color, pal(PAL.dirtPatch, "ground"),
            clamp((0.42 - fleck) * 1.7, 0, 0.55));
        }
        const col: ProfileColumn = {
          d: colDef.d, f: -1, kind: colDef.kind,
          role: colDef.kind === "dark" ? "toe" : "tread",
          wiggle: 0.3, band: colIndex
        };
        return {
          x, y, z, dist: colDef.d, color, col,
          ao: colDef.ao, moist: colDef.moist, bias: colDef.bias,
          canopy: side < 0 ? 0.38 : 0.16,
          clearing: 0,
          strata: hash2(Math.floor(st.s / 9), colIndex),
          curv: colDef.curv, slope: 0, wet: colDef.kind === "dark" ? 0.7 : 0
        };
      });
    });
    const frames: TerraceFrame[] = stations.map((st) => ({
      st, topRel: 0, scale: coffeeFade(st.frac)
    }));
    const profile = columns.map((colDef, i): ProfileColumn => ({
      d: colDef.d, f: -1, kind: colDef.kind, role: "toe", wiggle: 0.3, band: i
    }));
    emitCorridorBands(set, grid, frames, profile, side,
      (band) => columns[band].kind);
  };

  // Worn road edge detail on the coffee ribbon: asphalt patches,
  // tar seams, cracks and broken edge paint. The ribbon itself is
  // world.ts geometry; these decals ride 2 cm over its crown and
  // rut profile, which is replicated here from the spline sample.
  const roadSurfaceY = (st: Station, signedOffset: number): number => {
    const abs = Math.abs(signedOffset);
    let y = st.y - st.bank * signedOffset + 0.04
      - Math.max(0, abs - 5.55) * 0.035;
    if (abs < 5.55) {
      y += 0.045 * (1 - (abs / 5.55) ** 2)
        - 0.018 * Math.exp(-(((abs - 1.7) / 0.55) ** 2));
    } else {
      y -= (abs - 5.55) * 0.055;
    }
    return y - 0.01;
  };

  const buildCoffeeRoadWear = (): void => {
    const set = builders.cedarPass;
    const wearRng = mulberry(20261226);
    const patchCount = Math.round(150 * q.density);
    for (let i = 0; i < patchCount; i++) {
      const frac = lerp(SECTORS.cedarPass.start + 0.01, SECTORS.cedarPass.end - 0.01, wearRng());
      // The relief corridor carries its own ground hugging wear; the
      // opaque quads here were the last square patch generation
      // stacking over it.
      if (inRoadReliefCorridor(frac)) continue;
      const st = stationAt(frac * trackLength);
      const side = wearRng() < 0.5 ? -1 : 1;
      const center = side * (4.55 + wearRng() * 1.85);
      const along = 1.1 + wearRng() * 2.6;
      const width = 0.45 + wearRng() * 0.75;
      const pale = wearRng() < 0.22;
      const shade = 0.82 + wearRng() * 0.36;
      const color: RGB = pale
        ? [0.58 * shade, 0.58 * shade, 0.55 * shade]
        : [0.27 * shade, 0.28 * shade, 0.30 * shade];
      const corner = (da: number, dw: number): Vtx => {
        const offset = center + dw + (wearRng() - 0.5) * 0.22;
        const x = st.x + st.nx * offset + st.tx * da;
        const z = st.z + st.nz * offset + st.tz * da;
        return {
          x, z, y: roadSurfaceY(st, offset) + 0.03,
          c: color, u: x / 3.4, v: z / 3.4,
          g: [Math.abs(offset), 0.34, 0.97, 0] as const,
          sp: [0, 0, wearRng(), 0] as const
        };
      };
      set.basalt.addQuad(
        corner(-along / 2, -width / 2), corner(-along / 2, width / 2),
        corner(along / 2, -width / 2), corner(along / 2, width / 2),
        side < 0
      );
    }
    // Tar seams and worn edge paint as broken longitudinal runs.
    const stations = stationsIn(SECTORS.cedarPass.start + 0.008, SECTORS.cedarPass.end - 0.008, 2.2);
    for (const side of [-1, 1]) {
      const seamRows: Vtx[][] = stations.map((st) => {
        const center = side * (3.9 + Math.sin(st.s * 0.05 + side) * 0.22);
        return [-0.045, 0.045].map((dw) => {
          const offset = center + dw;
          return {
            x: st.x + st.nx * offset,
            y: roadSurfaceY(st, offset) + 0.026,
            z: st.z + st.nz * offset,
            c: [0.15, 0.15, 0.16] as RGB,
            u: st.s / 3.4, v: offset / 3.4,
            g: [Math.abs(offset), 0.3, 0.97, 0] as const,
            sp: [0, 0, 0.3, 0] as const
          };
        });
      });
      const paintRows: Vtx[][] = stations.map((st) => {
        const worn = 0.55 + valueNoise2(st.s * 0.33, side * 6.1) * 0.45;
        return [5.36, 5.58].map((d) => {
          const offset = side * d;
          return {
            x: st.x + st.nx * offset,
            y: roadSurfaceY(st, offset) + 0.03,
            z: st.z + st.nz * offset,
            c: [0.72 * worn, 0.72 * worn, 0.68 * worn] as RGB,
            u: st.s / 3.4, v: offset / 3.4,
            g: [d, 0.32, 0.97, 0] as const,
            sp: [0, 0, 0.6, 0] as const
          };
        });
      });
      const emitRuns = (rows: Vtx[][], gate: (st: Station) => boolean): void => {
        let start = -1;
        for (let r = 0; r <= stations.length; r++) {
          const on = r < stations.length && gate(stations[r]);
          if (on && start < 0) start = r;
          if (!on && start >= 0) {
            if (r - start >= 2) set.basalt.addStrip(rows.slice(start, r + (r < stations.length ? 1 : 0)), side < 0);
            start = -1;
          }
        }
      };
      emitRuns(seamRows, (st) => !inRoadReliefCorridor(st.s / trackLength)
        && valueNoise2(st.s * 0.045, side * 9.3) > 0.40);
      emitRuns(paintRows, (st) => !inRoadReliefCorridor(st.s / trackLength)
        && valueNoise2(st.s * 0.06, side * 4.7) > 0.36);
    }
    // Diagonal cracks across the shoulder edge.
    const crackCount = Math.round(64 * q.density);
    for (let i = 0; i < crackCount; i++) {
      const frac = lerp(SECTORS.cedarPass.start + 0.01, SECTORS.cedarPass.end - 0.01, wearRng());
      const st = stationAt(frac * trackLength);
      const side = wearRng() < 0.5 ? -1 : 1;
      const d0 = 5.75 + wearRng() * 0.5;
      const d1 = d0 + 0.7 + wearRng() * 0.9;
      const along = (wearRng() - 0.5) * 1.6;
      const wHalf = 0.035 + wearRng() * 0.03;
      const crackVtx = (d: number, da: number): Vtx => {
        const offset = side * d;
        return {
          x: st.x + st.nx * offset + st.tx * da,
          y: roadSurfaceY(st, offset) + 0.03,
          z: st.z + st.nz * offset + st.tz * da,
          c: [0.13, 0.13, 0.14],
          u: st.s / 3.4, v: offset / 3.4,
          g: [d, 0.55, 0.9, 0.2] as const,
          sp: [-0.5, 0, 0.5, 0] as const
        };
      };
      set.basalt.addQuad(
        crackVtx(d0, -wHalf), crackVtx(d0, wHalf),
        crackVtx(d1, along - wHalf), crackVtx(d1, along + wHalf),
        side < 0
      );
    }
  };

  const coffeeFrames: Record<string, TerraceFrame[]> = {
    right: buildCoffeeSide(1),
    left: buildCoffeeForestSide()
  };
  buildCoffeeShoulder(1);
  buildCoffeeShoulder(-1);
  buildCoffeeRoadWear();

  // Coffee dressing: gully channel ribbons in their carves, talus
  // and outcrop rocks, selective retaining cap blocks, tread tufts
  // and fallen logs. Placement reuses the terrace frames and the
  // shared gully list so props sit on the authored profile.
  const dressCoffeeSide = (side: number, frames: TerraceFrame[]): void => {
    const set = builders.cedarPass;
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

    for (const gully of rightGullies) {
      const frame = frameAt(gully.s0);
      if (frame.scale < 0.45) continue;
      const rows: Vtx[][] = [];
      const steps = 11;
      for (let i = 0; i <= steps; i++) {
        const f = lerp(0.97, 0.05, i / steps);
        const dist = profileDistAtF(f);
        const sHere = gully.s0 + Math.sin(gully.phase + dist * 0.15) * 2.3
          * clamp((dist - 10.5) / 31.5, 0, 1);
        const here = frameAt(sHere);
        const center = profilePoint(here, f, 0.14);
        const carve = gullyAt(rightGullies, sHere, dist, 42, 10.5).carve;
        const halfWidth = (gully.width * (0.55 + (1 - f) * 0.85)) / 2;
        const shade = scaleRgb(pal(PAL.darkWet, "dark"), 1.7 + f * 0.4);
        rows.push([-1, 1].map((dir) => ({
          x: center.x + here.st.tx * dir * halfWidth,
          y: center.y - carve * 0.82 + 0.03,
          z: center.z + here.st.tz * dir * halfWidth,
          c: shade,
          u: sHere / 4,
          v: f * 8,
          g: [dist, 0.95, 0.52, 0.45] as const,
          sp: [-0.9, 0.25, gully.phase % 1, 0] as const
        })));
      }
      set.dark.addStrip(rows, side < 0);
      // Sediment fan and talus cluster where the gully lands.
      const fanHalf = 1.2 + rng() * 1.0;
      const fanColor = scaleRgb(pal(PAL.sediment, "dirt"), 0.58 + rng() * 0.2);
      const fanVtx = (along: number, out: number): Vtx => {
        const dist = 10.9 + out;
        const { x, z } = pointXZ(frame.st, side, dist);
        return {
          x: x + frame.st.tx * along,
          y: terrainHeight(x, z) + 0.16,
          z: z + frame.st.tz * along,
          c: fanColor,
          u: x / 5.2,
          v: z / 5.2,
          g: [dist, 0.8, 0.7, 0.8] as const,
          sp: [-0.4, 0.1, 0.4, 0] as const
        };
      };
      set.dirt.addQuadRelief(fanVtx(-fanHalf, 1.0), fanVtx(fanHalf, 1.0), fanVtx(-fanHalf * 0.45, -0.9), fanVtx(fanHalf * 0.45, -0.9), side < 0);
      const cluster = 3 + Math.round(rng() * 4 * q.density);
      for (let i = 0; i < cluster; i++) {
        const p = pointXZ(frame.st, side, 10.3 + rng() * 1.5);
        const px = p.x + frame.st.tx * (rng() - 0.5) * 3.4;
        const pz = p.z + frame.st.tz * (rng() - 0.5) * 3.4;
        addRock(px, terrainHeight(px, pz) + 0.12, pz, 0.3 + Math.pow(rng(), 1.4) * 0.95);
      }
    }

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
        addTuft(px, terrainHeight(px, pz) - 0.06, pz, 0.50 + rng() * 0.32);
      }
      const talusN = Math.round(3.0 * q.density * scale);
      for (let i = 0; i < talusN; i++) {
        if (rng() > 0.84) continue;
        const dist = 10.4 + Math.pow(rng(), 1.4) * 1.5;
        const along = (rng() - 0.5) * 3.2;
        const { x, z } = pointXZ(st, side, dist);
        const px = x + st.tx * along;
        const pz = z + st.tz * along;
        addRock(px, terrainHeight(px, pz) + 0.1, pz, 0.2 + Math.pow(rng(), 1.6) * 1.05);
      }
      // Litter mats at the toe and on planted treads, root
      // branches lying along the contour. Geometry register for
      // the forest floor the splat grade paints.
      const litterN = Math.round(4.2 * q.density * scale);
      for (let i = 0; i < litterN; i++) {
        if (rng() > 0.88) continue;
        const f = [0.03, 0.14, 0.25, 0.37, 0.48][Math.floor(rng() * 5)];
        const p = profilePoint(frame, f + (rng() - 0.5) * 0.02, (rng() - 0.5) * 0.9);
        addLitter(p.x + st.tx * (rng() - 0.5) * 3.2, p.y + 0.02,
          p.z + st.tz * (rng() - 0.5) * 3.2, 1.1 + rng() * 1.7);
      }
      if (rng() < 0.30 * q.density * scale) {
        const f = 0.10 + rng() * 0.42;
        const p = profilePoint(frame, f, 0.2);
        addLog(p.x, p.y + 0.05, p.z,
          Math.atan2(st.tx, st.tz) + Math.PI / 2 + (rng() - 0.5) * 0.9,
          0.30 + rng() * 0.28);
      }
      // Retaining cap blocks only where the wall actually stands.
      if (scale > 0.5 && retainGateAt(st.s) > 0.5 && rng() < 0.6) {
        const p = profilePoint(frame, 0.048, -0.05);
        addBlock(p.x, p.y + 0.13, p.z, Math.atan2(st.tx, st.tz) + Math.PI / 2 + (rng() - 0.5) * 0.24, 0.72 + rng() * 0.4);
      }
      for (const f of [0.14, 0.25, 0.37, 0.48, 0.60]) {
        const n = Math.round(2.4 * q.density);
        for (let i = 0; i < n; i++) {
          if (rng() > 0.78 * scale) continue;
          const along = (rng() - 0.5) * 3.4;
          const p = profilePoint(frame, f + (rng() - 0.5) * 0.012, (rng() - 0.5) * 0.7);
          addTuft(p.x + st.tx * along, p.y - 0.16, p.z + st.tz * along, 0.45 + rng() * 0.32);
        }
        if (rng() < 0.10 * q.density * scale) {
          const p = profilePoint(frame, f + 0.012, 0.3);
          addLog(p.x, p.y + 0.16, p.z,
            Math.atan2(st.tx, st.tz) + Math.PI / 2 + (rng() - 0.5) * 0.7,
            0.8 + rng() * 0.9);
        }
        if (rng() < 0.4 * q.density * scale) {
          const p = profilePoint(frame, f - 0.01, -0.2);
          addTuft(p.x, p.y - 0.14, p.z, 0.55 + rng() * 0.35);
        }
        if (rng() < 0.16 * q.density * scale) {
          const p = profilePoint(frame, f - 0.018, 0.1);
          addBlock(p.x, p.y + 0.12, p.z, Math.atan2(st.tx, st.tz) + Math.PI / 2 + (rng() - 0.5) * 0.2, 0.8 + rng() * 0.35);
        }
        if (rng() < 0.22 * q.density * scale) {
          const p = profilePoint(frame, f + 0.03, 0.2);
          addRock(p.x, p.y + 0.05, p.z, 0.3 + rng() * 0.8);
        }
        // Outcrop boulders embedded in exposed fracture risers:
        // big, half buried, protruding toward the road so the
        // face silhouette breaks instead of ruling one plane.
        if (rng() < 0.30 * q.density * scale
          && fractureGateAt(st.s, Math.round(f * 24)) > 0.55) {
          const p = profilePoint(frame, f + 0.035, 0.55);
          addRock(p.x, p.y + 0.1, p.z, 0.85 + Math.pow(rng(), 1.3) * 1.5);
        }
      }
    }
  };
  dressCoffeeSide(1, coffeeFrames.right);

  // Forest slope dressing: understory tufts, rocks, fallen logs,
  // root plates, clearing edge stones and gully channels in their
  // carves. No cap blocks or retaining register on this side.
  {
    const side = -1;
    const set = builders.cedarPass;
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
        addTuft(px, terrainHeight(px, pz) - 0.02, pz, 0.50 + rng() * 0.35);
      }
      if (rng() < 0.55 * q.density * scale) {
        const dist = 12 + Math.pow(rng(), 1.4) * 30;
        const { x, z } = pointXZ(st, side, dist);
        addRock(x, terrainHeight(x, z) + 0.14, z, 0.3 + Math.pow(rng(), 1.5) * 1.25);
      }
      if (rng() < 0.16 * q.density * scale) {
        const dist = 14 + rng() * 26;
        const { x, z } = pointXZ(st, side, dist);
        addLog(x, terrainHeight(x, z) + 0.22, z,
          Math.atan2(st.tx, st.tz) + Math.PI / 2 + (rng() - 0.5) * 0.9,
          0.9 + rng() * 1.2);
      }
      if (rng() < 0.18 * q.density * scale) {
        const dist = 13.8 + rng() * 3.4;
        const { x, z } = pointXZ(st, side, dist);
        addLog(x, terrainHeight(x, z) + 0.16, z,
          Math.atan2(st.tx, st.tz) + (rng() - 0.5) * 0.6,
          0.34 + rng() * 0.3);
      }
      // Forest floor litter mats and root branches, densest in
      // the first 30 m where the road edge meets the tree line.
      const litterN = Math.round(5.2 * q.density);
      for (let i = 0; i < litterN; i++) {
        if (rng() > 0.9 * scale) continue;
        const dist = 11.5 + Math.pow(rng(), 1.35) * 42;
        const { x, z } = pointXZ(st, side, dist);
        const px = x + st.tx * (rng() - 0.5) * 3.4;
        const pz = z + st.tz * (rng() - 0.5) * 3.4;
        addLitter(px, terrainHeight(px, pz) + 0.20, pz, 1.2 + rng() * 2.0);
      }
      if (rng() < 0.42 * q.density * scale) {
        const dist = 12.5 + Math.pow(rng(), 1.3) * 30;
        const { x, z } = pointXZ(st, side, dist);
        addLog(x, terrainHeight(x, z) + 0.20, z,
          Math.atan2(st.tx, st.tz) + Math.PI / 2 + (rng() - 0.5) * 1.1,
          0.30 + rng() * 0.30);
      }
    }
    // Clearing edge stones mark the farmhouse pad boundary where
    // the apron feather meets planting.
    for (const fraction of [0.398, 0.436, 0.449, 0.464]) {
      const stones = Math.round(9 * q.density);
      for (let i = 0; i < stones; i++) {
        const st = stationAt((fraction + (rng() - 0.5) * 0.016) * trackLength);
        const dist = 14.5 + rng() * 15;
        const { x, z } = pointXZ(st, side, dist);
        addRock(x, terrainHeight(x, z) + 0.1, z, 0.28 + rng() * 0.55);
      }
    }
    for (const gully of leftGullies) {
      const rows: Vtx[][] = [];
      const steps = 10;
      for (let i = 0; i <= steps; i++) {
        const t = i / steps;
        const dist = lerp(44, 11.5, t);
        const sHere = gully.s0 + Math.sin(gully.phase + dist * 0.15) * 2.3
          * clamp((dist - 10.5) / 37.5, 0, 1);
        const st = stationAt(sHere);
        const { x, z } = pointXZ(st, side, dist);
        const carve = gullyAt(leftGullies, sHere, dist, 48, 10.5).carve;
        const halfWidth = (gully.width * (0.5 + t * 0.8)) / 2;
        const shade = scaleRgb(pal(PAL.darkWet, "dark"), 1.45 + t * 0.5);
        rows.push([-1, 1].map((dir) => ({
          x: x + st.tx * dir * halfWidth,
          y: terrainHeight(x, z) + 0.24 - carve * 0.7,
          z: z + st.tz * dir * halfWidth,
          c: shade,
          u: sHere / 4,
          v: dist / 4,
          g: [dist, 0.95, 0.55, 0.4] as const,
          sp: [-0.85, 0.55, gully.phase % 1, 0] as const
        })));
      }
      set.dark.addStrip(rows, true);
      const st = stationAt(gully.s0);
      const p = pointXZ(st, side, 11.8 + rng() * 1.6);
      addRock(p.x, terrainHeight(p.x, p.z) + 0.12, p.z, 0.35 + rng() * 0.8);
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
    // Midpoint columns between every authored band. The authored
    // columns sit 4 to 17 m apart, so each band was one flat ruled
    // ribbon across the slope and the bench quantization printed
    // as stacked plates. Midpoints evaluate the same height and
    // colour functions, halving band width and letting relief and
    // grove registers break inside the band.
    const denseColumns: number[] = [];
    for (let i = 0; i < columns.length - 1; i++) {
      denseColumns.push(columns[i], (columns[i] + columns[i + 1]) / 2);
    }
    denseColumns.push(columns[columns.length - 1]);
    columns = denseColumns;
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
          0.78 + smoothstep(19, 64, p.dist) * 0.22, 0.0] as const,
        sp: [
          clamp((fbm2(p.x * 0.05, p.z * 0.05, 2) - 0.5) * 1.6, -1, 1),
          side < 0
            ? clamp(0.2 + fbm2(p.x * 0.025 + 4, p.z * 0.025, 2) * 0.75, 0, 0.92)
            : 0.15,
          (band * 0.37 + valueNoise2(p.x * 0.02, p.z * 0.02)) % 1,
          0
        ] as const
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
      const benchH = 2.7 + fbm2(x * 0.012 + 3, z * 0.012 - 6, 2) * 1.9;
      const contour = ((y - st.y) / benchH) % 1;
      const seam = smoothstep(0, 0.16, contour < 0 ? contour + 1 : contour);
      const crown = fbm2(x * 0.09 + 2, z * 0.09 - 5, 2);
      color = mixRgb(color, scaleRgb(pal(PAL.groveDark, "ground"), 0.70),
        smoothstep(0.42, 0.24, crown) * 0.42 * smoothstep(34, 70, dist));
      const seamAmt = 0.4 + valueNoise2(x * 0.03, z * 0.03) * 0.6;
      color = scaleRgb(color,
        (1 - (1 - seam) * 0.12 * seamAmt) * (0.92 + crown * 0.16));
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
      const benchH = 2.7 + fbm2(x * 0.012 + 3, z * 0.012 - 6, 2) * 1.9;
      const benchGate = 0.30 + fbm2(st.s * 0.008, dist * 0.05, 2) * 0.45;
      // Soft quantization: the tread holds for most of the bench
      // height, then the riser climbs over the middle third
      // instead of one floor step between adjacent vertices. Hard
      // floor steps at 4 to 8 m column spacing read as stacked
      // Minecraft plates; soft steps read as eroded terraces.
      const benchPhase = (ground - st.y) / benchH;
      const benchSoft = Math.floor(benchPhase)
        + smoothstep(0.32, 0.72, benchPhase - Math.floor(benchPhase));
      const bench = st.y + benchSoft * benchH + 0.55;
      let y = lerp(ground + 0.12, clamp(bench, ground + 0.08, ground + 1.9),
        benchGate * fade);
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
        const bandPhase = (ground - st.y) / 1.5;
        const bandBlend = smoothstep(0.35, 0.65,
          bandPhase - Math.floor(bandPhase));
        let color = mixRgb(pal(PAL.strataMid, "cliff"),
          pal(PAL.strataLight, "cliff"),
          Math.floor(bandPhase) % 2 === 0 ? bandBlend : 1 - bandBlend);
        color = mixRgb(color, pal(PAL.rockOutcrop, "cliff"), 0.35);
        color = mixRgb(color, pal(PAL.moss, "cliff"),
          clamp((valueNoise2(x * 0.07 + 4, z * 0.07) - 0.5) * 1.4, 0, 0.4));
        color = scaleRgb(color,
          (0.62 + valueNoise2(x * 0.16, z * 0.16) * 0.28) * (i === 1 ? 0.98 : 0.78));
        return {
          x, y: ground + 0.14 + lift, z, c: color, u: st.s / 3.4,
          v: (ground + lift) / 3.4, g: [dist, 0.48, 0.82, 0.55] as const,
          sp: [0.45, 0.12,
            (ribDist * 0.13 + valueNoise2(st.s * 0.02, ribDist)) % 1,
            0] as const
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
      const cellField = fbm2(st.s * 0.030 + 8, dist * 0.055 - 3, 2);
      const grove = fbm2(x * 0.02 + 5, z * 0.02 - 8, 2);
      let color: RGB = mixRgb(pal(PAL.groveOlive, "ground"),
        pal(PAL.grassPatch, "ground"), grove);
      color = mixRgb(color, pal(PAL.dirtPatch, "ground"),
        smoothstep(0.34, 0.20, cellField) * 0.48);
      color = mixRgb(color, pal(PAL.dryGrass, "ground"),
        smoothstep(0.62, 0.78, cellField) * 0.42);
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
    set.dirt.addQuadRelief(
      fanVtx(-fanHalf, dBottom + 1.2), fanVtx(fanHalf, dBottom + 1.2),
      fanVtx(-fanHalf * 0.4, dBottom - 1.6), fanVtx(fanHalf * 0.4, dBottom - 1.6),
      side < 0, 0.09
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
    const set = builders.village;
    const step = 2.3;
    const stations = stationsIn(SECTORS.village.start, SECTORS.village.end, step);
    // Grid points shared by cells; per cell lift is applied per quad.
    const grid = stations.map((st) => bands.map((dist) => {
      const { x, z } = pointXZ(st, side, dist);
      let y = terrainHeight(x, z) + 0.09;
      if (berm) {
        // Garage hillside berm with hummock relief at two scales
        // so the backdrop behind the menu car is not one smooth
        // grass dome. Relief grows with distance from the road.
        const bermProfile = Math.exp(-(((dist - 24) / 7.5) ** 2));
        y += bermProfile * (0.35 + valueNoise2(st.s * 0.03, side * 6.1) * 0.55);
        y += (fbm2(x * 0.10 + 5, z * 0.10 - 8, 2) - 0.5) * 0.62
          * smoothstep(15, 42, dist);
        y += (valueNoise2(x * 0.32, z * 0.32) - 0.5) * 0.16
          * smoothstep(13, 30, dist);
        // Root mound grain and shallow erosion swales so the
        // garage slope breaks light at 1 to 4 m, not only at the
        // berm crest.
        y += (fbm2(x * 0.24 - 6, z * 0.24 + 3, 2) - 0.5) * 0.22
          * smoothstep(12, 34, dist);
        y -= Math.max(0, fbm2(x * 0.055 + 14, z * 0.055 - 9, 2) - 0.62)
          * 0.9 * smoothstep(14, 40, dist);
      }
      return { x, y, z };
    }));
    for (let r = 0; r < stations.length - 1; r++) {
      for (let b = 0; b < bands.length - 1; b++) {
        const distMid = (bands[b] + bands[b + 1]) / 2;
        // Patch kind from a smooth parcel field, about 22 m along
        // the corridor and 14 m across, not an independent hash per
        // 2.3 m cell. The per cell roll jumped grass, dirt and
        // concrete between neighbouring cells and printed the
        // literal checker patchwork on the garage slope and harbor
        // foreground; parcels now run as worn ground regions whose
        // borders the corner bleed registers feather across.
        const parcelField = fbm2(stations[r].s * 0.045 + side * 19.3,
            distMid * 0.07 + side * 5.1, 2) * 0.72
          + fbm2(stations[r].s * 0.13 - side * 7.0,
            distMid * 0.16, 2) * 0.28;
        // fbm2 with two octaves sums to 0.825 at most, so the raw
        // field centres near 0.41; normalize and spread it back to
        // the 0..1 register the kind thresholds below were tuned in.
        const roll = clamp(
          0.5 + (parcelField / 0.825 - 0.5) * 1.7, 0, 1);
        let kind: PatchKind;
        if (side > 0) {
          // Quay side: working apron near the road, mixed ground beyond.
          if (distMid < 16) kind = roll < 0.34 ? "gravel" : roll < 0.72 ? "dirt" : "grass";
          else if (distMid < 42) kind = roll < 0.32 ? "concrete" : roll < 0.56 ? "dirt" : roll < 0.84 ? "grass" : "gravel";
          else kind = roll < 0.46 ? "grass" : roll < 0.64 ? "concrete" : roll < 0.84 ? "dirt" : "gravel";
        } else {
          // Inland village slope: grass and grove lead. Dirt only as a
          // near road apron register, concrete only as path fragments
          // close in, or the hillside reads as plowed brown stripes.
          if (distMid < 16) kind = roll < 0.52 ? "grass" : roll < 0.78 ? "dirt" : "gravel";
          else if (distMid < 34) kind = roll < 0.74 ? "grass" : roll < 0.94 ? "dirt" : "concrete";
          else kind = roll < 0.78 ? "grass" : roll < 0.92 ? "dirt" : "gravel";
        }
        const cellCenterX = (grid[r][b].x + grid[r + 1][b + 1].x) / 2;
        const cellCenterZ = (grid[r][b].z + grid[r + 1][b + 1].z) / 2;
        if (terrainHeight(cellCenterX, cellCenterZ) < 0.35) continue;
        const builderKind = patchBuilder[kind];
        const lift = patchLift[kind];
        const cellShade = 0.82
          + valueNoise2(stations[r].s * 0.06, distMid * 0.09 + side) * 0.15;
        let color = scaleRgb(pal(patchPal[kind], builderKind), cellShade);
        if (kind === "concrete" && roll > 0.9) color = scaleRgb(pal(PAL.concreteDark, builderKind), cellShade);
        if (kind === "grass" && roll > 0.82) color = scaleRgb(pal(PAL.dryGrass, builderKind), cellShade);
        const corner = (rr: number, bb: number): Vtx => {
          const p = grid[rr][bb];
          const grain = 0.86 + valueNoise2(p.x * 0.16, p.z * 0.16) * 0.20;
          // Soil, litter and moss registers bleed across cell
          // borders at 3 to 8 m so no cell reads as one flat
          // photographic plate, whatever kind the roll picked.
          const soilMix = clamp((fbm2(p.x * 0.045 - 4, p.z * 0.045 + 6, 2) - 0.48) * 1.7, 0, 0.50);
          const litterMix = clamp((fbm2(p.x * 0.065 + 9, p.z * 0.065 - 2, 2) - 0.52) * 1.8, 0, 0.44)
            * (side < 0 ? 1 : 0.45);
          const mossMix = clamp((valueNoise2(p.x * 0.06 + 3, p.z * 0.06) - 0.52) * 1.6, 0, 0.42);
          let vertexColor = mixRgb(color, pal(PAL.soil, builderKind), soilMix * 0.7);
          vertexColor = mixRgb(vertexColor, scaleRgb(pal(PAL.dirtPatch, builderKind), 0.72), litterMix);
          vertexColor = mixRgb(vertexColor, pal(PAL.moss, builderKind), mossMix * 0.55);
          const moisture = clamp(
            (kind === "grass" ? 0.58 : kind === "dirt" ? 0.54 : 0.44)
            + soilMix * 0.22 + litterMix * 0.18 - 0.08, 0.1, 0.95);
          const g: readonly [number, number, number, number] =
            kind === "gravel" ? [distMid, moisture, 0.88, 0.85]
            : kind === "dirt" ? [distMid, moisture, 0.88, 0.05]
            : kind === "concrete" ? [distMid, moisture, 0.90, -0.1]
            : [distMid, moisture, 0.88, -0.75];
          return {
            x: p.x, y: p.y + lift, z: p.z,
            c: scaleRgb(vertexColor, grain),
            u: p.x / 5.2, v: p.z / 5.2, g,
            // Canopy shade register on the inland hillside so the
            // splat grade lays litter and dapple under the garage
            // tree line; quay side stays open working ground.
            sp: [
              kind === "grass" ? -0.35 : 0.1,
              side < 0 && kind === "grass"
                ? clamp(0.25 + fbm2(p.x * 0.03 + 8, p.z * 0.03, 2) * 0.7, 0, 0.9)
                  * smoothstep(12, 30, distMid)
                : 0.08,
              hash2(Math.floor(p.x / 9), Math.floor(p.z / 9)),
              0
            ] as const
          };
        };
        // Relief quad, not a flat plate: centre and edge
        // midpoints hummock or settle by position hash so the
        // 2.3 m cell field stops printing faceted tiles.
        set[builderKind].addQuadRelief(
          corner(r, b), corner(r, b + 1), corner(r + 1, b), corner(r + 1, b + 1),
          side < 0, kind === "concrete" ? 0.022 : 0.06
        );
        // Dress the cell so patch color is not the only signal.
        const cx = (grid[r][b].x + grid[r + 1][b + 1].x) / 2;
        const cz = (grid[r][b].z + grid[r + 1][b + 1].z) / 2;
        if (kind === "grass") {
          const n = Math.round((0.9 + rng() * 1.8) * q.density);
          for (let i = 0; i < n; i++) {
            const px = cx + (rng() - 0.5) * step * 0.9;
            const pz = cz + (rng() - 0.5) * (bands[b + 1] - bands[b]) * 0.9;
            addTuft(px, terrainHeight(px, pz) + 0.1, pz, 0.75 + rng() * 0.8);
          }
          const litterN = Math.round((0.55 + rng() * 1.2) * q.density);
          for (let i = 0; i < litterN; i++) {
            const px = cx + (rng() - 0.5) * step;
            const pz = cz + (rng() - 0.5) * (bands[b + 1] - bands[b]);
            addLitter(px, terrainHeight(px, pz) + 0.14, pz, 1.0 + rng() * 1.8);
          }
          if (rng() < 0.07 * q.density) {
            addLog(cx, terrainHeight(cx, cz) + 0.16, cz,
              rng() * Math.PI, 0.30 + rng() * 0.3);
          }
        } else if (kind === "dirt" && rng() < 0.32) {
          const n = Math.round(2 * q.density);
          for (let i = 0; i < n; i++) {
            const px = cx + (rng() - 0.5) * step;
            const pz = cz + (rng() - 0.5) * (bands[b + 1] - bands[b]);
            addTuft(px, terrainHeight(px, pz) + 0.1, pz, 0.65 + rng() * 0.6);
          }
          if (rng() < 0.18) addRock(cx, terrainHeight(cx, cz) + 0.1, cz, 0.25 + rng() * 0.55);
        } else if (kind === "gravel" && rng() < 0.22) {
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

    for (let s = SECTORS.village.start * trackLength + 26; s < SECTORS.village.end * trackLength - 10; s += 52 + rng() * 26) {
      const st = stationAt(s);
      const { x, z } = pointXZ(st, side, 11.1);
      addBlock(x, terrainHeight(x, z) + 0.22, z, Math.atan2(-st.nz * side, st.nx * side), 1.15);
    }
    const curbStations = stationsIn(SECTORS.village.start + 0.004, SECTORS.village.end - 0.004, 4.6);
    for (const st of curbStations) {
      if (rng() > 0.62 * q.density + 0.2) continue;
      const { x, z } = pointXZ(st, side, 12.6);
      addBlock(x, terrainHeight(x, z) + 0.2, z,
        Math.atan2(st.tx, st.tz) + Math.PI / 2 + (rng() - 0.5) * 0.1, 0.85);
    }
  };

  buildPatchwork(1, [9.6, 11.3, 13, 15.2, 17.5, 20.2, 23, 26.5, 30, 34, 38, 42.5, 47, 52, 57, 62.5, 68, 74, 80, 86.5, 93], false);
  buildPatchwork(-1, [9.6, 11, 12.5, 14.2, 16, 18.2, 20.5, 23.2, 26, 29.5, 33, 37.5, 42, 47.5, 53, 59.5, 66, 73, 80], true);

  // Garage slope relief breakup. The inland berm behind the menu
  // car carried hummock relief but no water story: erosion gully
  // ribbons run from the crest to the ditch with sediment fans
  // and talus at the mouth, outcrop clusters break the crest
  // silhouette, and a litter and root mat transition line runs
  // behind both guardrails so road edge, shoulder and tree line
  // read as one continuous forest floor instead of three bands.
  {
    const set = builders.village;
    const gullyCount = Math.round(15 * q.density);
    for (let gi = 0; gi < gullyCount; gi++) {
      const frac = lerp(-0.045, 0.132,
        (gi + 0.2 + rng() * 0.6) / gullyCount);
      const s0 = frac * trackLength;
      const width = 0.8 + rng() * 0.9;
      const phase = rng() * Math.PI * 2;
      const rows: Vtx[][] = [];
      const steps = 10;
      for (let i = 0; i <= steps; i++) {
        const t = i / steps;
        const dist = lerp(44, 11.6, t);
        const sHere = s0 + Math.sin(phase + dist * 0.14) * 2.0 * (1 - t);
        const st = stationAt(sHere);
        const { x, z } = pointXZ(st, -1, dist);
        const halfWidth = (width * (0.5 + t * 0.85)) / 2;
        const shade = scaleRgb(pal(PAL.darkWet, "dark"), 1.35 + t * 0.45);
        rows.push([-1, 1].map((dir) => ({
          x: x + st.tx * dir * halfWidth,
          y: terrainHeight(x, z) + 0.16 - t * 0.04,
          z: z + st.tz * dir * halfWidth,
          c: shade,
          u: sHere / 4,
          v: dist / 4,
          g: [dist, 0.95, 0.55, 0.4] as const,
          sp: [-0.9, 0.5, phase % 1, 0] as const
        })));
      }
      set.dark.addStrip(rows, true);
      const st = stationAt(s0);
      const fanHalf = 1.1 + rng() * 0.9;
      const fanColor = scaleRgb(pal(PAL.sediment, "dirt"), 0.55 + rng() * 0.18);
      const fanVtx = (along: number, out: number): Vtx => {
        const dist = 11.9 + out;
        const { x, z } = pointXZ(st, -1, dist);
        return {
          x: x + st.tx * along,
          y: terrainHeight(x, z) + 0.15,
          z: z + st.tz * along,
          c: fanColor,
          u: x / 5.2,
          v: z / 5.2,
          g: [dist, 0.82, 0.7, 0.75] as const,
          sp: [-0.4, 0.2, 0.4, 0] as const
        };
      };
      set.dirt.addQuadRelief(
        fanVtx(-fanHalf, 1.1), fanVtx(fanHalf, 1.1),
        fanVtx(-fanHalf * 0.45, -0.8), fanVtx(fanHalf * 0.45, -0.8), true, 0.09);
      const cluster = 3 + Math.round(rng() * 4 * q.density);
      for (let i = 0; i < cluster; i++) {
        const p = pointXZ(st, -1, 11.2 + rng() * 1.8);
        const px = p.x + st.tx * (rng() - 0.5) * 3.6;
        const pz = p.z + st.tz * (rng() - 0.5) * 3.6;
        addRock(px, terrainHeight(px, pz) + 0.12, pz,
          0.28 + Math.pow(rng(), 1.4) * 0.9);
      }
      // Root branches and litter along the gully banks.
      for (let i = 0; i < 3; i++) {
        const dist = 15 + rng() * 22;
        const p = pointXZ(st, -1, dist);
        addLitter(p.x + st.tx * (rng() - 0.5) * 3,
          terrainHeight(p.x, p.z) + 0.18,
          p.z + st.tz * (rng() - 0.5) * 3, 1.2 + rng() * 1.8);
      }
    }
    // Crest outcrop clusters: half buried boulders in groups, so
    // the berm skyline breaks at hero distance.
    const outcropCount = Math.round(26 * q.density);
    for (let i = 0; i < outcropCount; i++) {
      const frac = lerp(-0.05, 0.138, rng());
      const st = stationAt(frac * trackLength);
      const dist = 21 + Math.pow(rng(), 1.3) * 24;
      const { x, z } = pointXZ(st, -1, dist);
      const group = 2 + Math.round(rng() * 3);
      for (let k = 0; k < group; k++) {
        const px = x + st.tx * (rng() - 0.5) * 4.5;
        const pz = z + st.tz * (rng() - 0.5) * 4.5;
        addRock(px, terrainHeight(px, pz) + 0.18, pz,
          0.55 + Math.pow(rng(), 1.5) * 1.6);
      }
      if (rng() < 0.4) {
        addLog(x, terrainHeight(x, z) + 0.2, z,
          Math.atan2(st.tx, st.tz) + Math.PI / 2 + (rng() - 0.5) * 0.8,
          0.5 + rng() * 0.7);
      }
    }
    // Road edge to canopy transition: litter mats, root branches
    // and tufts feather from behind the rail into the slope on
    // both sides, densest where the splat canopy register is
    // strongest, with no parallel band edge.
    const transitionStations = stationsIn(
      SECTORS.village.start, SECTORS.village.end, 2.6);
    for (const st of transitionStations) {
      for (const side of [-1, 1]) {
        const litterN = Math.round(1.6 * q.density);
        for (let i = 0; i < litterN; i++) {
          if (rng() > 0.82) continue;
          const dist = 12.2 + Math.pow(rng(), 1.5) * 11;
          const { x, z } = pointXZ(st, side, dist);
          const px = x + st.tx * (rng() - 0.5) * 3.4;
          const pz = z + st.tz * (rng() - 0.5) * 3.4;
          if (terrainHeight(px, pz) < 0.35) continue;
          addLitter(px, terrainHeight(px, pz) + 0.15, pz,
            1.1 + rng() * 1.9);
        }
        if (rng() < 0.30 * q.density) {
          const dist = 12.8 + rng() * 5;
          const { x, z } = pointXZ(st, side, dist);
          if (terrainHeight(x, z) >= 0.35) {
            addLog(x, terrainHeight(x, z) + 0.16, z,
              Math.atan2(st.tx, st.tz) + Math.PI / 2
                + (rng() - 0.5) * 0.7,
              0.30 + rng() * 0.32);
          }
        }
      }
    }
  }

  // Quay edge detail. The quay face runs along z 346 to 354 south of the
  // harbor straight; follow it from the spline by solving the lateral
  // distance that lands on that line, so the edge strip, dark seam, curb
  // blocks and riprap stay registered with the existing quay furniture.
  {
    const set = builders.village;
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
          addTuft(px, terrainHeight(px, pz) - 0.04, pz, 0.48 + rng() * 0.32);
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
  // Mountain pass cliff and ravine skin. The base terrain now carves
  // the cross section, but its 6.7 m cells cannot hold a near vertical
  // face beside the shoulder. This merged ribbon follows the spline
  // at corridor density: one side rises as a fractured rock wall,
  // the other falls into a deep ravine. Sides swap across the crest
  // saddle, farmhouses keep ledge shelves, and the lighthouse spur
  // stays a pad above the coast drop. Existing cliff material and
  // seamless nature pack carry it, so no new draw family, texture,
  // model, or residency lands with the sector.
  // ---------------------------------------------------------------------
  {
    const set = builders.mountainPass;
    const stations = stationsIn(
      SECTORS.mountainPass.start, SECTORS.mountainPass.end, 2.6);
    const columns = [8.3, 9.3, 10.6, 12.2, 14.2, 16.8, 20, 24, 29, 35,
      43, 53, 66, 82, 102];
    const cliffProfile = [-0.2, 0.5, 1.8, 4.2, 7.4, 11.2, 15.8, 20.8,
      26, 31.5, 37, 43, 49, 55, 62];
    const ravineProfile = [-0.3, -1.2, -3.2, -6.4, -10.6, -15.6, -21.5,
      -28, -35, -42.5, -50, -57, -64, -70, -76];
    const farmhouseLedges: Array<[number, number]> = [
      [0.398, 1.0], [0.436, 1.1], [0.449, 1.1], [0.464, 1.7]
    ];
    for (const side of [-1, 1]) {
      const rows: Vtx[][] = stations.map((st) => {
        const passWeight = mountainPassWeight(st.frac);
        const role = side * mountainPassCliffSide(st.frac);
        const cliffBlend = (role + 1) / 2;
        return columns.map((dist, columnIndex) => {
          let rel = lerp(
            ravineProfile[columnIndex], cliffProfile[columnIndex], cliffBlend);
          rel *= 0.30 + passWeight * 0.70;
          // Fracture displacement: ledges step in and out along the
          // face, gullies bite down the ravine, and no column stays a
          // ruled ribbon at chase distance.
          const fracture = fbm2(st.s * 0.035 + side * 9.1, dist * 0.11, 3);
          const rib = fbm2(st.s * 0.012 - side * 4.7, dist * 0.045, 2);
          rel += (fracture - 0.5) * (2.2 + dist * 0.055) *
            smoothstep(9, 20, dist);
          rel += (rib - 0.5) * 3.2 * smoothstep(14, 38, dist);
          if (role < -0.35) {
            rel -= Math.max(0, fbm2(st.s * 0.045 + 17, dist * 0.03, 2) - 0.58) *
              10 * smoothstep(12, 28, dist) * (1 - smoothstep(58, 96, dist));
          }
          // Farmhouse ledges on the coffee ravine side.
          if (side < 0) {
            for (const [fraction, pad] of farmhouseLedges) {
              const along = st.s - fraction * trackLength;
              const w = Math.exp(-((along / 31) ** 2)) *
                smoothstep(42, 30, dist) * smoothstep(10, 15, dist);
              if (w > 0.01) rel = lerp(rel, pad + (dist - 22) * 0.04, w * 0.88);
            }
          }
          // Lighthouse spur pad above the coast ravine.
          if (side > 0) {
            const along = st.s - 0.605 * trackLength;
            const w = Math.exp(-((along / 38) ** 2)) *
              smoothstep(54, 36, dist) * smoothstep(16, 24, dist);
            if (w > 0.01) rel = lerp(rel, -2.5 + (dist - 34) * 0.03, w * 0.86);
          }
          const lateralJitter = (fracture - 0.5) *
            (0.35 + dist * 0.018) * smoothstep(9, 18, dist);
          const { x, z } = pointXZ(st, side, dist + lateralJitter);
          const strataPhase = ((rel / 2.9) % 1 + 1) % 1;
          const strataBand = 0.5 + 0.5 * Math.sin(
            rel * 1.08 + fbm2(st.s * 0.02, dist * 0.05, 2) * 4.6);
          const drip = Math.max(0,
            fbm2(st.s * 0.075 + side * 21, dist * 0.012, 2) - 0.60) * 1.7;
          const lichen = Math.max(0,
            fbm2(x * 0.045 - 8, z * 0.045 + 3, 2) - 0.62) * 1.5;
          const moss = clamp(
            smoothstep(18, 42, dist) * 0.45 + lichen * 0.35, 0, 0.72);
          let color = mixRgb(
            pal(PAL.strataDark, "cliff"), pal(PAL.strataLight, "cliff"),
            clamp(strataBand * 0.72 + fracture * 0.28, 0, 1));
          color = mixRgb(color, pal(PAL.rockOutcrop, "cliff"),
            clamp(Math.abs(role) * 0.42, 0, 0.42));
          color = mixRgb(color, pal(PAL.moss, "cliff"), moss * 0.48);
          color = mixRgb(color, pal(PAL.darkWet, "cliff"), clamp(drip, 0, 0.52));
          if (role < -0.2 && dist > 43) {
            // Valley floor register: forest and wet ground far below,
            // so depth reads by value as well as geometry.
            color = mixRgb(color, pal(PAL.groveDark, "cliff"),
              smoothstep(43, 82, dist) * 0.58);
          }
          const ao = clamp(
            0.62 + smoothstep(8, 30, dist) * 0.34 - drip * 0.16, 0.48, 1);
          return {
            x,
            y: st.y + rel + 0.10,
            z,
            c: scaleRgb(color, ao),
            u: st.s / 3.1,
            v: (dist + rel) / 3.1,
            g: [dist, clamp(0.38 + drip * 0.5 + moss * 0.25, 0, 1), ao,
              clamp(role * 0.8, -1, 1)] as const,
            sp: [0, moss * 0.55, strataPhase, 0] as const
          };
        });
      });
      set.cliff.addStrip(rows, side < 0);

      // Valley river ribbon at the ravine toe. It follows the drop
      // side only and sits far below the road, giving the eye a
      // bright water line to measure depth against.
      const riverRows: Vtx[][] = [];
      for (const st of stations) {
        const role = side * mountainPassCliffSide(st.frac);
        if (role > -0.55 || mountainPassWeight(st.frac) < 0.45) continue;
        const row: Vtx[] = [57, 63].map((dist) => {
          const { x, z } = pointXZ(st, side, dist);
          return {
            x,
            y: st.y - 56.5 + fbm2(st.s * 0.01, side * 3, 2) * 1.6,
            z,
            c: scaleRgb(pal(PAL.darkWet, "dark"), 2.05),
            u: st.s / 5.2,
            v: dist / 5.2,
            g: [dist, 1, 0.72, -0.6] as const,
            sp: [-0.8, 0.2, 0.3, 0] as const
          };
        });
        riverRows.push(row);
      }
      if (riverRows.length > 2) set.dark.addStrip(riverRows, side < 0);
    }

    // Talus, rockfall, ledge tufts, and selective retaining. Counts
    // scale with quality and merge into existing instanced meshes.
    const dressingStations = stationsIn(
      SECTORS.mountainPass.start + 0.012,
      SECTORS.mountainPass.end - 0.012, 5.2);
    for (const st of dressingStations) {
      const cliffSide = mountainPassCliffSide(st.frac) > 0 ? 1 : -1;
      const ravineSide = -cliffSide;
      const rockfall = Math.round((1 + rng() * 2.4) * q.density);
      for (let i = 0; i < rockfall; i++) {
        const dist = 8.8 + Math.pow(rng(), 1.4) * 3.4;
        const p = pointXZ(st, cliffSide, dist);
        const px = p.x + st.tx * (rng() - 0.5) * 4.6;
        const pz = p.z + st.tz * (rng() - 0.5) * 4.6;
        addRock(px, terrainHeight(px, pz) + 0.16, pz,
          0.24 + Math.pow(rng(), 1.5) * 1.05);
      }
      if (rng() < 0.72 * q.density) {
        const dist = 9.0 + rng() * 2.6;
        const p = pointXZ(st, ravineSide, dist);
        addRock(p.x, terrainHeight(p.x, p.z) + 0.12, p.z,
          0.20 + Math.pow(rng(), 1.6) * 0.72);
      }
      if (rng() < 0.58 * q.density) {
        const dist = 13 + rng() * 18;
        const p = pointXZ(st, cliffSide, dist);
        addTuft(p.x, terrainHeight(p.x, p.z) + 0.08, p.z,
          0.62 + rng() * 0.85);
      }
      if (rng() < 0.42 * q.density) {
        const dist = 14 + rng() * 22;
        const p = pointXZ(st, ravineSide, dist);
        addTuft(p.x, terrainHeight(p.x, p.z) + 0.08, p.z,
          0.55 + rng() * 0.8);
      }
      // Retaining only where the cliff toe needs holding, never one
      // continuous canal wall down the pass.
      const retainGate = fbm2(st.s * 0.018 + 31, cliffSide * 7.7, 2);
      if (retainGate > 0.62 && rng() < 0.8) {
        const p = pointXZ(st, cliffSide, 8.75);
        addBlock(p.x, st.y + 0.28, p.z,
          Math.atan2(st.tx, st.tz) + Math.PI / 2, 1.05);
      }
    }
  }

  // ---------------------------------------------------------------------
  // Instanced geometry: displaced icosahedron rocks, basalt blocks and
  // grass tufts (alpha cross cards when the slice grass map is supplied,
  // otherwise an original blade fan).
  // ---------------------------------------------------------------------

  const rockGeometry = (): THREE.BufferGeometry => {
    // Octahedron detail 1, 32 faces, displaced at two scales. The
    // old icosahedron detail 0 was 20 flat faces with one shade
    // step per vertex, which read as a low poly game rock at any
    // size. Detail 1 icosahedron would cost 80 faces times about
    // 1700 instances; the octahedron subdivision lands the same
    // silhouette breakup at 32.
    const geo = new THREE.OctahedronGeometry(0.62, 1);
    const pos = geo.attributes.position as THREE.BufferAttribute;
    const colors = new Float32Array(pos.count * 3);
    const v = new THREE.Vector3();
    for (let i = 0; i < pos.count; i++) {
      v.fromBufferAttribute(pos, i);
      // Displacement keyed on rounded position so duplicated polyhedron
      // vertices move together and faces stay welded. Two keys at
      // different rounding scales give a coarse shoulder and a
      // finer fracture step on the same rock.
      const key = hash2(Math.round(v.x * 14) * 3.1, Math.round(v.y * 14) * 7.7 + Math.round(v.z * 14));
      const fine = hash2(Math.round(v.x * 40) * 5.3 + 9.1, Math.round(v.y * 40) * 3.9 + Math.round(v.z * 40));
      const k = 0.74 + key * 0.42 + (fine - 0.5) * 0.16;
      v.multiplyScalar(k);
      v.y *= 0.72;
      // Slight lean baked into the shared geometry; instance
      // rotation and tilt decorrelate it across the scatter.
      v.x += v.y * 0.14;
      pos.setXYZ(i, v.x, v.y, v.z);
      const shade = 0.58 + key * 0.30 + fine * 0.16
        + clamp(v.y, -0.4, 0.5) * 0.20;
      const base = rockMat.textured ? [0.90, 0.87, 0.80] : hexRgb(0x8a7f6e);
      // Moss tint in the low fine pockets, warm dust on the crown.
      const moss = clamp((0.45 - fine) * 1.4, 0, 0.5)
        * clamp(0.25 - v.y, 0, 0.6);
      colors[i * 3] = base[0] * shade * (1 - moss * 0.35);
      colors[i * 3 + 1] = base[1] * shade * (1 + moss * 0.12);
      colors[i * 3 + 2] = base[2] * shade * (1 - moss * 0.30);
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
    // Segmented box with chamfered, jittered corners. A sharp
    // 12 triangle box with three shade steps was the retaining
    // block read: stacked crates, not cut stone. Corner pull in
    // and per vertex jitter break every silhouette edge, and the
    // shade now varies along the block instead of banding by
    // height alone.
    const geo = new THREE.BoxGeometry(1.7, 0.55, 0.78, 2, 1, 1);
    const pos = geo.attributes.position as THREE.BufferAttribute;
    const uv = geo.attributes.uv as THREE.BufferAttribute;
    const colors = new Float32Array(pos.count * 3);
    for (let i = 0; i < pos.count; i++) {
      let x = pos.getX(i);
      let y = pos.getY(i);
      let z = pos.getZ(i);
      const key = hash2(Math.round(x * 23) * 4.7 + Math.round(y * 23),
        Math.round(z * 23) * 6.1);
      const corner = clamp((Math.abs(x) / 0.85 - 0.55) * 2.2, 0, 1)
        * clamp((Math.abs(z) / 0.39 - 0.4) * 1.8, 0, 1);
      x -= Math.sign(x) * corner * 0.055;
      z -= Math.sign(z) * corner * 0.045;
      y -= corner * (y > 0 ? 0.05 : -0.02);
      x += (key - 0.5) * 0.028;
      y += (hash2(key * 91.7, x * 13.1) - 0.5) * 0.030;
      z += (hash2(z * 17.3, key * 57.9) - 0.5) * 0.028;
      pos.setXYZ(i, x, y, z);
      const shade = (y > 0.2 ? 0.94 : y < -0.2 ? 0.56 : 0.79)
        * (0.88 + key * 0.22)
        * (1 - corner * 0.10);
      const base = blockMat.textured ? [1, 0.99, 0.96] : hexRgb(0x6a655c);
      colors[i * 3] = base[0] * shade;
      colors[i * 3 + 1] = base[1] * shade;
      colors[i * 3 + 2] = base[2] * shade * (0.96 + key * 0.05);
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
        const a = push(-dx, 0, -dz, 0.78, 0, 0);
        const b = push(dx, 0, dz, 0.78, 1, 0);
        const c = push(-dx * 0.82, 1, -dz * 0.82, 0.98, 0, 1);
        const d = push(dx * 0.82, 1, dz * 0.82, 0.98, 1, 1);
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
    marginPushOuts: 0,
    visibleDraws: 0,
    visibleTriangles: 0,
    triangles: 0,
    instances: 0,
    drawCalls: 0,
    quality: qualityName,
    sectors: {}
  };

  const cullMeshes: Array<{
    mesh: THREE.Mesh; center: THREE.Vector3; radius: number;
    triangles: number; range: number;
  }> = [];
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
  // Per sector meshes: merged kinds drew only five calls but their
  // bounding spheres spanned the whole circuit, so frustum culling
  // submitted every sector triangle every frame. Sector meshes cost
  // a few extra draws and let the far sectors cull for real.
  for (const [sectorName, entry] of Object.entries(sectorGeometries)) {
    for (const kind of Object.keys(entry) as BuilderKind[]) {
      const geometry = entry[kind];
      if (!geometry) continue;
      geometry.computeBoundingSphere();
      const mesh = new THREE.Mesh(geometry, materials[kind].material);
      mesh.name = `GateTerrain:${sectorName}:${kind}`;
      mesh.receiveShadow = true;
      mesh.castShadow = false;
      mesh.renderOrder = renderOrder[kind];
      mesh.frustumCulled = true;
      group.add(mesh);
      stats.meshes += 1;
      if (geometry.boundingSphere) {
        cullMeshes.push({
          mesh, center: geometry.boundingSphere.center.clone(),
          radius: geometry.boundingSphere.radius,
          triangles: sectorGeometries[sectorName][kind]
            ? ((geometry.index ? geometry.index.count
              : (geometry.attributes.position as THREE.BufferAttribute).count) / 3)
            : 0,
          range: kind === "cliff" || kind === "basalt" ? 500 : 380
        });
      }
    }
  }

  const addInstanced = (
    name: string,
    geometry: THREE.BufferGeometry,
    material: THREE.Material,
    specs: InstanceSpec[],
    castShadow: boolean
  ): void => {
    if (specs.length === 0) return;
    // Placement margin: solid scatter (rocks, blocks, logs) may not
    // sit inside corridorHalf + 0.8 m. Push offenders straight out
    // along the nearest sample normal and count them.
    if (name.includes("rocks") || name.includes("blocks") || name.includes("logs")) {
      for (const spec of specs) {
        let best: TrackSample | null = null;
        let bestDist = Number.POSITIVE_INFINITY;
        for (let i = 0; i < TRACK_SAMPLES.length; i += 4) {
          const sample = TRACK_SAMPLES[i];
          const d = Math.hypot(spec.x - sample.x, spec.z - sample.z);
          if (d < bestDist) { bestDist = d; best = sample; }
        }
        if (!best) continue;
        const need = best.corridorHalf + 0.8 + Math.max(0.35, spec.scale * 0.7);
        if (bestDist < need && bestDist > 0.01) {
          const lateral = (spec.x - best.x) * best.nx + (spec.z - best.z) * best.nz;
          const side = lateral >= 0 ? 1 : -1;
          spec.x = best.x + best.nx * side * need;
          spec.z = best.z + best.nz * side * need;
          stats.marginPushOuts++;
        }
      }
    }
    // Spatial bins so one circuit-wide instanced mesh does not submit
    // every rock and tuft in every frame.
    const bins = new Map<string, InstanceSpec[]>();
    for (const spec of specs) {
      const key = `${Math.floor(spec.x / 120)},${Math.floor(spec.z / 120)}`;
      const bin = bins.get(key) ?? [];
      bin.push(spec);
      bins.set(key, bin);
    }
    if (bins.size > 1) {
      for (const bin of bins.values()) addInstanced(name, geometry, material, bin, castShadow);
      return;
    }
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
    if (mesh.boundingSphere) {
      const range = name.includes("grassTufts") || name.includes("litter")
        ? 150 : name.includes("logs") ? 210 : 300;
      cullMeshes.push({
        mesh, center: mesh.boundingSphere.center.clone(),
        radius: mesh.boundingSphere.radius,
        triangles: ((geometry.index ? geometry.index.count
          : (geometry.attributes.position as THREE.BufferAttribute).count) / 3)
          * specs.length,
        range
      });
    }
    const geoTris = (geometry.index ? geometry.index.count : geometry.attributes.position.count) / 3;
    stats.meshes += 1;
    stats.instances += specs.length;
    stats.triangles += geoTris * specs.length;
  };

  const logGeometry = (): THREE.BufferGeometry => {
    // Nine radial segments, tapered and bent below: the seven
    // segment straight tube read as a pipe, not a fallen trunk.
    const geo = new THREE.CylinderGeometry(0.15, 0.27, 3.4, 9, 2);
    geo.rotateZ(Math.PI / 2);
    const pos = geo.attributes.position as THREE.BufferAttribute;
    const colors = new Float32Array(pos.count * 3);
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i);
      // Gentle bend and radius wobble along the trunk, keyed on
      // position so duplicated seam vertices move together.
      const bend = Math.sin((x / 3.4 + 0.5) * Math.PI) * 0.10;
      const wobble = 1 + (valueNoise2(x * 2.1 + 4.0, pos.getZ(i) * 3.0) - 0.5) * 0.22;
      pos.setY(i, pos.getY(i) * wobble + bend);
      pos.setZ(i, pos.getZ(i) * wobble);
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
  const litterGeometry = (): THREE.BufferGeometry => {
    // Irregular domed fan, radius about 1 m before instance
    // scale. Rim vertices drop below the centre so the mat
    // feathers into the slope; vertex shade darkens the rim as
    // contact AO. Ten triangles per mat.
    const pos: number[] = [0, 0.07, 0];
    const col: number[] = [0.62, 0.60, 0.54];
    const uv: number[] = [0.5, 0.5];
    const idx: number[] = [];
    const rim = 10;
    const rimRng = mulberry(777);
    // Single fan, but centre to rim shade contrast is halved and
    // instances are elongated, so the mat edge feathers into the
    // slope register instead of reading as a stamped dot. A two
    // ring fan tripled litter triangles for no distance read.
    for (let i = 0; i < rim; i++) {
      const angle = (i / rim) * Math.PI * 2;
      const radius = 0.78 + rimRng() * 0.40;
      pos.push(Math.cos(angle) * radius, -0.06 + rimRng() * 0.04,
        Math.sin(angle) * radius);
      const shade = 0.70 + rimRng() * 0.12;
      col.push(shade, shade * 0.99, shade * 0.96);
      uv.push(0.5 + Math.cos(angle) * 0.5, 0.5 + Math.sin(angle) * 0.5);
    }
    for (let i = 0; i < rim; i++) {
      idx.push(0, 1 + ((i + 1) % rim), 1 + i);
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

  addInstanced("GateTerrain:logs", logGeometry(), logMat.material, logs, false);
  addInstanced("GateTerrain:rocks", rockGeometry(), rockMat.material, rocks, false);
  addInstanced("GateTerrain:blocks", blockGeometry(), blockMat.material, blocks, false);
  addInstanced("GateTerrain:grassTufts", tuftGeometry(), grassMat.material, tufts, false);
  addInstanced("GateTerrain:litter", litterGeometry(), litterMat.material, litter, false);

  stats.drawCalls = stats.meshes;
  stats.triangles = Math.round(stats.triangles);
  stats.visibleDraws = stats.meshes;
  stats.visibleTriangles = stats.triangles;
  group.userData.gateTerrainStats = stats;
  const update = (focus: { x: number; z: number }): void => {
    let draws = 0;
    let triangles = 0;
    for (const entry of cullMeshes) {
      const dist = Math.hypot(focus.x - entry.center.x,
        focus.z - entry.center.z) - entry.radius;
      const visible = dist < entry.range;
      entry.mesh.visible = visible;
      if (visible) { draws++; triangles += entry.triangles; }
    }
    stats.visibleDraws = draws;
    stats.visibleTriangles = Math.round(triangles);
  };
  return { group, stats, update };
}
