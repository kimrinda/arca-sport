// Original tire mark, mud spray, and body splatter systems for Arca Sport.
//
// Design notes:
//   Marks are pooled ribbon segments in one BufferGeometry. Each segment
//   is a quad from the previous contact patch position to the current
//   one, so a drift lays a continuous ribbon instead of stamped planes.
//   Per segment colour and alpha live in a vec4 attribute, age fade is
//   written back only for segments inside their fade window, and buffer
//   uploads use update ranges so a frame that spawns two segments does
//   not re-upload the whole pool.
//   Spray is one Points cloud with a shaped two tile sprite atlas
//   (irregular clod, soft dust puff) drawn on a canvas at startup.
//   Per particle size, alpha, shape, and rotation are attributes, so
//   clods and dust share one draw call with no square sprites.
//   Splatter is a slow body state: it climbs while loose material is
//   being thrown and only eases off over minutes on hard surfaces.
//   Every pool is preallocated at construction. update() performs no
//   allocation: no objects, arrays, closures, or string work per frame.
//
// Integration contract (parent owns main.ts, world.ts, carView.ts):
//
//   import {
//     TireEffectsSystem, createWheelSamples, fillWheelSamples,
//     SURFACE_GRAMMAR
//   } from "./render/tireEffects.js";
//
//   const tireFx = new TireEffectsSystem(scene, quality); // QualityName
//   const wheels = createWheelSamples();                  // once
//
//   // per frame, after carView.update(renderCar, ...):
//   fillWheelSamples(wheels, renderCar, selectedSpec);
//   tireFx.update(rawDt, renderCar, wheels, surfaceAt);
//   // surfaceAt: optional (x: number, z: number) => SurfaceKind.
//   // Omit it and every wheel uses renderCar.surface. Pass it when the
//   // caller can resolve surface per wheel (one wheel on grass, one on
//   // asphalt mid drift). Wheel order is front left, front right, rear
//   // left, rear right; fillWheelSamples fills side, front, driven,
//   // load, and width. A caller with real wheel world positions can
//   // write x, y, z into the same samples instead; y is the contact
//   // patch height, marks lift themselves a couple of centimetres.
//
//   // body splatter for carView, base values captured once by caller:
//   const splat = tireFx.splatterState; // mutated in place, do not store
//   tireFx.applySplatterToMaterial(paintMaterial, basePaintColor, 0.32);
//   lowerDecalMaterial.opacity = splat.decalOpacity;
//
//   // surface sound hook in audio.ts, fed from the same grammar:
//   audio.setSurfaceSound({
//     ...SURFACE_GRAMMAR[renderCar.surface].audio,
//     sprayIntensity: tireFx.stats.sprayIntensity
//   });
//
//   // on quality change: tireFx.setQuality(next); marks clear, splatter
//   // amount is preserved. On resize: tireFx.setViewport(hPx, fovDeg).
//   // Debug dataset, throttled by the caller: tireFx.writeDataset();
//   // Teardown: tireFx.dispose(); removes its group from the scene.
//
// Phase 3: this module is now the single authority for tire marks,
// loose spray, white tire smoke (4x4 flipbook, lit, pooled), and brake
// smoke. The old Effects smoke, skid planes, and loose dust in
// carView.ts overlap it. Parent integration MUST retire the carView
// smoke emitter (or call tireFx.setSmokeEnabled(false)) and the skid
// instanced mesh, or smoke and marks will double up. Exhaust flame and
// nitro jets live in render/exhaustFx.ts, not here.

import * as THREE from "three";
import type { QualityName } from "../sim/quality.js";
import { SKID_MARK_LIFT } from "../sim/surfaceHeight.js";
import type { SurfaceKind } from "../sim/track.js";

export type { SurfaceKind };

const clamp = (value: number, min: number, max: number): number =>
  Math.max(min, Math.min(max, value));
const clamp01 = (value: number): number => clamp(value, 0, 1);

// ---------------------------------------------------------------------
// Surface grammar: one table that mark, spray, splatter, and audio all
// read, so dirt behaves like dirt everywhere instead of each system
// inventing its own loose surface numbers.
// ---------------------------------------------------------------------

export interface SurfaceGrammar {
  kind: SurfaceKind;
  /** True for gravel, dirt, grass: material gets thrown, ruts form. */
  loose: boolean;
  grip: {
    /** Advisory mirror of the sim surface table. The sim owns physics;
     *  this exists so effects and audio can reason about the same grip
     *  ordering without importing sim internals. Keep in sync by hand. */
    mu: number;
    drag: number;
    stiffness: number;
  };
  mark: {
    /** Display space rgb, 0 to 1. Shader output is not tone mapped. */
    r: number; g: number; b: number;
    /** Peak alpha at full slip and full load. */
    opacity: number;
    /** Width multiplier on nominal tire width. Loose surfaces plow. */
    widthScale: number;
    /** Skid value where marks start on this surface. */
    minSkid: number;
    /** Rolling rut strength at speed with no slip. Zero on hard ground,
     *  so asphalt only marks when the tire is actually sliding. */
    rut: number;
    /** Seconds before a segment is fully faded and recycled. */
    lifetime: number;
  };
  spray: {
    r: number; g: number; b: number;
    /** Rolling spray particles per second per rear wheel at speed. */
    rollRate: number;
    /** Extra roostertail rate per rear wheel at full drift. */
    roosterRate: number;
    /** Launch jet rate per driven wheel at full wheelspin, low speed. */
    launchRate: number;
    /** Share of particles that are solid clods instead of dust. */
    clodShare: number;
    /** Launch speed multiplier for thrown material. */
    throwScale: number;
  };
  /** Splatter climb per second at full spray intensity. */
  splatterRate: number;
  audio: {
    /** Absolute squeal factor replacing the old loose heuristic when the
     *  hook is fed. Asphalt 1, loose surfaces near zero. */
    squeal: number;
    /** Multiplier on scrub level. */
    scrub: number;
    /** Road rumble multiplier against the asphalt base level. */
    rumble: number;
    /** Scrub band centre in Hz, 0 keeps the automatic staging. */
    scrubHz: number;
    /** Stone and clod patter amount, scaled by live spray intensity. */
    patter: number;
  };
}

export const SURFACE_GRAMMAR: Record<SurfaceKind, SurfaceGrammar> = {
  asphalt: {
    kind: "asphalt", loose: false,
    grip: { mu: 1.66, drag: 0.16, stiffness: 13.5 },
    mark: { r: 0.032, g: 0.036, b: 0.042, opacity: 0.8, widthScale: 1.02, minSkid: 0.1, rut: 0, lifetime: 48 },
    spray: { r: 0.42, g: 0.43, b: 0.45, rollRate: 0, roosterRate: 10, launchRate: 26, clodShare: 0.06, throwScale: 0.55 },
    splatterRate: 0,
    audio: { squeal: 1, scrub: 0.8, rumble: 1, scrubHz: 0, patter: 0 }
  },
  concrete: {
    kind: "concrete", loose: false,
    grip: { mu: 1.56, drag: 0.18, stiffness: 12.8 },
    mark: { r: 0.06, g: 0.063, b: 0.07, opacity: 0.72, widthScale: 1.02, minSkid: 0.12, rut: 0, lifetime: 40 },
    spray: { r: 0.5, g: 0.5, b: 0.48, rollRate: 0, roosterRate: 14, launchRate: 34, clodShare: 0.1, throwScale: 0.65 },
    splatterRate: 0.004,
    audio: { squeal: 0.88, scrub: 0.95, rumble: 1.55, scrubHz: 0, patter: 0.06 }
  },
  gravel: {
    kind: "gravel", loose: true,
    grip: { mu: 1.34, drag: 0.52, stiffness: 10.2 },
    mark: { r: 0.30, g: 0.26, b: 0.20, opacity: 0.5, widthScale: 1.18, minSkid: 0.08, rut: 0.34, lifetime: 18 },
    spray: { r: 0.56, g: 0.50, b: 0.41, rollRate: 34, roosterRate: 150, launchRate: 170, clodShare: 0.62, throwScale: 1.05 },
    splatterRate: 0.055,
    audio: { squeal: 0.16, scrub: 1.3, rumble: 3.4, scrubHz: 440, patter: 0.55 }
  },
  dirt: {
    kind: "dirt", loose: true,
    grip: { mu: 1.2, drag: 0.68, stiffness: 9.4 },
    mark: { r: 0.20, g: 0.135, b: 0.085, opacity: 0.66, widthScale: 1.26, minSkid: 0.06, rut: 0.48, lifetime: 22 },
    spray: { r: 0.47, g: 0.33, b: 0.20, rollRate: 40, roosterRate: 180, launchRate: 200, clodShare: 0.55, throwScale: 1.0 },
    splatterRate: 0.085,
    audio: { squeal: 0.11, scrub: 1.4, rumble: 3.0, scrubHz: 380, patter: 0.8 }
  },
  grass: {
    kind: "grass", loose: true,
    grip: { mu: 0.82, drag: 1.7, stiffness: 7.6 },
    mark: { r: 0.14, g: 0.19, b: 0.09, opacity: 0.58, widthScale: 1.22, minSkid: 0.05, rut: 0.42, lifetime: 16 },
    spray: { r: 0.36, g: 0.43, b: 0.22, rollRate: 30, roosterRate: 120, launchRate: 140, clodShare: 0.34, throwScale: 0.85 },
    splatterRate: 0.045,
    audio: { squeal: 0.07, scrub: 1.15, rumble: 2.4, scrubHz: 330, patter: 0.4 }
  }
};

export function surfaceGrammar(kind: SurfaceKind): SurfaceGrammar {
  return SURFACE_GRAMMAR[kind] ?? SURFACE_GRAMMAR.asphalt;
}

export function isLooseSurface(kind: SurfaceKind): boolean {
  return surfaceGrammar(kind).loose;
}

// ---------------------------------------------------------------------
// Shared input shapes. CarState satisfies TireCarStateLike structurally,
// so the parent passes renderCar directly with no adapter allocation.
// ---------------------------------------------------------------------

export interface TireCarStateLike {
  x: number; y: number; z: number;
  yaw: number;
  vx: number; vz: number;
  forwardSpeed: number;
  sideSpeed: number;
  slipAngle: number;
  /** 0 to 1 rear slip state from the sim. */
  skid: number;
  /** Fast feedback skid for marks and spray onset and release. */
  feedbackSkid: number;
  /** 0 to 1 driven wheel slip under power from the sim. */
  wheelSlip: number;
  surface: SurfaceKind;
  throttlePedal?: number;
  /** Per wheel brake disc heat 0 to 1, front left first. Optional. */
  brakeHeat?: readonly number[];
  /** Per car smoke density scale from the spec. Optional, default 1. */
  smokeScale?: number;
  brakePedal?: number;
  handbrakeLock?: number;
  loadTransfer?: number;
  frontDriveShare?: number;
  contact?: boolean;
}

export interface TireWheelSample {
  /** Contact patch world position. y is ground height at the patch. */
  x: number; y: number; z: number;
  /** Minus 1 left, plus 1 right. Drives outward spray direction. */
  side: number;
  front: boolean;
  driven: boolean;
  /** Per wheel slip 0 to 1 when the caller knows it. Minus 1 means
   *  derive from car skid, wheelSlip, and axle. */
  slip: number;
  /** Normalised load, 1 is the static average wheel. */
  load: number;
  /** Tire width in metres. */
  width: number;
}

export type SurfaceAtCallback = (x: number, z: number) => SurfaceKind;

export interface TireSpecLike {
  frontAxle: number;
  rearAxle: number;
  trackWidth: number;
  frontWeight?: number;
  driveFrontShare?: number;
}

export function createWheelSamples(): TireWheelSample[] {
  const out: TireWheelSample[] = [];
  for (let i = 0; i < 4; i++) {
    out.push({
      x: 0, y: 0, z: 0,
      side: i % 2 === 0 ? -1 : 1,
      front: i < 2,
      driven: i >= 2,
      slip: -1,
      load: 1,
      width: i < 2 ? 0.29 : 0.335
    });
  }
  return out;
}

/** Fill preallocated samples from car pose and spec geometry. Forward is
 *  (cos yaw, sin yaw) and right is (-sin yaw, cos yaw), matching the sim
 *  and carView conventions. No allocation. */
export function fillWheelSamples(
  out: TireWheelSample[],
  state: TireCarStateLike,
  spec: TireSpecLike
): TireWheelSample[] {
  const fx = Math.cos(state.yaw);
  const fz = Math.sin(state.yaw);
  const rx = -fz;
  const rz = fx;
  const halfTrack = spec.trackWidth * 0.5;
  const frontWeight = spec.frontWeight ?? 0.52;
  const transfer = state.loadTransfer ?? 0;
  // loadTransfer positive means load moved rearward under acceleration,
  // matching the sim front load share computation.
  const frontShare = clamp(frontWeight - transfer, 0.28, 0.7);
  const frontDriven = (state.frontDriveShare ?? spec.driveFrontShare ?? 0) > 0.03;
  for (let i = 0; i < 4 && i < out.length; i++) {
    const wheel = out[i];
    const lx = wheel.front ? spec.frontAxle : -spec.rearAxle;
    const lz = wheel.side * halfTrack;
    wheel.x = state.x + fx * lx + rx * lz;
    wheel.y = state.y;
    wheel.z = state.z + fz * lx + rz * lz;
    wheel.load = (wheel.front ? frontShare : 1 - frontShare) * 2;
    wheel.driven = wheel.front ? frontDriven : true;
    wheel.slip = -1;
  }
  return out;
}

// Per wheel slip derivation shared by marks and spray. Rear wheels carry
// the drift, front wheels only mark and throw hard at deep skid, driven
// wheels add wheelspin, locked wheels under handbrake or hard braking
// scrub even at modest slip angle.
function wheelSlipAmount(state: TireCarStateLike, wheel: TireWheelSample): number {
  if (wheel.slip >= 0) return clamp01(wheel.slip);
  let slip = wheel.front ? state.feedbackSkid * 0.7 : state.feedbackSkid;
  if (wheel.driven) slip = Math.max(slip, state.wheelSlip * (wheel.front ? 0.7 : 1));
  const lock = state.handbrakeLock ?? 0;
  if (!wheel.front && lock > 0) slip = Math.max(slip, lock * 0.85);
  const brake = state.brakePedal ?? 0;
  if (brake > 0.72 && Math.abs(state.forwardSpeed) > 14) {
    slip = Math.max(slip, (brake - 0.72) * 1.6);
  }
  return clamp01(slip);
}

interface QualityBudget {
  markSegments: number;
  sprayParticles: number;
  smokeParticles: number;
  /** Metres of travel between ribbon joints. Smaller is smoother and
   *  burns the pool faster, so low tiers space joints wider. */
  markSpacing: number;
  sprayScale: number;
}

const BUDGETS: Record<QualityName, QualityBudget> = {
  low: { markSegments: 900, sprayParticles: 500, smokeParticles: 120, markSpacing: 0.8, sprayScale: 0.45 },
  medium: { markSegments: 1900, sprayParticles: 900, smokeParticles: 200, markSpacing: 0.58, sprayScale: 0.75 },
  high: { markSegments: 3300, sprayParticles: 1050, smokeParticles: 320, markSpacing: 0.44, sprayScale: 0.82 },
  ultra: { markSegments: 4800, sprayParticles: 1500, smokeParticles: 450, markSpacing: 0.38, sprayScale: 1.05 }
};

function budgetFor(quality: QualityName | { name: QualityName }): QualityBudget {
  const name = typeof quality === "string" ? quality : quality.name;
  return BUDGETS[name] ?? BUDGETS.high;
}

/** Pool budgets per quality tier, exported for perf tests and HUD.
 *  Smoke is one instanced flipbook draw: 120 low, 200 medium,
 *  320 high, 450 ultra. Marks and spray are one draw each. */
export function tireEffectsBudget(
  quality: QualityName | { name: QualityName }
): Readonly<QualityBudget> {
  return budgetFor(quality);
}

/** Drift amount 0 to 1 driving smoke emission. Rear slip past
 *  about 0.14 rad, handbrake lock, or driven wheelspin all count;
 *  clean rolling returns near zero so cruising lays no smoke. */
export function smokeDriftAmount(state: TireCarStateLike): number {
  const speed = Math.hypot(state.forwardSpeed, state.sideSpeed);
  const slipDeg = Math.abs(state.slipAngle) * 57.2958;
  return clamp(
    Math.max(
      (state.feedbackSkid - 0.08) / 0.92,
      clamp((slipDeg - 4) / 22, 0, 1) * clamp(speed / 14, 0, 1),
      state.wheelSlip * clamp(1 - speed / 30, 0.25, 1),
      (state.handbrakeLock ?? 0) * clamp(speed / 12, 0, 1)
    ),
    0, 1
  );
}

/** Flipbook frame 0 to 15 for a smoke particle at age01 of its life.
 *  Seed offsets the start frame so a wall of puffs never pulses in
 *  sync. Pure, exported for tests. */
export function smokeFlipbookFrame(age01: number, seed: number): number {
  const t = clamp01(age01);
  const start = Math.floor(Math.abs(seed) * 4) % 4;
  return Math.min(15, start + Math.floor(t * (16 - start)));
}

/** Smoke puff scale in metres: 0.35 at birth billowing to 2.8. */
export function smokeScaleAt(age01: number, peak = 2.8): number {
  const t = clamp01(age01);
  return 0.35 + (peak - 0.35) * (1 - Math.pow(1 - t, 2.2));
}

/** Soft smoke alpha envelope: fast in, long out, never a hard pop. */
export function smokeAlphaAt(age01: number, peak: number): number {
  const t = clamp01(age01);
  return peak * Math.pow(Math.sin(Math.PI * Math.min(1, t * 1.12)), 0.7) * (1 - t * 0.55);
}

/** One heat step for a tire: builds under slip and load, cools with
 *  airflow and time. Sustained full drift reaches about 0.85 in 1 s. */
export function skidHeatStep(heat: number, slip: number, load: number, dt: number): number {
  const build = clamp01(slip) * clamp(load, 0.4, 1.6) * 1.55;
  const cool = 0.5 + heat * 0.85;
  return clamp01(heat + (build - cool * heat) * clamp(dt, 0, 0.1));
}

/** Heat mapped mark colour and scales, written into out as
 *  [r, g, b, alphaScale, widthScale]. Cold scrub is light grey and
 *  narrow, hot rubber is the dark grammar colour, wide and opaque.
 *  Loose surfaces keep their surface tint at every heat. */
export function heatMappedMarkInto(
  out: Float64Array | number[],
  grammar: SurfaceGrammar,
  heat: number
): void {
  const h = clamp01(heat);
  const coldR = grammar.loose ? grammar.mark.r * 1.7 + 0.05 : 0.17;
  const coldG = grammar.loose ? grammar.mark.g * 1.7 + 0.045 : 0.17;
  const coldB = grammar.loose ? grammar.mark.b * 1.7 + 0.04 : 0.175;
  const mix = Math.pow(h, 0.75);
  out[0] = coldR + (grammar.mark.r - coldR) * mix;
  out[1] = coldG + (grammar.mark.g - coldG) * mix;
  out[2] = coldB + (grammar.mark.b - coldB) * mix;
  out[3] = 0.42 + 0.58 * h;
  out[4] = 0.82 + 0.34 * h;
}

/** Optional per frame hooks. heightAt resolves true road height at a
 *  world x, z (sampleRoadHeight when surfaceHeight lands, otherwise a
 *  heightOnTrack wrapper). Marks sit at heightAt plus 0.008 m. */
export interface TireEffectsOptions {
  heightAt?: (x: number, z: number) => number;
}

export interface TireEffectsStats {
  markSegments: number;
  markCapacity: number;
  sprayParticles: number;
  sprayCapacity: number;
  smokeParticles: number;
  smokeCapacity: number;
  splatter: number;
  /** Smoothed 0 to 1 thrown material intensity, for audio patter. */
  sprayIntensity: number;
  surface: SurfaceKind;
  /** 3 while alive: mark mesh, spray points, smoke points. 2 if smoke off. */
  drawCalls: number;
}

// ---------------------------------------------------------------------
// Tire marks: pooled ribbon segments, one draw call.
// ---------------------------------------------------------------------

const MARK_VERTEX = [
  "attribute vec4 aColor;",
  "varying vec4 vColor;",
  "varying vec2 vUv;",
  "void main() {",
  "  vColor = aColor;",
  "  vUv = uv;",
  "  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);",
  "}"
].join("\n");

const MARK_FRAGMENT = [
  "varying vec4 vColor;",
  "varying vec2 vUv;",
  "void main() {",
  "  float across = abs(vUv.y * 2.0 - 1.0);",
  // Feathered deposit edge: darkest rubber in the middle of the
  // contact patch, tearing out to nothing at the shoulders.
  "  float edge = smoothstep(1.0, 0.55, across);",
  "  float deposit = 0.72 + 0.28 * smoothstep(0.85, 0.15, across);",
  "  float groove = 0.86 + 0.14 * sin(across * 18.85);",
  "  float tread = 0.93 + 0.07 * sin(vUv.x * 47.12 + across * 3.0);",
  "  float a = vColor.a * edge * deposit * groove * tread;",
  "  if (a < 0.004) discard;",
  // Slight warm sheen in the fresh centre reads as hot rubber
  // against cool asphalt without turning the mark glossy.
  "  vec3 col = vColor.rgb * (0.82 + 0.18 * across);",
  "  col += vec3(0.018, 0.012, 0.006) * smoothstep(0.5, 0.0, across) * vColor.a;",
  "  gl_FragColor = vec4(col, a);",
  "}"
].join("\n");

export class TireMarkSystem {
  readonly group = new THREE.Group();
  readonly capacity: number;
  /** Live segment count, maintained incrementally. */
  activeSegments = 0;

  private readonly scene: THREE.Object3D | null;
  private readonly spacing: number;
  private readonly mesh: THREE.Mesh;
  private readonly geometry: THREE.BufferGeometry;
  private readonly material: THREE.ShaderMaterial;
  private readonly positions: Float32Array;
  private readonly colors: Float32Array;
  private readonly posAttr: THREE.BufferAttribute;
  private readonly colorAttr: THREE.BufferAttribute;
  private readonly age: Float32Array;
  private readonly life: Float32Array;
  private readonly baseAlpha: Float32Array;
  private cursor = 0;
  private disposed = false;

  // Previous contact patch per wheel slot, plus whether the ribbon is
  // currently continuous. Four slots cover the sample contract; extra
  // samples beyond four are ignored by design.
  private readonly prevX = new Float64Array(4);
  private readonly prevY = new Float64Array(4);
  private readonly prevZ = new Float64Array(4);
  private readonly ribbonLive = new Uint8Array(4);
  private readonly ribbonGrace = new Float32Array(4);
  // Previous joint side vector per wheel. Reusing it as the next
  // segment start edge makes the ribbon a truly connected strip with
  // no wedge gaps on turn in, instead of independent quads.
  private readonly prevSideX = new Float64Array(4);
  private readonly prevSideZ = new Float64Array(4);
  /** Per wheel tire heat 0 to 1, drives mark colour, width, alpha. */
  readonly heat = new Float32Array(4);
  private readonly markScratch = new Float64Array(5);

  constructor(scene: THREE.Object3D | null, quality: QualityName | { name: QualityName }) {
    const budget = budgetFor(quality);
    this.capacity = budget.markSegments;
    this.spacing = budget.markSpacing;
    this.scene = scene;
    const cap = this.capacity;
    this.positions = new Float32Array(cap * 4 * 3);
    this.colors = new Float32Array(cap * 4 * 4);
    const uvs = new Float32Array(cap * 4 * 2);
    const index = new Uint32Array(cap * 6);
    for (let i = 0; i < cap; i++) {
      const v = i * 4;
      // uv.x along travel, uv.y across the tire.
      uvs.set([0, 0, 0, 1, 1, 0, 1, 1], v * 2);
      index.set([v, v + 1, v + 2, v + 1, v + 3, v + 2], i * 6);
      for (let k = 0; k < 4; k++) this.positions[(v + k) * 3 + 1] = -999;
    }
    this.age = new Float32Array(cap).fill(1e9);
    this.life = new Float32Array(cap).fill(1);
    this.baseAlpha = new Float32Array(cap);
    this.geometry = new THREE.BufferGeometry();
    this.posAttr = new THREE.BufferAttribute(this.positions, 3);
    this.posAttr.setUsage(THREE.DynamicDrawUsage);
    this.colorAttr = new THREE.BufferAttribute(this.colors, 4);
    this.colorAttr.setUsage(THREE.DynamicDrawUsage);
    this.geometry.setAttribute("position", this.posAttr);
    this.geometry.setAttribute("aColor", this.colorAttr);
    this.geometry.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
    this.geometry.setIndex(new THREE.BufferAttribute(index, 1));
    this.geometry.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 1e6);
    this.material = new THREE.ShaderMaterial({
      vertexShader: MARK_VERTEX,
      fragmentShader: MARK_FRAGMENT,
      transparent: true,
      depthWrite: false,
      depthTest: true,
      side: THREE.DoubleSide,
      polygonOffset: true,
      polygonOffsetFactor: -2,
      polygonOffsetUnits: -2
    });
    this.mesh = new THREE.Mesh(this.geometry, this.material);
    this.mesh.frustumCulled = false;
    // Above the blob shadow at renderOrder 2, below spray and smoke.
    this.mesh.renderOrder = 3;
    this.group.add(this.mesh);
    if (scene) scene.add(this.group);
  }

  clear(): void {
    this.age.fill(1e9);
    this.baseAlpha.fill(0);
    this.colors.fill(0);
    this.ribbonLive.fill(0);
    this.ribbonGrace.fill(0);
    this.heat.fill(0);
    this.activeSegments = 0;
    this.colorAttr.needsUpdate = true;
  }

  update(
    dt: number,
    state: TireCarStateLike,
    wheels: TireWheelSample[],
    surfaceAt?: SurfaceAtCallback,
    options?: TireEffectsOptions
  ): void {
    if (this.disposed) return;
    const step = clamp(dt, 0, 0.1);
    this.ageSegments(step);
    const heightAt = options?.heightAt;
    const speed = Math.hypot(state.forwardSpeed, state.sideSpeed);
    const count = Math.min(4, wheels.length);
    for (let w = 0; w < count; w++) {
      const wheel = wheels[w];
      const kind = surfaceAt ? surfaceAt(wheel.x, wheel.z) : state.surface;
      const grammar = surfaceGrammar(kind);
      const slip = wheelSlipAmount(state, wheel);
      this.heat[w] = skidHeatStep(this.heat[w], slip, wheel.load, step);
      const groundY = heightAt ? heightAt(wheel.x, wheel.z) : wheel.y;
      const slipTerm = clamp01((slip - grammar.mark.minSkid) / Math.max(0.05, 1 - grammar.mark.minSkid));
      const rutTerm = grammar.mark.rut * clamp01((speed - 3.5) / 14);
      // Launch wheelspin, handbrake lock, and hard braking lay rubber
      // even at walking speed, so a burnout or donut leaves the same
      // dark pair a drift does. Rolling slowly with no slip does not.
      const spinTerm = wheel.driven
        ? clamp01((state.wheelSlip - 0.14) / 0.86) * clamp01(speed / 3 + 0.35)
        : 0;
      const lockTerm = !wheel.front
        ? clamp01((state.handbrakeLock ?? 0) - 0.25) * clamp01(speed / 6)
        : clamp01(((state.brakePedal ?? 0) - 0.78) * 2.4) * clamp01(speed / 18);
      const intensity = Math.max(slipTerm, rutTerm, spinTerm, lockTerm);
      if (intensity <= 0.02 || speed < 0.45) {
        // Brief intensity dips mid drift keep the ribbon connected
        // for a beat instead of stamping a gap in the mark.
        this.ribbonGrace[w] -= step;
        if (this.ribbonGrace[w] <= 0) this.ribbonLive[w] = 0;
        continue;
      }
      this.ribbonGrace[w] = 0.22;
      if (!this.ribbonLive[w]) {
        this.prevX[w] = wheel.x;
        this.prevY[w] = groundY;
        this.prevZ[w] = wheel.z;
        this.prevSideX[w] = 0;
        this.prevSideZ[w] = 0;
        this.ribbonLive[w] = 1;
        continue;
      }
      const dx = wheel.x - this.prevX[w];
      const dz = wheel.z - this.prevZ[w];
      const dist = Math.hypot(dx, dz);
      if (dist > 4) {
        // Teleport, reset, or replay jump: restart the ribbon here
        // instead of painting a stripe across the island.
        this.prevX[w] = wheel.x;
        this.prevY[w] = groundY;
        this.prevZ[w] = wheel.z;
        this.prevSideX[w] = 0;
        this.prevSideZ[w] = 0;
        continue;
      }
      if (dist < this.spacing) continue;
      const loadTerm = clamp(0.58 + wheel.load * 0.44, 0.52, 1.28);
      heatMappedMarkInto(this.markScratch, grammar, this.heat[w]);
      const alpha = Math.min(0.92,
        grammar.mark.opacity * Math.pow(intensity, 0.72) * loadTerm *
        this.markScratch[3]);
      const width = wheel.width * grammar.mark.widthScale *
        (0.9 + wheel.load * 0.14) * (1 + slipTerm * 0.14) *
        this.markScratch[4];
      const sideX = -(dz / dist) * width * 0.5;
      const sideZ = (dx / dist) * width * 0.5;
      const startSideX = this.prevSideX[w] !== 0 || this.prevSideZ[w] !== 0
        ? this.prevSideX[w] : sideX;
      const startSideZ = this.prevSideX[w] !== 0 || this.prevSideZ[w] !== 0
        ? this.prevSideZ[w] : sideZ;
      // Sample height at every ribbon vertex, not only the wheel
      // centre. On a banked road the uphill edge sits up to about
      // 17 mm above centre height, more than the 8 mm decal lift,
      // so centre height alone sinks that edge under the asphalt.
      const y00 = heightAt
        ? heightAt(this.prevX[w] - startSideX, this.prevZ[w] - startSideZ)
        : this.prevY[w];
      const y01 = heightAt
        ? heightAt(this.prevX[w] + startSideX, this.prevZ[w] + startSideZ)
        : this.prevY[w];
      const y10 = heightAt
        ? heightAt(wheel.x - sideX, wheel.z - sideZ) : groundY;
      const y11 = heightAt
        ? heightAt(wheel.x + sideX, wheel.z + sideZ) : groundY;
      this.emitSegment(
        this.prevX[w], this.prevZ[w],
        wheel.x, wheel.z,
        y00, y01, y10, y11,
        startSideX, startSideZ, sideX, sideZ, alpha,
        this.markScratch[0], this.markScratch[1], this.markScratch[2],
        grammar
      );
      this.prevX[w] = wheel.x;
      this.prevY[w] = groundY;
      this.prevZ[w] = wheel.z;
      this.prevSideX[w] = sideX;
      this.prevSideZ[w] = sideZ;
    }
  }

  private emitSegment(
    x0: number, z0: number,
    x1: number, z1: number,
    y00: number, y01: number, y10: number, y11: number,
    startSideX: number, startSideZ: number,
    endSideX: number, endSideZ: number,
    alpha: number, r: number, g: number, b: number,
    grammar: SurfaceGrammar
  ): void {
    const i = this.cursor;
    this.cursor = (this.cursor + 1) % this.capacity;
    if (this.age[i] >= this.life[i]) this.activeSegments++;
    this.age[i] = 0;
    this.life[i] = grammar.mark.lifetime;
    this.baseAlpha[i] = alpha;
    // Road height plus 0.008 m, polygonOffset minus 2 against the
    // road. The sub millimetre cycle only separates overlapping
    // joints from each other. Start edge reuses the previous joint
    // side vector, so the strip is connected with zero wedge gaps.
    const lift = SKID_MARK_LIFT + (i % 4) * 0.0006;
    const v = i * 4;
    const p = this.positions;
    p[v * 3] = x0 - startSideX;     p[v * 3 + 1] = y00 + lift; p[v * 3 + 2] = z0 - startSideZ;
    p[v * 3 + 3] = x0 + startSideX; p[v * 3 + 4] = y01 + lift; p[v * 3 + 5] = z0 + startSideZ;
    p[v * 3 + 6] = x1 - endSideX;   p[v * 3 + 7] = y10 + lift; p[v * 3 + 8] = z1 - endSideZ;
    p[v * 3 + 9] = x1 + endSideX;   p[v * 3 + 10] = y11 + lift; p[v * 3 + 11] = z1 + endSideZ;
    const c = this.colors;
    for (let k = 0; k < 4; k++) {
      const o = (v + k) * 4;
      c[o] = r;
      c[o + 1] = g;
      c[o + 2] = b;
      c[o + 3] = alpha;
    }
    this.posAttr.addUpdateRange(v * 3, 12);
    this.posAttr.needsUpdate = true;
    this.colorAttr.addUpdateRange(v * 4, 16);
    this.colorAttr.needsUpdate = true;
  }

  private ageSegments(dt: number): void {
    if (dt <= 0 || this.activeSegments <= 0) return;
    let touched = 0;
    for (let i = 0; i < this.capacity; i++) {
      const age = this.age[i];
      if (age >= this.life[i]) continue;
      const next = age + dt;
      this.age[i] = next;
      const fadeStart = this.life[i] * 0.8;
      if (next < fadeStart) continue;
      const fade = clamp01(1 - (next - fadeStart) / (this.life[i] - fadeStart));
      const alpha = this.baseAlpha[i] * fade * fade;
      const v = i * 4;
      for (let k = 0; k < 4; k++) this.colors[(v + k) * 4 + 3] = alpha;
      // Cap update ranges: thousands of fading segments each
      // adding a range costs more than one full buffer upload.
      if (touched < 32) this.colorAttr.addUpdateRange(v * 4 + 3, 13);
      touched++;
      if (next >= this.life[i]) {
        this.activeSegments = Math.max(0, this.activeSegments - 1);
      }
    }
    if (touched > 32) this.colorAttr.clearUpdateRanges();
    if (touched > 0) this.colorAttr.needsUpdate = true;
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    if (this.scene) this.scene.remove(this.group);
    this.geometry.dispose();
    this.material.dispose();
  }
}

// ---------------------------------------------------------------------
// Mud spray: pooled shaped sprites, one draw call.
// ---------------------------------------------------------------------

// Two tile atlas: tile 0 irregular clod with hard shading, tile 1 soft
// dust puff. Drawn once on a canvas; a procedural DataTexture fallback
// covers non DOM hosts so tests and tooling can construct the system.
function makeSprayTexture(): THREE.Texture {
  const width = 256;
  const height = 128;
  // Deterministic blob layout, shared by both paths. Each blob is
  // tile local centre, radius, and strength.
  const blobs: Array<[number, number, number, number, number]> = [];
  let seed = 1234567;
  const rand = (): number => {
    seed = (seed * 1103515245 + 12345) & 0x7fffffff;
    return seed / 0x7fffffff;
  };
  for (let i = 0; i < 26; i++) {
    const angle = rand() * Math.PI * 2;
    const dist = Math.pow(rand(), 0.6) * 0.30;
    blobs.push([0, 0.5 + Math.cos(angle) * dist, 0.5 + Math.sin(angle) * dist,
      0.10 + rand() * 0.17, 0.75 + rand() * 0.25]);
  }
  for (let i = 0; i < 18; i++) {
    const angle = rand() * Math.PI * 2;
    const dist = Math.pow(rand(), 0.7) * 0.26;
    blobs.push([1, 0.5 + Math.cos(angle) * dist, 0.5 + Math.sin(angle) * dist,
      0.16 + rand() * 0.22, 0.35 + rand() * 0.4]);
  }

  if (typeof document !== "undefined") {
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d");
    if (ctx) {
      for (const [tile, cx, cy, radius, strength] of blobs) {
        const px = (tile + cx) * height;
        const py = cy * height;
        const pr = radius * height;
        const grad = ctx.createRadialGradient(px, py, 0, px, py, pr);
        if (tile === 0) {
          grad.addColorStop(0, "rgba(255,250,240," + strength.toFixed(3) + ")");
          grad.addColorStop(0.62, "rgba(214,198,178," + (strength * 0.92).toFixed(3) + ")");
          grad.addColorStop(0.86, "rgba(150,132,112," + (strength * 0.55).toFixed(3) + ")");
          grad.addColorStop(1, "rgba(120,104,88,0)");
        } else {
          grad.addColorStop(0, "rgba(255,252,246," + strength.toFixed(3) + ")");
          grad.addColorStop(0.55, "rgba(238,230,218," + (strength * 0.55).toFixed(3) + ")");
          grad.addColorStop(1, "rgba(230,222,208,0)");
        }
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(px, py, pr, 0, Math.PI * 2);
        ctx.fill();
      }
      const texture = new THREE.CanvasTexture(canvas);
      texture.colorSpace = THREE.SRGBColorSpace;
      texture.flipY = false;
      texture.minFilter = THREE.LinearMipmapLinearFilter;
      texture.magFilter = THREE.LinearFilter;
      return texture;
    }
  }

  const data = new Uint8Array(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const tile = x < height ? 0 : 1;
      const u = (x % height) / height;
      const v = y / height;
      let alpha = 0;
      let shade = 0;
      for (const [bt, cx, cy, radius, strength] of blobs) {
        if (bt !== tile) continue;
        const d = Math.hypot(u - cx, v - cy) / radius;
        if (d >= 1) continue;
        const fall = tile === 0
          ? clamp01((1 - d) * 2.6) * strength
          : (1 - d) * (1 - d) * strength;
        alpha = Math.max(alpha, fall);
        shade = Math.max(shade, fall);
      }
      const o = (y * width + x) * 4;
      const base = tile === 0 ? 235 - shade * 60 : 246;
      data[o] = base;
      data[o + 1] = base - 8;
      data[o + 2] = base - 20;
      data[o + 3] = Math.round(clamp01(alpha) * 255);
    }
  }
  const texture = new THREE.DataTexture(data, width, height);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.flipY = false;
  texture.minFilter = THREE.LinearFilter;
  texture.magFilter = THREE.LinearFilter;
  texture.needsUpdate = true;
  return texture;
}

const SPRAY_VERTEX = [
  "attribute vec4 aColor;",
  "attribute float aSize;",
  "attribute float aShape;",
  "attribute float aRot;",
  "uniform float uPixelScale;",
  "uniform float uMaxPointSize;",
  "varying vec4 vColor;",
  "varying float vShape;",
  "varying float vRot;",
  "void main() {",
  "  vColor = aColor;",
  "  vShape = aShape;",
  "  vRot = aRot;",
  "  vec4 mv = modelViewMatrix * vec4(position, 1.0);",
  "  float size = aSize * uPixelScale / max(0.6, -mv.z);",
  "  gl_PointSize = clamp(size, 0.0, uMaxPointSize);",
  "  gl_Position = projectionMatrix * mv;",
  "}"
].join("\n");

const SPRAY_FRAGMENT = [
  "uniform sampler2D uMap;",
  "varying vec4 vColor;",
  "varying float vShape;",
  "varying float vRot;",
  "void main() {",
  "  vec2 pc = gl_PointCoord - vec2(0.5);",
  "  float c = cos(vRot);",
  "  float s = sin(vRot);",
  "  vec2 rotated = vec2(pc.x * c - pc.y * s, pc.x * s + pc.y * c) + vec2(0.5);",
  "  if (rotated.x < 0.0 || rotated.x > 1.0 || rotated.y < 0.0 || rotated.y > 1.0) discard;",
  "  vec2 uv = vec2((rotated.x + vShape) * 0.5, rotated.y);",
  "  vec4 tex = texture2D(uMap, uv);",
  "  float a = tex.a * vColor.a;",
  "  if (a < 0.004) discard;",
  "  gl_FragColor = vec4(vColor.rgb * tex.rgb, a);",
  "}"
].join("\n");

export class MudSpraySystem {
  readonly group = new THREE.Group();
  readonly capacity: number;
  activeParticles = 0;
  /** Smoothed emission intensity 0 to 1 for audio and splatter. */
  intensity = 0;

  private readonly scene: THREE.Object3D | null;
  private readonly sprayScale: number;
  private readonly points: THREE.Points;
  private readonly geometry: THREE.BufferGeometry;
  private readonly material: THREE.ShaderMaterial;
  private readonly texture: THREE.Texture;
  private readonly positions: Float32Array;
  private readonly velocities: Float32Array;
  private readonly colors: Float32Array;
  private readonly sizes: Float32Array;
  private readonly shapes: Float32Array;
  private readonly rotations: Float32Array;
  private readonly rotVel: Float32Array;
  private readonly growth: Float32Array;
  private readonly baseAlpha: Float32Array;
  private readonly drag: Float32Array;
  private readonly gravity: Float32Array;
  private readonly groundY: Float32Array;
  private readonly life: Float32Array;
  private readonly maxLife: Float32Array;
  private readonly posAttr: THREE.BufferAttribute;
  private readonly colorAttr: THREE.BufferAttribute;
  private readonly sizeAttr: THREE.BufferAttribute;
  private readonly rotAttr: THREE.BufferAttribute;
  private readonly emitAcc = new Float64Array(4);
  private cursor = 0;
  private disposed = false;
  private wasAlive = false;

  constructor(scene: THREE.Object3D | null, quality: QualityName | { name: QualityName }) {
    const budget = budgetFor(quality);
    this.capacity = budget.sprayParticles;
    this.sprayScale = budget.sprayScale;
    this.scene = scene;
    const cap = this.capacity;
    this.positions = new Float32Array(cap * 3);
    this.velocities = new Float32Array(cap * 3);
    this.colors = new Float32Array(cap * 4);
    this.sizes = new Float32Array(cap);
    this.shapes = new Float32Array(cap);
    this.rotations = new Float32Array(cap);
    this.rotVel = new Float32Array(cap);
    this.growth = new Float32Array(cap);
    this.baseAlpha = new Float32Array(cap);
    this.drag = new Float32Array(cap);
    this.gravity = new Float32Array(cap);
    this.groundY = new Float32Array(cap);
    this.life = new Float32Array(cap);
    this.maxLife = new Float32Array(cap).fill(1);
    for (let i = 0; i < cap; i++) this.positions[i * 3 + 1] = -999;
    this.geometry = new THREE.BufferGeometry();
    this.posAttr = new THREE.BufferAttribute(this.positions, 3);
    this.posAttr.setUsage(THREE.DynamicDrawUsage);
    this.colorAttr = new THREE.BufferAttribute(this.colors, 4);
    this.colorAttr.setUsage(THREE.DynamicDrawUsage);
    this.sizeAttr = new THREE.BufferAttribute(this.sizes, 1);
    this.sizeAttr.setUsage(THREE.DynamicDrawUsage);
    this.rotAttr = new THREE.BufferAttribute(this.rotations, 1);
    this.rotAttr.setUsage(THREE.DynamicDrawUsage);
    const shapeAttr = new THREE.BufferAttribute(this.shapes, 1);
    shapeAttr.setUsage(THREE.DynamicDrawUsage);
    this.geometry.setAttribute("position", this.posAttr);
    this.geometry.setAttribute("aColor", this.colorAttr);
    this.geometry.setAttribute("aSize", this.sizeAttr);
    this.geometry.setAttribute("aShape", shapeAttr);
    this.geometry.setAttribute("aRot", this.rotAttr);
    this.geometry.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 1e6);
    this.texture = makeSprayTexture();
    this.material = new THREE.ShaderMaterial({
      vertexShader: SPRAY_VERTEX,
      fragmentShader: SPRAY_FRAGMENT,
      uniforms: {
        uMap: { value: this.texture },
        uPixelScale: { value: 560 },
        uMaxPointSize: { value: 230 }
      },
      transparent: true,
      depthWrite: false,
      depthTest: true
    });
    this.points = new THREE.Points(this.geometry, this.material);
    this.points.frustumCulled = false;
    this.points.renderOrder = 9;
    this.group.add(this.points);
    if (scene) scene.add(this.group);
  }

  /** Point size scale from viewport height in device pixels and
   *  vertical field of view in degrees. Call on resize. */
  setViewport(heightPx: number, fovDeg: number): void {
    const half = Math.tan(clamp(fovDeg, 20, 120) * Math.PI / 360);
    this.material.uniforms.uPixelScale.value =
      clamp(heightPx, 120, 4320) * 0.5 / Math.max(0.1, half);
  }

  clear(): void {
    this.life.fill(0);
    this.colors.fill(0);
    this.sizes.fill(0);
    this.emitAcc.fill(0);
    this.activeParticles = 0;
    this.intensity = 0;
    this.colorAttr.needsUpdate = true;
    this.sizeAttr.needsUpdate = true;
  }

  update(
    dt: number,
    state: TireCarStateLike,
    wheels: TireWheelSample[],
    surfaceAt?: SurfaceAtCallback
  ): void {
    if (this.disposed) return;
    const step = clamp(dt, 0, 0.05);
    if (step <= 0) return;
    const speed = Math.hypot(state.forwardSpeed, state.sideSpeed);
    const fx = Math.cos(state.yaw);
    const fz = Math.sin(state.yaw);
    const rx = -fz;
    const rz = fx;
    let emitted = 0;
    const count = Math.min(4, wheels.length);
    for (let w = 0; w < count; w++) {
      const wheel = wheels[w];
      const kind = surfaceAt ? surfaceAt(wheel.x, wheel.z) : state.surface;
      const grammar = surfaceGrammar(kind);
      const slip = wheelSlipAmount(state, wheel);
      const axleScale = wheel.front ? 0.42 : 1;
      // Three emission regimes share one rate: rolling spray off loose
      // ground at speed, the drift roostertail, and the launch jet
      // while driven wheels spin against a slow car.
      let rate = grammar.spray.rollRate * axleScale * clamp01((speed - 3) / 16);
      rate += grammar.spray.roosterRate * axleScale *
        Math.pow(clamp01((slip - 0.08) / 0.92), 1.4) * clamp01(speed / 20);
      if (wheel.driven) {
        rate += grammar.spray.launchRate * (wheel.front ? 0.55 : 1) *
          Math.pow(clamp01(state.wheelSlip), 1.2) * clamp01(1 - speed / 27);
      }
      rate *= this.sprayScale * clamp(0.6 + wheel.load * 0.4, 0.55, 1.2);
      this.emitAcc[w] += rate * step;
      let guard = 0;
      while (this.emitAcc[w] >= 1 && guard < 48) {
        this.emitAcc[w] -= 1;
        guard++;
        emitted++;
        this.spawn(state, wheel, grammar, slip, speed, fx, fz, rx, rz);
      }
      if (this.emitAcc[w] > 4) this.emitAcc[w] = 4;
    }
    const target = clamp01(emitted / step / (340 * this.sprayScale));
    this.intensity += (target - this.intensity) * (1 - Math.exp(-step * 7));
    this.stepParticles(step);
  }

  private spawn(
    state: TireCarStateLike,
    wheel: TireWheelSample,
    grammar: SurfaceGrammar,
    slip: number,
    speed: number,
    fx: number, fz: number, rx: number, rz: number
  ): void {
    const i = this.cursor;
    this.cursor = (this.cursor + 1) % this.capacity;
    if (this.life[i] <= 0) this.activeParticles++;
    const clod = Math.random() < grammar.spray.clodShare;
    const launch = state.wheelSlip > 0.25 && speed < 20;
    const throwScale = grammar.spray.throwScale;
    // Backward jet plus outward fan. The roostertail reads because the
    // cone tightens behind the rear axle and rises with slip, while
    // rolling spray stays low and wide.
    const back = (launch
      ? 4.5 + state.wheelSlip * 8.5
      : 1.6 + speed * (0.16 + slip * 0.30)) * throwScale * (0.55 + Math.random() * 0.8);
    const out = wheel.side * (0.4 + slip * 3.4 + speed * 0.03) *
      throwScale * (Math.random() * 0.9);
    const up = (launch
      ? 1.4 + state.wheelSlip * 2.6
      : 0.7 + speed * 0.055 + slip * 2.3) * throwScale * (0.45 + Math.random() * 0.95);
    const jitter = (Math.random() - 0.5) * wheel.width * 0.8;
    const p = i * 3;
    this.positions[p] = wheel.x + rx * jitter - fx * 0.12;
    this.positions[p + 1] = wheel.y + 0.07 + Math.random() * 0.12;
    this.positions[p + 2] = wheel.z + rz * jitter - fz * 0.12;
    this.velocities[p] = state.vx * 0.22 - fx * back + rx * (out + state.sideSpeed * 0.30);
    this.velocities[p + 1] = up;
    this.velocities[p + 2] = state.vz * 0.22 - fz * back + rz * (out + state.sideSpeed * 0.30);
    const vary = 0.82 + Math.random() * 0.36;
    const c = i * 4;
    this.colors[c] = grammar.spray.r * vary;
    this.colors[c + 1] = grammar.spray.g * vary;
    this.colors[c + 2] = grammar.spray.b * vary;
    this.colors[c + 3] = 0;
    this.shapes[i] = clod ? 0 : 1;
    this.rotations[i] = Math.random() * Math.PI * 2;
    this.rotVel[i] = (Math.random() - 0.5) * (clod ? 9 : 1.6);
    this.groundY[i] = wheel.y;
    if (clod) {
      this.sizes[i] = 0.05 + Math.random() * 0.13;
      this.growth[i] = 0;
      this.baseAlpha[i] = 0.92;
      this.drag[i] = 0.12;
      this.gravity[i] = 9.4;
      this.maxLife[i] = 0.65 + Math.random() * 0.55;
    } else {
      this.sizes[i] = 0.34 + Math.random() * 0.5;
      this.growth[i] = 1.25 + Math.random() * 0.8;
      this.baseAlpha[i] = grammar.loose ? 0.20 : 0.13;
      this.drag[i] = 1.35;
      this.gravity[i] = 0.55;
      this.maxLife[i] = 0.85 + Math.random() * 0.85;
    }
    this.life[i] = this.maxLife[i];
    const shapeAttr = this.geometry.getAttribute("aShape") as THREE.BufferAttribute;
    shapeAttr.addUpdateRange(i, 1);
    shapeAttr.needsUpdate = true;
  }

  private stepParticles(dt: number): void {
    let alive = 0;
    for (let i = 0; i < this.capacity; i++) {
      if (this.life[i] <= 0) continue;
      this.life[i] -= dt;
      const p = i * 3;
      if (this.life[i] <= 0) {
        this.positions[p + 1] = -999;
        this.colors[i * 4 + 3] = 0;
        this.sizes[i] = 0;
        continue;
      }
      alive++;
      const dragFactor = Math.exp(-dt * this.drag[i]);
      this.velocities[p] *= dragFactor;
      this.velocities[p + 2] *= dragFactor;
      this.velocities[p + 1] = this.velocities[p + 1] * dragFactor - this.gravity[i] * dt;
      this.positions[p] += this.velocities[p] * dt;
      this.positions[p + 1] += this.velocities[p + 1] * dt;
      this.positions[p + 2] += this.velocities[p + 2] * dt;
      const floor = this.groundY[i] + this.sizes[i] * 0.3;
      if (this.positions[p + 1] < floor) {
        this.positions[p + 1] = floor;
        if (this.shapes[i] === 0 && this.velocities[p + 1] < -1.2) {
          // One small clod bounce, then it settles and fades fast.
          this.velocities[p + 1] *= -0.32;
          this.velocities[p] *= 0.55;
          this.velocities[p + 2] *= 0.55;
          this.life[i] = Math.min(this.life[i], 0.4);
        } else {
          this.velocities[p + 1] = 0;
          this.velocities[p] *= Math.exp(-dt * 6);
          this.velocities[p + 2] *= Math.exp(-dt * 6);
        }
      }
      this.sizes[i] = Math.max(0.01, this.sizes[i] + this.growth[i] * dt);
      this.rotations[i] += this.rotVel[i] * dt;
      const age = this.maxLife[i] - this.life[i];
      const fadeIn = clamp01(age / 0.07);
      const fadeOut = clamp01(this.life[i] / (this.maxLife[i] * 0.42));
      this.colors[i * 4 + 3] = this.baseAlpha[i] * fadeIn * fadeOut * fadeOut;
    }
    this.activeParticles = alive;
    if (alive > 0 || this.wasAlive) {
      this.posAttr.needsUpdate = true;
      this.colorAttr.needsUpdate = true;
      this.sizeAttr.needsUpdate = true;
      this.rotAttr.needsUpdate = true;
    }
    this.wasAlive = alive > 0;
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    if (this.scene) this.scene.remove(this.group);
    this.geometry.dispose();
    this.material.dispose();
    this.texture.dispose();
  }
}

// ---------------------------------------------------------------------
// Body splatter: slow state the car view reads every frame.
// ---------------------------------------------------------------------

export interface SplatterState {
  /** 0 clean to 1 caked. */
  amount: number;
  /** Mud tint in display space rgb. */
  tintR: number; tintG: number; tintB: number;
  /** Multiply paint colour toward the tint by this share. */
  paintMix: number;
  /** Add to paint roughness. */
  roughnessAdd: number;
  /** Opacity for a lower body splatter decal plane. */
  decalOpacity: number;
}

export class BodySplatter {
  amount = 0;
  /** Mutated in place by update. Read fields, never retain the object
   *  across frames expecting a snapshot. */
  readonly state: SplatterState = {
    amount: 0,
    tintR: 0.30, tintG: 0.21, tintB: 0.13,
    paintMix: 0, roughnessAdd: 0, decalOpacity: 0
  };

  update(
    dt: number,
    state: TireCarStateLike,
    wheels?: TireWheelSample[],
    surfaceAt?: SurfaceAtCallback
  ): void {
    const step = clamp(dt, 0, 0.1);
    if (step <= 0) return;
    // Worst wheel wins: one rear tire in dirt cakes the car even while
    // the other side is still on asphalt.
    let grammar = surfaceGrammar(state.surface);
    if (wheels && surfaceAt) {
      const count = Math.min(4, wheels.length);
      for (let w = 0; w < count; w++) {
        const candidate = surfaceGrammar(surfaceAt(wheels[w].x, wheels[w].z));
        if (candidate.splatterRate > grammar.splatterRate) grammar = candidate;
      }
    }
    const speed = Math.hypot(state.forwardSpeed, state.sideSpeed);
    const throwAmount = clamp01(
      Math.max(state.feedbackSkid, state.wheelSlip * 0.9) * 0.75 +
      clamp01((speed - 6) / 30) * 0.45
    );
    if (grammar.splatterRate > 0 && throwAmount > 0.04) {
      this.amount = clamp01(
        this.amount + grammar.splatterRate * throwAmount * step *
        (1 - this.amount * 0.55)
      );
      // Tint drifts toward the surface that is caking the car, so grass
      // runs read greener than dirt runs.
      const blend = 1 - Math.exp(-step * 0.5);
      this.state.tintR += (grammar.spray.r * 0.72 - this.state.tintR) * blend;
      this.state.tintG += (grammar.spray.g * 0.72 - this.state.tintG) * blend;
      this.state.tintB += (grammar.spray.b * 0.72 - this.state.tintB) * blend;
    } else {
      // Hard ground slowly flings dried mud off, faster at speed. Full
      // cake to clean takes minutes, never one straight.
      const shed = grammar.loose ? 0.0012 : 0.0022 + speed * 0.0001;
      this.amount = clamp01(this.amount - shed * step);
    }
    this.sync();
  }

  /** Optional external drive from the spray system so splatter tracks
   *  material actually thrown this frame. Facade uses this path. */
  updateWithIntensity(dt: number, grammar: SurfaceGrammar, sprayIntensity: number, speed: number): void {
    const step = clamp(dt, 0, 0.1);
    if (step <= 0) return;
    if (grammar.splatterRate > 0 && sprayIntensity > 0.03) {
      this.amount = clamp01(
        this.amount + grammar.splatterRate * sprayIntensity * step *
        (1 - this.amount * 0.55)
      );
      const blend = 1 - Math.exp(-step * 0.5);
      this.state.tintR += (grammar.spray.r * 0.72 - this.state.tintR) * blend;
      this.state.tintG += (grammar.spray.g * 0.72 - this.state.tintG) * blend;
      this.state.tintB += (grammar.spray.b * 0.72 - this.state.tintB) * blend;
    } else {
      const shed = grammar.loose ? 0.0012 : 0.0022 + speed * 0.0001;
      this.amount = clamp01(this.amount - shed * step);
    }
    this.sync();
  }

  reset(amount = 0): void {
    this.amount = clamp01(amount);
    this.sync();
  }

  private sync(): void {
    const a = this.amount;
    this.state.amount = a;
    this.state.paintMix = a * 0.38;
    this.state.roughnessAdd = a * 0.42;
    this.state.decalOpacity = a * 0.88;
  }
}

/** Splatter alpha texture for a lower body decal plane in carView.
 *  Caller creates it once and owns disposal. Dense at the bottom edge
 *  and behind wheel positions, sparse up top, like real fling. */
export function makeSplatterDecalTexture(): THREE.Texture {
  const width = 512;
  const height = 256;
  let seed = 987654;
  const rand = (): number => {
    seed = (seed * 1103515245 + 12345) & 0x7fffffff;
    return seed / 0x7fffffff;
  };
  if (typeof document !== "undefined") {
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d");
    if (ctx) {
      for (let i = 0; i < 900; i++) {
        // Bias toward the sill line and the rear half of the panel.
        const u = Math.pow(rand(), 0.8);
        const v = 1 - Math.pow(rand(), 2.1);
        const r = 1.5 + Math.pow(rand(), 2.4) * 13;
        const alpha = 0.25 + rand() * 0.65;
        ctx.fillStyle = "rgba(255,255,255," + alpha.toFixed(3) + ")";
        ctx.beginPath();
        ctx.ellipse(u * width, v * height, r, r * (0.45 + rand() * 0.5),
          rand() * Math.PI, 0, Math.PI * 2);
        ctx.fill();
      }
      for (let i = 0; i < 46; i++) {
        // Streaks flung backward and upward from the arch area.
        const x = width * (0.55 + rand() * 0.4);
        const y = height * (0.72 + rand() * 0.26);
        const len = 24 + rand() * 90;
        ctx.strokeStyle = "rgba(255,255,255," + (0.16 + rand() * 0.3).toFixed(3) + ")";
        ctx.lineWidth = 1 + rand() * 2.6;
        ctx.beginPath();
        ctx.moveTo(x, y);
        ctx.lineTo(x + len, y - len * (0.12 + rand() * 0.3));
        ctx.stroke();
      }
      const texture = new THREE.CanvasTexture(canvas);
      texture.colorSpace = THREE.SRGBColorSpace;
      texture.wrapS = THREE.ClampToEdgeWrapping;
      texture.wrapT = THREE.ClampToEdgeWrapping;
      return texture;
    }
  }
  const data = new Uint8Array(width * height * 4);
  for (let i = 0; i < 5200; i++) {
    const u = Math.pow(rand(), 0.8);
    const v = 1 - Math.pow(rand(), 2.1);
    const x = Math.min(width - 1, Math.floor(u * width));
    const y = Math.min(height - 1, Math.floor(v * height));
    const o = (y * width + x) * 4;
    data[o] = 255; data[o + 1] = 255; data[o + 2] = 255;
    data[o + 3] = Math.min(255, data[o + 3] + 90);
  }
  const texture = new THREE.DataTexture(data, width, height);
  texture.needsUpdate = true;
  return texture;
}

// ---------------------------------------------------------------------
// Tire smoke: pooled flipbook billboards, one draw call.
//
// A procedural 512x512 canvas holds a 4x4 billowing flipbook: each
// frame the blob cluster drifts outward, grows, and thins, so a puff
// visibly boils as it ages instead of scaling one static sprite.
// Particles are a preallocated ring buffer in one instanced draw.
// Per particle attributes carry size, rotation, flipbook frame, seed,
// and shade. The fragment shader lights the puff: texture luminance
// mixes a cool slate shadow tint into a warm sun tint, and a view
// dependent backlight term warms puffs between camera and sun.
// Emission mirrors the retired carView smoke regimes (drift wall,
// launch burnout, brake cook) so retiring that emitter loses nothing.
// ---------------------------------------------------------------------

/** Procedural 4x4 smoke flipbook, 512x512. Canvas in the browser,
 *  deterministic DataTexture fallback for non DOM hosts. Caller owns
 *  disposal when calling this directly. */
export function makeSmokeFlipbookTexture(): THREE.Texture {
  const size = 512;
  const tile = size / 4;
  // Blob layout shared by all frames: centre, radius, strength, drift.
  const blobs: Array<[number, number, number, number, number, number]> = [];
  let seed = 246813579;
  const rand = (): number => {
    seed = (seed * 1103515245 + 12345) & 0x7fffffff;
    return seed / 0x7fffffff;
  };
  for (let i = 0; i < 22; i++) {
    const angle = rand() * Math.PI * 2;
    const dist = Math.pow(rand(), 0.65) * 0.24;
    blobs.push([
      0.5 + Math.cos(angle) * dist,
      0.5 + Math.sin(angle) * dist,
      0.13 + rand() * 0.17,
      0.4 + rand() * 0.6,
      Math.cos(angle) * (0.04 + rand() * 0.1),
      Math.sin(angle) * (0.04 + rand() * 0.1) - 0.05
    ]);
  }
  const frameBlob = (
    blob: [number, number, number, number, number, number],
    frame: number
  ): [number, number, number, number] => {
    const t = frame / 15;
    return [
      blob[0] + blob[4] * t,
      blob[1] + blob[5] * t,
      blob[2] * (0.72 + t * 0.75),
      blob[3] * (1 - t * 0.45)
    ];
  };

  if (typeof document !== "undefined") {
    const canvas = document.createElement("canvas");
    canvas.width = size;
    canvas.height = size;
    const ctx = canvas.getContext("2d");
    if (ctx) {
      for (let frame = 0; frame < 16; frame++) {
        const ox = (frame % 4) * tile;
        const oy = Math.floor(frame / 4) * tile;
        ctx.save();
        ctx.beginPath();
        ctx.rect(ox, oy, tile, tile);
        ctx.clip();
        for (const blob of blobs) {
          const [cx, cy, radius, strength] = frameBlob(blob, frame);
          const px = ox + cx * tile;
          const py = oy + cy * tile;
          const pr = radius * tile;
          const grad = ctx.createRadialGradient(px, py, 0, px, py, pr);
          grad.addColorStop(0, "rgba(255,255,255," + (strength * 0.85).toFixed(3) + ")");
          grad.addColorStop(0.55, "rgba(232,232,236," + (strength * 0.42).toFixed(3) + ")");
          grad.addColorStop(1, "rgba(220,222,228,0)");
          ctx.fillStyle = grad;
          ctx.beginPath();
          ctx.arc(px, py, pr, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.restore();
      }
      const texture = new THREE.CanvasTexture(canvas);
      texture.colorSpace = THREE.SRGBColorSpace;
      texture.flipY = false;
      texture.minFilter = THREE.LinearMipmapLinearFilter;
      texture.magFilter = THREE.LinearFilter;
      texture.generateMipmaps = true;
      return texture;
    }
  }

  const data = new Uint8Array(size * size * 4);
  for (let frame = 0; frame < 16; frame++) {
    const ox = (frame % 4) * tile;
    const oy = Math.floor(frame / 4) * tile;
    const resolved = blobs.map((blob) => frameBlob(blob, frame));
    for (let y = 0; y < tile; y++) {
      for (let x = 0; x < tile; x++) {
        const u = x / tile;
        const v = y / tile;
        let alpha = 0;
        for (const [cx, cy, radius, strength] of resolved) {
          const d = Math.hypot(u - cx, v - cy) / radius;
          if (d >= 1) continue;
          const fall = (1 - d) * (1 - d) * strength;
          alpha = Math.max(alpha, fall);
        }
        const o = ((oy + y) * size + ox + x) * 4;
        data[o] = 245;
        data[o + 1] = 245;
        data[o + 2] = 248;
        data[o + 3] = Math.round(clamp01(alpha) * 255);
      }
    }
  }
  const texture = new THREE.DataTexture(data, size, size);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.flipY = false;
  texture.minFilter = THREE.LinearFilter;
  texture.magFilter = THREE.LinearFilter;
  texture.needsUpdate = true;
  return texture;
}

// Instanced billboard quads, not gl_Points: point size clamps at
// a few hundred pixels on many GPUs, which squares off a close
// drift cloud exactly when it fills the chase camera. One
// InstancedBufferGeometry draw carries the whole flipbook pool.
const SMOKE_VERTEX = [
  "attribute vec3 iPos;",
  "attribute vec4 iColor;",
  "attribute float iSize;",
  "attribute float iRot;",
  "attribute float iFrame;",
  "varying vec4 vColor;",
  "varying vec2 vUv;",
  "varying float vFrame;",
  "varying vec3 vWorldPos;",
  "void main() {",
  "  vColor = iColor;",
  "  vUv = uv;",
  "  vFrame = iFrame;",
  "  float c = cos(iRot);",
  "  float sn = sin(iRot);",
  "  vec2 q = vec2(position.x * c - position.y * sn,",
  "    position.x * sn + position.y * c);",
  "  vec3 right = vec3(viewMatrix[0][0], viewMatrix[1][0], viewMatrix[2][0]);",
  "  vec3 up = vec3(viewMatrix[0][1], viewMatrix[1][1], viewMatrix[2][1]);",
  "  vec3 world = iPos + (right * q.x + up * q.y) * iSize;",
  "  vWorldPos = world;",
  "  gl_Position = projectionMatrix * viewMatrix * vec4(world, 1.0);",
  "}"
].join("\n");

const SMOKE_FRAGMENT = [
  "uniform sampler2D uMap;",
  "uniform vec3 uSunDir;",
  "uniform vec3 uSunTint;",
  "uniform vec3 uShadowTint;",
  "varying vec4 vColor;",
  "varying vec2 vUv;",
  "varying float vFrame;",
  "varying vec3 vWorldPos;",
  "void main() {",
  "  vec2 cell = vec2(mod(vFrame, 4.0), floor(vFrame / 4.0));",
  "  vec2 uv = (cell + vUv) * 0.25;",
  "  vec4 tex = texture2D(uMap, uv);",
  "  float a = tex.a * vColor.a;",
  "  if (a < 0.004) discard;",
  // Lit volume: dense core reads cool and shaded, thin edges catch
  // warm sun. Backlight warms the whole puff when it sits between
  // the camera and the sun, the classic drift photo look.
  "  float lum = tex.a;",
  "  vec3 lit = mix(uShadowTint, uSunTint, 0.25 + 0.75 * lum);",
  "  vec3 viewDir = normalize(vWorldPos - cameraPosition);",
  "  float back = pow(max(dot(viewDir, normalize(uSunDir)), 0.0), 3.0);",
  "  lit += uSunTint * back * 0.35;",
  "  gl_FragColor = vec4(vColor.rgb * lit, a);",
  "}"
].join("\n");

export class TireSmokeSystem {
  readonly group = new THREE.Group();
  readonly capacity: number;
  activeParticles = 0;
  /** Master switch. Facade exposes setSmokeEnabled for the handover
   *  while carView legacy smoke is being retired. */
  enabled = true;
  /** One instanced flipbook draw for the whole pool. */
  readonly isInstanced = true;
  readonly drawCalls = 1;

  private readonly scene: THREE.Object3D | null;
  private readonly mesh: THREE.Mesh;
  private readonly geometry: THREE.InstancedBufferGeometry;
  private readonly material: THREE.ShaderMaterial;
  private readonly texture: THREE.Texture;
  private readonly positions: Float32Array;
  private readonly velocities: Float32Array;
  private readonly colors: Float32Array;
  private readonly sizes: Float32Array;
  private readonly rotations: Float32Array;
  private readonly rotVel: Float32Array;
  private readonly frames: Float32Array;
  private readonly seeds: Float32Array;
  private readonly peakScale: Float32Array;
  private readonly baseAlpha: Float32Array;
  private readonly life: Float32Array;
  private readonly maxLife: Float32Array;
  private readonly posAttr: THREE.InstancedBufferAttribute;
  private readonly colorAttr: THREE.InstancedBufferAttribute;
  private readonly sizeAttr: THREE.InstancedBufferAttribute;
  private readonly rotAttr: THREE.InstancedBufferAttribute;
  private readonly frameAttr: THREE.InstancedBufferAttribute;
  private wasAlive = false;
  private readonly emitAcc = new Float64Array(4);
  private brakeAcc = 0;
  private cursor = 0;
  private disposed = false;
  private windX = 0;
  private windZ = 0;

  constructor(scene: THREE.Object3D | null, quality: QualityName | { name: QualityName }) {
    const budget = budgetFor(quality);
    this.capacity = budget.smokeParticles;
    this.scene = scene;
    const cap = this.capacity;
    this.positions = new Float32Array(cap * 3);
    this.velocities = new Float32Array(cap * 3);
    this.colors = new Float32Array(cap * 4);
    this.sizes = new Float32Array(cap);
    this.rotations = new Float32Array(cap);
    this.rotVel = new Float32Array(cap);
    this.frames = new Float32Array(cap);
    this.seeds = new Float32Array(cap);
    this.peakScale = new Float32Array(cap).fill(2.8);
    this.baseAlpha = new Float32Array(cap);
    this.life = new Float32Array(cap);
    this.maxLife = new Float32Array(cap).fill(1);
    for (let i = 0; i < cap; i++) this.positions[i * 3 + 1] = -999;
    this.geometry = new THREE.InstancedBufferGeometry();
    this.geometry.instanceCount = cap;
    // Unit billboard quad. Dead instances have size 0 and collapse.
    this.geometry.setAttribute("position", new THREE.BufferAttribute(
      new Float32Array([
        -0.5, -0.5, 0, 0.5, -0.5, 0, -0.5, 0.5, 0, 0.5, 0.5, 0
      ]), 3));
    // Flipbook texture is flipY false, so the top quad edge reads
    // v 0, matching the old gl_PointCoord orientation.
    this.geometry.setAttribute("uv", new THREE.BufferAttribute(
      new Float32Array([0, 1, 1, 1, 0, 0, 1, 0]), 2));
    this.geometry.setIndex([0, 1, 2, 1, 3, 2]);
    this.posAttr = new THREE.InstancedBufferAttribute(this.positions, 3);
    this.posAttr.setUsage(THREE.DynamicDrawUsage);
    this.colorAttr = new THREE.InstancedBufferAttribute(this.colors, 4);
    this.colorAttr.setUsage(THREE.DynamicDrawUsage);
    this.sizeAttr = new THREE.InstancedBufferAttribute(this.sizes, 1);
    this.sizeAttr.setUsage(THREE.DynamicDrawUsage);
    this.rotAttr = new THREE.InstancedBufferAttribute(this.rotations, 1);
    this.rotAttr.setUsage(THREE.DynamicDrawUsage);
    this.frameAttr = new THREE.InstancedBufferAttribute(this.frames, 1);
    this.frameAttr.setUsage(THREE.DynamicDrawUsage);
    this.geometry.setAttribute("iPos", this.posAttr);
    this.geometry.setAttribute("iColor", this.colorAttr);
    this.geometry.setAttribute("iSize", this.sizeAttr);
    this.geometry.setAttribute("iRot", this.rotAttr);
    this.geometry.setAttribute("iFrame", this.frameAttr);
    this.geometry.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 1e6);
    this.texture = makeSmokeFlipbookTexture();
    this.material = new THREE.ShaderMaterial({
      vertexShader: SMOKE_VERTEX,
      fragmentShader: SMOKE_FRAGMENT,
      uniforms: {
        uMap: { value: this.texture },
        // Direction toward the sun, warm sun tint, cool shadow tint.
        // Coordinator may retune with setSun when the sky changes.
        uSunDir: { value: new THREE.Vector3(-0.45, 0.72, -0.35) },
        uSunTint: { value: new THREE.Vector3(1.06, 1.0, 0.92) },
        uShadowTint: { value: new THREE.Vector3(0.62, 0.68, 0.78) }
      },
      transparent: true,
      depthWrite: false,
      depthTest: true
    });
    this.mesh = new THREE.Mesh(this.geometry, this.material);
    this.mesh.frustumCulled = false;
    // Above marks and spray, below UI. Same band the old smoke used.
    this.mesh.renderOrder = 10;
    this.group.add(this.mesh);
    if (scene) scene.add(this.group);
  }

  setViewport(heightPx: number, fovDeg: number): void {
    // Instanced billboards scale in world space, so viewport size
    // no longer feeds a point size uniform. Kept for the facade.
    void heightPx; void fovDeg;
  }

  /** Sun direction toward the sun plus optional tints, display space. */
  setSun(dirX: number, dirY: number, dirZ: number): void {
    const v = this.material.uniforms.uSunDir.value as THREE.Vector3;
    v.set(dirX, dirY, dirZ);
  }

  /** Ambient wind drift in m/s applied to airborne puffs. */
  setWind(x: number, z: number): void {
    this.windX = x;
    this.windZ = z;
  }

  clear(): void {
    this.life.fill(0);
    this.colors.fill(0);
    this.sizes.fill(0);
    this.emitAcc.fill(0);
    this.brakeAcc = 0;
    this.activeParticles = 0;
    this.colorAttr.needsUpdate = true;
    this.sizeAttr.needsUpdate = true;
  }

  update(
    dt: number,
    state: TireCarStateLike,
    wheels: TireWheelSample[],
    surfaceAt?: SurfaceAtCallback
  ): void {
    if (this.disposed) return;
    const step = clamp(dt, 0, 0.05);
    if (step <= 0) return;
    if (this.enabled) this.emit(step, state, wheels, surfaceAt);
    this.stepParticles(step);
  }

  private emit(
    step: number,
    state: TireCarStateLike,
    wheels: TireWheelSample[],
    surfaceAt?: SurfaceAtCallback
  ): void {
    const speed = Math.hypot(state.forwardSpeed, state.sideSpeed);
    const fx = Math.cos(state.yaw);
    const fz = Math.sin(state.yaw);
    const rx = -fz;
    const rz = fx;
    const smokeScale = clamp(state.smokeScale ?? 1, 0.2, 2);
    const driftAmount = smokeDriftAmount(state);
    const count = Math.min(4, wheels.length);
    for (let w = 0; w < count; w++) {
      const wheel = wheels[w];
      const kind = surfaceAt ? surfaceAt(wheel.x, wheel.z) : state.surface;
      // White smoke is a hard surface read. Loose ground throws mud
      // through the spray system instead, so cut smoke hard there.
      const hard = kind === "asphalt" ? 1 : kind === "concrete" ? 0.82 : 0.14;
      const axle = wheel.front ? (driftAmount > 0.45 ? 0.34 : 0.05) : 1;
      let rate = 0;
      if (speed > 2.2 && driftAmount > 0.04) {
        rate = (14 + Math.pow(driftAmount, 1.35) * 150) * hard *
          smokeScale * clamp(speed / 16, 0.35, 1.15) * axle;
      }
      if (wheel.driven && state.wheelSlip > 0.22 && speed < 14) {
        rate = Math.max(rate,
          78 * state.wheelSlip * hard * smokeScale * (wheel.front ? 0.4 : 1));
      }
      rate *= clamp(0.65 + wheel.load * 0.4, 0.55, 1.25);
      this.emitAcc[w] += rate * step;
      let guard = 0;
      while (this.emitAcc[w] >= 1 && guard < 24) {
        this.emitAcc[w] -= 1;
        guard++;
        this.spawn(state, wheel, driftAmount, fx, fz, rx, rz, false);
        // Layered billow once the drift is real, larger and softer.
        if (driftAmount > 0.22 && Math.random() < 0.46) {
          this.spawn(state, wheel, driftAmount, fx, fz, rx, rz, true);
        }
      }
      if (this.emitAcc[w] > 4) this.emitAcc[w] = 4;
    }
    // Brake cook smoke: hot discs vent through the arch, keeps going
    // after the car stops. Per wheel heat picks the emitter.
    const brakeHeat = state.brakeHeat;
    if (brakeHeat && count > 0) {
      let brakeRate = 0;
      for (let i = 0; i < Math.min(4, brakeHeat.length); i++) {
        brakeRate += clamp((brakeHeat[i] - 0.55) / 0.45, 0, 1) * 22;
      }
      this.brakeAcc += brakeRate * step;
      let guard = 0;
      while (this.brakeAcc >= 1 && guard < 8) {
        this.brakeAcc -= 1;
        guard++;
        let pick = Math.random() * Math.max(0.0001, brakeRate);
        let wheelIndex = 0;
        for (let i = 0; i < Math.min(4, brakeHeat.length, count); i++) {
          pick -= clamp((brakeHeat[i] - 0.55) / 0.45, 0, 1) * 22;
          wheelIndex = i;
          if (pick <= 0) break;
        }
        this.spawnBrake(state, wheels[wheelIndex], fx, fz, rx, rz);
      }
      if (this.brakeAcc > 4) this.brakeAcc = 4;
    }
  }

  private spawn(
    state: TireCarStateLike,
    wheel: TireWheelSample,
    driftAmount: number,
    fx: number, fz: number, rx: number, rz: number,
    billow: boolean
  ): void {
    const i = this.cursor;
    this.cursor = (this.cursor + 1) % this.capacity;
    const jitter = (Math.random() - 0.5) * wheel.width * 0.7;
    const p = i * 3;
    this.positions[p] = wheel.x + rx * jitter - fx * (billow ? 0.3 : 0.12);
    this.positions[p + 1] = wheel.y + (billow ? 0.3 : 0.14) + Math.random() * 0.12;
    this.positions[p + 2] = wheel.z + rz * jitter - fz * (billow ? 0.3 : 0.12);
    // Outward tire kick plus a quarter of car velocity, buoyancy and
    // wind take over as drag bleeds the kick off.
    const kick = (billow ? 0.8 : 0.5) + driftAmount * 1.1;
    const out = wheel.side * (0.5 + Math.random() * 1.1 + driftAmount * 0.8);
    this.velocities[p] = state.vx * 0.25 - fx * kick + rx * out;
    this.velocities[p + 1] = billow ? 0.75 + Math.random() * 0.9 : 0.35 + Math.random() * 0.55;
    this.velocities[p + 2] = state.vz * 0.25 - fz * kick + rz * out;
    const shade = (billow ? 0.62 : 0.52) + Math.random() * 0.3 - driftAmount * 0.08;
    const c = i * 4;
    this.colors[c] = shade;
    this.colors[c + 1] = shade * 0.995;
    this.colors[c + 2] = shade * 0.985;
    this.colors[c + 3] = 0;
    this.seeds[i] = Math.random();
    this.frames[i] = smokeFlipbookFrame(0, this.seeds[i]);
    this.rotations[i] = Math.random() * Math.PI * 2;
    this.rotVel[i] = (Math.random() - 0.5) * 1.5;
    this.peakScale[i] = billow ? 2.8 : 1.9 + driftAmount * 0.7;
    this.sizes[i] = smokeScaleAt(0, this.peakScale[i]);
    this.baseAlpha[i] = billow
      ? 0.17 + driftAmount * 0.16
      : 0.26 + driftAmount * 0.21;
    this.maxLife[i] = billow
      ? 1.05 + Math.random() * 0.8 + driftAmount * 0.5
      : 0.8 + Math.random() * 0.65 + driftAmount * 0.45;
    this.life[i] = this.maxLife[i];
  }

  private spawnBrake(
    state: TireCarStateLike,
    wheel: TireWheelSample,
    fx: number, fz: number, rx: number, rz: number
  ): void {
    const i = this.cursor;
    this.cursor = (this.cursor + 1) % this.capacity;
    const p = i * 3;
    this.positions[p] = wheel.x + rx * wheel.side * 0.08;
    this.positions[p + 1] = wheel.y + 0.36 + Math.random() * 0.16;
    this.positions[p + 2] = wheel.z + rz * wheel.side * 0.08;
    this.velocities[p] = -state.vx * 0.1 + rx * wheel.side * (0.25 + Math.random() * 0.4);
    this.velocities[p + 1] = 0.85 + Math.random() * 0.75;
    this.velocities[p + 2] = -state.vz * 0.1 + rz * wheel.side * (0.25 + Math.random() * 0.4);
    void fx; void fz;
    const shade = 0.62 + Math.random() * 0.22;
    const c = i * 4;
    this.colors[c] = shade;
    this.colors[c + 1] = shade * 0.99;
    this.colors[c + 2] = shade * 0.98;
    this.colors[c + 3] = 0;
    this.seeds[i] = Math.random();
    this.frames[i] = smokeFlipbookFrame(0, this.seeds[i]);
    this.rotations[i] = Math.random() * Math.PI * 2;
    this.rotVel[i] = (Math.random() - 0.5) * 1.1;
    this.peakScale[i] = 1.5;
    this.sizes[i] = smokeScaleAt(0, this.peakScale[i]);
    this.baseAlpha[i] = 0.3;
    this.maxLife[i] = 0.9 + Math.random() * 0.8;
    this.life[i] = this.maxLife[i];
  }

  private stepParticles(dt: number): void {
    let alive = 0;
    for (let i = 0; i < this.capacity; i++) {
      if (this.life[i] <= 0) continue;
      this.life[i] -= dt;
      const p = i * 3;
      if (this.life[i] <= 0) {
        this.positions[p + 1] = -999;
        this.colors[i * 4 + 3] = 0;
        this.sizes[i] = 0;
        continue;
      }
      alive++;
      const age01 = 1 - this.life[i] / this.maxLife[i];
      const dragFactor = Math.exp(-dt * 1.35);
      this.velocities[p] = this.velocities[p] * dragFactor +
        this.windX * dt * 0.6;
      this.velocities[p + 2] = this.velocities[p + 2] * dragFactor +
        this.windZ * dt * 0.6;
      // Buoyancy grows as the puff expands and heats the air in it.
      this.velocities[p + 1] = this.velocities[p + 1] * Math.exp(-dt * 0.9) +
        (0.35 + age01 * 0.55) * dt;
      this.positions[p] += this.velocities[p] * dt;
      this.positions[p + 1] += this.velocities[p + 1] * dt;
      this.positions[p + 2] += this.velocities[p + 2] * dt;
      this.sizes[i] = smokeScaleAt(age01, this.peakScale[i]);
      this.rotations[i] += this.rotVel[i] * dt;
      this.frames[i] = smokeFlipbookFrame(age01, this.seeds[i]);
      this.colors[i * 4 + 3] = smokeAlphaAt(age01, this.baseAlpha[i]);
    }
    this.activeParticles = alive;
    // Idle pool uploads nothing. The frame the last puff dies
    // still uploads once so its quad collapses on screen.
    if (alive > 0 || this.wasAlive) {
      this.posAttr.needsUpdate = true;
      this.colorAttr.needsUpdate = true;
      this.sizeAttr.needsUpdate = true;
      this.rotAttr.needsUpdate = true;
      this.frameAttr.needsUpdate = true;
    }
    this.wasAlive = alive > 0;
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    if (this.scene) this.scene.remove(this.group);
    this.geometry.dispose();
    this.material.dispose();
    this.texture.dispose();
  }
}

// ---------------------------------------------------------------------
// Facade: marks plus spray plus smoke plus splatter, one update call.
// ---------------------------------------------------------------------

export class TireEffectsSystem {
  readonly group = new THREE.Group();
  readonly stats: TireEffectsStats = {
    markSegments: 0,
    markCapacity: 0,
    sprayParticles: 0,
    sprayCapacity: 0,
    smokeParticles: 0,
    smokeCapacity: 0,
    splatter: 0,
    sprayIntensity: 0,
    surface: "asphalt",
    drawCalls: 3
  };

  private readonly scene: THREE.Object3D | null;
  private marks: TireMarkSystem;
  private spray: MudSpraySystem;
  private smoke: TireSmokeSystem;
  private readonly splatter = new BodySplatter();
  private quality: QualityName;
  private disposed = false;
  private readonly scratchColor = new THREE.Color();

  constructor(scene: THREE.Object3D | null, quality: QualityName | { name: QualityName }) {
    this.scene = scene;
    this.quality = typeof quality === "string" ? quality : quality.name;
    this.marks = new TireMarkSystem(null, this.quality);
    this.spray = new MudSpraySystem(null, this.quality);
    this.smoke = new TireSmokeSystem(null, this.quality);
    this.group.add(this.marks.group, this.spray.group, this.smoke.group);
    if (scene) scene.add(this.group);
    this.syncStats("asphalt");
  }

  get splatterAmount(): number {
    return this.splatter.amount;
  }

  get splatterState(): SplatterState {
    return this.splatter.state;
  }

  get markSystem(): TireMarkSystem {
    return this.marks;
  }

  get spraySystem(): MudSpraySystem {
    return this.spray;
  }

  get smokeSystem(): TireSmokeSystem {
    return this.smoke;
  }

  /** Handover switch while carView legacy smoke still exists. Leave
   *  enabled once that emitter is retired, disable only to avoid
   *  double smoke during the transition. */
  setSmokeEnabled(enabled: boolean): void {
    this.smoke.enabled = enabled;
    if (!enabled) this.smoke.clear();
  }

  setSmokeSun(dirX: number, dirY: number, dirZ: number): void {
    this.smoke.setSun(dirX, dirY, dirZ);
  }

  setSmokeWind(x: number, z: number): void {
    this.smoke.setWind(x, z);
  }

  setViewport(heightPx: number, fovDeg: number): void {
    this.spray.setViewport(heightPx, fovDeg);
    this.smoke.setViewport(heightPx, fovDeg);
  }

  /** Rebuild pools at a new quality. Marks and airborne spray clear,
   *  splatter amount survives so the car does not wash itself when the
   *  player touches the quality menu mid run. */
  setQuality(quality: QualityName | { name: QualityName }): void {
    if (this.disposed) return;
    const name = typeof quality === "string" ? quality : quality.name;
    if (name === this.quality) return;
    this.quality = name;
    const smokeEnabled = this.smoke.enabled;
    this.group.remove(this.marks.group, this.spray.group, this.smoke.group);
    this.marks.dispose();
    this.spray.dispose();
    this.smoke.dispose();
    this.marks = new TireMarkSystem(null, name);
    this.spray = new MudSpraySystem(null, name);
    this.smoke = new TireSmokeSystem(null, name);
    this.smoke.enabled = smokeEnabled;
    this.group.add(this.marks.group, this.spray.group, this.smoke.group);
    this.syncStats(this.stats.surface);
  }

  clear(): void {
    this.marks.clear();
    this.spray.clear();
    this.smoke.clear();
  }

  resetSplatter(amount = 0): void {
    this.splatter.reset(amount);
  }

  update(
    dt: number,
    state: TireCarStateLike,
    wheels: TireWheelSample[],
    surfaceAt?: SurfaceAtCallback,
    options?: TireEffectsOptions
  ): void {
    if (this.disposed) return;
    this.marks.update(dt, state, wheels, surfaceAt, options);
    this.spray.update(dt, state, wheels, surfaceAt);
    this.smoke.update(dt, state, wheels, surfaceAt);
    // Splatter follows the loosest wheel surface and the material the
    // spray system actually threw, not a second guess at intensity.
    let grammar = surfaceGrammar(state.surface);
    if (surfaceAt) {
      const count = Math.min(4, wheels.length);
      for (let w = 0; w < count; w++) {
        const candidate = surfaceGrammar(surfaceAt(wheels[w].x, wheels[w].z));
        if (candidate.splatterRate > grammar.splatterRate) grammar = candidate;
      }
    }
    const speed = Math.hypot(state.forwardSpeed, state.sideSpeed);
    this.splatter.updateWithIntensity(dt, grammar, this.spray.intensity, speed);
    this.syncStats(state.surface);
  }

  /** Apply splatter to a paint material. Caller captures base colour
   *  and base roughness once, before first call, and passes the same
   *  values every frame. Works for MeshStandardMaterial and
   *  MeshPhysicalMaterial; clearcoat is eased down when present. */
  applySplatterToMaterial(
    material: THREE.MeshStandardMaterial,
    baseColor: THREE.Color,
    baseRoughness: number,
    baseClearcoat?: number
  ): void {
    const s = this.splatter.state;
    this.scratchColor.setRGB(s.tintR, s.tintG, s.tintB, THREE.SRGBColorSpace);
    material.color.copy(baseColor).lerp(this.scratchColor, s.paintMix);
    material.roughness = clamp(baseRoughness + s.roughnessAdd, 0.03, 1);
    const physical = material as THREE.MeshPhysicalMaterial;
    if (baseClearcoat !== undefined && typeof physical.clearcoat === "number") {
      physical.clearcoat = clamp(baseClearcoat, 0, 1) * (1 - s.amount * 0.65);
    }
  }

  /** Debug dataset for capture tooling. String work lives here so the
   *  caller throttles it, update() itself stays allocation free. */
  writeDataset(target?: { dataset: Record<string, string> }): void {
    const el = target ??
      (typeof document !== "undefined" ? document.body : undefined);
    if (!el) return;
    const s = this.stats;
    el.dataset.arcaTireMarkSegments = String(s.markSegments);
    el.dataset.arcaTireMarkCapacity = String(s.markCapacity);
    el.dataset.arcaTireSprayParticles = String(s.sprayParticles);
    el.dataset.arcaTireSprayCapacity = String(s.sprayCapacity);
    el.dataset.arcaTireSplatter = s.splatter.toFixed(3);
    el.dataset.arcaTireSprayIntensity = s.sprayIntensity.toFixed(3);
    el.dataset.arcaTireSmokeParticles = String(s.smokeParticles);
    el.dataset.arcaTireSmokeCapacity = String(s.smokeCapacity);
    el.dataset.arcaTireSurface = s.surface;
    el.dataset.arcaTireDrawCalls = String(s.drawCalls);
  }

  private syncStats(surface: SurfaceKind): void {
    const s = this.stats;
    s.markSegments = this.marks.activeSegments;
    s.markCapacity = this.marks.capacity;
    s.sprayParticles = this.spray.activeParticles;
    s.sprayCapacity = this.spray.capacity;
    s.smokeParticles = this.smoke.activeParticles;
    s.smokeCapacity = this.smoke.capacity;
    s.splatter = this.splatter.amount;
    s.sprayIntensity = this.spray.intensity;
    s.surface = surface;
    s.drawCalls = this.disposed ? 0 : this.smoke.enabled ? 3 : 2;
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    if (this.scene) this.scene.remove(this.group);
    this.marks.dispose();
    this.spray.dispose();
    this.smoke.dispose();
    this.syncStats(this.stats.surface);
  }
}
