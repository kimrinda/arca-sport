import * as THREE from "three";
import type { QualityName } from "../sim/quality.js";

// One wind field for the whole scenery, feel batch 3 system 5.
//
// Before this module every layer invented its own weather: world grass
// swayed on a fixed x/z sine pair, branch leaves gusted on their own
// phase, brutal vegetation carried a clock world.ts never drove (so
// that layer stood frozen at t=0), the sea waves ran toward a hardcoded
// vec2(0.8, 0.35), and the cloud group slid on a slow x sine. Nothing
// agreed, so the scene read as props with idle animations instead of
// one coastal afternoon.
//
// Contract: the coordinator creates ONE WindField, calls
// field.update(elapsedSeconds) once per frame, and hands the same
// field (or its uniform objects) to every consumer: branch and brutal
// vegetation through their windField option, world grass and canopy
// materials through applyWindSway, the sea shader through the shared
// uniforms plus WIND_GUST_GLSL, cloth banners through applyWindSway
// with a hang or uvX weight, ground materials through
// applyCloudShadow, and ambient life through createAmbientWindLife.
// Direction convention: uWindDir is the unit world XZ vector the wind
// blows TOWARD. Gust fronts travel along it, leaves drift along it,
// cloud shadows slide along it, sea ripple phase runs along it.
//
// The gust model is deliberately small and shared verbatim between
// GLSL and CPU: a slow global envelope (uWindGust) times a traveling
// wave packet whose fronts move at about 7.6 m/s along uWindDir with
// a crosswind ripple. sample(x, z, t) on the CPU mirrors windGustAt
// in the shader with the same constants, so a leaf released over a
// grass patch gets pushed by the same gust front the grass is bending
// under. Direction veers slowly, plus or minus about 17 degrees over
// minutes, around a base heading matched to the sea primary wave
// direction the world already used, normalize(0.8, 0.35).
//
// Everything here is original procedural code and texture painting.
// No reference code, shader, model, or texture is copied.

export interface WindUniforms {
  uWindTime: { value: number };
  uWindDir: { value: THREE.Vector2 };
  uWindGust: { value: number };
}

export interface WindFieldOptions {
  /** Base heading the wind blows toward, world XZ. Default (0.8, 0.35). */
  direction?: readonly [number, number];
  /** Mean wind speed in m/s at gust 1, for CPU particles. Default 3.2. */
  baseSpeed?: number;
  /** Scales how far the gust envelope swings from its mean. Default 1. */
  gustStrength?: number;
  /**
   * Adopt an existing clock uniform object as uWindTime, so a caller
   * that already shares one { value } object with sky, sea, and
   * authored assets keeps object identity. field.update writes into
   * it; nothing else needs to change.
   */
  timeUniform?: { value: number };
}

export interface WindSample {
  /** Wind velocity toward +x, m/s. */
  x: number;
  /** Wind velocity toward +z, m/s. */
  z: number;
  /** Speed magnitude, m/s. */
  speed: number;
  /** Local gust factor at the point, roughly 0.1 to 1.9. */
  gust: number;
  /** Traveling front phase at the point, radians. */
  phase: number;
}

const clamp = (v: number, min: number, max: number): number =>
  Math.max(min, Math.min(max, v));

export class WindField {
  readonly uniforms: WindUniforms;
  readonly baseSpeed: number;
  private readonly baseAngle: number;
  private readonly gustStrength: number;
  private readonly scratch: WindSample = { x: 0, z: 0, speed: 0, gust: 1, phase: 0 };
  private readonly dirScratch = new THREE.Vector2(1, 0);
  private currentTime = 0;
  private currentGust = 1;

  constructor(options: WindFieldOptions = {}) {
    const dir = options.direction ?? [0.8, 0.35];
    const len = Math.hypot(dir[0], dir[1]) || 1;
    this.baseAngle = Math.atan2(dir[1] / len, dir[0] / len);
    this.baseSpeed = options.baseSpeed ?? 3.2;
    this.gustStrength = options.gustStrength ?? 1;
    this.uniforms = {
      uWindTime: options.timeUniform ?? { value: 0 },
      uWindDir: { value: new THREE.Vector2(Math.cos(this.baseAngle), Math.sin(this.baseAngle)) },
      uWindGust: { value: 1 }
    };
    this.update(this.uniforms.uWindTime.value);
  }

  get time(): number {
    return this.currentTime;
  }

  /** Global gust envelope at the last update, roughly 0.36 to 1.5. */
  get gust(): number {
    return this.currentGust;
  }

  /** Current unit direction the wind blows toward. Do not mutate. */
  get direction(): THREE.Vector2 {
    return this.uniforms.uWindDir.value;
  }

  /** Pure direction at time t, written into out. No allocation. */
  directionAt(t: number, out: THREE.Vector2): THREE.Vector2 {
    const veer = Math.sin(t * 0.017) * 0.18 + Math.sin(t * 0.0043 + 1.7) * 0.12;
    const angle = this.baseAngle + veer;
    out.set(Math.cos(angle), Math.sin(angle));
    return out;
  }

  /** Pure global gust envelope at time t. */
  gustEnvelopeAt(t: number): number {
    const swing = 0.34 * Math.sin(t * 0.37 + 1.3)
      + 0.20 * Math.sin(t * 0.113)
      + 0.11 * Math.sin(t * 0.91 + 4.0);
    return clamp(0.92 + swing * this.gustStrength, 0.36, 1.50);
  }

  /**
   * Advance the field. Pure function of elapsed seconds, so calling it
   * twice with the same value (world update plus a vegetation group
   * update) is harmless. Writes the shared uniforms in place.
   */
  update(elapsedSeconds: number): number {
    this.currentTime = elapsedSeconds;
    this.currentGust = this.gustEnvelopeAt(elapsedSeconds);
    this.uniforms.uWindTime.value = elapsedSeconds;
    this.uniforms.uWindGust.value = this.currentGust;
    this.directionAt(elapsedSeconds, this.uniforms.uWindDir.value);
    return this.currentGust;
  }

  /**
   * CPU mirror of the shader gust at a world XZ point. Pass your own
   * out object if the result must survive the next sample call; the
   * default scratch is reused, so the hot path allocates nothing.
   */
  sample(x: number, z: number, t: number = this.currentTime, out: WindSample = this.scratch): WindSample {
    const dir = this.directionAt(t, this.dirScratch);
    const along = x * dir.x + z * dir.y;
    const cross = -x * dir.y + z * dir.x;
    const front = along * 0.045 - t * 0.34;
    const crossPhase = cross * 0.021;
    const wave = Math.sin(front) * 0.55
      + Math.sin(front * 2.17 + crossPhase * 1.7) * 0.28
      + Math.sin(crossPhase * 3.1 - t * 0.53) * 0.17;
    const gust = clamp(this.gustEnvelopeAt(t) * (0.74 + 0.50 * wave), 0.08, 1.9);
    const speed = this.baseSpeed * gust;
    // Small crosswind turbulence so particles do not ride rails. The
    // shader bend uses the same cross term family for its side sway.
    const turb = Math.sin(crossPhase * 2.3 - t * 0.71 + front * 0.6) * 0.16 * speed;
    out.x = dir.x * speed - dir.y * turb;
    out.z = dir.y * speed + dir.x * turb;
    out.speed = Math.hypot(out.x, out.z);
    out.gust = gust;
    out.phase = front;
    return out;
  }
}

/**
 * Resolve the field for a vegetation module: an explicit windField
 * wins, otherwise a fresh field adopts the legacy windUniform clock
 * object so existing call sites keep working and keep object identity.
 */
export function resolveWindField(options: {
  windField?: WindField;
  windUniform?: { value: number };
}): WindField {
  if (options.windField) return options.windField;
  return new WindField(
    options.windUniform ? { timeUniform: options.windUniform } : {}
  );
}

// ---------------------------------------------------------------------------
// Shader chunks. WIND_GUST_GLSL is safe in vertex and fragment shaders.
// It declares the three shared uniforms and windGustAt(worldXZ), the
// exact mirror of WindField.sample's gust. Include it once per shader;
// applyWindSway and applyCloudShadow guard against double inclusion.
// ---------------------------------------------------------------------------

export const WIND_GUST_GLSL = /* glsl */ `
uniform float uWindTime;
uniform vec2 uWindDir;
uniform float uWindGust;
float windGustAt(vec2 worldXZ) {
  float front = dot(worldXZ, uWindDir) * 0.045 - uWindTime * 0.34;
  float crossPhase = dot(worldXZ, vec2(-uWindDir.y, uWindDir.x)) * 0.021;
  float wave = sin(front) * 0.55
    + sin(front * 2.17 + crossPhase * 1.7) * 0.28
    + sin(crossPhase * 3.1 - uWindTime * 0.53) * 0.17;
  return clamp(uWindGust * (0.74 + 0.50 * wave), 0.08, 1.9);
}
`;

/**
 * Cloud shadow factor for fragment shaders, to include after
 * WIND_GUST_GLSL. Returns a light multiplier near 1 in clear sky and
 * down to about 0.75 under a passing cloud band. The pattern is
 * anchored to the same traveling frame as the gust fronts: it slides
 * toward uWindDir at the front speed, so a shadow band and the gust
 * that bends the grass arrive together. Scale is broad, cells around
 * 220 m, so it reads as weather over the circuit, not noise on the
 * road. Keep strength subtle; this is shade, not a storm.
 */
export const WIND_CLOUD_SHADOW_GLSL = /* glsl */ `
float windHash(vec2 p) {
  return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}
float windNoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(mix(windHash(i), windHash(i + vec2(1.0, 0.0)), u.x),
             mix(windHash(i + vec2(0.0, 1.0)), windHash(i + vec2(1.0, 1.0)), u.x), u.y);
}
float cloudShadowFactor(vec2 worldXZ) {
  vec2 p = (worldXZ - uWindDir * (uWindTime * 7.6)) * 0.0045;
  float cover = windNoise(p) * 0.58
    + windNoise(p * 2.3 + 17.3) * 0.30
    + windNoise(p * 5.1 + vec2(43.7, 9.2)) * 0.12;
  float band = smoothstep(0.53, 0.79, cover);
  return mix(1.0, 0.75, band);
}
`;

export type WindSwayWeight = "height" | "uv" | "uvX" | "hang" | "cardV";

export interface WindSwayOptions {
  /**
   * Peak bend in local units at weight 1. Direction is corrected into
   * instance local space, magnitude stays local, so existing per
   * material amplitude tuning survives instanced rotation and scale.
   * Trunk bend small (0.015 to 0.03), canopy and leaf larger
   * (0.04 to 0.09), grass 0.05 to 0.12. Default 0.05.
   */
  amp?: number;
  /** Vertical flutter amplitude at weight 1. Default amp times 0.25. */
  flutter?: number;
  /**
   * height: smoothstep(baseHeight, topHeight, local y), for trunks,
   * grass, shrubs. uv: uv.y, card base 0 to tip 1, for leaf cards
   * whose uv is not an atlas rect. cardV: the float cardV attribute,
   * card base 0 to tip 1, for atlas cards whose uv.y is a tile rect
   * and must never double as a wind weight.
   * uvX: uv.x, side pinned cloth such as a flag. hang: local y below
   * zero, top pinned cloth and hanging fringe. Default height.
   */
  weight?: WindSwayWeight;
  baseHeight?: number;
  topHeight?: number;
  /** Weight curve exponent. 2 keeps roots and trunks planted. Default 1. */
  power?: number;
  /** Extra cache key material, for example map versus plain variants. */
  cacheKey?: string;
}

function fmt(v: number): string {
  return v.toFixed(4);
}

/**
 * Vertex sway chunk to inject right after #include <begin_vertex>.
 * Assumes WIND_GUST_GLSL is declared earlier in the shader. The bend
 * is mostly downwind and gust driven, not a symmetric sine: calm air
 * lets the crown settle slightly back, a front pushes it over, and a
 * smaller oscillation rides on top. Per instance phase desynchronises
 * neighbours while the gust front itself stays coherent across the
 * whole corridor.
 */
export function windSwayChunk(options: WindSwayOptions = {}): string {
  const amp = options.amp ?? 0.05;
  const flutter = options.flutter ?? amp * 0.25;
  const weight = options.weight ?? "height";
  const base = options.baseHeight ?? 0.08;
  const top = options.topHeight ?? 1.0;
  const power = options.power ?? 1;
  const weightExpr = weight === "cardV"
    ? "clamp(cardV, 0.0, 1.0)"
    : weight === "uv"
    ? "clamp(uv.y, 0.0, 1.0)"
    : weight === "uvX"
      ? "clamp(uv.x, 0.0, 1.0)"
      : weight === "hang"
        ? "smoothstep(0.0, 1.0, -transformed.y)"
        : `smoothstep(${fmt(base)}, ${fmt(Math.max(top, base + 0.01))}, transformed.y)`;
  return /* glsl */ `
  {
    vec2 windOrigin = (modelMatrix * vec4(position, 1.0)).xz;
    #ifdef USE_INSTANCING
      windOrigin = vec2(instanceMatrix[3][0], instanceMatrix[3][2]);
    #endif
    float windWeight = pow(${weightExpr}, ${fmt(power)});
    float windGust = windGustAt(windOrigin);
    float windPhase = dot(windOrigin, vec2(0.37, 0.53));
    float windBend = windGust * 0.80 - 0.34
      + sin(uWindTime * 1.35 + windPhase) * 0.30 * windGust
      + sin(uWindTime * 2.9 + windPhase * 1.7) * 0.10 * windGust;
    vec2 windPerp = vec2(-uWindDir.y, uWindDir.x);
    vec2 windOffset = (uWindDir * windBend
      + windPerp * sin(uWindTime * 1.02 + windPhase * 1.31) * 0.22 * windGust)
      * windWeight * ${fmt(amp)};
    #ifdef USE_INSTANCING
      // Rotate the world offset direction into instance local space so
      // a randomly rotated tree still bends downwind, not toward its
      // own local +x. Magnitude is preserved, so amp tuning in local
      // units is unchanged.
      float windMag = length(windOffset);
      vec3 windLocal = vec3(
        dot(instanceMatrix[0].xyz, vec3(windOffset.x, 0.0, windOffset.y)),
        0.0,
        dot(instanceMatrix[2].xyz, vec3(windOffset.x, 0.0, windOffset.y)));
      float windLocalLen = length(windLocal.xz);
      if (windLocalLen > 0.00001) {
        transformed.xz += (windLocal.xz / windLocalLen) * windMag;
      }
    #else
      transformed.xz += windOffset;
    #endif
    transformed.y += sin(uWindTime * 2.2 + windPhase * 2.3)
      * windWeight * ${fmt(flutter)} * windGust;
  }`;
}

function uniformsOf(field: WindField | WindUniforms): WindUniforms {
  return field instanceof WindField ? field.uniforms : field;
}

type ShaderHook = THREE.Material["onBeforeCompile"];

/**
 * Wire shared wind sway into any material, chaining whatever
 * onBeforeCompile and customProgramCacheKey it already has instead of
 * replacing them. This is the safe path for materials that already
 * carry grade or translucency injections: the previous hook runs
 * first, then the wind declarations and the begin_vertex sway are
 * added. If the shader already declares the wind uniforms (a hand
 * rolled world material), declarations are not duplicated.
 *
 * Shadow note: sway lives in the color material only. Where a mesh
 * casts with a customDepthMaterial, apply the same chunk there or
 * accept a few centimetres of shadow lag, invisible at chase distance
 * for the amplitudes used here.
 */
export function applyWindSway<T extends THREE.Material>(
  material: T,
  field: WindField | WindUniforms,
  options: WindSwayOptions = {}
): T {
  const uniforms = uniformsOf(field);
  const chunk = windSwayChunk(options);
  const previousCompile: ShaderHook = material.onBeforeCompile;
  const previousKey = material.customProgramCacheKey;
  material.onBeforeCompile = (shader, renderer) => {
    previousCompile.call(material, shader, renderer);
    shader.uniforms.uWindTime = uniforms.uWindTime;
    shader.uniforms.uWindDir = uniforms.uWindDir;
    shader.uniforms.uWindGust = uniforms.uWindGust;
    if (!shader.vertexShader.includes("windGustAt")) {
      const decl = options.weight === "cardV"
        ? "attribute float cardV;\n" : "";
      shader.vertexShader = `${decl}${WIND_GUST_GLSL}\n${shader.vertexShader}`;
    }
    if (shader.vertexShader.includes("#include <begin_vertex>")) {
      shader.vertexShader = shader.vertexShader.replace(
        "#include <begin_vertex>",
        `#include <begin_vertex>\n${chunk}`
      );
    }
  };
  const key = [
    options.weight ?? "height",
    fmt(options.amp ?? 0.05),
    fmt(options.flutter ?? (options.amp ?? 0.05) * 0.25),
    fmt(options.baseHeight ?? 0.08),
    fmt(options.topHeight ?? 1.0),
    fmt(options.power ?? 1),
    options.cacheKey ?? ""
  ].join("-");
  material.customProgramCacheKey = () =>
    `${previousKey ? previousKey.call(material) : material.type}|windSway-${key}`;
  material.needsUpdate = true;
  return material;
}

/**
 * Moving cloud shadow on a lit ground or road material. Chains the
 * existing hooks the same way as applyWindSway, adds a world position
 * varying, and multiplies diffuse by cloudShadowFactor after
 * color_fragment, so vertex colour and map stay intact and only the
 * light level moves. Strength scales the darkening: 1 is the full
 * band down to 0.75, 0.5 halves it. Apply to terrain and road
 * materials, not to foliage cards, which already carry baked shade.
 */
export function applyCloudShadow<T extends THREE.Material>(
  material: T,
  field: WindField | WindUniforms,
  strength: number = 1
): T {
  const uniforms = uniformsOf(field);
  const previousCompile: ShaderHook = material.onBeforeCompile;
  const previousKey = material.customProgramCacheKey;
  material.onBeforeCompile = (shader, renderer) => {
    previousCompile.call(material, shader, renderer);
    shader.uniforms.uWindTime = uniforms.uWindTime;
    shader.uniforms.uWindDir = uniforms.uWindDir;
    shader.uniforms.uWindGust = uniforms.uWindGust;
    if (!shader.vertexShader.includes("vWindWorldPos")) {
      shader.vertexShader = shader.vertexShader
        .replace("#include <common>", "#include <common>\nvarying vec3 vWindWorldPos;")
        .replace("#include <worldpos_vertex>", `#include <worldpos_vertex>
          vWindWorldPos = (modelMatrix *
            #ifdef USE_INSTANCING
              instanceMatrix *
            #endif
            vec4(transformed, 1.0)).xyz;`);
    }
    if (!shader.fragmentShader.includes("cloudShadowFactor")) {
      shader.fragmentShader = shader.fragmentShader
        .replace("#include <common>", `#include <common>
          varying vec3 vWindWorldPos;
          ${WIND_GUST_GLSL}
          ${WIND_CLOUD_SHADOW_GLSL}`)
        .replace("#include <color_fragment>", `#include <color_fragment>
          diffuseColor.rgb *= mix(1.0, cloudShadowFactor(vWindWorldPos.xz), ${fmt(clamp(strength, 0, 1))});`);
    }
  };
  material.customProgramCacheKey = () =>
    `${previousKey ? previousKey.call(material) : material.type}|cloudShadow-${fmt(clamp(strength, 0, 1))}`;
  material.needsUpdate = true;
  return material;
}

// ---------------------------------------------------------------------------
// Ambient wind life: falling leaves, distant birds, dust motes.
//
// Three pooled systems, one draw each, fixed capacity by quality, zero
// allocation in update. Counts are steady state caps, not spawn rates:
// leaves respawn in place around the focus, motes wrap in a box around
// the focus, birds orbit the focus in two loose flocks. Nothing here
// scales with frame rate or session length, and setDensityScale lets a
// frame governor shed particles without rebuilding geometry.
//
// Budget at High: 320 leaf instances (640 triangles, one alphaTest
// draw), 15 birds (about 180 triangles, one draw), 450 point motes
// (one draw). CPU per frame is roughly a thousand simple iterations
// plus one wind sample per leaf and mote. No shadows, no blending
// sort risk: leaves and birds are cutout or opaque, motes are the only
// transparent layer and write no depth.
// ---------------------------------------------------------------------------

export interface AmbientWindLifeOptions {
  quality?: QualityName | string;
  /** Terrain height probe for leaf landing. Pass terrainHeight. */
  heightAt?: (x: number, z: number) => number;
  /** Explicit caps override quality. 0 disables a system. */
  leaves?: number;
  birds?: number;
  motes?: number;
  seed?: number;
}

export interface AmbientWindLifeStats {
  leaves: number;
  birds: number;
  motes: number;
  draws: number;
  trianglesEstimate: number;
  quality: string;
}

export interface AmbientWindLife extends THREE.Group {
  stats: AmbientWindLifeStats;
  /**
   * Advance all systems. Call field.update(elapsed) first in the same
   * frame so bird flap uniforms and CPU samples agree. dt is derived
   * from elapsed when omitted and clamped, so a pause or tab switch
   * never teleports particles.
   */
  update: (elapsedSeconds: number, focus: THREE.Vector3, dt?: number) => void;
  /** Governor hook: 0 to 1 fraction of each cap drawn. No rebuild. */
  setDensityScale: (fraction: number) => void;
  dispose: () => void;
}

const AMBIENT_CAPS: Record<string, { leaves: number; birds: number; motes: number }> = {
  low: { leaves: 90, birds: 0, motes: 120 },
  medium: { leaves: 180, birds: 9, motes: 260 },
  high: { leaves: 320, birds: 15, motes: 450 },
  ultra: { leaves: 460, birds: 21, motes: 650 }
};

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

/** Shaped leaf sprite, painted per pixel. Never an untextured square. */
function leafTexture(): THREE.DataTexture {
  const size = 64;
  const data = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    const v = (y / (size - 1)) * 2 - 1;
    const bend = 0.14 * Math.sin(v * 1.9);
    const halfWidth = 0.60 * Math.pow(Math.max(0, Math.sin(Math.PI * (v + 1) / 2)), 0.75);
    for (let x = 0; x < size; x++) {
      const u = (x / (size - 1)) * 2 - 1;
      const d = halfWidth > 0.001 ? Math.abs(u - bend) / halfWidth : 9;
      const alpha = clamp((1 - d) * 7, 0, 1);
      const vein = Math.abs(u - bend) < 0.035 ? 0.55 : 1;
      const ribs = 0.92 + 0.08 * Math.sin((v * 9 + Math.abs(u - bend) * 4) * Math.PI);
      const tip = (v + 1) / 2;
      const i = (y * size + x) * 4;
      data[i] = Math.round(255 * clamp((0.34 + tip * 0.38) * vein * ribs, 0, 1));
      data[i + 1] = Math.round(255 * clamp((0.42 + tip * 0.30) * vein * ribs, 0, 1));
      data[i + 2] = Math.round(255 * clamp((0.16 + tip * 0.10) * vein, 0, 1));
      data[i + 3] = Math.round(255 * alpha);
    }
  }
  const tex = new THREE.DataTexture(data, size, size);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.generateMipmaps = true;
  tex.needsUpdate = true;
  return tex;
}

/** Soft round mote sprite, radial falloff, shaped alpha. */
function moteTexture(): THREE.DataTexture {
  const size = 32;
  const data = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const dx = (x / (size - 1)) * 2 - 1;
      const dy = (y / (size - 1)) * 2 - 1;
      const r = Math.hypot(dx, dy);
      const a = Math.pow(clamp(1 - r, 0, 1), 1.8);
      const i = (y * size + x) * 4;
      data[i] = 255;
      data[i + 1] = 246;
      data[i + 2] = 224;
      data[i + 3] = Math.round(255 * a);
    }
  }
  const tex = new THREE.DataTexture(data, size, size);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

/** Low poly bird: diamond body, two swept wings, vertex colour only. */
function birdGeometry(count: number): THREE.BufferGeometry {
  const nose: [number, number, number] = [0, 0, 0.62];
  const tail: [number, number, number] = [0, 0.03, -0.58];
  const left: [number, number, number] = [-0.10, 0, 0.02];
  const right: [number, number, number] = [0.10, 0, 0.02];
  const top: [number, number, number] = [0, 0.09, -0.02];
  const bottom: [number, number, number] = [0, -0.07, -0.02];
  const wingRootF: [number, number, number] = [0.08, 0.02, 0.22];
  const wingRootB: [number, number, number] = [0.08, 0.02, -0.30];
  const wingMid: [number, number, number] = [0.58, 0.05, 0.02];
  const wingTip: [number, number, number] = [1.08, 0.10, -0.22];
  const mirror = (p: [number, number, number]): [number, number, number] =>
    [-p[0], p[1], p[2]];
  const tris: Array<[[number, number, number], [number, number, number], [number, number, number]]> = [
    [nose, left, top], [nose, top, right],
    [tail, top, left], [tail, right, top],
    [nose, bottom, left], [nose, right, bottom],
    [tail, left, bottom], [tail, bottom, right],
    [wingRootF, wingMid, wingRootB], [wingMid, wingTip, wingRootB],
    [mirror(wingRootF), mirror(wingRootB), mirror(wingMid)],
    [mirror(wingMid), mirror(wingRootB), mirror(wingTip)]
  ];
  const positions = new Float32Array(tris.length * 9);
  const colors = new Float32Array(tris.length * 9);
  const body: [number, number, number] = [0.20, 0.24, 0.30];
  const wing: [number, number, number] = [0.30, 0.35, 0.42];
  const tip: [number, number, number] = [0.52, 0.56, 0.60];
  tris.forEach((tri, ti) => {
    tri.forEach((p, vi) => {
      const o = ti * 9 + vi * 3;
      positions[o] = p[0];
      positions[o + 1] = p[1];
      positions[o + 2] = p[2];
      const span = clamp(Math.abs(p[0]) / 1.08, 0, 1);
      const base = span > 0.05 ? wing : body;
      colors[o] = base[0] + (tip[0] - base[0]) * span * span;
      colors[o + 1] = base[1] + (tip[1] - base[1]) * span * span;
      colors[o + 2] = base[2] + (tip[2] - base[2]) * span * span;
    });
  });
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  const phases = new Float32Array(count);
  for (let i = 0; i < count; i++) phases[i] = (i * 0.618034) % 1;
  geo.setAttribute("aBirdPhase", new THREE.InstancedBufferAttribute(phases, 1));
  geo.computeVertexNormals();
  return geo;
}

export function createAmbientWindLife(
  field: WindField,
  options: AmbientWindLifeOptions = {}
): AmbientWindLife {
  const quality = String(options.quality ?? "high").toLowerCase();
  const caps = AMBIENT_CAPS[quality] ?? AMBIENT_CAPS.high;
  const leafCap = Math.max(0, Math.floor(options.leaves ?? caps.leaves));
  const birdCap = Math.max(0, Math.floor(options.birds ?? caps.birds));
  const moteCap = Math.max(0, Math.floor(options.motes ?? caps.motes));
  const rng = mulberry(options.seed ?? 20261227);
  const heightAt = options.heightAt;

  const group = new THREE.Group() as AmbientWindLife;
  group.name = "AmbientWindLife";

  const disposables: Array<{ dispose: () => void }> = [];
  const tmpMatrix = new THREE.Matrix4();
  const tmpPos = new THREE.Vector3();
  const tmpQuat = new THREE.Quaternion();
  const tmpEuler = new THREE.Euler(0, 0, 0, "YXZ");
  const tmpScale = new THREE.Vector3(1, 1, 1);
  const tmpColor = new THREE.Color();
  const sampleOut: WindSample = { x: 0, z: 0, speed: 0, gust: 1, phase: 0 };

  // --- falling leaves -------------------------------------------------------
  let leafMesh: THREE.InstancedMesh | null = null;
  const leafPos = new Float32Array(leafCap * 3);
  const leafVel = new Float32Array(leafCap * 3);
  const leafSeed = new Float32Array(leafCap);
  const leafScale = new Float32Array(leafCap);
  const leafLife = new Float32Array(leafCap);
  let leavesSeeded = false;
  // Spawn centre bias, refreshed in update from focus travel: leaves
  // seed ahead of the car and upwind, then drift through the frame.
  // The old field seeded a 55 m disc centred on the car at up to
  // 14 m up, so at speed most of the cap sat behind the camera or
  // above the chase frame and the road ahead read empty.
  let spawnBiasX = 0;
  let spawnBiasZ = 0;

  const respawnLeaf = (i: number, focus: THREE.Vector3, initial: boolean): void => {
    const angle = rng() * Math.PI * 2;
    const radius = 4 + Math.sqrt(rng()) * 38;
    const o = i * 3;
    leafPos[o] = focus.x + spawnBiasX + Math.cos(angle) * radius;
    leafPos[o + 2] = focus.z + spawnBiasZ + Math.sin(angle) * radius;
    const ground = heightAt ? heightAt(leafPos[o], leafPos[o + 2]) : focus.y;
    leafPos[o + 1] = Math.max(ground, focus.y - 4)
      + (initial ? 0.5 + rng() * 8.5 : 3.2 + rng() * 7.3);
    leafVel[o] = 0;
    leafVel[o + 1] = -0.4;
    leafVel[o + 2] = 0;
    leafLife[i] = 8 + rng() * 9;
  };

  if (leafCap > 0) {
    const tex = leafTexture();
    const geo = new THREE.PlaneGeometry(0.19, 0.25);
    const mat = new THREE.MeshStandardMaterial({
      map: tex,
      // Lower cutout plus alpha to coverage: at 0.42 the mip chain
      // ate the leaf shape past about 25 m, so the far half of the
      // field silently vanished instead of reading as drift.
      alphaTest: 0.30,
      alphaToCoverage: true,
      side: THREE.DoubleSide,
      roughness: 0.95,
      metalness: 0,
      envMapIntensity: 0.4,
      emissive: new THREE.Color(0.035, 0.05, 0.014)
    });
    leafMesh = new THREE.InstancedMesh(geo, mat, leafCap);
    leafMesh.name = "WindLeaves";
    leafMesh.frustumCulled = false;
    leafMesh.castShadow = false;
    leafMesh.receiveShadow = false;
    leafMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    for (let i = 0; i < leafCap; i++) {
      leafSeed[i] = rng() * 100;
      leafScale[i] = 0.8 + rng() * 0.9;
      // Green through straw to dry brown, set once. Respawn keeps the
      // tint, so instanceColor never needs a per frame upload.
      const t = rng();
      tmpColor.setRGB(
        0.85 + t * 0.55,
        1.02 - t * 0.28,
        0.58 - t * 0.30
      );
      leafMesh.setColorAt(i, tmpColor);
    }
    if (leafMesh.instanceColor) leafMesh.instanceColor.needsUpdate = true;
    group.add(leafMesh);
    disposables.push(geo, mat, tex);
  }

  // --- birds ----------------------------------------------------------------
  let birdMesh: THREE.InstancedMesh | null = null;
  const birdSlot = new Float32Array(birdCap * 2);
  const birdScale = new Float32Array(birdCap);
  const birdFlock = new Uint8Array(birdCap);
  // Flock membership is a block split, not i percent 2: the old
  // interleave paired flock parity with slot side parity, so each
  // flock was one single file diagonal instead of a V.
  const flockSplit = Math.ceil(birdCap / 2);
  for (let i = 0; i < birdCap; i++) {
    const flock = i < flockSplit ? 0 : 1;
    const j = flock === 0 ? i : i - flockSplit;
    const row = Math.ceil(j / 2);
    const side = j % 2 === 0 ? 1 : -1;
    birdFlock[i] = flock;
    birdSlot[i * 2] = side * row * 3.4;
    birdSlot[i * 2 + 1] = -row * 2.6;
    birdScale[i] = 1.15 + rng() * 0.6;
  }
  if (birdCap > 0) {
    const geo = birdGeometry(birdCap);
    const mat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      side: THREE.DoubleSide,
      roughness: 0.9,
      metalness: 0,
      envMapIntensity: 0.45
    });
    const previousCompile: ShaderHook = mat.onBeforeCompile;
    mat.onBeforeCompile = (shader, renderer) => {
      previousCompile.call(mat, shader, renderer);
      shader.uniforms.uWindTime = field.uniforms.uWindTime;
      shader.vertexShader = `uniform float uWindTime;\nattribute float aBirdPhase;\n${
        shader.vertexShader.replace("#include <begin_vertex>", `#include <begin_vertex>
          {
            float birdSpan = pow(clamp(abs(position.x) / 1.08, 0.0, 1.0), 1.35);
            float birdGlide = 0.20 + 0.80 * pow(
              0.5 + 0.5 * sin(uWindTime * 0.43 + aBirdPhase * 17.0), 2.0);
            transformed.y += sin(uWindTime * 7.2 + aBirdPhase * 6.2831)
              * birdSpan * 0.42 * birdGlide;
            transformed.x *= 1.0 - birdSpan * 0.10 * birdGlide
              * (0.5 + 0.5 * sin(uWindTime * 7.2 + aBirdPhase * 6.2831));
          }`)}`;
    };
    mat.customProgramCacheKey = () => "wind-birds-v1";
    birdMesh = new THREE.InstancedMesh(geo, mat, birdCap);
    birdMesh.name = "WindBirds";
    birdMesh.frustumCulled = false;
    birdMesh.castShadow = false;
    birdMesh.receiveShadow = false;
    birdMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    group.add(birdMesh);
    disposables.push(geo, mat);
  }

  // --- dust motes -------------------------------------------------------------
  let motePoints: THREE.Points | null = null;
  let motePositions: Float32Array | null = null;
  const moteSeed = new Float32Array(moteCap);
  let motesSeeded = false;
  if (moteCap > 0) {
    const tex = moteTexture();
    motePositions = new Float32Array(moteCap * 3);
    for (let i = 0; i < moteCap; i++) moteSeed[i] = rng() * 100;
    const geo = new THREE.BufferGeometry();
    const attr = new THREE.BufferAttribute(motePositions, 3);
    attr.setUsage(THREE.DynamicDrawUsage);
    geo.setAttribute("position", attr);
    const mat = new THREE.PointsMaterial({
      map: tex,
      size: 0.11,
      sizeAttenuation: true,
      transparent: true,
      opacity: 0.40,
      depthWrite: false,
      color: 0xfff2d8
    });
    motePoints = new THREE.Points(geo, mat);
    motePoints.name = "WindMotes";
    motePoints.frustumCulled = false;
    motePoints.renderOrder = 4;
    group.add(motePoints);
    disposables.push(geo, mat, tex);
  }

  const wrapAxis = (value: number, center: number, half: number): number => {
    const size = half * 2;
    let rel = (value - center + half) % size;
    if (rel < 0) rel += size;
    return center + rel - half;
  };

  let lastElapsed: number | null = null;
  let densityScale = 1;
  let prevFocusX: number | null = null;
  let prevFocusZ: number | null = null;
  let focusVelX = 0;
  let focusVelZ = 0;

  group.stats = {
    leaves: leafCap,
    birds: birdCap,
    motes: moteCap,
    draws: (leafCap > 0 ? 1 : 0) + (birdCap > 0 ? 1 : 0) + (moteCap > 0 ? 1 : 0),
    trianglesEstimate: leafCap * 2 + birdCap * 12,
    quality
  };

  group.setDensityScale = (fraction: number): void => {
    densityScale = clamp(fraction, 0, 1);
    if (leafMesh) leafMesh.count = Math.floor(leafCap * densityScale);
    if (birdMesh) birdMesh.count = Math.floor(birdCap * densityScale);
    if (motePoints) {
      motePoints.geometry.setDrawRange(0, Math.floor(moteCap * densityScale));
    }
  };

  group.update = (elapsed: number, focus: THREE.Vector3, dtIn?: number): void => {
    const dt = dtIn !== undefined
      ? clamp(dtIn, 0, 0.05)
      : lastElapsed === null
        ? 1 / 60
        : clamp(elapsed - lastElapsed, 0, 0.05);
    lastElapsed = elapsed;
    const t = elapsed;
    // Smoothed focus travel for leaf seeding. Teleports and respawns
    // clamp out through the speed cap instead of flinging the field.
    if (prevFocusX !== null && prevFocusZ !== null && dt > 0) {
      const blendV = 1 - Math.exp(-dt * 2.2);
      focusVelX += (clamp((focus.x - prevFocusX) / dt, -45, 45) - focusVelX) * blendV;
      focusVelZ += (clamp((focus.z - prevFocusZ) / dt, -45, 45) - focusVelZ) * blendV;
    }
    prevFocusX = focus.x;
    prevFocusZ = focus.z;
    const biasLen = Math.hypot(focusVelX, focusVelZ) * 0.9;
    const biasScale = biasLen > 26 ? 26 / biasLen : 0.9;
    spawnBiasX = focusVelX * biasScale - field.direction.x * 10;
    spawnBiasZ = focusVelZ * biasScale - field.direction.y * 10;

    if (leafMesh) {
      if (!leavesSeeded) {
        for (let i = 0; i < leafCap; i++) respawnLeaf(i, focus, true);
        leavesSeeded = true;
      }
      const active = leafMesh.count;
      const blend = 1 - Math.exp(-dt * 1.8);
      for (let i = 0; i < active; i++) {
        const o = i * 3;
        const seed = leafSeed[i];
        field.sample(leafPos[o], leafPos[o + 2], t, sampleOut);
        const fall = 0.45 + (seed % 1) * 0.35;
        const targetX = sampleOut.x * 0.68 + Math.sin(t * 2.1 + seed) * 0.42;
        const targetY = -fall + Math.sin(t * 3.0 + seed * 2.0) * 0.34;
        const targetZ = sampleOut.z * 0.68 + Math.cos(t * 1.7 + seed * 1.3) * 0.42;
        leafVel[o] += (targetX - leafVel[o]) * blend;
        leafVel[o + 1] += (targetY - leafVel[o + 1]) * blend;
        leafVel[o + 2] += (targetZ - leafVel[o + 2]) * blend;
        leafPos[o] += leafVel[o] * dt;
        leafPos[o + 1] += leafVel[o + 1] * dt;
        leafPos[o + 2] += leafVel[o + 2] * dt;
        leafLife[i] -= dt;
        const dx = leafPos[o] - focus.x;
        const dz = leafPos[o + 2] - focus.z;
        const ground = heightAt ? heightAt(leafPos[o], leafPos[o + 2]) : focus.y - 6;
        if (leafLife[i] <= 0 || dx * dx + dz * dz > 68 * 68
          || leafPos[o + 1] < ground + 0.06) {
          respawnLeaf(i, focus, false);
        }
        tmpPos.set(leafPos[o], leafPos[o + 1], leafPos[o + 2]);
        tmpEuler.set(
          t * (1.1 + (seed % 0.7)) + seed,
          t * 0.9 + seed * 2.0,
          Math.sin(t * 1.6 + seed) * 0.9
        );
        tmpQuat.setFromEuler(tmpEuler);
        const s = leafScale[i];
        tmpScale.set(s, s, s);
        tmpMatrix.compose(tmpPos, tmpQuat, tmpScale);
        leafMesh.setMatrixAt(i, tmpMatrix);
      }
      leafMesh.instanceMatrix.needsUpdate = true;
    }

    if (birdMesh) {
      const active = birdMesh.count;
      for (let i = 0; i < active; i++) {
        const flock = birdFlock[i];
        const theta = t * (flock === 0 ? 0.058 : -0.049) + flock * 2.4;
        const radius = flock === 0 ? 96 : 122;
        const cx = focus.x + Math.cos(theta) * radius;
        const cz = focus.z + Math.sin(theta) * radius;
        const headingX = flock === 0 ? -Math.sin(theta) : Math.sin(theta);
        const headingZ = flock === 0 ? Math.cos(theta) : -Math.cos(theta);
        const sideX = -headingZ;
        const sideZ = headingX;
        const slotSide = birdSlot[i * 2];
        const slotBack = birdSlot[i * 2 + 1];
        tmpPos.set(
          cx + sideX * slotSide + headingX * slotBack,
          focus.y + 34 + flock * 13 + Math.sin(t * 0.6 + i * 1.7) * 2.6,
          cz + sideZ * slotSide + headingZ * slotBack
        );
        tmpEuler.set(
          Math.sin(t * 0.8 + i) * 0.05,
          Math.atan2(headingX, headingZ),
          (flock === 0 ? 1 : -1) * (0.30 + Math.sin(t * 0.5 + i * 1.3) * 0.07)
        );
        tmpQuat.setFromEuler(tmpEuler);
        const s = birdScale[i];
        tmpScale.set(s, s, s);
        tmpMatrix.compose(tmpPos, tmpQuat, tmpScale);
        birdMesh.setMatrixAt(i, tmpMatrix);
      }
      birdMesh.instanceMatrix.needsUpdate = true;
    }

    if (motePoints && motePositions) {
      if (!motesSeeded) {
        for (let i = 0; i < moteCap; i++) {
          const o = i * 3;
          motePositions[o] = focus.x + (rng() * 2 - 1) * 30;
          motePositions[o + 1] = focus.y + 0.3 + rng() * 5.2;
          motePositions[o + 2] = focus.z + (rng() * 2 - 1) * 30;
        }
        motesSeeded = true;
      }
      const active = Math.floor(moteCap * densityScale);
      for (let i = 0; i < active; i++) {
        const o = i * 3;
        const seed = moteSeed[i];
        field.sample(motePositions[o], motePositions[o + 2], t, sampleOut);
        motePositions[o] += (sampleOut.x * 0.36
          + Math.sin(t * 0.9 + seed) * 0.12) * dt;
        motePositions[o + 1] += Math.sin(t * 0.7 + seed * 2.0) * 0.10 * dt;
        motePositions[o + 2] += (sampleOut.z * 0.36
          + Math.cos(t * 0.8 + seed * 1.4) * 0.12) * dt;
        motePositions[o] = wrapAxis(motePositions[o], focus.x, 30);
        motePositions[o + 2] = wrapAxis(motePositions[o + 2], focus.z, 30);
        if (motePositions[o + 1] < focus.y + 0.2) motePositions[o + 1] = focus.y + 5.5;
        if (motePositions[o + 1] > focus.y + 5.8) motePositions[o + 1] = focus.y + 0.3;
      }
      motePoints.geometry.attributes.position.needsUpdate = true;
    }
  };

  group.dispose = (): void => {
    for (const item of disposables) item.dispose();
    group.clear();
  };

  return group;
}
