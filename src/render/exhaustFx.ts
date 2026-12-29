// Original exhaust flame and nitro jet system for Arca Sport.
//
// One reusable module the coordinator attaches per car. Crossed
// additive planes per exhaust tip (three planes at 60 degree steps
// around the exhaust axis) with a scrolling noise distortion shader,
// an HDR gradient from blue white core to amber outer tongue, a
// cyan white shock diamond mode for nitro, a faint heat shimmer ring
// per tip, and ONE pooled PointLight behind the bumper that pulses
// on backfire bangs and holds cyan while nitro burns.
//
// Local space convention matches carView: nose is plus X, tail is
// minus X, up is plus Y, left is minus Z. The group origin sits at
// bumper centre height zero (road level under the car), tips are
// placed by options, flames extend toward minus X. Coordinator:
//
//   const exhaustFx = new ExhaustFxSystem(carView.group, {
//     tips: [{ y: 0.32, z: -0.57 }, { y: 0.32, z: 0.57 }]
//   });
//   exhaustFx.group.position.set(tailX, 0, 0);
//   // per frame:
//   exhaustFx.update(rawDt, renderCar, selectedSpec.exhaustFlame);
//
// renderCar satisfies ExhaustStateLike structurally. When the
// authored Exhaust_L and Exhaust_R nodes land, pass their local
// positions as tips instead of spec fallback coordinates. Retire the
// carView flame group and Effects nitro or spark emitters when this
// is wired, or flames will double up. Ghost cars should not get one.

import * as THREE from "three";

const clamp = (value: number, min: number, max: number): number =>
  Math.max(min, Math.min(max, value));
const clamp01 = (value: number): number => clamp(value, 0, 1);

export interface ExhaustTipSpec {
  /** Longitudinal offset from group origin, metres. Default 0.
   *  Staggered tips keep their own mouth position. */
  x?: number;
  /** Height above road level under the car, metres. */
  y: number;
  /** Lateral offset, minus left, plus right, metres. */
  z: number;
  /** Tip radius in metres. Default 0.055. */
  radius?: number;
}

export interface ExhaustStateLike {
  /** 0 to 1 sim flame flare. Falls back to exhaustPop. */
  exhaustFlame?: number;
  exhaustPop?: number;
  /** 0 to 1 bang pulse, rising edge fires the light pulse. */
  exhaustBang?: number;
  nitroActive?: boolean;
  /** 0 to 1 nitro ramp. */
  boostLevel?: number;
  /** True while bouncing on the rev limiter, if the sim exposes it. */
  atLimiter?: boolean;
  rpm?: number;
  throttlePedal?: number;
}

export interface ExhaustFxOptions {
  tips?: ExhaustTipSpec[];
  /** Flame length scale, usually spec.exhaustFlame. Default 1. */
  tune?: number;
}

/** Flame envelope step: instant attack, fast exponential release, so
 *  a bang flashes hard and a crackle licks smaller. Pure. */
export function exhaustFlameEnvelope(current: number, target: number, dt: number): number {
  const t = clamp01(target);
  if (t > current) return t;
  return Math.max(t, current * Math.exp(-clamp(dt, 0, 0.1) * 11));
}

/** HDR flame gradient at length01 from tip (0) to tongue end (1).
 *  Backfire runs blue white core to amber, nitro runs cyan white to
 *  deep cyan. Values exceed 1.15 near the core so selective bloom
 *  picks the flame up. Written into out as [r, g, b]. Pure. */
export function flameGradientInto(
  out: Float64Array | number[],
  length01: number,
  nitro: number
): void {
  const t = clamp01(length01);
  const n = clamp01(nitro);
  // Backfire: core (0.7, 0.9, 1.0) x 2.5 to amber (1.0, 0.42, 0.05) x 1.8.
  const br = 1.75 + (1.8 - 1.75) * t;
  const bg = 2.25 + (0.756 - 2.25) * t;
  const bb = 2.5 + (0.09 - 2.5) * t;
  // Nitro: white cyan core to saturated cyan jet.
  const nr = 2.4 + (0.16 - 2.4) * t;
  const ng = 2.7 + (0.72 - 2.7) * t;
  const nb = 2.9 + (1.0 - 2.9) * t;
  out[0] = br + (nr - br) * n;
  out[1] = bg + (ng - bg) * n;
  out[2] = bb + (nb - bb) * n;
}

/** Shock diamond brightness along a nitro jet: periodic compression
 *  bands that fade down the jet. Pure, mirrored in the shader. */
export function shockDiamond(length01: number): number {
  const t = clamp01(length01);
  return Math.pow(0.5 + 0.5 * Math.sin(t * 34.0), 3) * (1 - t) * 0.9;
}

const FLAME_VERTEX = [
  "attribute float aTip;",
  "attribute float aSeed;",
  "uniform float uTime;",
  "uniform float uIntensity;",
  "uniform vec4 uTipPulse;",
  "varying vec2 vUv;",
  "varying float vTip;",
  "varying float vSeed;",
  "varying float vPulse;",
  "float hash(float n) { return fract(sin(n) * 43758.5453); }",
  "void main() {",
  "  vUv = uv;",
  "  vTip = aTip;",
  "  vSeed = aSeed;",
  "  float pulse = aTip < 0.5 ? uTipPulse.x : aTip < 1.5 ? uTipPulse.y :",
  "    aTip < 2.5 ? uTipPulse.z : uTipPulse.w;",
  "  vPulse = pulse;",
  "  vec3 pos = position;",
  // Scrolling value noise distortion, stronger toward the tongue
  // end so the root stays planted in the tip and the tail whips.
  "  float along = uv.x;",
  "  float n1 = hash(floor(along * 7.0 - uTime * 26.0 + aSeed * 19.0));",
  "  float n2 = hash(floor(along * 13.0 - uTime * 41.0 + aSeed * 7.0));",
  "  float whip = (n1 - 0.5) * 0.10 + (n2 - 0.5) * 0.05;",
  "  pos.y += whip * along * along * uIntensity;",
  "  pos.z += whip * 0.7 * along * uIntensity;",
  "  gl_Position = projectionMatrix * modelViewMatrix * vec4(pos, 1.0);",
  "}"
].join("\n");

const FLAME_FRAGMENT = [
  "uniform float uTime;",
  "uniform float uIntensity;",
  "uniform float uNitro;",
  "varying vec2 vUv;",
  "varying float vTip;",
  "varying float vSeed;",
  "varying float vPulse;",
  "void main() {",
  "  float along = vUv.x;",
  "  float across = abs(vUv.y * 2.0 - 1.0);",
  // Tapered tongue: wide at the root, pinched to a point, with a
  // ragged noise edge so it never reads as a flat triangle.
  "  float width = mix(1.0, 0.06, pow(along, 0.72));",
  "  float ragged = 0.82 + 0.18 * sin(along * 46.0 - uTime * 68.0 + vSeed * 31.0);",
  "  float body = smoothstep(width * ragged, width * 0.25, across);",
  "  float fade = pow(1.0 - along, 1.35);",
  "  float flicker = 0.86 + 0.14 * sin(uTime * 97.0 + vSeed * 40.0)",
  "    + 0.07 * sin(uTime * 151.0 + vTip * 9.0);",
  "  float strength = uIntensity * (0.55 + 0.65 * vPulse) * flicker;",
  "  float a = body * fade * strength;",
  "  if (a < 0.004) discard;",
  // HDR gradient, mirrored by flameGradientInto for tests. Core
  // values sit well over the 1.15 bloom threshold, tongue cools to
  // amber. Nitro shifts the whole jet cyan white.
  "  vec3 backfire = mix(vec3(1.75, 2.25, 2.5), vec3(1.8, 0.756, 0.09), along);",
  "  vec3 nitroCol = mix(vec3(2.4, 2.7, 2.9), vec3(0.16, 0.72, 1.0), along);",
  "  vec3 col = mix(backfire, nitroCol, uNitro);",
  // Shock diamonds: compression bands down the nitro jet.
  "  float diamond = pow(0.5 + 0.5 * sin(along * 34.0), 3.0) * (1.0 - along);",
  "  col += vec3(0.5, 0.85, 1.0) * diamond * uNitro * 1.4;",
  "  gl_FragColor = vec4(col * a, a);",
  "}"
].join("\n");

/**
 * Pooled light intensity for a bang pulse and nitro blend. Bang
 * peaks at 4.0 orange, nitro holds cyan at 3.2, whichever is
 * stronger. Pure, mirrored by update.
 */
export function exhaustLightIntensity(
  lightPulse: number,
  nitroBlend: number
): number {
  const pulse = clamp01(lightPulse);
  const nitro = clamp01(nitroBlend);
  return nitro > 0.35
    ? Math.max(pulse * 4.0, nitro * 3.2)
    : pulse * pulse * 4.0;
}

const MAX_TIPS = 4;
const PLANES_PER_TIP = 3;

export class ExhaustFxSystem {
  readonly group = new THREE.Group();
  /** The one pooled light. Coordinator must not add another. */
  readonly light: THREE.PointLight;
  readonly tipCount: number;
  /** Flame mesh plus merged heat rings. The pooled light is not
   *  a draw call, and no other emitter lives in this module. */
  readonly drawCalls = 2;
  /** Live flame intensity 0 to 1, for metrics. */
  intensity = 0;
  /** Live nitro blend 0 to 1, for metrics. */
  nitroBlend = 0;

  private readonly parent: THREE.Object3D | null;
  private readonly mesh: THREE.Mesh;
  private readonly geometry: THREE.BufferGeometry;
  private readonly material: THREE.ShaderMaterial;
  private readonly ringMesh: THREE.Mesh;
  private readonly ringMaterial: THREE.MeshBasicMaterial;
  private readonly tipPulse = new Float32Array(MAX_TIPS);
  private tune: number;
  private time = 0;
  private lastBang = 0;
  private limiterTip = 0;
  private limiterTimer = 0;
  private lightPulse = 0;
  private disposed = false;

  constructor(parent: THREE.Object3D | null, options: ExhaustFxOptions = {}) {
    this.parent = parent;
    this.tune = clamp(options.tune ?? 1, 0.4, 2);
    const tips = (options.tips && options.tips.length > 0
      ? options.tips
      : [{ y: 0.32, z: -0.57 }, { y: 0.32, z: 0.57 }]).slice(0, MAX_TIPS);
    this.tipCount = tips.length;

    // Crossed planes per tip merged into one geometry, one draw call.
    // Plane local axes: length along minus X from the tip, width
    // across, rotated around X in 60 degree steps.
    const vertsPerPlane = 4;
    const planeCount = tips.length * PLANES_PER_TIP;
    const positions = new Float32Array(planeCount * vertsPerPlane * 3);
    const uvs = new Float32Array(planeCount * vertsPerPlane * 2);
    const tipAttr = new Float32Array(planeCount * vertsPerPlane);
    const seedAttr = new Float32Array(planeCount * vertsPerPlane);
    const index = new Uint32Array(planeCount * 6);
    let vp = 0;
    for (let t = 0; t < tips.length; t++) {
      const tip = tips[t];
      const radius = tip.radius ?? 0.055;
      const halfWidth = radius * 2.1;
      for (let plane = 0; plane < PLANES_PER_TIP; plane++) {
        const angle = (plane / PLANES_PER_TIP) * Math.PI;
        const cy = Math.cos(angle);
        const cz = Math.sin(angle);
        const v = vp * vertsPerPlane;
        // Root pair at the tip mouth, end pair one metre back. The
        // group scale in update stretches length with intensity.
        const tipX = tip.x ?? 0;
        const corners: Array<[number, number, number, number]> = [
          [tipX, -halfWidth, 0, 0],
          [tipX, halfWidth, 0, 1],
          [tipX - 1, -halfWidth, 1, 0],
          [tipX - 1, halfWidth, 1, 1]
        ];
        for (let k = 0; k < vertsPerPlane; k++) {
          const [lx, across, u, vCoord] = corners[k];
          positions[(v + k) * 3] = lx;
          positions[(v + k) * 3 + 1] = tip.y + across * cy;
          positions[(v + k) * 3 + 2] = tip.z + across * cz;
          uvs[(v + k) * 2] = u;
          uvs[(v + k) * 2 + 1] = vCoord;
          tipAttr[v + k] = t;
          seedAttr[v + k] = (t * 0.37 + plane * 0.61) % 1;
        }
        index.set([v, v + 1, v + 2, v + 1, v + 3, v + 2], vp * 6);
        vp++;
      }
    }
    this.geometry = new THREE.BufferGeometry();
    this.geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    this.geometry.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
    this.geometry.setAttribute("aTip", new THREE.BufferAttribute(tipAttr, 1));
    this.geometry.setAttribute("aSeed", new THREE.BufferAttribute(seedAttr, 1));
    this.geometry.setIndex(new THREE.BufferAttribute(index, 1));
    this.geometry.boundingSphere = new THREE.Sphere(new THREE.Vector3(-0.5, 0.3, 0), 3);
    this.material = new THREE.ShaderMaterial({
      vertexShader: FLAME_VERTEX,
      fragmentShader: FLAME_FRAGMENT,
      uniforms: {
        uTime: { value: 0 },
        uIntensity: { value: 0 },
        uNitro: { value: 0 },
        uTipPulse: { value: new THREE.Vector4(0, 0, 0, 0) }
      },
      transparent: true,
      depthWrite: false,
      depthTest: true,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide
    });
    this.mesh = new THREE.Mesh(this.geometry, this.material);
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 11;
    this.mesh.visible = false;
    this.group.add(this.mesh);

    // Heat shimmer rings: faint additive torus per tip, merged
    // into one geometry so four tips still cost one draw call.
    // Pulsing with exhaust heat so a hot tip reads between pops.
    this.ringMaterial = new THREE.MeshBasicMaterial({
      color: 0xff9a4a,
      transparent: true,
      opacity: 0,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide
    });
    {
      let vertCount = 0;
      let indexCount = 0;
      const parts: THREE.BufferGeometry[] = [];
      for (const tip of tips) {
        const radius = tip.radius ?? 0.055;
        const ring = new THREE.TorusGeometry(radius * 1.25, radius * 0.22, 6, 18);
        const matrix = new THREE.Matrix4()
          .makeRotationY(Math.PI / 2)
          .setPosition((tip.x ?? 0) - 0.03, tip.y, tip.z);
        ring.applyMatrix4(matrix);
        parts.push(ring);
        vertCount += ring.getAttribute("position").count;
        indexCount += ring.getIndex()?.count ?? 0;
      }
      const positions = new Float32Array(vertCount * 3);
      const normals = new Float32Array(vertCount * 3);
      const uvs = new Float32Array(vertCount * 2);
      const index = new Uint32Array(indexCount);
      let vOffset = 0;
      let iOffset = 0;
      for (const part of parts) {
        const pos = part.getAttribute("position");
        positions.set(pos.array as Float32Array, vOffset * 3);
        normals.set(
          part.getAttribute("normal").array as Float32Array, vOffset * 3);
        uvs.set(part.getAttribute("uv").array as Float32Array, vOffset * 2);
        const partIndex = part.getIndex();
        if (partIndex) {
          for (let i = 0; i < partIndex.count; i++) {
            index[iOffset + i] = partIndex.getX(i) + vOffset;
          }
          iOffset += partIndex.count;
        }
        vOffset += pos.count;
        part.dispose();
      }
      const ringGeometry = new THREE.BufferGeometry();
      ringGeometry.setAttribute(
        "position", new THREE.BufferAttribute(positions, 3));
      ringGeometry.setAttribute(
        "normal", new THREE.BufferAttribute(normals, 3));
      ringGeometry.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
      ringGeometry.setIndex(new THREE.BufferAttribute(index, 1));
      ringGeometry.boundingSphere =
        new THREE.Sphere(new THREE.Vector3(-0.1, 0.3, 0), 3);
      this.ringMesh = new THREE.Mesh(ringGeometry, this.ringMaterial);
      this.ringMesh.frustumCulled = false;
      this.ringMesh.renderOrder = 11;
      this.ringMesh.visible = false;
      this.group.add(this.ringMesh);
    }

    // One pooled light behind the bumper. Decay 2, distance 4.5 m.
    // Bang pulse peaks at 4.0, nitro holds cyan at 3.2.
    this.light = new THREE.PointLight(0xff8a3a, 0, 4.5, 2);
    const midY = tips.reduce((sum, tip) => sum + tip.y, 0) / tips.length;
    this.light.position.set(-0.45, midY, 0);
    this.group.add(this.light);

    if (parent) parent.add(this.group);
  }

  setTune(tune: number): void {
    this.tune = clamp(tune, 0.4, 2);
  }

  /** Manual bang, for events the state pulse does not carry. */
  triggerBang(strength: number): void {
    const s = clamp01(strength);
    this.intensity = Math.max(this.intensity, s);
    this.lightPulse = Math.max(this.lightPulse, s);
    for (let t = 0; t < this.tipCount; t++) {
      this.tipPulse[t] = Math.max(this.tipPulse[t], s);
    }
  }

  update(dt: number, state: ExhaustStateLike): void {
    if (this.disposed) return;
    const step = clamp(dt, 0, 0.1);
    this.time += step;

    const nitroTarget = state.nitroActive
      ? clamp01(0.45 + 0.55 * (state.boostLevel ?? 1))
      : 0;
    this.nitroBlend += (nitroTarget - this.nitroBlend) *
      (1 - Math.exp(-step * (nitroTarget > this.nitroBlend ? 9 : 5)));

    const flameTarget = clamp01(state.exhaustFlame ?? state.exhaustPop ?? 0);
    const nitroFlame = state.nitroActive
      ? (0.42 + 0.3 * (state.boostLevel ?? 1)) *
        (0.9 + 0.1 * Math.sin(this.time * 71))
      : 0;
    this.intensity = exhaustFlameEnvelope(
      this.intensity, Math.max(flameTarget, nitroFlame), step);

    // Bang rising edge: light pulse plus every tip firing together.
    const bang = clamp01(state.exhaustBang ?? 0);
    if (bang > 0.22 && bang > this.lastBang + 0.08) {
      this.lightPulse = Math.max(this.lightPulse, bang);
      for (let t = 0; t < this.tipCount; t++) {
        this.tipPulse[t] = Math.max(this.tipPulse[t], bang);
      }
    }
    this.lastBang = bang;

    // Rev limiter bounce: rapid alternating tip pops.
    if (state.atLimiter) {
      this.limiterTimer -= step;
      if (this.limiterTimer <= 0) {
        this.limiterTimer = 0.055;
        this.limiterTip = (this.limiterTip + 1) % this.tipCount;
        this.tipPulse[this.limiterTip] = 1;
        this.intensity = Math.max(this.intensity, 0.55);
        this.lightPulse = Math.max(this.lightPulse, 0.5);
      }
    }

    const decay = Math.exp(-step * 13);
    this.lightPulse *= decay;
    for (let t = 0; t < MAX_TIPS; t++) this.tipPulse[t] *= decay;

    const shown = this.intensity;
    const visible = shown > 0.025;
    this.mesh.visible = visible;
    if (visible) {
      // Length stretches with intensity and per car tune, width
      // follows less so a bang reads as a jet, not a balloon.
      const flicker = 0.9 + 0.16 * Math.sin(this.time * 97) +
        0.07 * Math.sin(this.time * 151);
      // Length only: tip positions are baked into the geometry, so
      // scaling Y or Z would drag the flame roots off the tips.
      // Width reads through the shader body taper instead.
      this.mesh.scale.set(
        (0.22 + shown * 1.05 * flicker) * this.tune *
          (1 + this.nitroBlend * 0.35),
        1,
        1
      );
      this.material.uniforms.uTime.value = this.time;
      this.material.uniforms.uIntensity.value = shown;
      this.material.uniforms.uNitro.value = this.nitroBlend;
      const pulse = this.material.uniforms.uTipPulse.value as THREE.Vector4;
      pulse.set(this.tipPulse[0], this.tipPulse[1], this.tipPulse[2], this.tipPulse[3]);
    }

    // Heat ring follows flame heat with a slow breathing pulse.
    const heat = clamp01(shown * 0.8 + this.nitroBlend * 0.4);
    this.ringMaterial.opacity = heat * 0.16 *
      (0.75 + 0.25 * Math.sin(this.time * 23));
    this.ringMaterial.color.setHex(this.nitroBlend > 0.5 ? 0x2ab8ff : 0xff9a4a);
    // Merged rings pulse by opacity only. Scaling the merged
    // mesh around the group origin would drag ring centres off
    // their tips.
    this.ringMesh.visible = heat > 0.04;

    // Pooled light: bang pulse orange to 4.0, nitro cyan hold 3.2.
    this.light.color.setHex(this.nitroBlend > 0.35 ? 0x2ab8ff : 0xff8a3a);
    this.light.intensity = exhaustLightIntensity(
      this.lightPulse, this.nitroBlend);
  }

  clear(): void {
    this.intensity = 0;
    this.nitroBlend = 0;
    this.lightPulse = 0;
    this.tipPulse.fill(0);
    this.mesh.visible = false;
    this.light.intensity = 0;
    this.ringMesh.visible = false;
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    if (this.parent) this.parent.remove(this.group);
    this.geometry.dispose();
    this.material.dispose();
    this.ringMesh.geometry.dispose();
    this.ringMaterial.dispose();
  }
}
