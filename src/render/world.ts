import * as THREE from "three";
import {
  ROAD_HALF_WIDTH,
  TRACK_LENGTH,
  TRACK_SAMPLES,
  heightOnTrack,
  sampleAtDistance,
  type TrackSample
} from "../sim/track.js";
import type { QualityProfile } from "../sim/quality.js";
import {
  buildEnvironmentTexture,
  buildWorldTextures,
  type AtlasRect,
  type SurfaceSet,
  type WorldTextures
} from "./textures.js";
import {
  GeoBatch,
  basaltClusterGeo,
  broadleafGeo,
  clamp,
  coffeeHedgeGeo,
  composeMatrix,
  coneGeo,
  discGeo,
  displacedBlob,
  farCanopyGeo,
  fbm2,
  flowerGeo,
  grassTuftGeo,
  guardrailGeo,
  hullGeo,
  lampGeo,
  barrelGeo,
  lerp,
  mulberry,
  palmGeo,
  pineGeo,
  prismGeo,
  rockGeo,
  shrubGeo,
  smoothstep,
  tireStackGeo,
  valueNoise2
} from "./worldGeometry.js";

// Karang Selatan world rendering. The circuit runs harbor straight, estuary
// bridge, basalt switchbacks, coffee and pine highland, lighthouse hairpin,
// then the rocky west coast back to spawn. Everything is procedural and
// original: canvas PBR textures, merged vertex colored batches and regional
// instanced chunks with a far canopy LOD, so the first minute at spawn and
// the lighthouse hairpin read as a serious coastal volcanic circuit while
// High stays inside its draw and triangle budget.

type WorldQuality = QualityProfile & {
  grassScale?: number;
  drawDistance?: number;
  reflectionTier?: number;
  postTier?: number;
};

const CHUNKS = 14;
const BRIDGE_A = 0.16;
const BRIDGE_B = 0.255;
const SUN_DIR = new THREE.Vector3(-0.58, 0.47, 0.37).normalize();
const FOG_COLOR = new THREE.Color(0xcbd2bf);

interface NearestTrack { sample: TrackSample; distance: number; lateral: number }

const TRACK_GRID = new Map<number, TrackSample[]>();
for (let i = 0; i < TRACK_SAMPLES.length; i += 3) {
  const sample = TRACK_SAMPLES[i];
  const key = (Math.floor(sample.x / 40) + 64) * 256 + (Math.floor(sample.z / 40) + 64);
  const list = TRACK_GRID.get(key) ?? [];
  list.push(sample);
  TRACK_GRID.set(key, list);
}

function nearestTrackCoarse(x: number, z: number, forTerrain = false): NearestTrack {
  let best = TRACK_SAMPLES[0];
  let bestDistance = Number.POSITIVE_INFINITY;
  let bestScore = Number.POSITIVE_INFINITY;
  const cellX = Math.floor(x / 40);
  const cellZ = Math.floor(z / 40);
  for (let gx = cellX - 3; gx <= cellX + 3; gx++) {
    for (let gz = cellZ - 3; gz <= cellZ + 3; gz++) {
      const list = TRACK_GRID.get((gx + 64) * 256 + (gz + 64));
      if (!list) continue;
      for (const sample of list) {
        const distance = Math.hypot(x - sample.x, z - sample.z);
        // Near switchbacks two road levels can both be close. For terrain
        // grading the lower road must win, or the upper segment grows a soil
        // wedge across the lower ribbon.
        const score = forTerrain && distance < 95 ? sample.y + distance * 0.55 : distance;
        if (score < bestScore) {
          bestScore = score;
          bestDistance = distance;
          best = sample;
        }
      }
    }
  }
  if (!Number.isFinite(bestDistance)) {
    for (let i = 0; i < TRACK_SAMPLES.length; i += 10) {
      const sample = TRACK_SAMPLES[i];
      const distance = Math.hypot(x - sample.x, z - sample.z);
      if (distance < bestDistance) {
        bestDistance = distance;
        best = sample;
      }
    }
  }
  const lateral = (x - best.x) * best.nx + (z - best.z) * best.nz;
  return { sample: best, distance: bestDistance, lateral };
}

// The estuary runs from the highland foothills under the bridge mid span to
// the sea east of the harbor. Its centerline drives terrain carving, foam
// placement in the sea shader and planting exclusion.
const bridgeMid = sampleAtDistance(TRACK_LENGTH * ((BRIDGE_A + BRIDGE_B) / 2));
const estuaryDir = (() => {
  let nx = bridgeMid.nx;
  let nz = bridgeMid.nz;
  if (nx < 0) {
    nx = -nx;
    nz = -nz;
  }
  return { x: nx, z: nz };
})();
const ESTUARY_POINTS = [
  { x: bridgeMid.x - estuaryDir.x * 175 + 26, z: bridgeMid.z - estuaryDir.z * 175 - 42 },
  { x: bridgeMid.x, z: bridgeMid.z },
  { x: bridgeMid.x + estuaryDir.x * 360, z: bridgeMid.z + estuaryDir.z * 360 }
];

function distToSegment(px: number, pz: number, a: { x: number; z: number }, b: { x: number; z: number }): number {
  const abx = b.x - a.x;
  const abz = b.z - a.z;
  const t = clamp(((px - a.x) * abx + (pz - a.z) * abz) / Math.max(1, abx * abx + abz * abz), 0, 1);
  return Math.hypot(px - (a.x + abx * t), pz - (a.z + abz * t));
}

export function estuaryDistance(x: number, z: number): number {
  return Math.min(
    distToSegment(x, z, ESTUARY_POINTS[0], ESTUARY_POINTS[1]),
    distToSegment(x, z, ESTUARY_POINTS[1], ESTUARY_POINTS[2])
  );
}

// Lighthouse spur on the outside of the highland hairpin.
const hairpinSample = sampleAtDistance(TRACK_LENGTH * 0.605);
const lighthouseSide = hairpinSample.curvature > 0 ? -1 : 1;
const LIGHTHOUSE_POS = {
  x: hairpinSample.x + hairpinSample.nx * lighthouseSide * 34,
  z: hairpinSample.z + hairpinSample.nz * lighthouseSide * 34,
  y: hairpinSample.y - 2.5
};

export function terrainHeight(x: number, z: number): number {
  const radial = Math.hypot((x - 30) / 600, (z + 30) / 580);
  const island = smoothstep(1.05, 0.82, radial);
  const massif =
    122 * Math.exp(-(((x + 170) ** 2) + ((z + 480) ** 2)) / (2 * 300 ** 2)) +
    78 * Math.exp(-(((x - 310) ** 2) + ((z + 440) ** 2)) / (2 * 260 ** 2)) +
    48 * Math.exp(-(((x + 450) ** 2) + ((z + 220) ** 2)) / (2 * 230 ** 2));
  const hills = (fbm2(x * 0.006 + 9, z * 0.006 - 4, 3) - 0.5) * 30 + (fbm2(x * 0.02, z * 0.02, 2) - 0.5) * 7;
  let height = -4.5 + island * (6 + massif + hills);
  // Harbor plain south of the start straight, then open sea.
  const harbor = smoothstep(365, 255, z) * smoothstep(440, 250, Math.abs(x + 10)) * smoothstep(80, 165, z);
  height = lerp(height, 0.9, harbor * 0.88);
  height = lerp(height, -4.2, smoothstep(352, 430, z));
  height = lerp(height, -4.2, smoothstep(478, 590, x));
  // Lighthouse pad on its basalt spur.
  const lhDist = Math.hypot(x - LIGHTHOUSE_POS.x, z - LIGHTHOUSE_POS.z);
  height = lerp(height, LIGHTHOUSE_POS.y, smoothstep(34, 15, lhDist) * 0.9);

  // Grade cut and fill slopes to the road. Cuts blend over a shorter run so
  // the hillside face stays steep enough to read as excavated basalt, fills
  // feather out wider so the downhill shoulder feels built up.
  const near = nearestTrackCoarse(x, z, true);
  const roadHeight = near.sample.y - 0.22 - Math.max(0, near.distance - 10) * 0.055;
  const blendRange = height > roadHeight ? 31 : 54;
  height = lerp(height, roadHeight, smoothstep(blendRange, 10.5, near.distance));
  // The estuary channel wins over road grading so the bridge truly spans
  // water and mud banks instead of a filled causeway.
  const channel = smoothstep(60, 25, estuaryDistance(x, z));
  if (channel > 0) height = lerp(height, -3.1, channel * 0.97);
  // Hard cap beside the true nearest ribbon so a terrain triangle graded for
  // an upper switchback can never slice across the lower road.
  const nearest = nearestTrackCoarse(x, z);
  if (nearest.distance < 27) {
    const cap = nearest.sample.y - 0.16 + Math.max(0, nearest.distance - 9) * 0.24;
    height = Math.min(height, cap);
  }
  return height;
}

function sampleAtFraction(fraction: number): TrackSample {
  return sampleAtDistance(TRACK_LENGTH * (((fraction % 1) + 1) % 1));
}

function chunkOfFraction(fraction: number): number {
  return Math.floor((((fraction % 1) + 1) % 1) * CHUNKS) % CHUNKS;
}

interface InstanceSpec {
  x: number;
  y: number;
  z: number;
  scale: number;
  scaleY?: number;
  rot: number;
  color?: THREE.Color;
  chunk: number;
}

interface Chunk {
  index: number;
  center: THREE.Vector3;
  near: THREE.Group;
  far: THREE.Group;
  props: THREE.Group;
  propBatch: GeoBatch;
  atlasBatch: GeoBatch;
  grassMeshes: THREE.InstancedMesh[];
  casters: THREE.Object3D[];
  nearTris: number;
  farTris: number;
  propTris: number;
}

function geometryTris(geo: THREE.BufferGeometry): number {
  const count = geo.index ? geo.index.count : (geo.attributes.position as THREE.BufferAttribute).count;
  return count / 3;
}

export class World {
  readonly group = new THREE.Group();
  readonly sun: THREE.DirectionalLight;
  readonly environmentTexture: THREE.Texture;
  readonly fog: THREE.Fog;

  private textures: WorldTextures;
  private chunks: Chunk[] = [];
  private qualityMeshes: Array<{ mesh: THREE.InstancedMesh; full: number; kind: "veg" | "grass" }> = [];
  private windUniform = { value: 0 };
  private seaUniforms: Record<string, THREE.IUniform>;
  private sky: THREE.Mesh;
  private cloudGroup = new THREE.Group();
  private lighthouseLamp: THREE.MeshStandardMaterial;
  private lighthouseBeam = new THREE.Group();
  private boats: Array<{ group: THREE.Group; baseY: number; phase: number }> = [];
  private craneLoad: THREE.Group | null = null;
  private puddleMaterial: THREE.MeshStandardMaterial;
  private drawDistance = 520;
  private nearRadius = 374;
  private farRadius = 610;
  private propsRadius = 630;
  private grassRadius = 322;
  private shadowDistance = 145;
  private tmpVec = new THREE.Vector3();

  // Materials
  private vegMaterial: THREE.MeshStandardMaterial;
  private grassMaterial: THREE.MeshStandardMaterial;
  private propMaterial: THREE.MeshStandardMaterial;
  private atlasMaterial: THREE.MeshStandardMaterial;
  private steelMaterial: THREE.MeshStandardMaterial;
  private contactMaterial: THREE.MeshBasicMaterial;
  private lampHeadMaterial: THREE.MeshBasicMaterial;

  constructor(profile: QualityProfile) {
    const quality = profile as WorldQuality;
    this.textures = buildWorldTextures(quality.anisotropy);
    this.environmentTexture = buildEnvironmentTexture();
    this.fog = new THREE.Fog(FOG_COLOR.getHex(), 400, 1750);
    this.group.userData.fog = this.fog;

    this.vegMaterial = this.windMaterial(0.055, 6.5, { roughness: 0.96, side: THREE.DoubleSide });
    this.grassMaterial = this.windMaterial(0.16, 0.85, { roughness: 0.98, side: THREE.DoubleSide });
    this.propMaterial = new THREE.MeshStandardMaterial({
      vertexColors: true, roughness: 0.84, metalness: 0.04, envMapIntensity: 0.4
    });
    this.atlasMaterial = new THREE.MeshStandardMaterial({
      map: this.textures.atlas, vertexColors: true, roughness: 0.78, metalness: 0.03,
      envMapIntensity: 0.45, side: THREE.DoubleSide
    });
    this.steelMaterial = new THREE.MeshStandardMaterial({
      vertexColors: true, roughness: 0.46, metalness: 0.55, envMapIntensity: 0.7
    });
    this.contactMaterial = new THREE.MeshBasicMaterial({
      color: 0x141a10, transparent: true, opacity: 0.30, depthWrite: false,
      polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1
    });
    this.lampHeadMaterial = new THREE.MeshBasicMaterial({ color: 0xffd9a0 });
    this.puddleMaterial = new THREE.MeshStandardMaterial({
      color: 0x4d6672, roughness: 0.08, metalness: 0.0, transparent: true, opacity: 0.55,
      envMapIntensity: 1.6, polygonOffset: true, polygonOffsetFactor: -3, polygonOffsetUnits: -3
    });

    this.sky = this.buildSky();
    this.group.add(this.sky);
    const hemisphere = new THREE.HemisphereLight(0xc4dfee, 0x5f6b48, 1.12);
    this.group.add(hemisphere);
    this.sun = new THREE.DirectionalLight(0xffd9a3, 3.05);
    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(quality.shadowMap, quality.shadowMap);
    this.sun.shadow.camera.near = 20;
    this.sun.shadow.camera.far = 620;
    this.sun.shadow.bias = -0.00022;
    this.sun.shadow.normalBias = 0.38;
    this.group.add(this.sun);
    this.group.add(this.sun.target);

    const sea = this.buildSea();
    this.seaUniforms = (sea.material as THREE.ShaderMaterial).uniforms;
    this.group.add(sea);
    this.group.add(this.buildTerrain());
    this.buildRoad();
    this.initChunks();
    this.buildVegetation();
    this.buildBarriersAndSigns();
    this.buildBridge();
    this.buildHarbor();
    this.buildVillages();
    this.lighthouseLamp = this.buildLighthouse();
    this.buildBackdrop();
    this.finalizeChunks();
    this.computeStats();
    this.setQuality(profile);
  }

  // -------------------------------------------------------------------------
  // Materials and atmosphere
  // -------------------------------------------------------------------------

  private windMaterial(
    strength: number,
    topHeight: number,
    options: { roughness: number; side?: THREE.Side }
  ): THREE.MeshStandardMaterial {
    const material = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: options.roughness,
      metalness: 0,
      envMapIntensity: 0.32,
      side: options.side ?? THREE.FrontSide
    });
    const uniform = this.windUniform;
    material.onBeforeCompile = (shader) => {
      shader.uniforms.uWindTime = uniform;
      shader.vertexShader = `uniform float uWindTime;\n${shader.vertexShader.replace(
        "#include <begin_vertex>",
        `#include <begin_vertex>
        #ifdef USE_INSTANCING
          float windPhase = instanceMatrix[3][0] * 0.11 + instanceMatrix[3][2] * 0.13;
        #else
          float windPhase = 0.0;
        #endif
        float windAmt = smoothstep(0.15, ${topHeight.toFixed(2)}, transformed.y) * ${strength.toFixed(3)};
        transformed.x += sin(uWindTime * 1.35 + windPhase) * windAmt;
        transformed.z += cos(uWindTime * 1.02 + windPhase * 1.31) * windAmt * 0.62;`
      )}`;
    };
    material.customProgramCacheKey = () => `arca-wind-${strength}-${topHeight}`;
    return material;
  }

  private surfaceMaterial(set: SurfaceSet, roughness = 1, normalScale = 1): THREE.MeshStandardMaterial {
    return new THREE.MeshStandardMaterial({
      map: set.map,
      roughnessMap: set.roughnessMap,
      normalMap: set.normalMap,
      normalScale: new THREE.Vector2(normalScale, normalScale),
      roughness,
      metalness: 0.0,
      envMapIntensity: 0.38
    });
  }

  private buildSky(): THREE.Mesh {
    const material = new THREE.ShaderMaterial({
      side: THREE.BackSide,
      depthWrite: false,
      fog: false,
      uniforms: {
        uTime: this.windUniform,
        uSunDir: { value: SUN_DIR },
        uTop: { value: new THREE.Color(0x4d84ad) },
        uHorizon: { value: new THREE.Color(0xf0d9ac) },
        uHaze: { value: FOG_COLOR.clone() }
      },
      vertexShader: `
        varying vec3 vDir;
        void main() {
          vDir = normalize(position);
          vec4 mv = modelViewMatrix * vec4(position, 1.0);
          gl_Position = projectionMatrix * mv;
        }`,
      fragmentShader: `
        uniform float uTime;
        uniform vec3 uSunDir;
        uniform vec3 uTop;
        uniform vec3 uHorizon;
        uniform vec3 uHaze;
        varying vec3 vDir;
        float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
        float noise(vec2 p) {
          vec2 i = floor(p);
          vec2 f = fract(p);
          vec2 u = f * f * (3.0 - 2.0 * f);
          return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), u.x),
                     mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), u.x), u.y);
        }
        float fbm(vec2 p) {
          float v = 0.0;
          float a = 0.55;
          for (int i = 0; i < 4; i++) {
            v += a * noise(p);
            p = p * 2.13 + vec2(17.3, 9.1);
            a *= 0.5;
          }
          return v;
        }
        void main() {
          vec3 dir = normalize(vDir);
          float h = dir.y;
          vec3 col = mix(uHorizon, uTop, smoothstep(0.02, 0.55, h));
          col = mix(uHaze, col, smoothstep(-0.06, 0.10, h));
          float sunAmount = max(dot(dir, uSunDir), 0.0);
          col += vec3(1.0, 0.72, 0.42) * pow(sunAmount, 18.0) * 0.38;
          col += vec3(1.0, 0.82, 0.55) * pow(sunAmount, 160.0) * 0.85;
          col += vec3(1.0, 0.92, 0.78) * smoothstep(0.9993, 0.9997, sunAmount) * 2.4;
          if (h > 0.015) {
            vec2 cp = dir.xz / (h + 0.22) * 1.35 + vec2(uTime * 0.004, uTime * 0.0016);
            float cover = fbm(cp);
            float cloud = smoothstep(0.52, 0.78, cover) * smoothstep(0.015, 0.16, h);
            float shade = fbm(cp * 2.7 + 4.7);
            vec3 cloudCol = mix(vec3(0.78, 0.80, 0.84), vec3(1.05, 0.99, 0.92), shade);
            cloudCol += vec3(0.35, 0.20, 0.08) * pow(sunAmount, 3.0);
            col = mix(col, cloudCol, cloud * 0.82);
          }
          gl_FragColor = vec4(col, 1.0);
          #include <tonemapping_fragment>
          #include <colorspace_fragment>
        }`
    });
    const sky = new THREE.Mesh(new THREE.SphereGeometry(1650, 32, 16), material);
    sky.renderOrder = -10;
    sky.frustumCulled = false;
    return sky;
  }

  private buildSea(): THREE.Mesh {
    const material = new THREE.ShaderMaterial({
      fog: false,
      uniforms: {
        uTime: this.windUniform,
        uSunDir: { value: SUN_DIR },
        uDetail: { value: 2 },
        uDeep: { value: new THREE.Color(0x1d5a68) },
        uShallow: { value: new THREE.Color(0x3d8b96) },
        uSky: { value: new THREE.Color(0xa9c9d4) },
        uFogColor: { value: FOG_COLOR.clone() },
        uFogNear: { value: 400 },
        uFogFar: { value: 1750 },
        uEstuaryA: { value: new THREE.Vector2(ESTUARY_POINTS[0].x, ESTUARY_POINTS[0].z) },
        uEstuaryB: { value: new THREE.Vector2(ESTUARY_POINTS[1].x, ESTUARY_POINTS[1].z) },
        uEstuaryC: { value: new THREE.Vector2(ESTUARY_POINTS[2].x, ESTUARY_POINTS[2].z) }
      },
      vertexShader: `
        varying vec3 vWorld;
        void main() {
          vec4 world = modelMatrix * vec4(position, 1.0);
          vWorld = world.xyz;
          gl_Position = projectionMatrix * viewMatrix * world;
        }`,
      fragmentShader: `
        uniform float uTime;
        uniform vec3 uSunDir;
        uniform float uDetail;
        uniform vec3 uDeep;
        uniform vec3 uShallow;
        uniform vec3 uSky;
        uniform vec3 uFogColor;
        uniform float uFogNear;
        uniform float uFogFar;
        uniform vec2 uEstuaryA;
        uniform vec2 uEstuaryB;
        uniform vec2 uEstuaryC;
        varying vec3 vWorld;
        float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
        float noise(vec2 p) {
          vec2 i = floor(p);
          vec2 f = fract(p);
          vec2 u = f * f * (3.0 - 2.0 * f);
          return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), u.x),
                     mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), u.x), u.y);
        }
        float segDist(vec2 p, vec2 a, vec2 b) {
          vec2 ab = b - a;
          float t = clamp(dot(p - a, ab) / max(1.0, dot(ab, ab)), 0.0, 1.0);
          return length(p - (a + ab * t));
        }
        void main() {
          vec2 p = vWorld.xz;
          float t = uTime;
          // Moving normal field from layered directional waves.
          vec2 grad = vec2(0.0);
          grad += vec2(0.8, 0.35) * cos(dot(p, vec2(0.8, 0.35)) * 0.16 + t * 1.15) * 0.055;
          grad += vec2(-0.45, 0.9) * cos(dot(p, vec2(-0.45, 0.9)) * 0.23 + t * 0.85) * 0.045;
          if (uDetail > 0.5) {
            grad += vec2(0.2, -1.0) * cos(dot(p, vec2(0.2, -1.0)) * 0.55 + t * 1.7) * 0.028;
            float n = noise(p * 0.35 + vec2(t * 0.22, -t * 0.16));
            grad += vec2(n - 0.5, noise(p * 0.35 + 31.7 - vec2(t * 0.18, t * 0.12)) - 0.5) * 0.09;
          }
          if (uDetail > 1.5) {
            grad += vec2(1.0, -0.2) * cos(dot(p, vec2(1.0, -0.2)) * 1.35 + t * 2.6) * 0.014;
          }
          vec3 normal = normalize(vec3(-grad.x, 1.0, -grad.y));
          vec3 viewDir = normalize(cameraPosition - vWorld);
          float fresnel = pow(1.0 - max(dot(viewDir, normal), 0.0), 3.0);
          float radial = length(vec2((p.x - 30.0) / 600.0, (p.y + 30.0) / 580.0));
          float shore = smoothstep(1.02, 0.84, radial);
          vec3 col = mix(uDeep, uShallow, shore * 0.65 + 0.12 * noise(p * 0.02));
          col = mix(col, uSky, 0.18 + fresnel * 0.62);
          vec3 halfDir = normalize(viewDir + uSunDir);
          float spec = pow(max(dot(normal, halfDir), 0.0), 240.0) * 1.5
                     + pow(max(dot(normal, halfDir), 0.0), 36.0) * 0.16;
          col += vec3(1.0, 0.80, 0.52) * spec;
          // Foam where the island shelf, estuary banks and quay meet water.
          float foamBand = smoothstep(0.045, 0.0, abs(radial - 0.93)) * 0.8;
          float est = min(segDist(p, uEstuaryA, uEstuaryB), segDist(p, uEstuaryB, uEstuaryC));
          foamBand += smoothstep(9.0, 2.0, abs(est - 27.0)) * 0.75;
          foamBand += smoothstep(7.0, 1.5, abs(p.y - 354.0)) * step(abs(p.x), 312.0) * 0.8;
          float foamNoise = noise(p * 0.55 + vec2(t * 0.35, t * 0.22)) * 0.6
                          + noise(p * 1.6 - vec2(t * 0.5, 0.0)) * 0.4;
          float foam = clamp(foamBand, 0.0, 1.0) * smoothstep(0.42, 0.78, foamNoise + foamBand * 0.35);
          col = mix(col, vec3(0.96, 0.97, 0.94), foam * 0.85);
          float fogFactor = smoothstep(uFogNear, uFogFar, length(cameraPosition - vWorld));
          col = mix(col, uFogColor, fogFactor);
          gl_FragColor = vec4(col, 1.0);
          #include <tonemapping_fragment>
          #include <colorspace_fragment>
        }`
    });
    const sea = new THREE.Mesh(new THREE.PlaneGeometry(3600, 2800), material);
    sea.rotation.x = -Math.PI / 2;
    sea.position.set(0, -0.55, 160);
    sea.frustumCulled = false;
    return sea;
  }

  // -------------------------------------------------------------------------
  // Terrain and road ribbon
  // -------------------------------------------------------------------------

  private buildTerrain(): THREE.Mesh {
    const width = 1560;
    const depth = 1260;
    const segX = 168;
    const segZ = 136;
    const geometry = new THREE.PlaneGeometry(width, depth, segX, segZ);
    geometry.rotateX(-Math.PI / 2);
    geometry.translate(0, 0, -40);
    const position = geometry.attributes.position as THREE.BufferAttribute;
    const uv = geometry.attributes.uv as THREE.BufferAttribute;
    const colors = new Float32Array(position.count * 3);
    const heights = new Float32Array(position.count);
    for (let i = 0; i < position.count; i++) {
      const x = position.getX(i);
      const z = position.getZ(i);
      heights[i] = terrainHeight(x, z);
      position.setY(i, heights[i]);
      uv.setXY(i, x / 7, z / 7);
    }
    const grass = new THREE.Color(0x5d7d43);
    const dryGrass = new THREE.Color(0x8a9158);
    const forestFloor = new THREE.Color(0x42543a);
    const coffee = new THREE.Color(0x3d5c36);
    const rock = new THREE.Color(0x665c52);
    const basalt = new THREE.Color(0x47413c);
    const sand = new THREE.Color(0xcbb183);
    const mud = new THREE.Color(0x6d5940);
    const ash = new THREE.Color(0x504a44);
    const concrete = new THREE.Color(0x8f8b80);
    const color = new THREE.Color();
    const row = segX + 1;
    const cellX = width / segX;
    const cellZ = depth / segZ;
    for (let i = 0; i < position.count; i++) {
      const x = position.getX(i);
      const z = position.getZ(i);
      const y = heights[i];
      const hx = heights[Math.min(position.count - 1, i + 1)] - heights[Math.max(0, i - 1)];
      const hz = heights[Math.min(position.count - 1, i + row)] - heights[Math.max(0, i - row)];
      const slope = Math.hypot(hx / (2 * cellX), hz / (2 * cellZ));
      const patch = fbm2(x * 0.012 + 3, z * 0.012 - 7, 3);
      const grain = valueNoise2(x * 0.11, z * 0.11);
      color.copy(grass).lerp(dryGrass, clamp(patch * 0.85 + grain * 0.25 - 0.12, 0, 1));
      // Highland forest floor and coffee estate striping.
      const forest = smoothstep(34, 58, y) * smoothstep(90, 10, z);
      color.lerp(forestFloor, forest * 0.55);
      if (y > 26 && y < 92 && x > -90 && z < -150 && z > -400) {
        const rows = 0.5 + 0.5 * Math.sin((x * 0.55 + z * 0.83) * 0.46);
        color.lerp(coffee, 0.22 + rows * 0.34);
      }
      // Harbor concrete apron under the quay furniture.
      if (z > 232 && z < 356 && Math.abs(x) < 315 && y < 2.6) {
        color.lerp(concrete, 0.82);
      }
      if (y < 1.9) color.lerp(sand, smoothstep(1.9, 0.1, y) * 0.9);
      const channel = estuaryDistance(x, z);
      if (channel < 46 && y < 2.4) color.lerp(mud, smoothstep(46, 20, channel) * 0.85);
      if (slope > 0.42) color.lerp(rock, clamp((slope - 0.42) / 0.85, 0, 0.88));
      if (slope > 0.85 && y < 42) color.lerp(basalt, clamp((slope - 0.85) / 0.9, 0, 0.8));
      if (y > 98) color.lerp(ash, smoothstep(98, 140, y) * 0.7);
      // Baked ambient occlusion: dapple under canopy zones, darker in the
      // channel and on steep faces, so the ground never reads flat lit.
      let ao = 0.90 + grain * 0.14;
      ao *= 1 - forest * (0.10 + valueNoise2(x * 0.045, z * 0.045) * 0.16);
      ao *= 1 - clamp(slope - 0.5, 0, 0.6) * 0.22;
      if (channel < 34) ao *= 0.82;
      colors[i * 3] = color.r * ao;
      colors[i * 3 + 1] = color.g * ao;
      colors[i * 3 + 2] = color.b * ao;
    }
    geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    geometry.computeVertexNormals();
    const material = this.surfaceMaterial(this.textures.ground, 0.98, 0.7);
    material.vertexColors = true;
    const terrain = new THREE.Mesh(geometry, material);
    terrain.receiveShadow = true;
    terrain.castShadow = false;
    return terrain;
  }

  private roadHeightAt(sample: TrackSample, offset: number): number {
    const abs = Math.abs(offset);
    let y = heightOnTrack(sample, clamp(offset, -7.4, 7.4));
    if (abs < ROAD_HALF_WIDTH) {
      // Crown plus shallow wheel ruts. Kept within a few centimeters of the
      // physics height so tires never visibly sink or float.
      y += 0.045 * (1 - (offset / ROAD_HALF_WIDTH) ** 2);
      y -= 0.018 * Math.exp(-(((abs - 1.7) / 0.55) ** 2));
    } else {
      y -= (abs - ROAD_HALF_WIDTH) * 0.055;
    }
    return y;
  }

  private buildRoad(): void {
    const offsets = [-8.6, -7.4, -6.4, -5.55, -4.6, -1.7, 0, 1.7, 4.6, 5.55, 6.4, 7.4, 8.6];
    const segments: Array<{ a: number; b: number; set: SurfaceSet; normal: number }> = [
      { a: 0, b: BRIDGE_A, set: this.textures.asphalt, normal: 0.8 },
      { a: BRIDGE_A, b: BRIDGE_B, set: this.textures.concrete, normal: 0.7 },
      { a: BRIDGE_B, b: 0.47, set: this.textures.asphalt, normal: 0.8 },
      { a: 0.47, b: 0.575, set: this.textures.gravel, normal: 1.15 },
      { a: 0.575, b: 0.705, set: this.textures.asphalt, normal: 0.8 },
      { a: 0.705, b: 0.775, set: this.textures.dirt, normal: 1.1 },
      { a: 0.775, b: 1, set: this.textures.asphalt, normal: 0.8 }
    ];
    const materials = new Map<SurfaceSet, THREE.MeshStandardMaterial>();
    for (const segment of segments) {
      if (!materials.has(segment.set)) {
        const material = this.surfaceMaterial(segment.set, 0.94, segment.normal);
        material.vertexColors = true;
        material.polygonOffset = true;
        material.polygonOffsetFactor = -2;
        material.polygonOffsetUnits = -2;
        materials.set(segment.set, material);
      }
      const startIndex = Math.round(segment.a * TRACK_SAMPLES.length);
      const endIndex = Math.round(segment.b * TRACK_SAMPLES.length);
      const step = 2;
      const rows = Math.floor((endIndex - startIndex) / step) + 1;
      const cols = offsets.length;
      const positions = new Float32Array(rows * cols * 3);
      const uvs = new Float32Array(rows * cols * 2);
      const colors = new Float32Array(rows * cols * 3);
      const indices: number[] = [];
      for (let r = 0; r < rows; r++) {
        const sampleIndex = Math.min(startIndex + r * step, endIndex);
        const sample = TRACK_SAMPLES[sampleIndex % TRACK_SAMPLES.length];
        const fraction = sampleIndex / TRACK_SAMPLES.length;
        const s = fraction * TRACK_LENGTH;
        const forest = fraction > 0.28 && fraction < 0.74 ? 1 : 0;
        for (let cIdx = 0; cIdx < cols; cIdx++) {
          const offset = offsets[cIdx];
          const i = r * cols + cIdx;
          positions[i * 3] = sample.x + sample.nx * offset;
          positions[i * 3 + 1] = this.roadHeightAt(sample, offset) - 0.01;
          positions[i * 3 + 2] = sample.z + sample.nz * offset;
          uvs[i * 2] = clamp((offset + 7.4) / 14.8, 0, 1);
          uvs[i * 2 + 1] = s / 12;
          // Vertex AO at the edges, polish in the wheel bands, patch tint
          // drift along the lap and baked canopy dapple in forest sections.
          let shade = 1;
          const abs = Math.abs(offset);
          if (abs > 7.3) shade *= 0.66;
          else if (abs > 6.3) shade *= 0.84;
          if (Math.abs(abs - 1.7) < 0.01) shade *= 0.90;
          shade *= 0.93 + valueNoise2(s * 0.045, offset * 0.4) * 0.11;
          if (forest) {
            const dapple = valueNoise2(s * 0.055 + 4.2, offset * 0.5 - 2.0);
            shade *= 0.82 + smoothstep(0.32, 0.72, dapple) * 0.20;
          }
          colors[i * 3] = shade;
          colors[i * 3 + 1] = shade;
          colors[i * 3 + 2] = shade * 0.995;
        }
        if (r < rows - 1) {
          for (let cIdx = 0; cIdx < cols - 1; cIdx++) {
            const a = r * cols + cIdx;
            const b = a + 1;
            const cNext = a + cols;
            const d = cNext + 1;
            indices.push(a, b, cNext, b, d, cNext);
          }
        }
      }
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
      geometry.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
      geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
      geometry.setIndex(indices);
      geometry.computeVertexNormals();
      const road = new THREE.Mesh(geometry, materials.get(segment.set) as THREE.MeshStandardMaterial);
      road.receiveShadow = true;
      road.castShadow = false;
      this.group.add(road);
    }
    this.buildApron();
    this.buildRetainingWalls();
    this.buildRoadDecals();
  }

  // Graded shoulder apron stitching the ribbon into the terrain on both
  // sides, skipped across the bridge span where the deck stands free.
  private buildApron(): void {
    const sideOffsets = [
      [-16, -12.5, -10, -8.4, -7.3],
      [7.3, 8.4, 10, 12.5, 16]
    ];
    const step = 4;
    const rows = Math.floor(TRACK_SAMPLES.length / step) + 1;
    const colsPerSide = 5;
    const totalCols = colsPerSide * 2;
    const positions = new Float32Array(rows * totalCols * 3);
    const uvs = new Float32Array(rows * totalCols * 2);
    const colors = new Float32Array(rows * totalCols * 3);
    const indices: number[] = [];
    const dirt = new THREE.Color(0x8a7350);
    const dry = new THREE.Color(0x7d8a52);
    const grass = new THREE.Color(0x5d7d43);
    const gravelTint = new THREE.Color(0x9a8468);
    const color = new THREE.Color();
    for (let r = 0; r < rows; r++) {
      const sample = TRACK_SAMPLES[(r * step) % TRACK_SAMPLES.length];
      const fraction = sample.s / TRACK_LENGTH;
      for (let side = 0; side < 2; side++) {
        for (let cIdx = 0; cIdx < colsPerSide; cIdx++) {
          const offset = sideOffsets[side][cIdx];
          const abs = Math.abs(offset);
          const x = sample.x + sample.nx * offset;
          const z = sample.z + sample.nz * offset;
          const roadY = sample.y - sample.bank * clamp(offset, -8, 8);
          const groundY = terrainHeight(x, z);
          let y: number;
          if (abs < 7.6) y = roadY - 0.17;
          else if (abs < 9) y = Math.min(Math.max(groundY + 0.05, roadY - 0.42), roadY - 0.10);
          else if (abs < 11) y = Math.min(Math.max(groundY + 0.05, roadY - 0.85), roadY + 0.55);
          else y = groundY + 0.05;
          const i = r * totalCols + side * colsPerSide + cIdx;
          positions[i * 3] = x;
          positions[i * 3 + 1] = y;
          positions[i * 3 + 2] = z;
          uvs[i * 2] = x / 6;
          uvs[i * 2 + 1] = z / 6;
          if (fraction > 0.47 && fraction < 0.575) color.copy(gravelTint);
          else color.copy(abs < 8.6 ? dirt : abs < 11 ? dry : grass);
          const variation = 0.90 + valueNoise2(x * 0.08, z * 0.08) * 0.18;
          colors[i * 3] = color.r * variation;
          colors[i * 3 + 1] = color.g * variation;
          colors[i * 3 + 2] = color.b * variation;
        }
      }
      if (r < rows - 1) {
        const nextFraction = ((r + 1) * step) / TRACK_SAMPLES.length;
        const inBridge = (f: number): boolean => f > BRIDGE_A + 0.004 && f < BRIDGE_B - 0.004;
        if (inBridge(fraction) || inBridge(nextFraction % 1)) continue;
        for (let side = 0; side < 2; side++) {
          for (let cIdx = 0; cIdx < colsPerSide - 1; cIdx++) {
            const a = r * totalCols + side * colsPerSide + cIdx;
            const b = a + 1;
            const cNext = a + totalCols;
            const d = cNext + 1;
            indices.push(a, b, cNext, b, d, cNext);
          }
        }
      }
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
    geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    geometry.setIndex(indices);
    geometry.computeVertexNormals();
    const material = this.surfaceMaterial(this.textures.ground, 0.98, 0.8);
    material.vertexColors = true;
    material.polygonOffset = true;
    material.polygonOffsetFactor = -1;
    material.polygonOffsetUnits = -1;
    const apron = new THREE.Mesh(geometry, material);
    apron.receiveShadow = true;
    apron.castShadow = false;
    this.group.add(apron);
  }

  // Basalt retaining walls where the road is cut into the hillside or built
  // up on fill above a drop.
  private buildRetainingWalls(): void {
    const positions: number[] = [];
    const uvs: number[] = [];
    const indices: number[] = [];
    const step = 3;
    for (const side of [-1, 1]) {
      let prevRow = -1;
      for (let i = 0; i <= TRACK_SAMPLES.length; i += step) {
        const sample = TRACK_SAMPLES[i % TRACK_SAMPLES.length];
        const fraction = (i % TRACK_SAMPLES.length) / TRACK_SAMPLES.length;
        const probeX = sample.x + sample.nx * side * 14;
        const probeZ = sample.z + sample.nz * side * 14;
        const probeY = terrainHeight(probeX, probeZ);
        const onBridge = fraction > BRIDGE_A - 0.01 && fraction < BRIDGE_B + 0.01;
        const onHarbor = fraction < 0.14 || fraction > 0.96;
        let bottom = 0;
        let top = 0;
        let offset = side * 9.1;
        if (!onBridge && !onHarbor && probeY > sample.y + 2.1) {
          bottom = sample.y - 0.55;
          top = Math.min(probeY + 0.25, sample.y + 3.6);
        } else if (!onBridge && !onHarbor && probeY < sample.y - 3.4 && sample.y > 16) {
          offset = side * 8.8;
          bottom = probeY - 0.6;
          top = sample.y - 0.12;
        } else {
          prevRow = -1;
          continue;
        }
        const x = sample.x + sample.nx * offset;
        const z = sample.z + sample.nz * offset;
        const rowIndex = positions.length / 3;
        positions.push(x, bottom, z, x, top, z);
        const u = (i * (TRACK_LENGTH / TRACK_SAMPLES.length)) / 5;
        uvs.push(u, 0, u, (top - bottom) / 2.4);
        if (prevRow >= 0) {
          if (side > 0) indices.push(prevRow, prevRow + 1, rowIndex, prevRow + 1, rowIndex + 1, rowIndex);
          else indices.push(prevRow, rowIndex, prevRow + 1, prevRow + 1, rowIndex, rowIndex + 1);
        }
        prevRow = rowIndex;
      }
    }
    if (indices.length === 0) return;
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(positions), 3));
    geometry.setAttribute("uv", new THREE.BufferAttribute(new Float32Array(uvs), 2));
    geometry.setIndex(indices);
    geometry.computeVertexNormals();
    const material = this.surfaceMaterial(this.textures.basalt, 0.95, 1.2);
    material.side = THREE.DoubleSide;
    const walls = new THREE.Mesh(geometry, material);
    walls.castShadow = false;
    walls.receiveShadow = true;
    this.group.add(walls);
  }

  // Start checker, grid slots, sector paint, repair patches, cracks and
  // puddle sheen laid over the ribbon.
  private buildRoadDecals(): void {
    const rng = mulberry(777001);
    const paintBatch = new GeoBatch();
    const patchBatch = new GeoBatch();
    const crackBatch = new GeoBatch();
    const puddleBatch = new GeoBatch();
    const white = new THREE.Color(0xe6e0d0);
    const black = new THREE.Color(0x1d1f21);
    const flatQuad = (
      batch: GeoBatch,
      sample: TrackSample,
      offset: number,
      w: number,
      d: number,
      color: THREE.Color,
      lift = 0.035,
      uvRect?: AtlasRect
    ): void => {
      const x = sample.x + sample.nx * offset;
      const z = sample.z + sample.nz * offset;
      const y = this.roadHeightAt(sample, offset) + lift;
      const geo = new THREE.PlaneGeometry(w, d);
      geo.rotateX(-Math.PI / 2);
      batch.add(geo, composeMatrix(x, y, z, -sample.heading), color, uvRect);
    };
    // Checker strip across the start line.
    for (let row = 0; row < 2; row++) {
      const sample = sampleAtDistance(row * 1.15 - 0.6);
      for (let cIdx = 0; cIdx < 8; cIdx++) {
        const offset = -4.9 + cIdx * 1.4;
        flatQuad(paintBatch, sample, offset, 1.42, 1.18, (row + cIdx) % 2 ? black : white, 0.04);
      }
    }
    // Grid slots behind the line, staggered pairs with worn outlines.
    for (let slot = 0; slot < 6; slot++) {
      const sample = sampleAtDistance(-9 - slot * 7.5);
      const offset = slot % 2 ? 2.1 : -2.1;
      flatQuad(paintBatch, sample, offset - 1.15, 5.2, 0.16, white, 0.03);
      flatQuad(paintBatch, sample, offset + 1.15, 5.2, 0.16, white, 0.03);
      const front = sampleAtDistance(-9 - slot * 7.5 + 2.6);
      flatQuad(paintBatch, front, offset, 0.16, 2.45, white, 0.03);
    }
    // Sector paint bands.
    const sectorColors = [new THREE.Color(0xd08a3e), new THREE.Color(0x2f8b96)];
    [1 / 3, 2 / 3].forEach((fraction, idx) => {
      const sample = sampleAtFraction(fraction);
      flatQuad(paintBatch, sample, 0, 0.85, 11.1, sectorColors[idx], 0.035);
      flatQuad(paintBatch, sampleAtDistance(TRACK_LENGTH * fraction + 0.85), 0, 0.22, 11.1, white, 0.035);
    });
    // Repair patches and crack decals, denser on the older asphalt.
    for (let i = 0; i < 130; i++) {
      const fraction = rng();
      if (fraction > BRIDGE_A && fraction < BRIDGE_B) continue;
      const sample = sampleAtFraction(fraction);
      const offset = (rng() - 0.5) * 7.6;
      if (rng() < 0.55) {
        flatQuad(patchBatch, sample, offset, 2.2 + rng() * 3.4, 1.8 + rng() * 3.2, white, 0.028);
      } else {
        flatQuad(crackBatch, sample, offset, 2.6 + rng() * 3.6, 2.6 + rng() * 3.6, white, 0.032);
      }
    }
    // Puddles in the low spots: harbor straight, bridge approaches, dirt
    // section ruts and the inside of the lighthouse hairpin.
    const puddleSpots: Array<[number, number, number]> = [
      [0.035, -2.4, 2.6], [0.085, 2.8, 2.1], [0.145, -1.8, 2.3], [0.272, 2.2, 2.0],
      [0.52, -1.7, 1.7], [0.545, 1.7, 1.5], [0.605, 3.4, 2.4], [0.63, -3.0, 1.9],
      [0.725, -1.7, 2.2], [0.755, 1.7, 2.0], [0.86, -2.6, 2.2], [0.965, 2.4, 2.5]
    ];
    for (const [fraction, offset, radius] of puddleSpots) {
      const sample = sampleAtFraction(fraction);
      const x = sample.x + sample.nx * offset;
      const z = sample.z + sample.nz * offset;
      const y = this.roadHeightAt(sample, offset) + 0.03;
      puddleBatch.add(discGeo(radius, Math.floor(fraction * 10000)), composeMatrix(x, y, z, rng() * Math.PI), white);
    }
    const paintMaterial = new THREE.MeshStandardMaterial({
      vertexColors: true, roughness: 0.82, metalness: 0,
      polygonOffset: true, polygonOffsetFactor: -3, polygonOffsetUnits: -3
    });
    const paint = new THREE.Mesh(paintBatch.build(), paintMaterial);
    paint.receiveShadow = true;
    this.group.add(paint);
    const patchMaterial = new THREE.MeshStandardMaterial({
      map: this.textures.patch, roughness: 0.9, metalness: 0,
      polygonOffset: true, polygonOffsetFactor: -3, polygonOffsetUnits: -3
    });
    const patches = new THREE.Mesh(patchBatch.build(), patchMaterial);
    patches.receiveShadow = true;
    this.group.add(patches);
    const crackMaterial = new THREE.MeshStandardMaterial({
      map: this.textures.crack, transparent: true, roughness: 0.95, metalness: 0,
      depthWrite: false, polygonOffset: true, polygonOffsetFactor: -4, polygonOffsetUnits: -4
    });
    const cracks = new THREE.Mesh(crackBatch.build(), crackMaterial);
    cracks.renderOrder = 1;
    this.group.add(cracks);
    const puddles = new THREE.Mesh(puddleBatch.build(), this.puddleMaterial);
    puddles.renderOrder = 1;
    this.group.add(puddles);
  }

  // -------------------------------------------------------------------------
  // Regional chunks and instancing
  // -------------------------------------------------------------------------

  private initChunks(): void {
    for (let i = 0; i < CHUNKS; i++) {
      const sample = sampleAtFraction((i + 0.5) / CHUNKS);
      const near = new THREE.Group();
      const far = new THREE.Group();
      const props = new THREE.Group();
      this.group.add(near, far, props);
      this.chunks.push({
        index: i,
        center: new THREE.Vector3(sample.x, sample.y, sample.z),
        near,
        far,
        props,
        propBatch: new GeoBatch(),
        atlasBatch: new GeoBatch(),
        grassMeshes: [],
        casters: [],
        nearTris: 0,
        farTris: 0,
        propTris: 0
      });
    }
  }

  private addInstanced(
    geo: THREE.BufferGeometry,
    material: THREE.Material,
    specs: InstanceSpec[],
    options: {
      castShadow?: boolean;
      receiveShadow?: boolean;
      quality?: "veg" | "grass";
      far?: boolean;
      grass?: boolean;
      renderOrder?: number;
    } = {}
  ): void {
    if (specs.length === 0) return;
    const byChunk = new Map<number, InstanceSpec[]>();
    for (const spec of specs) {
      const list = byChunk.get(spec.chunk) ?? [];
      list.push(spec);
      byChunk.set(spec.chunk, list);
    }
    const matrix = new THREE.Matrix4();
    const quaternion = new THREE.Quaternion();
    const euler = new THREE.Euler();
    const scale = new THREE.Vector3();
    const position = new THREE.Vector3();
    const white = new THREE.Color(1, 1, 1);
    for (const [chunkIndex, list] of byChunk) {
      const chunk = this.chunks[chunkIndex];
      const mesh = new THREE.InstancedMesh(geo, material, list.length);
      list.forEach((spec, i) => {
        euler.set(0, spec.rot, 0);
        quaternion.setFromEuler(euler);
        position.set(spec.x, spec.y, spec.z);
        scale.set(spec.scale, spec.scaleY ?? spec.scale, spec.scale);
        matrix.compose(position, quaternion, scale);
        mesh.setMatrixAt(i, matrix);
        mesh.setColorAt(i, spec.color ?? white);
      });
      mesh.instanceMatrix.needsUpdate = true;
      if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
      mesh.computeBoundingSphere();
      mesh.castShadow = options.castShadow ?? false;
      mesh.receiveShadow = options.receiveShadow ?? true;
      if (options.renderOrder !== undefined) mesh.renderOrder = options.renderOrder;
      const tris = geometryTris(geo) * list.length;
      if (options.far) {
        chunk.far.add(mesh);
        chunk.farTris += tris;
      } else {
        chunk.near.add(mesh);
        chunk.nearTris += tris;
      }
      if (options.castShadow) chunk.casters.push(mesh);
      if (options.grass) chunk.grassMeshes.push(mesh);
      if (options.quality) this.qualityMeshes.push({ mesh, full: list.length, kind: options.quality });
    }
  }

  private shuffleSpecs(specs: InstanceSpec[], rng: () => number): InstanceSpec[] {
    for (let i = specs.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [specs[i], specs[j]] = [specs[j], specs[i]];
    }
    return specs;
  }

  // -------------------------------------------------------------------------
  // Vegetation: biome placement by track fraction, height and coast distance
  // -------------------------------------------------------------------------

  private buildVegetation(): void {
    const rng = mulberry(20261225);
    const broadleaf: InstanceSpec[] = [];
    const pine: InstanceSpec[] = [];
    const palm: InstanceSpec[] = [];
    const shrub: InstanceSpec[] = [];
    const coffeeShrub: InstanceSpec[] = [];
    const rock: InstanceSpec[] = [];
    const basalt: InstanceSpec[] = [];
    const contact: InstanceSpec[] = [];
    const tint = new THREE.Color();
    const targets = { broadleaf: 520, pine: 680, palm: 160, shrub: 850, coffee: 220, rock: 340, basalt: 120 };

    const pushTree = (list: InstanceSpec[], x: number, y: number, z: number, scale: number, scaleY: number, chunk: number, contactRadius: number): void => {
      const warm = 0.90 + rng() * 0.16;
      list.push({
        x, y: y - 0.15, z, scale, scaleY, rot: rng() * Math.PI * 2, chunk,
        color: tint.setRGB(warm, 0.94 + rng() * 0.10, 0.88 + rng() * 0.14).clone()
      });
      contact.push({
        x, y: y + 0.05, z, scale: contactRadius * scale, rot: rng() * Math.PI, chunk
      });
    };

    let attempts = 0;
    while (
      (broadleaf.length < targets.broadleaf || pine.length < targets.pine || palm.length < targets.palm ||
        shrub.length < targets.shrub || rock.length < targets.rock || basalt.length < targets.basalt) &&
      attempts < 32000
    ) {
      attempts++;
      const x = -580 + rng() * 1160;
      const z = -500 + rng() * 920;
      const near = nearestTrackCoarse(x, z);
      if (near.distance < 11.5 || near.distance > 270) continue;
      if (estuaryDistance(x, z) < 30) continue;
      if (z > 228 && Math.abs(x) < 325) continue; // harbor working apron
      const y = terrainHeight(x, z);
      if (y < 0.9) continue;
      const fraction = near.sample.s / TRACK_LENGTH;
      const chunk = chunkOfFraction(fraction);
      const density = clamp(1.15 - near.distance / 300, 0.25, 1);
      if (rng() > density) continue;
      const roll = rng();
      const coastal = fraction < 0.16 || fraction > 0.78;
      const highland = fraction > 0.32 && fraction < 0.74;
      if (coastal && y < 27 && palm.length < targets.palm && roll < 0.30) {
        const scale = 0.8 + rng() * 0.55;
        pushTree(palm, x, y, z, scale, scale * (0.9 + rng() * 0.3), chunk, 2.6);
      } else if ((highland || y > 44) && pine.length < targets.pine && roll < 0.52) {
        const scale = 0.75 + rng() * 0.85;
        pushTree(pine, x, y, z, scale, scale * (0.95 + rng() * 0.4), chunk, 3.1);
      } else if (y < 74 && broadleaf.length < targets.broadleaf && roll < 0.74) {
        const scale = 0.8 + rng() * 0.75;
        pushTree(broadleaf, x, y, z, scale, scale * (0.9 + rng() * 0.3), chunk, 3.4);
      } else if (fraction > 0.38 && fraction < 0.62 && coffeeShrub.length < targets.coffee && roll < 0.82) {
        const scale = 0.9 + rng() * 0.7;
        coffeeShrub.push({
          x, y: y - 0.1, z, scale, scaleY: scale * 0.8, rot: rng() * Math.PI * 2, chunk,
          color: tint.setRGB(0.92 + rng() * 0.14, 1, 0.9 + rng() * 0.12).clone()
        });
      } else if (shrub.length < targets.shrub && roll < 0.93) {
        const scale = 0.7 + rng() * 1.1;
        shrub.push({
          x, y: y - 0.08, z, scale, scaleY: scale * (0.8 + rng() * 0.4), rot: rng() * Math.PI * 2, chunk,
          color: tint.setRGB(0.88 + rng() * 0.2, 0.94 + rng() * 0.12, 0.86 + rng() * 0.16).clone()
        });
      } else if ((y < 30 || rng() < 0.4) && basalt.length < targets.basalt && roll < 0.965) {
        const scale = 0.7 + rng() * 1.5;
        basalt.push({ x, y: y - 0.3, z, scale, scaleY: scale * (0.8 + rng() * 0.7), rot: rng() * Math.PI * 2, chunk });
      } else if (rock.length < targets.rock) {
        const scale = 0.5 + rng() * 1.9;
        rock.push({
          x, y: y - 0.12, z, scale, scaleY: scale * (0.6 + rng() * 0.6), rot: rng() * Math.PI * 2, chunk,
          color: tint.setRGB(0.9 + rng() * 0.18, 0.9 + rng() * 0.14, 0.88 + rng() * 0.12).clone()
        });
      }
    }

    // Hero planting that frames the spawn view and the lighthouse hairpin:
    // palms and broadleaf near the start straight, pines and basalt around
    // the lighthouse spur, shade trees over the harbor village street.
    const heroSpots: Array<{ fraction: number; offset: number; kind: "palm" | "broadleaf" | "pine" }> = [
      { fraction: 0.985, offset: -17, kind: "broadleaf" },
      { fraction: 0.995, offset: 19, kind: "palm" },
      { fraction: 0.012, offset: -16, kind: "palm" },
      { fraction: 0.028, offset: -19, kind: "broadleaf" },
      { fraction: 0.052, offset: 17, kind: "palm" },
      { fraction: 0.075, offset: -18, kind: "broadleaf" },
      { fraction: 0.585, offset: lighthouseSide * 20, kind: "pine" },
      { fraction: 0.622, offset: lighthouseSide * 22, kind: "pine" },
      { fraction: 0.605, offset: -lighthouseSide * 17, kind: "pine" },
      { fraction: 0.575, offset: -lighthouseSide * 18, kind: "broadleaf" },
      { fraction: 0.64, offset: lighthouseSide * 19, kind: "pine" },
      { fraction: 0.88, offset: 16, kind: "palm" },
      { fraction: 0.92, offset: -17, kind: "palm" },
      { fraction: 0.955, offset: 18, kind: "broadleaf" }
    ];
    for (const spot of heroSpots) {
      const sample = sampleAtFraction(spot.fraction);
      const x = sample.x + sample.nx * spot.offset;
      const z = sample.z + sample.nz * spot.offset;
      const y = terrainHeight(x, z);
      if (y < 0.5) continue;
      const chunk = chunkOfFraction(spot.fraction);
      const scale = 1.05 + rng() * 0.3;
      if (spot.kind === "palm") pushTree(palm, x, y, z, scale, scale, chunk, 2.6);
      else if (spot.kind === "pine") pushTree(pine, x, y, z, scale, scale * 1.1, chunk, 3.1);
      else pushTree(broadleaf, x, y, z, scale, scale, chunk, 3.4);
    }

    // Coffee estate rows on contour terraces through the highland section,
    // with dirt strips and end posts merged into the chunk prop batch.
    const coffeeRows: InstanceSpec[] = [];
    const postColor = new THREE.Color(0x6d543a);
    const dirtColor = new THREE.Color(0x77593c);
    for (let fraction = 0.405; fraction < 0.568; fraction += 0.0095) {
      const sample = sampleAtFraction(fraction);
      for (const side of [-1, 1]) {
        for (const offsetDist of [21, 35, 49]) {
          if (rng() < 0.34) continue;
          const cx = sample.x + sample.nx * side * offsetDist;
          const cz = sample.z + sample.nz * side * offsetDist;
          const cy = terrainHeight(cx, cz);
          if (cy < 20 || cy > 96) continue;
          if (nearestTrackCoarse(cx, cz).distance < 15) continue;
          const chunk = chunkOfFraction(fraction);
          const batch = this.chunks[chunk].propBatch;
          for (let k = -3; k <= 3; k++) {
            const hx = cx + sample.tx * k * 6.3;
            const hz = cz + sample.tz * k * 6.3;
            if (nearestTrackCoarse(hx, hz).distance < 13.5) continue;
            const hy = terrainHeight(hx, hz);
            if (hy < 18) continue;
            coffeeRows.push({
              x: hx, y: hy - 0.08, z: hz, scale: 0.95 + rng() * 0.25,
              scaleY: 0.9 + rng() * 0.3, rot: -sample.heading + (rng() - 0.5) * 0.06, chunk,
              color: tint.setRGB(0.92 + rng() * 0.14, 1, 0.9 + rng() * 0.1).clone()
            });
            batch.addBox(6.3, 0.14, 3.1, hx, hy - 0.02, hz, dirtColor, -sample.heading);
          }
          for (const end of [-23, 23]) {
            const px = cx + sample.tx * end;
            const pz = cz + sample.tz * end;
            const py = terrainHeight(px, pz);
            batch.addCylinderBetween(
              new THREE.Vector3(px, py - 0.2, pz),
              new THREE.Vector3(px, py + 1.5, pz),
              0.07, 0.055, postColor, 5
            );
          }
        }
      }
    }

    // Grass tufts and flowers hugging the road corridor.
    const grass: InstanceSpec[] = [];
    const flowers: InstanceSpec[] = [];
    const flowerColors = [0xe8e2f0, 0xf0c24a, 0xd86a8a, 0xe8f0f4, 0xb84a3c].map((c) => new THREE.Color(c));
    for (let i = 0; i < 8200; i++) {
      const sample = TRACK_SAMPLES[Math.floor(rng() * TRACK_SAMPLES.length)];
      const fraction = sample.s / TRACK_LENGTH;
      if (fraction > BRIDGE_A - 0.005 && fraction < BRIDGE_B + 0.005) continue;
      const side = rng() < 0.5 ? -1 : 1;
      const offset = side * (8.1 + Math.pow(rng(), 1.6) * 15);
      const x = sample.x + sample.nx * offset + (rng() - 0.5) * 4;
      const z = sample.z + sample.nz * offset + (rng() - 0.5) * 4;
      if (z > 232 && Math.abs(x) < 320) continue;
      const y = terrainHeight(x, z);
      if (y < 0.6) continue;
      grass.push({
        x, y: y - 0.03, z, scale: 0.85 + rng() * 0.9, scaleY: 0.8 + rng() * 0.8,
        rot: rng() * Math.PI * 2, chunk: chunkOfFraction(fraction),
        color: tint.setRGB(0.85 + rng() * 0.3, 0.92 + rng() * 0.2, 0.8 + rng() * 0.22).clone()
      });
    }
    for (let i = 0; i < 820; i++) {
      const sample = TRACK_SAMPLES[Math.floor(rng() * TRACK_SAMPLES.length)];
      const fraction = sample.s / TRACK_LENGTH;
      if (fraction > BRIDGE_A && fraction < BRIDGE_B) continue;
      if (fraction > 0.3 && fraction < 0.72 && rng() < 0.55) continue;
      const side = rng() < 0.5 ? -1 : 1;
      const offset = side * (8.6 + rng() * 11);
      const x = sample.x + sample.nx * offset + (rng() - 0.5) * 5;
      const z = sample.z + sample.nz * offset + (rng() - 0.5) * 5;
      const y = terrainHeight(x, z);
      if (y < 0.7) continue;
      flowers.push({
        x, y: y - 0.02, z, scale: 0.8 + rng() * 0.7, rot: rng() * Math.PI * 2,
        chunk: chunkOfFraction(fraction),
        color: flowerColors[Math.floor(rng() * flowerColors.length)]
      });
    }

    const veg = this.vegMaterial;
    this.addInstanced(broadleafGeo(4101), veg, this.shuffleSpecs(broadleaf, rng), { castShadow: true, quality: "veg" });
    this.addInstanced(pineGeo(5202), veg, this.shuffleSpecs(pine, rng), { castShadow: true, quality: "veg" });
    this.addInstanced(palmGeo(6303), veg, this.shuffleSpecs(palm, rng), { castShadow: true, quality: "veg" });
    this.addInstanced(shrubGeo(7404), veg, this.shuffleSpecs(shrub, rng), { castShadow: false, quality: "veg" });
    this.addInstanced(coffeeHedgeGeo(8505), veg, this.shuffleSpecs([...coffeeRows, ...coffeeShrub], rng), { castShadow: false, quality: "veg" });
    this.addInstanced(rockGeo(9606), this.propMaterial, this.shuffleSpecs(rock, rng), { castShadow: true, quality: "veg" });
    this.addInstanced(basaltClusterGeo(10707), this.propMaterial, this.shuffleSpecs(basalt, rng), { castShadow: true, quality: "veg" });
    this.addInstanced(grassTuftGeo(11808), this.grassMaterial, grass, { castShadow: false, receiveShadow: false, quality: "grass", grass: true });
    this.addInstanced(flowerGeo(), this.propMaterial, flowers, { castShadow: false, quality: "grass", grass: true });
    this.addInstanced(discGeo(1, 12909, 0.22), this.contactMaterial, contact, {
      castShadow: false, receiveShadow: false, quality: "veg", renderOrder: 2
    });

    // Far canopy LOD reuses every tree position at silhouette cost.
    const farSpecs: InstanceSpec[] = [];
    for (const spec of broadleaf) farSpecs.push({ ...spec, scaleY: (spec.scaleY ?? spec.scale) * 0.95 });
    for (const spec of pine) farSpecs.push({ ...spec, scale: spec.scale * 0.82, scaleY: (spec.scaleY ?? spec.scale) * 1.18 });
    for (const spec of palm) farSpecs.push({ ...spec, scale: spec.scale * 0.72, scaleY: (spec.scaleY ?? spec.scale) * 0.8 });
    this.addInstanced(farCanopyGeo(13110), veg, this.shuffleSpecs(farSpecs, rng), {
      castShadow: false, quality: "veg", far: true
    });
  }

  // -------------------------------------------------------------------------
  // Guardrails, tire stacks, cones, signs and gantries
  // -------------------------------------------------------------------------

  private addSign(
    fraction: number,
    side: number,
    offsetDist: number,
    w: number,
    h: number,
    cellName: string,
    boardY = 1.7
  ): void {
    const sample = sampleAtFraction(fraction);
    const offset = side * offsetDist;
    const x = sample.x + sample.nx * offset;
    const z = sample.z + sample.nz * offset;
    const y = Math.max(terrainHeight(x, z), heightOnTrack(sample, clamp(offset, -8, 8)) - 0.35);
    const chunk = this.chunks[chunkOfFraction(fraction)];
    const rotY = Math.atan2(-sample.tx, -sample.tz);
    const board = new THREE.PlaneGeometry(w, h);
    chunk.atlasBatch.add(
      board,
      composeMatrix(x, y + boardY, z, rotY),
      new THREE.Color(1, 1, 1),
      this.textures.cells[cellName]
    );
    const postColor = new THREE.Color(0x4b4f52);
    for (const spread of [-w * 0.32, w * 0.32]) {
      const px = x + sample.nx * spread;
      const pz = z + sample.nz * spread;
      chunk.propBatch.addCylinderBetween(
        new THREE.Vector3(px, Math.min(y, terrainHeight(px, pz)) - 0.3, pz),
        new THREE.Vector3(px, y + boardY - h * 0.28, pz),
        0.07, 0.06, postColor, 6
      );
    }
  }

  private buildBarriersAndSigns(): void {
    const rails: InstanceSpec[] = [];
    const tires: InstanceSpec[] = [];
    const cones: InstanceSpec[] = [];
    const railTint = new THREE.Color();
    for (let i = 0; i < TRACK_SAMPLES.length; i += 3) {
      const sample = TRACK_SAMPLES[i];
      const fraction = sample.s / TRACK_LENGTH;
      if (fraction > BRIDGE_A - 0.004 && fraction < BRIDGE_B + 0.004) continue;
      const outside = Math.abs(sample.curvature) > 0.0012 ? (sample.curvature > 0 ? -1 : 1) : 0;
      const sides: number[] = [];
      if (fraction > 0.535 && fraction < 0.65) {
        sides.push(-1, 1);
      } else if (fraction > 0.27 && fraction < 0.54) {
        if (outside !== 0 && Math.abs(sample.curvature) > 0.0028) sides.push(outside);
        if (Math.abs(sample.curvature) > 0.0075) sides.push(-outside);
      } else if (fraction > 0.70 && fraction < 0.985) {
        const seaSide = sample.x * sample.nx + (sample.z + 20) * sample.nz > 0 ? 1 : -1;
        sides.push(seaSide);
        if (Math.abs(sample.curvature) > 0.0075 && outside !== 0) sides.push(-outside);
      } else if (fraction < 0.135 || fraction > 0.985) {
        // Harbor straight: rail on the quay side with entry gaps.
        if (sample.s % 95 > 15) sides.push(sample.nz > 0 ? 1 : -1);
      } else {
        sides.push(-1, 1);
      }
      for (const side of sides) {
        const offset = side * (sample.corridorHalf + 0.55);
        const x = sample.x + sample.nx * offset;
        const z = sample.z + sample.nz * offset;
        const y = Math.max(terrainHeight(x, z) + 0.02, sample.y - sample.bank * offset - 0.42);
        rails.push({
          x, y, z, scale: 1, rot: -sample.heading + (side > 0 ? Math.PI : 0),
          chunk: chunkOfFraction(fraction),
          color: railTint.setScalar(0.92 + ((i / 3) % 5) * 0.03).clone()
        });
      }
    }
    // Tire stacks on corner apexes, found as curvature peaks.
    let lastApex = -400;
    for (let i = 60; i < TRACK_SAMPLES.length - 60; i++) {
      const sample = TRACK_SAMPLES[i];
      const curv = Math.abs(sample.curvature);
      if (curv < 0.0062 || i - lastApex < 110) continue;
      if (curv < Math.abs(TRACK_SAMPLES[i - 25].curvature) || curv < Math.abs(TRACK_SAMPLES[i + 25].curvature)) continue;
      lastApex = i;
      const inside = sample.curvature > 0 ? 1 : -1;
      for (let k = -2; k <= 2; k++) {
        const s = TRACK_SAMPLES[(i + k * 4 + TRACK_SAMPLES.length) % TRACK_SAMPLES.length];
        const offset = inside * (s.corridorHalf - 1.15);
        tires.push({
          x: s.x + s.nx * offset,
          y: heightOnTrack(s, offset) - 0.05,
          z: s.z + s.nz * offset,
          scale: 1, rot: -s.heading, chunk: chunkOfFraction(s.s / TRACK_LENGTH)
        });
      }
    }
    // Extra tire wall and cone line around the lighthouse hairpin.
    for (let fraction = 0.552; fraction < 0.648; fraction += 0.0056) {
      const sample = sampleAtFraction(fraction);
      const outside = sample.curvature > 0 ? -1 : 1;
      const tireOffset = outside * (sample.corridorHalf + 1.5);
      tires.push({
        x: sample.x + sample.nx * tireOffset,
        y: Math.max(terrainHeight(sample.x + sample.nx * tireOffset, sample.z + sample.nz * tireOffset), sample.y - 0.5),
        z: sample.z + sample.nz * tireOffset,
        scale: 1.05, rot: -sample.heading, chunk: chunkOfFraction(fraction)
      });
      const coneOffset = -outside * (sample.corridorHalf - 0.4);
      cones.push({
        x: sample.x + sample.nx * coneOffset,
        y: heightOnTrack(sample, coneOffset) - 0.02,
        z: sample.z + sample.nz * coneOffset,
        scale: 1, rot: -sample.heading, chunk: chunkOfFraction(fraction)
      });
    }
    for (let k = 0; k < 8; k++) {
      const sample = sampleAtDistance(-14 - k * 6);
      for (const side of [-1, 1]) {
        const offset = side * 6.1;
        cones.push({
          x: sample.x + sample.nx * offset,
          y: heightOnTrack(sample, offset) - 0.02,
          z: sample.z + sample.nz * offset,
          scale: 1, rot: k * 0.7, chunk: chunkOfFraction(sample.s / TRACK_LENGTH)
        });
      }
    }
    this.addInstanced(guardrailGeo(), this.propMaterial, rails, { castShadow: false, receiveShadow: true });
    this.addInstanced(tireStackGeo(), this.propMaterial, tires, { castShadow: true });
    this.addInstanced(coneGeo(), this.propMaterial, cones, { castShadow: true });

    // Chevron boards outside sharp corners, facing approaching traffic.
    let lastChevron = -300;
    for (let i = 80; i < TRACK_SAMPLES.length - 80; i += 4) {
      const sample = TRACK_SAMPLES[i];
      if (Math.abs(sample.curvature) < 0.0058 || i - lastChevron < 130) continue;
      lastChevron = i;
      const fraction = sample.s / TRACK_LENGTH;
      if (fraction > BRIDGE_A && fraction < BRIDGE_B) continue;
      const outside = sample.curvature > 0 ? -1 : 1;
      this.addSign(fraction, outside, sample.corridorHalf + 2.6, 3.4, 1.9, sample.curvature > 0 ? "chevronL" : "chevronR", 1.55);
    }
    // Named place boards. The welcome board frames the spawn view.
    this.addSign(0.052, -1, 13.5, 11.5, 3.4, "welcome", 3.1);
    this.addSign(0.032, 1, 13.5, 5.6, 2.8, "harbor", 2.5);
    this.addSign(0.335, 1, 12.5, 5.6, 2.8, "coffee", 2.5);
    this.addSign(0.528, lighthouseSide, 13, 5.6, 2.8, "lighthouseSign", 2.5);
    this.addSign(0.545, -lighthouseSide, 12, 2.6, 2.6, "hairpin", 2.1);
    this.addSign(1 / 3 - 0.006, 1, 10.5, 2.4, 2.4, "sector1", 2.0);
    this.addSign(2 / 3 - 0.006, 1, 10.5, 2.4, 2.4, "sector2", 2.0);
    this.addSign(0.994, 1, 10.5, 2.4, 2.4, "sector3", 2.0);
    this.addSign(1000 / TRACK_LENGTH, -1, 10.5, 2.2, 2.2, "km1", 1.9);
    this.addSign(2000 / TRACK_LENGTH, -1, 10.5, 2.2, 2.2, "km2", 1.9);
    this.buildGantry(0.016, "banner", 12.5, 1.9);
    this.buildGantry(1 / 3, "sector1", 3.2, 3.2);
    this.buildGantry(2 / 3, "sector2", 3.2, 3.2);
  }

  private buildGantry(fraction: number, cellName: string, boardW: number, boardH: number): void {
    const sample = sampleAtFraction(fraction);
    const chunk = this.chunks[chunkOfFraction(fraction)];
    const steel = new THREE.Color(0x2c454e);
    const accent = new THREE.Color(0xd08a3e);
    const tops: THREE.Vector3[] = [];
    for (const side of [-1, 1]) {
      const offset = side * 7.6;
      const bx = sample.x + sample.nx * offset;
      const bz = sample.z + sample.nz * offset;
      const by = heightOnTrack(sample, offset) - 0.1;
      // Lattice post: two chords with cross braces.
      for (const along of [-0.45, 0.45]) {
        chunk.propBatch.addCylinderBetween(
          new THREE.Vector3(bx + sample.tx * along, by, bz + sample.tz * along),
          new THREE.Vector3(bx + sample.tx * along, by + 7.4, bz + sample.tz * along),
          0.14, 0.11, steel, 6
        );
      }
      for (let level = 0; level < 4; level++) {
        const y0 = by + level * 1.85;
        chunk.propBatch.addCylinderBetween(
          new THREE.Vector3(bx - sample.tx * 0.45, y0, bz - sample.tz * 0.45),
          new THREE.Vector3(bx + sample.tx * 0.45, y0 + 1.85, bz + sample.tz * 0.45),
          0.05, 0.05, steel, 4
        );
      }
      chunk.propBatch.addBox(1.7, 0.7, 1.7, bx, by + 0.2, bz, new THREE.Color(0x8f8b80), -sample.heading);
      tops.push(new THREE.Vector3(bx, by + 7.4, bz));
    }
    // Truss beam across the road with a warm accent chord.
    const beamY = sample.y + 7.55;
    for (const along of [-0.45, 0.45]) {
      chunk.propBatch.addCylinderBetween(
        new THREE.Vector3(tops[0].x + sample.tx * along, beamY, tops[0].z + sample.tz * along),
        new THREE.Vector3(tops[1].x + sample.tx * along, beamY, tops[1].z + sample.tz * along),
        0.13, 0.13, steel, 6
      );
      chunk.propBatch.addCylinderBetween(
        new THREE.Vector3(tops[0].x + sample.tx * along, beamY - 1.05, tops[0].z + sample.tz * along),
        new THREE.Vector3(tops[1].x + sample.tx * along, beamY - 1.05, tops[1].z + sample.tz * along),
        0.09, 0.09, accent, 5
      );
    }
    for (let k = 0; k <= 8; k++) {
      const t = k / 8;
      const x = lerp(tops[0].x, tops[1].x, t);
      const z = lerp(tops[0].z, tops[1].z, t);
      chunk.propBatch.addCylinderBetween(
        new THREE.Vector3(x, beamY - 1.05, z),
        new THREE.Vector3(x, beamY, z),
        0.045, 0.045, steel, 4
      );
    }
    // Board hung below the beam, readable from both directions.
    const rotY = Math.atan2(-sample.tx, -sample.tz);
    for (const flip of [0, Math.PI]) {
      const board = new THREE.PlaneGeometry(boardW, boardH);
      chunk.atlasBatch.add(
        board,
        composeMatrix(
          sample.x - sample.tx * Math.cos(flip) * 0.52,
          beamY - 1.05 - boardH / 2 + 0.35,
          sample.z - sample.tz * Math.cos(flip) * 0.52,
          rotY + flip
        ),
        new THREE.Color(1, 1, 1),
        this.textures.cells[cellName]
      );
    }
  }

  // -------------------------------------------------------------------------
  // Estuary bridge: tied arch main span, pylon approaches, concrete parapets
  // -------------------------------------------------------------------------

  private buildBridge(): void {
    const steelBatch = new GeoBatch();
    const concreteBatch = new GeoBatch();
    const steel = new THREE.Color(0x2f6f7e);
    const steelDark = new THREE.Color(0x24525e);
    const concrete = new THREE.Color(0x9b968a);
    const concreteDark = new THREE.Color(0x7e7a6f);
    const startIndex = Math.round(BRIDGE_A * TRACK_SAMPLES.length);
    const endIndex = Math.round(BRIDGE_B * TRACK_SAMPLES.length);

    // Parapets: vertical face plus a cap ledge, both sides, full span.
    for (const side of [-1, 1]) {
      const positions: number[] = [];
      const uvs: number[] = [];
      const indices: number[] = [];
      let row = 0;
      for (let i = startIndex; i <= endIndex; i += 3) {
        const sample = TRACK_SAMPLES[i % TRACK_SAMPLES.length];
        const deckY = this.roadHeightAt(sample, side * 6.4);
        const outerX = sample.x + sample.nx * side * 6.85;
        const outerZ = sample.z + sample.nz * side * 6.85;
        const innerX = sample.x + sample.nx * side * 6.30;
        const innerZ = sample.z + sample.nz * side * 6.30;
        positions.push(
          outerX, deckY - 1.15, outerZ,
          outerX, deckY + 1.02, outerZ,
          innerX, deckY + 1.02, innerZ,
          innerX, deckY - 0.05, innerZ
        );
        const u = sample.s / 6;
        uvs.push(u, 0, u, 0.9, u, 1.05, u, 0.55);
        if (row > 0) {
          const a = (row - 1) * 4;
          const b = row * 4;
          for (let k = 0; k < 3; k++) {
            if (side > 0) indices.push(a + k, b + k, a + k + 1, b + k, b + k + 1, a + k + 1);
            else indices.push(a + k, a + k + 1, b + k, b + k, a + k + 1, b + k + 1);
          }
        }
        row++;
      }
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(positions), 3));
      geometry.setAttribute("uv", new THREE.BufferAttribute(new Float32Array(uvs), 2));
      geometry.setIndex(indices);
      geometry.computeVertexNormals();
      const material = this.surfaceMaterial(this.textures.concrete, 0.92, 0.8);
      material.side = THREE.DoubleSide;
      const parapet = new THREE.Mesh(geometry, material);
      parapet.castShadow = true;
      parapet.receiveShadow = true;
      this.group.add(parapet);
      // Reflector studs along the cap.
      for (let i = startIndex + 6; i < endIndex; i += 12) {
        const sample = TRACK_SAMPLES[i % TRACK_SAMPLES.length];
        const offset = side * 6.32;
        concreteBatch.addBox(
          0.5, 0.16, 0.08,
          sample.x + sample.nx * offset,
          this.roadHeightAt(sample, offset) + 0.82,
          sample.z + sample.nz * offset,
          new THREE.Color(0xe8b45c),
          -sample.heading
        );
      }
    }

    // Edge girders under the deck.
    for (let i = startIndex; i < endIndex; i += 6) {
      const sample = TRACK_SAMPLES[i % TRACK_SAMPLES.length];
      for (const side of [-1, 1]) {
        const offset = side * 6.1;
        steelBatch.addBox(
          8.4, 1.15, 0.5,
          sample.x + sample.nx * offset,
          sample.y - 0.85,
          sample.z + sample.nz * offset,
          steelDark,
          -sample.heading
        );
      }
      // Cross beams tying the girders.
      steelBatch.addBox(0.45, 0.8, 12.2, sample.x, sample.y - 1.0, sample.z, steelDark, -sample.heading);
    }

    // Tied arch over the main channel crossing.
    const archA = 0.178;
    const archB = 0.238;
    const archPoints: Record<string, THREE.Vector3[]> = { "-1": [], "1": [] };
    const archSteps = 26;
    for (const side of [-1, 1]) {
      for (let k = 0; k <= archSteps; k++) {
        const t = k / archSteps;
        const sample = sampleAtFraction(lerp(archA, archB, t));
        const offset = side * 7.15;
        const rise = Math.sin(t * Math.PI) * 20.5;
        archPoints[String(side)].push(new THREE.Vector3(
          sample.x + sample.nx * offset,
          sample.y + 0.6 + rise,
          sample.z + sample.nz * offset
        ));
      }
      const points = archPoints[String(side)];
      for (let k = 0; k < archSteps; k++) {
        steelBatch.addCylinderBetween(points[k], points[k + 1], 0.46, 0.46, steel, 8);
        // Second chord below the rib near the springing for depth.
        if (k < 5 || k > archSteps - 6) {
          const a = points[k].clone();
          a.y -= 1.1;
          const b = points[k + 1].clone();
          b.y -= 1.1;
          steelBatch.addCylinderBetween(a, b, 0.24, 0.24, steelDark, 6);
          steelBatch.addCylinderBetween(points[k], a, 0.12, 0.12, steelDark, 5);
        }
      }
      // Hangers from rib to deck edge.
      for (let k = 2; k < archSteps; k += 2) {
        const t = k / archSteps;
        const sample = sampleAtFraction(lerp(archA, archB, t));
        const offset = side * 6.55;
        steelBatch.addCylinderBetween(
          points[k],
          new THREE.Vector3(
            sample.x + sample.nx * offset,
            this.roadHeightAt(sample, offset) + 0.95,
            sample.z + sample.nz * offset
          ),
          0.065, 0.065, steelDark, 5
        );
      }
      // Springing blocks where the rib meets the deck.
      for (const t of [0, 1]) {
        const sample = sampleAtFraction(lerp(archA, archB, t));
        const offset = side * 7.15;
        concreteBatch.addBox(
          4.6, 2.6, 2.2,
          sample.x + sample.nx * offset,
          sample.y + 0.4,
          sample.z + sample.nz * offset,
          concrete,
          -sample.heading
        );
      }
    }
    // Cross bracing between the ribs over the roadway.
    for (const t of [0.30, 0.42, 0.5, 0.58, 0.70]) {
      const k = Math.round(t * archSteps);
      steelBatch.addCylinderBetween(archPoints["-1"][k], archPoints["1"][k], 0.20, 0.20, steel, 6);
      const k2 = Math.min(archSteps, k + 2);
      steelBatch.addCylinderBetween(archPoints["-1"][k], archPoints["1"][k2], 0.10, 0.10, steelDark, 5);
      steelBatch.addCylinderBetween(archPoints["1"][k], archPoints["-1"][k2], 0.10, 0.10, steelDark, 5);
    }

    // Pylon pairs standing in the estuary and on the approach banks.
    const wood = new THREE.Color(0x5d4a36);
    for (const fraction of [0.166, 0.196, 0.226, 0.248]) {
      const sample = sampleAtFraction(fraction);
      for (const side of [-1, 1]) {
        const offset = side * 4.7;
        const x = sample.x + sample.nx * offset;
        const z = sample.z + sample.nz * offset;
        concreteBatch.addCylinderBetween(
          new THREE.Vector3(x, -3.6, z),
          new THREE.Vector3(x, sample.y - 0.9, z),
          1.15, 0.95, concrete, 10
        );
        concreteBatch.addBox(3.4, 1.1, 3.4, x, -2.9, z, concreteDark, -sample.heading);
        // Timber fender piles around the waterline.
        for (let f = 0; f < 4; f++) {
          const a = (f / 4) * Math.PI * 2 + 0.4;
          concreteBatch.addCylinderBetween(
            new THREE.Vector3(x + Math.cos(a) * 1.9, -3.2, z + Math.sin(a) * 1.9),
            new THREE.Vector3(x + Math.cos(a) * 1.9, 0.6, z + Math.sin(a) * 1.9),
            0.16, 0.14, wood, 6
          );
        }
      }
      concreteBatch.addBox(1.6, 1.3, 12.6, sample.x, sample.y - 1.55, sample.z, concrete, -sample.heading);
    }

    // Bridge lamps on both parapets.
    const lampSpecs: InstanceSpec[] = [];
    const headSpecs: InstanceSpec[] = [];
    for (let fraction = BRIDGE_A + 0.008; fraction < BRIDGE_B; fraction += 0.011) {
      const sample = sampleAtFraction(fraction);
      for (const side of [-1, 1]) {
        const offset = side * 6.55;
        const x = sample.x + sample.nx * offset;
        const z = sample.z + sample.nz * offset;
        const y = this.roadHeightAt(sample, offset) + 0.95;
        const rot = -sample.heading + (side > 0 ? Math.PI : 0);
        lampSpecs.push({ x, y, z, scale: 0.82, rot, chunk: chunkOfFraction(fraction) });
        headSpecs.push({
          x: x - sample.nx * side * 1.23, y: y + 4.95, z: z - sample.nz * side * 1.23,
          scale: 1, rot, chunk: chunkOfFraction(fraction)
        });
      }
    }
    this.addInstanced(lampGeo(), this.propMaterial, lampSpecs, { castShadow: false });
    this.addInstanced(new THREE.BoxGeometry(0.55, 0.16, 0.34), this.lampHeadMaterial, headSpecs, {
      castShadow: false, receiveShadow: false
    });

    const steelMesh = new THREE.Mesh(steelBatch.build(), this.steelMaterial);
    steelMesh.castShadow = true;
    steelMesh.receiveShadow = true;
    this.group.add(steelMesh);
    const concreteMesh = new THREE.Mesh(concreteBatch.build(), this.propMaterial);
    concreteMesh.castShadow = true;
    concreteMesh.receiveShadow = true;
    this.group.add(concreteMesh);
  }

  // -------------------------------------------------------------------------
  // Harbor: quay, warehouses, container yard, lattice crane, fishing boats
  // -------------------------------------------------------------------------

  private buildHarbor(): void {
    const rng = mulberry(4451);
    // Three longitudinal slices so frustum culling can drop most of the
    // harbor when the camera is up in the highland.
    const slices = [
      { prop: new GeoBatch(), atlas: new GeoBatch(), steel: new GeoBatch() },
      { prop: new GeoBatch(), atlas: new GeoBatch(), steel: new GeoBatch() },
      { prop: new GeoBatch(), atlas: new GeoBatch(), steel: new GeoBatch() }
    ];
    const sliceFor = (x: number): number => (x < -95 ? 0 : x > 95 ? 2 : 1);
    const quayTop = 1.05;
    const concrete = new THREE.Color(0x96917f);
    const darkConcrete = new THREE.Color(0x6e6a5f);

    // Quay slab and edge wall down into the water, with a painted safety
    // line, bollards and tire fenders along the face.
    for (let slice = 0; slice < 3; slice++) {
      const x0 = [-315, -95, 95][slice];
      const x1 = [-95, 95, 315][slice];
      const cx = (x0 + x1) / 2;
      const w = x1 - x0;
      slices[slice].prop.addBox(w, 0.5, 54, cx, quayTop - 0.25, 327, concrete);
      slices[slice].prop.addBox(w, 3.4, 2.2, cx, quayTop - 1.7, 353.5, darkConcrete);
      slices[slice].prop.addBox(w, 0.06, 0.55, cx, quayTop + 0.03, 348.5, new THREE.Color(0xe3c26a));
      slices[slice].prop.addBox(w, 0.06, 0.4, cx, quayTop + 0.03, 305, new THREE.Color(0xe6e0d0));
    }
    const bollardColor = new THREE.Color(0x33383c);
    for (let x = -300; x <= 300; x += 24) {
      const slice = slices[sliceFor(x)];
      slice.prop.addCylinderBetween(
        new THREE.Vector3(x, quayTop, 350.6),
        new THREE.Vector3(x, quayTop + 0.85, 350.6),
        0.30, 0.24, bollardColor, 8
      );
      slice.prop.addBox(0.85, 0.22, 0.85, x, quayTop + 0.9, 350.6, bollardColor);
      const fender = new THREE.TorusGeometry(0.55, 0.24, 6, 12);
      slice.prop.add(fender, composeMatrix(x + 9, 0.1, 355.2, 0, 1, 1, 0, 0), new THREE.Color(0x242628));
    }

    // Warehouses with facade atlas walls, metal prism roofs, docks and vents.
    const warehouses: Array<[number, number, number]> = [
      [-218, 72, 0.02], [-112, 84, -0.015], [2, 78, 0.01], [112, 84, -0.02], [218, 70, 0.03]
    ];
    for (const [x, w, rot] of warehouses) {
      const slice = slices[sliceFor(x)];
      const z = 287;
      const h = 12.5;
      slice.atlas.addAtlasBox(
        w, h, 27, x, quayTop + h / 2 - 0.4, z,
        this.textures.cells.warehouse, this.textures.cells.roofMetal,
        new THREE.Color(0.96, 0.95, 0.92), rot
      );
      const roof = prismGeo(w + 3.5, 4.6, 30.5);
      slice.atlas.add(
        roof,
        composeMatrix(x, quayTop + h - 0.4, z, rot),
        new THREE.Color(0.92, 0.94, 0.96),
        this.textures.cells.roofMetal
      );
      // Loading dock, canopy and roof vents.
      slice.prop.addBox(w * 0.72, 1.1, 4.2, x, quayTop + 0.55, z - 15.6, darkConcrete, rot);
      slice.prop.addBox(w * 0.72, 0.22, 5.2, x, quayTop + 5.6, z - 16.2, new THREE.Color(0x8c4f3d), rot, 0.10);
      for (let v = -1; v <= 1; v++) {
        slice.prop.addCylinderBetween(
          new THREE.Vector3(x + v * w * 0.28, quayTop + h + 3.4, z),
          new THREE.Vector3(x + v * w * 0.28, quayTop + h + 5.1, z),
          0.55, 0.7, new THREE.Color(0x7d8489), 8
        );
      }
      // Contact shade skirt.
      slice.prop.addBox(w + 3, 0.1, 30, x, quayTop + 0.02, z, new THREE.Color(0x4c4a42), rot);
    }

    // Container yard: aligned stacks in the front yard and on the quay,
    // muted fictional line colors, corrugated atlas sides.
    const containerSpecs: InstanceSpec[] = [];
    const containerColors = [0xa34a3c, 0x2f6f7e, 0xc07f3e, 0x4d6b8a, 0x5f7350, 0x8a8d90, 0x74584a]
      .map((c) => new THREE.Color(c));
    const stackRow = (x: number, z: number, rotY: number, maxLevels: number): void => {
      const levels = 1 + Math.floor(rng() * maxLevels);
      for (let level = 0; level < levels; level++) {
        containerSpecs.push({
          x, y: quayTop + 1.3 + level * 2.62, z, scale: 1, rot: rotY,
          chunk: chunkOfFraction(nearestTrackCoarse(x, z).sample.s / TRACK_LENGTH),
          color: containerColors[Math.floor(rng() * containerColors.length)]
        });
      }
    };
    for (let x = -288; x <= 288; x += 13.4) {
      if (Math.abs(x % 80) < 7) continue; // driving lanes through the yard
      if (rng() < 0.82) stackRow(x + (rng() - 0.5) * 1.5, 246 + (rng() - 0.5) * 2, (rng() - 0.5) * 0.05, 2);
      if (rng() < 0.7) stackRow(x + 6 + (rng() - 0.5) * 1.5, 262 + (rng() - 0.5) * 2, (rng() - 0.5) * 0.05, 3);
      if (rng() < 0.62 && Math.abs(x - 128) > 26) stackRow(x, 318 + (rng() - 0.5) * 2, (rng() - 0.5) * 0.04, 3);
      if (rng() < 0.4 && Math.abs(x - 128) > 26) stackRow(x + 6.5, 334, Math.PI / 2 + (rng() - 0.5) * 0.05, 2);
    }
    const containerGeo = new THREE.BoxGeometry(12.2, 2.6, 2.5);
    {
      const uv = containerGeo.attributes.uv as THREE.BufferAttribute;
      const rect = this.textures.cells.container;
      for (let face = 0; face < 6; face++) {
        for (let v = 0; v < 4; v++) {
          const i = face * 4 + v;
          uv.setXY(i, rect.u0 + uv.getX(i) * (rect.u1 - rect.u0), rect.v0 + uv.getY(i) * (rect.v1 - rect.v0));
        }
      }
    }
    const containerMaterial = new THREE.MeshStandardMaterial({
      map: this.textures.atlas, vertexColors: true, roughness: 0.62, metalness: 0.22, envMapIntensity: 0.55
    });
    // Containers instance per harbor slice instead of track chunk so the
    // whole yard culls as three draws.
    for (let slice = 0; slice < 3; slice++) {
      const list = containerSpecs.filter((spec) => sliceFor(spec.x) === slice);
      if (list.length === 0) continue;
      const mesh = new THREE.InstancedMesh(containerGeo, containerMaterial, list.length);
      const matrix = new THREE.Matrix4();
      const quaternion = new THREE.Quaternion();
      const euler = new THREE.Euler();
      list.forEach((spec, i) => {
        euler.set(0, spec.rot, 0);
        quaternion.setFromEuler(euler);
        matrix.compose(new THREE.Vector3(spec.x, spec.y, spec.z), quaternion, new THREE.Vector3(1, 1, 1));
        mesh.setMatrixAt(i, matrix);
        mesh.setColorAt(i, spec.color as THREE.Color);
      });
      mesh.instanceMatrix.needsUpdate = true;
      if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
      mesh.computeBoundingSphere();
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      this.group.add(mesh);
    }

    // Crates, barrels and pallet stacks scattered at dock doors.
    const crateSpecs: InstanceSpec[] = [];
    const barrelSpecs: InstanceSpec[] = [];
    const barrelColors = [0x2f6f7e, 0xa34a3c, 0x4d6b8a, 0x6d7f4d].map((c) => new THREE.Color(c));
    for (let i = 0; i < 90; i++) {
      const x = -290 + rng() * 580;
      const z = rng() < 0.55 ? 266 + rng() * 8 : 306 + rng() * 34;
      if (Math.abs(x - 128) < 18 && z > 300) continue;
      const chunk = chunkOfFraction(nearestTrackCoarse(x, z).sample.s / TRACK_LENGTH);
      if (rng() < 0.55) {
        crateSpecs.push({
          x, y: quayTop + 0.65, z, scale: 0.9 + rng() * 0.9, rot: rng() * Math.PI, chunk,
          color: new THREE.Color(0.92 + rng() * 0.14, 0.9 + rng() * 0.1, 0.85)
        });
        if (rng() < 0.4) {
          crateSpecs.push({
            x: x + (rng() - 0.5), y: quayTop + 1.95, z: z + (rng() - 0.5),
            scale: 0.8 + rng() * 0.6, rot: rng() * Math.PI, chunk,
            color: new THREE.Color(0.9, 0.88, 0.84)
          });
        }
      } else {
        barrelSpecs.push({
          x, y: quayTop, z, scale: 1, rot: rng() * Math.PI, chunk,
          color: barrelColors[Math.floor(rng() * barrelColors.length)]
        });
      }
    }
    const crateGeo = new THREE.BoxGeometry(1.35, 1.3, 1.35);
    {
      const uv = crateGeo.attributes.uv as THREE.BufferAttribute;
      const rect = this.textures.cells.crate;
      for (let i = 0; i < uv.count; i++) {
        uv.setXY(i, rect.u0 + uv.getX(i) * (rect.u1 - rect.u0), rect.v0 + uv.getY(i) * (rect.v1 - rect.v0));
      }
    }
    this.addInstanced(crateGeo, containerMaterial, crateSpecs, { castShadow: true });
    this.addInstanced(barrelGeo(), this.propMaterial, barrelSpecs, { castShadow: true });

    // Quay lamps and a railing run with gaps at the boat ladders.
    const lampSpecs: InstanceSpec[] = [];
    const headSpecs: InstanceSpec[] = [];
    for (let x = -288; x <= 288; x += 36) {
      const chunk = chunkOfFraction(nearestTrackCoarse(x, 344).sample.s / TRACK_LENGTH);
      lampSpecs.push({ x, y: quayTop, z: 344, scale: 1, rot: Math.PI, chunk });
      headSpecs.push({ x, y: quayTop + 6.05, z: 342.5, scale: 1, rot: 0, chunk });
    }
    this.addInstanced(lampGeo(), this.propMaterial, lampSpecs, { castShadow: false });
    this.addInstanced(new THREE.BoxGeometry(0.55, 0.16, 0.34), this.lampHeadMaterial, headSpecs, {
      castShadow: false, receiveShadow: false
    });
    const railColor = new THREE.Color(0x8d9291);
    for (let x = -300; x < 300; x += 12) {
      if (Math.abs((x + 300) % 72) < 6) continue;
      const slice = slices[sliceFor(x + 6)];
      slice.prop.addCylinderBetween(
        new THREE.Vector3(x, quayTop + 1.05, 352.6),
        new THREE.Vector3(x + 12, quayTop + 1.05, 352.6),
        0.045, 0.045, railColor, 5
      );
      slice.prop.addCylinderBetween(
        new THREE.Vector3(x, quayTop, 352.6),
        new THREE.Vector3(x, quayTop + 1.05, 352.6),
        0.05, 0.05, railColor, 5
      );
    }

    this.buildCrane(slices[2].steel, slices[2].prop);
    this.buildBoats(slices);

    for (const slice of slices) {
      if (!slice.prop.empty) {
        const mesh = new THREE.Mesh(slice.prop.build(), this.propMaterial);
        mesh.castShadow = true;
        mesh.receiveShadow = true;
        this.group.add(mesh);
      }
      if (!slice.atlas.empty) {
        const mesh = new THREE.Mesh(slice.atlas.build(), this.atlasMaterial);
        mesh.castShadow = true;
        mesh.receiveShadow = true;
        this.group.add(mesh);
      }
      if (!slice.steel.empty) {
        const mesh = new THREE.Mesh(slice.steel.build(), this.steelMaterial);
        mesh.castShadow = true;
        mesh.receiveShadow = true;
        this.group.add(mesh);
      }
    }
  }

  private buildCrane(steelBatch: GeoBatch, propBatch: GeoBatch): void {
    const cx = 128;
    const cz = 330;
    const quayTop = 1.05;
    const steel = new THREE.Color(0x2f6f7e);
    const steelDark = new THREE.Color(0x24525e);
    const accent = new THREE.Color(0xd08a3e);
    const legTop = quayTop + 30;
    // Four lattice legs on rail bogies.
    for (const dx of [-11, 11]) {
      for (const dz of [-9, 9]) {
        steelBatch.addCylinderBetween(
          new THREE.Vector3(cx + dx, quayTop, cz + dz),
          new THREE.Vector3(cx + dx * 0.82, legTop, cz + dz * 0.82),
          0.55, 0.42, steel, 7
        );
        propBatch.addBox(3.6, 1.1, 2.2, cx + dx, quayTop + 0.55, cz + dz, new THREE.Color(0x33383c));
      }
    }
    for (const level of [0.33, 0.66, 1]) {
      const y = quayTop + 30 * level;
      const spread = 1 - level * 0.18;
      for (const dz of [-9, 9]) {
        steelBatch.addCylinderBetween(
          new THREE.Vector3(cx - 11 * spread, y, cz + dz * spread),
          new THREE.Vector3(cx + 11 * spread, y, cz + dz * spread),
          0.22, 0.22, steelDark, 5
        );
      }
      for (const dx of [-11, 11]) {
        steelBatch.addCylinderBetween(
          new THREE.Vector3(cx + dx * spread, y, cz - 9 * spread),
          new THREE.Vector3(cx + dx * spread, y, cz + 9 * spread),
          0.22, 0.22, steelDark, 5
        );
      }
    }
    // Diagonal bracing on the portal faces.
    for (const dz of [-9, 9]) {
      steelBatch.addCylinderBetween(
        new THREE.Vector3(cx - 11, quayTop + 1, cz + dz),
        new THREE.Vector3(cx + 9.4, legTop - 1, cz + dz * 0.84),
        0.14, 0.14, steelDark, 5
      );
      steelBatch.addCylinderBetween(
        new THREE.Vector3(cx + 11, quayTop + 1, cz + dz),
        new THREE.Vector3(cx - 9.4, legTop - 1, cz + dz * 0.84),
        0.14, 0.14, steelDark, 5
      );
    }
    // Machinery house and A-frame apex.
    propBatch.addBox(13, 5.5, 11, cx, legTop + 2.75, cz - 2, new THREE.Color(0xd8cfbc));
    propBatch.addBox(13.6, 0.5, 11.6, cx, legTop + 5.7, cz - 2, accent);
    const apex = new THREE.Vector3(cx, legTop + 17, cz - 2);
    for (const dx of [-8, 8]) {
      steelBatch.addCylinderBetween(
        new THREE.Vector3(cx + dx, legTop + 4, cz - 2),
        apex,
        0.34, 0.26, steel, 6
      );
    }
    // Boom truss reaching south over the water, counter jib to the north.
    const boomRoot = new THREE.Vector3(cx, legTop + 3.5, cz + 4);
    const boomTip = new THREE.Vector3(cx, legTop + 9.5, cz + 58);
    const counterTip = new THREE.Vector3(cx, legTop + 7.5, cz - 34);
    const truss = (a: THREE.Vector3, b: THREE.Vector3): void => {
      const steps = 9;
      for (const dx of [-1.5, 1.5]) {
        steelBatch.addCylinderBetween(
          new THREE.Vector3(a.x + dx, a.y, a.z),
          new THREE.Vector3(b.x + dx * 0.4, b.y, b.z),
          0.26, 0.16, steel, 6
        );
        steelBatch.addCylinderBetween(
          new THREE.Vector3(a.x + dx, a.y - 2.4, a.z),
          new THREE.Vector3(b.x + dx * 0.4, b.y - 0.8, b.z),
          0.20, 0.12, steelDark, 5
        );
      }
      for (let k = 0; k <= steps; k++) {
        const t = k / steps;
        const px = lerp(a.x, b.x, t);
        const py = lerp(a.y, b.y, t);
        const pz = lerp(a.z, b.z, t);
        const spread = lerp(1.5, 0.6, t);
        const drop = lerp(2.4, 0.8, t);
        steelBatch.addCylinderBetween(
          new THREE.Vector3(px - spread, py, pz),
          new THREE.Vector3(px + spread, py, pz),
          0.09, 0.09, steelDark, 4
        );
        steelBatch.addCylinderBetween(
          new THREE.Vector3(px - spread, py - drop, pz),
          new THREE.Vector3(px + spread, py, pz),
          0.07, 0.07, steelDark, 4
        );
      }
    };
    truss(boomRoot, boomTip);
    truss(new THREE.Vector3(cx, legTop + 3.5, cz - 6), counterTip);
    // Tie bars from the apex.
    for (const dx of [-1.2, 1.2]) {
      steelBatch.addCylinderBetween(apex, new THREE.Vector3(boomTip.x + dx * 0.4, boomTip.y, boomTip.z), 0.09, 0.09, steelDark, 4);
      steelBatch.addCylinderBetween(apex, new THREE.Vector3(counterTip.x + dx * 0.4, counterTip.y, counterTip.z), 0.09, 0.09, steelDark, 4);
    }
    propBatch.addBox(7, 4.5, 5, counterTip.x, counterTip.y - 3.4, counterTip.z + 2, new THREE.Color(0x6e6a5f));
    // Operator cab under the boom root.
    propBatch.addBox(3.2, 3.0, 3.2, cx + 3.4, legTop + 0.4, cz + 8, new THREE.Color(0x37505c));
    // Suspended container on cables, swaying gently in update.
    const load = new THREE.Group();
    const trolleyZ = cz + 40;
    const trolleyY = lerp(boomRoot.y, boomTip.y, (trolleyZ - boomRoot.z) / (boomTip.z - boomRoot.z)) - 1.6;
    load.position.set(cx, trolleyY, trolleyZ);
    const cableMaterial = new THREE.MeshStandardMaterial({ color: 0x2c2e30, roughness: 0.6, metalness: 0.5 });
    for (const dx of [-5.4, 5.4]) {
      for (const dz of [-1.1, 1.1]) {
        const cable = new THREE.Mesh(new THREE.CylinderGeometry(0.035, 0.035, 15, 4), cableMaterial);
        cable.position.set(dx, -7.5, dz);
        load.add(cable);
      }
    }
    const spreader = new THREE.Mesh(
      new THREE.BoxGeometry(12.4, 0.7, 2.7),
      new THREE.MeshStandardMaterial({ color: 0xd08a3e, roughness: 0.55, metalness: 0.3 })
    );
    spreader.position.y = -15.2;
    load.add(spreader);
    const containerGeo = new THREE.BoxGeometry(12.2, 2.6, 2.5);
    {
      const uv = containerGeo.attributes.uv as THREE.BufferAttribute;
      const rect = this.textures.cells.container;
      for (let face = 0; face < 6; face++) {
        for (let v = 0; v < 4; v++) {
          const i = face * 4 + v;
          uv.setXY(i, rect.u0 + uv.getX(i) * (rect.u1 - rect.u0), rect.v0 + uv.getY(i) * (rect.v1 - rect.v0));
        }
      }
    }
    const hanging = new THREE.Mesh(
      containerGeo,
      new THREE.MeshStandardMaterial({ map: this.textures.atlas, color: 0x2f6f7e, roughness: 0.62, metalness: 0.22 })
    );
    hanging.position.y = -16.9;
    hanging.castShadow = true;
    load.add(hanging);
    this.craneLoad = load;
    this.group.add(load);
  }

  private buildBoats(
    slices: Array<{ prop: GeoBatch; atlas: GeoBatch; steel: GeoBatch }>
  ): void {
    const rng = mulberry(9917);
    const hullColors = [0xe4ddcb, 0x2f6f7e, 0xb84a3c, 0xd8cfbc, 0x4d6b8a].map((c) => new THREE.Color(c));
    const trimColors = [0x2f6f7e, 0xb84a3c, 0xd08a3e, 0x37505c].map((c) => new THREE.Color(c));
    // Boats are assembled in local space then transformed as a batch stamp.
    const stampBoat = (
      prop: GeoBatch,
      atlas: GeoBatch,
      x: number,
      z: number,
      rotY: number,
      scale: number,
      hullColor: THREE.Color,
      trimColor: THREE.Color
    ): void => {
      const local = new GeoBatch();
      const localAtlas = new GeoBatch();
      local.add(hullGeo(13, 4.1, 2.3), undefined, hullColor);
      local.addBox(8.6, 0.28, 3.55, -0.6, 0.78, 0, trimColor);
      localAtlas.addAtlasBox(
        3.6, 2.5, 3.1, -1.6, 2.05, 0,
        this.textures.cells.house, this.textures.cells.roofMetal,
        new THREE.Color(1, 1, 1)
      );
      local.addBox(4.1, 0.24, 3.5, -1.6, 3.42, 0, trimColor);
      local.addCylinderBetween(new THREE.Vector3(2.6, 0.8, 0), new THREE.Vector3(2.6, 9.6, 0), 0.09, 0.05, new THREE.Color(0x6d543a), 6);
      local.addCylinderBetween(new THREE.Vector3(2.6, 8.9, 0), new THREE.Vector3(-3.4, 3.8, 0), 0.045, 0.045, new THREE.Color(0x3a3d40), 4);
      local.addCylinderBetween(new THREE.Vector3(2.6, 9.4, 0), new THREE.Vector3(6.1, 1.9, 0), 0.045, 0.045, new THREE.Color(0x3a3d40), 4);
      local.addCylinderBetween(new THREE.Vector3(2.6, 5.6, 0), new THREE.Vector3(2.6, 5.6, 2.2), 0.05, 0.04, new THREE.Color(0x6d543a), 4);
      // Crates and net drum on deck.
      local.addBox(1.3, 1.1, 1.3, -4.6, 1.45, 0.8, new THREE.Color(0x9a7a52), 0.3);
      local.addCylinderBetween(new THREE.Vector3(0.6, 0.9, -1.0), new THREE.Vector3(0.6, 2.0, -1.0), 0.55, 0.55, new THREE.Color(0x4d6b52), 9);
      const matrix = composeMatrix(x, -0.15, z, rotY, scale);
      prop.add(local.build(), matrix, new THREE.Color(1, 1, 1));
      atlas.add(localAtlas.build(), matrix, new THREE.Color(1, 1, 1));
    };
    // Moored fleet along the quay face.
    for (let i = 0; i < 11; i++) {
      const x = -272 + i * 54 + (rng() - 0.5) * 16;
      if (Math.abs(x - 128) < 34) continue;
      const z = 372 + (i % 2) * 17 + rng() * 6;
      const slice = slices[x < -95 ? 0 : x > 95 ? 2 : 1];
      stampBoat(
        slice.prop, slice.atlas, x, z,
        (rng() - 0.5) * 0.5 + (i % 3 === 0 ? Math.PI : 0),
        0.85 + rng() * 0.45,
        hullColors[i % hullColors.length],
        trimColors[i % trimColors.length]
      );
    }
    // Four hero boats bobbing at anchor in the harbor basin.
    const heroSpots: Array<[number, number, number]> = [
      [-196, 418, 0.5], [-38, 436, -0.35], [86, 424, 2.7], [238, 408, -2.9]
    ];
    heroSpots.forEach(([x, z, rotY], idx) => {
      const prop = new GeoBatch();
      const atlas = new GeoBatch();
      stampBoat(prop, atlas, 0, 0, 0, 1.12, hullColors[idx % hullColors.length], trimColors[(idx + 1) % trimColors.length]);
      const boat = new THREE.Group();
      const hullMesh = new THREE.Mesh(prop.build(), this.propMaterial);
      hullMesh.castShadow = false;
      hullMesh.receiveShadow = true;
      const cabinMesh = new THREE.Mesh(atlas.build(), this.atlasMaterial);
      boat.add(hullMesh, cabinMesh);
      boat.position.set(x, -0.1, z);
      boat.rotation.y = rotY;
      this.boats.push({ group: boat, baseY: -0.1, phase: idx * 1.7 });
      this.group.add(boat);
    });
  }

  // -------------------------------------------------------------------------
  // Villages and houses
  // -------------------------------------------------------------------------

  private addHouse(
    chunk: Chunk,
    x: number,
    z: number,
    rotY: number,
    w: number,
    d: number,
    h: number,
    roofCell: string,
    tint: THREE.Color
  ): void {
    const y = terrainHeight(x, z);
    // Foundation skirt reaches into the slope so houses never float.
    chunk.propBatch.addBox(w + 0.7, 2.6, d + 0.7, x, y - 0.9, z, new THREE.Color(0x6b6259), rotY);
    chunk.atlasBatch.addAtlasBox(
      w, h, d, x, y + h / 2 + 0.25, z,
      this.textures.cells.house, this.textures.cells[roofCell], tint, rotY
    );
    const roof = prismGeo(w + 1.6, h * 0.52, d + 1.7);
    chunk.atlasBatch.add(
      roof,
      composeMatrix(x, y + h + 0.25, z, rotY),
      new THREE.Color(0.95, 0.93, 0.9),
      this.textures.cells[roofCell]
    );
    // Chimney, porch slab and posts on the road facing side.
    const cos = Math.cos(rotY);
    const sin = Math.sin(rotY);
    const local = (lx: number, lz: number): [number, number] => [
      x + lx * cos + lz * sin,
      z - lx * sin + lz * cos
    ];
    const [chX, chZ] = local(w * 0.28, 0);
    chunk.propBatch.addBox(0.85, 2.2, 0.85, chX, y + h + h * 0.42, chZ, new THREE.Color(0x8a5a48), rotY);
    const [poX, poZ] = local(0, d / 2 + 1.1);
    chunk.propBatch.addBox(w * 0.62, 0.22, 2.4, poX, y + 2.85, poZ, new THREE.Color(0x8c4f3d), rotY, 0.16);
    for (const lx of [-w * 0.28, w * 0.28]) {
      const [px, pz] = local(lx, d / 2 + 2.0);
      chunk.propBatch.addCylinderBetween(
        new THREE.Vector3(px, y, pz),
        new THREE.Vector3(px, y + 2.75, pz),
        0.09, 0.08, new THREE.Color(0x6d543a), 5
      );
    }
    // Contact shade and a worn path to the street.
    chunk.propBatch.addBox(w + 2.6, 0.09, d + 2.6, x, y + 0.06, z, new THREE.Color(0x4a5540), rotY);
    const [paX, paZ] = local(0, d / 2 + 4.6);
    chunk.propBatch.addBox(1.7, 0.08, 5.4, paX, terrainHeight(paX, paZ) + 0.07, paZ, new THREE.Color(0x9a8468), rotY);
  }

  private fenceRun(chunk: Chunk, points: Array<[number, number]>, height = 1.05): void {
    const wood = new THREE.Color(0x6d543a);
    const tops: THREE.Vector3[] = [];
    const mids: THREE.Vector3[] = [];
    for (let i = 0; i < points.length - 1; i++) {
      const [ax, az] = points[i];
      const [bx, bz] = points[i + 1];
      const length = Math.hypot(bx - ax, bz - az);
      const posts = Math.max(1, Math.round(length / 3.2));
      for (let k = 0; k <= posts; k++) {
        const t = k / posts;
        const x = lerp(ax, bx, t);
        const z = lerp(az, bz, t);
        const y = terrainHeight(x, z);
        chunk.propBatch.addCylinderBetween(
          new THREE.Vector3(x, y - 0.15, z),
          new THREE.Vector3(x, y + height, z),
          0.06, 0.05, wood, 5
        );
        tops.push(new THREE.Vector3(x, y + height - 0.08, z));
        mids.push(new THREE.Vector3(x, y + height * 0.52, z));
      }
    }
    for (let i = 0; i < tops.length - 1; i++) {
      chunk.propBatch.addCylinderBetween(tops[i], tops[i + 1], 0.04, 0.04, wood, 4);
      chunk.propBatch.addCylinderBetween(mids[i], mids[i + 1], 0.035, 0.035, wood, 4);
    }
  }

  private buildVillages(): void {
    const rng = mulberry(31415);
    const tints = [
      new THREE.Color(1, 0.97, 0.9), new THREE.Color(0.94, 0.9, 0.84),
      new THREE.Color(0.9, 0.94, 0.92), new THREE.Color(0.98, 0.88, 0.8),
      new THREE.Color(0.88, 0.9, 0.98)
    ];
    // Harbor village in the infield north of the start straight.
    for (let i = 0; i < 19; i++) {
      const row = i % 2;
      const x = -286 + Math.floor(i / 2) * 34 + (rng() - 0.5) * 9 + row * 13;
      const z = row === 0 ? 158 + (rng() - 0.5) * 7 : 124 + (rng() - 0.5) * 8;
      if (nearestTrackCoarse(x, z).distance < 24) continue;
      const chunk = this.chunks[chunkOfFraction(nearestTrackCoarse(x, z).sample.s / TRACK_LENGTH)];
      this.addHouse(
        chunk, x, z, (rng() - 0.5) * 0.14 + (row === 0 ? 0 : Math.PI),
        9.5 + rng() * 4, 8 + rng() * 2.5, 4.6 + rng() * 1.8,
        rng() < 0.72 ? "roofTile" : "roofMetal",
        tints[Math.floor(rng() * tints.length)]
      );
      if (rng() < 0.7) {
        this.fenceRun(chunk, [
          [x - 8, z + (row === 0 ? 9.5 : -9.5)],
          [x + 8, z + (row === 0 ? 9.5 : -9.5)]
        ]);
      }
    }
    // Village street lamps.
    const lampSpecs: InstanceSpec[] = [];
    const headSpecs: InstanceSpec[] = [];
    for (let x = -272; x <= 36; x += 38) {
      const z = 178;
      const y = terrainHeight(x, z);
      const chunk = chunkOfFraction(nearestTrackCoarse(x, z).sample.s / TRACK_LENGTH);
      lampSpecs.push({ x, y, z, scale: 0.92, rot: Math.PI, chunk });
      headSpecs.push({ x, y: y + 5.55, z: z - 1.38, scale: 1, rot: 0, chunk });
    }
    // Coffee highland village beside the gravel section.
    for (let i = 0; i < 9; i++) {
      const sample = sampleAtFraction(0.425 + i * 0.011);
      const side = i % 2 ? 1 : -1;
      const offset = side * (30 + rng() * 22);
      const x = sample.x + sample.nx * offset + (rng() - 0.5) * 12;
      const z = sample.z + sample.nz * offset + (rng() - 0.5) * 12;
      if (nearestTrackCoarse(x, z).distance < 22) continue;
      const chunk = this.chunks[chunkOfFraction(sample.s / TRACK_LENGTH)];
      this.addHouse(
        chunk, x, z, -sample.heading + (side > 0 ? Math.PI : 0) + (rng() - 0.5) * 0.3,
        8.5 + rng() * 3.5, 7.5 + rng() * 2, 4.4 + rng() * 1.5,
        rng() < 0.6 ? "roofTile" : "roofMetal",
        tints[Math.floor(rng() * tints.length)]
      );
    }
    // West coast cottages above the dirt section.
    for (let i = 0; i < 6; i++) {
      const sample = sampleAtFraction(0.73 + i * 0.03);
      const offset = 34 + rng() * 26;
      const x = sample.x + sample.nx * offset;
      const z = sample.z + sample.nz * offset;
      if (nearestTrackCoarse(x, z).distance < 24) continue;
      const y = terrainHeight(x, z);
      if (y < 2) continue;
      const chunk = this.chunks[chunkOfFraction(sample.s / TRACK_LENGTH)];
      this.addHouse(
        chunk, x, z, -sample.heading + Math.PI + (rng() - 0.5) * 0.4,
        8 + rng() * 3, 7 + rng() * 2, 4.2 + rng() * 1.4,
        "roofTile",
        tints[Math.floor(rng() * tints.length)]
      );
    }
    this.addInstanced(lampGeo(), this.propMaterial, lampSpecs, { castShadow: false });
    this.addInstanced(new THREE.BoxGeometry(0.55, 0.16, 0.34), this.lampHeadMaterial, headSpecs, {
      castShadow: false, receiveShadow: false
    });
  }

  // -------------------------------------------------------------------------
  // Lighthouse on the hairpin spur
  // -------------------------------------------------------------------------

  private buildLighthouse(): THREE.MeshStandardMaterial {
    const chunk = this.chunks[chunkOfFraction(0.605)];
    const { x, z } = LIGHTHOUSE_POS;
    const baseY = LIGHTHOUSE_POS.y;
    const darkSteel = new THREE.Color(0x26343b);
    const stone = new THREE.Color(0x6b6259);
    // Basalt plinth and apron rocks.
    chunk.propBatch.addCylinderBetween(
      new THREE.Vector3(x, baseY - 2.2, z),
      new THREE.Vector3(x, baseY + 1.1, z),
      6.4, 5.4, stone, 12
    );
    const rng = mulberry(60606);
    for (let i = 0; i < 9; i++) {
      const a = (i / 9) * Math.PI * 2 + rng() * 0.5;
      const dist = 8.5 + rng() * 6;
      const rx = x + Math.cos(a) * dist;
      const rz = z + Math.sin(a) * dist;
      if (nearestTrackCoarse(rx, rz).distance < 12) continue;
      const cluster = basaltClusterGeo(2000 + i * 17);
      chunk.propBatch.add(
        cluster,
        composeMatrix(rx, terrainHeight(rx, rz) - 0.4, rz, rng() * Math.PI, 1.1 + rng() * 1.3),
        new THREE.Color(1, 1, 1)
      );
    }
    // Tapered striped tower with atlas windows and door.
    const towerHeight = 25;
    const towerGeo = new THREE.CylinderGeometry(2.55, 3.9, towerHeight, 18, 1);
    {
      const uv = towerGeo.attributes.uv as THREE.BufferAttribute;
      const rect = this.textures.cells.lighthouseStripes;
      for (let i = 0; i < uv.count; i++) {
        const u = (uv.getX(i) * 2) % 1;
        uv.setXY(i, rect.u0 + u * (rect.u1 - rect.u0), rect.v0 + uv.getY(i) * (rect.v1 - rect.v0));
      }
    }
    chunk.atlasBatch.add(
      towerGeo,
      composeMatrix(x, baseY + 1.1 + towerHeight / 2, z, 0.6),
      new THREE.Color(1, 1, 1)
    );
    // Gallery deck with railing posts and rails.
    const galleryY = baseY + 1.1 + towerHeight;
    chunk.propBatch.addCylinderBetween(
      new THREE.Vector3(x, galleryY - 0.35, z),
      new THREE.Vector3(x, galleryY + 0.35, z),
      3.7, 3.45, darkSteel, 18
    );
    for (let i = 0; i < 14; i++) {
      const a = (i / 14) * Math.PI * 2;
      const px = x + Math.cos(a) * 3.45;
      const pz = z + Math.sin(a) * 3.45;
      chunk.propBatch.addCylinderBetween(
        new THREE.Vector3(px, galleryY + 0.35, pz),
        new THREE.Vector3(px, galleryY + 1.45, pz),
        0.045, 0.045, darkSteel, 4
      );
      const a2 = ((i + 1) / 14) * Math.PI * 2;
      chunk.propBatch.addCylinderBetween(
        new THREE.Vector3(px, galleryY + 1.45, pz),
        new THREE.Vector3(x + Math.cos(a2) * 3.45, galleryY + 1.45, z + Math.sin(a2) * 3.45),
        0.04, 0.04, darkSteel, 4
      );
    }
    // Lamp room: glowing glass, mullions, cap and finial. The glass is its
    // own mesh so update can pulse the emissive.
    const lampMaterial = new THREE.MeshStandardMaterial({
      color: 0xffd98a, emissive: 0xffb454, emissiveIntensity: 2.2,
      roughness: 0.25, metalness: 0.1, transparent: true, opacity: 0.94
    });
    const lamp = new THREE.Mesh(new THREE.CylinderGeometry(1.75, 1.75, 2.7, 12), lampMaterial);
    lamp.position.set(x, galleryY + 1.75, z);
    this.group.add(lamp);
    for (let i = 0; i < 8; i++) {
      const a = (i / 8) * Math.PI * 2;
      chunk.propBatch.addBox(
        0.14, 2.8, 0.14,
        x + Math.cos(a) * 1.78, galleryY + 1.75, z + Math.sin(a) * 1.78,
        darkSteel, -a
      );
    }
    const cap = new THREE.CylinderGeometry(0.25, 2.6, 2.5, 12);
    chunk.propBatch.add(cap, composeMatrix(x, galleryY + 4.35, z), darkSteel);
    const finial = new THREE.IcosahedronGeometry(0.34, 1);
    chunk.propBatch.add(finial, composeMatrix(x, galleryY + 5.85, z), new THREE.Color(0xb84a3c));
    // Rotating twin beam, subtle in late afternoon light.
    const beamMaterial = new THREE.MeshBasicMaterial({
      color: 0xffdf9e, transparent: true, opacity: 0.085,
      blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide, fog: false
    });
    for (const dir of [1, -1]) {
      const cone = new THREE.ConeGeometry(10, 135, 18, 1, true);
      cone.rotateZ(dir > 0 ? Math.PI / 2 : -Math.PI / 2);
      cone.translate(dir * 67.5, 0, 0);
      const beam = new THREE.Mesh(cone, beamMaterial);
      beam.renderOrder = 5;
      beam.frustumCulled = false;
      this.lighthouseBeam.add(beam);
    }
    this.lighthouseBeam.position.set(x, galleryY + 1.75, z);
    this.group.add(this.lighthouseBeam);
    // Keeper cottage, path stones and a fence around the spur.
    const cottageX = x + 13;
    const cottageZ = z + 7;
    this.addHouse(chunk, cottageX, cottageZ, 0.7, 10.5, 8, 4.8, "roofTile", new THREE.Color(1, 0.97, 0.9));
    const pathColor = new THREE.Color(0x9a8d76);
    for (let k = 0; k < 7; k++) {
      const t = k / 6;
      const px = lerp(x + 4.5, cottageX - 4, t);
      const pz = lerp(z + 2.5, cottageZ - 2, t);
      chunk.propBatch.addBox(1.5, 0.14, 1.1, px, terrainHeight(px, pz) + 0.1, pz, pathColor, rng() * 0.6);
    }
    const fencePoints: Array<[number, number]> = [];
    for (let i = 0; i <= 10; i++) {
      const a = (i / 10) * Math.PI * 1.55 + 2.2;
      fencePoints.push([x + Math.cos(a) * 15.5, z + Math.sin(a) * 15.5]);
    }
    this.fenceRun(chunk, fencePoints.filter(([fx, fz]) => nearestTrackCoarse(fx, fz).distance > 11));
    return lampMaterial;
  }

  // -------------------------------------------------------------------------
  // Backdrop: volcano, layered ridges, distant islands, cloud puffs
  // -------------------------------------------------------------------------

  private volcanoGeo(radius: number, height: number, seed: number): THREE.BufferGeometry {
    const radial = 48;
    const rings = 10;
    const positions: number[] = [];
    const colors: number[] = [];
    const uvs: number[] = [];
    const indices: number[] = [];
    const forest = new THREE.Color(0x4a6148);
    const rock = new THREE.Color(0x655a4e);
    const ash = new THREE.Color(0x453f3a);
    const craterColor = new THREE.Color(0x332e2a);
    const color = new THREE.Color();
    const pointAt = (ring: number, seg: number): [number, number, number] => {
      const t = ring / rings;
      const a = (seg / radial) * Math.PI * 2;
      const gully = fbm2(Math.cos(a) * 3.1 + seed, Math.sin(a) * 3.1 - seed, 3);
      const r = radius * Math.pow(1 - t, 0.82) * (0.86 + gully * 0.30) + radius * 0.055;
      let y = height * Math.pow(t, 1.18);
      // Crater bowl at the summit.
      if (t > 0.9) y -= (t - 0.9) / 0.1 * height * 0.055;
      y += (fbm2(a * 4.2, t * 6 + seed, 2) - 0.5) * height * 0.045 * (1 - t);
      return [Math.cos(a) * r, y, Math.sin(a) * r];
    };
    for (let ring = 0; ring <= rings; ring++) {
      const t = ring / rings;
      for (let seg = 0; seg <= radial; seg++) {
        const [px, py, pz] = pointAt(ring, seg % radial);
        positions.push(px, py, pz);
        uvs.push(seg / radial * 8, t * 3);
        if (t > 0.93) color.copy(craterColor);
        else if (t > 0.72) color.copy(ash).lerp(rock, (0.93 - t) / 0.21);
        else if (t > 0.38) color.copy(rock).lerp(forest, (0.72 - t) / 0.34 * 0.75);
        else color.copy(forest);
        const shade = 0.86 + fbm2(px * 0.01 + seed, pz * 0.01, 2) * 0.26;
        colors.push(color.r * shade, color.g * shade, color.b * shade);
      }
    }
    const row = radial + 1;
    for (let ring = 0; ring < rings; ring++) {
      for (let seg = 0; seg < radial; seg++) {
        const a = ring * row + seg;
        const b = a + 1;
        const c = a + row;
        const d = c + 1;
        indices.push(a, c, b, b, c, d);
      }
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(positions), 3));
    geometry.setAttribute("color", new THREE.BufferAttribute(new Float32Array(colors), 3));
    geometry.setAttribute("uv", new THREE.BufferAttribute(new Float32Array(uvs), 2));
    geometry.setIndex(indices);
    geometry.computeVertexNormals();
    return geometry;
  }

  private ridgeGeo(length: number, peakHeight: number, seed: number): THREE.BufferGeometry {
    const segments = 72;
    const positions: number[] = [];
    const colors: number[] = [];
    const uvs: number[] = [];
    const indices: number[] = [];
    const low = new THREE.Color(0x54685a);
    const high = new THREE.Color(0x7d8b7c);
    const color = new THREE.Color();
    // Three depth rows: foothill, mid slope, crest. The crest silhouette is
    // fbm driven so the range never reads as a row of cones.
    const rowsDef = [
      { z: 150, hScale: 0.06, shade: 0.82 },
      { z: 60, hScale: 0.45, shade: 0.94 },
      { z: 0, hScale: 1, shade: 1.05 },
      { z: -90, hScale: 0.55, shade: 0.9 }
    ];
    for (let r = 0; r < rowsDef.length; r++) {
      for (let i = 0; i <= segments; i++) {
        const t = i / segments;
        const x = (t - 0.5) * length;
        const crest = peakHeight * (0.42 + fbm2(t * 7.5 + seed, seed * 2.3, 3) * 0.85);
        const y = crest * rowsDef[r].hScale + (r === 0 ? -6 : 0);
        positions.push(x, y, rowsDef[r].z + (fbm2(t * 11 + seed, r * 3.7, 2) - 0.5) * 36);
        uvs.push(t * 10, r);
        color.copy(low).lerp(high, clamp(y / peakHeight, 0, 1)).multiplyScalar(rowsDef[r].shade);
        colors.push(color.r, color.g, color.b);
      }
    }
    const row = segments + 1;
    for (let r = 0; r < rowsDef.length - 1; r++) {
      for (let i = 0; i < segments; i++) {
        const a = r * row + i;
        const b = a + 1;
        const c = a + row;
        const d = c + 1;
        indices.push(a, b, c, b, d, c);
      }
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(positions), 3));
    geometry.setAttribute("color", new THREE.BufferAttribute(new Float32Array(colors), 3));
    geometry.setAttribute("uv", new THREE.BufferAttribute(new Float32Array(uvs), 2));
    geometry.setIndex(indices);
    geometry.computeVertexNormals();
    return geometry;
  }

  private buildBackdrop(): void {
    const backdropMaterial = new THREE.MeshStandardMaterial({
      vertexColors: true, roughness: 1, metalness: 0, envMapIntensity: 0.25
    });
    const volcano = new THREE.Mesh(this.volcanoGeo(470, 355, 7.3), backdropMaterial);
    volcano.position.set(-330, -8, -880);
    this.group.add(volcano);
    const sisterPeak = new THREE.Mesh(this.volcanoGeo(330, 245, 12.9), backdropMaterial);
    sisterPeak.position.set(430, -10, -820);
    this.group.add(sisterPeak);
    const northRidge = new THREE.Mesh(this.ridgeGeo(2400, 265, 3.1), backdropMaterial);
    northRidge.position.set(-60, 0, -760);
    this.group.add(northRidge);
    const northRidgeFar = new THREE.Mesh(this.ridgeGeo(2900, 340, 8.4), backdropMaterial);
    northRidgeFar.position.set(120, 6, -1050);
    this.group.add(northRidgeFar);
    // Distant islands on the sea horizon east and west.
    const islandMaterial = new THREE.MeshStandardMaterial({
      color: 0x5d7263, roughness: 1, metalness: 0, flatShading: true
    });
    const eastIsland = new THREE.Mesh(displacedBlob(1, 1, 21, 0.32, 0.3), islandMaterial);
    eastIsland.scale.set(300, 88, 190);
    eastIsland.position.set(1030, -14, -330);
    this.group.add(eastIsland);
    const westIsland = new THREE.Mesh(displacedBlob(1, 1, 33, 0.3, 0.3), islandMaterial);
    westIsland.scale.set(340, 72, 210);
    westIsland.position.set(-1080, -12, 300);
    this.group.add(westIsland);
    const southHeadland = new THREE.Mesh(displacedBlob(1, 1, 47, 0.34, 0.3), islandMaterial);
    southHeadland.scale.set(280, 64, 170);
    southHeadland.position.set(-820, -12, 760);
    this.group.add(southHeadland);

    // Merged cloud puffs drifting far above the circuit.
    const cloudBatch = new GeoBatch();
    const rng = mulberry(77123);
    const cloudColor = new THREE.Color(0xf7f1e2);
    for (let i = 0; i < 17; i++) {
      const cx = -950 + rng() * 1900;
      const cy = 300 + rng() * 130;
      const cz = -780 + rng() * 1250;
      const puffs = 3 + Math.floor(rng() * 3);
      for (let j = 0; j < puffs; j++) {
        const puff = displacedBlob(26 + rng() * 34, 0, i * 10 + j, 0.30, 0.22);
        cloudBatch.add(
          puff,
          composeMatrix(cx + j * 38 - puffs * 17, cy + (rng() - 0.5) * 12, cz + (rng() - 0.5) * 30),
          cloudColor
        );
      }
    }
    const clouds = new THREE.Mesh(
      cloudBatch.build(),
      new THREE.MeshBasicMaterial({
        vertexColors: true, transparent: true, opacity: 0.46, depthWrite: false, fog: false
      })
    );
    clouds.renderOrder = -5;
    clouds.frustumCulled = false;
    this.cloudGroup.add(clouds);
    this.group.add(this.cloudGroup);
  }

  // -------------------------------------------------------------------------
  // Chunk finalization, stats, quality and per frame update
  // -------------------------------------------------------------------------

  private finalizeChunks(): void {
    for (const chunk of this.chunks) {
      if (!chunk.propBatch.empty) {
        const mesh = new THREE.Mesh(chunk.propBatch.build(), this.propMaterial);
        mesh.castShadow = true;
        mesh.receiveShadow = true;
        chunk.props.add(mesh);
        chunk.casters.push(mesh);
        chunk.propTris += geometryTris(mesh.geometry);
      }
      if (!chunk.atlasBatch.empty) {
        const mesh = new THREE.Mesh(chunk.atlasBatch.build(), this.atlasMaterial);
        mesh.castShadow = true;
        mesh.receiveShadow = true;
        chunk.props.add(mesh);
        chunk.casters.push(mesh);
        chunk.propTris += geometryTris(mesh.geometry);
      }
    }
  }

  private computeStats(): void {
    let meshCount = 0;
    let casterCount = 0;
    let globalTris = 0;
    this.group.traverse((node) => {
      if (node instanceof THREE.Mesh) {
        meshCount++;
        if (node.castShadow) casterCount++;
      }
    });
    // Global geometry: everything not owned by a chunk group.
    const chunkGroups = new Set<THREE.Object3D>();
    for (const chunk of this.chunks) {
      chunkGroups.add(chunk.near);
      chunkGroups.add(chunk.far);
      chunkGroups.add(chunk.props);
    }
    const countGlobal = (node: THREE.Object3D): void => {
      if (chunkGroups.has(node)) return;
      if (node instanceof THREE.InstancedMesh) {
        globalTris += geometryTris(node.geometry) * node.count;
      } else if (node instanceof THREE.Mesh) {
        globalTris += geometryTris(node.geometry);
      }
      for (const child of node.children) countGlobal(child);
    };
    countGlobal(this.group);
    let visibleEstimate = 0;
    for (const focusChunk of this.chunks) {
      let total = globalTris;
      for (const chunk of this.chunks) {
        const dist = chunk.center.distanceTo(focusChunk.center);
        total += chunk.propTris;
        if (dist < 374) total += chunk.nearTris;
        else if (dist < 610) total += chunk.farTris;
      }
      visibleEstimate = Math.max(visibleEstimate, total);
    }
    this.group.userData.worldStats = {
      meshCount,
      casterCount,
      globalTriangles: Math.round(globalTris),
      totalChunkTriangles: Math.round(
        this.chunks.reduce((sum, c) => sum + c.nearTris + c.farTris + c.propTris, 0)
      ),
      visibleTriangleEstimateHigh: Math.round(visibleEstimate),
      chunkNearTriangles: this.chunks.map((c) => Math.round(c.nearTris)),
      chunkFarTriangles: this.chunks.map((c) => Math.round(c.farTris)),
      chunkPropTriangles: this.chunks.map((c) => Math.round(c.propTris))
    };
  }

  setQuality(profile: QualityProfile): void {
    const quality = profile as WorldQuality;
    const fallbackDraw = quality.name === "low" ? 260 : quality.name === "medium" ? 380 : 520;
    this.drawDistance = quality.drawDistance ?? fallbackDraw;
    // Chunk centers sit up to ~90 m from their farthest instances, so the
    // far and props radii add that margin on top of the profile draw
    // distance. Near vegetation swaps to far canopy well inside it.
    this.nearRadius = clamp(this.drawDistance * 0.72, 210, 400);
    this.farRadius = this.drawDistance + 90;
    this.propsRadius = this.drawDistance + 110;
    this.grassRadius = Math.min(340, this.drawDistance * 0.62);
    this.shadowDistance = quality.shadowDistance;
    if (this.sun.shadow.mapSize.x !== quality.shadowMap) {
      this.sun.shadow.mapSize.set(quality.shadowMap, quality.shadowMap);
      if (this.sun.shadow.map) {
        this.sun.shadow.map.dispose();
        this.sun.shadow.map = null;
      }
    }
    const half = quality.shadowDistance * 0.62;
    const camera = this.sun.shadow.camera;
    camera.left = -half;
    camera.right = half;
    camera.top = half;
    camera.bottom = -half;
    camera.updateProjectionMatrix();
    for (const texture of this.textures.all) {
      if (texture.anisotropy !== quality.anisotropy) {
        texture.anisotropy = quality.anisotropy;
        texture.needsUpdate = true;
      }
    }
    const grassScale = quality.grassScale ?? quality.vegetationScale;
    for (const entry of this.qualityMeshes) {
      const scale = entry.kind === "grass" ? grassScale : quality.vegetationScale;
      entry.mesh.count = Math.max(1, Math.floor(entry.full * clamp(scale, 0.05, 1)));
    }
    const reflectionTier = quality.reflectionTier ?? (quality.name === "low" ? 0 : quality.name === "medium" ? 1 : 2);
    this.seaUniforms.uDetail.value = reflectionTier;
    this.puddleMaterial.envMapIntensity = 0.5 + reflectionTier * 0.55;
    this.puddleMaterial.opacity = reflectionTier === 0 ? 0.42 : 0.58;
    this.fog.near = this.drawDistance * 0.55;
    this.fog.far = clamp(this.drawDistance * 2.6, 800, 1780);
    this.seaUniforms.uFogNear.value = this.fog.near;
    this.seaUniforms.uFogFar.value = this.fog.far;
  }

  update(elapsed: number, focus: THREE.Vector3, camera?: THREE.Camera): void {
    this.windUniform.value = elapsed;
    // Sky dome follows the focus so its rim never clips the far plane.
    const anchor = camera ? camera.position : focus;
    this.sky.position.set(anchor.x, focus.y, anchor.z);
    this.cloudGroup.position.x = Math.sin(elapsed * 0.005) * 26;
    // Sun shadow camera follows the focus, snapped to shadow texels so the
    // shadow edge does not swim while driving.
    const half = this.shadowDistance * 0.62;
    const texel = (half * 2) / Math.max(256, this.sun.shadow.mapSize.x);
    const snappedX = Math.round(focus.x / texel) * texel;
    const snappedZ = Math.round(focus.z / texel) * texel;
    this.sun.position.set(
      snappedX + SUN_DIR.x * 340,
      focus.y + SUN_DIR.y * 340,
      snappedZ + SUN_DIR.z * 340
    );
    this.sun.target.position.set(snappedX, focus.y, snappedZ);
    // Chunk visibility: near vegetation, far canopy LOD, props to the draw
    // distance, grass and flowers only in the closest chunks.
    const nearSq = this.nearRadius * this.nearRadius;
    const drawSq = this.farRadius * this.farRadius;
    const propsSq = this.propsRadius * this.propsRadius;
    const grassSq = this.grassRadius * this.grassRadius;
    const casterSq = (this.shadowDistance * 2.6) ** 2;
    for (const chunk of this.chunks) {
      const dx = chunk.center.x - focus.x;
      const dz = chunk.center.z - focus.z;
      const distSq = dx * dx + dz * dz;
      const nearVisible = distSq < nearSq;
      chunk.near.visible = nearVisible;
      chunk.far.visible = !nearVisible && distSq < drawSq;
      chunk.props.visible = distSq < propsSq;
      const grassVisible = distSq < grassSq;
      for (const mesh of chunk.grassMeshes) mesh.visible = grassVisible;
      const castersOn = distSq < casterSq;
      for (const caster of chunk.casters) {
        if (caster instanceof THREE.Mesh) caster.castShadow = castersOn;
      }
    }
    // Lighthouse beam sweep and lamp pulse.
    this.lighthouseBeam.rotation.y = elapsed * 0.32;
    this.lighthouseLamp.emissiveIntensity = 2.15 + Math.sin(elapsed * 1.7) * 0.5;
    // Harbor life: bobbing boats and the crane load swaying on its cables.
    for (const boat of this.boats) {
      boat.group.position.y = boat.baseY + Math.sin(elapsed * 0.7 + boat.phase) * 0.14;
      boat.group.rotation.z = Math.sin(elapsed * 0.55 + boat.phase * 1.3) * 0.018;
      boat.group.rotation.x = Math.cos(elapsed * 0.48 + boat.phase) * 0.012;
    }
    if (this.craneLoad) {
      this.craneLoad.rotation.z = Math.sin(elapsed * 0.42) * 0.016;
      this.craneLoad.rotation.x = Math.cos(elapsed * 0.33) * 0.011;
    }
    void this.tmpVec;
  }
}
