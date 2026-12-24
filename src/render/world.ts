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
  loadSliceTextures,
  type AtlasRect,
  type SliceTextures,
  type SurfaceSet,
  type WorldTextures
} from "./textures.js";
import {
  GeoBatch,
  barrelGeo,
  basaltClusterGeo,
  broadleafCanopyGeo,
  broadleafTrunkGeo,
  clamp,
  coffeeCardGeo,
  composeMatrix,
  coneGeo,
  discGeo,
  displacedBlob,
  farImpostorGeo,
  fbm2,
  flowerGeo,
  grassCardGeo,
  hullGeo,
  lampGeo,
  lerp,
  mulberry,
  palmFrondGeo,
  palmTrunkGeo,
  pineCanopyGeo,
  pineTrunkGeo,
  prismGeo,
  rockFinGeo,
  rockGeo,
  shrubCardGeo,
  strataSlabGeo,
  smoothstep,
  talusConeGeo,
  tireStackGeo,
  tireWallGeo,
  valueNoise2,
  wBeamGuardrailGeo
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

// Hairpin fidelity slice: 600 m centered on the lighthouse hairpin. The
// slice gets authored textures, alpha card planting, stepped cliff overlay,
// road detail and grounded props. Outside the slice the same card
// vegetation and materials continue at normal density, so the boundary is
// a density gradient rather than a visible seam.
export const HAIRPIN_SLICE = {
  centerFraction: 0.605,
  startFraction: 0.605 - 300 / TRACK_LENGTH,
  endFraction: 0.605 + 300 / TRACK_LENGTH,
  lengthMeters: 600
} as const;

function inHairpinSlice(fraction: number, marginMeters = 0): boolean {
  const margin = marginMeters / TRACK_LENGTH;
  return fraction >= HAIRPIN_SLICE.startFraction - margin &&
    fraction <= HAIRPIN_SLICE.endFraction + margin;
}

// Cell rects in the authored 2048 by 1024 sign atlas, measured from the
// delivered file. Two rows: place, lighthouse, hairpin 300 and slow 40 on
// top; chevron, KM 1, KM 2, hairpin symbol and place arrow below.
const SIGN_CELLS: Record<string, AtlasRect> = {
  place: { u0: 0.012, v0: 0.522, u1: 0.322, v1: 0.976 },
  lighthouse: { u0: 0.334, v0: 0.522, u1: 0.640, v1: 0.976 },
  hairpin300: { u0: 0.652, v0: 0.522, u1: 0.837, v1: 0.976 },
  slow40: { u0: 0.850, v0: 0.522, u1: 0.986, v1: 0.976 },
  chevron: { u0: 0.012, v0: 0.023, u1: 0.376, v1: 0.478 },
  km1: { u0: 0.388, v0: 0.023, u1: 0.508, v1: 0.478 },
  km2: { u0: 0.520, v0: 0.023, u1: 0.640, v1: 0.478 },
  hairpin: { u0: 0.652, v0: 0.023, u1: 0.837, v1: 0.478 },
  placeArrow: { u0: 0.850, v0: 0.023, u1: 0.986, v1: 0.478 }
};
const SUN_DIR = new THREE.Vector3(-0.58, 0.47, 0.37).normalize();
const FOG_COLOR = new THREE.Color(0xa9c4c6);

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
  // Hairpin sector landform. The natural massif stands 40 m or more above
  // the road on BOTH sides, which read as a smooth brown canyon. Reshape
  // the corridor into a one sided road cut: the inland side (negative
  // lateral) rises in broad terraces the cliff overlay can dress, while
  // the coast side (positive lateral, lighthouse and sea) falls away as
  // an open bank. The profile fades in and out along the lap so the
  // switchback and coast sections keep their own grading, and it fades
  // with distance so the far hill stays a hill, just lower and greener.
  const sectorFraction = nearest.sample.s / TRACK_LENGTH;
  const sector = smoothstep(0.448, 0.495, sectorFraction) *
    smoothstep(0.768, 0.718, sectorFraction);
  if (sector > 0 && nearest.distance > 7.5 && nearest.distance < 155) {
    const d = nearest.distance;
    const cutSide = nearest.lateral < 0;
    const profile: Array<[number, number]> = cutSide
      ? [[7.5, -0.25], [10, 0.1], [13, 1.7], [17, 3.9], [22, 6.9], [28, 10.6],
         [36, 14.6], [48, 19.2], [65, 24.5], [90, 30.5], [125, 38]]
      : [[7.5, -0.3], [11, -0.9], [15, -2.1], [20, -3.9], [27, -6.4], [36, -9.8],
         [48, -14.5], [65, -20.5], [90, -29.5], [125, -42]];
    let rel = profile[profile.length - 1][1];
    for (let i = 0; i < profile.length - 1; i++) {
      const [d0, h0] = profile[i];
      const [d1, h1] = profile[i + 1];
      if (d <= d1) {
        rel = lerp(h0, h1, smoothstep(d0, d1, d));
        break;
      }
    }
    // Rolling noise so neither slope is a ruled surface, stronger where
    // the backdrop hill takes over from the dressed overlay.
    rel += (fbm2(x * 0.018 + 7, z * 0.018 - 3, 3) - 0.5) *
      (cutSide ? 3.4 : 2.6) * smoothstep(15, 44, d);
    if (cutSide) {
      // Broad terrace benches on the cut face. The overlay ribbon adds
      // the fine ledges; this keeps the terrain behind it stepped too.
      const stepped = Math.round(rel / 3.4) * 3.4;
      rel = lerp(rel, stepped, 0.36 * smoothstep(12, 24, d) * (1 - smoothstep(58, 98, d)));
    }
    const target = nearest.sample.y + rel;
    const weight = sector * (1 - smoothstep(108, 152, d));
    height = lerp(height, target, weight);
    // The lighthouse pad wins over the falling bank profile.
    height = lerp(height, LIGHTHOUSE_POS.y, smoothstep(34, 15, lhDist) * 0.9);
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
  // Quality truncation keeps the highest priority instances in each chunk,
  // so Low cuts backdrop scatter first and the apex hero planting last.
  priority?: number;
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
  private sliceTextures: SliceTextures;
  private sliceGroup = new THREE.Group();
  private sliceMeshes: THREE.Mesh[] = [];
  private sliceCounts: Record<string, number> = {};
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
  private qualityName: string = "high";
  private tmpVec = new THREE.Vector3();

  // Materials
  private vegMaterial: THREE.MeshStandardMaterial;
  private grassMaterial: THREE.MeshStandardMaterial;
  private barkMaterial: THREE.MeshStandardMaterial;
  private canopyMaterial: THREE.MeshStandardMaterial;
  private pineMaterial: THREE.MeshStandardMaterial;
  private palmMaterial: THREE.MeshStandardMaterial;
  private shrubMaterial: THREE.MeshStandardMaterial;
  private cliffMaterial: THREE.MeshStandardMaterial;
  private sliceGroundMaterial: THREE.MeshStandardMaterial;
  private sliceAsphaltMaterial: THREE.MeshStandardMaterial;
  private facadeMaterial: THREE.MeshStandardMaterial;
  private roofMaterial: THREE.MeshStandardMaterial;
  private tirewallMaterial: THREE.MeshStandardMaterial;
  private signMaterial: THREE.MeshStandardMaterial;
  private alphaMaterials: THREE.MeshStandardMaterial[] = [];
  private propMaterial: THREE.MeshStandardMaterial;
  private atlasMaterial: THREE.MeshStandardMaterial;
  private steelMaterial: THREE.MeshStandardMaterial;
  private contactMaterial: THREE.MeshBasicMaterial;
  private lampHeadMaterial: THREE.MeshBasicMaterial;

  constructor(profile: QualityProfile) {
    const quality = profile as WorldQuality;
    this.textures = buildWorldTextures(quality.anisotropy);
    // Authored slice textures stream in over canvas fallbacks. Geometry
    // building below never waits for them.
    this.sliceTextures = loadSliceTextures(quality.anisotropy, this.textures);
    this.group.userData.sliceTextureReady = this.sliceTextures.ready;
    this.environmentTexture = buildEnvironmentTexture();
    this.fog = new THREE.Fog(FOG_COLOR.getHex(), 400, 1750);
    this.group.userData.fog = this.fog;

    this.vegMaterial = this.windMaterial(0.055, 6.5, { roughness: 0.96, side: THREE.DoubleSide });
    this.grassMaterial = this.windMaterial(0.11, 0.65, {
      roughness: 0.98, side: THREE.DoubleSide, map: this.sliceTextures.grass, alphaTest: 0.60
    });
    this.grassMaterial.color.setRGB(0.94, 1.02, 0.80);
    this.barkMaterial = new THREE.MeshStandardMaterial({
      map: this.sliceTextures.bark.map,
      normalMap: this.sliceTextures.bark.normalMap,
      normalScale: new THREE.Vector2(0.9, 0.9),
      vertexColors: true, roughness: 0.96, metalness: 0, envMapIntensity: 0.22
    });
    this.barkMaterial.color.setRGB(0.92, 0.86, 0.79);
    this.canopyMaterial = this.windMaterial(0.05, 7.0, {
      roughness: 0.95, side: THREE.DoubleSide, map: this.sliceTextures.canopy, alphaTest: 0.52
    });
    this.pineMaterial = this.windMaterial(0.035, 9.5, {
      roughness: 0.96, side: THREE.DoubleSide, map: this.sliceTextures.pine, alphaTest: 0.50
    });
    this.palmMaterial = this.windMaterial(0.07, 7.2, {
      roughness: 0.94, side: THREE.DoubleSide, map: this.sliceTextures.palm, alphaTest: 0.44
    });
    this.shrubMaterial = this.windMaterial(0.06, 1.4, {
      roughness: 0.96, side: THREE.DoubleSide, map: this.sliceTextures.shrub, alphaTest: 0.54
    });
    this.alphaMaterials = [
      this.canopyMaterial, this.pineMaterial, this.palmMaterial,
      this.shrubMaterial, this.grassMaterial
    ];
    // Alpha maps already carry mid green leaf color. A slight material
    // lift plus a whisper of green emissive keeps backlit crowns olive
    // instead of black, while vertex and instance variation still model
    // the volume. Emissive stays tiny so it never reads as glow.
    for (const material of [this.canopyMaterial, this.pineMaterial, this.palmMaterial, this.shrubMaterial]) {
      material.color.setRGB(1.00, 1.04, 0.94);
      material.emissive.setRGB(0.016, 0.030, 0.012);
      material.envMapIntensity = 0.42;
    }
    this.grassMaterial.emissive.setRGB(0.022, 0.040, 0.014);
    this.cliffMaterial = this.surfaceMaterial(this.sliceTextures.cliff, 0.97, 1.55);
    this.cliffMaterial.vertexColors = true;
    // The authored cliff map is dark brown. Cool it toward gray so strata,
    // moss and the ledge geometry read in late light instead of one flat
    // chocolate wall, without lifting it into a pale wash.
    this.cliffMaterial.color.setRGB(1.22, 1.17, 1.07);
    this.sliceGroundMaterial = this.surfaceMaterial(this.sliceTextures.ground, 0.98, 0.8);
    this.sliceGroundMaterial.vertexColors = true;
    this.sliceGroundMaterial.color.setRGB(0.94, 1.02, 0.88);
    this.sliceGroundMaterial.polygonOffset = true;
    this.sliceGroundMaterial.polygonOffsetFactor = -1;
    this.sliceGroundMaterial.polygonOffsetUnits = -1;
    this.sliceAsphaltMaterial = this.surfaceMaterial(this.sliceTextures.asphalt, 0.80, 0.9);
    this.sliceAsphaltMaterial.vertexColors = true;
    this.sliceAsphaltMaterial.transparent = true;
    // Detail wash only. At higher opacity the authored blotches and the
    // base ribbon markings stacked into pale banding across the road, so
    // the wash stays dark, cool and near a fifth opacity.
    this.sliceAsphaltMaterial.opacity = 0.26;
    this.sliceAsphaltMaterial.color.setRGB(0.68, 0.71, 0.74);
    this.sliceAsphaltMaterial.depthWrite = false;
    this.sliceAsphaltMaterial.envMapIntensity = 0.28;
    this.sliceAsphaltMaterial.polygonOffset = true;
    this.sliceAsphaltMaterial.polygonOffsetFactor = -4;
    this.sliceAsphaltMaterial.polygonOffsetUnits = -4;
    this.facadeMaterial = new THREE.MeshStandardMaterial({
      map: this.sliceTextures.facade, vertexColors: true,
      roughness: 0.88, metalness: 0, envMapIntensity: 0.35
    });
    this.roofMaterial = new THREE.MeshStandardMaterial({
      map: this.sliceTextures.roof, vertexColors: true,
      roughness: 0.86, metalness: 0.05, envMapIntensity: 0.32, side: THREE.DoubleSide
    });
    this.facadeMaterial.color.setRGB(0.92, 0.90, 0.88);
    this.roofMaterial.color.setRGB(0.87, 0.85, 0.83);
    this.tirewallMaterial = new THREE.MeshStandardMaterial({
      map: this.sliceTextures.tirewall, vertexColors: true,
      roughness: 0.96, metalness: 0, envMapIntensity: 0.18
    });
    this.tirewallMaterial.color.setRGB(0.43, 0.42, 0.41);
    this.signMaterial = new THREE.MeshStandardMaterial({
      map: this.sliceTextures.signAtlas, roughness: 0.78, metalness: 0.05,
      envMapIntensity: 0.32, side: THREE.DoubleSide
    });
    this.signMaterial.color.setRGB(0.87, 0.86, 0.84);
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
      color: 0x0e140c, transparent: true, opacity: 0.25, depthWrite: false,
      polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1
    });
    this.lampHeadMaterial = new THREE.MeshBasicMaterial({ color: 0xffd9a0 });
    this.puddleMaterial = new THREE.MeshStandardMaterial({
      color: 0x394e59, roughness: 0.06, metalness: 0.0, transparent: true, opacity: 0.38,
      depthWrite: false,
      envMapIntensity: 1.1, polygonOffset: true, polygonOffsetFactor: -3, polygonOffsetUnits: -3
    });

    this.sky = this.buildSky();
    this.group.add(this.sky);
    const hemisphere = new THREE.HemisphereLight(0xbdd8ee, 0x5c6e46, 1.14);
    this.group.add(hemisphere);
    // Cool sky fill from opposite the sun azimuth. Backlit cliff faces
    // and foliage cards were collapsing to black silhouettes with only
    // the warm key light; this lifts their shadow side toward blue
    // green without flattening the sun modelling. No shadow pass.
    const fill = new THREE.DirectionalLight(0xa9c9e8, 0.42);
    fill.position.set(-SUN_DIR.x * 300, 190, -SUN_DIR.z * 300);
    this.group.add(fill);
    this.group.add(fill.target);
    this.sun = new THREE.DirectionalLight(0xffe0b8, 2.52);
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
    this.group.add(this.sliceGroup);
    this.group.add(this.buildTerrain());
    this.buildRoad();
    this.initChunks();
    this.buildVegetation();
    this.buildBarriersAndSigns();
    this.buildBridge();
    this.buildHarbor();
    this.buildVillages();
    this.lighthouseLamp = this.buildLighthouse();
    this.buildHairpinSlice();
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
    options: { roughness: number; side?: THREE.Side; map?: THREE.Texture; alphaTest?: number }
  ): THREE.MeshStandardMaterial {
    // Build params conditionally: passing map: undefined makes Three log
    // a Material property warning for the plain vegetation material.
    const params: THREE.MeshStandardMaterialParameters = {
      vertexColors: true,
      roughness: options.roughness,
      metalness: 0,
      envMapIntensity: 0.26,
      side: options.side ?? THREE.FrontSide
    };
    if (options.map) params.map = options.map;
    if (options.alphaTest) params.alphaTest = options.alphaTest;
    const material = new THREE.MeshStandardMaterial(params);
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
    material.customProgramCacheKey = () =>
      `arca-wind-${strength}-${topHeight}-${options.map ? "cutout" : "plain"}`;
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
        uTop: { value: new THREE.Color(0x2f6cb2) },
        uHorizon: { value: new THREE.Color(0xc9dde8) },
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
          vec3 col = mix(uHorizon, uTop, smoothstep(0.015, 0.42, h));
          col = mix(uHaze, col, smoothstep(-0.06, 0.07, h));
          // Warmth lives only in a low band around the sun azimuth, so
          // the rest of the horizon stays pale blue instead of beige.
          col += vec3(0.30, 0.17, 0.05) * pow(max(dot(dir, uSunDir), 0.0), 5.0)
            * smoothstep(0.34, 0.0, h);
          float sunAmount = max(dot(dir, uSunDir), 0.0);
          col += vec3(1.0, 0.68, 0.38) * pow(sunAmount, 18.0) * 0.21;
          col += vec3(1.0, 0.82, 0.55) * pow(sunAmount, 160.0) * 0.58;
          col += vec3(1.0, 0.92, 0.78) * smoothstep(0.9993, 0.9997, sunAmount) * 1.7;
          if (h > 0.015) {
            vec2 cp = dir.xz / (h + 0.22) * 1.35 + vec2(uTime * 0.004, uTime * 0.0016);
            float cover = fbm(cp);
            float cloud = smoothstep(0.62, 0.87, cover) * smoothstep(0.015, 0.16, h);
            float shade = fbm(cp * 2.7 + 4.7);
            vec3 cloudCol = mix(vec3(0.74, 0.80, 0.88), vec3(1.02, 1.01, 0.99), shade);
            cloudCol += vec3(0.16, 0.09, 0.03) * pow(sunAmount, 3.0);
            col = mix(col, cloudCol, cloud * 0.34);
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
        uDeep: { value: new THREE.Color(0x174e5e) },
        uShallow: { value: new THREE.Color(0x337d8a) },
        uSky: { value: new THREE.Color(0x86b8d2) },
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
    const segX = 148;
    const segZ = 120;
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
      uv.setXY(i, x / 5.5, z / 5.5);
    }
    const grass = new THREE.Color(0x55763f);
    const dryGrass = new THREE.Color(0x7d8a4e);
    const forestFloor = new THREE.Color(0x3d5c3a);
    const coffee = new THREE.Color(0x36543a);
    const rock = new THREE.Color(0x776c5e);
    const basalt = new THREE.Color(0x57504a);
    const sand = new THREE.Color(0xbda374);
    const mud = new THREE.Color(0x5d4a37);
    const ash = new THREE.Color(0x49433d);
    const concrete = new THREE.Color(0x807c6f);
    const groveDark = new THREE.Color(0x2f4c2e);
    const groveOlive = new THREE.Color(0x5c783e);
    const groveScrub = new THREE.Color(0x7c8a4e);
    const patchColor = new THREE.Color();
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
      const forest = smoothstep(30, 54, y) * smoothstep(120, 10, z);
      color.lerp(forestFloor, forest * 0.60);
      // Large canopy patch mottling on every raised slope. The backdrop
      // massif behind the hairpin used to take the ash and rock colors
      // below and read as one smooth brown wall; grove scale patches of
      // dark forest, olive and dry scrub now break it at 40 to 90 m
      // wavelength, under the impostor planting, so even the bare
      // stretches between trees read as forested hillside.
      const grove = fbm2(x * 0.009 + 21, z * 0.009 - 13, 3);
      const groveFine = fbm2(x * 0.028 - 6, z * 0.028 + 17, 2);
      const slopeForest = smoothstep(24, 46, y) * smoothstep(0.22, 0.55, slope);
      if (slopeForest > 0) {
        if (grove < 0.5) patchColor.copy(groveDark).lerp(groveOlive, grove * 2);
        else patchColor.copy(groveOlive).lerp(groveScrub, (grove - 0.5) * 2);
        patchColor.multiplyScalar(0.82 + groveFine * 0.38);
        color.lerp(patchColor, slopeForest * 0.78);
      }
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
      // Road cut banks sit near slope 0.55 and the backdrop massif wall
      // near 1.1; both must stay olive forest and scrub. Rock only
      // takes over on genuinely cliff steep faces, and ash only near
      // the true summit band, or the whole hairpin hillside reads as
      // brown soil again. Steep patches still show through the grove
      // mottling as gray brown outcrop flecks.
      if (slope > 1.08) color.lerp(rock, clamp((slope - 1.08) / 0.85, 0, 0.58));
      if (slope > 1.55 && y < 42) color.lerp(basalt, clamp((slope - 1.55) / 0.80, 0, 0.62));
      if (y > 132) color.lerp(ash, smoothstep(132, 168, y) * 0.55);
      // Baked ambient occlusion: dapple under canopy zones, darker in the
      // channel and on steep faces, so the ground never reads flat lit.
      let ao = 0.90 + grain * 0.14;
      ao *= 1 - forest * (0.08 + valueNoise2(x * 0.045, z * 0.045) * 0.14);
      ao *= 1 - clamp(slope - 0.9, 0, 0.6) * 0.12;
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
    const offsets = [-8.6, -6.4, -5.55, -1.7, 0, 1.7, 5.55, 6.4, 8.6];
    const segments: Array<{ a: number; b: number; set: SurfaceSet; normal: number }> = [
      { a: 0, b: BRIDGE_A, set: this.textures.asphalt, normal: 0.8 },
      { a: BRIDGE_A, b: BRIDGE_B, set: this.textures.concrete, normal: 0.7 },
      { a: BRIDGE_B, b: 0.47, set: this.textures.asphalt, normal: 0.8 },
      { a: 0.47, b: 0.575, set: this.textures.gravel, normal: 0.55 },
      { a: 0.575, b: 0.705, set: this.textures.asphalt, normal: 0.8 },
      { a: 0.705, b: 0.775, set: this.textures.dirt, normal: 0.8 },
      { a: 0.775, b: 1, set: this.textures.asphalt, normal: 0.8 }
    ];
    const materials = new Map<SurfaceSet, THREE.MeshStandardMaterial>();
    for (const segment of segments) {
      if (!materials.has(segment.set)) {
        const material = this.surfaceMaterial(segment.set, 0.94, segment.normal);
        material.vertexColors = true;
        // Asphalt reads dark and cool under the late sun; gravel and dirt
        // keep their warm tone but lose the pale wash.
        if (segment.set === this.textures.asphalt) material.color.setRGB(0.78, 0.80, 0.84);
        else if (segment.set === this.textures.concrete) material.color.setRGB(0.80, 0.80, 0.78);
        else if (segment.set === this.textures.gravel) material.color.setRGB(0.86, 0.83, 0.78);
        else material.color.setRGB(0.80, 0.76, 0.70);
        material.polygonOffset = true;
        material.polygonOffsetFactor = -2;
        material.polygonOffsetUnits = -2;
        materials.set(segment.set, material);
      }
      const startIndex = Math.round(segment.a * TRACK_SAMPLES.length);
      const endIndex = Math.round(segment.b * TRACK_SAMPLES.length);
      const step = segment.a >= 0.47 && segment.b <= 0.71 ? 3 : 4;
      const rows = Math.ceil((endIndex - startIndex) / step) + 1;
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
          if (abs > 7.3) shade *= 0.84;
          else if (abs > 6.3) shade *= 0.94;
          if (Math.abs(abs - 1.7) < 0.01) shade *= 0.985;
          shade *= 0.97 + valueNoise2(s * 0.045, offset * 0.4) * 0.05;
          if (forest) {
            const dapple = valueNoise2(s * 0.055 + 4.2, offset * 0.5 - 2.0);
            shade *= 0.92 + smoothstep(0.32, 0.72, dapple) * 0.10;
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
    const step = 8;
    const rows = Math.floor(TRACK_SAMPLES.length / step) + 1;
    const colsPerSide = 5;
    const totalCols = colsPerSide * 2;
    const positions = new Float32Array(rows * totalCols * 3);
    const uvs = new Float32Array(rows * totalCols * 2);
    const colors = new Float32Array(rows * totalCols * 3);
    const indices: number[] = [];
    const dirt = new THREE.Color(0x6e5c44);
    const dry = new THREE.Color(0x71804e);
    const grass = new THREE.Color(0x55763f);
    const gravelTint = new THREE.Color(0x59503f);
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
          top = Math.min(probeY + 0.25, sample.y + 2.6);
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
    const white = new THREE.Color(0xa39c8c);
    const black = new THREE.Color(0x232527);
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
    // Checker strip across the start line: 0.45 m worn squares, three
    // rows, per square fade so it reads as old paint, not a chessboard.
    // The road ribbon seam at the wrap is closed in buildRoad, so no
    // terrain strip can show through between these rows.
    for (let row = 0; row < 3; row++) {
      const sample = sampleAtDistance((row - 1) * 0.45);
      for (let cIdx = 0; cIdx < 24; cIdx++) {
        const offset = -5.175 + cIdx * 0.45;
        const base = (row + cIdx) % 2 ? black : white;
        const worn = base.clone().multiplyScalar(0.70 + rng() * 0.30);
        flatQuad(paintBatch, sample, offset, 0.45, 0.45, worn, 0.04);
      }
    }
    // Grid slots behind the line, staggered pairs with worn outlines.
    for (let slot = 0; slot < 6; slot++) {
      const sample = sampleAtDistance(-9 - slot * 7.5);
      const offset = slot % 2 ? 2.1 : -2.1;
      flatQuad(paintBatch, sample, offset - 1.15, 5.2, 0.13, white, 0.03);
      flatQuad(paintBatch, sample, offset + 1.15, 5.2, 0.13, white, 0.03);
      const front = sampleAtDistance(-9 - slot * 7.5 + 2.6);
      flatQuad(paintBatch, front, offset, 0.13, 2.45, white, 0.03);
    }
    // Sector paint bands.
    const sectorColors = [new THREE.Color(0xa8743c), new THREE.Color(0x2c6e78)];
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
      [0.035, -2.4, 1.8], [0.085, 2.8, 1.5], [0.145, -1.8, 1.6], [0.272, 2.2, 1.4],
      [0.52, -1.7, 1.0], [0.545, 1.7, 0.9], [0.605, 3.9, 0.9], [0.63, -3.4, 0.8],
      [0.725, -1.7, 1.5], [0.755, 1.7, 1.4], [0.86, -2.6, 1.5], [0.965, 2.4, 1.7]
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
    // Stable sort: shuffled order survives inside each priority band, so
    // quality truncation drops backdrop scatter and keeps hero planting.
    for (const list of byChunk.values()) {
      list.sort((a, b) => (b.priority ?? 0) - (a.priority ?? 0));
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
    const targets = { broadleaf: 560, pine: 720, palm: 160, shrub: 950, coffee: 220, rock: 360, basalt: 130 };

    const pushTree = (list: InstanceSpec[], x: number, y: number, z: number, scale: number, scaleY: number, chunk: number, contactRadius: number, tintScale = 1, priority = 0, haze = 0): void => {
      // Olive instance tint with wide per tree variation. The old dark
      // tint multiplied by card vertex shade and a backlit sun collapsed
      // crowns to black silhouettes; this range keeps shadow sides
      // readable while warm and cool trees still separate. Haze lerps
      // distant slope trees toward cool blue green, a baked aerial
      // perspective the fog range is too far to give the backdrop hill.
      const color = tint.setRGB(
        (0.78 + rng() * 0.24) * tintScale,
        (0.90 + rng() * 0.20) * tintScale,
        (0.62 + rng() * 0.20) * tintScale
      ).clone();
      if (haze > 0) color.lerp(new THREE.Color(0.58, 0.68, 0.72), clamp(haze, 0, 0.6));
      list.push({
        x, y: y - 0.15, z, scale, scaleY, rot: rng() * Math.PI * 2, chunk, priority, color
      });
      // Contact discs only on near flat ground. On a steep slope the
      // horizontal disc floats off the downhill edge and clips uphill,
      // which is part of why slope cards looked pasted on.
      if (contactRadius > 0) {
        contact.push({
          x, y: y + 0.05, z, scale: contactRadius * scale * 0.84, rot: rng() * Math.PI, chunk, priority
        });
      }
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
      // Inside the hairpin slice the roadside is planted by mask below.
      // Random scatter only fills the far backdrop there, so no unplaced
      // tree or shrub can sit on the cliff overlay or block the lighthouse.
      if (inHairpinSlice(fraction) && near.distance < 58) continue;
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
        pushTree(pine, x, y, z, scale * 0.92, scale * (0.88 + rng() * 0.34), chunk, 3.1, 0.92);
      } else if (y < 74 && broadleaf.length < targets.broadleaf && roll < 0.74) {
        const scale = 0.8 + rng() * 0.75;
        pushTree(broadleaf, x, y, z, scale, scale * (0.9 + rng() * 0.3), chunk, 3.4);
      } else if (fraction > 0.38 && fraction < 0.62 && coffeeShrub.length < targets.coffee && roll < 0.82) {
        const scale = 0.85 + rng() * 0.6;
        coffeeShrub.push({
          x, y: y - 0.1, z, scale, scaleY: scale * 0.66, rot: rng() * Math.PI * 2, chunk,
          color: tint.setRGB(0.80 + rng() * 0.24, 0.94 + rng() * 0.22, 0.64 + rng() * 0.20).clone()
        });
      } else if (shrub.length < targets.shrub && roll < 0.93) {
        const scale = 0.6 + rng() * 0.85;
        shrub.push({
          x, y: y - 0.08, z, scale, scaleY: scale * (0.58 + rng() * 0.26), rot: rng() * Math.PI * 2, chunk,
          color: tint.setRGB(0.80 + rng() * 0.26, 0.94 + rng() * 0.24, 0.62 + rng() * 0.20).clone()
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
      if (spot.kind === "palm") pushTree(palm, x, y, z, scale, scale, chunk, 2.6, 1, 2);
      else if (spot.kind === "pine") pushTree(pine, x, y, z, scale * 0.94, scale * 1.02, chunk, 3.1, 0.92, 2);
      else pushTree(broadleaf, x, y, z, scale, scale, chunk, 3.4, 1, 2);
    }

    // Coffee estate rows on contour terraces through the highland section,
    // with dirt strips and end posts merged into the chunk prop batch.
    const coffeeRows: InstanceSpec[] = [];
    const postColor = new THREE.Color(0x6d543a);
    const dirtColor = new THREE.Color(0x77593c);
    for (let fraction = 0.405; fraction < 0.568; fraction += 0.0095) {
      if (inHairpinSlice(fraction)) continue;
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
              x: hx, y: hy - 0.08, z: hz, scale: 0.92 + rng() * 0.22,
              scaleY: 0.72 + rng() * 0.22, rot: -sample.heading + (rng() - 0.5) * 0.06, chunk,
              color: tint.setRGB(0.80 + rng() * 0.24, 0.94 + rng() * 0.22, 0.64 + rng() * 0.20).clone()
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
    for (let i = 0; i < 9200; i++) {
      const sample = TRACK_SAMPLES[Math.floor(rng() * TRACK_SAMPLES.length)];
      const fraction = sample.s / TRACK_LENGTH;
      if (fraction > BRIDGE_A - 0.005 && fraction < BRIDGE_B + 0.005) continue;
      if (inHairpinSlice(fraction)) continue;
      const side = rng() < 0.5 ? -1 : 1;
      const offset = side * (8.1 + Math.pow(rng(), 1.6) * 15);
      const x = sample.x + sample.nx * offset + (rng() - 0.5) * 4;
      const z = sample.z + sample.nz * offset + (rng() - 0.5) * 4;
      if (z > 232 && Math.abs(x) < 320) continue;
      if (nearestTrackCoarse(x, z).distance < 8.1) continue;
      const y = terrainHeight(x, z);
      if (y < 0.6) continue;
      const grassScale = 0.54 + rng() * 0.42;
      grass.push({
        x, y: y - 0.03, z, scale: grassScale, scaleY: grassScale * (0.72 + rng() * 0.5),
        rot: rng() * Math.PI * 2, chunk: chunkOfFraction(fraction),
        color: tint.setRGB(0.76 + rng() * 0.28, 0.90 + rng() * 0.24, 0.58 + rng() * 0.20).clone()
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
      if (nearestTrackCoarse(x, z).distance < 8.4) continue;
      const y = terrainHeight(x, z);
      if (y < 0.7) continue;
      flowers.push({
        x, y: y - 0.02, z, scale: 0.8 + rng() * 0.7, rot: rng() * Math.PI * 2,
        chunk: chunkOfFraction(fraction),
        color: flowerColors[Math.floor(rng() * flowerColors.length)]
      });
    }

    // Hairpin slice planting mask. Trees stand in three rows following the
    // spline, closer on the sun side so crowns throw shade across the road
    // edge, with a clear view corridor to the lighthouse. Shrubs, ferns and
    // grass fill the bank between guardrail and cliff, and talus rocks sit
    // at the cliff base. Everything joins the global instanced lists, so
    // the slice adds density without adding draw calls per species.
    {
      const srng = mulberry(605600);
      const startS = HAIRPIN_SLICE.startFraction * TRACK_LENGTH;
      const endS = HAIRPIN_SLICE.endFraction * TRACK_LENGTH;
      let sliceTrees = 0;
      let sliceShrubs = 0;
      let sliceGrass = 0;
      let sliceRocks = 0;
      const plantTree = (s: number, side: number, offsetDist: number, scaleBase: number, priorityBoost = 0): void => {
        const sample = sampleAtDistance(s);
        const fraction = sample.s / TRACK_LENGTH;
        const offset = side * offsetDist;
        const x = sample.x + sample.nx * offset + (srng() - 0.5) * 3;
        const z = sample.z + sample.nz * offset + (srng() - 0.5) * 3;
        if (nearestTrackCoarse(x, z).distance < 11) return;
        const y = terrainHeight(x, z);
        if (y < 1 || y - sample.y > 20 || sample.y - y > 22) return;
        // Keep the lighthouse readable from the hairpin approach.
        if (fraction > 0.578 && fraction < 0.632 && side === lighthouseSide && offsetDist < 27) return;
        if (Math.hypot(x - LIGHTHOUSE_POS.x, z - LIGHTHOUSE_POS.z) < 19) return;
        const chunk = chunkOfFraction(fraction);
        const scale = scaleBase * (0.85 + srng() * 0.45);
        const roll = srng();
        const palmOk = fraction < 0.52 || fraction > 0.70;
        const priority = 3 + priorityBoost + (fraction > 0.572 && fraction < 0.642 ? 1 : 0);
        if (palmOk && roll < 0.07) {
          pushTree(palm, x, y, z, scale * 0.9, scale, chunk, 2.6, 1, priority);
        } else if (roll < 0.60) {
          pushTree(pine, x, y, z, scale * 1.10, scale * (0.82 + srng() * 0.22), chunk, 3.1, 0.92, priority);
        } else {
          pushTree(broadleaf, x, y, z, scale, scale * (0.92 + srng() * 0.25), chunk, 3.6, 1, priority);
        }
        sliceTrees++;
      };
      // Cut side is negative lateral. Trees crowd its ledges and the bank
      // behind the rail; the downhill coast side stays open for the sea
      // and lighthouse view, with only scattered clusters set back.
      for (let s = startS + 4; s < endS - 2; s += 6.2 + srng() * 3.0) {
        plantTree(s, -1, 14.5 + srng() * 6.5, 1.02);
        if (srng() < 0.74) plantTree(s + 3.2, -1, 22 + srng() * 10, 1.0);
        if (srng() < 0.50) plantTree(s + 2.5, 1, 18 + srng() * 9, 0.94);
      }
      // Apex hero trees: big crowns at the cliff base inside the chase
      // frame and set back on the open side, so the corner reads planted
      // on every quality tier. Priority keeps them when Low truncates.
      for (let s = 0.576 * TRACK_LENGTH; s < 0.640 * TRACK_LENGTH; s += 9.5 + srng() * 3.5) {
        plantTree(s, -1, 15.5 + srng() * 5, 1.26, 2);
        plantTree(s + 5, -1, 21.5 + srng() * 6.5, 1.18, 1);
        if (srng() < 0.72) plantTree(s + 2.5, 1, 27.5 + srng() * 5, 1.22, 1);
      }
      // Approach frame trees: dense crowns behind both rails through the
      // gravel sector, set back far enough to clear the cut face and the
      // lighthouse sight line, which plantTree already guards.
      for (let s = 0.462 * TRACK_LENGTH; s < 0.578 * TRACK_LENGTH; s += 11 + srng() * 4) {
        plantTree(s, -1, 16 + srng() * 7, 1.18, 2);
        if (srng() < 0.66) plantTree(s + 5.5, 1, 19 + srng() * 8, 1.10, 1);
      }
      // Hero trees framing the apex exit on the open side, set back past
      // the lighthouse sight corridor so the tower stays readable from
      // the approach. plantTree guards the corridor; these offsets also
      // clear it by hand.
      for (const [fraction, offsetDist, scaleBase] of [
        [0.575, 31, 1.26], [0.618, 29, 1.34], [0.638, 27, 1.42], [0.656, 30, 1.30]
      ] as const) {
        plantTree(fraction * TRACK_LENGTH, 1, offsetDist, scaleBase, 3);
      }
      // Backdrop slope forest. The right of frame is not the near bank:
      // that falls away to the lighthouse spur. The brown wall is the
      // massif returning 110 to 170 m out, past the valley dip, and it
      // carried only sparse random scatter whose bright cards floated
      // on the slope. This planting follows the terrain probe instead:
      // clustered groves on the valley floor shoulder and the wall
      // itself, scale growing with distance so crowns read at chase
      // range, tint cooling with distance, bases sunk into the slope
      // and no contact discs. The lighthouse corridor from the approach
      // and a clear radius around the tower stay empty. A quarter of
      // the planting dresses the far left slope above the cliff.
      {
        const corridorA = sampleAtFraction(0.545);
        let slopeTrees = 0;
        let slopeShrubs = 0;
        for (let i = 0; i < 2800 && slopeTrees < 225; i++) {
          const fraction = 0.455 + srng() * 0.255;
          const sample = sampleAtFraction(fraction);
          const rightSide = srng() < 0.78;
          const side = rightSide ? 1 : -1;
          const offsetDist = rightSide
            ? 36 + Math.pow(srng(), 0.8) * 128
            : 36 + Math.pow(srng(), 0.9) * 62;
          const x = sample.x + sample.nx * side * offsetDist + (srng() - 0.5) * 11;
          const z = sample.z + sample.nz * side * offsetDist + (srng() - 0.5) * 11;
          if (nearestTrackCoarse(x, z).distance < 27) continue;
          if (Math.hypot(x - LIGHTHOUSE_POS.x, z - LIGHTHOUSE_POS.z) < 32) continue;
          if (distToSegment(x, z, corridorA, LIGHTHOUSE_POS) < 17) continue;
          const y = terrainHeight(x, z);
          const rel = y - sample.y;
          if (rightSide ? (rel < -27 || rel > 58) : (rel < 8 || rel > 42)) continue;
          const slope = Math.hypot(
            terrainHeight(x + 6, z) - terrainHeight(x - 6, z),
            terrainHeight(x, z + 6) - terrainHeight(x, z - 6)
          ) / 12;
          if (slope > 1.30) continue;
          const grove = fbm2(x * 0.014 + 4, z * 0.014 - 9, 3);
          if (srng() > 0.20 + grove * 0.98) continue;
          const chunk = chunkOfFraction(fraction);
          const far = clamp((offsetDist - 36) / 128, 0, 1);
          const scale = (1.12 + far * 0.88) * (0.82 + srng() * 0.5);
          const priority = offsetDist < 72 ? 4 : offsetDist < 118 ? 3 : 2;
          const tintScale = 0.88 - far * 0.16;
          if (srng() < 0.58) {
            pushTree(pine, x, y - 0.25, z, scale * 1.05, scale * (0.80 + srng() * 0.22),
              chunk, 0, tintScale * 0.94, priority, far * 0.5);
          } else {
            pushTree(broadleaf, x, y - 0.25, z, scale, scale * (0.86 + srng() * 0.24),
              chunk, 0, tintScale, priority, far * 0.5);
          }
          slopeTrees++;
          // Understorey shrub or fern at the tree foot, rooted on its
          // own terrain probe so the trunk base never stands bare.
          if (srng() < 0.55) {
            const sx = x + (srng() - 0.5) * 8;
            const sz = z + (srng() - 0.5) * 8;
            if (nearestTrackCoarse(sx, sz).distance > 24) {
              const sy = terrainHeight(sx, sz);
              const fern = srng() < 0.45;
              const sScale = (0.9 + far * 0.7) * (0.8 + srng() * 0.7);
              shrub.push({
                x: sx, y: sy - 0.10, z: sz, scale: sScale, priority,
                scaleY: fern ? sScale * 0.46 : sScale * (0.58 + srng() * 0.22),
                rot: srng() * Math.PI * 2, chunk,
                color: tint.setRGB(
                  (0.74 + srng() * 0.22) * tintScale,
                  (0.88 + srng() * 0.20) * tintScale,
                  (0.60 + srng() * 0.18) * tintScale
                ).clone()
              });
              slopeShrubs++;
            }
          }
        }
        this.sliceCounts.slopeForestTrees = slopeTrees;
        this.sliceCounts.slopeForestShrubs = slopeShrubs;
      }
      // Right bank base: dense shrub, fern and grass between guardrail
      // and the falling slope through apex and exit, so the near right
      // foreground is planted ground instead of smooth bank. Priority
      // keeps the apex band on Low.
      {
        let bankShrubs = 0;
        for (let i = 0; i < 1000 && bankShrubs < 210; i++) {
          const fraction = 0.545 + srng() * 0.145;
          const sample = sampleAtFraction(fraction);
          const offsetDist = 9.3 + Math.pow(srng(), 1.3) * 10.5;
          const x = sample.x + sample.nx * offsetDist + (srng() - 0.5) * 3;
          const z = sample.z + sample.nz * offsetDist + (srng() - 0.5) * 3;
          if (nearestTrackCoarse(x, z).distance < 8.6) continue;
          if (Math.hypot(x - LIGHTHOUSE_POS.x, z - LIGHTHOUSE_POS.z) < 20) continue;
          const y = terrainHeight(x, z);
          if (Math.abs(y - sample.y) > 7.5) continue;
          const fern = srng() < 0.48;
          const scale = 0.72 + srng() * 0.85;
          shrub.push({
            x, y: y - 0.06, z, scale,
            priority: fraction > 0.572 && fraction < 0.660 ? 5 : 4,
            scaleY: fern ? scale * 0.46 : scale * (0.58 + srng() * 0.24),
            rot: srng() * Math.PI * 2, chunk: chunkOfFraction(fraction),
            color: tint.setRGB(0.80 + srng() * 0.26, 0.94 + srng() * 0.22, 0.62 + srng() * 0.18).clone()
          });
          bankShrubs++;
        }
        let bankGrass = 0;
        for (let i = 0; i < 1500 && bankGrass < 820; i++) {
          const fraction = 0.545 + srng() * 0.150;
          const sample = sampleAtFraction(fraction);
          const offsetDist = 8.0 + Math.pow(srng(), 1.35) * 9.5;
          const x = sample.x + sample.nx * offsetDist + (srng() - 0.5) * 2.4;
          const z = sample.z + sample.nz * offsetDist + (srng() - 0.5) * 2.4;
          if (nearestTrackCoarse(x, z).distance < 7.9) continue;
          const y = terrainHeight(x, z);
          if (Math.abs(y - sample.y) > 7) continue;
          const scale = 0.54 + srng() * 0.48;
          grass.push({
            x, y: y + 0.01, z, scale, scaleY: scale * (0.70 + srng() * 0.5),
            priority: fraction > 0.572 && fraction < 0.660 ? 5 : 4,
            rot: srng() * Math.PI * 2, chunk: chunkOfFraction(fraction),
            color: tint.setRGB(0.78 + srng() * 0.28, 0.92 + srng() * 0.24, 0.58 + srng() * 0.18).clone()
          });
          bankGrass++;
        }
        this.sliceCounts.rightBankShrubs = bankShrubs;
        this.sliceCounts.rightBankGrass = bankGrass;
      }
      for (let s = startS + 8; s < endS; s += 15 + srng() * 7) {
        plantTree(s, srng() < 0.68 ? -1 : 1, 28 + srng() * 16, 1.08);
      }
      for (let s = startS + 14; s < endS; s += 23 + srng() * 10) {
        plantTree(s, srng() < 0.72 ? -1 : 1, 48 + srng() * 26, 1.24);
      }
      // Shrubs and flattened fern clumps on the bank and cliff ledges.
      for (let i = 0; i < 2500; i++) {
        const s = startS + srng() * (endS - startS);
        const sample = sampleAtDistance(s);
        const ledge = srng() < 0.44;
        const side = ledge ? -1 : (srng() < 0.58 ? -1 : 1);
        const offset = side * (ledge
          ? 17.5 + Math.pow(srng(), 1.25) * 15
          : 8.7 + Math.pow(srng(), 1.35) * 7.5);
        const x = sample.x + sample.nx * offset + (srng() - 0.5) * 3.4;
        const z = sample.z + sample.nz * offset + (srng() - 0.5) * 3.4;
        if (nearestTrackCoarse(x, z).distance < 8.4) continue;
        const y = terrainHeight(x, z);
        if (y < 0.8 || Math.abs(y - sample.y) > 13) continue;
        const fern = srng() < 0.42;
        const scale = fern ? 0.80 + srng() * 0.66 : 0.64 + srng() * 0.92;
        const fraction = sample.s / TRACK_LENGTH;
        const priority = 3 + (fraction > 0.572 && fraction < 0.642 ? 1 : 0);
        shrub.push({
          x, y: y - 0.06, z, scale, priority,
          scaleY: fern ? scale * 0.44 : scale * (0.56 + srng() * 0.24),
          rot: srng() * Math.PI * 2, chunk: chunkOfFraction(fraction),
          color: tint.setRGB(0.82 + srng() * 0.28, 0.96 + srng() * 0.24, 0.64 + srng() * 0.20).clone()
        });
        if (srng() < 0.34) {
          contact.push({
            x, y: y + 0.04, z, scale: 0.95 * scale, rot: srng() * Math.PI, priority,
            chunk: chunkOfFraction(fraction)
          });
        }
        sliceShrubs++;
      }
      // Dense grass cards hugging the shoulder, thinning up the bank. The
      // planting mask keeps them off the drainage line and the road.
      for (let i = 0; i < 17500; i++) {
        const s = startS + srng() * (endS - startS);
        const sample = sampleAtDistance(s);
        const bank = srng() < 0.28;
        const side = bank && srng() < 0.74 ? -1 : (srng() < 0.54 ? -1 : 1);
        const offset = side * (bank ? 14.5 + srng() * 17 : 7.95 + Math.pow(srng(), 1.45) * 7.2);
        const x = sample.x + sample.nx * offset + (srng() - 0.5) * 2.6;
        const z = sample.z + sample.nz * offset + (srng() - 0.5) * 2.6;
        if (nearestTrackCoarse(x, z).distance < 7.9) continue;
        const y = terrainHeight(x, z);
        if (y < 0.6 || Math.abs(y - sample.y) > 13) continue;
        const scale = 0.52 + srng() * 0.44;
        const fraction = sample.s / TRACK_LENGTH;
        grass.push({
          x, y: y + 0.01, z, scale, scaleY: scale * (0.70 + srng() * 0.5),
          priority: 3 + (fraction > 0.572 && fraction < 0.642 ? 1 : 0),
          rot: srng() * Math.PI * 2, chunk: chunkOfFraction(fraction),
          color: tint.setRGB(0.78 + srng() * 0.30, 0.92 + srng() * 0.26, 0.58 + srng() * 0.20).clone()
        });
        sliceGrass++;
      }
      // Talus and scree at the cliff base, basalt clusters on the spur.
      for (let i = 0; i < 330; i++) {
        const s = startS + srng() * (endS - startS);
        const sample = sampleAtDistance(s);
        const side = srng() < 0.74 ? -1 : 1;
        const offset = side * (side < 0 ? 9.6 + srng() * 6.5 : 11 + srng() * 12);
        const x = sample.x + sample.nx * offset + (srng() - 0.5) * 2.4;
        const z = sample.z + sample.nz * offset + (srng() - 0.5) * 2.4;
        if (nearestTrackCoarse(x, z).distance < 8.6) continue;
        const y = terrainHeight(x, z);
        if (y < 0.4) continue;
        const scale = 0.32 + Math.pow(srng(), 1.6) * 1.7;
        const spec: InstanceSpec = {
          x, y: y - scale * 0.22, z, scale, scaleY: scale * (0.55 + srng() * 0.6),
          priority: 3,
          rot: srng() * Math.PI * 2, chunk: chunkOfFraction(sample.s / TRACK_LENGTH),
          color: tint.setRGB(0.80 + srng() * 0.2, 0.77 + srng() * 0.16, 0.72 + srng() * 0.14).clone()
        };
        if (srng() < 0.16) basalt.push(spec);
        else rock.push(spec);
        sliceRocks++;
      }
      this.sliceCounts.trees = sliceTrees;
      this.sliceCounts.shrubsAndFerns = sliceShrubs;
      this.sliceCounts.grassCards = sliceGrass;
      this.sliceCounts.talusRocks = sliceRocks;
    }

    const broadleafSpecs = this.shuffleSpecs(broadleaf, rng);
    this.addInstanced(broadleafTrunkGeo(4101), this.barkMaterial, broadleafSpecs, { castShadow: true, quality: "veg" });
    this.addInstanced(broadleafCanopyGeo(4101), this.canopyMaterial, broadleafSpecs, { castShadow: true, quality: "veg" });
    const pineSpecs = this.shuffleSpecs(pine, rng);
    this.addInstanced(pineTrunkGeo(5202), this.barkMaterial, pineSpecs, { castShadow: true, quality: "veg" });
    this.addInstanced(pineCanopyGeo(5202), this.pineMaterial, pineSpecs, { castShadow: true, quality: "veg" });
    const palmSpecs = this.shuffleSpecs(palm, rng);
    this.addInstanced(palmTrunkGeo(6303), this.barkMaterial, palmSpecs, { castShadow: true, quality: "veg" });
    this.addInstanced(palmFrondGeo(6303), this.palmMaterial, palmSpecs, { castShadow: true, quality: "veg" });
    this.addInstanced(shrubCardGeo(7404), this.shrubMaterial, this.shuffleSpecs(shrub, rng), { castShadow: false, quality: "veg" });
    this.addInstanced(coffeeCardGeo(8505), this.shrubMaterial, this.shuffleSpecs([...coffeeRows, ...coffeeShrub], rng), { castShadow: false, quality: "veg" });
    this.addInstanced(rockGeo(9606), this.propMaterial, this.shuffleSpecs(rock, rng), { castShadow: true, quality: "veg" });
    this.addInstanced(basaltClusterGeo(10707), this.propMaterial, this.shuffleSpecs(basalt, rng), { castShadow: true, quality: "veg" });
    this.addInstanced(grassCardGeo(11808), this.grassMaterial, this.shuffleSpecs(grass, rng), { castShadow: false, receiveShadow: false, quality: "grass", grass: true });
    this.addInstanced(flowerGeo(), this.propMaterial, this.shuffleSpecs(flowers, rng), { castShadow: false, quality: "grass", grass: true });
    this.addInstanced(discGeo(1, 12909, 0.22), this.contactMaterial, this.shuffleSpecs(contact, rng), {
      castShadow: false, receiveShadow: false, quality: "veg", renderOrder: 2
    });

    // Far LOD impostors reuse every tree position at silhouette cost, with
    // species matched cutouts so pines stay conical at distance.
    const farBroadleaf: InstanceSpec[] = [];
    const farPine: InstanceSpec[] = [];
    const farPalm: InstanceSpec[] = [];
    for (const spec of broadleaf) farBroadleaf.push({ ...spec, scaleY: (spec.scaleY ?? spec.scale) * 0.95 });
    for (const spec of pine) farPine.push({ ...spec, scale: spec.scale * 0.9, scaleY: (spec.scaleY ?? spec.scale) * 1.05 });
    for (const spec of palm) farPalm.push({ ...spec, scale: spec.scale * 0.85, scaleY: (spec.scaleY ?? spec.scale) * 0.9 });
    this.addInstanced(farImpostorGeo("broadleaf", 13110), this.canopyMaterial, this.shuffleSpecs(farBroadleaf, rng), {
      castShadow: false, quality: "veg", far: true
    });
    this.addInstanced(farImpostorGeo("pine", 14111), this.pineMaterial, this.shuffleSpecs(farPine, rng), {
      castShadow: false, quality: "veg", far: true
    });
    this.addInstanced(farImpostorGeo("palm", 15112), this.palmMaterial, this.shuffleSpecs(farPalm, rng), {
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
          color: railTint.setRGB(0.86 + ((i / 3) % 5) * 0.035, 0.88 + ((i / 3) % 5) * 0.035, 0.92 + ((i / 3) % 5) * 0.03).clone()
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
    this.addInstanced(wBeamGuardrailGeo(), this.steelMaterial, rails, { castShadow: false, receiveShadow: true });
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
      this.addSign(fraction, outside, sample.corridorHalf + 3.4, 2.1, 1.2, sample.curvature > 0 ? "chevronL" : "chevronR", 1.22);
    }
    // Named place boards. The welcome board frames the spawn view.
    this.addSign(0.052, -1, 13.5, 11.5, 3.4, "welcome", 3.1);
    this.addSign(0.032, 1, 13.5, 5.6, 2.8, "harbor", 2.5);
    this.addSign(0.335, 1, 12.5, 5.6, 2.8, "coffee", 2.5);
    this.addSign(0.528, lighthouseSide, 13, 5.6, 2.8, "lighthouseSign", 2.5);
    this.addSign(0.545, -lighthouseSide, 12, 2.0, 2.0, "hairpin", 1.75);
    this.addSign(1 / 3 - 0.006, 1, 10.5, 1.9, 1.9, "sector1", 1.7);
    this.addSign(2 / 3 - 0.006, 1, 10.5, 1.9, 1.9, "sector2", 1.7);
    this.addSign(0.994, 1, 10.5, 1.9, 1.9, "sector3", 1.7);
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
    // Rotating twin beam, faint in late afternoon light. The old cone was
    // a flat additive DoubleSide surface 135 m long with no falloff: when
    // the sweep crossed the chase camera both faces stacked, the open
    // rim read as a hard circle and the whole cone became a white beam
    // across the frame. Alpha now fades along the cone length (uv.y is 1
    // at the lamp apex, 0 at the far rim) and at the silhouette edge, so
    // there is no rim to read and no stacked face to blow out. The cone
    // is also shorter, narrower and tilted up off the road.
    const beamMaterial = new THREE.ShaderMaterial({
      transparent: true,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      depthTest: true,
      side: THREE.DoubleSide,
      fog: false,
      uniforms: {
        uColor: { value: new THREE.Color(0xffdf9e) },
        uOpacity: { value: 0.15 }
      },
      vertexShader: `
        varying vec2 vUv;
        varying vec3 vNormal;
        varying vec3 vView;
        void main() {
          vUv = uv;
          vec4 mv = modelViewMatrix * vec4(position, 1.0);
          vNormal = normalize(normalMatrix * normal);
          vView = normalize(-mv.xyz);
          gl_Position = projectionMatrix * mv;
        }`,
      fragmentShader: `
        uniform vec3 uColor;
        uniform float uOpacity;
        varying vec2 vUv;
        varying vec3 vNormal;
        varying vec3 vView;
        void main() {
          float along = pow(clamp(vUv.y, 0.0, 1.0), 2.3);
          float rim = pow(abs(dot(normalize(vNormal), normalize(vView))), 1.6);
          float lampFade = smoothstep(1.0, 0.90, vUv.y) * 0.55 + 0.45;
          float alpha = uOpacity * along * rim * lampFade;
          if (alpha < 0.0015) discard;
          gl_FragColor = vec4(uColor, alpha);
          #include <tonemapping_fragment>
          #include <colorspace_fragment>
        }`
    });
    for (const dir of [1, -1]) {
      const cone = new THREE.ConeGeometry(6.2, 96, 14, 1, true);
      cone.rotateZ(dir > 0 ? Math.PI / 2 : -Math.PI / 2);
      cone.translate(dir * 48, 0, 0);
      const beam = new THREE.Mesh(cone, beamMaterial);
      beam.rotation.z = dir > 0 ? 0.055 : -0.055;
      beam.renderOrder = 5;
      beam.frustumCulled = false;
      this.lighthouseBeam.add(beam);
    }
    this.lighthouseBeam.position.set(x, galleryY + 1.75, z);
    this.group.add(this.lighthouseBeam);
    // Keeper cottage, path stones and a fence around the spur.
    const cottageX = x + 13;
    const cottageZ = z + 7;
    this.buildKeeperCottage(chunk, cottageX, cottageZ, 0.7);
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
  // Hairpin fidelity slice overlay: stepped cliff, grass bank and drainage,
  // road detail, canopy shade and grounded props over the 600 m sector.
  // -------------------------------------------------------------------------

  private addSliceMesh(
    geometry: THREE.BufferGeometry,
    material: THREE.Material,
    options: { castShadow?: boolean; receiveShadow?: boolean; renderOrder?: number } = {}
  ): THREE.Mesh {
    geometry.computeBoundingSphere();
    const mesh = new THREE.Mesh(geometry, material);
    mesh.castShadow = options.castShadow ?? false;
    mesh.userData.baseCastShadow = mesh.castShadow;
    mesh.receiveShadow = options.receiveShadow ?? true;
    if (options.renderOrder !== undefined) mesh.renderOrder = options.renderOrder;
    this.sliceGroup.add(mesh);
    this.sliceMeshes.push(mesh);
    return mesh;
  }

  private addSliceInstanced(
    geo: THREE.BufferGeometry,
    material: THREE.Material,
    specs: InstanceSpec[],
    options: { castShadow?: boolean; quality?: "veg" | "grass" } = {}
  ): void {
    if (specs.length === 0) return;
    // Priority first, shuffled inside each band, so Low truncation keeps
    // the apex break-up pieces and drops the far ends of the slice.
    const shuffled = this.shuffleSpecs([...specs], mulberry(777000 + specs.length));
    shuffled.sort((a, b) => (b.priority ?? 0) - (a.priority ?? 0));
    const list = options.quality ? shuffled : specs;
    const mesh = new THREE.InstancedMesh(geo, material, list.length);
    const matrix = new THREE.Matrix4();
    const quaternion = new THREE.Quaternion();
    const euler = new THREE.Euler();
    const scale = new THREE.Vector3();
    const position = new THREE.Vector3();
    const white = new THREE.Color(1, 1, 1);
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
    mesh.userData.baseCastShadow = mesh.castShadow;
    mesh.receiveShadow = true;
    this.sliceGroup.add(mesh);
    this.sliceMeshes.push(mesh);
    if (options.quality) this.qualityMeshes.push({ mesh, full: list.length, kind: options.quality });
  }

  // Ribbon following the spline between two fractions. Offsets are lateral
  // meters from the centerline, y and vertex color come from callbacks so
  // cliff, bank, wheel polish and tire marks share one builder.
  private sliceRibbonGeometry(options: {
    startFraction: number;
    endFraction: number;
    stepMeters: number;
    offsets: number[];
    offsetShift?: (sample: TrackSample, fraction: number) => number;
    yAt: (sample: TrackSample, offset: number, fraction: number, x: number, z: number) => number;
    colorAt: (sample: TrackSample, offset: number, fraction: number, y: number, x: number, z: number) => [number, number, number];
    uvScale?: number;
    uvByHeight?: boolean;
  }): THREE.BufferGeometry {
    const startS = options.startFraction * TRACK_LENGTH;
    const endS = options.endFraction * TRACK_LENGTH;
    const rows = Math.max(2, Math.floor((endS - startS) / options.stepMeters) + 1);
    const cols = options.offsets.length;
    const positions = new Float32Array(rows * cols * 3);
    const uvs = new Float32Array(rows * cols * 2);
    const colors = new Float32Array(rows * cols * 3);
    const indices: number[] = [];
    const uvScale = options.uvScale ?? 6;
    for (let r = 0; r < rows; r++) {
      const s = startS + (endS - startS) * (r / (rows - 1));
      const sample = sampleAtDistance(s);
      const fraction = s / TRACK_LENGTH;
      const shift = options.offsetShift ? options.offsetShift(sample, fraction) : 0;
      for (let cIdx = 0; cIdx < cols; cIdx++) {
        const offset = options.offsets[cIdx] + shift;
        const x = sample.x + sample.nx * offset;
        const z = sample.z + sample.nz * offset;
        const y = options.yAt(sample, offset, fraction, x, z);
        const i = r * cols + cIdx;
        positions[i * 3] = x;
        positions[i * 3 + 1] = y;
        positions[i * 3 + 2] = z;
        uvs[i * 2] = s / uvScale;
        uvs[i * 2 + 1] = (options.uvByHeight ? y : offset) / uvScale;
        const [cr, cg, cb] = options.colorAt(sample, offset, fraction, y, x, z);
        colors[i * 3] = cr;
        colors[i * 3 + 1] = cg;
        colors[i * 3 + 2] = cb;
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
    return geometry;
  }

  private buildHairpinSlice(): void {
    const rng = mulberry(605001);
    const startF = HAIRPIN_SLICE.startFraction;
    const endF = HAIRPIN_SLICE.endFraction;
    const white = new THREE.Color(1, 1, 1);

    // Near vertical cut faces where the hillside truly rises beside the
    // road. The old overlay was a skin stretched over the terrain slope,
    // so the smooth brown hillside always won. This ribbon stands at the
    // toe just behind the guardrail and climbs in ledged strata to a
    // grass bench, then an apron blends back into the hillside. Height
    // is gated by a terrain probe 30 m out: the inland side earns a
    // 6 to 8 m face through the gravel approach and hairpin, the coast
    // side only where the approach bank rises, and never across the
    // falling lighthouse bank or the sea view. The coast ribbon now
    // runs through the apex to 0.665 instead of stopping at 0.600,
    // but the probe there reads 7 m below the road, so no face rises:
    // the ribbon skins the falling bank as dressed apron and only
    // stands up where the terrain truly climbs. Texture repeats every
    // 3.4 m in both axes with height based v, so strata stay level and
    // fine at chase distance instead of stretching down a slope.
    this.cliffMaterial.side = THREE.DoubleSide;
    for (const side of [-1, 1]) {
      const faceStartF = 0.455;
      const faceEndF = side < 0 ? 0.715 : 0.665;
      const stepMeters = 4.2;
      const startS = faceStartF * TRACK_LENGTH;
      const endS = faceEndF * TRACK_LENGTH;
      const rows = Math.max(2, Math.floor((endS - startS) / stepMeters) + 1);
      // Profile columns: lateral metres out from the toe line, height as
      // a fraction of the face, and a kind tag for coloring. Ledge rows
      // step back toward the road so each bench lip catches light and
      // throws a shadow seam under it.
      const profile: Array<[number, number, string]> = [
        [-0.55, -0.05, "toe"], [0, 0, "toe"], [0.38, 0.16, "face"],
        [0.16, 0.25, "ledge"], [0.88, 0.46, "face"], [0.64, 0.55, "ledge"],
        [1.48, 0.78, "face"], [1.24, 0.86, "ledge"], [2.05, 1.0, "lip"],
        [4.3, 1.03, "bench"], [7.6, 1.0, "apron"], [11.5, 0.96, "apron"],
        [16, 0.92, "apron"]
      ];
      const cols = profile.length;
      const positions = new Float32Array(rows * cols * 3);
      const uvs = new Float32Array(rows * cols * 2);
      const colors = new Float32Array(rows * cols * 3);
      const indices: number[] = [];
      const probeRelAt = (sample: TrackSample): number => {
        // Wide along-track average so the face height ramps over tens
        // of metres where the hillside gate opens or closes, instead of
        // ending in a wedge.
        let sum = 0;
        for (const ds of [-26, -13, 0, 13, 26]) {
          const probe = sampleAtDistance(sample.s + ds);
          sum += terrainHeight(
            probe.x + probe.nx * side * 30, probe.z + probe.nz * side * 30
          ) - probe.y;
        }
        return sum / 5;
      };
      for (let r = 0; r < rows; r++) {
        const sDist = startS + (endS - startS) * (r / (rows - 1));
        const sample = sampleAtDistance(sDist);
        const fraction = sDist / TRACK_LENGTH;
        const probeRel = probeRelAt(sample);
        const endFade = smoothstep(faceStartF, faceStartF + 0.020, fraction) *
          smoothstep(faceEndF, faceEndF - 0.020, fraction);
        let topRel = clamp((probeRel - 2.0) * 0.82, 0, 8.2) *
          smoothstep(2.2, 5.0, probeRel) * endFade;
        topRel *= 0.88 + valueNoise2(sDist * 0.030, side * 5.3) * 0.28;
        const toe = sample.corridorHalf + 1.30;
        // Buttress plan wiggle: the toe line wanders in and out by over
        // a metre on a long wavelength, less at the lip, so the face
        // breaks into spurs and bays instead of ruling one wall.
        const wiggle = (valueNoise2(sDist * 0.045, side * 3.7) - 0.5) * 1.8 +
          (valueNoise2(sDist * 0.16, side * 9.1) - 0.5) * 0.55;
        const streak = valueNoise2(sDist * 0.50, side * 3.1);
        for (let cIdx = 0; cIdx < cols; cIdx++) {
          const [out, frac, kind] = profile[cIdx];
          const isFace = kind === "face" || kind === "ledge" || kind === "lip" || kind === "toe";
          const offsetDist = toe + out + (isFace ? wiggle * (1 - frac * 0.55) : wiggle * 0.3);
          const offset = side * offsetDist;
          const x = sample.x + sample.nx * offset;
          const z = sample.z + sample.nz * offset;
          const ground = terrainHeight(x, z);
          let y: number;
          if (isFace) {
            y = sample.y - 0.28 + topRel * frac;
            // Where the probe earns no face, most of the coast side
            // through the apex and exit, the profile collapses onto the
            // terrain skin instead of ruling a flat strip at road level
            // across the falling bank. The blend keeps the transition
            // smooth where a real face fades in or out.
            const skin = smoothstep(1.7, 0.35, topRel);
            if (skin > 0) y = lerp(y, ground + 0.05, skin);
            // Never sink the lip below the ground it cuts through.
            if (frac > 0.8 && skin < 0.5) y = Math.max(y, Math.min(ground + 0.25, sample.y + topRel + 0.4));
          } else if (kind === "bench") {
            y = Math.max(sample.y - 0.28 + topRel * frac, ground + 0.05);
            y = Math.min(y, sample.y + topRel + 0.55);
          } else {
            // Apron falls from bench height back to the hillside skin.
            const benchY = sample.y - 0.28 + topRel * 1.03;
            const blend = clamp((out - 4.3) / 11.7, 0, 1);
            y = Math.max(lerp(benchY, ground + 0.06, blend * blend), ground + 0.04);
            if (topRel < 0.4) y = ground + 0.05;
          }
          const i = r * cols + cIdx;
          positions[i * 3] = x;
          positions[i * 3 + 1] = y;
          positions[i * 3 + 2] = z;
          uvs[i * 2] = sDist / 3.4;
          uvs[i * 2 + 1] = y / 3.4;
          // Vertex color: alternating strata bands with a dark seam,
          // vertical erosion streaks, moss on ledges and the damp foot,
          // grass taking over bench and apron, contact shade at the toe.
          const rel = y - sample.y;
          const bandPos = rel / 1.35;
          const band = Math.floor(bandPos);
          let shade = band % 2 === 0 ? 0.90 : 1.14;
          shade *= 0.70 + smoothstep(0.0, 0.22, bandPos - band) * 0.30;
          shade *= 0.84 + streak * 0.32;
          if (streak > 0.72 && isFace) shade *= 0.78;
          shade *= 0.90 + valueNoise2(x * 0.16, z * 0.16) * 0.20;
          let cr = shade * 1.02;
          let cg = shade * 0.98;
          let cb = shade * 0.90;
          const mossNoise = clamp((valueNoise2(x * 0.05 + 8, z * 0.05) - 0.34) * 1.9, 0, 0.9);
          const moss = mossNoise * (kind === "ledge" ? 0.85 : kind === "toe" ? 0.55 : 0.30);
          cr = lerp(cr, 0.46, moss * 0.70);
          cg = lerp(cg, 0.64, moss * 0.70);
          cb = lerp(cb, 0.36, moss * 0.70);
          if (kind === "bench" || kind === "apron") {
            const grassAmt = kind === "bench" ? 0.72 : 0.55 + clamp((out - 7) / 9, 0, 1) * 0.35;
            const dry = valueNoise2(x * 0.035, z * 0.035);
            cr = lerp(cr, lerp(0.42, 0.62, dry), grassAmt);
            cg = lerp(cg, lerp(0.62, 0.70, dry), grassAmt);
            cb = lerp(cb, lerp(0.34, 0.40, dry), grassAmt);
          }
          const foot = kind === "toe" ? 0.62 : 0.78 + clamp(frac, 0, 1) * 0.22;
          colors[i * 3] = cr * foot;
          colors[i * 3 + 1] = cg * foot;
          colors[i * 3 + 2] = cb * foot;
        }
        if (r < rows - 1) {
          for (let cIdx = 0; cIdx < cols - 1; cIdx++) {
            const a = r * cols + cIdx;
            const b = a + 1;
            const cNext = a + cols;
            const d = cNext + 1;
            // Winding flips with the side so face normals point at the
            // road on both banks.
            if (side > 0) indices.push(a, b, cNext, b, d, cNext);
            else indices.push(a, cNext, b, b, cNext, d);
          }
        }
      }
      const faceGeo = new THREE.BufferGeometry();
      faceGeo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
      faceGeo.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
      faceGeo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
      faceGeo.setIndex(indices);
      faceGeo.computeVertexNormals();
      this.addSliceMesh(faceGeo, this.cliffMaterial, { receiveShadow: true });
    }

    // Grass bank, gravel shoulder blend and drainage ditch between the road
    // edge and the cliff foot. The ditch column dips and darkens, with
    // culvert pipes crossing under the shoulder at intervals.
    for (const side of [-1, 1]) {
      // Downhill bank ribbon reaches 23.5 m so the open slope toward the
      // sea is dressed ground, not coarse terrain mesh. The cut side
      // stops where the cliff overlay takes over.
      const baseOffsets = side > 0
        ? [7.5, 8.05, 8.6, 9.3, 10.6, 12.8, 15.5, 19, 23.5]
        : [7.5, 8.05, 8.6, 9.3, 10.6, 12.8];
      const offsets = baseOffsets.map((o) => o * side);
      if (side < 0) offsets.reverse();
      const bankGeo = this.sliceRibbonGeometry({
        startFraction: startF,
        endFraction: endF,
        stepMeters: 4.5,
        offsets,
        yAt: (sample, offset, fraction, x, z) => {
          const abs = Math.abs(offset);
          const roadY = this.roadHeightAt(sample, clamp(offset, -7.4, 7.4));
          const groundY = terrainHeight(x, z) + 0.08;
          let y = lerp(roadY - 0.10, groundY, smoothstep(7.5, 11.5, abs));
          if (abs > 8.3 && abs < 8.9) y -= 0.20;
          return y;
        },
        colorAt: (sample, offset, fraction, y, x, z) => {
          const abs = Math.abs(offset);
          const variation = 0.88 + valueNoise2(x * 0.14, z * 0.14) * 0.24;
          let r: number;
          let g: number;
          let b: number;
          // The ground texture already carries full grass color, so tints
          // stay near neutral and only steer dirt, ditch and dry patches.
          if (abs < 8.2) {
            // Gravel sector shoulder blends dirt into grass; asphalt
            // sector keeps a worn dirt edge. Both stay readable, not mud.
            // Shoulder gravel and dirt blend, grayer and darker than
            // the old pale tan strip so the road edge reads as worn
            // verge, not a second lane.
            if (fraction > 0.465 && fraction < 0.580) { r = 0.58; g = 0.55; b = 0.47; }
            else { r = 0.66; g = 0.62; b = 0.52; }
          } else if (abs < 9.0) {
            // Drainage ditch: damp dark olive in the dip.
            r = 0.34; g = 0.42; b = 0.32;
          } else if (abs < 11) {
            r = 0.64; g = 0.76; b = 0.52;
          } else {
            const dry = valueNoise2(x * 0.03, z * 0.03);
            const grove = fbm2(x * 0.02 + 5, z * 0.02 - 8, 2);
            r = lerp(0.50, 0.80, dry) * (0.85 + grove * 0.3);
            g = lerp(0.72, 0.86, dry) * (0.85 + grove * 0.3);
            b = lerp(0.44, 0.54, dry) * (0.85 + grove * 0.3);
          }
          return [r * variation, g * variation, b * variation];
        },
        uvScale: 5.5
      });
      this.addSliceMesh(bankGeo, this.sliceGroundMaterial, { receiveShadow: true });
    }
    {
      const culvertBatch = new GeoBatch();
      const pipeColor = new THREE.Color(0x3c4145);
      for (let s = startF * TRACK_LENGTH + 45; s < endF * TRACK_LENGTH - 20; s += 88 + rng() * 30) {
        const sample = sampleAtDistance(s);
        for (const side of [-1, 1]) {
          const inner = new THREE.Vector3(
            sample.x + sample.nx * side * 7.7,
            this.roadHeightAt(sample, side * 7.4) - 0.34,
            sample.z + sample.nz * side * 7.7
          );
          const outer = new THREE.Vector3(
            sample.x + sample.nx * side * 9.5,
            terrainHeight(sample.x + sample.nx * side * 9.5, sample.z + sample.nz * side * 9.5) + 0.12,
            sample.z + sample.nz * side * 9.5
          );
          culvertBatch.addCylinderBetween(inner, outer, 0.30, 0.30, pipeColor, 9, true);
        }
      }
      this.addSliceMesh(culvertBatch.build(), this.steelMaterial, { receiveShadow: true });
    }

    // Road detail over the asphalt part of the slice: polished wheel bands
    // and shoulder blend in the authored asphalt, repair patches, worn
    // markings at real size, tire marks on the racing line and rumble
    // curbs through the hairpin. Gravel and dirt ends keep their surfaces
    // and only gain markings fade out plus shade below.
    {
      const asphaltBatch = new GeoBatch();
      const asphaltStart = 0.572;
      const asphaltEnd = 0.708;
      for (const band of [[-3.15, -1.7, -0.25], [0.25, 1.7, 3.15], [-5.45, -6.45, -7.45], [5.45, 6.45, 7.45]]) {
        const offsets = [...band].sort((a, b) => a - b);
        const shoulder = Math.abs(band[0]) > 5;
        const geo = this.sliceRibbonGeometry({
          startFraction: asphaltStart,
          endFraction: asphaltEnd,
          stepMeters: 3,
          offsets,
          yAt: (sample, offset) => this.roadHeightAt(sample, offset) + 0.028,
          colorAt: (sample, offset, fraction) => {
            const center = shoulder ? 0.94 : 0.965;
            const edge = shoulder ? 0.92 : 0.99;
            const t = clamp(Math.abs(Math.abs(offset) - (shoulder ? 6.45 : 1.7)) / 1.45, 0, 1);
            let shade = lerp(center, edge, t);
            // Slow tonal drift along the lap breaks any ruled band edge.
            shade *= 0.98 + valueNoise2(fraction * TRACK_LENGTH * 0.03, offset) * 0.04;
            return [shade, shade, shade * 1.01];
          },
          uvScale: 5.2
        });
        asphaltBatch.add(geo, undefined, white);
      }
      // Repair patches with tarred edges, denser near the hairpin braking zone.
      for (let i = 0; i < 16; i++) {
        const fraction = asphaltStart + rng() * (asphaltEnd - asphaltStart);
        const sample = sampleAtFraction(fraction);
        const offset = (rng() - 0.5) * 7.4;
        const w = 1.7 + rng() * 2.4;
        const d = 1.4 + rng() * 2.0;
        const geo = new THREE.PlaneGeometry(w, d);
        geo.rotateX(-Math.PI / 2);
        const uv = geo.attributes.uv as THREE.BufferAttribute;
        for (let vIdx = 0; vIdx < uv.count; vIdx++) {
          uv.setXY(vIdx, uv.getX(vIdx) * w / 5, uv.getY(vIdx) * d / 5);
        }
        const shade = 0.66 + rng() * 0.16;
        asphaltBatch.add(
          geo,
          composeMatrix(
            sample.x + sample.nx * offset,
            this.roadHeightAt(sample, offset) + 0.034,
            sample.z + sample.nz * offset,
            -sample.heading + (rng() - 0.5) * 0.12
          ),
          new THREE.Color(shade, shade, shade * 1.03)
        );
      }
      const asphaltMesh = this.addSliceMesh(asphaltBatch.build(), this.sliceAsphaltMaterial, {
        receiveShadow: true, renderOrder: 1
      });
      asphaltMesh.castShadow = false;

      // Worn edge lines and center dashes as geometry, 0.15 m wide.
      const paintBatch = new GeoBatch();
      const edgeColor = new THREE.Color(0xa8a08e);
      const dashColor = new THREE.Color(0xb08d4f);
      const paintQuad = (s: number, offset: number, len: number, color: THREE.Color, width = 0.14): void => {
        const sample = sampleAtDistance(s);
        const geo = new THREE.PlaneGeometry(len, width);
        geo.rotateX(-Math.PI / 2);
        paintBatch.add(
          geo,
          composeMatrix(
            sample.x + sample.nx * offset,
            this.roadHeightAt(sample, offset) + 0.045,
            sample.z + sample.nz * offset,
            -sample.heading
          ),
          color
        );
      };
      for (let s = asphaltStart * TRACK_LENGTH; s < asphaltEnd * TRACK_LENGTH; s += 6) {
        for (const side of [-1, 1]) {
          if (rng() < 0.16) continue;
          const worn = 0.58 + rng() * 0.38;
          paintQuad(s + 2.6, side * 5.32, 5.2, edgeColor.clone().multiplyScalar(worn));
        }
      }
      for (let s = asphaltStart * TRACK_LENGTH + 3; s < asphaltEnd * TRACK_LENGTH - 4; s += 12) {
        if (rng() < 0.15) continue;
        paintQuad(s + 1.5, 0, 3, dashColor.clone().multiplyScalar(0.60 + rng() * 0.34), 0.15);
      }
      const paintMaterial = new THREE.MeshStandardMaterial({
        vertexColors: true, roughness: 0.86, metalness: 0,
        transparent: true, opacity: 0.48, depthWrite: false,
        polygonOffset: true, polygonOffsetFactor: -5, polygonOffsetUnits: -5
      });
      this.addSliceMesh(paintBatch.build(), paintMaterial, { receiveShadow: true, renderOrder: 2 });

      // Tire marks following the racing line through the hairpin, two dark
      // bands plus a fainter drift pair outside them.
      const markBatch = new GeoBatch();
      const racingOffset = (sample: TrackSample, fraction: number): number => {
        const inside = sample.curvature > 0 ? 1 : -1;
        const apex = Math.exp(-(((fraction - HAIRPIN_SLICE.centerFraction) / 0.030) ** 2));
        return -inside * 2.1 + inside * 4.7 * apex;
      };
      for (const pairShift of [-0.82, 0.82, -1.55, 1.55]) {
        const faint = Math.abs(pairShift) > 1.2;
        const geo = this.sliceRibbonGeometry({
          startFraction: 0.558,
          endFraction: 0.662,
          stepMeters: 2.5,
          offsets: [pairShift - 0.17, pairShift + 0.17],
          offsetShift: racingOffset,
          yAt: (sample, offset) => this.roadHeightAt(sample, clamp(offset, -5.4, 5.4)) + 0.04,
          colorAt: () => faint ? [0.40, 0.40, 0.40] : [0.30, 0.30, 0.30],
          uvScale: 4
        });
        markBatch.add(geo, undefined, white);
      }
      const markMaterial = new THREE.MeshStandardMaterial({
        vertexColors: true, roughness: 0.55, metalness: 0,
        transparent: true, opacity: 0.17, depthWrite: false,
        polygonOffset: true, polygonOffsetFactor: -5, polygonOffsetUnits: -5
      });
      this.addSliceMesh(markBatch.build(), markMaterial, { receiveShadow: true, renderOrder: 2 });

      // Alternating rumble curbs just outside the edge lines.
      const curbBatch = new GeoBatch();
      const curbRed = new THREE.Color(0x7c4234);
      const curbWhite = new THREE.Color(0x9d9787);
      let curbIndex = 0;
      for (let s = 0.574 * TRACK_LENGTH; s < 0.650 * TRACK_LENGTH; s += 2.2) {
        const sample = sampleAtDistance(s);
        for (const side of [-1, 1]) {
          const offset = side * 5.92;
          curbBatch.addBox(
            2.05, 0.07, 0.50,
            sample.x + sample.nx * offset,
            this.roadHeightAt(sample, offset) + 0.035,
            sample.z + sample.nz * offset,
            ((curbIndex + (side > 0 ? 0 : 1)) % 2 ? curbRed : curbWhite)
              .clone().multiplyScalar(0.78 + rng() * 0.30),
            -sample.heading
          );
        }
        curbIndex++;
      }
      this.addSliceMesh(curbBatch.build(), this.propMaterial, { receiveShadow: true });

      // Small reflective puddles in the wheel bands and at the apex drain.
      const puddleBatch = new GeoBatch();
      const puddleSpots: Array<[number, number, number]> = [
        [0.583, -1.7, 0.68], [0.598, 1.8, 0.58], [0.612, -3.6, 0.82],
        [0.628, 2.6, 0.64], [0.647, -1.7, 0.54], [0.672, 3.4, 0.72],
        [0.692, -2.8, 0.60]
      ];
      for (const [fraction, offset, radius] of puddleSpots) {
        const sample = sampleAtFraction(fraction);
        puddleBatch.add(
          discGeo(radius, Math.floor(fraction * 20000), 0.42),
          composeMatrix(
            sample.x + sample.nx * offset,
            this.roadHeightAt(sample, offset) + 0.038,
            sample.z + sample.nz * offset,
            rng() * Math.PI
          ),
          white
        );
      }
      this.addSliceMesh(puddleBatch.build(), this.puddleMaterial, {
        receiveShadow: false, renderOrder: 2
      });

      // Crack and tar seam decals across the braking zone and apex, so
      // the surface between the paint lines carries age at chase range.
      const crackBatch = new GeoBatch();
      for (let i = 0; i < 18; i++) {
        const fraction = 0.568 + rng() * 0.115;
        const sample = sampleAtFraction(fraction);
        const offset = (rng() - 0.5) * 8.2;
        const size = 2.4 + rng() * 3.2;
        const geo = new THREE.PlaneGeometry(size, size * (0.7 + rng() * 0.5));
        geo.rotateX(-Math.PI / 2);
        crackBatch.add(
          geo,
          composeMatrix(
            sample.x + sample.nx * offset,
            this.roadHeightAt(sample, offset) + 0.042,
            sample.z + sample.nz * offset,
            -sample.heading + (rng() - 0.5) * 1.2
          ),
          white
        );
      }
      const crackMaterial = new THREE.MeshStandardMaterial({
        map: this.textures.crack, transparent: true, roughness: 0.95, metalness: 0,
        opacity: 0.85, depthWrite: false,
        polygonOffset: true, polygonOffsetFactor: -5, polygonOffsetUnits: -5
      });
      this.addSliceMesh(crackBatch.build(), crackMaterial, {
        receiveShadow: true, renderOrder: 2
      });
    }

    // Gravel sector surface detail. Two compacted dark tire lines, a
    // paler loose crown between them and worn edges, laid as one
    // translucent vertex colored ribbon set over the gravel texture.
    // Small flat stones at 0.2 to 0.45 m scatter the edges and crown.
    {
      const gravelBatch = new GeoBatch();
      const bands: Array<[number, number, [number, number, number]]> = [
        [-2.35, -1.05, [0.47, 0.44, 0.39]],
        [1.05, 2.35, [0.47, 0.44, 0.39]],
        [-0.85, 0.85, [0.60, 0.56, 0.48]],
        [-6.9, -5.7, [0.45, 0.47, 0.37]],
        [5.7, 6.9, [0.45, 0.47, 0.37]]
      ];
      for (const [o0, o1, tint] of bands) {
        const geo = this.sliceRibbonGeometry({
          startFraction: 0.468,
          endFraction: 0.578,
          stepMeters: 6,
          offsets: [o0, (o0 + o1) / 2, o1],
          yAt: (sample, offset) => this.roadHeightAt(sample, clamp(offset, -7.4, 7.4)) + 0.030,
          colorAt: (sample, offset, fraction) => {
            const edge = clamp(Math.abs(offset - (o0 + o1) / 2) / Math.max(0.1, (o1 - o0) / 2), 0, 1);
            const fade = 1 - edge * 0.55;
            // Along lap breakup: compaction comes and goes with the
            // surface instead of ruling two continuous dark lines and
            // one pale crown the whole sector.
            const breakup = 0.72 + valueNoise2(fraction * TRACK_LENGTH * 0.045, offset * 2.3) * 0.5;
            const drift = (0.92 + valueNoise2(fraction * TRACK_LENGTH * 0.05, offset * 1.7) * 0.16) * breakup;
            return [tint[0] * fade * drift, tint[1] * fade * drift, tint[2] * fade * drift];
          },
          uvScale: 4
        });
        gravelBatch.add(geo, undefined, white);
      }
      const gravelDetailMaterial = new THREE.MeshStandardMaterial({
        vertexColors: true, roughness: 0.98, metalness: 0,
        transparent: true, opacity: 0.24, depthWrite: false,
        polygonOffset: true, polygonOffsetFactor: -4, polygonOffsetUnits: -4
      });
      this.addSliceMesh(gravelBatch.build(), gravelDetailMaterial, {
        receiveShadow: true, renderOrder: 1
      });
      const stoneSpecs: InstanceSpec[] = [];
      for (let i = 0; i < 240; i++) {
        const fraction = 0.468 + rng() * 0.110;
        const sample = sampleAtFraction(fraction);
        const zone = rng();
        const offset = zone < 0.62
          ? (rng() < 0.5 ? -1 : 1) * (4.4 + rng() * 2.6)
          : (rng() - 0.5) * 1.9;
        const scale = 0.16 + Math.pow(rng(), 1.6) * 0.30;
        const shade = 0.55 + rng() * 0.45;
        stoneSpecs.push({
          x: sample.x + sample.nx * offset,
          y: this.roadHeightAt(sample, offset) + 0.015,
          z: sample.z + sample.nz * offset,
          scale, scaleY: scale * 0.32,
          rot: rng() * Math.PI * 2,
          chunk: chunkOfFraction(fraction),
          priority: 4,
          color: new THREE.Color(shade, shade * 0.94, shade * 0.86)
        });
      }
      this.addSliceInstanced(discGeo(1, 51501, 0.30), this.cliffMaterial, stoneSpecs, {
        castShadow: false, quality: "veg"
      });
      this.sliceCounts.gravelStones = stoneSpecs.length;
    }

    // Baked canopy shade: soft alpha patches skewed along the sun azimuth
    // where sun side trees stand, plus contact AO strips under both rails.
    // One geometry with RGBA vertex colors, so edges fade instead of
    // stamping dark rectangles on the road.
    {
      const positions: number[] = [];
      const colors: number[] = [];
      const indices: number[] = [];
      const addShadePatch = (
        centerS: number, length: number, centerOffset: number, halfWidth: number, alpha: number
      ): void => {
        const rowAlpha = [0, alpha, alpha, 0];
        const rowT = [-0.5, -0.22, 0.22, 0.5];
        const colOffset = [-1, -0.5, 0, 0.5, 1];
        const base = positions.length / 3;
        for (let r = 0; r < 4; r++) {
          const s = centerS + rowT[r] * length;
          const sample = sampleAtDistance(s);
          const skew = rowT[r] * length * 0.30;
          // Shift the whole patch inside the road instead of clamping
          // single columns, which folded edge columns onto each other
          // and stretched the alpha strip across the shoulder.
          const maxCenter = Math.max(0, 6.9 - halfWidth);
          const rowCenter = clamp(centerOffset + skew * 0.35, -maxCenter, maxCenter);
          for (let cIdx = 0; cIdx < 5; cIdx++) {
            const offset = rowCenter + colOffset[cIdx] * halfWidth;
            positions.push(
              sample.x + sample.nx * offset,
              this.roadHeightAt(sample, clamp(offset, -6.4, 6.4)) + 0.055,
              sample.z + sample.nz * offset
            );
            const edgeFade = 1 - Math.abs(colOffset[cIdx]) * 0.55;
            colors.push(0.05, 0.07, 0.04, rowAlpha[r] * edgeFade);
          }
        }
        for (let r = 0; r < 3; r++) {
          for (let cIdx = 0; cIdx < 4; cIdx++) {
            const a = base + r * 5 + cIdx;
            const b = a + 1;
            const cNext = a + 5;
            const d = cNext + 1;
            indices.push(a, b, cNext, b, d, cNext);
          }
        }
      };
      for (let s = startF * TRACK_LENGTH + 18; s < endF * TRACK_LENGTH - 10; s += 21 + rng() * 14) {
        const sample = sampleAtDistance(s);
        const sunSide = sample.nx * SUN_DIR.x + sample.nz * SUN_DIR.z > 0 ? 1 : -1;
        addShadePatch(s, 10 + rng() * 8, -sunSide * (0.8 + rng() * 1.6), 4.4 + rng() * 1.2, 0.13 + rng() * 0.08);
      }
      // Rail contact AO: long soft strips at both edges.
      for (const side of [-1, 1]) {
        for (let s = startF * TRACK_LENGTH + 8; s < endF * TRACK_LENGTH - 8; s += 16) {
          addShadePatch(s, 17, side * 5.95, 0.95, 0.20);
        }
      }
      const shadeGeo = new THREE.BufferGeometry();
      shadeGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(positions), 3));
      shadeGeo.setAttribute("color", new THREE.BufferAttribute(new Float32Array(colors), 4));
      shadeGeo.setIndex(indices);
      const shadeMaterial = new THREE.MeshBasicMaterial({
        vertexColors: true, transparent: true, depthWrite: false,
        polygonOffset: true, polygonOffsetFactor: -6, polygonOffsetUnits: -6
      });
      this.addSliceMesh(shadeGeo, shadeMaterial, { receiveShadow: false, renderOrder: 3 });
    }

    // Props: tire wall behind the outside rail, basalt retaining blocks on
    // cut faces, reflector posts, street lights, downhill fence and cliff
    // textured hero rocks. Counts stay whole on every quality tier because
    // gaps in a wall read worse than the triangles they cost.
    {
      const tireSpecs: InstanceSpec[] = [];
      const tireSpec = (s: number, side: number, offsetDist: number, scale: number): void => {
        const sample = sampleAtDistance(s);
        const offset = side * offsetDist;
        const x = sample.x + sample.nx * offset;
        const z = sample.z + sample.nz * offset;
        const shade = 0.40 + rng() * 0.22;
        tireSpecs.push({
          x, y: Math.max(terrainHeight(x, z), sample.y - 0.55) - 0.04, z,
          scale, scaleY: scale * (0.90 + rng() * 0.14),
          rot: -sample.heading + (rng() - 0.5) * 0.035,
          chunk: chunkOfFraction(sample.s / TRACK_LENGTH),
          color: new THREE.Color(shade, shade * 0.99, shade * 0.97)
        });
      };
      for (let s = 0.572 * TRACK_LENGTH; s < 0.650 * TRACK_LENGTH; s += 3.45) {
        const sample = sampleAtDistance(s);
        const outside = sample.curvature > 0 ? -1 : 1;
        tireSpec(s, outside, sample.corridorHalf + 3.3, 1);
      }
      for (let s = 0.590 * TRACK_LENGTH; s < 0.624 * TRACK_LENGTH; s += 3.45) {
        const sample = sampleAtDistance(s);
        const inside = sample.curvature > 0 ? 1 : -1;
        tireSpec(s, inside, sample.corridorHalf + 2.8, 0.94);
      }
      this.addSliceInstanced(tireWallGeo(), this.tirewallMaterial, tireSpecs, { castShadow: true });
      this.sliceCounts.tireWallSegments = tireSpecs.length;

      // Real tire stacks on the apex outside, in front of the wall, so the
      // corner furniture has round silhouettes and not only a textured
      // panel. Dark instance tint keeps the painted rings weathered.
      const stackSpecs: InstanceSpec[] = [];
      for (let s = 0.590 * TRACK_LENGTH; s < 0.624 * TRACK_LENGTH; s += 5.8) {
        const sample = sampleAtDistance(s);
        const outside = sample.curvature > 0 ? -1 : 1;
        const offset = outside * (sample.corridorHalf + 2.05);
        const x = sample.x + sample.nx * offset;
        const z = sample.z + sample.nz * offset;
        const shade = 0.44 + rng() * 0.20;
        stackSpecs.push({
          x, y: Math.max(terrainHeight(x, z), sample.y - 0.5) - 0.03, z,
          scale: 0.92 + rng() * 0.16, scaleY: 0.88 + rng() * 0.2,
          rot: rng() * Math.PI * 2, chunk: chunkOfFraction(sample.s / TRACK_LENGTH),
          color: new THREE.Color(shade, shade, shade)
        });
      }
      this.addSliceInstanced(tireStackGeo(), this.propMaterial, stackSpecs, { castShadow: true });
      this.sliceCounts.apexTireStacks = stackSpecs.length;

      const blockGeo = new GeoBatch();
      blockGeo.addBox(5.0, 0.85, 1.05, 0, 0, 0, white);
      const blockSpecs: InstanceSpec[] = [];
      for (let s = startF * TRACK_LENGTH + 3; s < endF * TRACK_LENGTH - 3; s += 5.1) {
        const sample = sampleAtDistance(s);
        for (const side of [-1, 1]) {
          const probeX = sample.x + sample.nx * side * 15;
          const probeZ = sample.z + sample.nz * side * 15;
          const probeY = terrainHeight(probeX, probeZ);
          // Cut side: at most two courses at the cliff foot. Downhill:
          // one low course holding the bank edge where it falls away,
          // never a wall closing the view.
          let levels = 0;
          let baseY = sample.y - 0.45;
          const blockFraction = sample.s / TRACK_LENGTH;
          if (side < 0 && blockFraction > 0.715 && probeY > sample.y + 2.4) {
            levels = probeY > sample.y + 4.2 ? 2 : 1;
          } else if (side > 0 && probeY < sample.y - 2.0) {
            levels = 1;
            baseY = sample.y - 0.78;
          }
          if (levels === 0) continue;
          const offset = side * (side < 0 ? 11.35 : 8.95);
          const x = sample.x + sample.nx * offset;
          const z = sample.z + sample.nz * offset;
          for (let level = 0; level < levels; level++) {
            const shade = 0.60 + rng() * 0.26 - level * 0.04;
            blockSpecs.push({
              x: x + (rng() - 0.5) * 0.16,
              y: baseY + level * 0.85,
              z: z + (rng() - 0.5) * 0.16,
              scale: 0.96 + rng() * 0.08,
              rot: -sample.heading + (rng() - 0.5) * 0.05,
              chunk: chunkOfFraction(sample.s / TRACK_LENGTH),
              color: new THREE.Color(shade, shade * 0.98, shade * 0.94)
            });
          }
        }
      }
      this.addSliceInstanced(blockGeo.build(), this.cliffMaterial, blockSpecs, { castShadow: true });
      this.sliceCounts.retainingBlocks = blockSpecs.length;

      const reflectorBatch = new GeoBatch();
      const postColor = new THREE.Color(0.40, 0.38, 0.35);
      const reflectorWhite = new THREE.Color(0.95, 0.92, 0.82);
      const reflectorRed = new THREE.Color(0.72, 0.30, 0.24);
      let reflectorCount = 0;
      for (let s = startF * TRACK_LENGTH + 6; s < endF * TRACK_LENGTH - 4; s += 12.5) {
        const sample = sampleAtDistance(s);
        for (const side of [-1, 1]) {
          const offset = side * (sample.corridorHalf + 0.62);
          const x = sample.x + sample.nx * offset;
          const z = sample.z + sample.nz * offset;
          const y = Math.max(terrainHeight(x, z), sample.y - 0.45);
          reflectorBatch.addBox(0.13, 0.92, 0.13, x, y + 0.42, z, postColor, -sample.heading);
          reflectorBatch.addBox(
            0.18, 0.22, 0.05,
            x - sample.nx * side * 0.09, y + 0.78, z - sample.nz * side * 0.09,
            reflectorCount % 2 ? reflectorRed : reflectorWhite, -sample.heading
          );
          reflectorCount++;
        }
      }
      this.addSliceMesh(reflectorBatch.build(), this.propMaterial, { receiveShadow: true });
      this.sliceCounts.reflectorPosts = reflectorCount;

      const lampSpecs: InstanceSpec[] = [];
      const headSpecs: InstanceSpec[] = [];
      let lampSide = 1;
      for (let s = startF * TRACK_LENGTH + 26; s < endF * TRACK_LENGTH - 12; s += 57) {
        lampSide = -lampSide;
        const sample = sampleAtDistance(s);
        const offset = lampSide * 9.9;
        const x = sample.x + sample.nx * offset;
        const z = sample.z + sample.nz * offset;
        const y = Math.max(terrainHeight(x, z), sample.y - 0.4);
        const rot = -sample.heading + (lampSide > 0 ? Math.PI : 0);
        lampSpecs.push({ x, y, z, scale: 1, rot, chunk: chunkOfFraction(sample.s / TRACK_LENGTH) });
        headSpecs.push({
          x: x - sample.nx * lampSide * 1.5, y: y + 6.05, z: z - sample.nz * lampSide * 1.5,
          scale: 1, rot, chunk: chunkOfFraction(sample.s / TRACK_LENGTH)
        });
      }
      this.addSliceInstanced(lampGeo(), this.propMaterial, lampSpecs, { castShadow: false });
      this.addSliceInstanced(new THREE.BoxGeometry(0.58, 0.17, 0.36), this.lampHeadMaterial, headSpecs, {
        castShadow: false
      });
      this.sliceCounts.streetLights = lampSpecs.length;

      // Timber fence where the downhill side falls away.
      const fenceBatch = new GeoBatch();
      const wood = new THREE.Color(0.45, 0.36, 0.27);
      let fencePosts = 0;
      for (const side of [-1, 1]) {
        let prevTop: THREE.Vector3 | null = null;
        let prevMid: THREE.Vector3 | null = null;
        for (let s = startF * TRACK_LENGTH; s < endF * TRACK_LENGTH; s += 6) {
          const sample = sampleAtDistance(s);
          const offset = side * 12.8;
          const x = sample.x + sample.nx * offset;
          const z = sample.z + sample.nz * offset;
          const y = terrainHeight(x, z);
          if (y > sample.y - 2.6 || nearestTrackCoarse(x, z).distance < 10.5) {
            prevTop = null;
            prevMid = null;
            continue;
          }
          fenceBatch.addCylinderBetween(
            new THREE.Vector3(x, y - 0.15, z), new THREE.Vector3(x, y + 1.05, z),
            0.06, 0.05, wood, 5, true
          );
          const top = new THREE.Vector3(x, y + 0.97, z);
          const mid = new THREE.Vector3(x, y + 0.55, z);
          if (prevTop && prevMid) {
            fenceBatch.addCylinderBetween(prevTop, top, 0.04, 0.04, wood, 4, true);
            fenceBatch.addCylinderBetween(prevMid, mid, 0.035, 0.035, wood, 4, true);
          }
          prevTop = top;
          prevMid = mid;
          fencePosts++;
        }
      }
      if (fencePosts > 0) {
        this.addSliceMesh(fenceBatch.build(), this.propMaterial, { receiveShadow: true });
      }
      this.sliceCounts.fencePosts = fencePosts;

      // Cliff textured rocks, larger hero pieces near the hairpin.
      const cliffRockSpecs: InstanceSpec[] = [];
      for (let i = 0; i < 170; i++) {
        const s = startF * TRACK_LENGTH + rng() * HAIRPIN_SLICE.lengthMeters;
        const sample = sampleAtDistance(s);
        const side = rng() < 0.84 ? -1 : 1;
        const offset = side * (side < 0
          ? 13.5 + Math.pow(rng(), 1.3) * 14
          : 11 + Math.pow(rng(), 1.5) * 11);
        const x = sample.x + sample.nx * offset + (rng() - 0.5) * 2.5;
        const z = sample.z + sample.nz * offset + (rng() - 0.5) * 2.5;
        if (nearestTrackCoarse(x, z).distance < 8.8) continue;
        const y = terrainHeight(x, z);
        if (y < 0.5) continue;
        const hero = Math.abs(sample.s / TRACK_LENGTH - HAIRPIN_SLICE.centerFraction) < 0.035 && rng() < 0.38;
        const scale = hero ? 1.7 + rng() * 1.2 : 0.35 + Math.pow(rng(), 1.7) * 1.3;
        cliffRockSpecs.push({
          x, y: y - scale * 0.24, z, scale, scaleY: scale * (0.6 + rng() * 0.55),
          priority: hero ? 5 : 3,
          rot: rng() * Math.PI * 2, chunk: chunkOfFraction(sample.s / TRACK_LENGTH),
          color: new THREE.Color(0.74 + rng() * 0.24, 0.72 + rng() * 0.2, 0.68 + rng() * 0.18)
        });
      }
      this.addSliceInstanced(rockGeo(60660), this.cliffMaterial, cliffRockSpecs, {
        castShadow: true, quality: "veg"
      });
      this.sliceCounts.cliffRocks = cliffRockSpecs.length;
    }

    // Cliff face break-up on the cut side only. The terrain behind the
    // overlay still rises as one smooth slope, so real geometry has to
    // break it: rock fins protruding from the face in two rows, strata
    // slabs following contour benches, talus fans at the foot and shrub
    // pockets rooted on the ledges. The downhill side gets none of this
    // and stays open to the sea. Every list is quality gated with apex
    // priority, so Low keeps the pieces inside the chase frame.
    {
      const apexPriority = (fraction: number): number =>
        fraction > 0.566 && fraction < 0.650 ? 5 : 3;
      const finSpecs: InstanceSpec[] = [];
      const finRow = (offsetBase: number, offsetSpread: number, stepBase: number,
        scaleBase: number, scaleSpread: number, atToe = false): void => {
        for (let s = startF * TRACK_LENGTH + 5; s < endF * TRACK_LENGTH - 4;
          s += stepBase + rng() * stepBase * 0.7) {
          const sample = sampleAtDistance(s);
          const offset = atToe
            ? -(sample.corridorHalf + 1.55 + rng() * 1.3)
            : -(offsetBase + rng() * offsetSpread);
          const x = sample.x + sample.nx * offset + (rng() - 0.5) * 2;
          const z = sample.z + sample.nz * offset + (rng() - 0.5) * 2;
          if (nearestTrackCoarse(x, z).distance < 8.6) continue;
          const groundY = terrainHeight(x, z);
          if (groundY < 1 || groundY - sample.y > 25) continue;
          const y = atToe ? sample.y - 0.75 : groundY - 0.7;
          const scale = scaleBase + rng() * scaleSpread;
          finSpecs.push({
            x, y, z, scale, scaleY: scale * (atToe ? 1.15 + rng() * 0.45 : 0.92 + rng() * 0.55),
            rot: -sample.heading + (rng() - 0.5) * 0.38,
            chunk: chunkOfFraction(sample.s / TRACK_LENGTH),
            priority: apexPriority(sample.s / TRACK_LENGTH),
            color: new THREE.Color(
              0.86 + rng() * 0.26, 0.83 + rng() * 0.22, 0.78 + rng() * 0.18)
          });
        }
      };
      finRow(0, 0, 9.5, 0.82, 0.45, true);
      finRow(24.5, 7.0, 14, 1.30, 0.75);
      this.addSliceInstanced(rockFinGeo(60661), this.cliffMaterial, finSpecs, {
        castShadow: true, quality: "veg"
      });
      this.sliceCounts.cliffFins = finSpecs.length;

      const slabSpecs: InstanceSpec[] = [];
      const slabTints = [
        new THREE.Color(1.14, 1.07, 0.94),
        new THREE.Color(0.80, 0.76, 0.68),
        new THREE.Color(0.74, 0.84, 0.62),
        new THREE.Color(0.96, 0.90, 0.80)
      ];
      [23.5, 28.5, 34].forEach((offsetDist, rowIdx) => {
        for (let s = startF * TRACK_LENGTH + rowIdx * 3.1; s < endF * TRACK_LENGTH - 3;
          s += 7.4 + rng() * 3.0) {
          if (rng() < 0.24) continue;
          const sample = sampleAtDistance(s);
          const offset = -(offsetDist + (rng() - 0.5) * 1.6);
          const x = sample.x + sample.nx * offset;
          const z = sample.z + sample.nz * offset;
          if (nearestTrackCoarse(x, z).distance < 10.5) continue;
          const y = terrainHeight(x, z);
          if (y < 1 || y - sample.y > 27) continue;
          const scale = 0.82 + rng() * 0.48;
          slabSpecs.push({
            x, y: y + 0.02, z, scale, scaleY: 0.85 + rng() * 0.55,
            rot: -sample.heading + (rng() - 0.5) * 0.14,
            chunk: chunkOfFraction(sample.s / TRACK_LENGTH),
            priority: apexPriority(sample.s / TRACK_LENGTH),
            color: slabTints[Math.floor(rng() * slabTints.length)].clone()
              .multiplyScalar(0.88 + rng() * 0.22)
          });
        }
      });
      this.addSliceInstanced(strataSlabGeo(60662), this.cliffMaterial, slabSpecs, {
        castShadow: true, quality: "veg"
      });
      this.sliceCounts.strataSlabs = slabSpecs.length;

      const talusSpecs: InstanceSpec[] = [];
      for (let s = startF * TRACK_LENGTH + 3; s < endF * TRACK_LENGTH - 3;
        s += 6.5 + rng() * 5.5) {
        const sample = sampleAtDistance(s);
        const offset = -(sample.corridorHalf + 1.65 + rng() * 1.5);
        const x = sample.x + sample.nx * offset + (rng() - 0.5) * 1.6;
        const z = sample.z + sample.nz * offset + (rng() - 0.5) * 1.6;
        if (nearestTrackCoarse(x, z).distance < 8.4) continue;
        const y = sample.y - 0.30;
        const scale = 0.85 + rng() * 1.05;
        talusSpecs.push({
          x, y, z, scale, scaleY: 0.80 + rng() * 0.80,
          rot: rng() * Math.PI * 2,
          chunk: chunkOfFraction(sample.s / TRACK_LENGTH),
          priority: apexPriority(sample.s / TRACK_LENGTH),
          color: new THREE.Color(
            0.84 + rng() * 0.24, 0.81 + rng() * 0.20, 0.76 + rng() * 0.16)
        });
      }
      this.addSliceInstanced(talusConeGeo(60663), this.cliffMaterial, talusSpecs, {
        castShadow: false, quality: "veg"
      });
      this.sliceCounts.talusCones = talusSpecs.length;

      // Shrub and fern pockets rooted on the slab benches and at fin feet.
      const pocketSpecs: InstanceSpec[] = [];
      for (const ledgeFrac of [0.27, 0.57, 0.88, 1.04]) {
        for (let s = startF * TRACK_LENGTH + rng() * 6; s < endF * TRACK_LENGTH - 3;
          s += 7.5 + rng() * 5) {
          if (rng() < 0.22) continue;
          const sample = sampleAtDistance(s);
          const probeRel = terrainHeight(
            sample.x - sample.nx * 30, sample.z - sample.nz * 30
          ) - sample.y;
          const topRel = clamp((probeRel - 2.0) * 0.82, 0, 8.2) *
            smoothstep(2.2, 5.0, probeRel);
          if (topRel < 2.6) continue;
          const bench = ledgeFrac > 1;
          const offsetDist = sample.corridorHalf + 1.30 +
            (bench ? 4.6 + rng() * 3.4 : ledgeFrac * 2.05 + (rng() - 0.5) * 0.5);
          const offset = -offsetDist;
          const x = sample.x + sample.nx * offset + (rng() - 0.5) * 1.6;
          const z = sample.z + sample.nz * offset + (rng() - 0.5) * 1.6;
          if (nearestTrackCoarse(x, z).distance < 8.4) continue;
          const y = sample.y - 0.30 + topRel * Math.min(ledgeFrac, 1.03);
          const fern = rng() < 0.45;
          const scale = fern ? 0.85 + rng() * 0.65 : 0.70 + rng() * 0.85;
          pocketSpecs.push({
            x, y: y - 0.04, z, scale,
            scaleY: fern ? scale * 0.46 : scale * (0.58 + rng() * 0.24),
            rot: rng() * Math.PI * 2,
            chunk: chunkOfFraction(sample.s / TRACK_LENGTH),
            priority: apexPriority(sample.s / TRACK_LENGTH),
            color: new THREE.Color(
              0.84 + rng() * 0.28, 0.98 + rng() * 0.24, 0.66 + rng() * 0.20)
          });
        }
      }
      this.addSliceInstanced(shrubCardGeo(60664), this.shrubMaterial, pocketSpecs, {
        castShadow: false, quality: "veg"
      });
      this.sliceCounts.ledgePockets = pocketSpecs.length;

      // Right bank break-up through the apex and exit. The coast side
      // falls away, so there is no face to dress; instead talus fans
      // and small rock buttresses ground the guardrail line, strata
      // slabs follow the bank contour lower down, and shrub pockets
      // root between them. Everything sits on its terrain probe and
      // stays clear of the lighthouse spur and sight corridor.
      const bankTalus: InstanceSpec[] = [];
      const bankFins: InstanceSpec[] = [];
      const bankSlabs: InstanceSpec[] = [];
      const bankPockets: InstanceSpec[] = [];
      for (let s = 0.562 * TRACK_LENGTH; s < 0.678 * TRACK_LENGTH; s += 5.5 + rng() * 4.5) {
        const sample = sampleAtDistance(s);
        const fraction = sample.s / TRACK_LENGTH;
        const priority = apexPriority(fraction);
        const place = (
          list: InstanceSpec[], offsetDist: number, scale: number, scaleY: number,
          sink: number, rotMode: "heading" | "free"
        ): void => {
          const x = sample.x + sample.nx * offsetDist + (rng() - 0.5) * 1.8;
          const z = sample.z + sample.nz * offsetDist + (rng() - 0.5) * 1.8;
          if (nearestTrackCoarse(x, z).distance < 8.5) return;
          if (Math.hypot(x - LIGHTHOUSE_POS.x, z - LIGHTHOUSE_POS.z) < 21) return;
          const y = terrainHeight(x, z);
          if (Math.abs(y - sample.y) > 9) return;
          list.push({
            x, y: y - sink, z, scale, scaleY,
            rot: rotMode === "heading" ? -sample.heading + (rng() - 0.5) * 0.3 : rng() * Math.PI * 2,
            chunk: chunkOfFraction(fraction), priority,
            color: new THREE.Color(
              0.82 + rng() * 0.24, 0.80 + rng() * 0.20, 0.74 + rng() * 0.16)
          });
        };
        place(bankTalus, sample.corridorHalf + 2.4 + rng() * 1.6,
          0.75 + rng() * 0.9, 0.65 + rng() * 0.6, 0.22, "free");
        if (rng() < 0.62) {
          place(bankFins, sample.corridorHalf + 3.4 + rng() * 2.4,
            0.55 + rng() * 0.5, 0.75 + rng() * 0.55, 0.55, "heading");
        }
        if (rng() < 0.8) {
          place(bankSlabs, 15.5 + rng() * 7,
            0.8 + rng() * 0.5, 0.8 + rng() * 0.5, 0.10, "heading");
        }
        if (rng() < 0.85) {
          const fern = rng() < 0.5;
          const scale = fern ? 0.85 + rng() * 0.6 : 0.7 + rng() * 0.8;
          const pocketOffset = 11 + rng() * 8;
          const x = sample.x + sample.nx * pocketOffset + (rng() - 0.5) * 2;
          const z = sample.z + sample.nz * pocketOffset + (rng() - 0.5) * 2;
          if (nearestTrackCoarse(x, z).distance > 8.5 &&
            Math.hypot(x - LIGHTHOUSE_POS.x, z - LIGHTHOUSE_POS.z) > 20) {
            bankPockets.push({
              x, y: terrainHeight(x, z) - 0.05, z, scale,
              scaleY: fern ? scale * 0.46 : scale * (0.58 + rng() * 0.24),
              rot: rng() * Math.PI * 2, chunk: chunkOfFraction(fraction), priority,
              color: new THREE.Color(
                0.82 + rng() * 0.26, 0.96 + rng() * 0.22, 0.64 + rng() * 0.18)
            });
          }
        }
      }
      this.addSliceInstanced(talusConeGeo(60665), this.cliffMaterial, bankTalus, {
        castShadow: false, quality: "veg"
      });
      this.addSliceInstanced(rockFinGeo(60666), this.cliffMaterial, bankFins, {
        castShadow: true, quality: "veg"
      });
      this.addSliceInstanced(strataSlabGeo(60667), this.cliffMaterial, bankSlabs, {
        castShadow: true, quality: "veg"
      });
      this.addSliceInstanced(shrubCardGeo(60668), this.shrubMaterial, bankPockets, {
        castShadow: false, quality: "veg"
      });
      this.sliceCounts.rightBankTalus = bankTalus.length;
      this.sliceCounts.rightBankFins = bankFins.length;
      this.sliceCounts.rightBankSlabs = bankSlabs.length;
      this.sliceCounts.rightBankPockets = bankPockets.length;
    }

    // Lighthouse path from the road edge, stepping stones and bollard
    // lights, so the spur reads as a kept place rather than a prop island.
    {
      const sample = sampleAtFraction(HAIRPIN_SLICE.centerFraction);
      const startX = sample.x + sample.nx * lighthouseSide * 7.6;
      const startZ = sample.z + sample.nz * lighthouseSide * 7.6;
      const endX = LIGHTHOUSE_POS.x - sample.nx * lighthouseSide * 4.5;
      const endZ = LIGHTHOUSE_POS.z - sample.nz * lighthouseSide * 4.5;
      const positions: number[] = [];
      const uvs: number[] = [];
      const colors: number[] = [];
      const indices: number[] = [];
      const steps = 16;
      const stoneSpecs: InstanceSpec[] = [];
      const bollardBatch = new GeoBatch();
      const bollardHeadBatch = new GeoBatch();
      for (let i = 0; i <= steps; i++) {
        const t = i / steps;
        const bend = Math.sin(t * Math.PI) * 3.2;
        const cx = lerp(startX, endX, t) + sample.tx * bend;
        const cz = lerp(startZ, endZ, t) + sample.tz * bend;
        const dx = endX - startX;
        const dz = endZ - startZ;
        const len = Math.max(1, Math.hypot(dx, dz));
        const px = -dz / len;
        const pz = dx / len;
        for (const side of [-1, 1]) {
          const x = cx + px * side * 0.95;
          const z = cz + pz * side * 0.95;
          positions.push(x, terrainHeight(x, z) + 0.10, z);
          uvs.push(t * 14, side * 0.5 + 0.5);
          const shade = 0.92 + valueNoise2(x * 0.2, z * 0.2) * 0.16;
          colors.push(1.12 * shade, 0.98 * shade, 0.76 * shade);
        }
        if (i < steps) {
          const a = i * 2;
          indices.push(a, a + 1, a + 2, a + 1, a + 3, a + 2);
        }
        if (i % 2 === 0 && i > 0 && i < steps) {
          stoneSpecs.push({
            x: cx + (rng() - 0.5) * 0.7,
            y: terrainHeight(cx, cz) + 0.06,
            z: cz + (rng() - 0.5) * 0.7,
            scale: 0.55 + rng() * 0.4, scaleY: 0.22,
            rot: rng() * Math.PI, chunk: chunkOfFraction(HAIRPIN_SLICE.centerFraction)
          });
        }
        if (i % 4 === 2) {
          const bx = cx + px * 1.35;
          const bz = cz + pz * 1.35;
          const by = terrainHeight(bx, bz);
          bollardBatch.addBox(0.20, 0.85, 0.20, bx, by + 0.42, bz, new THREE.Color(0.24, 0.27, 0.28));
          bollardHeadBatch.addBox(0.24, 0.16, 0.24, bx, by + 0.92, bz, white);
        }
      }
      const pathGeo = new THREE.BufferGeometry();
      pathGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(positions), 3));
      pathGeo.setAttribute("uv", new THREE.BufferAttribute(new Float32Array(uvs), 2));
      pathGeo.setAttribute("color", new THREE.BufferAttribute(new Float32Array(colors), 3));
      pathGeo.setIndex(indices);
      pathGeo.computeVertexNormals();
      this.addSliceMesh(pathGeo, this.sliceGroundMaterial, { receiveShadow: true });
      this.addSliceInstanced(rockGeo(70770), this.cliffMaterial, stoneSpecs, { castShadow: false });
      this.addSliceMesh(bollardBatch.build(), this.propMaterial, { receiveShadow: true });
      this.addSliceMesh(bollardHeadBatch.build(), this.lampHeadMaterial, { receiveShadow: false });
    }

    // Layby with crates, barrels, cones and the authored sign board. The
    // sign atlas maps whole to the board face; readable chevron and hairpin
    // boards from the canvas atlas stand at the corner entries.
    {
      const sample = sampleAtFraction(0.657);
      const outside = sample.curvature > 0 ? -1 : 1;
      const offset = outside * (sample.corridorHalf + 6.4);
      const cx = sample.x + sample.nx * offset;
      const cz = sample.z + sample.nz * offset;
      const cy = Math.max(terrainHeight(cx, cz), sample.y - 0.7);
      const padBatch = new GeoBatch();
      padBatch.add(
        discGeo(5.2, 80880, 0.18),
        composeMatrix(cx, cy + 0.07, cz, rng() * Math.PI, 1.25, 1, 0, 0),
        new THREE.Color(1.10, 0.96, 0.74)
      );
      this.addSliceMesh(padBatch.build(), this.sliceGroundMaterial, { receiveShadow: true });

      const chunk = this.chunks[chunkOfFraction(0.657)];
      const crateTint = new THREE.Color(0.95, 0.92, 0.86);
      chunk.atlasBatch.addAtlasBox(
        1.35, 1.3, 1.35, cx - 1.8, cy + 0.72, cz + 0.6,
        this.textures.cells.crate, this.textures.cells.crate, crateTint, 0.4
      );
      chunk.atlasBatch.addAtlasBox(
        1.2, 1.15, 1.2, cx - 1.7, cy + 1.95, cz + 0.55,
        this.textures.cells.crate, this.textures.cells.crate, crateTint, 0.9
      );
      chunk.atlasBatch.addAtlasBox(
        1.35, 1.3, 1.35, cx - 0.2, cy + 0.72, cz + 1.5,
        this.textures.cells.crate, this.textures.cells.crate, crateTint, -0.2
      );
      const barrelColors = [0x2f6f7e, 0xa34a3c, 0x4d6b8a, 0x6d7f4d, 0x8a6a3e]
        .map((c) => new THREE.Color(c));
      barrelColors.forEach((color, i) => {
        chunk.propBatch.add(
          barrelGeo(),
          composeMatrix(cx + 1.6 + (i % 3) * 0.85, cy + 0.05, cz - 1.2 + Math.floor(i / 3) * 0.9, rng() * Math.PI),
          color
        );
      });
      for (let i = 0; i < 3; i++) {
        chunk.propBatch.add(
          coneGeo(),
          composeMatrix(cx - sample.nx * outside * 3.6 + sample.tx * (i - 1) * 2.4,
            cy + 0.05,
            cz - sample.nz * outside * 3.6 + sample.tz * (i - 1) * 2.4,
            rng() * Math.PI),
          white
        );
      }
      // Sign board on two posts facing approaching traffic, back board too.
      const signX = cx - sample.tx * 3.4 - sample.nx * outside * 1.8;
      const signZ = cz - sample.tz * 3.4 - sample.nz * outside * 1.8;
      const signY = Math.max(terrainHeight(signX, signZ), sample.y - 0.6);
      const rotY = Math.atan2(-sample.tx, -sample.tz);
      const postBatch = new GeoBatch();
      for (const spread of [-0.95, 0.95]) {
        const px = signX + sample.nx * spread;
        const pz = signZ + sample.nz * spread;
        postBatch.addCylinderBetween(
          new THREE.Vector3(px, signY - 0.3, pz),
          new THREE.Vector3(px, signY + 2.0, pz),
          0.07, 0.06, new THREE.Color(0.30, 0.32, 0.33), 6
        );
      }
      postBatch.addBox(0.14, 0.14, 2.7, signX, signY + 1.94, signZ, new THREE.Color(0.30, 0.32, 0.33), -sample.heading);
      this.addSliceMesh(postBatch.build(), this.propMaterial, { castShadow: true, receiveShadow: true });
      for (const flip of [0, Math.PI]) {
        const boardGeo = new THREE.PlaneGeometry(2.6, 1.6);
        const cell = flip === 0 ? SIGN_CELLS.lighthouse : SIGN_CELLS.chevron;
        const boardUv = boardGeo.attributes.uv as THREE.BufferAttribute;
        for (let vIdx = 0; vIdx < boardUv.count; vIdx++) {
          boardUv.setXY(
            vIdx,
            cell.u0 + boardUv.getX(vIdx) * (cell.u1 - cell.u0),
            cell.v0 + boardUv.getY(vIdx) * (cell.v1 - cell.v0)
          );
        }
        const board = new THREE.Mesh(boardGeo, this.signMaterial);
        board.position.set(
          signX - sample.tx * Math.cos(flip) * 0.06,
          signY + 1.22,
          signZ - sample.tz * Math.cos(flip) * 0.06
        );
        board.rotation.y = rotY + flip;
        board.castShadow = true;
        board.receiveShadow = true;
        this.sliceGroup.add(board);
        this.sliceMeshes.push(board);
      }
      // Contact shade under the layby furniture.
      const contactBatch = new GeoBatch();
      contactBatch.add(discGeo(3.4, 90990, 0.25), composeMatrix(cx, cy + 0.10, cz, 0.4), white);
      this.addSliceMesh(contactBatch.build(), this.contactMaterial, {
        receiveShadow: false, renderOrder: 2
      });
    }

    // Authored sign atlas boards, merged into one draw with their posts.
    // Hairpin 300 stands at the slice start, exactly 300 m before the
    // apex center. KM boards stand at their true stations. Chevron boards
    // face approaching traffic outside the apex, with a mirrored back
    // board so the return lap reads correctly too.
    {
      const boardBatch = new GeoBatch();
      const postBatch = new GeoBatch();
      const postColor = new THREE.Color(0.30, 0.32, 0.33);
      let signCount = 0;
      const atlasSign = (
        fraction: number, side: number, offsetDist: number,
        w: number, h: number, cell: string, backCell?: string
      ): void => {
        const sample = sampleAtFraction(fraction);
        const offset = side * offsetDist;
        const x = sample.x + sample.nx * offset;
        const z = sample.z + sample.nz * offset;
        const y = Math.max(terrainHeight(x, z), heightOnTrack(sample, clamp(offset, -8, 8)) - 0.35);
        const boardY = y + 0.82 + h / 2;
        const rotY = Math.atan2(-sample.tx, -sample.tz);
        const front = new THREE.PlaneGeometry(w, h);
        boardBatch.add(
          front,
          composeMatrix(x + sample.tx * 0.05, boardY, z + sample.tz * 0.05, rotY),
          white, SIGN_CELLS[cell]
        );
        const back = new THREE.PlaneGeometry(w, h);
        boardBatch.add(
          back,
          composeMatrix(x - sample.tx * 0.05, boardY, z - sample.tz * 0.05, rotY + Math.PI),
          white, SIGN_CELLS[backCell ?? cell]
        );
        postBatch.addBox(0.07, h + 0.16, w + 0.16, x, boardY, z, postColor, -sample.heading);
        for (const spread of [-w * 0.34, w * 0.34]) {
          const px = x + sample.nx * spread;
          const pz = z + sample.nz * spread;
          postBatch.addCylinderBetween(
            new THREE.Vector3(px, Math.min(y, terrainHeight(px, pz)) - 0.3, pz),
            new THREE.Vector3(px, boardY - h * 0.30, pz),
            0.07, 0.06, postColor, 6
          );
        }
        signCount++;
      };
      atlasSign(HAIRPIN_SLICE.startFraction + 0.004, lighthouseSide, 12.4, 1.7, 2.1, "hairpin300", "placeArrow");
      atlasSign(0.565, -lighthouseSide, 11.6, 1.45, 2.25, "slow40", "hairpin");
      atlasSign(0.578, lighthouseSide, 12.6, 1.8, 2.2, "hairpin", "chevron");
      for (const fraction of [0.590, 0.606, 0.622]) {
        const sample = sampleAtFraction(fraction);
        const outside = sample.curvature > 0 ? -1 : 1;
        atlasSign(fraction, outside, sample.corridorHalf + 5.4, 2.0, 1.25, "chevron");
      }
      atlasSign(1000 / TRACK_LENGTH, -1, 10.6, 1.25, 2.2, "km1", "placeArrow");
      atlasSign(2000 / TRACK_LENGTH, -1, 10.6, 1.25, 2.2, "km2", "placeArrow");
      atlasSign(0.688, lighthouseSide, 12.2, 2.5, 1.85, "lighthouse", "place");
      this.addSliceMesh(boardBatch.build(), this.signMaterial, { castShadow: true, receiveShadow: true });
      this.addSliceMesh(postBatch.build(), this.propMaterial, { castShadow: true, receiveShadow: true });
      this.sliceCounts.signBoards = signCount;
    }
    this.sliceCounts.sliceMeshes = this.sliceMeshes.length;
  }

  // Keeper cottage with authored facade and roof textures, porch, lit
  // windows and grounded furniture. Called from the lighthouse build.
  private buildKeeperCottage(chunk: Chunk, x: number, z: number, rotY: number): void {
    const y = terrainHeight(x, z);
    const w = 10.5;
    const d = 8;
    const h = 4.8;
    const cos = Math.cos(rotY);
    const sin = Math.sin(rotY);
    const local = (lx: number, lz: number): [number, number] => [
      x + lx * cos + lz * sin,
      z - lx * sin + lz * cos
    ];
    // Stone foundation and contact shade skirt.
    chunk.propBatch.addBox(w + 0.9, 2.8, d + 0.9, x, y - 1.0, z, new THREE.Color(0x6b6259), rotY);
    chunk.propBatch.addBox(w + 3.2, 0.10, d + 3.2, x, y + 0.05, z, new THREE.Color(0x46523c), rotY);
    // Facade walls. Box UVs run 0 to 1 per face, matching a whole facade
    // texture with its own windows and door.
    const wallGeo = new THREE.BoxGeometry(w, h, d);
    const wallColors = new Float32Array((wallGeo.attributes.position as THREE.BufferAttribute).count * 3);
    wallColors.fill(1);
    wallGeo.setAttribute("color", new THREE.BufferAttribute(wallColors, 3));
    // Facade texture on front and back only. Sides are plain plaster so
    // the door and windows do not repeat around the building.
    const plasterMaterial = new THREE.MeshStandardMaterial({
      color: 0xe2d6bc, vertexColors: true, roughness: 0.92, metalness: 0, envMapIntensity: 0.3
    });
    const walls = new THREE.Mesh(wallGeo, [
      plasterMaterial, plasterMaterial, plasterMaterial, plasterMaterial,
      this.facadeMaterial, this.facadeMaterial
    ]);
    walls.position.set(x, y + h / 2 + 0.35, z);
    walls.rotation.y = rotY;
    walls.castShadow = true;
    walls.receiveShadow = true;
    this.sliceGroup.add(walls);
    this.sliceMeshes.push(walls);
    // Roof with overhang, ridge along local X.
    const roofGeo = prismGeo(w + 1.7, 2.7, d + 1.8);
    const roofColors = new Float32Array((roofGeo.attributes.position as THREE.BufferAttribute).count * 3);
    roofColors.fill(1);
    roofGeo.setAttribute("color", new THREE.BufferAttribute(roofColors, 3));
    const roof = new THREE.Mesh(roofGeo, this.roofMaterial);
    roof.position.set(x, y + h + 0.35, z);
    roof.rotation.y = rotY;
    roof.castShadow = true;
    roof.receiveShadow = true;
    this.sliceGroup.add(roof);
    this.sliceMeshes.push(roof);
    // Porch on the road facing side: slab, posts, sloped roof, step.
    const [poX, poZ] = local(0, d / 2 + 1.25);
    chunk.propBatch.addBox(w * 0.66, 0.24, 2.7, poX, y + 0.32, poZ, new THREE.Color(0x8f8b80), rotY);
    const [prX, prZ] = local(0, d / 2 + 1.35);
    const porchRoofGeo = new THREE.BoxGeometry(w * 0.70, 0.16, 3.0);
    const porchColors = new Float32Array((porchRoofGeo.attributes.position as THREE.BufferAttribute).count * 3);
    porchColors.fill(0.94);
    porchRoofGeo.setAttribute("color", new THREE.BufferAttribute(porchColors, 3));
    const porchRoof = new THREE.Mesh(porchRoofGeo, this.roofMaterial);
    porchRoof.position.set(prX, y + 3.15, prZ);
    porchRoof.rotation.set(0.16, rotY, 0, "YXZ");
    porchRoof.castShadow = true;
    porchRoof.receiveShadow = true;
    this.sliceGroup.add(porchRoof);
    this.sliceMeshes.push(porchRoof);
    for (const lx of [-w * 0.30, 0, w * 0.30]) {
      const [px, pz] = local(lx, d / 2 + 2.45);
      chunk.propBatch.addCylinderBetween(
        new THREE.Vector3(px, y + 0.3, pz),
        new THREE.Vector3(px, y + 3.0, pz),
        0.10, 0.09, new THREE.Color(0x6d543a), 6
      );
    }
    const [stX, stZ] = local(0, d / 2 + 2.9);
    chunk.propBatch.addBox(2.2, 0.22, 0.9, stX, y + 0.16, stZ, new THREE.Color(0x9a968a), rotY);
    // Chimney with cap, lit window boxes proud of the facade, door lantern.
    const [chX, chZ] = local(w * 0.30, 0);
    chunk.propBatch.addBox(0.9, 2.6, 0.9, chX, y + h + 1.9, chZ, new THREE.Color(0x8a5a48), rotY);
    chunk.propBatch.addBox(1.15, 0.22, 1.15, chX, y + h + 3.25, chZ, new THREE.Color(0x5d5148), rotY);
    // The facade texture carries its own windows, door and lantern. One
    // real lantern box beside the painted door sells the late light.
    const glowBatch = new GeoBatch();
    const [laX, laZ] = local(1.95, d / 2 + 0.35);
    glowBatch.addBox(0.22, 0.30, 0.22, laX, y + 2.75, laZ, new THREE.Color(1, 0.80, 0.45), rotY);
    const glowMaterial = new THREE.MeshBasicMaterial({ vertexColors: true });
    this.addSliceMesh(glowBatch.build(), glowMaterial, { receiveShadow: false });
    // Firewood stack, crates and barrels beside the cottage.
    const [fwX, fwZ] = local(-w / 2 - 1.1, 0.5);
    for (let row = 0; row < 3; row++) {
      for (let i = 0; i < 5 - row; i++) {
        const [lx2, lz2] = local(-w / 2 - 1.1, -1.2 + i * 0.62 + row * 0.3);
        chunk.propBatch.addCylinderBetween(
          new THREE.Vector3(lx2 - cos * 0.75, y + 0.32 + row * 0.52, lz2 + sin * 0.75),
          new THREE.Vector3(lx2 + cos * 0.75, y + 0.32 + row * 0.52, lz2 - sin * 0.75),
          0.24, 0.24, new THREE.Color(0x7d5c3e), 7
        );
      }
    }
    void fwX;
    void fwZ;
    const [crX, crZ] = local(w / 2 + 1.3, d / 2 - 0.8);
    chunk.atlasBatch.addAtlasBox(
      1.3, 1.25, 1.3, crX, y + 0.68, crZ,
      this.textures.cells.crate, this.textures.cells.crate,
      new THREE.Color(0.95, 0.92, 0.86), rotY + 0.4
    );
    const [baX, baZ] = local(w / 2 + 1.25, d / 2 - 2.4);
    chunk.propBatch.add(barrelGeo(), composeMatrix(baX, y + 0.05, baZ, 0.7), new THREE.Color(0x2f6f7e));
    const [ba2X, ba2Z] = local(w / 2 + 2.15, d / 2 - 1.8);
    chunk.propBatch.add(barrelGeo(), composeMatrix(ba2X, y + 0.05, ba2Z, 1.9), new THREE.Color(0xa34a3c));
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
    const forest = new THREE.Color(0x4a6b4c);
    const rock = new THREE.Color(0x6d6558);
    const ash = new THREE.Color(0x55504c);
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
        // Forest climbs higher than the old rock band, broken by gully
        // patch noise so the cone never reads as a smooth pale dome
        // behind the hairpin approach. Rock and ash keep the summit.
        const gullyPatch = fbm2(px * 0.012 + seed * 3, pz * 0.012 - seed, 3);
        if (t > 0.93) color.copy(craterColor);
        else if (t > 0.78) color.copy(ash).lerp(rock, (0.93 - t) / 0.15);
        else if (t > 0.52) {
          color.copy(forest).lerp(rock, clamp((t - 0.52) / 0.26, 0, 1) * (0.35 + gullyPatch * 0.6));
        } else {
          color.copy(forest).lerp(rock, clamp((gullyPatch - 0.62) * 1.6, 0, 0.45));
        }
        const shade = 0.78 + fbm2(px * 0.01 + seed, pz * 0.01, 2) * 0.40;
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
    const low = new THREE.Color(0x3f6248);
    const high = new THREE.Color(0x6d8a72);
    const ridgeRock = new THREE.Color(0x6a6257);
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
        // Grove patching along the range: dark forest bands, olive
        // shoulders and rock flecks near the crest, at a wavelength
        // that survives fog instead of smoothing into one pale wall.
        const grove = fbm2(t * 26 + seed * 5, r * 1.7 - seed, 3);
        color.copy(low).lerp(high, clamp(y / peakHeight, 0, 1) * 0.8 + grove * 0.35);
        if (grove > 0.66) color.lerp(ridgeRock, (grove - 0.66) * 1.1);
        color.multiplyScalar(rowsDef[r].shade * (0.82 + grove * 0.34));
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
      color: 0x68876f, roughness: 1, metalness: 0, flatShading: true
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
    const cloudColor = new THREE.Color(0xf4f8fc);
    for (let i = 0; i < 11; i++) {
      const cx = -950 + rng() * 1900;
      const cy = 300 + rng() * 130;
      const cz = -780 + rng() * 1250;
      const puffs = 3 + Math.floor(rng() * 3);
      for (let j = 0; j < puffs; j++) {
        const puff = displacedBlob(17 + rng() * 22, 0, i * 10 + j, 0.30, 0.22);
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
        vertexColors: true, transparent: true, opacity: 0.15, depthWrite: false, fog: false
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
    // Slice overlay inventory. Instanced slice meshes count every instance;
    // slice planting lives in the chunk lists above and is counted in
    // sliceCounts instead.
    let sliceTris = 0;
    let sliceCasters = 0;
    for (const mesh of this.sliceMeshes) {
      const tris = geometryTris(mesh.geometry);
      sliceTris += mesh instanceof THREE.InstancedMesh ? tris * mesh.count : tris;
      if (mesh.castShadow) sliceCasters++;
    }
    // Per quality visible estimates. Inventory based upper bounds: chunk
    // near, far and props visibility follows the same radii update uses,
    // vegetation and grass triangles scale with the profile, global
    // geometry counts in full even though frustum culling drops much of
    // it per frame. Renderer info remains the live truth.
    const qualityEstimate = (
      vegetationScale: number,
      grassScale: number,
      drawDistance: number,
      shadowDistance: number
    ): { triangles: number; draws: number; shadowDraws: number } => {
      const nearRadius = clamp(drawDistance * 0.72, 178, 400);
      const farRadius = drawDistance + 70;
      const propsRadius = drawDistance + 85;
      const grassRadius = Math.min(320, drawDistance * 0.48);
      let worst = { triangles: 0, draws: 0, shadowDraws: 0 };
      for (const focusChunk of this.chunks) {
        let triangles = globalTris;
        let draws = 0;
        let shadowDraws = 0;
        for (const chunk of this.chunks) {
          const dist = chunk.center.distanceTo(focusChunk.center);
          if (dist < propsRadius) {
            triangles += chunk.propTris;
            draws += chunk.props.children.length;
          }
          if (dist < nearRadius) {
            const grassShare = dist < grassRadius ? 1 : 0.55;
            triangles += chunk.nearTris * (vegetationScale * 0.72 + grassScale * grassShare * 0.28);
            draws += chunk.near.children.length;
          } else if (dist < farRadius) {
            triangles += chunk.farTris * vegetationScale;
            draws += chunk.far.children.length;
          }
          if (dist < shadowDistance * 2.6) shadowDraws += chunk.casters.length;
        }
        if (triangles > worst.triangles) worst = { triangles, draws, shadowDraws };
      }
      return {
        triangles: Math.round(worst.triangles),
        draws: worst.draws,
        shadowDraws: worst.shadowDraws
      };
    };
    const hairpinChunk = this.chunks[chunkOfFraction(HAIRPIN_SLICE.centerFraction)];
    void hairpinChunk;
    this.group.userData.worldStats = {
      meshCount,
      casterCount,
      globalTriangles: Math.round(globalTris),
      totalChunkTriangles: Math.round(
        this.chunks.reduce((sum, c) => sum + c.nearTris + c.farTris + c.propTris, 0)
      ),
      slice: {
        ...HAIRPIN_SLICE,
        overlayTriangles: Math.round(sliceTris),
        overlayDraws: this.sliceMeshes.length,
        overlayShadowCasters: sliceCasters,
        counts: { ...this.sliceCounts }
      },
      qualityEstimates: {
        low: qualityEstimate(0.24, 0.14, 235, 72),
        medium: qualityEstimate(0.62, 0.50, 360, 105),
        high: qualityEstimate(1, 1, 520, 145)
      },
      visibleTriangleEstimateHigh: qualityEstimate(1, 1, 520, 145).triangles,
      chunkNearTriangles: this.chunks.map((c) => Math.round(c.nearTris)),
      chunkFarTriangles: this.chunks.map((c) => Math.round(c.farTris)),
      chunkPropTriangles: this.chunks.map((c) => Math.round(c.propTris)),
      chunkDraws: this.chunks.map((c) => ({
        near: c.near.children.length,
        far: c.far.children.length,
        props: c.props.children.length,
        casters: c.casters.length
      }))
    };
  }

  /** Inventory stats for the coordinator overlay. Live frame cost still
   *  comes from renderer.info; these are per quality upper bounds. */
  get stats(): Record<string, unknown> {
    return this.group.userData.worldStats as Record<string, unknown>;
  }

  setQuality(profile: QualityProfile): void {
    const quality = profile as WorldQuality;
    this.qualityName = quality.name;
    const fallbackDraw = quality.name === "low" ? 235 : quality.name === "medium" ? 360 : 520;
    const drawCap = quality.name === "low" ? 235 : quality.name === "medium" ? 360 : 520;
    this.drawDistance = Math.min(quality.drawDistance ?? fallbackDraw, drawCap);
    // Chunk centers sit up to ~90 m from their farthest instances, so the
    // far and props radii add that margin on top of the draw distance.
    // Near vegetation swaps to far canopy well inside it; on Low the
    // swap comes earlier and priority ordering keeps the apex planted.
    this.nearRadius = clamp(this.drawDistance * 0.72, 178, 400);
    this.farRadius = this.drawDistance + 70;
    this.propsRadius = this.drawDistance + 85;
    this.grassRadius = Math.min(320, this.drawDistance * 0.48);
    const shadowCap = quality.name === "low" ? 72 : quality.name === "medium" ? 105 : 145;
    this.shadowDistance = Math.min(quality.shadowDistance, shadowCap);
    if (this.sun.shadow.mapSize.x !== quality.shadowMap) {
      this.sun.shadow.mapSize.set(quality.shadowMap, quality.shadowMap);
      if (this.sun.shadow.map) {
        this.sun.shadow.map.dispose();
        this.sun.shadow.map = null;
      }
    }
    const half = this.shadowDistance * 0.62;
    const camera = this.sun.shadow.camera;
    camera.left = -half;
    camera.right = half;
    camera.top = half;
    camera.bottom = -half;
    camera.updateProjectionMatrix();
    for (const texture of [...this.textures.all, ...this.sliceTextures.all]) {
      if (texture.anisotropy !== quality.anisotropy) {
        texture.anisotropy = quality.anisotropy;
        texture.needsUpdate = true;
      }
    }
    // Alpha to coverage smooths cutout edges on Medium and High where MSAA
    // is affordable. Low keeps plain alpha test and shorter draw distance,
    // shadow and grass scales from the profile.
    const alphaToCoverage = quality.name !== "low";
    for (const material of this.alphaMaterials) {
      if (material.alphaToCoverage !== alphaToCoverage) {
        material.alphaToCoverage = alphaToCoverage;
        material.needsUpdate = true;
      }
    }
    const vegCap = quality.name === "low" ? 0.24 : quality.name === "medium" ? 0.62 : 1;
    const grassCap = quality.name === "low" ? 0.14 : quality.name === "medium" ? 0.50 : 1;
    const vegetationScale = Math.min(quality.vegetationScale, vegCap);
    const grassScale = Math.min(quality.grassScale ?? quality.vegetationScale, grassCap);
    for (const entry of this.qualityMeshes) {
      const scale = entry.kind === "grass" ? grassScale : vegetationScale;
      entry.mesh.count = Math.max(1, Math.floor(entry.full * clamp(scale, 0.05, 1)));
    }
    // Slice instanced casters (tire wall, blocks, fins, slabs, rocks)
    // stop casting on Low; merged prop casters and sign boards keep
    // grounding shadows. Chunk instanced casters gate in update.
    for (const mesh of this.sliceMeshes) {
      const base = mesh.userData.baseCastShadow as boolean | undefined;
      if (base === undefined) continue;
      mesh.castShadow = base && !(quality.name === "low" && mesh instanceof THREE.InstancedMesh);
    }
    const reflectionTier = quality.reflectionTier ?? (quality.name === "low" ? 0 : quality.name === "medium" ? 1 : 2);
    this.seaUniforms.uDetail.value = reflectionTier;
    this.puddleMaterial.envMapIntensity = 0.45 + reflectionTier * 0.45;
    this.puddleMaterial.opacity = reflectionTier === 0 ? 0.30 : 0.42;
    this.sliceAsphaltMaterial.envMapIntensity = 0.14 + reflectionTier * 0.12;
    this.cliffMaterial.envMapIntensity = 0.34 + reflectionTier * 0.08;
    this.facadeMaterial.envMapIntensity = 0.25 + reflectionTier * 0.08;
    this.roofMaterial.envMapIntensity = 0.3 + reflectionTier * 0.1;
    this.fog.near = this.drawDistance * 0.58;
    this.fog.far = clamp(this.drawDistance * 2.45, 760, 1350);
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
    const casterSq = (this.shadowDistance * 2.2) ** 2;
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
        if (caster instanceof THREE.Mesh) {
          // On Low, instanced vegetation and rock casters are the shadow
          // pass budget. Baked canopy shade and merged prop shadows keep
          // the road grounded without them.
          caster.castShadow = castersOn &&
            !(this.qualityName === "low" && caster instanceof THREE.InstancedMesh);
        }
      }
    }
    // Slice overlay only draws near the sector. Individual meshes still
    // frustum cull inside it, this just drops the whole group at spawn.
    const sliceDx = hairpinSample.x - focus.x;
    const sliceDz = hairpinSample.z - focus.z;
    const sliceRange = this.drawDistance + 330;
    this.sliceGroup.visible = sliceDx * sliceDx + sliceDz * sliceDz < sliceRange * sliceRange;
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
