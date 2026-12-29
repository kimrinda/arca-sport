import * as THREE from "three";
import {
  ROAD_HALF_WIDTH,
  TRACK_LENGTH,
  TRACK_SAMPLES,
  heightOnTrack,
  sampleAtDistance,
  type TrackSample
} from "../sim/track.js";
import { sampleRoadHeight, applyTerrainTrench } from "../sim/surfaceHeight.js";
import type { QualityProfile } from "../sim/quality.js";
import {
  ENV_SUN_DIRECTION,
  buildEnvironmentTexture,
  buildWorldTextures,
  loadSliceTextures,
  compressedTexturePlaceholder,
  loadCompressedTextureInto,
  applyGroundBlend,
  type AtlasRect,
  type SliceTextures,
  type SurfaceSet,
  type WorldTextures
} from "./textures.js";
import {
  disposeAuthoredGroup,
  instantiateAuthoredModelAsync,
  instantiateAuthoredSuperCellAsync,
  loadAuthoredModel,
  setAuthoredAlphaToCoverage,
  setAuthoredAnisotropy,
  updateAuthoredWind,
  type AuthoredPlacement
} from "./authoredAssets.js";
import { buildGateTerrainOverlay } from "./gateTerrain.js";
import { startupScheduler } from "./startupScheduler.js";
import {
  buildBrutalRoadside,
  GUARDRAIL_CONTINUOUS_RANGES
} from "./brutalRoadside.js";
import { buildBrutalVegetation } from "./brutalVegetation.js";
import {
  WindField, applyWindSway, applyCloudShadow, createAmbientWindLife,
  WIND_GUST_GLSL, WIND_CLOUD_SHADOW_GLSL, type AmbientWindLife
} from "./windField.js";
import {
  createBranchVegetation,
  type BranchVegetationGroup
} from "./branchVegetation.js";
import { createRoadRelief, inRoadReliefCorridor, type RoadRelief } from "./roadRelief.js";
import { buildJapanWorld, type JapanWorldHandle } from "./japanWorld.js";
import { registerWorldColliders } from "../sim/worldColliders.js";
import type { ColliderInput } from "../sim/collision.js";
import {
  GeoBatch,
  conformRoadDecalGeo,
  roadFrameMatrix,
  segmentedRoadQuadGeo,
  barrelGeo,
  basaltClusterGeo,
  broadleafCanopyGeo,
  broadleafTrunkGeo,
  clamp,
  composeMatrix,
  coneGeo,
  discGeo,
  puddleGeo,
  displacedBlob,
  farImpostorGeo,
  fbm2,
  flowerGeo,
  grassCardGeo,
  hullGeo,
  lampGeo,
  lerp,
  mulberry,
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

// Hakone Valley world rendering. The circuit runs village straight,
// river bridge, cedar and cypress touge, torii crest hairpin with a
// cliff and ravine drop, then the rocky coast back to spawn.
// Everything is procedural and original: canvas PBR textures, merged
// vertex colored batches and regional instanced chunks with a far
// canopy LOD, layered with the Japan dressing in japanWorld.ts
// (konbini, houses, rice paddy, curve mirrors, retaining walls,
// torii, snow peak). Tropical harbor, palm, coffee and lighthouse
// identity from the earlier layout is suppressed at build time and
// counted in identitySuppressed.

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

// Authored asset gate sectors. Ranges cover the whole camera frame at the
// spawn (0), harbor (0.055), coffee (0.43) and hairpin (0.4805 to 0.7295)
// staging views, not just the car position: roughly 150 to 300 m of road
// ahead and behind each view plus the lateral dressing the chase and
// garage cameras see. Inside a core range old procedural dressing is
// suppressed outright and replaced by authored GLB placement. Outside the
// core a feather band thins old dressing by deterministic hash so the
// boundary reads as a density gradient, never a hard asset generation
// seam. Coffee and hairpin cores are contiguous; spawn and harbor form
// one continuous straight, split only for inventory reporting.
export const GATE_SECTORS = [
  { name: "spawn", start: 0.955, end: 0.022 },
  { name: "village", start: 0.022, end: 0.135 },
  { name: "cedarPass", start: 0.375, end: 0.4805 },
  { name: "hairpin", start: 0.4805, end: 0.7295 }
] as const;
export type GateSectorName = (typeof GATE_SECTORS)[number]["name"] | "transition";
const GATE_FEATHER = 0.032;
// Core union as linear intervals, spawn and harbor merged across the wrap.
const GATE_CORE_INTERVALS: Array<[number, number]> = [[0.955, 1.135], [0.375, 0.7295]];

function gateSectorAt(fraction: number): GateSectorName | null {
  const f = ((fraction % 1) + 1) % 1;
  for (const sector of GATE_SECTORS) {
    const inside = sector.start <= sector.end
      ? f >= sector.start && f < sector.end
      : f >= sector.start || f < sector.end;
    if (inside) return sector.name;
  }
  return null;
}

/** 1 inside a gate core, easing to 0 across the feather band outside. */
function gateWeight(fraction: number): number {
  const f = ((fraction % 1) + 1) % 1;
  let distance = Number.POSITIVE_INFINITY;
  for (const base of [f, f + 1]) {
    for (const [a, b] of GATE_CORE_INTERVALS) {
      distance = Math.min(distance, base < a ? a - base : base > b ? base - b : 0);
    }
  }
  return 1 - smoothstep(0, GATE_FEATHER, distance);
}

/** Harbor frame box: infield village ground, quay and warehouse apron all
 *  sit inside the spawn and harbor cameras even where the nearest track
 *  fraction belongs to the coast return, so fraction alone would leak
 *  old houses and blob trees into the background of the frame. */
function inHarborFrame(x: number, z: number): boolean {
  return x > -345 && x < 345 && z > 68 && z < 368;
}

function gateHash(x: number, z: number, salt: number): number {
  const v = Math.sin(x * 127.1 + z * 311.7 + salt * 74.7) * 43758.5453;
  return v - Math.floor(v);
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
const SUN_DIR = new THREE.Vector3(...ENV_SUN_DIRECTION).normalize();
// Aerial perspective color: pale blue grey, not green. The old
// green tint kept distant hills the same hue family as near
// foliage, so depth collapsed into one saturated plane. Sky haze,
// scene fog and sea fog all clone this one color.
const FOG_COLOR = new THREE.Color(0x8fb0c2);

interface NearestTrack { sample: TrackSample; distance: number; lateral: number }

// Flat array grid, not a Map: terrain and planting call the nearest
// search hundreds of thousands of times during construction, and 49
// map lookups per call dominated world build time on slow CPUs.
const TRACK_GRID: Array<TrackSample[] | undefined> = new Array(128 * 256);
for (let i = 0; i < TRACK_SAMPLES.length; i += 3) {
  const sample = TRACK_SAMPLES[i];
  const key = (Math.floor(sample.x / 40) + 64) * 256 + (Math.floor(sample.z / 40) + 64);
  const list = TRACK_GRID[key] ?? (TRACK_GRID[key] = []);
  list.push(sample);
}

function nearestTrackCoarse(x: number, z: number, forTerrain = false): NearestTrack {
  let best = TRACK_SAMPLES[0];
  let bestDistance = Number.POSITIVE_INFINITY;
  let bestScore = Number.POSITIVE_INFINITY;
  const cellX = Math.floor(x / 40);
  const cellZ = Math.floor(z / 40);
  for (let gx = cellX - 3; gx <= cellX + 3; gx++) {
    for (let gz = cellZ - 3; gz <= cellZ + 3; gz++) {
      const list = TRACK_GRID[(gx + 64) * 256 + (gz + 64)];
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
  // No lighthouse pad flattening: the crest spur keeps its natural
  // cliff and ravine shoulder for the torii viewpoint.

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
    // The cap slope starts past the corridor and the guardrail
    // line. Starting at 9 m let coarse terrain triangles lean a
    // grass bank into the corridor edge and swallow the nose.
    const cap = nearest.sample.y - 0.16 + Math.max(0, nearest.distance - 11.5) * 0.30;
    height = Math.min(height, cap);
  }
  // Crest and coast descent landform. The inland side (negative
  // lateral) rises as a high cliff close to the shoulder, while the
  // coast side (positive lateral, lighthouse and sea) falls into a
  // deep ravine. The profile fades in and out along the lap so the
  // switchback and coast sections keep their own grading, and it fades
  // with distance so the far hill stays a hill, just lower and greener.
  const sectorFraction = nearest.sample.s / TRACK_LENGTH;
  // Coffee mountain pass landform. The right side (positive lateral)
  // is a high fractured rock wall with coffee terraces on its ledges.
  // The left side drops into a ravine, with farmhouse clearings
  // flattened into local ledge shelves above the drop so the lead
  // house sits in a clearing the road can see into. The gate terrain
  // overlay and authored planting both probe this function, so the
  // whole sector regrades together. Road ribbon, guardrail and spline
  // are untouched: the profile starts past the shoulder at 7.5 m.
  const coffeeSector = smoothstep(0.360, 0.392, sectorFraction) *
    smoothstep(0.494, 0.460, sectorFraction);
  if (coffeeSector > 0 && nearest.distance > 7.5 && nearest.distance < 190) {
    const d = nearest.distance;
    const rightSide = nearest.lateral > 0;
    // Mountain pass cross section. The right side is now a high rock
    // wall close behind the shoulder, not a distant terrace hill. The
    // left side drops into a ravine, with farmhouse clearings below
    // carving local ledge shelves back into the face.
    const profile: Array<[number, number]> = rightSide
      ? [[7.5, -0.25], [9.5, 0.7], [11.5, 2.6], [14, 5.8], [17, 9.6],
         [21, 14.2], [26, 19.4], [33, 25.2], [44, 32.0], [60, 39.0],
         [82, 46.0], [112, 54.0], [140, 60.0]]
      : [[7.5, -0.35], [9.5, -1.4], [11.5, -3.8], [14, -7.6], [17, -12.4],
         [21, -18.2], [26, -24.8], [33, -32.0], [44, -41.0], [60, -50.0],
         [82, -60.0], [112, -70.0], [140, -76.0]];
    let rel = profile[profile.length - 1][1];
    for (let i = 0; i < profile.length - 1; i++) {
      const [d0, h0] = profile[i];
      const [d1, h1] = profile[i + 1];
      if (d <= d1) {
        rel = lerp(h0, h1, smoothstep(d0, d1, d));
        break;
      }
    }
    if (rightSide) {
      // Bench quantization with a step height that drifts along the
      // corridor, so treads are never one ruled register, plus gully
      // carves that bite into the face between benches.
      const stepH = 2.7 + fbm2(x * 0.010 + 4, z * 0.010 - 6, 2) * 1.9;
      const stepped = Math.round(rel / stepH) * stepH;
      rel = lerp(rel, stepped,
        0.44 * smoothstep(12, 22, d) * (1 - smoothstep(62, 108, d)));
      rel += (fbm2(x * 0.018 + 7, z * 0.018 - 3, 3) - 0.5) * 3.4 *
        smoothstep(14, 42, d);
      rel -= Math.max(0, fbm2(x * 0.030 + 9, z * 0.030, 2) - 0.60) * 15 *
        smoothstep(16, 34, d) * (1 - smoothstep(72, 122, d));
    } else {
      // Ravine ribs and gully carves so the drop is a fractured face
      // with ledges, not one smooth chute under the guardrail.
      rel += (fbm2(x * 0.016 - 5, z * 0.016 + 8, 3) - 0.5) * 4.2 *
        smoothstep(13, 42, d);
      rel -= Math.max(0, fbm2(x * 0.034 + 11, z * 0.034 - 7, 2) - 0.58) * 13 *
        smoothstep(14, 30, d) * (1 - smoothstep(70, 118, d));
    }
    // Building clearings and benches: flatten a pad at house depth so
    // foundations sit on ground the frame can read, not inside a riser.
    const clearings: Array<[number, number, number]> = [
      // fraction, side sign, pad height relative to road
      [0.398, -1, 1.0], [0.445, -1, 1.1], [0.464, -1, 1.7],
      [0.388, 1, 5.2], [0.414, 1, 5.2], [0.462, 1, 5.2], [0.476, 1, 5.6]
    ];
    for (const [fraction, sideSign, padRel] of clearings) {
      if ((nearest.lateral > 0) !== (sideSign > 0)) continue;
      const along = nearest.sample.s - fraction * TRACK_LENGTH;
      const w = Math.exp(-((along / 30) ** 2)) *
        smoothstep(40, 27, d) * smoothstep(9, 14, d);
      if (w > 0.01) rel = lerp(rel, padRel + (d - 21) * 0.05, w * 0.86);
    }
    const weight = coffeeSector * (1 - smoothstep(138, 188, d));
    height = lerp(height, nearest.sample.y + rel, weight);
  }
  const sector = smoothstep(0.448, 0.495, sectorFraction) *
    smoothstep(0.888, 0.832, sectorFraction);
  if (sector > 0 && nearest.distance > 7.5 && nearest.distance < 190) {
    const d = nearest.distance;
    const cutSide = nearest.lateral < 0;
    // Crest and coast descent cross section: inland cliff rises
    // steeply within metres of the shoulder, coast side falls into a
    // deep ravine toward valley and sea. This is the visual danger
    // the corridor collision deliberately keeps playable.
    const profile: Array<[number, number]> = cutSide
      ? [[7.5, -0.25], [9.5, 0.8], [11.5, 3.2], [14, 7.0], [17, 11.4],
         [21, 16.4], [26, 21.8], [33, 27.6], [44, 34.2], [60, 41.0],
         [82, 48.0], [112, 56.0], [140, 62.0]]
      : [[7.5, -0.35], [9.5, -1.8], [11.5, -4.8], [14, -9.4], [17, -15.0],
         [21, -21.6], [26, -28.8], [33, -36.6], [44, -46.0], [60, -55.0],
         [82, -65.0], [112, -75.0], [140, -82.0]];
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
      (cutSide ? 4.4 : 4.8) * smoothstep(12, 42, d);
    if (!cutSide) {
      rel -= Math.max(0, fbm2(x * 0.032 - 13, z * 0.032 + 5, 2) - 0.57) * 15 *
        smoothstep(13, 29, d) * (1 - smoothstep(72, 122, d));
    }
    if (cutSide) {
      // Broad terrace benches on the cut face. The overlay ribbon adds
      // the fine ledges; this keeps the terrain behind it stepped too.
      const stepped = Math.round(rel / 3.4) * 3.4;
      rel = lerp(rel, stepped, 0.36 * smoothstep(12, 24, d) * (1 - smoothstep(58, 98, d)));
    }
    const target = nearest.sample.y + rel;
    const weight = sector * (1 - smoothstep(138, 188, d));
    height = lerp(height, target, weight);
  }
  // Terrain trench: inside road half width plus 2.5 m terrain can
  // never poke through asphalt. Hermitic shoulder is handled by the
  // relief strip; this hard ceiling is the zero sink guarantee.
  if (nearest.distance < 30) {
    height = applyTerrainTrench(height, nearest.sample, nearest.lateral, 0.14);
  }
  return height;
}

/** Terrain gradient magnitude. Tree placement in every generation
 * (legacy card, authored, backdrop carpet) rejects faces steeper than
 * about 0.85, roughly 40 degrees: past that a trunk reads pasted on a
 * cliff however good the crown is. */
export function terrainSlope(x: number, z: number): number {
  const probe = 2.6;
  return Math.hypot(
    terrainHeight(x + probe, z) - terrainHeight(x - probe, z),
    terrainHeight(x, z + probe) - terrainHeight(x, z - probe)
  ) / (2 * probe);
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
  facadeBatch: GeoBatch;
  roofBatch: GeoBatch;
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


function tileBoundingSphere(
  geometry: THREE.BufferGeometry, indices: number[]
): THREE.Sphere {
  const position = geometry.attributes.position as THREE.BufferAttribute;
  const box = new THREE.Box3();
  const point = new THREE.Vector3();
  const seen = new Set<number>();
  for (const index of indices) {
    if (seen.has(index)) continue;
    seen.add(index);
    point.fromBufferAttribute(position, index);
    box.expandByPoint(point);
  }
  return box.getBoundingSphere(new THREE.Sphere());
}

export class World {
  readonly group = new THREE.Group();
  readonly sun: THREE.DirectionalLight;
  readonly environmentTexture: THREE.Texture;
  readonly fog: THREE.FogExp2;

  private textures: WorldTextures;
  private sliceTextures: SliceTextures;
  private sliceGroup = new THREE.Group();
  private sliceMeshes: THREE.Mesh[] = [];
  private sliceCounts: Record<string, number> = {};
  private chunks: Chunk[] = [];
  private qualityMeshes: Array<{ mesh: THREE.InstancedMesh; full: number; capacity: number; kind: "veg" | "grass" }> = [];
  private windUniform = { value: 0 };
  private windField = new WindField({ timeUniform: this.windUniform });
  private ambientLife: AmbientWindLife | null = null;
  private branchVegetation: BranchVegetationGroup | null = null;
  private brutalVegetationGroup: THREE.Group | null = null;
  private brutalVegetationUpdate: ((focus: { x: number; z: number }) => void) | null = null;
  private gateTerrainUpdate: ((focus: { x: number; z: number }) => void) | null = null;
  private brutalRoadsideUpdate: ((focus: { x: number; z: number }) => void) | null = null;
  /** Tropical identity items not built, counted for the report. */
  private identitySuppressed: Record<string, number> = {};
  /** Visual prop colliders registered with the collision world. */
  private propColliders: ColliderInput[] = [];
  private leafAtlasTexture: THREE.Texture | null = null;
  private roadRelief: RoadRelief | null = null;
  private japanWorld: JapanWorldHandle | null = null;
  private timeOfDay: "morning" | "golden" | "dusk" = "morning";
  private seaUniforms: Record<string, THREE.IUniform>;
  private sky: THREE.Mesh;
  private cloudGroup = new THREE.Group();
  private lighthouseLamp!: THREE.MeshStandardMaterial;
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
  private authoredGateGroup = new THREE.Group();
  private authoredCells: Array<{
    center: THREE.Vector3;
    radius: number;
    kind: string;
    sector: string;
    count: number;
    placed: boolean;
    tier: "hero" | "mid" | "far" | "building" | "ground";
    // Super cells mix keys and record tiers (buildings plus props),
    // so inventory counts come from these per record tallies, not
    // from the representative kind and tier above.
    kinds: Record<string, number>;
    tiers: Record<string, number>;
    groups: Partial<Record<"lod0" | "lod1" | "impostor" | "single", THREE.Group>>;
  }> = [];
  private authoredLoadStarted = false;
  private authoredProgress = "idle";
  private authoredFailures = 0;
  private authoredFailureFiles: string[] = [];
  private authoredPlaced = 0;
  private authoredTotalRecords = 0;
  private gateSuppressed: Record<string, Record<string, number>> = {};
  private gateAuthored: Record<string, Record<string, number>> = {};
  private gateGroundingDiscs = 0;
  // Authored canopy records suppressed where branch vegetation now
  // carries the same corridor, counted per category for capture.
  private canopyBudgetSuppressed: Record<string, number> = {};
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
  private rockMaterial: THREE.MeshStandardMaterial;
  private atlasMaterial: THREE.MeshStandardMaterial;
  private steelMaterial: THREE.MeshStandardMaterial;
  private contactMaterial: THREE.MeshBasicMaterial;
  private lampHeadMaterial: THREE.MeshStandardMaterial;

  constructor(profile: QualityProfile) {
    const constructorStart = performance.now();
    const quality = profile as WorldQuality;
    this.textures = buildWorldTextures(quality.anisotropy);
    // Authored slice textures stream in over canvas fallbacks. Geometry
    // building below never waits for them.
    this.sliceTextures = loadSliceTextures(quality.anisotropy, this.textures);
    this.group.userData.sliceTextureReady = this.sliceTextures.ready;
    this.environmentTexture = buildEnvironmentTexture();
    this.fog = new THREE.FogExp2(FOG_COLOR.getHex(), 0.00115);
    this.group.userData.fog = this.fog;

    this.vegMaterial = this.windMaterial(0.055, 6.5, { roughness: 0.96, side: THREE.DoubleSide });
    this.grassMaterial = this.windMaterial(0.11, 0.65, {
      roughness: 0.98, side: THREE.DoubleSide, map: this.sliceTextures.grass, alphaTest: 0.42
    });
    this.grassMaterial.color.setRGB(0.72, 0.88, 0.58);
    this.barkMaterial = new THREE.MeshStandardMaterial({
      map: this.sliceTextures.bark.map,
      normalMap: this.sliceTextures.bark.normalMap,
      normalScale: new THREE.Vector2(0.9, 0.9),
      vertexColors: true, roughness: 0.96, metalness: 0, envMapIntensity: 0.22
    });
    this.barkMaterial.color.setRGB(0.92, 0.86, 0.79);
    applyWindSway(this.barkMaterial, this.windField, {
      weight: "height", baseHeight: 0.4, topHeight: 6.5,
      amp: 0.02, flutter: 0, power: 2, cacheKey: "bark"
    });
    this.canopyMaterial = this.windMaterial(0.05, 7.0, {
      roughness: 0.95, side: THREE.DoubleSide, map: this.sliceTextures.canopy, alphaTest: 0.38
    });
    this.pineMaterial = this.windMaterial(0.035, 9.5, {
      roughness: 0.96, side: THREE.DoubleSide, map: this.sliceTextures.pine, alphaTest: 0.36
    });
    this.palmMaterial = this.windMaterial(0.07, 7.2, {
      roughness: 0.94, side: THREE.DoubleSide, map: this.sliceTextures.palm, alphaTest: 0.34
    });
    this.shrubMaterial = this.windMaterial(0.06, 1.4, {
      roughness: 0.96, side: THREE.DoubleSide, map: this.sliceTextures.shrub, alphaTest: 0.42
    });
    this.alphaMaterials = [
      this.canopyMaterial, this.pineMaterial, this.palmMaterial,
      this.shrubMaterial, this.grassMaterial
    ];
    // Alpha maps already carry mid green leaf color. A slight material
    // lift plus a whisper of green emissive keeps backlit crowns olive
    // instead of black, while vertex and instance variation still model
    // the volume. Emissive stays tiny so it never reads as glow.
    // Far impostor grade matched to the authored impostor stack:
    // desaturated olive gray, never the pale yellow green the old
    // far cards read as against authored crowns.
    this.canopyMaterial.color.setRGB(0.72, 0.80, 0.66);
    this.pineMaterial.color.setRGB(0.58, 0.72, 0.62);
    this.palmMaterial.color.setRGB(0.74, 0.82, 0.66);
    this.shrubMaterial.color.setRGB(0.66, 0.76, 0.62);
    for (const material of [this.canopyMaterial, this.pineMaterial, this.palmMaterial, this.shrubMaterial]) {
      material.emissive.setRGB(0, 0, 0);
      material.envMapIntensity = 0.30;
    }
    this.grassMaterial.color.setRGB(0.72, 0.82, 0.64);
    this.grassMaterial.emissive.setRGB(0, 0, 0);
    this.cliffMaterial = this.surfaceMaterial(this.sliceTextures.cliff, 0.97, 1.55);
    this.cliffMaterial.vertexColors = true;
    // The authored cliff map is dark brown. Cool it toward gray so strata,
    // moss and the ledge geometry read in late light instead of one flat
    // chocolate wall, without lifting it into a pale wash.
    this.cliffMaterial.color.setRGB(0.56, 0.62, 0.52);
    this.sliceGroundMaterial = this.surfaceMaterial(this.sliceTextures.ground, 0.98, 0.8);
    this.sliceGroundMaterial.vertexColors = true;
    this.sliceGroundMaterial.color.setRGB(0.56, 0.72, 0.48);
    this.sliceGroundMaterial.polygonOffset = true;
    this.sliceGroundMaterial.polygonOffsetFactor = -1;
    this.sliceGroundMaterial.polygonOffsetUnits = -1;
    // Asset cycle v2: photographic multi layer ground blend replaces the
    // single olive map on cliff, slice ground, terrain and apron. Vertex
    // color now registers biome and tint instead of double coloring a photo.
    applyGroundBlend(this.cliffMaterial, this.sliceTextures.groundLayers, { kind: "cliff", mode: "tint" });
    applyGroundBlend(this.sliceGroundMaterial, this.sliceTextures.groundLayers, { kind: "ground", mode: "tint" });
    this.sliceAsphaltMaterial = this.surfaceMaterial(this.sliceTextures.asphalt, 0.80, 0.9);
    this.sliceAsphaltMaterial.vertexColors = true;
    this.sliceAsphaltMaterial.transparent = true;
    // Detail wash only. At higher opacity the authored blotches and the
    // base ribbon markings stacked into pale banding across the road, so
    // the wash stays dark, cool and near a fifth opacity.
    this.sliceAsphaltMaterial.opacity = 0.34;
    this.sliceAsphaltMaterial.color.setRGB(0.58, 0.60, 0.60);
    this.sliceAsphaltMaterial.depthWrite = false;
    this.sliceAsphaltMaterial.envMapIntensity = 0.55;
    this.sliceAsphaltMaterial.polygonOffset = true;
    this.sliceAsphaltMaterial.polygonOffsetFactor = -4;
    this.sliceAsphaltMaterial.polygonOffsetUnits = -4;
    this.facadeMaterial = new THREE.MeshStandardMaterial({
      map: this.sliceTextures.facade, vertexColors: true,
      roughness: 0.82, metalness: 0, envMapIntensity: 0.48
    });
    this.roofMaterial = new THREE.MeshStandardMaterial({
      map: this.sliceTextures.roof, vertexColors: true,
      roughness: 0.78, metalness: 0.05, envMapIntensity: 0.45, side: THREE.DoubleSide
    });
    this.facadeMaterial.color.setRGB(0.98, 0.92, 0.84);
    this.roofMaterial.color.setRGB(0.86, 0.76, 0.68);
    this.tirewallMaterial = new THREE.MeshStandardMaterial({
      map: this.sliceTextures.tirewall, vertexColors: true,
      roughness: 0.96, metalness: 0, envMapIntensity: 0.18
    });
    this.tirewallMaterial.color.setRGB(0.74, 0.73, 0.72);
    this.signMaterial = new THREE.MeshStandardMaterial({
      map: this.sliceTextures.signAtlas, roughness: 0.78, metalness: 0.05,
      envMapIntensity: 0.32, side: THREE.DoubleSide
    });
    this.signMaterial.color.setRGB(0.88, 0.87, 0.85);
    this.propMaterial = new THREE.MeshStandardMaterial({
      vertexColors: true, roughness: 0.86, metalness: 0.04, envMapIntensity: 0.36
    });
    this.rockMaterial = new THREE.MeshStandardMaterial({
      map: this.textures.rock.map,
      normalMap: this.textures.rock.normalMap,
      roughnessMap: this.textures.rock.roughnessMap,
      normalScale: new THREE.Vector2(0.9, 0.9),
      vertexColors: true, roughness: 0.97, metalness: 0,
      envMapIntensity: 0.24
    });
    this.rockMaterial.color.setRGB(2.05, 1.95, 1.82);
    this.atlasMaterial = new THREE.MeshStandardMaterial({
      map: this.textures.atlas, vertexColors: true, roughness: 0.82, metalness: 0.03,
      envMapIntensity: 0.28, side: THREE.FrontSide
    });
    this.steelMaterial = new THREE.MeshStandardMaterial({
      vertexColors: true, roughness: 0.52, metalness: 0.35, envMapIntensity: 0.35
    });
    this.contactMaterial = new THREE.MeshBasicMaterial({
      color: 0x10160d, transparent: true, opacity: 0.34, depthWrite: false,
      polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1
    });
    this.lampHeadMaterial = new THREE.MeshStandardMaterial({
      color: 0x8a7f68, emissive: 0xffc98a, emissiveIntensity: 0.32,
      roughness: 0.6, metalness: 0.1, envMapIntensity: 0.4
    });
    this.puddleMaterial = new THREE.MeshStandardMaterial({
      color: 0xffffff, vertexColors: true, roughness: 0.05, metalness: 0.0,
      transparent: true, opacity: 1.0,
      depthWrite: false,
      envMapIntensity: 1.1, polygonOffset: true, polygonOffsetFactor: -3, polygonOffsetUnits: -3
    });

    this.sky = this.buildSky();
    this.sky.name = "sky";
    this.group.add(this.sky);
    // Color chain, feel first pass: one strong warm sun does the
    // modelling, hemisphere and fill only lift shade. The old stack
    // (sun 3.25, hemisphere 0.95, fill 0.52, environment 0.60) lit
    // every surface from everywhere and read olive and flat. Shadow
    // normal bias drops from 0.55 to 0.12 so contact shadows stay
    // attached to tires, walls and trunks instead of floating off.
    const hemisphere = new THREE.HemisphereLight(0xc4dcf2, 0x5c6b42, 0.48);
    this.group.add(hemisphere);
    // Cool sky fill from opposite the sun azimuth. Backlit cliff faces
    // and foliage cards were collapsing to black silhouettes with only
    // the warm key light; this lifts their shadow side toward blue
    // green without flattening the sun modelling. No shadow pass.
    const fill = new THREE.DirectionalLight(0xb8d4ee, 0.24);
    fill.position.set(-SUN_DIR.x * 300, 190, -SUN_DIR.z * 300);
    this.group.add(fill);
    this.group.add(fill.target);
    this.sun = new THREE.DirectionalLight(0xffe3b0, 3.6);
    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(quality.shadowMap, quality.shadowMap);
    this.sun.shadow.camera.near = 20;
    this.sun.shadow.camera.far = 620;
    this.sun.shadow.bias = -0.00014;
    this.sun.shadow.normalBias = 0.12;
    this.sun.shadow.radius = 1.6;
    // Layer 1 carries merged authored shadow proxies (authoredAssets):
    // the shadow camera sees them, the main camera does not.
    this.sun.shadow.camera.layers.enable(1);
    this.group.add(this.sun);
    this.group.add(this.sun.target);

    const sea = this.buildSea();
    sea.name = "sea";
    this.seaUniforms = (sea.material as THREE.ShaderMaterial).uniforms;
    this.group.add(sea);
    this.group.add(this.sliceGroup);
    const timing = typeof location !== "undefined" && location.search.includes("timing=1");
    const phase = (label: string, fn: () => void): void => {
      const start = performance.now();
      fn();
      if (timing) console.info(`[arca-timing] world ${label} ${Math.round(performance.now() - start)}ms`);
    };
    // Startup smooth: heavy dressing phases do not block first paint
    // or menu input. They run one per scheduler slice after the
    // constructor returns, in priority order, while the garage is
    // already usable over the core circuit. Shot captures keep the
    // synchronous path so staging frames are complete.
    const deferredPhases: Array<[string, () => void]> = [];
    const shotSync = typeof location !== "undefined" &&
      location.search.includes("shot=1");
    const phaseDeferred = (label: string, fn: () => void): void => {
      if (shotSync) phase(label, fn);
      else deferredPhases.push([label, fn]);
    };
    phase("terrain", () => this.group.add(this.buildTerrain()));
    phase("road", () => this.buildRoad());
    this.initChunks();
    phase("vegetation", () => this.buildVegetation());
    phase("barriers", () => this.buildBarriersAndSigns());
    phase("bridge", () => this.buildBridge());
    phase("harbor", () => this.suppressIdentity("harborPhase"));
    phase("villages", () => this.buildVillages());
    phase("lighthouse", () => this.suppressIdentity("lighthousePhase"));
    phase("slice", () => this.buildHairpinSlice());
    phaseDeferred("dressing", () => this.buildDesktopDressing());
    phaseDeferred("gateTerrain", () => {
      // Authored landform overlay for the gate sectors: coffee cut bank
      // terraces, hairpin bench relief, harbor and spawn foreground
      // patchwork, gullies, talus, retaining blocks and grass tufts.
      // Merged per sector and material class, so density lands as a
      // handful of draws instead of scatter.
      const overlay = buildGateTerrainOverlay({
        terrainHeight,
        quality: profile.name,
        worldTextures: this.textures,
        sliceTextures: this.sliceTextures
      });
      overlay.group.name = "GateTerrainOverlay";
      this.gateTerrainUpdate = overlay.update;
      this.group.add(overlay.group);
      this.group.userData.gateTerrainStats = overlay.stats;
      if (typeof document !== "undefined") {
        document.body.dataset.arcaGateTerrain = JSON.stringify(overlay.stats);
      }
    });
    phaseDeferred("brutalRoadside", () => {
      if (typeof location !== "undefined" && location.search.includes("brutal=0")) return;
      const roadside = buildBrutalRoadside({
        quality: profile.name,
        heightAt: terrainHeight,
        roadHeightAt: (sample, offset) => this.roadHeightAt(sample, offset)
      });
      this.brutalRoadsideUpdate = roadside.update;
      registerWorldColliders(roadside.colliders);
      this.group.add(roadside.group);
      this.group.userData.brutalRoadsideStats = roadside.stats;
      if (typeof document !== "undefined") {
        document.body.dataset.arcaBrutalRoadside = JSON.stringify(roadside.stats);
      }
    });
    phaseDeferred("brutalVegetation", () => {
      if (typeof location !== "undefined" && location.search.includes("brutal=0")) return;
      const vegetation = buildBrutalVegetation({
        quality: profile.name,
        density: profile.name === "ultra" ? 0.55 : profile.name === "high" ? 0.32 : undefined,
        heightAt: terrainHeight,
        grassTexture: null,
        leafTexture: null,
        textures: {
          atlas: this.sharedLeafAtlas(quality.anisotropy),
          bark: { map: this.sliceTextures.bark.map }
        },
        anisotropy: quality.anisotropy,
        windField: this.windField
      });
      // Authored hero trees already carry the shadow pass. This volume
      // layer receives shade and grounds the corridor; casting from tens
      // of thousands of grass and canopy instances would double the
      // shadow submission for no readable gain at chase distance.
      vegetation.group.traverse((node) => {
        if (node instanceof THREE.Mesh) node.castShadow = false;
      });
      this.brutalVegetationGroup = vegetation.group;
      this.brutalVegetationUpdate = vegetation.update;
      this.group.add(vegetation.group);
      this.group.userData.brutalVegetationStats = vegetation.stats;
      if (typeof document !== "undefined") {
        document.body.dataset.arcaBrutalVegetation = JSON.stringify(vegetation.stats);
      }
    });
    phaseDeferred("branchVegetation", () => {
      if (typeof location !== "undefined" && location.search.includes("branch=0")) return;
      // Class change canopy: real branch skeleton geometry with
      // photographic leaf cluster cards in the coffee and garage
      // corridors, replacing the bright flat card mass read. Density
      // is held below the worker scatter default so the combined
      // frame stays inside the High draw and triangle budget next to
      // authored trees and the brutal grass field.
      const branch = createBranchVegetation({
        quality: profile.name,
        density: profile.name === "ultra" ? 0.40 : profile.name === "high" ? 0.23 : undefined,
        heightAt: terrainHeight,
        sunDirection: ENV_SUN_DIRECTION,
        windField: this.windField,
        textures: {
          atlas: this.sharedLeafAtlas(quality.anisotropy),
          barkBroadleaf: this.sliceTextures.bark.map,
          barkBroadleafNormal: this.sliceTextures.bark.normalMap
        },
        anisotropy: quality.anisotropy,
        // Authored hero trees carry the shadow pass. Branch canopy
        // receives shade; casting from leaf cards doubles shadow
        // submission and SwiftShader capture memory for little read.
        castShadow: false
      });
      this.branchVegetation = branch;
      this.group.add(branch.group);
      this.group.userData.branchVegetationStats = branch.stats;
      if (typeof document !== "undefined") {
        document.body.dataset.arcaBranchVegetation = JSON.stringify(branch.stats);
      }
    });
    phaseDeferred("ambientLife", () => {
      this.ambientLife = createAmbientWindLife(this.windField, {
        quality: profile.name,
        heightAt: terrainHeight
      });
      this.group.add(this.ambientLife);
    });
    phaseDeferred("roadRelief", () => {
      if (typeof location !== "undefined" && location.search.includes("relief=0")) return;
      // Class change road: authored relief mesh with crown, ruts,
      // edge breakup, shoulder blend, drainage and baked vertex AO
      // over the coffee and garage approach corridors.
      const relief = createRoadRelief({
        quality: profile.name,
        heightAt: terrainHeight,
        anisotropy: quality.anisotropy
      });
      this.roadRelief = relief;
      this.group.add(relief.group);
      this.group.userData.roadReliefStats = relief.stats;
      if (typeof document !== "undefined") {
        document.body.dataset.arcaRoadRelief = JSON.stringify(relief.stats);
        void relief.ready.then(() => {
          document.body.dataset.arcaRoadReliefReady = "1";
        });
      }
    });
    this.authoredGateGroup.name = "AuthoredAssetGate";
    this.group.add(this.authoredGateGroup);
    phaseDeferred("japanWorld", () => {
      if (typeof location !== "undefined" && location.search.includes("japan=0")) return;
      const japan = buildJapanWorld({
        quality: profile.name,
        terrainHeight,
        leafAtlas: this.sharedLeafAtlas(quality.anisotropy),
        roadHeightAt: (sample, offset) => this.roadHeightAt(sample as TrackSample, offset)
      });
      this.japanWorld = japan;
      this.group.add(japan.group);
      registerWorldColliders(japan.colliders);
      this.group.userData.japanWorldStats = japan.stats;
      if (typeof document !== "undefined") {
        document.body.dataset.arcaJapanWorld = JSON.stringify(japan.stats);
      }
    });
    phaseDeferred("authoredWaves", () => { void this.loadAuthoredGateAssets(); });
    phaseDeferred("backdrop", () => this.buildBackdrop(profile.name));
    if (deferredPhases.length > 0) {
      if (typeof document !== "undefined") {
        document.body.dataset.arcaDeferredPhases = String(deferredPhases.length);
        document.body.dataset.arcaDeferredDone = "0";
      }
      let remaining = deferredPhases.length;
      for (const [label, fn] of deferredPhases) {
        void startupScheduler.enqueue(`world-phase:${label}`, "normal", () => {
          phase(label, fn);
          remaining--;
          if (remaining === 0 && typeof document !== "undefined") {
            document.body.dataset.arcaDeferredDone = "1";
          }
        }).catch(() => undefined);
      }
    }
    phase("finalize", () => {
      this.finalizeChunks();
      registerWorldColliders(this.propColliders);
      this.group.userData.identitySuppressed = this.identitySuppressed;
      this.group.userData.propColliderCount = this.propColliders.length;
    });
    phase("stats", () => this.computeStats());
    phase("quality", () => this.setQuality(profile));
    this.publishGateInventory();
    if (typeof document !== "undefined") {
      document.body.dataset.arcaWorldMs =
        String(Math.round(performance.now() - constructorStart));
    }
  }

  // -------------------------------------------------------------------------
  // Materials and atmosphere
  // -------------------------------------------------------------------------

  // -------------------------------------------------------------------------
  // Gate suppression inventory. Every old dressing item removed from a
  // gate core, or thinned in the feather band, is counted per sector and
  // category so the capture manifest can prove suppression happened
  // instead of authored assets stacking over the old frame.
  // -------------------------------------------------------------------------

  private suppressIdentity(category: string, count = 1): void {
    this.identitySuppressed[category] =
      (this.identitySuppressed[category] ?? 0) + count;
    this.identitySuppressed.total =
      (this.identitySuppressed.total ?? 0) + count;
  }

  private recordSuppressed(category: string, fraction: number, x = 0, z = 0): void {
    const sector = gateSectorAt(fraction) ??
      (inHarborFrame(x, z) ? (x < -140 ? "spawn" : "harbor") : "transition");
    const bucket = this.gateSuppressed[sector] ?? (this.gateSuppressed[sector] = {});
    bucket[category] = (bucket[category] ?? 0) + 1;
    bucket.total = (bucket.total ?? 0) + 1;
  }

  /** True when an old dressing item at this spot must not be built. Core
   *  items always go; feather items thin out by hash; the harbor frame
   *  box counts as core for vegetation and props. */
  private suppressOld(category: string, fraction: number, x: number, z: number, salt = 0): boolean {
    const weight = inHarborFrame(x, z) ? 1 : gateWeight(fraction);
    if (weight <= 0) return false;
    if (weight < 0.999 && gateHash(x, z, salt) >= weight * 0.92) return false;
    this.recordSuppressed(category, fraction, x, z);
    return true;
  }

  /** Discrete structures (houses, warehouses, signs) only leave inside a
   *  core, so a building never half thins at the boundary. */
  private suppressOldCore(category: string, fraction: number, x = 0, z = 0): boolean {
    if (!gateSectorAt(fraction) && !inHarborFrame(x, z)) return false;
    this.recordSuppressed(category, fraction, x, z);
    return true;
  }

  private publishGateInventory(): void {
    const suppressedTotal = Object.values(this.gateSuppressed)
      .reduce((sum, bucket) => sum + (bucket.total ?? 0), 0);
    // Authored inventory counts only records with a resident group, so
    // progressive waves report what is actually in the frame, and the
    // final wave reports the full placement.
    this.gateAuthored = {};
    this.authoredPlaced = 0;
    for (const cell of this.authoredCells) {
      if (!cell.placed) continue;
      this.authoredPlaced += cell.count;
      const bucket = this.gateAuthored[cell.sector] ??
        (this.gateAuthored[cell.sector] = {});
      bucket.total = (bucket.total ?? 0) + cell.count;
      for (const [kind, count] of Object.entries(cell.kinds)) {
        bucket[kind] = (bucket[kind] ?? 0) + count;
      }
      for (const [tier, count] of Object.entries(cell.tiers)) {
        const tierKey = `tier:${tier}`;
        bucket[tierKey] = (bucket[tierKey] ?? 0) + count;
      }
    }
    const authoredTotal = this.authoredPlaced;
    const inventory = {
      sectors: GATE_SECTORS.map((sector) => ({
        name: sector.name, start: sector.start, end: sector.end
      })),
      feather: GATE_FEATHER,
      suppressed: this.gateSuppressed,
      suppressedTotal,
      authored: this.gateAuthored,
      authoredTotal,
      authoredCells: this.authoredCells.length,
      authoredProgress: this.authoredProgress,
      authoredFailures: this.authoredFailures,
      authoredFailureFiles: this.authoredFailureFiles,
      authoredTotalRecords: this.authoredTotalRecords,
      groundingDiscs: this.gateGroundingDiscs
    };
    this.group.userData.gateInventory = inventory;
    if (typeof document !== "undefined") {
      document.body.dataset.arcaGateSuppressed = String(suppressedTotal);
      document.body.dataset.arcaGateInventory = JSON.stringify(inventory);
      document.body.dataset.arcaAuthoredAssets = String(this.authoredPlaced);
      document.body.dataset.arcaAuthoredTotal = String(this.authoredTotalRecords);
      document.body.dataset.arcaAuthoredProgress = this.authoredProgress;
      document.body.dataset.arcaAuthoredFinal =
        this.authoredProgress === "final" ? "1" : "0";
      document.body.dataset.arcaAuthoredAssetFailures = String(this.authoredFailures);
    }
    if (typeof window !== "undefined") {
      (window as unknown as { __arcaGateInventory?: unknown }).__arcaGateInventory = inventory;
    }
  }

  private sharedLeafAtlas(anisotropy: number): THREE.Texture {
    if (!this.leafAtlasTexture) {
      const base = import.meta.env.BASE_URL.endsWith("/")
        ? import.meta.env.BASE_URL
        : `${import.meta.env.BASE_URL}/`;
      const texture = compressedTexturePlaceholder(true, false, anisotropy);
      void loadCompressedTextureInto(
        texture,
        `${base}assets/jp-v1/vegetation/leaf-cluster-atlas.ktx2`,
        { srgb: true, repeat: false, anisotropy }
      );
      texture.colorSpace = THREE.SRGBColorSpace;
      texture.wrapS = THREE.ClampToEdgeWrapping;
      texture.wrapT = THREE.ClampToEdgeWrapping;
      texture.generateMipmaps = false;
      texture.minFilter = THREE.LinearMipmapLinearFilter;
      texture.magFilter = THREE.LinearFilter;
      texture.anisotropy = anisotropy;
      texture.name = "shared-leaf-cluster-atlas";
      this.leafAtlasTexture = texture;
    }
    return this.leafAtlasTexture;
  }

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
      envMapIntensity: 0.40,
      side: options.side ?? THREE.FrontSide
    };
    if (options.map) params.map = options.map;
    if (options.alphaTest) params.alphaTest = options.alphaTest;
    const material = new THREE.MeshStandardMaterial(params);
    applyWindSway(material, this.windField, {
      weight: "height",
      baseHeight: 0.15,
      topHeight,
      amp: strength,
      flutter: strength * 0.2,
      cacheKey: options.map ? "cutout" : "plain"
    });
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
      envMapIntensity: 0.50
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
        uTop: { value: new THREE.Color(0x17467f) },
        uHorizon: { value: new THREE.Color(0xa9c6d4) },
        uHaze: { value: FOG_COLOR.clone() },
        uSkyMap: { value: null },
        uHasSkyMap: { value: 0 },
        uSkyUOffset: { value: 0 },
        uWindDir: this.windField.uniforms.uWindDir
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
        uniform sampler2D uSkyMap;
        uniform float uHasSkyMap;
        uniform float uSkyUOffset;
        uniform vec2 uWindDir;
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
          vec3 col = mix(uHorizon, uTop, smoothstep(0.01, 0.30, h));
          if (uHasSkyMap > 0.5) {
            vec2 skyUv = vec2(fract(atan(dir.z, dir.x) / 6.2831853 + 0.5 - uSkyUOffset),
                              asin(clamp(dir.y, -1.0, 1.0)) / 3.14159265 + 0.5);
            vec3 photo = texture2D(uSkyMap, skyUv).rgb;
            float photoPeak = max(photo.r, max(photo.g, photo.b));
            photo *= mix(1.0, 1.15 / max(photoPeak, 0.001),
              smoothstep(1.15, 2.2, photoPeak));
            // Keep the authored sun and haze language, use the CC0 sky for
            // real cloud structure and horizon variation. Saturation is
            // lifted in the sky only: the photographic sky mixed at 0.72
            // over a pale horizon read washed out at coffee, while the
            // global grade saturation was already pushing red paint pink.
            float photoLuma = dot(photo, vec3(0.2126, 0.7152, 0.0722));
            photo = mix(vec3(photoLuma), photo, 1.18) * 0.96;
            col = mix(col, photo, smoothstep(-0.04, 0.10, h) * 0.86);
          }
          col = mix(uHaze, col, smoothstep(-0.035, 0.045, h));
          // Warmth lives only in a low band around the sun azimuth, so
          // the rest of the horizon stays pale blue instead of beige.
          col += vec3(0.22, 0.12, 0.035) * pow(max(dot(dir, uSunDir), 0.0), 5.0)
            * smoothstep(0.34, 0.0, h);
          float sunAmount = max(dot(dir, uSunDir), 0.0);
          // With the photographic sky rotated onto the sun azimuth,
          // its own low sun disc carries the read; the authored glow
          // steps back so there are not two suns at two elevations.
          float authoredSun = 1.0 - uHasSkyMap * 0.45;
          col += vec3(1.0, 0.68, 0.38) * pow(sunAmount, 18.0) * 0.21 * authoredSun;
          col += vec3(1.0, 0.82, 0.55) * pow(sunAmount, 160.0) * 0.58 * authoredSun;
          col += vec3(1.0, 0.92, 0.78) * smoothstep(0.9993, 0.9997, sunAmount) * 1.7 * authoredSun;
          if (h > 0.015) {
            vec2 cp = dir.xz / (h + 0.22) * 1.35 + uWindDir * (uTime * 0.006);
            float cover = fbm(cp);
            float cloud = smoothstep(0.58, 0.84, cover) * smoothstep(0.015, 0.16, h);
            float shade = fbm(cp * 2.7 + 4.7);
            vec3 cloudCol = mix(vec3(0.66, 0.74, 0.84), vec3(1.04, 1.03, 1.00), shade);
            cloudCol += vec3(0.16, 0.09, 0.03) * pow(sunAmount, 3.0);
            col = mix(col, cloudCol, cloud * (uHasSkyMap > 0.5 ? 0.14 : 0.34));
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
        uWindDir: this.windField.uniforms.uWindDir,
        uWindGust: this.windField.uniforms.uWindGust,
        uSunDir: { value: SUN_DIR },
        uDetail: { value: 2 },
        uDeep: { value: new THREE.Color(0x123f52) },
        uShallow: { value: new THREE.Color(0x2b7180) },
        uSkyZenith: { value: new THREE.Color(0x2c5f8f) },
        uSkyHorizon: { value: new THREE.Color(0xa9c9d8) },
        uWindTime: this.windUniform,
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
        uniform vec3 uSkyZenith;
        uniform vec3 uSkyHorizon;
        uniform vec3 uFogColor;
        uniform float uFogNear;
        uniform float uFogFar;
        uniform vec2 uEstuaryA;
        uniform vec2 uEstuaryB;
        uniform vec2 uEstuaryC;
        varying vec3 vWorld;
        ${WIND_GUST_GLSL}
        ${WIND_CLOUD_SHADOW_GLSL}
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
          float viewDist = length(cameraPosition - vWorld);
          float detailFade = exp(-viewDist * 0.004);
          // Moving normal field from layered directional waves.
          vec2 grad = vec2(0.0);
          grad += uWindDir * cos(dot(p, uWindDir) * 0.16 + t * 1.15) * 0.075 * (0.75 + 0.45 * uWindGust);
          grad += vec2(-0.45, 0.9) * cos(dot(p, vec2(-0.45, 0.9)) * 0.23 + t * 0.85) * 0.058;
          if (uDetail > 0.5) {
            grad += vec2(0.2, -1.0) * cos(dot(p, vec2(0.2, -1.0)) * 0.55 + t * 1.7) * 0.040 * detailFade;
            float n = noise(p * 0.35 + uWindDir * (t * 0.27));
            grad += vec2(n - 0.5, noise(p * 0.35 + 31.7 - vec2(t * 0.18, t * 0.12)) - 0.5) * 0.13 * detailFade;
          }
          if (uDetail > 1.5) {
            grad += vec2(1.0, -0.2) * cos(dot(p, vec2(1.0, -0.2)) * 1.35 + t * 2.6) * 0.022 * detailFade;
          }
          vec3 normal = normalize(vec3(-grad.x, 1.0, -grad.y));
          vec3 viewDir = normalize(cameraPosition - vWorld);
          float fresnel = pow(1.0 - max(dot(viewDir, normal), 0.0), 3.0);
          float radial = length(vec2((p.x - 30.0) / 600.0, (p.y + 30.0) / 580.0));
          float shore = smoothstep(1.02, 0.84, radial);
          vec3 col = mix(uDeep, uShallow, shore * 0.80 + 0.18 * noise(p * 0.02));
          col = mix(col, mix(uSkyZenith, uSkyHorizon, fresnel), 0.14 + fresnel * 0.58);
          vec3 halfDir = normalize(viewDir + uSunDir);
          float spec = pow(max(dot(normal, halfDir), 0.0), 320.0) * 2.2
                     + pow(max(dot(normal, halfDir), 0.0), 48.0) * 0.22;
          col += vec3(1.0, 0.80, 0.52) * spec;
          // Foam where the island shelf, estuary banks and quay meet water.
          float foamNoise = noise(p * 0.38 + uWindDir * (t * 0.41)) * 0.6
                          + noise(p * 1.05 - vec2(t * 0.5, 0.0)) * 0.4;
          float foamLap = sin(t * 0.7 + foamNoise * 6.2831) * 0.006;
          float foamBand = smoothstep(0.06, 0.0, abs(radial + foamLap - 0.93)) * 0.9;
          float est = min(segDist(p, uEstuaryA, uEstuaryB), segDist(p, uEstuaryB, uEstuaryC));
          foamBand += smoothstep(9.0, 2.0, abs(est - 27.0)) * 0.75;
          foamBand += smoothstep(7.0, 1.5, abs(p.y - 354.0)) * step(abs(p.x), 312.0) * 0.8;
          float foam = clamp(foamBand, 0.0, 1.0) * smoothstep(0.38, 0.72, foamNoise + foamBand * 0.35);
          col = mix(col, vec3(0.96, 0.97, 0.94), foam * 0.90);
          col *= mix(1.0, cloudShadowFactor(p), 0.55);
          float fogFactor = smoothstep(uFogNear, uFogFar, viewDist);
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

  private buildTerrain(): THREE.Group {
    const width = 1560;
    const depth = 1260;
    const segX = 232;
    const segZ = 188;
    const geometry = new THREE.PlaneGeometry(width, depth, segX, segZ);
    geometry.rotateX(-Math.PI / 2);
    geometry.translate(0, 0, -40);
    const position = geometry.attributes.position as THREE.BufferAttribute;
    const uv = geometry.attributes.uv as THREE.BufferAttribute;
    const colors = new Float32Array(position.count * 3);
    const groundData = new Float32Array(position.count * 4);
    const heights = new Float32Array(position.count);
    for (let i = 0; i < position.count; i++) {
      const x = position.getX(i);
      const z = position.getZ(i);
      heights[i] = terrainHeight(x, z);
      position.setY(i, heights[i]);
      uv.setXY(i, x / 4.1, z / 4.1);
    }
    const grass = new THREE.Color(0x3f6832);
    const dryGrass = new THREE.Color(0x64743c);
    const forestFloor = new THREE.Color(0x2e4f2c);
    const coffee = new THREE.Color(0x274a34); // cedar plantation
    const rock = new THREE.Color(0x5a6450);
    const basalt = new THREE.Color(0x46503f);
    const sand = new THREE.Color(0x5d6248); // damp shore gravel
    const mud = new THREE.Color(0x4c3c2c);
    const ash = new THREE.Color(0xdfe8ee); // snow summit
    const concrete = new THREE.Color(0x4d6b42); // paddy meadow
    const groveDark = new THREE.Color(0x224324);
    const groveOlive = new THREE.Color(0x466636);
    const groveScrub = new THREE.Color(0x5a6e3a);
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
      color.copy(grass).lerp(dryGrass, clamp(patch * 0.62 + grain * 0.20 - 0.18, 0, 1));
      // Highland forest floor and coffee estate striping.
      const forest = smoothstep(30, 54, y) * smoothstep(120, 10, z);
      color.lerp(forestFloor, forest * 0.60);
      // Large canopy patch mottling on every raised slope. The backdrop
      // massif behind the hairpin used to take the ash and rock colors
      // below and read as one smooth brown wall; grove scale patches of
      // dark forest, olive and dry scrub now break it at 40 to 90 m
      // wavelength, under the impostor planting, so even the bare
      // stretches between trees read as forested hillside.
      const grove = fbm2(x * 0.016 + 21, z * 0.016 - 13, 3);
      const groveFine = fbm2(x * 0.045 - 6, z * 0.045 + 17, 2);
      const slopeForest = smoothstep(6, 24, y) * smoothstep(0.05, 0.28, slope);
      if (y > 26 && y < 92 && x > -90 && z < -150 && z > -400) {
        const rowWarp = fbm2(x * 0.018 + 5, z * 0.018 - 9, 2) * 5.2;
        const rows = 0.5 + 0.5 * Math.sin((x * 0.55 + z * 0.83) * 0.46 + rowWarp);
        color.lerp(coffee, 0.16 + rows * 0.24);
      }
      // Village plain: damp paddy and meadow tint, no harbor apron.
      if (z > 232 && z < 356 && Math.abs(x) < 315 && y < 2.6) {
        color.lerp(concrete, 0.55);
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
      if (slope > 0.62) {
        // Strata register: contour bands follow height on cut faces so a
        // smooth slope still breaks into ledges at chase distance. Band
        // phase is warped by noise so it never reads as ruled stripes.
        const band = 0.5 + 0.5 * Math.sin(y * 0.62 + fbm2(x * 0.03, z * 0.03, 2) * 5.2);
        const strata = clamp((slope - 0.62) * 0.62, 0, 0.27) * (0.35 + band * 0.65);
        color.lerp(band > 0.58 ? rock : basalt, strata);
        if (band < 0.22) color.lerp(new THREE.Color(0x2f4a2e), strata * 0.55);
      }
      if (slope > 1.55 && y < 42) color.lerp(basalt, clamp((slope - 1.55) / 0.80, 0, 0.38));
      if (y > 126) color.lerp(ash, smoothstep(126, 162, y) * 0.72);
      // Moisture: low ground, channel banks and the harbor plain hold
      // water and read darker and cooler; dry scrub only survives on
      // high, well drained patches. This is what stops the gate hills
      // reading as one smooth tan slope in late light.
      const moisture = clamp(
        smoothstep(14, 2, y) * 0.55 + smoothstep(70, 24, channel) * 0.5 +
        (fbm2(x * 0.008 - 14, z * 0.008 + 6, 2) - 0.42) * 0.7, 0, 1);
      color.lerp(new THREE.Color(0x35603c), moisture * 0.27);
      if (slope > 0.34 && y > 8) {
        // Exposed soil and leaf litter on steeper banks, under the grove
        // mottling, so cut faces have a dirt register between grass and
        // rock instead of jumping straight to pale stone.
        color.lerp(new THREE.Color(0x4c4c34), clamp((slope - 0.34) * 0.55, 0, 0.18) *
          (0.45 + valueNoise2(x * 0.05 + 3, z * 0.05) * 0.55));
      }
      // Grove mottling last among color registers: applied before the
      // rock, basalt, moisture and soil lerps it was flattened into one
      // smooth tan wall on the coffee and hairpin slopes.
      if (slopeForest > 0) {
        if (grove < 0.5) patchColor.copy(groveDark).lerp(groveOlive, grove * 2);
        else patchColor.copy(groveOlive).lerp(groveScrub, (grove - 0.5) * 2);
        patchColor.multiplyScalar(0.68 + groveFine * 0.58);
        color.lerp(patchColor, slopeForest * 0.80);
      }
      // Baked ambient occlusion: dapple under canopy zones, darker in the
      // channel and on steep faces, so the ground never reads flat lit.
      let ao = 0.92 + grain * 0.14;
      ao *= 1 - forest * (0.08 + valueNoise2(x * 0.045, z * 0.045) * 0.14);
      ao *= 1 - clamp(slope - 0.9, 0, 0.6) * 0.12;
      if (channel < 34) ao *= 0.82;
      // Saturation preserving lift. The old lerp toward white is what
      // turned the gate hills pale khaki under the late sun.
      color.multiplyScalar(1.04);
      colors[i * 3] = color.r * ao;
      colors[i * 3 + 1] = color.g * ao;
      colors[i * 3 + 2] = color.b * ao;
      const roadDist = nearestTrackCoarse(x, z).distance;
      groundData[i * 4] = roadDist;
      groundData[i * 4 + 1] = moisture;
      groundData[i * 4 + 2] = clamp(ao, 0.42, 1.02);
      groundData[i * 4 + 3] = clamp(
        smoothstep(0.45, 1.05, slope) * 0.85
        - forest * 0.55
        - smoothstep(46, 18, channel) * 0.35,
        -1, 1
      );
    }
    geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    geometry.setAttribute("aGround", new THREE.BufferAttribute(groundData, 4));
    geometry.computeVertexNormals();
    const material = this.surfaceMaterial(this.textures.ground, 0.98, 0.7);
    material.vertexColors = true;
    applyGroundBlend(material, this.sliceTextures.groundLayers, {
      kind: "ground", mode: "biome", data: true
    });
    applyCloudShadow(material, this.windField, 0.8);
    // Sector tiles sharing one attribute set: frustum culling drops
    // most of the 87k triangle sheet per frame instead of submitting
    // the whole island. Tile borders share vertices, so no seams.
    const group = new THREE.Group();
    group.name = "TerrainTiles";
    const tilesX = 4;
    const tilesZ = 4;
    for (let tz = 0; tz < tilesZ; tz++) {
      for (let tx = 0; tx < tilesX; tx++) {
        const x0 = Math.floor(tx * segX / tilesX);
        const x1 = Math.floor((tx + 1) * segX / tilesX);
        const z0 = Math.floor(tz * segZ / tilesZ);
        const z1 = Math.floor((tz + 1) * segZ / tilesZ);
        const tileIndices: number[] = [];
        for (let gz = z0; gz < z1; gz++) {
          for (let gx = x0; gx < x1; gx++) {
            const a = gz * row + gx;
            const b = a + 1;
            const cNext = a + row;
            const d = cNext + 1;
            tileIndices.push(a, cNext, b, b, cNext, d);
          }
        }
        const tileGeo = new THREE.BufferGeometry();
        tileGeo.setAttribute("position", geometry.attributes.position);
        tileGeo.setAttribute("uv", geometry.attributes.uv);
        tileGeo.setAttribute("color", geometry.attributes.color);
        tileGeo.setAttribute("aGround", geometry.attributes.aGround);
        tileGeo.setAttribute("normal", geometry.attributes.normal);
        tileGeo.setIndex(tileIndices);
        tileGeo.boundingSphere = tileBoundingSphere(geometry, tileIndices);
        const tile = new THREE.Mesh(tileGeo, material);
        tile.name = `terrain-tile-${tx}-${tz}`;
        tile.receiveShadow = true;
        tile.castShadow = false;
        tile.frustumCulled = true;
        group.add(tile);
      }
    }
    return group;
  }

  /** Dual scale asphalt: micro aggregate tile from the surface set
   * plus a macro world space variation (patch tone, tar seams, damp
   * sheen) at about 35 m so the ribbon never reads as one repeated
   * tile at chase distance. No new textures. */
  private applyDualScaleAsphalt(material: THREE.MeshStandardMaterial): void {
    const previousCompile = material.onBeforeCompile;
    const previousKey = material.customProgramCacheKey;
    material.onBeforeCompile = (shader, renderer) => {
      previousCompile.call(material, shader, renderer);
      if (!shader.vertexShader.includes("vRoadWorldPos")) {
        shader.vertexShader = shader.vertexShader
          .replace("#include <common>",
            "#include <common>\nvarying vec3 vRoadWorldPos;")
          .replace("#include <worldpos_vertex>",
            "#include <worldpos_vertex>\nvRoadWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;");
      }
      if (!shader.fragmentShader.includes("roadMacro")) {
        shader.fragmentShader = shader.fragmentShader
          .replace("#include <common>", `#include <common>
            varying vec3 vRoadWorldPos;
            float roadHash(vec2 p) {
              return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
            }
            float roadNoise(vec2 p) {
              vec2 i = floor(p);
              vec2 f = fract(p);
              vec2 u = f * f * (3.0 - 2.0 * f);
              return mix(mix(roadHash(i), roadHash(i + vec2(1.0, 0.0)), u.x),
                mix(roadHash(i + vec2(0.0, 1.0)), roadHash(i + vec2(1.0, 1.0)), u.x), u.y);
            }
            float roadMacro(vec2 xz) {
              return roadNoise(xz / 35.0) * 0.65 + roadNoise(xz / 9.0 + 7.0) * 0.35;
            }`)
          .replace("#include <color_fragment>", `#include <color_fragment>
            {
              float macro = roadMacro(vRoadWorldPos.xz);
              float micro = roadHash(floor(vRoadWorldPos.xz * 14.0));
              float seam = smoothstep(0.94, 1.0,
                sin((vRoadWorldPos.x + vRoadWorldPos.z) * 0.5236));
              diffuseColor.rgb *= 0.90 + macro * 0.20;
              diffuseColor.rgb *= 0.96 + micro * 0.08;
              diffuseColor.rgb *= 1.0 - seam * 0.18;
            }`)
          .replace("#include <roughnessmap_fragment>",
            `#include <roughnessmap_fragment>
            roughnessFactor = clamp(roughnessFactor
              - smoothstep(0.62, 0.85, roadMacro(vRoadWorldPos.xz + 31.0)) * 0.22,
              0.35, 1.0);`);
      }
    };
    material.customProgramCacheKey = () =>
      `${previousKey ? previousKey.call(material) : material.type}|dualScaleAsphalt`;
    material.needsUpdate = true;
  }

  private roadHeightAt(sample: TrackSample, offset: number): number {
    return sampleRoadHeight(sample, offset);
  }

  private buildRoad(): void {
    const offsets = [-8.6, -7.4, -6.4, -5.9, -5.55, -4.6, -3.6, -3.4, -2.35, -1.95, -1.7, -0.85, 0, 0.85, 1.7, 1.95, 2.35, 3.4, 3.6, 4.6, 5.55, 5.9, 6.4, 7.4, 8.6];
    const segments: Array<{
      a: number; b: number; set: SurfaceSet; normal: number; tile: number;
    }> = [
      { a: 0, b: BRIDGE_A, set: this.textures.asphalt, normal: 0.8, tile: 2.6 },
      { a: BRIDGE_A, b: BRIDGE_B, set: this.textures.concrete, normal: 0.7, tile: 3.4 },
      { a: BRIDGE_B, b: 0.47, set: this.textures.asphalt, normal: 0.8, tile: 2.6 },
      { a: 0.47, b: 0.575, set: this.textures.gravel, normal: 0.55, tile: 2.4 },
      { a: 0.575, b: 0.705, set: this.textures.asphalt, normal: 0.8, tile: 2.6 },
      { a: 0.705, b: 0.775, set: this.textures.dirt, normal: 0.8, tile: 2.8 },
      { a: 0.775, b: 1, set: this.textures.asphalt, normal: 0.8, tile: 2.6 }
    ];
    const materials = new Map<SurfaceSet, THREE.MeshStandardMaterial>();
    for (const segment of segments) {
      if (!materials.has(segment.set)) {
        const material = this.surfaceMaterial(segment.set, 1.0, segment.normal);
        material.envMapIntensity = 0.52;
        material.vertexColors = true;
        // Asphalt reads dark and cool under the late sun; gravel and dirt
        // keep their warm tone but lose the pale wash.
        if (segment.set === this.textures.asphalt) material.color.setRGB(0.82, 0.84, 0.86);
        else if (segment.set === this.textures.concrete) material.color.setRGB(0.92, 0.93, 0.92);
        else if (segment.set === this.textures.gravel) material.color.setRGB(0.80, 0.78, 0.73);
        else material.color.setRGB(0.78, 0.75, 0.69);
        material.polygonOffset = true;
        material.polygonOffsetFactor = -2;
        material.polygonOffsetUnits = -2;
        applyCloudShadow(material, this.windField, 0.62);
        if (segment.set === this.textures.asphalt
          || segment.set === this.textures.concrete) {
          this.applyDualScaleAsphalt(material);
        }
        materials.set(segment.set, material);
      }
      const startIndex = Math.round(segment.a * TRACK_SAMPLES.length);
      const endIndex = Math.round(segment.b * TRACK_SAMPLES.length);
      const step = 2;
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
        const forest = fraction > 0.28 && fraction < 0.74 ? 1 : gateWeight(fraction) > 0.5 ? 0.55 : 0;
        for (let cIdx = 0; cIdx < cols; cIdx++) {
          const offset = offsets[cIdx];
          const i = r * cols + cIdx;
          positions[i * 3] = sample.x + sample.nx * offset;
          positions[i * 3 + 1] = this.roadHeightAt(sample, offset);
          positions[i * 3 + 2] = sample.z + sample.nz * offset;
          // Physical tile UV. The retired strip texture mirrored a
          // photograph every 3.7 m across the ribbon and ruled
          // symmetry axes down the road; the seamless nature pack
          // now repeats at its authored metre scale instead.
          uvs[i * 2] = offset / segment.tile;
          uvs[i * 2 + 1] = s / segment.tile;
          // Vertex AO at the edges, polish in the wheel bands, patch tint
          // drift along the lap and baked canopy dapple in forest sections.
          const abs = Math.abs(offset);
          let shade = 1
            - smoothstep(6.2, 8.6, abs) * 0.16
            - Math.exp(-(((abs - 1.7) / 0.85) ** 2)) * 0.025;
          shade *= 0.96 + valueNoise2(s * 0.045, offset * 0.4) * 0.07
            + (valueNoise2(s * 0.21 + 9, offset * 0.9) - 0.5) * 0.035;
          if (forest) {
            const dapple = valueNoise2(s * 0.055 + 4.2, offset * 0.5 - 2.0);
            shade *= 0.88 + smoothstep(0.32, 0.72, dapple) * 0.13;
          }
          // Warm gravel shoulder band outside the edge line so the
          // ribbon separates from the dark apron at chase distance.
          const shoulder = smoothstep(5.9, 7.1, abs)
            * (1 - smoothstep(7.5, 8.6, abs))
            * (0.55 + valueNoise2(s * 0.08, offset) * 0.7);
          colors[i * 3] = shade * (1 + shoulder * 0.14);
          colors[i * 3 + 1] = shade * (1 + shoulder * 0.07);
          colors[i * 3 + 2] = shade * (0.995 - shoulder * 0.03);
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
      // Row chunk tiles sharing attributes so only nearby ribbon
      // submits. About 90 rows (240 m) per tile.
      const rowsPerTile = 90;
      for (let r0 = 0; r0 < rows - 1; r0 += rowsPerTile) {
        const r1 = Math.min(rows - 1, r0 + rowsPerTile);
        const tileIndices: number[] = [];
        for (let r = r0; r < r1; r++) {
          for (let cIdx = 0; cIdx < cols - 1; cIdx++) {
            const a = r * cols + cIdx;
            const b = a + 1;
            const cNext = a + cols;
            const d = cNext + 1;
            tileIndices.push(a, b, cNext, b, d, cNext);
          }
        }
        const tileGeo = new THREE.BufferGeometry();
        tileGeo.setAttribute("position", geometry.attributes.position);
        tileGeo.setAttribute("uv", geometry.attributes.uv);
        tileGeo.setAttribute("color", geometry.attributes.color);
        tileGeo.setAttribute("normal", geometry.attributes.normal);
        tileGeo.setIndex(tileIndices);
        tileGeo.boundingSphere = tileBoundingSphere(geometry, tileIndices);
        const road = new THREE.Mesh(tileGeo,
          materials.get(segment.set) as THREE.MeshStandardMaterial);
        road.name = `road-tile-${segment.a.toFixed(3)}-${r0}`;
        road.receiveShadow = true;
        road.castShadow = false;
        road.frustumCulled = true;
        this.group.add(road);
      }
    }
    this.buildApron();
    this.buildRetainingWalls();
    this.buildRoadDecals();
  }

  // Graded shoulder apron stitching the ribbon into the terrain on both
  // sides, skipped across the bridge span where the deck stands free.
  private buildApron(): void {
    const sideOffsets = [
      [-16, -14, -12.5, -11, -10, -9.2, -8.4, -7.8, -7.3],
      [7.3, 7.8, 8.4, 9.2, 10, 11, 12.5, 14, 16]
    ];
    const step = 4;
    const rows = Math.floor(TRACK_SAMPLES.length / step) + 1;
    const colsPerSide = sideOffsets[0].length;
    const totalCols = colsPerSide * 2;
    const positions = new Float32Array(rows * totalCols * 3);
    const uvs = new Float32Array(rows * totalCols * 2);
    const colors = new Float32Array(rows * totalCols * 3);
    const groundData = new Float32Array(rows * totalCols * 4);
    const indices: number[] = [];
    const dirt = new THREE.Color(0x63543e);
    const dry = new THREE.Color(0x5d7046);
    const grass = new THREE.Color(0x496f3c);
    const gravelTint = new THREE.Color(0x57503f);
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
          else if (abs < 11) y = Math.min(Math.max(groundY + 0.05, roadY - 0.85), roadY + 0.22);
          else y = groundY + 0.05;
          const i = r * totalCols + side * colsPerSide + cIdx;
          positions[i * 3] = x;
          positions[i * 3 + 1] = y;
          positions[i * 3 + 2] = z;
          uvs[i * 2] = x / 6;
          uvs[i * 2 + 1] = z / 6;
          const parcel = fbm2(x * 0.055 + 4, z * 0.055 - 8, 3);
          const dryWeight = smoothstep(8.2, 11.4, abs + (parcel - 0.5) * 3.2);
          const grassWeight = smoothstep(10.4, 14.2, abs + (parcel - 0.5) * 4.0);
          color.copy(dirt).lerp(dry, dryWeight).lerp(grass, grassWeight);
          if (fraction > 0.47 && fraction < 0.575) {
            color.lerp(gravelTint, 0.72);
          }
          const drainage = Math.exp(-(((abs - 9.5) / 0.85) ** 2));
          color.multiplyScalar(1 - drainage * 0.28);
          color.lerp(new THREE.Color(0x3d5c34),
            Math.exp(-(((abs - 12.1) / 1.5) ** 2)) * 0.34);
          const variation = 0.88 + valueNoise2(x * 0.08, z * 0.08) * 0.22;
          colors[i * 3] = color.r * variation;
          colors[i * 3 + 1] = color.g * variation;
          colors[i * 3 + 2] = color.b * variation;
          groundData[i * 4] = abs;
          groundData[i * 4 + 1] = clamp(
            0.34 + drainage * 0.48 + grassWeight * 0.18
            + (parcel - 0.5) * 0.24, 0, 1);
          groundData[i * 4 + 2] = clamp(
            0.88 + parcel * 0.14 - drainage * 0.16, 0.55, 1.02);
          groundData[i * 4 + 3] = clamp(
            (1 - grassWeight) * 0.55 - grassWeight * 0.45, -1, 1);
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
    geometry.setAttribute("aGround", new THREE.BufferAttribute(groundData, 4));
    geometry.setIndex(indices);
    geometry.computeVertexNormals();
    const material = this.surfaceMaterial(this.textures.ground, 0.98, 0.8);
    material.vertexColors = true;
    applyGroundBlend(material, this.sliceTextures.groundLayers, {
      kind: "ground", mode: "biome", data: true
    });
    material.polygonOffset = true;
    material.polygonOffsetFactor = -1;
    material.polygonOffsetUnits = -1;
    const apronRowsPerTile = 60;
    for (let r0 = 0; r0 < rows - 1; r0 += apronRowsPerTile) {
      const r1 = Math.min(rows - 1, r0 + apronRowsPerTile);
      const tileIndices: number[] = [];
      for (let r = r0; r < r1; r++) {
        const fraction = ((r * step) % TRACK_SAMPLES.length) / TRACK_SAMPLES.length;
        const nextFraction = ((r + 1) * step) / TRACK_SAMPLES.length;
        const inBridge = (f: number): boolean =>
          f > BRIDGE_A + 0.004 && f < BRIDGE_B - 0.004;
        if (inBridge(fraction) || inBridge(nextFraction % 1)) continue;
        for (let side = 0; side < 2; side++) {
          for (let cIdx = 0; cIdx < colsPerSide - 1; cIdx++) {
            const a = r * totalCols + side * colsPerSide + cIdx;
            const b = a + 1;
            const cNext = a + totalCols;
            const d = cNext + 1;
            tileIndices.push(a, b, cNext, b, d, cNext);
          }
        }
      }
      if (tileIndices.length === 0) continue;
      const tileGeo = new THREE.BufferGeometry();
      tileGeo.setAttribute("position", geometry.attributes.position);
      tileGeo.setAttribute("uv", geometry.attributes.uv);
      tileGeo.setAttribute("color", geometry.attributes.color);
      tileGeo.setAttribute("aGround", geometry.attributes.aGround);
      tileGeo.setAttribute("normal", geometry.attributes.normal);
      tileGeo.setIndex(tileIndices);
      tileGeo.boundingSphere = tileBoundingSphere(geometry, tileIndices);
      const apron = new THREE.Mesh(tileGeo, material);
      apron.name = `apron-tile-${r0}`;
      apron.receiveShadow = true;
      apron.castShadow = false;
      apron.frustumCulled = true;
      this.group.add(apron);
    }
  }

  // Basalt retaining walls where the road is cut into the hillside or
  // built up on fill above a drop. The 0.9.0 wall was one flat
  // vertical strip with a ruled top edge, the single most block-like
  // surface on the lap. It now has a talus toe, a battered mid face,
  // a broken top edge and a cap that turns back into the hillside,
  // with moisture, moss and baked AO carried in vertex data through
  // the same photographic ground blend as the gate corridor.
  private buildRetainingWalls(): void {
    const positions: number[] = [];
    const uvs: number[] = [];
    const colors: number[] = [];
    const groundData: number[] = [];
    const indices: number[] = [];
    const step = 2;
    // Profile from road side to hillside: lateral offset from the
    // wall line, height fraction, moisture, AO and tint.
    const profile = [
      { out: -1.25, h: -0.04, moisture: 0.86, ao: 0.62, tint: [0.42, 0.46, 0.36] },
      { out: -0.35, h: 0.0, moisture: 0.80, ao: 0.70, tint: [0.50, 0.52, 0.42] },
      { out: 0.0, h: 0.34, moisture: 0.62, ao: 0.82, tint: [0.62, 0.62, 0.54] },
      { out: 0.22, h: 0.68, moisture: 0.48, ao: 0.90, tint: [0.70, 0.69, 0.60] },
      { out: 0.42, h: 1.0, moisture: 0.36, ao: 0.97, tint: [0.76, 0.74, 0.64] },
      { out: 1.15, h: 1.04, moisture: 0.30, ao: 1.0, tint: [0.58, 0.64, 0.48] }
    ] as const;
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
        const onCoffee = fraction > 0.358 && fraction < 0.492;
        let bottom = 0;
        let top = 0;
        let offset = side * 9.1;
        if (!onBridge && !onHarbor && !onCoffee && probeY > sample.y + 2.1) {
          bottom = sample.y - 0.55;
          top = Math.min(probeY + 0.25, sample.y + 2.6);
        } else if (!onBridge && !onHarbor && !onCoffee && probeY < sample.y - 3.4 && sample.y > 16) {
          offset = side * 8.8;
          bottom = probeY - 0.6;
          top = sample.y - 0.12;
        } else {
          prevRow = -1;
          continue;
        }
        const sDist = fraction * TRACK_LENGTH;
        const topBreak = (valueNoise2(sDist * 0.11, side * 4.7) - 0.5) * 0.34
          + (valueNoise2(sDist * 0.035, side * 8.1) - 0.5) * 0.42;
        const rowIndex = positions.length / 3;
        for (const point of profile) {
          const lateral = offset + side * point.out
            + side * (valueNoise2(sDist * 0.07 + point.h * 3, side * 2.9) - 0.5) * 0.22;
          const x = sample.x + sample.nx * lateral;
          const z = sample.z + sample.nz * lateral;
          const y = bottom + (top - bottom) * point.h
            + (point.h > 0.9 ? topBreak : topBreak * point.h * 0.35);
          positions.push(x, y, z);
          uvs.push(sDist / 5, y / 2.4);
          const tone = 0.88 + valueNoise2(x * 0.13, z * 0.13) * 0.24;
          colors.push(
            point.tint[0] * tone,
            point.tint[1] * tone,
            point.tint[2] * tone
          );
          groundData.push(
            Math.abs(lateral),
            point.moisture,
            point.ao,
            0.72
          );
        }
        if (prevRow >= 0) {
          for (let cIdx = 0; cIdx < profile.length - 1; cIdx++) {
            const a = prevRow + cIdx;
            const b = a + 1;
            const cNext = rowIndex + cIdx;
            const d = cNext + 1;
            if (side > 0) indices.push(a, b, cNext, b, d, cNext);
            else indices.push(a, cNext, b, b, cNext, d);
          }
        }
        prevRow = rowIndex;
      }
    }
    if (indices.length === 0) return;
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(positions), 3));
    geometry.setAttribute("uv", new THREE.BufferAttribute(new Float32Array(uvs), 2));
    geometry.setAttribute("color", new THREE.BufferAttribute(new Float32Array(colors), 3));
    geometry.setAttribute("aGround", new THREE.BufferAttribute(new Float32Array(groundData), 4));
    geometry.setIndex(indices);
    geometry.computeVertexNormals();
    const material = this.surfaceMaterial(this.textures.basalt, 0.97, 1.1);
    material.vertexColors = true;
    material.side = THREE.DoubleSide;
    applyGroundBlend(material, this.sliceTextures.groundLayers, {
      kind: "basalt", mode: "tint", data: true
    });
    const walls = new THREE.Mesh(geometry, material);
    walls.name = "retaining-walls";
    walls.castShadow = false;
    walls.receiveShadow = true;
    this.group.add(walls);
  }

  // Sector paint, repair patches, cracks and puddle sheen laid over
  // the ribbon. Inside the road relief corridors the relief carries
  // its own worn checker, grid slots, patches, cracks and puddles, so
  // these flat quads are suppressed there; stacking both generations
  // read as square checker and patch cards in the garage foreground.
  // With relief=0 the old checker and grid return as the fallback.
  private buildRoadDecals(): void {
    const reliefOn = typeof location === "undefined"
      || !location.search.includes("relief=0");
    const rng = mulberry(777001);
    const paintBatch = new GeoBatch();
    const patchBatch = new GeoBatch();
    const crackBatch = new GeoBatch();
    const puddleBatch = new GeoBatch();
    const white = new THREE.Color(0x655f52);
    const black = new THREE.Color(0x2b2e30);
    // Segmented and sampled per vertex, never a flat yaw only plane:
    // on the pass grade a level 8 m marking quad floated almost a
    // metre at the uphill end. w runs along the road, d across it.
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
      const geo = segmentedRoadQuadGeo(
        sampleAtDistance, sample.s, offset, w, d, lift, { uvRect });
      batch.add(geo, undefined, color);
    };
    // Checker strip and grid slots, fallback only. The relief paints
    // the worn profile hugging versions inside its garage corridor.
    if (!reliefOn) {
    for (let row = 0; row < 2; row++) {
      const sample = sampleAtDistance((row - 1) * 0.45);
      for (let cIdx = 0; cIdx < 24; cIdx++) {
        const offset = -5.175 + cIdx * 0.45;
        const base = (row + cIdx) % 2 ? black : white;
        const worn = base.clone().multiplyScalar(0.36 + rng() * 0.22);
        flatQuad(paintBatch, sample, offset, 0.45, 0.45, worn, 0.04);
      }
    }
    // Grid slots behind the line, staggered pairs with worn outlines.
    for (let slot = 0; slot < 6; slot++) {
      const sample = sampleAtDistance(-9 - slot * 7.5);
      const offset = slot % 2 ? 2.1 : -2.1;
      flatQuad(paintBatch, sample, offset - 1.15, 5.2, 0.10, white, 0.03);
      flatQuad(paintBatch, sample, offset + 1.15, 5.2, 0.10, white, 0.03);
      const front = sampleAtDistance(-9 - slot * 7.5 + 2.6);
      flatQuad(paintBatch, front, offset, 0.13, 2.45, white, 0.03);
    }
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
      if (reliefOn && inRoadReliefCorridor(fraction)) continue;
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
      if (reliefOn && inRoadReliefCorridor(fraction)) continue;
      const sample = sampleAtFraction(fraction);
      // Bent onto the surface per vertex and tinted true white: the
      // shared worn paint tint multiplied the authored sky colours
      // down to mud, and a level fan floated over bank and grade.
      puddleBatch.add(
        conformRoadDecalGeo(
          puddleGeo(radius * 0.62, Math.floor(fraction * 10000)),
          sampleAtDistance, sample.s, offset, 0.012),
        undefined, new THREE.Color(1, 1, 1));
    }
    // Japanese prefectural markings outside the relief corridors:
    // continuous white edge lines, dashed white centre on village
    // and coast straights, solid yellow centre through the touge
    // pass and high curvature sectors. Sector batches cull by
    // frustum. Gravel and dirt sectors stay unpainted.
    {
      const markingBatches: GeoBatch[] = Array.from(
        { length: 8 }, () => new GeoBatch());
      const edgeWhite = new THREE.Color(0.80, 0.79, 0.74);
      const centreYellow = new THREE.Color(0.82, 0.58, 0.14);
      const stepSamples = 6;
      const segLen = TRACK_LENGTH / TRACK_SAMPLES.length * stepSamples;
      for (let i = 0; i < TRACK_SAMPLES.length; i += stepSamples) {
        const sample = TRACK_SAMPLES[i];
        const fraction = sample.s / TRACK_LENGTH;
        if (reliefOn && inRoadReliefCorridor(fraction)) continue;
        if (fraction > 0.47 && fraction < 0.575) continue;
        if (fraction > 0.705 && fraction < 0.775) continue;
        const batch = markingBatches[Math.floor(fraction * 8) % 8];
        const mid = TRACK_SAMPLES[(i + stepSamples / 2) % TRACK_SAMPLES.length];
        flatQuad(batch, mid, -5.25, segLen + 0.15, 0.15, edgeWhite, 0.032);
        flatQuad(batch, mid, 5.25, segLen + 0.15, 0.15, edgeWhite, 0.032);
        const pass = (fraction > 0.34 && fraction < 0.74)
          || Math.abs(sample.curvature) > 0.0042;
        if (pass) {
          flatQuad(batch, mid, 0, segLen + 0.15, 0.15, centreYellow, 0.034);
        } else if (Math.floor(sample.s / 9) % 2 === 0) {
          flatQuad(batch, mid, 0, 3.2, 0.15, edgeWhite, 0.034);
        }
      }
      const markingMaterial = new THREE.MeshStandardMaterial({
        vertexColors: true, roughness: 0.78, metalness: 0,
        polygonOffset: true, polygonOffsetFactor: -3, polygonOffsetUnits: -3
      });
      markingBatches.forEach((batch, index) => {
        if (batch.empty) return;
        const mesh = new THREE.Mesh(batch.build(), markingMaterial);
        mesh.name = `road-markings-${index}`;
        mesh.receiveShadow = true;
        mesh.frustumCulled = true;
        this.group.add(mesh);
      });
    }
    const paintMaterial = new THREE.MeshStandardMaterial({
      vertexColors: true, roughness: 0.82, metalness: 0,
      polygonOffset: true, polygonOffsetFactor: -3, polygonOffsetUnits: -3
    });
    const paint = new THREE.Mesh(paintBatch.build(), paintMaterial);
    paint.name = "road-paint";
    paint.receiveShadow = true;
    this.group.add(paint);
    const patchMaterial = new THREE.MeshStandardMaterial({
      map: this.textures.patch, roughness: 0.9, metalness: 0,
      transparent: true, opacity: 0.30, depthWrite: false,
      polygonOffset: true, polygonOffsetFactor: -3, polygonOffsetUnits: -3
    });
    const patches = new THREE.Mesh(patchBatch.build(), patchMaterial);
    patches.name = "road-patches";
    patches.receiveShadow = true;
    this.group.add(patches);
    const crackMaterial = new THREE.MeshStandardMaterial({
      map: this.textures.crack, transparent: true, roughness: 0.95, metalness: 0,
      depthWrite: false, polygonOffset: true, polygonOffsetFactor: -4, polygonOffsetUnits: -4
    });
    const cracks = new THREE.Mesh(crackBatch.build(), crackMaterial);
    cracks.name = "road-cracks";
    cracks.renderOrder = 1;
    this.group.add(cracks);
    const puddles = new THREE.Mesh(puddleBatch.build(), this.puddleMaterial);
    puddles.name = "road-puddles";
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
        facadeBatch: new GeoBatch(),
        roofBatch: new GeoBatch(),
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
      const capacity = options.quality
        ? Math.ceil(list.length * (options.quality === "grass" ? 1.8 : 1.55))
        : list.length;
      const mesh = new THREE.InstancedMesh(geo, material, capacity);
      for (let i = 0; i < capacity; i++) {
        const spec = list[i % list.length];
        const extra = i >= list.length;
        const seed = Math.sin((i + 1) * 127.1 + chunkIndex * 311.7) * 43758.5453;
        const frac = seed - Math.floor(seed);
        const angle = frac * Math.PI * 2;
        const spread = extra ? (options.quality === "grass" ? 0.38 : 1.65) : 0;
        euler.set(0, spec.rot + (extra ? angle : 0), 0);
        quaternion.setFromEuler(euler);
        position.set(spec.x + Math.cos(angle) * spread, spec.y, spec.z + Math.sin(angle) * spread);
        const shrink = extra ? 0.78 + frac * 0.18 : 1;
        scale.set(spec.scale * shrink, (spec.scaleY ?? spec.scale) * shrink, spec.scale * shrink);
        matrix.compose(position, quaternion, scale);
        mesh.setMatrixAt(i, matrix);
        mesh.setColorAt(i, spec.color ?? white);
      }
      mesh.count = list.length;
      mesh.name = `world-instanced-${chunkIndex}`;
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
      if (options.quality) this.qualityMeshes.push({ mesh, full: list.length, capacity, kind: options.quality });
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
    const targets = { broadleaf: 980, pine: 1240, palm: 0, shrub: 1650, coffee: 0, rock: 620, basalt: 220 };

    const pushTree = (list: InstanceSpec[], x: number, y: number, z: number, scale: number, scaleY: number, chunk: number, contactRadius: number, tintScale = 1, priority = 0, haze = 0): void => {
      // Olive instance tint with wide per tree variation. The old dark
      // tint multiplied by card vertex shade and a backlit sun collapsed
      // crowns to black silhouettes; this range keeps shadow sides
      // readable while warm and cool trees still separate. Haze lerps
      // distant slope trees toward cool blue green, a baked aerial
      // perspective the fog range is too far to give the backdrop hill.
      const color = tint.setRGB(
        (0.84 + rng() * 0.16) * tintScale,
        (0.92 + rng() * 0.14) * tintScale,
        (0.76 + rng() * 0.14) * tintScale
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
      attempts < 72000
    ) {
      attempts++;
      const x = -580 + rng() * 1160;
      const z = -500 + rng() * 920;
      const near = nearestTrackCoarse(x, z);
      // Road margin: trunk clear of the corridor plus crown overhang,
      // estuary shore and sea rejected, steep faces rejected. The old
      // scatter checked none of slope, water or margin, so card trees
      // stood in the channel and pasted on cliff faces.
      if (near.distance < near.sample.corridorHalf + 3.4 ||
        near.distance > 270) continue;
      if (estuaryDistance(x, z) < 38) continue;
      if (z > 228 && Math.abs(x) < 325) continue; // harbor working apron
      const y = terrainHeight(x, z);
      if (y < 1.1) continue;
      if (terrainSlope(x, z) > 0.85) continue;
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
      if (coastal && y < 27 && broadleaf.length < targets.broadleaf && roll < 0.30) {
        // Japan identity: village and coast crowns are broadleaf,
        // never palm.
        const scale = 0.82 + rng() * 0.48;
        pushTree(broadleaf, x, y, z, scale, scale * (0.94 + rng() * 0.12), chunk, 3.2);
      } else if ((highland || y > 44) && pine.length < targets.pine && roll < 0.52) {
        const scale = 0.8 + rng() * 0.55;
        pushTree(pine, x, y, z, scale * 0.94, scale * (0.94 + rng() * 0.12), chunk, 3.1, 0.92);
      } else if (y < 74 && broadleaf.length < targets.broadleaf && roll < 0.74) {
        const scale = 0.82 + rng() * 0.52;
        pushTree(broadleaf, x, y, z, scale, scale * (0.94 + rng() * 0.12), chunk, 3.4);
      } else if (fraction > 0.38 && fraction < 0.62 && shrub.length < targets.shrub && roll < 0.82) {
        // Japan identity: pass understorey is fern and shrub, never
        // coffee.
        const scale = 0.85 + rng() * 0.6;
        shrub.push({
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
        const scale = 0.5 + rng() * 0.9;
        basalt.push({
          x, y: y - 0.3, z, scale, scaleY: scale * (0.62 + rng() * 0.42),
          rot: rng() * Math.PI * 2, chunk,
          color: tint.setRGB(0.40 + rng() * 0.14, 0.38 + rng() * 0.12, 0.34 + rng() * 0.10).clone()
        });
      } else if (rock.length < targets.rock) {
        const scale = 0.5 + rng() * 1.9;
        rock.push({
          x, y: y - 0.12, z, scale, scaleY: scale * (0.6 + rng() * 0.6), rot: rng() * Math.PI * 2, chunk,
          color: tint.setRGB(0.60 + rng() * 0.16, 0.58 + rng() * 0.14, 0.53 + rng() * 0.12).clone()
        });
      }
    }

    // Hero planting that frames the spawn view and the lighthouse hairpin:
    // palms and broadleaf near the start straight, pines and basalt around
    // the lighthouse spur, shade trees over the harbor village street.
    const heroSpots: Array<{ fraction: number; offset: number; kind: "broadleaf" | "pine" }> = [
      { fraction: 0.985, offset: -17, kind: "broadleaf" },
      { fraction: 0.995, offset: 19, kind: "broadleaf" },
      { fraction: 0.012, offset: -16, kind: "broadleaf" },
      { fraction: 0.028, offset: -19, kind: "broadleaf" },
      { fraction: 0.052, offset: 17, kind: "broadleaf" },
      { fraction: 0.075, offset: -18, kind: "broadleaf" },
      { fraction: 0.585, offset: lighthouseSide * 20, kind: "pine" },
      { fraction: 0.622, offset: lighthouseSide * 22, kind: "pine" },
      { fraction: 0.605, offset: -lighthouseSide * 17, kind: "pine" },
      { fraction: 0.575, offset: -lighthouseSide * 18, kind: "broadleaf" },
      { fraction: 0.64, offset: lighthouseSide * 19, kind: "pine" },
      { fraction: 0.88, offset: 16, kind: "broadleaf" },
      { fraction: 0.92, offset: -17, kind: "broadleaf" },
      { fraction: 0.955, offset: 18, kind: "broadleaf" }
    ];
    for (const spot of heroSpots) {
      const sample = sampleAtFraction(spot.fraction);
      const x = sample.x + sample.nx * spot.offset;
      const z = sample.z + sample.nz * spot.offset;
      const y = terrainHeight(x, z);
      if (y < 1.1 || terrainSlope(x, z) > 0.8 ||
        estuaryDistance(x, z) < 36) continue;
      const chunk = chunkOfFraction(spot.fraction);
      const scale = 1.05 + rng() * 0.3;
      if (spot.kind === "pine") pushTree(pine, x, y, z, scale * 0.94, scale * 1.02, chunk, 3.1, 0.92, 2);
      else pushTree(broadleaf, x, y, z, scale, scale, chunk, 3.4, 1, 2);
    }

    // Coffee estate rows on contour terraces through the highland section,
    // with dirt strips and end posts merged into the chunk prop batch.
    const coffeeRows: InstanceSpec[] = [];
    const postColor = new THREE.Color(0x54402c);
    const dirtColor = new THREE.Color(0x3d4a33);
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
            // No mini whole tree card pines on the tread: at 0.34
            // scale the pine texture read as a toy Christmas cone on
            // the cliff. Authored terrace trees and branch saplings
            // carry the tread planting in the shared language.
            this.suppressIdentity("coffeeRowPlant");
            if (!this.suppressOldCore("coffeeDirtStrip", fraction, hx, hz)) {
              batch.addBox(6.3, 0.14, 3.1, hx, hy - 0.02, hz, dirtColor, -sample.heading);
            }
          }
          for (const end of [-23, 23]) {
            const px = cx + sample.tx * end;
            const pz = cz + sample.tz * end;
            if (this.suppressOldCore("coffeePost", fraction, px, pz)) continue;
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
    for (let i = 0; i < 22000; i++) {
      const sample = TRACK_SAMPLES[Math.floor(rng() * TRACK_SAMPLES.length)];
      const fraction = sample.s / TRACK_LENGTH;
      if (fraction > BRIDGE_A - 0.005 && fraction < BRIDGE_B + 0.005) continue;
      if (inHairpinSlice(fraction)) continue;
      const side = rng() < 0.5 ? -1 : 1;
      const offset = side * (8.0 + Math.pow(rng(), 1.9) * 13);
      const x = sample.x + sample.nx * offset + (rng() - 0.5) * 4;
      const z = sample.z + sample.nz * offset + (rng() - 0.5) * 4;
      if (z > 232 && Math.abs(x) < 320) continue;
      if (nearestTrackCoarse(x, z).distance < 8.1) continue;
      const y = terrainHeight(x, z);
      if (y < 0.6) continue;
      const grassScale = 0.42 + rng() * 0.34;
      grass.push({
        x, y: y - 0.03, z, scale: grassScale, scaleY: grassScale * (0.72 + rng() * 0.5),
        rot: rng() * Math.PI * 2, chunk: chunkOfFraction(fraction),
        color: tint.setRGB(0.76 + rng() * 0.28, 0.90 + rng() * 0.24, 0.58 + rng() * 0.20).clone()
      });
    }
    for (let i = 0; i < 1700; i++) {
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
        x, y: y - 0.02, z, scale: 0.55 + rng() * 0.45, rot: rng() * Math.PI * 2,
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
        if (nearestTrackCoarse(x, z).distance <
          sample.corridorHalf + 3.2) return;
        const y = terrainHeight(x, z);
        if (y < 1.1 || y - sample.y > 20 || sample.y - y > 22) return;
        if (terrainSlope(x, z) > 0.88 || estuaryDistance(x, z) < 36) return;
        // Keep the lighthouse readable from the hairpin approach.
        if (fraction > 0.578 && fraction < 0.632 && side === lighthouseSide && offsetDist < 27) return;
        if (Math.hypot(x - LIGHTHOUSE_POS.x, z - LIGHTHOUSE_POS.z) < 19) return;
        const chunk = chunkOfFraction(fraction);
        const scale = scaleBase * (0.85 + srng() * 0.45);
        const roll = srng();
        const priority = 3 + priorityBoost + (fraction > 0.572 && fraction < 0.642 ? 1 : 0);
        if (roll < 0.67) {
          pushTree(pine, x, y, z, scale * 0.98, scale * (0.94 + srng() * 0.12), chunk, 3.1, 0.92, priority);
        } else {
          pushTree(broadleaf, x, y, z, scale, scale * (0.94 + srng() * 0.12), chunk, 3.6, 1, priority);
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
          if (y < 1.1 || estuaryDistance(x, z) < 38) continue;
          if (terrainSlope(x, z) > 0.85) continue;
          const grove = fbm2(x * 0.014 + 4, z * 0.014 - 9, 3);
          if (srng() > 0.20 + grove * 0.98) continue;
          const chunk = chunkOfFraction(fraction);
          const far = clamp((offsetDist - 36) / 128, 0, 1);
          // Distance growth capped: crowns past about 1.55 scale read
          // as giant lollipops against the authored rows in front.
          const scale = Math.min(1.55,
            (1.05 + far * 0.42) * (0.86 + srng() * 0.34));
          const priority = offsetDist < 72 ? 4 : offsetDist < 118 ? 3 : 2;
          const tintScale = 0.88 - far * 0.16;
          if (srng() < 0.58) {
            pushTree(pine, x, y - 0.25, z, scale * 0.98, scale * (0.94 + srng() * 0.12),
              chunk, 0, tintScale * 0.94, priority, far * 0.5);
          } else {
            pushTree(broadleaf, x, y - 0.25, z, scale, scale * (0.94 + srng() * 0.12),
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
      for (let i = 0; i < 12000; i++) {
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
          color: tint.setRGB(0.54 + srng() * 0.16, 0.51 + srng() * 0.14, 0.46 + srng() * 0.12).clone()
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

    // Gate suppression: blob broadleaf, Christmas pine, lollipop palm,
    // shrub and coffee cards, old grass and flower cards and their
    // contact discs leave every gate core and thin through the feather.
    // Authored GLB planting replaces them sector by sector. Rocks and
    // basalt only leave near the road; slice talus (priority 3 and up)
    // stays as cliff grounding, and backdrop stone stays on the hills.
    // Coarse nearest fraction for suppression: stride 6 samples give
    // about 8 m station accuracy, plenty against a 77 m feather band,
    // and avoid 70k grid map lookups in the constructor hot path.
    const gateFilter = (
      specs: InstanceSpec[], category: string, salt: number,
      keep?: (spec: InstanceSpec, distance: number) => boolean
    ): InstanceSpec[] => specs.filter((spec) => {
      const near = nearestTrackCoarse(spec.x, spec.z);
      if (keep?.(spec, near.distance)) return true;
      return !this.suppressOld(
        category, near.sample.s / TRACK_LENGTH, spec.x, spec.z, salt);
    });
    const keptBroadleaf = gateFilter(broadleaf, "blobBroadleaf", 11);
    const keptPine = gateFilter(pine, "christmasPine", 12);
    const keptPalm: InstanceSpec[] = [];
    this.suppressIdentity("palmProcedural", palm.length + 240);
    const keptShrub = gateFilter(shrub, "shrubCard", 14);
    const keptCoffee: InstanceSpec[] = [];
    this.suppressIdentity("coffeeProcedural", coffeeShrub.length + 340);
    void coffeeRows;
    const keptGrass = gateFilter(grass, "grassCard", 16);
    const keptFlowers = gateFilter(flowers, "flowerCard", 17);
    const keptContact = gateFilter(contact, "contactDisc", 18);
    const keptRock = gateFilter(rock, "rockBlob", 19,
      (spec) => (spec.priority ?? 0) >= 3 && !inHarborFrame(spec.x, spec.z));
    const keptBasalt = gateFilter(basalt, "basaltCluster", 20,
      (spec) => (spec.priority ?? 0) >= 3 && !inHarborFrame(spec.x, spec.z));
    // Coffee row dirt strips and end posts were merged into prop batches
    // while planting; they sit under the suppressed cards in the gate and
    // read as pale slabs, so the strip color is darkened at source below
    // and authored shrub rows carry the estate read instead.

    const broadleafSpecs = this.shuffleSpecs(keptBroadleaf, rng);
    this.addInstanced(broadleafTrunkGeo(4101), this.barkMaterial, broadleafSpecs, { castShadow: false, quality: "veg" });
    this.addInstanced(broadleafCanopyGeo(4101), this.canopyMaterial, broadleafSpecs, { castShadow: false, quality: "veg" });
    const pineSpecs = this.shuffleSpecs(keptPine, rng);
    this.addInstanced(pineTrunkGeo(5202), this.barkMaterial, pineSpecs, { castShadow: false, quality: "veg" });
    this.addInstanced(pineCanopyGeo(5202), this.pineMaterial, pineSpecs, { castShadow: false, quality: "veg" });
    this.addInstanced(shrubCardGeo(7404), this.shrubMaterial, this.shuffleSpecs(keptShrub, rng), { castShadow: false, quality: "veg" });
    this.addInstanced(rockGeo(9606), this.rockMaterial, this.shuffleSpecs(keptRock, rng), { castShadow: false, quality: "veg" });
    this.addInstanced(basaltClusterGeo(10707), this.rockMaterial, this.shuffleSpecs(keptBasalt, rng), { castShadow: false, quality: "veg" });
    this.addInstanced(grassCardGeo(11808), this.grassMaterial, this.shuffleSpecs(keptGrass, rng), { castShadow: false, receiveShadow: false, quality: "grass", grass: true });
    this.addInstanced(flowerGeo(), this.propMaterial, this.shuffleSpecs(keptFlowers, rng), { castShadow: false, quality: "grass", grass: true });
    this.addInstanced(discGeo(1, 12909, 0.22), this.contactMaterial, this.shuffleSpecs(keptContact, rng), {
      castShadow: false, receiveShadow: false, quality: "veg", renderOrder: 2
    });

    // Trunk colliders for near procedural trees so visible crowns
    // are solid where a car can reach them past the guardrail.
    for (const spec of [...keptBroadleaf, ...keptPine]) {
      const near = nearestTrackCoarse(spec.x, spec.z);
      if (near.distance > near.sample.corridorHalf + 7) continue;
      this.propColliders.push({
        kind: "circle", x: spec.x, z: spec.z,
        radius: 0.34 * spec.scale, tag: "tree"
      });
    }
    void keptPalm; void keptCoffee;

    // Far LOD impostors reuse every tree position at silhouette cost, with
    // species matched cutouts so pines stay conical at distance.
    const farBroadleaf: InstanceSpec[] = [];
    const farPine: InstanceSpec[] = [];
    // Same scale as the near crown: the old 0.9 width by 1.05 height
    // pine impostor ballooned into a narrow cone at the LOD swap.
    for (const spec of keptBroadleaf) farBroadleaf.push({ ...spec });
    for (const spec of keptPine) farPine.push({ ...spec });
    this.addInstanced(farImpostorGeo("broadleaf", 13110), this.canopyMaterial, this.shuffleSpecs(farBroadleaf, rng), {
      castShadow: false, quality: "veg", far: true
    });
    this.addInstanced(farImpostorGeo("pine", 14111), this.pineMaterial, this.shuffleSpecs(farPine, rng), {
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
    this.propColliders.push({
      kind: "circle", x, z, radius: Math.max(0.3, w * 0.22), tag: "sign"
    });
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
    for (let i = 0; i < TRACK_SAMPLES.length;) {
      const sample = TRACK_SAMPLES[i];
      const fraction = sample.s / TRACK_LENGTH;
      // Panels only outside the continuous ribbon ranges owned by
      // brutalRoadside.ts. Inside them the ribbon replaces panels, so
      // no bench, gap or stack can form on the coffee grade.
      i += 2;
      if (fraction > BRIDGE_A - 0.004 && fraction < BRIDGE_B + 0.004) continue;
      const inRibbonRange = GUARDRAIL_CONTINUOUS_RANGES.some(([start, end]) => {
        const f = fraction < start - 0.5 ? fraction + 1 : fraction;
        return f >= start && f < end;
      });
      if (inRibbonRange) continue;
      const outside = Math.abs(sample.curvature) > 0.0012 ? (sample.curvature > 0 ? -1 : 1) : 0;
      const sides: number[] = [];
      if (fraction > 0.535 && fraction < 0.65) {
        sides.push(-1, 1);
      } else if (fraction > 0.375 && fraction < 0.4805) {
        // Coffee canyon: continuous rail both sides, no curvature gaps.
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
        // Beam follows road grade, not per segment terrain height:
        // terrain sampled y made consecutive beams step and gap on
        // the coffee banks. Posts bury or float a few centimetres
        // instead, which reads far better at chase distance.
        const y = sample.y - sample.bank * offset - 0.25;
        rails.push({
          x, y, z, scale: 1, rot: -sample.heading + (side > 0 ? Math.PI : 0),
          chunk: chunkOfFraction(fraction),
          color: railTint.setRGB(0.74 + ((i / 3) % 5) * 0.03, 0.76 + ((i / 3) % 5) * 0.03, 0.78 + ((i / 3) % 5) * 0.03).clone()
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
        const offset = inside * (s.corridorHalf + 1.45);
        const tx = s.x + s.nx * offset;
        const tz = s.z + s.nz * offset;
        tires.push({
          x: tx,
          y: Math.max(terrainHeight(tx, tz), heightOnTrack(s, offset) - 0.35),
          z: tz,
          scale: 1, rot: -s.heading, chunk: chunkOfFraction(s.s / TRACK_LENGTH)
        });
        this.propColliders.push({
          kind: "circle", x: tx, z: tz, radius: 0.62, tag: "tire-stack"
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
      this.propColliders.push({
        kind: "circle",
        x: sample.x + sample.nx * tireOffset,
        z: sample.z + sample.nz * tireOffset,
        radius: 0.65, tag: "tire-stack"
      });
      const coneOffset = -outside * (sample.corridorHalf + 1.05);
      if (this.suppressOldCore("cone", fraction,
        sample.x + sample.nx * coneOffset, sample.z + sample.nz * coneOffset)) continue;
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
        const offset = side * (sample.corridorHalf + 1.05);
        if (this.suppressOldCore("cone", sample.s / TRACK_LENGTH,
          sample.x + sample.nx * offset, sample.z + sample.nz * offset)) continue;
        cones.push({
          x: sample.x + sample.nx * offset,
          y: heightOnTrack(sample, offset) - 0.02,
          z: sample.z + sample.nz * offset,
          scale: 1, rot: k * 0.7, chunk: chunkOfFraction(sample.s / TRACK_LENGTH)
        });
      }
    }
    this.addInstanced(wBeamGuardrailGeo(), this.steelMaterial, rails, { castShadow: true, receiveShadow: true });
    this.addInstanced(tireStackGeo(), this.propMaterial, tires, { castShadow: true });
    this.addInstanced(coneGeo(), this.propMaterial, cones, { castShadow: true });
    for (const cone of cones) {
      this.propColliders.push({
        kind: "circle", x: cone.x, z: cone.z, radius: 0.28, tag: "cone"
      });
    }

    // Chevron boards outside sharp corners, facing approaching traffic.
    let lastChevron = -300;
    for (let i = 80; i < TRACK_SAMPLES.length - 80; i += 4) {
      const sample = TRACK_SAMPLES[i];
      if (Math.abs(sample.curvature) < 0.0058 || i - lastChevron < 130) continue;
      lastChevron = i;
      const fraction = sample.s / TRACK_LENGTH;
      if (fraction > BRIDGE_A && fraction < BRIDGE_B) continue;
      const outside = sample.curvature > 0 ? -1 : 1;
      if (this.suppressOldCore("chevronSign", fraction,
        sample.x + sample.nx * outside * 12, sample.z + sample.nz * outside * 12)) continue;
      this.addSign(fraction, outside, sample.corridorHalf + 3.4, 1.8, 1.05, sample.curvature > 0 ? "chevronL" : "chevronR", 1.1);
    }
    // Named place boards. Gate cores carry authored building signs, so
    // the old welcome, harbor, lighthouse and hairpin boards leave the
    // frame entirely; boards outside the gate shrink to road furniture
    // scale so the car stays the subject.
    this.suppressOldCore("placeSign", 0.052, -90, 190);
    this.suppressOldCore("placeSign", 0.032, -160, 230);
    this.addSign(0.335, 1, 12.5, 3.2, 1.6, "sector1", 1.9);
    this.suppressIdentity("coffeePlaceSign");
    this.suppressOldCore("placeSign", 0.528);
    this.suppressOldCore("placeSign", 0.545);
    this.addSign(1 / 3 - 0.006, 1, 10.5, 1.5, 1.5, "sector1", 1.45);
    this.suppressOldCore("placeSign", 2 / 3 - 0.006);
    this.suppressOldCore("placeSign", 0.994, -235, 215);
    this.buildGantry(0.016, "banner", 8.6, 1.1);
    this.buildGantry(1 / 3, "sector1", 2.2, 1.4);
    this.buildGantry(2 / 3, "sector2", 2.2, 1.4);
  }

  private buildGantry(fraction: number, cellName: string, boardW: number, boardH: number): void {
    const sample = sampleAtFraction(fraction);
    const chunk = this.chunks[chunkOfFraction(fraction)];
    const steel = new THREE.Color(0x35474f);
    const accent = new THREE.Color(0xb57a38);
    const tops: THREE.Vector3[] = [];
    for (const side of [-1, 1]) {
      const offset = side * (sample.corridorHalf + 1.35);
      const bx = sample.x + sample.nx * offset;
      const bz = sample.z + sample.nz * offset;
      const by = Math.max(terrainHeight(bx, bz),
        heightOnTrack(sample, offset) - 0.35);
      this.propColliders.push({
        kind: "circle", x: bx, z: bz, radius: 0.55, tag: "gantry-post"
      });
      // Lattice post: two chords with cross braces.
      for (const along of [-0.32, 0.32]) {
        chunk.propBatch.addCylinderBetween(
          new THREE.Vector3(bx + sample.tx * along, by, bz + sample.tz * along),
          new THREE.Vector3(bx + sample.tx * along, by + 6.0, bz + sample.tz * along),
          0.10, 0.08, steel, 6
        );
      }
      for (let level = 0; level < 3; level++) {
        const y0 = by + level * 2.0;
        chunk.propBatch.addCylinderBetween(
          new THREE.Vector3(bx - sample.tx * 0.32, y0, bz - sample.tz * 0.32),
          new THREE.Vector3(bx + sample.tx * 0.32, y0 + 2.0, bz + sample.tz * 0.32),
          0.04, 0.04, steel, 4
        );
      }
      chunk.propBatch.addBox(1.15, 0.45, 1.15, bx, by + 0.14, bz, new THREE.Color(0x6e6a5e), -sample.heading);
      tops.push(new THREE.Vector3(bx, by + 6.0, bz));
    }
    // Truss beam across the road with a warm accent chord.
    const beamY = sample.y + 6.12;
    for (const along of [-0.32, 0.32]) {
      chunk.propBatch.addCylinderBetween(
        new THREE.Vector3(tops[0].x + sample.tx * along, beamY, tops[0].z + sample.tz * along),
        new THREE.Vector3(tops[1].x + sample.tx * along, beamY, tops[1].z + sample.tz * along),
        0.13, 0.13, steel, 6
      );
      chunk.propBatch.addCylinderBetween(
        new THREE.Vector3(tops[0].x + sample.tx * along, beamY - 0.72, tops[0].z + sample.tz * along),
        new THREE.Vector3(tops[1].x + sample.tx * along, beamY - 0.72, tops[1].z + sample.tz * along),
        0.09, 0.09, accent, 5
      );
    }
    for (let k = 0; k <= 8; k++) {
      const t = k / 8;
      const x = lerp(tops[0].x, tops[1].x, t);
      const z = lerp(tops[0].z, tops[1].z, t);
      chunk.propBatch.addCylinderBetween(
        new THREE.Vector3(x, beamY - 0.72, z),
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
          sample.x - sample.tx * Math.cos(flip) * 0.38,
          beamY - 0.72 - boardH / 2 + 0.28,
          sample.z - sample.tz * Math.cos(flip) * 0.38,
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
    this.addInstanced(new THREE.BoxGeometry(0.44, 0.13, 0.28), this.lampHeadMaterial, headSpecs, {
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
    const concrete = new THREE.Color(0x7a7565);
    const darkConcrete = new THREE.Color(0x555146);

    // Quay slab and edge wall down into the water, with a painted safety
    // line, bollards and tire fenders along the face.
    for (let slice = 0; slice < 3; slice++) {
      const x0 = [-315, -95, 95][slice];
      const x1 = [-95, 95, 315][slice];
      const cx = (x0 + x1) / 2;
      const w = x1 - x0;
      slices[slice].prop.addBox(w, 0.5, 54, cx, quayTop - 0.25, 327, concrete);
      slices[slice].prop.addBox(w, 3.4, 2.2, cx, quayTop - 1.7, 353.5, darkConcrete);
      slices[slice].prop.addBox(w, 0.06, 0.55, cx, quayTop + 0.03, 348.5, new THREE.Color(0xa98c4c));
      slices[slice].prop.addBox(w, 0.06, 0.4, cx, quayTop + 0.03, 305, new THREE.Color(0xb3ab96));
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

    // Authored harbor warehouses are the visual lead on this straight;
    // the old facade atlas slabs behind them read as black warehouses
    // in the gate frame and leave entirely.
    const warehouses: Array<[number, number, number]> = [
      [-218, 72, 0.02], [-112, 84, -0.015], [2, 78, 0.01], [112, 84, -0.02], [218, 70, 0.03]
    ];
    for (const [x] of warehouses) {
      this.recordSuppressed("warehouseSlab", x < -140 ? 0.0 : 0.07, x, 287);
    }

    // Container stacks are the toy props that filled the harbor frame
    // at road scale. Authored warehouse and props clusters carry the
    // yard now; bollards, tire fenders, railing, crane and boats stay
    // as grounded harbor fabric.
    for (let x = -288; x <= 288; x += 13.4) {
      this.recordSuppressed("containerStack", x < -140 ? 0.0 : 0.07, x, 262);
    }

    for (let i = 0; i < 90; i++) {
      const x = -290 + rng() * 580;
      this.recordSuppressed("crateBarrelProp", x < -140 ? 0.0 : 0.07, x, 290);
    }

    // Quay lamp rows leave with the other white box artifacts; the
    // railing run below stays, with gaps at the boat ladders.
    for (let x = -288; x <= 288; x += 36) {
      this.recordSuppressed("quayLamp", x < -140 ? 0.0 : 0.07, x, 344);
    }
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

    // Harbor horizon composition. The right of the harbor frame was a
    // dark warehouse wall over empty quay and sea. Everything below
    // merges into the existing slice batches, so the composition costs
    // no new draws: muted container stacks with door ribs on the apron,
    // quay lamp poles with warm heads, utility poles and sagging wires
    // leading down both streets, a smaller portal crane closing the
    // east horizon, a moored ship silhouette on the sea line and a
    // breakwater arm. Colors stay desaturated working harbor, lifted
    // warm where the frame was cutting to black.
    {
      const containerColors = [0x3d6a72, 0x8a5a3c, 0x54626e, 0x6e7a52, 0x7a4a42, 0x44586e]
        .map((c) => new THREE.Color(c));
      const ribColor = new THREE.Color(0x2e3438);
      let stackIndex = 0;
      for (let x = -252; x <= 292; x += 27) {
        if (Math.abs(x - 218) < 30) continue; // main crane portal
        const rows = 1 + (stackIndex % 3 === 0 ? 1 : 0);
        // Front row on the apron edge, in front of the warehouse line
        // so stacks actually read from the road instead of hiding
        // behind the authored warehouses.
        const warehouseCenters = [-218, -112, 2, 112, 218];
        const inWarehouseGap = warehouseCenters.some((cx) => Math.abs(x - cx) < 18);
        if (x > -120 && stackIndex % 2 === 0 && !inWarehouseGap) {
          const frontLevels = 1;
          for (let level = 0; level < frontLevels; level++) {
            const cy = quayTop + 1.3 + level * 2.62;
            const color = containerColors[(stackIndex + level + 2) % containerColors.length]
              .clone().multiplyScalar(0.94 + rng() * 0.2);
            const slice = slices[sliceFor(x)];
            slice.atlas.addAtlasBox(12.2, 2.6, 2.5, x, cy, 268,
              this.textures.cells.container, this.textures.cells.container, color);
            for (let rib = -5; rib <= 5; rib += 2.5) {
              slice.prop.addBox(0.14, 2.3, 0.1, x + rib, cy, 266.72, ribColor);
            }
            slice.prop.addBox(12.3, 0.16, 2.6, x, cy + 1.36, 268,
              color.clone().multiplyScalar(0.72));
          }
        }
        for (let row = 0; row < rows; row++) {
          const z = 322 + row * 7.5 + (rng() - 0.5) * 2;
          const levels = 1 + Math.floor(rng() * 2.4);
          for (let level = 0; level < levels; level++) {
            const cx = x + (rng() - 0.5) * 3;
            const cy = quayTop + 1.3 + level * 2.62;
            const color = containerColors[(stackIndex + level + row) % containerColors.length]
              .clone().multiplyScalar(0.9 + rng() * 0.22);
            const slice = slices[sliceFor(cx)];
            slice.atlas.addAtlasBox(12.2, 2.6, 2.5, cx, cy, z,
              this.textures.cells.container, this.textures.cells.container, color);
            // Door ribs and top rail on the road facing side.
            for (let rib = -5; rib <= 5; rib += 2.5) {
              slice.prop.addBox(0.14, 2.3, 0.1, cx + rib, cy, z - 1.28, ribColor);
            }
            slice.prop.addBox(12.3, 0.16, 2.6, cx, cy + 1.36, z,
              color.clone().multiplyScalar(0.72));
          }
        }
        stackIndex++;
      }
      // Quay lamp poles: tall mast, arm over the apron, warm head that
      // reads as a lit fixture against the sea even in daylight.
      const mastColor = new THREE.Color(0x3c464c);
      const lampWarm = new THREE.Color(0xd8b878);
      for (let x = -288; x <= 300; x += 48) {
        const slice = slices[sliceFor(x)];
        slice.prop.addCylinderBetween(
          new THREE.Vector3(x, quayTop, 346), new THREE.Vector3(x, quayTop + 15.2, 346),
          0.16, 0.10, mastColor, 7);
        slice.prop.addCylinderBetween(
          new THREE.Vector3(x, quayTop + 15.2, 346), new THREE.Vector3(x, quayTop + 15.8, 340.5),
          0.07, 0.07, mastColor, 5);
        slice.prop.addBox(0.55, 0.22, 1.5, x, quayTop + 15.7, 339.8, lampWarm);
        slice.prop.addBox(0.9, 0.5, 0.9, x, quayTop + 0.25, 346, ribColor);
      }
      // Utility poles and wires: quay side behind the warehouses and
      // village side along the street, sagging spans leading the eye
      // down the straight in both directions.
      const poleColor = new THREE.Color(0x4b3a2c);
      const wireColor = new THREE.Color(0x1c2124);
      const poleRun = (z: number, height: number, step: number, phase: number): void => {
        let prevTops: THREE.Vector3[] | null = null;
        for (let x = -296 + phase; x <= 304; x += step) {
          const slice = slices[sliceFor(x)];
          slice.prop.addCylinderBetween(
            new THREE.Vector3(x, quayTop - 0.4, z), new THREE.Vector3(x, quayTop + height, z),
            0.17, 0.11, poleColor, 8);
          slice.prop.addCylinderBetween(
            new THREE.Vector3(x, quayTop + height - 0.7, z - 1.6),
            new THREE.Vector3(x, quayTop + height - 0.7, z + 1.6),
            0.07, 0.07, poleColor, 6);
          const tops = [-1.35, 1.35].map((dz) =>
            new THREE.Vector3(x, quayTop + height - 0.55, z + dz));
          if (prevTops) {
            for (let w = 0; w < 2; w++) {
              let prev = prevTops[w];
              for (let seg = 1; seg <= 8; seg++) {
                const t = seg / 8;
                const point = prevTops[w].clone().lerp(tops[w], t);
                point.y -= Math.sin(t * Math.PI) * 0.85;
                slices[sliceFor(point.x)].steel.addCylinderBetween(
                  prev, point, 0.035, 0.035, wireColor, 4);
                prev = point;
              }
            }
          }
          prevTops = tops;
        }
      };
      poleRun(306, 11.5, 56, 0);
      poleRun(186, 10.2, 64, 20);
      // Roadside utility poles on both shoulders of the harbor
      // straight with sagging spans: leading lines down the frame and
      // warm lamp heads on the quay side. Merged into slice batches.
      {
        let prevTops: Record<string, THREE.Vector3[]> = {};
        let poleIndex = 0;
        for (let fraction = 0.024; fraction < 0.138; fraction += 0.0115, poleIndex++) {
          const sample = sampleAtFraction(fraction);
          for (const side of [-1, 1]) {
            const offset = side * 13.8;
            const x = sample.x + sample.nx * offset;
            const z = sample.z + sample.nz * offset;
            const groundY = terrainHeight(x, z);
            const height = 8.8;
            const slice = slices[sliceFor(x)];
            slice.prop.addCylinderBetween(
              new THREE.Vector3(x, groundY - 0.4, z),
              new THREE.Vector3(x, groundY + height, z),
              0.16, 0.10, poleColor, 8);
            slice.prop.addCylinderBetween(
              new THREE.Vector3(x - sample.nx * 1.5, groundY + height - 0.65, z - sample.nz * 1.5),
              new THREE.Vector3(x + sample.nx * 1.5, groundY + height - 0.65, z + sample.nz * 1.5),
              0.065, 0.065, poleColor, 6);
            if (side > 0 && poleIndex % 2 === 0) {
              const armEnd = new THREE.Vector3(
                x - sample.nx * 2.6, groundY + height - 0.25, z - sample.nz * 2.6);
              slice.prop.addCylinderBetween(
                new THREE.Vector3(x, groundY + height - 0.8, z), armEnd,
                0.06, 0.06, mastColor, 5);
              slice.prop.addBox(0.5, 0.2, 1.3, armEnd.x, armEnd.y - 0.12, armEnd.z,
                lampWarm, -sample.heading);
            }
            const tops = [-1.3, 1.3].map((end) => new THREE.Vector3(
              x + sample.nx * end, groundY + height - 0.5, z + sample.nz * end));
            const prev = prevTops[String(side)];
            if (prev) {
              for (let w = 0; w < 2; w++) {
                let point0 = prev[w];
                for (let seg = 1; seg <= 7; seg++) {
                  const t = seg / 7;
                  const point = prev[w].clone().lerp(tops[w], t);
                  point.y -= Math.sin(t * Math.PI) * 0.8;
                  slices[sliceFor(point.x)].steel.addCylinderBetween(
                    point0, point, 0.032, 0.032, wireColor, 4);
                  point0 = point;
                }
              }
            }
            prevTops[String(side)] = tops;
          }
        }
      }
      // Smaller portal crane closing the east horizon past the main
      // crane, lighter steel so fog separates the two silhouettes.
      {
        const cx = 168;
        const cz = 338;
        const steel = new THREE.Color(0x6d929c);
        const steelDark = new THREE.Color(0x41565e);
        const slice = slices[2];
        for (const dx of [-8, 8]) {
          for (const dz of [-7, 7]) {
            slice.steel.addCylinderBetween(
              new THREE.Vector3(cx + dx, quayTop, cz + dz),
              new THREE.Vector3(cx + dx * 0.85, quayTop + 17, cz + dz * 0.85),
              0.55, 0.42, steel, 7);
          }
        }
        slice.steel.addCylinderBetween(
          new THREE.Vector3(cx - 7, quayTop + 17, cz), new THREE.Vector3(cx + 7, quayTop + 17, cz),
          0.4, 0.4, steelDark, 6);
        slice.steel.addCylinderBetween(
          new THREE.Vector3(cx, quayTop + 18.5, cz - 22), new THREE.Vector3(cx, quayTop + 23, cz + 34),
          0.34, 0.2, steel, 6);
        slice.steel.addCylinderBetween(
          new THREE.Vector3(cx, quayTop + 25, cz - 2), new THREE.Vector3(cx, quayTop + 22.6, cz + 32),
          0.07, 0.07, steelDark, 4);
        slice.steel.addCylinderBetween(
          new THREE.Vector3(cx - 5, quayTop + 17, cz - 2), new THREE.Vector3(cx, quayTop + 25, cz - 2),
          0.24, 0.18, steel, 6);
        slice.steel.addCylinderBetween(
          new THREE.Vector3(cx + 5, quayTop + 17, cz - 2), new THREE.Vector3(cx, quayTop + 25, cz - 2),
          0.24, 0.18, steel, 6);
        slice.prop.addBox(8, 3.6, 7, cx, quayTop + 18.8, cz - 4, new THREE.Color(0x8d8471));
        slice.prop.addBox(10.5, 2.5, 2.4, cx, quayTop + 9.5, cz + 24,
          new THREE.Color(0x7a4a42));
        slice.steel.addCylinderBetween(
          new THREE.Vector3(cx - 4.5, quayTop + 20.6, cz + 24),
          new THREE.Vector3(cx - 4.5, quayTop + 10.8, cz + 24), 0.04, 0.04, steelDark, 4);
        slice.steel.addCylinderBetween(
          new THREE.Vector3(cx + 4.5, quayTop + 20.6, cz + 24),
          new THREE.Vector3(cx + 4.5, quayTop + 10.8, cz + 24), 0.04, 0.04, steelDark, 4);
      }
      // Moored ship on the sea line and a breakwater arm, so the
      // horizon past the quay is composed instead of empty water.
      {
        const slice = slices[2];
        const hull = new THREE.Color(0x2f3d47);
        slice.prop.addBox(104, 7.5, 15, -30, 2.2, 482, hull, 0.06);
        slice.prop.addBox(18, 5.5, 13, -86, 1.2, 479, hull, 0.5);
        slice.prop.addBox(13, 18, 12, 8, 14, 484, new THREE.Color(0xc7c9bd));
        slice.prop.addBox(13.6, 1.2, 12.6, 8, 23.4, 484, new THREE.Color(0x5d6a72));
        for (let i = 0; i < 6; i++) {
          const color = containerColors[i % containerColors.length]
            .clone().multiplyScalar(0.92);
          slice.prop.addBox(12, 2.6, 11, -66 + i * 13.4, 7.4 + (i % 2) * 2.65, 482, color, 0.06);
        }
        slice.prop.addCylinderBetween(
          new THREE.Vector3(8, 23, 484), new THREE.Vector3(8, 36, 484),
          0.22, 0.12, ribColor, 6);
        const rock = new THREE.Color(0x4c4a42);
        for (let x = -180; x <= 320; x += 17) {
          const z = 452 + Math.sin(x * 0.011) * 14 + (rng() - 0.5) * 6;
          slices[sliceFor(x)].prop.addBox(
            13 + rng() * 7, 2.2 + rng() * 1.6, 7 + rng() * 4,
            x, 0.4, z, rock.clone().multiplyScalar(0.85 + rng() * 0.35), rng() * 0.7);
        }
        // Channel marker posts with warm tops along the breakwater.
        for (let x = -140; x <= 300; x += 88) {
          const z = 446 + Math.sin(x * 0.011) * 14;
          const s2 = slices[sliceFor(x)];
          s2.prop.addCylinderBetween(
            new THREE.Vector3(x, -0.5, z), new THREE.Vector3(x, 5.2, z),
            0.16, 0.12, ribColor, 6);
          s2.prop.addBox(0.7, 0.7, 0.7, x, 5.6, z, lampWarm);
        }
      }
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
    const cx = 218;
    const cz = 342;
    const quayTop = 1.05;
    const steel = new THREE.Color(0x4d7f8c);
    const steelDark = new THREE.Color(0x385c68);
    const accent = new THREE.Color(0xa8743a);
    const legTop = quayTop + 22;
    // Four lattice legs on rail bogies.
    for (const dx of [-11, 11]) {
      for (const dz of [-9, 9]) {
        steelBatch.addCylinderBetween(
          new THREE.Vector3(cx + dx, quayTop, cz + dz),
          new THREE.Vector3(cx + dx * 0.82, legTop, cz + dz * 0.82),
          0.72, 0.54, steel, 7
        );
        propBatch.addBox(3.6, 1.1, 2.2, cx + dx, quayTop + 0.55, cz + dz, new THREE.Color(0x33383c));
      }
    }
    for (const level of [0.33, 0.66, 1]) {
      const y = quayTop + 22 * level;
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
    propBatch.addBox(11, 4.6, 9.5, cx, legTop + 2.3, cz - 2, new THREE.Color(0x8d8471));
    propBatch.addBox(11.6, 0.5, 10.1, cx, legTop + 4.85, cz - 2, accent);
    const apex = new THREE.Vector3(cx, legTop + 11, cz - 2);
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
    propBatch.addBox(7, 4.5, 5, counterTip.x, counterTip.y - 3.4, counterTip.z + 2, new THREE.Color(0x59564d));
    // Operator cab under the boom root.
    propBatch.addBox(3.2, 3.0, 3.2, cx + 3.4, legTop + 0.4, cz + 8, new THREE.Color(0x2c4049));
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
      new THREE.MeshStandardMaterial({ color: 0x9a6a34, roughness: 0.62, metalness: 0.3 })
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
      new THREE.MeshStandardMaterial({ map: this.textures.atlas, color: 0x26525e, roughness: 0.68, metalness: 0.22 })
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
    const hullColors = [0xa2987e, 0x2c5a66, 0x7e3a30, 0x968a72, 0x3a5064].map((c) => new THREE.Color(c));
    const trimColors = [0x2c5a66, 0x8f3a30, 0xa06a34, 0x2c4049].map((c) => new THREE.Color(c));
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
        new THREE.Color(0.78, 0.76, 0.72)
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
      if (Math.abs(x - 218) < 34) continue;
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
    void roofCell;
    const wallY = y + h / 2 + 0.25;
    const front = new THREE.PlaneGeometry(w, h);
    front.translate(0, 0, d / 2);
    chunk.facadeBatch.add(front, composeMatrix(x, wallY, z, rotY), tint);
    const back = new THREE.PlaneGeometry(w, h);
    back.rotateY(Math.PI);
    back.translate(0, 0, -d / 2);
    chunk.facadeBatch.add(back, composeMatrix(x, wallY, z, rotY), tint);
    const plaster = tint.clone().multiply(new THREE.Color(0.82, 0.78, 0.70));
    for (const side of [-1, 1]) {
      const sideWall = new THREE.BoxGeometry(0.18, h, d);
      sideWall.translate(side * w / 2, 0, 0);
      chunk.propBatch.add(sideWall, composeMatrix(x, wallY, z, rotY), plaster);
    }
    const roof = prismGeo(w + 0.9, h * 0.42, d + 1.0);
    chunk.roofBatch.add(
      roof,
      composeMatrix(x, y + h + 0.25, z, rotY),
      new THREE.Color(0.92, 0.90, 0.88)
    );
    // Chimney, porch slab and posts on the road facing side.
    const cos = Math.cos(rotY);
    const sin = Math.sin(rotY);
    const local = (lx: number, lz: number): [number, number] => [
      x + lx * cos + lz * sin,
      z - lx * sin + lz * cos
    ];
    const [chX, chZ] = local(w * 0.28, 0);
    chunk.propBatch.addBox(0.8, 2.0, 0.8, chX, y + h + h * 0.34, chZ, new THREE.Color(0x74584c), rotY);
    const [poX, poZ] = local(0, d / 2 + 1.1);
    chunk.propBatch.addBox(w * 0.62, 0.18, 2.3, poX, y + 2.85, poZ, new THREE.Color(0x6e4a3a), rotY, 0.16);
    for (const lx of [-w * 0.28, w * 0.28]) {
      const [px, pz] = local(lx, d / 2 + 2.0);
      chunk.propBatch.addCylinderBetween(
        new THREE.Vector3(px, y, pz),
        new THREE.Vector3(px, y + 2.75, pz),
        0.09, 0.08, new THREE.Color(0x6d543a), 5
      );
    }
    // Contact shade and a worn path to the street.
    chunk.propBatch.addBox(w + 1.5, 0.05, d + 1.5, x, y + 0.04, z, new THREE.Color(0x55604a), rotY);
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
      new THREE.Color(0.90, 0.87, 0.80), new THREE.Color(0.85, 0.81, 0.75),
      new THREE.Color(0.82, 0.86, 0.83), new THREE.Color(0.89, 0.79, 0.72),
      new THREE.Color(0.80, 0.82, 0.88)
    ];
    // Harbor village in the infield north of the start straight.
    for (let i = 0; i < 19; i++) {
      const row = i % 2;
      const x = -286 + Math.floor(i / 2) * 34 + (rng() - 0.5) * 9 + row * 13;
      const z = row === 0 ? 158 + (rng() - 0.5) * 7 : 124 + (rng() - 0.5) * 8;
      if (nearestTrackCoarse(x, z).distance < 24) continue;
      // Harbor village facade houses leave the spawn and harbor frame;
      // authored village houses form the street instead.
      this.recordSuppressed("facadeHouse", x < -140 ? 0.0 : 0.07, x, z);
      if (rng() < 0.7) this.recordSuppressed("villageFence", x < -140 ? 0.0 : 0.07, x, z);
    }
    // Village street lamps leave as white box artifacts.
    for (let x = -272; x <= 36; x += 38) {
      this.recordSuppressed("villageLamp", x < -140 ? 0.0 : 0.07, x, 178);
    }
    // Coffee highland village beside the gravel section.
    for (let i = 0; i < 9; i++) {
      const sample = sampleAtFraction(0.425 + i * 0.011);
      const side = i % 2 ? 1 : -1;
      const offset = side * (30 + rng() * 22);
      const x = sample.x + sample.nx * offset + (rng() - 0.5) * 12;
      const z = sample.z + sample.nz * offset + (rng() - 0.5) * 12;
      if (nearestTrackCoarse(x, z).distance < 22) continue;
      this.recordSuppressed("facadeHouse", sample.s / TRACK_LENGTH, x, z);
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
      const houseW = 8 + rng() * 3;
      const houseD = 7 + rng() * 2;
      const houseYaw = -sample.heading + Math.PI + (rng() - 0.5) * 0.4;
      this.addHouse(
        chunk, x, z, houseYaw,
        houseW, houseD, 4.2 + rng() * 1.4,
        "roofTile",
        tints[Math.floor(rng() * tints.length)]
      );
      this.propColliders.push({
        kind: "obb", x, z, halfX: houseW / 2, halfZ: houseD / 2,
        yaw: houseYaw, tag: "cottage"
      });
    }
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
      new THREE.Color(0.88, 0.86, 0.83)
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
    // Authored keeper cottage stands on this pad instead of the old
    // facade cottage; path stones and fence below still ground it.
    this.recordSuppressed("keeperFacade", 0.605, cottageX, cottageZ);
    void chunk;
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
    mesh.name = "slice-mesh";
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
    const capacity = options.quality
      ? Math.ceil(list.length * (options.quality === "grass" ? 1.8 : 1.55))
      : list.length;
    const mesh = new THREE.InstancedMesh(geo, material, capacity);
    const matrix = new THREE.Matrix4();
    const quaternion = new THREE.Quaternion();
    const euler = new THREE.Euler();
    const scale = new THREE.Vector3();
    const position = new THREE.Vector3();
    const white = new THREE.Color(1, 1, 1);
    for (let i = 0; i < capacity; i++) {
      const spec = list[i % list.length];
      const extra = i >= list.length;
      const seed = Math.sin((i + 1) * 269.5) * 28001.8384;
      const frac = seed - Math.floor(seed);
      const angle = frac * Math.PI * 2;
      const spread = extra ? (options.quality === "grass" ? 0.34 : 1.35) : 0;
      euler.set(0, spec.rot + (extra ? angle : 0), 0);
      quaternion.setFromEuler(euler);
      position.set(spec.x + Math.cos(angle) * spread, spec.y, spec.z + Math.sin(angle) * spread);
      const shrink = extra ? 0.8 + frac * 0.16 : 1;
      scale.set(spec.scale * shrink, (spec.scaleY ?? spec.scale) * shrink, spec.scale * shrink);
      matrix.compose(position, quaternion, scale);
      mesh.setMatrixAt(i, matrix);
      mesh.setColorAt(i, spec.color ?? white);
    }
    mesh.count = list.length;
    mesh.name = "slice-instanced";
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    mesh.computeBoundingSphere();
    mesh.castShadow = options.castShadow ?? false;
    mesh.userData.baseCastShadow = mesh.castShadow;
    mesh.receiveShadow = true;
    this.sliceGroup.add(mesh);
    this.sliceMeshes.push(mesh);
    if (options.quality) this.qualityMeshes.push({ mesh, full: list.length, capacity, kind: options.quality });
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
      const stepMeters = 2.8;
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
          const bandWarp = fbm2(x * 0.035 + 6, z * 0.035, 2) * 1.8;
          let shade = 1.0 + Math.sin((rel + bandWarp) * 2.35) * 0.085
            + Math.sin((rel + bandWarp * 0.4) * 5.7) * 0.035;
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
            if (fraction > 0.465 && fraction < 0.580) { r = 0.46; g = 0.44; b = 0.38; }
            else { r = 0.52; g = 0.49; b = 0.41; }
          } else if (abs < 9.0) {
            // Drainage ditch: damp dark olive in the dip.
            r = 0.26; g = 0.34; b = 0.25;
          } else if (abs < 11) {
            r = 0.48; g = 0.62; b = 0.40;
          } else {
            const dry = valueNoise2(x * 0.03, z * 0.03);
            const grove = fbm2(x * 0.02 + 5, z * 0.02 - 8, 2);
            r = lerp(0.38, 0.62, dry) * (0.82 + grove * 0.3);
            g = lerp(0.56, 0.70, dry) * (0.82 + grove * 0.3);
            b = lerp(0.34, 0.44, dry) * (0.82 + grove * 0.3);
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
        const geo = segmentedRoadQuadGeo(
          sampleAtDistance, sample.s, offset, w, d, 0.034,
          { yaw: (rng() - 0.5) * 0.12, uvScale: [w / 5, d / 5] });
        const shade = 0.66 + rng() * 0.16;
        asphaltBatch.add(
          geo,
          undefined,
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
        // Per vertex station sampling: the hairpin slice is steep and
        // banked, a level 5.2 m edge segment floated over half a metre.
        const geo = segmentedRoadQuadGeo(
          sampleAtDistance, s, offset, len, width, 0.045);
        paintBatch.add(geo, undefined, color);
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
      const curbRed = new THREE.Color(0x6e3a30);
      const curbWhite = new THREE.Color(0x8a8578);
      let curbIndex = 0;
      for (let s = 0.574 * TRACK_LENGTH; s < 0.650 * TRACK_LENGTH; s += 2.2) {
        const sample = sampleAtDistance(s);
        for (const side of [-1, 1]) {
          const offset = side * 5.92;
          // Pitched and rolled with the surface, not level: a yaw only
          // slab on the hairpin grade showed as a floating wedge.
          curbBatch.add(
            new THREE.BoxGeometry(2.24, 0.045, 0.44),
            roadFrameMatrix(sample, offset, 0.022),
            ((curbIndex + (side > 0 ? 0 : 1)) % 2 ? curbRed : curbWhite)
              .clone().multiplyScalar(0.78 + rng() * 0.30)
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
          conformRoadDecalGeo(
            puddleGeo(radius * 0.8, Math.floor(fraction * 20000)),
            sampleAtDistance, sample.s, offset, 0.014),
          undefined,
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
        const geo = segmentedRoadQuadGeo(
          sampleAtDistance, sample.s, offset,
          size, size * (0.7 + rng() * 0.5), 0.042,
          { yaw: (rng() - 0.5) * 1.2 });
        crackBatch.add(geo, undefined, white);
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
      this.addSliceInstanced(new THREE.BoxGeometry(0.44, 0.13, 0.28), this.lampHeadMaterial, headSpecs, {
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
        new THREE.Color(0.58, 0.55, 0.47)
      );
      this.addSliceMesh(padBatch.build(), this.sliceGroundMaterial, { receiveShadow: true });

      // Crates, barrels, cones and the layby sign board leave; an
      // authored props cluster grounds on this pad instead.
      this.recordSuppressed("laybyToyProp", 0.657, cx, cz);
      this.recordSuppressed("laybyToyProp", 0.657, cx, cz);
      this.recordSuppressed("laybyToyProp", 0.657, cx, cz);
      this.recordSuppressed("laybySign", 0.657, cx, cz);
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
      atlasSign(HAIRPIN_SLICE.startFraction + 0.004, lighthouseSide, 12.4, 1.45, 1.8, "hairpin300", "placeArrow");
      atlasSign(0.565, -lighthouseSide, 11.6, 1.25, 1.9, "slow40", "hairpin");
      atlasSign(0.578, lighthouseSide, 12.6, 1.5, 1.85, "hairpin", "chevron");
      for (const fraction of [0.590, 0.606, 0.622]) {
        const sample = sampleAtFraction(fraction);
        const outside = sample.curvature > 0 ? -1 : 1;
        atlasSign(fraction, outside, sample.corridorHalf + 5.4, 1.7, 1.05, "chevron");
      }
      atlasSign(1000 / TRACK_LENGTH, -1, 10.6, 1.05, 1.85, "km1", "placeArrow");
      atlasSign(2000 / TRACK_LENGTH, -1, 10.6, 1.05, 1.85, "km2", "placeArrow");
      this.recordSuppressed("placeSign", 0.688);
      this.addSliceMesh(boardBatch.build(), this.signMaterial, { castShadow: true, receiveShadow: true });
      this.addSliceMesh(postBatch.build(), this.propMaterial, { castShadow: true, receiveShadow: true });
      this.sliceCounts.signBoards = signCount;
    }
    this.sliceCounts.sliceMeshes = this.sliceMeshes.length;
  }

  // -------------------------------------------------------------------------
  // Backdrop: volcano, layered ridges, distant islands, cloud puffs
  // -------------------------------------------------------------------------

  private volcanoGeo(radius: number, height: number, seed: number): THREE.BufferGeometry {
    // Irregular ridge peak, not a cone: high radial and ring counts,
    // spur and gully noise in the radius, strata banding and a patchy
    // snowline. The old 48 by 10 profile with snow from 68 percent
    // height read as a pale pyramid pasted on the sky.
    const radial = 96;
    const rings = 18;
    const positions: number[] = [];
    const colors: number[] = [];
    const uvs: number[] = [];
    const indices: number[] = [];
    const forest = new THREE.Color(0x3d5c42);
    const forestHigh = new THREE.Color(0x5a7358);
    const rock = new THREE.Color(0x6d6558);
    const rockDark = new THREE.Color(0x4c4842);
    const ash = new THREE.Color(0xdfe8ee); // patchy snow
    const craterColor = new THREE.Color(0xf0f4f8); // snow summit
    const color = new THREE.Color();
    const pointAt = (ring: number, seg: number): [number, number, number] => {
      const t = ring / rings;
      const a = (seg / radial) * Math.PI * 2;
      const gully = fbm2(Math.cos(a) * 3.1 + seed, Math.sin(a) * 3.1 - seed, 3);
      const spur = fbm2(Math.cos(a) * 5.3 - seed, Math.sin(a) * 5.3 + seed, 3);
      // Ridge spurs reach out low on the flank and die toward the
      // summit, so the silhouette breaks into ribs and gullies.
      const r = radius * Math.pow(1 - t, 0.78) *
        (0.80 + gully * 0.26 + (spur - 0.5) * 0.34 * (1 - t)) +
        radius * 0.045;
      let y = height * Math.pow(t, 1.22);
      // Summit shoulder irregularity, no crater bowl, no sharp apex.
      y += (fbm2(a * 4.2, t * 6 + seed, 2) - 0.5) * height * 0.05 * (1 - t);
      y -= Math.pow(t, 6) * height * (0.04 + spur * 0.07);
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
        // Forest register climbs the lower flank with grove patching,
        // rock strata band the upper slope, snow sits only above a
        // patchy snowline in gully heads and on the summit shoulder.
        color.copy(forest).lerp(forestHigh,
          clamp(t * 0.8 + gullyPatch * 0.4, 0, 1));
        const strata = 0.5 + 0.5 * Math.sin(
          py * 0.09 + gullyPatch * 6.0 + seed);
        const rockMix = clamp((t - 0.46) / 0.34, 0, 1) *
          (0.38 + strata * 0.48) * (0.55 + gullyPatch * 0.65);
        color.lerp(strata > 0.55 ? rock : rockDark, clamp(rockMix, 0, 0.9));
        const snowLine = 0.80 + (gullyPatch - 0.5) * 0.14;
        if (t > snowLine) {
          color.lerp(t > 0.94 ? craterColor : ash,
            clamp((t - snowLine) / 0.13, 0, 1) * (0.5 + gullyPatch * 0.55));
        }
        const shade = 0.76 + fbm2(px * 0.01 + seed, pz * 0.01, 2) * 0.42;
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
    const segments = 120;
    const positions: number[] = [];
    const colors: number[] = [];
    const uvs: number[] = [];
    const indices: number[] = [];
    const low = new THREE.Color(0x38563f);
    const high = new THREE.Color(0x5f7d63);
    const ridgeRock = new THREE.Color(0x66605a);
    const ridgeSnow = new THREE.Color(0xe6edf2);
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
        const heightFrac = clamp(y / peakHeight, 0, 1);
        color.copy(low).lerp(high, heightFrac * 0.8 + grove * 0.35);
        // Strata flecks on the upper slope, snow only on the highest
        // crest patches so the range reads layered, not white capped.
        const strata = 0.5 + 0.5 * Math.sin(y * 0.07 + grove * 5.0);
        if (heightFrac > 0.5) {
          color.lerp(ridgeRock,
            clamp((heightFrac - 0.5) / 0.4, 0, 1) * (0.25 + strata * 0.4));
        }
        if (heightFrac > 0.86 && grove > 0.42) {
          color.lerp(ridgeSnow,
            clamp((heightFrac - 0.86) / 0.14, 0, 1) * (0.35 + grove * 0.5));
        }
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


  private buildDesktopDressing(): void {
    // Desktop roadside dressing across the whole circuit: power poles with
    // sagging wires, delineator reflectors, boulders and drainage markers.
    // Everything merges into chunk prop batches, wires are one line draw.
    const wirePositions: number[] = [];
    const poleColor = new THREE.Color(0x4b3a2c);
    const crossColor = new THREE.Color(0x5d4a36);
    const insulatorColor = new THREE.Color(0x2d3438);
    const reflectorWhite = new THREE.Color(0xcabfa4);
    const reflectorRed = new THREE.Color(0xb83a2e);
    const rockColor = new THREE.Color(0x6f675c);
    let previousTops: THREE.Vector3[] | null = null;
    let previousFraction = -1;
    for (let fraction = 0.018; fraction < 0.995; fraction += 0.0185) {
      const onBridge = fraction > BRIDGE_A - 0.012 && fraction < BRIDGE_B + 0.012;
      const sample = sampleAtFraction(fraction);
      const chunk = this.chunks[chunkOfFraction(fraction)];
      // Delineators on both shoulders, alternating reflector color.
      for (const side of [-1, 1]) {
        const lateral = side * (sample.corridorHalf + 0.95);
        const x = sample.x + sample.nx * lateral;
        const z = sample.z + sample.nz * lateral;
        const y = terrainHeight(x, z);
        chunk.propBatch.addBox(0.09, 0.82, 0.09, x, y + 0.41, z, insulatorColor, -sample.heading);
        chunk.propBatch.addBox(0.16, 0.11, 0.035,
          x - Math.cos(sample.heading) * 0.055, y + 0.76,
          z - Math.sin(sample.heading) * 0.055,
          side < 0 ? reflectorWhite : reflectorRed, -sample.heading);
      }
      if (onBridge || fraction < 0.035) {
        previousTops = null;
        continue;
      }
      {
        // Japan utility poles and wires in japanWorld.ts own this
        // identity; the old desktop pole line only duplicated them.
        this.suppressIdentity("desktopPowerPole");
        previousTops = null;
        continue;
      }
    }
    const wireGeometry = new THREE.BufferGeometry();
    wireGeometry.setAttribute("position", new THREE.Float32BufferAttribute(wirePositions, 3));
    const wires = new THREE.LineSegments(wireGeometry, new THREE.LineBasicMaterial({
      color: 0x151a1d, transparent: true, opacity: 0.72
    }));
    wires.frustumCulled = false;
    if (wirePositions.length > 0) this.group.add(wires);

    // Large grounded boulders and basalt blocks outside the corridor.
    const rng = mulberry(99173);
    for (let i = 0; i < 260; i++) {
      const fraction = rng();
      if (fraction > BRIDGE_A && fraction < BRIDGE_B) continue;
      const sample = sampleAtFraction(fraction);
      const side = rng() < 0.5 ? -1 : 1;
      const offset = side * (10.5 + rng() * 24);
      const x = sample.x + sample.nx * offset;
      const z = sample.z + sample.nz * offset;
      const y = terrainHeight(x, z);
      if (Math.abs(y - sample.y) > 24) continue;
      if (this.suppressOld("boulderBlob", fraction, x, z, 31)) continue;
      const scale = 0.55 + rng() * 1.65;
      const rock = displacedBlob(scale, 2, 5000 + i, 0.72, 0.34);
      this.chunks[chunkOfFraction(fraction)].propBatch.add(
        rock,
        composeMatrix(x, y + scale * 0.18, z, rng() * Math.PI * 2, 1, 0.72 + rng() * 0.45),
        rockColor.clone().multiplyScalar(0.78 + rng() * 0.42)
      );
      if (Math.abs(offset) < sample.corridorHalf + 4) {
        this.propColliders.push({
          kind: "circle", x, z, radius: scale * 0.8, tag: "boulder"
        });
      }
    }
  }

  private buildBackdrop(qualityName: string): void {
    // Backdrop sits outside the gameplay fog range on High, so it
    // carries baked aerial perspective instead of scene fog: plain
    // vertex color bands at full authored strength, fog off, and a
    // haze emissive tier per distance. The old ground blend tint
    // normalized forest, rock, ash and crater bands to one shade,
    // and linear fog then erased the silhouette entirely.
    const backdropMaterial = new THREE.MeshStandardMaterial({
      vertexColors: true, roughness: 1, metalness: 0,
      envMapIntensity: 0.22, fog: false,
      emissive: 0x8fb0c2, emissiveIntensity: 0.07
    });
    const farBackdropMaterial = backdropMaterial.clone();
    farBackdropMaterial.emissiveIntensity = 0.14;
    const volcano = new THREE.Mesh(this.volcanoGeo(470, 355, 7.3), backdropMaterial);
    volcano.name = "snow-peak";
    volcano.position.set(-330, -8, -880);
    this.group.add(volcano);
    const sisterPeak = new THREE.Mesh(this.volcanoGeo(330, 245, 12.9), backdropMaterial);
    sisterPeak.name = "snow-peak-b";
    sisterPeak.position.set(430, -10, -820);
    this.group.add(sisterPeak);
    const northRidge = new THREE.Mesh(this.ridgeGeo(2400, 265, 3.1), backdropMaterial);
    northRidge.name = "north-ridge";
    northRidge.position.set(-60, 0, -760);
    this.group.add(northRidge);
    const northRidgeFar = new THREE.Mesh(this.ridgeGeo(2900, 340, 8.4), farBackdropMaterial);
    northRidgeFar.name = "north-ridge-far";
    northRidgeFar.position.set(120, 6, -1050);
    this.group.add(northRidgeFar);
    // Distant islands on the sea horizon east and west.
    const islandMaterial = new THREE.MeshStandardMaterial({
      map: this.sliceTextures.ground.map, color: 0x526f58,
      roughness: 1, metalness: 0, flatShading: true, fog: false,
      emissive: 0x8fb0c2, emissiveIntensity: 0.30
    });
    const eastIsland = new THREE.Mesh(displacedBlob(1, 2, 21, 0.30, 0.34), islandMaterial);
    eastIsland.name = "east-headland";
    eastIsland.scale.set(320, 82, 200);
    eastIsland.position.set(960, -14, -310);
    this.group.add(eastIsland);
    const westIsland = new THREE.Mesh(displacedBlob(1, 2, 33, 0.28, 0.34), islandMaterial);
    westIsland.name = "west-headland";
    westIsland.scale.set(360, 72, 220);
    westIsland.position.set(-1000, -12, 285);
    this.group.add(westIsland);
    const southHeadland = new THREE.Mesh(displacedBlob(1, 2, 47, 0.30, 0.34), islandMaterial);
    southHeadland.name = "south-headland";
    southHeadland.scale.set(300, 64, 180);
    southHeadland.position.set(-760, -12, 700);
    this.group.add(southHeadland);

    // Backdrop forest carpet. The hills behind hairpin, garage, spawn
    // and coffee read as smooth domes with lollipop crest trees because
    // individual far impostors cannot cover a slope. One instanced mesh
    // of crossed canopy alpha cards (existing slice canopy texture, one
    // draw, no shadow) carpets every raised slope past the authored
    // rows: clumped by grove noise, darker in valley folds, larger and
    // paler on crests so the silhouette breaks irregularly, fog blended
    // by the standard material. Alpha test cutout with depth write
    // keeps overdraw bounded; instance count scales with quality.
    {
      const cardPositions: number[] = [];
      const cardColors: number[] = [];
      const cardUvs: number[] = [];
      const cardIndices: number[] = [];
      // Three crossed cards, origin at root, unit width and height.
      // Vertex shade runs dark at the root to lit at the crown so the
      // carpet has internal volume instead of flat billboard green.
      for (let card = 0; card < 3; card++) {
        const angle = (card / 3) * Math.PI;
        const dx = Math.cos(angle) * 0.5;
        const dz = Math.sin(angle) * 0.5;
        const base = cardPositions.length / 3;
        const shade = 0.92 + card * 0.07;
        cardPositions.push(-dx, 0, -dz, dx, 0, dz, -dx * 0.86, 1, -dz * 0.86, dx * 0.86, 1, dz * 0.86);
        cardColors.push(
          0.26 * shade, 0.40 * shade, 0.26 * shade,
          0.26 * shade, 0.40 * shade, 0.26 * shade,
          0.54 * shade, 0.70 * shade, 0.46 * shade,
          0.60 * shade, 0.74 * shade, 0.48 * shade
        );
        cardUvs.push(0, 0, 1, 0, 0, 1, 1, 1);
        cardIndices.push(base, base + 1, base + 2, base + 1, base + 3, base + 2);
      }
      const carpetGeo = new THREE.BufferGeometry();
      carpetGeo.setAttribute("position",
        new THREE.BufferAttribute(new Float32Array(cardPositions), 3));
      carpetGeo.setAttribute("color",
        new THREE.BufferAttribute(new Float32Array(cardColors), 3));
      carpetGeo.setAttribute("uv",
        new THREE.BufferAttribute(new Float32Array(cardUvs), 2));
      carpetGeo.setIndex(cardIndices);
      carpetGeo.computeVertexNormals();
      const carpetMaterial = new THREE.MeshStandardMaterial({
        map: this.sliceTextures.canopy,
        alphaTest: 0.36,
        side: THREE.DoubleSide,
        vertexColors: true,
        roughness: 1,
        metalness: 0,
        envMapIntensity: 0.22
      });
      carpetMaterial.color.setRGB(0.52, 0.62, 0.52);
      carpetMaterial.emissive.setRGB(0, 0, 0);
      interface CarpetSpec { x: number; y: number; z: number; w: number; h: number; rot: number; tint: THREE.Color }
      const specs: CarpetSpec[] = [];
      const carpetRng = mulberry(20261227);
      const acceptScale = qualityName === "low" ? 0.5
        : qualityName === "medium" ? 0.78 : 1;
      for (let gx = -648; gx <= 648; gx += 11) {
        for (let gz = -648; gz <= 372; gz += 11) {
          const x = gx + (carpetRng() - 0.5) * 13;
          const z = gz + (carpetRng() - 0.5) * 13;
          const y = terrainHeight(x, z);
          if (y < 10 || y > 152) continue;
          if (nearestTrackCoarse(x, z).distance < 30) continue;
          if (estuaryDistance(x, z) < 42) continue;
          const slope = terrainSlope(x, z);
          if (slope > 0.95) continue;
          const grove = fbm2(x * 0.016 + 21, z * 0.016 - 13, 3);
          const crest = smoothstep(38, 78, y);
          const accept = (0.36 + grove * 0.66 + crest * 0.22) * acceptScale;
          if (carpetRng() > accept) continue;
          const w = 11.5 + carpetRng() * 8.5 + crest * 6;
          const h = w * (0.5 + carpetRng() * 0.12);
          // Valley folds take a deep blue green, crests a paler olive:
          // the same grove field that mottles the terrain skin, so
          // carpet and slope agree instead of pasting on.
          const valley = clamp(1 - crest, 0, 1) * (0.55 + grove * 0.45);
          const tint = new THREE.Color(
            lerp(0.78, 0.50, valley) * (0.88 + carpetRng() * 0.20),
            lerp(0.88, 0.68, valley) * (0.9 + carpetRng() * 0.18),
            lerp(0.72, 0.56, valley) * (0.88 + carpetRng() * 0.18)
          );
          specs.push({
            x, y: y - h * (0.20 + slope * 0.14), z, w, h,
            rot: carpetRng() * Math.PI, tint
          });
        }
      }
      const carpet = new THREE.InstancedMesh(carpetGeo, carpetMaterial, specs.length);
      carpet.name = "BackdropForestCarpet";
      const matrix = new THREE.Matrix4();
      const quaternion = new THREE.Quaternion();
      const euler = new THREE.Euler();
      specs.forEach((spec, index) => {
        euler.set(0, spec.rot, 0);
        quaternion.setFromEuler(euler);
        matrix.compose(
          new THREE.Vector3(spec.x, spec.y, spec.z),
          quaternion,
          new THREE.Vector3(spec.w, spec.h, spec.w)
        );
        carpet.setMatrixAt(index, matrix);
        carpet.setColorAt(index, spec.tint);
      });
      carpet.instanceMatrix.needsUpdate = true;
      if (carpet.instanceColor) carpet.instanceColor.needsUpdate = true;
      carpet.castShadow = false;
      carpet.receiveShadow = false;
      carpet.computeBoundingSphere();
      this.group.add(carpet);
      this.group.userData.forestCarpetInstances = specs.length;
    }

    // Merged cloud puffs drifting far above the circuit.
    const cloudBatch = new GeoBatch();
    const rng = mulberry(77123);
    const cloudColor = new THREE.Color(0xe8eef2);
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
        vertexColors: true, transparent: true, opacity: 0.12, depthWrite: false, fog: false
      })
    );
    clouds.name = "clouds";
    clouds.renderOrder = -5;
    clouds.frustumCulled = false;
    this.cloudGroup.add(clouds);
    this.group.add(this.cloudGroup);
  }


  // -------------------------------------------------------------------------
  // Authored Blender asset gate: Kaze sector dressing only. Vegetation and
  // building kits are placed at spawn, harbor, coffee forest and hairpin
  // representative frames. The rest of the circuit keeps the existing
  // procedural dressing until the asset route passes its screenshot gate.
  // -------------------------------------------------------------------------

  private authoredPlacement(
    fraction: number,
    offset: number,
    scale: number | THREE.Vector3,
    rotationY?: number,
    yOverride?: number,
    options: {
      color?: THREE.Color;
      leanX?: number;
      leanZ?: number;
      sink?: number;
    } = {}
  ): AuthoredPlacement {
    const sample = sampleAtFraction(fraction);
    const x = sample.x + sample.nx * offset;
    const z = sample.z + sample.nz * offset;
    const y = yOverride ?? terrainHeight(x, z) - (options.sink ?? 0.08);
    const facingRoad = Math.atan2(-sample.nx * Math.sign(offset || 1), -sample.nz * Math.sign(offset || 1));
    return {
      position: new THREE.Vector3(x, y, z),
      rotationY: rotationY ?? facingRoad,
      leanX: options.leanX,
      leanZ: options.leanZ,
      scale,
      color: options.color
    };
  }

  /**
   * Authored gate placement with distance LOD. Old dressing is already
   * suppressed in these sectors, so this is replacement planting, not
   * decoration over the procedural frame:
   * - hero trees near the road swap LOD0, LOD1, impostor by cell distance
   * - mid trees never pay LOD0, far backdrop rows are impostor only
   * - buildings lead each sector and swap LOD0 to LOD1, never vanish
   *   inside draw distance
   * - shrub, grass and groundcover are single LOD with short radii
   * Buildings and props merge into 0.03 fraction super cells (about
   * 72 m) across variants by shared facade surface; trees and ground
   * stay instanced per asset and tier. update() toggles a handful of
   * groups per frame instead of whole sectors. Every placement also
   * drops a leaf litter or gravel
   * patch plus a soft contact disc, so trunks and foundations sit in
   * the ground instead of on it.
   */
  private async loadAuthoredGateAssets(): Promise<void> {
    if (typeof window === "undefined" || this.authoredLoadStarted) return;
    this.authoredLoadStarted = true;
    type Key = "broadleaf" | "broadleafB" | "pine" | "pineB" | "palm" | "palmB" |
      "shrub" | "shrubB" | "grass" | "grassB" | "groundcover" | "groundcoverB" |
      "coffeeShrub" |
      "warehouse" | "warehouseB" | "village" | "villageB" | "villageC" |
      "coffee" | "coffeeB" | "coffeeC" | "keeper" | "keeperB" |
      "props" | "propsB";
    type Lod = "lod0" | "lod1" | "impostor" | "single";
    type Tier = "hero" | "mid" | "far" | "building" | "ground";
    const files: Record<Key, Partial<Record<Lod, string>>> = {
      broadleaf: {
        lod0: "vegetation-broadleaf-lod0.glb", lod1: "vegetation-broadleaf-lod1.glb",
        impostor: "vegetation-broadleaf-impostor.glb"
      },
      pine: {
        lod0: "vegetation-pine-lod0.glb", lod1: "vegetation-pine-lod1.glb",
        impostor: "vegetation-pine-impostor.glb"
      },
      palm: {
        lod0: "vegetation-palm-lod0.glb", lod1: "vegetation-palm-lod1.glb",
        impostor: "vegetation-palm-impostor.glb"
      },
      broadleafB: {
        lod0: "vegetation-broadleaf-b-lod0.glb", lod1: "vegetation-broadleaf-b-lod1.glb",
        impostor: "vegetation-broadleaf-b-impostor.glb"
      },
      pineB: {
        lod0: "vegetation-pine-b-lod0.glb", lod1: "vegetation-pine-b-lod1.glb",
        impostor: "vegetation-pine-b-impostor.glb"
      },
      palmB: {
        lod0: "vegetation-palm-b-lod0.glb", lod1: "vegetation-palm-b-lod1.glb",
        impostor: "vegetation-palm-b-impostor.glb"
      },
      shrub: { single: "vegetation-shrub-fern.glb" },
      shrubB: { single: "vegetation-shrub-fern-b.glb" },
      grass: { single: "vegetation-grass-clump.glb" },
      grassB: { single: "vegetation-grass-clump-b.glb" },
      groundcover: { single: "vegetation-groundcover.glb" },
      groundcoverB: { single: "vegetation-groundcover-b.glb" },
      coffeeShrub: { single: "vegetation-coffee-shrub.glb" },
      warehouse: {
        lod0: "building-harbor-warehouse-lod0.glb", lod1: "building-harbor-warehouse-lod1.glb"
      },
      warehouseB: {
        lod0: "building-harbor-warehouse-b-lod0.glb", lod1: "building-harbor-warehouse-b-lod1.glb"
      },
      village: {
        lod0: "building-village-house-lod0.glb", lod1: "building-village-house-lod1.glb"
      },
      villageB: {
        lod0: "building-village-house-b-lod0.glb", lod1: "building-village-house-b-lod1.glb"
      },
      villageC: {
        lod0: "building-village-house-c-lod0.glb", lod1: "building-village-house-c-lod1.glb"
      },
      coffee: {
        lod0: "building-coffee-farmhouse-lod0.glb", lod1: "building-coffee-farmhouse-lod1.glb"
      },
      coffeeB: {
        lod0: "building-coffee-farmhouse-b-lod0.glb", lod1: "building-coffee-farmhouse-b-lod1.glb"
      },
      coffeeC: {
        lod0: "building-coffee-farmhouse-c-lod0.glb", lod1: "building-coffee-farmhouse-c-lod1.glb"
      },
      keeper: {
        lod0: "building-keeper-cottage-lod0.glb", lod1: "building-keeper-cottage-lod1.glb"
      },
      keeperB: {
        lod0: "building-keeper-cottage-b-lod0.glb", lod1: "building-keeper-cottage-b-lod1.glb"
      },
      props: { single: "building-props-cluster-lod0.glb" },
      propsB: { single: "building-props-cluster-b-lod0.glb" }
    };
    // Progressive authored loading. Records are generated first (below)
    // with no GLB resident, grounding discs land immediately, then four
    // waves place what the frame needs in priority order:
    //   wave1 buildings LOD1 + props + hero/mid tree LOD1 + ground single
    //         (variant B records ride the variant A template as a
    //         placeholder so the first authored frame is already dense)
    //   wave2 building and hero tree LOD0
    //   wave3 impostors (far backdrop) + variant B LOD1/single upgrade
    //   wave4 variant B LOD0 and impostors
    // Instantiation yields to the main thread between cells, so startup
    // never pays all 33 GLBs or one giant instantiate burst before the
    // first authored frame. Dataset progress walks wave1..wave4..final;
    // shot mode waits for final, normal play just fills in.
    const rng = mulberry(20261226);
    const jitter = (amount: number) => (rng() - 0.5) * amount;
    interface Record_ {
      key: Key;
      tier: Tier;
      sector: string;
      fraction: number;
      offset: number;
      placement: AuthoredPlacement;
    }
    const records: Record_[] = [];
    const reserves: Array<{ fraction: number; offset: number; along: number; lateral: number }> = [];
    const sectorOf = (fraction: number): string => {
      const f = ((fraction % 1) + 1) % 1;
      if (f >= 0.955 || f < 0.022) return "spawn";
      if (f < 0.135) return "village";
      if (f >= 0.375 && f < 0.4805) return "cedarPass";
      return "hairpin";
    };
    // Japan identity: authored tropical and harbor building families
    // never place and never load. Japan procedural konbini, houses,
    // farm warehouse and torii carry building identity instead.
    // Reserves still push in building(), so trees keep clear of the
    // Japan house plots.
    const suppressedAuthoredKeys = new Set<Key>([
      "palm", "palmB", "coffeeShrub",
      "warehouse", "warehouseB", "village", "villageB", "villageC",
      "coffee", "coffeeB", "coffeeC", "keeper", "keeperB",
      "props", "propsB"
    ]);
    const addRecord = (
      key: Key, tier: Tier, fraction: number, offset: number, placement: AuthoredPlacement
    ): void => {
      if (suppressedAuthoredKeys.has(key)) {
        this.suppressIdentity(`authored:${key}`);
        return;
      }
      records.push({ key, tier, sector: sectorOf(fraction), fraction, offset, placement });
    };
    // Canopy budget suppression. Branch vegetation plants the coffee
    // corridor at the same laterals as the authored mid and far rows
    // and the authored coffee shrub rows, so comparable authored
    // records thin out by deterministic hash instead of stacking a
    // third crown generation. Hero trees stay: they lead the frame
    // and carry the shadow pass. Counts publish to dataset so the
    // capture manifest proves suppression, not density luck.
    const canopySuppress = (
      category: string, fraction: number, offset: number, keep: number
    ): boolean => {
      const f = ((fraction % 1) + 1) % 1;
      if (f < 0.375 || f >= 0.4805) return false;
      if (gateHash(f * TRACK_LENGTH, offset, category.length * 13 + 7) < keep) {
        return false;
      }
      this.canopyBudgetSuppressed[category] =
        (this.canopyBudgetSuppressed[category] ?? 0) + 1;
      this.canopyBudgetSuppressed.total =
        (this.canopyBudgetSuppressed.total ?? 0) + 1;
      return true;
    };
    const nearReserve = (fraction: number, offset: number, pad: number): boolean =>
      reserves.some((reserve) => {
        let df = Math.abs(fraction - reserve.fraction);
        df = Math.min(df, 1 - df);
        return df * TRACK_LENGTH < reserve.along + pad &&
          Math.abs(offset - reserve.offset) < reserve.lateral + pad;
      });
    const slopeAt = (x: number, z: number): number => Math.hypot(
      terrainHeight(x + 3, z) - terrainHeight(x - 3, z),
      terrainHeight(x, z + 3) - terrainHeight(x, z - 3)
    ) / 6;

    // Buildings first: they reserve their ground so trees, shrubs and
    // grass never grow through walls, porches or warehouse aprons.
    const building = (
      key: Key, fraction: number, offset: number,
      scale: number | THREE.Vector3, rotationY?: number, yOverride?: number
    ): void => {
      const palettes = [
        [1.02, 0.94, 0.84], [0.90, 0.96, 1.04], [1.04, 0.93, 0.80],
        [0.90, 0.97, 0.88], [0.96, 1.00, 0.90]
      ] as const;
      const tint = palettes[Math.floor(rng() * palettes.length)];
      // Deterministic placement jitter breaks the dollhouse row
      // without consuming the shared rng stream that planting uses.
      const h1 = gateHash(fraction * TRACK_LENGTH, offset, 41);
      const h2 = gateHash(fraction * TRACK_LENGTH, offset, 97);
      const isWarehouse = key.startsWith("warehouse");
      const isProps = key.startsWith("props");
      const offsetJitter = isProps ? 0 : (h1 - 0.5) * (isWarehouse ? 2 : 3);
      const placedOffset = offset + offsetJitter;
      const sample = sampleAtFraction(fraction);
      const facingRoad = Math.atan2(
        -sample.nx * Math.sign(placedOffset || 1),
        -sample.nz * Math.sign(placedOffset || 1)
      );
      const rotationJitter = isProps ? 0
        : (h2 - 0.5) * (isWarehouse ? 0.04 : key.startsWith("coffee") ? 0.10 : 0.07);
      const placedScale = typeof scale === "number" && !isProps
        ? new THREE.Vector3(scale, scale * (0.94 + h1 * 0.16), scale)
        : scale;
      const placement = this.authoredPlacement(
        fraction, placedOffset, placedScale,
        (rotationY ?? facingRoad) + rotationJitter, yOverride, {
          sink: isProps ? 0.12 : 0.14,
          color: new THREE.Color(tint[0], tint[1], tint[2])
        });
      addRecord(key, isProps ? "ground" : "building", fraction, placedOffset, placement);
      reserves.push({
        fraction, offset: placedOffset,
        along: key.startsWith("warehouse") ? 23 : key.startsWith("props") ? 7 : 14,
        lateral: key.startsWith("warehouse") ? 16 : key.startsWith("props") ? 6 : 10
      });
    };
    // Spawn and harbor: village street on the infield, authored
    // warehouses as the sea side lead, props at the road edge.
    const villageCycle: Key[] = ["village", "villageB", "villageC"];
    [
      [0.968, -39, 1.18], [0.988, -44, 1.26], [0.008, -38, 1.12], [0.030, -43, 1.22],
      [0.078, -42, 1.16], [0.098, -45, 1.28], [0.118, -40, 1.14], [0.132, -42, 1.20]
    ].forEach(([fraction, offset, scale], index) =>
      building(villageCycle[index % villageCycle.length], fraction, offset, scale));
    [[0.010, 1.40, 1.18], [0.046, 1.48, 1.38], [0.084, 1.44, 1.26], [0.116, 1.38, 1.44]].forEach(
      ([fraction, sx, sy], index) => building(index % 2 ? "warehouseB" : "warehouse",
        fraction, 66, new THREE.Vector3(sx, sy, 1.36), Math.PI, 0.80));
    building("props", 0.982, -24, 0.92);
    building("propsB", 0.020, -25, 1.0);
    building("warehouseB", 0.068, 57, new THREE.Vector3(1.34, 1.34, 1.30), Math.PI, 0.80);
    building("props", 0.064, 26, 1.02, Math.PI, 1.0);
    building("propsB", 0.042, -22, 0.98);
    building("props", 0.086, -23, 0.94);
    building("propsB", 0.096, -26, 0.9);
    building("props", 0.122, 25, 0.96, Math.PI, 1.0);
    // Coffee: farmhouses lead, village and keeper support, props laybys.
    building("keeper", 0.388, 23, 1.0);
    building("coffee", 0.398, -22, 1.10);
    building("villageB", 0.414, 21, 1.05);
    building("coffeeB", 0.449, -20.5, 1.22);
    building("coffeeC", 0.436, -27, 1.12);
    // Clearing reserve around the lead farmhouse so hero crowns frame
    // the house instead of growing through the sight line from staging.
    reserves.push({ fraction: 0.445, offset: -21, along: 34, lateral: 14 });
    building("villageC", 0.462, 20, 1.10);
    building("village", 0.450, 24, 1.02);
    building("coffee", 0.464, -24, 1.06);
    building("villageB", 0.476, 23, 1.08);
    building("props", 0.422, -18, 0.92);
    building("propsB", 0.452, 18, 0.98);
    building("props", 0.470, -19, 0.9);
    // Hairpin: keeper on the lighthouse pad, set back cottages on the
    // approach and exit, props on the old layby pad.
    {
      const cottageX = LIGHTHOUSE_POS.x + 13;
      const cottageZ = LIGHTHOUSE_POS.z + 7;
      addRecord("keeperB", "building", 0.605, 42, {
        position: new THREE.Vector3(cottageX, terrainHeight(cottageX, cottageZ) - 0.18, cottageZ),
        rotationY: 0.7,
        scale: 1.0,
        color: new THREE.Color(0.97, 0.95, 0.91)
      });
      reserves.push({ fraction: 0.605, offset: 42, along: 14, lateral: 10 });
    }
    building("keeperB", 0.556, -38, 1.02);
    building("coffeeC", 0.524, -41, 1.04);
    building("villageC", 0.688, 38, 1.04);
    building("coffeeB", 0.706, -40, 1.02);
    {
      const layby = sampleAtFraction(0.657);
      const outside = layby.curvature > 0 ? -1 : 1;
      building("propsB", 0.657, outside * (layby.corridorHalf + 7.6), 0.95);
    }
    building("props", 0.545, -18, 0.88);
    building("propsB", 0.690, -18, 0.92);

    // Trees with species tint, lean and non uniform scale so one hero
    // variant per species does not read as clones down a row.
    const treeTint = (key: Key): THREE.Color => {
      // Gains stay at or under 1: the old above unity green channel
      // pushed authored crowns saturated against branch and japan
      // trees in the same frame.
      if (key.startsWith("pine")) {
        return new THREE.Color(0.84 + rng() * 0.12, 0.90 + rng() * 0.10, 0.84 + rng() * 0.10);
      }
      if (key.startsWith("palm")) {
        return new THREE.Color(0.90 + rng() * 0.10, 0.94 + rng() * 0.06, 0.84 + rng() * 0.10);
      }
      return new THREE.Color(0.88 + rng() * 0.12, 0.92 + rng() * 0.08, 0.84 + rng() * 0.10);
    };
    const plantTree = (
      key: Key, tier: Tier, fraction: number, offset: number, scaleBase: number
    ): boolean => {
      if (tier === "mid" && canopySuppress("authoredMidTree", fraction, offset, 0.36)) {
        return false;
      }
      if (tier === "far" && Math.abs(offset) > 96 &&
        canopySuppress("authoredFarTree", fraction, offset, 0.48)) {
        return false;
      }
      if (Math.abs(offset) < 13.5) return false;
      if (nearReserve(fraction, offset, tier === "hero" ? 3 : 1)) return false;
      const sample = sampleAtFraction(fraction);
      const x = sample.x + sample.nx * offset;
      const z = sample.z + sample.nz * offset;
      const y = terrainHeight(x, z);
      // Water, estuary shore and steep faces reject at every tier.
      // The old far slope limit of 2.7 planted impostor rows on near
      // vertical cliff and ravine walls.
      if (y < 1.1 || estuaryDistance(x, z) < 38) return false;
      const rel = y - sample.y;
      if (tier === "hero" && (rel > 22 || rel < -24)) return false;
      if (tier === "mid" && (rel > 44 || rel < -40)) return false;
      if (tier === "far" && (rel > 98 || rel < -72)) return false;
      if (slopeAt(x, z) > (tier === "far" ? 1.0 : tier === "mid" ? 0.9 : 0.78)) return false;
      if (Math.hypot(x - LIGHTHOUSE_POS.x, z - LIGHTHOUSE_POS.z) < 21) return false;
      // Scale caps per tier keep far rows in the same size language as
      // hero crowns; raw far rows reached 3.0 and read as giants.
      const scaleCap = tier === "far" ? 1.85 : tier === "mid" ? 1.55 : 1.38;
      const s = Math.min(scaleCap, scaleBase * (0.9 + rng() * 0.2));
      const variantKey = (rng() < 0.46 ? `${key}B` : key) as Key;
      addRecord(variantKey, tier, fraction, offset, this.authoredPlacement(
        fraction, offset,
        new THREE.Vector3(
          s * (0.92 + rng() * 0.18),
          s * (0.90 + rng() * 0.26),
          s * (0.92 + rng() * 0.18)
        ),
        rng() * Math.PI * 2,
        undefined,
        {
          sink: 0.14,
          color: treeTint(key),
          leanX: jitter(0.055),
          leanZ: jitter(0.055)
        }
      ));
      return true;
    };
    interface RowSpec {
      from: number; to: number; step: number; side: number;
      offsetMin: number; offsetMax: number; tier: Tier;
      species: Array<[Key, number]>; scaleMin: number; scaleMax: number;
      skip: number; lighthouseCorridor?: boolean;
    }
    const plantRow = (row: RowSpec): void => {
      const totalWeight = row.species.reduce((sum, [, w]) => sum + w, 0);
      for (let f = row.from + rng() * row.step; f < row.to; f += row.step * (0.82 + rng() * 0.38)) {
        if (rng() < row.skip) continue;
        const offset = row.side * (row.offsetMin + rng() * (row.offsetMax - row.offsetMin));
        const fraction = ((f % 1) + 1) % 1;
        // Keep the lighthouse readable from the hairpin approach: no
        // coast side crowns inside the sight corridor.
        if (row.lighthouseCorridor && row.side > 0 &&
          fraction > 0.565 && fraction < 0.652 &&
          Math.abs(offset) < (row.tier === "far" ? 30 : 32)) continue;
        let roll = rng() * totalWeight;
        let key: Key = row.species[0][0];
        for (const [candidate, weight] of row.species) {
          roll -= weight;
          if (roll <= 0) { key = candidate; break; }
        }
        if (key === "palm") {
          key = "broadleaf";
          this.suppressIdentity("authoredPalmRemapped");
        }
        const speciesScale = key === "pine" ? 0.88 : 0.95;
        const rawScale = (row.scaleMin + rng() * (row.scaleMax - row.scaleMin)) * speciesScale;
        const scale = row.tier === "hero"
          ? Math.min(1.32, Math.max(1.02, rawScale)) : rawScale;
        plantTree(key, row.tier, f, offset, scale);
      }
    };
    // Spawn and harbor rows, linear fraction across the wrap.
    plantRow({ from: 0.958, to: 1.132, step: 0.0056, side: -1, offsetMin: 14.5, offsetMax: 20, tier: "hero", species: [["broadleaf", 0.62], ["palm", 0.38]], scaleMin: 1.22, scaleMax: 1.52, skip: 0.06 });
    plantRow({ from: 0.958, to: 1.132, step: 0.0068, side: 1, offsetMin: 14, offsetMax: 19, tier: "hero", species: [["palm", 0.78], ["broadleaf", 0.22]], scaleMin: 1.15, scaleMax: 1.42, skip: 0.12 });
    plantRow({ from: 0.958, to: 1.132, step: 0.0082, side: -1, offsetMin: 50, offsetMax: 64, tier: "mid", species: [["broadleaf", 0.82], ["palm", 0.18]], scaleMin: 1.30, scaleMax: 1.62, skip: 0.08 });
    plantRow({ from: 0.958, to: 1.132, step: 0.0095, side: 1, offsetMin: 30, offsetMax: 38, tier: "mid", species: [["palm", 0.7], ["broadleaf", 0.3]], scaleMin: 1.25, scaleMax: 1.50, skip: 0.18 });
    plantRow({ from: 0.958, to: 1.132, step: 0.0085, side: -1, offsetMin: 72, offsetMax: 108, tier: "far", species: [["broadleaf", 1]], scaleMin: 1.8, scaleMax: 2.5, skip: 0.04 });
    plantRow({ from: 0.958, to: 1.132, step: 0.010, side: 1, offsetMin: 80, offsetMax: 112, tier: "far", species: [["palm", 0.6], ["broadleaf", 0.4]], scaleMin: 1.7, scaleMax: 2.3, skip: 0.10 });
    // Canopy wall: a second mid layer behind the hero row so the frame
    // reads layered forest and street trees, not individual specimens.
    // Mid tier caps at LOD1 and does not cast shadow, so density here
    // costs triangles without multiplying shadow draws.
    plantRow({ from: 0.958, to: 1.132, step: 0.0074, side: -1, offsetMin: 24, offsetMax: 36, tier: "mid", species: [["broadleaf", 0.72], ["palm", 0.28]], scaleMin: 1.28, scaleMax: 1.58, skip: 0.05 });
    plantRow({ from: 0.958, to: 1.132, step: 0.0086, side: 1, offsetMin: 23, offsetMax: 31, tier: "mid", species: [["palm", 0.66], ["broadleaf", 0.34]], scaleMin: 1.22, scaleMax: 1.48, skip: 0.10 });
    // Coffee rows.
    for (const side of [-1, 1]) {
      plantRow({ from: 0.378, to: 0.478, step: 0.0064, side, offsetMin: 14.5, offsetMax: 22, tier: "hero", species: [["pine", 0.55], ["broadleaf", 0.45]], scaleMin: 1.18, scaleMax: 1.48, skip: 0.07 });
      plantRow({ from: 0.378, to: 0.478, step: 0.0088, side, offsetMin: 26, offsetMax: 38, tier: "mid", species: [["pine", 0.60], ["broadleaf", 0.40]], scaleMin: 1.30, scaleMax: 1.62, skip: 0.07 });
      plantRow({ from: 0.378, to: 0.478, step: 0.0088, side, offsetMin: 44, offsetMax: 96, tier: "far", species: [["pine", 0.65], ["broadleaf", 0.35]], scaleMin: 1.8, scaleMax: 2.6, skip: 0.04 });
      plantRow({ from: 0.378, to: 0.478, step: 0.012, side, offsetMin: 100, offsetMax: 150, tier: "far", species: [["pine", 0.65], ["broadleaf", 0.35]], scaleMin: 2.2, scaleMax: 3.0, skip: 0.05 });
      // Canopy wall infill between hero and mid rows, cluster gaps kept
      // by skip so sky holes survive.
      plantRow({ from: 0.378, to: 0.478, step: 0.0078, side, offsetMin: 21, offsetMax: 30, tier: "mid", species: [["pine", 0.58], ["broadleaf", 0.42]], scaleMin: 1.24, scaleMax: 1.54, skip: 0.14 });
    }
    // Terrace planting: the coffee cut walls are authored profile
    // geometry, so trees and shrubs must sit on the profile height, not
    // on terrainHeight behind it. Without this the terraces read as
    // manicured grass ramps with no canopy. Profile fractions match
    // gateTerrain COFFEE_PROFILE tread heights.
    for (const side of [1]) {
      const benches: Array<[number, number]> = [[17.5, 0.24], [23.5, 0.40], [29.5, 0.57]];
      benches.forEach(([dist, profF], benchIndex) => {
        for (let f = 0.382 + benchIndex * 0.0031; f < 0.476; f += 0.0074 * (0.8 + rng() * 0.5)) {
          if (rng() < 0.10) continue;
          if (benchIndex > 0 &&
            canopySuppress("authoredTerraceTree", f, side * dist, 0.40)) continue;
          const offset = side * (dist + jitter(2.4));
          if (nearReserve(f, offset, 2)) continue;
          const sample = sampleAtFraction(f);
          const probeX = sample.x + sample.nx * side * 38;
          const probeZ = sample.z + sample.nz * side * 38;
          const topRel = clamp(terrainHeight(probeX, probeZ) - sample.y, 0, 17);
          if (topRel < 9) continue;
          const y = sample.y - 0.3 + profF * topRel;
          const key = (rng() < 0.58 ? "pine" : "broadleaf") as Key;
          const variantKey = (rng() < 0.46 ? `${key}B` : key) as Key;
          const sc = 1.05 + rng() * 0.42;
          addRecord(variantKey, benchIndex === 0 ? "hero" : "mid", f, offset,
            this.authoredPlacement(f, offset,
              new THREE.Vector3(sc, sc * (0.92 + rng() * 0.24), sc),
              rng() * Math.PI * 2, y,
              { sink: 0.22, color: treeTint(key), leanX: jitter(0.05), leanZ: jitter(0.05) }));
          // Shrub understory between terrace trees on the same bench.
          if (rng() < 0.82) {
            const sf = f + 0.0042;
            const sOffset = side * (dist + jitter(3.0));
            if (!nearReserve(sf, sOffset, 0)) {
              const sSample = sampleAtFraction(sf);
              const sProbeX = sSample.x + sSample.nx * side * 38;
              const sProbeZ = sSample.z + sSample.nz * side * 38;
              const sTop = clamp(terrainHeight(sProbeX, sProbeZ) - sSample.y, 0, 17);
              const sy = sSample.y - 0.3 + profF * sTop;
              const shrubKey = (rng() < 0.46 ? "shrubB" : "shrub") as Key;
              const ss = 1.7 + rng() * 0.9;
              addRecord(shrubKey, "ground", sf, sOffset,
                this.authoredPlacement(sf, sOffset,
                  new THREE.Vector3(ss, ss * 0.82, ss),
                  rng() * Math.PI * 2, sy,
                  { sink: 0.18, color: new THREE.Color(0.82, 0.9, 0.72) }));
            }
          }
        }
      });
    }
    // Coffee left understory: shrub and groundcover records down the
    // canopy slope so the forest floor reads planted between hero
    // trunks. They land in the existing ground cells, so density grows
    // without new draws. Clearing sight line stays open.
    for (let f = 0.380; f < 0.478; f += 0.0046 * (0.8 + rng() * 0.45)) {
      const offset = -(17 + rng() * 26);
      if (nearReserve(f, offset, 1)) continue;
      const sample = sampleAtFraction(f);
      const x = sample.x + sample.nx * offset;
      const z = sample.z + sample.nz * offset;
      const y = terrainHeight(x, z);
      if (Math.abs(y - sample.y) > 16) continue;
      const key = (rng() < 0.38
        ? (rng() < 0.46 ? "shrubB" : "shrub")
        : (rng() < 0.46 ? "groundcoverB" : "groundcover")) as Key;
      const sc = 1.9 + rng() * 1.3;
      addRecord(key, "ground", f, offset, this.authoredPlacement(
        f, offset, new THREE.Vector3(sc, sc * (0.78 + rng() * 0.3), sc),
        rng() * Math.PI * 2, y,
        { sink: 0.16, color: new THREE.Color(0.74 + rng() * 0.14, 0.86 + rng() * 0.12, 0.64 + rng() * 0.12) }));
    }
    // Hairpin rows: dense cut side, open coast side with lighthouse gap.
    plantRow({ from: 0.483, to: 0.727, step: 0.0068, side: -1, offsetMin: 13.8, offsetMax: 20, tier: "hero", species: [["pine", 0.62], ["broadleaf", 0.38]], scaleMin: 1.20, scaleMax: 1.52, skip: 0.05 });
    plantRow({ from: 0.483, to: 0.727, step: 0.0084, side: 1, offsetMin: 15, offsetMax: 23, tier: "hero", species: [["broadleaf", 0.55], ["pine", 0.32], ["palm", 0.13]], scaleMin: 1.15, scaleMax: 1.45, skip: 0.10, lighthouseCorridor: true });
    plantRow({ from: 0.483, to: 0.727, step: 0.0086, side: -1, offsetMin: 28, offsetMax: 44, tier: "mid", species: [["pine", 0.65], ["broadleaf", 0.35]], scaleMin: 1.32, scaleMax: 1.66, skip: 0.06 });
    plantRow({ from: 0.483, to: 0.727, step: 0.010, side: 1, offsetMin: 32, offsetMax: 48, tier: "mid", species: [["broadleaf", 0.50], ["pine", 0.50]], scaleMin: 1.28, scaleMax: 1.58, skip: 0.09, lighthouseCorridor: true });
    plantRow({ from: 0.483, to: 0.727, step: 0.0076, side: -1, offsetMin: 21, offsetMax: 31, tier: "mid", species: [["pine", 0.62], ["broadleaf", 0.38]], scaleMin: 1.26, scaleMax: 1.56, skip: 0.12 });
    plantRow({ from: 0.483, to: 0.727, step: 0.0092, side: 1, offsetMin: 25, offsetMax: 36, tier: "mid", species: [["broadleaf", 0.54], ["pine", 0.46]], scaleMin: 1.22, scaleMax: 1.50, skip: 0.16, lighthouseCorridor: true });
    for (const side of [-1, 1]) {
      plantRow({ from: 0.483, to: 0.727, step: 0.0086, side, offsetMin: 42, offsetMax: 82, tier: "far", species: [["pine", 0.68], ["broadleaf", 0.32]], scaleMin: 1.7, scaleMax: 2.4, skip: 0.03, lighthouseCorridor: true });
      plantRow({ from: 0.483, to: 0.727, step: 0.011, side, offsetMin: 82, offsetMax: 145, tier: "far", species: [["pine", 0.68], ["broadleaf", 0.32]], scaleMin: 2.1, scaleMax: 3.0, skip: 0.03, lighthouseCorridor: true });
    }

    // Ground layer: shrub and fern, groundcover mats, grass clumps along
    // both shoulders. Grass scale is wide and low so clumps read as a
    // planted edge, not green spikes.
    const groundPlant = (
      key: Key, fraction: number, offset: number, scale: THREE.Vector3, sink: number
    ): void => {
      if (key === "grass" &&
        canopySuppress("authoredGrass", fraction, offset, 0.52)) return;
      if (nearReserve(fraction, offset, -4)) return;
      const sample = sampleAtFraction(fraction);
      const x = sample.x + sample.nx * offset;
      const z = sample.z + sample.nz * offset;
      if (nearestTrackCoarse(x, z).distance < 8.3) return;
      const y = terrainHeight(x, z);
      if (y < 1.0 || Math.abs(y - sample.y) > 9) return;
      if (estuaryDistance(x, z) < 34 || slopeAt(x, z) > 0.85) return;
      const variantKey = (rng() < 0.46 ? `${key}B` : key) as Key;
      addRecord(variantKey, "ground", fraction, offset, this.authoredPlacement(
        fraction, offset, scale, rng() * Math.PI * 2, undefined,
        {
          sink,
          color: new THREE.Color(0.80 + rng() * 0.12, 0.88 + rng() * 0.10, 0.70 + rng() * 0.12),
          leanX: jitter(0.04), leanZ: jitter(0.04)
        }
      ));
    };
    const groundRows = (from: number, to: number, shrubStep: number, grassStep: number): void => {
      let index = 0;
      for (let f = from; f < to; f += shrubStep * (0.8 + rng() * 0.45), index++) {
        const side = index % 2 ? 1 : -1;
        const fraction = ((f % 1) + 1) % 1;
        for (const shrubSide of rng() < 0.62 ? [-1, 1] : [side]) {
          if (shrubSide > 0 && fraction > 0.578 && fraction < 0.632) continue;
          const s = 1.05 + rng() * 0.50;
          groundPlant("shrub", f + jitter(shrubStep * 0.4), shrubSide * (11.2 + rng() * 4.6),
            new THREE.Vector3(s, s * (0.85 + rng() * 0.4), s), 0.05);
        }
        if (rng() > 0.08) {
          const s = 1.15 + rng() * 0.50;
          groundPlant("groundcover", f + shrubStep * 0.45, -side * (10.2 + rng() * 3.6),
            new THREE.Vector3(s, s * 0.62, s), 0.02);
        }
      }
      for (let f = from; f < to; f += grassStep * (0.8 + rng() * 0.45)) {
        for (const side of [-1, 1]) {
          if (rng() < 0.10) continue;
          const w = 1.25 + rng() * 0.60;
          groundPlant("grass", f + jitter(grassStep * 0.5), side * (9.0 + rng() * 3.8),
            new THREE.Vector3(w, 0.95 + rng() * 0.40, w), 0.03);
          if (rng() < 0.52) {
            const w2 = 1.10 + rng() * 0.50;
            groundPlant("grass", f + jitter(grassStep * 0.5), side * (12.6 + rng() * 3.8),
              new THREE.Vector3(w2, 0.85 + rng() * 0.35, w2), 0.03);
          }
        }
      }
    };
    groundRows(0.958, 1.132, 0.0042, 0.0019);
    groundRows(0.378, 0.478, 0.0039, 0.0018);
    groundRows(0.483, 0.727, 0.0044, 0.0018);
    // Authored coffee shrub rows on the terrace treads, offset from the
    // brutal card rows so the two systems read as cultivated density
    // rather than a double stamped line.
    for (const lateral of [14.7, 18.4, 22.5, 26.8, 31.0, 34.6]) {
      for (let f = 0.379; f < 0.477; f += 0.0016 * (0.85 + rng() * 0.4)) {
        if (rng() < 0.18) continue;
        if (canopySuppress("authoredCoffeeShrub", f, lateral, 0.50)) continue;
        const offset = lateral + jitter(0.5);
        if (nearReserve(f, offset, 0)) continue;
        const sample = sampleAtFraction(f);
        const probeX = sample.x + sample.nx * 38;
        const probeZ = sample.z + sample.nz * 38;
        const topRel = clamp(terrainHeight(probeX, probeZ) - sample.y, 0, 17);
        if (topRel < 7) continue;
        const profileF = clamp((lateral - 11) / 30, 0.12, 0.82);
        const y = sample.y - 0.3 + profileF * topRel;
        const s = 0.95 + rng() * 0.30;
        addRecord("coffeeShrub", "ground", f, offset, this.authoredPlacement(
          f, offset,
          new THREE.Vector3(s, s * (0.95 + rng() * 0.25), s),
          rng() * Math.PI * 2, y,
          {
            sink: 0.05,
            color: new THREE.Color(0.84, 0.92, 0.76),
            leanX: jitter(0.03), leanZ: jitter(0.03)
          }
        ));
      }
    }

    // Cells exist from record generation, before any GLB resolves, so
    // each wave only fills groups into cells that update() already
    // distance-gates with a resident-LOD fallback chain.
    this.authoredTotalRecords = records.length;
    // Trunk colliders for authored hero and mid trees near the
    // corridor, registered before GLBs land so placement and
    // collision agree from the first frame.
    {
      const treeColliders: ColliderInput[] = [];
      for (const record of records) {
        if (record.tier !== "hero" && record.tier !== "mid") continue;
        const sample = sampleAtFraction(record.fraction);
        if (Math.abs(record.offset) > sample.corridorHalf + 8) continue;
        const scale = typeof record.placement.scale === "number"
          ? record.placement.scale : record.placement.scale?.x ?? 1;
        treeColliders.push({
          kind: "circle",
          x: record.placement.position.x,
          z: record.placement.position.z,
          radius: 0.36 * scale,
          tag: "authored-tree"
        });
      }
      registerWorldColliders(treeColliders);
      this.group.userData.authoredTreeColliders = treeColliders.length;
    }
    this.authoredProgress = "records";
    this.group.userData.canopyBudgetSuppressed = this.canopyBudgetSuppressed;
    if (typeof document !== "undefined") {
      document.body.dataset.arcaCanopyBudget =
        JSON.stringify(this.canopyBudgetSuppressed);
    }
    const cellMap = new Map<string, Record_[]>();
    for (const record of records) {
      // Cell merge architecture. Buildings and props clusters share
      // the facade pack across variants, so they group into super
      // cells by sector and bin only, with no per variant key: the
      // static merge in authoredAssets then draws each shared surface
      // once per bin. The bin stays tight (0.03, about 72 m) because
      // the cross variant merge is the win, and a wider bin would
      // drag whole farmhouses across the LOD0 ring and the frustum.
      // Props ride the building super cell instead of their own
      // ground cells; their materials already merge into the facade
      // buckets. Mid and far tree bins widen since impostor and LOD1
      // triangles are cheap against a saved draw. Hero and ground
      // bins stay tight for LOD precision and short ground radii.
      const superCell = record.tier === "building" || record.key.startsWith("props");
      const binSize = superCell ? 0.03
        : record.tier === "far" ? 0.12
        : record.tier === "mid" ? 0.075
        : record.tier === "ground" ? 0.036
        : 0.04;
      const bin = Math.floor((((record.fraction % 1) + 1) % 1) / binSize);
      // Variant B records in mid, far and ground tiers ride the
      // variant A template in the same cell: LOD1, impostor and
      // shrub variety is not readable at those ranges, and separate
      // B cells doubled the mid, ground and far draw count in the
      // coffee frame. Hero keeps both variants at LOD0 range.
      const cellRecordKey = (record.tier !== "hero" && record.tier !== "building")
        ? record.key.replace(/B$/, "") as Key
        : record.key;
      const cellKey = superCell
        ? `${record.sector}:${bin}:building`
        : `${record.sector}:${bin}:${cellRecordKey}:${record.tier}`;
      const list = cellMap.get(cellKey) ?? [];
      list.push(record);
      cellMap.set(cellKey, list);
    }
    interface Cell {
      key: Key;
      tier: Tier;
      sector: string;
      list: Record_[];
      center: THREE.Vector3;
      radius: number;
      groups: Partial<Record<Lod, THREE.Group>>;
      placed: boolean;
    }
    const cells: Cell[] = [];
    for (const list of cellMap.values()) {
      const first = list[0];
      const center = new THREE.Vector3();
      for (const record of list) center.add(record.placement.position);
      center.divideScalar(list.length);
      let radius = 6;
      for (const record of list) {
        radius = Math.max(radius, center.distanceTo(record.placement.position) + 6);
      }
      const superCell = list.some((record) =>
        record.tier === "building" || record.key.startsWith("props"));
      cells.push({
        key: (first.tier !== "hero" && first.tier !== "building")
          ? first.key.replace(/B$/, "") as Key : first.key,
        tier: superCell ? "building" : first.tier,
        sector: first.sector, list,
        center, radius, groups: {}, placed: false
      });
    }
    this.authoredCells = cells.map((cell) => {
      const kinds: Record<string, number> = {};
      const tiers: Record<string, number> = {};
      for (const record of cell.list) {
        kinds[record.key] = (kinds[record.key] ?? 0) + 1;
        tiers[record.tier] = (tiers[record.tier] ?? 0) + 1;
      }
      return {
        center: cell.center, radius: cell.radius, kind: cell.key,
        sector: cell.sector, count: cell.list.length, placed: false,
        tier: cell.tier, kinds, tiers, groups: cell.groups
      };
    });
    const syncPlaced = (): void => {
      cells.forEach((cell, index) => {
        this.authoredCells[index].placed = cell.placed;
      });
      this.publishGateInventory();
    };

    // Grounding discs need no GLB: leaf litter or gravel patch under
    // every building, tree, shrub and props cluster, plus a tighter
    // soft contact disc, visible from the first frame.
    const discGeometry = ((): THREE.BufferGeometry => {
      const positions: number[] = [0, 0, 0];
      const colors: number[] = [1, 1, 1, 1];
      const indices: number[] = [];
      const ring = 20;
      for (let i = 0; i < ring; i++) {
        const a = (i / ring) * Math.PI * 2;
        const r = 0.92 + gateHash(i, 7, 3) * 0.16;
        positions.push(Math.cos(a) * r, 0, Math.sin(a) * r);
        colors.push(1, 1, 1, 0);
      }
      for (let i = 0; i < ring; i++) {
        indices.push(0, 1 + ((i + 1) % ring), 1 + i);
      }
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
      geometry.setAttribute("color", new THREE.Float32BufferAttribute(colors, 4));
      geometry.setIndex(indices);
      return geometry;
    })();
    const discRadius: Partial<Record<Key, [number, number]>> = {
      warehouse: [18, 13.5], warehouseB: [18, 13.5],
      village: [9.5, 8.5], villageB: [9.5, 8.5], villageC: [9.5, 8.5],
      coffee: [10.5, 8.5], coffeeB: [10.5, 8.5], coffeeC: [10.5, 8.5],
      keeper: [8.5, 7.5], keeperB: [8.5, 7.5],
      props: [5.8, 4.8], propsB: [5.8, 4.8], coffeeShrub: [1.5, 1.2],
      broadleaf: [3.6, 3.6], broadleafB: [3.4, 3.4], pine: [3.1, 3.1], pineB: [3.3, 3.3],
      palm: [2.9, 2.9], palmB: [2.8, 2.8], shrub: [1.6, 1.6], shrubB: [1.6, 1.6]
    };
    const discRecords = records.filter((record) =>
      discRadius[record.key] && record.tier !== "far");
    const makeDiscs = (
      color: number, opacity: number, scaleFactor: number, lift: number, order: number,
      tintFor: (record: Record_) => THREE.Color
    ): THREE.InstancedMesh => {
      const material = new THREE.MeshBasicMaterial({
        color, vertexColors: true, transparent: true, opacity,
        depthWrite: false, polygonOffset: true,
        polygonOffsetFactor: -2, polygonOffsetUnits: -2
      });
      const mesh = new THREE.InstancedMesh(discGeometry, material, discRecords.length);
      const matrix = new THREE.Matrix4();
      const quaternion = new THREE.Quaternion();
      const euler = new THREE.Euler();
      discRecords.forEach((record, index) => {
        const [rx, rz] = discRadius[record.key] as [number, number];
        const placementScale = typeof record.placement.scale === "number"
          ? record.placement.scale
          : record.placement.scale?.x ?? 1;
        const pos = record.placement.position;
        const terrainY = terrainHeight(pos.x, pos.z);
        const groundY = pos.y > terrainY + 0.2
          ? pos.y + (record.key.startsWith("warehouse") ? 0.25 : 0.05) + lift
          : terrainY + lift;
        euler.set(0, record.placement.rotationY ?? 0, 0);
        quaternion.setFromEuler(euler);
        matrix.compose(
          new THREE.Vector3(pos.x, groundY, pos.z),
          quaternion,
          new THREE.Vector3(
            rx * placementScale * scaleFactor, 1, rz * placementScale * scaleFactor
          )
        );
        mesh.setMatrixAt(index, matrix);
        mesh.setColorAt(index, tintFor(record));
      });
      mesh.instanceMatrix.needsUpdate = true;
      if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
      mesh.renderOrder = order;
      mesh.frustumCulled = false;
      mesh.receiveShadow = false;
      return mesh;
    };
    this.authoredGateGroup.add(makeDiscs(0x4a3d28, 0.40, 1.28, 0.04, 1, (record) =>
      record.tier === "building"
        ? new THREE.Color(0.82, 0.80, 0.74)
        : new THREE.Color(0.78 + rng() * 0.3, 0.86 + rng() * 0.26, 0.62 + rng() * 0.2)));
    this.authoredGateGroup.add(makeDiscs(0x141a10, 0.40, 0.82, 0.07, 2, () => {
      const v = 0.85 + rng() * 0.15;
      return new THREE.Color(v, v, v);
    }));
    this.gateGroundingDiscs = discRecords.length * 2;
    syncPlaced();

    // Wave machinery. Loads run parallel inside a wave; instantiation
    // is serialized through one queue and yields whenever a slice of
    // work passes 64 ms, so GLB parse callbacks and rendering interleave
    // instead of one multi-second main thread block.
    const loadStartedAt = performance.now();
    const templates = new Map<string, THREE.Group>();
    let lastYield = performance.now();
    // MessageChannel, not setTimeout: timer throttling in a hidden or
    // backgrounded tab can clamp each yield to a second, which turns
    // hundreds of cell yields into minutes of stalled waves.
    const yieldChannel = typeof MessageChannel !== "undefined"
      ? new MessageChannel() : null;
    const maybeYield = async (): Promise<void> => {
      if (performance.now() - lastYield > 64) {
        // Race the channel against a timer: under memory pressure a
        // channel message can starve for minutes and authored final
        // never lands, while a clamped timer still makes progress.
        await Promise.race([
          new Promise<void>((resolve) => {
            if (yieldChannel) {
              yieldChannel.port1.onmessage = () => resolve();
              yieldChannel.port2.postMessage(null);
            } else {
              setTimeout(resolve, 0);
            }
          }),
          new Promise<void>((resolve) => setTimeout(resolve, 120))
        ]);
        lastYield = performance.now();
      }
    };
    const templateFor = (key: Key, lod: Lod): THREE.Group | undefined => {
      // Variant records placeholder on the family template until their
      // own GLB lands in a later wave, same as the per variant cells.
      const family = key.replace(/[BC]$/, "") as Key;
      return templates.get(`${key}:${lod}`) ??
        templates.get(`${family}:${lod}`) ??
        templates.get(`${key}:lod1`) ??
        templates.get(`${family}:lod1`) ??
        templates.get(`${key}:lod0`) ??
        templates.get(`${family}:lod0`) ??
        templates.get(`${key}:impostor`) ??
        templates.get(`${key}:single`) ??
        templates.get(`${family}:single`);
    };
    // Building super cell rebuilds coalesce per wave. A wave lands
    // several building variants in parallel; rebuilding the static
    // merge after each one repeats the same baked geometry work for
    // every bin and starved authored final under software rendering.
    // Jobs only mark dirty bin and LOD pairs while deferring, then
    // runWave flushes each pair once with the final resident set.
    let deferBuildingRebuilds = false;
    const dirtyBuildingCells = new Map<Cell, Set<Lod>>();
    const instantiateCell = async (
      cell: Cell, requestedLod: Lod, sourceKey: Key
    ): Promise<void> => {
      // Props jobs arrive as single LOD; inside a building super cell
      // the props template rides both building LOD groups instead of
      // building a third merged group update() never picks.
      const lod: Lod = cell.tier === "building" && requestedLod === "single"
        ? "lod1" : requestedLod;
      if (cell.tier === "building" && deferBuildingRebuilds) {
        const lods = dirtyBuildingCells.get(cell) ?? new Set<Lod>();
        lods.add(lod);
        dirtyBuildingCells.set(cell, lods);
        return;
      }
      const existing = cell.groups[lod];
      let group: THREE.Group;
      if (cell.tier === "building") {
        // Super cell: rebuild the static merge whenever the resident
        // template set changes (a wave lands a variant or a better
        // LOD). Records whose template has not landed yet stay out of
        // this rebuild and join the next one; the signature makes
        // repeat jobs from other families in the same wave no-ops.
        const byKey = new Map<Key, AuthoredPlacement[]>();
        for (const record of cell.list) {
          const list = byKey.get(record.key) ?? [];
          list.push(record.placement);
          byKey.set(record.key, list);
        }
        const entries = [];
        const signature: string[] = [];
        for (const [key, placements] of byKey) {
          const template = templateFor(key, lod);
          if (!template) continue;
          entries.push({ template, placements });
          signature.push(`${key}=${template.name}`);
        }
        if (entries.length === 0) return;
        const mergeSignature = signature.sort().join(";");
        if (existing?.userData.mergeSignature === mergeSignature) return;
        group = await instantiateAuthoredSuperCellAsync(entries, {
          name: `${cell.sector}:building-super-${lod}`,
          castShadow: lod !== "impostor",
          shadowProxy: true,
          receiveShadow: true
        });
        group.userData.mergeSignature = mergeSignature;
      } else {
        const template = templateFor(sourceKey, lod);
        if (!template) return;
        if (existing?.userData.sourceKey === sourceKey &&
          existing?.userData.templateName === template.name) return;
        group = await instantiateAuthoredModelAsync(
          template,
          cell.list.map((record) => record.placement),
          {
            name: `${cell.sector}:${cell.key}:${cell.tier}-${lod}`,
            castShadow: lod !== "impostor" && cell.tier === "hero",
            receiveShadow: true
          }
        );
        group.userData.sourceKey = sourceKey;
        group.userData.templateName = template.name;
      }
      // First resident group shows immediately; update() re-picks by
      // distance on the next frame. Upgrades keep the old visibility.
      group.visible = existing ? existing.visible
        : !Object.values(cell.groups).some((entry) => entry?.visible);
      if (existing) {
        this.authoredGateGroup.remove(existing);
        // Super cell geometry is baked per bin and owned by the group.
        // Instanced parts share cached template geometry and materials
        // with other cells, so those must not dispose here.
        if (existing.userData.mergeSignature) disposeAuthoredGroup(existing);
      }
      cell.groups[lod] = group;
      cell.placed = true;
      this.authoredGateGroup.add(group);
      await maybeYield();
    };
    let applyChain: Promise<void> = Promise.resolve();
    const queueApply = (fn: () => Promise<void>): Promise<void> => {
      applyChain = applyChain.then(fn, fn);
      return applyChain;
    };
    interface Job { key: Key; lod: Lod; apply: () => Promise<void> }
    const runWave = async (name: string, jobs: Job[]): Promise<void> => {
      deferBuildingRebuilds = true;
      dirtyBuildingCells.clear();
      await Promise.all(jobs.map(async (job) => {
        const file = files[job.key][job.lod];
        if (!file) return;
        if (typeof document !== "undefined") {
          document.body.dataset.arcaAuthoredJob =
            `${name}:${job.key}:${job.lod}:load`;
        }
        try {
          const template = await loadAuthoredModel(file);
          templates.set(`${job.key}:${job.lod}`, template);
        } catch {
          this.authoredFailures++;
          this.authoredFailureFiles.push(file);
          syncPlaced();
          return;
        }
        await queueApply(async () => {
          if (typeof document !== "undefined") {
            document.body.dataset.arcaAuthoredJob =
              `${name}:${job.key}:${job.lod}:apply`;
          }
          await job.apply();
          syncPlaced();
        });
      }));
      // One static merge per dirty building bin and LOD, with every
      // variant template from this wave resident.
      deferBuildingRebuilds = false;
      const dirty = [...dirtyBuildingCells.entries()];
      dirtyBuildingCells.clear();
      for (const [dirtyIndex, [cell, lods]] of dirty.entries()) {
        for (const lod of lods) {
          // Wave 3 only lands building variant templates at LOD1.
          // The resident super cell already covers every record via
          // the family placeholder, and rebuilding every baked bin
          // to swap distant facade variants starved authored final
          // for minutes under software rendering. Near variant
          // geometry still lands at LOD0 in waves 2 and 4.
          if (name === "wave3" && lod === "lod1" && cell.groups[lod]) {
            continue;
          }
          if (typeof document !== "undefined") {
            document.body.dataset.arcaAuthoredJob =
              `${name}:building-super:${lod}:flush:${dirtyIndex + 1}/${dirty.length}:` +
              `${cell.sector}:${cell.list.length}`;
          }
          const flushStartedAt = performance.now();
          await instantiateCell(cell, lod, cell.key);
          const flushMs = performance.now() - flushStartedAt;
          if (flushMs > 1000) {
            console.info(
              `[arca-gate] building super flush ${name} ${lod} ` +
              `${dirtyIndex + 1}/${dirty.length} ${cell.sector} ` +
              `${cell.list.length} records in ${Math.round(flushMs)}ms`
            );
          }
        }
      }
      if (typeof document !== "undefined") {
        document.body.dataset.arcaAuthoredJob = `${name}:done`;
      }
      this.authoredProgress = name;
      syncPlaced();
      if (typeof document !== "undefined") {
        document.body.dataset[`arcaAuthored${name[0].toUpperCase()}${name.slice(1)}Ms`] =
          String(Math.round(performance.now() - loadStartedAt));
      }
      console.info(
        `[arca-gate] authored ${name}: placed ${this.authoredPlaced}/${records.length} ` +
        `in ${Math.round(performance.now() - loadStartedAt)}ms, failures ${this.authoredFailures}`
      );
    };
    const cellsFor = (keys: Key[], tiers: Tier[]): Cell[] =>
      cells.filter((cell) => cell.tier === "building"
        // Super cells hold several families plus props, so a wave job
        // targets every super cell containing one of its records.
        ? cell.list.some((record) => keys.includes(record.key) &&
            (tiers.includes(record.tier) || tiers.includes(cell.tier)))
        : keys.includes(cell.key) && tiers.includes(cell.tier));
    const applyTo = (targets: Cell[], lod: Lod, sourceKey: Key) => async (): Promise<void> => {
      for (const [index, cell] of targets.entries()) {
        if (typeof document !== "undefined") {
          document.body.dataset.arcaAuthoredCell =
            `${sourceKey}:${lod}:${index + 1}/${targets.length}:` +
            `${cell.sector}:${cell.tier}:${cell.list.length}`;
        }
        await instantiateCell(cell, lod, sourceKey);
      }
    };
    const treeA: Key[] = ["broadleaf", "pine"];
    const treeB: Key[] = ["broadleafB", "pineB"];
    const groundA: Key[] = ["shrub", "grass", "groundcover"];
    const groundB: Key[] = ["shrubB", "grassB", "groundcoverB"];
    const buildingPairs: Key[][] = [];
    const buildings: Key[] = buildingPairs.map((pair) => pair[0]);
    const buildingVariants: Key[] = buildingPairs.flatMap((pair) => pair.slice(1));
    const priorityVariants: Key[] = [];

    // Wave 1: everything the gate frames lead with, at LOD1/single.
    // Variant B cells placeholder on the A template of the same species.
    await runWave("wave1", [
      ...buildingPairs.map((pair): Job => ({
        key: pair[0], lod: "lod1",
        apply: applyTo(cellsFor(pair, ["building"]), "lod1", pair[0])
      })),
      ...treeA.map((key, index): Job => ({
        key, lod: "lod1",
        apply: applyTo(cellsFor([key, treeB[index]], ["hero", "mid"]), "lod1", key)
      })),
      ...groundA.map((key, index): Job => ({
        key, lod: "single",
        apply: applyTo(cellsFor([key, groundB[index]], ["ground"]), "single", key)
      })),
      // Impostor backdrop loads in wave 1, while decoded texture
      // residency is still low. Loading these small GLBs in wave 3,
      // after the facade pack and LOD0 templates are resident,
      // starved authored final under memory pressure.
      ...treeA.map((key, index): Job => ({
        key, lod: "impostor",
        apply: applyTo(
          cellsFor([key, treeB[index]], ["hero", "mid", "far"]), "impostor", key)
      }))
    ]);
    // Wave 2: near detail. Buildings and hero trees only; mid trees
    // never pay LOD0.
    await runWave("wave2", [
      ...buildingPairs.map((pair): Job => ({
        key: pair[0], lod: "lod0",
        apply: applyTo(cellsFor(pair, ["building"]), "lod0", pair[0])
      })),
      ...priorityVariants.map((key): Job => ({
        key, lod: "lod0",
        apply: applyTo(cellsFor([key], ["building"]), "lod0", key)
      })),
      ...treeA.map((key, index): Job => ({
        key, lod: "lod0",
        apply: applyTo(cellsFor([key, treeB[index]], ["hero"]), "lod0", key)
      }))
    ]);
    // Wave 3: far impostor backdrop for every tree cell plus far
    // LOD1 from the resident family templates. Variant B LOD1 and
    // ground single takeovers, building variant LOD1 and props B are
    // not loaded here: mid, far and ground cells already ride the
    // family template, hero variant cells already carry LOD0, and
    // the building super cell covers every record through the family
    // placeholder. Loading those extra GLBs before final only
    // re-decoded shared textures under memory pressure and starved
    // authored final for minutes. Near variant geometry still lands
    // at LOD0 in wave 4, after final.
    await runWave("wave3", [
      ...treeA.map((key, index): Job => ({
        key, lod: "lod1",
        apply: applyTo(cellsFor([key, treeB[index]], ["far"]), "lod1", key)
      }))
    ]);
    // Playable final after wave 3: every record is placed, buildings and
    // hero variant A are at LOD0, variant B hero cells are at LOD1.
    // Wave 4 is refinement only (variant B LOD0 and impostors), so the
    // loading gate and shot staging must not wait on it; on throttled
    // CPUs its template merges starved the first frame for minutes.
    this.authoredProgress = "final";
    syncPlaced();
    if (typeof document !== "undefined") {
      document.body.dataset.arcaAuthoredFinalMs =
        String(Math.round(performance.now() - loadStartedAt));
    }
    // Wave 4: variant B near detail and its own impostors.
    await runWave("wave4", [
      ...treeB.map((key): Job => ({
        key, lod: "lod0",
        apply: applyTo(cellsFor([key], ["hero"]), "lod0", key)
      })),
      ...treeB.map((key): Job => ({
        key, lod: "impostor",
        apply: applyTo(cellsFor([key], ["hero", "mid", "far"]), "impostor", key)
      })),
      ...buildingVariants.map((key): Job => ({
        key, lod: "lod0",
        apply: applyTo(cellsFor([key], ["building"]), "lod0", key)
      }))
    ]);
    this.authoredProgress = "final";
    if (typeof document !== "undefined") {
      document.body.dataset.arcaAuthoredWave4Done = "1";
    }
    syncPlaced();
    this.authoredGateGroup.userData.authoredAssetCount = this.authoredPlaced;
    this.authoredGateGroup.userData.authoredFailures = this.authoredFailures;
    console.info(
      `[arca-gate] authored final placed ${this.authoredPlaced}/${records.length} in ` +
      `${cells.length} LOD cells, grounding discs ${this.gateGroundingDiscs}, ` +
      `failures ${this.authoredFailures}` +
      (this.authoredFailureFiles.length
        ? ` (${this.authoredFailureFiles.join(", ")})` : "") +
      `, ${Math.round(performance.now() - loadStartedAt)}ms`
    );
    if (this.authoredPlaced === 0) {
      console.warn("Authored gate assets failed to load; gate sectors stay suppressed and bare.");
    }
  }

  // -------------------------------------------------------------------------
  // Chunk finalization, stats, quality and per frame update
  // -------------------------------------------------------------------------

  private finalizeChunks(): void {
    for (const chunk of this.chunks) {
      if (!chunk.propBatch.empty) {
        const mesh = new THREE.Mesh(chunk.propBatch.build(), this.propMaterial);
        mesh.name = `chunk-prop-${chunk.index}`;
        mesh.castShadow = true;
        mesh.receiveShadow = true;
        chunk.props.add(mesh);
        chunk.casters.push(mesh);
        chunk.propTris += geometryTris(mesh.geometry);
      }
      if (!chunk.atlasBatch.empty) {
        const mesh = new THREE.Mesh(chunk.atlasBatch.build(), this.atlasMaterial);
        mesh.name = `chunk-atlas-${chunk.index}`;
        mesh.castShadow = true;
        mesh.receiveShadow = true;
        chunk.props.add(mesh);
        chunk.casters.push(mesh);
        chunk.propTris += geometryTris(mesh.geometry);
      }
      if (!chunk.facadeBatch.empty) {
        const mesh = new THREE.Mesh(chunk.facadeBatch.build(), this.facadeMaterial);
        mesh.name = `chunk-facade-${chunk.index}`;
        mesh.castShadow = false;
        mesh.receiveShadow = true;
        chunk.props.add(mesh);
        chunk.casters.push(mesh);
        chunk.propTris += geometryTris(mesh.geometry);
      }
      if (!chunk.roofBatch.empty) {
        const mesh = new THREE.Mesh(chunk.roofBatch.build(), this.roofMaterial);
        mesh.name = `chunk-roof-${chunk.index}`;
        mesh.castShadow = false;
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
      gate: {
        sectors: GATE_SECTORS.map((sector) => ({ ...sector })),
        feather: GATE_FEATHER,
        suppressed: this.gateSuppressed,
        authored: this.gateAuthored
      },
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

  /** Rotate the photographic sky so its sun sits on the directional
   *  light azimuth. Returns the equirect U offset so main can apply
   *  the same rotation to scene IBL. */
  setSkyTexture(texture: THREE.Texture, sunU?: number): number {
    const material = this.sky.material as THREE.ShaderMaterial;
    material.uniforms.uSkyMap.value = texture;
    material.uniforms.uHasSkyMap.value = 1;
    let offset = 0;
    if (typeof sunU === "number" && Number.isFinite(sunU)) {
      const desiredU = Math.atan2(SUN_DIR.z, SUN_DIR.x) / (Math.PI * 2) + 0.5;
      offset = desiredU - sunU;
      material.uniforms.uSkyUOffset.value = offset;
    }
    // Photographic sky carries its own clouds. The merged puff geometry
    // read as white polygons against it at desktop resolution.
    this.cloudGroup.visible = false;
    return offset;
  }

  setReflectionTexture(texture: THREE.Texture | null): void {
    for (const material of [this.puddleMaterial, this.sliceAsphaltMaterial]) {
      material.envMap = texture;
      material.needsUpdate = true;
    }
  }

  setQuality(profile: QualityProfile): void {
    const quality = profile as WorldQuality;
    this.qualityName = quality.name;
    this.drawDistance = quality.drawDistance;
    // Authored LODs are all resident; quality only moves the swap
    // distances in update(), so a quality change never reloads GLBs.
    // Chunk centers sit up to ~90 m from their farthest instances, so the
    // far and props radii add that margin on top of the draw distance.
    // Near vegetation swaps to far canopy well inside it; on Low the
    // swap comes earlier and priority ordering keeps the apex planted.
    // Radius caps independent of draw distance: High draw distance is
    // 760 m for fog and backdrop, but chunk vegetation, props and
    // authored cells past roughly 550 m are fog silhouettes the forest
    // carpet and ridges already carry. Drawing every chunk group and
    // cell inside 760 m was the High draw call ceiling.
    // Vegetation chunk rings: near detail past about 340 m is
    // unreadable at chase distance and kept whole 172 m chunks of
    // old planting submitting beside the authored corridor. Far
    // impostor chunks carry that backdrop at silhouette cost.
    this.nearRadius = clamp(this.drawDistance * 0.40, 160, 224);
    this.farRadius = Math.min(this.drawDistance, 440) + 40;
    this.propsRadius = Math.min(this.drawDistance, 400) + 40;
    this.grassRadius = Math.min(168, this.drawDistance * 0.30);
    this.shadowDistance = quality.shadowDistance;
    if (this.sun.shadow.mapSize.x !== quality.shadowMap) {
      this.sun.shadow.mapSize.set(quality.shadowMap, quality.shadowMap);
      if (this.sun.shadow.map) {
        this.sun.shadow.map.dispose();
        this.sun.shadow.map = null;
      }
    }
    const half = this.shadowDistance * 0.50;
    const camera = this.sun.shadow.camera;
    camera.left = -half;
    camera.right = half;
    camera.top = half;
    camera.bottom = -half;
    camera.updateProjectionMatrix();
    const anisoOverride = typeof location !== "undefined"
      ? Number(new URLSearchParams(location.search).get("aniso")) : 0;
    const desiredAnisotropy = Number.isFinite(anisoOverride) && anisoOverride > 0
      ? anisoOverride : quality.anisotropy;
    for (const texture of [...this.textures.all, ...this.sliceTextures.all]) {
      if (texture.anisotropy !== desiredAnisotropy) {
        texture.anisotropy = desiredAnisotropy;
        texture.needsUpdate = true;
      }
    }
    // Authored GLB maps follow the same tier value instead of forcing
    // anisotropy 8 on Low and Medium.
    setAuthoredAnisotropy(desiredAnisotropy);
    // Alpha to coverage smooths cutout edges on Medium and High where MSAA
    // is affordable. Low keeps plain alpha test and shorter draw distance,
    // shadow and grass scales from the profile.
    const alphaToCoverage = quality.name !== "low";
    setAuthoredAlphaToCoverage(alphaToCoverage);
    for (const material of this.alphaMaterials) {
      if (material.alphaToCoverage !== alphaToCoverage) {
        material.alphaToCoverage = alphaToCoverage;
        material.needsUpdate = true;
      }
    }
    for (const root of [this.brutalVegetationGroup, this.branchVegetation?.group]) {
      root?.traverse((node) => {
        if (!(node instanceof THREE.Mesh)) return;
        const materials = Array.isArray(node.material)
          ? node.material : [node.material];
        for (const material of materials) {
          if (material instanceof THREE.MeshStandardMaterial
            && material.alphaTest > 0
            && material.alphaToCoverage !== alphaToCoverage) {
            material.alphaToCoverage = alphaToCoverage;
            material.needsUpdate = true;
          }
        }
      });
    }
    if (this.leafAtlasTexture
      && this.leafAtlasTexture.anisotropy !== desiredAnisotropy) {
      this.leafAtlasTexture.anisotropy = desiredAnisotropy;
      this.leafAtlasTexture.needsUpdate = true;
    }
    for (const entry of this.qualityMeshes) {
      const rawScale = entry.kind === "grass" ? quality.grassScale : quality.vegetationScale;
      const scale = Math.min(rawScale, entry.kind === "grass" ? 1.05 : 1.0);
      entry.mesh.count = Math.max(1, Math.min(entry.capacity, Math.floor(entry.full * clamp(scale, 0.05, 1.8))));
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
    this.puddleMaterial.opacity = reflectionTier === 0 ? 0.8 : 1.0;
    this.sliceAsphaltMaterial.envMapIntensity = 0.14 + reflectionTier * 0.12;
    this.cliffMaterial.envMapIntensity = 0.24 + reflectionTier * 0.05;
    this.facadeMaterial.envMapIntensity = 0.17 + reflectionTier * 0.05;
    this.roofMaterial.envMapIntensity = 0.21 + reflectionTier * 0.06;
    // Aerial depth inside the frame, not beyond it. Near starts
    // just past the authored corridor and far completes inside the
    // terrain hills, per tier through draw distance: High 124 to
    // 961 m, Medium 96 to 760 m, Low 60 to 760 m, Ultra 210 to
    // 1500 m. Backdrop silhouettes carry baked haze with fog off,
    // and sea fog runs longer so the water horizon keeps a gradient
    // under the islands instead of ending at the land fog wall.
    // FogExp2: density tuned so the draw horizon hazes out without a
    // linear fog wall. Sea shader keeps its own near/far gradient.
    this.fog.density = 0.00085;
    this.seaUniforms.uFogNear.value = this.drawDistance * 0.32;
    this.seaUniforms.uFogFar.value = clamp(this.drawDistance * 2.2, 1100, 2100);
  }

  setTimeOfDay(preset: "morning" | "golden" | "dusk"): void {
    this.timeOfDay = preset;
    // FogExp2 presets: absolute densities, morning haze over the
    // valley floor, golden thicker warm air, dusk blue mountain
    // shadow. Sun stays the modelling light; intensities sit below
    // the old tropical noon stack so cedar shade keeps depth.
    const table = {
      morning: { sun: 0xffe9c4, intensity: 3.6, fog: 0xa8c4d8, density: 0.00085 },
      golden: { sun: 0xffb36b, intensity: 3.2, fog: 0xcbb59a, density: 0.00105 },
      dusk: { sun: 0xff8a5c, intensity: 2.1, fog: 0x647691, density: 0.00135 }
    }[preset];
    this.sun.color.set(table.sun);
    this.sun.intensity = table.intensity;
    this.fog.color.set(table.fog);
    this.fog.density = table.density;
    if (typeof document !== "undefined") document.body.dataset.arcaTimeOfDay = preset;
  }

  update(elapsed: number, focus: THREE.Vector3, camera?: THREE.Camera): void {
    this.windField.update(elapsed);
    updateAuthoredWind(elapsed);
    this.ambientLife?.update(elapsed, focus);
    if (this.branchVegetation) {
      const camPos = camera ? camera.position : focus;
      this.branchVegetation.update(elapsed, camPos);
    }
    if (this.roadRelief) this.roadRelief.update(1 / 60, focus);
    if (this.japanWorld) this.japanWorld.update(elapsed, camera ? camera.position : focus);
    if (this.gateTerrainUpdate) this.gateTerrainUpdate(focus);
    if (this.brutalRoadsideUpdate) this.brutalRoadsideUpdate(focus);
    if (this.brutalVegetationUpdate) this.brutalVegetationUpdate(focus);
    // Authored LOD cells: hero LOD0 only inside the near ring, mid
    // trees cap at LOD1, backdrop rows are impostors, buildings hold
    // LOD1 to the draw horizon, ground layer radii shrink on Low.
    {
      const q = this.qualityName;
      const heroDist = q === "ultra" ? 34 : q === "high" ? 18 : q === "medium" ? 16 : 0;
      const midDist = q === "ultra" ? 128 : q === "high" ? 84 : q === "medium" ? 80 : 72;
      const farDist = Math.min(this.drawDistance, 420) + 60;
      const buildingLod0 = q === "ultra" ? 60 : q === "high" ? 36 : q === "medium" ? 30 : 0;
      const buildingFar = Math.min(this.drawDistance, 440) + 90;
      const groundFactor = q === "ultra" ? 1.15 : q === "high" ? 1 : q === "medium" ? 0.82 : 0.68;
      // Ground detail radii: a grass clump is 1.7k triangles and a shrub
      // 5.6k, so drawing ground cells past these ranges was a triangle
      // sink for detail no chase camera can resolve. Near density is
      // unchanged, the canopy wall behind carries the distance read.
      const groundLimit = (kind: string, sector: string): number => {
        // Coffee ground cells tighten further: branch coffee mounds
        // and the brutal grass field carry the same tread read past
        // these ranges, authored ground instances were the triangle
        // sink dragging whole 87 m bins into the frame.
        const coffeeScale = sector === "cedarPass" ? 0.78 : 1;
        return (kind.startsWith("grass") ? 22 : kind.startsWith("groundcover") ? 30
          : kind.startsWith("shrub") || kind === "coffeeShrub" ? 34 : 200)
          * groundFactor * coffeeScale;
      };
      for (const cell of this.authoredCells) {
        // Capped radius: subtracting the full cell radius (up to
        // about 90 m on far bins) kept far rows on LOD1 and hero
        // rows on LOD0 far past their readable range. The cap keeps
        // the nearest instances honest without dragging the bin.
        // Building cap stays at 20 m on purpose: a super cell center
        // sits between farmhouses, and a larger cap pulled the whole
        // coffee bin onto LOD0, about 77k extra triangles for detail
        // past the LOD0 ring. Mid and far caps rise with their wider
        // bins so near rows keep their honest LOD.
        const radiusCap = cell.tier === "far" ? 36
          : cell.tier === "mid" ? 27
          : cell.tier === "building" ? 20 : 18;
        const d = cell.center.distanceTo(focus) -
          Math.min(cell.radius, radiusCap);
        const g = cell.groups;
        // Progressive loading fallback: the best resident LOD wins, so a
        // hero cell shows LOD1 (then impostor) until LOD0 lands instead
        // of vanishing inside the hero ring during startup waves.
        const pick = (want: Array<"lod0" | "lod1" | "impostor" | "single">): void => {
          // want is preference order: first resident LOD shows, the rest
          // hide. Empty want hides the cell entirely.
          let shown = false;
          for (const lod of want) {
            const group = g[lod];
            if (!group) continue;
            group.visible = !shown;
            shown = true;
          }
          for (const lod of ["lod0", "lod1", "impostor", "single"] as const) {
            if (g[lod] && !want.includes(lod)) g[lod].visible = false;
          }
          // Shadow caster whitelist by distance: cells past the shadow
          // camera reach stop replaying into the shadow map. The
          // shadow camera half extent is shadowDistance times 0.62, so
          // 0.95 keeps every caster that can land in frame.
          const castOn = d < Math.min(this.shadowDistance * 0.52, 96);
          for (const lod of want) {
            const group = g[lod];
            if (!group?.visible) continue;
            for (const child of group.children) {
              if (child instanceof THREE.Mesh &&
                child.userData.baseCastShadow !== undefined) {
                child.castShadow = castOn && child.userData.baseCastShadow === true;
              }
            }
          }
        };
        if (cell.tier === "hero") {
          if (d < heroDist) pick(["lod0", "lod1", "impostor"]);
          else if (d < midDist) pick(["lod1", "impostor", "lod0"]);
          else if (d < farDist) pick(["impostor", "lod1"]);
          else pick([]);
        } else if (cell.tier === "mid") {
          if (d < midDist) pick(["lod1", "impostor"]);
          else if (d < farDist) pick(["impostor", "lod1"]);
          else pick([]);
        } else if (cell.tier === "far") {
          // Near fallback: far cells around a bend can sit 40 m from
          // the camera, where the impostor silhouette is a rectangle.
          if (d < 54) pick(["lod1", "impostor"]);
          else if (d < farDist + 190) pick(["impostor", "lod1"]);
          else pick([]);
        } else if (cell.tier === "building") {
          if (d < buildingLod0) pick(["lod0", "lod1"]);
          else if (d < buildingFar) pick(["lod1", "lod0"]);
          else pick([]);
        } else if (g.single) {
          // Effective radius, not full bin radius: with the full radius
          // a ground cell stayed visible until its center was 110 m out
          // for a 34 m grass limit. 0.72 keeps the nearest instances in
          // range while the far half of the bin culls on time.
          const dGround = cell.center.distanceTo(focus) - cell.radius * 0.72;
          g.single.visible = dGround < groundLimit(cell.kind, cell.sector);
        }
      }
    }
    // Sky dome follows the focus so its rim never clips the far plane.
    const anchor = camera ? camera.position : focus;
    this.sky.position.set(anchor.x, focus.y, anchor.z);
    {
      const drift = (elapsed * 7.6) % 280 - 140;
      this.cloudGroup.position.set(
        this.windField.direction.x * drift, 0,
        this.windField.direction.y * drift);
    }
    // Sun shadow camera follows the focus, snapped to shadow texels so the
    // shadow edge does not swim while driving.
    const half = this.shadowDistance * 0.50;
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
    const casterSq = (this.shadowDistance * 0.72) ** 2;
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
    const sliceRange = this.drawDistance + 90;
    this.sliceGroup.visible = sliceDx * sliceDx + sliceDz * sliceDz < sliceRange * sliceRange;
    if (this.sliceGroup.visible) {
      for (const mesh of this.sliceMeshes) {
        const sphere = mesh instanceof THREE.InstancedMesh
          ? mesh.boundingSphere : mesh.geometry.boundingSphere;
        if (!sphere) continue;
        const dist = Math.hypot(focus.x - sphere.center.x,
          focus.z - sphere.center.z) - sphere.radius;
        mesh.visible = dist < 440;
      }
    }
    // Lighthouse identity is suppressed; beam group stays empty.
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
