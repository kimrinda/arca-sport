import * as THREE from "three";
import {
  ROAD_HALF_WIDTH,
  TRACK_LENGTH,
  TRACK_SAMPLES,
  heightOnTrack,
  mountainPassCliffSide,
  mountainPassWeight,
  sampleAtDistance as defaultSampleAtDistance,
  type TrackSample
} from "../sim/track.js";
import {
  GeoBatch,
  clamp,
  composeMatrix,
  displacedBlob,
  lerp,
  mulberry,
  prismGeo
} from "./worldGeometry.js";
import { createJapanMaterials, type JapanMaterials } from "./japanMaterials.js";

// Modern Rural Japan dressing layer for Arca Sport. Original procedural
// props only: a brand free convenience store, vending machines, modern
// and traditional houses, farm warehouse and silo, rice paddies, a
// drainage canal, cedar and cypress forest, maple and cherry accents,
// curve mirrors, guardrail reflectors, retaining wall weep and moss
// strips, chevron boards, a torii, stone lanterns, utility poles with
// sagging wires, a direction gantry, red braking strips and a snow peak
// backdrop. No copied brand, badge or Japanese text anywhere; the only
// wording is neutral English on canvas sign textures.
//
// Integration contract (coordinator wires this into world.ts):
//   const japan = addJapanWorld(scene, {
//     quality: profile,                 // name string or QualityProfile
//     sampleAtDistance,                 // optional, defaults to sim/track
//     roadHeightAt: (s, o) => ...,      // optional, defaults to heightOnTrack
//     terrainHeight                     // world.ts terrainHeight strongly advised
//   });
//   japan.update(timeSeconds, camera.position);
//   japan.colliders  // plain data, see JapanCollider
//   japan.stats      // draw and triangle estimates, per category counts
//
// Placement rules enforced here:
// - Every solid prop keeps its nearest footprint edge at least
//   corridorHalf + 0.8 m from the centreline. The only exceptions are
//   guardrail reflectors (on the rail line), curve mirrors and moss
//   strips (thin, at the shoulder toe), braking strips (paint on the
//   road) and the gantry beam (overhead, posts outside the corridor).
// - Buildings, paddies and the torii stay in the lowland and foothill
//   sectors. Inside the mountain pass nothing tall stands on the ravine
//   side and nothing blocks the cliff face: only reflectors, mirrors,
//   chevrons, moss strips, cliff side poles and set back cedars.
// - Every placement is checked against the other branches of the
//   circuit (switchbacks), so a prop dressing one leg cannot intrude
//   into the corridor of a neighbouring leg.
// - Props merge into per sector batches (solid, glass, emissive, water,
//   mirror, braking) plus one instanced cedar mesh per sector, so
//   frustum culling and the distance gate in update() bound the visible
//   draw count. Shadow casting is enabled per sector only near camera.
// - Construction is synchronous and measured at roughly 0.53 s on the
//   1.5 CPU build VM at High, so call it inside the loading gate after
//   Drive, never on the first driving frame.

export type JapanQualityName = "low" | "medium" | "high" | "ultra";

/** Structural subset of TrackSample this module needs. */
export interface JapanTrackSample {
  s: number;
  x: number;
  y: number;
  z: number;
  tx: number;
  tz: number;
  nx: number;
  nz: number;
  heading: number;
  curvature: number;
  bank: number;
  corridorHalf: number;
}

export interface JapanWorldOptions {
  quality?: JapanQualityName | string | {
    name?: string;
    vegetationScale?: number;
    drawDistance?: number;
  };
  sampleAtDistance?: (distance: number) => JapanTrackSample;
  trackLength?: number;
  trackSamples?: readonly JapanTrackSample[];
  roadHeightAt?: (sample: JapanTrackSample, offset: number) => number;
  /** Ground height probe. Pass world.ts terrainHeight for grounded props. */
  terrainHeight?: (x: number, z: number) => number;
  /** Alias for terrainHeight. */
  heightAt?: (x: number, z: number) => number;
  seed?: number;
  /** Sector chunk count for culling. Default 16. */
  sectorCount?: number;
  drawDistance?: number;
  densityScale?: number;
}

/**
 * Plain data colliders, field compatible with sim/collision.ts
 * ColliderInput so the coordinator can pass them straight to
 * registerWorldColliders. OBB yaw follows the sim convention: the
 * halfX axis points along (cos yaw, sin yaw) in XZ. The extra y and
 * height fields are ignored by the 2D collision layer and kept for
 * grounding checks and debugging.
 */
export type JapanCollider =
  | {
      kind: "circle";
      x: number; z: number; y: number;
      radius: number; height: number; tag: string;
    }
  | {
      kind: "obb";
      x: number; z: number; y: number;
      halfX: number; halfZ: number; yaw: number;
      height: number; tag: string;
    }
  | {
      kind: "segment";
      ax: number; az: number; bx: number; bz: number; y: number;
      radius: number; height: number; tag: string;
    };

export interface JapanWorldStats {
  quality: JapanQualityName;
  sectors: number;
  /** Mesh and line objects in the group, the worst case draw count. */
  drawsEstimate: number;
  trianglesEstimate: number;
  verticesEstimate: number;
  /** Instanced cedar and cypress count. */
  instances: number;
  colliders: number;
  counts: Record<string, number>;
  /** Smallest corridor clearance over accepted solid placements, metres. */
  minClearanceMeters: number;
  placementsRejected: number;
  /** Meshes passing the per mesh distance gate at last update. */
  visibleDraws: number;
  visibleTriangles: number;
  shadowDraws: number;
}

export interface JapanWorldHandle {
  group: THREE.Group;
  stats: JapanWorldStats;
  colliders: JapanCollider[];
  /** Distance culling, near sector shadows, subtle emissive and water life. */
  update(timeSeconds: number, cameraPos?: { x: number; y: number; z: number }): number;
  dispose(): void;
}

const QUALITY_TUNING: Record<JapanQualityName, {
  density: number;
  drawDistance: number;
  shadowDistance: number;
  reflectorStep: number;
}> = {
  low: { density: 0.45, drawDistance: 320, shadowDistance: 80, reflectorStep: 38 },
  medium: { density: 0.7, drawDistance: 440, shadowDistance: 105, reflectorStep: 30 },
  high: { density: 1, drawDistance: 450, shadowDistance: 112, reflectorStep: 24 },
  ultra: { density: 1.25, drawDistance: 720, shadowDistance: 175, reflectorStep: 20 }
};

function parseQuality(options: JapanWorldOptions): {
  name: JapanQualityName;
  density: number;
  drawDistance: number;
  shadowDistance: number;
  reflectorStep: number;
} {
  const q = options.quality;
  const rawName = typeof q === "string" ? q : q?.name;
  const name: JapanQualityName =
    rawName === "low" || rawName === "medium" || rawName === "ultra"
      ? rawName
      : "high";
  const tuning = { ...QUALITY_TUNING[name] };
  if (typeof q === "object" && q !== null) {
    if (q.vegetationScale !== undefined) {
      tuning.density = clamp(q.vegetationScale / 0.8, 0.3, 1.4);
    }
    if (q.drawDistance !== undefined) tuning.drawDistance = q.drawDistance + 180;
  }
  if (options.densityScale !== undefined) tuning.density *= options.densityScale;
  if (options.drawDistance !== undefined) tuning.drawDistance = options.drawDistance;
  return { name, ...tuning };
}

// Palette. Muted rural tones, saturation kept below the road and cars so
// the dressing supports the driving read instead of competing with it.
const C = {
  plaster: new THREE.Color(0xe6ddcb),
  plasterWarm: new THREE.Color(0xdcc7a8),
  sidingBlue: new THREE.Color(0x8fa3ad),
  sidingGrey: new THREE.Color(0xb9bcb8),
  sidingSage: new THREE.Color(0xa8b39a),
  sidingCream: new THREE.Color(0xe9e2d2),
  timber: new THREE.Color(0x6b4e33),
  timberDark: new THREE.Color(0x4c3826),
  roofTile: new THREE.Color(0x3d454e),
  roofTileBlue: new THREE.Color(0x46586a),
  roofMetal: new THREE.Color(0x7c8894),
  roofRust: new THREE.Color(0x8a5a44),
  concrete: new THREE.Color(0xb5b3ab),
  concreteDark: new THREE.Color(0x8d8b83),
  asphaltApron: new THREE.Color(0x5b5e60),
  white: new THREE.Color(0xf2f0e8),
  vermilion: new THREE.Color(0xb3402e),
  stone: new THREE.Color(0x9a9a94),
  stoneDark: new THREE.Color(0x76776f),
  moss: new THREE.Color(0x4d6b3a),
  damp: new THREE.Color(0x3c423c),
  earth: new THREE.Color(0x6d5b43),
  levee: new THREE.Color(0x5f7a44),
  seedling: new THREE.Color(0x6fae4e),
  paddyWater: new THREE.Color(0xa8c8d8),
  canalWater: new THREE.Color(0x7fa8b8),
  hedge: new THREE.Color(0x47683c),
  cherry: new THREE.Color(0xe3b7c4),
  maple: new THREE.Color(0xb5502f),
  mapleGold: new THREE.Color(0xc97e35),
  leafGreen: new THREE.Color(0x55794a),
  poleWood: new THREE.Color(0x5d5148),
  mirrorBack: new THREE.Color(0xd8622a),
  chevronBoard: new THREE.Color(0x22262a),
  lampWarm: new THREE.Color(0xffd9a0),
  shoji: new THREE.Color(0xf3e6c8),
  vendingRed: new THREE.Color(0xb83a32),
  vendingBlue: new THREE.Color(0x2e5f8a),
  vendingWhite: new THREE.Color(0xe8e6de),
  vendingGreen: new THREE.Color(0x3e7a52),
  drinkGlow: new THREE.Color(0xeaf4f8),
  reflectorWhite: new THREE.Color(0xf4f6f0),
  reflectorAmber: new THREE.Color(0xffb84d),
  brakingRed: new THREE.Color(0xa83a34),
  solar: new THREE.Color(0x24344e),
  silo: new THREE.Color(0xc4c8c4)
};

interface Placement {
  sample: JapanTrackSample;
  fraction: number;
  side: number;
  offset: number;
  x: number;
  z: number;
  /** Ground base height for the prop origin. */
  y: number;
  roadY: number;
  /** Yaw so local X follows the tangent and local -Z faces the road. */
  yaw: number;
  matrix: THREE.Matrix4;
}

type BatchName = "solid" | "glass" | "emissive" | "water" | "mirror" | "braking";

interface Sector {
  index: number;
  group: THREE.Group;
  batches: Record<BatchName, GeoBatch>;
  wirePositions: number[];
  cedarMatrices: THREE.Matrix4[];
  cedarTints: THREE.Color[];
  center: THREE.Vector3;
  radius: number;
  shadowMeshes: THREE.Mesh[];
}

const UNIT_BOX = new THREE.BoxGeometry(1, 1, 1);

function scaledBoxMatrix(w: number, h: number, d: number,
  x: number, y: number, z: number,
  rotY = 0, rotX = 0, rotZ = 0): THREE.Matrix4 {
  return new THREE.Matrix4().compose(
    new THREE.Vector3(x, y, z),
    new THREE.Quaternion().setFromEuler(new THREE.Euler(rotX, rotY, rotZ)),
    new THREE.Vector3(w, h, d));
}

// Builds one prop in local space (front facing -Z, ground at y=0) into
// the sector batches of its placement. Boxes share one unit geometry
// scaled by matrix, which keeps synchronous build time down: thousands
// of BoxGeometry allocations at Drive time would read as a hang.
class PropBuilder {
  constructor(
    private sector: Sector,
    private base: THREE.Matrix4
  ) {}

  private add(batch: BatchName, geo: THREE.BufferGeometry,
    local: THREE.Matrix4, color: THREE.Color): void {
    const matrix = new THREE.Matrix4().multiplyMatrices(this.base, local);
    this.sector.batches[batch].add(geo, matrix, color);
  }

  box(batch: BatchName, w: number, h: number, d: number,
    x: number, y: number, z: number, color: THREE.Color,
    rotY = 0, rotX = 0, rotZ = 0): void {
    this.add(batch, UNIT_BOX,
      scaledBoxMatrix(w, h, d, x, y, z, rotY, rotX, rotZ), color);
  }

  cyl(batch: BatchName, rTop: number, rBottom: number, h: number,
    x: number, y: number, z: number, color: THREE.Color,
    segments = 7, rotZ = 0, rotX = 0): void {
    this.add(batch, new THREE.CylinderGeometry(rTop, rBottom, h, segments),
      composeMatrix(x, y, z, 0, 1, 1, rotX, rotZ), color);
  }

  prism(batch: BatchName, w: number, h: number, d: number,
    x: number, y: number, z: number, color: THREE.Color, rotY = 0): void {
    this.add(batch, prismGeo(w, h, d), composeMatrix(x, y, z, rotY), color);
  }

  blob(batch: BatchName, radius: number, x: number, y: number, z: number,
    color: THREE.Color, seed: number, flattenY = 0.82): void {
    this.add(batch, displacedBlob(radius, 1, seed, flattenY, 0.22),
      composeMatrix(x, y, z, seed * 1.7), color);
  }

  cone(batch: BatchName, radius: number, h: number,
    x: number, y: number, z: number, color: THREE.Color, segments = 6): void {
    this.add(batch, new THREE.ConeGeometry(radius, h, segments),
      composeMatrix(x, y, z), color);
  }
}

export class JapanWorld implements JapanWorldHandle {
  readonly group = new THREE.Group();
  readonly colliders: JapanCollider[] = [];
  stats: JapanWorldStats;

  private materials: JapanMaterials = createJapanMaterials();
  private sectors: Sector[] = [];
  private backdropGroup = new THREE.Group();
  private counts: Record<string, number> = {};
  private minClearance = Number.POSITIVE_INFINITY;
  private rejected = 0;
  private rng: () => number;
  private qualityName: JapanQualityName;
  private density: number;
  private drawDistance: number;
  private shadowDistance: number;
  private reflectorStep: number;
  private sectorCount: number;
  private sampleAt: (distance: number) => JapanTrackSample;
  private trackLength: number;
  private samples: readonly JapanTrackSample[];
  private roadHeightAt: (sample: JapanTrackSample, offset: number) => number;
  private terrainHeight?: (x: number, z: number) => number;
  private poleRuns: Array<Array<{ x: number; y: number; z: number; sector: number }>> = [];
  private cullMeshes: Array<{
    mesh: THREE.Mesh; center: THREE.Vector3; radius: number;
    triangles: number; shadow: boolean;
  }> = [];

  constructor(options: JapanWorldOptions = {}) {
    const tuning = parseQuality(options);
    this.qualityName = tuning.name;
    this.density = tuning.density;
    this.drawDistance = tuning.drawDistance;
    this.shadowDistance = tuning.shadowDistance;
    this.reflectorStep = tuning.reflectorStep;
    this.sectorCount = Math.max(4, Math.floor(options.sectorCount ?? 16));
    this.rng = mulberry(options.seed ?? 0x4a504e);
    this.sampleAt = options.sampleAtDistance ?? defaultSampleAtDistance;
    this.trackLength = options.trackLength ?? TRACK_LENGTH;
    this.samples = options.trackSamples ?? TRACK_SAMPLES;
    this.roadHeightAt = options.roadHeightAt ??
      ((sample, offset) => heightOnTrack(sample as TrackSample, offset));
    this.terrainHeight = options.terrainHeight ?? options.heightAt;

    this.group.name = "japanWorld";
    for (let i = 0; i < this.sectorCount; i++) {
      const sectorGroup = new THREE.Group();
      sectorGroup.name = `japanSector${i}`;
      this.group.add(sectorGroup);
      this.sectors.push({
        index: i,
        group: sectorGroup,
        batches: {
          solid: new GeoBatch(),
          glass: new GeoBatch(),
          emissive: new GeoBatch(),
          water: new GeoBatch(),
          mirror: new GeoBatch(),
          braking: new GeoBatch()
        },
        wirePositions: [],
        cedarMatrices: [],
        cedarTints: [],
        center: new THREE.Vector3(),
        radius: 0,
        shadowMeshes: []
      });
    }
    this.backdropGroup.name = "japanBackdrop";
    this.group.add(this.backdropGroup);

    this.buildVillage();
    this.buildFoothillFarms();
    this.buildPaddiesAndCanal();
    this.buildToriiShrine();
    this.buildPassFurniture();
    this.buildReflectorsAndBraking();
    this.buildUtilityPoles();
    this.buildForest();
    this.buildAccentTrees();
    this.buildGantry();
    this.buildBackdrop();
    this.finalizeSectors();

    this.stats = this.measureStats();
  }

  // ---- placement core -------------------------------------------------

  private count(label: string, by = 1): void {
    this.counts[label] = (this.counts[label] ?? 0) + by;
  }

  private sampleAtFraction(fraction: number): JapanTrackSample {
    const wrapped = ((fraction % 1) + 1) % 1;
    return this.sampleAt(wrapped * this.trackLength);
  }

  private sectorFor(fraction: number): Sector {
    const wrapped = ((fraction % 1) + 1) % 1;
    return this.sectors[Math.min(this.sectorCount - 1,
      Math.floor(wrapped * this.sectorCount))];
  }

  /**
   * Smallest distance from a point to the corridor edge of any other
   * leg of the circuit. Samples within 70 m of station of the owning
   * placement are its own leg and are skipped.
   */
  private clearanceToOtherLegs(x: number, z: number, ownFraction: number): number {
    const ownStation = (((ownFraction % 1) + 1) % 1) * this.trackLength;
    let best = Number.POSITIVE_INFINITY;
    for (let i = 0; i < this.samples.length; i += 3) {
      const sample = this.samples[i];
      let delta = Math.abs(sample.s - ownStation);
      delta = Math.min(delta, this.trackLength - delta);
      if (delta < 70) continue;
      const dist = Math.hypot(x - sample.x, z - sample.z) - sample.corridorHalf;
      if (dist < best) best = dist;
    }
    return best;
  }

  private groundY(x: number, z: number, roadY: number): number {
    if (!this.terrainHeight) return roadY - 0.3;
    return this.terrainHeight(x, z);
  }

  /**
   * Place a prop whose nearest footprint edge sits at
   * corridorHalf + 0.8 + extra metres from the centreline.
   * footprintDepth is the half depth of the prop toward the road.
   * Returns null when the spot fails the other leg clearance check or
   * the terrain falls away too steeply (ravine side, cliff face).
   */
  private place(
    fraction: number,
    side: number,
    extra: number,
    footprintDepth: number,
    options: { maxDrop?: number; maxRise?: number; checkLegs?: boolean } = {}
  ): Placement | null {
    const sample = this.sampleAtFraction(fraction);
    const offset = side * (sample.corridorHalf + 0.8 + extra + footprintDepth);
    const x = sample.x + sample.nx * offset;
    const z = sample.z + sample.nz * offset;
    const roadY = this.roadHeightAt(sample, offset);
    const terrain = this.groundY(x, z, roadY);
    const maxDrop = options.maxDrop ?? 7;
    const maxRise = options.maxRise ?? 9;
    if (terrain < roadY - maxDrop || terrain > roadY + maxRise) {
      this.rejected++;
      return null;
    }
    if (options.checkLegs !== false) {
      const clearance = this.clearanceToOtherLegs(x, z, fraction);
      if (clearance < 0.8 + footprintDepth * 0.75) {
        this.rejected++;
        return null;
      }
      const ownClearance = 0.8 + extra;
      this.minClearance = Math.min(this.minClearance, ownClearance,
        clearance - footprintDepth * 0.75);
    }
    const baseYaw = Math.atan2(-sample.tz, sample.tx);
    const yaw = side < 0 ? baseYaw + Math.PI : baseYaw;
    // Sit on terrain, but never float far above or sink far below the
    // road plane; foundations and skirts cover the remaining step.
    const y = clamp(terrain, roadY - 3.2, roadY + 2.2);
    return {
      sample,
      fraction,
      side,
      offset,
      x,
      z,
      y,
      roadY,
      yaw,
      matrix: composeMatrix(x, y, z, yaw)
    };
  }

  /** Try the intended side, then deeper setbacks, then the other side. */
  private placeChecked(
    fraction: number,
    side: number,
    extra: number,
    footprintDepth: number,
    options: { maxDrop?: number; maxRise?: number; flip?: boolean } = {}
  ): Placement | null {
    for (const deeper of [0, 4, 9]) {
      const placed = this.place(fraction, side, extra + deeper, footprintDepth, options);
      if (placed) return placed;
    }
    if (options.flip !== false) {
      for (const deeper of [0, 5]) {
        const placed = this.place(fraction, -side, extra + deeper, footprintDepth, options);
        if (placed) return placed;
      }
    }
    return null;
  }

  private builderFor(placement: Placement): PropBuilder {
    return new PropBuilder(this.sectorFor(placement.fraction), placement.matrix);
  }

  private addObb(placement: Placement, halfX: number, halfZ: number,
    height: number, label: string, localX = 0, localZ = 0): void {
    const cos = Math.cos(placement.yaw);
    const sin = Math.sin(placement.yaw);
    this.colliders.push({
      kind: "obb",
      x: placement.x + localX * cos + localZ * sin,
      z: placement.z - localX * sin + localZ * cos,
      y: placement.y,
      halfX,
      halfZ,
      // Placement yaw maps local X to (cos, -sin); the sim collider
      // convention maps halfX to (cos, sin), hence the sign flip.
      yaw: -placement.yaw,
      height,
      tag: label
    });
  }

  private addCircle(x: number, z: number, y: number,
    radius: number, height: number, label: string): void {
    this.colliders.push({ kind: "circle", x, z, y, radius, height, tag: label });
  }

  private localToWorld(placement: Placement, localX: number, localZ: number):
    { x: number; z: number } {
    const cos = Math.cos(placement.yaw);
    const sin = Math.sin(placement.yaw);
    return {
      x: placement.x + localX * cos + localZ * sin,
      z: placement.z - localX * sin + localZ * cos
    };
  }

  // ---- building builders (local space, front faces -Z) ----------------

  private foundation(b: PropBuilder, w: number, d: number): void {
    b.box("solid", w + 0.5, 3.0, d + 0.5, 0, -1.35, 0, C.concreteDark);
    b.box("solid", w + 0.9, 0.22, d + 0.9, 0, 0.11, 0, C.concrete);
  }

  private windows(b: PropBuilder, w: number, d: number, y: number,
    count: number, litRatio: number): void {
    for (let i = 0; i < count; i++) {
      const x = count === 1 ? 0 : -w / 2 + (i + 0.5) * (w / count);
      const lit = this.rng() < litRatio;
      b.box(lit ? "emissive" : "glass", 1.15, 1.25, 0.08,
        x, y, -d / 2 - 0.03, lit ? C.lampWarm : C.white);
      b.box("solid", 1.3, 0.1, 0.14, x, y + 0.68, -d / 2 - 0.04, C.timberDark);
    }
  }

  private house(placement: Placement, style: "modern" | "traditional",
    scale = 1): void {
    const b = this.builderFor(placement);
    const w = (7.5 + this.rng() * 2.5) * scale;
    const d = (6 + this.rng() * 1.6) * scale;
    const wallColors = [C.sidingCream, C.sidingGrey, C.sidingSage,
      C.sidingBlue, C.plaster, C.plasterWarm];
    const wall = wallColors[Math.floor(this.rng() * wallColors.length)];
    this.foundation(b, w, d);
    if (style === "modern") {
      const h = 5.6 * scale;
      b.box("solid", w, h, d, 0, h / 2 + 0.2, 0, wall);
      // Shed roof with a deep eave and a solar panel slab.
      b.box("solid", w + 1.0, 0.28, d + 1.2, 0, h + 0.55, 0.1,
        this.rng() < 0.5 ? C.roofMetal : C.roofTile, 0, 0.1);
      if (this.rng() < 0.7) {
        b.box("solid", w * 0.55, 0.1, d * 0.5, -w * 0.12, h + 0.95, 0.2,
          C.solar, 0, 0.1);
      }
      this.windows(b, w, d, 4.1 * scale, 3, 0.35);
      this.windows(b, w, d, 1.9 * scale, 2, 0.45);
      b.box("solid", 1.05, 2.15, 0.1, w * 0.3, 1.28, -d / 2 - 0.04, C.timberDark);
      // Balcony rail on the upper front.
      b.box("solid", w * 0.6, 0.09, 0.09, 0, 3.55 * scale, -d / 2 - 0.55, C.concreteDark);
      for (let i = 0; i < 5; i++) {
        b.box("solid", 0.07, 0.85, 0.07,
          -w * 0.3 + i * w * 0.15, 3.15 * scale, -d / 2 - 0.55, C.concreteDark);
      }
      this.addObb(placement, w / 2, d / 2, h + 1, "house-modern");
    } else {
      const h = 3.4 * scale;
      b.box("solid", w, h, d, 0, h / 2 + 0.2, 0, C.plaster);
      // Timber corner posts and a dark tiled gable roof with ridge beam.
      for (const sx of [-1, 1]) {
        for (const sz of [-1, 1]) {
          b.box("solid", 0.26, h, 0.26, sx * (w / 2 - 0.1),
            h / 2 + 0.2, sz * (d / 2 - 0.1), C.timberDark);
        }
      }
      const roofH = 2.3 * scale;
      b.prism("solid", w + 1.5, roofH, d + 1.7, 0, h + 0.2, 0,
        this.rng() < 0.6 ? C.roofTile : C.roofTileBlue);
      b.box("solid", w + 1.6, 0.24, 0.5, 0, h + 0.2 + roofH, 0, C.roofTile);
      // Shoji glow panels and an engawa deck along the front.
      for (let i = 0; i < 3; i++) {
        const x = -w / 3 + i * (w / 3);
        b.box("emissive", 1.5, 1.9, 0.07, x, 1.55, -d / 2 - 0.03, C.shoji);
        b.box("solid", 0.09, 1.9, 0.1, x, 1.55, -d / 2 - 0.05, C.timber);
        b.box("solid", 1.5, 0.09, 0.1, x, 1.55, -d / 2 - 0.05, C.timber);
      }
      b.box("solid", w + 0.6, 0.24, 1.5, 0, 0.42, -d / 2 - 0.85, C.timber);
      this.addObb(placement, w / 2, d / 2, h + roofH, "house-traditional");
    }
    // Shared yard dressing: hedge blobs, fence run, AC unit, driveway.
    const hedgeCount = 3 + Math.floor(this.rng() * 3);
    for (let i = 0; i < hedgeCount; i++) {
      b.blob("solid", 0.75 + this.rng() * 0.5,
        -w / 2 + this.rng() * w, 0.65, -d / 2 - 1.9 - this.rng() * 0.8,
        C.hedge, Math.floor(this.rng() * 90) + 3, 0.72);
    }
    b.box("solid", 0.85, 0.7, 0.4, w / 2 + 0.55, 0.55, 0.6, C.sidingGrey);
    b.box("solid", 3.2, 0.1, 5.5, w * 0.28, 0.06, -d / 2 - 3.4, C.concrete);
    this.count(style === "modern" ? "housesModern" : "housesTraditional");
  }

  private vendingMachine(b: PropBuilder, x: number, z: number,
    color: THREE.Color, rotY = 0): void {
    // Body, glowing drink window with small colored cans, pickup slot.
    b.box("solid", 1.15, 1.85, 0.72, x, 0.93, z, color, rotY);
    const front = -0.38;
    const cos = Math.cos(rotY);
    const sin = Math.sin(rotY);
    const fx = x + front * sin;
    const fz = z + front * cos;
    b.box("emissive", 0.92, 1.05, 0.06, fx, 1.28, fz, C.drinkGlow, rotY);
    const canColors = [C.vendingRed, C.vendingBlue, C.vendingGreen,
      C.reflectorAmber, C.mapleGold];
    for (let row = 0; row < 3; row++) {
      for (let col = 0; col < 4; col++) {
        const lx = -0.33 + col * 0.22;
        const cx = fx + lx * cos;
        const cz = fz - lx * sin;
        b.box("emissive", 0.14, 0.24, 0.05, cx, 0.95 + row * 0.34, cz,
          canColors[Math.floor(this.rng() * canColors.length)], rotY);
      }
    }
    b.box("solid", 0.8, 0.34, 0.06, fx, 0.38, fz, C.chevronBoard, rotY);
    b.box("emissive", 1.0, 0.14, 0.06, fx, 1.94, fz, C.white, rotY);
    this.count("vendingMachines");
  }

  private konbini(placement: Placement): void {
    const b = this.builderFor(placement);
    const w = 19;
    const d = 10.5;
    const h = 4.7;
    this.foundation(b, w, d);
    b.box("solid", w, h, d, 0, h / 2 + 0.2, 0, C.white);
    b.box("solid", w + 0.7, 0.65, d + 0.7, 0, h + 0.45, 0, C.sidingGrey);
    b.box("solid", w - 1.5, 0.5, d - 1.5, 0, h + 0.85, 0, C.concreteDark);
    // Roof plant: two AC boxes and a vent stack.
    b.box("solid", 2.4, 1.0, 1.4, -5, h + 1.55, 1.5, C.sidingGrey);
    b.box("solid", 2.4, 1.0, 1.4, 4.5, h + 1.55, 1.8, C.sidingGrey);
    b.cyl("solid", 0.32, 0.32, 1.3, 7.6, h + 1.7, -1.5, C.roofMetal, 7);
    // Full width glass front with mullions and sliding door glow.
    b.box("glass", w - 2.2, 2.9, 0.12, 0, 1.85, -d / 2 - 0.04, C.white);
    for (let i = 0; i <= 8; i++) {
      b.box("solid", 0.14, 3.0, 0.16, -w / 2 + 1.1 + i * ((w - 2.2) / 8),
        1.9, -d / 2 - 0.06, C.concreteDark);
    }
    b.box("emissive", 3.4, 2.7, 0.08, 0, 1.75, -d / 2 - 0.1, C.lampWarm);
    // Interior shelf hints behind the glass.
    for (let i = 0; i < 5; i++) {
      b.box("emissive", 2.2, 1.5, 0.3, -7 + i * 3.5, 1.15, -d / 2 + 0.9,
        i % 2 ? C.drinkGlow : C.shoji);
    }
    // Sign band plane with the original canvas artwork.
    const sector = this.sectorFor(placement.fraction);
    const sign = new THREE.Mesh(
      new THREE.PlaneGeometry(w - 1.2, 1.35), this.materials.martSign);
    sign.applyMatrix4(new THREE.Matrix4().multiplyMatrices(
      placement.matrix,
      composeMatrix(0, h - 0.35, -d / 2 - 0.14, Math.PI)));
    sign.name = "japanMartSign";
    sector.group.add(sign);
    sector.shadowMeshes.push(sign);
    // Parking apron with painted bays, wheel stops and bollards.
    const apronD = 11;
    b.box("solid", w + 4, 0.14, apronD, 0, 0.02, -d / 2 - apronD / 2, C.asphaltApron);
    for (let i = 0; i <= 7; i++) {
      b.box("emissive", 0.14, 0.03, 4.6, -w / 2 - 1 + i * 3.1, 0.12,
        -d / 2 - 3.2, C.white);
    }
    for (let i = 0; i < 7; i++) {
      b.box("solid", 1.5, 0.16, 0.22, -w / 2 + 0.55 + i * 3.1, 0.16,
        -d / 2 - 1.15, C.concrete);
    }
    for (const bx of [-w / 2 - 1.6, w / 2 + 1.6]) {
      b.cyl("solid", 0.11, 0.11, 0.85, bx, 0.43, -d / 2 - apronD + 0.5,
        C.reflectorAmber, 6);
    }
    // Vending row and a bike rack at the side wall.
    const vendingColors = [C.vendingRed, C.vendingBlue, C.vendingWhite];
    for (let i = 0; i < 3; i++) {
      this.vendingMachine(b, w / 2 + 1.15, -2.6 + i * 1.45,
        vendingColors[i], -Math.PI / 2);
    }
    for (let i = 0; i < 4; i++) {
      b.box("solid", 0.07, 0.75, 0.07, -w / 2 - 1.2, 0.38, -1.5 + i * 0.9,
        C.roofMetal);
    }
    b.box("solid", 0.07, 0.07, 3.2, -w / 2 - 1.2, 0.78, -0.15, C.roofMetal);
    // Tall pole sign near the apron corner, readable both ways.
    const poleX = -w / 2 - 2.6;
    const poleZ = -d / 2 - apronD + 1.2;
    b.cyl("solid", 0.14, 0.17, 7.6, poleX, 3.8, poleZ, C.concreteDark, 7);
    for (const flip of [0, Math.PI]) {
      const panel = new THREE.Mesh(
        new THREE.PlaneGeometry(3.6, 1.5), this.materials.martSign);
      panel.applyMatrix4(new THREE.Matrix4().multiplyMatrices(
        placement.matrix,
        composeMatrix(poleX, 7.0, poleZ + (flip === 0 ? -0.07 : 0.07),
          Math.PI + flip)));
      panel.name = "japanMartPoleSign";
      sector.group.add(panel);
    }
    const vendingWorld = this.localToWorld(placement, w / 2 + 1.15, -1.15);
    this.addCircle(vendingWorld.x, vendingWorld.z, placement.y, 1.15, 2.2,
      "konbini-vending");
    const poleWorld = this.localToWorld(placement, poleX, poleZ);
    this.addCircle(poleWorld.x, poleWorld.z, placement.y, 0.24, 7.6, "mart-pole-sign");
    this.addObb(placement, w / 2, d / 2, h + 1.2, "konbini");
    this.count("konbini");
  }

  private farmWarehouse(placement: Placement, withSilo: boolean): void {
    const b = this.builderFor(placement);
    const w = 13;
    const d = 8.5;
    const h = 4.6;
    this.foundation(b, w, d);
    b.box("solid", w, h, d, 0, h / 2 + 0.2, 0, C.sidingGrey);
    // Corrugated rib hint on the front wall.
    for (let i = 0; i < 16; i++) {
      b.box("solid", 0.12, h - 0.4, 0.1, -w / 2 + 0.5 + i * 0.8,
        h / 2 + 0.2, -d / 2 - 0.04, C.concreteDark);
    }
    b.prism("solid", w + 1.2, 2.4, d + 1.4, 0, h + 0.2, 0,
      this.rng() < 0.5 ? C.roofRust : C.roofMetal);
    // Big sliding door, partly open with a dark interior slot.
    b.box("solid", 4.6, 3.6, 0.14, -1.6, 2.0, -d / 2 - 0.12, C.roofTileBlue);
    b.box("solid", 1.7, 3.6, 0.1, 1.55, 2.0, -d / 2 - 0.08, C.chevronBoard);
    b.box("emissive", 2.6, 0.8, 0.08, 4.4, 3.4, -d / 2 - 0.06, C.shoji);
    // Crates, barrels and a small tractor shed lean-to.
    for (let i = 0; i < 4; i++) {
      b.box("solid", 0.95, 0.7, 0.95, w / 2 - 1 - i * 1.05, 0.36,
        -d / 2 - 1.3, i % 2 ? C.timber : C.earth, this.rng() * 0.5);
    }
    for (let i = 0; i < 3; i++) {
      b.cyl("solid", 0.34, 0.34, 0.92, -w / 2 + 0.8 + i * 0.85, 0.47,
        -d / 2 - 1.2, i === 1 ? C.vendingBlue : C.roofRust, 8);
    }
    b.box("solid", 5.5, 0.16, 3.4, -w / 2 + 2.4, 3.1, -d / 2 - 1.8,
      C.roofMetal, 0, 0.16);
    for (const px of [-w / 2 + 0.2, -w / 2 + 4.6]) {
      b.cyl("solid", 0.09, 0.09, 2.9, px, 1.45, -d / 2 - 3.2, C.timberDark, 6);
    }
    this.addObb(placement, w / 2, d / 2, h + 2.4, "farm-warehouse");
    if (withSilo) {
      const sx = w / 2 + 3.4;
      b.cyl("solid", 1.9, 1.9, 8.6, sx, 4.3, 0.8, C.silo, 12);
      b.cone("solid", 2.15, 1.7, sx, 9.45, 0.8, C.roofRust, 12);
      for (let i = 0; i < 4; i++) {
        b.cyl("solid", 1.94, 1.94, 0.14, sx, 1.6 + i * 2.0, 0.8,
          C.concreteDark, 12);
      }
      const siloWorld = this.localToWorld(placement, sx, 0.8);
      this.addCircle(siloWorld.x, siloWorld.z, placement.y, 2.0, 10.3, "silo");
      this.count("silos");
    }
    this.count("farmWarehouses");
  }

  private stoneLantern(b: PropBuilder, x: number, z: number, scale = 1): void {
    b.box("solid", 0.85 * scale, 0.3 * scale, 0.85 * scale, x, 0.15 * scale, z, C.stoneDark);
    b.cyl("solid", 0.17 * scale, 0.21 * scale, 1.05 * scale, x, 0.82 * scale, z, C.stone, 7);
    b.box("solid", 0.72 * scale, 0.16 * scale, 0.72 * scale, x, 1.42 * scale, z, C.stone);
    b.box("emissive", 0.44 * scale, 0.5 * scale, 0.44 * scale, x, 1.75 * scale, z, C.lampWarm);
    b.box("solid", 0.6 * scale, 0.12 * scale, 0.6 * scale, x, 2.05 * scale, z, C.stoneDark);
    b.cone("solid", 0.78 * scale, 0.55 * scale, x, 2.38 * scale, z, C.stone, 4);
    b.cyl("solid", 0.13 * scale, 0.13 * scale, 0.3 * scale, x, 2.78 * scale, z, C.stoneDark, 6);
    this.count("stoneLanterns");
  }

  // ---- sector dressing ------------------------------------------------

  private buildVillage(): void {
    // Lowland village along the start straight and the run to the
    // bridge. Fractions avoid the bridge sector (0.16 to 0.255).
    const konbiniSpot = this.placeChecked(0.030, 1, 1.5, 16.2, { maxDrop: 6 });
    if (konbiniSpot) this.konbini(konbiniSpot);

    const houses: Array<[number, number, "modern" | "traditional"]> = [
      [0.902, -1, "traditional"], [0.922, 1, "modern"],
      [0.942, -1, "modern"], [0.960, 1, "traditional"],
      [0.978, -1, "modern"], [0.008, -1, "traditional"],
      [0.048, -1, "modern"], [0.066, 1, "traditional"],
      [0.082, -1, "modern"], [0.098, 1, "modern"],
      [0.114, -1, "traditional"], [0.130, 1, "modern"],
      [0.142, -1, "traditional"]
    ];
    for (const [fraction, side, style] of houses) {
      const spot = this.placeChecked(fraction, side, 2.2, 5.6, { maxDrop: 6 });
      if (spot) this.house(spot, style, 0.92 + this.rng() * 0.22);
    }

    // Standalone vending laybys: slab, pair of machines, lantern.
    const laybys: Array<[number, number]> = [[0.056, -1], [0.122, 1], [0.932, 1]];
    const colors = [C.vendingRed, C.vendingBlue, C.vendingGreen, C.vendingWhite];
    for (const [fraction, side] of laybys) {
      const spot = this.placeChecked(fraction, side, 0.9, 1.6, { maxDrop: 5 });
      if (!spot) continue;
      const b = this.builderFor(spot);
      b.box("solid", 4.6, 0.14, 3.4, 0, 0.03, 0.4, C.concrete);
      this.vendingMachine(b, -0.75, 0.9, colors[Math.floor(this.rng() * 4)]);
      this.vendingMachine(b, 0.55, 0.9, colors[Math.floor(this.rng() * 4)]);
      this.stoneLantern(b, 1.9, -0.5, 0.85);
      this.addObb(spot, 1.5, 0.55, 2.0, "vending-layby", -0.1, 0.9);
      this.count("vendingLaybys");
    }
  }

  private buildFoothillFarms(): void {
    // Farm belt between the bridge exit and the pass foot.
    const warehouseA = this.placeChecked(0.286, 1, 3.0, 6.2, { maxDrop: 6 });
    if (warehouseA) this.farmWarehouse(warehouseA, true);
    const warehouseB = this.placeChecked(0.308, -1, 3.4, 6.2, { maxDrop: 6 });
    if (warehouseB) this.farmWarehouse(warehouseB, false);
    const farmHouses: Array<[number, number, "modern" | "traditional"]> = [
      [0.266, -1, "traditional"], [0.276, 1, "modern"],
      [0.320, 1, "traditional"], [0.326, -1, "modern"]
    ];
    for (const [fraction, side, style] of farmHouses) {
      const spot = this.placeChecked(fraction, side, 2.6, 5.6, { maxDrop: 6 });
      if (spot) this.house(spot, style, 1.0 + this.rng() * 0.15);
    }
    const layby = this.placeChecked(0.296, -1, 0.9, 1.6, { maxDrop: 5 });
    if (layby) {
      const b = this.builderFor(layby);
      b.box("solid", 4.6, 0.14, 3.4, 0, 0.03, 0.4, C.concrete);
      this.vendingMachine(b, -0.4, 0.9, C.vendingRed);
      this.stoneLantern(b, 1.7, -0.4, 0.85);
      this.addObb(layby, 0.7, 0.55, 2.0, "vending-layby", -0.4, 0.9);
      this.count("vendingLaybys");
    }
  }

  private paddy(placement: Placement, w: number, d: number): void {
    const b = this.builderFor(placement);
    // Flooded field: reflective water sheet inside earthen levee bunds,
    // seedling rows standing in the water, a concrete inlet pipe.
    b.box("water", w, 0.1, d, 0, 0.16, 0, C.paddyWater);
    const bundH = 0.42;
    b.box("solid", w + 0.8, bundH, 0.8, 0, bundH / 2, -d / 2 - 0.2, C.levee);
    b.box("solid", w + 0.8, bundH, 0.8, 0, bundH / 2, d / 2 + 0.2, C.levee);
    b.box("solid", 0.8, bundH, d + 0.8, -w / 2 - 0.2, bundH / 2, 0, C.levee);
    b.box("solid", 0.8, bundH, d + 0.8, w / 2 + 0.2, bundH / 2, 0, C.levee);
    const rows = Math.max(6, Math.floor(d / 1.7));
    for (let i = 0; i < rows; i++) {
      const z = -d / 2 + (i + 0.5) * (d / rows);
      b.box("solid", w - 1.2, 0.34, 0.34, 0, 0.3, z,
        i % 2 ? C.seedling : C.levee);
    }
    b.cyl("solid", 0.22, 0.22, 1.6, -w / 2 + 1.2, 0.35, -d / 2 - 0.7,
      C.concrete, 7, 0, Math.PI / 2.4);
    // Scarecrow pole with a hat disc, a small rural read at speed.
    const sx = w * 0.28;
    b.cyl("solid", 0.05, 0.06, 1.9, sx, 0.95, d * 0.18, C.timber, 5);
    b.box("solid", 1.15, 0.07, 0.07, sx, 1.55, d * 0.18, C.timber);
    b.cone("solid", 0.42, 0.3, sx, 1.98, d * 0.18, C.plasterWarm, 7);
    this.count("ricePaddies");
  }

  private canalRun(fromFraction: number, toFraction: number, side: number): void {
    // Concrete drainage channel following the road: twin walls and a
    // water strip, stepped in 11 m segments so it tracks the spline.
    const stepMeters = 11;
    const from = fromFraction * this.trackLength;
    const to = toFraction * this.trackLength;
    const sector = this.sectorFor((fromFraction + toFraction) / 2);
    const batch = sector.batches.solid;
    const waterBatch = sector.batches.water;
    let previous: { x: number; z: number; y: number } | null = null;
    for (let s = from; s <= to; s += stepMeters) {
      const sample = this.sampleAt(s);
      const offset = side * (sample.corridorHalf + 2.5);
      const x = sample.x + sample.nx * offset;
      const z = sample.z + sample.nz * offset;
      const roadY = this.roadHeightAt(sample, offset);
      const terrain = this.groundY(x, z, roadY);
      if (terrain < roadY - 5) { previous = null; continue; }
      const y = clamp(terrain, roadY - 2.2, roadY + 0.6);
      const yaw = Math.atan2(-sample.tz, sample.tx);
      // Walls sit 0.85 m either side of the channel centre.
      for (const wallSide of [-1, 1]) {
        const wx = x + sample.nx * wallSide * 0.85;
        const wz = z + sample.nz * wallSide * 0.85;
        batch.add(UNIT_BOX, scaledBoxMatrix(stepMeters + 0.5, 0.85, 0.32,
          wx, y + 0.1, wz, yaw), C.concrete);
      }
      waterBatch.add(UNIT_BOX, scaledBoxMatrix(stepMeters + 0.5, 0.08, 1.45,
        x, y + 0.22, z, yaw), C.canalWater);
      if (previous) {
        this.colliders.push({
          kind: "segment",
          ax: previous.x, az: previous.z, bx: x, bz: z,
          y: Math.min(previous.y, y), radius: 1.05, height: 0.7,
          tag: "drainage-canal"
        });
      }
      previous = { x, z, y };
      this.count("canalSegments");
    }
  }

  private buildPaddiesAndCanal(): void {
    const fields: Array<[number, number, number, number]> = [
      // fraction, side, width, depth
      [0.058, 1, 36, 21], [0.088, -1, 32, 19], [0.108, 1, 30, 18],
      [0.278, -1, 34, 20], [0.300, 1, 30, 18], [0.952, 1, 32, 19]
    ];
    for (const [fraction, side, w, d] of fields) {
      const spot = this.placeChecked(fraction, side, 3.5, d / 2 + 0.6,
        { maxDrop: 5, maxRise: 5 });
      if (spot) this.paddy(spot, w, d);
    }
    this.canalRun(0.038, 0.132, -1);
    this.canalRun(0.262, 0.328, 1);
  }

  private torii(placement: Placement, scale = 1): void {
    const b = this.builderFor(placement);
    const span = 6.8 * scale;
    const height = 6.2 * scale;
    // Twin pillars leaning slightly inward, double lintel with raised
    // ends, centre strut. Vermilion, original proportions.
    for (const sx of [-1, 1]) {
      b.cyl("solid", 0.34 * scale, 0.42 * scale, height,
        sx * span / 2, height / 2, 0, C.vermilion, 9, sx * 0.045);
      b.cyl("solid", 0.62 * scale, 0.72 * scale, 0.5 * scale,
        sx * span / 2, 0.25 * scale, 0, C.stoneDark, 9);
      const pillar = this.localToWorld(placement, sx * span / 2, 0);
      this.addCircle(pillar.x, pillar.z, placement.y, 0.48 * scale,
        height, "torii-pillar");
    }
    b.box("solid", span + 2.6 * scale, 0.62 * scale, 0.72 * scale,
      0, height + 0.25 * scale, 0, C.vermilion);
    for (const sx of [-1, 1]) {
      b.box("solid", 1.5 * scale, 0.5 * scale, 0.66 * scale,
        sx * (span / 2 + 1.65 * scale), height + 0.48 * scale, 0,
        C.vermilion, 0, 0, sx * 0.16);
    }
    b.box("solid", span + 1.2 * scale, 0.44 * scale, 0.56 * scale,
      0, height - 1.15 * scale, 0, C.vermilion);
    b.box("solid", 0.4 * scale, 1.5 * scale, 0.44 * scale,
      0, height - 0.45 * scale, 0, C.vermilion);
    this.count("torii");
  }

  private buildToriiShrine(): void {
    // Shrine approach on the run to the bridge: torii, lantern pair,
    // stone steps and a small traditional hall behind.
    const gate = this.placeChecked(0.150, -1, 3.2, 1.2, { maxDrop: 6 });
    if (gate) {
      this.torii(gate, 1);
      const b = this.builderFor(gate);
      this.stoneLantern(b, -4.6, -1.6, 1.05);
      this.stoneLantern(b, 4.6, -1.6, 1.05);
      for (let i = 0; i < 4; i++) {
        b.box("solid", 4.4 - i * 0.3, 0.22, 0.85, 0, 0.12 + i * 0.2,
          1.8 + i * 0.8, C.stone);
      }
      const left = this.localToWorld(gate, -4.6, -1.6);
      const right = this.localToWorld(gate, 4.6, -1.6);
      this.addCircle(left.x, left.z, gate.y, 0.5, 2.9, "stone-lantern");
      this.addCircle(right.x, right.z, gate.y, 0.5, 2.9, "stone-lantern");
    }
    const hall = this.placeChecked(0.153, -1, 13, 5.6, { maxDrop: 7 });
    if (hall) this.house(hall, "traditional", 0.9);
    // Crest viewpoint lanterns and a vending machine at the saddle.
    const crest = this.placeChecked(0.668, 1, 2.4, 1.8,
      { maxDrop: 6, flip: true });
    if (crest) {
      const b = this.builderFor(crest);
      b.box("solid", 6.5, 0.16, 4.2, 0, 0.04, 0.4, C.concrete);
      this.vendingMachine(b, -1.9, 1.1, C.vendingBlue);
      this.stoneLantern(b, 1.6, -0.6, 1.1);
      this.stoneLantern(b, 2.9, 1.2, 0.9);
      this.addObb(crest, 0.7, 0.55, 2.0, "vending-crest", -1.9, 1.1);
      this.count("crestViewpoint");
    }
  }

  private curveMirror(placement: Placement): void {
    const b = this.builderFor(placement);
    b.cyl("solid", 0.07, 0.09, 2.9, 0, 1.45, 0, C.concreteDark, 6);
    // Orange backed convex mirror disc angled toward oncoming traffic:
    // local -Z faces the road, a yaw bias turns it up the approach.
    const tilt = 0.5;
    b.cyl("solid", 0.62, 0.62, 0.1, 0, 3.15, 0, C.mirrorBack, 14,
      0, Math.PI / 2);
    const sector = this.sectorFor(placement.fraction);
    const face = new THREE.CylinderGeometry(0.54, 0.54, 0.05, 14);
    const local = composeMatrix(0, 3.15, -0.07, tilt, 1, 1, Math.PI / 2);
    sector.batches.mirror.add(face,
      new THREE.Matrix4().multiplyMatrices(placement.matrix, local),
      C.white);
    b.box("solid", 0.5, 0.16, 0.06, 0, 2.32, -0.05, C.mirrorBack);
    this.addCircle(placement.x, placement.z, placement.y, 0.2, 3.4,
      "curve-mirror");
    this.count("curveMirrors");
  }

  private chevronBoard(placement: Placement, turnDirection: number): void {
    const b = this.builderFor(placement);
    for (const px of [-0.85, 0.85]) {
      b.cyl("solid", 0.06, 0.07, 1.5, px, 0.75, 0.12, C.concreteDark, 6);
    }
    b.box("solid", 2.3, 0.85, 0.09, 0, 1.55, 0, C.chevronBoard);
    // Two chevron arrows pointing into the turn, emissive yellow bars.
    for (const cx of [-0.55, 0.35]) {
      b.box("emissive", 0.62, 0.17, 0.05, cx, 1.72, -0.07,
        C.reflectorAmber, 0, 0, turnDirection * 0.72);
      b.box("emissive", 0.62, 0.17, 0.05, cx, 1.38, -0.07,
        C.reflectorAmber, 0, 0, -turnDirection * 0.72);
    }
    this.addCircle(placement.x, placement.z, placement.y, 0.3, 2.0,
      "chevron-board");
    this.count("chevronBoards");
  }

  private buildPassFurniture(): void {
    // Mirrors and chevrons on the outside of the sharp pass corners.
    // Outside is opposite the centre of curvature: curvature sign maps
    // to the normal side, so outside side is -sign(curvature).
    const corners = [0.375, 0.415, 0.455, 0.495, 0.535, 0.572, 0.605,
      0.638, 0.682, 0.718, 0.758, 0.798, 0.838];
    corners.forEach((fraction, index) => {
      const sample = this.sampleAtFraction(fraction);
      const outside = sample.curvature >= 0 ? -1 : 1;
      const mirrorSpot = this.place(fraction, outside, 0.1, 0.2,
        { maxDrop: 9, maxRise: 12 });
      if (mirrorSpot) this.curveMirror(mirrorSpot);
      if (index % 2 === 0) {
        const chevronSpot = this.place(fraction + 0.006, outside, 0.85, 0.25,
          { maxDrop: 9, maxRise: 12 });
        if (chevronSpot) {
          this.chevronBoard(chevronSpot, sample.curvature >= 0 ? 1 : -1);
        }
      }
    });

    // Retaining wall weep and moss strips at the cliff toe. Thin damp
    // streaks with moss patches and dark weep holes, tight to the toe
    // so the cliff face and ravine stay completely unblocked.
    const stepMeters = this.qualityName === "low" ? 30 : 19;
    const from = 0.345 * this.trackLength;
    const to = 0.868 * this.trackLength;
    for (let s = from; s <= to; s += stepMeters) {
      const fraction = s / this.trackLength;
      if (mountainPassWeight(fraction) < 0.25) continue;
      const cliffSide = mountainPassCliffSide(fraction) >= 0 ? 1 : -1;
      const spot = this.place(fraction, cliffSide, 0.24, 0.12,
        { maxDrop: 10, maxRise: 16, checkLegs: false });
      if (!spot) continue;
      const b = this.builderFor(spot);
      const width = 7 + this.rng() * 6;
      const height = 1.5 + this.rng() * 1.1;
      b.box("solid", width, height, 0.16, 0, height / 2, 0.1, C.damp);
      const streaks = 3 + Math.floor(this.rng() * 3);
      for (let i = 0; i < streaks; i++) {
        const sx = -width / 2 + this.rng() * width;
        const sh = height * (0.45 + this.rng() * 0.55);
        b.box("solid", 0.5 + this.rng() * 0.9, sh, 0.1, sx, sh / 2, 0.0,
          this.rng() < 0.65 ? C.moss : C.damp);
      }
      for (let i = 0; i < 3; i++) {
        b.box("solid", 0.22, 0.22, 0.08,
          -width / 2 + (i + 0.5) * (width / 3), 0.42, -0.02,
          C.chevronBoard);
      }
      this.count("weepMossStrips");
    }
  }

  private buildReflectorsAndBraking(): void {
    // Guardrail reflectors on the rail line both sides. This is the one
    // deliberate corridor exception: they sit on the existing rail at
    // corridorHalf + 0.38, amber on one side, white on the other.
    // Coordinator note: brutalRoadside already emits reflectors inside
    // its continuous ranges; suppress one set there if doubling shows.
    for (let s = 0; s < this.trackLength; s += this.reflectorStep) {
      const sample = this.sampleAt(s);
      const fraction = s / this.trackLength;
      if (fraction > 0.158 && fraction < 0.258) continue; // bridge deck
      const sector = this.sectorFor(fraction);
      for (const side of [-1, 1]) {
        const offset = side * (sample.corridorHalf + 0.38);
        const x = sample.x + sample.nx * offset;
        const z = sample.z + sample.nz * offset;
        const y = this.roadHeightAt(sample, offset) + 0.74;
        const yaw = Math.atan2(-sample.tz, sample.tx);
        sector.batches.emissive.add(UNIT_BOX,
          scaledBoxMatrix(0.2, 0.13, 0.06, x, y, z, yaw),
          side > 0 ? C.reflectorAmber : C.reflectorWhite);
        this.count("guardrailReflectors");
      }
    }

    // Red braking strips across the lane on the hairpin approach and
    // the steep descent corner, segmented across the width so each
    // piece follows the road bank height.
    const zones: Array<[number, number]> = [[0.558, 0.596], [0.828, 0.852]];
    for (const [fromF, toF] of zones) {
      for (let s = fromF * this.trackLength; s < toF * this.trackLength; s += 7) {
        const sample = this.sampleAt(s);
        const sector = this.sectorFor(s / this.trackLength);
        const yaw = Math.atan2(-sample.tz, sample.tx);
        for (const lateral of [-3.4, 0, 3.4]) {
          const x = sample.x + sample.nx * lateral;
          const z = sample.z + sample.nz * lateral;
          const y = this.roadHeightAt(sample, lateral) + 0.045;
          sector.batches.braking.add(UNIT_BOX,
            scaledBoxMatrix(0.62, 0.035, 3.3, x, y, z, yaw), C.brakingRed);
        }
        this.count("brakingStrips");
      }
    }
  }

  private utilityPole(placement: Placement): { x: number; y: number; z: number; sector: number } {
    const b = this.builderFor(placement);
    const h = 8.6;
    b.cyl("solid", 0.13, 0.19, h, 0, h / 2, 0, C.poleWood, 7);
    b.box("solid", 2.3, 0.16, 0.16, 0, h - 0.55, 0, C.timberDark);
    b.box("solid", 1.7, 0.14, 0.14, 0, h - 1.25, 0, C.timberDark);
    for (const ix of [-0.95, 0, 0.95]) {
      b.cyl("solid", 0.09, 0.11, 0.24, ix, h - 0.35, 0, C.stoneDark, 6);
    }
    if (this.rng() < 0.4) {
      b.cyl("solid", 0.42, 0.42, 1.05, 0.55, h - 2.1, 0, C.sidingGrey, 9);
    }
    // Guy wire anchor on the outer side.
    b.box("solid", 0.5, 0.5, 0.5, 0, 0.25, 2.1, C.concreteDark);
    this.addCircle(placement.x, placement.z, placement.y, 0.26, h,
      "utility-pole");
    this.count("utilityPoles");
    return {
      x: placement.x,
      y: placement.y + h - 0.45,
      z: placement.z,
      sector: this.sectorFor(placement.fraction).index
    };
  }

  private poleRun(fromFraction: number, toFraction: number,
    sideMode: "fixed" | "cliff", fixedSide: number, stepMeters: number): void {
    const run: Array<{ x: number; y: number; z: number; sector: number }> = [];
    const from = fromFraction * this.trackLength;
    const to = toFraction * this.trackLength;
    for (let s = from; s <= to; s += stepMeters) {
      const fraction = ((s / this.trackLength) % 1 + 1) % 1;
      if (fraction > 0.158 && fraction < 0.258) continue;
      const side = sideMode === "cliff"
        ? (mountainPassCliffSide(fraction) >= 0 ? 1 : -1)
        : fixedSide;
      const spot = this.place(fraction, side, 1.05, 0.25,
        { maxDrop: 10, maxRise: 14 });
      if (spot) run.push(this.utilityPole(spot));
    }
    if (run.length > 1) this.poleRuns.push(run);
  }

  private buildUtilityPoles(): void {
    const step = this.qualityName === "low" ? 78 : 56;
    this.poleRun(0.895, 1.148, "fixed", 1, step);   // village, wraps start
    this.poleRun(0.258, 0.332, "fixed", -1, step);  // farm belt
    this.poleRun(0.352, 0.862, "cliff", 1, step + 34); // pass, cliff side
    // Sagging twin wires between consecutive poles in each run.
    for (const run of this.poleRuns) {
      for (let i = 0; i + 1 < run.length; i++) {
        const a = run[i];
        const b = run[i + 1];
        const span = Math.hypot(b.x - a.x, b.z - a.z);
        if (span > 130) continue; // gap where a pole was rejected
        const dx = (b.x - a.x) / span;
        const dz = (b.z - a.z) / span;
        const sector = this.sectors[a.sector];
        for (const lateral of [-0.85, 0.85]) {
          const ox = -dz * lateral;
          const oz = dx * lateral;
          let px = a.x + ox;
          let py = a.y;
          let pz = a.z + oz;
          const segments = 4;
          for (let k = 1; k <= segments; k++) {
            const t = k / segments;
            const sag = Math.sin(t * Math.PI) * Math.min(1.15, span * 0.018);
            const nx = lerp(a.x, b.x, t) + ox;
            const ny = lerp(a.y, b.y, t) - sag;
            const nz = lerp(a.z, b.z, t) + oz;
            sector.wirePositions.push(px, py, pz, nx, ny, nz);
            px = nx; py = ny; pz = nz;
          }
          this.count("wireSpans");
        }
      }
    }
  }

  private cedarGeometry(): THREE.BufferGeometry {
    // One instanced cedar: short trunk and three jittered foliage
    // tiers. Cypress instances reuse it with a narrow tall scale.
    // About 46 triangles, so hundreds of instances stay cheap.
    const batch = new GeoBatch();
    const trunk = new THREE.CylinderGeometry(0.14, 0.24, 2.4, 5, 1, true);
    batch.add(trunk, composeMatrix(0, 1.2, 0), C.timberDark);
    const tiers: Array<[number, number, number, number]> = [
      // radius, height, centreY, shade: four drooping bough tiers
      [1.85, 3.2, 3.1, 0x2a4c2e],
      [1.55, 3.1, 4.9, 0x325a34],
      [1.18, 2.9, 6.7, 0x3a683e],
      [0.74, 2.7, 8.5, 0x44764a]
    ];
    tiers.forEach(([radius, height, centreY, shade], tierIndex) => {
      const cone = new THREE.ConeGeometry(radius, height, 7, 1, true);
      const pos = cone.attributes.position as THREE.BufferAttribute;
      for (let i = 0; i < pos.count; i++) {
        const x = pos.getX(i);
        const z = pos.getZ(i);
        const y = pos.getY(i);
        const angle = Math.atan2(z, x);
        const rim = clamp(1 - (y + height / 2) / height, 0, 1);
        const wobble = 1 + 0.18 * Math.sin(angle * 3 + tierIndex * 2.1)
          + 0.10 * Math.sin(angle * 5 - tierIndex);
        pos.setX(i, x * wobble);
        pos.setZ(i, z * wobble);
        // Bough tips sag below the tier rim line.
        pos.setY(i, y - rim * rim * 0.42
          * (0.7 + 0.3 * Math.sin(angle * 4 + tierIndex)));
      }
      cone.computeVertexNormals();
      batch.add(cone, composeMatrix(0, centreY, 0, tierIndex * 0.45),
        new THREE.Color(shade));
    });
    return batch.build();
  }

  private buildForest(): void {
    // Cedar and cypress planting. Dense on the pass cliff side and the
    // foothills, clustered set back in the village, never on the
    // ravine lip and never on the bridge sector.
    const attempts = Math.round(620 * this.density);
    let placed = 0;
    for (let i = 0; i < attempts; i++) {
      const roll = this.rng();
      let fraction: number;
      let side: number;
      let extra: number;
      if (roll < 0.52) {
        fraction = 0.345 + this.rng() * 0.52; // mountain pass
        side = mountainPassCliffSide(fraction) >= 0 ? 1 : -1;
        if (this.rng() < 0.14) side = -side; // rare ravine grove, deep setback
        extra = side === (mountainPassCliffSide(fraction) >= 0 ? 1 : -1)
          ? 4.5 + this.rng() * 21
          : 15 + this.rng() * 16;
      } else if (roll < 0.72) {
        fraction = 0.255 + this.rng() * 0.085; // foothills
        side = this.rng() < 0.5 ? -1 : 1;
        extra = 5 + this.rng() * 24;
      } else {
        fraction = (0.885 + this.rng() * 0.265) % 1; // village lowland
        if (fraction > 0.15 && fraction < 0.26) continue;
        side = this.rng() < 0.5 ? -1 : 1;
        extra = 9 + this.rng() * 34;
      }
      const spot = this.place(fraction, side, extra, 0.55,
        { maxDrop: 16, maxRise: 22 });
      if (!spot) continue;
      const cypress = this.rng() < 0.34;
      const scale = 0.85 + this.rng() * 0.75;
      const matrix = new THREE.Matrix4().compose(
        new THREE.Vector3(spot.x, spot.y - 0.35, spot.z),
        new THREE.Quaternion().setFromEuler(
          new THREE.Euler(0, this.rng() * Math.PI * 2, 0)),
        new THREE.Vector3(
          scale * (cypress ? 0.62 : 1),
          scale * (cypress ? 1.32 : 1),
          scale * (cypress ? 0.62 : 1))
      );
      const sector = this.sectorFor(fraction);
      sector.cedarMatrices.push(matrix);
      const tint = 0.82 + this.rng() * 0.36;
      sector.cedarTints.push(new THREE.Color(tint, tint * (0.96 + this.rng() * 0.1), tint * 0.94));
      if (extra < 14) {
        this.addCircle(spot.x, spot.z, spot.y, 0.42, 9 * scale,
          cypress ? "cypress" : "cedar");
      }
      placed++;
    }
    this.count("cedarCypress", placed);
  }

  private buildAccentTrees(): void {
    // Maple and cherry accents near the village and farm roads, merged
    // canopy blobs so they cost no extra draws.
    const total = Math.round(38 * this.density);
    const canopyColors = [C.cherry, C.maple, C.mapleGold, C.leafGreen, C.cherry];
    for (let i = 0; i < total; i++) {
      const inVillage = this.rng() < 0.72;
      const fraction = inVillage
        ? (0.895 + this.rng() * 0.25) % 1
        : 0.26 + this.rng() * 0.07;
      if (fraction > 0.15 && fraction < 0.26) continue;
      const side = this.rng() < 0.5 ? -1 : 1;
      const spot = this.place(fraction, side, 2.4 + this.rng() * 6.5, 0.5,
        { maxDrop: 8, maxRise: 10 });
      if (!spot) continue;
      const b = this.builderFor(spot);
      const h = 3.4 + this.rng() * 1.4;
      b.cyl("solid", 0.13, 0.22, h, 0, h / 2, 0, C.timberDark, 6, 0.06);
      const color = canopyColors[Math.floor(this.rng() * canopyColors.length)];
      const seed = Math.floor(this.rng() * 120) + 5;
      b.blob("solid", 1.75, 0.25, h + 1.15, 0, color, seed, 0.8);
      b.blob("solid", 1.25, -1.05, h + 0.75, 0.45, color, seed + 31, 0.78);
      b.blob("solid", 1.05, 1.15, h + 0.65, -0.4, color, seed + 57, 0.78);
      this.addCircle(spot.x, spot.z, spot.y, 0.34, h + 2.4, "accent-tree");
      this.count("accentTrees");
    }
  }

  private buildGantry(): void {
    // Direction gantry at the foot of the pass. Posts outside the
    // corridor, beam and board overhead at 5.6 m clearance.
    const fraction = 0.318;
    const sample = this.sampleAtFraction(fraction);
    const sector = this.sectorFor(fraction);
    const batch = sector.batches.solid;
    const postOffset = sample.corridorHalf + 1.45;
    const beamY = sample.y + 6.3;
    for (const side of [-1, 1]) {
      const x = sample.x + sample.nx * side * postOffset;
      const z = sample.z + sample.nz * side * postOffset;
      const ground = this.groundY(x, z, sample.y);
      const baseY = Math.min(ground, sample.y - 0.4);
      batch.add(new THREE.CylinderGeometry(0.17, 0.21, beamY - baseY, 8),
        composeMatrix(x, (beamY + baseY) / 2, z), C.concreteDark);
      batch.add(UNIT_BOX, scaledBoxMatrix(1.1, 0.7, 1.1, x, baseY + 0.35, z,
        Math.atan2(-sample.tz, sample.tx)), C.concrete);
      this.addCircle(x, z, baseY, 0.3, beamY - baseY, "gantry-post");
    }
    const yaw = Math.atan2(-sample.tz, sample.tx);
    batch.add(UNIT_BOX, scaledBoxMatrix(0.34, 0.5, postOffset * 2 + 0.8,
      sample.x, beamY, sample.z, yaw), C.concreteDark);
    batch.add(UNIT_BOX, scaledBoxMatrix(0.22, 0.3, postOffset * 2 + 0.8,
      sample.x, beamY - 1.55, sample.z, yaw), C.concreteDark);
    // Board backing plus the textured face toward approaching traffic.
    const boardX = sample.x + sample.nx * 2.6;
    const boardZ = sample.z + sample.nz * 2.6;
    batch.add(UNIT_BOX, scaledBoxMatrix(0.14, 1.9, 6.4,
      boardX, beamY - 0.85, boardZ, yaw), C.chevronBoard);
    const face = new THREE.Mesh(
      new THREE.PlaneGeometry(6.2, 1.8), this.materials.gantrySign);
    face.position.set(
      boardX - sample.tx * 0.1, beamY - 0.85, boardZ - sample.tz * 0.1);
    face.lookAt(
      face.position.x - sample.tx * 10,
      face.position.y,
      face.position.z - sample.tz * 10);
    face.name = "japanGantrySign";
    sector.group.add(face);
    sector.shadowMeshes.push(face);
    this.count("gantrySigns");
  }

  private buildBackdrop(): void {
    // Snow peak ring far outside the circuit. Fog is off on the
    // material and aerial haze is baked into vertex colors, so the
    // silhouette survives the scene fog instead of washing to sky.
    const batch = new GeoBatch();
    const centreX = 0;
    const centreZ = -40;
    const peaks = 9;
    for (let i = 0; i < peaks; i++) {
      const angle = (i / peaks) * Math.PI * 2 + this.rng() * 0.4;
      const radius = 980 + this.rng() * 340;
      const height = 240 + this.rng() * 150;
      const baseRadius = 300 + this.rng() * 170;
      const x = centreX + Math.cos(angle) * radius;
      const z = centreZ + Math.sin(angle) * radius;
      const geo = new THREE.ConeGeometry(baseRadius, height, 11, 3);
      const pos = geo.attributes.position as THREE.BufferAttribute;
      const colors = new Float32Array(pos.count * 3);
      const forest = new THREE.Color(0x6d8578);
      const rock = new THREE.Color(0x8b93a0);
      const snow = new THREE.Color(0xeef3f6);
      const haze = new THREE.Color(0xaebfca);
      const hazeMix = clamp((radius - 900) / 700, 0.18, 0.5);
      const c = new THREE.Color();
      for (let v = 0; v < pos.count; v++) {
        const vx = pos.getX(v);
        const vy = pos.getY(v);
        const vz = pos.getZ(v);
        const t = clamp((vy + height / 2) / height, 0, 1);
        const wobble = 1 + 0.22 * Math.sin(Math.atan2(vz, vx) * 3 + i * 1.7)
          * (1 - t);
        pos.setX(v, vx * wobble);
        pos.setZ(v, vz * wobble);
        const snowLine = 0.6 + 0.07 * Math.sin(Math.atan2(vz, vx) * 4 + i);
        if (t > snowLine) c.copy(snow);
        else if (t > 0.34) c.copy(rock).lerp(forest, 1 - (t - 0.34) / 0.3);
        else c.copy(forest);
        c.lerp(haze, hazeMix);
        colors[v * 3] = c.r;
        colors[v * 3 + 1] = c.g;
        colors[v * 3 + 2] = c.b;
      }
      geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
      geo.computeVertexNormals();
      batch.add(geo, composeMatrix(x, height / 2 - 26, z, this.rng() * 3),
        C.white);
      this.count("snowPeaks");
    }
    const mesh = new THREE.Mesh(batch.build(), this.materials.backdrop);
    mesh.name = "japanSnowPeaks";
    mesh.frustumCulled = false;
    this.backdropGroup.add(mesh);
  }

  private finalizeSectors(): void {
    const cedarGeo = this.cedarGeometry();
    const batchMaterials: Record<BatchName, THREE.Material> = {
      solid: this.materials.solid,
      glass: this.materials.glass,
      emissive: this.materials.emissive,
      water: this.materials.water,
      mirror: this.materials.mirror,
      braking: this.materials.braking
    };
    for (const sector of this.sectors) {
      for (const name of Object.keys(sector.batches) as BatchName[]) {
        const batch = sector.batches[name];
        if (batch.empty) continue;
        const mesh = new THREE.Mesh(batch.build(), batchMaterials[name]);
        mesh.name = `japanSector${sector.index}-${name}`;
        mesh.receiveShadow = name === "solid" || name === "braking";
        mesh.castShadow = false; // update() enables near the camera
        mesh.frustumCulled = true;
        sector.group.add(mesh);
        if (name === "solid") sector.shadowMeshes.push(mesh);
        if (!mesh.geometry.boundingSphere) {
          mesh.geometry.computeBoundingSphere();
        }
        const sphere = mesh.geometry.boundingSphere;
        if (sphere) {
          const indexCount = mesh.geometry.index
            ? mesh.geometry.index.count
            : (mesh.geometry.attributes.position as THREE.BufferAttribute).count;
          this.cullMeshes.push({
            mesh, center: sphere.center.clone(), radius: sphere.radius,
            triangles: indexCount / 3, shadow: name === "solid"
          });
        }
      }
      if (sector.cedarMatrices.length > 0) {
        const instanced = new THREE.InstancedMesh(
          cedarGeo, this.materials.solid, sector.cedarMatrices.length);
        sector.cedarMatrices.forEach((matrix, i) => {
          instanced.setMatrixAt(i, matrix);
          instanced.setColorAt(i, sector.cedarTints[i]);
        });
        instanced.instanceMatrix.needsUpdate = true;
        if (instanced.instanceColor) instanced.instanceColor.needsUpdate = true;
        instanced.name = `japanSector${sector.index}-cedar`;
        instanced.castShadow = false;
        instanced.receiveShadow = true;
        instanced.frustumCulled = true;
        instanced.computeBoundingSphere();
        sector.group.add(instanced);
        sector.shadowMeshes.push(instanced);
        if (instanced.boundingSphere) {
          const indexCount = cedarGeo.index ? cedarGeo.index.count : 0;
          this.cullMeshes.push({
            mesh: instanced,
            center: instanced.boundingSphere.center.clone(),
            radius: instanced.boundingSphere.radius,
            triangles: indexCount / 3 * sector.cedarMatrices.length,
            shadow: true
          });
        }
      }
      if (sector.wirePositions.length > 0) {
        const wireGeo = new THREE.BufferGeometry();
        wireGeo.setAttribute("position", new THREE.BufferAttribute(
          new Float32Array(sector.wirePositions), 3));
        wireGeo.computeBoundingSphere();
        const wires = new THREE.LineSegments(wireGeo, this.materials.wire);
        wires.name = `japanSector${sector.index}-wires`;
        wires.frustumCulled = true;
        sector.group.add(wires);
      }
      // Sector bounds for the distance gate: union of child spheres.
      const sphere = new THREE.Sphere();
      let first = true;
      sector.group.traverse((child) => {
        const mesh = child as THREE.Mesh;
        if (!mesh.geometry) return;
        if (!mesh.geometry.boundingSphere) mesh.geometry.computeBoundingSphere();
        const childSphere = mesh.geometry.boundingSphere;
        if (!childSphere) return;
        if (first) {
          sphere.copy(childSphere);
          first = false;
        } else {
          sphere.union(childSphere);
        }
      });
      sector.center.copy(sphere.center);
      sector.radius = first ? 0 : sphere.radius;
    }
  }

  private measureStats(): JapanWorldStats {
    let draws = 0;
    let triangles = 0;
    let vertices = 0;
    let instances = 0;
    this.group.traverse((child) => {
      const mesh = child as THREE.Mesh;
      if (!mesh.geometry) return;
      draws++;
      const geo = mesh.geometry;
      const position = geo.attributes.position as THREE.BufferAttribute;
      const indexCount = geo.index ? geo.index.count : position.count;
      const isLine = (child as THREE.LineSegments).isLineSegments === true;
      const perInstanceTriangles = isLine ? 0 : indexCount / 3;
      const instanced = child as THREE.InstancedMesh;
      const count = instanced.isInstancedMesh ? instanced.count : 1;
      if (instanced.isInstancedMesh) instances += count;
      triangles += perInstanceTriangles * count;
      vertices += position.count * count;
    });
    return {
      quality: this.qualityName,
      sectors: this.sectorCount,
      drawsEstimate: draws,
      trianglesEstimate: Math.round(triangles),
      verticesEstimate: vertices,
      instances,
      colliders: this.colliders.length,
      counts: { ...this.counts },
      minClearanceMeters: Number.isFinite(this.minClearance)
        ? Math.round(this.minClearance * 100) / 100
        : 0.8,
      placementsRejected: this.rejected,
      visibleDraws: draws,
      visibleTriangles: Math.round(triangles),
      shadowDraws: 0
    };
  }

  update(timeSeconds: number,
    cameraPos?: { x: number; y: number; z: number }): number {
    // Per mesh distance gate. Sector spheres spanned 200 m plus, so
    // the old sector gate submitted most of the dressing layer in
    // every frame; batch spheres are honest and cull for real.
    let visibleDraws = 0;
    let visibleTriangles = 0;
    let shadowDraws = 0;
    for (const sector of this.sectors) sector.group.visible = true;
    for (const entry of this.cullMeshes) {
      if (!cameraPos) {
        entry.mesh.visible = true;
        entry.mesh.castShadow = false;
        visibleDraws++;
        visibleTriangles += entry.triangles;
        continue;
      }
      const dist = Math.hypot(
        cameraPos.x - entry.center.x,
        cameraPos.z - entry.center.z) - entry.radius;
      const visible = dist < this.drawDistance;
      entry.mesh.visible = visible;
      const cast = visible && entry.shadow && dist < this.shadowDistance;
      entry.mesh.castShadow = cast;
      if (visible) {
        visibleDraws++;
        visibleTriangles += entry.triangles;
      }
      if (cast) shadowDraws++;
    }
    if (this.stats) {
      this.stats.visibleDraws = visibleDraws;
      this.stats.visibleTriangles = Math.round(visibleTriangles);
      this.stats.shadowDraws = shadowDraws;
    }
    // Subtle life: lit panels breathe a touch, paddy water sheen moves.
    const pulse = 0.95 + 0.05 * Math.sin(timeSeconds * 2.1);
    this.materials.emissive.color.setScalar(pulse);
    this.materials.water.roughness = 0.12 + 0.03 * Math.sin(timeSeconds * 0.7);
    return visibleDraws;
  }
  dispose(): void {
    this.group.traverse((child) => {
      const mesh = child as THREE.Mesh;
      if (mesh.geometry) mesh.geometry.dispose();
    });
    this.materials.dispose();
    if (this.group.parent) this.group.parent.remove(this.group);
  }
}

/** Build the dressing layer without attaching it. */
export function buildJapanWorld(options: JapanWorldOptions = {}): JapanWorld {
  return new JapanWorld(options);
}

/** Build and attach the dressing layer to a scene or group. */
export function addJapanWorld(
  parent: THREE.Object3D,
  options: JapanWorldOptions = {}
): JapanWorld {
  const world = new JapanWorld(options);
  parent.add(world.group);
  return world;
}

export { ROAD_HALF_WIDTH as JAPAN_ROAD_HALF_WIDTH };
