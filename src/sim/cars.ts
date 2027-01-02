// Original fictional car roster for Arca Sport. Every name, badge, paint
// name, and figure here is invented for this game; the physics scales are
// arcade tuning derived from the headline stats, not measured data.
//
// Phase 6 roster: four authored multi-LOD GLB cars. The Kaze GT hero
// geometry comes from tools/kaze_model1.py through
// tools/integrate_kaze_model1.py; the frozen cars use
// tools/generate_car_glbs.py. See public/assets/jp-v1/cars/README.md. The old
// procedural Alpen RS and Vulcano V10 are replaced by the Mistral W16 and
// Toro V12; their ids survive as save migration aliases below.

export type CarId = "kaze-gt" | "sakura-rz" | "toro-v12" | "mistral-w16";

/** Legacy ids from pre-Phase-6 saves, mapped to their replacement cars. */
export const LEGACY_CAR_ID_ALIASES: Readonly<Record<string, CarId>> = {
  "alpen-rs": "mistral-w16",
  "vulcano-v10": "toro-v12"
};

export type EngineLayout = "V6TT" | "I6" | "V12" | "W16";

export interface PaintColor {
  name: string;
  hex: number;
}

export interface ExhaustNode {
  name: "Exhaust_L" | "Exhaust_R";
  /** Tip centre in GLB space: +X forward, +Y up, +Z right, origin on the
   * ground midway between the axles. Matches the GLB node translation. */
  position: [number, number, number];
}

export interface CarSpec {
  id: CarId;
  name: string;
  classLabel: string;
  engineLabel: string;
  engineLayout: EngineLayout;
  drivetrainLabel: string;
  tagline: string;
  powerHp: number;
  torqueNm: number;
  weightKg: number;
  topSpeedKmh: number;
  /** Menu ratings on a 0 to 10 scale. */
  handling: number;
  drift: number;
  stability: number;
  colors: PaintColor[];
  /** Authored GLB paths relative to the site root, LOD0 to LOD2. */
  modelLods: [string, string, string];
  exhaustNodes: [ExhaustNode, ExhaustNode];
  /** Body dimensions in metres, used by the renderer and the sim. */
  length: number;
  width: number;
  height: number;
  wheelbase: number;
  trackWidth: number;
  rideHeight: number;
  wheelRadius: number;
  /** Distance from the centre of gravity to each axle, in metres. */
  frontAxle: number;
  rearAxle: number;
  massKg: number;
  /** Yaw moment of inertia in kg m^2. */
  inertia: number;
  /** Static share of weight on the front axle, 0 to 1. */
  frontWeight: number;
  cylinders: number;
  turbo: boolean;
  redline: number;
  idleRpm: number;
  /** Road speed in m/s at the top of each forward gear, first to last. */
  gearSpeeds: number[];
  /** Torque factor sampled at 0, 20, 40, 60, 80, 90, and 100 percent of the rev range. */
  torqueCurve: number[];
  shiftSeconds: number;
  powerScale: number;
  brakeScale: number;
  gripScale: number;
  frontGripScale: number;
  rearGripScale: number;
  steerLockScale: number;
  steerRateScale: number;
  handbrakeScale: number;
  dragScale: number;
  /** Extra tyre load in m/s^2 at 50 m/s, growing with speed squared. */
  downforce: number;
  /** Share of drive torque sent to the front axle. Zero means rear drive only. */
  driveFrontShare: number;
  boostScale: number;
  boostDuration: number;
  boostCooldown: number;
  audioPitch: number;
  audioRoughness: number;
  /** Modified exhaust tune: flame length and brightness scale. */
  exhaustFlame: number;
  /** Pop and bang strength scale for sim events and audio. */
  exhaustBang: number;
  /** Crackle density on overrun, 0 to 1. */
  exhaustCrackle: number;
  /** Tire smoke density scale. Drift cars smoke harder. */
  smokeScale: number;
}

export const DEFAULT_CAR_ID: CarId = "kaze-gt";

/**
 * Hero focus: the Kaze GT is the single selectable car while its hero
 * build is proven. The other three specs, records, and GLBs stay in
 * the project frozen; they are not selectable and their assets are
 * never loaded. A save that selected a frozen car migrates to the
 * Kaze and keeps its records under the old id.
 */
export const HERO_CAR_ID: CarId = "kaze-gt";
export const FROZEN_CAR_IDS: ReadonlySet<CarId> = new Set([
  "sakura-rz", "toro-v12", "mistral-w16"
]);

export function isFrozenCarId(value: string | null | undefined): boolean {
  return value !== null && value !== undefined &&
    FROZEN_CAR_IDS.has(value as CarId);
}

export const CAR_SPECS: CarSpec[] = [
  {
    id: "kaze-gt",
    name: "Kaze GT",
    classLabel: "AWD twin-turbo GT coupe",
    engineLabel: "3.8L twin-turbo V6",
    engineLayout: "V6TT",
    drivetrainLabel: "Rear-biased AWD",
    tagline: "Heavy, planted, and hard to unsettle. The all-weather hammer.",
    powerHp: 565,
    torqueNm: 620,
    weightKg: 1765,
    topSpeedKmh: 315,
    handling: 8.6,
    drift: 6.8,
    stability: 0.92,
    // Paint values are presentation only. The deep options were
    // lifted after playtest screenshots read Crimson Gale as muddy
    // brown and Indigo Squall as near black on the shade side; the
    // hues stay, the lightness now survives the scene grade.
    colors: [
      { name: "Gale Silver", hex: 0xb4bcc4 },
      { name: "Indigo Squall", hex: 0x1d4f9c },
      { name: "Crimson Gale", hex: 0x8f1622 },
      { name: "Arca Pearl", hex: 0xf2f0ea },
      { name: "Storm Graphite", hex: 0x474c54 },
      { name: "Solar Amber", hex: 0xe09526 },
      { name: "Deep Current", hex: 0x17636b }
    ],
    modelLods: [
      "assets/jp-v1/models/kaze-gt-lod0.glb",
      "assets/jp-v1/models/kaze-gt-lod1.glb",
      "assets/jp-v1/models/kaze-gt-lod2.glb"
    ],
    exhaustNodes: [
      { name: "Exhaust_L", position: [-2.414, 0.245, -0.545] },
      { name: "Exhaust_R", position: [-2.414, 0.245, 0.545] }
    ],
    // Body package only. Mirrors, splitter, exhaust tips, wing
    // endplates, and the antenna fin extend the overall bounds to
    // about 4.7216 x 1.8575 x 1.380 m in the GLB extras.
    length: 4.60,
    width: 1.785,
    height: 1.36,
    wheelbase: 2.665,
    trackWidth: 1.485,
    rideHeight: 0.11,
    wheelRadius: 0.3265,
    frontAxle: 1.2225,
    rearAxle: 1.4425,
    massKg: 1765,
    inertia: 2680,
    frontWeight: 0.54,
    cylinders: 6,
    turbo: true,
    redline: 7200,
    idleRpm: 950,
    gearSpeeds: [16, 25, 36, 49, 65, 87.5],
    torqueCurve: [0.52, 0.86, 1.0, 1.0, 0.96, 0.9, 0.82],
    shiftSeconds: 0.14,
    powerScale: 1.0,
    brakeScale: 1.02,
    gripScale: 1.06,
    frontGripScale: 1.05,
    rearGripScale: 1.02,
    steerLockScale: 0.96,
    steerRateScale: 0.95,
    handbrakeScale: 1.05,
    dragScale: 0.97,
    downforce: 1.8,
    driveFrontShare: 0.38,
    boostScale: 1.0,
    boostDuration: 2.2,
    boostCooldown: 5.0,
    audioPitch: 0.92,
    audioRoughness: 0.55,
    exhaustFlame: 1.0, exhaustBang: 0.9, exhaustCrackle: 0.72, smokeScale: 0.95
  },
  {
    id: "sakura-rz",
    name: "Sakura RZ",
    classLabel: "FR turbo drift coupe",
    engineLabel: "3.0L turbo inline-six",
    engineLayout: "I6",
    drivetrainLabel: "Front-engine rear-wheel drive",
    tagline: "Long hood, loose tail, big lock. Built to live sideways.",
    powerHp: 400,
    torqueNm: 475,
    weightKg: 1420,
    topSpeedKmh: 284,
    handling: 8.0,
    drift: 9.5,
    stability: 0.62,
    colors: [
      { name: "Petal Pink", hex: 0xe8a7bf },
      { name: "Blossom Pearl", hex: 0xf4f1ec },
      { name: "Night Garden", hex: 0x17181c },
      { name: "Sunset Petal", hex: 0xd95d1e },
      { name: "Pond Blue", hex: 0x1d4e89 },
      { name: "Matcha Shade", hex: 0x6b7f3e },
      { name: "Plum Wine", hex: 0x5e2233 }
    ],
    modelLods: [
      "assets/jp-v1/cars/sakura-rz-lod0.glb",
      "assets/jp-v1/cars/sakura-rz-lod1.glb",
      "assets/jp-v1/cars/sakura-rz-lod2.glb"
    ],
    exhaustNodes: [
      { name: "Exhaust_L", position: [-2.3, 0.32, -0.48] },
      { name: "Exhaust_R", position: [-2.3, 0.32, 0.48] }
    ],
    length: 4.62,
    width: 1.86,
    height: 1.22,
    wheelbase: 2.85,
    trackWidth: 1.57,
    rideHeight: 0.12,
    wheelRadius: 0.335,
    frontAxle: 1.34,
    rearAxle: 1.51,
    massKg: 1420,
    inertia: 2310,
    frontWeight: 0.53,
    cylinders: 6,
    turbo: true,
    redline: 7200,
    idleRpm: 950,
    gearSpeeds: [14, 22, 32, 44, 59, 79],
    torqueCurve: [0.46, 0.78, 0.98, 1.0, 0.94, 0.87, 0.78],
    shiftSeconds: 0.16,
    powerScale: 0.9,
    brakeScale: 0.94,
    gripScale: 0.96,
    frontGripScale: 1.0,
    rearGripScale: 0.9,
    steerLockScale: 1.12,
    steerRateScale: 1.1,
    handbrakeScale: 1.18,
    dragScale: 1.0,
    downforce: 1.2,
    driveFrontShare: 0,
    boostScale: 1.05,
    boostDuration: 2.4,
    boostCooldown: 4.5,
    audioPitch: 1.08,
    audioRoughness: 0.8,
    exhaustFlame: 1.12, exhaustBang: 1.08, exhaustCrackle: 0.95, smokeScale: 1.28
  },
  {
    id: "toro-v12",
    name: "Toro V12",
    classLabel: "Mid-engine V12 wedge",
    engineLabel: "6.5L naturally aspirated V12",
    engineLayout: "V12",
    drivetrainLabel: "Mid-engine rear-wheel drive",
    tagline: "A low wedge with twelve cylinders behind the seats. Sharp, loud, unforgiving.",
    powerHp: 780,
    torqueNm: 720,
    weightKg: 1480,
    topSpeedKmh: 352,
    handling: 9.1,
    drift: 6.1,
    stability: 0.58,
    colors: [
      { name: "Ember Orange", hex: 0xe85d04 },
      { name: "Charcoal Hide", hex: 0x101114 },
      { name: "Sulfur Bloom", hex: 0xf2c200 },
      { name: "Ashen Grey", hex: 0x8a8d91 },
      { name: "Magma Wine", hex: 0xa41623 },
      { name: "Venom Fern", hex: 0x5f8f3e },
      { name: "Cobalt Charge", hex: 0x1b3a8f }
    ],
    modelLods: [
      "assets/jp-v1/cars/toro-v12-lod0.glb",
      "assets/jp-v1/cars/toro-v12-lod1.glb",
      "assets/jp-v1/cars/toro-v12-lod2.glb"
    ],
    exhaustNodes: [
      { name: "Exhaust_L", position: [-2.35, 0.44, -0.19] },
      { name: "Exhaust_R", position: [-2.35, 0.44, 0.19] }
    ],
    length: 4.72,
    width: 2.02,
    height: 1.20,
    wheelbase: 2.75,
    trackWidth: 1.7,
    rideHeight: 0.09,
    wheelRadius: 0.355,
    frontAxle: 1.58,
    rearAxle: 1.17,
    massKg: 1480,
    inertia: 2180,
    frontWeight: 0.42,
    cylinders: 12,
    turbo: false,
    redline: 8700,
    idleRpm: 1050,
    gearSpeeds: [19, 30, 43, 58, 76, 98],
    torqueCurve: [0.42, 0.60, 0.76, 0.89, 1.0, 1.0, 0.94],
    shiftSeconds: 0.09,
    powerScale: 1.34,
    brakeScale: 1.22,
    gripScale: 1.1,
    frontGripScale: 1.04,
    rearGripScale: 1.04,
    steerLockScale: 0.97,
    steerRateScale: 1.06,
    handbrakeScale: 1.08,
    dragScale: 0.9,
    downforce: 3.8,
    driveFrontShare: 0,
    boostScale: 0.88,
    boostDuration: 1.8,
    boostCooldown: 5.5,
    audioPitch: 1.28,
    audioRoughness: 0.95,
    exhaustFlame: 1.6, exhaustBang: 1.32, exhaustCrackle: 0.9, smokeScale: 1.08
  },
  {
    id: "mistral-w16",
    name: "Mistral W16",
    classLabel: "AWD quad-turbo hyper GT",
    engineLabel: "8.0L quad-turbo W16",
    engineLayout: "W16",
    drivetrainLabel: "All-wheel drive",
    tagline: "Sixteen cylinders, four turbos, one long straight. Heavy artillery for the coast road.",
    powerHp: 1180,
    torqueNm: 1350,
    weightKg: 1980,
    topSpeedKmh: 402,
    handling: 8.4,
    drift: 5.2,
    stability: 0.95,
    colors: [
      { name: "Mistral Blue", hex: 0x1d4e89 },
      { name: "Mistral Silver", hex: 0xb8bcc2 },
      { name: "Night Mist", hex: 0x14161c },
      { name: "Mistral Ivory", hex: 0xece7db },
      { name: "Cyclone Teal", hex: 0x0f5e63 },
      { name: "Ember Mist", hex: 0x9c2b1e },
      { name: "Violet Front", hex: 0x3d2a5e }
    ],
    modelLods: [
      "assets/jp-v1/cars/mistral-w16-lod0.glb",
      "assets/jp-v1/cars/mistral-w16-lod1.glb",
      "assets/jp-v1/cars/mistral-w16-lod2.glb"
    ],
    exhaustNodes: [
      { name: "Exhaust_L", position: [-2.41, 0.4, -0.31] },
      { name: "Exhaust_R", position: [-2.41, 0.4, 0.31] }
    ],
    length: 4.85,
    width: 2.05,
    height: 1.28,
    wheelbase: 2.85,
    trackWidth: 1.72,
    rideHeight: 0.1,
    wheelRadius: 0.36,
    frontAxle: 1.42,
    rearAxle: 1.43,
    massKg: 1980,
    inertia: 3600,
    frontWeight: 0.50,
    cylinders: 16,
    turbo: true,
    redline: 6800,
    idleRpm: 850,
    gearSpeeds: [17, 26, 37, 50, 66, 86, 112],
    torqueCurve: [0.58, 0.90, 1.0, 1.0, 0.98, 0.94, 0.88],
    shiftSeconds: 0.12,
    powerScale: 1.58,
    brakeScale: 1.28,
    gripScale: 1.05,
    frontGripScale: 1.0,
    rearGripScale: 1.06,
    steerLockScale: 0.82,
    steerRateScale: 1.02,
    handbrakeScale: 1.0,
    dragScale: 0.86,
    downforce: 3.4,
    driveFrontShare: 0.35,
    boostScale: 1.1,
    boostDuration: 2.6,
    boostCooldown: 6.0,
    audioPitch: 0.68,
    audioRoughness: 0.9,
    exhaustFlame: 1.45, exhaustBang: 1.4, exhaustCrackle: 0.8, smokeScale: 1.15
  }
];

const SPEC_BY_ID = new Map<string, CarSpec>(CAR_SPECS.map((spec) => [spec.id, spec]));

/** Cars the garage may select right now: the hero only. */
export const AVAILABLE_CAR_SPECS: CarSpec[] = CAR_SPECS.filter(
  (spec) => !FROZEN_CAR_IDS.has(spec.id));

/**
 * Migrate a saved or menu car id to a current roster id. Legacy ids map to
 * their Phase 6 replacements; unknown or missing ids fall back to the
 * default car so old saves never crash the sim.
 */
export function migrateCarId(value: string | null | undefined): CarId {
  if (value === HERO_CAR_ID) return HERO_CAR_ID;
  // Frozen and legacy selections migrate to the hero car. Their
  // records stay stored under the old ids and return with the cars.
  return DEFAULT_CAR_ID;
}

/**
 * Resolve a car spec from an id, a spec object, or nothing. Legacy ids
 * resolve through the migration aliases; unknown or missing ids fall back
 * to the default car.
 */
export function getCarSpec(idOrSpec?: string | CarSpec | null): CarSpec {
  if (idOrSpec && typeof idOrSpec === "object") {
    // A spec object is trusted as given, so tuned copies take effect. A
    // legacy id on the object still migrates to the replacement spec base
    // only when the object carries no tuning of its own; here the object
    // is authoritative, so it is returned unchanged.
    return idOrSpec;
  }
  // Spec resolution stays exact for the sim, audio, and tests: a
  // frozen car spec still resolves. Selection migration to the hero
  // happens only at the garage boundary through migrateCarId.
  if (idOrSpec && SPEC_BY_ID.has(idOrSpec)) {
    return SPEC_BY_ID.get(idOrSpec) as CarSpec;
  }
  if (idOrSpec && idOrSpec in LEGACY_CAR_ID_ALIASES) {
    return SPEC_BY_ID.get(LEGACY_CAR_ID_ALIASES[idOrSpec]) as CarSpec;
  }
  return SPEC_BY_ID.get(DEFAULT_CAR_ID) as CarSpec;
}

/** True only for current roster ids, not legacy aliases. */
export function isCarId(value: string | null | undefined): value is CarId {
  return value !== null && value !== undefined && SPEC_BY_ID.has(value);
}

export function isLegacyCarId(value: string | null | undefined): boolean {
  return value !== null && value !== undefined && value in LEGACY_CAR_ID_ALIASES;
}
