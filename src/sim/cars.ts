// Original fictional car roster for Arca Sport. Every name, badge, and
// figure here is invented for this game; the physics scales are arcade
// tuning derived from the headline stats, not measured data.

export type CarId = "kaze-gt" | "alpen-rs" | "sakura-rz" | "vulcano-v10";

export interface PaintColor {
  name: string;
  hex: number;
}

export interface CarSpec {
  id: CarId;
  name: string;
  classLabel: string;
  engineLabel: string;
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
  /** Body dimensions in metres, used by the renderer and the sim. */
  length: number;
  width: number;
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

export const CAR_SPECS: CarSpec[] = [
  {
    id: "kaze-gt",
    name: "Kaze GT",
    classLabel: "Japanese AWD twin turbo GT coupe",
    engineLabel: "3.8L twin-turbo V6",
    drivetrainLabel: "Rear-biased AWD",
    tagline: "Heavy, planted, and hard to unsettle. The all-weather hammer.",
    powerHp: 565,
    torqueNm: 620,
    weightKg: 1765,
    topSpeedKmh: 315,
    handling: 8.6,
    drift: 6.8,
    stability: 0.92,
    colors: [
      { name: "Storm Silver", hex: 0x9aa1a8 },
      { name: "Midnight Indigo", hex: 0x232a4a },
      { name: "Crimson Gale", hex: 0x4d0d14 },
      { name: "Pearl White", hex: 0xf2f0ea },
      { name: "Graphite", hex: 0x3a3d42 },
      { name: "Solar Amber", hex: 0xd98a1f },
      { name: "Deep Teal", hex: 0x14555a }
    ],
    length: 4.71,
    width: 1.9,
    wheelbase: 2.78,
    trackWidth: 1.6,
    rideHeight: 0.115,
    wheelRadius: 0.345,
    frontAxle: 1.28,
    rearAxle: 1.5,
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
    rearGripScale: 1.08,
    steerLockScale: 0.96,
    steerRateScale: 0.95,
    handbrakeScale: 0.9,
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
    id: "alpen-rs",
    name: "Alpen RS",
    classLabel: "German RWD performance coupe",
    engineLabel: "3.0L twin-turbo inline-six",
    drivetrainLabel: "Rear-wheel drive",
    tagline: "Balanced and sharp. Points where you look, slides when asked.",
    powerHp: 510,
    torqueNm: 650,
    weightKg: 1580,
    topSpeedKmh: 306,
    handling: 9.2,
    drift: 7.4,
    stability: 0.8,
    colors: [
      { name: "Alpine White", hex: 0xeceff2 },
      { name: "Glacier Blue", hex: 0x2e5f8a },
      { name: "Signal Yellow", hex: 0xe8b400 },
      { name: "Basalt Grey", hex: 0x555a60 },
      { name: "Racing Green", hex: 0x14532d },
      { name: "Ember Red", hex: 0xb3231b },
      { name: "Violet Dusk", hex: 0x4b2e63 }
    ],
    length: 4.65,
    width: 1.88,
    wheelbase: 2.75,
    trackWidth: 1.59,
    rideHeight: 0.11,
    wheelRadius: 0.34,
    frontAxle: 1.35,
    rearAxle: 1.4,
    massKg: 1580,
    inertia: 2240,
    frontWeight: 0.51,
    cylinders: 6,
    turbo: true,
    redline: 7600,
    idleRpm: 900,
    gearSpeeds: [15, 24, 35, 48, 64, 85],
    torqueCurve: [0.5, 0.84, 1.0, 1.0, 0.97, 0.92, 0.85],
    shiftSeconds: 0.11,
    powerScale: 1.02,
    brakeScale: 1.05,
    gripScale: 1.04,
    frontGripScale: 1.06,
    rearGripScale: 1.02,
    steerLockScale: 1.05,
    steerRateScale: 1.08,
    handbrakeScale: 1.0,
    dragScale: 1.03,
    downforce: 2.2,
    driveFrontShare: 0,
    boostScale: 0.95,
    boostDuration: 2.0,
    boostCooldown: 4.8,
    audioPitch: 1.0,
    audioRoughness: 0.7,
    exhaustFlame: 0.88, exhaustBang: 0.95, exhaustCrackle: 0.82, smokeScale: 1.0
  },
  {
    id: "sakura-rz",
    name: "Sakura RZ",
    classLabel: "Japanese FR turbo drift coupe",
    engineLabel: "3.0L turbo inline-six",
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
      { name: "Sakura Pink", hex: 0xe8a7bf },
      { name: "Pearl White", hex: 0xf4f1ec },
      { name: "Midnight Black", hex: 0x17181c },
      { name: "Sunset Orange", hex: 0xd95d1e },
      { name: "Ocean Blue", hex: 0x1d4e89 },
      { name: "Matcha Green", hex: 0x6b7f3e },
      { name: "Plum Wine", hex: 0x5e2233 }
    ],
    length: 4.62,
    width: 1.86,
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
    id: "vulcano-v10",
    name: "Vulcano V10",
    classLabel: "Italian mid engine V10 wedge",
    engineLabel: "5.2L naturally aspirated V10",
    drivetrainLabel: "Mid-engine rear-wheel drive",
    tagline: "A wedge with a volcano behind the seats. Fastest here, least forgiving.",
    powerHp: 640,
    torqueNm: 600,
    weightKg: 1425,
    topSpeedKmh: 340,
    handling: 9.0,
    drift: 5.9,
    stability: 0.55,
    colors: [
      { name: "Lava Orange", hex: 0xe85d04 },
      { name: "Volcanic Black", hex: 0x101114 },
      { name: "Sulfur Yellow", hex: 0xf2c200 },
      { name: "Ash Grey", hex: 0x8a8d91 },
      { name: "Magma Red", hex: 0xa41623 },
      { name: "Acid Green", hex: 0x7fb069 },
      { name: "Cobalt Blue", hex: 0x1b3a8f }
    ],
    length: 4.55,
    width: 1.98,
    wheelbase: 2.7,
    trackWidth: 1.68,
    rideHeight: 0.095,
    wheelRadius: 0.35,
    frontAxle: 1.57,
    rearAxle: 1.13,
    massKg: 1425,
    inertia: 2020,
    frontWeight: 0.42,
    cylinders: 10,
    turbo: false,
    redline: 8500,
    idleRpm: 1100,
    gearSpeeds: [18, 28, 40, 54, 71, 94.5],
    torqueCurve: [0.44, 0.62, 0.78, 0.9, 1.0, 1.0, 0.95],
    shiftSeconds: 0.1,
    powerScale: 1.22,
    brakeScale: 1.18,
    gripScale: 1.08,
    frontGripScale: 1.02,
    rearGripScale: 1.1,
    steerLockScale: 0.98,
    steerRateScale: 1.05,
    handbrakeScale: 0.92,
    dragScale: 0.92,
    downforce: 3.4,
    driveFrontShare: 0,
    boostScale: 0.9,
    boostDuration: 1.8,
    boostCooldown: 5.5,
    audioPitch: 1.22,
    audioRoughness: 1.0,
    exhaustFlame: 1.3, exhaustBang: 1.28, exhaustCrackle: 0.88, smokeScale: 1.05
  }
];

const SPEC_BY_ID = new Map<string, CarSpec>(CAR_SPECS.map((spec) => [spec.id, spec]));

/**
 * Resolve a car spec from an id, a spec object, or nothing. Unknown or
 * missing ids fall back to the default car so old saves and menu state
 * never crash the sim.
 */
export function getCarSpec(idOrSpec?: string | CarSpec | null): CarSpec {
  if (idOrSpec && typeof idOrSpec === "object") {
    // A spec object is trusted as given, so tuned copies take effect.
    return idOrSpec;
  }
  return (idOrSpec ? SPEC_BY_ID.get(idOrSpec) : undefined) ?? SPEC_BY_ID.get(DEFAULT_CAR_ID) as CarSpec;
}

export function isCarId(value: string | null | undefined): value is CarId {
  return value !== null && value !== undefined && SPEC_BY_ID.has(value);
}
