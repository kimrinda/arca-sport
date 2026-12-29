import { getCarSpec, type CarId, type CarSpec } from "./cars.js";
import {
  queryTrack,
  sampleAtDistance,
  startPose,
  surfaceAtFraction,
  TRACK_LENGTH,
  type SurfaceKind
} from "./track.js";
import { createCollisionResult, setCarCapsuleBody, type CarCapsuleBody } from "./collision.js";
import { ensureGuardrailColliders, worldCollision } from "./worldColliders.js";

export type { CarId, CarSpec } from "./cars.js";

const collisionBody: CarCapsuleBody = { x: 0, z: 0, vx: 0, vz: 0, yaw: 0, halfWheelbase: 1.35, radius: 0.9 };
const collisionResult = createCollisionResult();

export interface CarInput {
  steer: number;
  throttle: number;
  brake: number;
  handbrake: boolean;
  nitro: boolean;
  /** Alias for nitro; either flag triggers the boost. */
  boost?: boolean;
}

export interface CarState {
  carId: CarId;
  x: number;
  y: number;
  z: number;
  yaw: number;
  vx: number;
  vz: number;
  yawRate: number;
  steerAngle: number;
  /** Rack velocity in rad/s. The rack is a trapezoidal profile, so this
   * ramps and brakes into the target instead of stepping on and off. */
  steerVelocity: number;
  /** Shaped steering demand -1 to 1 after the sim input curve, before
   * the rack. HUD and audio should read this, not the raw device input. */
  steerDemand: number;
  forwardSpeed: number;
  sideSpeed: number;
  slipAngle: number;
  rearSlipAngle: number;
  skid: number;
  /** Fast feedback copy of skid for marks, smoke, spray, and tire audio.
   * Physics skid releases slowly so grip returns gently; feedback must
   * stop when the car straightens, so it attacks and releases faster. */
  feedbackSkid: number;
  gear: number;
  rpm: number;
  nitroTime: number;
  nitroCooldown: number;
  nitroActive: boolean;
  /** Boost fields mirror the nitro fields above; both names stay in sync. */
  boostTime: number;
  boostCooldown: number;
  boostActive: boolean;
  /** Seconds left of the current gear change; thrust is cut while it runs. */
  shiftTimer: number;
  /** Smoothed gas pedal 0 to 1 as the sim actually applies it. Audio load
   * and HUD should read this, not the raw binary keyboard input. */
  throttlePedal: number;
  /** Smoothed brake pedal 0 to 1 as the sim actually applies it. */
  brakePedal: number;
  /** Engine load 0 to 1 for audio: pedal through the torque band, dipped
   * hard during a shift, lifted by boost. */
  engineLoad: number;
  /** Thrust multiplier right now from the shift cut, 1 outside a shift. */
  shiftCutFactor: number;
  /** Direction of the current or last shift: 1 up, -1 down, 0 none yet. */
  shiftDirection: number;
  /** Share of foot brake force at the front axle right now. */
  brakeBias: number;
  /** 0 to 1 lift-off state: rear axle unloaded after a sudden lift. */
  liftOff: number;
  /** 0 to 1 boost ramp level, eases in and out instead of stepping. */
  boostLevel: number;
  /** 0 to 1 exhaust pop flare on lift-off and downshift, for audio and VFX. */
  exhaustPop: number;
  /** Stored unburnt fuel and exhaust heat, built under load and spent
   *  as pops, bangs, and flames on lift, shift, and limiter events. */
  exhaustEnergy: number;
  /** 0 to 1 visible flame intensity right now. */
  exhaustFlame: number;
  /** 0 to 1 bang event pulse, decays faster than the flame. */
  exhaustBang: number;
  /** Seconds until the next crackle or limiter pop may fire. */
  exhaustCooldown: number;
  /** Count of bang events since creation, for tests and metrics. */
  exhaustBangCount: number;
  /** True while bouncing on the rev limiter under power. Exhaust
   *  VFX and audio read this for alternating limiter pops. */
  atLimiter: boolean;
  /** 0 to 1 driven wheel slip under power, for audio, smoke, and HUD. */
  wheelSlip: number;
  /** Share of drive torque at the front axle right now, 0 on rear-drive cars. */
  frontDriveShare: number;
  /** Fastest forward speed reached since creation, in km/h. */
  topSpeedKmh: number;
  station: number;
  stationIndex: number;
  lateral: number;
  surface: SurfaceKind;
  contact: boolean;
  contactSpeed: number;
  odometer: number;
  wheelSpin: number;
  loadTransfer: number;
  /** Road plane pitch in radians. Positive is nose up on a climb,
   * negative is nose down on a descent. Fitted from four wheel
   * contact heights, not from load transfer theatre. */
  groundPitch: number;
  /** Road plane roll in radians for the render group. Positive
   * rotation.x drops the right side, so a higher right shoulder
   * gives a negative value. */
  groundRoll: number;
  /** Ground height under each tyre, front left, front right,
   * rear left, rear right. */
  wheelGround: [number, number, number, number];
  handbrakeLock: number;
  /** Brake disc heat per wheel, front left, front right, rear left,
   * rear right. 0 cold, 1 glowing and smoking. Built by braking
   * energy, cooled by airflow, so sustained downhill braking cooks
   * the fronts first and a stopped hot car keeps smoking. */
  brakeHeat: [number, number, number, number];
  reverseTimer: number;
  prevNitro: boolean;
  suspension: [number, number, number, number];
}

export const SIM_STEP = 1 / 120;
const GRAVITY = 9.81;

const SURFACE = {
  asphalt: { mu: 1.66, drag: 0.16, stiffness: 13.5 },
  concrete: { mu: 1.56, drag: 0.18, stiffness: 12.8 },
  gravel: { mu: 1.34, drag: 0.52, stiffness: 10.2 },
  dirt: { mu: 1.2, drag: 0.68, stiffness: 9.4 },
  grass: { mu: 0.82, drag: 1.7, stiffness: 7.6 }
} as const;

const clamp = (value: number, min: number, max: number) => Math.max(min, Math.min(max, value));
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
/** Smooth 0 to 1 ramp between two edges, for gates that must not step. */
const smoothstep = (edge0: number, edge1: number, value: number) => {
  const t = clamp((value - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
};

function resolveSpec(specOrId?: CarSpec | CarId | string | null): CarSpec {
  return getCarSpec(specOrId as CarSpec | string | null | undefined);
}

function syncBoost(state: CarState): void {
  state.boostTime = state.nitroTime;
  state.boostCooldown = state.nitroCooldown;
  state.boostActive = state.nitroActive;
}

export function createCarState(specOrId?: CarSpec | CarId | string): CarState {
  const spec = resolveSpec(specOrId);
  const pose = startPose();
  return {
    carId: spec.id,
    x: pose.x,
    y: pose.y,
    z: pose.z,
    yaw: pose.yaw,
    vx: 0,
    vz: 0,
    yawRate: 0,
    steerAngle: 0,
    steerVelocity: 0,
    steerDemand: 0,
    forwardSpeed: 0,
    sideSpeed: 0,
    slipAngle: 0,
    rearSlipAngle: 0,
    skid: 0,
    feedbackSkid: 0,
    gear: 1,
    rpm: spec.idleRpm,
    nitroTime: 0,
    nitroCooldown: 0,
    nitroActive: false,
    boostTime: 0,
    boostCooldown: 0,
    boostActive: false,
    shiftTimer: 0,
    throttlePedal: 0,
    brakePedal: 0,
    engineLoad: 0,
    shiftCutFactor: 1,
    shiftDirection: 0,
    brakeBias: 0.62,
    liftOff: 0,
    boostLevel: 0,
    exhaustPop: 0,
    exhaustEnergy: 0,
    exhaustFlame: 0,
    exhaustBang: 0,
    exhaustCooldown: 0,
    exhaustBangCount: 0,
    atLimiter: false,
    wheelSlip: 0,
    frontDriveShare: spec.driveFrontShare,
    topSpeedKmh: 0,
    station: pose.station,
    stationIndex: pose.index,
    lateral: 0,
    surface: "asphalt",
    contact: false,
    contactSpeed: 0,
    odometer: 0,
    wheelSpin: 0,
    loadTransfer: 0,
    groundPitch: 0,
    groundRoll: 0,
    wheelGround: [pose.y, pose.y, pose.y, pose.y],
    handbrakeLock: 0,
    brakeHeat: [0, 0, 0, 0],
    reverseTimer: 0,
    prevNitro: false,
    suspension: [0, 0, 0, 0]
  };
}

export function cloneCarState(state: CarState): CarState {
  return {
    ...state,
    suspension: [...state.suspension] as CarState["suspension"],
    wheelGround: [...state.wheelGround] as CarState["wheelGround"],
    brakeHeat: [...(state.brakeHeat ?? [0, 0, 0, 0])] as CarState["brakeHeat"]
  };
}

export { cloneCarState as cloneCar };

export interface GroundPose {
  y: number;
  pitch: number;
  roll: number;
  wheelGround: [number, number, number, number];
  residual: [number, number, number, number];
}

function angleWrap(angle: number): number {
  let wrapped = angle;
  while (wrapped > Math.PI) wrapped -= Math.PI * 2;
  while (wrapped < -Math.PI) wrapped += Math.PI * 2;
  return wrapped;
}

/** Lateral half extent of the oriented body rectangle against the
 * track normal. Aligned this is half the car width. Sideways in a
 * drift it is half the car length. Corridor collision must clamp
 * this extent, not the centre point, or the body corners drive
 * metres into the cliff toe and berm while the centre stays legal. */
export function bodyLateralExtent(
  spec: CarSpec,
  yaw: number,
  trackHeading: number
): number {
  const relative = angleWrap(yaw - trackHeading);
  return Math.abs(Math.sin(relative)) * spec.length * 0.5 +
    Math.abs(Math.cos(relative)) * spec.width * 0.5;
}

/** Fit the road plane under the four tyre contact patches. Each
 * wheel queries the spline at its own world position, so grade,
 * banking, hairpin curvature, and a sideways drift pose all land
 * in the same plane. The render group pitches and rolls with this
 * plane. Dynamic load pitch stays a small chassis offset on top.
 * Writes into out in place: the sim step reuses one scratch pose
 * at 120 Hz instead of allocating tuples and arrays per step. */
function computeGroundPose(
  x: number,
  z: number,
  yaw: number,
  spec: CarSpec,
  hintIndex: number,
  out: GroundPose
): GroundPose {
  const fx = Math.cos(yaw);
  const fz = Math.sin(yaw);
  const rx = -fz;
  const rz = fx;
  const halfTrack = spec.trackWidth * 0.5;
  const g = out.wheelGround;
  g[0] = queryTrack(
    x + fx * spec.frontAxle - rx * halfTrack,
    z + fz * spec.frontAxle - rz * halfTrack, hintIndex).height;
  g[1] = queryTrack(
    x + fx * spec.frontAxle + rx * halfTrack,
    z + fz * spec.frontAxle + rz * halfTrack, hintIndex).height;
  g[2] = queryTrack(
    x - fx * spec.rearAxle - rx * halfTrack,
    z - fz * spec.rearAxle - rz * halfTrack, hintIndex).height;
  g[3] = queryTrack(
    x - fx * spec.rearAxle + rx * halfTrack,
    z - fz * spec.rearAxle + rz * halfTrack, hintIndex).height;
  const front = (g[0] + g[1]) * 0.5;
  const rear = (g[2] + g[3]) * 0.5;
  const left = (g[0] + g[2]) * 0.5;
  const right = (g[1] + g[3]) * 0.5;
  const wheelbase = spec.frontAxle + spec.rearAxle;
  // Plane height at the centre of gravity, weighted by axle
  // position so the fitted plane passes through both axle heights.
  const y = rear + (front - rear) * (spec.rearAxle / wheelbase);
  const pitchSlope = (front - rear) / wheelbase;
  const rollSlope = (right - left) / spec.trackWidth;
  const r = out.residual;
  r[0] = g[0] - (y + pitchSlope * spec.frontAxle - rollSlope * halfTrack);
  r[1] = g[1] - (y + pitchSlope * spec.frontAxle + rollSlope * halfTrack);
  r[2] = g[2] - (y - pitchSlope * spec.rearAxle - rollSlope * halfTrack);
  r[3] = g[3] - (y - pitchSlope * spec.rearAxle + rollSlope * halfTrack);
  out.y = y;
  out.pitch = Math.atan(pitchSlope);
  out.roll = -Math.atan(rollSlope);
  return out;
}

export function sampleGroundPose(
  x: number,
  z: number,
  yaw: number,
  specOrId?: CarSpec | CarId | string,
  hintIndex = -1
): GroundPose {
  return computeGroundPose(x, z, yaw, resolveSpec(specOrId), hintIndex, {
    y: 0, pitch: 0, roll: 0,
    wheelGround: [0, 0, 0, 0],
    residual: [0, 0, 0, 0]
  });
}

const groundScratch: GroundPose = {
  y: 0, pitch: 0, roll: 0,
  wheelGround: [0, 0, 0, 0],
  residual: [0, 0, 0, 0]
};

function applyGroundPose(state: CarState, spec: CarSpec): GroundPose {
  const pose = computeGroundPose(
    state.x, state.z, state.yaw, spec, state.stationIndex, groundScratch);
  state.y = pose.y;
  state.groundPitch = pose.pitch;
  state.groundRoll = pose.roll;
  if (!state.wheelGround) state.wheelGround = [0, 0, 0, 0];
  for (let i = 0; i < 4; i++) state.wheelGround[i] = pose.wheelGround[i];
  return pose;
}

/** Reset an existing state object to the start line, optionally switching car. */
export function resetCarState(state: CarState, specOrId?: CarSpec | CarId | string): CarState {
  const fresh = createCarState(specOrId ?? state.carId);
  Object.assign(state, fresh);
  return state;
}

export function resetCarToStation(
  state: CarState,
  station: number,
  specOrId?: CarSpec | CarId | string
): void {
  const spec = specOrId !== undefined ? resolveSpec(specOrId) : resolveSpec(state.carId);
  state.carId = spec.id;
  const sample = sampleAtDistance(station);
  state.x = sample.x;
  state.z = sample.z;
  state.y = sample.y + 0.04;
  state.yaw = sample.heading;
  state.vx = 0;
  state.vz = 0;
  state.yawRate = 0;
  state.steerAngle = 0;
  state.steerVelocity = 0;
  state.steerDemand = 0;
  state.forwardSpeed = 0;
  state.sideSpeed = 0;
  state.slipAngle = 0;
  state.rearSlipAngle = 0;
  state.skid = 0;
  state.feedbackSkid = 0;
  state.gear = 1;
  state.rpm = spec.idleRpm;
  state.shiftTimer = 0;
  state.throttlePedal = 0;
  state.brakePedal = 0;
  state.engineLoad = 0;
  state.shiftCutFactor = 1;
  state.shiftDirection = 0;
  state.brakeBias = 0.62;
  state.liftOff = 0;
  state.boostLevel = 0;
  state.exhaustPop = 0;
  state.exhaustEnergy = 0;
  state.exhaustFlame = 0;
  state.exhaustBang = 0;
  state.exhaustCooldown = 0;
  state.atLimiter = false;
  state.wheelSlip = 0;
  state.frontDriveShare = spec.driveFrontShare;
  state.handbrakeLock = 0;
  state.brakeHeat = [0, 0, 0, 0];
  state.reverseTimer = 0;
  const query = queryTrack(state.x, state.z, -1);
  state.station = query.station;
  state.stationIndex = query.index;
  state.lateral = query.lateral;
  state.surface = query.surface;
  state.contact = false;
  state.contactSpeed = 0;
  applyGroundPose(state, spec);
  state.nitroTime = 0;
  state.nitroActive = false;
  syncBoost(state);
}

/**
 * Steering lock in radians at a given speed. Lock shrinks with speed for
 * stability, but countersteer (steering toward the velocity vector, which
 * is the same sign as the slip angle in this sim) gets bonus lock so a
 * drift can always be caught.
 */
export function maxSteerLock(
  speed: number,
  steerInput: number,
  slipAngle: number,
  specOrId?: CarSpec | CarId | string
): number {
  const spec = resolveSpec(specOrId);
  const base = (0.088 + 0.49 / (1 + Math.pow(Math.abs(speed) / 10, 2))) * spec.steerLockScale;
  // Countersteer bonus lock fades in with slip size and road speed
  // instead of switching on. The old binary bonus added the full
  // 0.26 rad the step the sign test passed, which also fired in slow
  // hairpins where the velocity vector lags the nose in normal
  // cornering, so the target angle jumped mid turn and collapsed
  // again on exit. Gated this way the bonus belongs to real slides.
  const counterGate =
    smoothstep(0.02, 0.1, steerInput * slipAngle) *
    smoothstep(0.1, 0.32, Math.abs(slipAngle)) *
    smoothstep(6, 12, Math.abs(speed));
  return Math.min(0.72, base + 0.26 * spec.steerLockScale * counterGate);
}

/** Gear for a forward speed: -1 reverse, otherwise 1 to gearSpeeds.length. */
export function gearForSpeed(spec: CarSpec, forwardSpeed: number): number {
  if (forwardSpeed < -0.4) return -1;
  const speed = Math.abs(forwardSpeed);
  let gear = 1;
  while (gear < spec.gearSpeeds.length && speed > spec.gearSpeeds[gear - 1]) gear++;
  return gear;
}

const TORQUE_POINTS = [0, 0.2, 0.4, 0.6, 0.8, 0.9, 1];

function torqueFactor(spec: CarSpec, revFraction: number): number {
  const curve = spec.torqueCurve;
  const t = clamp(revFraction, 0, 1);
  for (let i = 1; i < TORQUE_POINTS.length; i++) {
    if (t <= TORQUE_POINTS[i]) {
      const span = TORQUE_POINTS[i] - TORQUE_POINTS[i - 1];
      const local = span > 0 ? (t - TORQUE_POINTS[i - 1]) / span : 0;
      const a = curve[Math.min(i - 1, curve.length - 1)] ?? 1;
      const b = curve[Math.min(i, curve.length - 1)] ?? a;
      return lerp(a, b, local);
    }
  }
  return curve[curve.length - 1] ?? 1;
}

/**
 * Rev fraction 0 at idle to 1 at redline. Road speed over the top speed
 * of the current gear, so an upshift drops revs to the ratio step between
 * gears (about 70 percent) instead of falling back to idle.
 */
function revFraction(spec: CarSpec, gear: number, forwardSpeed: number): number {
  const speed = Math.abs(forwardSpeed);
  if (gear === -1) return clamp(speed / 12, 0, 1);
  const high = spec.gearSpeeds[gear - 1] ?? spec.topSpeedKmh / 3.6;
  return clamp(speed / Math.max(1, high), 0, 1);
}

/**
 * Stateful gear selection with hysteresis. Upshift just past the top of
 * the gear, downshift well below it, so hovering at a boundary speed can
 * never retrigger the shift cut every step and pin the car there.
 */
function selectGear(spec: CarSpec, currentGear: number, forwardSpeed: number): number {
  if (forwardSpeed < -0.4) return -1;
  const speed = Math.abs(forwardSpeed);
  let gear = currentGear < 1 ? 1 : Math.min(currentGear, spec.gearSpeeds.length);
  while (gear < spec.gearSpeeds.length && speed > spec.gearSpeeds[gear - 1] + 0.4) gear++;
  while (gear > 1 && speed < spec.gearSpeeds[gear - 2] - 2.2) gear--;
  return gear;
}

export function stepCar(
  state: CarState,
  rawInput: CarInput,
  dt = SIM_STEP,
  specOrId?: CarSpec | CarId | string
): CarState {
  const spec = specOrId !== undefined ? resolveSpec(specOrId) : resolveSpec(state.carId);
  state.carId = spec.id;
  const boostPressed = rawInput.nitro || rawInput.boost === true;
  const input: CarInput = {
    steer: clamp(rawInput.steer, -1, 1),
    throttle: clamp(rawInput.throttle, 0, 1),
    brake: clamp(rawInput.brake, 0, 1),
    handbrake: rawInput.handbrake,
    nitro: boostPressed
  };
  const stepDt = clamp(dt, 0.0001, 0.05);

  const beforeQuery = queryTrack(state.x, state.z, state.stationIndex);
  state.station = beforeQuery.station;
  state.stationIndex = beforeQuery.index;
  state.lateral = beforeQuery.lateral;
  state.surface = beforeQuery.surface;
  const surface = SURFACE[state.surface];
  const sample = beforeQuery.sample;

  const fx = Math.cos(state.yaw);
  const fz = Math.sin(state.yaw);
  const rx = -fz;
  const rz = fx;
  let vForward = state.vx * fx + state.vz * fz;
  let vSide = state.vx * rx + state.vz * rz;
  const speed = Math.hypot(vForward, vSide);
  state.slipAngle = Math.atan2(vSide, Math.max(2.5, Math.abs(vForward)));

  // Steering demand shaping inside the sim, so keyboard, gamepad,
  // touch, AI, and replay share one curve and the device layer only
  // has to deliver an honest -1 to 1. The curve is eager at low
  // speed, where a hairpin wants angle now, and calm around centre
  // at speed, where a small tap or stick wobble must not dart the
  // nose. Full input always reaches full lock, so the curve can
  // never make the car heavy, and it fades back toward linear in a
  // slide or on the handbrake so countersteer authority is undulled.
  const counterAmount = smoothstep(0.008, 0.05, input.steer * state.slipAngle);
  const counterGate =
    counterAmount * smoothstep(6, 12, Math.abs(vForward)) * smoothstep(0.06, 0.16, Math.abs(state.slipAngle));
  const slideBlend = Math.max(
    counterGate,
    clamp((state.skid - 0.2) / 0.4, 0, 1),
    input.handbrake ? 0.7 : 0
  );
  // Centre calm, authority kept: the shaping factor bites hardest
  // near centre and vanishes at full input, so mid range cornering
  // demand (the AI driver, a held keyboard turn) keeps its angle
  // while small taps and stick wobble at speed are trimmed. A pure
  // power curve also cut mid range demand and pushed the AI wide.
  const centreWeight = Math.pow(1 - Math.abs(input.steer), 2);
  const speedCalm = clamp((Math.abs(vForward) - 10) / 35, 0, 1) * (1 - slideBlend);
  const shapedSteer =
    input.steer *
    (1 - 0.3 * speedCalm * centreWeight + 0.07 * (1 - speedCalm) * centreWeight * (1 - slideBlend));
  state.steerDemand = shapedSteer;

  // Steering rack as a trapezoidal profile in normalised lock units.
  // The old rack moved at a fixed rad/s, so at 40 m/s the whole lock
  // arrived in about 0.033 s and opposite lock in 0.025 s: a step
  // input to the front tyres, which is the twitch and the yaw
  // overshoot at speed. Rates now scale with the lock available, so
  // time to lock stays in one band at every speed, and rack velocity
  // ramps up and brakes into the target instead of switching on and
  // off. Low speed turn in stays fast enough that 90 percent lock
  // lands inside 0.10 s, return and reversal stay quicker than turn
  // in, and countersteer blends to the fastest profile as slip
  // builds, with no binary jump when it engages.
  const baseLock = maxSteerLock(vForward, 0, 0, spec);
  const lock = maxSteerLock(vForward, shapedSteer, state.slipAngle, spec);
  const targetSteer = shapedSteer * lock;
  const reversingSteer =
    Math.sign(targetSteer) !== 0 &&
    Math.sign(state.steerAngle) !== 0 &&
    Math.sign(targetSteer) !== Math.sign(state.steerAngle);
  const returning = !reversingSteer && Math.abs(targetSteer) < Math.abs(state.steerAngle) - 0.001;
  const countersteering = counterGate > 0.5;
  const speedTaper = clamp((Math.abs(vForward) - 8) / 37, 0, 1);
  let turnInNorm = lerp(11.5, 9.5, speedTaper);
  if (state.surface === "gravel" || state.surface === "dirt" || state.surface === "grass") {
    turnInNorm *= lerp(1, 0.84, clamp((Math.abs(vForward) - 6) / 10, 0, 1));
  }
  const lockForRate = Math.max(baseLock, 0.09);
  // Rack mode parameters blend instead of switching. The binary
  // turn in, return, and reversal modes stepped rack rate and
  // acceleration the step the target crossed the current angle,
  // which is a yaw jerk spike on every keyboard tap release and
  // lane change settle. Weights fade by how far the target is
  // into reversal or return territory, so the profile morphs.
  // Acceleration floors are lower than before: at top speed the
  // lock is about 0.09 rad and the old floor let rack velocity
  // reach full rate in about 11 ms, a near step to the front
  // tyres. Low speed keeps the high caps, so hairpin lock still
  // arrives inside 0.10 s.
  const reverseWeight = reversingSteer
    ? smoothstep(0.005, 0.05, Math.abs(targetSteer)) *
      smoothstep(0.005, 0.05, Math.abs(state.steerAngle))
    : 0;
  const returnWeight =
    (1 - reverseWeight) *
    smoothstep(0, 0.045, Math.abs(state.steerAngle) - Math.abs(targetSteer));
  const turnWeight = 1 - reverseWeight - returnWeight;
  const blendMode = (turn: number, ret: number, rev: number) =>
    turnWeight * turn + returnWeight * ret + reverseWeight * rev;
  const modeNorm = blendMode(turnInNorm, 22, 19);
  const modeRateCap = blendMode(7, 12.5, 11.5);
  const modeRateFloor = blendMode(2.2, 3.6, 3);
  const modeAccelNorm = blendMode(430, 600, 520);
  const modeAccelCap = blendMode(340, 440, 400);
  const modeAccelFloor = blendMode(34, 72, 84);
  const counterRate = clamp(21 * Math.max(lock, 0.09), 6, 10);
  const counterAccel = clamp(640 * Math.max(lock, 0.09), 280, 430);
  const rackRate =
    lerp(clamp(modeNorm * lockForRate, modeRateFloor, modeRateCap), counterRate, counterGate) *
    spec.steerRateScale;
  const rackAccel =
    lerp(clamp(modeAccelNorm * lockForRate, modeAccelFloor, modeAccelCap), counterAccel, counterGate) *
    spec.steerRateScale;
  const steerError = targetSteer - state.steerAngle;
  // Braking curve: the fastest rack velocity that can still stop on
  // the target, so arrival is a settle, not a slam and rebound.
  // Smooth saturation into the rate cap instead of a hard min,
  // so desired rack velocity has no corner for jerk to feed on
  // when the braking curve crosses the rate limit.
  const brakingVelocity = Math.min(
    Math.sqrt(2 * rackAccel * Math.abs(steerError)),
    Math.abs(steerError) * 55 + 0.12
  );
  const desiredSteerVelocity =
    Math.sign(steerError) * rackRate * Math.tanh(brakingVelocity / Math.max(0.01, rackRate));
  state.steerVelocity += clamp(
    desiredSteerVelocity - state.steerVelocity,
    -rackAccel * stepDt,
    rackAccel * stepDt
  );
  state.steerAngle += state.steerVelocity * stepDt;
  if (Math.abs(targetSteer - state.steerAngle) < 0.0008 && Math.abs(state.steerVelocity) < 0.08) {
    state.steerAngle = targetSteer;
    state.steerVelocity = 0;
  }
  if (Math.abs(state.steerAngle) > 0.78) {
    state.steerAngle = Math.sign(state.steerAngle) * 0.78;
    state.steerVelocity = 0;
  }

  state.handbrakeLock = clamp(
    state.handbrakeLock + (input.handbrake ? 12.5 * spec.handbrakeScale : -7.5) * stepDt,
    0,
    1
  );

  // Pedal smoothing lives in the sim so keyboard, touch, gamepad, AI, and
  // replay all share one driveline feel, and audio load can read the same
  // pedal the physics used. Gas attacks at 7.5/s and releases at 6/s: a
  // binary key reaches half pedal in about 0.07 s and full in 0.13 s,
  // which sells weight without feeling like lag. The brake bites faster,
  // 18/s in and 9/s out, because a late brake reads as a heavy car.
  const pedalBefore = state.throttlePedal;
  state.throttlePedal = clamp(
    state.throttlePedal +
      clamp(input.throttle - state.throttlePedal, -6 * stepDt, 7.5 * stepDt),
    0,
    1
  );
  state.brakePedal = clamp(
    state.brakePedal + clamp(input.brake - state.brakePedal, -9 * stepDt, 18 * stepDt),
    0,
    1
  );
  const pedal = state.throttlePedal;
  const brakePedal = state.brakePedal;
  // Lift-off state: a sudden lift at speed unloads the rear axle and
  // helps rotation. It rises fast, settles slow, only counts while the
  // pedal is actually shut, and fades at very high speed where a full
  // rear unload would snap the car instead of rotating it.
  const liftTarget =
    pedal < 0.12 && vForward > 9
      ? clamp((vForward - 9) / 22, 0, 1) * clamp(1 - (vForward - 35) / 30, 0.3, 1)
      : 0;
  const liftRate = liftTarget > state.liftOff ? 5.5 : 2.0;
  state.liftOff = lerp(state.liftOff, liftTarget, 1 - Math.exp(-stepDt * liftRate));
  const liftEvent = pedalBefore > 0.55 && pedal <= 0.55 && input.throttle < 0.12;

  // Gearbox. Gear follows road speed; a change cuts thrust briefly and a
  // downshift or lift-off flares the exhaust pop for audio and VFX. The
  // cut is a shaped envelope, deepest mid shift at about a third of
  // thrust on an upshift and shallower on a downshift, instead of the
  // old flat 65 percent cut that read as the engine dying every gear.
  const gear = selectGear(spec, state.gear, vForward);
  let shiftEvent = 0;
  if (gear !== state.gear && state.gear > 0 && gear > 0) {
    state.shiftTimer = spec.shiftSeconds;
    state.shiftDirection = gear > state.gear ? 1 : -1;
    shiftEvent = state.shiftDirection;
  }
  state.gear = gear;
  state.shiftTimer = Math.max(0, state.shiftTimer - stepDt);
  const shiftPhase =
    state.shiftTimer > 0 ? 1 - state.shiftTimer / Math.max(0.01, spec.shiftSeconds) : 1;
  const shiftEnvelope = Math.sin(Math.PI * clamp(shiftPhase, 0, 1));
  const shiftDepth = state.shiftDirection < 0 ? 0.22 : 0.34;
  const shiftCut = state.shiftTimer > 0 ? 1 - shiftDepth * shiftEnvelope : 1;
  state.shiftCutFactor = shiftCut;
  const revs = revFraction(spec, gear, vForward);
  // Clutch slip at launch keeps the engine in its torque band off the line.
  const torqueRevs = gear === 1 ? Math.max(revs, pedal * 0.42) : revs;
  const torque = torqueFactor(spec, torqueRevs);
  // Engine load for audio: pedal weighted by where the torque band is,
  // dipped hard through the shift envelope, lifted by boost below.
  state.engineLoad = clamp(
    pedal * (0.45 + 0.55 * torque) * (1 - 0.78 * (state.shiftTimer > 0 ? shiftEnvelope : 0)),
    0,
    1
  );

  // Longitudinal demand from the spec: power curve, torque curve, gear
  // limiter, brake strength, aero drag, slope, and surface drag.
  let longitudinal = 0;
  let driveDemand = 0;
  const reversing = vForward < -0.35;
  if (pedal > 0.01) {
    const topGearSpeed = spec.gearSpeeds[spec.gearSpeeds.length - 1];
    const limiter = clamp((topGearSpeed + 1.5 - Math.max(0, vForward)) / 5, 0, 1);
    // Thrust curve plus an explicit cap. The old curve peaked near
    // 13.4 m/s^2 and launched harder than the class, which exaggerated
    // wheelspin and camera surge. Demand now peaks near 12 at rest
    // and falls with speed, while the top end keeps enough thrust to
    // hold the spec top speed against drag.
    const powerCurve = clamp(12.15 - Math.max(0, vForward) * 0.082, 0, 12.15);
    const thrustCap =
      clamp(11.95 - Math.max(0, vForward) * 0.078, 2.2, 11.95) *
      (0.9 + 0.1 * spec.powerScale);
    // Handbrake and a pressed brake pedal both strangle drive smoothly
    // instead of switching it off in one step.
    const driveGate = (1 - state.handbrakeLock * 0.92) * (1 - brakePedal * 0.8);
    driveDemand = Math.min(
      pedal * spec.powerScale * torque * powerCurve * limiter * shiftCut * driveGate,
      thrustCap * Math.max(pedal, 0.35)
    );
    // Traction cap: all-wheel drive launches harder, loose surfaces spin up.
    const tractionCap =
      (spec.driveFrontShare > 0 ? 12.4 : 10.1) *
      spec.gripScale *
      clamp(surface.mu / SURFACE.asphalt.mu, 0.35, 1.05);
    if (driveDemand > tractionCap) {
      state.wheelSlip = clamp((driveDemand - tractionCap) / Math.max(1, tractionCap), 0, 1);
      driveDemand = tractionCap + (driveDemand - tractionCap) * 0.22;
    } else {
      state.wheelSlip = Math.max(0, state.wheelSlip - stepDt * 3.5);
    }
    longitudinal += driveDemand;
  } else {
    state.wheelSlip = Math.max(0, state.wheelSlip - stepDt * 3.5);
  }
  // Modified exhaust model. Energy is unburnt fuel plus exhaust heat:
  // it builds under load at revs, faster on boost, and is spent by
  // discrete bang events instead of a constant flame. Lift off, a
  // loaded upshift cut, a downshift blip, the limiter, launch
  // wheelspin, and overrun crackle each spend it at their own rate,
  // with a cooldown so the pipe crackles in bursts like a tuned car
  // instead of machine gunning every sim step. Character comes from
  // the spec tune: the V10 bangs hardest, Sakura crackles densest,
  // Kaze pops through the turbos, Alpen stays sharp and shorter.
  state.exhaustCooldown = Math.max(0, state.exhaustCooldown - stepDt);
  const exhaustHeat = clamp((revs - 0.3) / 0.7, 0, 1);
  const energyBuild =
    pedal * exhaustHeat * (0.55 + 0.65 * state.engineLoad) *
    (spec.turbo ? 1.08 : 1.18) * (1 + state.boostLevel * 0.55);
  state.exhaustEnergy = clamp(
    state.exhaustEnergy + energyBuild * stepDt * 1.85 -
      stepDt * (pedal > 0.2 ? 0.10 : 0.17),
    0, 1
  );
  let bangStrength = 0;
  const spendBang = (strength: number, cooldown: number, spend = 0.34): void => {
    const amount = clamp(strength * spec.exhaustBang, 0, 1.35);
    if (amount < 0.12 || state.exhaustCooldown > 0) return;
    bangStrength = Math.max(bangStrength, amount);
    state.exhaustCooldown = cooldown;
    state.exhaustBangCount++;
    state.exhaustEnergy = clamp(state.exhaustEnergy - amount * spend, 0, 1);
  };
  if (liftEvent && revs > 0.34 && vForward > 8) {
    spendBang(0.45 + exhaustHeat * 0.55 + state.exhaustEnergy * 0.35, 0.10);
  }
  if (shiftEvent < 0 && speed > 7 && revs > 0.28) {
    spendBang(0.42 + exhaustHeat * 0.5 + (pedal < 0.35 ? 0.18 : 0), 0.12);
  } else if (shiftEvent > 0 && pedal > 0.45 && revs > 0.5) {
    // Loaded upshift: the cut dumps fuel, one sharp bang and flame.
    spendBang(0.38 + exhaustHeat * 0.42 + state.boostLevel * 0.22, 0.14, 0.22);
  }
  const onLimiter = pedal > 0.72 && revs > 0.965 && gear > 0;
  state.atLimiter = onLimiter;
  if (onLimiter) {
    spendBang(0.5 + state.exhaustEnergy * 0.3, 0.085, 0.14);
  }
  const launchSpin = pedal > 0.72 && speed < 9 && state.wheelSlip > 0.16;
  if (launchSpin) {
    spendBang(0.3 + state.wheelSlip * 0.45, 0.16, 0.18);
  }
  const overrun = pedal < 0.1 && revs > 0.32 && vForward > 11;
  if (overrun && state.exhaustEnergy > 0.05) {
    // Crackle pacing is the cooldown itself, density from the tune,
    // strength varied by a deterministic odometer phase so replays
    // and AI laps pop on the same steps. Crackle spends little
    // energy per pop, so a hot pipe burbles for seconds, then dies.
    const vary = 0.72 + 0.28 * Math.sin(state.odometer * 1.93 + state.exhaustBangCount * 2.39);
    spendBang(
      (0.2 + exhaustHeat * 0.4) * (0.5 + state.exhaustEnergy * 0.75) * vary,
      0.085 + (1 - spec.exhaustCrackle) * 0.16,
      0.13
    );
  }
  if (bangStrength > 0) {
    state.exhaustBang = Math.max(state.exhaustBang, clamp(bangStrength, 0, 1));
    state.exhaustFlame = Math.max(
      state.exhaustFlame,
      clamp(bangStrength * spec.exhaustFlame, 0, 1)
    );
  }
  // Flame licks a little longer than the bang pulse. Boost keeps a
  // short blue tongue alive under power, never a constant torch.
  const boostFlame = state.boostLevel * pedal * exhaustHeat * 0.34 * spec.exhaustFlame;
  state.exhaustFlame = Math.max(
    boostFlame,
    state.exhaustFlame * Math.exp(-stepDt * 8.5)
  );
  state.exhaustBang *= Math.exp(-stepDt * 17);
  if (state.exhaustBang < 0.01) state.exhaustBang = 0;
  if (state.exhaustFlame < 0.01) state.exhaustFlame = 0;
  state.exhaustPop = clamp(Math.max(state.exhaustFlame, state.exhaustBang), 0, 1);

  // Foot brake demand is shaped for analog triggers, mild at the top of
  // the travel and full at the stop. The cap rises from 11.5 to 13.2
  // times brake scale: a weak brake makes a car feel heavy more than a
  // weak engine does. Surface mu still caps loose ground.
  const brakeDemand = brakePedal * (0.82 + 0.18 * brakePedal);
  if (brakePedal > 0.01) {
    if (vForward > 0.45) {
      const brakeAccel = Math.min(13.8 * spec.brakeScale, surface.mu * GRAVITY * 1.04);
      longitudinal -= brakeDemand * brakeAccel;
      state.reverseTimer = 0;
    } else {
      state.reverseTimer += stepDt;
      if (reversing || state.reverseTimer > 0.28) {
        longitudinal -=
          brakeDemand * clamp(5.2 - Math.abs(vForward) * 0.42, 0.8, 5.2) * (0.7 + spec.powerScale * 0.3);
      }
    }
  } else {
    state.reverseTimer = 0;
  }
  // Engine braking grows with speed and revs instead of sitting flat,
  // so lifting at speed actually slows and rotates the car.
  if (pedal < 0.35 && vForward > 1 && !input.handbrake) {
    const liftFactor = clamp((0.35 - pedal) / 0.35, 0, 1);
    const speedFactor = clamp((vForward - 5) / 38, 0, 1);
    longitudinal -= liftFactor * (0.95 + 1.35 * speedFactor) * (0.78 + 0.34 * revs) * (1 - brakePedal);
  }
  if (state.handbrakeLock > 0.01) {
    longitudinal -=
      Math.sign(vForward) *
      Math.min(Math.abs(vForward) / stepDt, 5.4 * spec.handbrakeScale) *
      Math.pow(state.handbrakeLock, 1.2);
  }

  state.nitroCooldown = Math.max(0, state.nitroCooldown - stepDt);
  if (boostPressed && !state.prevNitro && state.nitroCooldown <= 0 && state.nitroTime <= 0) {
    state.nitroTime = spec.boostDuration;
    state.nitroCooldown = spec.boostCooldown;
  }
  state.prevNitro = boostPressed;
  state.nitroActive = state.nitroTime > 0;
  // Boost ramps in and out through boostLevel and fades to nothing near
  // 61 m/s, so it punches in the mid range instead of stretching the
  // top end and flattening the gearing feel.
  const boostTarget = state.nitroActive ? 1 : 0;
  const boostRate = boostTarget > state.boostLevel ? 6 : 4;
  state.boostLevel = clamp(
    state.boostLevel + clamp(boostTarget - state.boostLevel, -boostRate * stepDt, boostRate * stepDt),
    0,
    1
  );
  if (state.nitroActive) {
    state.nitroTime = Math.max(0, state.nitroTime - stepDt);
    const boostAccel =
      clamp(11 - Math.max(0, vForward) * 0.18, 0, 11) * spec.boostScale * state.boostLevel;
    longitudinal += boostAccel;
    state.engineLoad = clamp(state.engineLoad + 0.18 * state.boostLevel, 0, 1);
  }
  syncBoost(state);

  // Gravity along the road: slope pulls along the tangent, banking pulls
  // across it. Both are projected onto the car axes so a car pointing
  // across the road still feels the hill correctly.
  const tangentForward = fx * sample.tx + fz * sample.tz;
  const tangentSide = rx * sample.tx + rz * sample.tz;
  const normalSide = rx * sample.nx + rz * sample.nz;
  longitudinal -= GRAVITY * sample.slope * tangentForward;
  const bankAccel = GRAVITY * sample.bank * normalSide - GRAVITY * sample.slope * tangentSide;

  longitudinal -= Math.sign(vForward) * surface.drag * (0.32 + Math.abs(vForward) * 0.035);
  longitudinal -= vForward * 0.008 * spec.dragScale;
  longitudinal -= Math.sign(vForward) * vForward * vForward * 0.00034 * spec.dragScale * (1500 / spec.massKg);

  // Load transfer from the spec geometry: centre of gravity height is
  // approximated from ride height, wheelbase spreads the transfer.
  const cgHeight = spec.rideHeight + 0.34;
  const transferDemand = clamp((longitudinal * cgHeight) / (spec.wheelbase * GRAVITY), -0.09, 0.07);
  // Transfer builds a little faster than it releases, so braking dive
  // and throttle squat arrive with the pedal while grip returns
  // gently on lift and brake release instead of snapping back.
  const transferRate = Math.abs(transferDemand) > Math.abs(state.loadTransfer) ? 15 : 10;
  state.loadTransfer = lerp(state.loadTransfer, transferDemand, 1 - Math.exp(-stepDt * transferRate));
  const frontLoad = clamp(spec.frontWeight - state.loadTransfer, 0.3, 0.68);
  const rearLoad = 1 - frontLoad;

  // Drive split. Rear-drive cars send nothing forward; the all-wheel-drive
  // car shifts torque rearward as it starts to slide. Braking is front biased.
  let frontShare = 0;
  if (driveDemand > 0.01 && spec.driveFrontShare > 0) {
    // Deep in a slide the all-wheel-drive car goes properly rear
    // biased. Front drive thrust acts along the nose, so a large
    // front share rotates the velocity vector back onto the heading
    // and straightens the car out of a held drift no matter what the
    // rear tyres do. Launch and normal cornering keep the full
    // front share because skid is still near zero there.
    frontShare = clamp(spec.driveFrontShare - state.skid * 0.24, 0.12, 0.45);
  }
  state.frontDriveShare = frontShare;
  // Brake bias follows load transfer: as the nose dives the front axle
  // takes up to about two thirds of the braking, settling near 0.58 at
  // light pedal so trail braking keeps some rear rotation.
  state.brakeBias = clamp(0.58 - state.loadTransfer * 0.9, 0.55, 0.7);
  const driveFront = longitudinal > 0 ? longitudinal * frontShare : longitudinal * state.brakeBias;
  const driveRear =
    longitudinal > 0 ? longitudinal * (1 - frontShare) : longitudinal * (1 - state.brakeBias);

  const frontAxle = spec.frontAxle;
  const rearAxle = spec.rearAxle;
  // Slip angles from tyre slip velocity, not from the steer angle
  // alone. The old form, atan2(axle side speed, max(3, speed)) minus
  // steer angle, handed the front axle a full lock slip angle at a
  // standstill, so saturated lateral force yawed the parked car at
  // about 0.62 rad/s and sustained a side speed to feed itself:
  // steering left and right with no throttle spun the body in place.
  // The perpendicular slip velocity at the steered axle is zero when
  // the car is not rolling, grows with road speed, and flips sign in
  // reverse, so yaw is determined by speed and reverse steering
  // yaws the opposite way, as the kinematic bicycle model requires.
  // The 3 m/s denominator floor stays, but it now only scales slip
  // stiffness at crawl speed instead of inventing a slip angle: the
  // zero force condition is slip velocity zero at any denominator,
  // which is the geometric turn radius, about 4.5 m at full lock
  // and 5 km/h instead of the old 1.6 m. A smaller floor makes the
  // explicit tyre moment stiff enough to flip yaw rate sign every
  // step at a standstill, a 60 Hz judder limit cycle. Above 3 m/s
  // the denominator is the old value, so drift, handbrake, and
  // countersteer balance at speed are untouched.
  const denom = Math.max(3, Math.abs(vForward));
  const frontSlipVelocity =
    (vSide + frontAxle * state.yawRate) * Math.cos(state.steerAngle) -
    vForward * Math.sin(state.steerAngle);
  const alphaFront = Math.atan2(frontSlipVelocity, denom);
  const alphaRear = Math.atan2(vSide - rearAxle * state.yawRate, denom);
  state.rearSlipAngle = alphaRear;

  // Bicycle model with a tanh tyre curve and a softened friction circle:
  // drive and brake force eat into lateral capacity, but never all of it,
  // so a rear-drive car can be caught on the throttle instead of spinning.
  const downforceAccel = Math.min(
    spec.downforce * Math.pow(Math.abs(vForward) / 50, 2),
    spec.downforce * 2.4
  );
  const gripBase = (surface.mu * GRAVITY + downforceAccel) * spec.gripScale;
  const tractionScale = 1.22 - state.skid * 0.24;
  // Friction circle, split by direction: drive force eats less
  // lateral capacity than brake force, so throttle steering builds
  // progressively and a slide can be held on power, while trail
  // braking still rotates the car. Lateral load sensitivity trims
  // the front axle a little harder than the rear as cornering load
  // saturates, which gives a progressive push at the limit instead
  // of a sudden breakaway. Yaw rate times speed is the lateral
  // acceleration proxy, so no extra state is needed.
  const lateralSaturation = clamp(
    Math.abs(state.yawRate * vForward) / Math.max(1, surface.mu * GRAVITY),
    0,
    1.15
  );
  const axleCapacity = (load: number, axleGrip: number, driveForce: number) => {
    const base = gripBase * load * axleGrip * tractionScale;
    const used = Math.abs(driveForce) * (driveForce > 0 ? 0.52 : 0.62);
    return Math.sqrt(Math.max(Math.pow(base * 0.4, 2), base * base - used * used));
  };
  const frontCapacity =
    axleCapacity(frontLoad, spec.frontGripScale, driveFront) *
    (1 - 0.012 * lateralSaturation * lateralSaturation);
  // Catch gate: wheels pointed at or past the velocity vector
  // with the pedal modulated is a catch, not a held slide. It
  // boosts front force below, restores the rear grip that the
  // sustain loosening removed, and speeds skid release, while
  // settle damping near zero slip stops the same authority
  // carrying the nose through zero into a hunt.
  const catchGate =
    counterGate *
    smoothstep(0.55, 0.95, Math.abs(state.steerAngle) / Math.max(0.05, Math.abs(state.slipAngle))) *
    (1 - smoothstep(0.55, 0.8, pedal)) *
    (1 - state.handbrakeLock);
  // In a held slide the rear axle loosens so throttle and
  // countersteer can hold angle instead of the rear regaining grip
  // and gluing velocity back to the nose. The loosening is larger
  // on the low drift rating cars, not smaller: their rear grip and
  // geometry unwind a slide fastest, so they need the most help to
  // sustain at all, while the drift car already holds angle on its
  // own balance and only needs a trim. Drift rating still decides
  // how easily a slide starts and how much angle it carries. Grip
  // at skid zero is untouched, so normal cornering does not change.
  // Loose surfaces are already loose. The full loosening there
  // turned a gravel slide into a wide excursion, so it scales
  // down with surface grip and stays a paved drift aid.
  const surfaceLoosen =
    state.surface === "asphalt" ? 1 :
    state.surface === "concrete" ? 0.9 :
    state.surface === "gravel" ? 0.65 :
    state.surface === "dirt" ? 0.55 : 0.45;
  const rearLoosen = (0.06 + Math.max(0, 10 - spec.drift) * 0.018) * surfaceLoosen;
  const rearCapacity =
    axleCapacity(rearLoad, spec.rearGripScale, driveRear) *
    (1 - 0.006 * lateralSaturation * lateralSaturation) *
    (1 - state.skid * rearLoosen * (1 - catchGate));
  const stiffness =
    surface.stiffness *
    (state.surface === "gravel" || state.surface === "dirt" ? 1 - state.skid * 0.18 : 1);
  const falloffAmount = 1.08 - spec.stability * 0.25;
  const falloff = (alpha: number, amount: number) => {
    const a = Math.abs(alpha);
    const fade = clamp((a - 0.14) / 0.41, 0, 1);
    return 1 - amount * falloffAmount * fade;
  };
  // Slip stiffness balance: the front axle was soft enough to wash
  // on turn in, then the much stiffer rear answered all at once.
  // Front and rear are closer now, rear still stiffer for fast
  // sweeper stability. In a skid both axles soften a little, rear
  // more, so a held slide is progressive and grip returns through
  // the skid release on exit rather than snapping back. Driven
  // wheelspin trims rear lateral force on rear-drive cars, which
  // is throttle steering arriving through the tyre, not a switch.
  const frontStiffness = stiffness * 0.94 * (1 - state.skid * 0.04);
  const rearStiffness = stiffness * 1.18 * (1 - state.skid * 0.1);
  let forceFront =
    -frontCapacity * Math.tanh(frontStiffness * alphaFront) * falloff(alphaFront, 0.24);
  let forceRear =
    -rearCapacity * Math.tanh(rearStiffness * alphaRear) * falloff(alphaRear, 0.12);
  forceFront *= 1 + state.liftOff * 0.03;
  forceFront *= 1 + catchGate * (0.34 + 0.3 * smoothstep(0.25, 0.45, Math.abs(state.slipAngle)));
  forceRear *= (1 - state.liftOff * 0.045) *
    (1 - Math.pow(state.handbrakeLock, 1.15) * 0.85);
  if (spec.driveFrontShare === 0) {
    forceRear *= 1 - state.wheelSlip * pedal * 0.16;
  }
  // Power holds the slide: throttle in a skid trims rear lateral
  // force on every drivetrain, so the pedal can adjust drift angle
  // instead of only adding speed. Same inverse character scaling
  // as the rear capacity loosening above, for the same reason.
  forceRear *= 1 - pedal * state.skid * (0.06 + Math.max(0, 10 - spec.drift) * 0.016) * surfaceLoosen * (1 - catchGate * 0.8);

  const lateralAccel = forceFront + forceRear + bankAccel;
  const inertiaFactor = clamp(spec.inertia / spec.massKg, 0.9, 1.9) * 0.84;
  // Soft cap on yaw acceleration. When both axles saturate in
  // opposite directions during a catch, the raw bicycle moment
  // reaches about 13 rad/s^2, which spikes yaw rate past
  // 1.4 rad/s in a tenth of a second and stores the overshoot
  // that hunts through zero afterwards. A tanh cap keeps small
  // yaw response exact, bounds the spike smoothly with no step
  // for jerk to feed on, and reads as yaw inertia the simple
  // model otherwise lacks.
  const yawAccelRaw = (frontAxle * forceFront - rearAxle * forceRear) / inertiaFactor;
  // The cap is asymmetric in a slide. Winding into a drift needs
  // the large yaw acceleration to build angle at all, and a flat
  // low cap collapsed handbrake sustain in testing. Unwinding on
  // a catch gets the low cap, because that spike is overshoot.
  // Normal driving sits between the two, which also cuts the
  // step steer and keyboard tap jerk that came from unbounded
  // yaw acceleration at small slip angles.
  const slideGate = smoothstep(0.05, 0.15, Math.abs(state.slipAngle)) * clamp(state.skid * 1.4, 0, 1);
  const unwindingAccel = smoothstep(-0.5, 0.5, yawAccelRaw * Math.sign(state.slipAngle));
  const yawAccelCap = lerp(
    lerp(8.2 + spec.stability * 0.9, 18, state.handbrakeLock),
    lerp(
      18,
      lerp(11, 7.0 + spec.stability * 0.7, smoothstep(0.4, 0.8, Math.abs(state.yawRate))),
      unwindingAccel
    ),
    slideGate
  );
  const yawAccel = yawAccelCap * Math.tanh(yawAccelRaw / yawAccelCap);

  // Body frame integration. The rotational terms are what let velocity lag
  // behind the nose in a drift instead of gluing the car to its heading.
  const dvForward = longitudinal + state.yawRate * vSide;
  const dvSide = lateralAccel - state.yawRate * vForward;
  vForward += dvForward * stepDt;
  vSide += dvSide * stepDt;
  state.yawRate += yawAccel * stepDt;
  // Yaw damping, all smooth terms. The old countersteer term added
  // a flat 0.9 the step the sign test passed, so damping itself
  // stepped mid catch. Now the counter term blends with slip, high
  // speed settle fades out as a slide builds, a centred wheel at
  // speed adds a little settle so lane changes do not hunt, and
  // excess yaw rate damps quadratically so spin build up is
  // progressive. Loose cars keep lower base damping so a held
  // drift stays alive.
  let yawDamping = speed < 3 ? 5.5 : 0.85 + spec.stability * 0.55;
  yawDamping +=
    clamp((Math.abs(vForward) - 24) / 55, 0, 0.45) * (1 - state.skid * 0.85) * (1 - counterGate);
  // Counter damping is full strength while catching off power, and
  // eases while holding a slide on power, where the same damping
  // would straighten the car out of a held drift.
  yawDamping +=
    0.6 * counterGate * (1 - 0.75 * state.handbrakeLock) * (1 - 0.5 * pedal * state.skid);
  // Centred wheel settle, faded by steer size instead of switched
  // at a threshold, so damping itself never steps mid correction.
  yawDamping +=
    0.12 *
    smoothstep(15, 35, Math.abs(vForward)) *
    (1 - state.skid) *
    (1 - smoothstep(0.08, 0.22, Math.abs(shapedSteer)));
  const excessSlip = Math.max(0, Math.abs(state.slipAngle) - 0.45);
  if (excessSlip > 0) yawDamping += excessSlip * 2.2 * (1 - state.handbrakeLock);
  // Excess yaw rate damps quadratically and much harder than
  // before. Initiation and catch both spike yaw rate past
  // 1.3 rad/s, which overshoots the heading on entry and carries
  // slip through zero on exit. Normal cornering and a held drift
  // live under about 0.55 rad/s and never feel this term.
  // Excess yaw damping is asymmetric. Winding into a drift on
  // entry needs the yaw spike to build angle, and damping it
  // hard there collapsed sustain in testing. Unwinding on a
  // catch is the opposite: yaw rate past about 0.7 rad/s is
  // overshoot being stored up, and damping it hard there caps
  // the catch spike without touching entry or a held slide,
  // where yaw rate stays well under the threshold.
  const excessYaw = Math.max(0, Math.abs(state.yawRate) - 0.7);
  const unwindingYaw = smoothstep(0, 0.2, state.yawRate * Math.sign(state.slipAngle));
  yawDamping +=
    excessYaw * excessYaw * lerp(0.08, 2.4, unwindingYaw) +
    excessYaw * lerp(0.04, 0.85, unwindingYaw);
  // Settle damping near zero slip while the tyres are still in a
  // skid state. This is the catch landing: slip falls through the
  // small angle band with yaw rate still high, and without extra
  // damping there the nose keeps rotating, slip goes negative,
  // and the car hunts through two or three sign changes before it
  // settles. The gate is skid times small slip, so it is absent in
  // normal cornering, absent at big drift angle, and present
  // exactly where the overshoot happens. A drift transition
  // through zero feels it as a brief calm at the crossing, which
  // is what a linked transition wants anyway.
  // Unwinding only: yaw rate with the same sign as slip is the
  // nose rotating back toward the velocity vector. On entry the
  // signs oppose and this term must stay out of the way, or it
  // kills the rotation that builds the drift in the first place.
  const unwinding = smoothstep(0.02, 0.18, state.yawRate * Math.sign(state.slipAngle));
  const settleGate =
    state.skid *
    unwinding *
    (1 - state.handbrakeLock) *
    (1 - 0.75 * smoothstep(0.6, 0.9, pedal)) *
    (1 - smoothstep(0.05, 0.22, Math.abs(state.slipAngle))) *
    smoothstep(7, 14, Math.abs(vForward));
  yawDamping += 3.2 * settleGate;
  // Second settle term for the zero crossing itself. Countersteer
  // based damping vanishes as slip crosses zero because the sign
  // product flips, which is exactly where yaw rate carries the
  // nose into negative slip and the hunt starts. This term needs
  // only a skid state, small slip, and a wheel near centre: entry
  // has the wheel wound into the turn and full catch has it at
  // opposite lock, so neither is dulled, but the moment the
  // driver unwinds toward centre with yaw rate still aboard, the
  // car settles in one motion instead of oscillating.
  const crossingGate =
    state.skid *
    (1 - smoothstep(0.6, 0.85, pedal)) *
    (1 - smoothstep(0.04, 0.18, Math.abs(state.slipAngle))) *
    (1 - smoothstep(0.35, 0.7, Math.abs(shapedSteer))) *
    smoothstep(7, 14, Math.abs(vForward)) *
    (1 - state.handbrakeLock);
  yawDamping += 5.0 * crossingGate;
  state.yawRate *= Math.exp(-stepDt * yawDamping);
  state.yawRate = clamp(state.yawRate, -3.2, 3.2);

  if (speed < 2.2 && pedal < 0.05 && brakePedal < 0.05) {
    vForward *= Math.exp(-stepDt * 5);
    vSide *= Math.exp(-stepDt * 8);
    if (Math.abs(vForward) < 0.03) vForward = 0;
    if (Math.abs(vSide) < 0.03) vSide = 0;
  }

  // Skid is the drift glue: one state blends traction, stiffness,
  // drive split, and feedback. The old target only reached about
  // 0.41 at 0.3 rad of rear slip, so a held drift never saturated
  // and the rear axle regained grip faster than throttle and
  // countersteer could keep it sliding. The target now saturates
  // through a smoothstep band, attack is fast, release stays slow
  // so the tyres stay loose through a reversal zero crossing.
  const skidTarget = clamp(
    Math.max(
      smoothstep(0.105, 0.26, Math.abs(alphaRear)),
      state.handbrakeLock * clamp(speed / 18, 0, 1) * spec.handbrakeScale
    ),
    0,
    1
  );
  // Grip returns faster when the driver countersteers off power,
  // which is a catch, than on power, which is a held slide. The
  // pedal term separates the two: sustain traces hold full
  // throttle and keep the slow release, a catch lifts or
  // modulates and gets the rear axle back sooner.
  const skidRate =
    skidTarget > state.skid
      ? 9
      : 1.35 + 3.4 * counterGate * (1 - pedal) * (1 - state.handbrakeLock);
  state.skid = lerp(state.skid, skidTarget, 1 - Math.exp(-stepDt * skidRate));
  const feedbackRate = skidTarget > state.feedbackSkid ? 12 : 3.5;
  state.feedbackSkid = lerp(
    state.feedbackSkid,
    skidTarget,
    1 - Math.exp(-stepDt * feedbackRate)
  );

  state.yaw += state.yawRate * stepDt;
  const nextFx = Math.cos(state.yaw);
  const nextFz = Math.sin(state.yaw);
  const nextRx = -nextFz;
  const nextRz = nextFx;
  state.vx = nextFx * vForward + nextRx * vSide;
  state.vz = nextFz * vForward + nextRz * vSide;
  state.x += state.vx * stepDt;
  state.z += state.vz * stepDt;
  state.odometer += Math.hypot(state.vx, state.vz) * stepDt;
  const wheelLockFactor = input.handbrake ? 0.25 : 1 + state.wheelSlip * 0.9;
  state.wheelSpin += (vForward / spec.wheelRadius) * stepDt * wheelLockFactor;

  // Analytic corridor collision following the spline. Runoff is
  // allowed, barriers and cliffs are not. The old contact only
  // removed outward velocity, halved yaw rate in one step, and
  // capped skid instantly, so a car arriving nose first at the
  // barrier stayed pinned there: thrust along the nose pushed it
  // back out every step, position clamped at the limit, and it
  // rode the wall for most of a second. A guardrail scrape
  // instead deflects the car: outward velocity becomes a modest
  // inward separation, tangential speed scrubs a little, and the
  // nose is rotated away from the barrier toward the road
  // tangent at a bounded rate, so the car leaves the wall in one
  // motion instead of sticking to it. Skid and yaw rate decay
  // smoothly rather than stepping, which also removes the jerk
  // spike contact used to inject into the catch.
  const afterQuery = queryTrack(state.x, state.z, state.stationIndex);
  state.contact = false;
  state.contactSpeed = 0;
  let lateral = afterQuery.lateral;
  // Body aware barrier line. The old centre clamp let a sideways
  // car reach corridorHalf plus half its length, about 9.7 m at
  // the hairpin, where the berm and cliff toe are already metres
  // above road height. That is the buried body in the screenshot.
  // The 0.34 m margin covers hairpin curvature moving a corner
  // station off the centre sample.
  const bodyExtent = bodyLateralExtent(spec, state.yaw, afterQuery.sample.heading);
  const limit = Math.max(2.6, afterQuery.sample.corridorHalf - bodyExtent - 0.34);
  const wallSign = Math.sign(lateral) || 1;
  const outwardSpeed =
    (state.vx * afterQuery.sample.nx + state.vz * afterQuery.sample.nz) * wallSign;
  // Nose component pointing into the barrier, 0 parallel to the
  // road and 1 square into the wall.
  const headingIntoWall =
    (nextFx * afterQuery.sample.nx + nextFz * afterQuery.sample.nz) * wallSign;
  const scrapeYaw = (strength: number) => {
    const targetYawRate =
      headingIntoWall > 0.02
        ? -wallSign * clamp(headingIntoWall * 1.5, 0.12, 0.62)
        : 0;
    state.yawRate = lerp(
      state.yawRate,
      targetYawRate,
      1 - Math.exp(-stepDt * strength)
    );
  };
  if (Math.abs(lateral) > limit) {
    const excess = Math.abs(lateral) - limit + 0.04;
    state.x -= afterQuery.sample.nx * wallSign * excess;
    state.z -= afterQuery.sample.nz * wallSign * excess;
    if (outwardSpeed > 0) {
      const separation = clamp(outwardSpeed * 0.30, 0.55, 2.3);
      state.vx -= afterQuery.sample.nx * wallSign * (outwardSpeed + separation);
      state.vz -= afterQuery.sample.nz * wallSign * (outwardSpeed + separation);
      // Tangential scrub proportional to impact, applied once per
      // contact step but small enough that a scrape costs speed
      // without stopping the car.
      const tangentSpeed =
        state.vx * afterQuery.sample.tx + state.vz * afterQuery.sample.tz;
      const scrub = clamp(outwardSpeed * 0.007, 0.008, 0.055);
      state.vx -= afterQuery.sample.tx * tangentSpeed * scrub;
      state.vz -= afterQuery.sample.tz * tangentSpeed * scrub;
      state.contactSpeed = outwardSpeed;
    }
    state.contact = true;
    scrapeYaw(16);
    state.skid = Math.min(state.skid, Math.max(0.45, state.skid * Math.exp(-stepDt * 9)));
    state.feedbackSkid = Math.min(
      state.feedbackSkid,
      Math.max(0.5, state.feedbackSkid * Math.exp(-stepDt * 9))
    );
    lateral = wallSign * (limit - 0.04);
  } else if (
    Math.abs(lateral) > limit - 0.75 &&
    outwardSpeed > -2 &&
    headingIntoWall > 0.05 &&
    Math.abs(state.forwardSpeed) > 5
  ) {
    // Body contact band: the car centre is still inside the
    // corridor, but a car width body at this offset already
    // overlaps the barrier line. A progressive inward push and a
    // gentle scrape alignment here deflect the car before the
    // hard clamp, so most grazes never become a wall ride. The
    // alignment continues while the nose still points into the
    // barrier even after outward velocity is gone, because
    // deflecting velocity alone leaves the nose diagonal, which
    // re-creates a large slip angle and drives the car back in.
    const band = clamp((Math.abs(lateral) - (limit - 0.75)) / 0.75, 0, 1);
    if (outwardSpeed > 0.6) {
      const push = band * band * 34 * stepDt;
      state.vx -= afterQuery.sample.nx * wallSign * push;
      state.vz -= afterQuery.sample.nz * wallSign * push;
    }
    scrapeYaw(2 + 7 * band);
  }
  // Spatial hash colliders: guardrail capsules plus registered
  // building OBBs, poles, torii and mirrors. Corridor clamp above
  // is the scrape backstop; this resolve is zero penetration.
  ensureGuardrailColliders();
  setCarCapsuleBody(collisionBody, state.x, state.z, state.vx, state.vz,
    state.yaw, spec.wheelbase, spec.width);
  worldCollision.resolveCar(collisionBody, collisionResult);
  if (collisionResult.hit) {
    state.x = collisionBody.x;
    state.z = collisionBody.z;
    state.vx = collisionBody.vx;
    state.vz = collisionBody.vz;
    state.contact = true;
    state.contactSpeed = Math.max(state.contactSpeed, collisionResult.impactSpeed);
    const resolvedQuery = queryTrack(state.x, state.z, afterQuery.index);
    lateral = resolvedQuery.lateral;
    // A prop push can move the car metres along the spline. Station
    // and index must follow the resolved position, not the pre
    // collision query, or lap timing and the next hint go stale.
    state.station = resolvedQuery.station;
    state.stationIndex = resolvedQuery.index;
  } else {
    state.station = afterQuery.station;
    state.stationIndex = afterQuery.index;
  }
  state.lateral = lateral;
  state.surface = surfaceAtFraction(state.station / TRACK_LENGTH, lateral);
  const groundPose = applyGroundPose(state, spec);
  state.forwardSpeed = state.vx * nextFx + state.vz * nextFz;
  state.sideSpeed = state.vx * nextRx + state.vz * nextRz;
  state.slipAngle = Math.atan2(state.sideSpeed, Math.max(2.5, Math.abs(state.forwardSpeed)));
  state.topSpeedKmh = Math.max(state.topSpeedKmh, Math.max(0, state.forwardSpeed) * 3.6);

  // Suspension is the residual each tyre sits above or below the
  // fitted road plane, plus small surface roughness. Grade and
  // banking live in groundPitch and groundRoll, so suspension no
  // longer has to fake them with load transfer theatre and the
  // front tyres stay planted on a descent.
  const roughness =
    state.surface === "grass" ? 0.018 : state.surface === "gravel" || state.surface === "dirt" ? 0.013 : 0.004;
  for (let i = 0; i < 4; i++) {
    const bump = Math.sin(state.station * 2.7 + i * 1.93) * roughness * clamp(speed / 22, 0, 1);
    const target = clamp(groundPose.residual[i] + bump, -0.085, 0.085);
    state.suspension[i] = lerp(state.suspension[i], target, 1 - Math.exp(-stepDt * 16));
  }

  // Brake heat: energy in from pedal, speed and axle bias, airflow
  // cooling out. Fronts cook first under the bias, handbrake cooks
  // the rears, and heat lingers after stopping so discs keep
  // glowing and smoking at a standstill, then fade.
  if (!state.brakeHeat) state.brakeHeat = [0, 0, 0, 0];
  const brakeEnergy = state.brakePedal * clamp(speed / 34, 0, 1.25);
  const frontHeatShare = state.brakeBias * 0.5;
  const rearHeatShare =
    (1 - state.brakeBias) * 0.5 + state.handbrakeLock * 0.30;
  const cooling = 0.010 + clamp(speed / 55, 0, 1) * 0.045;
  for (let i = 0; i < 4; i++) {
    const heatIn = brakeEnergy * (i < 2 ? frontHeatShare : rearHeatShare) * 0.62
      + (i >= 2 ? state.handbrakeLock * clamp(speed / 26, 0, 1) * 0.10 : 0);
    state.brakeHeat[i] = clamp(
      state.brakeHeat[i] + (heatIn - cooling * state.brakeHeat[i]) * stepDt,
      0, 1);
  }

  // Engine speed follows the gear and road speed, with theatre where a
  // real engine has its own life: clutch flare on launch, wheelspin and
  // slide flare under power, a fast drop through an upshift, a blip on
  // a downshift, and rev hang on lift instead of snapping to the gear.
  const flare =
    (speed < 6 ? pedal * (spec.redline - spec.idleRpm) * 0.22 : pedal * 220) +
    state.wheelSlip * pedal * 900 +
    state.skid * pedal * 650;
  const rpmTarget =
    spec.idleRpm + revs * (spec.redline - spec.idleRpm) + flare;
  const rpmClamped = clamp(rpmTarget, spec.idleRpm * 0.85, spec.redline);
  let rpmRate = rpmClamped > state.rpm ? 15 : 10;
  if (state.shiftTimer > 0) rpmRate = state.shiftDirection < 0 ? 20 : 22;
  else if (pedal < 0.1 && speed > 10 && rpmClamped < state.rpm) rpmRate = 7.5;
  state.rpm = lerp(state.rpm, rpmClamped, 1 - Math.exp(-stepDt * rpmRate));

  return state;
}

export function interpolateCar(a: CarState, b: CarState, alpha: number): CarState {
  const out = cloneCarState(b);
  out.x = lerp(a.x, b.x, alpha);
  out.y = lerp(a.y, b.y, alpha);
  out.z = lerp(a.z, b.z, alpha);
  let yawDelta = b.yaw - a.yaw;
  while (yawDelta > Math.PI) yawDelta -= Math.PI * 2;
  while (yawDelta < -Math.PI) yawDelta += Math.PI * 2;
  out.yaw = a.yaw + yawDelta * alpha;
  out.steerAngle = lerp(a.steerAngle, b.steerAngle, alpha);
  out.steerVelocity = lerp(a.steerVelocity, b.steerVelocity, alpha);
  out.steerDemand = lerp(a.steerDemand, b.steerDemand, alpha);
  out.wheelSpin = lerp(a.wheelSpin, b.wheelSpin, alpha);
  out.forwardSpeed = lerp(a.forwardSpeed, b.forwardSpeed, alpha);
  out.sideSpeed = lerp(a.sideSpeed, b.sideSpeed, alpha);
  out.slipAngle = lerp(a.slipAngle, b.slipAngle, alpha);
  out.skid = lerp(a.skid, b.skid, alpha);
  out.feedbackSkid = lerp(a.feedbackSkid, b.feedbackSkid, alpha);
  out.vx = lerp(a.vx, b.vx, alpha);
  out.vz = lerp(a.vz, b.vz, alpha);
  out.yawRate = lerp(a.yawRate, b.yawRate, alpha);
  out.rearSlipAngle = lerp(a.rearSlipAngle, b.rearSlipAngle, alpha);
  out.handbrakeLock = lerp(a.handbrakeLock, b.handbrakeLock, alpha);
  out.rpm = lerp(a.rpm, b.rpm, alpha);
  out.exhaustPop = lerp(a.exhaustPop, b.exhaustPop, alpha);
  out.exhaustEnergy = lerp(a.exhaustEnergy, b.exhaustEnergy, alpha);
  out.exhaustFlame = lerp(a.exhaustFlame, b.exhaustFlame, alpha);
  out.exhaustBang = lerp(a.exhaustBang, b.exhaustBang, alpha);
  out.wheelSlip = lerp(a.wheelSlip, b.wheelSlip, alpha);
  out.throttlePedal = lerp(a.throttlePedal, b.throttlePedal, alpha);
  out.brakePedal = lerp(a.brakePedal, b.brakePedal, alpha);
  out.engineLoad = lerp(a.engineLoad, b.engineLoad, alpha);
  out.shiftCutFactor = lerp(a.shiftCutFactor, b.shiftCutFactor, alpha);
  out.brakeBias = lerp(a.brakeBias, b.brakeBias, alpha);
  out.liftOff = lerp(a.liftOff, b.liftOff, alpha);
  out.boostLevel = lerp(a.boostLevel, b.boostLevel, alpha);
  out.groundPitch = lerp(a.groundPitch, b.groundPitch, alpha);
  out.groundRoll = lerp(a.groundRoll, b.groundRoll, alpha);
  for (let i = 0; i < 4; i++) {
    out.suspension[i] = lerp(a.suspension[i], b.suspension[i], alpha);
    out.wheelGround[i] = lerp(a.wheelGround[i], b.wheelGround[i], alpha);
    out.brakeHeat[i] = lerp(a.brakeHeat?.[i] ?? 0, b.brakeHeat?.[i] ?? 0, alpha);
  }
  return out;
}

export { interpolateCar as interpolateCarState };
