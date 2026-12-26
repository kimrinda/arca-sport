import { getCarSpec, type CarId, type CarSpec } from "./cars.js";
import {
  heightOnTrack,
  queryTrack,
  sampleAtDistance,
  startPose,
  surfaceAtFraction,
  TRACK_LENGTH,
  type SurfaceKind
} from "./track.js";

export type { CarId, CarSpec } from "./cars.js";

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
  forwardSpeed: number;
  sideSpeed: number;
  slipAngle: number;
  rearSlipAngle: number;
  skid: number;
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
  handbrakeLock: number;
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
    forwardSpeed: 0,
    sideSpeed: 0,
    slipAngle: 0,
    rearSlipAngle: 0,
    skid: 0,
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
    handbrakeLock: 0,
    reverseTimer: 0,
    prevNitro: false,
    suspension: [0, 0, 0, 0]
  };
}

export function cloneCarState(state: CarState): CarState {
  return { ...state, suspension: [...state.suspension] as CarState["suspension"] };
}

export { cloneCarState as cloneCar };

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
  state.forwardSpeed = 0;
  state.sideSpeed = 0;
  state.slipAngle = 0;
  state.rearSlipAngle = 0;
  state.skid = 0;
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
  state.wheelSlip = 0;
  state.frontDriveShare = spec.driveFrontShare;
  state.handbrakeLock = 0;
  state.reverseTimer = 0;
  const query = queryTrack(state.x, state.z, -1);
  state.station = query.station;
  state.stationIndex = query.index;
  state.lateral = query.lateral;
  state.surface = query.surface;
  state.contact = false;
  state.contactSpeed = 0;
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
  const countersteer = steerInput * slipAngle > 0.02;
  return countersteer ? Math.min(0.72, base + 0.26 * spec.steerLockScale) : base;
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

  // Steering rack. The old rates (2.8 turn in, 4.4 return, 4.0 reversal,
  // 5.2 countersteer, in rad/s) stacked with the keyboard ramp in main.ts
  // and read as heavy: about 0.30 s for a full opposite lock swing at a
  // standstill. Turn in is now quick at low speed and tapers with speed
  // so a binary key stays calm in fast sweepers, while return, reversal,
  // and countersteer stay fast at any speed so a slide can be caught.
  // Loose surfaces soften turn in only; countersteer keeps full rate.
  const lock = maxSteerLock(vForward, input.steer, state.slipAngle, spec);
  const targetSteer = input.steer * lock;
  const reversingSteer =
    Math.sign(targetSteer) !== 0 &&
    Math.sign(state.steerAngle) !== 0 &&
    Math.sign(targetSteer) !== Math.sign(state.steerAngle);
  const returning = Math.abs(targetSteer) < Math.abs(state.steerAngle);
  const countersteering = input.steer * state.slipAngle > 0.02;
  const speedTaper = clamp((Math.abs(vForward) - 8) / 37, 0, 1);
  let turnInRate = lerp(6.2, 3.2, speedTaper);
  if (state.surface === "gravel" || state.surface === "dirt" || state.surface === "grass") {
    turnInRate *= lerp(1, 0.78, clamp((Math.abs(vForward) - 6) / 10, 0, 1));
  }
  const rackRate =
    (countersteering ? 9.5 : returning ? 10 : reversingSteer ? 8.5 : turnInRate) *
    spec.steerRateScale;
  const steerDelta = clamp(targetSteer - state.steerAngle, -rackRate * stepDt, rackRate * stepDt);
  state.steerAngle += steerDelta;

  state.handbrakeLock = clamp(
    state.handbrakeLock + (input.handbrake ? 13 * spec.handbrakeScale : -6.5) * stepDt,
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
  if (gear !== state.gear && state.gear > 0 && gear > 0) {
    state.shiftTimer = spec.shiftSeconds;
    state.shiftDirection = gear > state.gear ? 1 : -1;
    if (gear < state.gear && pedal < 0.35 && speed > 8) {
      state.exhaustPop = Math.min(1, state.exhaustPop + 0.8);
    }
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
  // Exhaust pop is gated by revs so it feels earned: one burst on the
  // lift event itself, then a lower overrun simmer while the pedal
  // stays shut at high revs. It fades once back on power.
  if (liftEvent && revs > 0.38 && vForward > 10) {
    state.exhaustPop = Math.min(1, state.exhaustPop + 0.85);
  } else if (pedal < 0.08 && revs > 0.42 && vForward > 14) {
    state.exhaustPop = Math.min(0.6, state.exhaustPop + stepDt * 2.4);
  } else {
    state.exhaustPop = Math.max(0, state.exhaustPop - stepDt * 3.2);
  }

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
  state.loadTransfer = lerp(state.loadTransfer, transferDemand, 1 - Math.exp(-stepDt * 12));
  const frontLoad = clamp(spec.frontWeight - state.loadTransfer, 0.3, 0.68);
  const rearLoad = 1 - frontLoad;

  // Drive split. Rear-drive cars send nothing forward; the all-wheel-drive
  // car shifts torque rearward as it starts to slide. Braking is front biased.
  let frontShare = 0;
  if (driveDemand > 0.01 && spec.driveFrontShare > 0) {
    frontShare = clamp(spec.driveFrontShare - state.skid * 0.1, 0.24, 0.45);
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
  const denom = Math.max(3, Math.abs(vForward));
  const alphaFront = Math.atan2(vSide + frontAxle * state.yawRate, denom) - state.steerAngle;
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
  const tractionScale = 1.2 - state.skid * 0.22;
  const axleCapacity = (load: number, axleGrip: number, driveForce: number) => {
    const base = gripBase * load * axleGrip * tractionScale;
    const used = Math.abs(driveForce) * 0.62;
    return Math.sqrt(Math.max(Math.pow(base * 0.38, 2), base * base - used * used));
  };
  const frontCapacity = axleCapacity(frontLoad, spec.frontGripScale, driveFront);
  const rearCapacity = axleCapacity(rearLoad, spec.rearGripScale, driveRear);
  const stiffness =
    surface.stiffness *
    (state.surface === "gravel" || state.surface === "dirt" ? 1 - state.skid * 0.18 : 1);
  const falloffAmount = 1.25 - spec.stability * 0.55;
  const falloff = (alpha: number, amount: number) => {
    const a = Math.abs(alpha);
    const fade = clamp((a - 0.15) / 0.42, 0, 1);
    return 1 - amount * falloffAmount * fade;
  };
  // Rear tyres run stiffer than fronts: that balance is what keeps the
  // car stable in fast sweepers instead of winding itself into a slide.
  // The front axle is a little less soft than before so turn in answers
  // before the rear lets go, and a lift unloads the rear a touch.
  let forceFront =
    -frontCapacity * Math.tanh(stiffness * 0.84 * alphaFront) * falloff(alphaFront, 0.24);
  let forceRear =
    -rearCapacity * Math.tanh(stiffness * 1.28 * alphaRear) * falloff(alphaRear, 0.12);
  forceFront *= 1 + state.liftOff * 0.03;
  forceRear *= (1 - state.liftOff * 0.045) *
    (1 - state.handbrakeLock * Math.min(0.9, 0.88 * spec.handbrakeScale));

  const lateralAccel = forceFront + forceRear + bankAccel;
  const inertiaFactor = clamp(spec.inertia / spec.massKg, 0.9, 1.9) * 0.84;
  const yawAccel = (frontAxle * forceFront - rearAxle * forceRear) / inertiaFactor;

  // Body frame integration. The rotational terms are what let velocity lag
  // behind the nose in a drift instead of gluing the car to its heading.
  const dvForward = longitudinal + state.yawRate * vSide;
  const dvSide = lateralAccel - state.yawRate * vForward;
  vForward += dvForward * stepDt;
  vSide += dvSide * stepDt;
  state.yawRate += yawAccel * stepDt;
  // Yaw damping: stronger while countersteering or past a recoverable slip
  // angle, weaker for loose cars so a held drift stays alive.
  let yawDamping = speed < 3 ? 5.5 : 0.55 + spec.stability * 0.45;
  // Extra settle at high speed while gripping, so a binary key tap does
  // not leave the nose hunting. It fades out in a slide, where the
  // countersteer and excess slip terms below own the damping.
  if (state.skid < 0.3 && !countersteering) {
    yawDamping += clamp((Math.abs(vForward) - 30) / 70, 0, 0.32);
  }
  if (countersteering && !input.handbrake) yawDamping += 0.9;
  const excessSlip = Math.max(0, Math.abs(state.slipAngle) - 0.5);
  if (excessSlip > 0 && !input.handbrake) yawDamping += excessSlip * 2.4;
  state.yawRate *= Math.exp(-stepDt * yawDamping);
  state.yawRate = clamp(state.yawRate, -3.2, 3.2);

  if (speed < 2.2 && pedal < 0.05 && brakePedal < 0.05) {
    vForward *= Math.exp(-stepDt * 5);
    vSide *= Math.exp(-stepDt * 8);
    if (Math.abs(vForward) < 0.03) vForward = 0;
    if (Math.abs(vSide) < 0.03) vSide = 0;
  }

  const skidTarget = clamp(
    Math.max(0, Math.abs(alphaRear) - 0.1) * 2.4 +
      state.handbrakeLock * clamp(speed / 18, 0, 1) * spec.handbrakeScale,
    0,
    1
  );
  const skidRate = skidTarget > state.skid ? 5.5 : 1.3;
  state.skid = lerp(state.skid, skidTarget, 1 - Math.exp(-stepDt * skidRate));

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

  // Analytic corridor collision following the spline. Runoff is allowed,
  // barriers and cliffs are not. Contact kills outward velocity, not all speed.
  const afterQuery = queryTrack(state.x, state.z, state.stationIndex);
  state.contact = false;
  state.contactSpeed = 0;
  let lateral = afterQuery.lateral;
  const limit = afterQuery.sample.corridorHalf;
  if (Math.abs(lateral) > limit) {
    const sign = Math.sign(lateral);
    const excess = Math.abs(lateral) - limit;
    state.x -= afterQuery.sample.nx * sign * excess;
    state.z -= afterQuery.sample.nz * sign * excess;
    const outward = (state.vx * afterQuery.sample.nx + state.vz * afterQuery.sample.nz) * sign;
    if (outward > 0) {
      state.vx -= afterQuery.sample.nx * sign * outward * 1.18;
      state.vz -= afterQuery.sample.nz * sign * outward * 1.18;
      state.contactSpeed = outward;
    }
    state.contact = true;
    state.yawRate *= 0.55 * clamp(1500 / spec.massKg, 0.8, 1.05);
    state.skid = Math.min(state.skid, 0.25);
    lateral = sign * limit;
  }
  state.station = afterQuery.station;
  state.stationIndex = afterQuery.index;
  state.lateral = lateral;
  state.surface = surfaceAtFraction(state.station / TRACK_LENGTH, lateral);
  state.y = heightOnTrack(afterQuery.sample, lateral);
  state.forwardSpeed = state.vx * nextFx + state.vz * nextFz;
  state.sideSpeed = state.vx * nextRx + state.vz * nextRz;
  state.slipAngle = Math.atan2(state.sideSpeed, Math.max(2.5, Math.abs(state.forwardSpeed)));
  state.topSpeedKmh = Math.max(state.topSpeedKmh, Math.max(0, state.forwardSpeed) * 3.6);

  // Four corner suspension travel is visual and audio feedback. It is
  // derived analytically from banking, slope, load transfer, and surface
  // roughness at the station, which keeps the step to two track queries.
  const roughness =
    state.surface === "grass" ? 0.028 : state.surface === "gravel" || state.surface === "dirt" ? 0.02 : 0.006;
  const roll = clamp(state.yawRate * Math.abs(vForward) * 0.0016, -0.05, 0.05);
  const pitch = clamp(state.loadTransfer * 0.55, -0.05, 0.05);
  const halfTrack = spec.trackWidth / 2;
  const bankTilt = clamp(afterQuery.sample.bank * halfTrack * normalSide, -0.05, 0.05);
  for (let i = 0; i < 4; i++) {
    const front = i < 2;
    const left = i % 2 === 0;
    const bump = Math.sin(state.station * 2.7 + i * 1.93) * roughness * clamp(speed / 22, 0, 1);
    const target = clamp(
      (front ? pitch : -pitch) + (left ? roll + bankTilt : -roll - bankTilt) + bump,
      -0.09,
      0.09
    );
    state.suspension[i] = lerp(state.suspension[i], target, 1 - Math.exp(-stepDt * 14));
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
  out.wheelSpin = lerp(a.wheelSpin, b.wheelSpin, alpha);
  out.forwardSpeed = lerp(a.forwardSpeed, b.forwardSpeed, alpha);
  out.sideSpeed = lerp(a.sideSpeed, b.sideSpeed, alpha);
  out.slipAngle = lerp(a.slipAngle, b.slipAngle, alpha);
  out.skid = lerp(a.skid, b.skid, alpha);
  out.rpm = lerp(a.rpm, b.rpm, alpha);
  out.exhaustPop = lerp(a.exhaustPop, b.exhaustPop, alpha);
  out.wheelSlip = lerp(a.wheelSlip, b.wheelSlip, alpha);
  out.throttlePedal = lerp(a.throttlePedal, b.throttlePedal, alpha);
  out.brakePedal = lerp(a.brakePedal, b.brakePedal, alpha);
  out.engineLoad = lerp(a.engineLoad, b.engineLoad, alpha);
  out.shiftCutFactor = lerp(a.shiftCutFactor, b.shiftCutFactor, alpha);
  out.brakeBias = lerp(a.brakeBias, b.brakeBias, alpha);
  out.liftOff = lerp(a.liftOff, b.liftOff, alpha);
  out.boostLevel = lerp(a.boostLevel, b.boostLevel, alpha);
  for (let i = 0; i < 4; i++) out.suspension[i] = lerp(a.suspension[i], b.suspension[i], alpha);
  return out;
}

export { interpolateCar as interpolateCarState };
