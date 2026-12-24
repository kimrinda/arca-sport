import { queryTrack, sampleAtDistance, startPose, type SurfaceKind } from "./track.js";

export interface CarInput {
  steer: number;
  throttle: number;
  brake: number;
  handbrake: boolean;
  nitro: boolean;
}

export interface CarState {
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
const WHEELBASE = 2.72;
const FRONT_AXLE = 1.32;
const REAR_AXLE = WHEELBASE - FRONT_AXLE;
const GRAVITY = 9.81;

const SURFACE = {
  asphalt: { mu: 1.62, drag: 0.16, stiffness: 15.5 },
  concrete: { mu: 1.52, drag: 0.18, stiffness: 14.8 },
  gravel: { mu: 1.28, drag: 0.52, stiffness: 11.8 },
  dirt: { mu: 1.16, drag: 0.68, stiffness: 10.8 },
  grass: { mu: 0.82, drag: 1.7, stiffness: 8.5 }
} as const;

const clamp = (value: number, min: number, max: number) => Math.max(min, Math.min(max, value));
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;

export function createCarState(): CarState {
  const pose = startPose();
  return {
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
    rpm: 1100,
    nitroTime: 0,
    nitroCooldown: 0,
    nitroActive: false,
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

export function resetCarToStation(state: CarState, station: number): void {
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
  state.station = ((station % 100000) + 100000) % 100000;
  const query = queryTrack(state.x, state.z, -1);
  state.station = query.station;
  state.stationIndex = query.index;
  state.lateral = query.lateral;
  state.surface = query.surface;
  state.contact = false;
  state.contactSpeed = 0;
  state.nitroTime = 0;
  state.nitroActive = false;
}

export function maxSteerLock(speed: number, steerInput: number, slipAngle: number): number {
  const base = 0.10 + 0.46 / (1 + Math.pow(Math.abs(speed) / 9.5, 2));
  const opposite = steerInput * slipAngle < -0.02;
  return opposite ? Math.min(0.68, base + 0.24) : base;
}

function updatePowertrain(state: CarState, input: CarInput): void {
  const speed = Math.abs(state.forwardSpeed);
  const gearSpeeds = [0, 15, 24, 35, 48, 63, 82];
  if (state.forwardSpeed < -0.4) state.gear = -1;
  else {
    state.gear = 1;
    while (state.gear < 6 && speed > gearSpeeds[state.gear]) state.gear++;
  }
  const low = state.gear <= 1 ? 0 : gearSpeeds[state.gear - 1];
  const high = state.gear === -1 ? 12 : gearSpeeds[state.gear];
  const ratio = clamp((speed - low) / Math.max(1, high - low), 0, 1);
  const target = 1150 + ratio * 6100 + input.throttle * 450;
  state.rpm = lerp(state.rpm, target, 0.18);
}

export function stepCar(state: CarState, rawInput: CarInput, dt = SIM_STEP): CarState {
  const input: CarInput = {
    steer: clamp(rawInput.steer, -1, 1),
    throttle: clamp(rawInput.throttle, 0, 1),
    brake: clamp(rawInput.brake, 0, 1),
    handbrake: rawInput.handbrake,
    nitro: rawInput.nitro
  };

  const beforeQuery = queryTrack(state.x, state.z, state.stationIndex);
  state.station = beforeQuery.station;
  state.stationIndex = beforeQuery.index;
  state.lateral = beforeQuery.lateral;
  state.surface = beforeQuery.surface;
  const surface = SURFACE[state.surface];

  const fx = Math.cos(state.yaw);
  const fz = Math.sin(state.yaw);
  const rx = -fz;
  const rz = fx;
  let vForward = state.vx * fx + state.vz * fz;
  let vSide = state.vx * rx + state.vz * rz;
  const speed = Math.hypot(vForward, vSide);
  state.slipAngle = Math.atan2(vSide, Math.max(2.5, Math.abs(vForward)));

  // Steering rack: fast return and countersteer, calmer turn in at speed.
  const lock = maxSteerLock(vForward, input.steer, state.slipAngle);
  const targetSteer = input.steer * lock;
  const reversingSteer = Math.sign(targetSteer) !== 0 && Math.sign(state.steerAngle) !== 0 && Math.sign(targetSteer) !== Math.sign(state.steerAngle);
  const returning = Math.abs(targetSteer) < Math.abs(state.steerAngle);
  const countersteering = input.steer * state.slipAngle < -0.02;
  const rackRate = countersteering ? 4.8 : returning ? 4.2 : reversingSteer ? 3.8 : 2.65;
  const steerDelta = clamp(targetSteer - state.steerAngle, -rackRate * dt, rackRate * dt);
  state.steerAngle += steerDelta;

  state.handbrakeLock = clamp(state.handbrakeLock + (input.handbrake ? 13 : -7) * dt, 0, 1);

  // Longitudinal demand. The powertrain display is theatre, thrust is a
  // readable arcade power curve capped by the available tire budget.
  let longitudinal = 0;
  const reversing = vForward < -0.35;
  if (input.throttle > 0.01 && !input.handbrake) {
    const powerCurve = clamp(11.8 - Math.max(0, vForward) * 0.105, 3.4, 11.8);
    longitudinal += input.throttle * powerCurve;
  }
  if (input.brake > 0.01) {
    if (vForward > 0.45) {
      longitudinal -= input.brake * Math.min(13.5, surface.mu * GRAVITY * 0.92);
      state.reverseTimer = 0;
    } else {
      state.reverseTimer += dt;
      if (reversing || state.reverseTimer > 0.28) {
        longitudinal -= input.brake * clamp(5.2 - Math.abs(vForward) * 0.42, 0.8, 5.2);
      }
    }
  } else {
    state.reverseTimer = 0;
  }
  if (input.throttle < 0.05 && vForward > 1 && !input.handbrake) longitudinal -= 1.15;
  if (input.handbrake) longitudinal -= Math.sign(vForward) * Math.min(Math.abs(vForward) / dt, 4.8);

  state.nitroCooldown = Math.max(0, state.nitroCooldown - dt);
  if (input.nitro && !state.prevNitro && state.nitroCooldown <= 0 && state.nitroTime <= 0) {
    state.nitroTime = 2.0;
    state.nitroCooldown = 5.0;
  }
  state.prevNitro = input.nitro;
  state.nitroActive = state.nitroTime > 0;
  if (state.nitroActive) {
    state.nitroTime = Math.max(0, state.nitroTime - dt);
    longitudinal += clamp(13.5 - Math.max(0, vForward) * 0.22, 0, 13.5);
  }

  const slopeAlong = beforeQuery.sample.slope * (fx * beforeQuery.sample.tx + fz * beforeQuery.sample.tz);
  longitudinal -= GRAVITY * slopeAlong;
  longitudinal -= Math.sign(vForward) * surface.drag * (0.32 + Math.abs(vForward) * 0.035);
  longitudinal -= vForward * 0.012 + Math.sign(vForward) * vForward * vForward * 0.0016;

  const transferDemand = clamp(longitudinal * 0.006, -0.085, 0.055);
  state.loadTransfer = lerp(state.loadTransfer, transferDemand, 1 - Math.exp(-dt * 7));
  const frontLoad = clamp(0.49 - state.loadTransfer, 0.38, 0.60);
  const rearLoad = 1 - frontLoad;

  // Rear biased AWD split, more rear drive as the car starts to slide.
  const rearDriveShare = clamp(0.625 + state.skid * 0.085, 0.55, 0.72);
  const driveFront = longitudinal > 0 ? longitudinal * (1 - rearDriveShare) : longitudinal * 0.62;
  const driveRear = longitudinal > 0 ? longitudinal * rearDriveShare : longitudinal * 0.38;

  const denom = Math.max(3, Math.abs(vForward));
  const alphaFront = Math.atan2(vSide + FRONT_AXLE * state.yawRate, denom) - state.steerAngle;
  const alphaRear = Math.atan2(vSide - REAR_AXLE * state.yawRate, denom);
  state.rearSlipAngle = alphaRear;

  const tractionScale = 1.18 - state.skid * 0.20;
  const frontCapacity = Math.sqrt(Math.max(0, Math.pow(surface.mu * GRAVITY * frontLoad * tractionScale, 2) - driveFront * driveFront));
  const rearCapacity = Math.sqrt(Math.max(0, Math.pow(surface.mu * GRAVITY * rearLoad * tractionScale, 2) - driveRear * driveRear));
  const stiffness = surface.stiffness * (state.surface === "gravel" || state.surface === "dirt" ? 1 - state.skid * 0.18 : 1);
  const falloff = (alpha: number, amount: number) => {
    const a = Math.abs(alpha);
    const fade = clamp((a - 0.15) / 0.42, 0, 1);
    return 1 - amount * fade;
  };
  let forceFront = -frontCapacity * Math.tanh(stiffness * alphaFront) * falloff(alphaFront, 0.24);
  let forceRear = -rearCapacity * Math.tanh(stiffness * alphaRear) * falloff(alphaRear, 0.12);
  forceRear *= 1 - state.handbrakeLock * 0.85;

  const lateralAccel = forceFront + forceRear;
  const yawAccel = (FRONT_AXLE * forceFront - REAR_AXLE * forceRear) / 1.18;

  // Body frame integration. The rotational terms are what let velocity lag
  // behind the nose in a drift instead of gluing the car to its heading.
  const dvForward = longitudinal + state.yawRate * vSide;
  const dvSide = lateralAccel - state.yawRate * vForward;
  vForward += dvForward * dt;
  vSide += dvSide * dt;
  state.yawRate += yawAccel * dt;
  state.yawRate *= Math.exp(-dt * (speed < 3 ? 5.5 : 0.55));

  if (speed < 2.2 && input.throttle < 0.05 && input.brake < 0.05) {
    vForward *= Math.exp(-dt * 5);
    vSide *= Math.exp(-dt * 8);
    if (Math.abs(vForward) < 0.03) vForward = 0;
    if (Math.abs(vSide) < 0.03) vSide = 0;
  }

  const skidTarget = clamp(
    Math.max(0, Math.abs(alphaRear) - 0.10) * 2.4 + state.handbrakeLock * clamp(speed / 18, 0, 1),
    0,
    1
  );
  const skidRate = skidTarget > state.skid ? 5.5 : 1.45;
  state.skid = lerp(state.skid, skidTarget, 1 - Math.exp(-dt * skidRate));

  state.yaw += state.yawRate * dt;
  const nextFx = Math.cos(state.yaw);
  const nextFz = Math.sin(state.yaw);
  const nextRx = -nextFz;
  const nextRz = nextFx;
  state.vx = nextFx * vForward + nextRx * vSide;
  state.vz = nextFz * vForward + nextRz * vSide;
  state.x += state.vx * dt;
  state.z += state.vz * dt;
  state.forwardSpeed = vForward;
  state.sideSpeed = vSide;
  state.odometer += Math.hypot(state.vx, state.vz) * dt;
  state.wheelSpin += (vForward / 0.34) * dt * (input.handbrake ? 0.25 : 1);

  // Analytic corridor collision following the spline. Runoff is allowed,
  // barriers and cliffs are not. Contact kills outward velocity, not all speed.
  const afterQuery = queryTrack(state.x, state.z, state.stationIndex);
  state.contact = false;
  state.contactSpeed = 0;
  const limit = afterQuery.sample.corridorHalf;
  if (Math.abs(afterQuery.lateral) > limit) {
    const sign = Math.sign(afterQuery.lateral);
    const excess = Math.abs(afterQuery.lateral) - limit;
    state.x -= afterQuery.sample.nx * sign * excess;
    state.z -= afterQuery.sample.nz * sign * excess;
    const outward = (state.vx * afterQuery.sample.nx + state.vz * afterQuery.sample.nz) * sign;
    if (outward > 0) {
      state.vx -= afterQuery.sample.nx * sign * outward * 1.18;
      state.vz -= afterQuery.sample.nz * sign * outward * 1.18;
      state.contactSpeed = outward;
    }
    state.contact = true;
    state.yawRate *= 0.55;
    state.skid = Math.min(state.skid, 0.25);
  }

  const finalQuery = queryTrack(state.x, state.z, afterQuery.index);
  state.station = finalQuery.station;
  state.stationIndex = finalQuery.index;
  state.lateral = finalQuery.lateral;
  state.surface = finalQuery.surface;
  state.y = finalQuery.height;
  state.forwardSpeed = state.vx * nextFx + state.vz * nextFz;
  state.sideSpeed = state.vx * nextRx + state.vz * nextRz;
  state.slipAngle = Math.atan2(state.sideSpeed, Math.max(2.5, Math.abs(state.forwardSpeed)));

  // Four corner suspension travel is visual and audio feedback sampled from
  // the same road height field the ribbon uses.
  const corners: Array<[number, number]> = [
    [FRONT_AXLE, -0.78], [FRONT_AXLE, 0.78], [-REAR_AXLE, -0.78], [-REAR_AXLE, 0.78]
  ];
  for (let i = 0; i < 4; i++) {
    const [along, side] = corners[i];
    const cx = state.x + nextFx * along + nextRx * side;
    const cz = state.z + nextFz * along + nextRz * side;
    const q = queryTrack(cx, cz, state.stationIndex);
    const target = clamp((q.height - state.y) * 0.55, -0.09, 0.09);
    state.suspension[i] = lerp(state.suspension[i], target, 1 - Math.exp(-dt * 14));
  }

  updatePowertrain(state, input);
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
  out.skid = lerp(a.skid, b.skid, alpha);
  for (let i = 0; i < 4; i++) out.suspension[i] = lerp(a.suspension[i], b.suspension[i], alpha);
  return out;
}
