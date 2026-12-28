import { getCarSpec, type CarId, type CarSpec } from "./cars.js";
import {
  createCarState,
  maxSteerLock,
  stepCar,
  SIM_STEP,
  type CarInput,
  type CarState
} from "./car.js";
import {
  ROAD_HALF_WIDTH,
  TRACK_LENGTH,
  TRACK_SAMPLES,
  sampleAtDistance,
  stationDelta,
  type SurfaceKind
} from "./track.js";

const clamp = (value: number, min: number, max: number) => Math.max(min, Math.min(max, value));

const SURFACE_GRIP: Record<SurfaceKind, number> = {
  asphalt: 1,
  concrete: 0.96,
  gravel: 0.72,
  dirt: 0.66,
  grass: 0.5
};

function sampleIndexAt(station: number): number {
  const wrapped = ((station % TRACK_LENGTH) + TRACK_LENGTH) % TRACK_LENGTH;
  return Math.floor((wrapped / TRACK_LENGTH) * TRACK_SAMPLES.length) % TRACK_SAMPLES.length;
}

/** Smoothed peak curvature magnitude around a station, cheap array reads only. */
function curvatureNear(station: number): {
  curvature: number; signed: number; surface: SurfaceKind; slope: number;
} {
  const count = TRACK_SAMPLES.length;
  const center = sampleIndexAt(station);
  let curvature = 0;
  let signed = 0;
  for (let offset = -3; offset <= 3; offset += 2) {
    const sample = TRACK_SAMPLES[(center + offset + count) % count];
    const magnitude = Math.abs(sample.curvature);
    if (magnitude > curvature) {
      curvature = magnitude;
      signed = sample.curvature;
    }
  }
  return {
    curvature,
    signed,
    surface: TRACK_SAMPLES[center].surface,
    slope: TRACK_SAMPLES[center].slope
  };
}

/**
 * Target speed for the road ahead. Scans the braking horizon and takes the
 * tightest corner speed, opened up by the distance available to brake for
 * it, so the car brakes once for a corner instead of sawing at the pedal.
 */
function targetSpeedAhead(state: CarState, spec: CarSpec, speed: number): number {
  const lateralBudget = 11.4 * spec.gripScale * (0.84 + spec.stability * 0.16);
  const baseBrakeDecel = 7.6 * spec.brakeScale;
  const topSpeed = (spec.topSpeedKmh / 3.6) * 0.97;
  const horizon = clamp(55 + speed * 3.4, 70, 240);
  let target = topSpeed;
  for (let distance = 0; distance <= horizon; distance += distance < 40 ? 8 : 16) {
    const ahead = curvatureNear(state.station + distance);
    const grip = SURFACE_GRIP[ahead.surface];
    const cornerSpeed = Math.sqrt((lateralBudget * grip) / Math.max(0.0008, ahead.curvature));
    // Mountain pass braking: gravity helps on the climb and fights the
    // brakes on the descent. Without this the AI carried flat road
    // braking points into a 20 percent plus downhill and arrived hot.
    const brakeDecel = Math.max(
      3.2,
      baseBrakeDecel + 9.81 * ahead.slope * 0.72
    );
    const reachable = Math.sqrt(
      cornerSpeed * cornerSpeed + 2 * brakeDecel * Math.max(0, distance - 5)
    );
    if (reachable < target) target = reachable;
  }
  // The surface under the car right now caps speed too, for the gravel and
  // dirt sectors where the centre line itself is loose.
  const here = curvatureNear(state.station + 6);
  const hereSpeed = Math.sqrt(
    (lateralBudget * SURFACE_GRIP[here.surface]) / Math.max(0.0008, here.curvature)
  );
  target = Math.min(target, Math.max(hereSpeed, 13));
  return clamp(target, 12.5, topSpeed);
}

/**
 * One AI input frame for a car on the circuit. Pure pursuit steering to a
 * lookahead point on a mild racing line, curvature based speed target with
 * braking, throttle discipline mid corner, and countersteer when the tail
 * steps out. Stateless and deterministic: same state, same input.
 */
export function aiInputForCar(
  state: CarState,
  specOrId?: CarSpec | CarId | string
): CarInput {
  const spec = specOrId !== undefined ? getCarSpec(specOrId as CarSpec) : getCarSpec(state.carId);
  const speed = Math.max(0, state.forwardSpeed);
  const targetSpeed = targetSpeedAhead(state, spec, speed);

  // Pure pursuit lookahead, longer at speed so the line stays calm.
  const lookahead = clamp(7 + speed * 0.5, 9, 38);
  const ahead = curvatureNear(state.station + lookahead);
  // Mild racing line: lean toward the inside of the coming corner.
  const lineOffset = clamp(ahead.signed * 150, -1.9, 1.9);
  const target = sampleAtDistance(state.station + lookahead);
  const targetX = target.x + target.nx * lineOffset;
  const targetZ = target.z + target.nz * lineOffset;

  const fx = Math.cos(state.yaw);
  const fz = Math.sin(state.yaw);
  const rx = -fz;
  const rz = fx;
  const dx = targetX - state.x;
  const dz = targetZ - state.z;
  const localForward = dx * fx + dz * fz;
  const localSide = dx * rx + dz * rz;
  const distance = Math.max(4, Math.hypot(localForward, localSide));
  const alpha = Math.atan2(localSide, Math.max(1, localForward));
  let desiredSteerAngle = Math.atan2(2 * spec.wheelbase * Math.sin(alpha), distance);

  // Yaw rate damping against the rate the road ahead actually asks for.
  const desiredYawRate = speed * ahead.signed;
  desiredSteerAngle += clamp(desiredYawRate - state.yawRate, -0.9, 0.9) * 0.04;

  const lock = Math.max(0.06, maxSteerLock(speed, Math.sign(desiredSteerAngle) || 1, state.slipAngle, spec));
  let steer = clamp(desiredSteerAngle / lock, -1, 1);

  // Countersteer in a slide: point the front wheels along the velocity
  // vector, blended in early as slip grows, because the pedal and lift
  // tuning now rotates the car sooner on a lift.
  const slip = state.slipAngle;
  if (Math.abs(slip) > 0.1 && speed > 6) {
    const counter = clamp(slip / lock, -1, 1);
    const blend = clamp((Math.abs(slip) - 0.1) / 0.26, 0, 0.92);
    steer = clamp(steer * (1 - blend) + counter * blend, -1, 1);
  }

  let throttle = 0;
  let brake = 0;
  if (speed > targetSpeed + 0.8) {
    brake = clamp((speed - targetSpeed) / 7, 0.18, 1);
  } else if (speed < targetSpeed - 0.4) {
    throttle = clamp((targetSpeed - speed) / 6, 0.3, 1);
  } else {
    throttle = 0.32;
  }
  // Throttle discipline: big steering or a sliding tail means feeding power
  // in gently, less so for the loose drift car which likes to be driven out.
  const steerLoad = Math.abs(steer);
  if (steerLoad > 0.4) throttle = Math.min(throttle, spec.driveFrontShare > 0 ? 0.7 : 0.5);
  if (Math.abs(slip) > 0.14) {
    throttle = Math.min(
      throttle,
      spec.id === "sakura-rz" ? 0.5 : spec.driveFrontShare > 0 ? 0.55 : 0.38
    );
    if (Math.abs(slip) > 0.22) brake = 0;
  }
  if (Math.abs(state.lateral) > ROAD_HALF_WIDTH) {
    // Off the road: lift and aim back at the centre line.
    throttle = Math.min(throttle, 0.22);
    brake = Math.min(brake, 0.5);
  }
  // Boost only on a clear straight with room to use it before the next
  // braking zone the speed scan already knows about.
  const straightAhead = curvatureNear(state.station + 55).curvature < 0.0045;
  const nitro =
    straightAhead &&
    speed > 24 &&
    targetSpeed > speed + 11 &&
    Math.abs(slip) < 0.08 &&
    Math.abs(state.lateral) < 3 &&
    state.nitroCooldown <= 0 &&
    state.nitroTime <= 0;

  return { steer, throttle, brake, handbrake: false, nitro };
}

export interface BenchmarkResult {
  carId: CarId;
  time: number;
  finished: boolean;
  contacts: number;
  offroadSeconds: number;
  topSpeedKmh: number;
  distance: number;
}

/**
 * Deterministic full lap benchmark: the AI drives one lap from the start
 * line at the fixed sim step. Contacts count barrier hits, offroad time
 * counts seconds with the car centre beyond the road edge.
 */
export function benchmarkLap(
  specOrId?: CarSpec | CarId | string,
  maxSeconds = 150
): BenchmarkResult {
  const spec = specOrId !== undefined ? getCarSpec(specOrId as CarSpec) : getCarSpec();
  const car = createCarState(spec);
  let time = 0;
  let progress = 0;
  let previousStation = car.station;
  let contacts = 0;
  let wasContact = false;
  let offroadSeconds = 0;
  const maxSteps = Math.round(maxSeconds / SIM_STEP);
  for (let step = 0; step < maxSteps; step++) {
    const input = aiInputForCar(car, spec);
    stepCar(car, input, SIM_STEP, spec);
    time += SIM_STEP;
    progress += Math.max(0, stationDelta(previousStation, car.station));
    previousStation = car.station;
    if (car.contact && !wasContact) contacts++;
    wasContact = car.contact;
    if (Math.abs(car.lateral) > ROAD_HALF_WIDTH) offroadSeconds += SIM_STEP;
    if (progress >= TRACK_LENGTH - 1) break;
  }
  return {
    carId: spec.id,
    time,
    finished: progress >= TRACK_LENGTH - 1,
    contacts,
    offroadSeconds,
    topSpeedKmh: car.topSpeedKmh,
    distance: progress
  };
}
