import assert from "node:assert/strict";
import { readFileSync, statSync } from "node:fs";
import test from "node:test";
import {
  bodyLateralExtent,
  cloneCarState,
  createCarState,
  maxSteerLock,
  resetCarState,
  resetCarToStation,
  sampleGroundPose,
  stepCar,
  type CarInput,
  type CarState
} from "../src/sim/car.js";
import { CAR_SPECS, DEFAULT_CAR_ID, getCarSpec, type CarId } from "../src/sim/cars.js";
import { aiInputForCar, benchmarkLap } from "../src/sim/driver.js";
import {
  DriftTracker,
  GhostRecorder,
  InputRecorder,
  LapTracker,
  decodeInputRecording,
  encodeInputRecording,
  sampleGhost,
  sortRunRecords,
  type InputFrame,
  type RunRecord
} from "../src/sim/race.js";
import {
  GOVERNOR_LEVELS,
  QUALITY_PROFILES,
  RenderGovernor,
  renderScaleForWidth
} from "../src/sim/quality.js";
import {
  MOUNTAIN_PASS,
  TRACK_LENGTH,
  TRACK_SAMPLES,
  mountainPassCliffSide,
  mountainPassWeight,
  queryTrack,
  sampleAtDistance,
  sampleIndexAtDistance
} from "../src/sim/track.js";
import { carViewInventory } from "../src/render/carView.js";
import { LoadingGate, evaluateLoading } from "../src/loadingState.js";

const idle: CarInput = { steer: 0, throttle: 0, brake: 0, handbrake: false, nitro: false };

function drive(seconds: number, input: Partial<CarInput>, mutate?: (t: number, input: CarInput) => void) {
  const car = createCarState();
  const current: CarInput = { ...idle, ...input };
  const steps = Math.round(seconds * 120);
  for (let i = 0; i < steps; i++) {
    mutate?.(i / 120, current);
    stepCar(car, current);
  }
  return car;
}

/**
 * Longitudinal dyno: the car is pinned to the start straight every step so
 * power, drag, gearing, and braking can be measured without the circuit.
 */
function dyno(
  carId: CarId,
  seconds: number,
  inputFor: (t: number, car: CarState) => CarInput,
  initialSpeed = 0
): CarState {
  const car = createCarState(carId);
  const start = sampleAtDistance(0);
  car.forwardSpeed = initialSpeed;
  const steps = Math.round(seconds * 120);
  for (let i = 0; i < steps; i++) {
    car.x = start.x;
    car.z = start.z;
    car.yaw = start.heading;
    car.stationIndex = 0;
    const v = car.forwardSpeed;
    car.vx = Math.cos(car.yaw) * v;
    car.vz = Math.sin(car.yaw) * v;
    car.sideSpeed = 0;
    car.yawRate = 0;
    stepCar(car, inputFor(i / 120, car), 1 / 120, carId);
  }
  return car;
}

test("track is a closed coastal circuit in the target length range", () => {
  assert.ok(TRACK_LENGTH > 2100 && TRACK_LENGTH < 2750, `length ${TRACK_LENGTH}`);
  const start = sampleAtDistance(0);
  const query = queryTrack(start.x, start.z, -1);
  assert.ok(Math.abs(query.lateral) < 0.5);
  assert.ok(query.station < 5 || query.station > TRACK_LENGTH - 5);
});

test("mountain pass climbs steep, crests high, and descends steep", () => {
  const elevations = TRACK_SAMPLES.map((sample) => sample.y);
  const minY = Math.min(...elevations);
  const maxY = Math.max(...elevations);
  assert.ok(minY < 3, `harbor elevation ${minY}`);
  assert.ok(maxY > 114 && maxY < 122, `pass crest ${maxY}`);
  // Smoothed grade over about 50 m, the scale a driver feels in the
  // pedal and brakes, not one spline sample spike.
  const spacing = TRACK_LENGTH / TRACK_SAMPLES.length;
  const halfWindow = Math.round(25 / spacing);
  let maxClimb = 0;
  let maxDescent = 0;
  for (let i = 0; i < TRACK_SAMPLES.length; i++) {
    const a = TRACK_SAMPLES[(i - halfWindow + TRACK_SAMPLES.length) % TRACK_SAMPLES.length];
    const b = TRACK_SAMPLES[(i + halfWindow) % TRACK_SAMPLES.length];
    const grade = (b.y - a.y) / Math.max(1, Math.hypot(b.x - a.x, b.z - a.z));
    maxClimb = Math.max(maxClimb, grade);
    maxDescent = Math.min(maxDescent, grade);
  }
  assert.ok(maxClimb > 0.17, `maximum climb grade ${maxClimb}`);
  assert.ok(maxDescent < -0.21, `maximum descent grade ${maxDescent}`);
  assert.ok(mountainPassWeight(0.43) > 0.95);
  assert.ok(mountainPassWeight(0.80) > 0.95);
  assert.equal(mountainPassWeight(0.05), 0);
  assert.ok(mountainPassCliffSide(0.43) > 0.9, "coffee cliff on positive lateral");
  assert.ok(mountainPassCliffSide(0.70) < -0.9, "coast cliff on negative lateral");
  const passLength = (MOUNTAIN_PASS.endFraction - MOUNTAIN_PASS.startFraction) * TRACK_LENGTH;
  assert.ok(passLength > 1250 && passLength < 1400, `pass length ${passLength}`);
  const hairpin = sampleAtDistance(TRACK_LENGTH * 0.605);
  assert.ok(hairpin.corridorHalf < 7.6, `hairpin corridor ${hairpin.corridorHalf}`);
  assert.ok(hairpin.y > 105, `hairpin elevation ${hairpin.y}`);
});

test("car roster has four distinct plausible specs", () => {
  assert.deepEqual(
    CAR_SPECS.map((spec) => spec.id),
    ["kaze-gt", "sakura-rz", "toro-v12", "mistral-w16"]
  );
  assert.equal(DEFAULT_CAR_ID, "kaze-gt");
  const distinct = (values: number[]) => new Set(values).size === values.length;
  assert.ok(distinct(CAR_SPECS.map((spec) => spec.powerHp)));
  assert.ok(distinct(CAR_SPECS.map((spec) => spec.weightKg)));
  assert.ok(distinct(CAR_SPECS.map((spec) => spec.topSpeedKmh)));
  assert.ok(distinct(CAR_SPECS.map((spec) => spec.handling)));
  assert.ok(distinct(CAR_SPECS.map((spec) => spec.drift)));
  assert.equal(new Set(CAR_SPECS.map((spec) => spec.name)).size, 4);
  for (const spec of CAR_SPECS) {
    assert.ok(spec.colors.length >= 6, `${spec.id} colors`);
    assert.equal(new Set(spec.colors.map((color) => color.hex)).size, spec.colors.length);
    assert.ok(spec.powerHp >= 350 && spec.powerHp <= 1250, `${spec.id} power`);
    assert.ok(spec.weightKg >= 1200 && spec.weightKg <= 2050, `${spec.id} weight`);
    assert.equal(spec.massKg, spec.weightKg);
    assert.ok(Math.abs(spec.frontAxle + spec.rearAxle - spec.wheelbase) < 0.01);
    assert.ok(Math.abs(spec.rearAxle / spec.wheelbase - spec.frontWeight) < 0.01);
    assert.ok(spec.gearSpeeds.length >= 6);
    for (let i = 1; i < spec.gearSpeeds.length; i++) {
      assert.ok(spec.gearSpeeds[i] > spec.gearSpeeds[i - 1], `${spec.id} gear ${i}`);
    }
    const topGearKmh = spec.gearSpeeds[spec.gearSpeeds.length - 1] * 3.6;
    assert.ok(Math.abs(topGearKmh - spec.topSpeedKmh) < 3, `${spec.id} top gear vs top speed`);
    assert.ok(spec.torqueCurve.length >= 5);
    assert.ok(spec.redline > spec.idleRpm);
  }
  const [kaze, sakura, toro, mistral] = CAR_SPECS;
  assert.ok(kaze.driveFrontShare > 0.25, "Kaze is all-wheel drive");
  assert.ok(mistral.driveFrontShare > 0.25, "Mistral is all-wheel drive");
  assert.equal(sakura.driveFrontShare, 0);
  assert.equal(toro.driveFrontShare, 0);
  assert.ok(mistral.weightKg > kaze.weightKg && mistral.powerHp > toro.powerHp);
  assert.ok(sakura.drift > mistral.drift && sakura.rearGripScale < mistral.rearGripScale);
  assert.ok(sakura.steerLockScale > kaze.steerLockScale);
  assert.equal(toro.cylinders, 12);
  assert.equal(mistral.cylinders, 16);
  assert.equal(toro.turbo, false);
  assert.ok(toro.powerHp > kaze.powerHp && toro.topSpeedKmh > kaze.topSpeedKmh);
  assert.ok(toro.brakeScale > sakura.brakeScale);
  assert.ok(toro.frontWeight < 0.45, "Toro weight sits behind the seats");
});

test("getCarSpec resolves ids and falls back to the default car", () => {
  assert.equal(getCarSpec().id, "kaze-gt");
  assert.equal(getCarSpec(null).id, "kaze-gt");
  assert.equal(getCarSpec("sakura-rz").name, "Sakura RZ");
  assert.equal(getCarSpec("not-a-car").id, "kaze-gt");
  assert.equal(getCarSpec(CAR_SPECS[3]).id, "mistral-w16");
});

test("car state creation, clone, and reset honour the selected car", () => {
  const fallback = createCarState();
  assert.equal(fallback.carId, "kaze-gt");
  const sakura = createCarState("sakura-rz");
  assert.equal(sakura.carId, "sakura-rz");
  assert.equal(sakura.rpm, getCarSpec("sakura-rz").idleRpm);
  const clone = cloneCarState(sakura);
  clone.suspension[0] = 0.5;
  assert.notEqual(sakura.suspension[0], 0.5);
  resetCarState(sakura, "toro-v12");
  assert.equal(sakura.carId, "toro-v12");
  assert.equal(sakura.forwardSpeed, 0);
  resetCarToStation(sakura, TRACK_LENGTH * 0.3, "mistral-w16");
  assert.equal(sakura.carId, "mistral-w16");
  assert.ok(Math.abs(sakura.lateral) < 0.25);
  // Stepping with an explicit spec switches the car in place.
  stepCar(sakura, { ...idle, throttle: 1 }, 1 / 120, "kaze-gt");
  assert.equal(sakura.carId, "kaze-gt");
  assert.ok(sakura.frontDriveShare > 0.25);
});

test("boost alias triggers nitro and both field names stay in sync", () => {
  const car = createCarState("sakura-rz");
  stepCar(car, { ...idle, throttle: 1, nitro: false, boost: true });
  assert.ok(car.nitroActive && car.boostActive);
  assert.ok(car.boostTime > 2 && car.boostTime <= getCarSpec("sakura-rz").boostDuration);
  assert.equal(car.boostCooldown, car.nitroCooldown);
  let activeSteps = 0;
  for (let i = 0; i < 120 * 4; i++) {
    stepCar(car, { ...idle, throttle: 1 });
    if (car.boostActive) activeSteps++;
    assert.equal(car.boostTime, car.nitroTime);
  }
  assert.ok(activeSteps > 120 * 2, `boost lasted ${activeSteps} steps`);
  assert.ok(!car.boostActive);
});

test("full throttle accelerates and braking stops the car", () => {
  const fast = drive(5, { throttle: 1 });
  assert.ok(fast.forwardSpeed > 24, `speed ${fast.forwardSpeed}`);
  assert.ok(fast.odometer > 70);
  for (let i = 0; i < 120 * 5 && fast.forwardSpeed > 1.2; i++) stepCar(fast, { ...idle, brake: 1 });
  assert.ok(fast.forwardSpeed <= 1.2, `braked speed ${fast.forwardSpeed}`);
  for (let i = 0; i < 120 * 2; i++) stepCar(fast, { ...idle, brake: 1 });
  assert.ok(fast.forwardSpeed < -2, `reverse speed ${fast.forwardSpeed}`);
});

test("steering lock is speed sensitive and countersteer gets bonus lock", () => {
  assert.ok(maxSteerLock(0, 1, 0) > maxSteerLock(30, 1, 0));
  // Countersteer points the wheels along the velocity vector, which is
  // the same sign as the slip angle in this sim.
  assert.ok(maxSteerLock(25, 1, 0.35) > maxSteerLock(25, -1, 0.35));
  assert.ok(maxSteerLock(25, -1, -0.35) > maxSteerLock(25, 1, -0.35));
  // The drift car carries more lock than the heavy GT.
  assert.ok(maxSteerLock(18, 1, 0, "sakura-rz") > maxSteerLock(18, 1, 0, "kaze-gt"));
});

test("right steering yaws right and left steering yaws left", () => {
  const right = drive(2.6, { throttle: 0.85 }, (t, input) => {
    input.steer = t > 1.4 && t < 2.3 ? 0.45 : 0;
  });
  const left = drive(2.6, { throttle: 0.85 }, (t, input) => {
    input.steer = t > 1.4 && t < 2.3 ? -0.45 : 0;
  });
  assert.ok(right.yaw > left.yaw + 0.25, `right ${right.yaw} left ${left.yaw}`);
  assert.ok(right.forwardSpeed > 15 && left.forwardSpeed > 15);
});

test("steering at a standstill turns only the wheels, never the body", () => {
  // Regression: the front slip angle used to be the steer angle
  // itself at zero speed, so saturated lateral force yawed the
  // parked car at about 0.62 rad/s with no throttle, sustained by
  // the side speed it created. Every car, handbrake on or off,
  // sawing the wheel left and right must leave yaw and position
  // untouched while the rack still reaches full lock.
  for (const spec of CAR_SPECS) {
    for (const handbrake of [false, true]) {
      const car = createCarState(spec.id);
      const yaw0 = car.yaw;
      const x0 = car.x;
      const z0 = car.z;
      let peakYawRate = 0;
      for (let i = 0; i < 480; i++) {
        const steer = Math.floor(i / 60) % 2 ? -1 : 1;
        stepCar(car, { ...idle, steer, handbrake }, 1 / 120, spec.id);
        peakYawRate = Math.max(peakYawRate, Math.abs(car.yawRate));
      }
      assert.ok(Math.abs(car.yaw - yaw0) < 0.001,
        `${spec.id} handbrake ${handbrake} standstill yaw ${car.yaw - yaw0}`);
      assert.ok(peakYawRate < 0.001,
        `${spec.id} handbrake ${handbrake} standstill yaw rate ${peakYawRate}`);
      assert.ok(Math.hypot(car.x - x0, car.z - z0) < 0.001,
        `${spec.id} handbrake ${handbrake} standstill moved`);
      assert.ok(Math.abs(car.steerAngle) > 0.4,
        `${spec.id} wheels still reach lock ${car.steerAngle}`);
      assert.equal(car.skid, 0, `${spec.id} standstill skid`);
    }
  }
  // Coasting to a stop at full lock must also stop rotating. The
  // old model kept yawing at 0.62 rad/s indefinitely from 5 km/h.
  const coast = createCarState("kaze-gt");
  coast.vx = Math.cos(coast.yaw) * (5 / 3.6);
  coast.vz = Math.sin(coast.yaw) * (5 / 3.6);
  coast.forwardSpeed = 5 / 3.6;
  const coastYaw0 = coast.yaw;
  for (let i = 0; i < 360; i++) stepCar(coast, { ...idle, steer: 1 }, 1 / 120, "kaze-gt");
  assert.ok(Math.abs(coast.yaw - coastYaw0) < 0.1,
    `coast to stop yaw ${coast.yaw - coastYaw0}`);
  assert.ok(Math.abs(coast.yawRate) < 0.001, `coast residual yaw rate ${coast.yawRate}`);
  assert.ok(Math.abs(coast.forwardSpeed) < 0.01, `coast residual speed ${coast.forwardSpeed}`);
});

test("yaw rate and turn radius follow road speed at low speed", () => {
  // Pinned speed magnitude, full lock, no throttle: yaw must match
  // the geometric bicycle radius, wheelbase over tan(lock), at
  // crawl and town speed instead of spinning tighter than geometry.
  const spec = getCarSpec("kaze-gt");
  const radii = new Map<number, number>();
  for (const kmh of [5, 30]) {
    const v = kmh / 3.6;
    const { car, pin } = pinnedSteer("kaze-gt", v);
    for (let i = 0; i < 180; i++) {
      pin();
      stepCar(car, { ...idle, steer: 1 }, 1 / 120, "kaze-gt");
    }
    const radius = Math.abs(car.forwardSpeed / car.yawRate);
    const geometric = spec.wheelbase / Math.tan(maxSteerLock(v, 1, 0, "kaze-gt"));
    radii.set(kmh, radius);
    assert.ok(radius > geometric * 0.75 && radius < geometric * 1.25,
      `${kmh} km/h radius ${radius} geometric ${geometric}`);
    assert.ok(car.yawRate > 0, `${kmh} km/h yaw sign ${car.yawRate}`);
  }
  assert.ok(radii.get(30)! > radii.get(5)!, "lock shrinks with speed, radius grows");
  // At 100 km/h a moderate steer input is a calm, wide, gripped arc.
  const fast = pinnedSteer("kaze-gt", 100 / 3.6);
  for (let i = 0; i < 180; i++) {
    fast.pin();
    stepCar(fast.car, { ...idle, steer: 0.35 }, 1 / 120, "kaze-gt");
  }
  const fastRadius = Math.abs(fast.car.forwardSpeed / fast.car.yawRate);
  assert.ok(fastRadius > 45 && fastRadius < 85, `100 km/h radius ${fastRadius}`);
  assert.ok(Math.abs(fast.car.slipAngle) < 0.05, `100 km/h slip ${fast.car.slipAngle}`);
});

test("reverse steering yaws opposite to forward steering", () => {
  // Wheels pointed right while rolling backwards swing the nose
  // left. The old slip angle kept the forward sign in reverse, so
  // the car yawed right while reversing right.
  const forward = pinnedSteer("kaze-gt", 10 / 3.6);
  const reverse = pinnedSteer("kaze-gt", -10 / 3.6);
  for (let i = 0; i < 180; i++) {
    forward.pin();
    stepCar(forward.car, { ...idle, steer: 1 }, 1 / 120, "kaze-gt");
    reverse.pin();
    stepCar(reverse.car, { ...idle, steer: 1 }, 1 / 120, "kaze-gt");
  }
  assert.ok(forward.car.yawRate > 0.3, `forward yaw rate ${forward.car.yawRate}`);
  assert.ok(reverse.car.yawRate < -0.3, `reverse yaw rate ${reverse.car.yawRate}`);
  const reverseRadius = Math.abs(reverse.car.forwardSpeed / reverse.car.yawRate);
  assert.ok(reverseRadius > 3.8 && reverseRadius < 6.2,
    `reverse radius ${reverseRadius}`);
});

function driftRun(carId: CarId, holdGain: number, holdThrottle: number, seconds: number) {
  const spec = getCarSpec(carId);
  const car = createCarState(carId);
  const sample = sampleAtDistance(TRACK_LENGTH * 0.06);
  car.x = sample.x - sample.nx * 3.5;
  car.z = sample.z - sample.nz * 3.5;
  car.yaw = sample.heading;
  car.stationIndex = sampleIndexAtDistance(TRACK_LENGTH * 0.06);
  let peakSlip = 0;
  let sustainSlipSum = 0;
  let sustainSteps = 0;
  let peakSkid = 0;
  const steps = Math.round(seconds * 120);
  for (let i = 0; i < steps; i++) {
    const t = i / 120;
    let input: CarInput;
    if (t < 1.6) input = { ...idle, throttle: 1 };
    else if (t < 1.92) input = { ...idle, throttle: 0.3, steer: 0.8, handbrake: true };
    else {
      input = {
        ...idle,
        throttle: holdThrottle,
        steer: Math.max(-1, Math.min(1, car.slipAngle * holdGain))
      };
    }
    stepCar(car, input, 1 / 120, spec);
    if (t >= 1.6) peakSlip = Math.max(peakSlip, Math.abs(car.slipAngle));
    if (t >= 2.0 && t < 2.6) {
      sustainSlipSum += Math.abs(car.slipAngle);
      sustainSteps++;
    }
    peakSkid = Math.max(peakSkid, car.skid);
  }
  return { car, peakSlip, sustainMeanSlip: sustainSteps ? sustainSlipSum / sustainSteps : 0, peakSkid };
}

test("handbrake initiates a drift every car can catch", () => {
  for (const spec of CAR_SPECS) {
    const throttle = spec.driveFrontShare > 0 ? 0.65 : 0.38;
    const { car, peakSlip } = driftRun(spec.id, 2.0, throttle, 2.7);
    assert.ok(peakSlip > 0.2, `${spec.id} peak slip ${peakSlip}`);
    assert.ok(peakSlip < 0.75, `${spec.id} peak slip ${peakSlip} is a spin, not a drift`);
    assert.ok(Math.abs(car.slipAngle) < 0.12, `${spec.id} caught slip ${car.slipAngle}`);
    assert.ok(car.forwardSpeed > 10, `${spec.id} speed after catch ${car.forwardSpeed}`);
    assert.ok(Number.isFinite(car.x + car.z + car.yaw));
  }
});

test("the drift car can hold a slide on balanced countersteer", () => {
  const { car, peakSlip } = driftRun("sakura-rz", 0.5, 0.8, 2.9);
  assert.ok(peakSlip > 0.3, `peak slip ${peakSlip}`);
  assert.ok(Math.abs(car.slipAngle) > 0.25, `held slip ${car.slipAngle}`);
  assert.ok(car.forwardSpeed > 8, `held speed ${car.forwardSpeed}`);
});

test("skid saturates in a held drift and feedback skid releases faster", () => {
  for (const spec of CAR_SPECS) {
    const throttle = spec.driveFrontShare > 0 ? 0.65 : 0.38;
    const { peakSkid, sustainMeanSlip } = driftRun(spec.id, 2.0, throttle, 2.7);
    assert.ok(peakSkid > 0.55, `${spec.id} peak skid ${peakSkid} never saturates`);
    assert.ok(sustainMeanSlip > 0.03, `${spec.id} sustain slip ${sustainMeanSlip} collapsed`);
  }
  const car = createCarState("sakura-rz");
  car.skid = 1;
  car.feedbackSkid = 1;
  for (let i = 0; i < 60; i++) stepCar(car, { ...idle, throttle: 0.5 });
  assert.ok(car.feedbackSkid < car.skid, `feedback ${car.feedbackSkid} physics ${car.skid}`);
});

test("grass has less grip and more drag than asphalt", () => {
  const asphalt = createCarState();
  const grass = createCarState();
  const start = sampleAtDistance(0);
  grass.x = start.x + start.nx * 7.6;
  grass.z = start.z + start.nz * 7.6;
  grass.yaw = start.heading;
  for (let i = 0; i < 150; i++) {
    stepCar(asphalt, { ...idle, throttle: 1 });
    stepCar(grass, { ...idle, throttle: 1 });
  }
  assert.equal(grass.surface, "grass");
  assert.ok(asphalt.forwardSpeed > grass.forwardSpeed + 0.8, `${asphalt.forwardSpeed} vs ${grass.forwardSpeed}`);
});

test("corridor collision keeps the car inside the barrier", () => {
  const car = createCarState();
  const start = sampleAtDistance(0);
  car.x = start.x + start.nx * 20;
  car.z = start.z + start.nz * 20;
  car.yaw = start.heading;
  car.vx = start.nx * 18;
  car.vz = start.nz * 18;
  let sawContact = false;
  for (let i = 0; i < 240; i++) {
    stepCar(car, idle);
    sawContact ||= car.contact;
    assert.ok(Math.abs(car.lateral) <= 9.05, `lateral ${car.lateral}`);
  }
  assert.ok(sawContact);
});

test("recover resets to the spline center", () => {
  const car = drive(2, { throttle: 1, steer: 0.5 });
  resetCarToStation(car, TRACK_LENGTH * 0.62);
  assert.ok(Math.abs(car.lateral) < 0.25);
  assert.ok(Math.abs(car.forwardSpeed) < 0.01);
  assert.ok(Math.abs(car.station / TRACK_LENGTH - 0.62) < 0.01);
});

test("dyno top speed ordering matches the spec sheet", () => {
  const tops = new Map<CarId, number>();
  for (const spec of CAR_SPECS) {
    const car = dyno(spec.id, 25, () => ({ ...idle, throttle: 1 }));
    const kmh = car.forwardSpeed * 3.6;
    tops.set(spec.id, kmh);
    assert.ok(kmh > spec.topSpeedKmh * 0.9, `${spec.id} dyno ${kmh} vs spec ${spec.topSpeedKmh}`);
    assert.ok(kmh < spec.topSpeedKmh * 1.03, `${spec.id} dyno ${kmh} overshoots spec`);
    assert.equal(car.gear, spec.gearSpeeds.length);
    assert.ok(car.rpm <= spec.redline && car.rpm > spec.redline * 0.8, `${spec.id} rpm ${car.rpm}`);
  }
  assert.ok((tops.get("mistral-w16") as number) > (tops.get("toro-v12") as number));
  assert.ok((tops.get("toro-v12") as number) > (tops.get("kaze-gt") as number));
  assert.ok((tops.get("kaze-gt") as number) > (tops.get("sakura-rz") as number));
});

test("braking distance ordering rewards the strong brakes", () => {
  const distances = new Map<CarId, number>();
  for (const spec of CAR_SPECS) {
    let distance = 0;
    dyno(
      spec.id,
      8,
      (_t, car) => {
        if (car.forwardSpeed > 0.5) distance += car.forwardSpeed / 120;
        return { ...idle, brake: 1 };
      },
      40
    );
    distances.set(spec.id, distance);
  }
  const toro = distances.get("toro-v12") as number;
  const mistral = distances.get("mistral-w16") as number;
  const kaze = distances.get("kaze-gt") as number;
  const sakura = distances.get("sakura-rz") as number;
  assert.ok(mistral < toro && toro < kaze && kaze < sakura, JSON.stringify([...distances]));
  assert.ok(sakura - mistral > 8, `spread ${sakura - toro}`);
});

test("all-wheel drive launches clean while rear drive spins up", () => {
  // Pedals ramp inside the sim, so launch slip is measured over the
  // first second of full throttle rather than the first step.
  const launch = (carId: CarId) => {
    const car = createCarState(carId);
    let peakSlip = 0;
    for (let i = 0; i < 120; i++) {
      stepCar(car, { ...idle, throttle: 1 });
      peakSlip = Math.max(peakSlip, car.wheelSlip);
    }
    return { car, peakSlip };
  };
  const kaze = launch("kaze-gt");
  assert.ok(kaze.car.frontDriveShare > 0.25, `front share ${kaze.car.frontDriveShare}`);
  const toro = launch("toro-v12");
  assert.equal(toro.car.frontDriveShare, 0);
  assert.ok(toro.peakSlip > kaze.peakSlip, `slip ${toro.peakSlip} vs ${kaze.peakSlip}`);
  for (const spec of CAR_SPECS) {
    if (spec.driveFrontShare === 0) {
      const car = createCarState(spec.id);
      stepCar(car, { ...idle, throttle: 1 });
      assert.equal(car.frontDriveShare, 0, `${spec.id} must not drive the front axle`);
    }
  }
  const kazeLaunch = dyno("kaze-gt", 1, () => ({ ...idle, throttle: 1 }));
  const sakuraLaunch = dyno("sakura-rz", 1, () => ({ ...idle, throttle: 1 }));
  assert.ok(kazeLaunch.forwardSpeed > sakuraLaunch.forwardSpeed + 0.5);
});

test("gear changes cut thrust briefly and lift-off pops the exhaust", () => {
  let sawShift = false;
  let maxGear = 1;
  const car = dyno("mistral-w16", 6, (_t, state) => {
    if (state.shiftTimer > 0) sawShift = true;
    maxGear = Math.max(maxGear, state.gear);
    return { ...idle, throttle: 1 };
  });
  assert.ok(sawShift, "shift timer never ran");
  assert.ok(maxGear >= 4, `reached gear ${maxGear}`);
  assert.ok(car.forwardSpeed > 35);
  // Lift off after a loaded pull: stored exhaust energy pops.
  let peakPop = 0;
  dyno("mistral-w16", 7.2, (t, state) => {
    if (t >= 6) peakPop = Math.max(peakPop, state.exhaustPop);
    return { ...idle, throttle: t >= 6 ? 0 : 1 };
  });
  assert.ok(peakPop > 0.1, `exhaust pop ${peakPop}`);
});

test("AI input is deterministic for a given state", () => {
  const car = drive(3, { throttle: 1 });
  const first = aiInputForCar(car);
  const second = aiInputForCar(cloneCarState(car));
  assert.deepEqual(first, second);
  assert.ok(Math.abs(first.steer) <= 1 && first.throttle >= 0 && first.brake >= 0);
});

const benchmarks = CAR_SPECS.map((spec) => benchmarkLap(spec));

test("AI drives a full clean lap in every car", () => {
  for (const result of benchmarks) {
    assert.ok(result.finished, `${result.carId} did not finish`);
    assert.ok(result.time < 90, `${result.carId} lap ${result.time}`);
    assert.ok(result.contacts <= 2, `${result.carId} contacts ${result.contacts}`);
    assert.ok(result.offroadSeconds < 4, `${result.carId} offroad ${result.offroadSeconds}`);
    assert.ok(Math.abs(result.distance - TRACK_LENGTH) < 2, `${result.carId} distance`);
    assert.ok(result.topSpeedKmh > 190, `${result.carId} top ${result.topSpeedKmh}`);
  }
  const byId = new Map(benchmarks.map((result) => [result.carId, result]));
  assert.ok((byId.get("toro-v12")?.time as number) < (byId.get("sakura-rz")?.time as number));
  assert.ok((byId.get("kaze-gt")?.time as number) < (byId.get("sakura-rz")?.time as number));
  // Same car, same lap, bit for bit.
  const repeat = benchmarkLap("kaze-gt");
  assert.equal(repeat.time, byId.get("kaze-gt")?.time);
  assert.equal(repeat.contacts, byId.get("kaze-gt")?.contacts);
});

test("lap tracker records sectors and a finished lap", () => {
  const tracker = new LapTracker();
  tracker.update(0.1, 0, 0, 1);
  for (let i = 1; i <= 900; i++) {
    const station = (i / 900) * TRACK_LENGTH % TRACK_LENGTH;
    tracker.update(0.1, station, 25, 1);
  }
  assert.equal(tracker.state.lap, 2);
  assert.ok(tracker.state.lastLap !== null && tracker.state.lastLap > 80);
  assert.ok(tracker.state.bestLap !== null);
});

test("drift scoring rewards angle speed and linked direction changes", () => {
  const tracker = new DriftTracker();
  for (let i = 0; i < 120; i++) tracker.update(1 / 60, 22, 0.42, i * 0.37, false);
  const firstScore = tracker.state.score;
  for (let i = 0; i < 20; i++) tracker.update(1 / 60, 22, 0.02, 80 + i, false);
  for (let i = 0; i < 120; i++) tracker.update(1 / 60, 22, -0.42, 120 + i * 0.37, false);
  assert.ok(firstScore > 100);
  assert.ok(tracker.state.score > firstScore);
  assert.ok(tracker.state.bestCombo >= 1.5);
});

test("ghost recording samples and interpolates deterministically", () => {
  const recorder = new GhostRecorder();
  for (let i = 0; i <= 120; i++) {
    recorder.record(1 / 60, { t: i / 60, x: i, y: i / 10, z: -i, yaw: i / 100, steer: 0.2 });
  }
  const sample = sampleGhost(recorder.samples, 1.05);
  assert.ok(sample);
  assert.ok(Math.abs((sample as NonNullable<typeof sample>).x - 63) < 2);
  assert.equal(sampleGhost(recorder.samples, 99), null);
});

test("input recording round-trips through run length encoding", () => {
  const frames: InputFrame[] = [];
  for (let i = 0; i < 240; i++) frames.push({ steer: 0, throttle: 1, brake: 0, handbrake: false, nitro: false });
  for (let i = 0; i < 60; i++) frames.push({ steer: -0.375, throttle: 0.25, brake: 0.5, handbrake: true, nitro: false });
  frames.push({ steer: 1, throttle: 1, brake: 0, handbrake: false, nitro: true, boost: true });
  for (let i = 0; i < 30; i++) frames.push({ steer: 0.125, throttle: 0.75, brake: 0, handbrake: false, nitro: false });
  const encoded = encodeInputRecording(frames);
  assert.ok(encoded.startsWith("v1:"));
  assert.ok(encoded.length < frames.length, "held inputs must compress");
  assert.deepEqual(decodeInputRecording(encoded), frames);
  assert.deepEqual(decodeInputRecording(encodeInputRecording([])), []);
  assert.throws(() => decodeInputRecording("nope"));
  assert.throws(() => decodeInputRecording("v1:3,0,0"));

  const recorder = new InputRecorder();
  for (const frame of frames) recorder.record(frame);
  assert.equal(recorder.length, frames.length);
  assert.deepEqual(InputRecorder.decode(recorder.encode()).frames, frames);
  recorder.reset();
  assert.equal(recorder.length, 0);
});

test("run records sort by time, drift, and recency without mutating", () => {
  const records: RunRecord[] = [
    { carId: "sakura-rz", time: 71.5, driftScore: 4200, date: "2026-12-20" },
    { carId: "vulcano-v10", time: 63.2, driftScore: 900, date: "2026-12-24" },
    { carId: "kaze-gt", time: 65.8, driftScore: 1800, date: "2026-12-22" },
    { carId: "alpen-rs", time: Number.NaN, driftScore: 100, date: "2026-12-25" }
  ];
  assert.deepEqual(
    sortRunRecords(records, "time").map((record) => record.carId),
    ["vulcano-v10", "kaze-gt", "sakura-rz", "alpen-rs"]
  );
  assert.deepEqual(
    sortRunRecords(records, "drift").map((record) => record.carId),
    ["sakura-rz", "kaze-gt", "vulcano-v10", "alpen-rs"]
  );
  assert.deepEqual(
    sortRunRecords(records, "recent").map((record) => record.carId),
    ["alpen-rs", "vulcano-v10", "kaze-gt", "sakura-rz"]
  );
  assert.equal(records[0].carId, "sakura-rz", "input order untouched");
});

test("simulation is deterministic for identical inputs", () => {
  const run = () => {
    const car = createCarState();
    for (let i = 0; i < 1200; i++) {
      stepCar(car, {
        steer: Math.sin(i / 90) * 0.7,
        throttle: i % 300 < 220 ? 1 : 0.25,
        brake: i % 300 >= 260 ? 0.7 : 0,
        handbrake: i > 500 && i < 560,
        nitro: i === 700
      });
    }
    return [car.x, car.z, car.yaw, car.forwardSpeed, car.station].map((v) => v.toFixed(8)).join(",");
  };
  assert.equal(run(), run());
});

test("pedals ramp inside the sim and the brake bites faster than the gas", () => {
  const car = createCarState("kaze-gt");
  let gasHalf = -1;
  let gasFull = -1;
  for (let i = 0; i < 60; i++) {
    stepCar(car, { ...idle, throttle: 1 });
    if (gasHalf < 0 && car.throttlePedal >= 0.5) gasHalf = (i + 1) / 120;
    if (gasFull < 0 && car.throttlePedal >= 0.99) gasFull = (i + 1) / 120;
  }
  assert.ok(gasHalf > 0.04 && gasHalf < 0.1, `gas half at ${gasHalf}`);
  assert.ok(gasFull > 0.1 && gasFull < 0.18, `gas full at ${gasFull}`);
  assert.ok(car.engineLoad > 0.7, `engine load ${car.engineLoad}`);
  // Lift releases slower than the attack, and load follows the pedal down.
  let gasShut = -1;
  for (let i = 0; i < 60; i++) {
    stepCar(car, idle);
    if (gasShut < 0 && car.throttlePedal <= 0.01) gasShut = (i + 1) / 120;
  }
  assert.ok(gasShut > gasFull, `release ${gasShut} vs attack ${gasFull}`);
  assert.ok(car.engineLoad < 0.05, `load after lift ${car.engineLoad}`);
  const braking = createCarState("kaze-gt");
  let brakeFull = -1;
  for (let i = 0; i < 60; i++) {
    stepCar(braking, { ...idle, brake: 1 });
    if (brakeFull < 0 && braking.brakePedal >= 0.99) brakeFull = (i + 1) / 120;
  }
  assert.ok(brakeFull > 0 && brakeFull < gasFull, `brake full at ${brakeFull}`);
});

test("shift cut is a shallow envelope and dips engine load", () => {
  let minCut = 1;
  let sawDirection = 0;
  let loadBeforeShift = 0;
  let minLoadDuringShift = 1;
  let previousGear = 1;
  dyno("mistral-w16", 6, (_t, state) => {
    if (state.gear !== previousGear) {
      sawDirection = state.shiftDirection;
      loadBeforeShift = Math.max(loadBeforeShift, state.engineLoad);
      previousGear = state.gear;
    }
    if (state.shiftTimer > 0) {
      minCut = Math.min(minCut, state.shiftCutFactor);
      minLoadDuringShift = Math.min(minLoadDuringShift, state.engineLoad);
    }
    return { ...idle, throttle: 1 };
  });
  assert.equal(sawDirection, 1);
  assert.ok(minCut > 0.58 && minCut < 0.78, `deepest cut factor ${minCut}`);
  assert.ok(minLoadDuringShift < 0.45, `load dip ${minLoadDuringShift}`);
});

test("brake bias moves to the front axle under braking", () => {
  const car = drive(4, { throttle: 1 });
  const cruiseBias = car.brakeBias;
  for (let i = 0; i < 40; i++) stepCar(car, { ...idle, brake: 1 });
  assert.ok(car.brakeBias > cruiseBias + 0.05, `bias ${cruiseBias} to ${car.brakeBias}`);
  assert.ok(car.brakeBias <= 0.7, `bias cap ${car.brakeBias}`);
});

test("lift-off unloads the rear and pops the exhaust at revs", () => {
  const car = drive(4, { throttle: 1 });
  assert.ok(car.forwardSpeed > 25, `speed ${car.forwardSpeed}`);
  let peakLift = 0;
  let peakPop = 0;
  for (let i = 0; i < 120; i++) {
    stepCar(car, idle);
    peakLift = Math.max(peakLift, car.liftOff);
    peakPop = Math.max(peakPop, car.exhaustPop);
  }
  assert.ok(peakLift > 0.5, `lift off state ${peakLift}`);
  assert.ok(peakPop > 0.4, `exhaust pop ${peakPop}`);
  assert.equal(car.throttlePedal, 0);
});

test("boost ramps in and fades with speed", () => {
  const gain = (initialSpeed: number, nitro: boolean) => {
    const car = dyno("kaze-gt", 0.5, () => ({ ...idle, throttle: 1, nitro }), initialSpeed);
    return car.forwardSpeed - initialSpeed;
  };
  const car = createCarState("kaze-gt");
  stepCar(car, { ...idle, throttle: 1, nitro: true });
  assert.ok(car.boostLevel > 0 && car.boostLevel < 0.2, `boost ramp ${car.boostLevel}`);
  const lowSpeedGain = gain(20, true) - gain(20, false);
  const highSpeedGain = gain(55, true) - gain(55, false);
  assert.ok(lowSpeedGain > 2, `boost gain at 20 m/s ${lowSpeedGain}`);
  assert.ok(highSpeedGain < lowSpeedGain * 0.45, `boost fade ${highSpeedGain} vs ${lowSpeedGain}`);
});

test("high speed lock is calm and opposite lock still arrives fast", () => {
  assert.ok(maxSteerLock(55, 1, 0, "kaze-gt") < 0.115, `lock ${maxSteerLock(55, 1, 0, "kaze-gt")}`);
  assert.ok(maxSteerLock(0, 1, 0, "kaze-gt") > 0.5, "parking lock stays generous");
  const car = createCarState("kaze-gt");
  const start = sampleAtDistance(0);
  const pin = () => {
    car.x = start.x;
    car.z = start.z;
    car.stationIndex = 0;
    const mag = Math.hypot(car.vx, car.vz);
    if (mag > 0.01) {
      car.vx *= 40 / mag;
      car.vz *= 40 / mag;
    }
  };
  car.vx = Math.cos(car.yaw) * 40;
  car.vz = Math.sin(car.yaw) * 40;
  for (let i = 0; i < 120; i++) {
    pin();
    stepCar(car, { ...idle, steer: 1, throttle: 0.4 });
  }
  const lock = maxSteerLock(40, 1, 0, "kaze-gt");
  let oppositeAt = -1;
  for (let i = 0; i < 60; i++) {
    pin();
    stepCar(car, { ...idle, steer: -1, throttle: 0.4 });
    if (oppositeAt < 0 && car.steerAngle <= -0.9 * lock) oppositeAt = (i + 1) / 120;
  }
  assert.ok(oppositeAt > 0 && oppositeAt <= 0.17, `opposite lock at ${oppositeAt}`);
});

test("desktop quality profiles carry grass, draw distance, and tier fields", () => {
  const { low, medium, high, ultra } = QUALITY_PROFILES;
  assert.equal(ultra.targetWidth, 2560);
  assert.equal(high.targetWidth, 1920);
  assert.equal(medium.targetWidth, 1600);
  assert.equal(low.targetWidth, 1280);
  assert.ok(low.grassScale < medium.grassScale && medium.grassScale < high.grassScale && high.grassScale < ultra.grassScale);
  assert.ok(low.drawDistance < medium.drawDistance && medium.drawDistance < high.drawDistance && high.drawDistance < ultra.drawDistance);
  assert.deepEqual([low.reflectionTier, medium.reflectionTier, high.reflectionTier, ultra.reflectionTier], [0, 1, 1, 2]);
  assert.deepEqual([low.postTier, medium.postTier, high.postTier, ultra.postTier], [0, 1, 2, 3]);
  assert.ok(low.shadowDistance < medium.shadowDistance && medium.shadowDistance < high.shadowDistance && high.shadowDistance < ultra.shadowDistance);
  assert.equal(ultra.shadowMap, 2048);
  // High is the default desktop tier and is budgeted under the
  // reference frame cost, so it carries a 1024 shadow map over a
  // tight distance and anisotropy 4.
  assert.equal(high.shadowMap, 1024);
  assert.equal(high.anisotropy, 4);
});

test("render scale respects quality width targets and governor floor", () => {
  const desktopCss = 1920;
  const desktopDpr = 1;
  const high = renderScaleForWidth(desktopCss, desktopDpr, QUALITY_PROFILES.high, 1);
  assert.ok(Math.abs(high * desktopCss - 1920) < 2);
  const stepped = renderScaleForWidth(desktopCss, desktopDpr, QUALITY_PROFILES.high, GOVERNOR_LEVELS[1]);
  assert.ok(Math.abs(stepped * desktopCss - 1632) < 2, `stepped width ${stepped * desktopCss}`);
  const emergency = renderScaleForWidth(desktopCss, desktopDpr, QUALITY_PROFILES.high, GOVERNOR_LEVELS[3]);
  assert.ok(Math.abs(emergency * desktopCss - 1152) < 2);
  const ultra = renderScaleForWidth(2560, 1, QUALITY_PROFILES.ultra, 1);
  assert.ok(Math.abs(ultra * 2560 - 2560) < 2);
  const low = renderScaleForWidth(1230, 2, QUALITY_PROFILES.low, 1);
  assert.ok(Math.abs(low * 1230 - 1280) < 2);

  const governor = new RenderGovernor();
  const seen = new Set<number>([governor.scale]);
  for (let i = 0; i < 600; i++) {
    governor.update(28, 1 / 60);
    seen.add(governor.scale);
  }
  assert.deepEqual(GOVERNOR_LEVELS, [1, 0.85, 0.7, 0.6]);
  assert.ok(seen.has(GOVERNOR_LEVELS[1]), "governor must pass through the 0.85 step");
  assert.equal(governor.scale, 0.6, "governor floor is the 0.6 emergency step");
  for (let i = 0; i < 1800; i++) governor.update(8, 1 / 60);
  assert.equal(governor.scale, 1, "governor recovers to full width when frames are fast");
});


test("hairpin fidelity slice range is 600 meters around the lighthouse", () => {
  const centerFraction = 0.605;
  const startFraction = centerFraction - 300 / TRACK_LENGTH;
  const endFraction = centerFraction + 300 / TRACK_LENGTH;
  assert.ok(Math.abs((endFraction - startFraction) * TRACK_LENGTH - 600) < 0.001);
  assert.ok(startFraction > 0.47 && startFraction < 0.49);
  assert.ok(endFraction > 0.72 && endFraction < 0.74);
});

test("slice texture manifest stays inside the download budget and licence ledger", () => {
  const manifest = JSON.parse(readFileSync("public/assets/jp-v1/signs/manifest.json", "utf8")) as {
    generator: string;
    totalBytes: number;
    totalMegapixels: number;
    files: Array<{ name: string; width: number; height: number; bytes: number; usage: string }>;
  };
  const ledger = readFileSync("docs/LICENSES.md", "utf8");
  assert.equal(manifest.generator, "tools/generate_slice_textures.py");
  // 0.4.0 ships only the sign atlas from the slice pack. Every other slice
  // role is overridden by the desktop photographic pack at runtime, so the
  // retired files were dead download weight in dist.
  assert.equal(manifest.files.length, 1);
  assert.equal(manifest.files[0].name, "sign-atlas.ktx2");
  assert.ok(manifest.totalBytes > 100_000 && manifest.totalBytes < 1_000_000);
  assert.ok(manifest.totalMegapixels > 1 && manifest.totalMegapixels < 5);
  let bytes = 0;
  for (const file of manifest.files) {
    assert.ok(file.width >= 512 && file.height >= 512, file.name);
    assert.equal(statSync(`public/assets/jp-v1/signs/${file.name}`).size, file.bytes, file.name);
    assert.ok(ledger.includes(file.name), `${file.name} missing from licence ledger`);
    assert.ok(ledger.includes(`${file.width}x${file.height}`), `${file.name} dimensions missing`);
    bytes += file.bytes;
  }
  assert.equal(bytes, manifest.totalBytes);
});

test("four desktop hero cars fit the Ultra triangle and draw budget", () => {
  const inventory = carViewInventory(["kaze-gt", "sakura-rz", "toro-v12", "mistral-w16"]);
  for (const [id, car] of Object.entries(inventory)) {
    assert.ok(car.ultra.triangles >= 135_000 && car.ultra.triangles <= 235_000,
      `${id} Ultra triangles ${car.ultra.triangles}`);
    assert.ok(car.ultra.drawCalls <= 48, `${id} Ultra draws ${car.ultra.drawCalls}`);
    assert.ok(car.high.triangles >= 85_000 && car.high.triangles < car.ultra.triangles,
      `${id} High triangles ${car.high.triangles}`);
    assert.ok(car.high.drawCalls <= 48, `${id} High draws ${car.high.drawCalls}`);
    assert.ok(car.medium.triangles < car.high.triangles * 0.62, `${id} Medium LOD`);
    assert.ok(car.low.triangles < car.medium.triangles * 0.65, `${id} Low LOD`);
    assert.ok(car.ghost.triangles <= car.low.triangles, `${id} ghost LOD`);
  }
});

/** Pinned rig for steering traces: position fixed, speed magnitude
 * fixed, velocity direction and yaw free so slip develops. */
function pinnedSteer(carId: CarId, speed: number) {
  const car = createCarState(carId);
  const start = sampleAtDistance(0);
  car.vx = Math.cos(car.yaw) * speed;
  car.vz = Math.sin(car.yaw) * speed;
  car.forwardSpeed = speed;
  const pin = () => {
    car.x = start.x;
    car.z = start.z;
    car.stationIndex = 0;
    const mag = Math.hypot(car.vx, car.vz);
    if (mag > 0.01 && speed !== 0) {
      car.vx *= Math.abs(speed) / mag;
      car.vz *= Math.abs(speed) / mag;
    }
    if (speed === 0) {
      car.vx = 0;
      car.vz = 0;
    }
  };
  return { car, pin };
}

test("rack reaches lock fast at low speed without stepping at high speed", () => {
  for (const spec of CAR_SPECS) {
    // Low speed: 90 percent lock inside 0.10 s, never heavy again.
    const low = pinnedSteer(spec.id, 0);
    const lowLock = maxSteerLock(0, 1, 0, spec.id);
    let lowT90 = -1;
    let overshoot = 0;
    for (let i = 0; i < 120; i++) {
      low.pin();
      stepCar(low.car, { ...idle, steer: 1, throttle: 0.4 }, 1 / 120, spec.id);
      if (lowT90 < 0 && low.car.steerAngle >= 0.9 * lowLock) lowT90 = (i + 1) / 120;
      overshoot = Math.max(overshoot, low.car.steerAngle - lowLock);
    }
    assert.ok(lowT90 > 0 && lowT90 <= 0.1, `${spec.id} low speed t90 ${lowT90}`);
    assert.ok(overshoot < 0.01, `${spec.id} rack overshoot ${overshoot}`);
    // High speed: lock still arrives inside 0.10 s, but not in the
    // 0.033 s step that made binary taps twitch, and opposite lock
    // and return stay quick enough to catch a slide.
    const fast = pinnedSteer(spec.id, 40);
    const fastLock = maxSteerLock(40, 1, 0, spec.id);
    let fastT90 = -1;
    for (let i = 0; i < 240; i++) {
      fast.pin();
      stepCar(fast.car, { ...idle, steer: 1, throttle: 0.4 }, 1 / 120, spec.id);
      if (fastT90 < 0 && fast.car.steerAngle >= 0.9 * fastLock) fastT90 = (i + 1) / 120;
    }
    assert.ok(fastT90 >= 0.045 && fastT90 <= 0.1, `${spec.id} high speed t90 ${fastT90}`);
    let oppositeAt = -1;
    for (let i = 0; i < 120; i++) {
      fast.pin();
      stepCar(fast.car, { ...idle, steer: -1, throttle: 0.4 }, 1 / 120, spec.id);
      if (oppositeAt < 0 && fast.car.steerAngle <= -0.9 * fastLock) oppositeAt = (i + 1) / 120;
    }
    assert.ok(oppositeAt > 0 && oppositeAt <= 0.13, `${spec.id} opposite lock ${oppositeAt}`);
    let returnAt = -1;
    for (let i = 0; i < 120; i++) {
      fast.pin();
      stepCar(fast.car, { ...idle, steer: 0, throttle: 0.4 }, 1 / 120, spec.id);
      if (returnAt < 0 && Math.abs(fast.car.steerAngle) <= 0.1 * fastLock) returnAt = (i + 1) / 120;
    }
    assert.ok(returnAt > 0 && returnAt <= 0.07, `${spec.id} return ${returnAt}`);
  }
});

test("steer demand shaping calms centre at speed and keeps full lock", () => {
  const fast = pinnedSteer("kaze-gt", 40);
  fast.pin();
  stepCar(fast.car, { ...idle, steer: 0.15, throttle: 0.4 }, 1 / 120, "kaze-gt");
  assert.ok(fast.car.steerDemand < 0.15, `centre demand ${fast.car.steerDemand}`);
  assert.ok(fast.car.steerDemand > 0.1, `centre demand not dead ${fast.car.steerDemand}`);
  fast.pin();
  stepCar(fast.car, { ...idle, steer: 1, throttle: 0.4 }, 1 / 120, "kaze-gt");
  assert.equal(fast.car.steerDemand, 1);
  // In a slide the shaping fades so countersteer keeps authority.
  const sliding = pinnedSteer("kaze-gt", 40);
  sliding.car.skid = 0.9;
  sliding.pin();
  stepCar(sliding.car, { ...idle, steer: 0.15, throttle: 0.4 }, 1 / 120, "kaze-gt");
  assert.ok(
    sliding.car.steerDemand > fast.car.steerDemand - 1 && sliding.car.steerDemand > 0.14,
    `slide demand ${sliding.car.steerDemand}`
  );
  // Low speed centre is eager, not dulled.
  const slow = pinnedSteer("kaze-gt", 0);
  slow.pin();
  stepCar(slow.car, { ...idle, steer: 0.15 }, 1 / 120, "kaze-gt");
  assert.ok(slow.car.steerDemand > 0.15, `low speed demand ${slow.car.steerDemand}`);
});

test("countersteer bonus lock fades in with slip instead of switching", () => {
  const base = maxSteerLock(25, 1, 0, "kaze-gt");
  const smallSlip = maxSteerLock(25, 1, 0.12, "kaze-gt");
  const bigSlip = maxSteerLock(25, 1, 0.4, "kaze-gt");
  assert.ok(smallSlip > base && smallSlip < bigSlip, `bonus ramp ${base} ${smallSlip} ${bigSlip}`);
  assert.ok(bigSlip <= 0.72, `bonus cap ${bigSlip}`);
  // Slow hairpin slip in normal cornering earns almost no bonus.
  const hairpinBase = maxSteerLock(5, 1, 0, "kaze-gt");
  const hairpin = maxSteerLock(5, 1, 0.35, "kaze-gt");
  assert.ok(hairpin - hairpinBase < 0.03, `hairpin bonus ${hairpin - hairpinBase}`);
});

test("step steer yaw builds without a jerk spike and settles", () => {
  const { car, pin } = pinnedSteer("kaze-gt", 40);
  let peakYawRate = 0;
  let peakJerk = 0;
  let previousYawRate = 0;
  for (let i = 0; i < 180; i++) {
    pin();
    stepCar(car, { ...idle, steer: 0.5, throttle: 0.45 }, 1 / 120, "kaze-gt");
    peakYawRate = Math.max(peakYawRate, Math.abs(car.yawRate));
    peakJerk = Math.max(peakJerk, Math.abs(car.yawRate - previousYawRate) * 120);
    previousYawRate = car.yawRate;
  }
  assert.ok(peakJerk < 7.5, `yaw jerk ${peakJerk}`);
  assert.ok(peakYawRate < car.yawRate * 1.35, `overshoot peak ${peakYawRate} steady ${car.yawRate}`);
  assert.ok(car.yawRate > 0.28, `steady yaw ${car.yawRate}`);
});

test("lane change at speed settles without hunting", () => {
  const { car, pin } = pinnedSteer("kaze-gt", 45);
  let peakYawRate = 0;
  for (let i = 0; i < 300; i++) {
    const t = i / 120;
    const steer = t < 0.45 ? 0.65 : t < 0.9 ? -0.65 : 0;
    pin();
    stepCar(car, { ...idle, steer, throttle: 0.45 }, 1 / 120, "kaze-gt");
    peakYawRate = Math.max(peakYawRate, Math.abs(car.yawRate));
  }
  assert.ok(peakYawRate < 0.72, `lane change peak yaw ${peakYawRate}`);
  assert.ok(Math.abs(car.yawRate) < 0.03, `residual yaw ${car.yawRate}`);
  assert.ok(Math.abs(car.slipAngle) < 0.02, `residual slip ${car.slipAngle}`);
});

/**
 * Scripted handbrake drift trace with a feedback driver, mirroring the
 * headless drift metrics harness. Sustain, catch, wall ride, and slip
 * oscillation are asserted together so a tuning change cannot trade
 * one residual against another unnoticed.
 */
function handbrakeTrace(carId: CarId) {
  const spec = getCarSpec(carId);
  const car = createCarState(carId);
  const station = TRACK_LENGTH * 0.565;
  resetCarToStation(car, station, carId);
  const sample = sampleAtDistance(station);
  car.x += sample.nx * 3.5;
  car.z += sample.nz * 3.5;
  car.yaw = sample.heading;
  car.vx = Math.cos(sample.heading) * 22;
  car.vz = Math.sin(sample.heading) * 22;
  car.forwardSpeed = 22;
  car.throttlePedal = 0.5;
  const clamp = (v: number, a: number, b: number) => Math.max(a, Math.min(b, v));
  const headingError = () => {
    let d = car.yaw - sampleAtDistance(car.station).heading;
    while (d > Math.PI) d -= 2 * Math.PI;
    while (d < -Math.PI) d += 2 * Math.PI;
    return d;
  };
  const countersteer = (fraction: number) => {
    const lock = Math.max(
      0.06,
      maxSteerLock(car.forwardSpeed, Math.sign(car.slipAngle) || 1, car.slipAngle, carId)
    );
    return clamp((fraction * car.slipAngle) / lock, -1, 1);
  };
  const driftSteer = (desired: number, fraction: number, gain: number) =>
    clamp(countersteer(fraction) + clamp((desired - headingError()) * gain, -0.7, 0.7), -1, 1);
  const alignSteer = () =>
    clamp(
      countersteer(1.05) + clamp(-headingError() * 3.5, -0.85, 0.85) - clamp(car.lateral * 0.1, -0.7, 0.7),
      -1,
      1
    );
  const holdThrottle = (target: number, base: number) =>
    clamp(base + (target - car.forwardSpeed) * 0.08, 0, 1);
  let sustainSum = 0;
  let sustainSteps = 0;
  let wallSteps = 0;
  let peakSlip = 0;
  let slipOscillations = 0;
  let slipState = 0;
  let catchTime = -1;
  const slipHistory: number[] = [];
  for (let i = 0; i < Math.round(4.4 * 120); i++) {
    const t = i / 120;
    let input: CarInput;
    if (t < 0.3) input = { ...idle, throttle: holdThrottle(22, 0.45), steer: alignSteer() };
    else if (t < 0.58) input = { ...idle, throttle: 0.25, steer: -0.8, handbrake: true };
    else if (t < 2.4) input = { ...idle, throttle: 1, steer: driftSteer(-0.42, 0.3, 1.2) };
    else if (t < 3.3) input = { ...idle, throttle: 0.5, steer: driftSteer(0, 1.15, 2.2) };
    else input = { ...idle, throttle: holdThrottle(26, 0.6), steer: alignSteer() };
    stepCar(car, input, 1 / 120, spec);
    const slipDeg = Math.abs(car.slipAngle) * (180 / Math.PI);
    peakSlip = Math.max(peakSlip, slipDeg);
    if (t >= 1.2 && t < 2.4) {
      sustainSum += slipDeg;
      sustainSteps++;
    }
    if (Math.abs(car.lateral) >= sampleAtDistance(car.station).corridorHalf - 0.2) wallSteps++;
    slipHistory.push(car.slipAngle * (180 / Math.PI));
    if (t >= 2.4) {
      const signed = car.slipAngle * (180 / Math.PI);
      const next = signed > 1 ? 1 : signed < -1 ? -1 : slipState;
      if (slipState !== 0 && next !== 0 && next !== slipState) slipOscillations++;
      if (next !== 0) slipState = next;
      if (catchTime < 0) {
        const window = slipHistory.slice(-30);
        if (window.length === 30 && window.every((v) => Math.abs(v) < 5)) {
          catchTime = t - 0.25 - 2.4;
        }
      }
    }
  }
  return {
    sustainMeanSlipDeg: sustainSteps ? sustainSum / sustainSteps : 0,
    catchTime: Math.max(0, catchTime),
    wallRideSeconds: wallSteps / 120,
    slipOscillations,
    peakSlipDeg: peakSlip,
    exitSpeedKmh: car.forwardSpeed * 3.6
  };
}

test("handbrake drift sustains, catches, and leaves the wall in every car", () => {
  const results = new Map(CAR_SPECS.map((spec) => [spec.id, handbrakeTrace(spec.id)]));
  // The all-wheel-drive and mid-engine cars used to collapse to a
  // diagonal drive and ride the barrier. They must hold real angle.
  // This trace now climbs the steep mountain pass hairpin approach,
  // so sustain floors sit a little below the old flatter sector while
  // catch, wall ride, oscillation, and exit speed stay strict.
  assert.ok((results.get("kaze-gt")?.sustainMeanSlipDeg as number) > 5.5, JSON.stringify([...results]));
  assert.ok((results.get("toro-v12")?.sustainMeanSlipDeg as number) > 7.2, JSON.stringify([...results]));
  assert.ok((results.get("sakura-rz")?.sustainMeanSlipDeg as number) > 12.5, JSON.stringify([...results]));
  for (const [id, result] of results) {
    assert.ok(result.catchTime < 0.36, `${id} catch ${result.catchTime}`);
    assert.ok(result.wallRideSeconds < 0.22, `${id} wall ride ${result.wallRideSeconds}`);
    assert.ok(result.slipOscillations <= 1, `${id} slip oscillations ${result.slipOscillations}`);
    assert.ok(result.peakSlipDeg < 45, `${id} peak slip ${result.peakSlipDeg} reads as a spin`);
    assert.ok(result.exitSpeedKmh > 85, `${id} exit speed ${result.exitSpeedKmh}`);
  }
});

test("keyboard tap at top speed stays calm with the shipped input ramp", () => {
  // Exact shipped keyboard ramp from the input layer: attack 12.5/s,
  // release 20/s, reversal and countersteer priority 26/s, then the
  // 1.05 exponent. Yaw jerk is the finite difference the metrics
  // harness reports, so this guards the felt tap, not a proxy.
  for (const spec of CAR_SPECS) {
    const car = createCarState(spec.id);
    const station = TRACK_LENGTH * 0.02;
    resetCarToStation(car, station, spec.id);
    const sample = sampleAtDistance(station);
    const entrySpeed = (spec.topSpeedKmh / 3.6) * 0.88;
    car.vx = Math.cos(sample.heading) * entrySpeed;
    car.vz = Math.sin(sample.heading) * entrySpeed;
    car.forwardSpeed = entrySpeed;
    car.throttlePedal = 1;
    let keyboardSteer = 0;
    const yawRates: number[] = [];
    let peakSlipDeg = 0;
    for (let i = 0; i < 360; i++) {
      const t = i / 120;
      let steer: number;
      if (t >= 0.35) {
        // Driver correction after the tap, as in the metrics harness.
        let headingError = car.yaw - sampleAtDistance(car.station).heading;
        while (headingError > Math.PI) headingError -= 2 * Math.PI;
        while (headingError < -Math.PI) headingError += 2 * Math.PI;
        const lock = Math.max(
          0.06,
          maxSteerLock(car.forwardSpeed, Math.sign(car.slipAngle) || 1, car.slipAngle, spec.id)
        );
        const clamp = (v: number, a: number, b: number) => Math.max(a, Math.min(b, v));
        steer = clamp(
          clamp((1.05 * car.slipAngle) / lock, -1, 1) +
            clamp(-headingError * 3.5, -0.85, 0.85) -
            clamp(car.lateral * 0.1, -0.7, 0.7),
          -1,
          1
        );
      } else {
        const target = t < 0.12 ? 1 : 0;
        const reversing =
          target !== 0 && keyboardSteer !== 0 && Math.sign(target) !== Math.sign(keyboardSteer);
        const counterInput =
          target !== 0 &&
          Math.sign(target) === Math.sign(car.slipAngle) &&
          Math.abs(car.slipAngle) > 0.12 &&
          Math.abs(car.forwardSpeed) > 8;
        const rate = counterInput ? 26 : target === 0 ? 20 : reversing ? 26 : 12.5;
        keyboardSteer += Math.max(-rate / 120, Math.min(rate / 120, target - keyboardSteer));
        steer = Math.sign(keyboardSteer) * Math.pow(Math.abs(keyboardSteer), 1.05);
      }
      stepCar(car, { ...idle, throttle: 1, steer }, 1 / 120, spec);
      yawRates.push(car.yawRate);
      peakSlipDeg = Math.max(peakSlipDeg, Math.abs(car.slipAngle) * (180 / Math.PI));
    }
    const jerks: number[] = [];
    for (let i = 2; i < yawRates.length; i++) {
      jerks.push(Math.abs(((yawRates[i] - yawRates[i - 1]) - (yawRates[i - 1] - yawRates[i - 2])) * 120 * 120));
    }
    const jerkRms = Math.sqrt(jerks.reduce((a, b) => a + b * b, 0) / jerks.length);
    assert.ok(jerkRms < 58, `${spec.id} keyboard tap yaw jerk RMS ${jerkRms}`);
    assert.ok(peakSlipDeg < 4.5, `${spec.id} keyboard tap peak slip ${peakSlipDeg}`);
  }
});

test("modified exhaust bangs on lift, shift, and overrun in every car", () => {
  for (const spec of CAR_SPECS) {
    // Full throttle pull: loaded upshifts and launch spin must bang,
    // and energy must build under load.
    let peakFlame = 0;
    let peakEnergy = 0;
    const pulled = dyno(spec.id as CarId, 6, (_t, state) => {
      peakFlame = Math.max(peakFlame, state.exhaustFlame);
      peakEnergy = Math.max(peakEnergy, state.exhaustEnergy);
      return { ...idle, throttle: 1 };
    });
    assert.ok(pulled.exhaustBangCount >= 2,
      `${spec.id} pull bangs ${pulled.exhaustBangCount}`);
    assert.ok(peakFlame > 0.3, `${spec.id} pull flame ${peakFlame}`);
    assert.ok(peakEnergy > 0.35, `${spec.id} energy ${peakEnergy}`);
    // Lift and coast in one run: the lift bang and overrun crackle
    // fire from stored energy, bounded by cooldown, no machine gun.
    let coastFlame = 0;
    let bangsAtLift = -1;
    const coasted = dyno(spec.id as CarId, 8.5, (t, state) => {
      if (t >= 6) {
        if (bangsAtLift < 0) bangsAtLift = state.exhaustBangCount;
        coastFlame = Math.max(coastFlame, state.exhaustFlame);
        return { ...idle, throttle: 0 };
      }
      return { ...idle, throttle: 1 };
    });
    assert.ok(coastFlame > 0.2, `${spec.id} lift flame ${coastFlame}`);
    const coastBangs = coasted.exhaustBangCount - Math.max(0, bangsAtLift);
    assert.ok(coastBangs >= 1, `${spec.id} coast bangs ${coastBangs}`);
    assert.ok(coastBangs < 30, `${spec.id} coast bang rate ${coastBangs}`);
  }
});

test("exhaust character differs per car and stays quiet at idle", () => {
  const byId = new Map(CAR_SPECS.map((spec) => [String(spec.id), spec]));
  assert.ok(byId.get("toro-v12")!.exhaustBang > byId.get("kaze-gt")!.exhaustBang);
  assert.ok(byId.get("toro-v12")!.exhaustFlame > byId.get("mistral-w16")!.exhaustFlame);
  assert.ok(byId.get("sakura-rz")!.exhaustCrackle > byId.get("kaze-gt")!.exhaustCrackle);
  assert.ok(byId.get("sakura-rz")!.smokeScale > byId.get("kaze-gt")!.smokeScale);
  for (const spec of CAR_SPECS) {
    const idleCar = dyno(spec.id as CarId, 2, () => ({ ...idle, throttle: 0 }));
    assert.equal(idleCar.exhaustBangCount, 0, `${spec.id} idle bangs`);
    assert.ok(idleCar.exhaustFlame < 0.05, `${spec.id} idle flame`);
  }
});

test("sustained full throttle for 10 seconds stays finite and fast in every car", () => {
  for (const spec of CAR_SPECS) {
    const car = createCarState(spec);
    const started = performance.now();
    for (let i = 0; i < 1200; i++) {
      stepCar(car, { steer: 0, throttle: 1, brake: 0, handbrake: false, nitro: false }, 1 / 120, spec);
    }
    const elapsedMs = performance.now() - started;
    assert.ok(Number.isFinite(car.x) && Number.isFinite(car.z) && Number.isFinite(car.yaw), spec.id);
    assert.ok(car.forwardSpeed > 20, `${spec.id} speed ${car.forwardSpeed}`);
    assert.ok(elapsedMs < 2000, `${spec.id} 1200 steps took ${elapsedMs}ms`);
  }
});

test("road plane pitches the car up climbs and down descents", () => {
  for (const spec of CAR_SPECS) {
    const climb = createCarState(spec);
    resetCarToStation(climb, TRACK_LENGTH * 0.526, spec);
    assert.ok(climb.groundPitch > 0.14,
      `${spec.id} climb pitch ${(climb.groundPitch * 57.3).toFixed(1)} deg`);
    assert.ok(climb.wheelGround[0] > climb.wheelGround[2] + 0.25,
      `${spec.id} front tyres above rear on climb`);
    const descent = createCarState(spec);
    resetCarToStation(descent, TRACK_LENGTH * 0.80, spec);
    assert.ok(descent.groundPitch < -0.14,
      `${spec.id} descent pitch ${(descent.groundPitch * 57.3).toFixed(1)} deg`);
    assert.ok(descent.wheelGround[0] < descent.wheelGround[2] - 0.25,
      `${spec.id} front tyres below rear on descent`);
    // Fitted plane residuals stay at suspension scale, never the
    // half metre sink a level car body had across the wheelbase.
    const pose = sampleGroundPose(descent.x, descent.z, descent.yaw, spec, descent.stationIndex);
    for (const residual of pose.residual) {
      assert.ok(Math.abs(residual) < 0.09, `${spec.id} residual ${residual}`);
    }
  }
});

test("corridor collision clamps the body, not just the centre", () => {
  for (const spec of CAR_SPECS) {
    for (const side of [-1, 1]) {
      for (const yawOffset of [0, 0.7, Math.PI / 2]) {
        const car = createCarState(spec);
        resetCarToStation(car, TRACK_LENGTH * 0.605, spec);
        const sample = sampleAtDistance(TRACK_LENGTH * 0.605);
        car.x = sample.x + sample.nx * side * 20;
        car.z = sample.z + sample.nz * side * 20;
        car.yaw = sample.heading + yawOffset;
        car.vx = sample.nx * side * 16;
        car.vz = sample.nz * side * 16;
        let sawContact = false;
        for (let i = 0; i < 180; i++) {
          stepCar(car, idle, 1 / 120, spec);
          sawContact ||= car.contact;
          const extent = bodyLateralExtent(spec, car.yaw, sample.heading);
          assert.ok(Math.abs(car.lateral) + extent <= sample.corridorHalf + 0.02,
            `${spec.id} side ${side} yaw ${yawOffset} body edge ` +
            `${(Math.abs(car.lateral) + extent).toFixed(2)} past ${sample.corridorHalf}`);
        }
        assert.ok(sawContact, `${spec.id} side ${side} yaw ${yawOffset} contact`);
      }
    }
  }
});

test("desktop GPU budget cuts stay material at High and Ultra", () => {
  const { high, ultra, medium } = QUALITY_PROFILES;
  assert.ok(high.drawDistance <= 540, `high draw ${high.drawDistance}`);
  assert.ok(high.shadowDistance <= 140, `high shadow distance ${high.shadowDistance}`);
  assert.ok(high.particleScale <= 0.82, `high particles ${high.particleScale}`);
  assert.ok(ultra.drawDistance <= 800, `ultra draw ${ultra.drawDistance}`);
  assert.ok(ultra.shadowMap <= 2048, `ultra shadow ${ultra.shadowMap}`);
  assert.ok(medium.shadowMap <= 1024, `medium shadow ${medium.shadowMap}`);
  // Governor reacts inside one drift, not after seconds of saturation.
  const governor = new RenderGovernor();
  let steppedAt = -1;
  for (let i = 0; i < 120; i++) {
    if (governor.update(21, 1 / 60)) { steppedAt = i / 60; break; }
  }
  assert.ok(steppedAt > 0 && steppedAt < 0.8, `governor stepped at ${steppedAt}s`);
});

test("loading gate goes Drive, progress, ready, click, driving", () => {
  const gate = new LoadingGate({ stallMs: 45000, startedAt: 0 });
  let state = gate.update(
    { texturePct: 0, placed: 0, total: 947, authoredFinal: false, heroReady: false }, 0);
  assert.equal(state.phase, "textures");
  assert.equal(state.done, false);
  assert.equal(gate.acceptReady(), false, "click before ready must not drive");
  state = gate.update(
    { texturePct: 100, placed: 500, total: 947, authoredFinal: false, heroReady: true }, 5000);
  assert.equal(state.phase, "placing");
  assert.ok(state.pct < 100);
  assert.match(state.label, /Placing circuit 500 of 947/);
  state = gate.update(
    { texturePct: 100, placed: 947, total: 947, authoredFinal: true, heroReady: true }, 9000);
  assert.equal(state.done, true);
  assert.equal(state.pct, 100);
  assert.equal(state.label, "Circuit ready");
  assert.equal(state.retryVisible, false);
  assert.equal(gate.acceptReady(), true, "ready click starts driving");
  assert.equal(gate.state(9000).driving, true);
  assert.equal(gate.acceptReady(), false, "ready click fires once");
});

test("loading never shows static Circuit ready before the transition", () => {
  // The 0.13.0 stuck screen: textures done and authored final, but the
  // hero condition unmet. Bar and label must not claim ready.
  const waiting = evaluateLoading(
    { texturePct: 100, placed: 947, total: 947, authoredFinal: true, heroReady: false });
  assert.equal(waiting.ready, false);
  assert.ok(waiting.pct < 100, `pct ${waiting.pct}`);
  assert.notEqual(waiting.label, "Circuit ready");
  assert.equal(waiting.phase, "hero");
  // Wave 4 refinement is not part of the snapshot at all: authored
  // final plus hero present is ready even while refinement streams.
  const ready = evaluateLoading(
    { texturePct: 100, placed: 947, total: 947, authoredFinal: true, heroReady: true });
  assert.equal(ready.ready, true);
  assert.equal(ready.pct, 100);
});

test("loading retry only on a no progress stall and withdraws on progress", () => {
  const gate = new LoadingGate({ stallMs: 45000, startedAt: 0 });
  const stuck = { texturePct: 80, placed: 100, total: 947, authoredFinal: false, heroReady: false };
  let state = gate.update(stuck, 0);
  assert.equal(state.retryVisible, false);
  state = gate.update(stuck, 44999);
  assert.equal(state.retryVisible, false, "no retry before the stall window");
  state = gate.update(stuck, 45000);
  assert.equal(state.retryVisible, true, "retry after 45 s without progress");
  assert.match(state.label, /Still loading/);
  // Progress resumes: retry withdraws and the stage label returns.
  state = gate.update({ ...stuck, texturePct: 90 }, 46000);
  assert.equal(state.retryVisible, false);
  assert.match(state.label, /Loading circuit textures 90%/);
  // Retry success path: the load completes and ready wins over retry.
  state = gate.update(
    { texturePct: 100, placed: 947, total: 947, authoredFinal: true, heroReady: true }, 47000);
  assert.equal(state.done, true);
  assert.equal(state.retryVisible, false);
  assert.equal(state.label, "Circuit ready");
  // A late clock check can never overwrite the ready state.
  state = gate.state(47000 + 10 * 60 * 1000);
  assert.equal(state.done, true);
  assert.equal(state.retryVisible, false);
  assert.equal(state.label, "Circuit ready");
});

test("track height is continuous along the centreline, no staircase judder", () => {
  // Regression: queryTrack used to return the nearest sample height
  // with no interpolation, so on a grade the contact patches stepped
  // up to 0.30 m every 1.34 m and the tyres sank and freed in a
  // repeat judder on flat looking asphalt. Walking the centreline in
  // 5 cm steps must now be smooth everywhere, steepest descent
  // included: no single step may jump more than the grade allows.
  for (const fraction of [0.05, 0.43, 0.605, 0.80, 0.93]) {
    let previous: number | null = null;
    let maxJump = 0;
    for (let d = 0; d < 300; d += 0.05) {
      // Interpolate the walk position between samples; stepping to
      // nearest sample positions would jump the probe itself.
      const station = (fraction * TRACK_LENGTH + d) % TRACK_LENGTH;
      const spacing = TRACK_LENGTH / TRACK_SAMPLES.length;
      const index = Math.floor(station / spacing) % TRACK_SAMPLES.length;
      const next = TRACK_SAMPLES[(index + 1) % TRACK_SAMPLES.length];
      const a = TRACK_SAMPLES[index];
      const t = (station - index * spacing) / spacing;
      const query = queryTrack(
        a.x + (next.x - a.x) * t, a.z + (next.z - a.z) * t, index);
      if (previous !== null) {
        maxJump = Math.max(maxJump, Math.abs(query.height - previous));
      }
      previous = query.height;
    }
    assert.ok(maxJump < 0.02,
      `fraction ${fraction} height jump ${maxJump.toFixed(4)} m in 5 cm`);
  }
});

test("brake heat builds under sustained braking and cools after", () => {
  const hot = dyno("kaze-gt", 6,
    (_t, car) => car.forwardSpeed > 8
      ? { ...idle, brake: 1 }
      : { ...idle, throttle: 1 }, 55);
  const peak = Math.max(...hot.brakeHeat);
  assert.ok(peak > 0.55, `brake heat peak ${peak.toFixed(2)}`);
  assert.ok(hot.brakeHeat[0] >= hot.brakeHeat[2],
    "front discs run hotter than rears under pedal braking");
  const before = Math.max(...hot.brakeHeat);
  for (let i = 0; i < 120 * 20; i++) {
    stepCar(hot, { ...idle, throttle: 0.4 }, 1 / 120, "kaze-gt");
  }
  assert.ok(Math.max(...hot.brakeHeat) < before * 0.6,
    `brake heat cools ${before.toFixed(2)} to ${Math.max(...hot.brakeHeat).toFixed(2)}`);
});

test("volume settings default sane and clamp to the slider range", async () => {
  const { DEFAULT_AUDIO_VOLUMES, clampVolume, loadVolumes } =
    await import("../src/volumes.js");
  assert.equal(DEFAULT_AUDIO_VOLUMES.master, 0.95);
  assert.equal(clampVolume(2), 1.5);
  assert.equal(clampVolume(-1), 0);
  assert.equal(clampVolume(Number.NaN), 1);
  const loaded = loadVolumes();
  for (const value of Object.values(loaded)) {
    assert.ok(value >= 0 && value <= 1.5);
  }
});
