import assert from "node:assert/strict";
import test from "node:test";
import { createCarState, maxSteerLock, resetCarToStation, stepCar, type CarInput } from "../src/sim/car.js";
import { DriftTracker, GhostRecorder, LapTracker, sampleGhost } from "../src/sim/race.js";
import { QUALITY_PROFILES, RenderGovernor, renderScaleForWidth } from "../src/sim/quality.js";
import { TRACK_LENGTH, queryTrack, sampleAtDistance } from "../src/sim/track.js";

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

test("track is a closed coastal circuit in the target length range", () => {
  assert.ok(TRACK_LENGTH > 2100 && TRACK_LENGTH < 2750, `length ${TRACK_LENGTH}`);
  const start = sampleAtDistance(0);
  const query = queryTrack(start.x, start.z, -1);
  assert.ok(Math.abs(query.lateral) < 0.5);
  assert.ok(query.station < 5 || query.station > TRACK_LENGTH - 5);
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
  assert.ok(maxSteerLock(25, -1, 0.35) > maxSteerLock(25, 1, 0.35));
});

test("right steering yaws right and left steering yaws left", () => {
  const right = drive(3.2, { throttle: 0.85 }, (t, input) => { input.steer = t > 1.4 ? 0.75 : 0; });
  const left = drive(3.2, { throttle: 0.85 }, (t, input) => { input.steer = t > 1.4 ? -0.75 : 0; });
  assert.ok(right.yawRate > -0.15);
  assert.ok(right.yaw > left.yaw + 0.25, `right ${right.yaw} left ${left.yaw}`);
});

test("handbrake initiates a catchable drift", () => {
  const car = createCarState();
  for (let i = 0; i < 120 * 4; i++) {
    const t = i / 120;
    stepCar(car, {
      steer: t < 2 ? 0 : t < 2.55 ? 0.9 : -0.55,
      throttle: t < 2.55 ? 1 : 0.72,
      brake: 0,
      handbrake: t >= 2 && t < 2.55,
      nitro: false
    });
  }
  assert.ok(car.skid > 0.08 || Math.abs(car.slipAngle) > 0.08, `skid ${car.skid} slip ${car.slipAngle}`);
  assert.ok(Number.isFinite(car.x + car.z + car.yaw));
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

test("render scale respects quality width targets and governor floor", () => {
  const pocoCss = 1356;
  const pocoDpr = 2;
  const high = renderScaleForWidth(pocoCss, pocoDpr, QUALITY_PROFILES.high, 1);
  assert.ok(Math.abs(high * pocoCss - 1920) < 2);
  const emergency = renderScaleForWidth(pocoCss, pocoDpr, QUALITY_PROFILES.high, 0.75);
  assert.ok(Math.abs(emergency * pocoCss - 1440) < 2);
  const low = renderScaleForWidth(1230, 2, QUALITY_PROFILES.low, 1);
  assert.ok(Math.abs(low * 1230 - 1280) < 2);

  const governor = new RenderGovernor();
  let changed = false;
  for (let i = 0; i < 180; i++) changed = governor.update(28, 1 / 60) || changed;
  assert.ok(changed);
  assert.ok(governor.scale < 1);
});
