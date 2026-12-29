// Phase 1 tests: single road elevation formula and spatial collision.
// These import the new modules plus the live track samples, and they
// stay valid after track.ts, world.ts and roadRelief.ts are wired to
// surfaceHeight, because the expected heights are recomputed from the
// documented formula instead of from any one consumer.

import assert from "node:assert/strict";
import test from "node:test";
import {
  ROAD_HALF_WIDTH as TRACK_ROAD_HALF_WIDTH,
  TRACK_SAMPLES
} from "../src/sim/track.js";
import {
  applyTerrainTrench,
  ROAD_BASE_LIFT,
  ROAD_CROWN_HEIGHT,
  ROAD_HALF_WIDTH,
  ROAD_RUT_DEPTH,
  roadCrownDelta,
  roadProfileDelta,
  roadRutDelta,
  roadShoulderDrop,
  roadTerrainCeiling,
  sampleRoadHeight,
  terrainTrenchLimit,
  TERRAIN_TRENCH_CLEARANCE,
  TERRAIN_TRENCH_MARGIN,
  sampleRoadHeightInterpolated,
  sampleRoadSurface
} from "../src/sim/surfaceHeight.js";
import {
  COLLISION_CELL_SIZE,
  COLLISION_RESTITUTION,
  CollisionWorld,
  collisionScrubFactor,
  createCollisionResult,
  guardrailLateral,
  isPlacementClear,
  minPropLateral,
  obbPlacementRadius,
  placementClearance,
  setCarCapsuleBody,
  type CarCapsuleBody
} from "../src/sim/collision.js";
import {
  createCarState,
  sampleGroundPose,
  stepCar,
  SIM_STEP
} from "../src/sim/car.js";
import { CAR_SPECS, getCarSpec } from "../src/sim/cars.js";
import {
  ensureGuardrailColliders,
  worldCollision
} from "../src/sim/worldColliders.js";

const EPS = 1e-9;

function approx(actual: number, expected: number, tolerance: number, label: string): void {
  assert.ok(
    Math.abs(actual - expected) <= tolerance,
    `${label}: expected ${expected}, got ${actual}`
  );
}

// Independent recomputation of the documented profile, with literals,
// so a silent constant change in surfaceHeight fails here.
function expectedProfile(lateral: number): number {
  const abs = Math.abs(lateral);
  const t = lateral / 5.55;
  const crown = abs < 5.55 ? 0.025 * (1 - t * t) : 0;
  const rutA = Math.exp(-(((abs - 1.95) / 0.38) ** 2));
  const rutB = Math.exp(-(((abs - 3.6) / 0.38) ** 2));
  const rut = -0.008 * Math.min(1, rutA + rutB);
  const shoulder = abs > 5.55 ? (abs - 5.55) * 0.035 : 0;
  return crown + rut - shoulder;
}

test("surfaceHeight constants match the track road width", () => {
  assert.equal(ROAD_HALF_WIDTH, TRACK_ROAD_HALF_WIDTH);
  assert.equal(ROAD_HALF_WIDTH, 5.55);
  assert.equal(ROAD_BASE_LIFT, 0.04);
  assert.equal(ROAD_CROWN_HEIGHT, 0.025);
  assert.equal(ROAD_RUT_DEPTH, 0.008);
});

test("crown peaks at 0.025, reaches zero at the edges, never negative", () => {
  approx(roadCrownDelta(0), 0.025, EPS, "crown centre");
  approx(roadCrownDelta(ROAD_HALF_WIDTH), 0, EPS, "crown right edge");
  approx(roadCrownDelta(-ROAD_HALF_WIDTH), 0, EPS, "crown left edge");
  approx(roadCrownDelta(9), 0, EPS, "crown beyond edge");
  for (let lateral = -12; lateral <= 12; lateral += 0.05) {
    const crown = roadCrownDelta(lateral);
    assert.ok(crown >= 0 && crown <= 0.025, `crown bound at ${lateral}: ${crown}`);
  }
});

test("ruts are shallow, symmetric and bounded by the rut depth", () => {
  approx(roadRutDelta(1.95), -0.008, 0.0001, "rut inner centre");
  approx(roadRutDelta(-3.6), -0.008, 0.0001, "rut outer centre");
  assert.ok(Math.abs(roadRutDelta(0)) < 0.0001, "rut near zero at centre");
  for (let lateral = -12; lateral <= 12; lateral += 0.05) {
    const rut = roadRutDelta(lateral);
    assert.ok(rut <= 0 && rut >= -0.008, `rut bound at ${lateral}: ${rut}`);
    approx(rut, roadRutDelta(-lateral), EPS, `rut symmetry at ${lateral}`);
  }
});

test("shoulder drop is zero on the road and linear beyond the edge", () => {
  approx(roadShoulderDrop(5.55), 0, EPS, "shoulder at edge");
  approx(roadShoulderDrop(-3), 0, EPS, "shoulder on road");
  approx(roadShoulderDrop(6.55), 0.035, EPS, "shoulder one metre out");
  approx(roadShoulderDrop(-8.55), 0.105, EPS, "shoulder three metres out");
});

test("profile is continuous across the paved edge", () => {
  const inside = roadProfileDelta(ROAD_HALF_WIDTH - 0.0001);
  const outside = roadProfileDelta(ROAD_HALF_WIDTH + 0.0001);
  assert.ok(Math.abs(inside - outside) < 0.0001, `edge step ${inside - outside}`);
});

test("every track station follows the one elevation formula", () => {
  const laterals = [-8, -5.55, -5, -2.5, -1.95, 0, 1.95, 2.5, 5, 5.55, 8];
  assert.equal(TRACK_SAMPLES.length, 1800);
  for (const sample of TRACK_SAMPLES) {
    for (const lateral of laterals) {
      const expected = sample.y - sample.bank * lateral + 0.04 + expectedProfile(lateral);
      approx(sampleRoadHeight(sample, lateral), expected, 1e-9,
        `station ${sample.s} lateral ${lateral}`);
      approx(sampleRoadSurface(sample, lateral), expected, 1e-9,
        `surface alias station ${sample.s} lateral ${lateral}`);
    }
  }
});

test("interpolated height blends centreline and bank, clamps blend", () => {
  const a = { y: 10, bank: 0.04 };
  const b = { y: 12, bank: -0.02 };
  approx(sampleRoadHeightInterpolated(a, b, 0, 2), sampleRoadHeight(a, 2), EPS, "blend 0");
  approx(sampleRoadHeightInterpolated(a, b, 1, 2), sampleRoadHeight(b, 2), EPS, "blend 1");
  const mid = { y: 11, bank: 0.01 };
  approx(sampleRoadHeightInterpolated(a, b, 0.5, 2), sampleRoadHeight(mid, 2), EPS, "blend half");
  approx(sampleRoadHeightInterpolated(a, b, -3, 2), sampleRoadHeight(a, 2), EPS, "blend clamp low");
  approx(sampleRoadHeightInterpolated(a, b, 4, 2), sampleRoadHeight(b, 2), EPS, "blend clamp high");
  // Neighbouring real stations: midpoint sits between the endpoints on
  // a monotone stretch and never jumps by more than the endpoint gap.
  for (let i = 0; i < TRACK_SAMPLES.length; i += 37) {
    const s0 = TRACK_SAMPLES[i];
    const s1 = TRACK_SAMPLES[(i + 1) % TRACK_SAMPLES.length];
    const h0 = sampleRoadHeight(s0, 1.5);
    const h1 = sampleRoadHeight(s1, 1.5);
    const hm = sampleRoadHeightInterpolated(s0, s1, 0.5, 1.5);
    approx(hm, (h0 + h1) / 2, 1e-9, `station midpoint ${i}`);
  }
});

test("terrain ceiling stays below the road surface", () => {
  for (const sample of TRACK_SAMPLES) {
    approx(
      roadTerrainCeiling(sample, 3),
      sampleRoadHeight(sample, 3) - 0.14,
      EPS,
      `terrain ceiling station ${sample.s}`
    );
  }
});

function makeBody(
  x: number, z: number, vx: number, vz: number, yaw: number
): CarCapsuleBody {
  return setCarCapsuleBody(
    { x: 0, z: 0, vx: 0, vz: 0, yaw: 0, halfWheelbase: 0, radius: 0 },
    x, z, vx, vz, yaw, 2.78, 1.9
  );
}

function assertCarClear(world: CollisionWorld, body: CarCapsuleBody): void {
  const fx = Math.cos(body.yaw);
  const fz = Math.sin(body.yaw);
  for (const sign of [1, -1]) {
    const cx = body.x + fx * body.halfWheelbase * sign;
    const cz = body.z + fz * body.halfWheelbase * sign;
    assert.equal(
      world.overlapsCircle(cx, cz, body.radius), false,
      `axle circle still penetrating at ${cx}, ${cz}`
    );
  }
}

test("guardrail segment: zero penetration, tangential slide, restitution", () => {
  const world = new CollisionWorld();
  assert.equal(COLLISION_CELL_SIZE, 16);
  const railId = world.addSegment(-20, 5, 20, 5, 0.15, { tag: "guardrail" });
  // Car heading +x, drifting toward the rail at +z, already overlapping.
  const body = makeBody(0, 4.3, 12, 6, 0);
  const result = createCollisionResult();
  world.resolveCar(body, result);
  assert.equal(result.hit, true);
  assert.equal(result.colliderId, railId);
  assert.equal(result.tag, "guardrail");
  assert.ok(result.penetration > 0, "penetration reported");
  approx(result.impactSpeed, 6, 1e-9, "impact speed");
  approx(result.normalX, 0, 1e-9, "normal x");
  approx(result.normalZ, -1, 1e-9, "normal z points back to the road");
  assertCarClear(world, body);
  // Pushed back to exactly touching: centre z = 5 - 0.15 - radius.
  approx(body.z, 5 - 0.15 - body.radius, 1e-9, "resolved z");
  // Separation speed is restitution times impact, tangential scrubbed.
  approx(body.vz, -COLLISION_RESTITUTION * 6, 1e-9, "restitution vz");
  assert.ok(body.vx > 12 * 0.88 && body.vx < 12 * 0.96,
    `tangential scrub keep in range, vx ${body.vx}`);
  approx(body.vx, 12 * collisionScrubFactor(6), 1e-9, "scrub factor applied once");
});

test("resting guardrail scrape keeps tangential speed", () => {
  const world = new CollisionWorld();
  world.addSegment(-20, 5, 20, 5, 0.15);
  const body = makeBody(0, 4.35, 15, 0.1, 0);
  const result = world.resolveCar(body, createCollisionResult());
  assert.equal(result.hit, true);
  assertCarClear(world, body);
  approx(body.vx, 15, 1e-9, "no scrub on a resting scrape");
  approx(body.vz, 0, 1e-9, "inward drift cancelled, no bounce");
});

test("building OBB: rotated box pushes the car out and deflects it", () => {
  const world = new CollisionWorld();
  const yaw = Math.PI / 6;
  world.addObb(10, 0, 4, 2, yaw, { tag: "building" });
  // Approach the -x face of the box along its local normal direction.
  const nx = -Math.cos(yaw);
  const nz = -Math.sin(yaw);
  const faceX = 10 + nx * 4;
  const faceZ = 0 + nz * 4;
  const body = makeBody(faceX + nx * 0.4, faceZ + nz * 0.4, -nx * 8, -nz * 8, yaw);
  const result = world.resolveCar(body, createCollisionResult());
  assert.equal(result.hit, true);
  assert.equal(result.tag, "building");
  assertCarClear(world, body);
  approx(result.normalX, nx, 1e-6, "obb normal x");
  approx(result.normalZ, nz, 1e-6, "obb normal z");
  approx(result.impactSpeed, 8, 1e-6, "obb impact speed");
  // Head-on hit: velocity returns along the normal at restitution.
  approx(body.vx, nx * COLLISION_RESTITUTION * 8, 1e-6, "obb bounce vx");
  approx(body.vz, nz * COLLISION_RESTITUTION * 8, 1e-6, "obb bounce vz");
});

test("car centre inside an OBB exits through the nearest face", () => {
  const world = new CollisionWorld();
  world.addObb(0, 0, 5, 2, 0);
  const body = makeBody(0, 1.2, 0, 3, 0);
  const result = world.resolveCar(body, createCollisionResult());
  assert.equal(result.hit, true);
  assertCarClear(world, body);
  assert.ok(body.z > 2, `exited the near face, z ${body.z}`);
});

test("tree circle: zero penetration and tangential deflection", () => {
  const world = new CollisionWorld();
  world.addCircle(6, 0, 0.35, { tag: "tree" });
  const body = makeBody(4.4, 0.55, 10, -2, 0);
  const result = world.resolveCar(body, createCollisionResult());
  assert.equal(result.hit, true);
  assert.equal(result.tag, "tree");
  assertCarClear(world, body);
  // Velocity no longer points into the tree.
  const intoTree = body.vx * result.normalX + body.vz * result.normalZ;
  assert.ok(intoTree >= -1e-9, `velocity still inward: ${intoTree}`);
  assert.ok(body.vx > 0, "car keeps moving past the tree");
});

test("corner of two guardrails resolves with zero penetration", () => {
  const world = new CollisionWorld();
  world.addSegment(-20, 5, 5, 5, 0.15);
  world.addSegment(5, 5, 5, -20, 0.15);
  // Front axle centre is inside both capsules but still on the road
  // side of both lines, as after one physics substep into the corner.
  const body = makeBody(3.6, 3.6, 7, 7, Math.PI / 4);
  const result = world.resolveCar(body, createCollisionResult());
  assert.equal(result.hit, true);
  assert.ok(result.contacts >= 2, `corner contacts ${result.contacts}`);
  assertCarClear(world, body);
});

test("spatial hash only returns nearby colliders", () => {
  const world = new CollisionWorld();
  const nearId = world.addCircle(2, 2, 0.4);
  world.addCircle(300, -260, 0.4);
  world.addObb(-400, 380, 6, 4, 0.3);
  world.addSegment(500, 500, 560, 500, 0.15);
  assert.equal(world.size, 4);
  const out: number[] = [];
  const count = world.queryIds(0, 0, 3, out);
  assert.equal(count, 1);
  assert.deepEqual(out, [nearId]);
  assert.equal(world.overlapsCircle(0, 0, 1), false);
  assert.equal(world.overlapsCircle(2, 2, 0.5), true);
  world.clear();
  assert.equal(world.size, 0);
  assert.equal(world.queryIds(2, 2, 3, out), 0);
});

test("register accepts the discriminated collider inputs", () => {
  const world = new CollisionWorld();
  const a = world.register({ kind: "segment", ax: 0, az: 8, bx: 10, bz: 8, radius: 0.2 });
  const b = world.register({ kind: "obb", x: 30, z: 0, halfX: 3, halfZ: 2, yaw: 0.5 });
  const c = world.register({ kind: "circle", x: -30, z: 0, radius: 0.5 });
  assert.deepEqual([a, b, c], [0, 1, 2]);
  assert.equal(world.overlapsCircle(5, 8, 0.1), true);
  assert.equal(world.overlapsCircle(30, 0, 0.5), true);
  assert.equal(world.overlapsCircle(-30, 0, 0.1), true);
});

test("placement margin helpers enforce corridor plus 0.8 m", () => {
  approx(placementClearance(8.8, 9.6), 0.8, EPS, "clearance at margin");
  assert.equal(isPlacementClear(8.8, 9.6), true);
  assert.equal(isPlacementClear(8.8, 9.59), false);
  assert.equal(isPlacementClear(8.8, -10.4, 0.8), true);
  assert.equal(isPlacementClear(8.8, -10.39, 0.8), false);
  approx(minPropLateral(7.35, 0.5), 8.65, EPS, "min prop lateral");
  approx(guardrailLateral(7.35, 1), 7.35, EPS, "guardrail right");
  approx(guardrailLateral(7.35, -1), -7.35, EPS, "guardrail left");
});

test("scrub factor stays inside the 0.88 to 0.96 band for impacts", () => {
  approx(collisionScrubFactor(0), 1, EPS, "no impact");
  approx(collisionScrubFactor(0.25), 1, EPS, "resting threshold");
  for (let speed = 0.3; speed <= 40; speed += 0.7) {
    const keep = collisionScrubFactor(speed);
    assert.ok(keep >= 0.88 && keep <= 0.96, `scrub at ${speed}: ${keep}`);
  }
});

test("terrain trench ceiling holds inside margin and rises smoothly outside", () => {
  for (const sample of TRACK_SAMPLES) {
    for (const lateral of [-8.05, -5.55, 0, 5.55, 8.05]) {
      const limit = terrainTrenchLimit(sample, lateral);
      approx(limit, sampleRoadHeight(sample, lateral) - TERRAIN_TRENCH_CLEARANCE,
        EPS, `trench inside station ${sample.s} lateral ${lateral}`);
      assert.ok(applyTerrainTrench(1e6, sample, lateral) <=
        sampleRoadHeight(sample, lateral) - 0.12,
        "terrain can never poke through the road inside the margin");
    }
  }
  const sample = TRACK_SAMPLES[400];
  const edge = ROAD_HALF_WIDTH + TERRAIN_TRENCH_MARGIN;
  const inside = terrainTrenchLimit(sample, edge);
  const justOutside = terrainTrenchLimit(sample, edge + 0.01);
  assert.ok(Math.abs(justOutside - inside) < 0.01,
    "trench limit is continuous at the margin, no step for a triangle to bridge");
  let previous = -Infinity;
  for (let lateral = edge; lateral <= edge + 8; lateral += 0.5) {
    const limit = terrainTrenchLimit(sample, lateral) -
      sampleRoadHeight(sample, lateral);
    assert.ok(limit >= previous - EPS, "trench wall rises monotonically");
    previous = limit;
  }
  approx(applyTerrainTrench(Number.NaN, sample, 0),
    terrainTrenchLimit(sample, 0), EPS, "nan terrain clamps to the limit");
});

test("surface height never returns NaN for bad input", () => {
  const sample = { y: Number.NaN, bank: Number.POSITIVE_INFINITY };
  assert.ok(Number.isFinite(sampleRoadHeight(sample, Number.NaN)));
  assert.ok(Number.isFinite(
    sampleRoadHeightInterpolated(sample, sample, Number.NaN, Number.NaN)));
  assert.ok(Number.isFinite(roadProfileDelta(Number.NaN)));
});

test("visual ribbon lateral interpolation stays under 5 mm grounding error", () => {
  // Offsets mirror buildRoad in world.ts. Between vertices the
  // ribbon is linear while the formula curves through crown and
  // ruts; that gap is the true tire to visual road error on the
  // paved surface and shoulder out to 7.4 m.
  const offsets = [-7.4, -6.4, -5.9, -5.55, -4.6, -3.6, -3.4, -2.35,
    -1.95, -1.7, -0.85, 0, 0.85, 1.7, 1.95, 2.35, 3.4, 3.6, 4.6,
    5.55, 5.9, 6.4, 7.4];
  let maxError = 0;
  for (const sample of TRACK_SAMPLES) {
    for (let i = 0; i < offsets.length - 1; i++) {
      const a = offsets[i];
      const b = offsets[i + 1];
      const ha = sampleRoadHeight(sample, a);
      const hb = sampleRoadHeight(sample, b);
      for (let k = 1; k < 10; k++) {
        const lateral = a + (b - a) * k / 10;
        const linear = ha + (hb - ha) * k / 10;
        maxError = Math.max(maxError,
          Math.abs(linear - sampleRoadHeight(sample, lateral)));
      }
    }
  }
  assert.ok(maxError <= 0.005, `ribbon grounding error ${maxError} m`);
});

test("corner hit deflects velocity off both walls", () => {
  const world = new CollisionWorld();
  world.addSegment(-20, 5, 5, 5, 0.15);
  world.addSegment(5, 5, 5, -20, 0.15);
  const body = makeBody(3.6, 3.6, 7, 7, Math.PI / 4);
  const result = world.resolveCar(body, createCollisionResult());
  assert.equal(result.hit, true);
  assertCarClear(world, body);
  assert.ok(body.vx < 0, `vx deflects off the side wall, got ${body.vx}`);
  assert.ok(body.vz < 0, `vz deflects off the top wall, got ${body.vz}`);
});

test("obb placement radius follows rotation against the road", () => {
  approx(obbPlacementRadius(4, 2, 0), 2, EPS, "aligned box lateral extent");
  approx(obbPlacementRadius(4, 2, Math.PI / 2), 4, EPS, "square box extent");
  const radius = obbPlacementRadius(4, 2, Math.PI / 4);
  approx(radius, (4 + 2) * Math.SQRT1_2, EPS, "diagonal box extent");
  assert.equal(isPlacementClear(8.8, 8.8 + 0.8 + radius, radius), true);
  assert.equal(isPlacementClear(8.8, 8.8 + 0.79 + radius, radius), false);
});

test("guardrail spatial hash candidate count stays bounded on a full lap", () => {
  assert.equal(ensureGuardrailColliders() >= 900, true);
  const out: number[] = [];
  let max = 0;
  let sum = 0;
  for (const sample of TRACK_SAMPLES) {
    const count = worldCollision.queryIds(sample.x, sample.z, 2.4, out);
    max = Math.max(max, count);
    sum += count;
  }
  assert.ok(max <= 32, `broadphase max candidates ${max}`);
  assert.ok(sum / TRACK_SAMPLES.length <= 12,
    `broadphase mean candidates ${sum / TRACK_SAMPLES.length}`);
});

test("ground plane residual stays inside suspension travel on a full lap", () => {
  for (const spec of CAR_SPECS) {
    let maxResidual = 0;
    for (let i = 0; i < TRACK_SAMPLES.length; i += 3) {
      const sample = TRACK_SAMPLES[i];
      for (const yawOffset of [0, 0.5, -0.5]) {
        const pose = sampleGroundPose(
          sample.x, sample.z, sample.heading + yawOffset, spec, i);
        for (const residual of pose.residual) {
          maxResidual = Math.max(maxResidual, Math.abs(residual));
        }
        assert.ok(Number.isFinite(pose.y), `${spec.id} finite ground y`);
      }
    }
    assert.ok(maxResidual < 0.04,
      `${spec.id} max plane residual ${maxResidual} m`);
    assert.ok(maxResidual < 0.085,
      `${spec.id} residual inside suspension clamp`);
  }
});

test("limiter state is exposed for exhaust and audio", () => {
  const spec = getCarSpec("kaze-gt");
  const car = createCarState(spec);
  assert.equal(car.atLimiter, false);
  // Top gear at the limiter: place the car on the start straight
  // at near top speed under full throttle.
  const topSpeed = spec.gearSpeeds[spec.gearSpeeds.length - 1];
  car.vx = Math.cos(car.yaw) * topSpeed * 0.99;
  car.vz = Math.sin(car.yaw) * topSpeed * 0.99;
  car.gear = spec.gearSpeeds.length;
  car.throttlePedal = 1;
  const bangsBefore = car.exhaustBangCount;
  let sawLimiter = false;
  for (let i = 0; i < 240; i++) {
    stepCar(car, {
      steer: 0, throttle: 1, brake: 0, handbrake: false, nitro: false
    }, SIM_STEP, spec);
    if (car.atLimiter) sawLimiter = true;
    assert.ok(Number.isFinite(car.x + car.z + car.y), "finite pose at limiter");
  }
  assert.equal(sawLimiter, true);
  assert.ok(car.exhaustBangCount > bangsBefore, "limiter spends bang events");
});
