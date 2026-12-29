// Phase 3 and 4 VFX and audio pure helper tests.
// Compile and run standalone, tsconfig.test.json does not include
// this file yet:
//   npx tsc tests/phase34.test.ts --outDir .test-dist-phase34 \
//     --module NodeNext --moduleResolution NodeNext --target ES2022 \
//     --strict --skipLibCheck --lib ES2022,DOM,DOM.Iterable
//   node --test .test-dist-phase34/tests/phase34.test.js
import assert from "node:assert/strict";
import test from "node:test";
import {
  HORN_FREQUENCIES,
  SynthAudio,
  engineOrderGain,
  engineProfileForSpec,
  flutterPlan,
  freeRevAudible,
  freeRevStep,
  limiterGate,
  slapbackSendLevel
} from "../src/audio.js";
import { CAR_SPECS, getCarSpec } from "../src/sim/cars.js";
import {
  SURFACE_GRAMMAR,
  TireEffectsSystem,
  TireMarkSystem,
  createWheelSamples,
  heatMappedMarkInto,
  skidHeatStep,
  smokeAlphaAt,
  smokeDriftAmount,
  smokeFlipbookFrame,
  smokeScaleAt,
  tireEffectsBudget
} from "../src/render/tireEffects.js";
import {
  ExhaustFxSystem,
  exhaustFlameEnvelope,
  exhaustLightIntensity,
  flameGradientInto,
  shockDiamond
} from "../src/render/exhaustFx.js";

test("horn is the 400 plus 500 dual tone and safe before start", () => {
  assert.deepEqual([...HORN_FREQUENCIES], [400, 500]);
  const audio = new SynthAudio();
  audio.hornStart();
  audio.hornStart();
  audio.hornStop();
  audio.hornStop();
  audio.freeRev(true);
  assert.equal(audio.isFreeRevving, true);
  audio.freeRev(false);
  assert.equal(audio.isFreeRevving, false);
  audio.setNitroSound(true, 0.8);
  audio.setNitroSound(null);
  audio.turboRelease(0.9);
});

test("engine profiles differ per car from existing spec fields", () => {
  const byId = new Map(CAR_SPECS.map((spec) => [spec.id, engineProfileForSpec(spec)]));
  const kaze = byId.get("kaze-gt");
  const sakura = byId.get("sakura-rz");
  const vulcano = byId.get("toro-v12");
  assert.ok(kaze && sakura && vulcano);
  assert.ok(kaze.low > sakura.low, "twin turbo V6 carries the low layer");
  assert.ok(sakura.mid > kaze.mid, "inline six sings in the mid layer");
  assert.ok(vulcano.high > kaze.high, "NA V12 screams in the high layer");
  assert.equal(vulcano.turboWhistle, 0);
  assert.equal(kaze.flutter, true);
  assert.equal(sakura.flutter, true);
  assert.equal(vulcano.flutter, false);
  for (const spec of CAR_SPECS) {
    const profile = engineProfileForSpec(spec);
    assert.ok(profile.low > 0 && profile.mid > 0 && profile.high > 0, spec.id);
  }
});

test("limiter gate is a hard cut, flutter plan descends", () => {
  assert.ok(limiterGate(0.1) < 0.2);
  assert.equal(limiterGate(0.8), 1);
  assert.equal(limiterGate(1.1), limiterGate(0.1));
  const plan = flutterPlan(1);
  assert.ok(plan.chirps >= 5 && plan.chirps <= 7);
  assert.ok(plan.spacing >= 1 / 18 && plan.spacing <= 1 / 14);
  assert.ok(plan.endHz < plan.startHz);
});

test("free rev climbs, bounces off the limiter, falls to idle", () => {
  const spec = getCarSpec("kaze-gt");
  let rpm = spec.idleRpm;
  let hits = 0;
  for (let i = 0; i < 240; i++) {
    const [next, hit] = freeRevStep(rpm, 1, spec.idleRpm, spec.redline, 1 / 60);
    rpm = next;
    if (hit) hits++;
    assert.ok(rpm <= spec.redline);
  }
  assert.ok(hits >= 2, "holding full throttle tat tat tats");
  for (let i = 0; i < 240; i++) {
    [rpm] = freeRevStep(rpm, 0, spec.idleRpm, spec.redline, 1 / 60);
  }
  assert.ok(rpm < spec.idleRpm * 1.25);
});

test("smoke flipbook frame, scale, and alpha envelopes", () => {
  assert.ok(smokeFlipbookFrame(0, 0.1) <= 3);
  assert.equal(smokeFlipbookFrame(1, 0.1), 15);
  assert.ok(smokeFlipbookFrame(0.5, 0.1) > smokeFlipbookFrame(0.1, 0.1));
  assert.ok(Math.abs(smokeScaleAt(0) - 0.35) < 0.001);
  assert.ok(Math.abs(smokeScaleAt(1) - 2.8) < 0.001);
  assert.ok(smokeScaleAt(0.5) > smokeScaleAt(0.2));
  assert.equal(smokeAlphaAt(0, 0.4), 0);
  assert.ok(smokeAlphaAt(0.3, 0.4) > smokeAlphaAt(0.95, 0.4));
});

test("skid heat builds under slip and maps colour and width", () => {
  let heat = 0;
  for (let i = 0; i < 60; i++) heat = skidHeatStep(heat, 1, 1.1, 1 / 60);
  assert.ok(heat > 0.6, "one second of full drift is hot");
  for (let i = 0; i < 300; i++) heat = skidHeatStep(heat, 0, 1, 1 / 60);
  assert.ok(heat < 0.15, "rolling straight cools the tire");

  const cold = new Float64Array(5);
  const hot = new Float64Array(5);
  heatMappedMarkInto(cold, SURFACE_GRAMMAR.asphalt, 0);
  heatMappedMarkInto(hot, SURFACE_GRAMMAR.asphalt, 1);
  assert.ok(cold[0] > hot[0], "cold scrub is lighter than hot rubber");
  assert.ok(hot[3] > cold[3], "hot mark is more opaque");
  assert.ok(hot[4] > cold[4], "hot mark is wider");
  assert.ok(Math.abs(hot[0] - SURFACE_GRAMMAR.asphalt.mark.r) < 0.001);

  const dirt = new Float64Array(5);
  heatMappedMarkInto(dirt, SURFACE_GRAMMAR.dirt, 1);
  assert.ok(dirt[0] > dirt[2], "loose mark keeps its brown surface tint");
});

test("tire effects facade builds smoke pool and updates headless", () => {
  const fx = new TireEffectsSystem(null, "high");
  assert.equal(fx.stats.smokeCapacity, 320);
  assert.equal(fx.stats.drawCalls, 3);
  const wheels = createWheelSamples();
  for (const wheel of wheels) {
    wheel.x = wheel.front ? 1.3 : -1.5;
    wheel.z = wheel.side * 0.8;
    wheel.y = 0;
  }
  const state = {
    x: 0, y: 0, z: 0, yaw: 0, vx: 18, vz: 6,
    forwardSpeed: 18, sideSpeed: 6, slipAngle: 0.42,
    skid: 0.9, feedbackSkid: 0.9, wheelSlip: 0.4,
    surface: "asphalt" as const, handbrakeLock: 0,
    brakeHeat: [0.9, 0.2, 0.85, 0.2], smokeScale: 1
  };
  for (let i = 0; i < 30; i++) {
    for (const wheel of wheels) {
      wheel.x += state.vx / 60;
      wheel.z += state.vz / 60;
    }
    fx.update(1 / 60, state, wheels, undefined, { heightAt: () => 0.5 });
  }
  assert.ok(fx.stats.smokeParticles > 0, "drift emits flipbook smoke");
  assert.ok(fx.stats.markSegments > 0, "drift lays connected marks");
  fx.setSmokeEnabled(false);
  assert.equal(fx.stats.drawCalls, 3, "stats sync on next update");
  fx.update(1 / 60, state, wheels);
  assert.equal(fx.stats.drawCalls, 2);
  fx.dispose();
});

test("exhaust gradient is HDR, nitro is cyan, envelope attacks fast", () => {
  const core = new Float64Array(3);
  const tongue = new Float64Array(3);
  flameGradientInto(core, 0, 0);
  flameGradientInto(tongue, 1, 0);
  assert.ok(Math.max(...core) > 1.15, "core crosses the bloom threshold");
  assert.ok(tongue[0] > tongue[2], "tongue cools to amber");
  const nitro = new Float64Array(3);
  flameGradientInto(nitro, 0.7, 1);
  assert.ok(nitro[2] > nitro[0], "nitro jet is cyan");
  assert.ok(shockDiamond(0.1) >= 0 && shockDiamond(1) === 0);
  assert.equal(exhaustFlameEnvelope(0.1, 0.9, 1 / 60), 0.9);
  assert.ok(exhaustFlameEnvelope(0.9, 0, 1 / 60) < 0.9);
});

test("exhaust fx builds crossed planes and one pooled light", () => {
  const fx = new ExhaustFxSystem(null, {
    tips: [{ y: 0.32, z: -0.57 }, { y: 0.32, z: 0.57 }],
    tune: 1
  });
  assert.equal(fx.tipCount, 2);
  assert.equal(fx.light.distance, 4.5);
  assert.equal(fx.light.decay, 2);
  fx.triggerBang(1);
  fx.update(1 / 60, { exhaustFlame: 0.8, exhaustBang: 0.9 });
  assert.ok(fx.intensity > 0.5);
  assert.ok(fx.light.intensity > 0);
  for (let i = 0; i < 20; i++) {
    fx.update(1 / 60, { nitroActive: true, boostLevel: 1 });
  }
  assert.ok(fx.nitroBlend > 0.8);
  assert.ok(fx.light.intensity >= 3.2 * 0.8);
  fx.clear();
  assert.equal(fx.light.intensity, 0);
  fx.dispose();
});

test("smoke budgets are instanced flipbook pools per quality", () => {
  assert.equal(tireEffectsBudget("low").smokeParticles, 120);
  assert.equal(tireEffectsBudget("medium").smokeParticles, 200);
  assert.equal(tireEffectsBudget("high").smokeParticles, 320);
  assert.equal(tireEffectsBudget("ultra").smokeParticles, 450);
  assert.equal(tireEffectsBudget("low").markSegments, 900);
  for (const quality of ["low", "medium", "high", "ultra"] as const) {
    const fx = new TireEffectsSystem(null, quality);
    assert.equal(fx.smokeSystem.isInstanced, true, quality);
    assert.equal(fx.smokeSystem.drawCalls, 1, quality);
    assert.equal(fx.stats.smokeCapacity,
      tireEffectsBudget(quality).smokeParticles, quality);
    assert.equal(fx.stats.drawCalls, 3, "marks plus spray plus smoke");
    fx.dispose();
    assert.equal(fx.stats.drawCalls, 0);
  }
  const cruising = {
    x: 0, y: 0, z: 0, yaw: 0, vx: 20, vz: 0,
    forwardSpeed: 20, sideSpeed: 0, slipAngle: 0.01,
    skid: 0, feedbackSkid: 0, wheelSlip: 0,
    surface: "asphalt" as const, handbrakeLock: 0
  };
  assert.ok(smokeDriftAmount(cruising) < 0.04, "clean rolling lays no smoke");
  assert.ok(smokeDriftAmount({
    ...cruising, slipAngle: 0.2, feedbackSkid: 0.8, sideSpeed: 5
  }) > 0.5, "drift past 0.14 rad slip smokes");
});

test("skid ribbon vertices sample height at every corner", () => {
  const marks = new TireMarkSystem(null, "high");
  const wheels = createWheelSamples();
  const heightAt = (x: number, z: number): number => x * 0.08 + z * 0.05;
  const state = {
    x: 0, y: 0, z: 0, yaw: 0, vx: 18, vz: 6,
    forwardSpeed: 18, sideSpeed: 6, slipAngle: 0.42,
    skid: 0.9, feedbackSkid: 0.9, wheelSlip: 0.4,
    surface: "asphalt" as const, handbrakeLock: 0
  };
  for (const wheel of wheels) {
    wheel.x = wheel.front ? 1.3 : -1.5;
    wheel.z = wheel.side * 0.8;
    wheel.y = heightAt(wheel.x, wheel.z);
  }
  for (let i = 0; i < 20; i++) {
    for (const wheel of wheels) {
      wheel.x += state.vx / 60;
      wheel.z += state.vz / 60;
      wheel.y = heightAt(wheel.x, wheel.z);
    }
    marks.update(1 / 60, state, wheels, undefined, { heightAt });
  }
  assert.ok(marks.activeSegments > 0, "connected segments emitted");
  const mesh = marks.group.children[0] as unknown as {
    geometry: { getAttribute(name: string): {
      array: Float32Array; count: number;
    } };
  };
  const pos = mesh.geometry.getAttribute("position");
  let checked = 0;
  let maxError = 0;
  for (let v = 0; v < pos.count; v++) {
    const x = pos.array[v * 3];
    const y = pos.array[v * 3 + 1];
    const z = pos.array[v * 3 + 2];
    if (y < -100) continue;
    checked++;
    // Lift is 0.008 m plus a sub millimetre joint cycle.
    maxError = Math.max(maxError, Math.abs(y - heightAt(x, z) - 0.008));
  }
  assert.ok(checked > 0);
  assert.ok(maxError <= 0.002,
    `skid vertex height error ${maxError} m on a banked plane`);
  marks.dispose();
});

test("exhaust pooled light, merged rings, limiter and staggered tips", () => {
  assert.equal(exhaustLightIntensity(0, 0), 0);
  assert.equal(exhaustLightIntensity(1, 0), 4);
  assert.ok(Math.abs(exhaustLightIntensity(0, 1) - 3.2) < 1e-9);
  assert.equal(exhaustLightIntensity(1, 1), 4);
  const fx = new ExhaustFxSystem(null, {
    tips: [
      { x: -0.1, y: 0.32, z: -0.57 }, { x: 0.05, y: 0.32, z: 0.57 },
      { y: 0.3, z: -0.2 }, { y: 0.3, z: 0.2 }
    ],
    tune: 1
  });
  assert.equal(fx.tipCount, 4);
  assert.equal(fx.drawCalls, 2, "flame plus merged rings, one pooled light");
  assert.equal(fx.group.children.length, 3,
    "flame mesh, ring mesh, pooled light");
  let sawLimiterFlame = false;
  for (let i = 0; i < 30; i++) {
    fx.update(1 / 60, { atLimiter: true, exhaustFlame: 0 });
    if (fx.intensity > 0.3 && fx.light.intensity > 0) sawLimiterFlame = true;
  }
  assert.equal(sawLimiterFlame, true, "limiter pops fire flame and light");
  fx.dispose();
});

test("audio volumes clamp, layers differ, slapback and free rev gates", () => {
  const audio = new SynthAudio();
  audio.setVolumes({ master: 2, engine: -1, exhaust: 0.5, tire: Number.NaN });
  assert.equal(audio.volumes.master, 1.5);
  assert.equal(audio.volumes.engine, 0);
  assert.equal(audio.volumes.exhaust, 0.5);
  assert.equal(audio.volume, 1.5);
  audio.setVolume(0.4);
  assert.equal(audio.volumes.master, 0.4);

  assert.equal(slapbackSendLevel(0.5), 0, "crackle stays dry");
  assert.ok(slapbackSendLevel(0.9) > 0, "loud bang echoes off walls");
  assert.equal(freeRevAudible(true, false, 0), true, "parked free rev");
  assert.equal(freeRevAudible(true, true, 0), true, "stationary free rev");
  assert.equal(freeRevAudible(true, true, 20), false,
    "rolling sim rpm owns the voice");
  assert.equal(freeRevAudible(false, false, 0), false);

  const kaze = engineProfileForSpec(getCarSpec("kaze-gt"));
  const toro = engineProfileForSpec(getCarSpec("toro-v12"));
  const lowKaze = engineOrderGain(kaze, 1, 0.4, 0.8, 0, 0.5);
  const highKaze = engineOrderGain(kaze, 6, 0.4, 0.8, 0, 0.5);
  assert.ok(lowKaze > highKaze, "twin turbo V6 low layer leads mid revs");
  const highToro = engineOrderGain(toro, 6, 1, 1, 0, 0.5);
  const highToroMid = engineOrderGain(toro, 6, 0.4, 1, 0, 0.5);
  assert.ok(highToro > highToroMid * 2, "NA V12 high layer screams to redline");
  for (const spec of CAR_SPECS) {
    const profile = engineProfileForSpec(spec);
    for (const order of [0.5, 1, 1.5, 2, 3, 4, 6]) {
      const gain = engineOrderGain(profile, order, 0.7, 0.9, 0, 0.5);
      assert.ok(gain > 0 && gain < 2, `${spec.id} order ${order} gain ${gain}`);
    }
  }
});
