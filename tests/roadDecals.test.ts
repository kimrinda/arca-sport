import assert from "node:assert/strict";
import test from "node:test";
import * as THREE from "three";
import {
  GeoBatch,
  conformRoadDecalGeo,
  puddleGeo,
  roadFrameMatrix,
  segmentedRoadQuadGeo,
  type RoadFrameSample
} from "../src/render/worldGeometry.js";
import { sampleRoadHeight } from "../src/sim/surfaceHeight.js";
import {
  TRACK_SAMPLES,
  queryTrack,
  sampleAtDistance
} from "../src/sim/track.js";

// Synthetic steep banked straight: grade 0.235 and bank 0.085 are the
// circuit maxima, so a decal that hugs this surface hugs the real road.
const GRADE = 0.235;
const BANK = 0.085;
const synthetic = (s: number): RoadFrameSample => ({
  x: s, y: s * GRADE, z: 0, tx: 1, tz: 0, nx: 0, nz: 1,
  bank: BANK, slope: GRADE
});

test("GeoBatch keeps puddle RGBA channels in place, no rainbow rotation", () => {
  const batch = new GeoBatch();
  batch.add(puddleGeo(1.1, 1234), undefined, new THREE.Color(1, 1, 1));
  batch.addBox(1, 1, 1, 0, 0, 0, new THREE.Color(0.5, 0.5, 0.5));
  const merged = batch.build();
  const color = merged.attributes.color as THREE.BufferAttribute;
  assert.equal(color.itemSize, 4, "RGBA part forces RGBA merge");
  // First puddle vertex is the dished centre ring colour and alpha.
  assert.ok(Math.abs(color.getX(0) - 0.42) < 1e-6);
  assert.ok(Math.abs(color.getY(0) - 0.55) < 1e-6);
  assert.ok(Math.abs(color.getZ(0) - 0.66) < 1e-6);
  assert.ok(Math.abs(color.getW(0) - 0.82) < 1e-6);
  // No vertex may show the saturated channel rotation of the old
  // stride bug, where alpha and near black halo values landed in RGB.
  for (let i = 0; i < color.count; i++) {
    const r = color.getX(i);
    const g = color.getY(i);
    const b = color.getZ(i);
    const spread = Math.max(r, g, b) - Math.min(r, g, b);
    assert.ok(spread < 0.45, `vertex ${i} spread ${spread}`);
    assert.ok(color.getW(i) >= 0 && color.getW(i) <= 1);
  }
  // The RGB box part fills alpha 1 at the tail of the merge.
  assert.equal(color.getW(color.count - 1), 1);
});

test("segmented road quad hugs grade, bank and crown per vertex", () => {
  const lift = 0.032;
  const geo = segmentedRoadQuadGeo(synthetic, 100, 0, 8.2, 11.1, lift);
  const pos = geo.attributes.position as THREE.BufferAttribute;
  assert.ok(pos.count > 40, "long wide quad is subdivided");
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const z = pos.getZ(i);
    const expected = sampleRoadHeight(
      { y: x * GRADE, bank: BANK }, z) + lift;
    assert.ok(Math.abs(pos.getY(i) - expected) < 1e-4,
      `vertex ${i} y ${pos.getY(i)} expected ${expected}`);
  }
  const normal = geo.attributes.normal as THREE.BufferAttribute;
  for (let i = 0; i < normal.count; i++) {
    assert.ok(normal.getY(i) > 0.9, "normal faces up the slope");
  }
});

test("conformed puddle follows slope and keeps feather alpha", () => {
  const geo = conformRoadDecalGeo(
    puddleGeo(1.2, 777), synthetic, 50, -2.4, 0.012);
  const pos = geo.attributes.position as THREE.BufferAttribute;
  const color = geo.attributes.color as THREE.BufferAttribute;
  assert.equal(color.itemSize, 4);
  let minAlpha = 1;
  let maxAlpha = 0;
  for (let i = 0; i < pos.count; i++) {
    minAlpha = Math.min(minAlpha, color.getW(i));
    maxAlpha = Math.max(maxAlpha, color.getW(i));
    // Surface height at this vertex station and offset, allowing the
    // authored dish depth of at most 8 mm below the lift plane.
    const surface = sampleRoadHeight(
      { y: pos.getX(i) * GRADE, bank: BANK }, pos.getZ(i));
    const delta = pos.getY(i) - surface;
    assert.ok(delta > 0.003 && delta < 0.016,
      `vertex ${i} delta ${delta}`);
  }
  assert.equal(minAlpha, 0, "halo rim feathers to zero");
  assert.ok(maxAlpha > 0.8, "centre stays present");
});

test("road frame matrix pitches and rolls with the surface", () => {
  const sample = synthetic(20);
  const matrix = roadFrameMatrix(sample, 3.4, 0.03);
  const xAxis = new THREE.Vector3().setFromMatrixColumn(matrix, 0);
  const yAxis = new THREE.Vector3().setFromMatrixColumn(matrix, 1);
  const zAxis = new THREE.Vector3().setFromMatrixColumn(matrix, 2);
  assert.ok(Math.abs(xAxis.y - GRADE / Math.hypot(1, GRADE)) < 0.01,
    "local X climbs the grade");
  assert.ok(zAxis.y < -0.05, "local Z rolls down the bank");
  assert.ok(yAxis.y > 0.95, "local Y is the surface normal");
  const pos = new THREE.Vector3().setFromMatrixPosition(matrix);
  assert.ok(Math.abs(pos.y - (sampleRoadHeight(sample, 3.4) + 0.03)) < 1e-6);
});

test("marking quad on the steepest real station stays on the asphalt", () => {
  let steepest = TRACK_SAMPLES[0];
  let steepestIndex = 0;
  TRACK_SAMPLES.forEach((sample, index) => {
    if (Math.abs(sample.slope) > Math.abs(steepest.slope)) {
      steepest = sample;
      steepestIndex = index;
    }
  });
  assert.ok(Math.abs(steepest.slope) > 0.15, "circuit really is steep");
  const lift = 0.032;
  const geo = segmentedRoadQuadGeo(
    sampleAtDistance, steepest.s, 5.25, 8.2, 0.15, lift);
  const pos = geo.attributes.position as THREE.BufferAttribute;
  for (let i = 0; i < pos.count; i++) {
    const height = queryTrack(pos.getX(i), pos.getZ(i), steepestIndex).height;
    assert.ok(Math.abs(pos.getY(i) - lift - height) < 0.02,
      `vertex ${i} floats ${pos.getY(i) - lift - height} m`);
  }
});
