import assert from "node:assert/strict";
import { readFileSync, statSync } from "node:fs";
import { join } from "node:path";
import test from "node:test";
import {
  AVAILABLE_CAR_SPECS,
  CAR_SPECS,
  DEFAULT_CAR_ID,
  LEGACY_CAR_ID_ALIASES,
  getCarSpec,
  isCarId,
  isFrozenCarId,
  isLegacyCarId,
  migrateCarId,
  type CarSpec
} from "../src/sim/cars.js";

// Run from the project root (npm test does), so GLBs resolve under public/.
const PUBLIC_DIR = join(process.cwd(), "public");

const REQUIRED_NODES = [
  "Body_Paint", "Glass", "Carbon_Aero", "Headlight_DRL",
  "Taillight_L", "Taillight_R", "Reverse_Light", "Exhaust_L", "Exhaust_R",
  "Wheel_FL", "Wheel_FR", "Wheel_RL", "Wheel_RR",
  "Rotor_FL", "Rotor_FR", "Rotor_RL", "Rotor_RR",
  "Caliper_FL", "Caliper_FR", "Caliper_RL", "Caliper_RR"
];

interface GlbNode {
  name: string;
  mesh?: number;
  translation?: number[];
  children?: number[];
}

interface Glb {
  asset: { version: string };
  nodes: GlbNode[];
  meshes: { name: string; primitives: { attributes: Record<string, number>; indices: number }[] }[];
  accessors: { count: number; min?: number[]; max?: number[] }[];
  extras: Record<string, unknown>;
}

function readGlb(path: string): Glb {
  const data = readFileSync(path);
  assert.equal(data.toString("ascii", 0, 4), "glTF", `${path} magic`);
  assert.equal(data.readUInt32LE(4), 2, `${path} glTF version`);
  assert.equal(data.readUInt32LE(8), data.length, `${path} declared length`);
  const jsonLength = data.readUInt32LE(12);
  assert.equal(data.toString("ascii", 16, 20), "JSON", `${path} JSON chunk`);
  const gltf = JSON.parse(data.toString("utf8", 20, 20 + jsonLength)) as Glb;
  const binOffset = 20 + jsonLength;
  assert.equal(data.toString("ascii", binOffset + 4, binOffset + 8), "BIN\0",
    `${path} BIN chunk`);
  assert.equal(binOffset + 8 + data.readUInt32LE(binOffset), data.length,
    `${path} BIN chunk fills the file`);
  return gltf;
}

function worldBounds(gltf: Glb): { min: number[]; max: number[]; triangles: number } {
  const parent = new Map<number, number>();
  gltf.nodes.forEach((node, index) => {
    for (const child of node.children ?? []) parent.set(child, index);
  });
  const worldTranslation = (index: number): number[] => {
    const total = [0, 0, 0];
    let current: number | undefined = index;
    while (current !== undefined) {
      const t = gltf.nodes[current].translation ?? [0, 0, 0];
      for (let k = 0; k < 3; k++) total[k] += t[k];
      current = parent.get(current);
    }
    return total;
  };
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  let triangles = 0;
  gltf.nodes.forEach((node, index) => {
    if (node.mesh === undefined) return;
    const offset = worldTranslation(index);
    for (const primitive of gltf.meshes[node.mesh].primitives) {
      const position = gltf.accessors[primitive.attributes.POSITION];
      assert.ok(position.min && position.max, "POSITION accessor has bounds");
      for (let k = 0; k < 3; k++) {
        min[k] = Math.min(min[k], position.min[k] + offset[k]);
        max[k] = Math.max(max[k], position.max[k] + offset[k]);
      }
      triangles += gltf.accessors[primitive.indices].count / 3;
    }
  });
  return { min, max, triangles };
}

test("phase 6 roster has four distinct engine layouts", () => {
  assert.deepEqual(CAR_SPECS.map((spec) => spec.id),
    ["kaze-gt", "sakura-rz", "toro-v12", "mistral-w16"]);
  assert.deepEqual(CAR_SPECS.map((spec) => spec.engineLayout),
    ["V6TT", "I6", "V12", "W16"]);
  assert.equal(DEFAULT_CAR_ID, "kaze-gt");
  const [kaze, sakura, toro, mistral] = CAR_SPECS;
  assert.equal(kaze.cylinders, 6);
  assert.equal(kaze.turbo, true);
  assert.equal(kaze.driveFrontShare > 0, true, "Kaze is AWD");
  assert.equal(sakura.cylinders, 6);
  assert.equal(sakura.driveFrontShare, 0);
  assert.ok(sakura.drift > kaze.drift, "Sakura is the drift car");
  assert.equal(toro.cylinders, 12);
  assert.equal(toro.turbo, false, "Toro V12 is naturally aspirated");
  assert.ok(toro.frontWeight < 0.45, "Toro weight sits behind the seats");
  assert.equal(mistral.cylinders, 16);
  assert.equal(mistral.turbo, true);
  assert.ok(mistral.driveFrontShare > 0, "Mistral is AWD");
  assert.ok(mistral.powerHp > toro.powerHp && toro.powerHp > kaze.powerHp);
  assert.ok(mistral.topSpeedKmh > toro.topSpeedKmh);
  assert.ok(mistral.weightKg > kaze.weightKg, "Mistral is the heavy hyper GT");
});

test("hero focus freezes three cars and migrates saves to the Kaze", () => {
  assert.deepEqual(AVAILABLE_CAR_SPECS.map((spec) => spec.id), ["kaze-gt"]);
  assert.equal(isFrozenCarId("sakura-rz"), true);
  assert.equal(isFrozenCarId("toro-v12"), true);
  assert.equal(isFrozenCarId("mistral-w16"), true);
  assert.equal(isFrozenCarId("kaze-gt"), false);
  // Frozen and legacy selections land on the hero; records stay under
  // their old ids in storage and are not deleted by migration.
  assert.equal(migrateCarId("sakura-rz"), "kaze-gt");
  assert.equal(migrateCarId("toro-v12"), "kaze-gt");
  assert.equal(migrateCarId("mistral-w16"), "kaze-gt");
});

test("legacy car ids migrate to their phase 6 replacements", () => {
  assert.deepEqual({ ...LEGACY_CAR_ID_ALIASES }, {
    "alpen-rs": "mistral-w16",
    "vulcano-v10": "toro-v12"
  });
  assert.equal(migrateCarId("alpen-rs"), "kaze-gt");
  assert.equal(migrateCarId("vulcano-v10"), "kaze-gt");
  assert.equal(migrateCarId("kaze-gt"), "kaze-gt");
  assert.equal(migrateCarId("not-a-car"), DEFAULT_CAR_ID);
  assert.equal(migrateCarId(null), DEFAULT_CAR_ID);
  assert.equal(migrateCarId(undefined), DEFAULT_CAR_ID);
  assert.equal(getCarSpec("alpen-rs").id, "mistral-w16");
  assert.equal(getCarSpec("vulcano-v10").name, "Toro V12");
  assert.equal(getCarSpec("not-a-car").id, DEFAULT_CAR_ID);
  assert.equal(isCarId("toro-v12"), true);
  assert.equal(isCarId("vulcano-v10"), false, "legacy ids are not current ids");
  assert.equal(isLegacyCarId("vulcano-v10"), true);
  assert.equal(isLegacyCarId("toro-v12"), false);
});

test("spec dimensions and paint presets are coherent", () => {
  const paintNames = new Set<string>();
  for (const spec of CAR_SPECS) {
    assert.ok(Math.abs(spec.frontAxle + spec.rearAxle - spec.wheelbase) < 0.011,
      `${spec.id} axle distances sum to the wheelbase`);
    assert.ok(spec.length > spec.wheelbase && spec.width > spec.trackWidth);
    assert.ok(spec.height > spec.wheelRadius * 2, `${spec.id} roof above tyres`);
    assert.ok(spec.rideHeight > 0.05 && spec.rideHeight < 0.2);
    assert.equal(spec.modelLods.length, 3);
    spec.modelLods.forEach((path, lod) => {
      assert.equal(path, spec.id === "kaze-gt"
        ? `assets/jp-v1/models/${spec.id}-lod${lod}.glb`
        : `assets/jp-v1/cars/${spec.id}-lod${lod}.glb`);
    });
    assert.equal(spec.exhaustNodes[0].name, "Exhaust_L");
    assert.equal(spec.exhaustNodes[1].name, "Exhaust_R");
    assert.ok(spec.exhaustNodes[0].position[2] < 0, "left exhaust on -Z");
    assert.ok(spec.exhaustNodes[1].position[2] > 0, "right exhaust on +Z");
    assert.ok(spec.colors.length >= 6, `${spec.id} paint presets`);
    for (const color of spec.colors) {
      assert.ok(!paintNames.has(color.name), `duplicate paint name ${color.name}`);
      paintNames.add(color.name);
    }
    for (let i = 1; i < spec.gearSpeeds.length; i++) {
      assert.ok(spec.gearSpeeds[i] > spec.gearSpeeds[i - 1],
        `${spec.id} gear speeds ascend`);
    }
    assert.ok(spec.gearSpeeds[spec.gearSpeeds.length - 1] * 3.6 >= spec.topSpeedKmh - 2,
      `${spec.id} top gear reaches the headline top speed`);
  }
});

function checkGlb(spec: CarSpec, lod: number): { bytes: number; triangles: number } {
  const path = join(PUBLIC_DIR, spec.modelLods[lod]);
  const bytes = statSync(path).size;
  const gltf = readGlb(path);
  const byteCap = spec.id === "kaze-gt" ? 4_000_000 : 600_000;
  assert.ok(bytes > 20_000 && bytes < byteCap, `${path} size ${bytes}`);
  assert.equal(gltf.asset.version, "2.0");
  assert.equal(gltf.extras.carId, spec.id);
  assert.equal(gltf.extras.forwardAxis, "+X");
  const names = gltf.nodes.map((node) => node.name);
  for (const required of REQUIRED_NODES) {
    assert.ok(names.includes(required), `${spec.id} lod${lod} missing ${required}`);
  }
  const byName = new Map(gltf.nodes.map((node) => [node.name, node]));
  // Wheel pivots at the hub centres, rotors parented under their wheels.
  const frontX = spec.wheelbase / 2;
  const expectedHubs: Record<string, number[]> = {
    Wheel_FL: [frontX, spec.wheelRadius, -spec.trackWidth / 2],
    Wheel_FR: [frontX, spec.wheelRadius, spec.trackWidth / 2],
    Wheel_RL: [-frontX, spec.wheelRadius, -spec.trackWidth / 2],
    Wheel_RR: [-frontX, spec.wheelRadius, spec.trackWidth / 2]
  };
  for (const [name, hub] of Object.entries(expectedHubs)) {
    const node = byName.get(name);
    assert.ok(node?.translation, `${name} has a hub translation`);
    hub.forEach((value, axis) => {
      assert.ok(Math.abs((node.translation as number[])[axis] - value) < 0.001,
        `${spec.id} ${name} axis ${axis}`);
    });
    const rotorName = name.replace("Wheel", "Rotor");
    const childNames = (node.children ?? []).map((child) => gltf.nodes[child].name);
    assert.ok(childNames.includes(rotorName), `${rotorName} spins with ${name}`);
  }
  // Exhaust node translations match the spec data exactly.
  for (const exhaust of spec.exhaustNodes) {
    const node = byName.get(exhaust.name);
    assert.deepEqual(node?.translation, [...exhaust.position],
      `${spec.id} ${exhaust.name} translation`);
  }
  const bounds = worldBounds(gltf);
  assert.ok(Math.abs(bounds.min[1]) < 0.002,
    `${spec.id} lod${lod} ground plane y=0, got ${bounds.min[1]}`);
  const size = bounds.max.map((value, axis) => value - bounds.min[axis]);
  if (spec.id === "kaze-gt") {
    // Spec dimensions are the Model 1 body package. Overall bounds
    // include mirrors, splitter, exhaust tips, wing endplates, and
    // the antenna fin, and are recorded separately in GLB extras.
    assert.equal(gltf.extras.length, 4.60);
    assert.equal(gltf.extras.width, 1.785);
    assert.equal(gltf.extras.height, 1.36);
    assert.equal(gltf.extras.wheelbase, 2.665);
    assert.equal(gltf.extras.trackWidth, 1.485);
    assert.ok(Math.abs(size[0] - 4.7216) < 0.01,
      `kaze lod${lod} overall length ${size[0]}`);
    assert.ok(Math.abs(size[2] - 1.8575) < 0.01,
      `kaze lod${lod} overall width ${size[2]}`);
    assert.ok(Math.abs(size[1] - 1.38) < 0.01,
      `kaze lod${lod} overall height ${size[1]}`);
  } else {
    assert.ok(Math.abs(size[0] - spec.length) < 0.06,
      `${spec.id} lod${lod} length ${size[0]} vs spec ${spec.length}`);
    assert.ok(Math.abs(size[2] - spec.width) < 0.07,
      `${spec.id} lod${lod} width ${size[2]} vs spec ${spec.width}`);
    assert.ok(Math.abs(size[1] - spec.height) < 0.05,
      `${spec.id} lod${lod} height ${size[1]} vs spec ${spec.height}`);
  }
  assert.ok(bounds.max[0] > spec.wheelbase / 2, "nose ahead of the front axle");
  return { bytes, triangles: bounds.triangles };
}

test("authored GLBs honour the node, axis, and dimension contract", () => {
  for (const spec of CAR_SPECS) {
    const lods = [0, 1, 2].map((lod) => checkGlb(spec, lod));
    assert.ok(lods[0].triangles > lods[1].triangles,
      `${spec.id} LOD0 denser than LOD1`);
    assert.ok(lods[1].triangles > lods[2].triangles,
      `${spec.id} LOD1 denser than LOD2`);
    assert.ok(lods[0].bytes > lods[2].bytes, `${spec.id} LOD0 larger than LOD2`);
    if (spec.id === "kaze-gt") {
      // Hero density contract: one dense car instead of four thin ones.
      assert.ok(lods[0].triangles >= 180_000 && lods[0].triangles <= 240_000,
        `kaze LOD0 triangles ${lods[0].triangles}`);
      assert.ok(lods[1].triangles >= 60_000 && lods[1].triangles <= 80_000,
        `kaze LOD1 triangles ${lods[1].triangles}`);
      assert.ok(lods[2].triangles >= 18_000 && lods[2].triangles <= 25_000,
        `kaze LOD2 triangles ${lods[2].triangles}`);
    } else {
      assert.ok(lods[0].triangles >= 45_000 && lods[0].triangles <= 65_000,
        `${spec.id} LOD0 triangles ${lods[0].triangles}`);
    }
  }
});
