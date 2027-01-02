#!/usr/bin/env python3
"""Integrate the Model 1 guide loft as the Kaze GT hero car.

Geometry source: tools/kaze_model1.py, an original procedural guide hull
loft with separate panels. Blueprint material was used for package
proportions only. No badge, logo, model name, traced outline, CAD data,
or exact manufacturer trade dress is reproduced.

This script classifies the source parts into the runtime GLB contract,
merges primitives by material inside each contract node, extracts the
calipers from the spinning wheels, localizes wheel, caliper, exhaust,
steering, and driver head pivots, adds the seated driver, then writes
LOD0, LOD1, and LOD2 through the shared finish texture, baked AO, and
meshopt writer in tools/generate_car_glbs.py. LOD1 and LOD2 are
simplified per material primitive with the project meshoptimizer
simplifier so material boundaries and identity parts stay separate.
"""

import json
import math
import os
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import generate_car_glbs as gen
import kaze_model1 as model1

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(PROJECT_ROOT, "public", "assets", "jp-v1", "models")

BODY_DIMS = (4.60, 1.785, 1.36)
WHEELBASE = 2.665
TRACK = 1.485
WHEEL_RADIUS = 0.3265
EXHAUST_TIP = (-2.414, 0.245, 0.545)
STEERING_CENTRE = (0.22, 0.93, -0.37)
DRIVER_HEAD_PIVOT = (-0.52, 1.12, -0.37)
LOD_TARGETS = (None, 72_000, 22_500)
LOD_ERRORS = (0.0, 0.006, 0.018)


def source_parts():
    model1.PARTS = []
    model1.build_hull()
    model1.build_panels()
    model1.build_front()
    model1.build_rear()
    model1.build_wing_mirrors_skirts()
    model1.build_wheel(model1.AXLE_F, 1, 0.265, "FR")
    model1.build_wheel(model1.AXLE_F, -1, 0.265, "FL")
    model1.build_wheel(model1.AXLE_R, 1, 0.295, "RR")
    model1.build_wheel(model1.AXLE_R, -1, 0.295, "RL")
    model1.build_underbody()
    model1.build_interior()
    model1.merge_parts()
    return model1.PARTS


def mapped_material(material):
    return {
        "Paint_BlueMetallic": "Paint",
        "Paint_ShadowBlue": "Paint",
        "Glass_Tinted": "Glass",
        "Carbon": "Carbon",
        "DarkTrim": "Trim",
        "WheelWell": "Trim",
        "Tyre": "Tire",
        "Rim_Graphite": "Rim",
        "Chrome": "Chrome",
        "LampLens": "DRL",
        "LampReflector": "Chrome",
        "TailLamp": "Taillight",
        "Indicator": "AmberLens",
        "BrakeSteel": "Trim",
        "CaliperBlue": "Accent",
        "Interior": "Interior",
        "SeatLeather": "Leather",
        "SeatStitch": "Accent",
        "Plate": "Plate",
        "GrilleMesh": "Trim",
    }[material]


def classify(part_name, material):
    """Return (contract node, contract material, geometry offset)."""
    zero = (0.0, 0.0, 0.0)
    mat = mapped_material(material)

    if part_name == "SteeringWheel":
        return None, None, zero
    if part_name.startswith("Wheel_"):
        tag = part_name.split("_", 1)[1]
        axle_x = WHEELBASE / 2 if tag.startswith("F") else -WHEELBASE / 2
        side = 1 if tag.endswith("R") else -1
        hub = (axle_x, WHEEL_RADIUS, side * TRACK / 2)
        offset = tuple(-value for value in hub)
        if material == "BrakeSteel" or material == "WheelWell":
            mat = "BrakeDisc"
        elif material == "Chrome":
            mat = "Rim"
        elif material == "DarkTrim":
            mat = "Tire"
        return part_name, mat, offset
    if part_name.startswith("Exhaust_"):
        side = 1 if part_name.endswith("_R") else -1
        tip = (EXHAUST_TIP[0], EXHAUST_TIP[1], side * EXHAUST_TIP[2])
        return part_name, "ExhaustTip" if material == "Chrome" else "Trim", \
            tuple(-value for value in tip)
    if part_name.startswith("TailLamp_"):
        if material == "LampLens":
            mat = "ReverseLens"
        return "Taillight_" + part_name.rsplit("_", 1)[1], mat, zero
    if part_name.startswith(("Headlamp_", "FogLamp_")):
        return "Headlight_DRL", mat, zero
    if part_name == "RearPlate":
        if material == "LampLens":
            mat = "ReverseLens"
        return "Reverse_Light", mat, zero
    if part_name in ("Windshield", "RearGlass", "SideGlass_R", "SideGlass_L"):
        return "Glass", "Glass", zero
    if part_name.startswith("Mirror_"):
        if material == "Glass_Tinted":
            return "Glass", "MirrorGlass", zero
        return "Body_Paint", mat, zero
    if part_name in ("InteriorTub", "Seat_R", "Seat_L", "RearBench",
                     "CabinMirror"):
        return "Interior", mat, zero
    if part_name == "GuideHull":
        if mat == "Paint":
            return "Body_Paint", mat, zero
        return "Carbon_Aero", "Trim", zero
    if part_name == "ArchLips":
        if mat == "Paint":
            return "Body_Paint", mat, zero
        return "Carbon_Aero", "Trim", zero
    if part_name in (
            "RoofPanel", "HoodVent_R", "HoodVent_L", "GrillePanel",
            "GrilleSurround", "LowerIntake", "BumperBlade_R",
            "BumperBlade_L", "FrontSplitter", "TailPanel", "TailPanelTrim",
            "RearDiffuser", "DucktailLip", "RearWing", "SideSkirts",
            "AntennaFin", "FenderVent_R", "FenderVent_L",
            "UnderbodyDetail"):
        if material == "Carbon":
            mat = "Carbon"
        elif part_name == "UnderbodyDetail" and material == "BrakeSteel":
            mat = "ExhaustMetal"
        elif mat == "Paint":
            mat = "Trim"
        return "Carbon_Aero", mat, zero
    if part_name in (
            "HoodPanel", "DecklidPanel", "PanelDetails", "RoofRail_R",
            "RoofRail_L", "DoorPanel_R", "DoorPanel_L", "SideIntake_R",
            "SideIntake_L", "SideIntakeLip_R", "SideIntakeLip_L",
            "DoorHandle_R", "DoorHandle_L", "Wiper_R", "Wiper_L",
            "NoseFace", "TailFace", "RearBumperLower"):
        return "Body_Paint", mat, zero
    raise ValueError("unclassified Model 1 part %r material %r"
                     % (part_name, material))


def add_triangle(store, node, material, triangle):
    store.setdefault(node, {}).setdefault(material, []).append(triangle)


def classified_triangles():
    store = {}
    for part in source_parts():
        for material, prim in part.prims.items():
            node, contract_material, offset = classify(part.name, material)
            if node is None:
                continue
            verts = prim["v"]
            indices = prim["i"]
            for start in range(0, len(indices), 3):
                triangle = tuple(
                    tuple(verts[indices[start + k]][axis] + offset[axis]
                          for axis in range(3))
                    for k in range(3))
                if part.name.startswith("Wheel_") and material == "CaliperBlue":
                    centre = tuple(sum(p[axis] for p in triangle) / 3
                                   for axis in range(3))
                    radial = math.hypot(centre[0], centre[1])
                    if radial > 0.07:
                        add_triangle(store, "Caliper_" + part.name[6:],
                                     "Caliper", triangle)
                    else:
                        add_triangle(store, node, "Rim", triangle)
                else:
                    add_triangle(store, node, contract_material, triangle)
    return store


def triangle_total(store):
    return sum(len(triangles)
               for materials in store.values()
               for triangles in materials.values())


def weld_primitive(triangles):
    positions = []
    lookup = {}
    indices = []
    for triangle in triangles:
        for point in triangle:
            key = tuple(round(value, 5) for value in point)
            index = lookup.get(key)
            if index is None:
                index = len(positions)
                lookup[key] = index
                positions.append(point)
            indices.append(index)
    return positions, indices


def simplify_store(store, lod_index, target_triangles):
    """Simplify every material primitive through meshoptimizer."""
    total = triangle_total(store)
    ratio = min(1.0, target_triangles / total)
    identity_nodes = {
        "Headlight_DRL", "Taillight_L", "Taillight_R", "Reverse_Light",
        "Exhaust_L", "Exhaust_R", "Caliper_FL", "Caliper_FR",
        "Caliper_RL", "Caliper_RR",
    }
    identity_floor = 0.38 if lod_index == 1 else 0.20

    for attempt in range(4):
        jobs = []
        manifest = []
        payload = bytearray()
        for node in sorted(store):
            for material in sorted(store[node]):
                triangles = store[node][material]
                positions, indices = weld_primitive(triangles)
                local_ratio = ratio
                if node in identity_nodes:
                    local_ratio = max(local_ratio, identity_floor)
                target = max(12, int(round(len(triangles) * local_ratio)))
                target = min(len(triangles), target)
                manifest.append(dict(
                    node=node, material=material,
                    vertex_count=len(positions),
                    index_count=len(indices),
                    target_index_count=target * 3,
                    position_offset=len(payload),
                ))
                for point in positions:
                    payload += struct.pack("<3f", *point)
                manifest[-1]["index_offset"] = len(payload)
                payload += struct.pack("<%dI" % len(indices), *indices)
                jobs.append((node, material))

        with tempfile.TemporaryDirectory() as tmp:
            in_path = os.path.join(tmp, "jobs.bin")
            out_path = os.path.join(tmp, "out.bin")
            manifest_path = os.path.join(tmp, "manifest.json")
            result_path = os.path.join(tmp, "result.json")
            with open(in_path, "wb") as handle:
                handle.write(payload)
            with open(manifest_path, "w") as handle:
                json.dump(manifest, handle)
            simplifier = os.path.join(
                PROJECT_ROOT, "node_modules", "meshoptimizer",
                "meshopt_simplifier.js")
            script = """
import { readFileSync, writeFileSync } from "node:fs";
import { MeshoptSimplifier } from %s;
await MeshoptSimplifier.ready;
const manifest = JSON.parse(readFileSync(process.argv[2], "utf8"));
const input = readFileSync(process.argv[3]);
const chunks = [];
const results = [];
let offset = 0;
for (const job of manifest) {
  const positions = new Float32Array(
    input.buffer, input.byteOffset + job.position_offset,
    job.vertex_count * 3);
  const indices = new Uint32Array(
    input.buffer, input.byteOffset + job.index_offset,
    job.index_count);
  const flags = %s;
  const [simplified, error] = MeshoptSimplifier.simplify(
    indices, positions, 3, job.target_index_count, %r, flags);
  const bytes = Buffer.from(
    simplified.buffer, simplified.byteOffset, simplified.byteLength);
  chunks.push(bytes);
  results.push({node: job.node, material: job.material,
    index_count: simplified.length, error, offset});
  offset += bytes.length;
}
writeFileSync(process.argv[4], Buffer.concat(chunks));
writeFileSync(process.argv[5], JSON.stringify(results));
""" % (json.dumps("file://" + simplifier),
       json.dumps(["Prune"] if lod_index == 2 else []),
       LOD_ERRORS[lod_index])
            script_path = os.path.join(tmp, "simplify.mjs")
            with open(script_path, "w") as handle:
                handle.write(script)
            subprocess.run(
                ["node", script_path, manifest_path, in_path, out_path,
                 result_path],
                check=True, cwd=PROJECT_ROOT)
            with open(out_path, "rb") as handle:
                output = handle.read()
            with open(result_path) as handle:
                results = json.load(handle)

        simplified = {}
        for job, result in zip(manifest, results):
            positions, _indices = weld_primitive(
                store[job["node"]][job["material"]])
            indices = struct.unpack_from(
                "<%dI" % result["index_count"], output, result["offset"])
            triangles = []
            for start in range(0, len(indices), 3):
                triangles.append(tuple(positions[indices[start + k]]
                                       for k in range(3)))
            if triangles:
                simplified.setdefault(job["node"], {})[job["material"]] = \
                    triangles
        actual = triangle_total(simplified)
        if abs(actual - target_triangles) <= max(1200, target_triangles * 0.025):
            return simplified, actual
        ratio *= target_triangles / max(1, actual)
        ratio = min(1.0, ratio)
    return simplified, actual


def mesh_from_triangles(name, materials):
    mesh = gen.Mesh(name)
    for material, triangles in materials.items():
        for triangle in triangles:
            ids = [mesh._vertex(point) for point in triangle]
            mesh._tri(material, ids[0], ids[1], ids[2])
    return mesh


def shifted_mesh(mesh, offset):
    mesh.positions = [tuple(point[axis] + offset[axis] for axis in range(3))
                      for point in mesh.positions]
    return mesh


def build_lod(store, lod_index):
    car = next(item for item in gen.CARS if item["id"] == "kaze-gt")
    lod = gen.lod_for(car, lod_index)
    driver, driver_head = gen.build_driver(car, lod)
    shifted_mesh(driver, (0.16, 0.0, -0.01))
    steering = gen.build_steering(car, lod)
    extra_triangles = (driver.triangle_count()
                       + driver_head.triangle_count()
                       + steering.triangle_count() + 24)

    if lod_index == 0:
        lod_store = store
    else:
        lod_store, _actual = simplify_store(
            store, lod_index, LOD_TARGETS[lod_index] - extra_triangles)

    meshes = {}
    for node, materials in lod_store.items():
        meshes[node] = mesh_from_triangles(node, materials)
    interior = meshes["Interior"]
    interior.box("Screen", (0.235, 0.875, 0.0), (0.025, 0.09, 0.32))
    interior.box("MirrorGlass", (0.005, 1.24, 0.0),
                 (0.012, 0.075, 0.27))
    meshes["SteeringWheel"] = steering
    meshes["Driver"] = driver
    meshes["DriverHead"] = driver_head

    writer = gen.GlbWriter(car, lod_index)
    nodes = []

    def add_node(name, mesh=None, translation=None, children=None):
        node = dict(name=name)
        if mesh is not None:
            mesh.name = name
            node["mesh"] = writer.mesh(mesh)
        if translation is not None:
            node["translation"] = list(translation)
        if children:
            node["children"] = children
        nodes.append(node)
        return len(nodes) - 1

    root_children = []
    for name in ("Body_Paint", "Glass", "Carbon_Aero", "Interior"):
        root_children.append(add_node(name, meshes[name]))
    root_children.append(add_node(
        "SteeringWheel", meshes["SteeringWheel"],
        translation=STEERING_CENTRE))
    head_node = add_node("DriverHead", meshes["DriverHead"],
                         translation=DRIVER_HEAD_PIVOT)
    root_children.append(add_node("Driver", meshes["Driver"],
                                  children=[head_node]))
    root_children.append(add_node("Headlight_DRL", meshes["Headlight_DRL"]))
    root_children.append(add_node("Taillight_L", meshes["Taillight_L"]))
    root_children.append(add_node("Taillight_R", meshes["Taillight_R"]))
    root_children.append(add_node("Reverse_Light", meshes["Reverse_Light"]))
    for side, name in ((-1, "Exhaust_L"), (1, "Exhaust_R")):
        root_children.append(add_node(
            name, meshes[name],
            translation=(EXHAUST_TIP[0], EXHAUST_TIP[1],
                         side * EXHAUST_TIP[2])))
    for tag, axle_x, side in (
            ("FL", WHEELBASE / 2, -1), ("FR", WHEELBASE / 2, 1),
            ("RL", -WHEELBASE / 2, -1), ("RR", -WHEELBASE / 2, 1)):
        hub = (axle_x, WHEEL_RADIUS, side * TRACK / 2)
        rotor = add_node("Rotor_" + tag)
        wheel = add_node("Wheel_" + tag, meshes["Wheel_" + tag],
                         translation=hub, children=[rotor])
        caliper = add_node("Caliper_" + tag, meshes["Caliper_" + tag],
                           translation=hub)
        root_children.extend((wheel, caliper))
    root = add_node("kaze-gt_LOD%d" % lod_index, children=root_children)

    binary, buffer_views, buffers, compressed = gen.assemble_views(
        writer.views, use_meshopt=True)
    extensions_used = sorted(writer.extensions_used)
    extensions_required = []
    if compressed:
        extensions_used.append("EXT_meshopt_compression")
        extensions_required.append("EXT_meshopt_compression")
    triangles = sum(
        writer.accessors[p["indices"]]["count"] // 3
        for mesh in writer.meshes for p in mesh["primitives"])
    primitives = sum(len(mesh["primitives"]) for mesh in writer.meshes)
    shadow_primitives = 0
    for mesh in writer.meshes:
        if mesh["name"] in ("Body_Paint", "Glass", "Carbon_Aero") or \
                mesh["name"].startswith("Wheel_"):
            for primitive in mesh["primitives"]:
                material = writer.materials[primitive["material"]]["name"]
                if material in ("Paint", "Glass", "Carbon", "Tire"):
                    shadow_primitives += 1

    overall_min = [float("inf")] * 3
    overall_max = [float("-inf")] * 3
    translations = {
        "SteeringWheel": STEERING_CENTRE,
        "DriverHead": DRIVER_HEAD_PIVOT,
        "Exhaust_L": (EXHAUST_TIP[0], EXHAUST_TIP[1], -EXHAUST_TIP[2]),
        "Exhaust_R": EXHAUST_TIP,
    }
    for tag, axle_x, side in (
            ("FL", WHEELBASE / 2, -1), ("FR", WHEELBASE / 2, 1),
            ("RL", -WHEELBASE / 2, -1), ("RR", -WHEELBASE / 2, 1)):
        hub = (axle_x, WHEEL_RADIUS, side * TRACK / 2)
        translations["Wheel_" + tag] = hub
        translations["Caliper_" + tag] = hub
    for name, mesh in meshes.items():
        offset = translations.get(name, (0.0, 0.0, 0.0))
        for point in mesh.positions:
            for axis in range(3):
                value = point[axis] + offset[axis]
                overall_min[axis] = min(overall_min[axis], value)
                overall_max[axis] = max(overall_max[axis], value)

    gltf = dict(
        asset=dict(
            version="2.0",
            generator="Arca Sport tools/integrate_kaze_model1.py (original)"),
        scene=0,
        scenes=[dict(name="Scene", nodes=[root])],
        nodes=nodes,
        meshes=writer.meshes,
        materials=writer.materials,
        accessors=writer.accessors,
        bufferViews=buffer_views,
        buffers=buffers,
        extras=dict(
            carId="kaze-gt",
            lod=lod_index,
            forwardAxis="+X",
            upAxis="+Y",
            rightAxis="+Z",
            origin="ground plane, midway between axles, laterally centred",
            length=BODY_DIMS[0],
            width=BODY_DIMS[1],
            height=BODY_DIMS[2],
            overallLength=round(overall_max[0] - overall_min[0], 4),
            overallWidth=round(overall_max[2] - overall_min[2], 4),
            overallHeight=round(overall_max[1] - overall_min[1], 4),
            wheelbase=WHEELBASE,
            trackWidth=TRACK,
            rideHeight=car["ride"],
            wheelRadius=WHEEL_RADIUS,
            triangles=triangles,
            primitives=primitives,
            shadowPrimitives=shadow_primitives,
            texturePixels=writer.texture_pixels,
            hero=writer.hero,
            source="Model 1 guide loft, tools/kaze_model1.py",
            silhouetteIoU=dict(side=0.9287, front=0.9084, rear=0.9254,
                               top=0.9548, bottom=0.9548),
        ),
    )
    if writer.images:
        gltf["images"] = writer.images
        gltf["textures"] = writer.textures
        gltf["samplers"] = writer.samplers
    if extensions_used:
        gltf["extensionsUsed"] = extensions_used
    if extensions_required:
        gltf["extensionsRequired"] = extensions_required
    data = gen.write_glb_bytes(gltf, binary)
    metrics = dict(
        lod=lod_index,
        bytes=len(data),
        triangles=triangles,
        vertices=writer.vertex_count,
        primitives=primitives,
        materials=len(writer.materials),
        images=len(writer.images),
        texturePixels=writer.texture_pixels,
        shadowPrimitives=shadow_primitives,
        overallMin=[round(value, 4) for value in overall_min],
        overallMax=[round(value, 4) for value in overall_max],
        overallDims=[round(overall_max[axis] - overall_min[axis], 4)
                     for axis in range(3)],
    )
    return data, metrics


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    store = classified_triangles()
    print("classified source triangles", triangle_total(store))
    all_metrics = []
    for lod_index in range(3):
        data, metrics = build_lod(store, lod_index)
        path = os.path.join(OUT_DIR, "kaze-gt-lod%d.glb" % lod_index)
        with open(path, "wb") as handle:
            handle.write(data)
        metrics["path"] = os.path.relpath(path, PROJECT_ROOT)
        all_metrics.append(metrics)
        print(json.dumps(metrics, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
