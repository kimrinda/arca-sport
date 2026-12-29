#!/usr/bin/env python3
"""Original procedural car GLB generator for Arca Sport (Phase 6 roster).

Licence: original work created for Arca Sport. The geometry, names, and
silhouettes below are invented for this game and may be used, modified, and
redistributed as part of the Arca Sport project. No third-party model, badge,
trade dress, texture, or manufacturer design is reproduced.

Axis and origin contract (all four cars, all LODs):
  +X forward (nose), +Y up, +Z right side of the car.
  Origin sits on the ground plane (y = 0 at the tyre contact patch),
  midway between the front and rear axles, centred laterally (z = 0).
  Wheel_FL therefore sits at (+wheelbase/2, wheelRadius, -trackWidth/2).

Node contract (present in every LOD file):
  Body_Paint, Glass, Carbon_Aero, Headlight_DRL, Taillight_L, Taillight_R,
  Reverse_Light, Exhaust_L, Exhaust_R,
  Wheel_FL/FR/RL/RR (spin pivots at the hub centres; each has a Rotor_*
  child so the brake disc spins with the wheel), Caliper_FL/FR/RL/RR
  (root level, does not spin). Exhaust_L/R node translations are the
  exhaust tip centres and match `exhaustNodes` in src/sim/cars.ts.

Geometry is authored as lofted cross-sections (body, glasshouse) plus
shaped primitives (splitter, diffuser, wing, intakes, mirrors, lamps,
cylinder wheels with spoke boxes). Standard library only; the GLB writer
below emits plain float32 positions/normals/uvs and indexed triangles,
no meshopt or other extensions, so any glTF 2.0 loader reads the files.

Usage: python3 tools/generate_car_glbs.py [--out public/assets/cars]
"""

import argparse
import json
import math
import os
import struct
import sys

# ---------------------------------------------------------------------------
# Small vector helpers (tuples, metres).
# ---------------------------------------------------------------------------

def add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def scale(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def norm(a):
    length = math.sqrt(a[0] ** 2 + a[1] ** 2 + a[2] ** 2)
    if length < 1e-9:
        return (0.0, 1.0, 0.0)
    return (a[0] / length, a[1] / length, a[2] / length)


def rotate(point, euler):
    """Rotate by Euler angles (rx, ry, rz) in radians, Z then Y then X."""
    x, y, z = point
    rx, ry, rz = euler
    if rz:
        c, s = math.cos(rz), math.sin(rz)
        x, y = x * c - y * s, x * s + y * c
    if ry:
        c, s = math.cos(ry), math.sin(ry)
        x, z = x * c + z * s, -x * s + z * c
    if rx:
        c, s = math.cos(rx), math.sin(rx)
        y, z = y * c - z * s, y * s + z * c
    return (x, y, z)


# ---------------------------------------------------------------------------
# Mesh builder: vertices shared only where a smooth surface asks for it,
# flat parts get their own vertices so panel edges stay crisp.
# ---------------------------------------------------------------------------

class Mesh:
    def __init__(self, name):
        self.name = name
        self.positions = []
        self.primitives = {}  # material -> index list

    def _vertex(self, point):
        self.positions.append(point)
        return len(self.positions) - 1

    def _tri(self, material, a, b, c):
        self.primitives.setdefault(material, []).extend((a, b, c))

    def poly(self, material, points):
        """Flat-shaded polygon (fan triangulation, own vertices)."""
        ids = [self._vertex(p) for p in points]
        for i in range(1, len(ids) - 1):
            self._tri(material, ids[0], ids[i], ids[i + 1])

    def grid(self, material, rows, wrap=False, flip=False):
        """Smooth-shaded quad strip through rows of equal-length points."""
        ids = [[self._vertex(p) for p in row] for row in rows]
        cols = len(rows[0])
        for r in range(len(rows) - 1):
            for c in range(cols - 1 + (1 if wrap else 0)):
                c2 = (c + 1) % cols
                a, b = ids[r][c], ids[r][c2]
                d, e = ids[r + 1][c], ids[r + 1][c2]
                if flip:
                    self._tri(material, a, d, b)
                    self._tri(material, b, d, e)
                else:
                    self._tri(material, a, b, d)
                    self._tri(material, b, e, d)

    def cap(self, material, ring, flip=False):
        """Flat fan cap over a ring of points (own vertices)."""
        centre = tuple(sum(p[i] for p in ring) / len(ring) for i in range(3))
        centre_id = self._vertex(centre)
        ids = [self._vertex(p) for p in ring]
        for i in range(len(ids)):
            a, b = ids[i], ids[(i + 1) % len(ids)]
            if flip:
                self._tri(material, centre_id, b, a)
            else:
                self._tri(material, centre_id, a, b)

    def box(self, material, centre, size, euler=(0.0, 0.0, 0.0)):
        hx, hy, hz = size[0] / 2, size[1] / 2, size[2] / 2
        corners = [(sx * hx, sy * hy, sz * hz)
                   for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
        corners = [add(centre, rotate(c, euler)) for c in corners]
        # index bits: x*4 + y*2 + z
        faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1),
                 (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        for face in faces:
            self.poly(material, [corners[i] for i in face])

    def cylinder(self, material, centre, axis, radius, length, segments,
                 cap_ends=True, radius_end=None):
        axis = norm(axis)
        helper = (0.0, 1.0, 0.0) if abs(axis[1]) < 0.9 else (1.0, 0.0, 0.0)
        u = norm(cross(axis, helper))
        v = cross(axis, u)
        r2 = radius if radius_end is None else radius_end
        rows = []
        for sign, r in ((-0.5, radius), (0.5, r2)):
            base = add(centre, scale(axis, sign * length))
            row = []
            for i in range(segments):
                t = 2 * math.pi * i / segments
                offset = add(scale(u, math.cos(t) * r), scale(v, math.sin(t) * r))
                row.append(add(base, offset))
            rows.append(row)
        self.grid(material, rows, wrap=True)
        if cap_ends:
            self.cap(material, rows[0], flip=True)
            self.cap(material, rows[1], flip=False)

    def disc(self, material, centre, axis, radius, segments):
        axis = norm(axis)
        helper = (0.0, 1.0, 0.0) if abs(axis[1]) < 0.9 else (1.0, 0.0, 0.0)
        u = norm(cross(axis, helper))
        v = cross(axis, u)
        ring = []
        for i in range(segments):
            t = 2 * math.pi * i / segments
            ring.append(add(centre, add(scale(u, math.cos(t) * radius),
                                         scale(v, math.sin(t) * radius))))
        self.cap(material, ring, flip=axis[2] < 0)

    def annulus(self, material, centre, axis, r_out, r_in, segments):
        axis = norm(axis)
        helper = (0.0, 1.0, 0.0) if abs(axis[1]) < 0.9 else (1.0, 0.0, 0.0)
        u = norm(cross(axis, helper))
        v = cross(axis, u)
        rows = []
        for r in (r_in, r_out):
            row = []
            for i in range(segments):
                t = 2 * math.pi * i / segments
                row.append(add(centre, add(scale(u, math.cos(t) * r),
                                           scale(v, math.sin(t) * r))))
            rows.append(row)
        self.grid(material, rows, wrap=True, flip=axis[2] < 0)

    def arch_lip(self, material, centre, radius, tube, z, segments):
        """Half-torus wheel-arch lip in the XY plane at fixed z."""
        rows = []
        tube_steps = 5
        for i in range(segments + 1):
            t = math.pi * i / segments  # rear of arch to front, over the top
            cx = centre[0] + math.cos(t) * radius
            cy = centre[1] + math.sin(t) * radius
            row = []
            for j in range(tube_steps + 1):
                s = 2 * math.pi * j / tube_steps
                radial = (math.cos(t), math.sin(t), 0.0)
                point = (cx + radial[0] * math.cos(s) * tube,
                         cy + radial[1] * math.cos(s) * tube,
                         z + math.sin(s) * tube)
                row.append(point)
            rows.append(row)
        self.grid(material, rows)

    def normals(self):
        normals = [[0.0, 0.0, 0.0] for _ in self.positions]
        for indices in self.primitives.values():
            for i in range(0, len(indices), 3):
                a, b, c = (self.positions[indices[i + k]] for k in range(3))
                face = cross(sub(b, a), sub(c, a))
                for k in range(3):
                    n = normals[indices[i + k]]
                    n[0] += face[0]
                    n[1] += face[1]
                    n[2] += face[2]
        return [norm(tuple(n)) for n in normals]

    def triangle_count(self):
        return sum(len(v) // 3 for v in self.primitives.values())


# ---------------------------------------------------------------------------
# Materials: plain PBR factors, the runtime may override paint and lamps.
# ---------------------------------------------------------------------------

MATERIALS = {
    "Paint":        dict(color=(0.55, 0.57, 0.60, 1.0), metallic=0.35, roughness=0.32),
    "Glass":        dict(color=(0.05, 0.08, 0.11, 1.0), metallic=0.10, roughness=0.12),
    "Carbon":       dict(color=(0.03, 0.03, 0.035, 1.0), metallic=0.25, roughness=0.45),
    "Trim":         dict(color=(0.02, 0.02, 0.02, 1.0), metallic=0.05, roughness=0.80),
    "Tire":         dict(color=(0.015, 0.015, 0.017, 1.0), metallic=0.0, roughness=0.95),
    "Rim":          dict(color=(0.16, 0.17, 0.19, 1.0), metallic=0.85, roughness=0.35),
    "BrakeDisc":    dict(color=(0.45, 0.46, 0.48, 1.0), metallic=0.90, roughness=0.40),
    "Caliper":      dict(color=(0.55, 0.05, 0.04, 1.0), metallic=0.20, roughness=0.45),
    "DRL":          dict(color=(0.85, 0.92, 1.0, 1.0), metallic=0.0, roughness=0.25,
                         emissive=(0.65, 0.80, 1.0)),
    "Taillight":    dict(color=(0.45, 0.02, 0.03, 1.0), metallic=0.0, roughness=0.30,
                         emissive=(0.55, 0.02, 0.03)),
    "ReverseLens":  dict(color=(0.80, 0.83, 0.85, 1.0), metallic=0.0, roughness=0.35,
                         emissive=(0.35, 0.37, 0.38)),
    "ExhaustMetal": dict(color=(0.30, 0.29, 0.28, 1.0), metallic=0.90, roughness=0.38),
    "Accent":       dict(color=(0.60, 0.08, 0.10, 1.0), metallic=0.20, roughness=0.40),
}


# ---------------------------------------------------------------------------
# Car definitions. Dimensions mirror src/sim/cars.ts exactly; stations are
# (x fraction of length from centre, half-width factor, top y, shoulder y)
# for the lower body loft, rear to nose. Silhouettes are original.
# ---------------------------------------------------------------------------

CARS = [
    dict(
        id="kaze-gt", length=4.71, width=1.90, height=1.33, wheelbase=2.78,
        track=1.60, ride=0.115, wheel_r=0.345, wheel_w=0.29,
        exhaust=( -2.34, 0.35, 0.55), exhaust_tips=2, wing="ducktail",
        cabin=(-0.62, 0.72, 1.33, 0.78),  # rear x, front x, roof y, half width
        stations=[
            (-0.500, 0.86, 0.93, 0.86), (-0.460, 0.97, 0.95, 0.88),
            (-0.340, 1.00, 0.95, 0.89), (-0.180, 0.98, 0.92, 0.86),
            ( 0.000, 0.95, 0.90, 0.84), ( 0.180, 0.96, 0.88, 0.83),
            ( 0.320, 0.98, 0.86, 0.81), ( 0.430, 0.95, 0.78, 0.72),
            ( 0.500, 0.82, 0.66, 0.60),
        ],
        intake="front_vent", splitter=0.55, diffuser=5, spokes=5, spoke_pairs=True,
    ),
    dict(
        id="sakura-rz", length=4.62, width=1.86, height=1.22, wheelbase=2.85,
        track=1.57, ride=0.12, wheel_r=0.335, wheel_w=0.27,
        exhaust=(-2.30, 0.32, 0.48), exhaust_tips=1, wing="ducktail_tall",
        cabin=(-0.88, 0.28, 1.22, 0.74),
        stations=[
            (-0.500, 0.84, 0.84, 0.78), (-0.450, 0.96, 0.88, 0.81),
            (-0.320, 1.00, 0.87, 0.80), (-0.150, 0.96, 0.83, 0.77),
            ( 0.050, 0.93, 0.79, 0.73), ( 0.240, 0.94, 0.73, 0.68),
            ( 0.380, 0.96, 0.68, 0.63), ( 0.460, 0.90, 0.60, 0.55),
            ( 0.500, 0.76, 0.50, 0.45),
        ],
        intake="sculpt", splitter=0.45, diffuser=4, spokes=5, spoke_pairs=False,
    ),
    dict(
        id="toro-v12", length=4.72, width=2.02, height=1.20, wheelbase=2.75,
        track=1.70, ride=0.09, wheel_r=0.355, wheel_w=0.32,
        exhaust=(-2.35, 0.44, 0.19), exhaust_tips=1, wing="blade",
        cabin=(-0.30, 1.02, 1.16, 0.76),
        stations=[
            (-0.500, 0.90, 0.86, 0.80), (-0.440, 1.00, 0.89, 0.83),
            (-0.300, 1.00, 0.88, 0.82), (-0.100, 0.94, 0.84, 0.78),
            ( 0.120, 0.92, 0.79, 0.73), ( 0.300, 0.95, 0.71, 0.65),
            ( 0.420, 0.96, 0.61, 0.55), ( 0.480, 0.88, 0.51, 0.45),
            ( 0.500, 0.74, 0.44, 0.39),
        ],
        intake="scoop", splitter=0.75, diffuser=6, spokes=5, spoke_pairs=False,
    ),
    dict(
        id="mistral-w16", length=4.85, width=2.05, height=1.28, wheelbase=2.85,
        track=1.72, ride=0.10, wheel_r=0.36, wheel_w=0.33,
        exhaust=(-2.41, 0.40, 0.31), exhaust_tips=2, wing="hyper",
        cabin=(-0.55, 0.85, 1.21, 0.78),
        stations=[
            (-0.500, 0.88, 0.88, 0.82), (-0.450, 0.99, 0.91, 0.85),
            (-0.310, 1.00, 0.90, 0.84), (-0.120, 0.96, 0.86, 0.80),
            ( 0.100, 0.94, 0.82, 0.76), ( 0.290, 0.96, 0.75, 0.69),
            ( 0.410, 0.97, 0.66, 0.59), ( 0.475, 0.90, 0.55, 0.48),
            ( 0.500, 0.78, 0.46, 0.40),
        ],
        intake="scallop", splitter=0.85, diffuser=6, spokes=7, spoke_pairs=False,
    ),
]

LOD_DETAIL = [
    dict(subdiv=3, wheel_seg=40, arch_seg=28, detail=True),   # LOD0
    dict(subdiv=2, wheel_seg=28, arch_seg=20, detail=True),   # LOD1
    dict(subdiv=1, wheel_seg=16, arch_seg=12, detail=False),  # LOD2
]


def interpolated_stations(car, subdiv):
    stations = car["stations"]
    if subdiv <= 1:
        return stations
    out = []
    for a, b in zip(stations, stations[1:]):
        for i in range(subdiv):
            t = i / subdiv
            # Smoothstep easing keeps the silhouette curved, not kinked.
            s = t * t * (3 - 2 * t)
            out.append(tuple(a[k] + (b[k] - a[k]) * s for k in range(4)))
    out.append(stations[-1])
    return out


def body_ring(car, station):
    frac, hw_factor, top, shoulder = station
    x = frac * car["length"]
    hw = hw_factor * car["width"] / 2
    rocker = car["ride"]
    mid = rocker + (shoulder - rocker) * 0.45
    half = [
        (0.0, top),
        (0.52 * hw, top - 0.015),
        (0.84 * hw, shoulder + 0.02),
        (hw, shoulder - 0.10),
        (0.99 * hw, mid),
        (0.93 * hw, rocker + 0.07),
        (0.80 * hw, rocker),
        (0.0, rocker - 0.015),
    ]
    ring = [(x, y, z) for z, y in half]
    ring += [(x, y, -z) for z, y in reversed(half[1:-1])]
    return ring


def glass_ring(car, x, hw, base_y, top_y):
    half = [
        (0.0, top_y),
        (0.55 * hw, top_y - 0.03),
        (0.88 * hw, base_y + (top_y - base_y) * 0.55),
        (hw, base_y + 0.04),
        (0.92 * hw, base_y - 0.03),
        (0.0, base_y - 0.05),
    ]
    ring = [(x, y, z) for z, y in half]
    ring += [(x, y, -z) for z, y in reversed(half[1:-1])]
    return ring


def build_body(car, lod):
    mesh = Mesh("Body_Paint")
    rows = [body_ring(car, s) for s in interpolated_stations(car, lod["subdiv"])]
    mesh.grid("Paint", rows, wrap=True)
    mesh.cap("Paint", rows[0], flip=True)
    mesh.cap("Paint", rows[-1], flip=False)

    half_w = car["width"] / 2
    front_x = car["wheelbase"] / 2
    # Fender haunch crowns over each wheel, slightly proud of the flank.
    for axle_x, lift in ((front_x, 0.020), (-front_x, 0.030)):
        for side in (-1, 1):
            mesh.arch_lip("Paint", (axle_x, car["wheel_r"], 0.0),
                          car["wheel_r"] + 0.045, 0.028,
                          side * (half_w - 0.012), lod["arch_seg"])
    # Roof panel in paint over the glasshouse centre.
    rear_x, front_cx, roof_y, cabin_hw = car["cabin"]
    roof_len = (front_cx - rear_x) * 0.46
    mesh.box("Paint", ((rear_x + front_cx) / 2 + 0.04, roof_y - 0.014, 0.0),
             (roof_len, 0.028, cabin_hw * 1.08))
    # Mirrors on short stalks.
    for side in (-1, 1):
        mesh.box("Paint", (front_cx - 0.06, roof_y - 0.34, side * (half_w - 0.010)),
                 (0.16, 0.07, 0.06))
        if lod["detail"]:
            mesh.box("Trim", (front_cx - 0.06, roof_y - 0.385, side * (half_w - 0.045)),
                     (0.05, 0.035, 0.10))
    # Door crease and handle hints on the detailed LODs.
    if lod["detail"]:
        belt = car["stations"][4][3]
        for side in (-1, 1):
            mesh.box("Accent", (-0.05, belt - 0.34, side * (half_w * 0.985)),
                     (1.55, 0.022, 0.012), euler=(0.0, 0.0, 0.045))
            mesh.box("Trim", (rear_x + 0.55, belt - 0.13, side * (half_w * 0.99)),
                     (0.22, 0.028, 0.014))
    # Rear deck lip under the wing / ducktail.
    mesh.box("Paint", (-car["length"] / 2 + 0.13, car["stations"][0][2] + 0.01, 0.0),
             (0.24, 0.05, car["width"] * 0.80), euler=(0.0, 0.0, -0.10))
    return mesh


def build_glass(car, lod):
    mesh = Mesh("Glass")
    rear_x, front_x, roof_y, hw = car["cabin"]
    base_y = roof_y - 0.46
    steps = 4 * lod["subdiv"]
    rows = []
    for i in range(steps + 1):
        t = i / steps
        x = rear_x + (front_x - rear_x) * t
        # Teardrop plan: narrow at both ends, widest just behind centre.
        width_factor = 0.72 + 0.28 * math.sin(math.pi * (0.12 + 0.76 * t))
        top = base_y + (roof_y - base_y) * (0.25 + 0.75 * math.sin(math.pi * (0.08 + 0.84 * t)) ** 0.7)
        rows.append(glass_ring(car, x, hw * width_factor, base_y, min(top, roof_y)))
    mesh.grid("Glass", rows, wrap=True)
    mesh.cap("Glass", rows[0], flip=True)
    mesh.cap("Glass", rows[-1], flip=False)
    return mesh


def build_carbon(car, lod):
    mesh = Mesh("Carbon_Aero")
    length, half_w = car["length"], car["width"] / 2
    # Front splitter and intake mouth.
    mesh.box("Carbon", (length / 2 - 0.21, car["ride"] + 0.015, 0.0),
             (0.42, 0.035, car["width"] * car["splitter"]))
    mesh.box("Trim", (length / 2 - 0.10, 0.32, 0.0),
             (0.09, 0.24, car["width"] * 0.58))
    if lod["detail"]:
        for side in (-1, 1):
            mesh.box("Carbon", (length / 2 - 0.30, 0.30, side * half_w * 0.86),
                     (0.34, 0.20, 0.05), euler=(0.0, side * 0.35, 0.0))
            mesh.box("Carbon", (length / 2 - 0.22, 0.52, side * half_w * 0.94),
                     (0.26, 0.018, 0.16), euler=(0.0, 0.0, 0.18))  # canard
    # Side skirts.
    for side in (-1, 1):
        mesh.box("Carbon", (0.0, car["ride"] + 0.035, side * (half_w - 0.045)),
                 (car["wheelbase"] - car["wheel_r"] * 1.7, 0.07, 0.09))
    # Side intake treatment, distinct per car.
    rear_x = car["cabin"][0]
    for side in (-1, 1):
        z = side * (half_w - 0.018)
        if car["intake"] == "scoop":
            mesh.box("Trim", (rear_x - 0.28, 0.58, z), (0.72, 0.27, 0.05),
                     euler=(0.0, 0.0, 0.10))
            mesh.box("Carbon", (rear_x - 0.62, 0.58, z), (0.06, 0.40, 0.07))
        elif car["intake"] == "scallop":
            mesh.box("Trim", (rear_x - 0.10, 0.52, z), (0.95, 0.19, 0.04),
                     euler=(0.0, 0.0, -0.07))
        elif car["intake"] == "front_vent":
            mesh.box("Trim", (car["wheelbase"] / 2 - 0.62, 0.58, z),
                     (0.30, 0.26, 0.04), euler=(0.0, 0.0, 0.22))
        else:  # sculpt
            mesh.box("Trim", (-0.25, 0.50, z), (1.05, 0.10, 0.035),
                     euler=(0.0, 0.0, 0.06))
    # Rear diffuser with fins.
    mesh.box("Carbon", (-length / 2 + 0.20, 0.20, 0.0),
             (0.34, 0.30, car["width"] * 0.78), euler=(0.0, 0.0, 0.22))
    if lod["detail"]:
        fins = car["diffuser"]
        for i in range(fins):
            z = (i / (fins - 1) - 0.5) * car["width"] * 0.66
            mesh.box("Carbon", (-length / 2 + 0.17, 0.17, z),
                     (0.30, 0.24, 0.016), euler=(0.0, 0.0, 0.22))
    # Wing treatment.
    deck_y = car["stations"][0][2]
    if car["wing"] in ("blade", "hyper"):
        wing_y = deck_y + (0.30 if car["wing"] == "hyper" else 0.24)
        for side in (-1, 1):
            mesh.box("Carbon", (-length / 2 + 0.34, (deck_y + wing_y) / 2,
                                side * half_w * 0.42),
                     (0.07, wing_y - deck_y, 0.035), euler=(0.0, 0.0, -0.18))
            mesh.box("Carbon", (-length / 2 + 0.26, wing_y, side * half_w * 0.86),
                     (0.42, 0.20, 0.018))
        mesh.box("Carbon", (-length / 2 + 0.28, wing_y, 0.0),
                 (0.40, 0.035, car["width"] * 0.88), euler=(0.0, 0.0, 0.16))
        if car["wing"] == "hyper":
            mesh.box("Carbon", (-length / 2 + 0.72, deck_y + 0.16, 0.0),
                     (0.85, 0.34, 0.022), euler=(0.0, 0.0, 0.05))  # centre fin
    elif car["wing"] == "ducktail_tall":
        mesh.box("Carbon", (-length / 2 + 0.14, deck_y + 0.07, 0.0),
                 (0.20, 0.16, car["width"] * 0.82), euler=(0.0, 0.0, -0.35))
    else:  # ducktail
        mesh.box("Carbon", (-length / 2 + 0.15, deck_y + 0.045, 0.0),
                 (0.22, 0.09, car["width"] * 0.84), euler=(0.0, 0.0, -0.28))
    # Dark wheel-well discs behind the tyres.
    for axle_x in (car["wheelbase"] / 2, -car["wheelbase"] / 2):
        for side in (-1, 1):
            mesh.disc("Trim", (axle_x, car["wheel_r"] + 0.05, side * (car["track"] / 2 - car["wheel_w"] / 2 - 0.02)),
                      (0.0, 0.0, side), car["wheel_r"] + 0.05, lod["arch_seg"])
    return mesh


def build_lights(car, lod):
    length, half_w = car["length"], car["width"] / 2
    drl = Mesh("Headlight_DRL")
    nose_y = car["stations"][-1][2]
    for side in (-1, 1):
        # Slim swept lamp blade, generic wedge-car language.
        drl.box("Trim", (length / 2 - 0.32, nose_y + 0.055, side * half_w * 0.62),
                (0.34, 0.10, half_w * 0.62), euler=(0.0, side * -0.30, 0.10))
        drl.box("DRL", (length / 2 - 0.25, nose_y + 0.07, side * half_w * 0.62),
                (0.30, 0.035, half_w * 0.58), euler=(0.0, side * -0.30, 0.10))
        if lod["detail"]:
            for i in range(3):
                drl.cylinder("DRL",
                             (length / 2 - 0.16 + i * 0.015, nose_y + 0.015,
                              side * half_w * (0.42 + i * 0.17)),
                             (1.0, 0.0, side * 0.25), 0.032, 0.05, 12)
    tails = []
    tail_y = car["stations"][0][2] - 0.13
    for side, name in ((-1, "Taillight_L"), (1, "Taillight_R")):
        mesh = Mesh(name)
        mesh.box("Trim", (-length / 2 + 0.015, tail_y, side * half_w * 0.58),
                 (0.05, 0.13, half_w * 0.66))
        mesh.box("Taillight", (-length / 2 - 0.005, tail_y + 0.01, side * half_w * 0.58),
                 (0.035, 0.055, half_w * 0.62))
        if lod["detail"]:
            mesh.box("Taillight", (-length / 2 - 0.005, tail_y - 0.055, side * half_w * 0.58),
                     (0.035, 0.028, half_w * 0.50))
        tails.append(mesh)
    reverse = Mesh("Reverse_Light")
    reverse.box("ReverseLens", (-length / 2 - 0.002, tail_y - 0.16, 0.0),
                (0.035, 0.05, 0.34))
    return drl, tails, reverse


def build_exhaust(car, lod, side):
    mesh = Mesh("Exhaust_L" if side < 0 else "Exhaust_R")
    tips = car["exhaust_tips"]
    for i in range(tips):
        z = (i - (tips - 1) / 2) * 0.13
        mesh.cylinder("ExhaustMetal", (0.07, 0.0, z), (1.0, 0.0, 0.0),
                      0.048, 0.16, 20 if lod["detail"] else 12)
        mesh.cylinder("Trim", (-0.012, 0.0, z), (1.0, 0.0, 0.0),
                      0.038, 0.012, 20 if lod["detail"] else 12)
    return mesh


def build_wheel(car, lod, side):
    mesh = Mesh("Wheel")
    radius, width = car["wheel_r"], car["wheel_w"]
    seg = lod["wheel_seg"]
    # Tyre: tread band plus rounded shoulders via three stacked cylinders.
    mesh.cylinder("Tire", (0, 0, 0), (0, 0, 1), radius, width * 0.72, seg,
                  cap_ends=False)
    for sign in (-1, 1):
        mesh.cylinder("Tire", (0, 0, sign * width * 0.43), (0, 0, 1),
                      radius * 0.985, width * 0.16, seg, cap_ends=False,
                      radius_end=radius * 0.94)
        mesh.annulus("Tire", (0, 0, sign * width * 0.50), (0, 0, sign),
                     radius * 0.94, radius * 0.60, seg)
    # Rim barrel, lip, hub, and spokes on the outboard face.
    out = side * width * 0.50
    mesh.cylinder("Rim", (0, 0, out - side * 0.035), (0, 0, 1),
                  radius * 0.62, 0.05, seg, cap_ends=False)
    mesh.disc("Trim", (0, 0, out - side * 0.065), (0, 0, side), radius * 0.62, seg)
    mesh.cylinder("Rim", (0, 0, out - side * 0.02), (0, 0, 1),
                  radius * 0.20, 0.07, 16 if lod["detail"] else 10)
    spokes = car["spokes"]
    for i in range(spokes):
        angle = 2 * math.pi * i / spokes
        offsets = (-0.10, 0.10) if car["spoke_pairs"] and lod["detail"] else (0.0,)
        for offset in offsets:
            a = angle + offset
            centre = (math.cos(a) * radius * 0.40, math.sin(a) * radius * 0.40,
                      out - side * 0.028)
            mesh.box("Rim", centre, (radius * 0.52, radius * 0.13, 0.045),
                     euler=(0.0, 0.0, a))
    return mesh


def build_rotor(car, lod, side):
    mesh = Mesh("Rotor")
    radius = car["wheel_r"] * 0.56
    mesh.cylinder("BrakeDisc", (0, 0, side * (car["wheel_w"] / 2 - 0.075)),
                  (0, 0, 1), radius, 0.028, lod["wheel_seg"])
    mesh.cylinder("Trim", (0, 0, side * (car["wheel_w"] / 2 - 0.075)),
                  (0, 0, 1), radius * 0.42, 0.034, 18 if lod["detail"] else 10)
    return mesh


def build_caliper(car, lod, side, front):
    mesh = Mesh("Caliper")
    radius = car["wheel_r"] * 0.56
    # Caliper sits behind the axle line at the front, ahead at the rear.
    x = -radius * 0.82 if front else radius * 0.82
    mesh.box("Caliper", (x, radius * 0.28, side * (car["wheel_w"] / 2 - 0.075)),
             (0.11, 0.24, 0.075), euler=(0.0, 0.0, 0.35 if front else -0.35))
    return mesh


# ---------------------------------------------------------------------------
# GLB writer (glTF 2.0 binary, one buffer, no extensions).
# ---------------------------------------------------------------------------

class GlbWriter:
    def __init__(self):
        self.buffer = bytearray()
        self.buffer_views = []
        self.accessors = []
        self.meshes = []
        self.materials = []
        self.material_ids = {}

    def _pad(self):
        while len(self.buffer) % 4:
            self.buffer.append(0)

    def _view(self, data, target):
        self._pad()
        offset = len(self.buffer)
        self.buffer.extend(data)
        self.buffer_views.append(dict(buffer=0, byteOffset=offset,
                                      byteLength=len(data), target=target))
        return len(self.buffer_views) - 1

    def _accessor(self, view, component_type, count, kind, min_max=None,
                  normalized=False):
        accessor = dict(bufferView=view, byteOffset=0,
                        componentType=component_type, count=count, type=kind)
        if normalized:
            accessor["normalized"] = True
        if min_max:
            accessor["min"], accessor["max"] = min_max
        self.accessors.append(accessor)
        return len(self.accessors) - 1

    def material(self, name):
        if name not in self.material_ids:
            spec = MATERIALS[name]
            material = dict(
                name=name,
                pbrMetallicRoughness=dict(
                    baseColorFactor=list(spec["color"]),
                    metallicFactor=spec["metallic"],
                    roughnessFactor=spec["roughness"],
                ),
            )
            if "emissive" in spec:
                material["emissiveFactor"] = list(spec["emissive"])
            self.material_ids[name] = len(self.materials)
            self.materials.append(material)
        return self.material_ids[name]

    def mesh(self, mesh):
        normals = mesh.normals()
        positions = mesh.positions
        pos_data = b"".join(struct.pack("<3f", *p) for p in positions)
        mins = [min(p[i] for p in positions) for i in range(3)]
        maxs = [max(p[i] for p in positions) for i in range(3)]
        pos_acc = self._accessor(self._view(pos_data, 34962), 5126,
                                 len(positions), "VEC3", (mins, maxs))
        # Quantized attributes: int8 normals, uint16 UVs. Positions stay
        # float32 so the ground plane and hub centres are exact.
        norm_data = b"".join(
            struct.pack("<3b", *(max(-127, min(127, round(c * 127))) for c in n))
            for n in normals)
        norm_acc = self._accessor(self._view(norm_data, 34962), 5120,
                                  len(normals), "VEC3", normalized=True)
        # Planar UVs from x/y so paint or carbon maps have something sane.
        uv_data = b"".join(
            struct.pack("<2H",
                        max(0, min(65535, round((p[0] / 6.0 + 0.5) * 65535))),
                        max(0, min(65535, round((p[1] / 2.0) * 65535))))
            for p in positions)
        uv_acc = self._accessor(self._view(uv_data, 34962), 5123,
                                len(positions), "VEC2", normalized=True)
        primitives = []
        for material_name in sorted(mesh.primitives):
            indices = mesh.primitives[material_name]
            if len(positions) > 65535:
                data = b"".join(struct.pack("<I", i) for i in indices)
                component = 5125
            else:
                data = b"".join(struct.pack("<H", i) for i in indices)
                component = 5123
            idx_acc = self._accessor(self._view(data, 34963), component,
                                     len(indices), "SCALAR")
            primitives.append(dict(
                attributes=dict(POSITION=pos_acc, NORMAL=norm_acc,
                                TEXCOORD_0=uv_acc),
                indices=idx_acc,
                material=self.material(material_name),
            ))
        self.meshes.append(dict(name=mesh.name, primitives=primitives))
        return len(self.meshes) - 1


def build_glb(car, lod_index):
    lod = LOD_DETAIL[lod_index]
    writer = GlbWriter()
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
    root_children.append(add_node("Body_Paint", build_body(car, lod)))
    root_children.append(add_node("Glass", build_glass(car, lod)))
    root_children.append(add_node("Carbon_Aero", build_carbon(car, lod)))
    drl, tails, reverse = build_lights(car, lod)
    root_children.append(add_node("Headlight_DRL", drl))
    for tail in tails:
        root_children.append(add_node(tail.name, tail))
    root_children.append(add_node("Reverse_Light", reverse))

    ex, ey, ez = car["exhaust"]
    for side, name in ((-1, "Exhaust_L"), (1, "Exhaust_R")):
        root_children.append(add_node(name, build_exhaust(car, lod, side),
                                      translation=(ex, ey, side * ez)))

    front_x = car["wheelbase"] / 2
    for tag, axle_x, side, front in (
            ("FL", front_x, -1, True), ("FR", front_x, 1, True),
            ("RL", -front_x, -1, False), ("RR", -front_x, 1, False)):
        hub = (axle_x, car["wheel_r"], side * car["track"] / 2)
        rotor = add_node("Rotor_" + tag, build_rotor(car, lod, side))
        wheel = add_node("Wheel_" + tag, build_wheel(car, lod, side),
                         translation=hub, children=[rotor])
        caliper = add_node("Caliper_" + tag, build_caliper(car, lod, side, front),
                           translation=hub)
        root_children.extend((wheel, caliper))

    root = add_node("%s_LOD%d" % (car["id"], lod_index), children=root_children)
    gltf = dict(
        asset=dict(version="2.0",
                   generator="Arca Sport tools/generate_car_glbs.py (original)"),
        scene=0,
        scenes=[dict(name="Scene", nodes=[root])],
        nodes=nodes,
        meshes=writer.meshes,
        materials=writer.materials,
        accessors=writer.accessors,
        bufferViews=writer.buffer_views,
        buffers=[dict(byteLength=len(writer.buffer))],
        extras=dict(
            carId=car["id"], lod=lod_index,
            forwardAxis="+X", upAxis="+Y", rightAxis="+Z",
            origin="ground plane, midway between axles, laterally centred",
            length=car["length"], width=car["width"], height=car["height"],
            wheelbase=car["wheelbase"], trackWidth=car["track"],
            rideHeight=car["ride"], wheelRadius=car["wheel_r"],
        ),
    )
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_bytes += b" " * ((4 - len(json_bytes) % 4) % 4)
    bin_bytes = bytes(writer.buffer)
    bin_bytes += b"\x00" * ((4 - len(bin_bytes) % 4) % 4)
    total = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
    out = struct.pack("<III", 0x46546C67, 2, total)
    out += struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
    out += struct.pack("<II", len(bin_bytes), 0x004E4942) + bin_bytes
    triangles = sum(
        writer.accessors[p["indices"]]["count"] // 3
        for m in writer.meshes for p in m["primitives"])
    return out, triangles


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=os.path.join("public", "assets", "cars"))
    args = parser.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    for car in CARS:
        for lod_index in range(3):
            data, triangles = build_glb(car, lod_index)
            path = os.path.join(args.out, "%s-lod%d.glb" % (car["id"], lod_index))
            with open(path, "wb") as handle:
                handle.write(data)
            print("%s  %7d bytes  %6d triangles" % (path, len(data), triangles))
    return 0


if __name__ == "__main__":
    sys.exit(main())
