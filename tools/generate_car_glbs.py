#!/usr/bin/env python3
"""Original authored car GLB generator for Arca Sport (sculpt pass).

Licence: original work created for Arca Sport. The geometry, names, and
silhouettes below are invented for this game and may be used, modified, and
redistributed as part of the Arca Sport project. No third-party model, badge,
trade dress, texture, or manufacturer design is reproduced. Class language
only: FR drift coupe, mid-engine wedge, hyper GT, AWD GT coupe.

Axis and origin contract (all four cars, all LODs):
  +X forward (nose), +Y up, +Z right side of the car.
  Origin sits on the ground plane (y = 0 at the tyre contact patch),
  midway between the front and rear axles, centred laterally (z = 0).
  Wheel_FL therefore sits at (+wheelbase/2, wheelRadius, -trackWidth/2).

Node contract (present in every LOD file):
  Body_Paint, Glass, Carbon_Aero, Interior, SteeringWheel,
  Headlight_DRL, Taillight_L, Taillight_R, Reverse_Light,
  Exhaust_L, Exhaust_R, Wheel_FL/FR/RL/RR (spin pivots at the hub
  centres; each has a Rotor_* child so the brake disc spins with the
  wheel), Caliper_FL/FR/RL/RR (root level, does not spin).
  Exhaust_L/R node translations are the exhaust tip centres and match
  `exhaustNodes` in src/sim/cars.ts.

Hero pass: the Kaze GT is the single hero car. Since 0.20.0 its geometry
comes from the Model 1 guide loft in tools/kaze_model1.py, integrated by
tools/integrate_kaze_model1.py. This module still owns the shared finish
textures, baked AO, material contract, and meshopt writer. Its LOD0 is a
dense loft (180k to 240k triangles submitted) with sculpted registers,
panel shut lines, grille mesh, lamp internals, a modelled interior and
driver, lathe tyres with tread blocks, forged rims, vented rotors, arc
calipers, rolled exhaust tips, airfoil aero, baked vertex-colour AO on
every primitive and embedded original finish textures (paint flake and
orange peel, carbon twill, tyre sidewall and tread, lamp optics, glass
frit and heater, brake wear, interior weave). LOD1 targets 60k to 80k
triangles and LOD2 18k to 25k with the same silhouette and arch. The
other three cars stay at the sculpt-pass density and are frozen out of
the garage until the hero passes.

Encoding: interleaved float32 positions, int8 normals and uint16 UVs
(stride 20), indexed triangles, EXT_meshopt_compression on every buffer
view when node plus the project meshoptimizer encoder are available
(the runtime loader already registers the meshopt decoder). Without
node the files stay plain glTF 2.0 and simply grow. Paint, glass,
carbon, caliper, rim and lens materials carry KHR_materials_clearcoat;
lamp emissives carry KHR_materials_emissive_strength.

Usage:
  python3 tools/generate_car_glbs.py [--out public/assets/jp-v1/cars]
  python3 tools/integrate_kaze_model1.py

A default run writes Sakura, Toro and Mistral to --out. The Kaze GT is
written only by tools/integrate_kaze_model1.py into the sibling models
directory, matching the paths in src/sim/cars.ts. The legacy --kaze-hero
quantizer is retained for retired hero files; quantization is not part of
the shipped Kaze pipeline.

Kaze proportion research (public class data only, no CAD, outline,
badge, logo or trade dress copied): the earlier GT coupe class is
about 4.60 x 1.785 x 1.36 m on a 2.665 m wheelbase with 1.48/1.49 m
tracks and about 0.653 m tyres; the later wider class is about 4.65
to 4.71 x 1.895 x 1.37 m on a 2.78 m wheelbase with 1.59/1.60 m
tracks and about 0.71 m tyres.
The 0.20.0 Model 1 guide loft uses the blueprint class package supplied
as a proportion reference: 4.60 x 1.785 x 1.36 m body, 2.665 m
wheelbase, 1.485 m mean track, 0.3265 m wheel radius. Overall bounds
including mirrors, splitter, exhaust tips, wing endplates, and antenna
fin are larger and are recorded in the GLB extras. It takes only the
general language: long hood, boxy flared
fenders, narrow greenhouse with a thick C-pillar, short deck, quad
round tail lamps, a framed lower intake under a slim upper slot,
pedestal wing, diffuser and quad exhaust. Every surface below is
drawn from those ratios, not traced, and no badge or exact trade
dress is reproduced.

Side profile mass fix (0.19.5): the shipped 0.19.4 side view still
blocked the GT coupe read. The roof panel was 0.96 m long, the
painted C-pillar sail was 0.50 m wide at the belt and covered the
quarter glass as a triangular targa sail, the wing endplate hid
its pedestals so the blade read as a detached blob, the door
registers stepped only 9 to 16 mm so the flank shaded as one flat
slab under a straight black crease ribbon, the black A-pillar tube
crossed the windshield, and the fender vent sat about 55 mm proud
of the flank as a black slit sticker. This pass lengthens the
roof and rear glass, slims the sail to a blade, seats the wing on
visible outboard pedestals, deepens the door valley and haunch
swell, paints the A-pillar, and recesses the vent flush.
"""

import argparse
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile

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


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def norm(a):
    length = math.sqrt(dot(a, a))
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


def lerp(a, b, t):
    return a + (b - a) * t


def clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


# ---------------------------------------------------------------------------
# Mesh builder. Vertices are welded at write time by position plus a
# normal angle split, so smooth lofts and lathes share vertices while
# panel edges, box corners and cap rims stay crisp.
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
        """Flat polygon (fan triangulation, own vertices)."""
        ids = [self._vertex(p) for p in points]
        for i in range(1, len(ids) - 1):
            self._tri(material, ids[0], ids[i], ids[i + 1])

    def grid(self, material, rows, wrap=False, flip=False):
        """Quad strip through rows of equal-length points."""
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

    def cap(self, material, ring, flip=False, centre=None):
        """Fan cap over a ring of points."""
        if centre is None:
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
        faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1),
                 (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        for face in faces:
            self.poly(material, [corners[i] for i in face])

    def frustum(self, material, centre, size_lo, size_hi, euler=(0.0, 0.0, 0.0)):
        """Tapered box: size_lo at -Y, size_hi at +Y, before rotation."""
        corners = []
        for sy, size in ((-1, size_lo), (1, size_hi)):
            hx, hz = size[0] / 2, size[2] / 2
            hy = (size_lo[1] if sy < 0 else size_hi[1]) / 2
            for sx in (-1, 1):
                for sz in (-1, 1):
                    corners.append((sx * hx, sy * hy, sz * hz))
        # index: y-major, then x, then z
        corners = [add(centre, rotate(c, euler)) for c in corners]
        faces = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4),
                 (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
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

    def lathe_z(self, material, profile, segments, centre=(0.0, 0.0, 0.0),
                phase=0.0):
        """Revolve a (radius, z) profile around the Z axis (wheels)."""
        rows = []
        for r, z in profile:
            row = []
            for i in range(segments):
                t = phase + 2 * math.pi * i / segments
                row.append((centre[0] + math.cos(t) * r,
                            centre[1] + math.sin(t) * r,
                            centre[2] + z))
            rows.append(row)
        self.grid(material, rows, wrap=True)

    def lathe_x(self, material, profile, segments, centre=(0.0, 0.0, 0.0),
                z_scale=1.0):
        """Revolve an (x, radius) profile around the X axis (exhaust)."""
        rows = []
        for x, r in profile:
            row = []
            for i in range(segments):
                t = 2 * math.pi * i / segments
                row.append((centre[0] + x,
                            centre[1] + math.cos(t) * r,
                            centre[2] + math.sin(t) * r * z_scale))
            rows.append(row)
        self.grid(material, rows, wrap=True)

    def tube(self, material, path, radius, radial=8, cap_ends=True):
        """Sweep a round section along a path of points."""
        rows = []
        count = len(path)
        for i, point in enumerate(path):
            if i == 0:
                tangent = norm(sub(path[1], path[0]))
            elif i == count - 1:
                tangent = norm(sub(path[-1], path[-2]))
            else:
                tangent = norm(sub(path[i + 1], path[i - 1]))
            helper = (0.0, 0.0, 1.0) if abs(tangent[2]) < 0.9 else (0.0, 1.0, 0.0)
            u = norm(cross(tangent, helper))
            v = cross(tangent, u)
            row = []
            for j in range(radial):
                t = 2 * math.pi * j / radial
                offset = add(scale(u, math.cos(t) * radius),
                             scale(v, math.sin(t) * radius))
                row.append(add(point, offset))
            rows.append(row)
        self.grid(material, rows, wrap=True)
        if cap_ends:
            self.cap(material, rows[0], flip=True)
            self.cap(material, rows[-1], flip=False)

    def arch_lip(self, material, centre, radius, tube_r, z, segments,
                 tube_steps=8, sweep=math.pi):
        """Wheel-arch lip: a tube following the arch arc at fixed z."""
        path = []
        start = (math.pi - sweep) / 2
        for i in range(segments + 1):
            t = start + sweep * i / segments
            path.append((centre[0] + math.cos(t) * radius,
                         centre[1] + math.sin(t) * radius, z))
        self.tube(material, path, tube_r, radial=tube_steps)

    def ribbon(self, material, points, width_dir, width):
        """Flat strip: centre points swept by width_dir * width."""
        rows = []
        for p in points:
            rows.append([add(p, scale(width_dir, -width / 2)),
                         add(p, scale(width_dir, width / 2))])
        self.grid(material, rows)

    def extrude_z(self, material, polygon, z0, z1):
        """Prism from an XY polygon extruded between z0 and z1."""
        front = [(x, y, z1) for x, y in polygon]
        back = [(x, y, z0) for x, y in polygon]
        self.poly(material, front)
        self.poly(material, list(reversed(back)))
        count = len(polygon)
        for i in range(count):
            a, b = polygon[i], polygon[(i + 1) % count]
            self.poly(material, [(a[0], a[1], z0), (b[0], b[1], z0),
                                 (b[0], b[1], z1), (a[0], a[1], z1)])

    def torus_x(self, material, centre, ring_r, tube_r, segments, tube_steps):
        """Torus whose axis is X (steering wheel rim)."""
        rows = []
        for i in range(segments):
            t = 2 * math.pi * i / segments
            cy = centre[1] + math.cos(t) * ring_r
            cz = centre[2] + math.sin(t) * ring_r
            row = []
            for j in range(tube_steps):
                s = 2 * math.pi * j / tube_steps
                row.append((centre[0] + math.cos(s) * tube_r,
                            cy + math.sin(s) * tube_r * math.cos(t),
                            cz + math.sin(s) * tube_r * math.sin(t)))
            rows.append(row)
        # Close both directions by repeating the first row.
        rows.append(rows[0])
        self.grid(material, rows, wrap=True)

    def finalize(self, angle_degrees=55.0):
        """Weld by position, split by normal angle.

        Returns (positions, normals, primitives) with smooth shading on
        lofts and lathes and crisp edges where faces meet past the
        angle threshold.
        """
        cos_limit = math.cos(math.radians(angle_degrees))
        clusters = {}   # rounded position -> list of cluster ids
        positions = []
        normal_sums = []
        out = {}
        for material, indices in self.primitives.items():
            remapped = []
            for i in range(0, len(indices), 3):
                a, b, c = indices[i], indices[i + 1], indices[i + 2]
                pa, pb, pc = (self.positions[a], self.positions[b],
                              self.positions[c])
                face = cross(sub(pb, pa), sub(pc, pa))
                area2 = math.sqrt(dot(face, face))
                if area2 < 1e-12:
                    continue
                face_n = scale(face, 1.0 / area2)
                tri = []
                for p in (pa, pb, pc):
                    key = (round(p[0], 5), round(p[1], 5), round(p[2], 5))
                    found = None
                    for cid in clusters.get(key, ()):  # few per position
                        existing = norm(normal_sums[cid])
                        if dot(existing, face_n) > cos_limit:
                            found = cid
                            break
                    if found is None:
                        found = len(positions)
                        positions.append(p)
                        normal_sums.append([0.0, 0.0, 0.0])
                        clusters.setdefault(key, []).append(found)
                    n = normal_sums[found]
                    n[0] += face[0]
                    n[1] += face[1]
                    n[2] += face[2]
                    tri.append(found)
                remapped.extend(tri)
            if remapped:
                out[material] = remapped
        normals = [norm(tuple(n)) for n in normal_sums]
        return positions, normals, out

    def merge(self, other):
        """Fold another mesh (same local space) into this one."""
        offset = len(self.positions)
        self.positions.extend(other.positions)
        for material, indices in other.primitives.items():
            self.primitives.setdefault(material, []).extend(
                i + offset for i in indices)

    def triangle_count(self):
        return sum(len(v) // 3 for v in self.primitives.values())


# ---------------------------------------------------------------------------
# Materials: PBR factors plus clearcoat. The runtime overrides paint
# colour and lamp emissive from sim state; names are the contract.
# ---------------------------------------------------------------------------

MATERIALS = {
    "Paint":        dict(color=(0.55, 0.57, 0.60, 1.0), metallic=0.0, roughness=0.30,
                         clearcoat=1.0, clearcoat_roughness=0.05, double=True),
    "Glass":        dict(color=(0.07, 0.12, 0.16, 0.62), metallic=0.0, roughness=0.03,
                         clearcoat=1.0, clearcoat_roughness=0.04, alpha_blend=True),
    "Carbon":       dict(color=(0.07, 0.07, 0.08, 1.0), metallic=0.10, roughness=0.50,
                         clearcoat=0.55, clearcoat_roughness=0.20, double=True),
    "Trim":         dict(color=(0.016, 0.017, 0.019, 1.0), metallic=0.05, roughness=0.72,
                         double=True),
    "Tire":         dict(color=(0.85, 0.85, 0.86, 1.0), metallic=0.0, roughness=0.92),
    "Rim":          dict(color=(0.16, 0.17, 0.19, 1.0), metallic=0.85, roughness=0.32,
                         clearcoat=0.4, clearcoat_roughness=0.25),
    "BrakeDisc":    dict(color=(0.42, 0.43, 0.45, 1.0), metallic=0.90, roughness=0.36),
    "Caliper":      dict(color=(0.55, 0.05, 0.04, 1.0), metallic=0.05, roughness=0.30,
                         clearcoat=0.65, clearcoat_roughness=0.18),
    "DRL":          dict(color=(0.75, 0.85, 0.95, 1.0), metallic=0.0, roughness=0.18,
                         emissive=(0.65, 0.80, 1.0), emissive_strength=1.0,
                         clearcoat=0.9, clearcoat_roughness=0.08),
    "HeadLens":     dict(color=(0.55, 0.62, 0.68, 1.0), metallic=0.10, roughness=0.10,
                         emissive=(0.45, 0.38, 0.22), emissive_strength=0.6,
                         clearcoat=1.0, clearcoat_roughness=0.05),
    "AmberLens":    dict(color=(0.45, 0.20, 0.03, 1.0), metallic=0.0, roughness=0.25,
                         emissive=(0.40, 0.16, 0.02), emissive_strength=0.5,
                         clearcoat=0.7, clearcoat_roughness=0.12),
    "Taillight":    dict(color=(0.42, 0.02, 0.03, 1.0), metallic=0.0, roughness=0.18,
                         emissive=(0.55, 0.02, 0.03), emissive_strength=1.0,
                         clearcoat=0.9, clearcoat_roughness=0.08),
    "ReverseLens":  dict(color=(0.78, 0.81, 0.83, 1.0), metallic=0.0, roughness=0.25,
                         emissive=(0.35, 0.37, 0.38), emissive_strength=0.8,
                         clearcoat=0.9, clearcoat_roughness=0.08),
    "ExhaustMetal": dict(color=(0.30, 0.29, 0.28, 1.0), metallic=0.90, roughness=0.34),
    "ExhaustTip":   dict(color=(0.16, 0.14, 0.22, 1.0), metallic=0.85, roughness=0.28,
                         clearcoat=0.5, clearcoat_roughness=0.20),
    "Accent":       dict(color=(0.60, 0.08, 0.10, 1.0), metallic=0.20, roughness=0.40,
                         clearcoat=0.6, clearcoat_roughness=0.15),
    "Interior":     dict(color=(0.030, 0.031, 0.034, 1.0), metallic=0.0, roughness=0.90),
    "Leather":      dict(color=(0.045, 0.038, 0.032, 1.0), metallic=0.0, roughness=0.82),
    "Fabric":       dict(color=(0.055, 0.060, 0.070, 1.0), metallic=0.0, roughness=0.95),
    "Screen":       dict(color=(0.02, 0.03, 0.04, 1.0), metallic=0.0, roughness=0.22,
                         emissive=(0.25, 0.45, 0.60), emissive_strength=0.9,
                         clearcoat=0.8, clearcoat_roughness=0.12),
    "MirrorGlass":  dict(color=(0.06, 0.08, 0.10, 1.0), metallic=0.90, roughness=0.05,
                         clearcoat=1.0, clearcoat_roughness=0.05),
    "Chrome":       dict(color=(0.75, 0.78, 0.82, 1.0), metallic=1.0, roughness=0.14,
                         clearcoat=0.6, clearcoat_roughness=0.08),
    "Plate":        dict(color=(0.72, 0.73, 0.74, 1.0), metallic=0.0, roughness=0.38),
    "DriverSuit":   dict(color=(0.05, 0.06, 0.09, 1.0), metallic=0.0, roughness=0.88),
    "DriverSkin":   dict(color=(0.42, 0.28, 0.20, 1.0), metallic=0.0, roughness=0.62),
}


# ---------------------------------------------------------------------------
# Car definitions. Dimensions mirror src/sim/cars.ts exactly; stations are
# (x fraction of length from centre, half-width factor, top y, shoulder y)
# for the lower body loft, rear to nose. Silhouettes are original.
# ---------------------------------------------------------------------------

CARS = [
    dict(
        # Blueprint proportion fix: the earlier wider package read
        # as a slab beside the supplied orthographic reference.
        # This package sits close to the earlier GT coupe class:
        # shorter, narrower, shorter wheelbase and track, smaller
        # tyre, with the greenhouse and haunches carrying the read.
        id="kaze-gt", length=4.60, width=1.785, height=1.36, wheelbase=2.665,
        track=1.485, ride=0.11, wheel_r=0.3265, wheel_w=0.28,
        exhaust=(-2.414, 0.245, 0.545), exhaust_tips=1, exhaust_r=0.047,
        wing="gt_pedestal", intake="front_vent", splitter=0.78, diffuser=6,
        spokes=6, spoke_pairs=False, dish=0.16, flare=0.0,
        haunch=(0.018, 0.034), waist=0.026, grille="trapezoid", deck="plain",
        cabin=(-0.70, 0.55, 1.36, 0.72),
        rim=(0.16, 0.17, 0.19), caliper=(0.01, 0.10, 0.55),
        accent=(0.02, 0.20, 0.80),
        stations=[
            (-0.500, 0.90, 0.94, 0.88), (-0.455, 0.98, 0.95, 0.89),
            (-0.290, 1.00, 0.95, 0.90), (-0.150, 0.955, 0.925, 0.885),
            ( 0.000, 0.925, 0.905, 0.865), ( 0.150, 0.945, 0.885, 0.845),
            ( 0.290, 0.985, 0.865, 0.825), ( 0.395, 0.965, 0.815, 0.775),
            ( 0.460, 0.945, 0.780, 0.730), ( 0.500, 0.865, 0.735, 0.685),
        ],
    ),
    dict(
        id="sakura-rz", length=4.62, width=1.86, height=1.22, wheelbase=2.85,
        track=1.57, ride=0.12, wheel_r=0.335, wheel_w=0.27,
        exhaust=(-2.30, 0.32, 0.48), exhaust_tips=1, exhaust_r=0.066,
        wing="ducktail_tall", intake="sculpt", splitter=0.45, diffuser=4,
        spokes=6, spoke_pairs=False, dish=0.85, flare=1.0,
        haunch=(0.010, 0.026), waist=0.016, grille="mesh", deck="plain",
        cabin=(-1.12, 0.52, 1.22, 0.74),
        rim=(0.30, 0.17, 0.07), caliper=(0.58, 0.40, 0.05),
        accent=(0.72, 0.30, 0.42),
        stations=[
            (-0.500, 0.84, 0.84, 0.78), (-0.450, 0.96, 0.88, 0.81),
            (-0.320, 1.00, 0.87, 0.80), (-0.150, 0.96, 0.83, 0.77),
            ( 0.050, 0.93, 0.79, 0.73), ( 0.240, 0.94, 0.73, 0.68),
            ( 0.380, 0.96, 0.68, 0.63), ( 0.460, 0.90, 0.60, 0.55),
            ( 0.500, 0.76, 0.50, 0.45),
        ],
    ),
    dict(
        id="toro-v12", length=4.72, width=2.02, height=1.20, wheelbase=2.75,
        track=1.70, ride=0.09, wheel_r=0.355, wheel_w=0.32,
        exhaust=(-2.35, 0.44, 0.19), exhaust_tips=1, exhaust_r=0.058,
        wing="blade", intake="scoop", splitter=0.75, diffuser=6,
        spokes=5, spoke_pairs=True, dish=0.30, flare=0.0,
        haunch=(0.014, 0.024), waist=0.012, grille="hex", deck="louver",
        cabin=(-0.62, 1.08, 1.16, 0.76),
        rim=(0.045, 0.045, 0.05), caliper=(0.68, 0.46, 0.02),
        accent=(0.85, 0.30, 0.03),
        stations=[
            (-0.500, 0.90, 0.86, 0.80), (-0.440, 1.00, 0.89, 0.83),
            (-0.300, 1.00, 0.88, 0.82), (-0.100, 0.94, 0.84, 0.78),
            ( 0.120, 0.92, 0.79, 0.73), ( 0.300, 0.95, 0.71, 0.65),
            ( 0.420, 0.96, 0.61, 0.55), ( 0.480, 0.88, 0.51, 0.45),
            ( 0.500, 0.74, 0.44, 0.39),
        ],
    ),
    dict(
        id="mistral-w16", length=4.85, width=2.05, height=1.28, wheelbase=2.85,
        track=1.72, ride=0.10, wheel_r=0.36, wheel_w=0.33,
        exhaust=(-2.41, 0.40, 0.31), exhaust_tips=2, exhaust_r=0.052,
        wing="hyper", intake="scallop", splitter=0.85, diffuser=6,
        spokes=7, spoke_pairs=False, dish=0.45, flare=0.0,
        haunch=(0.012, 0.028), waist=0.014, grille="oval", deck="fin",
        cabin=(-0.82, 0.92, 1.21, 0.78),
        rim=(0.52, 0.54, 0.57), caliper=(0.55, 0.05, 0.04),
        accent=(0.10, 0.22, 0.48),
        stations=[
            (-0.500, 0.88, 0.88, 0.82), (-0.450, 0.99, 0.91, 0.85),
            (-0.310, 1.00, 0.90, 0.84), (-0.120, 0.96, 0.86, 0.80),
            ( 0.100, 0.94, 0.82, 0.76), ( 0.290, 0.96, 0.75, 0.69),
            ( 0.410, 0.97, 0.66, 0.59), ( 0.475, 0.90, 0.55, 0.48),
            ( 0.500, 0.78, 0.46, 0.40),
        ],
    ),
]

LOD_DETAIL = [
    dict(subdiv=9, ring=17, glass_rows=37, glass_ring=11, wheel_seg=64,
         tread=52, arch_seg=44, arch_tube=9, detail=2, scale=1.0),
    dict(subdiv=2, ring=11, glass_rows=11, glass_ring=8, wheel_seg=22,
         tread=16, arch_seg=16, arch_tube=5, detail=1, scale=0.32),
    dict(subdiv=1, ring=8, glass_rows=6, glass_ring=6, wheel_seg=12,
         tread=0, arch_seg=10, arch_tube=4, detail=0, scale=0.18),
]

# Hero Kaze density. The body loft carries the triangle budget: dense
# stations and ring registers give smooth surfacing highlights instead
# of faceted planes, which is the single largest fidelity gap against
# the reference hero car. Detail counts scale up with it so shut lines,
# grille mesh, lamp internals and interior furniture stay in proportion.
KAZE_LOD_DETAIL = [
    dict(subdiv=48, ring=49, glass_rows=97, glass_ring=25, wheel_seg=144,
         tread=80, arch_seg=96, arch_tube=12, detail=2, scale=2.6),
    dict(subdiv=20, ring=27, glass_rows=41, glass_ring=15, wheel_seg=80,
         tread=48, arch_seg=56, arch_tube=9, detail=1, scale=1.1),
    dict(subdiv=7, ring=19, glass_rows=19, glass_ring=11, wheel_seg=48,
         tread=24, arch_seg=32, arch_tube=7, detail=0, scale=0.5),
]


def lod_for(car, lod_index):
    if car["id"] == "kaze-gt":
        return KAZE_LOD_DETAIL[lod_index]
    return LOD_DETAIL[lod_index]


def count(lod, base, minimum=0):
    """Detail element count scaled per LOD."""
    return max(minimum, int(round(base * lod["scale"])))


def interpolated_stations(car, subdiv):
    """Catmull-Rom through the station controls for continuous curvature."""
    stations = car["stations"]
    if subdiv <= 1:
        return list(stations)
    out = []
    for i in range(len(stations) - 1):
        p0 = stations[max(0, i - 1)]
        p1 = stations[i]
        p2 = stations[i + 1]
        p3 = stations[min(len(stations) - 1, i + 2)]
        for j in range(subdiv):
            t = j / subdiv
            row = [lerp(p1[0], p2[0], t)]
            for k in (1, 2, 3):
                v = 0.5 * ((2 * p1[k]) + (-p0[k] + p2[k]) * t +
                           (2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k]) * t * t +
                           (-p0[k] + 3 * p1[k] - 3 * p2[k] + p3[k]) * t ** 3)
                row.append(v)
            out.append(tuple(row))
    out.append(stations[-1])
    return out


def resample(points, target):
    """Linear resample of a point list to target entries, ends kept.

    Upsampling matters for the hero loft: the sculpted half profile
    has 17 registers, and the hero ring asks for 49 points so the
    highlight rolls smoothly between registers instead of faceting.
    """
    if target == len(points):
        return list(points)
    out = []
    for i in range(target):
        t = i / (target - 1) * (len(points) - 1)
        lo = int(math.floor(t))
        hi = min(lo + 1, len(points) - 1)
        f = t - lo
        out.append(tuple(lerp(points[lo][k], points[hi][k], f)
                         for k in range(len(points[0]))))
    return out


def body_half_profile(car, station):
    """Sculpted half cross-section, centre top to centre floor.

    Registers: hood crown, fender peak, shoulder crease, flank max,
    door valley, lower crest, rocker tuck, floor.
    """
    _frac, hw_factor, top, shoulder = station
    hw = hw_factor * car["width"] / 2
    rocker = car["ride"]
    mid = rocker + (shoulder - rocker) * 0.45
    if car["id"] == "kaze-gt":
        # Boxy GT registers: flat crown, a hard shoulder crease, a
        # near vertical flank through the arch band, then a tucked
        # rocker. The generic profile rolls every register into one
        # sedan-like barrel; this one keeps flat planes that catch
        # separate highlights, which is the class language.
        half = [
            (0.00, top),
            (0.30, top - 0.002),
            (0.52, top - 0.012),
            (0.70, shoulder + 0.035),
            (0.84, shoulder + 0.015),
            (0.955, shoulder - 0.020),
            (1.00, shoulder - 0.090),
            (0.995, shoulder - 0.175),
            (0.962, mid + 0.090),
            (0.928, mid),
            (0.988, mid - 0.125),
            (0.940, rocker + 0.145),
            (0.895, rocker + 0.055),
            (0.800, rocker + 0.010),
            (0.600, rocker - 0.004),
            (0.300, rocker - 0.014),
            (0.00, rocker - 0.018),
        ]
        return [(z * hw, y) for z, y in half]
    half = [
        (0.00, top),
        (0.30, top - 0.004),
        (0.52, top - 0.016),
        (0.68, shoulder + 0.034),
        (0.80, shoulder + 0.018),
        (0.90, shoulder - 0.022),
        (0.985, shoulder - 0.078),
        (1.00, shoulder - 0.145),
        (0.994, mid + 0.105),
        (0.974, mid),
        (0.986, mid - 0.125),
        (0.958, rocker + 0.165),
        (0.918, rocker + 0.070),
        (0.838, rocker + 0.016),
        (0.620, rocker - 0.004),
        (0.300, rocker - 0.014),
        (0.00, rocker - 0.018),
    ]
    return [(z * hw, y) for z, y in half]


def body_ring(car, station, lod):
    frac = station[0]
    x = frac * car["length"]
    half = resample(body_half_profile(car, station), lod["ring"])
    front_axle = car["wheelbase"] / 2
    haunch_f, haunch_r = car["haunch"]
    bulge = (haunch_f * math.exp(-((x - front_axle) / 0.62) ** 2) +
             haunch_r * math.exp(-((x + front_axle) / 0.68) ** 2) -
             car["waist"] * math.exp(-(x / 0.78) ** 2))
    half_w = car["width"] / 2
    points = []
    kaze = car["id"] == "kaze-gt"
    for i, (z, y) in enumerate(half):
        weight = max(0.0, math.sin(math.pi * i / max(1, len(half) - 1))) ** 0.7
        # The Kaze haunch is allowed 18 mm past the nominal half
        # width at the arch band; the door waist stays pinched, so
        # the width reads as fender volume, not a wider slab.
        zz = min(z * (1.0 + bulge * weight),
                 half_w + (0.018 if kaze else 0.012))
        # Wheel-arch recess: pull the lower flank in around each axle
        # so the tyre and dark well read inside the arch lip instead
        # of hiding behind a solid haunch.
        arch = max(
            math.exp(-((x - front_axle) / (car["wheel_r"] * 0.98)) ** 2),
            math.exp(-((x + front_axle) / (car["wheel_r"] * 0.98)) ** 2))
        arch_y = clamp((station[3] - 0.04 - y) / 0.42, 0.0, 1.0)
        arch_y *= clamp((y - car["ride"] + 0.10) / 0.22, 0.0, 1.0)
        zz *= 1.0 - (0.16 if kaze else 0.17) * arch * arch_y * weight
        if kaze:
            # Side profile sculpt: haunch shoulder swell over the
            # rear tyre and a door scallop between the axles, so
            # profile light separates fender, door and haunch
            # volumes instead of one extruded flank slab.
            zz += 0.008 * math.exp(-((x + front_axle) / 0.60) ** 2) * \
                clamp((y - 0.58) / 0.28, 0.0, 1.0)
            zz -= 0.018 * math.exp(-((x + 0.02) / 0.66) ** 2) * \
                math.exp(-((y - 0.47) / 0.20) ** 2)
            zz = min(zz, half_w + 0.012)
        # Fender peak lift over the wheels on the crown registers.
        # The Kaze also lifts the rear haunch crown so the deck
        # shoulders rise over the rear tyres instead of running flat
        # into the tail, the sedan read in the playtest screenshots.
        peak = 0.0
        if 0.45 < z / max(half_w, 1e-6) < 0.85 and y > station[3]:
            peak = 0.012 * math.exp(-((x - front_axle) / 0.72) ** 2)
            if kaze:
                peak += 0.016 * math.exp(-((x + front_axle) / 0.66) ** 2)
        px, pz = x, zz
        if kaze and frac < -0.40:
            # Rear fascia rebuild: the tail is not a vertical wall.
            # Lower registers tuck forward under the bumper crown,
            # the lamp panel recesses, and the lower corners narrow.
            t = clamp((-frac - 0.40) / 0.10, 0.0, 1.0)
            if y < 0.68:
                px += t * 0.21 * ((0.68 - y) / 0.58) ** 1.5
            elif y > 0.74:
                px += t * 0.045 * clamp((y - 0.74) / 0.20, 0.0, 1.0)
            pz *= 1.0 - t * 0.11 * clamp((0.55 - y) / 0.45, 0.0, 1.0)
        if kaze and frac > 0.40:
            # Front fascia rebuild, 0.19.4. The nose is not a rounded
            # red wall from lamp line to ground: the bumper crown
            # around y 0.46 m is the proud register, the intake and
            # lower valance tuck back under it, the lamp panel
            # recesses under the hood edge, and lower corners narrow.
            t = clamp((frac - 0.40) / 0.10, 0.0, 1.0)
            if y < 0.62:
                px -= t * 0.17 * ((0.62 - y) / 0.52) ** 1.35
                px += t * 0.045 * math.exp(-((y - 0.46) / 0.13) ** 2)
            elif y > 0.78:
                px -= t * 0.035 * clamp((y - 0.78) / 0.10, 0.0, 1.0)
            pz *= 1.0 - t * 0.09 * clamp((0.50 - y) / 0.40, 0.0, 1.0)
        points.append((px, y + peak, pz))
    ring = list(points)
    ring += [(x, y, -z) for _x, y, z in reversed(points[1:-1])]
    return ring


def flank_z(car, x, y):
    """Approximate flank half-width at a station, for shut lines."""
    stations = car["stations"]
    frac = x / car["length"]
    hw_factor = stations[-1][1]
    for a, b in zip(stations, stations[1:]):
        if a[0] <= frac <= b[0]:
            t = (frac - a[0]) / max(1e-6, b[0] - a[0])
            hw_factor = lerp(a[1], b[1], t)
            break
    belt = car["stations"][4][3]
    taper = 1.0 - 0.035 * clamp(abs(y - belt) / 0.45, 0.0, 1.0)
    z = hw_factor * car["width"] / 2 * taper + 0.004
    if car["id"] == "kaze-gt":
        # Track the side profile sculpt so shut lines, crease and
        # handle follow the haunch swell and door scallop.
        front_axle = car["wheelbase"] / 2
        z += 0.008 * math.exp(-((x + front_axle) / 0.60) ** 2) * \
            clamp((y - 0.58) / 0.28, 0.0, 1.0)
        z -= 0.018 * math.exp(-((x + 0.02) / 0.66) ** 2) * \
            math.exp(-((y - 0.47) / 0.20) ** 2)
    return z


def build_body(car, lod):
    mesh = Mesh("Body_Paint")
    rows = [body_ring(car, s, lod)
            for s in interpolated_stations(car, lod["subdiv"])]
    mesh.grid("Paint", rows, wrap=True)
    rear_centre = (rows[0][0][0] + 0.035,
                   sum(p[1] for p in rows[0]) / len(rows[0]), 0.0)
    nose_centre = (rows[-1][0][0] - 0.055,
                   sum(p[1] for p in rows[-1]) / len(rows[-1]), 0.0)
    mesh.cap("Paint", rows[0], flip=True, centre=rear_centre)
    mesh.cap("Paint", rows[-1], flip=False, centre=nose_centre)

    half_w = car["width"] / 2
    front_x = car["wheelbase"] / 2
    detail = lod["detail"]
    kaze = car["id"] == "kaze-gt"
    # Wheel-arch lips; Sakura gets bolted widebody flares over them.
    # The Kaze lip is tighter to the tyre (40 mm radial gap against
    # the generic 45 mm) and thicker, with a dark inner reveal, so
    # the arch reads as a cut flare around a filled wheel instead of
    # a ring floating over a tucked tyre.
    for axle_x in (front_x, -front_x):
        for side in (-1, 1):
            flare = car["flare"] > 0
            lip_r = car["wheel_r"] + (0.085 if flare else 0.028 if kaze else 0.045)
            lip_tube = 0.045 if flare else 0.030 if kaze else 0.027
            lip_z = side * (half_w - (0.030 if flare else 0.028 if kaze else 0.012))
            mesh.arch_lip("Paint", (axle_x, car["wheel_r"], 0.0),
                          lip_r, lip_tube, lip_z,
                          lod["arch_seg"], tube_steps=lod["arch_tube"],
                          sweep=math.pi * (1.12 if flare else 1.08 if kaze else 1.04))
            if kaze:
                mesh.arch_lip("Trim", (axle_x, car["wheel_r"], 0.0),
                              lip_r - 0.020, 0.012, side * (half_w - 0.022),
                              lod["arch_seg"], tube_steps=count(lod, 6, 4),
                              sweep=math.pi * 1.06)
            if flare and detail >= 1:
                bolts = count(lod, 11, 7)
                for i in range(bolts):
                    t = math.pi * (0.06 + 0.88 * i / max(1, bolts - 1))
                    bx = axle_x + math.cos(t) * (lip_r + 0.010)
                    by = car["wheel_r"] + math.sin(t) * (lip_r + 0.010)
                    mesh.disc("Trim", (bx, by, side * (half_w + 0.010)),
                              (0, 0, side), 0.011, 6)
    # Roof panel: crowned grid in paint over the glasshouse centre.
    # The Kaze roof is 1.22 m long (0.19.5; the 0.96 m panel read
    # as a short targa cap in profile) between a raked windshield
    # and a fastback rear glass; the generic long wide roof is
    # what made the cabin read as a sedan greenhouse in profile.
    rear_x, front_cx, roof_y, cabin_hw = car["cabin"]
    roof_rows = []
    roof_steps = count(lod, 9, 4)
    for i in range(roof_steps + 1):
        t = i / roof_steps
        if kaze:
            x = lerp(-0.88, 0.34, t)
        else:
            x = lerp(rear_x + 0.34, front_cx - 0.30, t)
        crown = roof_y + (0.012 if kaze else 0.006) - (0.048 if kaze else 0.024) * (2 * t - 1) ** 2
        row = []
        cols = count(lod, 9, 5)
        for j in range(cols):
            s = j / (cols - 1) * 2 - 1
            width = cabin_hw * ((0.96 - 0.12 * (2 * t - 1) ** 2) if kaze else 0.74)
            row.append((x, crown - (0.082 if kaze else 0.045) * s * s,
                        s * width))
        roof_rows.append(row)
    mesh.grid("Paint", roof_rows)
    if kaze:
        # Roof rails, windshield header and rear header in paint, so
        # glass, pillars and roof read as one greenhouse structure.
        for side in (-1, 1):
            rail = []
            steps = count(lod, 12, 6)
            for i in range(steps + 1):
                t = i / steps
                x = lerp(-0.86, 0.36, t)
                y = roof_y - 0.055 - 0.025 * (2 * t - 1) ** 2
                z = side * cabin_hw * (0.86 - 0.04 * (2 * t - 1) ** 2)
                rail.append((x, y, z))
            mesh.tube("Paint", rail, 0.023, radial=count(lod, 8, 5))
        for hx, hy in ((front_cx - 0.34, roof_y - 0.085),
                       (-0.86, roof_y - 0.090)):
            header = []
            steps = count(lod, 10, 6)
            for i in range(steps + 1):
                s = i / steps * 2 - 1
                header.append((hx, hy - 0.035 * s * s,
                               s * cabin_hw * 0.84))
            mesh.tube("Paint", header, 0.020, radial=count(lod, 8, 5))
    if kaze:
        # C-pillar blade: a slim painted blade following the rear
        # glass edge from the roof rear corner down into the
        # haunch. The old sail was 0.50 m wide at the belt and
        # covered the quarter glass, so profile read as a
        # triangular targa sail over a pickup deck. The blade is
        # 0.30 m wide at the belt and leaves the quarter window
        # and rear glass slope visible ahead of it.
        for side in (-1, 1):
            sail = [(-1.40, 0.885), (-1.20, 1.05), (-1.02, 1.22),
                    (-0.84, 1.260), (-0.98, 1.08), (-1.10, 0.885)]
            z0, z1 = sorted((side * 0.55, side * 0.71))
            mesh.extrude_z("Paint", sail, z0, z1)
        # Hood power bulge: a shallow crowned panel following the
        # hood slope from cowl to nose, with crease edges. The flat
        # unbroken hood plane was a slab in every front view.
        mesh.frustum("Paint", (1.34, 0.845, 0.0),
                     (1.18, 0.022, 0.66), (1.06, 0.016, 0.58),
                     euler=(0.0, 0.0, -0.055))
        nose_x = car["length"] / 2
        if detail >= 1:
            for side in (-1, 1):
                points = []
                steps = count(lod, 12, 6)
                for i in range(steps + 1):
                    t = i / steps
                    points.append((lerp(0.78, 1.94, t),
                                   lerp(0.895, 0.760, t),
                                   side * lerp(0.36, 0.30, t)))
                mesh.ribbon("Trim", points, (0.0, 0.0, 1.0), 0.010)
    # Antenna fin at the rear of the roof.
    if detail >= 1:
        fin_x = -0.78 if kaze else rear_x + 0.30
        mesh.extrude_z("Paint",
                       [(fin_x - 0.09, roof_y - 0.045), (fin_x + 0.07, roof_y - 0.040),
                        (fin_x - 0.01, roof_y + (0.010 if kaze else 0.022))],
                       -0.012, 0.012)
    # Mirrors: stalk tube, tapered housing, mirror glass, indicator strip.
    for side in (-1, 1):
        mx = front_cx - 0.08 if kaze else front_cx - 0.02
        my = roof_y - 0.36 if kaze else roof_y - 0.33
        mz = side * (half_w - 0.045) if kaze else side * (half_w - 0.015)
        if kaze:
            # Mirror foot: small dark base on the door top at the
            # A-pillar base, stalk rising out to the housing.
            mesh.box("Trim", (mx + 0.04, my - 0.075, side * 0.74),
                     (0.14, 0.045, 0.07), euler=(0.0, side * 0.18, 0.0))
        if detail >= 1:
            mesh.tube("Trim", [(mx + 0.05, my - 0.060,
                                side * (cabin_hw + 0.04)),
                               (mx + 0.02, my - 0.035, side * (half_w - 0.09)),
                               (mx, my - 0.010, mz - side * 0.040)],
                      0.021 if kaze else 0.016, radial=count(lod, 8, 5))
        mesh.frustum("Paint", (mx, my, mz),
                     (0.19, 0.095, 0.090) if kaze else (0.18, 0.090, 0.100),
                     (0.15, 0.076, 0.070) if kaze else (0.16, 0.078, 0.088),
                     euler=(0.0, side * 0.10, 0.0))
        mesh.box("MirrorGlass", (mx - 0.084, my, mz), (0.012, 0.068, 0.064))
        if detail >= 1:
            mesh.box("AmberLens", (mx + 0.055, my - 0.028, mz + side * 0.026),
                     (0.09, 0.014, 0.020))
    if detail >= 1:
        belt = car["stations"][4][3]
        for side in (-1, 1):
            # Door shut lines: front edge, rear edge, sill and belt crease.
            door_front = front_cx - 0.18
            door_rear = rear_x + 0.10
            for edge_x, lean in ((door_front, 0.10), (door_rear, -0.06)):
                points = []
                steps = count(lod, 10, 6)
                for i in range(steps + 1):
                    t = i / steps
                    y = lerp(car["ride"] + 0.16, belt - 0.05, t)
                    x = edge_x + lean * (t - 0.5)
                    points.append((x, y, side * flank_z(car, x, y)))
                mesh.ribbon("Trim", points, (1.0, 0.0, 0.0), 0.009)
            sill = []
            steps = count(lod, 16, 8)
            for i in range(steps + 1):
                x = lerp(door_rear, door_front, i / steps)
                y = car["ride"] + 0.155
                sill.append((x, y, side * flank_z(car, x, y)))
            mesh.ribbon("Trim", sill, (0.0, 1.0, 0.0), 0.009)
            # Shoulder crease highlight strip. The Kaze crease is
            # sculpted: it rises over the haunch, dips through the
            # door scallop and lifts over the front fender. The old
            # near straight full length black ribbon plus a second
            # haunch ribbon read as graphic stripes on a flat slab.
            crease = []
            for i in range(steps + 1):
                if kaze:
                    x = lerp(-2.02, 1.92, i / steps)
                    y = (0.76
                         + 0.10 * math.exp(-((x + 1.55) / 0.75) ** 2)
                         + 0.03 * math.exp(-((x - 1.45) / 0.55) ** 2)
                         - 0.02 * math.exp(-((x - 0.10) / 0.80) ** 2))
                else:
                    x = lerp(-car["length"] / 2 + 0.35,
                             car["length"] / 2 - 0.42, i / steps)
                    y = belt - 0.10 + 0.05 * math.sin(math.pi * i / steps)
                crease.append((x, y, side * flank_z(car, x, y)))
            mesh.ribbon("Accent" if car["id"] == "mistral-w16" else "Trim",
                        crease, (0.0, 1.0, 0.0),
                        0.011 if kaze else 0.016)
            # Door handle recess and handle blade.
            hx = door_rear + 0.28
            mesh.box("Trim", (hx, belt - 0.14, side * flank_z(car, hx, belt)),
                     (0.24, 0.040, 0.014))
            mesh.box("Paint", (hx, belt - 0.135,
                               side * (flank_z(car, hx, belt) + 0.008)),
                     (0.19, 0.022, 0.016))
            # Side indicator on the front fender.
            ix = front_x - 0.58
            mesh.box("AmberLens", (ix, belt - 0.16,
                                   side * flank_z(car, ix, belt - 0.16)),
                     (0.11, 0.028, 0.014))
        # Fuel cap on the right rear haunch.
        cap_x = -front_x + 0.18
        cap_y = belt + 0.02
        mesh.cylinder("Trim", (cap_x, cap_y, flank_z(car, cap_x, cap_y)),
                      (0, 0, 1), 0.042, 0.012, count(lod, 20, 12))
        mesh.cylinder("Paint", (cap_x, cap_y, flank_z(car, cap_x, cap_y) + 0.004),
                      (0, 0, 1), 0.035, 0.012, count(lod, 20, 12))
        # Hood shut lines and centre power bulge edges.
        hood_top = car["stations"][6][2]
        for side in (-1, 1):
            points = []
            steps = count(lod, 14, 8)
            for i in range(steps + 1):
                t = i / steps
                x = lerp(front_cx + 0.05, car["length"] / 2 - 0.30, t)
                y = lerp(hood_top + 0.015, car["stations"][-1][2] + 0.045, t)
                points.append((x, y, side * half_w * (0.66 - 0.10 * t)))
            mesh.ribbon("Trim", points, (0.0, 0.0, 1.0), 0.009)
        # Rear deck shut line.
        deck_y = car["stations"][0][2]
        points = []
        steps = count(lod, 12, 7)
        for i in range(steps + 1):
            s = i / steps * 2 - 1
            points.append((-car["length"] / 2 + 0.42, deck_y + 0.012,
                           s * half_w * 0.72))
        mesh.ribbon("Trim", points, (1.0, 0.0, 0.0), 0.009)
        # Original geometric emblem: a small diamond on nose and deck.
        emblems = () if kaze else (
            (car["length"] / 2 - 0.055, car["stations"][-1][2] + 0.10),
            (-car["length"] / 2 + 0.020, deck_y - 0.02))
        for ex, ey in emblems:
            mesh.box("Accent", (ex, ey, 0.0), (0.016, 0.055, 0.055),
                     euler=(math.pi / 4, 0.0, 0.0))
        # Windshield wipers parked at the glass base.
        for side in (-1, 1):
            mesh.box("Trim", (front_cx - 0.10, roof_y - 0.435, side * 0.30),
                     (0.035, 0.014, 0.52), euler=(0.0, side * 0.16, 0.30))
    if kaze:
        # Front fascia rebuild, 0.19.4, measured in metres against
        # the supplied orthographic class reference: hood edge about
        # 0.84 m, lamp centre 0.73 m, grille slot 0.64 m, bumper
        # crease 0.56 m, painted bumper band about 0.30 m, intake
        # centre 0.38 m, splitter 0.11 m. The shell is registers,
        # not a wall: upper band, side cheeks wrapping to the arch,
        # lower centre valance, with the intake opening left as a
        # real recess between the cheeks.
        front_x0 = car["length"] / 2

        def front_x(y, z):
            corner = -0.20 * (abs(z) / 0.88) ** 4
            crown = 0.022 * math.exp(-((y - 0.46) / 0.15) ** 2)
            tuck = -0.13 * clamp((0.34 - y) / 0.24, 0.0, 1.0) ** 2
            top = -0.050 * clamp((y - 0.60) / 0.08, 0.0, 1.0)
            return front_x0 - 0.008 + corner + crown + tuck + top

        cols_f = 33 if detail >= 2 else 21 if detail == 1 else 7

        def front_grid(y_values, z0, z1):
            rows = []
            for y in y_values:
                row = []
                for j in range(cols_f):
                    z = lerp(z0, z1, j / (cols_f - 1))
                    row.append((front_x(y, z), y, z))
                rows.append(row)
            mesh.grid("Paint", rows)

        front_grid((0.480, 0.525, 0.565, 0.600), -0.875, 0.875)
        front_grid((0.150, 0.195, 0.238), -0.52, 0.52)
        for side in (-1, 1):
            z_in, z_out = side * 0.44, side * 0.875
            front_grid((0.170, 0.260, 0.370, 0.490),
                       min(z_in, z_out), max(z_in, z_out))
            # Side return wrapping the bumper corner into the front
            # fender ahead of the arch, tapering low.
            rows = []
            for y in (0.17, 0.30, 0.44, 0.58):
                row = []
                steps = 12 if detail >= 2 else 8 if detail == 1 else 3
                for i in range(steps + 1):
                    t = i / steps
                    x = lerp(front_x(y, side * 0.85), 1.74, t ** 1.25)
                    z = side * lerp(0.845 - 0.05 * clamp((0.40 - y) / 0.28, 0.0, 1.0),
                                    0.898, math.sin(t * math.pi / 2))
                    row.append((x, y, z))
                rows.append(row)
            mesh.grid("Paint", rows)
            points = []
            steps = count(lod, 10, 6)
            for i in range(steps + 1):
                y = lerp(0.20, 0.62, i / steps)
                points.append((front_x(y, side * 0.80) + 0.004, y,
                               side * 0.80))
            mesh.ribbon("Trim", points, (0.0, 0.0, 1.0), 0.010)
        for crease_y, width in ((0.560, 0.014), (0.265, 0.011)):
            points = []
            for j in range(cols_f):
                z = (j / (cols_f - 1) * 2 - 1) * 0.82
                points.append((front_x(crease_y, z) + 0.005, crease_y, z))
            mesh.ribbon("Trim", points, (0.0, 1.0, 0.0), width)
    if kaze:
        # Rear fascia rebuild, 0.19.3. Measured against the supplied
        # orthographic class reference: painted bumper band about
        # 0.31 m tall, dark diffuser about 0.16 m tall. The 0.19.2
        # shell left a 0.54 m red slab and a 0.32 m black rectangle,
        # so this shell crowns at y 0.52, tucks hard below y 0.32,
        # and leaves only a small dark diffuser register.
        rear_x0 = -car["length"] / 2

        def bumper_x(y, z):
            corner = 0.19 * (abs(z) / 0.88) ** 4
            crown = -0.034 * math.exp(-((y - 0.52) / 0.15) ** 2)
            tuck = 0.10 * clamp((0.42 - y) / 0.30, 0.0, 1.0) ** 2
            top = 0.035 * clamp((y - 0.62) / 0.10, 0.0, 1.0)
            return rear_x0 - 0.005 + corner + crown + tuck + top

        cols = 33 if detail >= 2 else 21 if detail == 1 else 5
        rows = []
        for y in (0.300, 0.390, 0.470, 0.540, 0.610, 0.675, 0.715):
            row = []
            for j in range(cols):
                z = (j / (cols - 1) * 2 - 1) * 0.875
                row.append((bumper_x(y, z), y, z))
            rows.append(row)
        mesh.grid("Paint", rows)
        # Side returns wrap the bumper into the quarter panel and
        # taper inward low, so profile depth reads bumper, not slab.
        for side in (-1, 1):
            rows = []
            for y in (0.16, 0.28, 0.42, 0.56, 0.68):
                row = []
                steps = 12 if detail >= 2 else 8 if detail == 1 else 3
                for i in range(steps + 1):
                    t = i / steps
                    x = lerp(bumper_x(y, side * 0.85), -1.72, t ** 1.25)
                    z = side * lerp(0.845 - 0.055 * clamp((0.42 - y) / 0.30, 0.0, 1.0),
                                    0.898, math.sin(t * math.pi / 2))
                    row.append((x, y, z))
                rows.append(row)
            mesh.grid("Paint", rows)
            points = []
            steps = count(lod, 10, 6)
            for i in range(steps + 1):
                y = lerp(0.24, 0.68, i / steps)
                points.append((bumper_x(y, side * 0.78) - 0.004, y,
                               side * 0.78))
            mesh.ribbon("Trim", points, (0.0, 0.0, 1.0), 0.010)
            mesh.box("AmberLens", (bumper_x(0.34, side * 0.70) - 0.006,
                                   0.34, side * 0.70),
                     (0.026, 0.036, 0.15), euler=(0.0, side * -0.34, 0.0))
        # One strong horizontal crease under the lamp panel and one
        # lower break where bumper rolls into the tucked valance.
        for crease_y, width in ((0.625, 0.014), (0.345, 0.011)):
            points = []
            for j in range(cols):
                z = (j / (cols - 1) * 2 - 1) * 0.82
                points.append((bumper_x(crease_y, z) - 0.005, crease_y, z))
            mesh.ribbon("Trim", points, (0.0, 1.0, 0.0), width)
        # Painted tucked valance across the full width. The dark
        # diffuser is a separate small Carbon_Aero register in the
        # centre, not a black wall under the plate.
        for material, z0, z1, inset in (("Paint", -0.875, -0.50, 0.018),
                                        ("Trim", -0.52, 0.52, 0.090),
                                        ("Paint", 0.50, 0.875, 0.018)):
            rows = []
            for y in (0.115, 0.180, 0.240, 0.300):
                row = []
                for j in range(cols):
                    z = lerp(z0, z1, j / (cols - 1))
                    z *= 1.0 - 0.05 * clamp((0.30 - y) / 0.20, 0.0, 1.0)
                    row.append((bumper_x(y, z) + inset, y, z))
                rows.append(row)
            mesh.grid(material, rows)
    # Rear deck lip under the wing or ducktail.
    mesh.box("Paint", (-car["length"] / 2 + 0.13, car["stations"][0][2] + 0.01, 0.0),
             (0.24, 0.05, car["width"] * 0.80), euler=(0.0, 0.0, -0.10))
    return mesh


def glass_half_profile(hw, base_y, top_y, tumble=0.0):
    half = [
        (0.00, top_y),
        (0.34, top_y - 0.012),
        (0.58 - tumble, top_y - 0.045),
        (0.78 - tumble, base_y + (top_y - base_y) * 0.62),
        (0.92 - tumble * 0.5, base_y + (top_y - base_y) * 0.38),
        (1.00, base_y + 0.045),
        (0.96, base_y - 0.010),
        (0.78, base_y - 0.045),
        (0.45, base_y - 0.058),
        (0.00, base_y - 0.062),
    ]
    return [(z * hw, y) for z, y in half]


def build_glass(car, lod):
    mesh = Mesh("Glass")
    rear_x, front_x, roof_y, hw = car["cabin"]
    if car["id"] == "kaze-gt":
        # Explicit greenhouse stations (x, top y, half-width factor):
        # a long raked windshield from the cowl at x 0.80 m, a
        # 1.00 m roof plateau, then rear glass falling to the deck
        # at x -1.40 m so the flat deck behind it is 0.91 m, not
        # 1.03 m. Beltline sits at 0.88 m, so glass height is
        # about 0.48 m against a 0.95 m deck: a coupe canopy on a
        # tall body, not a sedan cabin. Interpolated per LOD, same
        # silhouette.
        base_y = 0.875
        controls = [
            (-1.40, 0.955, 0.82), (-1.18, 1.115, 0.88),
            (-0.94, 1.265, 0.94), (-0.70, 1.340, 0.98),
            (-0.20, 1.352, 0.98), (0.30, 1.325, 0.96),
            (0.52, 1.175, 0.92), (0.74, 0.945, 0.87),
            (0.80, 0.915, 0.85),
        ]
        per = 14 if lod["detail"] >= 2 else 5 if lod["detail"] == 1 else 2
        rows = []
        for a, b in zip(controls, controls[1:]):
            for j in range(per):
                t = j / per
                x = lerp(a[0], b[0], t)
                top = lerp(a[1], b[1], t)
                half = resample(
                    glass_half_profile(hw * lerp(a[2], b[2], t),
                                       base_y, top, tumble=0.07),
                    lod["glass_ring"])
                ring = [(x, y, z) for z, y in half]
                ring += [(x, y, -z) for z, y in reversed(half[1:-1])]
                rows.append(ring)
        x, top, wf = controls[-1]
        half = resample(glass_half_profile(hw * wf, base_y, top,
                                           tumble=0.07),
                        lod["glass_ring"])
        ring = [(x, y, z) for z, y in half]
        ring += [(x, y, -z) for z, y in reversed(half[1:-1])]
        rows.append(ring)
        mesh.grid("Glass", rows, wrap=True)
        mesh.cap("Glass", rows[0], flip=True)
        mesh.cap("Glass", rows[-1], flip=False)
        if lod["detail"] >= 1:
            for side in (-1, 1):
                steps_a = count(lod, 10, 6)
                # A-pillar following the windshield rake, painted
                # so it merges roof rail and fender. The old black
                # tube projected inside the glass outline and read
                # as a diagonal bar crossing the windshield.
                a_points = []
                for i in range(steps_a + 1):
                    t = i / steps_a
                    a_points.append((lerp(0.76, 0.35, t),
                                     lerp(0.92, 1.265, t),
                                     side * hw * lerp(0.94, 0.84, t)))
                mesh.tube("Paint", a_points, 0.023,
                          radial=count(lod, 8, 4))
                # B-pillar behind the driver head, slim, so the
                # front side glass runs long and the quarter glass
                # stays open ahead of the C blade.
                mesh.box("Trim", (-0.50, 1.09, side * hw * 0.95),
                         (0.045, 0.44, 0.034), euler=(0.0, 0.0, 0.05))
                # C-pillar core under the painted blade.
                c_points = []
                for i in range(steps_a + 1):
                    t = i / steps_a
                    c_points.append((lerp(-1.30, -0.95, t),
                                     lerp(0.93, 1.24, t),
                                     side * hw * lerp(0.90, 0.86, t)))
                mesh.tube("Paint", c_points, 0.040,
                          radial=count(lod, 8, 4))
                # Beltline glass seal.
                seal = [(lerp(-1.36, 0.74, i / steps_a), 0.885,
                         side * hw * 0.985) for i in range(steps_a + 1)]
                mesh.ribbon("Trim", seal, (0.0, 1.0, 0.0), 0.022)
        return mesh
    base_y = roof_y - 0.46
    steps = lod["glass_rows"]
    rows = []
    for i in range(steps + 1):
        t = i / steps
        x = rear_x + (front_x - rear_x) * t
        width_factor = 0.72 + 0.28 * math.sin(math.pi * (0.12 + 0.76 * t))
        top = base_y + (roof_y - base_y) * (
            0.25 + 0.75 * math.sin(math.pi * (0.08 + 0.84 * t)) ** 0.7)
        half = resample(glass_half_profile(hw * width_factor, base_y,
                                           min(top, roof_y)),
                        lod["glass_ring"])
        ring = [(x, y, z) for z, y in half]
        ring += [(x, y, -z) for z, y in reversed(half[1:-1])]
        rows.append(ring)
    mesh.grid("Glass", rows, wrap=True)
    mesh.cap("Glass", rows[0], flip=True)
    mesh.cap("Glass", rows[-1], flip=False)
    if lod["detail"] >= 1:
        # A-pillars, B-pillars and header trim over the glass edges.
        for side in (-1, 1):
            a_points = []
            steps_a = count(lod, 10, 6)
            for i in range(steps_a + 1):
                t = i / steps_a
                x = lerp(front_x - 0.02, front_x - 0.42, t)
                y = lerp(base_y + 0.05, roof_y - 0.055, t)
                z = side * hw * lerp(0.94, 0.60, t)
                a_points.append((x, y, z))
            mesh.tube("Trim", a_points, 0.026, radial=count(lod, 8, 4))
            b_x = (rear_x + front_x) / 2 - 0.12
            mesh.box("Trim", (b_x, (base_y + roof_y) / 2 - 0.02,
                              side * hw * 0.965),
                     (0.055, roof_y - base_y - 0.06, 0.030),
                     euler=(0.0, 0.0, 0.06))
            c_points = []
            for i in range(steps_a + 1):
                t = i / steps_a
                x = lerp(rear_x + 0.02, rear_x + 0.38, t)
                y = lerp(base_y + 0.05, roof_y - 0.06, t)
                z = side * hw * lerp(0.92, 0.58, t)
                c_points.append((x, y, z))
            mesh.tube("Paint", c_points, 0.038, radial=count(lod, 8, 4))
    return mesh


def build_interior(car, lod):
    mesh = Mesh("Interior")
    rear_x, front_x, roof_y, cabin_hw = car["cabin"]
    base_y = roof_y - 0.46
    detail = lod["detail"]
    # Cabin tub floor and rear bulkhead.
    mesh.box("Interior", ((rear_x + front_x) / 2, base_y - 0.16, 0.0),
             (front_x - rear_x + 0.55, 0.06, cabin_hw * 1.72))
    mesh.box("Interior", (rear_x - 0.06, base_y - 0.08, 0.0),
             (0.08, 0.34, cabin_hw * 1.66))
    # Dashboard: tapered slab, top pad, screen, vents, glovebox line.
    dash_x = front_x - 0.34
    mesh.frustum("Interior", (dash_x, base_y + 0.10, 0.0),
                 (0.34, 0.30, cabin_hw * 1.78), (0.26, 0.16, cabin_hw * 1.70),
                 euler=(0.0, 0.0, -0.10))
    mesh.box("Leather", (dash_x + 0.02, base_y + 0.245, 0.0),
             (0.30, 0.035, cabin_hw * 1.72), euler=(0.0, 0.0, -0.10))
    if detail >= 1:
        mesh.box("Screen", (dash_x - 0.135, base_y + 0.20, 0.10),
                 (0.025, 0.17, 0.34), euler=(0.0, 0.0, 0.16))
        mesh.box("Screen", (dash_x - 0.145, base_y + 0.17, -0.385),
                 (0.025, 0.13, 0.30), euler=(0.0, 0.0, 0.16))
        vents = count(lod, 5, 3)
        for i in range(vents):
            z = (i / max(1, vents - 1) - 0.5) * cabin_hw * 1.45
            mesh.box("Trim", (dash_x - 0.155, base_y + 0.245, z),
                     (0.020, 0.035, 0.16))
        mesh.box("Trim", (dash_x - 0.16, base_y + 0.02, 0.42),
                 (0.018, 0.012, 0.44))
    # Centre console with shifter and cupholder rings.
    mesh.frustum("Interior", ((dash_x + rear_x) / 2 + 0.05, base_y - 0.02, 0.0),
                 (dash_x - rear_x - 0.05, 0.20, 0.30),
                 (dash_x - rear_x - 0.20, 0.13, 0.24))
    if detail >= 1:
        mesh.cylinder("Trim", (dash_x - 0.42, base_y + 0.10, 0.0),
                      (0.25, 1.0, 0.0), 0.016, 0.13, 10)
        mesh.cylinder("Leather", (dash_x - 0.445, base_y + 0.175, 0.0),
                      (0.25, 1.0, 0.0), 0.030, 0.055, 12)
        for dx in (-0.72, -0.88):
            mesh.cylinder("Trim", (dash_x + dx, base_y + 0.055, 0.0),
                          (0, 1, 0), 0.042, 0.018, 16, cap_ends=False)
    # Seats: lofted base and back with raised bolsters, headrest, harness.
    for side in (-1, 1):
        seat_z = side * (0.36 if car["id"] == "kaze-gt" else 0.385)
        seat_x = rear_x + 0.52
        # Base cushion grid, bolster rise at the edges.
        rows = []
        steps_x = count(lod, 8, 3)
        cols = count(lod, 9, 4)
        for i in range(steps_x + 1):
            t = i / steps_x
            x = seat_x - 0.26 + t * 0.52
            y = base_y - 0.055 + 0.035 * math.sin(math.pi * t)
            row = []
            for j in range(cols):
                s = j / (cols - 1) * 2 - 1
                row.append((x, y + 0.075 * abs(s) ** 2.4, seat_z + s * 0.255))
            rows.append(row)
        mesh.grid("Leather", rows)
        mesh.box("Interior", (seat_x, base_y - 0.115, seat_z),
                 (0.50, 0.07, 0.50))
        # Backrest grid leaning rearward, shoulder wings at the top.
        rows = []
        steps_y = count(lod, 10, 4)
        for i in range(steps_y + 1):
            t = i / steps_y
            y = base_y - 0.02 + t * (0.36 if car["id"] == "kaze-gt" else 0.44)
            x = seat_x - 0.27 - 0.20 * t
            width = 0.255 * (1.0 - 0.16 * t) + (0.035 if t > 0.78 else 0.0)
            row = []
            for j in range(cols):
                s = j / (cols - 1) * 2 - 1
                row.append((x - 0.085 * abs(s) ** 2.2 + 0.02 * (1 - abs(s)),
                            y, seat_z + s * width))
            rows.append(row)
        mesh.grid("Leather", rows)
        mesh.frustum("Leather", (seat_x - 0.46,
                                 base_y + (0.30 if car["id"] == "kaze-gt" else 0.355),
                                 seat_z),
                     (0.10, 0.11, 0.28), (0.08, 0.095, 0.24),
                     euler=(0.0, 0.0, 0.28))
        if detail >= 1:
            # Harness straps over the backrest and seat stitching lines.
            for strap in (-0.11, 0.11):
                points = []
                for i in range(steps_y + 1):
                    t = i / steps_y
                    points.append((seat_x - 0.245 - 0.20 * t,
                                   base_y + 0.02 + t * 0.40,
                                   seat_z + strap))
                mesh.ribbon("Fabric", points, (0.0, 0.0, 1.0), 0.055)
            for stitch in (-0.16, 0.0, 0.16):
                points = [(seat_x - 0.24 + 0.48 * i / 8,
                           base_y - 0.018 + 0.03 * math.sin(math.pi * i / 8),
                           seat_z + stitch) for i in range(9)]
                mesh.ribbon("Fabric", points, (0.0, 0.0, 1.0), 0.008)
        # Door card with armrest and speaker ring.
        card_z = side * (cabin_hw * 0.92)
        # Door card top stays at the beltline. The earlier card
        # rose 0.25 m into the side glass and read as a black slab
        # band across the greenhouse in studio side view.
        card_y = base_y - 0.16 if car["id"] == "kaze-gt" else base_y + 0.02
        card_h = 0.28 if car["id"] == "kaze-gt" else 0.42
        mesh.box("Interior", ((rear_x + front_x) / 2, card_y, card_z),
                 (front_x - rear_x - 0.05, card_h, 0.045))
        if detail >= 1:
            mesh.box("Leather", ((rear_x + front_x) / 2 - 0.05,
                                 base_y - 0.08 if car["id"] == "kaze-gt" else base_y + 0.10,
                                 card_z - side * 0.045),
                     (0.62, 0.055, 0.07))
            mesh.cylinder("Trim", (front_x - 0.42,
                                   base_y - 0.22 if car["id"] == "kaze-gt" else base_y - 0.06,
                                   card_z - side * 0.030),
                          (0, 0, side), 0.085, 0.020, count(lod, 20, 12),
                          cap_ends=False)
    if car["id"] == "sakura-rz" and detail >= 1:
        # Bolt-in roll bar behind the seats, drift car furniture.
        # The Kaze bar sits further back and inboard so it does
        # not read as a cage leg through the open quarter glass.
        bar_x = -0.92 if car["id"] == "kaze-gt" else rear_x + 0.16
        bar_z = 0.55 if car["id"] == "kaze-gt" else 0.62
        path = [(bar_x, base_y - 0.10, -bar_z),
                (bar_x, base_y + 0.34, -bar_z + 0.02),
                (bar_x - 0.03, roof_y - 0.14, -0.32),
                (bar_x - 0.03, roof_y - 0.125, 0.0),
                (bar_x - 0.03, roof_y - 0.14, 0.32),
                (bar_x, base_y + 0.34, bar_z - 0.02),
                (bar_x, base_y - 0.10, bar_z)]
        mesh.tube("Accent", path, 0.024, radial=count(lod, 10, 6))
    if car["deck"] in ("louver", "fin"):
        # Engine cover behind the cabin under the deck.
        mesh.frustum("Interior", (rear_x - 0.42, base_y + 0.06, 0.0),
                     (0.72, 0.34, cabin_hw * 1.55), (0.60, 0.22, cabin_hw * 1.35),
                     euler=(0.0, 0.0, 0.06))

    if car["id"] == "kaze-gt" and detail >= 1:
        # Hero interior density: headliner, rear bench, pedal box,
        # seat rails, dash stitching, vent slats, button field and
        # speaker grilles. These are the surfaces the cockpit camera
        # and the side glass actually show.
        # Headliner stays inside the roof panel footprint; the old
        # box reached past the windshield header and read as a black
        # slab floating over the glass in front view.
        mesh.box("Fabric", (-0.26, roof_y - 0.055, 0.0),
                 (1.08, 0.025, cabin_hw * 0.92))
        # Rear bench behind the front seats.
        bench_x = rear_x + 0.10
        rows = []
        steps_x = count(lod, 8, 3)
        cols = count(lod, 13, 5)
        for i in range(steps_x + 1):
            t = i / steps_x
            row = []
            for j in range(cols):
                u = j / (cols - 1) * 2 - 1
                row.append((bench_x - 0.16 + t * 0.34,
                            base_y - 0.04 + 0.03 * math.sin(math.pi * t)
                            + 0.05 * abs(u) ** 2.4,
                            u * cabin_hw * 0.78))
            rows.append(row)
        mesh.grid("Leather", rows)
        rows = []
        steps_y = count(lod, 9, 4)
        for i in range(steps_y + 1):
            t = i / steps_y
            row = []
            for j in range(cols):
                u = j / (cols - 1) * 2 - 1
                row.append((bench_x - 0.20 - 0.14 * t - 0.05 * abs(u) ** 2,
                            base_y - 0.02 + t * 0.40, u * cabin_hw * 0.76))
            rows.append(row)
        mesh.grid("Leather", rows)
        # Pedal box: three pedals on arms, dead pedal, footrest ribs.
        for i, dz in enumerate((-0.50, -0.40, -0.30)):
            mesh.box("Trim", (front_x - 0.16, base_y - 0.30, dz),
                     (0.025, 0.16, 0.065), euler=(0.0, 0.0, 0.45))
            mesh.box("Trim", (front_x - 0.22, base_y - 0.20, dz),
                     (0.16, 0.022, 0.030), euler=(0.0, 0.0, 0.45))
        mesh.box("Trim", (front_x - 0.18, base_y - 0.28, -0.60),
                 (0.03, 0.20, 0.09), euler=(0.0, 0.0, 0.45))
        # Seat rails and recliner discs.
        for side in (-1, 1):
            for dz in (-0.16, 0.16):
                mesh.box("Trim", (rear_x + 0.52, base_y - 0.175,
                                  side * 0.385 + dz), (0.62, 0.030, 0.045))
            mesh.cylinder("Trim", (rear_x + 0.28, base_y - 0.06, side * 0.63),
                          (0, 0, side), 0.055, 0.030, count(lod, 20, 10))
        # Dash stitching rows and vent slats.
        for row_y in (base_y + 0.255, base_y + 0.225):
            pts = [(dash_x - 0.10, row_y,
                    -cabin_hw * 0.80 + i * (cabin_hw * 1.60 / 15))
                   for i in range(16)]
            mesh.tube("Fabric", pts, 0.004, radial=4, cap_ends=False)
        vents = count(lod, 5, 3)
        for i in range(vents):
            z = (i / max(1, vents - 1) - 0.5) * cabin_hw * 1.45
            for k in range(3):
                mesh.box("Interior", (dash_x - 0.168, base_y + 0.232 + k * 0.013, z),
                         (0.012, 0.006, 0.145))
        # Centre stack button field and rotary knobs.
        for r in range(3):
            for c in range(6):
                mesh.box("Trim", (dash_x - 0.175, base_y + 0.06 - r * 0.035,
                                  -0.10 + c * 0.045), (0.014, 0.020, 0.032))
        for dz in (-0.16, 0.20):
            mesh.cylinder("Trim", (dash_x - 0.175, base_y - 0.06, dz),
                          (1, 0, 0), 0.028, 0.025, count(lod, 18, 9))
        # Speaker grille holes on the door cards.
        for side in (-1, 1):
            card_z = side * (cabin_hw * 0.92 - 0.058)
            holes = count(lod, 26, 10)
            for i in range(holes):
                a = 2 * math.pi * i / holes
                for rr in (0.035, 0.060):
                    mesh.disc("Trim",
                              (front_x - 0.42 + math.cos(a) * rr,
                               base_y - 0.22 + math.sin(a) * rr, card_z),
                              (0, 0, -side), 0.006, 6)
        # Rear view mirror on a stalk, sun visors.
        mesh.tube("Trim", [(front_x - 0.30, roof_y - 0.07, 0.0),
                           (front_x - 0.34, roof_y - 0.16, 0.0)],
                  0.012, radial=count(lod, 8, 4))
        mesh.box("Trim", (front_x - 0.35, roof_y - 0.20, 0.0),
                 (0.030, 0.085, 0.26))
        mesh.box("MirrorGlass", (front_x - 0.368, roof_y - 0.20, 0.0),
                 (0.008, 0.072, 0.24))
        for side in (-1, 1):
            mesh.box("Fabric", (front_x - 0.34, roof_y - 0.10, side * 0.34),
                     (0.20, 0.016, 0.34), euler=(0.0, 0.0, 0.18))
    # Steering column (static; the wheel itself is its own node).
    mesh.cylinder("Trim", (front_x - 0.42, base_y + 0.15,
                           -0.36 if car["id"] == "kaze-gt" else -0.385),
                  (1.0, -0.28, 0.0), 0.028, 0.30, count(lod, 12, 8))
    return mesh



def ellipsoid(mesh, material, centre, radii, lon, lat):
    rows = []
    for i in range(lat + 1):
        phi = math.pi * i / lat
        row = []
        for j in range(lon):
            theta = 2 * math.pi * j / lon
            row.append((centre[0] + radii[0] * math.sin(phi) * math.cos(theta),
                        centre[1] + radii[1] * math.cos(phi),
                        centre[2] + radii[2] * math.sin(phi) * math.sin(theta)))
        rows.append(row)
    mesh.grid(material, rows, wrap=True)


def build_driver(car, lod):
    """Seated driver in the left seat; head is its own node so the
    runtime can turn it toward the drift exit. Original figure, suit
    and helmet, no likeness."""
    mesh = Mesh("Driver")
    head = Mesh("DriverHead")
    detail = lod["detail"]
    seat_z = -0.36
    radial = 20 if detail >= 2 else 14 if detail == 1 else 8
    # Torso: lofted rings from hips to shoulders, leaning back.
    rings = [( -0.44, 0.86, 0.175, 0.130), (-0.52, 0.96, 0.195, 0.140),
             (-0.60, 1.05, 0.205, 0.135), (-0.66, 1.12, 0.190, 0.120),
             (-0.69, 1.17, 0.145, 0.100)]
    rows = []
    steps = 36 if detail >= 2 else 24 if detail == 1 else 10
    for cx, cy, rz, rx in rings:
        row = []
        for j in range(steps):
            t = 2 * math.pi * j / steps
            row.append((cx + math.cos(t) * rx, cy + math.sin(t) * 0.035,
                        seat_z + math.sin(t) * rz))
        rows.append(row)
    mesh.grid("DriverSuit", rows, wrap=True)
    mesh.cap("DriverSuit", rows[0], flip=True)
    mesh.cap("DriverSuit", rows[-1], flip=False)
    # Harness straps over the chest.
    if detail >= 1:
        for dz in (-0.085, 0.085):
            pts = [(-0.34, 0.92, seat_z + dz), (-0.44, 1.02, seat_z + dz),
                   (-0.54, 1.11, seat_z + dz), (-0.62, 1.17, seat_z + dz)]
            mesh.tube("Accent", pts, 0.026, radial=10 if detail >= 2 else 7)
        mesh.box("Trim", (-0.36, 0.94, seat_z), (0.05, 0.07, 0.09))
    # Arms to the wheel rim, legs to the pedal box.
    for side in (-1, 1):
        shoulder = (-0.65, 1.11, seat_z + side * 0.18)
        elbow = (-0.32, 0.97, seat_z + side * 0.23)
        hand = (0.08, 1.04, seat_z + side * 0.150)
        mesh.tube("DriverSuit", [shoulder, elbow, hand], 0.052, radial=radial)
        ellipsoid(mesh, "DriverSuit", hand, (0.055, 0.045, 0.050),
                  16 if detail >= 2 else 10, 12 if detail >= 2 else 8)
        hip = (-0.44, 0.87, seat_z + side * 0.11)
        knee = (-0.02, 0.82, seat_z + side * 0.13)
        ankle = (0.22, 0.58, seat_z + side * 0.10)
        mesh.tube("DriverSuit", [hip, knee], 0.072, radial=radial)
        mesh.tube("DriverSuit", [knee, ankle], 0.055, radial=radial)
        mesh.box("Trim", (0.28, 0.54, seat_z + side * 0.10),
                 (0.20, 0.055, 0.085), euler=(0.0, 0.0, -0.35))
    # Helmet with visor band and chin bar; pivot at the neck.
    ellipsoid(head, "Trim", (0.0, 0.075, 0.0), (0.108, 0.105, 0.100),
              40 if detail >= 2 else 24 if detail == 1 else 14,
              28 if detail >= 2 else 18 if detail == 1 else 10)
    ellipsoid(head, "Accent", (0.040, 0.085, 0.0), (0.080, 0.048, 0.093),
              32 if detail >= 2 else 20 if detail == 1 else 12,
              20 if detail >= 2 else 14 if detail == 1 else 8)
    head.box("Trim", (0.085, 0.015, 0.0), (0.075, 0.055, 0.13))
    if detail >= 1:
        head.box("DriverSuit", (-0.02, -0.035, 0.0), (0.16, 0.05, 0.17))
    return mesh, head


def build_steering(car, lod):
    mesh = Mesh("SteeringWheel")
    mesh.torus_x("Leather", (0.0, 0.0, 0.0), 0.185, 0.021,
                 64 if lod["detail"] >= 2 else 40 if lod["detail"] == 1 else 24,
                 14 if lod["detail"] >= 2 else 10 if lod["detail"] == 1 else 7)
    # Three spokes and hub; spin axis is local X.
    for angle in (math.pi / 2, math.pi / 2 + 2.25, math.pi / 2 - 2.25):
        cy = math.cos(angle) * 0.095
        cz = math.sin(angle) * 0.095
        mesh.box("Trim", (0.0, cy, cz), (0.028, 0.045, 0.19),
                 euler=(angle - math.pi / 2, 0.0, 0.0))
    mesh.cylinder("Interior", (0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
                  0.055, 0.055, count(lod, 20, 10))
    mesh.cylinder("Accent", (-0.030, 0.0, 0.0), (1.0, 0.0, 0.0),
                  0.020, 0.012, 12)
    if lod["detail"] >= 1:
        for side in (-1, 1):
            mesh.box("Trim", (0.035, 0.055, side * 0.145),
                     (0.014, 0.085, 0.040), euler=(side * 0.35, 0.0, 0.0))
    return mesh


def airfoil_points(chord, thickness, steps=7):
    """Closed airfoil section in XY, nose at +X, returned nose-first."""
    points = []
    for i in range(steps + 1):
        t = i / steps
        x = chord * (0.5 - t)
        y = thickness * math.sin(math.pi * t ** 0.8) * (1.0 - 0.35 * t)
        points.append((x, y))
    for i in range(steps - 1, 0, -1):
        t = i / steps
        x = chord * (0.5 - t)
        y = -thickness * 0.45 * math.sin(math.pi * t)
        points.append((x, y))
    return points


def wing_element(mesh, material, centre, chord, thickness, span, lod,
                 pitch=0.16, sweep=0.10, dihedral=0.05):
    """Airfoil wing swept along Z with span stations."""
    section = airfoil_points(chord, thickness, steps=count(lod, 8, 3))
    stations = count(lod, 9, 4)
    rows = []
    for i in range(stations):
        s = i / (stations - 1) * 2 - 1
        taper = 1.0 - 0.16 * abs(s)
        row = []
        for x, y in section:
            px, py = rotate((x * taper, y * taper, 0.0), (0.0, 0.0, pitch))[:2]
            row.append((centre[0] + px - sweep * abs(s),
                        centre[1] + py + dihedral * abs(s),
                        centre[2] + s * span / 2))
        rows.append(row)
    mesh.grid(material, rows, wrap=True)
    mesh.cap(material, rows[0], flip=True)
    mesh.cap(material, rows[-1], flip=False)


def build_carbon(car, lod):
    mesh = Mesh("Carbon_Aero")
    length, half_w = car["length"], car["width"] / 2
    detail = lod["detail"]
    nose_x = length / 2
    # Front splitter: shaped plate with a curved leading edge and fences.
    rows = []
    cols = count(lod, 13, 7)
    for i in range(3):
        t = i / 2
        row = []
        for j in range(cols):
            s = j / (cols - 1) * 2 - 1
            lead = nose_x + (0.028 if car["id"] == "kaze-gt" else -0.015) - 0.12 * abs(s) ** 1.6
            x = lerp(nose_x - 0.46, lead, t)
            row.append((x, car["ride"] + 0.012 + 0.010 * t,
                        s * half_w * (0.88 if car["id"] == "kaze-gt" else car["splitter"]) * (0.92 + 0.08 * t)))
        rows.append(row)
    mesh.grid("Carbon", rows)
    mesh.box("Carbon", (nose_x - 0.24, car["ride"] + 0.004, 0.0),
             (0.44, 0.018, car["width"] * car["splitter"] * 0.94))
    if detail >= 1:
        for side in (-1, 1):
            mesh.box("Carbon", (nose_x - 0.26, car["ride"] + 0.075,
                                side * half_w * car["splitter"] * 0.97),
                     (0.40, 0.11, 0.014), euler=(0.0, side * 0.06, 0.0))
            # Splitter support rods to the bumper.
            for dz in (0.30, 0.62):
                mesh.tube("Trim",
                          [(nose_x - 0.06, car["ride"] + 0.025, side * dz),
                           (nose_x - 0.16, 0.34, side * dz * 0.96)],
                          0.008, radial=6)
            # Brake cooling duct mouth in the bumper corner.
            mesh.frustum("Trim", (nose_x - 0.20, 0.30, side * half_w * 0.80),
                         (0.20, 0.17, 0.24), (0.16, 0.13, 0.19),
                         euler=(0.0, side * 0.30, 0.0))
    # Front intake cavity and grille treatment per car.
    kaze = car["id"] == "kaze-gt"
    intake_y = 0.375 if kaze else 0.34 if car["id"] != "sakura-rz" else 0.30
    intake_w = car["width"] * (0.40 if kaze else
                               0.56 if car["grille"] != "oval" else 0.46)
    # Kaze intake cavity sits recessed behind the bumper shell
    # opening, its face about 60 mm behind the bumper crown, so the
    # mouth reads as a cutout with depth, not a black rectangle
    # stuck on a red wall.
    mesh.box("Carbon", (nose_x - (0.075 if kaze else 0.035), intake_y, 0.0),
             (0.10 if kaze else 0.08, 0.21 if kaze else 0.23, intake_w))
    if kaze:
        # Slim upper grille slot between the lamps at y 0.64 m,
        # separated from the intake by the painted bumper band.
        mesh.box("Carbon", (nose_x - 0.045, 0.640, 0.0), (0.09, 0.075, 0.60))
        for dy in (-0.020, 0.0, 0.020):
            mesh.box("Rim", (nose_x + 0.002, 0.640 + dy, 0.0),
                     (0.014, 0.009, 0.56))
        # Corner brake ducts recessed in the bumper cheeks, with a
        # paint lip above each mouth.
        for side in (-1, 1):
            mesh.frustum("Trim", (nose_x - 0.10, 0.335, side * 0.63),
                         (0.18, 0.13, 0.20), (0.13, 0.10, 0.15),
                         euler=(0.0, side * 0.30, 0.0))
            mesh.box("Carbon", (nose_x - 0.018, 0.335, side * 0.63),
                     (0.05, 0.095, 0.15), euler=(0.0, side * 0.30, 0.0))
    if car["grille"] == "oval":
        # Generic oval intake ring with vertical slats, original trim.
        ring = []
        steps = count(lod, 36, 12)
        for i in range(steps + 1):
            t = 2 * math.pi * i / steps
            ring.append((nose_x + 0.002, intake_y + math.sin(t) * 0.155,
                         math.cos(t) * intake_w / 2))
        mesh.tube("Accent", ring, 0.020, radial=count(lod, 8, 4),
                  cap_ends=False)
        slats = count(lod, 13, 7)
        for i in range(slats):
            s = i / max(1, slats - 1) * 2 - 1
            h = 0.27 * math.sqrt(max(0.05, 1 - s * s))
            mesh.box("Carbon", (nose_x - 0.008, intake_y, s * intake_w * 0.44),
                     (0.018, h, 0.016))
    elif car["grille"] == "trapezoid":
        # Wide lower mouth, narrower at the top, drawn as an original
        # trapezoid frame over a dark mesh of thin horizontal and
        # vertical strands. The old vertical Accent barcode read as
        # a graphic panel, not an intake.
        frame = [(-0.115, -0.50), (0.115, -0.44), (0.115, 0.44),
                 (-0.115, 0.50), (-0.115, -0.50)]
        face_x = nose_x - 0.008 if kaze else nose_x + 0.002
        pts = [(face_x, intake_y + dy, zf * intake_w)
               for dy, zf in frame]
        mesh.tube("Trim", pts, 0.020, radial=count(lod, 8, 4),
                  cap_ends=False)
        rows_mesh = count(lod, 7, 4)
        for i in range(rows_mesh):
            y = intake_y - 0.092 + 0.184 * i / max(1, rows_mesh - 1)
            w = intake_w * (0.96 - 0.14 * i / max(1, rows_mesh - 1))
            mesh.box("Rim", (face_x - 0.008, y, 0.0), (0.014, 0.010, w))
        cols_mesh = count(lod, 17, 9)
        for i in range(cols_mesh):
            s = i / max(1, cols_mesh - 1) * 2 - 1
            mesh.box("Rim", (face_x - 0.012, intake_y, s * intake_w * 0.46),
                     (0.012, 0.20, 0.009))
    elif car["grille"] == "hex":
        # Angular intake frame, original wedge language.
        frame = [(-0.135, -0.88), (0.135, -0.88), (0.185, -0.38),
                 (0.185, 0.38), (0.135, 0.88), (-0.135, 0.88),
                 (-0.185, 0.38), (-0.185, -0.38)]
        # frame points are (y offset, z fraction) pairs around the mouth
        pts = [(nose_x + 0.000, intake_y + dy, zf * intake_w / 2)
               for dy, zf in frame]
        pts.append(pts[0])
        mesh.tube("Carbon", pts, 0.022, radial=count(lod, 8, 4),
                  cap_ends=False)
        slats = count(lod, 15, 8)
        for i in range(slats):
            s = i / max(1, slats - 1) * 2 - 1
            mesh.box("Accent", (nose_x - 0.012, intake_y,
                              s * intake_w * 0.40),
                     (0.016, 0.20, 0.014), euler=(0.0, 0.0, 0.0))
    else:
        slats = count(lod, 21, 11)
        for i in range(slats):
            s = i / max(1, slats - 1) * 2 - 1
            mesh.box("Accent", (nose_x - 0.002, intake_y,
                              s * intake_w * 0.47),
                     (0.018, 0.235, 0.015))
        for dy in (-0.075, 0.0, 0.075):
            mesh.box("Carbon", (nose_x + 0.006, intake_y + dy, 0.0),
                     (0.016, 0.018, intake_w * 0.96))
    if detail >= 1 and not kaze:
        # Canards: small airfoil elements at the bumper corners.
        # The blueprint class car has none; they read as spikes.
        for side in (-1, 1):
            wing_element(mesh, "Carbon",
                         (nose_x - 0.30, 0.50, side * half_w * 0.84),
                         0.30, 0.020, 0.16, lod, pitch=0.30, sweep=0.05,
                         dihedral=0.02)
    # Side skirts with a lower blade and end fin.
    for side in (-1, 1):
        skirt_len = car["wheelbase"] - car["wheel_r"] * 1.75
        mesh.box("Carbon", (0.0, car["ride"] + 0.040, side * (half_w - 0.050)),
                 (skirt_len, 0.075, 0.085))
        mesh.box("Carbon", (0.0, car["ride"] + 0.008, side * (half_w - 0.055)),
                 (skirt_len * 0.96, 0.016, 0.13))
        if detail >= 1:
            mesh.box("Carbon", (-skirt_len / 2 - 0.03, car["ride"] + 0.075,
                                side * (half_w - 0.045)),
                     (0.16, 0.13, 0.016), euler=(0.0, 0.0, -0.25))
    # Side intake treatment, distinct per car.
    rear_x = car["cabin"][0]
    for side in (-1, 1):
        z = side * (half_w - 0.016)
        if car["intake"] == "scoop":
            mesh.frustum("Trim", (rear_x - 0.30, 0.58, z),
                         (0.72, 0.24, 0.055), (0.58, 0.18, 0.045),
                         euler=(0.0, 0.0, 0.08))
            mesh.box("Carbon", (rear_x - 0.30, 0.58, z + side * 0.012),
                     (0.70, 0.035, 0.030), euler=(0.0, 0.0, 0.08))
            mesh.box("Carbon", (rear_x - 0.66, 0.58, z), (0.06, 0.42, 0.07))
            if detail >= 1:
                slats = count(lod, 7, 4)
                for i in range(slats):
                    x = rear_x - 0.58 + i * 0.095
                    mesh.box("Trim", (x, 0.58, z + side * 0.020),
                             (0.018, 0.22, 0.016), euler=(0.0, 0.0, 0.08))
        elif car["intake"] == "scallop":
            # Sweeping arc trim over a recessed scallop, generic arc.
            mesh.box("Trim", (rear_x - 0.12, 0.52, z), (0.94, 0.15, 0.040),
                     euler=(0.0, 0.0, -0.06))
            arc = []
            steps = count(lod, 22, 10)
            for i in range(steps + 1):
                t = i / steps
                angle = math.pi * (0.08 + 0.84 * t)
                arc.append((rear_x - 0.12 + math.cos(angle) * 0.52,
                            0.52 + math.sin(angle) * 0.30,
                            z + side * 0.018))
            mesh.tube("Accent", arc, 0.020, radial=count(lod, 8, 4))
            if detail >= 1:
                slats = count(lod, 9, 5)
                for i in range(slats):
                    x = rear_x - 0.50 + i * 0.095
                    mesh.box("Carbon", (x, 0.52, z + side * 0.014),
                             (0.020, 0.15, 0.018), euler=(0.0, 0.0, -0.06))
        elif car["intake"] == "front_vent":
            # Extraction slot behind the front wheel, recessed
            # flush with the flank. The old vent centre sat at
            # z 0.894 m where the flank surface is about 0.84 m, so
            # it floated 55 mm proud as a black slit sticker. The
            # cavity face is now flush, louvers sit inside it and a
            # paint lip caps the top edge.
            mesh.frustum("Trim", (0.70, 0.58, side * 0.805),
                         (0.20, 0.11, 0.050), (0.17, 0.085, 0.040),
                         euler=(0.0, 0.0, 0.10))
            mesh.box("Paint", (0.70, 0.645, side * 0.828),
                     (0.22, 0.018, 0.030), euler=(0.0, 0.0, 0.10))
            if detail >= 1:
                for i in range(3):
                    mesh.box("Carbon",
                             (0.645 + i * 0.055, 0.58, side * 0.824),
                             (0.016, 0.085, 0.014),
                             euler=(0.0, side * 0.35, 0.10))
        else:  # sculpt: long character blade with vent slats behind door
            mesh.box("Trim", (-0.28, 0.52, z), (1.02, 0.045, 0.030),
                     euler=(0.0, 0.0, 0.06))
            mesh.box("Carbon", (-0.28, 0.565, z + side * 0.008),
                     (0.96, 0.020, 0.026), euler=(0.0, 0.0, 0.06))
            if detail >= 1:
                slats = count(lod, 6, 4)
                for i in range(slats):
                    mesh.box("Trim", (-0.68 + i * 0.075, 0.44,
                                      z + side * 0.010),
                             (0.020, 0.13, 0.016), euler=(0.0, 0.0, 0.35))
    if detail >= 1:
        # Hood vents: recessed panel plus slats, both sides of the crown.
        hood_y = car["stations"][6][2]
        for side in (-1, 1):
            vx = car["wheelbase"] / 2 + (0.28 if kaze else 0.18)
            vz = side * half_w * (0.40 if kaze else 0.42)
            vy = hood_y + (-0.040 if kaze else 0.004)
            if kaze:
                # Recessed extraction vent: dark cavity sunk below
                # the hood skin, paint lip frame, three angled
                # louvers inside. The old slat row sat on the surface
                # and read as a black comb sticker in top view.
                mesh.box("Trim", (vx, vy - 0.012, vz), (0.24, 0.030, 0.14),
                         euler=(0.0, 0.0, -0.05))
                for dz in (-0.068, 0.068):
                    mesh.box("Paint", (vx, vy + 0.004, vz + dz),
                             (0.25, 0.012, 0.016), euler=(0.0, 0.0, -0.05))
                for dx in (-0.118, 0.118):
                    mesh.box("Paint", (vx + dx, vy + 0.004, vz),
                             (0.016, 0.012, 0.14), euler=(0.0, 0.0, -0.05))
                for i in range(3):
                    mesh.box("Carbon", (vx - 0.07 + i * 0.07, vy - 0.002, vz),
                             (0.045, 0.008, 0.12), euler=(0.0, 0.0, 0.55))
                continue
            mesh.box("Trim", (vx, vy, vz), (0.42, 0.018, 0.24),
                     euler=(0.0, 0.0, -0.05))
            slats = count(lod, 6, 4)
            for i in range(slats):
                mesh.box("Carbon",
                         (vx - 0.18 + i * 0.072, vy + 0.010, vz),
                         (0.018, 0.012, 0.21), euler=(0.0, 0.0, 0.42))
        # Front fender top louvers (not on the Kaze: its hood vents
        # and fender crown already carry that register, and the
        # louver boxes spiked through the peak).
        for side in (() if kaze else (-1, 1)):
            for i in range(count(lod, 4, 3)):
                mesh.box("Trim",
                         (car["wheelbase"] / 2 - 0.05 + i * 0.085,
                          car["stations"][6][3] + 0.055,
                          side * half_w * 0.80),
                         (0.035, 0.014, 0.20), euler=(0.0, 0.0, 0.35))
    # Rear deck treatment.
    deck_y = car["stations"][0][2]
    if car["deck"] == "louver" and detail >= 1:
        slats = count(lod, 10, 6)
        for i in range(slats):
            x = rear_x - 0.18 - i * 0.105
            mesh.box("Carbon", (x, deck_y + 0.035 - i * 0.004, 0.0),
                     (0.055, 0.016, car["width"] * 0.58),
                     euler=(0.0, 0.0, 0.50))
        mesh.box("Trim", (rear_x - 0.62, deck_y - 0.01, 0.0),
                 (1.05, 0.03, car["width"] * 0.62), euler=(0.0, 0.0, 0.04))
    if kaze:
        # Stepped diffuser channel grown from the underbody, 0.19.2.
        # The old part was a flat black rectangle pasted on the
        # bumper with nail thin fins below it and the outer exhaust
        # tips outside its edge. The channel now starts under the
        # rear axle, rises in four steps to the valance, and the
        # quad tips sit inside framed cutouts between fin and wall.
        cols = 21 if detail >= 2 else 15 if detail == 1 else 7
        steps = [(-1.70, 0.080, 0.50), (-1.92, 0.095, 0.515),
                 (-2.08, 0.125, 0.525), (-2.20, 0.175, 0.525),
                 (-2.285, 0.235, 0.515)]
        rows = []
        for x, y, half in steps:
            row = []
            for j in range(cols):
                s = j / (cols - 1) * 2 - 1
                row.append((x - 0.018 * s * s, y + 0.010 * s * s,
                            s * half))
            rows.append(row)
        mesh.grid("Carbon", rows)
        # Channel side walls close the diffuser into the valance.
        wall = [(-2.285, 0.235), (-2.20, 0.175), (-2.08, 0.125),
                (-1.92, 0.095), (-1.70, 0.080), (-1.70, 0.055),
                (-2.24, 0.080), (-2.30, 0.185)]
        for side in (-1, 1):
            z = side * 0.525
            mesh.extrude_z("Carbon", wall, z - 0.010, z + 0.010)
        # Four proportional fins. They stop inboard of the exhaust
        # cutouts, so no fin spears through a tip.
        fin = [(-2.275, 0.210), (-2.22, 0.155), (-2.08, 0.120),
               (-1.88, 0.105), (-1.76, 0.100), (-1.76, 0.095),
               (-2.24, 0.095), (-2.295, 0.150)]
        for z in (-0.26, -0.09, 0.09, 0.26):
            mesh.extrude_z("Carbon", fin, z - 0.009, z + 0.009)
        # Framed exhaust cutouts, symmetric around each tip pair.
        for side in (-1, 1):
            cz = side * car["exhaust"][2]
            # No rectangular frame: the valance itself is the
            # cutout surround and the tips protrude through it.
        # Flat underbody runs into the diffuser throat, no gap.
        mesh.box("Trim", (-0.28, car["ride"] - 0.028, 0.0),
                 (car["wheelbase"] + 1.05, 0.025, car["width"] * 0.78))
    else:
        # Rear diffuser: curved panel, strakes, exhaust surround.
        rows = []
        cols = count(lod, 13, 7)
        for i in range(4):
            t = i / 3
            row = []
            for j in range(cols):
                s = j / (cols - 1) * 2 - 1
                row.append((-length / 2 + 0.36 - 0.30 * t,
                            0.10 + 0.20 * t + 0.015 * s * s,
                            s * car["width"] * 0.39))
            rows.append(row)
        mesh.grid("Carbon", rows)
        if detail >= 1:
            fins = car["diffuser"]
            for i in range(fins):
                z = (i / (fins - 1) - 0.5) * car["width"] * 0.66
                profile = [(-length / 2 + 0.04, 0.045),
                           (-length / 2 + 0.38, 0.10),
                           (-length / 2 + 0.40, 0.30),
                           (-length / 2 + 0.10, 0.34),
                           (-length / 2 + 0.02, 0.22)]
                mesh.extrude_z("Carbon", profile, z - 0.008, z + 0.008)
        mesh.box("Trim", (-length / 2 + 0.015, car["exhaust"][1], 0.0),
                 (0.05, 0.20, car["width"] * 0.44))
        # Underbody flat panel between the axles.
        mesh.box("Trim", (0.0, car["ride"] - 0.025, 0.0),
                 (car["wheelbase"] + 0.55, 0.025, car["width"] * 0.78))
    # Wing treatment.
    if car["wing"] == "gt_pedestal":
        # Pedestal GT wing over the short deck: airfoil blade at
        # 1.04 m (below the 1.36 m roof) on two outboard pedestals
        # that stay visible in profile, with low endplates. The
        # old tall endplate at the blade tip hid the inboard
        # pedestals in side view, so the blade read as a detached
        # black blob floating over the deck.
        wing_y = deck_y + 0.100
        # Airfoil blade with real chord and thickness, not a slab.
        wing_element(mesh, "Trim", (-length / 2 + 0.30, wing_y, 0.0),
                     0.34, 0.044, car["width"] * 0.82, lod,
                     pitch=0.14, sweep=0.03, dihedral=0.01)
        for side in (-1, 1):
            # Pedestals run from below the deck surface (so they
            # intersect the curved deck and seat, not hover over
            # it) up to the blade underside.
            pedestal = [(-length / 2 + 0.13, deck_y - 0.090),
                        (-length / 2 + 0.49, deck_y - 0.090),
                        (-length / 2 + 0.43, wing_y - 0.015),
                        (-length / 2 + 0.21, wing_y - 0.008)]
            z = side * 0.64
            mesh.extrude_z("Trim", pedestal, z - 0.030, z + 0.030)
            mesh.box("Trim",
                     (-length / 2 + 0.31, deck_y - 0.040, z),
                     (0.40, 0.024, 0.130))
            plate = [(-length / 2 + 0.11, wing_y - 0.018),
                     (-length / 2 + 0.45, wing_y - 0.028),
                     (-length / 2 + 0.49, wing_y + 0.010),
                     (-length / 2 + 0.43, wing_y + 0.042),
                     (-length / 2 + 0.17, wing_y + 0.048),
                     (-length / 2 + 0.10, wing_y + 0.020)]
            z = side * half_w * 0.82
            mesh.extrude_z("Trim", plate, z - 0.009, z + 0.009)
    elif car["wing"] in ("blade", "hyper"):
        wing_y = deck_y + (0.30 if car["wing"] == "hyper" else 0.25)
        wing_element(mesh, "Trim", (-length / 2 + 0.30, wing_y, 0.0),
                     0.42, 0.045, car["width"] * 0.88, lod,
                     pitch=0.20, sweep=0.07, dihedral=0.035)
        for side in (-1, 1):
            # Swan-neck style mounts and shaped endplates.
            mesh.tube("Carbon",
                      [(-length / 2 + 0.52, deck_y + 0.02, side * half_w * 0.40),
                       (-length / 2 + 0.44, (deck_y + wing_y) / 2,
                        side * half_w * 0.40),
                       (-length / 2 + 0.34, wing_y + 0.015, side * half_w * 0.40)],
                      0.026, radial=count(lod, 8, 5))
            plate = [(-length / 2 + 0.06, wing_y - 0.10),
                     (-length / 2 + 0.52, wing_y - 0.07),
                     (-length / 2 + 0.56, wing_y + 0.075),
                     (-length / 2 + 0.14, wing_y + 0.10)]
            z = side * half_w * 0.88
            mesh.extrude_z("Trim", plate, z - 0.009, z + 0.009)
        if car["wing"] == "hyper":
            fin = [(-length / 2 + 0.18, deck_y + 0.01),
                   (-length / 2 + 1.05, deck_y + 0.05),
                   (-length / 2 + 0.92, deck_y + 0.20),
                   (-length / 2 + 0.30, deck_y + 0.24)]
            mesh.extrude_z("Carbon", fin, -0.011, 0.011)
    elif car["wing"] == "ducktail_tall":
        wing_element(mesh, "Carbon", (-length / 2 + 0.20, deck_y + 0.115, 0.0),
                     0.34, 0.050, car["width"] * 0.84, lod,
                     pitch=0.42, sweep=0.04, dihedral=0.02)
        for side in (-1, 1):
            mesh.box("Carbon", (-length / 2 + 0.24, deck_y + 0.045,
                                side * half_w * 0.55),
                     (0.20, 0.10, 0.030), euler=(0.0, 0.0, -0.30))
        # Roof trailing-edge spoiler lip.
        roof_y = car["cabin"][2]
        wing_element(mesh, "Carbon", (rear_x + 0.16, roof_y - 0.038, 0.0),
                     0.22, 0.028, car["width"] * 0.58, lod,
                     pitch=0.30, sweep=0.03, dihedral=0.015)
    else:  # ducktail
        wing_element(mesh, "Carbon", (-length / 2 + 0.22, deck_y + 0.070, 0.0),
                     0.34, 0.045, car["width"] * 0.86, lod,
                     pitch=0.34, sweep=0.04, dihedral=0.02)
    # Dark wheel-well tubs behind the tyres.
    for axle_x in (car["wheelbase"] / 2, -car["wheelbase"] / 2):
        for side in (-1, 1):
            z_in = side * (car["track"] / 2 - car["wheel_w"] / 2 - 0.03)
            mesh.disc("Trim", (axle_x, car["wheel_r"] + 0.025, z_in),
                      (0.0, 0.0, side), car["wheel_r"] + 0.025,
                      lod["arch_seg"])
            if detail >= 1:
                mesh.lathe_z("Trim",
                             [(car["wheel_r"] + 0.025, z_in),
                              (car["wheel_r"] + 0.025,
                               side * (half_w - 0.02))],
                             lod["arch_seg"],
                             centre=(axle_x, car["wheel_r"] + 0.025, 0.0))
    return mesh


def build_lights(car, lod):
    length, half_w = car["length"], car["width"] / 2
    detail = lod["detail"]
    if car["id"] == "kaze-gt":
        # Lamp placement from the class ratios: headlamps sit high
        # and wide on the fender crowns (centre y 0.79 m, outer edge
        # near z 0.82 m), tail lamps are two round units per side
        # high on the blunt tail (y 0.84 m, z 0.40 and 0.63 m).
        # Original housings and internals, no copied lamp graphic.
        drl = Mesh("Headlight_DRL")
        for side in (-1, 1):
            # Housing band 0.65 to 0.80 m tall, centre 0.725 m,
            # wrapping the corner into the fender. The old lamp was
            # a 0.12 m flat wedge on top of the fender with two
            # white dots, above the bumper wall.
            drl.frustum("Trim", (length / 2 - 0.22, 0.710, side * 0.57),
                        (0.38, 0.140, 0.44), (0.32, 0.122, 0.40),
                        euler=(0.0, side * -0.22, 0.04))
            # Dark reflector back panel recessed in the housing; the
            # projector barrels sit ahead of it. No opaque lens slab:
            # a full lens face read as a white rectangle in studio.
            drl.box("Trim", (length / 2 - 0.075, 0.710, side * 0.57),
                    (0.020, 0.125, 0.38), euler=(0.0, side * -0.22, 0.04))
            # DRL blade along the top edge of the housing.
            segments = count(lod, 6, 3)
            for i in range(segments):
                t = i / max(1, segments - 1)
                drl.box("DRL",
                        (length / 2 - 0.06 - 0.14 * t,
                         0.770 + 0.008 * t,
                         side * (0.40 + 0.34 * t)),
                        (0.13, 0.020, 0.070),
                        euler=(0.0, side * -0.22, 0.04))
            # Twin projector barrels with reflector bowls and domed
            # lenses, large enough to read at garage distance.
            for j, (dz, radius) in enumerate(((0.47, 0.047), (0.65, 0.041))):
                x = length / 2 - 0.065 - j * 0.035
                drl.cylinder("Trim", (x, 0.705, side * dz),
                             (1.0, 0.0, side * 0.16), radius, 0.085,
                             count(lod, 24, 10), radius_end=radius * 0.92)
                drl.cylinder("HeadLens", (x + 0.045, 0.705,
                                          side * (dz + 0.010)),
                             (1.0, 0.0, side * 0.16), radius * 0.78, 0.018,
                             count(lod, 24, 10))
                drl.cylinder("DRL", (x + 0.052, 0.705,
                                     side * (dz + 0.012)),
                             (1.0, 0.0, side * 0.16), radius * 0.42, 0.010,
                             count(lod, 18, 8))
            drl.box("AmberLens", (length / 2 - 0.34, 0.705, side * 0.80),
                    (0.20, 0.040, 0.055), euler=(0.0, side * -0.22, 0.04))
        tails = []
        for side, name in ((-1, "Taillight_L"), (1, "Taillight_R")):
            mesh = Mesh(name)
            # Painted lamp panel with a dark housing recess behind
            # each round unit, so the lamps have depth instead of
            # reading as stickers on the bumper slab.
            for dz, radius in ((0.38, 0.068), (0.60, 0.084)):
                seg = 40 if detail >= 2 else 28 if detail == 1 else 8
                # Bezel barrel sunk into the housing.
                mesh.cylinder("Trim", (-length / 2 - 0.018, 0.82,
                                       side * dz),
                              (1.0, 0.0, 0.0), radius + 0.010, 0.045, seg)
                # Reflector bowl behind the lens.
                mesh.lathe_x("Trim",
                             [(0.018, radius * 0.30),
                              (-0.004, radius * 0.72),
                              (-0.020, radius * 0.94)],
                             seg, centre=(-length / 2 - 0.012, 0.82,
                                          side * dz))
                # Domed lens proud of the bezel.
                mesh.lathe_x("Taillight",
                             [(-0.058, radius * 0.10),
                              (-0.052, radius * 0.48),
                              (-0.038, radius * 0.84),
                              (-0.018, radius),
                              (0.006, radius * 0.96)],
                             seg, centre=(-length / 2 + 0.010, 0.82,
                                          side * dz))
                # Inner reflector ring and bulb, visible through
                # the lens register at chase distance.
                mesh.torus_x("Taillight",
                             (-length / 2 - 0.032, 0.82, side * dz),
                             radius * 0.52, 0.009,
                             32 if detail >= 2 else 22 if detail == 1 else 10, 8 if detail >= 2 else 6 if detail == 1 else 5)
                mesh.lathe_x("Taillight",
                             [(-0.030, radius * 0.30),
                              (-0.052, radius * 0.22),
                              (-0.064, radius * 0.06)],
                             20 if detail >= 2 else 14 if detail == 1 else 10,
                             centre=(-length / 2 + 0.018, 0.82, side * dz))
            tails.append(mesh)
        reverse = Mesh("Reverse_Light")
        # Plate recess: dark floor, frame lip, plate near flush.
        # The plate face UV is authored in the writer so the text
        # reads correctly from behind the car.
        reverse.box("Plate", (-length / 2 - 0.030, 0.445, 0.0),
                    (0.040, 0.175, 0.565))
        reverse.box("Plate", (-length / 2 - 0.054, 0.440, 0.0),
                    (0.016, 0.125, 0.48))
        for dy in (-0.082, 0.082):
            reverse.box("Trim", (-length / 2 - 0.056, 0.445 + dy, 0.0),
                        (0.020, 0.012, 0.565))
        for dz in (-0.276, 0.276):
            reverse.box("Trim", (-length / 2 - 0.056, 0.445, dz),
                        (0.020, 0.175, 0.012))
        reverse.box("ReverseLens", (-length / 2 - 0.035, 0.555, 0.0),
                    (0.030, 0.030, 0.32))
        if detail >= 1:
            for dy in (-0.042, 0.042):
                for dz in (-0.19, 0.19):
                    reverse.cylinder("Trim",
                                     (-length / 2 - 0.066, 0.440 + dy, dz),
                                     (1.0, 0.0, 0.0), 0.008, 0.010, 10)
        return drl, tails, reverse
    drl = Mesh("Headlight_DRL")
    nose_y = car["stations"][-1][2]
    for side in (-1, 1):
        # Recessed housing, swept DRL segments, projector barrels.
        drl.frustum("Trim", (length / 2 - 0.26, nose_y + 0.055,
                             side * half_w * 0.62),
                    (0.38, 0.13, half_w * 0.66), (0.32, 0.10, half_w * 0.58),
                    euler=(0.0, side * -0.30, 0.10))
        segments = count(lod, 7, 3)
        for i in range(segments):
            t = i / max(1, segments - 1)
            z = side * half_w * (0.34 + 0.52 * t)
            x = length / 2 - 0.12 - 0.20 * t
            y = nose_y + 0.085 + 0.035 * t
            drl.box("DRL", (x, y, z), (0.16, 0.028, half_w * 0.085),
                    euler=(0.0, side * -0.30, 0.10))
        projectors = 3 if detail >= 1 else 1
        for i in range(projectors):
            z = side * half_w * (0.42 + i * 0.17)
            x = length / 2 - 0.16 - i * 0.045
            y = nose_y + 0.020
            drl.cylinder("Trim", (x, y, z), (1.0, 0.0, side * 0.22),
                         0.045, 0.09, count(lod, 20, 8), radius_end=0.038)
            drl.cylinder("HeadLens", (x + 0.048, y, z + side * 0.010),
                         (1.0, 0.0, side * 0.22), 0.034, 0.018,
                         count(lod, 20, 8))
            if detail >= 2:
                drl.cylinder("DRL", (x + 0.020, y, z + side * 0.004),
                             (1.0, 0.0, side * 0.22), 0.040, 0.012,
                             count(lod, 20, 12), cap_ends=False)
        drl.box("AmberLens", (length / 2 - 0.42, nose_y + 0.045,
                              side * half_w * 0.90),
                (0.20, 0.035, 0.07), euler=(0.0, side * -0.30, 0.10))
    tails = []
    tail_y = car["stations"][0][2] - 0.13
    for side, name in ((-1, "Taillight_L"), (1, "Taillight_R")):
        mesh = Mesh(name)
        mesh.frustum("Trim", (-length / 2 + 0.020, tail_y,
                              side * half_w * 0.58),
                     (0.06, 0.15, half_w * 0.70), (0.05, 0.13, half_w * 0.64))
        segments = count(lod, 6, 4)
        for i in range(segments):
            t = i / max(1, segments - 1)
            z = side * half_w * (0.30 + 0.56 * t)
            mesh.box("Taillight", (-length / 2 - 0.008, tail_y + 0.022, z),
                     (0.030, 0.052, half_w * 0.105))
            if detail >= 1:
                mesh.box("Taillight", (-length / 2 - 0.008, tail_y - 0.045, z),
                         (0.030, 0.026, half_w * 0.090))
        mesh.box("AmberLens", (-length / 2 - 0.006, tail_y + 0.022,
                               side * half_w * 0.92),
                 (0.028, 0.052, 0.06))
        tails.append(mesh)
    reverse = Mesh("Reverse_Light")
    reverse.box("Trim", (-length / 2 + 0.008, tail_y - 0.17, 0.0),
                (0.045, 0.17, 0.58))
    reverse.box("Plate", (-length / 2 - 0.012, tail_y - 0.175, 0.0),
                (0.018, 0.115, 0.46))
    reverse.box("ReverseLens", (-length / 2 - 0.010, tail_y - 0.075, 0.0),
                (0.030, 0.040, 0.36))
    if detail >= 1:
        for side in (-1, 1):
            reverse.cylinder("ReverseLens",
                             (-length / 2 - 0.012, tail_y - 0.075, side * 0.24),
                             (1.0, 0.0, 0.0), 0.020, 0.020, 12)
    return drl, tails, reverse


def build_exhaust(car, lod, side):
    mesh = Mesh("Exhaust_L" if side < 0 else "Exhaust_R")
    tips = car["exhaust_tips"]
    radius = car["exhaust_r"]
    segments = count(lod, 36, 6)
    if car["id"] == "kaze-gt":
        # Physical muffler can and feed pipes behind the cutout, so
        # the quad tips read as an exhaust system, not dark holes.
        mesh.cylinder("ExhaustMetal", (0.20, 0.0, 0.0), (0.0, 0.0, 1.0),
                      0.088, 0.30, segments if lod["detail"] >= 1 else 8)
        mesh.cylinder("ExhaustTip", (0.20, 0.0, 0.0), (0.0, 0.0, 1.0),
                      0.091, 0.035, segments if lod["detail"] >= 1 else 8)
        mesh.tube("ExhaustMetal",
                  [(0.20, 0.0, -side * 0.10), (0.34, 0.02, -side * 0.24),
                   (0.52, 0.04, -side * 0.34)],
                  0.034, radial=count(lod, 10, 6))
    for i in range(tips):
        z = (i - (tips - 1) / 2) * (radius * 2.7)
        # Rolled tip: outer pipe, lip roll, burnt tint ring, dark core.
        profile = [(0.16, radius * 0.92), (0.05, radius * 0.96),
                   (-0.020, radius), (-0.052, radius * 1.05),
                   (-0.066, radius * 0.99), (-0.060, radius * 0.86)]
        mesh.lathe_x("ExhaustMetal", profile, segments, centre=(0, 0, z))
        mesh.lathe_x("ExhaustTip",
                     [(-0.038, radius * 1.01), (-0.064, radius * 1.005)],
                     segments, centre=(0, 0, z))
        mesh.lathe_x("Trim",
                     [(-0.060, radius * 0.84), (0.02, radius * 0.80),
                      (0.10, radius * 0.78)],
                     segments, centre=(0, 0, z))
        mesh.disc("Trim", (0.10, 0.0, z), (-1.0, 0.0, 0.0),
                  radius * 0.78, segments)
        if lod["detail"] >= 2:
            # Perforated inner ring dots.
            dots = 14
            for d in range(dots):
                t = 2 * math.pi * d / dots
                mesh.disc("Trim",
                          (-0.024, math.cos(t) * radius * 0.82,
                           z + math.sin(t) * radius * 0.82),
                          (-1.0, 0.0, 0.0), 0.006, 6)
    return mesh


def build_wheel(car, lod, side):
    mesh = Mesh("Wheel")
    radius, width = car["wheel_r"], car["wheel_w"]
    seg = lod["wheel_seg"]
    detail = lod["detail"]
    half = width / 2
    # Tyre lathe: bead, sidewall bulge with ribs, shoulder, tread band
    # with circumferential grooves, mirrored shoulder and sidewall.
    profile = [
        (radius * 0.60, -half * 0.82),
        (radius * 0.66, -half * 0.97),
        (radius * 0.78, -half * 1.00),
        (radius * 0.86, -half * 0.985),
        (radius * 0.92, -half * 0.94),
        (radius * 0.975, -half * 0.80),
        (radius * 0.995, -half * 0.58),
        (radius * 1.000, -half * 0.34),
        (radius * 0.992, -half * 0.20),
        (radius * 1.000, -half * 0.07),
        (radius * 0.992, half * 0.07),
        (radius * 1.000, half * 0.20),
        (radius * 0.992, half * 0.34),
        (radius * 0.995, half * 0.58),
        (radius * 0.975, half * 0.80),
        (radius * 0.92, half * 0.94),
        (radius * 0.86, half * 0.985),
        (radius * 0.78, half * 1.00),
        (radius * 0.66, half * 0.97),
        (radius * 0.60, half * 0.82),
    ]
    if detail == 0:
        profile = [profile[i] for i in (0, 2, 4, 6, 9, 12, 15, 17, 19)]
    elif detail == 1:
        profile = [profile[i] for i in
                   (0, 1, 3, 5, 6, 8, 9, 11, 12, 14, 16, 18, 19)]
    mesh.lathe_z("Tire", profile, seg, phase=math.pi / 2)
    # Tread blocks: chevron pairs embedded so the outer face is flush
    # with the tread band radius and the contact patch stays at y = 0.
    blocks = lod["tread"]
    if blocks:
        for i in range(blocks):
            angle = 2 * math.pi * i / blocks
            for half_sign in (-1, 1):
                if detail == 1 and half_sign > 0:
                    continue
                centre_r = radius - 0.009
                block_angle = angle + half_sign * 0.035
                cx = math.cos(block_angle) * centre_r
                cy = math.sin(block_angle) * centre_r
                cz = half_sign * width * 0.24
                mesh.frustum("Tire", (cx, cy, cz),
                             (0.052, 0.018, width * 0.40),
                             (0.042, 0.018, width * 0.34),
                             euler=(0.0, 0.0, block_angle - math.pi / 2))
    # Sidewall raised ring and lettering ticks on the outboard face.
    out = side * half
    if detail == 0:
        barrel = [(radius * 0.60, -half * 0.80), (radius * 0.615, 0.0),
                  (radius * 0.635, half * 0.99)]
        if side < 0:
            barrel = [(r, -z) for r, z in reversed(barrel)]
        mesh.lathe_z("Rim", barrel, seg)
    if detail >= 2:
        mesh.lathe_z("Tire",
                     [(radius * 0.80, out - side * 0.004),
                      (radius * 0.80, out + side * 0.002),
                      (radius * 0.84, out + side * 0.002),
                      (radius * 0.84, out - side * 0.004)],
                     seg)
    if detail >= 2:
        ticks = 36
        for i in range(ticks):
            angle = 2 * math.pi * i / ticks
            cx = math.cos(angle) * radius * 0.735
            cy = math.sin(angle) * radius * 0.735
            tx, ty = -math.sin(angle), math.cos(angle)
            rx, ry = math.cos(angle), math.sin(angle)
            zz = out + side * 0.002
            mesh.poly("Tire", [
                (cx - tx * 0.008 - rx * 0.015, cy - ty * 0.008 - ry * 0.015, zz),
                (cx + tx * 0.008 - rx * 0.015, cy + ty * 0.008 - ry * 0.015, zz),
                (cx + tx * 0.008 + rx * 0.015, cy + ty * 0.008 + ry * 0.015, zz),
                (cx - tx * 0.008 + rx * 0.015, cy - ty * 0.008 + ry * 0.015, zz)])
    # Rim barrel and stepped lip; dish depth moves the spoke face inboard.
    # The Kaze rim is 0.70 of the tyre radius (about a 19 inch rim in
    # a 0.69 m tyre, the public class ratio); the generic 0.615 left
    # a tall sidewall that read as a small wheel in a big arch.
    dish = car["dish"]
    face_z = out - side * (0.018 + dish * 0.075)
    rim_r = radius * (0.68 if car["id"] == "kaze-gt" else 0.615)
    barrel = [
        (rim_r * 0.96, -half * 0.80),
        (rim_r, -half * 0.55),
        (rim_r, half * 0.55),
        (rim_r * 1.015, half * 0.86),
        (rim_r * 1.03, half * 0.99),
        (rim_r * 0.99, half * 1.00),
        (rim_r * 0.94, half * 0.88),
    ]
    if side < 0:
        barrel = [(r, -z) for r, z in reversed(barrel)]
    if detail >= 1:
        mesh.lathe_z("Rim", barrel, seg)
    # Dark recess behind the spokes so windows read as depth.
    mesh.disc("Trim", (0, 0, face_z - side * 0.055), (0, 0, side),
              rim_r * 0.97, seg)
    if detail >= 1:
        mesh.lathe_z("Trim",
                     [(rim_r * 0.97, face_z - side * 0.055),
                      (rim_r * 0.97, face_z - side * 0.010)],
                     seg)
    # Forged spokes: tapered, slightly twisted, paired where specified.
    spokes = car["spokes"]
    for i in range(spokes):
        angle = 2 * math.pi * i / spokes + 0.35
        offsets = (-0.11, 0.11) if car["spoke_pairs"] and detail >= 1 else (0.0,)
        for offset in offsets:
            a = angle + offset
            centre_r = rim_r * 0.55
            cx = math.cos(a) * centre_r
            cy = math.sin(a) * centre_r
            spoke_w = rim_r * ((0.24 if car["id"] == "kaze-gt" else 0.30)
                               if not offsets[0] else
                               0.20 if car["id"] == "kaze-gt" else 0.17)
            mesh.frustum("Rim", (cx, cy, face_z - side * 0.012),
                         (rim_r * 0.92, spoke_w, 0.040),
                         (rim_r * 0.92, spoke_w * 0.72, 0.034),
                         euler=(0.0, side * 0.10, a))
    # Hub, lug nuts, centre cap, valve stem.
    mesh.cylinder("Rim", (0, 0, face_z - side * 0.010), (0, 0, 1),
                  rim_r * 0.30, 0.055, count(lod, 28, 10))
    mesh.cylinder("Accent", (0, 0, face_z + side * 0.020), (0, 0, 1),
                  rim_r * 0.13, 0.016, count(lod, 20, 8))
    if detail >= 1:
        for i in range(5):
            a = 2 * math.pi * i / 5 + 0.35
            mesh.cylinder("Trim",
                          (math.cos(a) * rim_r * 0.205,
                           math.sin(a) * rim_r * 0.205,
                           face_z + side * 0.016),
                          (0, 0, 1), 0.013, 0.020, 6)
        mesh.cylinder("Trim",
                      (math.cos(2.4) * rim_r * 0.92,
                       math.sin(2.4) * rim_r * 0.92, face_z + side * 0.01),
                      (math.cos(2.4), math.sin(2.4), 0.0), 0.006, 0.030, 6)
    return mesh


def build_rotor(car, lod, side):
    mesh = Mesh("Rotor")
    radius = car["wheel_r"] * 0.56
    seg = lod["wheel_seg"]
    detail = lod["detail"]
    z_face = side * (car["wheel_w"] / 2 - 0.075)
    # Vented disc: two friction rings with a vent gap, lathe profile.
    profile = [
        (radius * 0.42, z_face - side * 0.016),
        (radius * 0.98, z_face - side * 0.016),
        (radius, z_face - side * 0.008),
        (radius, z_face + side * 0.008),
        (radius * 0.98, z_face + side * 0.016),
        (radius * 0.42, z_face + side * 0.016),
    ]
    mesh.lathe_z("BrakeDisc", profile, seg)
    if detail >= 1:
        # Vent vanes between the rings, visible at the disc edge.
        vanes = count(lod, 28, 16)
        for i in range(vanes):
            a = 2 * math.pi * i / vanes
            mesh.box("BrakeDisc",
                     (math.cos(a) * radius * 0.94, math.sin(a) * radius * 0.94,
                      z_face),
                     (radius * 0.16, 0.010, 0.020),
                     euler=(0.0, 0.0, a + 0.5))
        # Drilled holes: dark inset dots in two staggered rings.
        for ring_r, holes in ((0.78, 18), (0.62, 14)):
            holes = count(lod, holes, 10)
            for i in range(holes):
                a = 2 * math.pi * i / holes + ring_r
                mesh.disc("Trim",
                          (math.cos(a) * radius * ring_r,
                           math.sin(a) * radius * ring_r,
                           z_face + side * 0.017),
                          (0, 0, side), 0.0075, 8)
        # Swept slots on the friction face.
        slots = count(lod, 8, 6)
        for i in range(slots):
            a = 2 * math.pi * i / slots + 0.4
            mesh.box("Trim",
                     (math.cos(a) * radius * 0.86, math.sin(a) * radius * 0.86,
                      z_face + side * 0.017),
                     (radius * 0.20, 0.012, 0.005),
                     euler=(0.0, 0.0, a + 0.9))
    # Centre hat with floating bobbins.
    mesh.lathe_z("Trim",
                 [(radius * 0.16, z_face + side * 0.030),
                  (radius * 0.40, z_face + side * 0.030),
                  (radius * 0.44, z_face + side * 0.012),
                  (radius * 0.44, z_face - side * 0.010),
                  (radius * 0.16, z_face - side * 0.010)],
                 count(lod, 36, 10))
    if detail >= 1:
        for i in range(8):
            a = 2 * math.pi * i / 8 + 0.2
            mesh.cylinder("BrakeDisc",
                          (math.cos(a) * radius * 0.40,
                           math.sin(a) * radius * 0.40,
                           z_face + side * 0.026),
                          (0, 0, 1), 0.010, 0.014, 8)
    return mesh


def build_caliper(car, lod, side, front):
    mesh = Mesh("Caliper")
    radius = car["wheel_r"] * 0.56
    detail = lod["detail"]
    z_face = side * (car["wheel_w"] / 2 - 0.075)
    # Arc body wrapping the rotor edge; behind the axle at the front,
    # ahead of it at the rear, matching the previous placement.
    centre_angle = math.pi * 0.92 if front else math.pi * 0.08
    span = 1.15
    steps = count(lod, 14, 8)
    outer = []
    inner = []
    for i in range(steps + 1):
        a = centre_angle - span / 2 + span * i / steps
        outer.append((math.cos(a) * radius * 1.10,
                      math.sin(a) * radius * 1.10))
        inner.append((math.cos(a) * radius * 0.72,
                      math.sin(a) * radius * 0.72))
    polygon = outer + list(reversed(inner))
    z0 = z_face - 0.048
    z1 = z_face + 0.048
    mesh.extrude_z("Caliper", polygon, min(z0, z1), max(z0, z1))
    if detail >= 1:
        # Piston bumps and bridge bolts on the outboard face.
        for t in (0.22, 0.5, 0.78):
            a = centre_angle - span / 2 + span * t
            mesh.cylinder("Caliper",
                          (math.cos(a) * radius * 0.91,
                           math.sin(a) * radius * 0.91,
                           z_face + side * 0.052),
                          (0, 0, 1), radius * 0.16, 0.018, count(lod, 18, 10))
        for t in (0.08, 0.92):
            a = centre_angle - span / 2 + span * t
            mesh.cylinder("Trim",
                          (math.cos(a) * radius * 0.91,
                           math.sin(a) * radius * 0.91,
                           z_face + side * 0.052),
                          (0, 0, 1), 0.011, 0.016, 6)
        # Pad backing plate peeking at the rotor face.
        pad = []
        for i in range(steps + 1):
            a = centre_angle - span * 0.42 + span * 0.84 * i / steps
            pad.append((math.cos(a) * radius * 0.99,
                        math.sin(a) * radius * 0.99))
        pad_inner = [(math.cos(centre_angle - span * 0.42 +
                               span * 0.84 * i / steps) * radius * 0.76,
                      math.sin(centre_angle - span * 0.42 +
                               span * 0.84 * i / steps) * radius * 0.76)
                     for i in range(steps + 1)]
        mesh.extrude_z("Trim", pad + list(reversed(pad_inner)),
                       z_face + side * 0.018, z_face + side * 0.030)
    return mesh


# ---------------------------------------------------------------------------
# Meshopt encoding through the project node_modules encoder, with a
# decode round-trip check. Returns None when node or the encoder is
# unavailable so callers can fall back to plain buffers.
# ---------------------------------------------------------------------------

def _meshopt_paths():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    encoder = os.path.join(root, "node_modules", "meshoptimizer",
                           "meshopt_encoder.js")
    decoder = os.path.join(root, "node_modules", "meshoptimizer",
                           "meshopt_decoder.mjs")
    return encoder, decoder


def meshopt_encode(jobs):
    """jobs: list of dict(raw, count, stride, mode). Returns encoded list."""
    encoder, decoder = _meshopt_paths()
    if not os.path.exists(encoder) or not shutil.which("node"):
        return None
    helper = (
        'import { readFileSync, writeFileSync } from "node:fs";\n'
        'import { MeshoptEncoder } from "%s";\n'
        'import { MeshoptDecoder } from "%s";\n'
        'const jobs = JSON.parse(readFileSync(process.argv[2], "utf8"));\n'
        'await MeshoptEncoder.ready;\n'
        'await MeshoptDecoder.ready;\n'
        'for (const job of jobs) {\n'
        '  const source = new Uint8Array(readFileSync(job.input));\n'
        '  if (job.op === "decode") {\n'
        '    const out = new Uint8Array(job.count * job.stride);\n'
        '    MeshoptDecoder.decodeGltfBuffer(out, job.count, job.stride,'
        ' source, job.mode);\n'
        '    writeFileSync(job.output, out);\n'
        '  } else {\n'
        '    const encoded = MeshoptEncoder.encodeGltfBuffer('
        'source, job.count, job.stride, job.mode);\n'
        '    writeFileSync(job.output, encoded);\n'
        '    const decoded = new Uint8Array(job.count * job.stride);\n'
        '    MeshoptDecoder.decodeGltfBuffer(decoded, job.count,'
        ' job.stride, encoded, job.mode);\n'
        '    writeFileSync(job.output + ".decoded", decoded);\n'
        '  }\n'
        '}\n'
    ) % (("file://" + encoder), ("file://" + decoder))
    with tempfile.TemporaryDirectory(prefix="arca-meshopt-") as tmp:
        helper_path = os.path.join(tmp, "helper.mjs")
        with open(helper_path, "w") as handle:
            handle.write(helper)
        manifest = []
        for i, job in enumerate(jobs):
            src = os.path.join(tmp, "%d.bin" % i)
            dst = os.path.join(tmp, "%d.meshopt" % i)
            with open(src, "wb") as handle:
                handle.write(job["raw"])
            manifest.append(dict(op="encode", input=src, output=dst,
                                 count=job["count"], stride=job["stride"],
                                 mode=job["mode"]))
        manifest_path = os.path.join(tmp, "manifest.json")
        with open(manifest_path, "w") as handle:
            json.dump(manifest, handle)
        subprocess.run(["node", helper_path, manifest_path], check=True,
                       capture_output=True, text=True)
        encoded = []
        for i, job in enumerate(jobs):
            dst = os.path.join(tmp, "%d.meshopt" % i)
            with open(dst, "rb") as handle:
                encoded.append(handle.read())
            with open(dst + ".decoded", "rb") as handle:
                decoded = handle.read()
            if not _round_trip_equal(job["raw"], decoded, job):
                raise RuntimeError("meshopt round trip mismatch on view %d" % i)
        return encoded


def meshopt_decode(jobs):
    """jobs: list of dict(raw, count, stride, mode). Returns decoded list."""
    encoder, decoder = _meshopt_paths()
    if not os.path.exists(decoder) or not shutil.which("node"):
        return None
    helper = (
        'import { readFileSync, writeFileSync } from "node:fs";\n'
        'import { MeshoptDecoder } from "%s";\n'
        'const jobs = JSON.parse(readFileSync(process.argv[2], "utf8"));\n'
        'await MeshoptDecoder.ready;\n'
        'for (const job of jobs) {\n'
        '  const source = new Uint8Array(readFileSync(job.input));\n'
        '  const out = new Uint8Array(job.count * job.stride);\n'
        '  MeshoptDecoder.decodeGltfBuffer(out, job.count, job.stride,'
        ' source, job.mode);\n'
        '  writeFileSync(job.output, out);\n'
        '}\n'
    ) % ("file://" + decoder)
    with tempfile.TemporaryDirectory(prefix="arca-meshopt-") as tmp:
        helper_path = os.path.join(tmp, "helper.mjs")
        with open(helper_path, "w") as handle:
            handle.write(helper)
        manifest = []
        for i, job in enumerate(jobs):
            src = os.path.join(tmp, "%d.bin" % i)
            dst = os.path.join(tmp, "%d.decoded" % i)
            with open(src, "wb") as handle:
                handle.write(job["raw"])
            manifest.append(dict(input=src, output=dst, count=job["count"],
                                 stride=job["stride"], mode=job["mode"]))
        manifest_path = os.path.join(tmp, "manifest.json")
        with open(manifest_path, "w") as handle:
            json.dump(manifest, handle)
        subprocess.run(["node", helper_path, manifest_path], check=True,
                       capture_output=True, text=True)
        decoded = []
        for i in range(len(jobs)):
            with open(os.path.join(tmp, "%d.decoded" % i), "rb") as handle:
                decoded.append(handle.read())
        return decoded


def _round_trip_equal(raw, decoded, job):
    if raw == decoded:
        return True
    if job["mode"] != "TRIANGLES" or len(decoded) != len(raw):
        return False
    stride = job["stride"]
    fmt = "<H" if stride == 2 else "<I"

    def triangles(blob):
        values = [struct.unpack_from(fmt, blob, i * stride)[0]
                  for i in range(len(blob) // stride)]
        out = []
        for i in range(0, len(values) - 2, 3):
            tri = values[i:i + 3]
            rotations = [tuple(tri[k:] + tri[:k]) for k in range(3)]
            out.append(min(rotations))
        return out

    return triangles(decoded) == triangles(raw)


def assemble_views(views, use_meshopt=True):
    """Pack raw views into a GLB binary chunk.

    views: list of dict(raw, count, stride, mode, target, byte_stride).
    Returns (binary, buffer_views, buffers, compressed_any).
    Compressed views follow the EXT_meshopt_compression fallback
    layout: buffer 0 holds the encoded bytes, buffer 1 is the virtual
    fallback the decoded views address.
    """
    encoded = [None] * len(views)
    if use_meshopt:
        jobs = [view for view in views if not view.get("plain")]
        try:
            results = meshopt_encode(jobs)
        except Exception as error:  # encoder present but failed: stay plain
            print("warning: meshopt encode failed (%s), writing plain GLB"
                  % error, file=sys.stderr)
            results = None
        if results is not None:
            cursor = 0
            for i, view in enumerate(views):
                if not view.get("plain"):
                    encoded[i] = results[cursor]
                    cursor += 1
    binary = bytearray()
    buffer_views = []
    fallback_offset = 0
    compressed_any = False

    def append_aligned(blob):
        while len(binary) % 4:
            binary.append(0)
        offset = len(binary)
        binary.extend(blob)
        return offset

    for i, view in enumerate(views):
        raw = view["raw"]
        blob = encoded[i]
        if blob is not None and len(blob) < len(raw):
            offset = append_aligned(blob)
            entry = dict(
                buffer=1,
                byteLength=len(raw),
                extensions=dict(EXT_meshopt_compression=dict(
                    buffer=0,
                    byteOffset=offset,
                    byteLength=len(blob),
                    byteStride=view["stride"],
                    count=view["count"],
                    mode=view["mode"],
                )),
            )
            if fallback_offset:
                entry["byteOffset"] = fallback_offset
            fallback_offset += len(raw)
            fallback_offset += -fallback_offset % 4
            compressed_any = True
        else:
            offset = append_aligned(raw)
            entry = dict(buffer=0, byteLength=len(raw))
            if offset:
                entry["byteOffset"] = offset
        if view.get("target") is not None:
            entry["target"] = view["target"]
        if view.get("byte_stride") is not None:
            entry["byteStride"] = view["byte_stride"]
        buffer_views.append(entry)
    buffers = [dict(byteLength=len(binary))]
    if compressed_any:
        buffers.append(dict(
            byteLength=fallback_offset,
            extensions=dict(EXT_meshopt_compression=dict(fallback=True))))
    return bytes(binary), buffer_views, buffers, compressed_any


def write_glb_bytes(gltf, binary):
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_bytes += b" " * ((4 - len(json_bytes) % 4) % 4)
    binary = binary + b"\x00" * ((4 - len(binary) % 4) % 4)
    total = 12 + 8 + len(json_bytes) + 8 + len(binary)
    out = struct.pack("<III", 0x46546C67, 2, total)
    out += struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
    out += struct.pack("<II", len(binary), 0x004E4942) + binary
    return out


# ---------------------------------------------------------------------------
# GLB writer for the contract cars.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Original finish textures, generated procedurally at build time and
# embedded in the hero GLB. No third-party image is used. Sizes are
# chosen so the LOD0 set totals about 5.5 megapixels: enough surface
# data to break flat factor materials, small enough to stay resident.
# ---------------------------------------------------------------------------

FINISH_TEXTURES = {
    # name: (width, height, wrap repeat)
    "paint_flake": (1408, 1408, True),
    "paint_normal": (1024, 1024, True),
    "paint_rough": (512, 512, True),
    "carbon_twill": (768, 768, True),
    "tire_sidewall": (1024, 1024, False),
    "lamp_optics": (512, 512, True),
    "glass_frit": (1024, 1024, False),
    "brake_wear": (512, 512, False),
    "interior_weave": (512, 512, True),
    "plate_face": (512, 128, False),
    "screen_ui": (512, 256, False),
}

# Material name -> (baseColor texture, normal texture, rough texture)
MATERIAL_TEXTURES = {
    "Paint": ("paint_flake", "paint_normal", "paint_rough"),
    "Carbon": ("carbon_twill", None, None),
    "Tire": ("tire_sidewall", "tire_sidewall", None),
    "HeadLens": ("lamp_optics", "lamp_optics", None),
    "DRL": ("lamp_optics", None, None),
    "Taillight": ("lamp_optics", "lamp_optics", None),
    "AmberLens": ("lamp_optics", None, None),
    "ReverseLens": ("lamp_optics", None, None),
    "Glass": ("glass_frit", None, None),
    "BrakeDisc": ("brake_wear", "brake_wear", None),
    "Interior": ("interior_weave", None, None),
    "Leather": ("interior_weave", None, None),
    "Fabric": ("interior_weave", None, None),
    "DriverSuit": ("interior_weave", None, None),
    "Plate": ("plate_face", None, None),
    "Screen": ("screen_ui", None, None),
    "Rim": ("paint_flake", None, None),
    "ExhaustTip": ("brake_wear", None, None),
}


def make_finish_texture(name, scale=1.0):
    """Return (webp bytes, width, height) for one finish texture."""
    import io
    import random
    from PIL import Image, ImageDraw, ImageFilter
    width, height, _repeat = FINISH_TEXTURES[name]
    width = max(64, int(width * scale))
    height = max(64, int(height * scale))
    rng = random.Random(hash(name) & 0xFFFF)
    img = Image.new("RGB", (width, height), (128, 128, 128))
    draw = ImageDraw.Draw(img)
    if name == "paint_flake":
        # Near white base so the paint colour survives multiplication,
        # metallic flake speckle and soft lacquer mottling on top.
        img.paste((238, 238, 240), (0, 0, width, height))
        for _ in range(width * 22):
            x, y = rng.randrange(width), rng.randrange(height)
            v = rng.choice((205, 220, 248, 255, 190))
            draw.point((x, y), (v, v, min(255, v + 4)))
        overlay = Image.new("RGB", (width // 8, height // 8))
        px = overlay.load()
        for yy in range(height // 8):
            for xx in range(width // 8):
                v = 228 + rng.randrange(24)
                px[xx, yy] = (v, v, v + 2)
        overlay = overlay.resize((width, height), Image.BILINEAR)
        img = Image.blend(img, overlay, 0.35)
    elif name == "paint_normal":
        # Orange peel: smoothed noise around the flat normal.
        small = Image.new("RGB", (width // 4, height // 4))
        px = small.load()
        for yy in range(height // 4):
            for xx in range(width // 4):
                px[xx, yy] = (128 + rng.randrange(-26, 27),
                              128 + rng.randrange(-26, 27), 255)
        img = small.resize((width, height), Image.BILINEAR)
        img = img.filter(ImageFilter.GaussianBlur(1.2))
    elif name == "paint_rough":
        # G is roughness, B is metallic. UV v rises with body height,
        # so the lower flank is rougher and grimier than the crown.
        for yy in range(height):
            t = yy / max(1, height - 1)
            rough = int(150 - 95 * t)
            draw.line((0, yy, width, yy), (0, rough, 0))
        for _ in range(width * 14):
            x = rng.randrange(width)
            y = rng.randrange(height // 2, height)
            draw.point((x, y), (0, rng.randrange(170, 235), 0))
    elif name == "carbon_twill":
        cell = max(8, width // 32)
        for yy in range(height // cell + 1):
            for xx in range(width // cell + 1):
                over = (xx + yy) % 2 == 0
                base = 62 if over else 34
                draw.rectangle((xx * cell, yy * cell,
                                (xx + 1) * cell - 1, (yy + 1) * cell - 1),
                               fill=(base, base, base + 4))
                for k in range(0, cell, 3):
                    v = base + 44
                    if over:
                        draw.line((xx * cell, yy * cell + k,
                                   (xx + 1) * cell, yy * cell + k), (v, v, v + 4))
                    else:
                        draw.line((xx * cell + k, yy * cell,
                                   xx * cell + k, (yy + 1) * cell), (v, v, v + 4))
    elif name == "tire_sidewall":
        # Radial map for the planar wheel UV: tread chevrons in the
        # outer band, sidewall rings and raised lettering ticks inside.
        img.paste((14, 14, 15), (0, 0, width, height))
        cx = cy = width / 2
        for frac, v, wdt in ((0.995, 30, 6), (0.94, 22, 10), (0.86, 34, 4),
                             (0.80, 20, 14), (0.72, 38, 3), (0.64, 18, 18)):
            r = frac * width / 2
            draw.ellipse((cx - r, cy - r, cx + r, cy + r),
                         outline=(v, v, v), width=max(1, int(wdt * scale)))
        for i in range(72):
            a = 2 * math.pi * i / 72
            for r0, r1, off in ((0.90, 0.985, 0.05), (0.90, 0.985, -0.05)):
                draw.line((cx + math.cos(a + off) * r0 * width / 2,
                           cy + math.sin(a + off) * r0 * width / 2,
                           cx + math.cos(a) * r1 * width / 2,
                           cy + math.sin(a) * r1 * width / 2),
                          (42, 42, 44), width=max(2, int(7 * scale)))
        for i in range(48):
            a = 2 * math.pi * i / 48
            r = 0.76 * width / 2
            x, y = cx + math.cos(a) * r, cy + math.sin(a) * r
            draw.rectangle((x - 3 * scale, y - 8 * scale,
                            x + 3 * scale, y + 8 * scale), fill=(52, 52, 54))
    elif name == "lamp_optics":
        cell = max(8, width // 24)
        for yy in range(height // cell + 1):
            for xx in range(width // cell + 1):
                v = 186 + ((xx * 7 + yy * 13) % 5) * 14
                draw.rectangle((xx * cell, yy * cell,
                                (xx + 1) * cell - 1, (yy + 1) * cell - 1),
                               fill=(v, v, v + 6), outline=(70, 72, 78))
                draw.line((xx * cell, (yy + 1) * cell,
                           (xx + 1) * cell, yy * cell), (235, 238, 242))
    elif name == "glass_frit":
        # White multiplies the tint unchanged; the frit dot band and
        # heater lines darken toward the edges and lower glass.
        img.paste((245, 248, 250), (0, 0, width, height))
        band = int(height * 0.10)
        for yy in range(band):
            for xx in range(0, width, 6):
                if (xx // 6 + yy // 6) % 2 == 0:
                    v = 60 + int(160 * yy / band)
                    draw.ellipse((xx, yy, xx + 4, yy + 4), fill=(v, v, v))
                    draw.ellipse((xx, height - yy, xx + 4, height - yy + 4),
                                 fill=(v, v, v))
        for i in range(14):
            y = int(height * (0.55 + 0.028 * i))
            draw.line((width * 0.08, y, width * 0.92, y), (120, 125, 130),
                      width=max(1, int(2 * scale)))
    elif name == "brake_wear":
        img.paste((196, 198, 202), (0, 0, width, height))
        cx = cy = width / 2
        for i in range(46):
            r = (0.18 + 0.017 * i) * width / 2
            v = 158 + (i * 37) % 72
            draw.ellipse((cx - r, cy - r, cx + r, cy + r),
                         outline=(v, v, v + 3), width=max(1, int(3 * scale)))
        for i in range(36):
            a = 2 * math.pi * i / 36
            r = 0.78 * width / 2
            x, y = cx + math.cos(a) * r, cy + math.sin(a) * r
            draw.ellipse((x - 5 * scale, y - 5 * scale,
                          x + 5 * scale, y + 5 * scale), fill=(28, 28, 30))
    elif name == "interior_weave":
        img.paste((238, 236, 232), (0, 0, width, height))
        step = max(3, width // 128)
        for yy in range(0, height, step):
            for xx in range(0, width, step):
                v = 206 + ((xx // step + yy // step) % 2) * 30
                v += rng.randrange(-12, 13)
                draw.rectangle((xx, yy, xx + step - 1, yy + step - 1),
                               fill=(v, v - 3, v - 8))
    elif name == "plate_face":
        img.paste((232, 234, 236), (0, 0, width, height))
        draw.rectangle((6, 6, width - 7, height - 7), outline=(30, 34, 44),
                       width=max(3, int(6 * scale)))
        draw.rectangle((6, 6, int(width * 0.16), height - 7),
                       fill=(28, 52, 110))
        try:
            from PIL import ImageFont
            font = ImageFont.truetype(
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                int(height * 0.52))
        except Exception:
            font = None
        draw.text((width * 0.24, height * 0.24), "ARCA-01",
                  fill=(24, 28, 38), font=font)
    elif name == "screen_ui":
        # Original cluster and centre stack graphics: dark glass,
        # tach arc, speed readout blocks, and status bars. No brand
        # or copied interface.
        img.paste((8, 14, 20), (0, 0, width, height))
        cx, cy, r = width * 0.30, height * 0.52, height * 0.36
        for i in range(28):
            a = math.pi * (0.75 + 1.5 * i / 27)
            x0 = cx + math.cos(a) * r * 0.82
            y0 = cy + math.sin(a) * r * 0.82
            x1 = cx + math.cos(a) * r
            y1 = cy + math.sin(a) * r
            col = (235, 70, 50) if i > 21 else (120, 210, 235)
            draw.line((x0, y0, x1, y1), col, width=max(2, int(4 * scale)))
        draw.ellipse((cx - 8 * scale, cy - 8 * scale,
                      cx + 8 * scale, cy + 8 * scale), fill=(220, 230, 238))
        draw.line((cx, cy, cx + r * 0.55, cy - r * 0.45),
                  (245, 180, 70), width=max(2, int(5 * scale)))
        for i, frac in enumerate((0.82, 0.55, 0.34)):
            y = height * (0.24 + 0.20 * i)
            draw.rectangle((width * 0.56, y, width * 0.94, y + height * 0.09),
                           outline=(70, 110, 130), width=2)
            draw.rectangle((width * 0.56, y,
                            width * (0.56 + 0.38 * frac), y + height * 0.09),
                           fill=(60, 170, 205) if i else (235, 140, 60))
        for i in range(6):
            x = width * (0.56 + 0.065 * i)
            draw.rectangle((x, height * 0.84, x + width * 0.045,
                            height * 0.92), fill=(40, 90, 110))
    buffer = io.BytesIO()
    img.save(buffer, "WEBP", quality=96, method=4)
    return buffer.getvalue(), width, height


class GlbWriter:
    def __init__(self, car, lod_index=0):
        self.car = car
        self.lod_index = lod_index
        self.views = []
        self.accessors = []
        self.meshes = []
        self.materials = []
        self.material_ids = {}
        self.extensions_used = set()
        self.vertex_count = 0
        self.images = []
        self.textures = []
        self.samplers = []
        self.texture_ids = {}
        self.texture_pixels = 0
        self.hero = car["id"] == "kaze-gt" and lod_index < 2

    def texture(self, name):
        if name in self.texture_ids:
            return self.texture_ids[name]
        scale = 1.0 if self.lod_index == 0 else 0.75
        raw, width, height = make_finish_texture(name, scale)
        self.texture_pixels += width * height
        view = self._view(raw, len(raw), 1, "ATTRIBUTES", None)
        self.views[view]["plain"] = True
        self.images.append(dict(name=name, mimeType="image/webp",
                                bufferView=view))
        _w, _h, repeat = FINISH_TEXTURES[name]
        wrap = 10497 if repeat else 33071
        self.samplers.append(dict(magFilter=9729, minFilter=9987,
                                  wrapS=wrap, wrapT=wrap))
        self.textures.append(dict(name=name, sampler=len(self.samplers) - 1,
                                  source=len(self.images) - 1))
        self.texture_ids[name] = len(self.textures) - 1
        return self.texture_ids[name]

    def _view(self, raw, count, stride, mode, target, byte_stride=None):
        self.views.append(dict(raw=raw, count=count, stride=stride,
                               mode=mode, target=target,
                               byte_stride=byte_stride))
        return len(self.views) - 1

    def _accessor(self, view, byte_offset, component_type, count, kind,
                  min_max=None, normalized=False):
        accessor = dict(bufferView=view, componentType=component_type,
                        count=count, type=kind)
        if byte_offset:
            accessor["byteOffset"] = byte_offset
        if normalized:
            accessor["normalized"] = True
        if min_max:
            accessor["min"], accessor["max"] = min_max
        self.accessors.append(accessor)
        return len(self.accessors) - 1

    def material(self, name):
        if name in self.material_ids:
            return self.material_ids[name]
        spec = dict(MATERIALS[name])
        if name == "Paint" and self.car["id"] == "kaze-gt":
            # Model 1 final hero paint. Garage choices override this
            # factor at runtime; the GLB itself also reads blue.
            spec["color"] = (0.006, 0.075, 0.40, 1.0)
        elif name == "Rim":
            spec["color"] = self.car["rim"] + (1.0,)
        elif name == "Caliper":
            spec["color"] = self.car["caliper"] + (1.0,)
        elif name == "Accent":
            spec["color"] = self.car["accent"] + (1.0,)
        elif name == "Tire" and not self.hero:
            # No finish texture at this LOD, so the bright factor that
            # multiplies the dark tyre texture would read whitewall.
            spec["color"] = (0.030, 0.030, 0.032, 1.0)
        pbr = dict(
            baseColorFactor=list(spec["color"]),
            metallicFactor=spec["metallic"],
            roughnessFactor=spec["roughness"],
        )
        material = dict(name=name, pbrMetallicRoughness=pbr)
        if self.hero and name in MATERIAL_TEXTURES:
            base_tex, normal_tex, rough_tex = MATERIAL_TEXTURES[name]
            if base_tex:
                pbr["baseColorTexture"] = dict(index=self.texture(base_tex))
            if rough_tex:
                pbr["metallicRoughnessTexture"] = dict(
                    index=self.texture(rough_tex))
                pbr["metallicFactor"] = 1.0
                pbr["roughnessFactor"] = 1.0
            if normal_tex:
                material["normalTexture"] = dict(
                    index=self.texture(normal_tex),
                    scale=0.35 if name == "Paint" else 0.6)
            if name == "Screen" and base_tex:
                material["emissiveTexture"] = dict(
                    index=self.texture(base_tex))
        if spec.get("double"):
            material["doubleSided"] = True
        if spec.get("alpha_blend"):
            material["alphaMode"] = "BLEND"
        extensions = {}
        if "clearcoat" in spec:
            extensions["KHR_materials_clearcoat"] = dict(
                clearcoatFactor=spec["clearcoat"],
                clearcoatRoughnessFactor=spec["clearcoat_roughness"])
            if self.hero and name == "Paint":
                extensions["KHR_materials_clearcoat"][
                    "clearcoatNormalTexture"] = dict(
                        index=self.texture("paint_normal"), scale=0.25)
            self.extensions_used.add("KHR_materials_clearcoat")
        if name in ("Paint", "Glass"):
            extensions["KHR_materials_specular"] = dict(
                specularFactor=0.9 if name == "Paint" else 1.0)
            self.extensions_used.add("KHR_materials_specular")
        if name == "Glass":
            extensions["KHR_materials_ior"] = dict(ior=1.45)
            self.extensions_used.add("KHR_materials_ior")
        if "emissive" in spec:
            material["emissiveFactor"] = list(spec["emissive"])
            if spec.get("emissive_strength", 1.0) != 1.0:
                extensions["KHR_materials_emissive_strength"] = dict(
                    emissiveStrength=spec["emissive_strength"])
                self.extensions_used.add("KHR_materials_emissive_strength")
        if extensions:
            material["extensions"] = extensions
        self.material_ids[name] = len(self.materials)
        self.materials.append(material)
        return self.material_ids[name]

    def mesh(self, mesh):
        if self.car["id"] == "kaze-gt":
            # Draw discipline: fold near-identical small materials so
            # the hero stays under 60 main-pass primitives. Vertex AO
            # keeps the folded parts readable.
            remap = {}
            if mesh.name.startswith("Caliper"):
                remap = {"Trim": "Caliper"}
            elif mesh.name.startswith("Exhaust"):
                remap = {"ExhaustMetal": "ExhaustTip", "Trim": "ExhaustTip"}
            elif mesh.name == "SteeringWheel":
                remap = {"Interior": "Trim", "Accent": "Trim"}
            elif mesh.name == "DriverHead":
                remap = {"DriverSuit": "Trim"}
            elif mesh.name == "Interior":
                remap = {"Trim": "Interior", "Chrome": "Interior"}
            elif mesh.name == "Carbon_Aero":
                remap = {"Rim": "Trim"}
            elif mesh.name == "Body_Paint":
                remap = {"Accent": "Trim"}
            if remap:
                folded = {}
                for material, indices in mesh.primitives.items():
                    folded.setdefault(remap.get(material, material),
                                      []).extend(indices)
                mesh.primitives = folded
        positions, normals, primitives = mesh.finalize()
        # Snap positions to a 1/2048 m grid (max error 0.25 mm). The
        # accessor stays float32 metres, but the low mantissa bytes
        # zero out, which is what makes meshopt land near 10 bytes
        # per triangle instead of 14.
        grid = 1.0 / 2048.0
        positions = [tuple(round(c / grid) * grid for c in p)
                     for p in positions]
        self.vertex_count += len(positions)
        # Interleaved stride 24: f32 position, i8 normal plus pad,
        # u16 UV, u8 vertex colour. The colour is baked AO and contact
        # shading: lower bodywork, arch wells, undersides and cabin
        # depth darken; crowns stay at full value. Every primitive in
        # the hero GLB carries it, which is what grounds the panels.
        car = self.car
        front_x = car["wheelbase"] / 2

        def baked_ao(point, normal):
            x, y, z = point
            ao = 1.0
            if mesh.name.startswith(("Wheel", "Rotor", "Caliper")):
                r = math.hypot(x, y)
                ao = 0.62 + 0.38 * clamp(r / car["wheel_r"], 0.0, 1.0)
                ao *= 0.82 + 0.18 * clamp(abs(z) / (car["wheel_w"] / 2),
                                           0.0, 1.0)
            elif mesh.name in ("Interior", "SteeringWheel", "Driver",
                               "DriverHead"):
                ao = 0.72 + 0.28 * clamp((y - 0.55) / 0.8, 0.0, 1.0)
            else:
                ao *= 0.58 + 0.42 * clamp((y - car["ride"]) / 0.55,
                                           0.0, 1.0)
                for axle in (front_x, -front_x):
                    d = math.hypot(x - axle, y - car["wheel_r"])
                    if d < car["wheel_r"] + 0.16 and abs(z) > car["track"] / 2 - 0.22:
                        ao *= 0.55 + 0.45 * clamp(
                            (d - car["wheel_r"] * 0.8) / 0.30, 0.0, 1.0)
                if normal[1] < -0.3:
                    ao *= 0.62
                elif normal[1] < 0.1 and y < 0.45:
                    ao *= 0.82
            return clamp(ao, 0.30, 1.0)

        def uv_for(point):
            x, y, z = point
            if mesh.name.startswith(("Wheel", "Rotor", "Caliper")):
                span = car["wheel_r"] * 2.04
                return (x / span + 0.5, y / span + 0.5)
            if mesh.name == "Carbon_Aero":
                return (x / 1.6 + 0.5, z / 1.6 + 0.5)
            if mesh.name in ("Interior", "SteeringWheel", "Driver",
                             "DriverHead"):
                # Dash zone faces the driver along X, so its screens
                # and vents take a z/y projection; cabin furniture
                # keeps the top-down weave projection.
                if mesh.name == "Interior" and x > 0.18:
                    return (z / 0.55 + 0.5, y / 0.55 - 0.55)
                return (x / 0.9 + 0.5, z / 0.9 + 0.5)
            if mesh.name == "Reverse_Light" and x < -2.30 and abs(z) < 0.26 \
                    and 0.44 < y < 0.65:
                # Model 1 plate face: x -2.383, y 0.468 to 0.622,
                # z -0.228 to 0.228. Full texture across the plate,
                # text upright and readable from behind the car.
                return (0.5 + z / 0.475,
                        0.94 - 0.88 * (y - 0.468) / 0.154)
            if mesh.name.startswith("Taillight"):
                # Plain bright lens register, no brick motif optics.
                return (0.5 + z * 0.04, 0.5 + (y - 0.82) * 0.04)
            if mesh.name == "Reverse_Light":
                # Bright plate surround register.
                return (0.92, 0.50)
            if mesh.name.startswith(("Headlight", "Reverse")):
                return (z / 0.9 + 0.5, y / 0.9)
            return (x / 5.2 + 0.5, y / 1.55)

        raw = bytearray()
        for p, n in zip(positions, normals):
            raw += struct.pack("<3f", *p)
            raw += struct.pack("<3bB",
                               *(max(-127, min(127, round(c * 127)))
                                 for c in n), 0)
            u, v = uv_for(p)
            raw += struct.pack(
                "<2H",
                max(0, min(65535, round((u % 1.0) * 65535))),
                max(0, min(65535, round((v % 1.0) * 65535))))
            ao = baked_ao(p, n)
            raw += struct.pack("<4B", round(ao * 255), round(ao * 255),
                               round(ao * 255), 255)
        view = self._view(bytes(raw), len(positions), 24, "ATTRIBUTES",
                          34962, byte_stride=24)
        mins = [round(min(p[i] for p in positions), 6) for i in range(3)]
        maxs = [round(max(p[i] for p in positions), 6) for i in range(3)]
        pos_acc = self._accessor(view, 0, 5126, len(positions), "VEC3",
                                 (mins, maxs))
        norm_acc = self._accessor(view, 12, 5120, len(positions), "VEC3",
                                  normalized=True)
        uv_acc = self._accessor(view, 16, 5123, len(positions), "VEC2",
                                normalized=True)
        color_acc = self._accessor(view, 20, 5121, len(positions), "VEC4",
                                   normalized=True)
        # One merged index view per mesh; primitives address it by
        # accessor byte offset. Fewer views, smaller JSON, and the
        # meshopt triangle stream sees the whole mesh at once.
        wide = len(positions) > 65535
        component, stride = (5125, 4) if wide else (5123, 2)
        fmt = "<I" if wide else "<H"
        index_data = bytearray()
        index_offsets = {}
        for material_name in sorted(primitives):
            index_offsets[material_name] = len(index_data)
            index_data += b"".join(struct.pack(fmt, i)
                                   for i in primitives[material_name])
        idx_view = self._view(bytes(index_data),
                              len(index_data) // stride, stride,
                              "TRIANGLES", 34963)
        prims = []
        for material_name in sorted(primitives):
            indices = primitives[material_name]
            idx_acc = self._accessor(idx_view,
                                     index_offsets[material_name],
                                     component, len(indices), "SCALAR")
            prims.append(dict(
                attributes=dict(POSITION=pos_acc, NORMAL=norm_acc,
                                TEXCOORD_0=uv_acc, COLOR_0=color_acc),
                indices=idx_acc,
                material=self.material(material_name),
            ))
        self.meshes.append(dict(name=mesh.name, primitives=prims))
        return len(self.meshes) - 1


def build_glb(car, lod_index, use_meshopt=True):
    lod = lod_for(car, lod_index)
    writer = GlbWriter(car, lod_index)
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
    root_children.append(add_node("Interior", build_interior(car, lod)))
    rear_x, front_cx, roof_y, _hw = car["cabin"]
    base_y = roof_y - 0.46
    root_children.append(add_node(
        "SteeringWheel", build_steering(car, lod),
        translation=(front_cx - 0.52, base_y + 0.15,
                     -0.36 if car["id"] == "kaze-gt" else -0.385)))
    if car["id"] == "kaze-gt":
        driver, driver_head = build_driver(car, lod)
        head_node = add_node("DriverHead", driver_head,
                             translation=(-0.68, 1.12, -0.36))
        root_children.append(add_node("Driver", driver,
                                      children=[head_node]))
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
        wheel_mesh = build_wheel(car, lod, side)
        if car["id"] == "kaze-gt":
            # Rotor geometry folds into the wheel mesh (same hub
            # space, spins together); the Rotor node stays as the
            # contract marker. Saves eight primitives.
            wheel_mesh.merge(build_rotor(car, lod, side))
            rotor = add_node("Rotor_" + tag)
        else:
            rotor = add_node("Rotor_" + tag, build_rotor(car, lod, side))
        wheel = add_node("Wheel_" + tag, wheel_mesh,
                         translation=hub, children=[rotor])
        caliper = add_node("Caliper_" + tag,
                           build_caliper(car, lod, side, front),
                           translation=hub)
        root_children.extend((wheel, caliper))

    root = add_node("%s_LOD%d" % (car["id"], lod_index),
                    children=root_children)
    binary, buffer_views, buffers, compressed = assemble_views(
        writer.views, use_meshopt=use_meshopt)
    extensions_used = sorted(writer.extensions_used)
    extensions_required = []
    if compressed:
        extensions_used.append("EXT_meshopt_compression")
        extensions_required.append("EXT_meshopt_compression")
    triangles = sum(
        writer.accessors[p["indices"]]["count"] // 3
        for m in writer.meshes for p in m["primitives"])
    gltf = dict(
        asset=dict(version="2.0",
                   generator="Arca Sport tools/generate_car_glbs.py (original)"),
        scene=0,
        scenes=[dict(name="Scene", nodes=[root])],
        nodes=nodes,
        meshes=writer.meshes,
        materials=writer.materials,
        accessors=writer.accessors,
        bufferViews=buffer_views,
        buffers=buffers,
        extras=dict(
            carId=car["id"], lod=lod_index,
            forwardAxis="+X", upAxis="+Y", rightAxis="+Z",
            origin="ground plane, midway between axles, laterally centred",
            length=car["length"], width=car["width"], height=car["height"],
            wheelbase=car["wheelbase"], trackWidth=car["track"],
            rideHeight=car["ride"], wheelRadius=car["wheel_r"],
            triangles=triangles,
            texturePixels=writer.texture_pixels,
            hero=writer.hero,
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
    return write_glb_bytes(gltf, binary), triangles, writer.vertex_count


# ---------------------------------------------------------------------------
# Hero Kaze quantization: int16 positions, int8 normals, uint16 UVs,
# uint8 vertex colours, meshopt re-encode. Triangles, nodes, materials
# and external image URIs are untouched.
# ---------------------------------------------------------------------------

COMPONENT_SIZE = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}
COMPONENT_FMT = {5120: "b", 5121: "B", 5122: "h", 5123: "H", 5125: "I",
                 5126: "f"}
TYPE_COUNT = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def read_glb(path):
    with open(path, "rb") as handle:
        data = handle.read()
    if data[:4] != b"glTF":
        raise ValueError("%s is not a GLB" % path)
    json_len = struct.unpack_from("<I", data, 12)[0]
    gltf = json.loads(data[20:20 + json_len])
    offset = 20 + json_len
    binary = b""
    if offset + 8 <= len(data):
        bin_len = struct.unpack_from("<I", data, offset)[0]
        binary = data[offset + 8:offset + 8 + bin_len]
    return gltf, binary, len(data)


def decoded_views(gltf, binary):
    """Return the decoded bytes of every buffer view."""
    jobs = []
    job_views = []
    for index, view in enumerate(gltf["bufferViews"]):
        ext = view.get("extensions", {}).get("EXT_meshopt_compression")
        if ext:
            start = ext["byteOffset"]
            jobs.append(dict(
                raw=binary[start:start + ext["byteLength"]],
                count=ext["count"], stride=ext["byteStride"],
                mode=ext["mode"]))
            job_views.append(index)
    decoded = meshopt_decode(jobs) if jobs else []
    if jobs and decoded is None:
        raise RuntimeError("node plus meshoptimizer decoder required")
    out = []
    for index, view in enumerate(gltf["bufferViews"]):
        if index in job_views:
            out.append(decoded[job_views.index(index)])
        else:
            start = view.get("byteOffset", 0)
            out.append(binary[start:start + view["byteLength"]])
    return out


def accessor_values(gltf, views, accessor_index):
    accessor = gltf["accessors"][accessor_index]
    view = gltf["bufferViews"][accessor["bufferView"]]
    raw = views[accessor["bufferView"]]
    offset = accessor.get("byteOffset", 0)
    components = TYPE_COUNT[accessor["type"]]
    fmt = COMPONENT_FMT[accessor["componentType"]]
    stride = view.get("byteStride",
                      COMPONENT_SIZE[accessor["componentType"]] * components)
    values = []
    for i in range(accessor["count"]):
        values.append(struct.unpack_from("<" + fmt * components, raw,
                                         offset + i * stride))
    return values


def quat_rotate(quat, point):
    x, y, z, w = quat
    # v' = v + 2 * cross(q.xyz, cross(q.xyz, v) + w * v)
    cx = y * point[2] - z * point[1] + w * point[0]
    cy = z * point[0] - x * point[2] + w * point[1]
    cz = x * point[1] - y * point[0] + w * point[2]
    return (point[0] + 2 * (y * cz - z * cy),
            point[1] + 2 * (z * cx - x * cz),
            point[2] + 2 * (x * cy - y * cx))


def quantize_kaze_file(path):
    gltf, binary, before = read_glb(path)
    # Idempotence: already quantized positions stay untouched.
    for mesh in gltf.get("meshes", []):
        for prim in mesh["primitives"]:
            accessor = gltf["accessors"][prim["attributes"]["POSITION"]]
            if accessor["componentType"] == 5122 and accessor.get("normalized"):
                print("%s already quantized, skipped" % path)
                return before, before, 0.0
    views = decoded_views(gltf, binary)
    # Attribute name per accessor, and mesh bounds per mesh.
    attr_name = {}
    index_accessors = set()
    mesh_bounds = []
    for mesh in gltf["meshes"]:
        mins = [float("inf")] * 3
        maxs = [float("-inf")] * 3
        for prim in mesh["primitives"]:
            for name, acc in prim["attributes"].items():
                attr_name[acc] = name
            if "indices" in prim:
                index_accessors.add(prim["indices"])
            pos = gltf["accessors"][prim["attributes"]["POSITION"]]
            for k in range(3):
                mins[k] = min(mins[k], pos["min"][k])
                maxs[k] = max(maxs[k], pos["max"][k])
        mesh_bounds.append((mins, maxs))
    # Which mesh each position accessor belongs to (for its bounds).
    pos_mesh = {}
    for mesh_index, mesh in enumerate(gltf["meshes"]):
        for prim in mesh["primitives"]:
            pos_mesh[prim["attributes"]["POSITION"]] = mesh_index

    new_views = []
    max_error_mm = 0.0
    accessor_view = {}
    for acc_index, accessor in enumerate(gltf["accessors"]):
        name = attr_name.get(acc_index)
        is_index = acc_index in index_accessors
        view = gltf["bufferViews"][accessor["bufferView"]]
        if name == "POSITION" and accessor["componentType"] == 5126:
            mins, maxs = mesh_bounds[pos_mesh[acc_index]]
            offset = [(mins[k] + maxs[k]) / 2 for k in range(3)]
            extent = [max((maxs[k] - mins[k]) / 2, 1e-9) for k in range(3)]
            for k in range(3):
                max_error_mm = max(max_error_mm,
                                   extent[k] / 32767 * 1000)
            values = accessor_values(gltf, views, acc_index)
            raw = bytearray()
            q_mins = [32767] * 3
            q_maxs = [-32767] * 3
            for v in values:
                q = []
                for k in range(3):
                    t = clamp((v[k] - offset[k]) / extent[k], -1.0, 1.0)
                    qk = max(-32767, min(32767, round(t * 32767)))
                    q.append(qk)
                    q_mins[k] = min(q_mins[k], qk)
                    q_maxs[k] = max(q_maxs[k], qk)
                raw += struct.pack("<3hH", q[0], q[1], q[2], 0)
            accessor["componentType"] = 5122
            accessor["normalized"] = True
            accessor["min"] = q_mins
            accessor["max"] = q_maxs
            accessor["byteOffset"] = 0
            new_views.append(dict(raw=bytes(raw), count=accessor["count"],
                                  stride=8, mode="ATTRIBUTES", target=34962,
                                  byte_stride=8))
        elif name == "NORMAL" and accessor["componentType"] == 5126:
            values = accessor_values(gltf, views, acc_index)
            raw = bytearray()
            for v in values:
                raw += struct.pack(
                    "<3bB",
                    *(max(-127, min(127, round(c * 127))) for c in v), 0)
            accessor["componentType"] = 5120
            accessor["normalized"] = True
            accessor.pop("min", None)
            accessor.pop("max", None)
            accessor["byteOffset"] = 0
            new_views.append(dict(raw=bytes(raw), count=accessor["count"],
                                  stride=4, mode="ATTRIBUTES", target=34962,
                                  byte_stride=4))
        elif name == "TEXCOORD_0" and accessor["componentType"] == 5126:
            values = accessor_values(gltf, views, acc_index)
            flat = [c for v in values for c in v]
            if flat and min(flat) >= -0.001 and max(flat) <= 1.001:
                raw = bytearray()
                for v in values:
                    raw += struct.pack(
                        "<2H",
                        *(max(0, min(65535, round(c * 65535))) for c in v))
                accessor["componentType"] = 5123
                accessor["normalized"] = True
                accessor.pop("min", None)
                accessor.pop("max", None)
                accessor["byteOffset"] = 0
                new_views.append(dict(raw=bytes(raw),
                                      count=accessor["count"], stride=4,
                                      mode="ATTRIBUTES", target=34962))
            else:
                # UVs outside 0..1 (repeating carbon, grille, tyre
                # maps) keep float32, snapped to a 1/2048 grid so
                # meshopt sees zeroed low mantissa bytes. Wrap
                # behaviour and texture transforms stay untouched.
                grid = 1.0 / 2048.0
                raw = bytearray()
                for v in values:
                    raw += struct.pack(
                        "<2f", *(round(c / grid) * grid for c in v))
                accessor["byteOffset"] = 0
                new_views.append(dict(raw=bytes(raw),
                                      count=accessor["count"], stride=8,
                                      mode="ATTRIBUTES", target=34962,
                                      byte_stride=8))
        elif name == "COLOR_0" and accessor["componentType"] == 5123:
            values = accessor_values(gltf, views, acc_index)
            raw = bytearray()
            for v in values:
                raw += struct.pack(
                    "<4B",
                    *(max(0, min(255, round(c / 65535 * 255))) for c in v))
            accessor["componentType"] = 5121
            accessor["normalized"] = True
            accessor.pop("min", None)
            accessor.pop("max", None)
            accessor["byteOffset"] = 0
            new_views.append(dict(raw=bytes(raw), count=accessor["count"],
                                  stride=4, mode="ATTRIBUTES", target=34962))
        else:
            # Indices and anything else: decoded bytes, re-encoded.
            raw = views[accessor["bufferView"]]
            components = TYPE_COUNT[accessor["type"]]
            stride = view.get(
                "byteStride",
                COMPONENT_SIZE[accessor["componentType"]] * components)
            accessor["byteOffset"] = 0
            new_views.append(dict(
                raw=raw, count=accessor["count"], stride=stride,
                mode="TRIANGLES" if is_index else "ATTRIBUTES",
                target=34963 if is_index else 34962,
                byte_stride=view.get("byteStride")))
        accessor_view[acc_index] = len(new_views) - 1
    # Non-accessor views (embedded images) ride along raw at the end.
    accessor_views_used = {a["bufferView"] for a in gltf["accessors"]}
    extra_view_map = {}
    for view_index, view in enumerate(gltf["bufferViews"]):
        if view_index in accessor_views_used:
            continue
        raw = views[view_index]
        # Meshopt needs a stride; image bytes use a plain view instead.
        extra_view_map[view_index] = len(new_views)
        new_views.append(dict(raw=raw, count=len(raw), stride=1,
                              mode="ATTRIBUTES", target=None, plain=True))
    # Compose node transforms with the per-mesh quantization offset/scale.
    for node in gltf["nodes"]:
        if "mesh" not in node:
            continue
        if "matrix" in node:
            raise RuntimeError("matrix node %s cannot be quantized safely"
                               % node.get("name"))
        mins, maxs = mesh_bounds[node["mesh"]]
        offset = [(mins[k] + maxs[k]) / 2 for k in range(3)]
        extent = [max((maxs[k] - mins[k]) / 2, 1e-9) for k in range(3)]
        translation = node.get("translation", [0.0, 0.0, 0.0])
        rotation = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
        scale0 = node.get("scale", [1.0, 1.0, 1.0])
        scaled_offset = [offset[k] * scale0[k] for k in range(3)]
        rotated = quat_rotate(rotation, scaled_offset)
        node["translation"] = [translation[k] + rotated[k] for k in range(3)]
        node["scale"] = [scale0[k] * extent[k] for k in range(3)]
    # Point accessors and images at the rebuilt views.
    for acc_index, accessor in enumerate(gltf["accessors"]):
        accessor["bufferView"] = accessor_view[acc_index]
    for image in gltf.get("images", []):
        if "bufferView" in image:
            image["bufferView"] = extra_view_map[image["bufferView"]]
    # Plain views (embedded images) bypass meshopt in assemble_views.
    # Orphan views left behind by an earlier externalize pass, which
    # no accessor or image references, are dropped above by omission
    # from extra_view_map only when an image points at them; unreferenced
    # ones never reach new_views as anything but plain bytes, so strip
    # those here to avoid shipping dead image copies.
    referenced = {image["bufferView"] for image in gltf.get("images", [])
                  if "bufferView" in image}
    keep = []
    remap = {}
    for i, view in enumerate(new_views):
        if view.get("plain") and i not in {
                extra_view_map[v] for v in referenced if v in extra_view_map}:
            continue
        remap[i] = len(keep)
        keep.append(view)
    if len(keep) != len(new_views):
        for accessor in gltf["accessors"]:
            accessor["bufferView"] = remap[accessor["bufferView"]]
        for image in gltf.get("images", []):
            if "bufferView" in image:
                image["bufferView"] = remap[image["bufferView"]]
        new_views = keep
    binary, buffer_views, buffers, compressed = assemble_views(
        new_views, use_meshopt=True)
    gltf["bufferViews"] = buffer_views
    gltf["buffers"] = buffers
    used = gltf.setdefault("extensionsUsed", [])
    required = gltf.setdefault("extensionsRequired", [])
    for ext in ("KHR_mesh_quantization", "EXT_meshopt_compression"):
        if ext not in used:
            used.append(ext)
        if ext not in required:
            required.append(ext)
    data = write_glb_bytes(gltf, binary)
    tmp_path = path + ".tmp"
    with open(tmp_path, "wb") as handle:
        handle.write(data)
    os.replace(tmp_path, path)
    return before, len(data), max_error_mm


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=os.path.join("public", "assets", "jp-v1", "cars"))
    parser.add_argument("--kaze-hero", default=None,
                        help="directory holding kaze-gt-lod*.glb to quantize")
    parser.add_argument("--only", default=None,
                        help="regenerate only this car id into --out")
    parser.add_argument("--no-meshopt", action="store_true",
                        help="write plain buffers without meshopt encoding")
    args = parser.parse_args(argv)
    if args.kaze_hero:
        for lod_index in range(3):
            path = os.path.join(args.kaze_hero,
                                "kaze-gt-lod%d.glb" % lod_index)
            before, after, error_mm = quantize_kaze_file(path)
            print("%s  %d -> %d bytes  max position error %.3f mm"
                  % (path, before, after, error_mm))
        return 0
    if args.only == "kaze-gt":
        parser.error("Kaze GT is generated by tools/integrate_kaze_model1.py")
    cars = [car for car in CARS
            if car["id"] != "kaze-gt"
            and (args.only is None or car["id"] == args.only)]
    if not cars:
        parser.error("unknown car id %r" % args.only)
    for car in cars:
        # The shipped Kaze lives in the sibling models directory
        # (src/sim/cars.ts modelLods); a default run into the cars
        # directory routes it there instead of leaving a stale copy.
        out = args.out
        os.makedirs(out, exist_ok=True)
        for lod_index in range(3):
            data, triangles, vertices = build_glb(
                car, lod_index, use_meshopt=not args.no_meshopt)
            path = os.path.join(out,
                                "%s-lod%d.glb" % (car["id"], lod_index))
            with open(path, "wb") as handle:
                handle.write(data)
            print("%s  %7d bytes  %6d triangles  %6d vertices"
                  % (path, len(data), triangles, vertices))
    return 0


if __name__ == "__main__":
    sys.exit(main())
