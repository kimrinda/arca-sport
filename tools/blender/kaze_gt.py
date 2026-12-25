#!/usr/bin/env python3
"""Kaze GT hero car authoring for Arca Sport.

Original Japanese AWD GT coupe. No badge, brand or model copying.
Built procedurally in Blender from designed cross sections so the asset is
deterministic and rebuildable at three LODs from one source.

Blender build space:  X forward, Y left, Z up, ground at Z 0,
origin midway between the axles.
glTF export (+Y up) maps that to Three space: X forward, Y up, Z right,
so the left wheels land at negative Z. Verified by the validate mode.

Usage:
  blender -b --factory-startup -noaudio --python kaze_gt.py -- \
      --lod all --render --outdir <staging dir>
  blender -b --factory-startup -noaudio --python kaze_gt.py -- \
      --lod 0 --no-render
  python3 kaze_gt.py --validate <file.glb> [<file.glb> ...]

Dimensions (metres): length 4.72, width 1.95 excluding mirrors,
wheelbase 2.82 (front axle X +1.42, rear axle X -1.40), wheel radius
0.35, ride height about 0.13, roof about 1.32.
"""

import argparse
import hashlib
import json
import math
import os
import struct
import sys

try:
    import bpy
    from mathutils import Euler, Matrix, Vector
except ImportError:  # plain python: validate mode only
    bpy = None

# --------------------------------------------------------------------------
# small math helpers (pure python, no bpy dependency)
# --------------------------------------------------------------------------

def clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v

def lerp(a, b, t):
    return a + (b - a) * t

def smoothstep(t):
    t = clamp(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)

def catmull_nonuniform(xs, ys, x):
    """Catmull-Rom interpolation of ys(xs) at x, clamped against overshoot."""
    n = len(xs)
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    i = 0
    while i < n - 2 and x > xs[i + 1]:
        i += 1
    x0 = xs[i - 1] if i > 0 else xs[i] - (xs[i + 1] - xs[i])
    x1, x2 = xs[i], xs[i + 1]
    x3 = xs[i + 2] if i + 2 < n else xs[i + 1] + (xs[i + 1] - xs[i])
    y0 = ys[i - 1] if i > 0 else ys[i] - (ys[i + 1] - ys[i])
    y1, y2 = ys[i], ys[i + 1]
    y3 = ys[i + 2] if i + 2 < n else ys[i + 1] + (ys[i + 1] - ys[i])
    t = (x - x1) / max(1e-9, (x2 - x1))
    # Barry-Goldman formulation
    def mix(a, b, ta, tb, tt):
        if abs(tb - ta) < 1e-9:
            return a
        return ((tb - tt) / (tb - ta)) * a + ((tt - ta) / (tb - ta)) * b
    tt = x
    a1 = mix(y0, y1, x0, x1, tt)
    a2 = mix(y1, y2, x1, x2, tt)
    a3 = mix(y2, y3, x2, x3, tt)
    b1 = mix(a1, a2, x0, x2, tt)
    b2 = mix(a2, a3, x1, x3, tt)
    out = mix(b1, b2, x1, x2, tt)
    lo = min(y1, y2) - 0.35 * abs(y2 - y1) - 0.004
    hi = max(y1, y2) + 0.35 * abs(y2 - y1) + 0.004
    return clamp(out, lo, hi)

def catmull_points(pts, samples_per_seg=8, closed=False):
    """Resample a 3D polyline through Catmull-Rom splines. pts: tuples."""
    if len(pts) < 3:
        return [tuple(p) for p in pts]
    ext = [pts[0]] + list(pts) + [pts[-1]] if not closed else \
          [pts[-1]] + list(pts) + [pts[0], pts[1]]
    out = []
    segs = len(pts) if closed else len(pts) - 1
    for i in range(segs):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        for s in range(samples_per_seg):
            t = s / samples_per_seg
            t2, t3 = t * t, t * t * t
            out.append(tuple(
                0.5 * ((2 * p1[k]) + (-p0[k] + p2[k]) * t +
                       (2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k]) * t2 +
                       (-p0[k] + 3 * p1[k] - 3 * p2[k] + p3[k]) * t3)
                for k in range(3)))
    if not closed:
        out.append(tuple(pts[-1]))
    return out

def vsub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])

def vadd(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])

def vscale(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)

def vdot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

def vcross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])

def vlen(a):
    return math.sqrt(max(1e-12, vdot(a, a)))

def vnorm(a):
    l = vlen(a)
    return (a[0] / l, a[1] / l, a[2] / l)

def rot_matrix(euler_xyz):
    """3x3 rotation from XYZ euler angles, returned as tuple of rows."""
    cx, sx = math.cos(euler_xyz[0]), math.sin(euler_xyz[0])
    cy, sy = math.cos(euler_xyz[1]), math.sin(euler_xyz[1])
    cz, sz = math.cos(euler_xyz[2]), math.sin(euler_xyz[2])
    rx = ((1, 0, 0), (0, cx, -sx), (0, sx, cx))
    ry = ((cy, 0, sy), (0, 1, 0), (-sy, 0, cy))
    rz = ((cz, -sz, 0), (sz, cz, 0), (0, 0, 1))
    def mul(a, b):
        return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(3))
                           for j in range(3)) for i in range(3))
    return mul(rz, mul(ry, rx))

def apply_rot(m, p):
    return tuple(sum(m[i][k] * p[k] for k in range(3)) for i in range(3))

# --------------------------------------------------------------------------
# geometry bucket: accumulates verts / faces / uvs / vertex colours per node
# --------------------------------------------------------------------------

class Bucket:
    def __init__(self, name):
        self.name = name
        self.verts = []
        self.colors = []
        self.faces = []       # (indices tuple, material name, uvs tuple)
        self.mirror_y = False  # flip winding for right side wheels
        self.y_sign = 1.0      # -1 mirrors geometry across Y (right wheels)

    def v(self, p, color=(1.0, 1.0, 1.0)):
        if self.y_sign < 0:
            p = (p[0], -p[1], p[2])
        self.verts.append(tuple(p))
        self.colors.append(tuple(color))
        return len(self.verts) - 1

    def face(self, idxs, mat, uvs=None):
        # Drop degenerate corners (ellipsoid and lathe poles generate
        # coincident vertices): a quad with a repeated corner becomes
        # a triangle, a collapsed triangle is skipped. Zero area
        # faces made Blender warn the body mesh was not valid.
        if uvs is None:
            uvs = tuple((0.0, 0.0) for _ in idxs)
        keep = []
        for k, idx in enumerate(idxs):
            prev = idxs[k - 1]
            a = self.verts[idx]
            b = self.verts[prev]
            if k > 0 and abs(a[0] - b[0]) < 1e-9 and \
                    abs(a[1] - b[1]) < 1e-9 and abs(a[2] - b[2]) < 1e-9:
                continue
            keep.append(k)
        if len(keep) < 3:
            return
        if len(keep) < len(idxs):
            idxs = tuple(idxs[k] for k in keep)
            uvs = tuple(uvs[k] for k in keep)
        if self.mirror_y or self.y_sign < 0:
            idxs = tuple(reversed(idxs))
            if uvs:
                uvs = tuple(reversed(uvs))
        self.faces.append((tuple(idxs), mat, tuple(uvs)))

    def grid(self, rows, mat, mat_fn=None, flip=False, wrap_cols=False):
        """rows: list of rows, each a list of (pos, uv, color)."""
        idx = [[self.v(p, c) for (p, uv, c) in row] for row in rows]
        nr = len(rows)
        for i in range(nr - 1):
            nc = len(rows[i])
            jmax = nc if wrap_cols else nc - 1
            for j in range(jmax):
                j2 = (j + 1) % nc
                a, b = idx[i][j], idx[i][j2]
                c, d = idx[i + 1][j2], idx[i + 1][j]
                uvs = (rows[i][j][1], rows[i][j2][1],
                       rows[i + 1][j2][1], rows[i + 1][j][1])
                m = mat_fn(i, j) if mat_fn else mat
                if flip:
                    self.face((a, d, c, b), m,
                              (uvs[0], uvs[3], uvs[2], uvs[1]))
                else:
                    self.face((a, b, c, d), m, uvs)
        return idx

    def tri_count(self):
        return sum(len(f[0]) - 2 for f in self.faces)

# ---- primitive builders writing into a Bucket ----------------------------

def add_box(bk, center, size, mat, euler=(0, 0, 0), color=(1, 1, 1),
            uv_scale=1.0):
    m = rot_matrix(euler)
    hx, hy, hz = size[0] / 2, size[1] / 2, size[2] / 2
    corners = [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
               (-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]
    idx = [bk.v(vadd(center, apply_rot(m, c)), color) for c in corners]
    faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
             (2, 3, 7, 6), (1, 2, 6, 5), (3, 0, 4, 7)]
    for f in faces:
        bk.face(tuple(idx[i] for i in f), mat,
                tuple((corners[i][0] * uv_scale, corners[i][2] * uv_scale)
                      for i in f))

def add_rounded_box(bk, center, size, radius, mat, euler=(0, 0, 0),
                    seg=4, color=(1, 1, 1)):
    """Subdivided cube projected onto a rounded box surface."""
    m = rot_matrix(euler)
    h = (size[0] / 2, size[1] / 2, size[2] / 2)
    r = min(radius, min(h) * 0.98)
    inner = tuple(max(0.0, h[k] - r) for k in range(3))
    # six faces, each a seg x seg grid in face-local (u, v, fixed axis)
    face_defs = [
        (0, 1, 2, 1), (0, 1, 2, -1),   # +Z -Z : u=X v=Y
        (0, 2, 1, 1), (0, 2, 1, -1),   # +Y -Y : u=X v=Z
        (1, 2, 0, 1), (1, 2, 0, -1),   # +X -X : u=Y v=Z
    ]
    for (ua, va, wa, sign) in face_defs:
        rows = []
        for i in range(seg + 1):
            row = []
            for j in range(seg + 1):
                p = [0.0, 0.0, 0.0]
                p[ua] = lerp(-h[ua], h[ua], j / seg)
                p[va] = lerp(-h[va], h[va], i / seg)
                p[wa] = sign * h[wa]
                q = tuple(clamp(p[k], -inner[k], inner[k]) for k in range(3))
                d = vsub(tuple(p), q)
                if vlen(d) > 1e-9:
                    p = vadd(q, vscale(vnorm(d), r))
                world = vadd(center, apply_rot(m, tuple(p)))
                row.append((world, (j / seg, i / seg), color))
            rows.append(row)
        # winding: flip for negative faces and for Y faces to face outward
        flip = sign < 0
        if wa == 1:
            flip = not flip
        bk.grid(rows, mat, flip=flip)

def add_cylinder(bk, p1, p2, r1, r2, mat, seg=16, cap=True,
                 color=(1, 1, 1), ellipse=(1.0, 1.0), uv_repeat=1.0):
    axis = vnorm(vsub(p2, p1))
    ref = (0, 0, 1) if abs(axis[2]) < 0.9 else (1, 0, 0)
    u = vnorm(vcross(ref, axis))
    w = vcross(axis, u)
    rows = []
    for (p, r, vv) in ((p1, r1, 0.0), (p2, r2, 1.0)):
        row = []
        for j in range(seg):
            a = 2 * math.pi * j / seg
            off = vadd(vscale(u, math.cos(a) * r * ellipse[0]),
                       vscale(w, math.sin(a) * r * ellipse[1]))
            row.append((vadd(p, off), (j / seg * uv_repeat, vv), color))
        rows.append(row)
    bk.grid(rows, mat, wrap_cols=True)
    if cap:
        for (p, r, flip) in ((p1, r1, True), (p2, r2, False)):
            ci = bk.v(p, color)
            ring = []
            for j in range(seg):
                a = 2 * math.pi * j / seg
                off = vadd(vscale(u, math.cos(a) * r * ellipse[0]),
                           vscale(w, math.sin(a) * r * ellipse[1]))
                ring.append(bk.v(vadd(p, off), color))
            for j in range(seg):
                j2 = (j + 1) % seg
                if flip:
                    bk.face((ci, ring[j2], ring[j]), mat,
                            ((0.5, 0.5), (0, 0), (1, 0)))
                else:
                    bk.face((ci, ring[j], ring[j2]), mat,
                            ((0.5, 0.5), (0, 0), (1, 0)))

def add_tube(bk, path, radii, mat, seg=10, cap=True, color=(1, 1, 1),
             normal_hint=None, ellipse=None):
    """Tube along a path. radii: scalar, list, or (r_side, r_normal) pairs
    when ellipse frame mode is used with normal_hint (unit-ish vector)."""
    n = len(path)
    if isinstance(radii, (int, float)):
        radii = [radii] * n
    rows = []
    prev_u = None
    for i, p in enumerate(path):
        if i == 0:
            tang = vnorm(vsub(path[1], path[0]))
        elif i == n - 1:
            tang = vnorm(vsub(path[-1], path[-2]))
        else:
            tang = vnorm(vsub(path[i + 1], path[i - 1]))
        if normal_hint is not None:
            nh = normal_hint[i] if isinstance(normal_hint, list) else normal_hint
            side = vnorm(vcross(tang, nh))
            normv = vnorm(vcross(side, tang))
        else:
            ref = prev_u if prev_u else ((0, 0, 1) if abs(tang[2]) < 0.9
                                         else (1, 0, 0))
            side = vnorm(vsub(ref, vscale(tang, vdot(ref, tang))))
            normv = vcross(tang, side)
            prev_u = side
        r = radii[i]
        rs, rn = r if isinstance(r, tuple) else (r, r)
        if ellipse:
            rs, rn = rs * ellipse[0], rn * ellipse[1]
        row = []
        for j in range(seg):
            a = 2 * math.pi * j / seg
            off = vadd(vscale(side, math.cos(a) * rs),
                       vscale(normv, math.sin(a) * rn))
            row.append((vadd(p, off), (j / seg, i / max(1, n - 1)), color))
        rows.append(row)
    bk.grid(rows, mat, wrap_cols=True)
    if cap:
        for (row, p, flip) in ((rows[0], path[0], True),
                               (rows[-1], path[-1], False)):
            ci = bk.v(p, color)
            ring = [bk.v(pt[0], color) for pt in row]
            for j in range(seg):
                j2 = (j + 1) % seg
                if flip:
                    bk.face((ci, ring[j2], ring[j]), mat)
                else:
                    bk.face((ci, ring[j], ring[j2]), mat)

def add_ribbon(bk, path, width, mat, width_dirs, color=(1, 1, 1),
               uv_v=(0.0, 1.0)):
    rows = []
    for i, p in enumerate(path):
        d = vnorm(width_dirs[i] if isinstance(width_dirs, list) else width_dirs)
        rows.append([
            (vadd(p, vscale(d, -width / 2)), (i / max(1, len(path) - 1), uv_v[0]), color),
            (vadd(p, vscale(d, width / 2)), (i / max(1, len(path) - 1), uv_v[1]), color),
        ])
    bk.grid(rows, mat)
    bk.grid(rows, mat, flip=True)  # double sided by duplicated geometry

def add_lathe_y(bk, profile, mat, seg=64, center=(0, 0, 0),
                color_fn=None, mat_fn=None, uv_u_repeat=1.0):
    """Revolve profile [(radius, y, v)] around the Y axis (wheel axle)."""
    rows = []
    for (r, y, vv) in profile:
        row = []
        for j in range(seg):
            a = 2 * math.pi * j / seg
            p = (center[0] + r * math.cos(a), center[1] + y,
                 center[2] + r * math.sin(a))
            c = color_fn(r, y, a) if color_fn else (1, 1, 1)
            row.append((p, (j / seg * uv_u_repeat, vv), c))
        rows.append(row)
    bk.grid(rows, mat, mat_fn=mat_fn, wrap_cols=True)

def add_lathe_x(bk, profile, mat, seg=32, center=(0, 0, 0),
                color=(1, 1, 1)):
    """Revolve profile [(radius, x)] around the X axis (exhaust, lamps)."""
    rows = []
    for k, (r, x) in enumerate(profile):
        row = []
        for j in range(seg):
            a = 2 * math.pi * j / seg
            p = (center[0] + x, center[1] + r * math.cos(a),
                 center[2] + r * math.sin(a))
            row.append((p, (j / seg, k / max(1, len(profile) - 1)), color))
        rows.append(row)
    bk.grid(rows, mat, wrap_cols=True, flip=True)

def add_torus(bk, center, big_r, tube_r, mat, axis=(0, 1, 0), seg=48,
              tube_seg=12, arc=(0.0, 2 * math.pi), color=(1, 1, 1),
              squash=1.0):
    ax = vnorm(axis)
    ref = (0, 0, 1) if abs(ax[2]) < 0.9 else (1, 0, 0)
    u = vnorm(vcross(ref, ax))
    w = vcross(ax, u)
    rows = []
    steps = max(4, int(seg * abs(arc[1] - arc[0]) / (2 * math.pi)))
    for i in range(steps + 1):
        a = lerp(arc[0], arc[1], i / steps)
        ring_c = vadd(center, vadd(vscale(u, math.cos(a) * big_r),
                                   vscale(w, math.sin(a) * big_r)))
        radial = vnorm(vsub(ring_c, center))
        row = []
        for j in range(tube_seg):
            t = 2 * math.pi * j / tube_seg
            off = vadd(vscale(radial, math.cos(t) * tube_r),
                       vscale(ax, math.sin(t) * tube_r * squash))
            row.append((vadd(ring_c, off), (i / steps, j / tube_seg), color))
        rows.append(row)
    bk.grid(rows, mat, wrap_cols=True)

def add_ellipsoid(bk, center, radii, mat, euler=(0, 0, 0), seg=24,
                  rings=16, color=(1, 1, 1), phi_range=(0.0, math.pi)):
    m = rot_matrix(euler)
    rows = []
    for i in range(rings + 1):
        phi = lerp(phi_range[0], phi_range[1], i / rings)
        row = []
        for j in range(seg):
            th = 2 * math.pi * j / seg
            p = (radii[0] * math.sin(phi) * math.cos(th),
                 radii[1] * math.sin(phi) * math.sin(th),
                 radii[2] * math.cos(phi))
            row.append((vadd(center, apply_rot(m, p)),
                        (j / seg, i / rings), color))
        rows.append(row)
    bk.grid(rows, mat, wrap_cols=True, flip=True)

def add_prism(bk, poly2d, origin, u_dir, v_dir, w_dir, depth, mat,
              color=(1, 1, 1), uv_scale=1.0):
    """Extrude a 2D polygon (star shaped) along w_dir by depth."""
    front = []
    back = []
    for (a, b) in poly2d:
        base = vadd(origin, vadd(vscale(u_dir, a), vscale(v_dir, b)))
        front.append(bk.v(base, color))
        back.append(bk.v(vadd(base, vscale(w_dir, depth)), color))
    n = len(poly2d)
    for i in range(n):
        i2 = (i + 1) % n
        bk.face((front[i], front[i2], back[i2], back[i]), mat,
                ((poly2d[i][0] * uv_scale, poly2d[i][1] * uv_scale),
                 (poly2d[i2][0] * uv_scale, poly2d[i2][1] * uv_scale),
                 (poly2d[i2][0] * uv_scale, poly2d[i2][1] * uv_scale + depth),
                 (poly2d[i][0] * uv_scale, poly2d[i][1] * uv_scale + depth)))
    ca = sum(p[0] for p in poly2d) / n
    cb = sum(p[1] for p in poly2d) / n
    cbase = vadd(origin, vadd(vscale(u_dir, ca), vscale(v_dir, cb)))
    cf = bk.v(cbase, color)
    cbk = bk.v(vadd(cbase, vscale(w_dir, depth)), color)
    for i in range(n):
        i2 = (i + 1) % n
        bk.face((cf, front[i2], front[i]), mat,
                ((ca * uv_scale, cb * uv_scale),
                 (poly2d[i2][0] * uv_scale, poly2d[i2][1] * uv_scale),
                 (poly2d[i][0] * uv_scale, poly2d[i][1] * uv_scale)))
        bk.face((cbk, back[i], back[i2]), mat,
                ((ca * uv_scale, cb * uv_scale),
                 (poly2d[i][0] * uv_scale, poly2d[i][1] * uv_scale),
                 (poly2d[i2][0] * uv_scale, poly2d[i2][1] * uv_scale)))

def add_disc(bk, center, radius, mat, axis=(1, 0, 0), seg=32,
             color=(1, 1, 1), inner=0.0):
    ax = vnorm(axis)
    ref = (0, 0, 1) if abs(ax[2]) < 0.9 else (1, 0, 0)
    u = vnorm(vcross(ref, ax))
    w = vcross(ax, u)
    if inner <= 0:
        ci = bk.v(center, color)
        ring = []
        for j in range(seg):
            a = 2 * math.pi * j / seg
            p = vadd(center, vadd(vscale(u, math.cos(a) * radius),
                                  vscale(w, math.sin(a) * radius)))
            ring.append(bk.v(p, color))
        for j in range(seg):
            j2 = (j + 1) % seg
            bk.face((ci, ring[j], ring[j2]), mat,
                    ((0.5, 0.5),
                     (0.5 + 0.5 * math.cos(2 * math.pi * j / seg),
                      0.5 + 0.5 * math.sin(2 * math.pi * j / seg)),
                     (0.5 + 0.5 * math.cos(2 * math.pi * j2 / seg),
                      0.5 + 0.5 * math.sin(2 * math.pi * j2 / seg))))
    else:
        rows = []
        for r in (inner, radius):
            row = []
            for j in range(seg):
                a = 2 * math.pi * j / seg
                p = vadd(center, vadd(vscale(u, math.cos(a) * r),
                                      vscale(w, math.sin(a) * r)))
                row.append((p, (0.5 + 0.5 * math.cos(a) * r / radius,
                                0.5 + 0.5 * math.sin(a) * r / radius), color))
            rows.append(row)
        bk.grid(rows, mat, wrap_cols=True)


# --------------------------------------------------------------------------
# body surfacing: designed key stations, Catmull-Rom along length,
# Catmull-Rom around the section, arch openings formed by the section
# lower points rising onto the arch circle (thin painted lip, dark liner)
# --------------------------------------------------------------------------

FRONT_AXLE_X = 1.42
REAR_AXLE_X = -1.40
WHEEL_R = 0.35
ARCH_R = 0.392

# x, half width, centre top, inner top, top edge w, top edge z, fender
# approach z, crown z, shoulder z, door mid z, lower door z, rocker z, floor z
BODY_KEYS = [
    # Resurfaced v2: beltline down, hood crowned and falling to a lower
    # narrower nose, fender crown peaking over the front axle, rear
    # haunch crown highest over the rear axle, deck and tail tapered.
    (-2.36, 0.800, 0.945, 0.940, 0.56, 0.932, 0.945, 0.955, 0.905, 0.645, 0.435, 0.315, 0.295),
    (-2.30, 0.868, 0.985, 0.978, 0.58, 0.968, 0.980, 0.985, 0.930, 0.665, 0.445, 0.305, 0.265),
    (-2.12, 0.925, 0.982, 0.975, 0.60, 0.965, 0.982, 0.995, 0.945, 0.665, 0.415, 0.265, 0.200),
    (-1.90, 0.950, 0.972, 0.964, 0.60, 0.955, 0.978, 1.000, 0.950, 0.645, 0.375, 0.228, 0.155),
    (-1.70, 0.960, 0.958, 0.948, 0.58, 0.942, 0.972, 1.000, 0.948, 0.625, 0.355, 0.208, 0.140),
    (-1.55, 0.966, 0.885, 0.875, 0.56, 0.862, 0.938, 0.995, 0.945, 0.615, 0.345, 0.198, 0.135),
    (-1.40, 0.966, 0.625, 0.615, 0.54, 0.640, 0.848, 0.998, 0.942, 0.605, 0.335, 0.193, 0.130),
    (-1.15, 0.970, 0.535, 0.530, 0.54, 0.558, 0.788, 0.978, 0.932, 0.600, 0.330, 0.188, 0.130),
    (-0.85, 0.950, 0.512, 0.512, 0.54, 0.548, 0.780, 0.958, 0.925, 0.602, 0.330, 0.188, 0.130),
    (-0.45, 0.938, 0.498, 0.498, 0.54, 0.535, 0.768, 0.945, 0.915, 0.598, 0.325, 0.186, 0.130),
    ( 0.00, 0.934, 0.492, 0.492, 0.54, 0.528, 0.762, 0.938, 0.908, 0.596, 0.325, 0.186, 0.130),
    ( 0.45, 0.938, 0.502, 0.502, 0.54, 0.538, 0.772, 0.940, 0.910, 0.598, 0.327, 0.188, 0.130),
    ( 0.75, 0.948, 0.585, 0.572, 0.54, 0.585, 0.792, 0.942, 0.912, 0.602, 0.330, 0.190, 0.132),
    ( 0.95, 0.958, 0.872, 0.852, 0.53, 0.838, 0.882, 0.928, 0.902, 0.600, 0.335, 0.193, 0.135),
    ( 1.15, 0.964, 0.858, 0.838, 0.53, 0.822, 0.876, 0.930, 0.902, 0.605, 0.340, 0.196, 0.135),
    ( 1.42, 0.962, 0.838, 0.818, 0.52, 0.800, 0.858, 0.928, 0.898, 0.610, 0.345, 0.198, 0.138),
    ( 1.70, 0.954, 0.808, 0.788, 0.51, 0.770, 0.828, 0.905, 0.878, 0.600, 0.340, 0.198, 0.140),
    ( 1.95, 0.938, 0.762, 0.744, 0.50, 0.725, 0.784, 0.862, 0.840, 0.585, 0.335, 0.198, 0.145),
    ( 2.15, 0.905, 0.705, 0.690, 0.49, 0.676, 0.732, 0.808, 0.792, 0.562, 0.325, 0.198, 0.155),
    ( 2.28, 0.862, 0.652, 0.640, 0.48, 0.630, 0.682, 0.752, 0.740, 0.532, 0.320, 0.203, 0.168),
    ( 2.36, 0.735, 0.608, 0.600, 0.46, 0.592, 0.635, 0.688, 0.680, 0.505, 0.318, 0.212, 0.188),
]

def body_station(x):
    xs = [k[0] for k in BODY_KEYS]
    vals = [catmull_nonuniform(xs, [k[i] for k in BODY_KEYS], x)
            for i in range(1, 13)]
    (hw, zc, z1, w2, z2, z3, z4, zsh, zmid, zlow, zrock, zbot) = vals
    # half section control points, centre top to centre bottom
    # Section v2: proud shoulder, inset character crease, door valley
    # 5 to 6 cm inboard of the shoulder, lower door flaring back out,
    # rocker tucked under the sill. The old table held every flank
    # point within 4 percent of full width, which is a vertical wall
    # no highlight can break up.
    wf = [0.0, 0.30, w2, 0.72, 0.845, 0.915, 0.965, 1.0, 0.990, 0.958,
          0.932, 0.948, 0.966, 0.938, 0.76, 0.42, 0.0]
    zs = [zc, z1, z2, z3, z4, z4 - 0.024, min(zsh + 0.018, z4 - 0.038),
          zsh, zsh - 0.048, zsh - 0.132, zmid, zlow, zrock + 0.072,
          zrock, zbot + 0.025, zbot, zbot]
    pts = [[wf[i] * hw, zs[i]] for i in range(17)]
    # Longitudinal side sculpt: the door is a concave valley between a
    # swollen front fender and a wider rear haunch, the character line
    # (section point 9) rises toward the haunch, and the rocker flares
    # back out under the tucked lower door. Without this x variation the
    # flank is one extruded slab between the axles.
    def gauss(c, w):
        return math.exp(-(((x - c) / w) ** 2))
    haunch = gauss(-1.45, 0.58)
    fender = gauss(1.42, 0.58)
    door = gauss(-0.05, 0.82)
    # Resurface v2 differential: fender and haunch swell against a
    # door valley roughly twice as deep as the previous pass, crown
    # peaks over both axles with a slight beltline dip over the door,
    # and the rocker flaring back out under the valley so the sill
    # keeps a planted line. Three volumes, not one extruded slab.
    pts[4][1] += 0.014 * haunch + 0.012 * fender - 0.010 * door
    pts[5][1] += 0.009 * haunch + 0.008 * fender - 0.006 * door
    pts[7][0] += hw * (0.016 * haunch + 0.010 * fender - 0.004 * door)
    pts[8][0] += hw * (0.020 * haunch + 0.012 * fender - 0.006 * door)
    pts[9][0] += hw * (0.026 * haunch + 0.014 * fender - 0.020 * door)
    pts[9][1] += 0.040 * gauss(-1.20, 0.72) - 0.014 * gauss(1.20, 0.72)
    pts[10][0] += hw * (0.020 * haunch + 0.010 * fender - 0.034 * door)
    pts[10][1] += 0.020 * gauss(-1.05, 0.65) - 0.008 * gauss(1.05, 0.65)
    pts[11][0] += hw * (0.014 * haunch + 0.006 * fender - 0.024 * door)
    pts[12][0] += hw * (0.006 * haunch + 0.016 * door)
    pts[13][0] += hw * (0.012 * door)
    # wheel arch opening: lower section points rise onto the arch circle
    arch_infl = 0.0
    for axle in (FRONT_AXLE_X, REAR_AXLE_X):
        dx = abs(x - axle)
        if dx < 0.52:
            if dx < ARCH_R:
                lip_z = WHEEL_R + math.sqrt(ARCH_R ** 2 - dx ** 2)
                infl = 1.0
            else:
                t = smoothstep((dx - ARCH_R) / 0.11)
                lip_z = lerp(WHEEL_R, zrock, t)
                infl = 1.0 - t
            arch_infl = max(arch_infl, infl)
            if infl > 0.0:
                shoulder_z = pts[7][1]
                remap = {9: 0.78, 10: 0.58, 11: 0.36, 12: 0.16}
                for idx, frac in remap.items():
                    target_z = lerp(lip_z, shoulder_z, frac)
                    pts[idx][1] = lerp(pts[idx][1],
                                       max(pts[idx][1], target_z), infl)
                    pts[idx][0] = lerp(pts[idx][0], 0.992 * hw, infl)
                pts[13][1] = lerp(pts[13][1],
                                  max(pts[13][1], lip_z - 0.004), infl)
                pts[13][0] = lerp(pts[13][0], 0.985 * hw, infl)
                pts[14][0] = lerp(pts[14][0], 0.64 * hw, infl)
                pts[14][1] = lerp(pts[14][1],
                                  max(zbot + 0.02, lip_z - 0.10), infl)
    return pts, arch_infl, hw

def resample_closed_section(half_pts, subdiv):
    """Full loop: left side top to bottom, right side bottom to top.
    Returns list of (y, z, seg_float) where seg_float is the half-section
    control index, used for material bands and AO."""
    loop = [(p[0], p[1], float(i)) for i, p in enumerate(half_pts)]
    for i in range(len(half_pts) - 2, 0, -1):
        loop.append((-half_pts[i][0], half_pts[i][1], float(i)))
    n = len(loop)
    out = []
    for i in range(n):
        p0 = loop[(i - 1) % n]
        p1 = loop[i]
        p2 = loop[(i + 1) % n]
        p3 = loop[(i + 2) % n]
        for s in range(subdiv):
            t = s / subdiv
            t2, t3 = t * t, t * t * t
            vals = []
            for k in range(2):
                vals.append(0.5 * ((2 * p1[k]) + (-p0[k] + p2[k]) * t +
                            (2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k]) * t2 +
                            (-p0[k] + 3 * p1[k] - 3 * p2[k] + p3[k]) * t3))
            seg = lerp(p1[2], p2[2], t)
            y = clamp(vals[0], -0.978, 0.978)
            z = max(vals[1], 0.118)
            out.append((y, z, seg))
    return out

def body_ao(seg, z, x, arch_infl):
    if seg >= 14.5:
        return 0.46
    if seg >= 13.0:
        return 0.62 if arch_infl > 0.3 else 0.80
    if seg >= 11.5:
        base = 0.87
    elif seg >= 9.5:
        base = 0.95
    elif seg >= 7.5:
        base = 0.985
    else:
        base = 1.0
    if -1.45 < x < 0.82 and seg < 3.2:
        base = min(base, 0.55)  # cabin tub
    if arch_infl > 0.3 and seg > 10.5:
        base = min(base, 0.72)
    if 9.5 < seg < 11.5 and -0.85 < x < 0.85:
        # soft scallop valley shading so the door is not a flat slab;
        # kept shallow because vertex AO on deep red reads as brown mud
        # under the in-game sun and env. Slightly deeper now that the
        # geometric valley is real, so AO and surface agree.
        valley = math.sin(math.pi * (x + 0.85) / 1.7)
        base *= 1.0 - 0.032 * valley
    if 7.5 < seg < 9.5:
        # shoulder and character line band at full value: this is the
        # highlight carrier that sells paint reflection in game, where
        # runtime paint roughness and env are fixed constants
        base = 1.0
    return base

def build_body_shell(bk, P):
    n_st = P["body_stations"]
    subdiv = P["profile_subdiv"]
    rows = []
    row_meta = []
    for i in range(n_st):
        # denser stations near the ends and axles via a mild warp
        t = i / (n_st - 1)
        x = lerp(-2.36, 2.36, t)
        half, arch_infl, hw = body_station(x)
        section = resample_closed_section(half, subdiv)
        row = []
        arc = 0.0
        prev = None
        for (y, z, seg) in section:
            if prev is not None:
                arc += math.hypot(y - prev[0], z - prev[1])
            prev = (y, z)
            ao = body_ao(seg, z, x, arch_infl)
            if x > 2.12 and seg >= 11.8:
                ao *= 0.38  # lower intake valance stays near black
            row.append(((x, y, z), (x * 0.35, arc * 0.35), (ao, ao, ao)))
        rows.append(row)
        row_meta.append((x, arch_infl, [s[2] for s in section]))
    def mat_fn(i, j):
        x, arch_infl, segs = row_meta[i]
        seg = segs[j]
        if seg >= 13.2:
            return "Trim"
        if -1.45 < x < 0.82 and seg < 3.2:
            return "Trim"
        # Painted bumper face and corners forward of the mask station.
        # The old full height Trim mask made the nose a black truck
        # wall with a gold grille inset; only the lower valance band
        # (seg 10.5 and below) stays dark, and the intake cavity
        # geometry in build_front_fascia carries the dark read.
        if x > 2.12 and seg >= 11.8:
            return "Trim"
        return "Paint"
    bk.grid(rows, "Paint", mat_fn=mat_fn, wrap_cols=True)
    # end caps, mostly covered by the fascia assemblies; the front cap
    # is painted bumper face behind the recessed intake cavity
    for (row, x, flip) in ((rows[0], -2.315, True), (rows[-1], 2.215, False)):
        cz = sum(p[0][2] for p in row) / len(row)
        cap_col = (0.92, 0.92, 0.92) if flip else (0.86, 0.86, 0.88)
        ci = bk.v((x, 0.0, cz), cap_col)
        ring = [bk.v(p[0], p[2]) for p in row]
        n = len(ring)
        cap_mat = "Paint"
        for j in range(n):
            j2 = (j + 1) % n
            if flip:
                bk.face((ci, ring[j2], ring[j]), cap_mat,
                        ((0, 0), (row[j2][0][1], row[j2][0][2]),
                         (row[j][0][1], row[j][0][2])))
            else:
                bk.face((ci, ring[j], ring[j2]), cap_mat,
                        ((0, 0), (row[j][0][1], row[j][0][2]),
                         (row[j2][0][1], row[j2][0][2])))

# cabin greenhouse ----------------------------------------------------------

# x, belt half width, roof z, roof half width factor, belt z
CABIN_KEYS = [
    # Belt down 4 cm, roof up 2 cm, more tumblehome, narrower roof:
    # glass band grows from about 0.37 m to about 0.43 m so the
    # greenhouse stops reading as a shallow cap on a tall box.
    (-1.72, 0.860, 0.990, 0.47, 0.945),
    (-1.60, 0.858, 1.025, 0.52, 0.942),
    (-1.38, 0.855, 1.130, 0.565, 0.935),
    (-1.10, 0.850, 1.242, 0.595, 0.928),
    (-0.80, 0.847, 1.318, 0.620, 0.922),
    (-0.45, 0.844, 1.340, 0.625, 0.918),
    (-0.10, 0.842, 1.343, 0.620, 0.915),
    ( 0.20, 0.840, 1.333, 0.605, 0.912),
    ( 0.45, 0.837, 1.252, 0.565, 0.905),
    ( 0.70, 0.828, 1.115, 0.490, 0.892),
    ( 0.88, 0.808, 0.995, 0.390, 0.878),
    ( 0.98, 0.785, 0.912, 0.280, 0.865),
]

def cabin_station(x):
    xs = [k[0] for k in CABIN_KEYS]
    hw = catmull_nonuniform(xs, [k[1] for k in CABIN_KEYS], x)
    roof = catmull_nonuniform(xs, [k[2] for k in CABIN_KEYS], x)
    rwf = catmull_nonuniform(xs, [k[3] for k in CABIN_KEYS], x)
    belt = catmull_nonuniform(xs, [k[4] for k in CABIN_KEYS], x)
    half = [
        [0.0, roof],
        [rwf * 0.55 * hw, roof - 0.004],
        [rwf * hw, roof - 0.030],
        [0.80 * hw, lerp(roof, belt, 0.45)],
        [0.93 * hw, lerp(roof, belt, 0.78)],
        [1.00 * hw, belt + 0.015],
        [1.005 * hw, belt - 0.050],
        [0.92 * hw, belt - 0.110],
        [0.55 * hw, belt - 0.140],
        [0.0, belt - 0.150],
    ]
    return half, hw, roof, belt

def build_cabin(bk, P, body_bk=None):
    n_st = P["cabin_stations"]
    subdiv = max(2, P["profile_subdiv"] - 1)
    rows = []
    row_segs = []
    for i in range(n_st):
        x = lerp(-1.72, 0.98, i / (n_st - 1))
        half, hw, roof, belt = cabin_station(x)
        section = resample_closed_section(half, subdiv)
        row = []
        for (y, z, seg) in section:
            ao = 1.0 if seg < 5.5 else 0.6
            row.append(((x, y, z), (x * 0.4, seg * 0.12), (ao, ao, ao)))
        rows.append(row)
        row_segs.append([s[2] for s in section])
    def mat_fn(i, j):
        seg = row_segs[i][j]
        if seg < 5.4:
            return "Glass"
        if seg < 6.6:
            return "Trim"
        return "Trim"
    bk.grid(rows, "Glass", mat_fn=mat_fn, wrap_cols=True)
    # carbon roof panel over the glass loft, tapered at both ends. It is
    # written into the body bucket, which already carries Carbon, so the
    # glass node does not gain a primitive and break the draw budget.
    roof_bk = body_bk or bk
    roof_rows = []
    n_rx = max(10, n_st // 3)
    for i in range(n_rx):
        t = i / (n_rx - 1)
        x = lerp(0.40, -1.04, t)
        half, hw, roof, belt = cabin_station(x)
        taper = 0.88 + 0.12 * math.sin(math.pi * clamp(t, 0.02, 0.98)) ** 0.5
        row = []
        for s in range(13):
            f = lerp(-1.0, 1.0, s / 12)
            # roof profile: flat centre, rolled edges
            y = f * half[2][0] * 1.04 * taper
            z = roof + 0.012 - 0.042 * (abs(f) ** 3.0)
            row.append(((x, y, z), (x * 0.35, f * 0.3), (1, 1, 1)))
        roof_rows.append(row)
    roof_bk.grid(roof_rows, "Carbon", flip=False)
    under = [[((pt[0][0], pt[0][1], pt[0][2] - 0.010), pt[1], pt[2])
              for pt in row] for row in roof_rows]
    roof_bk.grid(under, "Trim", flip=True)  # headliner underside

def cabin_surface_y(x, z):
    """Half width of the greenhouse surface at (x, z), upper section."""
    half, hw, roof, belt = cabin_station(x)
    pts = half[0:7]
    for i in range(len(pts) - 1):
        y1, z1 = pts[i]
        y2, z2 = pts[i + 1]
        if (z1 - z) * (z2 - z) <= 0 and abs(z1 - z2) > 1e-6:
            return lerp(y1, y2, clamp((z - z1) / (z2 - z1), 0, 1))
    return hw

def build_pillars_and_glass_trim(bk, P, body_bk=None):
    """Greenhouse frame as flush surface strips over the glass volume:
    black seal plus a narrow painted outer edge on the A pillar, a wide
    painted C pillar sail flowing into the haunch, flat B pillar and
    ribbon seals. No round tube geometry."""
    def strip(edge_pts, width_dir, widths, mat, color=(1, 1, 1)):
        rows = []
        for i, pt in enumerate(edge_pts):
            t = i / max(1, len(edge_pts) - 1)
            d = width_dir(t) if callable(width_dir) else width_dir
            d = vnorm(d)
            w = widths(t) if callable(widths) else widths
            rows.append([(pt, (t, 0), color),
                         (vadd(pt, vscale(d, w)), (t, 1), color)])
        bk.grid(rows, mat)
        bk.grid(rows, mat, flip=True)
        return [row[1][0] for row in rows]
    for side in (1, -1):
        s = float(side)
        # A pillar: edge line from cowl corner to roof front corner
        edge = catmull_points([
            (0.96, s * 0.785, 0.878), (0.80, s * 0.720, 1.005),
            (0.60, s * 0.645, 1.155), (0.40, s * 0.580, 1.252),
            (0.24, s * 0.540, 1.308)], samples_per_seg=7)
        strip(edge, lambda t: (-0.10, -s * 0.88, -0.30 + 0.18 * t),
              lambda t: lerp(0.085, 0.068, t), "Trim",
              color=(0.5, 0.5, 0.52))
        strip(edge, lambda t: (0.05, s * 0.92, -0.32 + 0.20 * t),
              lambda t: lerp(0.045, 0.034, t), "Paint")
        # C pillar sail: wide painted surface into the haunch
        edge = catmull_points([
            (-0.84, s * 0.560, 1.293), (-1.08, s * 0.635, 1.218),
            (-1.34, s * 0.735, 1.115), (-1.56, s * 0.825, 1.000),
            (-1.72, s * 0.868, 0.972)], samples_per_seg=7)
        inner = strip(edge, lambda t: (0.30, -s * 0.78, 0.44 - 0.22 * t),
                      lambda t: lerp(0.095, 0.195, t), "Paint")
        strip(inner, lambda t: (0.30, -s * 0.78, 0.44 - 0.22 * t),
              0.034, "Trim", color=(0.5, 0.5, 0.52))
        # B pillar flat black strip on the side glass
        edge = catmull_points([
            (-0.410, s * 0.830, 0.928), (-0.430, s * 0.722, 1.085),
            (-0.450, s * 0.618, 1.242), (-0.460, s * 0.562, 1.308)],
            samples_per_seg=6)
        strip(edge, (1, 0, 0), 0.058, "Trim", color=(0.45, 0.45, 0.47))
        # side glass surround seal ribbon on the surface
        outline = catmull_points([
            (0.86, s * 0.770, 0.910), (0.58, s * 0.675, 1.142),
            (0.24, s * 0.587, 1.290), (-0.45, s * 0.592, 1.296),
            (-0.84, s * 0.622, 1.263), (-1.24, s * 0.712, 1.110),
            (-1.52, s * 0.818, 0.992), (-1.20, s * 0.852, 0.935),
            (-0.40, s * 0.842, 0.920), (0.50, s * 0.832, 0.905),
            (0.86, s * 0.770, 0.910)], samples_per_seg=5)
        dirs = []
        for i, pt in enumerate(outline):
            if i == 0:
                tang = vnorm(vsub(outline[1], outline[0]))
            elif i == len(outline) - 1:
                tang = vnorm(vsub(outline[-1], outline[-2]))
            else:
                tang = vnorm(vsub(outline[i + 1], outline[i - 1]))
            dirs.append(vnorm(vcross(tang, (0, s, 0))))
        add_ribbon(bk, outline, 0.018, "Trim", dirs,
                   color=(0.5, 0.5, 0.52))
        # beltline spear ribbon under the glass
        path = catmull_points([
            (0.88, s * 0.868, 0.898), (0.30, s * 0.888, 0.910),
            (-0.45, s * 0.895, 0.918), (-1.10, s * 0.908, 0.935),
            (-1.58, s * 0.912, 0.952)], samples_per_seg=6)
        add_ribbon(bk, path, 0.024, "Trim", [(0, 0, 1)] * len(path),
                   color=(0.85, 0.85, 0.88))
    # windshield and rear glass header seal ribbons
    for (x, z, w, dx) in ((0.30, 1.318, 0.535, 0.85), (-0.94, 1.308, 0.545, -0.85)):
        path = [(x, lerp(-w, w, i / 12),
                 z - 0.018 * (abs(lerp(-1, 1, i / 12)) ** 2))
                for i in range(13)]
        add_ribbon(bk, path, 0.030, "Trim",
                   [(dx, 0, -0.45)] * len(path), color=(0.5, 0.5, 0.52))
    # wipers parked at the windshield base
    for (y0, ang) in ((0.34, 0.10), (-0.30, -0.06)):
        base = (0.90, y0, 0.888)
        tip = (0.78, y0 + (0.42 if y0 > 0 else -0.40), 0.955)
        add_cylinder(bk, base, tip, 0.007, 0.005, "Trim", seg=6)
        blade_dir = vnorm(vsub(tip, base))
        add_box(bk, vadd(tip, vscale(blade_dir, -0.13)),
                (0.30, 0.016, 0.010), "Trim",
                euler=(0, -0.42, math.atan2(blade_dir[1], blade_dir[0])))
    # shark fin antenna, carbon to match the roof, on the trailing edge
    fin = [(-0.085, 0.0), (0.045, 0.010), (0.015, 0.046), (-0.045, 0.052),
           (-0.088, 0.024)]
    add_prism(body_bk or bk, fin, (-0.88, -0.010, 1.316), (1, 0, 0), (0, 0, 1),
              (0, 1, 0), 0.020, "Carbon")

def side_y(x, z):
    """Approximate body side surface half width at (x, z).

    Only the flank from the shoulder (section point 7) down to the
    rocker is scanned. Scanning from the crown matched the top surface
    segment first for any z above about 0.79, which buried the door
    handle, the character line and the top of the door shut line
    inside the body at y about 0.75 instead of on the flank at 0.94.
    """
    half, _, hw = body_station(x)
    pts = half[7:14]  # shoulder down to rocker, z falling
    for i in range(len(pts) - 1):
        y1, z1 = pts[i]
        y2, z2 = pts[i + 1]
        if (z1 - z) * (z2 - z) <= 0 and abs(z1 - z2) > 1e-6:
            t = (z - z1) / (z2 - z1)
            return lerp(y1, y2, clamp(t, 0, 1))
    return hw * 0.97

def add_panel(bk, center, width, height, mat, euler=(0, 0, 0),
              color=(1, 1, 1), uv_repeat=(1.0, 1.0), uv_offset=(0.0, 0.0)):
    """Flat panel in local Y-Z plane facing +X, double sided.
    uv_offset plus uv_repeat select a window of a shared texture, so
    the cluster and climate strip read regions of the screen texture
    instead of adding materials and primitives."""
    m = rot_matrix(euler)
    corners = [(0, -width / 2, -height / 2), (0, width / 2, -height / 2),
               (0, width / 2, height / 2), (0, -width / 2, height / 2)]
    idx = [bk.v(vadd(center, apply_rot(m, c)), color) for c in corners]
    u0, v0 = uv_offset
    uvs = [(u0, v0), (u0 + uv_repeat[0], v0),
           (u0 + uv_repeat[0], v0 + uv_repeat[1]), (u0, v0 + uv_repeat[1])]
    bk.face(tuple(idx), mat, tuple(uvs))
    bk.face(tuple(reversed(idx)), mat, tuple(reversed(uvs)))

def add_quad(bk, corners, mat, color=(1, 1, 1), uv_repeat=(1.0, 1.0)):
    """Double sided quad through four explicit corners."""
    idx = [bk.v(c, color) for c in corners]
    uvs = [(0, 0), (uv_repeat[0], 0), (uv_repeat[0], uv_repeat[1]),
           (0, uv_repeat[1])]
    bk.face(tuple(idx), mat, tuple(uvs))
    bk.face(tuple(reversed(idx)), mat, tuple(reversed(uvs)))

def build_arches_skirts(bk, P):
    seg = P["tube_seg"]
    for axle in (FRONT_AXLE_X, REAR_AXLE_X):
        for side in (1, -1):
            s = float(side)
            # thin painted arch lip following the opening, flush with the
            # flank so the tyre shoulder, not the lip, is the widest read
            path, radii = [], []
            for i in range(33):
                th = math.radians(lerp(-24, 204, i / 32))
                x = axle + ARCH_R * math.cos(th)
                z = WHEEL_R + ARCH_R * math.sin(th)
                ymag = 0.892 + 0.058 * max(0.0, math.sin(th)) ** 0.7
                path.append((x, s * ymag, z))
                r = 0.0095 + 0.0075 * max(0.0, math.sin(th))
                radii.append((r, r * 0.58))
            add_tube(bk, path, radii, "Paint", seg=seg,
                     normal_hint=(0, s, 0))
            # wheel well liner tub, tucked inboard of the lip and kept
            # near black: a wide grey liner band inside the arch was one
            # of the loudest in-game reads on the old asset
            rows = []
            for i in range(25):
                th = math.radians(lerp(-14, 194, i / 24))
                x = axle + 0.406 * math.cos(th)
                z = WHEEL_R + 0.406 * math.sin(th)
                row = []
                for ymag in (0.58, 0.72, 0.82, 0.888):
                    row.append(((x, s * ymag, z), (i / 24, ymag),
                                (0.13, 0.13, 0.14)))
                rows.append(row)
            bk.grid(rows, "Trim", flip=(side < 0))
    # carbon side skirts between the arches
    for side in (1, -1):
        s = float(side)
        rows = []
        for i in range(17):
            x = lerp(1.00, -1.00, i / 16)
            taper = 1.0 - 0.10 * smoothstep((abs(x) - 0.78) / 0.22)
            section = [(0.862, 0.232), (0.905, 0.220), (0.918, 0.165),
                       (0.905, 0.118), (0.835, 0.112)]
            row = [((x, s * y * taper, z), (x * 2.5, z * 2.5),
                    (0.55, 0.55, 0.58)) for (y, z) in section]
            rows.append(row)
        bk.grid(rows, "Carbon", flip=(side < 0))
        stripe = [(lerp(0.96, -0.96, i / 12), s * 0.912, 0.216)
                  for i in range(13)]
        add_tube(bk, stripe, [(0.0032, 0.0019)] * len(stripe), "Carbon",
                 seg=6, normal_hint=(0, s, 0), color=(0.8, 0.8, 0.83))
        # skirt end caps
        for row in (rows[0], rows[-1]):
            idx = [bk.v(p[0], p[2]) for p in row]
            for j in range(1, len(idx) - 1):
                bk.face((idx[0], idx[j], idx[j + 1]), "Carbon")

def build_panel_gaps_and_trim(bk, P, lamp_bk=None):
    for side in (1, -1):
        s = float(side)
        def gap_path(points_xz):
            path = []
            for (x, z) in points_xz:
                path.append((x, s * (side_y(x, z) + 0.0035), z))
            return catmull_points(path, samples_per_seg=4)
        # door shut line
        door = [(0.70, 0.888), (0.71, 0.68), (0.70, 0.44), (0.66, 0.295),
                (0.30, 0.268), (-0.35, 0.268), (-0.70, 0.295),
                (-0.74, 0.49), (-0.75, 0.73), (-0.73, 0.898)]
        path = gap_path(door)
        add_tube(bk, path, [(0.0038, 0.0020)] * len(path), "Trim",
                 seg=6, normal_hint=(0, s, 0), color=(0.14, 0.14, 0.15))
        # One character line, not a graphic diagonal: it leaves the front
        # fender peak, runs near level through the door at handle height
        # and rises gently into the rear haunch, following the sculpted
        # section point 9 so the highlight and the surface agree. The
        # lower line is the door scallop edge sweeping up into the
        # haunch ahead of the rear arch.
        for (pts_xz, col, r_out) in (
                ([(1.92, 0.785), (1.45, 0.805), (0.95, 0.818),
                  (0.30, 0.832), (-0.40, 0.850), (-1.00, 0.878),
                  (-1.45, 0.895)], (1.0, 1.0, 1.0), 0.0055),
                ([(0.68, 0.425), (0.10, 0.400), (-0.50, 0.415),
                  (-0.92, 0.505)], (0.96, 0.96, 0.96), 0.0060),
                # haunch blade: short, thick swell crease over the rear
                # arch that catches the chase camera highlight and ends
                # the door valley with a designed edge
                ([(-0.78, 0.620), (-1.05, 0.685), (-1.38, 0.745),
                  (-1.72, 0.775)], (1.0, 1.0, 1.0), 0.0080)):
            pts = [(x, s * (side_y(x, z) + 0.0012), z) for (x, z) in pts_xz]
            pts = catmull_points(pts, samples_per_seg=7)
            radii = [(r_out * math.sin(math.pi * (i + 0.5) / len(pts)) ** 0.6,
                      0.0034 * math.sin(math.pi * (i + 0.5) / len(pts)) ** 0.6)
                     for i in range(len(pts))]
            add_tube(bk, pts, radii, "Paint",
                     seg=6, normal_hint=(0, s, 0), color=col)
        # door handle: deep dark finger recess with a proud painted lever
        # and a shadow gap under it, at the rear top corner of the door
        hy = side_y(-0.50, 0.845)
        add_rounded_box(bk, (-0.50, s * (hy - 0.004), 0.842),
                        (0.235, 0.024, 0.054), 0.010, "Trim",
                        seg=3, color=(0.06, 0.06, 0.07))
        add_rounded_box(bk, (-0.505, s * (hy + 0.010), 0.850),
                        (0.195, 0.018, 0.027), 0.009, "Paint", seg=3)
        add_rounded_box(bk, (-0.385, s * (hy + 0.006), 0.848),
                        (0.038, 0.016, 0.030), 0.008, "Paint", seg=2)
        # fender vent behind the front arch: a tall recessed extraction
        # slot following the arch, with carbon fins inside it and a
        # painted leading lip. The old flat horizontal slot read as a
        # second door handle floating on the door.
        vy = side_y(0.965, 0.67)
        add_rounded_box(bk, (0.958, s * (vy - 0.014), 0.672),
                        (0.068, 0.034, 0.212), 0.014, "Trim",
                        euler=(0, 0.16, 0), seg=3, color=(0.10, 0.10, 0.11))
        for vz in (0.610, 0.672, 0.734):
            add_box(bk, (0.962 - (vz - 0.668) * 0.16, s * (vy + 0.002), vz),
                    (0.058, 0.014, 0.015), "Carbon", euler=(0, 0.16, 0),
                    color=(0.75, 0.75, 0.78))
        lip = [(1.008, s * (side_y(1.008, z) + 0.002), z)
               for z in (0.575, 0.672, 0.768)]
        add_tube(bk, catmull_points(lip, samples_per_seg=5),
                 [(0.005, 0.0022)] * 11, "Paint", seg=6,
                 normal_hint=(0, s, 0))
        # rear haunch intake: a recessed extraction slot low on the
        # haunch ahead of the rear arch, under the haunch blade. It
        # breaks the door valley into the haunch volume and gives the
        # rear quarter a dark functional read in chase view instead of
        # uninterrupted slab. Carbon fins stand inside the recess.
        iy = side_y(-0.98, 0.545)
        add_rounded_box(bk, (-0.98, s * (iy - 0.046), 0.545),
                        (0.30, 0.038, 0.098), 0.018, "Trim",
                        euler=(0, -0.10, -s * 0.14), seg=3,
                        color=(0.08, 0.08, 0.09))
        for fx in (-1.07, -0.98, -0.89):
            add_box(bk, (fx, s * (side_y(fx, 0.545) - 0.024), 0.545),
                    (0.014, 0.014, 0.080), "Carbon",
                    euler=(0, -0.10, -s * 0.14),
                    color=(0.55, 0.55, 0.59))
        lip = [(-1.16, s * (side_y(-1.16, 0.607) + 0.002), 0.607),
               (-0.98, s * (side_y(-0.98, 0.615) + 0.002), 0.615),
               (-0.80, s * (side_y(-0.80, 0.603) + 0.002), 0.603)]
        add_tube(bk, catmull_points(lip, samples_per_seg=5),
                 [(0.006, 0.0026)] * 11, "Paint", seg=6,
                 normal_hint=(0, s, 0))
        # mirrors: small black door corner mount, twin carbon stalks, a
        # slim housing with painted upper shell over a carbon lower
        # shell, a real glass face at the rear and an indicator blade
        # wrapping the front outer corner
        add_rounded_box(bk, (0.752, s * 0.845, 0.925), (0.10, 0.034, 0.058),
                        0.013, "Trim", euler=(0, -0.15, s * 0.10), seg=3,
                        color=(0.40, 0.40, 0.43))
        for dz in (-0.016, 0.016):
            add_cylinder(bk, (0.732, s * 0.858, 0.944 + dz),
                         (0.698, s * 0.940, 0.978 + dz * 0.6),
                         0.0085, 0.0075, "Carbon", seg=8)
        # slimmer, taller housing: painted cap over a carbon lower
        # shell, tapered by the smaller lower box sitting forward
        add_rounded_box(bk, (0.660, s * 0.985, 1.006), (0.196, 0.062, 0.046),
                        0.020, "Paint", euler=(0, 0.04, s * 0.06), seg=4)
        add_rounded_box(bk, (0.668, s * 0.985, 0.972), (0.176, 0.058, 0.032),
                        0.014, "Carbon", euler=(0, 0.04, s * 0.06), seg=3)
        add_rounded_box(bk, (0.560, s * 0.985, 0.990), (0.016, 0.052, 0.070),
                        0.007, "Trim", euler=(0, 0.04, s * 0.06), seg=2,
                        color=(0.22, 0.22, 0.25))
        # mirror glass on its own dark reflective material: a flat
        # Trim panel with a bright tint reflected the sky as one blank
        # plate. Runtime restates MirrorGlass dark and glossy.
        add_ellipsoid(bk, (0.554, s * 0.985, 0.990), (0.009, 0.024, 0.032),
                      "MirrorGlass", seg=20, rings=14)
        add_box(lamp_bk or bk, (0.735, s * 0.991, 0.984), (0.052, 0.013, 0.009),
                "DRL", euler=(0, 0.16, s * 0.14))
    # fuel door ring, right rear quarter
    add_torus(bk, (-1.80, -0.925, 0.872), 0.066, 0.0035, "Trim",
              axis=(-0.22, -1, 0.38), seg=36, tube_seg=6,
              color=(0.3, 0.3, 0.3))
    # hood shut lines and power bulge creases
    for side in (1, -1):
        s = float(side)
        path = []
        for i in range(15):
            x = lerp(2.20, 0.99, i / 14)
            half, _, hw = body_station(x)
            path.append((x, s * half[2][0] * 1.02, half[2][1] + 0.004))
        add_tube(bk, path, [(0.0038, 0.002)] * len(path), "Trim",
                 seg=6, normal_hint=(0, 0, 1), color=(0.3, 0.3, 0.3))
        path = []
        for i in range(13):
            x = lerp(2.05, 1.02, i / 12)
            half, _, hw = body_station(x)
            path.append((x, s * 0.30 * hw, half[1][1] + 0.008))
        add_tube(bk, path, [(0.0065, 0.0028)] * len(path), "Paint",
                 seg=6, normal_hint=(0, 0, 1))
    path = [(2.205, lerp(-0.50, 0.50, i / 10),
             0.672 - 0.018 * (abs(lerp(-1, 1, i / 10)) ** 2))
            for i in range(11)]
    add_tube(bk, path, [(0.0038, 0.002)] * len(path), "Trim",
             seg=6, normal_hint=(0, 0, 1), color=(0.3, 0.3, 0.3))
    # trunk shut line
    for side in (1, -1):
        s = float(side)
        path = [(lerp(-1.80, -2.26, i / 8), s * 0.585,
                 lerp(0.962, 0.982, i / 8)) for i in range(9)]
        add_tube(bk, path, [(0.0038, 0.002)] * len(path), "Trim",
                 seg=6, normal_hint=(0, 0, 1), color=(0.3, 0.3, 0.3))
    # hood vents: a dark recess sunk into the hood skin with five thin
    # angled carbon louvers standing in it, either side of the bulge.
    # The old wide grey slab sat proud of the surface and read as trim
    # glued on top of the paint.
    for side in (1, -1):
        s = float(side)
        add_rounded_box(bk, (1.42, s * 0.400, 0.786),
                        (0.43, 0.175, 0.030), 0.010, "Trim",
                        euler=(0, 0.06, 0), seg=3, color=(0.09, 0.09, 0.10))
        for k in range(5):
            x = 1.575 - k * 0.082
            z = 0.794 + (1.42 - x) * 0.06
            add_box(bk, (x, s * 0.400, z), (0.052, 0.148, 0.005),
                    "Carbon", euler=(0, 0.42, 0), color=(0.65, 0.65, 0.68))
    # cowl vent slots at the windshield base
    for side in (1, -1):
        s = float(side)
        add_rounded_box(bk, (0.99, s * 0.30, 0.860), (0.16, 0.34, 0.014),
                        0.006, "Trim", euler=(0, 0.18, 0), seg=2,
                        color=(0.35, 0.35, 0.35))

def build_front_fascia(bk, P, lamp_bk=None):
    """Painted bumper with a recessed curved intake cavity.

    The previous fascia was a flat black mask across the whole nose:
    one vertical mesh panel, two full width flat louver blades tilted
    at the sun, a full width bar and flat fins. Every face shared a
    normal, so sun and warm ground reflection summed into a single
    gold slatted panel in game however dark the diffuse was. This
    rebuild keeps the bumper painted, wraps the mesh in plan view,
    segments the blades so each segment shades differently and sits
    in shadow under the brow, and recesses the fins behind the mesh.
    No large flat sheet faces the sun or the garage camera.
    """
    def intake_x(y, z):
        # plan wrap plus slight rake: top of the opening sits back
        return 2.352 - 0.115 * (abs(y) / 0.67) ** 2.4 - 0.030 * ((z - 0.235) / 0.24)
    # deep cavity core behind the mesh, curved to match, near black
    rows = []
    for i in range(17):
        y = lerp(-0.68, 0.68, i / 16)
        row = []
        for j in range(5):
            z = lerp(0.215, 0.495, j / 4)
            row.append(((intake_x(y, z) - 0.085, y, z),
                        (y * 2.0, z * 2.0), (0.10, 0.10, 0.11)))
        rows.append(row)
    bk.grid(rows, "Trim")
    bk.grid(rows, "Trim", flip=True)
    # radiator hint deep in the cavity: two dark horizontal cores
    for z in (0.300, 0.410):
        add_box(bk, (2.255, 0, z), (0.030, 1.05, 0.070), "Trim",
                color=(0.22, 0.23, 0.25))
    # curved honeycomb mesh, recessed behind the bumper face
    rows = []
    for i in range(25):
        y = lerp(-0.67, 0.67, i / 24)
        row = []
        for j in range(5):
            z = lerp(0.235, 0.475, j / 4)
            row.append(((intake_x(y, z) - 0.028, y, z),
                        ((y + 0.67) * 4.5, (z - 0.235) * 4.5), (1, 1, 1)))
        rows.append(row)
    bk.grid(rows, "Grille")
    bk.grid(rows, "Grille", flip=True)
    # segmented louver blades in front of the mesh, angled down so
    # their top faces sit in shadow; five segments per blade follow
    # the plan wrap, so no blade is one specular sheet
    for z in (0.452, 0.355, 0.262):
        for k in range(5):
            y = lerp(-0.53, 0.53, k / 4)
            yaw = -0.42 * (y / 0.67)
            add_box(bk, (intake_x(y, z) - 0.012, y, z),
                    (0.040, 0.255, 0.010), "Trim",
                    euler=(0, 0.55, yaw), color=(0.16, 0.16, 0.17))
    # vertical fins recessed behind the mesh, dark, thin
    for y in (-0.51, -0.34, -0.17, 0.0, 0.17, 0.34, 0.51):
        add_box(bk, (intake_x(y, 0.355) - 0.055, y, 0.355),
                (0.030, 0.012, 0.20), "Trim", color=(0.14, 0.14, 0.15))
    # intake frame lip: tube following the curved opening outline,
    # carbon brow on top, painted sill below is the bumper shell
    outline = []
    for i in range(13):
        y = lerp(-0.685, 0.685, i / 12)
        outline.append((intake_x(y, 0.492) + 0.004, y, 0.492))
    for i in range(12, -1, -1):
        y = lerp(-0.685, 0.685, i / 12)
        outline.append((intake_x(y, 0.218) + 0.004, y, 0.218))
    add_tube(bk, outline + [outline[0]],
             [(0.013, 0.008)] * (len(outline) + 1), "Carbon",
             seg=8, normal_hint=(1, 0, 0), color=(0.55, 0.55, 0.58))
    # upper grille slot: small, recessed, curved, on the painted nose
    rows = []
    for i in range(13):
        y = lerp(-0.31, 0.31, i / 12)
        row = []
        for j in range(3):
            z = lerp(0.545, 0.600, j / 2)
            x = 2.352 - 0.055 * (abs(y) / 0.31) ** 2.2 - 0.55 * (z - 0.545)
            row.append(((x, y, z), ((y + 0.31) * 5.0, (z - 0.545) * 5.0),
                        (1, 1, 1)))
        rows.append(row)
    bk.grid(rows, "Grille")
    bk.grid(rows, "Grille", flip=True)
    add_rounded_box(bk, (2.300, 0, 0.572), (0.07, 0.66, 0.085), 0.024,
                    "Trim", seg=3, color=(0.16, 0.16, 0.17))
    # original kite emblem, dark metal, small
    add_box(bk, (2.356, 0, 0.572), (0.014, 0.038, 0.038), "Metal",
            euler=(math.pi / 4, 0, 0), color=(0.55, 0.56, 0.60))
    add_box(bk, (2.360, 0, 0.572), (0.008, 0.020, 0.020), "Carbon",
            euler=(math.pi / 4, 0, 0), color=(0.6, 0.6, 0.62))
    # corner brake ducts: recessed mesh over a dark core, one shadowed
    # fin, small canard under the corner. Painted bumper wraps around
    # them, so the corners read as body, not black mask.
    for side in (1, -1):
        s = float(side)
        duct_pts = [(2.290, 0.600, 0.492, 0.238), (2.248, 0.722, 0.488, 0.244),
                    (2.158, 0.838, 0.472, 0.258)]
        for k in range(2):
            (x1, y1, zt1, zb1) = duct_pts[k]
            (x2, y2, zt2, zb2) = duct_pts[k + 1]
            corners = [(x1, s * y1, zt1), (x2, s * y2, zt2),
                       (x2, s * y2, zb2), (x1, s * y1, zb1)]
            backing = [(x - 0.045, y, z) for (x, y, z) in corners]
            add_quad(bk, backing, "Trim", color=(0.05, 0.05, 0.06))
            add_quad(bk, corners, "Grille", uv_repeat=(1.6, 2.6))
        add_box(bk, (2.232, s * 0.718, 0.365), (0.055, 0.225, 0.011),
                "Trim", euler=(0, 0.45, -s * 0.27),
                color=(0.18, 0.18, 0.19))
        add_box(bk, (2.215, s * 0.825, 0.295), (0.17, 0.085, 0.008),
                "Carbon", euler=(s * 0.14, 0, -s * 0.20),
                color=(0.55, 0.55, 0.58))
        add_box(lamp_bk or bk, (2.215, s * 0.878, 0.485),
                (0.048, 0.008, 0.012), "AmberLens", euler=(0, 0, -s * 0.34))
    # carbon splitter tucked under the bumper, dark vertex value so it
    # does not reflect as a grey shelf, with two small fences
    poly = [(2.362, 0.52), (2.340, 0.78), (2.18, 0.885), (1.94, 0.875),
            (1.90, 0.64), (1.90, -0.64), (1.94, -0.875), (2.18, -0.885),
            (2.340, -0.78), (2.362, -0.52)]
    add_prism(bk, poly, (0, 0, 0.072), (1, 0, 0), (0, 1, 0), (0, 0, 1),
              0.018, "Carbon", uv_scale=2.5)
    for side in (1, -1):
        s = float(side)
        add_box(bk, (2.26, s * 0.78, 0.122), (0.17, 0.010, 0.052),
                "Carbon", euler=(0, 0, -s * 0.22), color=(0.5, 0.5, 0.53))
        add_cylinder(bk, (2.335, s * 0.40, 0.095), (2.322, s * 0.40, 0.205),
                     0.005, 0.005, "Metal", seg=8, color=(0.5, 0.5, 0.53))
    # recessed tow eye in the intake sill, offset like a track car
    add_torus(bk, (2.345, -0.30, 0.205), 0.024, 0.0055, "Metal",
              axis=(1, 0, 0), seg=20, tube_seg=6, color=(0.5, 0.5, 0.53))

def build_rear_fascia(bk, B, P):
    # carbon ducktail lip on the deck edge, under the wing
    add_box(bk, (-2.318, 0, 0.978), (0.10, 1.16, 0.013), "Carbon",
            euler=(0, 0.22, 0))
    # bumper sculpt crease wrapping the rear face, so the fascia is not
    # one flat vertical wall between the lamps and the valance
    crease = []
    for i in range(17):
        y = lerp(-0.76, 0.76, i / 16)
        crease.append((-2.368 + 0.075 * (y / 0.76) ** 2, y,
                       0.685 - 0.016 * (y / 0.76) ** 2))
    add_tube(bk, crease, [(0.005, 0.0022)] * len(crease), "Paint", seg=6,
             normal_hint=(-1, 0, 0.25), color=(0.96, 0.96, 0.96))
    # tail pocket: curved dark band sunk behind the lamp rings so the
    # rear face has a shadow register instead of rings on flat paint
    rows = []
    for i in range(17):
        y = lerp(-0.80, 0.80, i / 16)
        row = []
        for j in range(4):
            z = lerp(0.748, 0.892, j / 3)
            x = -2.352 + 0.085 * (abs(y) / 0.80) ** 2.2 + 0.10 * (z - 0.82)
            row.append(((x, y, z), (y * 2.0, z * 2.0), (0.30, 0.30, 0.32)))
        rows.append(row)
    bk.grid(rows, "Trim")
    bk.grid(rows, "Trim", flip=True)
    # plate in a deep recess with a carbon frame and a slim plate light;
    # the plate face sits behind the bumper surface so chase light rakes
    # across the recess lip instead of blowing the plate blank
    add_rounded_box(bk, (-2.332, 0, 0.585), (0.055, 0.60, 0.21), 0.02,
                    "Trim", seg=2, color=(0.42, 0.42, 0.45))
    add_panel(B["reverse"], (-2.362, 0, 0.585), 0.52, 0.145, "Plate",
              euler=(0, 0, math.pi))
    for (dy, dz, sy, sz) in ((0, 0.082, 0.545, 0.014), (0, -0.082, 0.545, 0.014),
                             (0.268, 0, 0.014, 0.150), (-0.268, 0, 0.014, 0.150)):
        add_box(bk, (-2.366, dy, 0.585 + dz), (0.012, sy, sz), "Carbon",
                color=(0.70, 0.70, 0.73))
    add_box(B["reverse"], (-2.360, 0, 0.684), (0.016, 0.22, 0.011),
            "ReverseLens")
    # lower valance and reflectors
    add_rounded_box(bk, (-2.332, 0, 0.410), (0.095, 1.52, 0.145), 0.04,
                    "Trim", seg=3, color=(0.34, 0.34, 0.37))
    for side, key in ((1, "brake_l"), (-1, "brake_r")):
        s = float(side)
        add_box(B[key], (-2.368, s * 0.71, 0.435), (0.018, 0.12, 0.026),
                "TailLens")
        # corner extraction vent: recessed slot with carbon fins
        # wrapping the bumper corner above the diffuser
        add_rounded_box(bk, (-2.312, s * 0.838, 0.560),
                        (0.048, 0.062, 0.175), 0.016, "Trim",
                        euler=(0, 0, s * 0.18), seg=2,
                        color=(0.26, 0.26, 0.29))
        for vz in (0.510, 0.560, 0.610):
            add_box(bk, (-2.336, s * 0.845, vz), (0.026, 0.048, 0.011),
                    "Carbon", euler=(0, 0.25, s * 0.18),
                    color=(0.55, 0.55, 0.59))
    # diffuser: angled carbon panel, vertical fins, metal trailing edge
    poly = [(-1.90, 0.115), (-2.415, 0.265), (-2.428, 0.320),
            (-2.00, 0.175)]
    add_prism(bk, poly, (0, -0.72, 0), (1, 0, 0), (0, 0, 1), (0, 1, 0),
              1.44, "Carbon", uv_scale=2.5)
    fin = [(-1.98, 0.128), (-2.422, 0.255), (-2.428, 0.305),
           (-2.06, 0.165)]
    for y in (-0.54, -0.27, 0.0, 0.27, 0.54):
        add_prism(bk, fin, (0, y - 0.007, 0), (1, 0, 0), (0, 0, 1),
                  (0, 1, 0), 0.014, "Carbon", uv_scale=2.5)
    add_box(bk, (-2.424, 0, 0.318), (0.014, 1.40, 0.012), "Metal",
            color=(0.55, 0.55, 0.58))
    # quad exhaust tips, rolled lip, dark inner bore
    for y in (0.515, 0.662, -0.515, -0.662):
        profile = [(0.0585, 0.075), (0.0585, -0.045), (0.0645, -0.068),
                   (0.0630, -0.082), (0.0535, -0.084), (0.0505, -0.035),
                   (0.015, -0.030)]
        add_lathe_x(bk, profile, "Metal", seg=P["lamp_seg"],
                    center=(-2.345, y, 0.355), color=(0.72, 0.70, 0.72))
        add_disc(bk, (-2.382, y, 0.355), 0.050, "Trim", axis=(-1, 0, 0),
                 seg=20, color=(0.07, 0.07, 0.07))

def build_wing(bk, P, body_bk=None):
    # airfoil sections lofted across the span, slight taper and sweep
    def section_pts(chord, thick=0.115):
        pts = []
        n = 14
        for i in range(n + 1):  # upper surface, leading to trailing
            t = i / n
            yt = 5 * thick * (0.2969 * math.sqrt(max(t, 1e-6)) -
                              0.1260 * t - 0.3516 * t * t +
                              0.2843 * t ** 3 - 0.1015 * t ** 4)
            camber = -0.028 * math.sin(math.pi * t)  # inverted: downforce
            pts.append((lerp(0.5, -0.5, t) * chord, (yt + camber) * chord))
        for i in range(n - 1, 0, -1):  # lower surface back
            t = i / n
            yt = 5 * thick * (0.2969 * math.sqrt(max(t, 1e-6)) -
                              0.1260 * t - 0.3516 * t * t +
                              0.2843 * t ** 3 - 0.1015 * t ** 4)
            camber = -0.028 * math.sin(math.pi * t)
            pts.append((lerp(0.5, -0.5, t) * chord, (-yt + camber) * chord))
        return pts
    rows = []
    n_span = P["wing_span_seg"]
    ang = math.radians(9.0)
    for i in range(n_span + 1):
        f = lerp(-1, 1, i / n_span)
        y = f * 0.735
        chord = 0.302 * (1.0 - 0.10 * abs(f) ** 2)
        cx = -2.205 - 0.035 * abs(f) ** 2
        cz = 1.200 + 0.016 * abs(f) ** 2
        row = []
        for (px, pz) in section_pts(chord):
            x = cx + px * math.cos(ang) - pz * math.sin(ang)
            z = cz + px * math.sin(ang) + pz * math.cos(ang)
            row.append(((x, y, z), (y * 2.5, px * 2.5), (1, 1, 1)))
        rows.append(row)
    bk.grid(rows, "Carbon", wrap_cols=True)
    for row in (rows[0], rows[-1]):
        idx = [bk.v(p[0], p[2]) for p in row]
        ci = bk.v(tuple(sum(p[0][k] for p in row) / len(row)
                        for k in range(3)))
        for j in range(len(idx)):
            bk.face((ci, idx[j], idx[(j + 1) % len(idx)]), "Carbon")
    # Gurney flap on the trailing edge
    add_box(bk, (-2.360, 0, 1.186), (0.009, 1.45, 0.022), "Carbon",
            euler=(0, -0.16, 0))
    # endplates sized to the airfoil, not slabs: about 12 cm tall with a
    # swept leading edge, a small outer finlet and a painted pinstripe
    # on the outer face (written to the body bucket, which already
    # carries Paint, so the wing node stays a single primitive)
    plate = [(-2.032, 1.162), (-2.062, 1.236), (-2.252, 1.250),
             (-2.380, 1.220), (-2.384, 1.154), (-2.220, 1.130),
             (-2.072, 1.134)]
    for side in (1, -1):
        s = float(side)
        add_prism(bk, plate, (0, s * 0.735 - 0.006, 0), (1, 0, 0),
                  (0, 0, 1), (0, 1, 0), 0.012, "Carbon", uv_scale=2.5)
        add_box(bk, (-2.325, s * 0.760, 1.150), (0.14, 0.034, 0.008),
                "Carbon", euler=(s * 0.12, -0.10, 0))
        if body_bk is not None:
            add_box(body_bk, (-2.212, s * 0.748, 1.192),
                    (0.255, 0.006, 0.017), "Paint", euler=(0, -0.055, 0))
    # swan neck mounts from the deck to the airfoil underside
    for side in (1, -1):
        s = float(side)
        path = catmull_points([
            (-1.97, s * 0.32, 0.972), (-2.01, s * 0.32, 1.045),
            (-2.08, s * 0.32, 1.120), (-2.16, s * 0.32, 1.180)],
            samples_per_seg=7)
        radii = [(0.046, 0.012)] * len(path)
        add_tube(bk, path, radii, "Carbon", seg=P["tube_seg"],
                 normal_hint=(0, s, 0))
        add_rounded_box(bk, (-1.97, s * 0.32, 0.970), (0.15, 0.075, 0.024),
                        0.012, "Carbon", euler=(0, 0.06, 0), seg=3)
        for dx in (-0.055, 0.055):
            add_cylinder(bk, (-1.97 + dx, s * 0.32, 0.982),
                         (-1.97 + dx, s * 0.32, 0.992), 0.008, 0.008,
                         "Carbon", seg=8, color=(0.4, 0.4, 0.42))


def build_headlights(bk, P):
    """Flush wedge lamp assemblies following the front corner surface.
    Depth is the whole point: a dark housing plate sunk behind a bezel
    frame that follows the lamp outline, twin projectors recessed in
    deep reflector cups behind a clear lens shell that stands proud of
    the housing, and a DRL blade (flat, straight, wide) along the top
    edge instead of a thin glowing tube that reads as a squiggle."""
    seg = P["lamp_seg"]
    for side in (1, -1):
        s = float(side)
        top_edge = [(2.348, s * 0.405, 0.712), (2.332, s * 0.640, 0.738),
                    (2.240, s * 0.872, 0.762), (2.075, s * 0.932, 0.792),
                    (1.915, s * 0.942, 0.788)]
        bot_edge = [(2.348, s * 0.425, 0.588), (2.332, s * 0.660, 0.606),
                    (2.246, s * 0.882, 0.645), (2.090, s * 0.938, 0.695),
                    (1.930, s * 0.944, 0.735)]
        top = catmull_points(top_edge, samples_per_seg=6)
        bot = catmull_points(bot_edge, samples_per_seg=6)
        n = min(len(top), len(bot))
        top, bot = top[:n], bot[:n]
        # housing plate sunk back, tinted lens shell bowed proud of
        # it. Housing vertex colour is dark: at the old 0.62 grey the
        # whole lamp read as a bright plate behind the projectors.
        for (mat, bow, col, inset) in (("Trim", 0.002, (0.85, 0.92, 1.05), -0.010),
                                       ("LampLens", 0.008, (0.62, 0.72, 0.86), 0.010)):
            rows = []
            for i in range(n):
                t = i / (n - 1)
                out = vnorm((lerp(1.0, 0.12, t), s * lerp(0.12, 1.0, t), 0))
                row = []
                for j in range(5):
                    f = j / 4
                    p = tuple(lerp(bot[i][k], top[i][k], f) for k in range(3))
                    p = vadd(p, vscale(out, bow * math.sin(math.pi * f) + inset))
                    row.append((p, (t * 2, f), col))
                rows.append(row)
            bk.grid(rows, mat, flip=(side < 0))
            if mat == "Trim":
                bk.grid(rows, mat, flip=(side >= 0))
        # bezel frame following the lamp outline, standing between the
        # housing and the lens so the assembly has a hard designed edge
        outline = top[::2] + list(reversed(bot[::2]))
        outline = [vadd(p, (0.004, s * 0.002, 0)) for p in outline]
        add_tube(bk, outline + [outline[0]],
                 [(0.0085, 0.005)] * (len(outline) + 1), "Trim",
                 seg=8, normal_hint=(0.55, s * 0.8, 0.2),
                 color=(0.26, 0.27, 0.30))
        # Twin projectors plus outer auxiliary, set 18 mm deeper than
        # before in dark Trim cups. Cup and bezel were Metal, but
        # runtime restates Metal satin grey with vertex colour off, so
        # every ring rendered as a bright target. Trim keeps the
        # authored dark value. No emissive ring around the pupil: the
        # DRL blade is the only lit signature in the lamp.
        for (y, z, r, cx) in ((0.532, 0.642, 0.046, 2.318),
                              (0.705, 0.654, 0.043, 2.310),
                              (0.852, 0.690, 0.030, 2.222)):
            profile = [(r * 0.38, -0.098), (r * 0.86, -0.048),
                       (r * 1.05, -0.010), (r * 1.03, 0.006)]
            add_lathe_x(bk, profile, "Trim", seg=seg,
                        center=(cx, s * y, z), color=(1.15, 1.22, 1.35))
            add_torus(bk, (cx + 0.008, s * y, z), r * 1.0, 0.0055,
                      "Trim", axis=(1, 0, 0), seg=seg, tube_seg=8,
                      color=(0.30, 0.32, 0.36))
            add_ellipsoid(bk, (cx + 0.002, s * y, z),
                          (0.013, r * 0.72, r * 0.72), "LampLens",
                          seg=max(12, seg - 6), rings=10,
                          color=(0.45, 0.58, 0.78))
            add_torus(bk, (cx + 0.006, s * y, z), r * 0.42, 0.0028,
                      "DRL", axis=(1, 0, 0), seg=seg, tube_seg=6)
            add_ellipsoid(bk, (cx - 0.008, s * y, z),
                          (0.012, r * 0.34, r * 0.34), "Trim",
                          seg=12, rings=8, color=(0.05, 0.06, 0.08))
        # DRL blade inside the top edge, shortened to the inner two
        # thirds of the lamp and thinned: the full length blade read
        # as a long white slash wrapping the corner. Tapered ends.
        blade_src = [vadd(p, (0.004, -s * 0.006, -0.026))
                     for p in top_edge]
        blade_full = catmull_points(blade_src, samples_per_seg=8)
        lo = int(len(blade_full) * 0.06)
        hi = int(len(blade_full) * 0.52)
        blade = blade_full[lo:hi]
        radii = []
        for i in range(len(blade)):
            taper = math.sin(math.pi * (i + 0.5) / len(blade)) ** 0.45
            radii.append((0.0075 * taper, 0.0030 * taper))
        add_tube(bk, blade, radii, "DRL",
                 seg=8, normal_hint=(0.35, s * 0.9, 0.3))
        # indicator blade along the lower outer edge
        path = [vadd(p, (0.006, -s * 0.002, 0.016)) for p in bot[15::2]]
        add_tube(bk, path, [(0.0034, 0.0019)] * len(path), "AmberLens",
                 seg=8, normal_hint=(0.4, s * 0.85, 0.2))

def build_taillights(B, P):
    """Quad ring tail lamps in individual circular pockets on the body
    colour fascia, linked by one slim dark blade. No rectangular
    housing slab: each lamp is a recessed dark pocket disc, a bezel
    ring, a deep cup, an outer LED ring, an inner ring and a dark
    centre with a red core, all behind a flattened clear lens."""
    seg = P["lamp_seg"]
    for side, key in ((1, "brake_l"), (-1, "brake_r")):
        bk = B[key]
        s = float(side)
        # slim linking blade recessed behind the pockets
        add_rounded_box(bk, (-2.346, s * 0.290, 0.822),
                        (0.026, 0.60, 0.042), 0.012, "Trim",
                        seg=2, color=(0.52, 0.52, 0.55))
        for (y, r) in ((0.465, 0.068), (0.685, 0.064)):
            # Deep pocket: bezel ring proud of the fascia, cup wall
            # falling back to a dark floor, LED rings and core set
            # behind the bezel plane, lens dome only just flush. The
            # old rings sat ahead of the fascia and read as stickers.
            add_disc(bk, (-2.344, s * y, 0.822), r * 1.24, "Trim",
                     axis=(-1, 0, 0), seg=seg, color=(0.20, 0.20, 0.22))
            add_torus(bk, (-2.364, s * y, 0.822), r * 1.14, 0.0095,
                      "Trim", axis=(1, 0, 0), seg=seg, tube_seg=8,
                      color=(0.34, 0.35, 0.38))
            profile = [(r * 0.52, 0.095), (r * 0.94, 0.042),
                       (r * 1.06, -0.004), (r * 1.03, -0.016)]
            add_lathe_x(bk, profile, "Trim", seg=seg,
                        center=(-2.350, s * y, 0.822),
                        color=(0.18, 0.18, 0.20))
            add_torus(bk, (-2.358, s * y, 0.822), r * 0.85, 0.0100,
                      "TailLens", axis=(1, 0, 0), seg=seg, tube_seg=10)
            add_torus(bk, (-2.361, s * y, 0.822), r * 0.55, 0.0052,
                      "TailLens", axis=(1, 0, 0), seg=seg, tube_seg=8)
            add_disc(bk, (-2.356, s * y, 0.822), r * 0.50, "Trim",
                     axis=(-1, 0, 0), seg=24, color=(0.12, 0.12, 0.14))
            add_ellipsoid(bk, (-2.358, s * y, 0.822),
                          (0.010, r * 0.30, r * 0.30), "TailLens",
                          seg=max(12, seg - 8), rings=10,
                          color=(0.85, 0.85, 0.85))
            add_ellipsoid(bk, (-2.356, s * y, 0.822),
                          (0.011, r * 1.02, r * 1.02), "LampLens",
                          seg=max(14, seg - 6), rings=10,
                          color=(0.70, 0.62, 0.66))
    # reverse lamp strip in the linking blade and inner ring centres
    bk = B["reverse"]
    add_rounded_box(bk, (-2.352, 0, 0.822), (0.030, 0.34, 0.055), 0.014,
                    "Trim", seg=2, color=(0.50, 0.50, 0.53))
    add_panel(bk, (-2.370, 0, 0.822), 0.28, 0.032, "ReverseLens",
              euler=(0, 0, math.pi))
    for side in (1, -1):
        add_disc(bk, (-2.363, side * 0.465, 0.822), 0.014,
                 "ReverseLens", axis=(-1, 0, 0), seg=16)

def build_seat(bk, y_center, P):
    detail = P["detail"]
    # base cushion with bolstered section, waterfall front edge
    rows = []
    cols_y = [-0.265, -0.205, -0.105, 0.0, 0.105, 0.205, 0.265]
    cols_z = [0.585, 0.652, 0.612, 0.600, 0.612, 0.652, 0.585]
    for i in range(9):
        t = i / 8
        x = lerp(0.30, -0.36, t)
        lift = 0.028 * math.sin(math.pi * clamp(t * 1.15, 0, 1)) \
            - 0.05 * smoothstep((t - 0.82) / 0.18)
        if t < 0.12:
            lift -= 0.075 * (1 - t / 0.12) ** 2  # waterfall
        row = []
        for (dy, z) in zip(cols_y, cols_z):
            row.append(((x, y_center + dy, z + lift),
                        (x * 1.6, dy * 1.6), (1, 1, 1)))
        rows.append(row)
    bk.grid(rows, "Leather", flip=True)
    add_rounded_box(bk, (-0.03, y_center, 0.535), (0.68, 0.50, 0.13),
                    0.045, "Interior", seg=3)
    # suede centre insert
    rows = []
    for i in range(7):
        t = i / 6
        x = lerp(0.24, -0.32, t)
        row = [((x, y_center + dy, 0.612 + 0.02 * math.sin(math.pi * t)
                 - 0.012 * (abs(dy) / 0.13) ** 2),
                (x * 1.6, dy * 1.6), (0.60, 0.60, 0.65))
               for dy in (-0.13, -0.065, 0.0, 0.065, 0.13)]
        rows.append(row)
    bk.grid(rows, "Fabric", flip=True)
    # backrest: lofted closed sections up a reclined spine, bolstered face
    spine = []
    for i in range(11):
        t = i / 10
        x = -0.335 - 0.30 * t - 0.035 * math.sin(math.pi * t)
        z = 0.60 + 0.565 * t
        width = lerp(0.275, 0.185, smoothstep((t - 0.55) / 0.45))
        thick = lerp(0.085, 0.058, t)
        spine.append((x, z, width, thick, t))
    rows = []
    n_loop = 18
    for (x, z, width, thick, t) in spine:
        row = []
        for j in range(n_loop):
            a = 2 * math.pi * j / n_loop
            # superellipse section: u across (Y), v thickness (X)
            ca, sa = math.cos(a), math.sin(a)
            u = width * math.copysign(abs(ca) ** 0.72, ca)
            v = thick * math.copysign(abs(sa) ** 0.72, sa)
            if v > 0:  # front face: bolster wings wrap forward at edges
                v += 0.055 * (abs(u) / max(width, 1e-6)) ** 3 * (1 - t * 0.55)
                v -= 0.016 * math.exp(-((u / 0.09) ** 2))  # spine channel
            row.append(((x + v, y_center + u, z),
                        (u * 1.6, t * 1.8), (1, 1, 1)))
        rows.append(row)
    bk.grid(rows, "Leather", wrap_cols=True)
    # top cap
    top = rows[-1]
    ci = bk.v(tuple(sum(p[0][k] for p in top) / len(top) for k in range(3)))
    ring = [bk.v(p[0]) for p in top]
    for j in range(len(ring)):
        bk.face((ci, ring[j], ring[(j + 1) % len(ring)]), "Leather")
    if detail >= 1:
        # harness slots and red harness straps
        for dy in (-0.085, 0.085):
            add_rounded_box(bk, (-0.628, y_center + dy, 1.085),
                            (0.05, 0.075, 0.028), 0.01, "Trim", seg=2,
                            euler=(0, -0.42, 0), color=(0.25, 0.25, 0.25))
            path = catmull_points([
                (-0.645, y_center + dy, 1.10), (-0.545, y_center + dy, 0.94),
                (-0.435, y_center + dy * 0.8, 0.76),
                (-0.30, y_center + dy * 0.35, 0.635)], samples_per_seg=6)
            add_ribbon(bk, path, 0.052, "Fabric",
                       [(0, 1, 0)] * len(path), color=(1.0, 0.20, 0.18))
        add_rounded_box(bk, (-0.285, y_center, 0.635), (0.055, 0.075, 0.03),
                        0.01, "Metal", seg=2)
        # rails and side trim
        for dy in (-0.17, 0.17):
            add_box(bk, (-0.02, y_center + dy, 0.475), (0.55, 0.045, 0.035),
                    "Metal", color=(0.5, 0.5, 0.52))
        add_rounded_box(bk, (-0.05, y_center + 0.265, 0.55),
                        (0.42, 0.035, 0.11), 0.015, "Interior", seg=2)
        # shoulder wing pads and a red buckle stalk, visible over
        # the shoulder from the cockpit eye and through the glass
        for dy in (-0.185, 0.185):
            add_rounded_box(bk, (-0.565, y_center + dy, 1.005),
                            (0.10, 0.085, 0.24), 0.032, "Leather",
                            euler=(0, -0.42, 0), seg=3)
        add_box(bk, (-0.30, y_center + 0.24, 0.66), (0.035, 0.045, 0.09),
                "Fabric", euler=(0, -0.25, 0), color=(1.0, 0.18, 0.16))

def build_interior(bk, P):
    detail = P["detail"]
    # carpet floor and mats over the painted tub
    add_box(bk, (0.02, 0, 0.512), (1.78, 1.42, 0.028), "Interior",
            color=(0.42, 0.42, 0.45))
    for side in (1, -1):
        add_rounded_box(bk, (0.52, side * 0.38, 0.532), (0.52, 0.44, 0.016),
                        0.008, "Fabric", seg=2, color=(0.5, 0.5, 0.55))
    # dashboard: lofted across the width with a driver cowl hump, a
    # passenger dip, wrapped ends and a concave knee recess. The old
    # straight loft with 12 mm crown read as one slab from the eye;
    # profile height and depth now vary across the width so brow,
    # face and lower panel shade as separate surfaces.
    profile = [(0.88, 0.78), (0.86, 0.885), (0.70, 0.925), (0.555, 0.905),
               (0.505, 0.855), (0.475, 0.785), (0.490, 0.715),
               (0.60, 0.66), (0.78, 0.66)]
    rows = []
    n_y = 21 if detail >= 1 else 11
    for i in range(n_y):
        f = lerp(-1, 1, i / (n_y - 1))
        y = f * 0.79
        tuck = 0.14 * smoothstep((abs(f) - 0.80) / 0.20)
        hump = 0.028 * math.exp(-(((y - 0.385) / 0.23) ** 2))
        dip = -0.014 * math.exp(-(((y + 0.42) / 0.30) ** 2))
        row = []
        for j, (x, z) in enumerate(profile):
            lift = (hump + dip) if j <= 3 else (hump + dip) * 0.35
            xx = x - tuck * (0.45 if z > 0.88 else 0.20)
            # face points bow toward the occupants at the centre and
            # fall back at the ends, so the face is a curve in plan
            if 3 <= j <= 6:
                xx -= 0.055 * (f * f)
            row.append(((xx, y, z + lift), (y * 1.4, x * 1.4), (1, 1, 1)))
        rows.append(row)
    bk.grid(rows, "Leather",
            mat_fn=lambda i, j: "Leather" if j < 3 else "Interior",
            flip=True)
    # stitch line following the brow curve and cowl hump
    path = []
    for i in range(17):
        y = lerp(-0.70, 0.70, i / 16)
        z = 0.912 + 0.028 * math.exp(-(((y - 0.385) / 0.23) ** 2)) \
            - 0.014 * math.exp(-(((y + 0.42) / 0.30) ** 2))
        path.append((0.565 - 0.04 * (y / 0.79) ** 2, y, z))
    add_tube(bk, path, 0.0028, "Fabric", seg=5, color=(1.0, 0.84, 0.64))
    # layered dash face: passenger brow pad, segmented dark trim band
    # following the plan curve with a metal pinstripe under it,
    # defroster slots on top, glovebox seam and latch. Segmented, not
    # one 1.50 m box: a single flat band was a specular sheet.
    add_rounded_box(bk, (0.500, -0.42, 0.868), (0.055, 0.60, 0.065),
                    0.024, "Leather", euler=(0, -0.18, 0), seg=3)
    for k in range(5):
        y = lerp(-0.60, 0.60, k / 4)
        x = 0.472 - 0.055 * (y / 0.75) ** 2
        add_rounded_box(bk, (x, y, 0.822 - 0.008 * (y / 0.75) ** 2),
                        (0.028, 0.315, 0.046), 0.012, "Trim",
                        euler=(0, -0.10, -0.22 * y), seg=2,
                        color=(0.50, 0.50, 0.54))
        add_box(bk, (x - 0.006, y, 0.792 - 0.008 * (y / 0.75) ** 2),
                (0.012, 0.315, 0.007), "Metal",
                euler=(0, -0.10, -0.22 * y), color=(0.75, 0.75, 0.79))
    # dash end cheeks wrapping into the door cards
    for side in (1, -1):
        add_rounded_box(bk, (0.52, side * 0.775, 0.80), (0.30, 0.075, 0.25),
                        0.035, "Interior", euler=(0, 0, side * 0.30), seg=3)
    if detail >= 1:
        for k in range(9):
            add_box(bk, (0.79, -0.56 + k * 0.14, 0.905),
                    (0.085, 0.075, 0.006), "Trim", euler=(0, 0.28, 0),
                    color=(0.30, 0.30, 0.33))
        seam = [(0.472, -0.70, 0.758), (0.466, -0.42, 0.768),
                (0.472, -0.15, 0.758)]
        add_tube(bk, catmull_points(seam, samples_per_seg=6), 0.0026,
                 "Trim", seg=5, color=(0.22, 0.22, 0.25))
        add_box(bk, (0.462, -0.42, 0.780), (0.014, 0.085, 0.016),
                "Metal", color=(0.7, 0.7, 0.73))
    # centre screen integrated low in the dash brow: top edge below
    # the cowl line so it stops filling the cockpit frame as a blank
    # card. Filled authored UI texture, see build_textures.
    add_box(bk, (0.535, 0, 0.845), (0.040, 0.090, 0.070), "Trim",
            euler=(0, -0.16, 0), color=(0.35, 0.35, 0.38))
    add_rounded_box(bk, (0.500, 0, 0.902), (0.042, 0.335, 0.178), 0.016,
                    "Trim", euler=(0, -0.16, 0), seg=3,
                    color=(0.30, 0.30, 0.33))
    add_panel(bk, (0.458, 0, 0.904), 0.305, 0.152, "Screen",
              euler=(0, -0.16, math.pi))
    add_box(bk, (0.478, 0, 0.805), (0.012, 0.28, 0.009), "Metal",
            euler=(0, -0.16, 0), color=(0.75, 0.75, 0.79))
    # instrument cluster under the cowl hump: deep hood, bezel, and a
    # display reading the gauge window of the screen texture, flanked
    # by two physical gauge rings
    add_rounded_box(bk, (0.585, 0.385, 0.935), (0.22, 0.36, 0.060), 0.03,
                    "Leather", euler=(0, -0.10, 0), seg=3)
    add_rounded_box(bk, (0.495, 0.385, 0.905), (0.028, 0.305, 0.135),
                    0.012, "Trim", euler=(0, -0.22, 0), seg=2,
                    color=(0.26, 0.26, 0.29))
    add_panel(bk, (0.464, 0.385, 0.907), 0.260, 0.108, "Screen",
              euler=(0, -0.22, math.pi),
              uv_repeat=(0.32, 0.62), uv_offset=(0.648, 0.20))
    if detail >= 1:
        for gy in (0.292, 0.478):
            add_torus(bk, (0.462, gy, 0.907), 0.033, 0.0042, "Metal",
                      axis=(1, 0, 0), seg=24, tube_seg=6,
                      color=(0.8, 0.8, 0.83))
    # vents recessed into the face with real depth: dark housing sunk
    # behind the trim band line, three angled slats inside it
    for y in (-0.63, -0.28, 0.64):
        add_rounded_box(bk, (0.455, y, 0.868), (0.045, 0.150, 0.055),
                        0.012, "Trim", seg=2, color=(0.20, 0.20, 0.22))
        for k in range(3):
            add_box(bk, (0.438, y, 0.852 + k * 0.016),
                    (0.012, 0.132, 0.006), "Trim", euler=(0, 0.5, 0),
                    color=(0.72, 0.72, 0.76))
        add_box(bk, (0.436, y, 0.868), (0.010, 0.012, 0.040), "Metal",
                color=(0.7, 0.7, 0.73))
    # centre stack: dark inlay, climate strip reading the texture
    # footer window, hazard switch, knobs and buttons
    add_rounded_box(bk, (0.465, 0, 0.745), (0.05, 0.32, 0.16), 0.02,
                    "Interior", euler=(0, -0.12, 0), seg=3)
    add_rounded_box(bk, (0.442, 0, 0.752), (0.022, 0.28, 0.14), 0.010,
                    "Trim", euler=(0, -0.12, 0), seg=2,
                    color=(0.45, 0.45, 0.49))
    add_panel(bk, (0.424, 0, 0.800), 0.18, 0.030, "Screen",
              euler=(0, -0.12, math.pi),
              uv_repeat=(0.45, 0.16), uv_offset=(0.02, 0.02))
    add_box(bk, (0.430, 0, 0.690), (0.014, 0.034, 0.020), "Fabric",
            euler=(0, -0.12, 0), color=(1.0, 0.16, 0.14))
    for y in (-0.090, 0.090):
        add_cylinder(bk, (0.445, y, 0.762), (0.415, y, 0.762), 0.026,
                     0.026, "Metal", seg=18, color=(0.65, 0.65, 0.68))
        add_cylinder(bk, (0.415, y, 0.762), (0.408, y, 0.762), 0.017,
                     0.017, "Trim", seg=14, color=(0.4, 0.4, 0.43))
    if detail >= 1:
        for k in range(5):
            add_box(bk, (0.428, -0.12 + k * 0.06, 0.715),
                    (0.014, 0.042, 0.016), "Trim", color=(0.9, 0.9, 0.94))
    # console tunnel, selector, dial, cupholders, armrest
    add_rounded_box(bk, (0.02, 0, 0.615), (1.12, 0.315, 0.21), 0.05,
                    "Interior", seg=4)
    add_rounded_box(bk, (0.10, 0, 0.722), (0.86, 0.26, 0.035), 0.015,
                    "Leather", seg=3)
    # dark console inlay with metal edge rails around the selector
    add_rounded_box(bk, (0.24, 0, 0.742), (0.46, 0.17, 0.014), 0.007,
                    "Trim", seg=2, color=(0.9, 0.9, 0.95))
    for side in (1, -1):
        add_box(bk, (0.24, side * 0.092, 0.744), (0.46, 0.008, 0.010),
                "Metal", color=(0.8, 0.8, 0.84))
    add_cylinder(bk, (0.33, 0, 0.725), (0.305, 0, 0.815), 0.013, 0.011,
                 "Metal", seg=10)
    add_ellipsoid(bk, (0.30, 0, 0.838), (0.042, 0.033, 0.036), "Leather",
                  seg=16, rings=12)
    add_cylinder(bk, (0.12, 0, 0.735), (0.12, 0, 0.762), 0.037, 0.037,
                 "Metal", seg=20, color=(0.75, 0.75, 0.78))
    for y in (-0.072, 0.072):
        add_torus(bk, (-0.16, y, 0.742), 0.042, 0.007, "Trim",
                  axis=(0, 0, 1), seg=20, tube_seg=6)
        add_disc(bk, (-0.16, y, 0.712), 0.042, "Interior",
                 axis=(0, 0, 1), seg=20, color=(0.4, 0.4, 0.4))
    add_rounded_box(bk, (-0.42, 0, 0.745), (0.42, 0.27, 0.075), 0.03,
                    "Leather", seg=3)
    # seats
    build_seat(bk, 0.385, P)
    build_seat(bk, -0.385, P)
    # rear bench and parcel shelf
    add_rounded_box(bk, (-1.02, 0, 0.575), (0.52, 1.28, 0.19), 0.06,
                    "Leather", seg=4)
    add_rounded_box(bk, (-1.30, 0, 0.83), (0.20, 1.28, 0.58), 0.07,
                    "Leather", euler=(0, 0.20, 0), seg=4)
    for y in (-0.36, 0.36):
        add_rounded_box(bk, (-1.38, y, 1.075), (0.12, 0.26, 0.145), 0.045,
                        "Leather", euler=(0, 0.20, 0), seg=3,
                        color=(0.72, 0.70, 0.70))
    add_box(bk, (-1.56, 0, 0.928), (0.34, 1.34, 0.035), "Interior",
            color=(0.34, 0.34, 0.37))
    if detail >= 1:
        for y in (-0.45, 0.45):
            add_disc(bk, (-1.56, y, 0.948), 0.085, "Trim",
                     axis=(0, 0, 1), seg=20, color=(0.45, 0.45, 0.45))
            add_torus(bk, (-1.56, y, 0.948), 0.085, 0.006, "Metal",
                      axis=(0, 0, 1), seg=20, tube_seg=6,
                      color=(0.5, 0.5, 0.52))
    # door cards moved outboard with a dark sill ledge covering the
    # painted shell: with glass hidden in cockpit, the old card at
    # y 0.80 left a wide flat red ledge at belt height filling the
    # lower frame. Card, roll, insert, armrest, pull and speaker now
    # layer from y 0.79 to the glass belt at y 0.90.
    for side in (1, -1):
        s = float(side)
        add_rounded_box(bk, (-0.04, s * 0.795, 0.705), (1.34, 0.055, 0.40),
                        0.03, "Interior", seg=3)
        rows = []
        for i in range(9):
            x = lerp(0.62, -0.70, i / 8)
            rows.append([((x, s * 0.760, 0.935), (x, 0), (0.85, 0.85, 0.88)),
                         ((x, s * 0.830, 0.928), (x, 0.5), (0.9, 0.9, 0.92)),
                         ((x, s * 0.900, 0.918), (x, 1), (0.8, 0.8, 0.83))])
        bk.grid(rows, "Leather", flip=(side < 0))
        bk.grid(rows, "Leather", flip=(side >= 0))
        roll = [(-0.62, s * 0.788, 0.878), (-0.10, s * 0.783, 0.888),
                (0.48, s * 0.788, 0.878)]
        add_tube(bk, catmull_points(roll, samples_per_seg=8),
                 [(0.028, 0.024)] * 17, "Leather", seg=8,
                 normal_hint=(0, s, 0))
        add_rounded_box(bk, (-0.08, s * 0.778, 0.782), (0.92, 0.035, 0.10),
                        0.016, "Trim", euler=(0, 0.03, 0), seg=2,
                        color=(0.42, 0.42, 0.46))
        add_rounded_box(bk, (-0.02, s * 0.760, 0.698), (0.88, 0.11, 0.07),
                        0.03, "Leather", seg=3)
        add_rounded_box(bk, (0.42, s * 0.780, 0.818), (0.30, 0.045, 0.055),
                        0.018, "Leather", seg=2)
        add_rounded_box(bk, (0.30, s * 0.765, 0.825), (0.20, 0.030, 0.038),
                        0.012, "Trim", seg=2, color=(0.24, 0.24, 0.27))
        add_rounded_box(bk, (0.30, s * 0.752, 0.831), (0.155, 0.020, 0.020),
                        0.008, "Metal", seg=2, color=(0.8, 0.8, 0.83))
        add_disc(bk, (0.50, s * 0.778, 0.555), 0.085, "Trim",
                 axis=(0, -s, 0), seg=24, color=(0.35, 0.35, 0.38))
        add_torus(bk, (0.50, s * 0.776, 0.555), 0.085, 0.006, "Metal",
                  axis=(0, 1, 0), seg=24, tube_seg=6,
                  color=(0.5, 0.5, 0.53))
        if detail >= 1:
            add_disc(bk, (0.62, s * 0.785, 0.828), 0.026, "Trim",
                     axis=(0, -s, 0), seg=14, color=(0.35, 0.35, 0.38))
            add_box(bk, (0.18, s * 0.755, 0.740), (0.16, 0.055, 0.014),
                    "Trim", color=(0.45, 0.45, 0.48))
            path = [(-0.62, s * 0.778, 0.835), (0.0, s * 0.778, 0.848),
                    (0.58, s * 0.778, 0.835)]
            add_tube(bk, catmull_points(path, samples_per_seg=8), 0.0028,
                     "Fabric", seg=5, color=(1.0, 0.84, 0.64))
    # A pillar interior trim: slim flattened tubes tucked to the
    # outer edge of the glass so the pillar reads finished from the
    # eye without thickening into the view
    for side in (1, -1):
        s = float(side)
        path = catmull_points([
            (0.82, s * 0.735, 0.915), (0.65, s * 0.672, 1.045),
            (0.46, s * 0.605, 1.165), (0.29, s * 0.548, 1.275)],
            samples_per_seg=6)
        add_tube(bk, path, [(0.024, 0.015)] * len(path), "Interior",
                 seg=8, normal_hint=(0, s, 0.3), color=(0.78, 0.78, 0.82))
        add_ellipsoid(bk, (0.74, s * 0.720, 0.945), (0.035, 0.030, 0.045),
                      "Trim", seg=14, rings=10, color=(0.35, 0.35, 0.38))
    # headliner panel under the carbon roof, crowned, ending ahead
    # of the rear glass; overhead console with dome light strip
    rows = []
    for i in range(9):
        t = i / 8
        x = lerp(0.34, -1.02, t)
        half, hw, roof, belt = cabin_station(x)
        row = []
        for j in range(9):
            f = lerp(-1, 1, j / 8)
            y = f * half[2][0] * 0.98
            z = roof - 0.028 - 0.040 * (abs(f) ** 3.0)
            row.append(((x, y, z), (x * 1.2, f * 0.5), (0.92, 0.92, 0.95)))
        rows.append(row)
    bk.grid(rows, "Interior", flip=True)
    add_rounded_box(bk, (0.16, 0, 1.296), (0.30, 0.17, 0.028), 0.012,
                    "Trim", euler=(0, 0.06, 0), seg=2,
                    color=(0.7, 0.7, 0.74))
    add_box(bk, (0.10, 0, 1.280), (0.14, 0.085, 0.010), "Screen",
            euler=(0, 0.06, 0))
    # visors stowed flat against the headliner, clear of the eye line
    for side in (1, -1):
        add_rounded_box(bk, (0.24, side * 0.34, 1.290), (0.15, 0.30, 0.014),
                        0.007, "Interior", euler=(0, 0.22, 0), seg=2,
                        color=(0.9, 0.9, 0.92))
    # rear view mirror: smaller, further forward and higher than the
    # old blank grey rectangle, face on the dark reflective
    # MirrorGlass material instead of a bright tinted Trim panel
    add_cylinder(bk, (0.34, 0, 1.312), (0.345, 0, 1.272), 0.008, 0.008,
                 "Trim", seg=8, color=(0.35, 0.35, 0.38))
    add_rounded_box(bk, (0.352, 0, 1.255), (0.020, 0.240, 0.066), 0.010,
                    "Trim", euler=(0, -0.12, 0), seg=2,
                    color=(0.24, 0.24, 0.27))
    add_panel(bk, (0.340, 0, 1.255), 0.218, 0.052, "MirrorGlass",
              euler=(0, -0.12, math.pi))
    # pedals and steering column (wheel itself is its own node)
    if detail >= 1:
        for (y, w) in ((0.30, 0.075), (0.465, 0.11)):
            add_box(bk, (0.74, y, 0.34), (0.02, w, 0.16), "Metal",
                    euler=(0, -0.45, 0), color=(0.65, 0.65, 0.68))
        add_box(bk, (0.72, 0.63, 0.33), (0.02, 0.09, 0.20), "Metal",
                euler=(0, -0.45, 0), color=(0.5, 0.5, 0.52))
    # steering column shroud meeting the wheel hub at its centre
    # (0.435, 0.385, 0.888), plus indicator and wiper stalks
    add_cylinder(bk, (0.66, 0.385, 0.822), (0.475, 0.385, 0.876),
                 0.034, 0.030, "Interior", seg=12)
    add_rounded_box(bk, (0.555, 0.385, 0.855), (0.20, 0.115, 0.085),
                    0.030, "Interior", euler=(0, -0.30, 0), seg=3)
    if detail >= 1:
        for (dy, dz) in ((-0.085, 0.018), (0.085, 0.018)):
            add_cylinder(bk, (0.490, 0.385 + dy * 0.55, 0.881 + dz),
                         (0.462, 0.385 + dy, 0.891 + dz),
                         0.0075, 0.0065, "Trim", seg=8,
                         color=(0.8, 0.8, 0.84))
            add_rounded_box(bk, (0.458, 0.385 + dy * 1.12, 0.893 + dz),
                            (0.028, 0.038, 0.020), 0.007, "Trim", seg=2,
                            color=(0.9, 0.9, 0.94))

def build_steering_wheel(bk, P):
    """Local space: rim in the Y-Z plane, +X toward the dash.

    Outer diameter 0.359 m (rim centre radius 0.160, tube 0.0195).
    The old 0.413 m wheel filled the cockpit frame from the runtime
    eye at localX 0.05, height 1.08; a real GT wheel is about 0.36.
    Spokes are dark Trim with a metal lower spoke, so the wheel does
    not read as four bright bars (runtime Metal ignores vertex
    colour and renders satin grey).
    """
    seg = max(28, P["lamp_seg"] * 2)
    add_torus(bk, (0, 0, 0), 0.160, 0.0195, "Leather", axis=(1, 0, 0),
              seg=seg, tube_seg=12)
    # grip bulges at ten and two, stitch ring on the driver face
    for side in (1, -1):
        add_ellipsoid(bk, (0, side * 0.128, 0.096),
                      (0.020, 0.026, 0.023), "Leather",
                      euler=(side * 0.65, 0, 0), seg=14, rings=10)
    add_torus(bk, (-0.017, 0, 0), 0.160, 0.0016, "Leather",
              axis=(1, 0, 0), seg=seg, tube_seg=5,
              color=(1.0, 0.45, 0.40))
    for (ang, length) in ((0.14, 0.160), (math.pi - 0.14, 0.160),
                          (-math.pi / 2, 0.160)):
        cy = math.cos(ang) * length * 0.55
        cz = math.sin(ang) * length * 0.55
        add_rounded_box(bk, (-0.002, cy, cz),
                        (0.026, length * 0.92, 0.036), 0.011, "Trim",
                        euler=(ang, 0, 0), seg=3, color=(0.85, 0.85, 0.88))
    # dark lower spoke accent and top centre marker (Trim, so the
    # steering node carries no extra Metal primitive)
    add_box(bk, (-0.016, 0, -0.105), (0.010, 0.030, 0.085), "Trim",
            color=(1.6, 1.6, 1.7))
    add_box(bk, (-0.004, 0, 0.162), (0.030, 0.018, 0.030), "Leather",
            color=(1.0, 0.22, 0.20))
    add_rounded_box(bk, (-0.010, 0, 0), (0.050, 0.132, 0.098), 0.024,
                    "Leather", seg=4)
    add_disc(bk, (-0.037, 0, 0), 0.024, "Trim", axis=(-1, 0, 0), seg=20,
             color=(0.75, 0.78, 0.85))
    add_box(bk, (-0.040, 0, 0), (0.007, 0.024, 0.024), "Leather",
            euler=(math.pi / 4, 0, 0), color=(1.0, 0.30, 0.28))
    if P["detail"] >= 1:
        for side in (1, -1):
            add_rounded_box(bk, (-0.026, side * 0.088, 0.010),
                            (0.016, 0.046, 0.038), 0.006, "Trim", seg=2,
                            color=(1.15, 1.15, 1.18))
            for bz in (-0.008, 0.010, 0.028):
                add_cylinder(bk, (-0.036, side * 0.088, bz),
                             (-0.040, side * 0.088, bz), 0.0055, 0.0055,
                             "Trim", seg=8, color=(1.4, 1.4, 1.5))
            # paddle shifters behind the rim, inside the rim radius
            add_box(bk, (0.034, side * 0.126, 0.072),
                    (0.009, 0.040, 0.095), "Trim",
                    euler=(side * 0.35, 0, 0), color=(1.2, 1.2, 1.25))
    add_cylinder(bk, (0.018, 0, 0), (0.080, 0, 0), 0.030, 0.034,
                 "Trim", seg=14)


def build_wheel(spin, caliper, P, front, side):
    """Canonical wheel: axle along Y, outer face toward +Y.
    Right side buckets mirror Y so spokes and caliper stay correct."""
    spin.y_sign = float(side)
    caliper.y_sign = float(side)
    seg = P["tire_seg"]
    width = 0.132 if front else 0.148  # half width, rear tyre wider
    # tyre carcass lathe with rounded shoulders and circumferential grooves
    half_profile = [
        (0.250, 0.096), (0.270, 0.116), (0.298, 0.128), (0.326, 0.126),
        (0.344, 0.112), (0.3505, 0.090), (0.3505, 0.060), (0.3425, 0.051),
        (0.3425, 0.041), (0.3505, 0.033), (0.3505, 0.009), (0.3425, 0.0),
    ]
    profile = []
    for (r, y) in half_profile:
        yy = y * (width / 0.132)
        profile.append((r, yy, (yy + width) / (2 * width)))
    for (r, y) in reversed(half_profile[:-1]):
        yy = -y * (width / 0.132)
        profile.append((r, yy, (yy + width) / (2 * width)))
    add_lathe_y(spin, profile, "Rubber", seg=seg, uv_u_repeat=1.0)
    # raised sidewall rings and rim protector
    add_torus(spin, (0, width - 0.004, 0), 0.303, 0.0038, "Rubber",
              axis=(0, 1, 0), seg=seg, tube_seg=6)
    add_torus(spin, (0, width - 0.020, 0), 0.264, 0.0055, "Rubber",
              axis=(0, 1, 0), seg=seg, tube_seg=6)
    # tread blocks with staggered rows
    n_blocks = P["tread_blocks"]
    rows_y = P["tread_rows"]
    if n_blocks > 0:
        for i in range(n_blocks):
            a = 2 * math.pi * i / n_blocks
            for k, yoff in enumerate(rows_y):
                aa = a + (0.5 * 2 * math.pi / n_blocks if k % 2 else 0)
                cx = math.cos(aa) * 0.3462
                cz = math.sin(aa) * 0.3462
                add_box(spin, (cx, yoff * (width / 0.132), cz),
                        (0.011, 0.037, 0.048), "Rubber",
                        euler=(0, -aa, 0), color=(0.92, 0.92, 0.92))
    # rim barrel and polished lip
    barrel = [(0.252, 0.100, 0.9), (0.263, 0.110, 0.95),
              (0.260, 0.082, 0.85), (0.247, 0.020, 0.6),
              (0.247, -0.075, 0.35), (0.256, -0.102, 0.2)]
    def rim_color(r, y, a):
        # vertex colours clamp at 1.0 on export, so the machined lip is
        # full white against a mid barrel instead of an overbright tint
        if y > 0.095:
            return (1.0, 1.0, 1.0)  # machined lip
        return (0.52, 0.52, 0.56)
    add_lathe_y(spin, barrel, "Rim", seg=max(36, seg * 3 // 4),
                color_fn=rim_color)
    # twin five spokes, beveled, slightly dished
    spoke_seg = 3 if P["detail"] >= 1 else 2
    for k in range(5):
        base = 2 * math.pi * k / 5 + 0.32
        for off in (-0.108, 0.108):
            a = base + off
            cx = math.cos(a) * 0.152
            cz = math.sin(a) * 0.152
            add_rounded_box(spin, (cx, 0.080, cz), (0.210, 0.050, 0.042),
                            0.014, "Rim", euler=(0, -a, 0), seg=spoke_seg,
                            color=(0.84, 0.84, 0.88))
    # hub, lugs, centre cap
    add_cylinder(spin, (0, 0.030, 0), (0, 0.105, 0), 0.078, 0.072,
                 "Rim", seg=28, color=(0.80, 0.80, 0.84))
    for k in range(5):
        a = 2 * math.pi * k / 5 + 0.32
        add_cylinder(spin, (math.cos(a) * 0.046, 0.098, math.sin(a) * 0.046),
                     (math.cos(a) * 0.046, 0.118, math.sin(a) * 0.046),
                     0.0115, 0.0115, "Rim", seg=6, color=(0.38, 0.38, 0.40))
    add_disc(spin, (0, 0.108, 0), 0.033, "Rim", axis=(0, 1, 0), seg=24,
             color=(1.0, 1.0, 1.0))
    add_box(spin, (0, 0.112, 0), (0.026, 0.008, 0.026), "Rim",
            color=(0.30, 0.30, 0.33),
            euler=(0, math.pi / 4, 0))
    # valve stem
    va = 0.9
    add_cylinder(spin, (math.cos(va) * 0.238, 0.085, math.sin(va) * 0.238),
                 (math.cos(va) * 0.252, 0.105, math.sin(va) * 0.252),
                 0.006, 0.005, "Rubber", seg=8)
    # brake disc: vented ring, bell, drilled holes, slots
    disc_r = 0.205 if front else 0.192
    disc = [(0.104, 0.019, 0.8), (disc_r - 0.004, 0.019, 0.9),
            (disc_r, 0.0, 0.85), (disc_r - 0.004, -0.019, 0.9),
            (0.104, -0.019, 0.8)]
    add_lathe_y(spin, disc, "BrakeDisc", seg=max(40, seg * 3 // 4))
    bell = [(0.058, 0.048, 0.5), (0.104, 0.036, 0.55),
            (0.118, 0.019, 0.6)]
    add_lathe_y(spin, bell, "BrakeDisc", seg=36,
                color_fn=lambda r, y, a: (0.42, 0.42, 0.45))
    if P["detail"] >= 1:
        for (ring_r, count, phase) in ((disc_r - 0.032, 28, 0.0),
                                       (disc_r - 0.062, 24, 0.13)):
            for i in range(count):
                a = 2 * math.pi * i / count + phase
                add_cylinder(
                    spin,
                    (math.cos(a) * ring_r, 0.016, math.sin(a) * ring_r),
                    (math.cos(a) * ring_r, 0.021, math.sin(a) * ring_r),
                    0.0052, 0.0052, "BrakeDisc", seg=8,
                    color=(0.10, 0.10, 0.10))
        for i in range(8):
            a = 2 * math.pi * i / 8 + 0.2
            add_box(spin, (math.cos(a) * (disc_r - 0.047), 0.0195,
                           math.sin(a) * (disc_r - 0.047)),
                    (0.010, 0.004, 0.052), "BrakeDisc",
                    euler=(0, -a + 0.5, 0), color=(0.16, 0.16, 0.16))
    # caliper: annular sector block, trailing at front, leading at rear.
    # Lives outside the spin node so it does not rotate with the wheel.
    centre_ang = math.pi if front else 0.0
    span = math.radians(62 if front else 54)
    r_in, r_out = disc_r - 0.082, disc_r + 0.022
    poly = []
    for i in range(9):
        a = centre_ang - span / 2 + span * i / 8
        poly.append((math.cos(a) * r_out, math.sin(a) * r_out))
    for i in range(8, -1, -1):
        a = centre_ang - span / 2 + span * i / 8
        poly.append((math.cos(a) * r_in, math.sin(a) * r_in))
    add_prism(caliper, poly, (0, -0.012, 0), (1, 0, 0), (0, 0, 1),
              (0, 1, 0), 0.088, "Caliper")
    # bridge, bolts and a light stripe on the outer face
    bx = math.cos(centre_ang) * (disc_r - 0.032)
    bz = math.sin(centre_ang) * (disc_r - 0.032)
    add_rounded_box(caliper, (bx, 0.082, bz), (0.075, 0.020, 0.16),
                    0.009, "Caliper", euler=(0, -centre_ang, 0), seg=3,
                    color=(0.98, 0.98, 0.98))
    add_box(caliper, (bx, 0.094, bz), (0.030, 0.006, 0.11), "Caliper",
            euler=(0, -centre_ang, 0), color=(1.0, 1.0, 1.0))
    for da in (-0.36, 0.36):
        a = centre_ang + da
        add_cylinder(caliper,
                     (math.cos(a) * (disc_r - 0.03), 0.070,
                      math.sin(a) * (disc_r - 0.03)),
                     (math.cos(a) * (disc_r - 0.03), 0.090,
                      math.sin(a) * (disc_r - 0.03)),
                     0.009, 0.009, "Caliper", seg=8,
                     color=(0.35, 0.35, 0.38))


# --------------------------------------------------------------------------
# procedural textures and PBR materials (no external files, nothing copied)
# --------------------------------------------------------------------------

FONT_5X7 = {
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "C": ["01110", "10001", "10000", "10000", "10000", "10001", "01110"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "G": ["01110", "10001", "10000", "10111", "10001", "10001", "01111"],
    "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "Z": ["11111", "00001", "00010", "00100", "01000", "10000", "11111"],
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00010", "00100", "01000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    "/": ["00001", "00010", "00010", "00100", "01000", "01000", "10000"],
    "-": ["00000", "00000", "00000", "01110", "00000", "00000", "00000"],
    " ": ["00000"] * 7,
    "H": ["10001", "10001", "11111", "10001", "10001", "10001", "10001"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "6": ["00110", "01000", "10000", "11110", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
    ".": ["00000", "00000", "00000", "00000", "00000", "01100", "01100"],
}

def draw_text(px, w, h, text, x0, y0, scale, color):
    """Draw bitmap text into an RGBA float pixel list. y0 is the baseline
    bottom in image coordinates (origin bottom left)."""
    cx = x0
    for ch in text.upper():
        glyph = FONT_5X7.get(ch, FONT_5X7[" "])
        for row in range(7):
            for col in range(5):
                if glyph[row][col] != "1":
                    continue
                for dy in range(scale):
                    for dx in range(scale):
                        x = cx + col * scale + dx
                        y = y0 + (6 - row) * scale + dy
                        if 0 <= x < w and 0 <= y < h:
                            i = (y * w + x) * 4
                            px[i:i + 4] = [color[0], color[1], color[2], 1.0]
        cx += 6 * scale
    return cx

def make_image(name, w, h, pixel_fn, colorspace="sRGB"):
    img = bpy.data.images.new(name, w, h, alpha=True)
    # colorspace must be set before pixels: assigning it afterwards
    # regenerates the image blank in Blender 5.3
    img.colorspace_settings.name = colorspace
    px = [0.0] * (w * h * 4)
    pixel_fn(px, w, h)
    img.pixels.foreach_set(px)
    img.update()
    img.pack()
    return img

def height_to_normal(px, w, h, strength=2.0):
    heights = [px[(y * w + x) * 4] for y in range(h) for x in range(w)]
    out = [0.0] * (w * h * 4)
    for y in range(h):
        for x in range(w):
            xl = heights[y * w + (x - 1) % w]
            xr = heights[y * w + (x + 1) % w]
            yd = heights[((y - 1) % h) * w + x]
            yu = heights[((y + 1) % h) * w + x]
            nx = (xl - xr) * strength
            ny = (yd - yu) * strength
            inv = 1.0 / math.sqrt(nx * nx + ny * ny + 1.0)
            i = (y * w + x) * 4
            out[i] = 0.5 + 0.5 * nx * inv
            out[i + 1] = 0.5 + 0.5 * ny * inv
            out[i + 2] = 0.5 + 0.5 * inv
            out[i + 3] = 1.0
    return out

def hash_noise(x, y):
    v = math.sin(x * 127.1 + y * 311.7) * 43758.5453
    return v - math.floor(v)

def build_textures():
    tex = {}
    # carbon 2x2 twill weave, colour plus normal from the same height
    def carbon_px(px, w, h):
        cell = 16
        for y in range(h):
            for x in range(w):
                cx, cy = x // cell, y // cell
                horiz = (cx + cy) % 2 == 0
                across = (y % cell) / cell if horiz else (x % cell) / cell
                along = (x % cell) / cell if horiz else (y % cell) / cell
                shade = math.sin(math.pi * across) ** 1.4
                fibre = 0.82 + 0.18 * math.sin(along * math.pi * 14)
                v = 0.010 + 0.055 * shade * fibre
                i = (y * w + x) * 4
                px[i:i + 4] = [v * 0.92, v * 0.96, v * 1.10, 1.0]
    tex["carbon"] = make_image("KazeCarbon", 256, 256, carbon_px)
    def carbon_n(px, w, h):
        carbon_px(px, w, h)
        px[:] = height_to_normal(px, w, h, 1.6)
    tex["carbon_n"] = make_image("KazeCarbonN", 256, 256, carbon_n,
                                 colorspace="Non-Color")
    # diamond mesh grille with real alpha holes
    def grille_px(px, w, h):
        for y in range(h):
            for x in range(w):
                d1 = (x + y) % 30
                d2 = (x - y) % 30
                bar = min(d1, 30 - d1, d2, 30 - d2)
                i = (y * w + x) * 4
                if bar < 5.0:
                    v = 0.018 + 0.034 * (bar / 5.0)
                    px[i:i + 4] = [v, v, v * 1.08, 1.0]
                else:
                    px[i:i + 4] = [0.004, 0.004, 0.004, 0.0]
    tex["grille"] = make_image("KazeGrille", 256, 256, grille_px)
    # tyre: tread band centre, sidewall rings and raised lettering outside
    def tire_px(px, w, h):
        for y in range(h):
            v = y / h
            for x in range(w):
                n = hash_noise(x // 3, y // 3) * 0.006
                base = 0.024 + n
                if 0.17 < v < 0.83:  # tread band
                    groove = min(abs(v - 0.5), abs(v - 0.326),
                                 abs(v - 0.674))
                    if groove < 0.012:
                        base = 0.010
                    if (x % 17) < 3:  # lateral grooves, 60 around
                        base = min(base, 0.012)
                    if ((x + int(v * 220)) % 34) < 2:  # sipes
                        base = min(base, 0.016)
                else:  # sidewall
                    ring = min(abs(v - 0.875), abs(v - 0.965),
                               abs(v - 0.125), abs(v - 0.035))
                    if ring < 0.006:
                        base = 0.058
                    if (x % 64) < 2 and (0.90 < v < 0.94 or 0.06 < v < 0.10):
                        base = 0.050  # moulding ticks
                i = (y * w + x) * 4
                px[i:i + 4] = [base, base, base * 1.04, 1.0]
        draw_text(px, w, h, "KAZE SPORT", 60, int(h * 0.905), 2,
                  (0.105, 0.105, 0.11))
        draw_text(px, w, h, "285/35 ZR20", 560, int(h * 0.905), 2,
                  (0.105, 0.105, 0.11))
        draw_text(px, w, h, "KAZE SPORT", 60, int(h * 0.055), 2,
                  (0.085, 0.085, 0.09))
    tex["tire"] = make_image("KazeTire", 1024, 256, tire_px)
    def tire_n(px, w, h):
        tire_px(px, w, h)
        px[:] = height_to_normal(px, w, h, 2.4)
    tex["tire_n"] = make_image("KazeTireN", 1024, 256, tire_n,
                               colorspace="Non-Color")
    # leather grain normal
    def grain_px(px, w, h):
        for y in range(h):
            for x in range(w):
                v = 0.5 + 0.5 * (hash_noise(x // 2, y // 2) - 0.5) \
                    + 0.22 * math.sin(x * 0.55 + hash_noise(x, y // 8) * 4)
                i = (y * w + x) * 4
                px[i:i + 4] = [v, v, v, 1.0]
        px[:] = height_to_normal(px, w, h, 0.55)
    tex["leather_n"] = make_image("KazeLeatherN", 256, 256, grain_px,
                                  colorspace="Non-Color")
    # brake disc brushed rings
    def disc_px(px, w, h):
        for y in range(h):
            for x in range(w):
                v = 0.42 + 0.12 * math.sin(y * 2.4 + hash_noise(x // 6, y) * 3)
                i = (y * w + x) * 4
                px[i:i + 4] = [v, v, v * 1.03, 1.0]
    tex["disc"] = make_image("KazeDisc", 256, 128, disc_px)
    # centre screen UI: filled panels, thick route, big dial and
    # readouts. The old texture was thin line work on near black and
    # read as a blank card in the cockpit frame. Layout regions:
    # map left, gauge widget right (the cluster panel reads that
    # window by UV), climate footer bottom left.
    def screen_px(px, w, h):
        def put(x, y, col):
            if 0 <= x < w and 0 <= y < h:
                i = (y * w + x) * 4
                px[i:i + 4] = [col[0], col[1], col[2], 1.0]
        def rect(x0, y0, x1, y1, col):
            for y in range(y0, y1):
                for x in range(x0, x1):
                    put(x, y, col)
        def disc(cx, cy, r, col):
            for y in range(cy - r, cy + r + 1):
                for x in range(cx - r, cx + r + 1):
                    if (x - cx) ** 2 + (y - cy) ** 2 <= r * r:
                        put(x, y, col)
        def ring(cx, cy, r, thick, col, a0=-225, a1=45):
            steps = 220
            for k in range(steps + 1):
                a = math.radians(lerp(a0, a1, k / steps))
                for rr in range(r - thick, r + 1):
                    put(int(cx + rr * math.cos(a)),
                        int(cy + rr * math.sin(a)), col)
        def line(x1, y1, x2, y2, thick, col):
            steps = int(math.hypot(x2 - x1, y2 - y1)) + 1
            for k in range(steps + 1):
                x = int(lerp(x1, x2, k / steps))
                y = int(lerp(y1, y2, k / steps))
                disc(x, y, thick, col)
        # slate gradient background with a lighter header band
        for y in range(h):
            t = y / h
            col = (0.025 + 0.035 * t, 0.045 + 0.050 * t, 0.080 + 0.070 * t)
            for x in range(w):
                put(x, y, col)
        rect(0, h - 46, w, h, (0.055, 0.100, 0.150))
        rect(0, h - 50, w, h - 46, (0.85, 0.30, 0.06))
        draw_text(px, w, h, "KAZE GT", 22, h - 38, 4, (0.85, 0.88, 0.92))
        draw_text(px, w, h, "SPORT", 330, h - 38, 4, (0.95, 0.38, 0.08))
        # map panel with filled land blocks and thick roads
        rect(16, 58, 318, 232, (0.035, 0.080, 0.100))
        rect(16, 58, 318, 64, (0.10, 0.22, 0.30))
        rect(30, 150, 120, 218, (0.050, 0.120, 0.085))
        rect(190, 70, 304, 140, (0.045, 0.105, 0.140))
        rect(210, 160, 304, 218, (0.060, 0.100, 0.070))
        roads = [[(28, 76), (110, 96), (168, 140), (160, 200), (240, 224)],
                 [(28, 196), (104, 172), (168, 140), (250, 150), (306, 128)],
                 [(80, 66), (118, 112), (168, 140), (212, 92), (290, 76)]]
        for ri, road in enumerate(roads):
            col = (0.95, 0.36, 0.07) if ri == 0 else (0.16, 0.30, 0.42)
            thick = 4 if ri == 0 else 3
            for (x1, y1), (x2, y2) in zip(road, road[1:]):
                line(x1, y1, x2, y2, thick, col)
        disc(168, 140, 8, (0.95, 0.85, 0.30))
        disc(168, 140, 4, (0.05, 0.08, 0.12))
        disc(240, 224, 6, (0.90, 0.92, 0.95))
        draw_text(px, w, h, "COASTAL LOOP", 28, 66, 2, (0.55, 0.75, 0.88))
        # gauge widget right: filled dial, arc, needle, digital speed
        rect(332, 58, 496, 232, (0.035, 0.070, 0.110))
        disc(414, 150, 62, (0.050, 0.095, 0.140))
        ring(414, 150, 60, 7, (0.25, 0.55, 0.80))
        ring(414, 150, 60, 7, (0.95, 0.36, 0.07), a0=-225, a1=-120)
        for k in range(13):
            a = math.radians(lerp(-225, 45, k / 12))
            x1 = int(414 + 46 * math.cos(a)); y1 = int(150 + 46 * math.sin(a))
            x2 = int(414 + 54 * math.cos(a)); y2 = int(150 + 54 * math.sin(a))
            line(x1, y1, x2, y2, 2, (0.75, 0.82, 0.90))
        line(414, 150, 452, 182, 3, (0.98, 0.30, 0.10))
        disc(414, 150, 7, (0.80, 0.84, 0.90))
        draw_text(px, w, h, "128", 390, 104, 3, (0.90, 0.93, 0.97))
        draw_text(px, w, h, "KM/H", 392, 86, 2, (0.55, 0.75, 0.88))
        # boost and temperature bars under the map
        rect(16, 34, 200, 48, (0.05, 0.10, 0.15))
        rect(16, 34, 148, 48, (0.20, 0.65, 0.85))
        rect(212, 34, 318, 48, (0.05, 0.10, 0.15))
        rect(212, 34, 272, 48, (0.95, 0.45, 0.10))
        # climate footer, read by the centre stack strip window
        rect(0, 0, 250, 28, (0.045, 0.080, 0.120))
        draw_text(px, w, h, "21.5  AUTO", 18, 7, 3, (0.80, 0.90, 0.97))
        draw_text(px, w, h, "565 HP", 356, 10, 3, (0.75, 0.82, 0.90))
    tex["screen"] = make_image("KazeScreen", 512, 288, screen_px)
    # number plate, original project text
    def plate_px(px, w, h):
        for y in range(h):
            for x in range(w):
                i = (y * w + x) * 4
                if x < 9 or x > w - 10 or y < 9 or y > h - 10:
                    px[i:i + 4] = [0.02, 0.02, 0.025, 1.0]
                elif x < 56:
                    px[i:i + 4] = [0.010, 0.038, 0.20, 1.0]
                else:
                    # knocked back from near white: a 0.82 linear plate
                    # blows blank under chase sun and env in game
                    px[i:i + 4] = [0.58, 0.59, 0.60, 1.0]
        for k in range(6):
            cx, cy = 32, 24 + k * 17
            for dy in range(-3, 4):
                for dx in range(-3, 4):
                    if dx * dx + dy * dy <= 10:
                        i = ((cy + dy) * w + cx + dx) * 4
                        px[i:i + 4] = [0.85, 0.70, 0.12, 1.0]
        draw_text(px, w, h, "ARCA-01", 92, 40, 10, (0.012, 0.012, 0.016))
        draw_text(px, w, h, "KARANG SELATAN", 138, 13, 2,
                  (0.05, 0.05, 0.06))
    tex["plate"] = make_image("KazePlate", 512, 128, plate_px)
    return tex

# name: base colour (linear), metallic, roughness, extra options
MATERIAL_SPECS = {
    # Crimson Gale: deep sport red. The old base was a bright candy red
    # with blue above green, which lifts to pink magenta under a white
    # env and ACES; this keeps blue at or below green and the value low
    # enough that clearcoat highlights sit on top of a dark red body.
    # Runtime restates paint roughness 0.30, metalness 0.28 and
    # clearcoat in carView, so this spec mainly drives the Blender
    # proof; kept close to the runtime values so proof and game agree.
    "Paint":     dict(base=(0.228, 0.0052, 0.0052), metallic=0.10,
                      roughness=0.30, coat=0.95, coat_rough=0.040),
    "Carbon":    dict(base=(1, 1, 1), metallic=0.05, roughness=0.52,
                      coat=0.20, coat_rough=0.34, tex="carbon",
                      normal="carbon_n", uv_scale=8.0, double=True),
    "Glass":     dict(base=(0.010, 0.018, 0.026), metallic=0.0,
                      roughness=0.05, alpha=0.50, double=True,
                      specular=0.42),
    "Rubber":    dict(base=(1, 1, 1), metallic=0.0, roughness=0.92,
                      tex="tire", normal="tire_n"),
    "Rim":       dict(base=(0.32, 0.34, 0.37), metallic=0.95,
                      roughness=0.34),
    "BrakeDisc": dict(base=(1, 1, 1), metallic=0.92, roughness=0.38,
                      tex="disc"),
    "Caliper":   dict(base=(0.420, 0.014, 0.012), metallic=0.15,
                      roughness=0.38, coat=0.6, coat_rough=0.2),
    "LampLens":  dict(base=(0.018, 0.028, 0.042), metallic=0.0,
                      roughness=0.05, alpha=0.24, double=True,
                      specular=0.45),
    "DRL":       dict(base=(0.62, 0.74, 0.92), metallic=0.0, roughness=0.25,
                      emission=(0.72, 0.84, 1.0), emission_strength=1.15),
    "TailLens":  dict(base=(0.20, 0.005, 0.007), metallic=0.0,
                      roughness=0.20, emission=(0.80, 0.012, 0.016),
                      emission_strength=0.55),
    "AmberLens": dict(base=(0.38, 0.13, 0.010), metallic=0.0,
                      roughness=0.30, emission=(0.9, 0.38, 0.03),
                      emission_strength=0.5),
    "ReverseLens": dict(base=(0.85, 0.86, 0.84), metallic=0.0,
                        roughness=0.25, emission=(0.95, 0.94, 0.90),
                        emission_strength=0.8),
    "Interior":  dict(base=(0.036, 0.036, 0.040), metallic=0.0,
                      roughness=0.90, double=True, specular=0.25),
    "Leather":   dict(base=(0.052, 0.042, 0.038), metallic=0.0,
                      roughness=0.74, normal="leather_n", uv_scale=10.0,
                      specular=0.30,
                      double=True),
    "Fabric":    dict(base=(0.24, 0.24, 0.26), metallic=0.0,
                      roughness=0.95, double=True),
    "Metal":     dict(base=(0.35, 0.37, 0.40), metallic=0.9,
                      roughness=0.38),
    "Grille":    dict(base=(1, 1, 1), metallic=0.0, roughness=0.88,
                      specular=0.15,
                      tex="grille", alpha_tex=True, double=True),
    "Trim":      dict(base=(0.016, 0.016, 0.018), metallic=0.0,
                      roughness=0.72, double=True, specular=0.18),
    "MirrorGlass": dict(base=(0.008, 0.012, 0.018), metallic=0.9,
                        roughness=0.08, double=True),
    "Screen":    dict(base=(1, 1, 1), metallic=0.0, roughness=0.35,
                      tex="screen", emission_tex="screen",
                      emission_strength=1.1),
    "Plate":     dict(base=(1, 1, 1), metallic=0.0, roughness=0.55,
                      tex="plate"),
}

def build_materials(tex):
    mats = {}
    for name, spec in MATERIAL_SPECS.items():
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        def set_in(sock, value):
            if sock in bsdf.inputs:
                bsdf.inputs[sock].default_value = value
        base = spec["base"]
        set_in("Base Color", (base[0], base[1], base[2], 1.0))
        set_in("Metallic", spec.get("metallic", 0.0))
        set_in("Roughness", spec.get("roughness", 0.5))
        set_in("Alpha", spec.get("alpha", 1.0))
        set_in("Coat Weight", spec.get("coat", 0.0))
        set_in("Coat Roughness", spec.get("coat_rough", 0.1))
        set_in("IOR", 1.48)
        set_in("Specular IOR Level", spec.get("specular", 0.5))
        if "emission" in spec:
            e = spec["emission"]
            set_in("Emission Color", (e[0], e[1], e[2], 1.0))
            set_in("Emission Strength", spec.get("emission_strength", 1.0))
        # texture coordinate chain with optional repeat scale
        coord = nt.nodes.new("ShaderNodeTexCoord")
        mapping = nt.nodes.new("ShaderNodeMapping")
        scale = spec.get("uv_scale", 1.0)
        mapping.inputs["Scale"].default_value = (scale, scale, scale)
        nt.links.new(coord.outputs["UV"], mapping.inputs["Vector"])
        color_socket = None
        if "tex" in spec:
            node = nt.nodes.new("ShaderNodeTexImage")
            node.image = tex[spec["tex"]]
            node.extension = "REPEAT"
            nt.links.new(mapping.outputs["Vector"], node.inputs["Vector"])
            color_socket = node.outputs["Color"]
            if spec.get("alpha_tex"):
                nt.links.new(node.outputs["Alpha"], bsdf.inputs["Alpha"])
        if "normal" in spec:
            node = nt.nodes.new("ShaderNodeTexImage")
            node.image = tex[spec["normal"]]
            node.extension = "REPEAT"
            nt.links.new(mapping.outputs["Vector"], node.inputs["Vector"])
            nmap = nt.nodes.new("ShaderNodeNormalMap")
            nmap.inputs["Strength"].default_value = 0.85
            nt.links.new(node.outputs["Color"], nmap.inputs["Color"])
            nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
        if "emission_tex" in spec:
            node = nt.nodes.new("ShaderNodeTexImage")
            node.image = tex[spec["emission_tex"]]
            node.extension = "REPEAT"
            nt.links.new(mapping.outputs["Vector"], node.inputs["Vector"])
            nt.links.new(node.outputs["Color"],
                         bsdf.inputs["Emission Color"])
            set_in("Emission Strength", spec.get("emission_strength", 1.0))
        # vertex colour AO / tint multiply, exported as COLOR_0. The
        # modern Mix node is used because the legacy MixRGB node made
        # the glTF exporter drop the base colour constant entirely, so
        # non textured materials shipped white and only the vertex
        # colour survived into the game.
        vcol = nt.nodes.new("ShaderNodeVertexColor")
        vcol.layer_name = "Color"
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.inputs[0].default_value = 1.0  # Factor
        if color_socket is not None:
            nt.links.new(color_socket, mix.inputs[6])  # A colour
        else:
            mix.inputs[6].default_value = (base[0], base[1], base[2], 1.0)
        nt.links.new(vcol.outputs["Color"], mix.inputs[7])  # B colour
        nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
        if spec.get("double"):
            for attr in ("use_backface_culling",):
                if hasattr(mat, attr):
                    setattr(mat, attr, False)
        if spec.get("alpha", 1.0) < 1.0 or spec.get("alpha_tex"):
            if hasattr(mat, "blend_method"):
                mat.blend_method = "CLIP" if spec.get("alpha_tex") else "BLEND"
            if hasattr(mat, "surface_render_method"):
                try:
                    mat.surface_render_method = "DITHERED"
                except Exception:
                    pass
            if hasattr(mat, "alpha_threshold"):
                mat.alpha_threshold = 0.45
        mats[name] = mat
    return mats


# --------------------------------------------------------------------------
# assembly
# --------------------------------------------------------------------------

LOD_PARAMS = {
    0: dict(body_stations=178, profile_subdiv=4, cabin_stations=78,
            tube_seg=12, lamp_seg=36, ellipsoid_seg=28, ellipsoid_rings=18,
            tire_seg=112, tread_blocks=56,
            tread_rows=[-0.068, -0.023, 0.023, 0.068], detail=2,
            wing_span_seg=24),
    1: dict(body_stations=112, profile_subdiv=3, cabin_stations=50,
            tube_seg=9, lamp_seg=26, ellipsoid_seg=20, ellipsoid_rings=13,
            tire_seg=76, tread_blocks=40,
            tread_rows=[-0.055, 0.0, 0.055], detail=1, wing_span_seg=16),
    2: dict(body_stations=66, profile_subdiv=2, cabin_stations=34,
            tube_seg=7, lamp_seg=18, ellipsoid_seg=14, ellipsoid_rings=10,
            tire_seg=44, tread_blocks=0, tread_rows=[], detail=0,
            wing_span_seg=10),
}

def bucket_to_object(bk, mats, parent=None, location=(0, 0, 0),
                     rotation=(0, 0, 0), lod=0):
    mesh = bpy.data.meshes.new(bk.name + "Mesh")
    faces = [f[0] for f in bk.faces]
    mesh.from_pydata(bk.verts, [], faces)
    mesh.update()
    used = []
    for (_, mat_name, _) in bk.faces:
        if mat_name not in used:
            used.append(mat_name)
    for mat_name in used:
        mesh.materials.append(mats[mat_name])
    uv_layer = mesh.uv_layers.new(name="UVMap")
    loop_uvs = []
    for (idxs, mat_name, uvs) in bk.faces:
        loop_uvs.extend(uvs)
    for loop, uv in zip(mesh.loops, loop_uvs):
        uv_layer.data[loop.index].uv = uv
    color_attr = mesh.color_attributes.new(name="Color", type="FLOAT_COLOR",
                                           domain="POINT")
    for i, c in enumerate(bk.colors):
        color_attr.data[i].color = (clamp(c[0], 0, 1), clamp(c[1], 0, 1),
                                    clamp(c[2], 0, 1), 1.0)
    mesh.color_attributes.active_color = color_attr
    for poly, (_, mat_name, _) in zip(mesh.polygons, bk.faces):
        poly.material_index = used.index(mat_name)
        poly.use_smooth = True
    try:
        mesh.set_sharp_from_angle(angle=0.40)
    except Exception:
        pass
    ob = bpy.data.objects.new(bk.name, mesh)
    bpy.context.collection.objects.link(ob)
    ob.location = location
    ob.rotation_euler = rotation
    if parent is not None:
        ob.parent = parent
    if lod in (1, 2):
        # collapse decimation brings far LODs into triangle budget while
        # preserving node hierarchy, materials, UVs and vertex colours
        dec = ob.modifiers.new("LODDecimate", "DECIMATE")
        dec.decimate_type = "COLLAPSE"
        dec.ratio = 0.82 if lod == 1 else 0.56
        dec.use_collapse_triangulate = True
    # weighted normals keep loft highlights clean and faces honest
    mod = ob.modifiers.new("WeightedNormal", "WEIGHTED_NORMAL")
    mod.weight = 50
    mod.keep_sharp = True
    try:
        mod.mode = "FACE_AREA"
    except Exception:
        pass
    return ob

def make_empty(name, parent, location=(0, 0, 0), rotation=(0, 0, 0),
               size=0.12):
    ob = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(ob)
    ob.empty_display_type = "PLAIN_AXES"
    ob.empty_display_size = size
    ob.location = location
    ob.rotation_euler = rotation
    if parent is not None:
        ob.parent = parent
    return ob

def build_car(lod, mats):
    P = LOD_PARAMS[lod]
    B = {key: Bucket(name) for key, name in (
        ("body", "BodyLOD%d" % lod), ("glass", "Glass"),
        ("interior", "Interior"), ("front_lamp", "FrontLamps"),
        ("brake_l", "BrakeLightL"), ("brake_r", "BrakeLightR"),
        ("reverse", "ReverseLights"), ("wing", "Wing"),
        ("steering", "SteeringWheel"))}
    build_body_shell(B["body"], P)
    build_arches_skirts(B["body"], P)
    build_panel_gaps_and_trim(B["body"], P, lamp_bk=B["front_lamp"])
    build_front_fascia(B["body"], P, lamp_bk=B["front_lamp"])
    build_rear_fascia(B["body"], B, P)
    build_cabin(B["glass"], P, body_bk=B["body"])
    build_pillars_and_glass_trim(B["glass"], P, body_bk=B["body"])
    build_interior(B["interior"], P)
    build_headlights(B["front_lamp"], P)
    build_taillights(B, P)
    build_wing(B["wing"], P, body_bk=B["body"])
    build_steering_wheel(B["steering"], P)

    root = make_empty("KazeGT_LOD%d" % lod, None, size=0.3)
    objects = [root]
    for key in ("body", "glass", "interior", "front_lamp", "brake_l",
                "brake_r", "reverse", "wing"):
        objects.append(bucket_to_object(B[key], mats, parent=root, lod=lod))
    objects.append(bucket_to_object(
        B["steering"], mats, parent=root, lod=lod,
        location=(0.435, 0.385, 0.888), rotation=(0, -0.30, 0)))
    # wheels: Steer (yaw) -> Camber (fixed) -> Spin (roll) + caliper
    wheel_defs = [
        ("FL", FRONT_AXLE_X, 0.835, True, 1),
        ("FR", FRONT_AXLE_X, -0.835, True, -1),
        ("RL", REAR_AXLE_X, 0.820, False, 1),
        ("RR", REAR_AXLE_X, -0.820, False, -1),
    ]
    for (tag, axle_x, y, front, side) in wheel_defs:
        steer = make_empty("Wheel%s_Steer" % tag, root,
                           location=(axle_x, y, WHEEL_R))
        camber = make_empty("Wheel%s_Camber" % tag, steer,
                            rotation=(side * 0.021, 0, 0), size=0.08)
        spin_node = make_empty("Wheel%s_Spin" % tag, camber, size=0.08)
        spin_bk = Bucket("Wheel%s" % tag)
        cal_bk = Bucket("Caliper%s" % tag)
        build_wheel(spin_bk, cal_bk, P, front, side)
        objects += [steer, camber, spin_node]
        objects.append(bucket_to_object(spin_bk, mats, parent=spin_node, lod=lod))
        objects.append(bucket_to_object(cal_bk, mats, parent=camber, lod=lod))
        objects.append(make_empty(
            "Suspension%s" % tag, root,
            location=(axle_x, side * 0.58, 0.46), size=0.07))
    for (name, y) in (("ExhaustFlameL", 0.572), ("ExhaustFlameR", -0.572)):
        objects.append(make_empty(name, root,
                                  location=(-2.45, y, 0.355), size=0.06))
    return root, objects

def clear_scene_objects():
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    for mesh in list(bpy.data.meshes):
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)
    for cam in list(bpy.data.cameras):
        if cam.users == 0:
            bpy.data.cameras.remove(cam)
    for light in list(bpy.data.lights):
        if light.users == 0:
            bpy.data.lights.remove(light)

def export_glb(objects, filepath):
    bpy.ops.object.select_all(action="DESELECT")
    for ob in objects:
        ob.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]
    kwargs = dict(
        filepath=filepath, export_format="GLB", use_selection=True,
        export_yup=True, export_apply=True, export_normals=True,
        export_tangents=False, export_materials="EXPORT",
        export_image_format="AUTO", export_vertex_color="ACTIVE",
        export_all_vertex_colors=False,
        export_animations=False, export_skins=False, export_morph=False,
        export_cameras=False, export_lights=False,
    )
    valid = {p.identifier for p in
             bpy.ops.export_scene.gltf.get_rna_type().properties}
    kwargs = {k: v for k, v in kwargs.items() if k in valid}
    bpy.ops.export_scene.gltf(**kwargs)

# --------------------------------------------------------------------------
# render proof: dark showroom, softbox strips, AgX, Cycles CPU
# --------------------------------------------------------------------------

def look_at(ob, target):
    direction = Vector(target) - ob.location
    ob.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

def studio_material(name, base, roughness, metallic=0.0, emission=None,
                    emission_strength=0.0, coat=0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*base, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
    if emission is not None:
        bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat

def setup_studio():
    scene = bpy.context.scene
    # world: dark blue-grey gradient with a warm horizon band
    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = 0.55
    coord = nt.nodes.new("ShaderNodeTexCoord")
    grad = nt.nodes.new("ShaderNodeTexGradient")
    grad.gradient_type = "LINEAR"
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.42
    ramp.color_ramp.elements[0].color = (0.010, 0.012, 0.018, 1)
    ramp.color_ramp.elements[1].position = 0.72
    ramp.color_ramp.elements[1].color = (0.10, 0.13, 0.19, 1)
    mid = ramp.color_ramp.elements.new(0.52)
    mid.color = (0.16, 0.11, 0.075, 1)
    nt.links.new(coord.outputs["Generated"], grad.inputs["Vector"])
    nt.links.new(grad.outputs["Color"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    # turntable platform and floor
    floor_mat = studio_material("StudioFloor", (0.006, 0.007, 0.009), 0.42,
                                coat=0.4)
    plat_mat = studio_material("StudioPlatform", (0.014, 0.015, 0.018), 0.24,
                               coat=0.7)
    bpy.ops.mesh.primitive_plane_add(size=60, location=(0, 0, -0.045))
    floor = bpy.context.active_object
    floor.name = "StudioFloor"
    floor.data.materials.append(floor_mat)
    bpy.ops.mesh.primitive_cylinder_add(radius=3.35, depth=0.045,
                                        vertices=72, location=(0, 0, -0.0225))
    plat = bpy.context.active_object
    plat.name = "StudioPlatform"
    plat.data.materials.append(plat_mat)
    ring_mat = studio_material("StudioRing", (0.0, 0.02, 0.03), 0.4,
                               emission=(0.05, 0.45, 0.55),
                               emission_strength=2.2)
    bpy.ops.mesh.primitive_torus_add(major_radius=3.35, minor_radius=0.012,
                                     major_segments=96, minor_segments=8,
                                     location=(0, 0, -0.006))
    ring = bpy.context.active_object
    ring.name = "StudioRing"
    ring.data.materials.append(ring_mat)
    # softbox strips: visible in paint reflections, hidden from camera
    strip_mat = studio_material("Softbox", (1, 1, 1), 1.0,
                                emission=(1.0, 0.98, 0.94),
                                emission_strength=4.6)
    strips = [
        ((0.4, 3.4, 3.6), (7.5, 0.55), (0.65, 0, 0)),
        ((0.4, -3.4, 3.6), (7.5, 0.55), (-0.65, 0, 0)),
        ((5.2, 0, 2.6), (0.55, 5.5), (0, -0.9, 0)),
        ((-5.4, 0, 2.8), (0.55, 5.5), (0, 0.9, 0)),
        ((0, 0, 5.2), (6.5, 1.1), (0, 0, 0)),
    ]
    for i, (loc, size, rot) in enumerate(strips):
        bpy.ops.mesh.primitive_plane_add(size=1, location=loc)
        ob = bpy.context.active_object
        ob.name = "Softbox%d" % i
        ob.scale = (size[0], size[1], 1)
        ob.rotation_euler = rot
        ob.data.materials.append(strip_mat)
        ob.visible_camera = False
    # key, fill and rim area lights
    lights = [
        ("Key", (4.5, 4.2, 5.0), 950, 4.0, (1.0, 0.96, 0.90)),
        ("Fill", (-3.5, -4.5, 3.2), 380, 5.0, (0.82, 0.88, 1.0)),
        ("Rim", (-5.5, 2.5, 3.8), 800, 3.0, (0.9, 0.94, 1.0)),
        ("Front", (6.5, -1.5, 1.6), 300, 3.5, (1.0, 0.98, 0.95)),
    ]
    for (name, loc, energy, size, color) in lights:
        data = bpy.data.lights.new(name, "AREA")
        data.energy = energy
        data.shape = "RECTANGLE"
        data.size = size
        data.size_y = size * 0.55
        data.color = color
        ob = bpy.data.objects.new(name, data)
        bpy.context.collection.objects.link(ob)
        ob.location = loc
        look_at(ob, (0, 0, 0.55))
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    scene.cycles.max_bounces = 5
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 3
    scene.cycles.transmission_bounces = 2
    scene.cycles.transparent_max_bounces = 6
    for attr in ("caustics_reflective", "caustics_refractive"):
        if hasattr(scene.cycles, attr):
            setattr(scene.cycles, attr, False)
    scene.view_settings.view_transform = "AgX"
    for look in ("AgX - Medium High Contrast", "Medium High Contrast"):
        try:
            scene.view_settings.look = look
            break
        except Exception:
            continue
    scene.view_settings.exposure = 0.15

RENDER_VIEWS = [
    ("front34", (5.55, 4.35, 1.52), (-0.15, 0, 0.52), 55),
    ("rear34", (-5.55, 4.25, 1.68), (0.10, 0, 0.58), 55),
    ("side", (0.05, 8.1, 0.82), (0, 0, 0.56), 72),
    ("rear_chase", (-6.9, 1.35, 2.10), (0.55, 0, 0.52), 50),
    ("front_close", (3.75, 2.30, 1.02), (1.72, 0.62, 0.60), 62),
    ("rear_close", (-4.35, 2.55, 1.42), (-2.10, 0.15, 0.82), 62),
    # runtime cockpit eye: local x -0.16, height 1.14, driver side
    # offset 0.37, pitch about 0.85 degrees down, FOV 68 in game
    ("cockpit", (-0.16, 0.37, 1.14), (6.0, 0.37, 1.05), 16),
]

def render_views(outdir, quick=False, samples=24, only=None):
    scene = bpy.context.scene
    scene.render.resolution_x = 960 if quick else 1600
    scene.render.resolution_y = 540 if quick else 900
    scene.render.resolution_percentage = 100
    scene.cycles.samples = 14 if quick else samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.05 if quick else 0.028
    cam_data = bpy.data.cameras.new("ProofCam")
    cam = bpy.data.objects.new("ProofCam", cam_data)
    bpy.context.collection.objects.link(cam)
    scene.camera = cam
    views = RENDER_VIEWS[:4] if quick else RENDER_VIEWS
    if only:
        views = [v for v in RENDER_VIEWS if v[0] in only]
    written = []
    for (name, loc, target, lens) in views:
        cam.location = loc
        cam_data.lens = lens
        cam_data.clip_start = 0.03
        cam_data.clip_end = 100
        look_at(cam, target)
        path = os.path.join(outdir, "kaze-%s.png" % name)
        scene.render.filepath = path
        bpy.ops.render.render(write_still=True)
        written.append(path)
        print("RENDERED", path)
    return written

# --------------------------------------------------------------------------
# GLB validation (pure python, also runnable outside Blender)
# --------------------------------------------------------------------------

def _mat_mul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)]
            for i in range(4)]

def _node_matrix(node):
    if "matrix" in node:
        m = node["matrix"]
        return [[m[j * 4 + i] for j in range(4)] for i in range(4)]
    t = node.get("translation", [0, 0, 0])
    q = node.get("rotation", [0, 0, 0, 1])
    s = node.get("scale", [1, 1, 1])
    x, y, z, w = q
    rot = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    return [
        [rot[0][0] * s[0], rot[0][1] * s[1], rot[0][2] * s[2], t[0]],
        [rot[1][0] * s[0], rot[1][1] * s[1], rot[1][2] * s[2], t[1]],
        [rot[2][0] * s[0], rot[2][1] * s[1], rot[2][2] * s[2], t[2]],
        [0, 0, 0, 1],
    ]

def validate_glb(path):
    data = open(path, "rb").read()
    magic, version, length = struct.unpack("<III", data[:12])
    assert magic == 0x46546C67, "not a GLB"
    chunk_len, chunk_type = struct.unpack("<II", data[12:20])
    gltf = json.loads(data[20:20 + chunk_len])
    accessors = gltf.get("accessors", [])
    tris = 0
    prims = 0
    attrs_seen = set()
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            prims += 1
            attrs_seen.update(prim.get("attributes", {}).keys())
            if "indices" in prim:
                tris += accessors[prim["indices"]]["count"] // 3
            else:
                tris += accessors[prim["attributes"]["POSITION"]]["count"] // 3
    nodes = gltf.get("nodes", [])
    world = {}
    def walk(idx, parent_m):
        m = _mat_mul(parent_m, _node_matrix(nodes[idx]))
        world[idx] = m
        for child in nodes[idx].get("children", []):
            walk(child, m)
    identity = [[1 if i == j else 0 for j in range(4)] for i in range(4)]
    for scene in gltf.get("scenes", []):
        for root_idx in scene.get("nodes", []):
            walk(root_idx, identity)
    node_report = {}
    bbox_min = [1e9] * 3
    bbox_max = [-1e9] * 3
    for idx, node in enumerate(nodes):
        m = world.get(idx, identity)
        pos = (m[0][3], m[1][3], m[2][3])
        if node.get("name"):
            node_report[node["name"]] = [round(v, 4) for v in pos]
        if "mesh" in node:
            for prim in gltf["meshes"][node["mesh"]].get("primitives", []):
                acc = accessors[prim["attributes"]["POSITION"]]
                mn, mx = acc["min"], acc["max"]
                for cx in (mn[0], mx[0]):
                    for cy in (mn[1], mx[1]):
                        for cz in (mn[2], mx[2]):
                            p = [m[i][0] * cx + m[i][1] * cy +
                                 m[i][2] * cz + m[i][3] for i in range(3)]
                            for i in range(3):
                                bbox_min[i] = min(bbox_min[i], p[i])
                                bbox_max[i] = max(bbox_max[i], p[i])
    return {
        "file": os.path.basename(path),
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "triangles": tris,
        "primitives": prims,
        "materials": [m.get("name") for m in gltf.get("materials", [])],
        "attributes": sorted(attrs_seen),
        "bbox_min": [round(v, 4) for v in bbox_min],
        "bbox_max": [round(v, 4) for v in bbox_max],
        "size_m": [round(bbox_max[i] - bbox_min[i], 4) for i in range(3)],
        "nodes": node_report,
        "images": len(gltf.get("images", [])),
        "extensions": gltf.get("extensionsUsed", []),
    }

# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main(argv):
    parser = argparse.ArgumentParser(description="Kaze GT authoring")
    parser.add_argument("--lod", default="all", choices=["all", "0", "1", "2"])
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--quick", action="store_true",
                        help="960x540, 24 samples, three views")
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--outdir", default=os.path.expanduser(
        "~/workspace/your_files/arca-sport-asset-authoring-gate/kaze"))
    parser.add_argument("--models-dir", default=None)
    parser.add_argument("--blend", action="store_true",
                        help="save kaze-gt.blend beside this script")
    parser.add_argument("--validate", nargs="*", default=None)
    parser.add_argument("--views", default=None,
                        help="comma list: front34,rear34,side,rear_chase,front_close,rear_close")
    args = parser.parse_args(argv)
    if args.validate is not None:
        for path in args.validate:
            print(json.dumps(validate_glb(path), indent=1))
        return
    if bpy is None:
        parser.error("building requires Blender; use --validate outside it")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.abspath(os.path.join(script_dir, "..", ".."))
    models_dir = args.models_dir or os.path.join(
        project_dir, "public", "assets", "models")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(args.outdir, exist_ok=True)
    lods = [0, 1, 2] if args.lod == "all" else [int(args.lod)]
    do_render = args.render and not args.no_render

    bpy.ops.wm.read_factory_settings(use_empty=True)
    tex = build_textures()
    mats = build_materials(tex)
    metrics = {}
    for lod in lods:
        clear_scene_objects()
        root, objects = build_car(lod, mats)
        glb_path = os.path.join(models_dir, "kaze-gt-lod%d.glb" % lod)
        export_glb(objects, glb_path)
        metrics["lod%d" % lod] = validate_glb(glb_path)
        print("EXPORTED", glb_path, metrics["lod%d" % lod]["triangles"],
              "tris", metrics["lod%d" % lod]["primitives"], "prims",
              metrics["lod%d" % lod]["bytes"], "bytes")
        if lod == 0 and (do_render or args.blend):
            setup_studio()
            if do_render:
                render_views(args.outdir, quick=args.quick,
                             samples=args.samples,
                             only=args.views.split(",") if args.views else None)
            if args.blend:
                blend_path = os.path.join(script_dir, "kaze-gt.blend")
                bpy.ops.wm.save_as_mainfile(filepath=blend_path,
                                            compress=True)
                print("SAVED BLEND", blend_path,
                      os.path.getsize(blend_path), "bytes")
    metrics_path = os.path.join(args.outdir, "metrics.json")
    if os.path.exists(metrics_path):
        try:
            with open(metrics_path) as fh:
                merged = json.load(fh)
            merged.update(metrics)
            metrics = merged
        except Exception:
            pass
    with open(metrics_path, "w") as fh:
        json.dump(metrics, fh, indent=1)
    print("METRICS", metrics_path)
    for lod in lods:
        m = metrics["lod%d" % lod]
        print("LOD%d tris=%d prims=%d bytes=%d size=%s bbox_min=%s "
              "bbox_max=%s" % (lod, m["triangles"], m["primitives"],
                               m["bytes"], m["size_m"], m["bbox_min"],
                               m["bbox_max"]))
        for name in ("WheelFL_Steer", "WheelFR_Steer", "WheelRL_Steer",
                     "WheelRR_Steer", "SteeringWheel", "ExhaustFlameL",
                     "ExhaustFlameR"):
            print("  node", name, m["nodes"].get(name))

if __name__ == "__main__":
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    elif bpy is not None:
        argv = []
    else:
        argv = argv[1:]
    main(argv)
