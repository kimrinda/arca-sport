#!/usr/bin/env python3
"""Kaze GT hero car source geometry, Arca Sport Model 1 guide loft. Original procedural build.

Approach: one uncut continuous guide hull first (cross-section loft through
hand-set stations, Catmull-Rom in both directions, clamped so no overshoot
past the register heights), wheel arches formed by raising the lower profile
onto a concentric arch circle, then separate panels (hood, doors, decklid,
glass, fascias, wing) laid over the hull with physical shutline tubes.
Blueprint used for package proportions only: no badge, logo, name, traced
outline or trade dress. Axes +X nose, +Y up, +Z right, origin ground
midway between axles. The game GLBs are produced by tools/integrate_kaze_model1.py, which imports this geometry and applies the runtime contract, finish textures, baked AO, LOD simplification, and meshopt compression. Running this file directly writes a plain prototype GLB beside it.
"""
import json, math, struct
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent
# package
LEN, WID, HGT = 4.60, 1.785, 1.36
NOSE_X, TAIL_X = 2.24, -2.36
AXLE_F, AXLE_R = 1.3325, -1.3325
TRACK_HALF = 0.7425
TYRE_R = 0.3265
ARCH_R = 0.355

# ---------------------------------------------------------------- materials
# name: (baseColor linear rgb, metallic, roughness, alpha, emissive rgb)
MATS = {
    "Paint_BlueMetallic": ((0.006, 0.075, 0.40), 0.85, 0.29, 1.0, (0, 0, 0)),
    "Paint_ShadowBlue":   ((0.008, 0.08, 0.34), 0.75, 0.36, 1.0, (0, 0, 0)),
    "Glass_Tinted":       ((0.003, 0.007, 0.014), 0.0, 0.16, 0.58, (0, 0, 0)),
    "Carbon":             ((0.006, 0.006, 0.007), 0.35, 0.50, 1.0, (0, 0, 0)),
    "DarkTrim":           ((0.02, 0.02, 0.022), 0.1, 0.65, 1.0, (0, 0, 0)),
    "WheelWell":          ((0.008, 0.008, 0.009), 0.0, 0.95, 1.0, (0, 0, 0)),
    "Tyre":               ((0.01, 0.01, 0.011), 0.0, 0.94, 1.0, (0, 0, 0)),
    "Rim_Graphite":       ((0.16, 0.17, 0.19), 0.95, 0.30, 1.0, (0, 0, 0)),
    "Chrome":             ((0.75, 0.78, 0.82), 1.0, 0.14, 1.0, (0, 0, 0)),
    "LampLens":           ((0.65, 0.78, 0.95), 0.2, 0.12, 1.0, (0.25, 0.35, 0.5)),
    "LampReflector":      ((0.55, 0.6, 0.68), 1.0, 0.08, 1.0, (0, 0, 0)),
    "TailLamp":           ((0.45, 0.015, 0.02), 0.1, 0.2, 1.0, (0.55, 0.02, 0.02)),
    "Indicator":          ((0.6, 0.22, 0.01), 0.1, 0.3, 1.0, (0.4, 0.14, 0.0)),
    "BrakeSteel":         ((0.32, 0.33, 0.35), 0.95, 0.38, 1.0, (0, 0, 0)),
    "CaliperBlue":        ((0.01, 0.1, 0.55), 0.4, 0.4, 1.0, (0, 0, 0)),
    "Interior":           ((0.03, 0.03, 0.035), 0.0, 0.85, 1.0, (0, 0, 0)),
    "SeatLeather":        ((0.045, 0.04, 0.05), 0.0, 0.75, 1.0, (0, 0, 0)),
    "SeatStitch":         ((0.02, 0.2, 0.8), 0.0, 0.6, 1.0, (0, 0, 0)),
    "Plate":              ((0.9, 0.9, 0.88), 0.0, 0.5, 1.0, (0, 0, 0)),
    "GrilleMesh":         ((0.015, 0.015, 0.017), 0.3, 0.7, 1.0, (0, 0, 0)),
}

# ---------------------------------------------------------------- mesh store
class Part:
    """One GLB node; primitives split by material."""
    def __init__(self, name):
        self.name = name
        self.prims = {}  # mat -> dict verts, normals, uvs, idx
    def _p(self, mat):
        return self.prims.setdefault(mat, {"v": [], "n": [], "uv": [], "i": []})
    def add(self, verts, faces, mat, smooth=True, uvs=None):
        p = self._p(mat)
        base = len(p["v"])
        verts = [tuple(map(float, v)) for v in verts]
        if smooth:
            nrm = np.zeros((len(verts), 3))
            va = np.array(verts)
            for f in faces:
                a, b, c = va[f[0]], va[f[1]], va[f[2]]
                n = np.cross(b - a, c - a)
                for k in f:
                    nrm[k] += n
            ln = np.linalg.norm(nrm, axis=1, keepdims=True)
            ln[ln == 0] = 1.0
            nrm = nrm / ln
            p["v"].extend(verts)
            p["n"].extend([tuple(x) for x in nrm])
            p["uv"].extend(uvs if uvs else [(0.0, 0.0)] * len(verts))
            for f in faces:
                p["i"].extend([base + f[0], base + f[1], base + f[2]])
        else:
            va = np.array(verts)
            for f in faces:
                a, b, c = va[f[0]], va[f[1]], va[f[2]]
                n = np.cross(b - a, c - a)
                l = np.linalg.norm(n) or 1.0
                n = tuple(n / l)
                for k in f:
                    p["v"].append(verts[k]); p["n"].append(n)
                    p["uv"].append(uvs[k] if uvs else (0.0, 0.0))
                s = len(p["v"]) - 3
                p["i"].extend([s, s + 1, s + 2])

PARTS = []
def part(name):
    p = Part(name); PARTS.append(p); return p

def grid_faces(nu, nv, flip=False):
    faces = []
    for i in range(nu - 1):
        for j in range(nv - 1):
            a = i * nv + j; b = a + nv; c = b + 1; d = a + 1
            faces += [(a, d, c), (a, c, b)] if flip else [(a, b, c), (a, c, d)]
    return faces

def add_grid(p, mat, rows, flip=False, offset=0.0, ref=None, uvs=None):
    """rows: list of lists of xyz. Optional normal offset + auto-orient."""
    nu, nv = len(rows), len(rows[0])
    pts = np.array(rows, dtype=float).reshape(-1, 3)
    faces = grid_faces(nu, nv, flip)
    if offset or ref is not None:
        nrm = np.zeros_like(pts)
        for f in faces:
            n = np.cross(pts[f[1]] - pts[f[0]], pts[f[2]] - pts[f[0]])
            for k in f:
                nrm[k] += n
        ln = np.linalg.norm(nrm, axis=1, keepdims=True); ln[ln == 0] = 1
        nrm = nrm / ln
        if ref is not None:
            c = pts.mean(axis=0)
            if np.dot(nrm.mean(axis=0), c - np.array(ref)) < 0:
                faces = [(a, c2, b) for a, b, c2 in faces]
                nrm = -nrm
        pts = pts + nrm * offset
    p.add([tuple(x) for x in pts], faces, mat, smooth=True, uvs=uvs)
    return pts

def rot_matrix(rx=0.0, ry=0.0, rz=0.0):
    cx, sx, cy, sy, cz, sz = (math.cos(rx), math.sin(rx), math.cos(ry),
                              math.sin(ry), math.cos(rz), math.sin(rz))
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx

def add_box(p, mat, center, size, rot=(0, 0, 0), smooth=False):
    R = rot_matrix(*rot); c = np.array(center, float)
    sx, sy, sz = [s / 2 for s in size]
    corners = [(-sx, -sy, -sz), (sx, -sy, -sz), (sx, sy, -sz), (-sx, sy, -sz),
               (-sx, -sy, sz), (sx, -sy, sz), (sx, sy, sz), (-sx, sy, sz)]
    verts = [tuple(c + R @ np.array(v)) for v in corners]
    faces = [(0, 3, 2), (0, 2, 1), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
             (3, 7, 6), (3, 6, 2), (0, 4, 7), (0, 7, 3), (1, 2, 6), (1, 6, 5)]
    p.add(verts, faces, mat, smooth=smooth)

def add_rounded_box(p, mat, center, size, rot=(0, 0, 0), power=0.62, nu=22, nv=16):
    """Superellipsoid patch closed at poles; reads as a cushioned solid."""
    R = rot_matrix(*rot); c = np.array(center, float)
    half = np.array(size, float) / 2
    rows = []
    for i in range(nu + 1):
        phi = -math.pi / 2 + math.pi * i / nu
        row = []
        for j in range(nv + 1):
            th = 2 * math.pi * j / nv
            u = np.array([math.cos(phi) * math.cos(th), math.sin(phi),
                          math.cos(phi) * math.sin(th)])
            v = np.sign(u) * np.abs(u) ** power * half
            row.append(tuple(c + R @ v))
        rows.append(row)
    add_grid(p, mat, rows, flip=True)

def add_cyl(p, mat, center, axis, radius, length, seg=36, cap=True, r2=None):
    c = np.array(center, float); ax = np.array(axis, float)
    ax = ax / np.linalg.norm(ax)
    helper = np.array([0, 1, 0]) if abs(ax[1]) < 0.9 else np.array([1, 0, 0])
    u = np.cross(ax, helper); u /= np.linalg.norm(u)
    v = np.cross(ax, u)
    r2 = radius if r2 is None else r2
    rows = []
    for s, r in ((-length / 2, radius), (length / 2, r2)):
        rows.append([tuple(c + ax * s + r * (math.cos(2 * math.pi * j / seg) * u
                                             + math.sin(2 * math.pi * j / seg) * v))
                     for j in range(seg + 1)])
    add_grid(p, mat, rows)
    if cap:
        for s, r, sgn in ((-length / 2, radius, -1), (length / 2, r2, 1)):
            cc = c + ax * s
            ring = [tuple(cc + r * (math.cos(2 * math.pi * j / seg) * u
                                    + math.sin(2 * math.pi * j / seg) * v))
                    for j in range(seg)]
            verts = [tuple(cc)] + ring
            faces = [(0, 1 + (j + 1) % seg, 1 + j) if sgn < 0 else
                     (0, 1 + j, 1 + (j + 1) % seg) for j in range(seg)]
            p.add(verts, faces, mat, smooth=False)

def add_torus(p, mat, center, axis, R, r, seg=48, seg2=14, arc=(0.0, 2 * math.pi)):
    c = np.array(center, float); ax = np.array(axis, float)
    ax = ax / np.linalg.norm(ax)
    helper = np.array([0, 1, 0]) if abs(ax[1]) < 0.9 else np.array([1, 0, 0])
    u = np.cross(ax, helper); u /= np.linalg.norm(u)
    v = np.cross(ax, u)
    rows = []
    for i in range(seg + 1):
        a = arc[0] + (arc[1] - arc[0]) * i / seg
        ring_c = c + R * (math.cos(a) * u + math.sin(a) * v)
        radial = math.cos(a) * u + math.sin(a) * v
        rows.append([tuple(ring_c + r * (math.cos(2 * math.pi * j / seg2) * radial
                                         + math.sin(2 * math.pi * j / seg2) * ax))
                     for j in range(seg2 + 1)])
    add_grid(p, mat, rows)

def add_tube(p, mat, points, radius, seg=10, cap=True):
    pts = [np.array(q, float) for q in points]
    # parallel-transport-ish frames
    tan = []
    for i in range(len(pts)):
        a = pts[max(i - 1, 0)]; b = pts[min(i + 1, len(pts) - 1)]
        t = b - a; t = t / (np.linalg.norm(t) or 1); tan.append(t)
    helper = np.array([0, 1, 0]) if abs(tan[0][1]) < 0.9 else np.array([1, 0, 0])
    n = np.cross(tan[0], helper); n /= np.linalg.norm(n)
    rows = []
    for i, q in enumerate(pts):
        n = n - tan[i] * np.dot(n, tan[i])
        ln = np.linalg.norm(n)
        if ln < 1e-6:
            n = np.cross(tan[i], helper); ln = np.linalg.norm(n)
        n = n / ln
        bvec = np.cross(tan[i], n)
        rows.append([tuple(q + radius * (math.cos(2 * math.pi * j / seg) * n
                                         + math.sin(2 * math.pi * j / seg) * bvec))
                     for j in range(seg + 1)])
    add_grid(p, mat, rows)
    if cap:
        for idx in (0, -1):
            cc = pts[idx]
            ring = rows[idx][:-1]
            verts = [tuple(cc)] + ring
            faces = [(0, 1 + j, 1 + (j + 1) % seg) if idx == 0 else
                     (0, 1 + (j + 1) % seg, 1 + j) for j in range(seg)]
            p.add(verts, faces, mat, smooth=False)

def add_prism(p, mat, polygon, axis, a0, a1):
    """Extrude a 2D polygon (tuples in the plane perpendicular to axis).
    axis 'z': polygon is (x,y). axis 'y': polygon is (x,z). axis 'x': (z,y)."""
    def pt(q, a):
        if axis == 'z': return (q[0], q[1], a)
        if axis == 'y': return (q[0], a, q[1])
        return (a, q[1], q[0])
    n = len(polygon)
    verts = [pt(q, a0) for q in polygon] + [pt(q, a1) for q in polygon]
    faces = []
    # caps as fans (polygons used here are convex or near-convex)
    for j in range(1, n - 1):
        faces.append((0, j + 1, j))
        faces.append((n, n + j, n + j + 1))
    for j in range(n):
        k = (j + 1) % n
        faces.append((j, k, n + k)); faces.append((j, n + k, n + j))
    # orient by signed volume
    va = np.array(verts); vol = 0.0
    for f in faces:
        vol += np.dot(va[f[0]], np.cross(va[f[1]], va[f[2]]))
    if vol < 0:
        faces = [(a, c, b) for a, b, c in faces]
    p.add(verts, faces, mat, smooth=False)

def add_sphere(p, mat, center, radii, rot=(0, 0, 0), nu=20, nv=28):
    R = rot_matrix(*rot); c = np.array(center, float)
    rows = []
    for i in range(nu + 1):
        phi = -math.pi / 2 + math.pi * i / nu
        rows.append([tuple(c + R @ (np.array(radii) * np.array(
            [math.cos(phi) * math.cos(2 * math.pi * j / nv), math.sin(phi),
             math.cos(phi) * math.sin(2 * math.pi * j / nv)])))
            for j in range(nv + 1)])
    add_grid(p, mat, rows, flip=True)

# ---------------------------------------------------------------- guide hull
# Station params: x, y_top, w_top, w_inset, y_inset, w_shoulder, y_shoulder,
#                 w_upper, w_max, w_low, w_bottom
# Centerline registers follow the blueprint side proportions: the cowl
# sits at x 0.74 so the hood is 1.50 m long, not the 1.69 m drooping nose
# of 0.20.0. Nose top 0.72, hood 0.855 over the front axle, cowl 0.915,
# windshield to roof 1.345 at x 0.10, flat roof to -0.62, rear glass down
# to deck 0.998 at -1.44, then the deck to the tail.
STATIONS = [
    ( 2.24, 0.720, 0.50, 0.62, 0.625, 0.67, 0.56, 0.69, 0.700, 0.69, 0.64),
    ( 2.16, 0.745, 0.56, 0.74, 0.685, 0.80, 0.64, 0.83, 0.845, 0.83, 0.78),
    ( 2.02, 0.775, 0.60, 0.79, 0.72, 0.855, 0.70, 0.87, 0.875, 0.86, 0.81),
    ( 1.85, 0.800, 0.62, 0.81, 0.75, 0.875, 0.74, 0.885, 0.888, 0.87, 0.82),
    ( 1.60, 0.825, 0.63, 0.82, 0.775, 0.888, 0.785, 0.892, 0.8925, 0.875, 0.83),
    ( 1.3325, 0.855, 0.64, 0.83, 0.81, 0.8925, 0.83, 0.8925, 0.8925, 0.88, 0.84),
    ( 1.10, 0.878, 0.64, 0.82, 0.845, 0.88, 0.865, 0.875, 0.870, 0.855, 0.82),
    ( 0.88, 0.898, 0.63, 0.80, 0.875, 0.865, 0.895, 0.86, 0.855, 0.84, 0.81),
    ( 0.74, 0.915, 0.62, 0.78, 0.90, 0.855, 0.92, 0.85, 0.845, 0.835, 0.805),
    ( 0.52, 1.060, 0.615, 0.76, 0.94, 0.85, 0.925, 0.845, 0.842, 0.835, 0.805),
    ( 0.32, 1.225, 0.605, 0.73, 0.99, 0.85, 0.94, 0.845, 0.845, 0.838, 0.808),
    ( 0.10, 1.345, 0.60, 0.705, 1.03, 0.852, 0.95, 0.848, 0.848, 0.84, 0.81),
    (-0.25, 1.360, 0.60, 0.70, 1.04, 0.855, 0.955, 0.85, 0.850, 0.842, 0.812),
    (-0.62, 1.360, 0.595, 0.695, 1.04, 0.86, 0.96, 0.855, 0.858, 0.85, 0.82),
    (-0.88, 1.272, 0.605, 0.715, 1.01, 0.87, 0.97, 0.865, 0.870, 0.858, 0.83),
    (-1.14, 1.168, 0.63, 0.75, 0.99, 0.885, 0.98, 0.885, 0.888, 0.875, 0.845),
    (-1.3325, 1.108, 0.65, 0.78, 0.98, 0.8925, 0.985, 0.8925, 0.8925, 0.885, 0.85),
    (-1.44, 0.998, 0.68, 0.80, 0.962, 0.89, 0.962, 0.888, 0.890, 0.882, 0.85),
    (-1.68, 0.986, 0.70, 0.82, 0.94, 0.885, 0.93, 0.885, 0.888, 0.88, 0.85),
    (-1.96, 0.979, 0.71, 0.83, 0.928, 0.878, 0.918, 0.88, 0.882, 0.875, 0.845),
    (-2.14, 0.973, 0.70, 0.82, 0.918, 0.87, 0.908, 0.872, 0.875, 0.868, 0.84),
    (-2.36, 0.925, 0.64, 0.76, 0.895, 0.82, 0.875, 0.83, 0.815, 0.81, 0.785),
]
STATIONS.sort(key=lambda s: s[0])  # ascending x, tail to nose

def station_at(x):
    xs = [s[0] for s in STATIONS]
    if x <= xs[0]:
        return STATIONS[0]
    if x >= xs[-1]:
        return STATIONS[-1]
    i = max(k for k in range(len(xs) - 1) if xs[k] <= x)
    s0, s1 = STATIONS[i], STATIONS[i + 1]
    sm = STATIONS[max(i - 1, 0)]; sp = STATIONS[min(i + 2, len(STATIONS) - 1)]
    t = (x - s0[0]) / (s1[0] - s0[0])
    out = [x]
    for k in range(1, len(s0)):
        # Catmull-Rom, then clamp to the segment range: no register overshoot
        v = 0.5 * ((2 * s0[k]) + (-sm[k] + s1[k]) * t
                   + (2 * sm[k] - 5 * s0[k] + 4 * s1[k] - sp[k]) * t * t
                   + (-sm[k] + 3 * s0[k] - 3 * s1[k] + sp[k]) * t ** 3)
        lo, hi = min(s0[k], s1[k]), max(s0[k], s1[k])
        out.append(min(max(v, lo), hi))
    return tuple(out)

def profile_control(st):
    """13 half-profile control points (z, y), top centre to bottom centre."""
    _, yt, wt, wi, yi, wsh, ysh, wup, wmax, wlow, wbot = st
    y7 = min(0.55, ysh - 0.26)
    return [
        (0.0, yt),
        (0.45 * wt, yt - 0.006),
        (0.80 * wt, yt - 0.026),
        (wt, yt - 0.062),
        (wi, yi),
        (wsh + 0.003, ysh),
        (wup, max(ysh - 0.155, y7 + 0.05)),
        (wmax, y7),
        (wlow, 0.32),
        (wbot, 0.168),
        (0.80 * wbot, 0.122),
        (0.42 * wbot, 0.112),
        (0.0, 0.110),
    ]

def catmull(p0, p1, p2, p3, t):
    t2, t3 = t * t, t * t * t
    return tuple(0.5 * ((2 * p1[d]) + (-p0[d] + p2[d]) * t
                        + (2 * p0[d] - 5 * p1[d] + 4 * p2[d] - p3[d]) * t2
                        + (-p0[d] + 3 * p1[d] - 3 * p2[d] + p3[d]) * t3)
                 for d in range(2))

PROFILE_SUB = 6
def half_profile(x, sub=PROFILE_SUB):
    """Resampled half profile at station x, arch deformation applied.
    Returns list of (z, y, t) with t = control-point parameter 0..12."""
    ctrl = profile_control(station_at(x))
    # ghost points mirrored across centreline for clean crown/floor tangents
    ext = [(-ctrl[1][0], ctrl[1][1])] + ctrl + [(-ctrl[-2][0], ctrl[-2][1])]
    pts = []
    for seg in range(12):
        for s in range(sub):
            t = s / sub
            z, y = catmull(ext[seg], ext[seg + 1], ext[seg + 2], ext[seg + 3], t)
            pts.append([max(z, 0.0), y, seg + t])
    pts.append([0.0, ctrl[-1][1], 12.0])
    # wheel-arch cut: outer flank points inside the arch circle rise onto
    # the concentric arch lip; floor edge tucks inboard to form the well tub
    for axle in (AXLE_F, AXLE_R):
        dx = x - axle
        if abs(dx) < ARCH_R:
            y_lip = TYRE_R + math.sqrt(ARCH_R ** 2 - dx * dx)
            for q in pts:
                if q[0] > 0.60 and q[1] < y_lip:
                    q[1] = y_lip
                    q[0] *= 0.998
                elif q[0] <= 0.60 and q[2] > 9.5:
                    q[0] = min(q[0], 0.575)
    return pts

def hull_point(x, t):
    """Surface point at station x, profile parameter t in [-12, 12]
    (negative t mirrors to the left side)."""
    side = 1.0 if t >= 0 else -1.0
    prof = half_profile(x, sub=12)
    tt = min(abs(t), 12.0)
    for i in range(len(prof) - 1):
        if prof[i][2] <= tt <= prof[i + 1][2]:
            span = prof[i + 1][2] - prof[i][2] or 1.0
            f = (tt - prof[i][2]) / span
            z = prof[i][0] + f * (prof[i + 1][0] - prof[i][0])
            y = prof[i][1] + f * (prof[i + 1][1] - prof[i][1])
            return (x, y, side * z)
    z, y, _ = prof[-1]
    return (x, y, side * z)

def build_hull():
    p = part("GuideHull")
    xs = []
    x = TAIL_X
    while x < NOSE_X - 1e-9:
        xs.append(round(x, 5)); x += 0.014
    xs.append(NOSE_X)
    rings = []
    for x in xs:
        half = half_profile(x)
        ring = [(x, y, z) for z, y, _ in half]
        ring += [(x, y, -z) for z, y, _ in reversed(half[1:-1])]
        rings.append(ring)
    nu, nv = len(rings), len(rings[0])
    half_n = len(half_profile(0.0))
    # material per quad: floor + well tub dark, sill carbon, rest paint
    by_mat = {}
    for i in range(nu - 1):
        xm = 0.5 * (xs[i] + xs[i + 1])
        near_arch = min(abs(xm - AXLE_F), abs(xm - AXLE_R)) < ARCH_R + 0.02
        for j in range(nv):
            jj = (j + 1) % nv
            # profile parameter of this ring segment (right half then left)
            tj = j / PROFILE_SUB if j < half_n else (nv - j) / PROFILE_SUB
            if tj >= 9.8:
                mat = "WheelWell" if near_arch else "Carbon"
            elif tj >= 8.8:
                mat = "WheelWell" if near_arch else "DarkTrim"
            elif near_arch and tj >= 6.5:
                # arch lip band stays paint; raised flank inside arch is well
                mat = "Paint_BlueMetallic"
            else:
                mat = "Paint_BlueMetallic"
            a = i * nv + j; b = (i + 1) * nv + j
            c = (i + 1) * nv + jj; d = i * nv + jj
            by_mat.setdefault(mat, []).extend([(a, b, c), (a, c, d)])
    verts = [v for ring in rings for v in ring]
    # orient: signed volume must be positive
    va = np.array(verts); vol = 0.0
    for faces in by_mat.values():
        for f in faces[::37]:
            vol += np.dot(va[f[0]], np.cross(va[f[1]], va[f[2]]))
    for mat, faces in by_mat.items():
        if vol < 0:
            faces = [(a, c, b) for a, b, c in faces]
        p.add(verts, faces, mat, smooth=True)
    # end caps (fascia panels dress these faces)
    for ring, x, sgn in ((rings[0], TAIL_X, -1), (rings[-1], NOSE_X, 1)):
        c = (x, 0.52, 0.0)
        verts = [c] + list(ring)
        faces = []
        for j in range(nv):
            k = (j + 1) % nv
            faces.append((0, 1 + j, 1 + k) if sgn > 0 else (0, 1 + k, 1 + j))
        # check cap normal direction, flip if needed
        va = np.array(verts)
        n = np.cross(va[faces[10][1]] - va[faces[10][0]],
                     va[faces[10][2]] - va[faces[10][0]])
        if n[0] * sgn < 0:
            faces = [(a, c2, b) for a, b, c2 in faces]
        p.add(verts, faces, "Paint_BlueMetallic", smooth=False)
    return p

# ---------------------------------------------------------------- panels
def hull_patch(name, mat, x0, x1, t0, t1, nx=48, nt=24, offset=0.005,
               x_front=None, x_rear=None):
    """Patch over the hull surface. x_front/x_rear optionally give the
    x edge as a function of t (slanted window/pillar edges)."""
    p = part(name)
    rows = []
    for i in range(nx + 1):
        u = i / nx
        row = []
        for j in range(nt + 1):
            t = t0 + (t1 - t0) * j / nt
            xa = x_front(t) if x_front else x0
            xb = x_rear(t) if x_rear else x1
            x = xa + (xb - xa) * u
            row.append(hull_point(x, t))
        rows.append(row)
    add_grid(p, mat, rows, offset=offset, ref=(rows[nx // 2][nt // 2][0], 0.55, 0.0))
    return p, rows

def shutline(name, points, radius=0.006, mat="DarkTrim"):
    p = part(name)
    add_tube(p, mat, points, radius, seg=8)
    return p

def edge_points(x0, x1, t, n=40, offset=0.007):
    pts = []
    for i in range(n + 1):
        x = x0 + (x1 - x0) * i / n
        q = hull_point(x, t)
        pts.append((q[0], q[1] + offset * 0.4, q[2] + math.copysign(offset, t or 1)))
    return pts

def build_panels():
    # hood, roof (carbon), decklid: separate top panels with shutlines
    hull_patch("HoodPanel", "Paint_BlueMetallic", 2.04, 0.73, -2.82, 2.82, 72, 36, 0.004)
    hull_patch("RoofPanel", "Carbon", 0.08, -0.69, -2.72, 2.72, 40, 32, 0.005)
    hull_patch("DecklidPanel", "Paint_BlueMetallic", -1.46, -2.30, -2.78, 2.78, 44, 32, 0.004)
    for s in (1, -1):
        shutline(f"HoodShutline_{'R' if s>0 else 'L'}", edge_points(2.03, 0.74, s * 2.86, 56))
        shutline(f"DecklidShutline_{'R' if s>0 else 'L'}", edge_points(-1.47, -2.29, s * 2.82, 40))
        # hood vents, dark inset louvres
        hull_patch(f"HoodVent_{'R' if s>0 else 'L'}", "DarkTrim",
                   1.82, 1.56, s * 1.25, s * 1.95, 20, 10, 0.007)
        for k in range(4):
            xv = 1.78 - k * 0.055
            shutline(f"HoodVentSlat_{'R' if s>0 else 'L'}{k}",
                     [hull_point(xv, s * (1.32 + 0.56 * i / 8)) for i in range(9)],
                     0.007, "Paint_ShadowBlue")
    for s in (1, -1):
        shutline(f"RoofRail_{'R' if s>0 else 'L'}",
                 edge_points(0.075, -0.685, s * 2.82, 32, 0.006), 0.013,
                 "Paint_BlueMetallic")
    shutline("HoodShutlineFront",
             [hull_point(2.045, t) for t in np.linspace(-2.86, 2.86, 36)], 0.006)
    shutline("HoodShutlineRear",
             [hull_point(0.735, t) for t in np.linspace(-2.86, 2.86, 36)], 0.006)
    # glasshouse: windshield, rear glass, side glass with slanted edges
    hull_patch("Windshield", "Glass_Tinted", 0.69, 0.075, -2.78, 2.78, 36, 36, 0.006)
    hull_patch("RearGlass", "Glass_Tinted", -0.73, -1.39, -2.55, 2.55, 36, 32, 0.006)
    for s in (1, -1):
        tag = 'R' if s > 0 else 'L'
        # side glass: t 3.2 (roof edge) to 4.72 (beltline); front edge raked
        def xf(t, s=s):
            f = (abs(t) - 3.2) / 1.52
            return 0.15 + 0.42 * min(max(f, 0), 1)
        def xr(t, s=s):
            f = (abs(t) - 3.2) / 1.52
            return -0.72 - 0.20 * min(max(f, 0), 1)
        hull_patch(f"SideGlass_{tag}", "Glass_Tinted", 0, 0, s * 3.2, s * 4.72,
                   56, 18, 0.006, x_front=xf, x_rear=xr)
        # A-pillar paint strip + C-sail paint strip over the glass edges
        shutline(f"APillar_{tag}",
                 [hull_point(xf(s * (3.2 + 1.52 * i / 20)) + 0.012,
                             s * (3.2 + 1.52 * i / 20)) for i in range(21)],
                 0.014, "Paint_BlueMetallic")
        shutline(f"CSail_{tag}",
                 [hull_point(xr(s * (3.2 + 1.52 * i / 20)) - 0.05,
                             s * (3.2 + 1.52 * i / 20)) for i in range(21)],
                 0.030, "Paint_BlueMetallic")
        # B-pillar dark strip
        shutline(f"BPillar_{tag}",
                 [hull_point(-0.36, s * (3.25 + 1.42 * i / 16)) for i in range(17)],
                 0.016, "DarkTrim")
        # chrome beltline strip under side glass
        shutline(f"BeltlineChrome_{tag}", edge_points(0.56, -0.94, s * 4.86, 48, 0.006),
                 0.008, "Chrome")
    # doors: separate flank panels, handles, shutlines, crease highlight
    for s in (1, -1):
        tag = 'R' if s > 0 else 'L'
        hull_patch(f"DoorPanel_{tag}", "Paint_BlueMetallic", 0.62, -0.76,
                   s * 5.02, s * 8.62, 64, 30, 0.0045)
        shutline(f"DoorShutFront_{tag}",
                 [hull_point(0.625, s * (5.05 + 3.5 * i / 24)) for i in range(25)], 0.006)
        shutline(f"DoorShutRear_{tag}",
                 [hull_point(-0.765, s * (5.05 + 3.5 * i / 24)) for i in range(25)], 0.006)
        shutline(f"DoorShutBottom_{tag}", edge_points(0.62, -0.76, s * 8.66, 48), 0.006)
        # sculpted crease: shadow-blue ribbon sweeping up to the haunch
        pts = []
        for i in range(49):
            x = 1.05 - 1.92 * i / 48
            t = s * (6.55 - 0.55 * (i / 48) ** 2)
            q = hull_point(x, t)
            pts.append((q[0], q[1], q[2] + s * 0.004))
        shutline(f"FlankCrease_{tag}", pts, 0.013, "Paint_ShadowBlue")
        hull_patch(f"SideIntake_{tag}", "Paint_ShadowBlue", -0.85, -1.04,
                   s * 6.15, s * 7.35, 20, 14, 0.006)
        shutline(f"SideIntakeLip_{tag}",
                 [hull_point(-0.85 - 0.19 * i / 20, s * 6.13) for i in range(21)],
                 0.009, "Paint_BlueMetallic")
        # door handle + fender vent behind front wheel + fuel flap (right)
        q = hull_point(-0.54, s * 5.45)
        p = part(f"DoorHandle_{tag}")
        add_rounded_box(p, "Chrome", (q[0], q[1], q[2] + s * 0.012),
                        (0.17, 0.028, 0.024), power=0.5, nu=10, nv=14)
        q = hull_point(0.86, s * 6.1)
        p = part(f"FenderVent_{tag}")
        add_rounded_box(p, "Carbon", (q[0], q[1], q[2] + s * 0.006),
                        (0.20, 0.075, 0.03), rot=(0, 0, -0.10), power=0.55, nu=12, nv=16)
    # wipers parked at windshield base
    for s, z0 in ((1, 0.28), (-1, -0.28)):
        p = part(f"Wiper_{'R' if s>0 else 'L'}")
        pts = [(0.725, 0.925, z0 - s * 0.24), (0.705, 0.94, z0),
               (0.685, 0.955, z0 + s * 0.22)]
        add_tube(p, "DarkTrim", pts, 0.008, seg=8)
    # shark-fin antenna on roof rear
    p = part("AntennaFin")
    add_prism(p, "Carbon", [(-0.58, 1.352), (-0.72, 1.352), (-0.70, 1.380),
                            (-0.62, 1.374)], 'z', -0.016, 0.016)

# ---------------------------------------------------------------- fascias
def fascia_patch(name, mat, z_half, y0, y1, x_base, curve, nz=36, ny=14):
    """Curved panel on the nose/tail face: x falls back toward the edges."""
    p = part(name)
    sgn = 1 if x_base > 0 else -1
    rows = []
    for i in range(nz + 1):
        z = -z_half + 2 * z_half * i / nz
        row = []
        for j in range(ny + 1):
            y = y0 + (y1 - y0) * j / ny
            x = x_base - sgn * curve * (z / z_half) ** 2 \
                - sgn * 0.008 * ((y - (y0 + y1) / 2) / max((y1 - y0) / 2, 1e-6)) ** 2
            row.append((x, y, z))
        rows.append(row)
    add_grid(p, mat, rows, ref=(0.0, 0.55, 0.0))
    return p

def rounded_rect_path(cx, cy, cz, w, h, r, plane='zy', n=10):
    pts = []
    corners = [(w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90),
               (-w / 2 + r, -h / 2 + r, 180), (w / 2 - r, -h / 2 + r, 270)]
    for cxx, cyy, a0 in corners:
        for i in range(n + 1):
            a = math.radians(a0 + 90 * i / n)
            u = cxx + r * math.cos(a); v = cyy + r * math.sin(a)
            pts.append((cx, cy + v, cz + u) if plane == 'zy' else (cx + u, cy + v, cz))
    pts.append(pts[0])
    return pts

def face_skin(name, mat, x_base, width_profile, curve=0.012, nz=40, ny=22):
    """Bumper face skin over the hull end cap; width follows the section so
    corners never stick out past the body silhouette."""
    p = part(name)
    sgn = 1 if x_base > 0 else -1
    ys = [q[0] for q in width_profile]
    def halfw(y):
        for i in range(len(width_profile) - 1):
            y0, w0 = width_profile[i]; y1, w1 = width_profile[i + 1]
            if y0 <= y <= y1:
                return w0 + (w1 - w0) * (y - y0) / (y1 - y0)
        return width_profile[-1][1]
    rows = []
    for j in range(ny + 1):
        y = ys[0] + (ys[-1] - ys[0]) * j / ny
        w = halfw(y)
        rows.append([(x_base - sgn * curve * (2 * i / nz - 1) ** 2, y,
                      -w + 2 * w * i / nz) for i in range(nz + 1)])
    add_grid(p, mat, rows, ref=(0.0, 0.55, 0.0))
    return p

def build_front():
    face_skin("NoseFace", "Paint_BlueMetallic", 2.2435,
              [(0.125, 0.60), (0.20, 0.655), (0.32, 0.685), (0.52, 0.67),
               (0.66, 0.635), (0.725, 0.52)])
    # main grille: dark mesh panel, chrome surround, vertical slats
    fascia_patch("GrillePanel", "GrilleMesh", 0.40, 0.555, 0.705, 2.262, 0.010)
    p = part("GrilleSurround")
    pts = rounded_rect_path(2.266, 0.63, 0.0, 0.84, 0.175, 0.07)
    pts = [(x - 0.010 * (z / 0.42) ** 2, y, z) for x, y, z in pts]
    add_tube(p, "Chrome", pts, 0.013, seg=10)
    p = part("GrilleSlats")
    for k in range(15):
        z = -0.35 + 0.05 * k
        x = 2.264 - 0.010 * (z / 0.42) ** 2
        add_box(p, "DarkTrim", (x, 0.63, z), (0.012, 0.135, 0.016),
                rot=(0, -0.35 * z / 0.42, 0))
    add_box(p, "Chrome", (2.268, 0.63, 0.0), (0.014, 0.02, 0.72))
    # lower intake + slats + fog lamps
    fascia_patch("LowerIntake", "GrilleMesh", 0.56, 0.215, 0.425, 2.262, 0.010)
    p = part("IntakeSlats")
    for k in range(3):
        y = 0.265 + 0.055 * k
        pts = [(2.266 - 0.010 * (z / 0.56) ** 2, y, z)
               for z in np.linspace(-0.52, 0.52, 25)]
        add_tube(p, "DarkTrim", pts, 0.009, seg=8)
    for s in (1, -1):
        tag = 'R' if s > 0 else 'L'
        # headlamp cluster: housing, twin round projectors, LED ring, indicator
        p = part(f"Headlamp_{tag}")
        cx, cy, cz = 2.185, 0.715, s * 0.565
        add_sphere(p, "DarkTrim", (cx - 0.045, cy, cz), (0.08, 0.08, 0.152),
                   rot=(0, s * -0.18, 0), nu=18, nv=30)
        for dz, r in ((-s * 0.075, 0.052), (s * 0.065, 0.062)):
            lx = cx + 0.045 - 0.25 * abs(dz)
            add_cyl(p, "LampReflector", (lx - 0.02, cy + 0.005, cz + dz),
                    (1, 0, s * 0.16), r, 0.07, seg=36)
            add_sphere(p, "LampLens", (lx + 0.012, cy + 0.005, cz + dz),
                       (0.028, r * 0.92, r * 0.92), nu=14, nv=28)
            add_torus(p, "Chrome", (lx + 0.018, cy + 0.005, cz + dz),
                      (1, 0, s * 0.16), r + 0.006, 0.007, seg=40, seg2=8)
        pts = [(cx + 0.055 - 0.35 * abs(z - cz), cy - 0.062, z)
               for z in np.linspace(cz - s * 0.14, cz + s * 0.14, 16)]
        add_tube(p, "LampLens", pts, 0.010, seg=8)
        add_box(p, "Indicator", (cx - 0.005, cy + 0.052, cz + s * 0.132),
                (0.045, 0.026, 0.06), rot=(0, s * -0.3, 0))
        # fog lamp in lower intake corner
        p = part(f"FogLamp_{tag}")
        add_cyl(p, "LampReflector", (2.222, 0.315, s * 0.615), (1, 0, s * 0.25),
                0.042, 0.05, seg=28)
        add_sphere(p, "LampLens", (2.248, 0.315, s * 0.615), (0.02, 0.038, 0.038),
                   nu=12, nv=24)
        # bumper corner intake blade
        p = part(f"BumperBlade_{tag}")
        add_prism(p, "Carbon", [(2.06, 0.22), (2.235, 0.26), (2.24, 0.38),
                                (2.09, 0.42)], 'z', s * 0.70, s * 0.755)
    # splitter + support rods
    p = part("FrontSplitter")
    add_prism(p, "Carbon",
              [(1.92, -0.72), (2.24, -0.78), (2.30, -0.55), (2.30, 0.55),
               (2.24, 0.78), (1.92, 0.72)], 'y', 0.082, 0.104)

def build_rear():
    face_skin("TailFace", "Paint_BlueMetallic", -2.3635,
              [(0.13, 0.74), (0.32, 0.805), (0.55, 0.825), (0.80, 0.82),
               (0.90, 0.76), (0.935, 0.64)])
    # tail panel register, quad round lamps, plate, diffuser, exhausts
    fascia_patch("TailPanel", "DarkTrim", 0.72, 0.70, 0.905, -2.372, 0.018)
    p = part("TailPanelTrim")
    pts = [(-2.376 + 0.018 * (z / 0.72) ** 2, 0.905, z)
           for z in np.linspace(-0.70, 0.70, 29)]
    add_tube(p, "Chrome", pts, 0.009, seg=8)
    for s in (1, -1):
        tag = 'R' if s > 0 else 'L'
        p = part(f"TailLamp_{tag}")
        for dz, r in ((0.40, 0.066), (0.615, 0.078)):
            z = s * dz
            x = -2.374 + 0.018 * (z / 0.72) ** 2
            add_cyl(p, "DarkTrim", (x + 0.015, 0.805, z), (1, 0, 0), r + 0.012,
                    0.05, seg=40)
            add_cyl(p, "TailLamp", (x - 0.008, 0.805, z), (1, 0, 0), r, 0.035,
                    seg=40)
            add_torus(p, "Chrome", (x - 0.026, 0.805, z), (1, 0, 0), r + 0.004,
                      0.007, seg=44, seg2=8)
            add_cyl(p, "LampLens", (x - 0.028, 0.805, z), (1, 0, 0), r * 0.38,
                    0.012, seg=28)
        add_box(p, "Indicator", (-2.378, 0.72, s * 0.62), (0.025, 0.026, 0.15))
        # exhaust: pipe, rolled tip, dark bore
        p = part(f"Exhaust_{tag}")
        add_cyl(p, "Chrome", (-2.338, 0.245, s * 0.545), (1, 0, 0), 0.047,
                0.155, seg=36, cap=False)
        add_torus(p, "Chrome", (-2.414, 0.245, s * 0.545), (1, 0, 0), 0.044,
                  0.008, seg=36, seg2=10)
        add_cyl(p, "WheelWell", (-2.402, 0.245, s * 0.545), (1, 0, 0), 0.040,
                0.02, seg=32)
    # number plate with printed texture (generic, no brand)
    p = part("RearPlate")
    add_box(p, "DarkTrim", (-2.372, 0.545, 0.0), (0.018, 0.165, 0.485))
    verts = [(-2.383, 0.468, -0.228), (-2.383, 0.468, 0.228),
             (-2.383, 0.622, 0.228), (-2.383, 0.622, -0.228)]
    uvs = [(0, 1), (1, 1), (1, 0), (0, 0)]
    p.add(verts, [(0, 1, 2), (0, 2, 3)], "Plate", smooth=False, uvs=uvs)
    for s in (1, -1):
        add_cyl(p, "LampLens", (-2.378, 0.645, s * 0.12), (1, 0, 0), 0.012,
                0.015, seg=14)
    # rear bumper lower + diffuser with fins
    fascia_patch("RearBumperLower", "Paint_ShadowBlue", 0.70, 0.32, 0.66,
                 -2.380, 0.010)
    p = part("RearDiffuser")
    add_prism(p, "Carbon", [(-2.02, 0.10), (-2.38, 0.13), (-2.39, 0.30),
                            (-2.10, 0.30)], 'z', -0.68, 0.68)
    for k in range(7):
        z = -0.54 + 0.18 * k
        add_prism(p, "Carbon", [(-2.08, 0.115), (-2.40, 0.135), (-2.40, 0.285),
                                (-2.14, 0.285)], 'z', z - 0.008, z + 0.008)
    # ducktail lip on decklid trailing edge
    p = part("DucktailLip")
    pts = [(-2.315 + 0.05 * (z / 0.66) ** 2, 0.972 - 0.02 * (z / 0.66) ** 2, z)
           for z in np.linspace(-0.66, 0.66, 29)]
    add_tube(p, "Carbon", pts, 0.016, seg=10)

def build_wing_mirrors_skirts():
    # two-element look from one thick tilted blade matching the side
    # register (top ~1.20, underside slanting 1.115..1.14), span 1.56
    p = part("RearWing")
    blade = [(-2.385, 1.118), (-2.045, 1.142), (-2.005, 1.182),
             (-2.10, 1.200), (-2.315, 1.196), (-2.40, 1.162)]
    add_prism(p, "Carbon", blade, 'z', -0.78, 0.78)
    # gurney flap on trailing edge
    add_box(p, "Carbon", (-2.396, 1.178, 0.0), (0.012, 0.032, 1.52),
            rot=(0, 0, 0.35))
    for s in (1, -1):
        tag = 'R' if s > 0 else 'L'
        # endplate inside blade chord/height envelope
        add_prism(p, "Carbon",
                  [(-2.40, 1.095), (-2.01, 1.12), (-1.995, 1.205),
                   (-2.33, 1.21), (-2.415, 1.17)], 'z', s * 0.775, s * 0.792)
        # swan-neck pedestal: deck to blade underside, visibly attached
        add_prism(p, "Carbon",
                  [(-2.30, 0.955), (-2.13, 0.965), (-2.16, 1.155),
                   (-2.27, 1.145)], 'z', s * 0.40, s * 0.45)
        add_box(p, "Carbon", (-2.215, 0.962, s * 0.425), (0.24, 0.025, 0.11))
        for dz in (-0.03, 0.03):
            add_cyl(p, "Chrome", (-2.215, 0.978, s * 0.425 + dz), (0, 1, 0),
                    0.011, 0.014, seg=14)
    for s in (1, -1):
        tag = 'R' if s > 0 else 'L'
        # mirror: stalk from A-pillar base, painted housing, glass face
        p = part(f"Mirror_{tag}")
        base = hull_point(0.52, s * 4.9)
        add_tube(p, "DarkTrim", [(base[0], base[1], base[2]),
                                 (0.51, 1.005, s * 0.868)], 0.016, seg=10)
        add_rounded_box(p, "Paint_BlueMetallic", (0.495, 1.03, s * 0.888),
                        (0.17, 0.095, 0.075), rot=(0, s * -0.10, 0),
                        power=0.55, nu=16, nv=20)
        add_rounded_box(p, "Glass_Tinted", (0.425, 1.03, s * 0.888),
                        (0.03, 0.075, 0.058), rot=(0, s * -0.10, 0),
                        power=0.5, nu=12, nv=16)
        add_box(p, "Indicator", (0.555, 1.005, s * 0.898), (0.10, 0.016, 0.03))
        # side skirt between arches + arch lip flares (paint) + inner lip
        p = part(f"SideSkirt_{tag}")
        add_prism(p, "Carbon",
                  [(0.94, 0.115), (0.88, 0.20), (-0.88, 0.20), (-0.94, 0.115)],
                  'z', s * 0.795, s * 0.852)
        for axle, an in ((AXLE_F, 'F'), (AXLE_R, 'R')):
            p = part(f"ArchLip_{an}{tag}")
            pts = []
            for i in range(57):
                a = math.radians(-8 + 196 * i / 56)
                pts.append((axle + (ARCH_R + 0.004) * math.cos(a),
                            TYRE_R + (ARCH_R + 0.004) * math.sin(a),
                            s * 0.882))
            add_tube(p, "Paint_BlueMetallic", pts, 0.021, seg=12)
            pts = [(axle + (ARCH_R - 0.012) * math.cos(math.radians(-6 + 192 * i / 48)),
                    TYRE_R + (ARCH_R - 0.012) * math.sin(math.radians(-6 + 192 * i / 48)),
                    s * 0.862) for i in range(49)]
            add_tube(p, "DarkTrim", pts, 0.010, seg=8)

# ---------------------------------------------------------------- wheels
def build_wheel(axle, side, width, tag):
    p = part(f"Wheel_{tag}")
    cz = side * TRACK_HALF
    # tyre: lathe profile (axial fraction of width, radius) with two
    # circumferential grooves; outer sidewall bulge, bead tucked to rim
    prof = [(-0.50, 0.242), (-0.525, 0.282), (-0.50, 0.310), (-0.40, 0.3240),
            (-0.24, TYRE_R), (-0.17, 0.3228), (-0.10, TYRE_R),
            (0.10, TYRE_R), (0.17, 0.3228), (0.24, TYRE_R),
            (0.40, 0.3240), (0.50, 0.310), (0.525, 0.282), (0.50, 0.242)]
    seg = 120
    rows = []
    for af, r in prof:
        a = af * width
        rows.append([(axle + r * math.cos(2 * math.pi * j / seg),
                      TYRE_R + r * math.sin(2 * math.pi * j / seg),
                      cz + side * a) for j in range(seg + 1)])
    add_grid(p, "Tyre", rows, ref=(axle, TYRE_R, cz + side * 2))
    # tread sipes: angled blocks around the contact band
    for k in range(36):
        a = 2 * math.pi * k / 36
        for af in (-0.26, 0.0, 0.26):
            r = TYRE_R - 0.0045
            cx = axle + r * math.cos(a); cy = TYRE_R + r * math.sin(a)
            add_box(p, "Tyre", (cx, cy, cz + side * af * width),
                    (0.045, 0.006, width * 0.20),
                    rot=(0, 0.5 if af else -0.5, a - math.pi / 2))
    # rim barrel + outer lip ring
    rows = []
    for af, r in ((-0.46, 0.238), (-0.30, 0.232), (0.30, 0.232),
                  (0.44, 0.242), (0.50, 0.250), (0.52, 0.244)):
        rows.append([(axle + r * math.cos(2 * math.pi * j / 96),
                      TYRE_R + r * math.sin(2 * math.pi * j / 96),
                      cz + side * af * width) for j in range(97)])
    add_grid(p, "Rim_Graphite", rows, ref=(axle, TYRE_R, cz + side * 2))
    face_z = cz + side * width * 0.40
    # five split spokes (twin five), tapered boxes from hub to lip
    for k in range(5):
        for off in (-0.115, 0.115):
            a = 2 * math.pi * k / 5 + off + 0.35
            mid_r = 0.155
            cx = axle + mid_r * math.cos(a); cy = TYRE_R + mid_r * math.sin(a)
            add_box(p, "Rim_Graphite", (cx, cy, face_z),
                    (0.185, 0.040, width * 0.20), rot=(0, 0, a))
    # hub, centre cap, lug nuts
    add_cyl(p, "Rim_Graphite", (axle, TYRE_R, face_z), (0, 0, side), 0.062,
            width * 0.22, seg=36)
    add_cyl(p, "CaliperBlue", (axle, TYRE_R, face_z + side * width * 0.115),
            (0, 0, side), 0.030, 0.012, seg=28)
    for k in range(5):
        a = 2 * math.pi * k / 5 + 0.35
        add_cyl(p, "Chrome",
                (axle + 0.042 * math.cos(a), TYRE_R + 0.042 * math.sin(a),
                 face_z + side * width * 0.11), (0, 0, side), 0.009, 0.016,
                seg=6)
    # brake disc with drilled holes + caliper
    disc_z = cz + side * width * 0.16
    rows = []
    for af, r in ((-0.035, 0.085), (-0.035, 0.175), (0.0, 0.180),
                  (0.035, 0.175), (0.035, 0.085)):
        rows.append([(axle + r * math.cos(2 * math.pi * j / 96),
                      TYRE_R + r * math.sin(2 * math.pi * j / 96),
                      disc_z + af) for j in range(97)])
    add_grid(p, "BrakeSteel", rows, ref=(axle, TYRE_R, cz + side * 2))
    for k in range(14):
        a = 2 * math.pi * k / 14
        add_cyl(p, "WheelWell",
                (axle + 0.145 * math.cos(a), TYRE_R + 0.145 * math.sin(a),
                 disc_z + side * 0.036), (0, 0, side), 0.008, 0.006, seg=10)
    cal_a = 2.55 if axle > 0 else 0.6
    add_rounded_box(p, "CaliperBlue",
                    (axle + 0.145 * math.cos(cal_a),
                     TYRE_R + 0.145 * math.sin(cal_a), disc_z),
                    (0.075, 0.16, 0.075), rot=(0, 0, cal_a), power=0.6,
                    nu=12, nv=16)
    # valve stem
    a = 1.1
    add_cyl(p, "DarkTrim",
            (axle + 0.235 * math.cos(a), TYRE_R + 0.235 * math.sin(a),
             cz + side * width * 0.42), (math.cos(a), math.sin(a), 0),
            0.006, 0.03, seg=8)

def build_underbody():
    p = part("UnderbodyDetail")
    # centre tunnel + exhaust run + rear muffler under the flat floor
    add_box(p, "DarkTrim", (-0.2, 0.108, 0.0), (3.1, 0.02, 0.34))
    for s in (1, -1):
        add_tube(p, "BrakeSteel",
                 [(1.15, 0.118, s * 0.16), (0.2, 0.112, s * 0.24),
                  (-1.2, 0.112, s * 0.34), (-2.05, 0.145, s * 0.50),
                  (-2.30, 0.20, s * 0.545)], 0.026, seg=14)
        add_box(p, "DarkTrim", (0.55, 0.108, s * 0.55), (0.7, 0.018, 0.05))
        add_box(p, "DarkTrim", (-0.75, 0.108, s * 0.55), (0.7, 0.018, 0.05))
    add_rounded_box(p, "BrakeSteel", (-1.92, 0.185, 0.0), (0.55, 0.13, 0.85),
                    power=0.65, nu=14, nv=22)
    for k in range(5):
        add_box(p, "Carbon", (-0.15, 0.107, -0.44 + 0.22 * k),
                (2.6, 0.012, 0.035))

def build_interior():
    p = part("InteriorTub")
    add_box(p, "Interior", (-0.09, 0.42, 0.0), (2.5, 0.16, 1.42))
    add_rounded_box(p, "Interior", (0.50, 0.815, 0.0), (0.40, 0.15, 1.30),
                    power=0.7, nu=16, nv=24)  # dashboard
    add_box(p, "DarkTrim", (0.40, 0.875, 0.0), (0.04, 0.09, 0.32))  # screen
    add_rounded_box(p, "Interior", (0.11, 0.62, 0.0), (0.95, 0.20, 0.30),
                    power=0.65, nu=14, nv=20)  # console
    add_cyl(p, "Chrome", (-0.12, 0.76, 0.0), (0.3, 1, 0), 0.016, 0.13, seg=14)
    add_sphere(p, "DarkTrim", (-0.14, 0.84, 0.0), (0.035, 0.035, 0.035),
               nu=12, nv=18)
    # steering wheel, left seat
    p = part("SteeringWheel")
    add_torus(p, "Interior", (0.38, 0.93, -0.37), (0.82, 0.45, 0), 0.175,
              0.021, seg=44, seg2=12)
    add_cyl(p, "Interior", (0.46, 0.90, -0.37), (0.82, 0.45, 0), 0.028, 0.24,
            seg=16)
    for a in (0.4, 2.5, 4.4):
        add_box(p, "DarkTrim",
                (0.38 + 0.02, 0.93 + 0.085 * math.sin(a), -0.37 + 0.085 * math.cos(a)),
                (0.03, 0.17, 0.045), rot=(a, 0, 0))
    add_cyl(p, "CaliperBlue", (0.365, 0.935, -0.37), (0.82, 0.45, 0), 0.045,
            0.04, seg=24)
    # seats: cushion, backrest, bolsters, headrest, stitch strips
    for s in (1, -1):
        tag = 'R' if s > 0 else 'L'
        p = part(f"Seat_{tag}")
        z = s * 0.37
        add_rounded_box(p, "SeatLeather", (-0.02, 0.56, z), (0.55, 0.16, 0.52),
                        power=0.62, nu=18, nv=24)
        add_rounded_box(p, "SeatLeather", (-0.32, 0.92, z), (0.17, 0.72, 0.52),
                        rot=(0, 0, -0.30), power=0.62, nu=20, nv=24)
        add_rounded_box(p, "SeatLeather", (-0.44, 1.24, z), (0.13, 0.17, 0.30),
                        rot=(0, 0, -0.30), power=0.6, nu=14, nv=20)
        for dz in (-0.24, 0.24):
            add_rounded_box(p, "SeatLeather", (-0.30, 0.90, z + dz),
                            (0.20, 0.62, 0.11), rot=(0, 0, -0.30), power=0.6,
                            nu=14, nv=18)
            add_rounded_box(p, "SeatLeather", (0.00, 0.60, z + dz),
                            (0.48, 0.15, 0.11), power=0.6, nu=12, nv=18)
        for dz in (-0.13, 0.13):
            add_box(p, "SeatStitch", (-0.24, 0.94, z + dz), (0.03, 0.58, 0.014),
                    rot=(0, 0, -0.30))
    p = part("RearBench")
    add_rounded_box(p, "SeatLeather", (-0.94, 0.58, 0.0), (0.48, 0.16, 1.24),
                    power=0.65, nu=16, nv=26)
    add_rounded_box(p, "SeatLeather", (-1.18, 0.82, 0.0), (0.16, 0.50, 1.24),
                    rot=(0, 0, -0.32), power=0.65, nu=16, nv=26)
    for s in (1, -1):
        add_rounded_box(p, "SeatLeather", (-1.28, 1.00, s * 0.36),
                        (0.12, 0.14, 0.30), rot=(0, 0, -0.32), power=0.6,
                        nu=12, nv=18)
    # rear-view mirror + sun visors hint
    p = part("CabinMirror")
    add_box(p, "DarkTrim", (0.14, 1.24, 0.0), (0.03, 0.09, 0.30))
    add_tube(p, "DarkTrim", [(0.14, 1.29, 0.0), (0.10, 1.345, 0.0)], 0.011, seg=8)

# ---------------------------------------------------------------- GLB writer
def plate_png():
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("RGB", (512, 176), (238, 240, 242))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 64, 176], fill=(20, 60, 180))
    d.rectangle([6, 6, 505, 169], outline=(30, 30, 34), width=6)
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 76)
    except Exception:
        font = ImageFont.load_default()
    d.text((92, 48), "ARCA-01", fill=(18, 18, 22), font=font)
    import io
    buf = io.BytesIO(); img.save(buf, format="PNG")
    return buf.getvalue()

def write_glb(path):
    bin_parts = []
    buffer_views, accessors, meshes, nodes = [], [], [], []
    offset = 0
    def push(data, target=None):
        nonlocal offset
        pad = (4 - len(data) % 4) % 4
        bv = {"buffer": 0, "byteOffset": offset, "byteLength": len(data)}
        if target:
            bv["target"] = target
        buffer_views.append(bv)
        bin_parts.append(data + b"\x00" * pad)
        offset += len(data) + pad
        return len(buffer_views) - 1
    def accessor(data, comp, typ, count, mn=None, mx=None):
        bv = push(data, 34962 if comp == 5126 else 34963)
        acc = {"bufferView": bv, "componentType": comp, "count": count,
               "type": typ}
        if mn is not None:
            acc["min"] = mn; acc["max"] = mx
        accessors.append(acc)
        return len(accessors) - 1
    mat_index = {name: i for i, name in enumerate(MATS)}
    total_tris = 0
    all_min = np.array([1e9] * 3); all_max = np.array([-1e9] * 3)
    for p in PARTS:
        prims = []
        for mat, d in p.prims.items():
            v = np.array(d["v"], dtype=np.float32)
            n = np.array(d["n"], dtype=np.float32)
            uv = np.array(d["uv"], dtype=np.float32)
            idx = np.array(d["i"], dtype=np.uint32)
            total_tris += len(idx) // 3
            all_min = np.minimum(all_min, v.min(axis=0))
            all_max = np.maximum(all_max, v.max(axis=0))
            prim = {
                "attributes": {
                    "POSITION": accessor(v.tobytes(), 5126, "VEC3", len(v),
                                         [float(x) for x in v.min(axis=0)],
                                         [float(x) for x in v.max(axis=0)]),
                    "NORMAL": accessor(n.tobytes(), 5126, "VEC3", len(n)),
                    "TEXCOORD_0": accessor(uv.tobytes(), 5126, "VEC2", len(uv)),
                },
                "indices": accessor(idx.tobytes(), 5125, "SCALAR", len(idx)),
                "material": mat_index[mat],
            }
            prims.append(prim)
        meshes.append({"name": p.name, "primitives": prims})
        nodes.append({"name": p.name, "mesh": len(meshes) - 1})
    png = plate_png()
    img_bv = push(png)
    materials = []
    for name, (rgb, metal, rough, alpha, emis) in MATS.items():
        m = {"name": name,
             "pbrMetallicRoughness": {
                 "baseColorFactor": [rgb[0], rgb[1], rgb[2], alpha],
                 "metallicFactor": metal, "roughnessFactor": rough},
             "emissiveFactor": list(emis)}
        if alpha < 1.0:
            m["alphaMode"] = "BLEND"; m["doubleSided"] = True
        if name == "Plate":
            m["pbrMetallicRoughness"]["baseColorTexture"] = {"index": 0}
            m["pbrMetallicRoughness"]["baseColorFactor"] = [1, 1, 1, 1]
        materials.append(m)
    gltf = {
        "asset": {"version": "2.0",
                  "generator": "arca model-1 procedural guide-mesh loft"},
        "scene": 0,
        "scenes": [{"name": "Model1", "nodes": list(range(len(nodes)))}],
        "nodes": nodes, "meshes": meshes, "materials": materials,
        "accessors": accessors, "bufferViews": buffer_views,
        "buffers": [{"byteLength": offset}],
        "images": [{"bufferView": img_bv, "mimeType": "image/png",
                    "name": "plate"}],
        "textures": [{"source": 0}],
        "samplers": [{}],
    }
    js = json.dumps(gltf).encode()
    js += b" " * ((4 - len(js) % 4) % 4)
    binchunk = b"".join(bin_parts)
    total = 12 + 8 + len(js) + 8 + len(binchunk)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total))
        f.write(struct.pack("<II", len(js), 0x4E4F534A)); f.write(js)
        f.write(struct.pack("<II", len(binchunk), 0x004E4942)); f.write(binchunk)
    return total_tris, all_min, all_max, len(nodes), \
        sum(len(m["primitives"]) for m in meshes)

MERGE_GROUPS = [
    ("PanelDetails", ("Shut", "Slat", "Crease", "Beltline", "Pillar", "Sail",
                      "HoodVentSlat")),
    ("ArchLips", ("ArchLip",)),
    ("SideSkirts", ("SideSkirt",)),
]
def merge_parts():
    global PARTS
    out, groups = [], {}
    for p in PARTS:
        gname = next((g for g, keys in MERGE_GROUPS
                      if any(k in p.name for k in keys)), None)
        if gname is None:
            out.append(p); continue
        g = groups.get(gname)
        if g is None:
            g = Part(gname); groups[gname] = g; out.append(g)
        for mat, d in p.prims.items():
            gp = g._p(mat)
            base = len(gp["v"])
            gp["v"].extend(d["v"]); gp["n"].extend(d["n"]); gp["uv"].extend(d["uv"])
            gp["i"].extend(i + base for i in d["i"])
    PARTS = out

def main():
    build_hull()
    build_panels()
    build_front()
    build_rear()
    build_wing_mirrors_skirts()
    build_wheel(AXLE_F, 1, 0.265, "FR"); build_wheel(AXLE_F, -1, 0.265, "FL")
    build_wheel(AXLE_R, 1, 0.295, "RR"); build_wheel(AXLE_R, -1, 0.295, "RL")
    build_underbody()
    build_interior()
    merge_parts()
    tris, mn, mx, nnodes, nprims = write_glb(OUT / "model-1.glb")
    dims = mx - mn
    metrics = {
        "model": "Model 1 finalist, guide-mesh cross-section loft + separate panels",
        "axes": "+X nose, +Y up, +Z right, origin ground midway between axles",
        "package_target_m": {"length": LEN, "width_body": WID, "height": HGT,
                             "wheelbase": 2.665, "track": 1.485,
                             "tyre_diameter": 0.653},
        "body_bounds_m": {"x": [TAIL_X, NOSE_X], "y": [0.0, HGT],
                          "z": [-WID / 2, WID / 2]},
        "overall_bounds_m": {"min": [round(float(v), 4) for v in mn],
                             "max": [round(float(v), 4) for v in mx],
                             "dims": [round(float(v), 4) for v in dims]},
        "triangles": int(tris),
        "nodes": nnodes, "primitives_draw_estimate": nprims,
        "materials": list(MATS.keys()),
        "registers_m": {
            "cowl_x_y": [0.74, 0.915], "roof_front_x_y": [0.10, 1.345],
            "roof_rear_x": -0.62, "deck_x_y": [-1.44, 0.998],
            "hood_length_m": 1.50, "front_overhang_m": 0.9075,
            "rear_overhang_m": 1.0275,
            "arch_radius": ARCH_R, "tyre_radius": TYRE_R,
            "wing_span": 1.584, "wing_top_y": 1.21,
            "tail_lamp_y": 0.805, "plate_centre_y": 0.545,
            "exhaust_y": 0.245, "grille_centre_y": 0.63,
            "headlamp_centre_y": 0.715, "mirror_outer_z": 0.926,
        },
        "method": ("uncut continuous guide hull loft, clamped Catmull-Rom "
                   "stations and profile, arch cut on concentric circle, "
                   "separate hood/door/decklid/glass/fascia/wing panels "
                   "with shutline tubes over the hull"),
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=1))

if __name__ == "__main__":
    main()
