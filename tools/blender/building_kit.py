# Arca Sport building kit authoring, original procedural assets.
# Run: blender -b --python building_kit.py -- build [name ...]
#      blender -b --python building_kit.py -- render [name ...]
#      blender -b --python building_kit.py -- all
# Names: warehouse village coffee keeper props harbor village-scene
# Convention: meters, ground origin center, Blender front faces -Y so the
# exported GLB front faces +Z with +Y up (glTF). Deterministic seeds.
# Textures: photographic facade class. Plaster, brick, stone, timber,
# siding, roof tile, metal roof, concrete, metal, paint and door use
# CC0 Poly Haven captures graded by tools/generate_facade_textures.py
# into public/assets/desktop-v3/buildings (color 2048, normal, packed
# ORM) and referenced from the GLBs by relative URI, so one shared
# pack serves every building instead of an embedded copy per file.
# Curtain, burlap, foliage and the alpha decals stay original
# generated textures embedded in the GLBs. Production rebuild v3:
# muted palette bible, alpha contact decals, glass depth.
# Blocker rebuild v4 distance fabric: alpha weathering streak decals,
# window shutter and awning states, roof repair patch zones, fence
# styles, and baked variant buildings (village B and C, coffee B and C,
# keeper B, warehouse B, props B) so repeated placements stop reading
# as one dollhouse stamp at frame distance. All signs and names are
# original. Variants need a placement patch to appear in game; see the
# blocker rebuild buildings report for the exact coordinator request.
# Cell merge v5 distance composition: deeper eave shadow band and
# barge, prouder darker ridge, wider brighter window trim with
# per window glass value states, richer curtain values, wider
# shutters, stronger roof patch and eave contrast, denser LOD1
# pickets, larger hedge and garden masses, darker plinth contact.
# The proof facade read near 7.85 was lost in frame because roof,
# facade and yard sat in one luminance band at 40 to 60 m; v5
# separates those three bands without new materials or textures.
import bpy, bmesh, math, os, sys, json, struct, hashlib, random
import numpy as np
from mathutils import Matrix, Euler, Vector

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODELS = os.path.join(ROOT, "public", "assets", "models")
PREVIEW = os.environ.get("BK_PREVIEW") or os.path.abspath(os.path.join(
    ROOT, "..", "..", "your_files",
    "arca-sport-integration-fidelity-gate", "vegetation-buildings"))
TEXDIR = os.path.join(ROOT, "public", "assets", "desktop", "final")
FACADE = os.path.join(ROOT, "public", "assets", "desktop-v3", "buildings")
FACADE_URI = "../desktop-v3/buildings/"
# Material image key -> facade pack key. Variant buildings swap the
# color grade per variant while sharing normal and ORM maps, so the
# B and C facades never repeat the base capture stamp.
FACADE_KEY = {"plaster": "plaster", "timber": "timber", "siding": "siding",
              "roof": "roof-tile", "metalroof": "metal-roof",
              "metal": "metal", "concrete": "concrete", "stone": "stone",
              "brick": "brick", "paint": "paint", "door": "door"}
FACADE_VARIANT = {
    1: {"plaster": "plaster-b", "siding": "siding-b",
        "roof-tile": "roof-tile-b", "metal-roof": "metal-roof-b",
        "brick": "brick-b", "stone": "stone-b"},
    2: {"plaster": "plaster-c", "siding": "siding-c",
        "roof-tile": "roof-tile-b", "metal-roof": "metal-roof-b",
        "brick": "brick-b", "stone": "stone-b"},
}

# ---------------------------------------------------------------- textures
def _noise(h, w, cx, cy, rng):
    """Tileable value noise, cx/cy cells across."""
    g = rng.random((cy, cx)).astype(np.float32)
    xs = np.linspace(0, cx, w, endpoint=False)
    ys = np.linspace(0, cy, h, endpoint=False)
    x0 = np.floor(xs).astype(int); y0 = np.floor(ys).astype(int)
    fx = (xs - x0)[None, :]; fy = (ys - y0)[:, None]
    x1 = (x0 + 1) % cx; y1 = (y0 + 1) % cy; x0 %= cx; y0 %= cy
    top = g[np.ix_(y0, x0)] * (1 - fx) + g[np.ix_(y0, x1)] * fx
    bot = g[np.ix_(y1, x0)] * (1 - fx) + g[np.ix_(y1, x1)] * fx
    return top * (1 - fy) + bot * fy

def _fbm(h, w, base, octaves, rng, stretch_y=1.0):
    out = np.zeros((h, w), np.float32); amp = 1.0; tot = 0.0
    for o in range(octaves):
        c = base * (2 ** o)
        out += amp * _noise(h, w, c, max(1, int(c * stretch_y)), rng)
        tot += amp; amp *= 0.55
    return out / tot

def _img(name, arr, non_color=False, check=True):
    """arr: HxWx3 or HxWx4 float 0..1, row 0 is top."""
    h, w = arr.shape[:2]
    old = bpy.data.images.get(name)
    if old: bpy.data.images.remove(old)
    im = bpy.data.images.new(name, w, h, alpha=arr.shape[2] == 4)
    if non_color:
        # set colorspace before pixels: changing it afterwards resets a
        # generated image to black in Blender 5.3 and the glTF exporter
        # then embeds a flat black normal map without any warning
        im.colorspace_settings.name = 'Non-Color'
    rgba = np.ones((h, w, 4), np.float32)
    rgba[:, :, :arr.shape[2]] = np.clip(arr, 0, 1)[::-1]
    im.pixels = rgba.ravel().tolist()
    im.update()
    if non_color and check:
        px = np.empty(w * h * 4, np.float32)
        im.pixels.foreach_get(px)
        px = px.reshape(-1, 4)
        assert px[:, 2].mean() > 0.8 and px[:, 0].std() > 0.005, \
            "normal map %s exported flat" % name
    im.pack()
    return im

def _mix(a, b, t):
    return a[None, None, :] * (1 - t[:, :, None]) + b[None, None, :] * t[:, :, None]

_TEX_CACHE = {}

def _cached(key, fn):
    """Texture arrays are generated once per Blender run and reused across
    the nine GLB exports; only the packed image datablock is rebuilt."""
    if key not in _TEX_CACHE:
        _TEX_CACHE[key] = fn()
    return _TEX_CACHE[key]

def _normal_arr(height, strength):
    """Tangent space normal map from a height field, row 0 is top.
    Normal = (-dh/du, -dh/dv, 1); v runs opposite the array rows."""
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5
    dy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * 0.5
    nx = -dx * strength
    ny = dy * strength
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + 1.0)
    return np.stack([nx * inv * 0.5 + 0.5, ny * inv * 0.5 + 0.5,
                     inv * 0.5 + 0.5], axis=2).astype(np.float32)

def _speckle(size, rng, density, lo=0.82, hi=1.08):
    """Per pixel aggregate grain, the fine scale photographic noise floor."""
    return np.where(rng.random((size, size)) < density,
                    rng.uniform(lo, hi, (size, size)), 1.0).astype(np.float32)

def tex_plaster(size):
    def gen():
        rng = np.random.default_rng(11)
        blotch = _fbm(size, size, 3, 4, rng)
        n = _fbm(size, size, 6, 5, rng)
        fine = _fbm(size, size, 48, 3, rng)
        streak = _noise(size, size, max(8, size // 14), 2, rng)
        base = np.array([0.75, 0.70, 0.62], np.float32)
        arr = base[None, None, :] * (0.81 + 0.33 * blotch[:, :, None])
        arr *= (0.90 + 0.18 * n[:, :, None]) * (0.94 + 0.11 * fine[:, :, None])
        arr *= _speckle(size, rng, 0.24, 0.90, 1.05)[:, :, None]
        # limewash runs and rain streaks, darker and greyer
        stain = np.clip((streak - 0.52) * 2.8, 0, 1) * 0.27
        arr = arr * (1 - stain[:, :, None]) + \
            np.array([0.50, 0.47, 0.40], np.float32) * stain[:, :, None]
        # failed render patches: exposed undercoat with a dark broken edge
        patch_n = _fbm(size, size, 3, 4, rng)
        patch = np.clip((patch_n - 0.66) * 3.6, 0, 1) ** 1.5
        edge = np.clip((patch_n - 0.628) * 10.0, 0, 1) * (1 - patch)
        under = np.array([0.60, 0.50, 0.40], np.float32) * \
            (0.82 + 0.36 * fine[:, :, None])
        arr = arr * (1 - patch[:, :, None] * 0.62) + under * patch[:, :, None] * 0.62
        arr *= (1 - edge[:, :, None] * 0.35)
        # algae bloom in the damp patches
        algae = np.clip((_fbm(size, size, 4, 4, rng) - 0.63) * 3.2, 0, 1) * 0.34
        arr = arr * (1 - algae[:, :, None]) + \
            np.array([0.34, 0.43, 0.28], np.float32) * algae[:, :, None]
        height = 0.55 + 0.30 * (fine - 0.5) + 0.18 * (n - 0.5) \
            - patch * 0.45 - edge * 0.2
        # hairline cracks, random walks, carved into height too
        r = random.Random(7)
        for _ in range(70):
            x, y = r.randrange(size), r.randrange(size)
            for _ in range(r.randrange(30, 160)):
                arr[y % size, x % size] *= 0.58
                height[y % size, x % size] -= 0.35
                x += r.choice([-1, 0, 0, 1]); y += r.choice([0, 1, 1, 2])
        p = rng.random((size, size)) > 0.9965
        arr[p] *= 0.68; height[p] -= 0.4
        return arr.astype(np.float32), np.clip(height, 0, 1).astype(np.float32)
    return _cached(("plaster", size), gen)

def tex_timber(size):
    """Weathered structural timber, grain along U. No plank seams: siding,
    deck and crate plank separation is geometry, seams here would cross it."""
    def gen():
        rng = np.random.default_rng(21)
        grain = _fbm(size, size, 2, 4, rng, stretch_y=7.0)
        fine = _fbm(size, size, 5, 3, rng, stretch_y=7.0)
        axis = np.arange(size)
        rings = 0.94 + 0.09 * np.sin(axis[:, None] * (size / 512.0) * 0.16
                                     + grain * 4.5)
        arr = np.array([0.57, 0.46, 0.36], np.float32)[None, None, :] \
            * rings[:, :, None]
        arr *= (0.84 + 0.30 * grain[:, :, None]) * (0.94 + 0.11 * fine[:, :, None])
        arr *= _speckle(size, rng, 0.22, 0.90, 1.05)[:, :, None]
        # silvered grey weathering where sun and rain have taken the surface
        grey = np.clip((_fbm(size, size, 3, 4, rng) - 0.44) * 2.4, 0, 1) * 0.58
        arr = arr * (1 - grey[:, :, None]) + \
            np.array([0.54, 0.52, 0.47], np.float32) * grey[:, :, None]
        # dark wet streaks along the grain
        wet = np.clip((_noise(size, size, 3, max(8, size // 9), rng) - 0.58) * 3.0,
                      0, 1) * 0.4
        arr *= (1 - wet[:, :, None] * 0.55)
        height = 0.55 + 0.30 * (rings - 0.94) + 0.25 * (fine - 0.5) - wet * 0.15
        # knots with raised rims and checks running with the grain
        r = random.Random(21)
        for _ in range(20):
            cx, cy = r.randrange(size), r.randrange(size)
            for dy in range(-8, 9):
                for dx in range(-15, 16):
                    d = (dx / 15) ** 2 + (dy / 8) ** 2
                    if d < 1:
                        arr[(cy + dy) % size, (cx + dx) % size] *= (0.50 + 0.50 * d)
                        height[(cy + dy) % size, (cx + dx) % size] += 0.22 * (1 - d)
        for _ in range(26):
            x, y = r.randrange(size), r.randrange(size)
            ln = r.randrange(40, 190)
            for i in range(ln):
                yy = (y + int(math.sin(i * 0.05) * 2)) % size
                arr[yy, (x + i) % size] *= 0.55
                height[yy, (x + i) % size] -= 0.3
        return arr.astype(np.float32), np.clip(height, 0, 1).astype(np.float32)
    return _cached(("timber", size), gen)

def tex_stone(size):
    def gen():
        rng = np.random.default_rng(31)
        rows = 6; rh = size // rows
        arr = np.ones((size, size, 3), np.float32) * \
            np.array([0.30, 0.29, 0.26], np.float32)
        height = np.full((size, size), 0.18, np.float32)
        n = _fbm(size, size, 8, 5, rng); fine = _fbm(size, size, 56, 2, rng)
        mortar_n = _fbm(size, size, 24, 3, rng)
        arr *= (0.82 + 0.36 * mortar_n[:, :, None])
        r = random.Random(3)
        for row in range(rows):
            x = -r.randrange(50, 130) if row % 2 else -r.randrange(0, 40)
            while x < size:
                bw = r.randrange(105, 185)
                tone = r.uniform(0.72, 1.02)
                warm = r.uniform(-0.03, 0.04)
                col = np.array([0.58 + warm, 0.55, 0.49 - warm], np.float32) * tone
                x0, x1 = max(0, x + 5), min(size, x + bw - 5)
                y0, y1 = row * rh + 5, (row + 1) * rh - 5
                if r.random() < 0.15:
                    col = col * np.array([0.86, 0.97, 0.84], np.float32)
                if x1 > x0 and y1 > y0:
                    block = col[None, None, :] * (0.72 + 0.48 * n[y0:y1, x0:x1, None]) \
                        * (0.92 + 0.15 * fine[y0:y1, x0:x1, None])
                    grad = np.linspace(1.12, 0.78, y1 - y0, dtype=np.float32)[:, None, None]
                    arr[y0:y1, x0:x1] = block * grad
                    # bevel: height falls off near block edges
                    ey = np.minimum(np.arange(y1 - y0), np.arange(y1 - y0)[::-1])
                    ex = np.minimum(np.arange(x1 - x0), np.arange(x1 - x0)[::-1])
                    bev = np.clip(np.minimum(ey[:, None], ex[None, :]) / 9.0, 0, 1)
                    height[y0:y1, x0:x1] = 0.30 + 0.55 * bev \
                        + 0.22 * (fine[y0:y1, x0:x1] - 0.5)
                x += bw
        arr *= _speckle(size, rng, 0.22, 0.88, 1.07)[:, :, None]
        # lichen spots and damp darkening in the mortar joints
        lich = np.clip((_fbm(size, size, 18, 3, rng) - 0.68) * 4.0, 0, 1) * 0.35
        arr = arr * (1 - lich[:, :, None]) + \
            np.array([0.62, 0.66, 0.52], np.float32) * lich[:, :, None]
        damp = np.clip((_fbm(size, size, 4, 4, rng) - 0.58) * 2.8, 0, 1) * 0.32
        arr = arr * (1 - damp[:, :, None]) + \
            np.array([0.30, 0.34, 0.26], np.float32) * damp[:, :, None]
        return arr.astype(np.float32), np.clip(height, 0, 1).astype(np.float32)
    return _cached(("stone", size), gen)

def tex_brick(size):
    def gen():
        rng = np.random.default_rng(41)
        rows = 12; rh = size // rows; bw = size // 4
        arr = np.ones((size, size, 3), np.float32) * \
            np.array([0.52, 0.48, 0.41], np.float32)
        height = np.full((size, size), 0.16, np.float32)
        n = _fbm(size, size, 16, 4, rng); fine = _fbm(size, size, 64, 2, rng)
        arr *= (0.84 + 0.32 * _fbm(size, size, 20, 3, rng)[:, :, None])
        r = random.Random(5)
        for row in range(rows):
            off = (bw // 2) if row % 2 else 0
            for i in range(-1, 5):
                x = i * bw + off
                tone = r.uniform(0.66, 1.02)
                if r.random() < 0.09:
                    tone *= 0.52  # burnt header
                col = np.array([0.52, 0.34, 0.27], np.float32) * tone
                col[0] *= r.uniform(0.88, 1.16); col[1] *= r.uniform(0.85, 1.12)
                col[2] *= r.uniform(0.78, 1.32)
                x0, x1 = max(0, x + 3), min(size, x + bw - 3)
                y0, y1 = row * rh + 3, (row + 1) * rh - 3
                if x1 > x0 and y1 > y0:
                    face = col[None, None, :] * (0.78 + 0.42 * n[y0:y1, x0:x1, None]) \
                        * (0.93 + 0.13 * fine[y0:y1, x0:x1, None])
                    grad = np.linspace(1.04, 0.90, y1 - y0, dtype=np.float32)[:, None, None]
                    arr[y0:y1, x0:x1] = face * grad
                    ey = np.minimum(np.arange(y1 - y0), np.arange(y1 - y0)[::-1])
                    ex = np.minimum(np.arange(x1 - x0), np.arange(x1 - x0)[::-1])
                    bev = np.clip(np.minimum(ey[:, None], ex[None, :]) / 6.0, 0, 1)
                    height[y0:y1, x0:x1] = 0.34 + 0.52 * bev \
                        + 0.18 * (fine[y0:y1, x0:x1] - 0.5)
                    if r.random() < 0.16:  # chipped corner
                        cw, ch = r.randrange(8, 26), r.randrange(5, 14)
                        cx0 = x0 if r.random() < 0.5 else x1 - cw
                        cy0 = y0 if r.random() < 0.5 else y1 - ch
                        arr[cy0:cy0 + ch, cx0:cx0 + cw] *= 0.72
                        height[cy0:cy0 + ch, cx0:cx0 + cw] -= 0.3
        arr *= _speckle(size, rng, 0.20, 0.89, 1.06)[:, :, None]
        # white efflorescence bloom and soot damp
        eff = np.clip((_fbm(size, size, 5, 4, rng) - 0.66) * 3.6, 0, 1) * 0.30
        arr = arr * (1 - eff[:, :, None]) + \
            np.array([0.82, 0.80, 0.74], np.float32) * eff[:, :, None]
        damp = np.clip((_fbm(size, size, 4, 4, rng) - 0.60) * 3.0, 0, 1) * 0.30
        arr *= (1 - damp[:, :, None] * 0.6)
        return arr.astype(np.float32), np.clip(height, 0, 1).astype(np.float32)
    return _cached(("brick", size), gen)

def tex_metal(size):
    """Painted sheet metal, near neutral so vertex tint carries the color:
    warehouse teal, rust roof, barrel colors all read through this map."""
    def gen():
        rng = np.random.default_rng(51)
        n = _fbm(size, size, 5, 5, rng)
        fine = _fbm(size, size, 64, 2, rng)
        streak = _noise(size, size, max(10, size // 8), 2, rng)
        base = np.array([0.66, 0.68, 0.68], np.float32)
        arr = base[None, None, :] * (0.80 + 0.34 * n[:, :, None]) \
            * (0.95 + 0.09 * fine[:, :, None])
        # faded paint chalking
        chalk = np.clip((_fbm(size, size, 4, 4, rng) - 0.52) * 2.6, 0, 1) * 0.34
        arr = arr * (1 - chalk[:, :, None]) + \
            np.array([0.78, 0.79, 0.77], np.float32) * chalk[:, :, None]
        # rust bloom, pitted
        rust_n = _fbm(size, size, 7, 5, rng)
        rust = np.clip((rust_n - 0.50) * 3.2, 0, 1) ** 1.5
        rust_col = np.array([0.47, 0.26, 0.15], np.float32) * \
            (0.72 + 0.62 * fine[:, :, None])
        arr = arr * (1 - rust[:, :, None] * 0.70) + rust_col * rust[:, :, None] * 0.70
        # rust weep streaks running down
        drip = np.clip((streak - 0.58) * 2.8, 0, 1) * 0.36
        arr = arr * (1 - drip[:, :, None]) + \
            np.array([0.44, 0.27, 0.16], np.float32) * drip[:, :, None]
        height = 0.55 + 0.16 * (fine - 0.5) + rust * 0.28 - drip * 0.08
        # sheet seams with screw rows, rust bleeding from the seam line
        step = size // 4
        for x in range(0, size, step):
            arr[:, x:x + 3] *= 0.52
            arr[:, x + 3:x + 6] *= 1.09
            height[:, x:x + 3] -= 0.35
            bleed = np.clip((streak[:, x] - 0.45) * 2.0, 0, 1)
            for dx in range(6, 26):
                f = (1 - dx / 26.0) * 0.5
                arr[:, (x + dx) % size] = arr[:, (x + dx) % size] * (1 - f * bleed[:, None]) \
                    + np.array([0.45, 0.27, 0.16], np.float32) * (f * bleed[:, None])
            for y in range(step // 4, size, step // 2):
                arr[y - 4:y + 4, x + 12:x + 20] *= 0.48
                height[y - 4:y + 4, x + 12:x + 20] += 0.3
        # bright scratches through paint
        r = random.Random(51)
        for _ in range(46):
            x, y = r.randrange(size), r.randrange(size)
            ln, ang = r.randrange(20, 130), r.uniform(-0.4, 0.4)
            for i in range(ln):
                xx = (x + int(i * math.cos(ang))) % size
                yy = (y + int(i * math.sin(ang))) % size
                arr[yy, xx] = arr[yy, xx] * 0.4 + np.array([0.80, 0.82, 0.83]) * 0.6
                height[yy, xx] -= 0.22
        return arr.astype(np.float32), np.clip(height, 0, 1).astype(np.float32)
    return _cached(("metal", size), gen)

def tex_roof_tile(size):
    """Barrel tile aligned to the geometry profile: 12 tile columns and
    5 exposed rows per repeat, matching TEXSCALE 2.04 m, tile period
    0.17 m and row lift 0.408 m in roof_sheet. Near neutral warm grey so
    vertex tint makes terracotta, slate or weathered brown."""
    def gen():
        rng = np.random.default_rng(83)
        cols, rows = 12, 5
        cw, rh = size / cols, size / rows
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        col_i = (xx // cw).astype(int); row_i = (yy // rh).astype(int)
        fx = (xx % cw) / cw; fy = (yy % rh) / rh
        # cylinder shading across each barrel, crest left of center
        cyl = 0.80 + 0.24 * np.exp(-((fx - 0.42) ** 2) / 0.070)
        valley = np.clip(np.minimum(fx, 1 - fx) / 0.10, 0, 1)
        # row lip: shadow band at the exposed bottom edge of each course
        lip = 0.74 + 0.26 * np.clip(fy / 0.16, 0, 1)
        lip *= 1.0 - 0.18 * np.exp(-((fy - 0.20) ** 2) / 0.0012)
        tone = rng.uniform(0.90, 1.0, (rows, cols)).astype(np.float32)
        warm = rng.uniform(-0.03, 0.035, (rows, cols)).astype(np.float32)
        tile_tone = tone[row_i, col_i]; tile_warm = warm[row_i, col_i]
        n = _fbm(size, size, 10, 4, rng); fine = _fbm(size, size, 72, 2, rng)
        base = np.stack([0.74 + tile_warm, 0.68 + tile_warm * 0.4,
                         0.61 - tile_warm], axis=2)
        arr = base * (tile_tone * cyl * lip)[:, :, None]
        arr *= (0.86 + 0.26 * n[:, :, None]) * (0.94 + 0.11 * fine[:, :, None])
        arr *= (0.78 + 0.22 * valley)[:, :, None]
        arr *= _speckle(size, rng, 0.22, 0.89, 1.06)[:, :, None]
        # moss and algae settled in the valleys and under row lips
        moss_n = _fbm(size, size, 6, 4, rng)
        moss = np.clip((moss_n - 0.55) * 3.0, 0, 1) * (1.15 - valley) \
            * (0.45 + 0.55 * np.clip(1 - fy / 0.35, 0, 1))
        moss = np.clip(moss, 0, 0.58)
        arr = arr * (1 - moss[:, :, None]) + \
            np.array([0.34, 0.43, 0.28], np.float32) * moss[:, :, None]
        # pale lichen discs on crests
        lich = np.clip((_fbm(size, size, 26, 3, rng) - 0.70) * 4.5, 0, 1) \
            * np.clip((cyl - 0.85) * 3.0, 0, 1) * 0.4
        arr = arr * (1 - lich[:, :, None]) + \
            np.array([0.72, 0.74, 0.62], np.float32) * lich[:, :, None]
        # a few broken or slipped tiles read dark
        r = random.Random(83)
        for _ in range(7):
            ci, ri = r.randrange(cols), r.randrange(rows)
            x0, x1 = int(ci * cw) + 4, int((ci + 1) * cw) - 4
            y0, y1 = int(ri * rh) + 4, int((ri + 1) * rh) - 4
            arr[y0:y1, x0:x1] *= r.uniform(0.52, 0.68)
        height = 0.25 + 0.55 * (cyl - 0.74) / 0.32 + 0.30 * np.clip(fy / 0.16, 0, 1) \
            + 0.16 * (fine - 0.5) + moss * 0.12
        height *= 0.55 + 0.45 * valley
        return arr.astype(np.float32), np.clip(height, 0, 1).astype(np.float32)
    return _cached(("roof", size), gen)

def tex_concrete(size):
    def gen():
        rng = np.random.default_rng(97)
        n = _fbm(size, size, 5, 5, rng); fine = _fbm(size, size, 64, 3, rng)
        base = np.array([0.64, 0.62, 0.58], np.float32)
        arr = base[None, None, :] * (0.76 + 0.42 * n[:, :, None]) \
            * (0.92 + 0.15 * fine[:, :, None])
        arr *= _speckle(size, rng, 0.30, 0.85, 1.09)[:, :, None]
        # exposed aggregate stones
        agg = rng.random((size, size)) > 0.992
        arr[agg] = np.array([0.78, 0.74, 0.66], np.float32)
        agg2 = rng.random((size, size)) > 0.994
        arr[agg2] = np.array([0.38, 0.37, 0.35], np.float32)
        # patch repairs: rectangles of slightly different pour
        r = random.Random(97)
        for _ in range(4):
            x0, y0 = r.randrange(size), r.randrange(size)
            w, h = r.randrange(size // 6, size // 3), r.randrange(size // 8, size // 4)
            tone = r.uniform(0.92, 1.05)
            ys = slice(y0, min(size, y0 + h)); xs = slice(x0, min(size, x0 + w))
            arr[ys, xs] *= tone
            arr[y0, xs] *= 0.82; arr[ys, x0] *= 0.82
        # oil and tire staining
        oil = np.clip((_fbm(size, size, 4, 4, rng) - 0.60) * 3.4, 0, 1) ** 1.4 * 0.55
        arr = arr * (1 - oil[:, :, None]) + \
            np.array([0.20, 0.19, 0.18], np.float32) * oil[:, :, None]
        # moss in damp corners of the repeat
        moss = np.clip((_fbm(size, size, 5, 4, rng) - 0.64) * 3.4, 0, 1) * 0.36
        arr = arr * (1 - moss[:, :, None]) + \
            np.array([0.34, 0.44, 0.28], np.float32) * moss[:, :, None]
        height = 0.55 + 0.30 * (fine - 0.5) + 0.14 * (n - 0.5)
        height[agg] += 0.25; height[agg2] -= 0.2
        # shrinkage cracks
        for _ in range(34):
            x, y = r.randrange(size), r.randrange(size)
            ang = r.uniform(0, math.tau)
            for _ in range(r.randrange(30, 150)):
                arr[y % size, x % size] *= 0.55
                height[y % size, x % size] -= 0.35
                ang += r.uniform(-0.35, 0.35)
                x += int(round(math.cos(ang) * 2)); y += int(round(math.sin(ang) * 2))
        return arr.astype(np.float32), np.clip(height, 0, 1).astype(np.float32)
    return _cached(("concrete", size), gen)

def tex_painted_wood(size):
    """Painted trim wood, near white so tint carries frame, shutter and
    pot colors. Chips and grime keep it off the flat dollhouse read."""
    def gen():
        rng = np.random.default_rng(103)
        grain = _fbm(size, size, 6, 4, rng, stretch_y=0.06)  # grain along V
        fine = _fbm(size, size, 40, 3, rng)
        arr = np.array([0.87, 0.85, 0.80], np.float32)[None, None, :] \
            * (0.93 + 0.12 * grain[:, :, None]) * (0.96 + 0.07 * fine[:, :, None])
        # grime settled in patches and streaks
        grime = np.clip((_fbm(size, size, 5, 4, rng) - 0.54) * 2.8, 0, 1) * 0.34
        arr = arr * (1 - grime[:, :, None]) + \
            np.array([0.52, 0.49, 0.43], np.float32) * grime[:, :, None]
        streak = np.clip((_noise(size, size, max(8, size // 16), 2, rng) - 0.60)
                         * 3.0, 0, 1) * 0.16
        arr *= (1 - streak[:, :, None] * 0.6)
        height = 0.58 + 0.22 * (grain - 0.5) + 0.14 * (fine - 0.5)
        # peeling chips down to grey wood, with a lifted paint edge
        chip_n = _fbm(size, size, 22, 3, rng)
        chip = np.clip((chip_n - 0.72) * 6.0, 0, 1)
        wood = np.array([0.52, 0.46, 0.39], np.float32) * (0.85 + 0.3 * fine[:, :, None])
        arr = arr * (1 - chip[:, :, None] * 0.9) + wood * chip[:, :, None] * 0.9
        height -= chip * 0.38
        arr *= _speckle(size, rng, 0.20, 0.90, 1.05)[:, :, None]
        return arr.astype(np.float32), np.clip(height, 0, 1).astype(np.float32)
    return _cached(("paint", size), gen)

def tex_door(size):
    """Ledged door planks under paint, near white base for tint colors,
    seams, peeling, scuffs and nail heads."""
    def gen():
        rng = np.random.default_rng(109)
        planks = 5; pw = size // planks
        grain = _fbm(size, size, 6, 4, rng, stretch_y=0.05)  # grain along V
        fine = _fbm(size, size, 44, 3, rng)
        arr = np.array([0.88, 0.87, 0.84], np.float32)[None, None, :] \
            * (0.86 + 0.24 * grain[:, :, None]) * (0.94 + 0.11 * fine[:, :, None])
        r = random.Random(109)
        height = 0.58 + 0.24 * (grain - 0.5) + 0.12 * (fine - 0.5)
        for i in range(planks):
            tone = r.uniform(0.86, 1.06)
            arr[:, i * pw:(i + 1) * pw] *= tone
            x = i * pw
            arr[:, x:x + 3] *= 0.42; arr[:, x + 3:x + 6] *= 1.07
            height[:, x:x + 3] -= 0.42
            for y in (size // 6, size // 2, size * 5 // 6):
                arr[y - 3:y + 3, x + pw // 2 - 3:x + pw // 2 + 3] *= 0.45
                height[y - 3:y + 3, x + pw // 2 - 3:x + pw // 2 + 3] += 0.25
        grime = np.clip((_fbm(size, size, 5, 4, rng) - 0.52) * 2.8, 0, 1) * 0.36
        arr = arr * (1 - grime[:, :, None]) + \
            np.array([0.50, 0.46, 0.40], np.float32) * grime[:, :, None]
        chip = np.clip((_fbm(size, size, 20, 3, rng) - 0.70) * 6.0, 0, 1)
        wood = np.array([0.54, 0.45, 0.36], np.float32) * (0.85 + 0.3 * fine[:, :, None])
        arr = arr * (1 - chip[:, :, None] * 0.92) + wood * chip[:, :, None] * 0.92
        height -= chip * 0.36
        # boot scuffs and scratches
        for _ in range(26):
            x, y = r.randrange(size), r.randrange(size)
            ln, ang = r.randrange(10, 55), r.uniform(-0.9, 0.9)
            for i in range(ln):
                xx = (x + int(i * math.sin(ang))) % size
                yy = (y + int(i * math.cos(ang))) % size
                arr[yy, xx] *= 0.80; height[yy, xx] -= 0.14
        arr *= _speckle(size, rng, 0.20, 0.90, 1.05)[:, :, None]
        return arr.astype(np.float32), np.clip(height, 0, 1).astype(np.float32)
    return _cached(("door", size), gen)

def tex_foliage(size):
    """Opaque leaf speckle for shrub masses: layered leaf dabs over a dark
    interior tone, olive variation, no alpha cards."""
    def gen():
        rng = np.random.default_rng(113)
        n = _fbm(size, size, 6, 4, rng)
        arr = np.array([0.13, 0.19, 0.10], np.float32)[None, None, :] \
            * (0.70 + 0.60 * n[:, :, None])
        height = 0.35 + 0.4 * n
        r = random.Random(113)
        palette = [(0.21, 0.33, 0.15), (0.28, 0.40, 0.19), (0.35, 0.45, 0.22),
                   (0.25, 0.37, 0.20), (0.40, 0.47, 0.26), (0.18, 0.28, 0.14),
                   (0.45, 0.49, 0.28)]
        for _ in range(int(size * size / 90)):
            cx, cy = r.randrange(size), r.randrange(size)
            rad = r.uniform(2.6, 6.0) * size / 512.0
            ang = r.uniform(0, math.tau)
            col = np.array(r.choice(palette), np.float32) * r.uniform(0.75, 1.18)
            x0, x1 = int(cx - rad * 1.8), int(cx + rad * 1.8) + 1
            y0, y1 = int(cy - rad), int(cy + rad) + 1
            for yy in range(y0, y1):
                for xx in range(x0, x1):
                    dx, dy = xx - cx, yy - cy
                    u = dx * math.cos(ang) + dy * math.sin(ang)
                    v = -dx * math.sin(ang) + dy * math.cos(ang)
                    d = (u / (rad * 1.8)) ** 2 + (v / rad) ** 2
                    if d < 1:
                        f = 0.55 + 0.45 * (1 - d)
                        px, py = xx % size, yy % size
                        arr[py, px] = arr[py, px] * (1 - f) + col * f
                        height[py, px] = max(height[py, px], 0.45 + 0.5 * (1 - d))
        # dry leaf flecks
        dry = rng.random((size, size)) > 0.996
        arr[dry] = np.array([0.55, 0.46, 0.26], np.float32)
        return arr.astype(np.float32), np.clip(height, 0, 1).astype(np.float32)
    return _cached(("foliage", size), gen)

def tex_burlap(size):
    def gen():
        rng = np.random.default_rng(127)
        cells = 110
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        warp = 0.5 + 0.5 * np.sin(xx / size * cells * math.tau)
        weft = 0.5 + 0.5 * np.sin(yy / size * cells * math.tau)
        weave = np.where(((xx * cells // size + yy * cells // size) % 2) == 0,
                         warp, weft)
        n = _fbm(size, size, 6, 4, rng); fine = _fbm(size, size, 48, 2, rng)
        arr = np.array([0.71, 0.61, 0.46], np.float32)[None, None, :] \
            * (0.80 + 0.30 * weave[:, :, None]) * (0.84 + 0.30 * n[:, :, None]) \
            * (0.94 + 0.11 * fine[:, :, None])
        stain = np.clip((_fbm(size, size, 4, 4, rng) - 0.56) * 3.0, 0, 1) * 0.38
        arr = arr * (1 - stain[:, :, None]) + \
            np.array([0.46, 0.38, 0.27], np.float32) * stain[:, :, None]
        # stitched seam line across the repeat
        sy = size // 3
        for x in range(0, size, 18):
            arr[sy:sy + 3, x:x + 10] *= 0.76
        height = 0.34 + 0.42 * weave + 0.14 * (fine - 0.5)
        return arr.astype(np.float32), np.clip(height, 0, 1).astype(np.float32)
    return _cached(("burlap", size), gen)

def tex_curtain(size):
    def gen():
        rng = np.random.default_rng(61)
        x = np.arange(size)[None, :].repeat(size, 0)
        fold = 0.70 + 0.38 * (0.5 + 0.5 * np.sin(x / size * math.pi * 8)) ** 1.3
        n = _fbm(size, size, 24, 3, rng)
        arr = np.array([0.83, 0.79, 0.70], np.float32)[None, None, :] \
            * fold[:, :, None] * (0.93 + 0.12 * n[:, :, None])
        # faint woven check, kept abstract and low contrast
        arr[:, ::32] *= 0.985
        arr[::32, :] *= 0.99
        arr[-16:] *= 0.86  # hem
        arr[:12] *= 0.80   # header shadow
        stain = np.clip((_fbm(size, size, 4, 3, rng) - 0.62) * 3.0, 0, 1) * 0.22
        arr *= (1 - stain[:, :, None] * 0.7)
        height = 0.35 + 0.5 * (fold - 0.70) + 0.10 * (n - 0.5)
        return arr.astype(np.float32), np.clip(height, 0, 1).astype(np.float32)
    return _cached(("curtain", size), gen)

def tex_grass(size=512):
    rng = np.random.default_rng(71)
    n = _fbm(size, size, 5, 5, rng); fine = _fbm(size, size, 64, 3, rng)
    dry = np.clip((_fbm(size, size, 3, 4, rng) - 0.55) * 2.4, 0, 1)
    green = np.array([0.33, 0.44, 0.23], np.float32)
    dryc = np.array([0.55, 0.50, 0.30], np.float32)
    arr = green[None, None, :] * (0.75 + 0.55 * n[:, :, None]) * (0.9 + 0.2 * fine[:, :, None])
    arr = arr * (1 - dry[:, :, None] * 0.7) + dryc[None, None, :] * dry[:, :, None] * 0.7
    return _img("bk-grass", arr)

def tex_decal(size):
    """Soft rounded rectangle contact shadow with broken noisy edge.
    RGB is warm dark dirt, alpha fades to zero so the building grounds
    into terrain instead of sitting on a placed slab."""
    def gen():
        rng = np.random.default_rng(131)
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
        dx = np.maximum(np.abs(xx - 0.5) - 0.30, 0.0)
        dy = np.maximum(np.abs(yy - 0.5) - 0.30, 0.0)
        dist = np.sqrt(dx * dx + dy * dy)
        edge = np.clip(1.0 - dist / 0.20, 0, 1)
        edge = edge * edge * (3 - 2 * edge)
        breakup = 0.86 + 0.24 * _fbm(size, size, 4, 3, rng)
        alpha = np.clip(edge * breakup, 0, 1) * 0.70
        n = _fbm(size, size, 5, 3, rng)
        rgb = np.array([0.20, 0.185, 0.155], np.float32)[None, None, :] * \
            (0.82 + 0.36 * n[:, :, None])
        arr = np.concatenate([rgb, alpha[:, :, None]], axis=2)
        return arr.astype(np.float32), np.zeros((size, size), np.float32)
    return _cached(("decal", size), gen)

def tex_weathering(size):
    """Alpha weathering overlay: drip streaks from the top edge, blotch
    grime, and a splash band at the bottom. One texture serves eave
    bands, sill drips, foundation splash and rust weeps; quads crop
    different UV subrects and vertex tint picks grey, moss or rust, so
    the repeat never lines up across a facade. RGB is the stain color,
    alpha is coverage. Original generated texture."""
    def gen():
        rng = np.random.default_rng(149)
        yy = np.linspace(0, 1, size)[:, None].repeat(size, 1).astype(np.float32)
        # vertical drip columns: high frequency across, near constant down
        cols = _noise(size, size, max(16, size // 4), 2, rng)
        streak = np.clip((cols - 0.56) * 3.2, 0, 1)
        fade = (1.0 - yy) ** 1.35
        blotch = np.clip((_fbm(size, size, 3, 4, rng) - 0.42) * 2.2, 0, 1)
        splash_n = _noise(size, size, max(12, size // 6), 3, rng)
        splash = np.clip((yy - 0.80) / 0.20, 0, 1) ** 1.4 * \
            np.clip((splash_n - 0.34) * 2.4, 0, 1)
        alpha = np.clip(streak * 0.68 * fade
                        + blotch * 0.42 * (0.35 + 0.65 * fade)
                        + splash * 0.66, 0, 0.86)
        # soften the very top edge so bands do not start with a hard line
        alpha *= np.clip(yy / 0.045, 0, 1) * 0.85 + 0.15
        moss = np.clip((_fbm(size, size, 4, 3, rng) - 0.52) * 2.6, 0, 1)
        rust = np.clip((_fbm(size, size, 5, 3, rng) - 0.60) * 3.0, 0, 1)
        base = np.array([0.24, 0.22, 0.19], np.float32)[None, None, :] * \
            np.ones((size, size, 1), np.float32)
        base = base * (1 - moss[:, :, None] * 0.65) + \
            np.array([0.27, 0.35, 0.23], np.float32) * moss[:, :, None] * 0.65
        base = base * (1 - rust[:, :, None] * 0.55) + \
            np.array([0.44, 0.29, 0.20], np.float32) * rust[:, :, None] * 0.55
        base *= (0.85 + 0.30 * _fbm(size, size, 24, 3, rng))[:, :, None]
        arr = np.concatenate([base, alpha[:, :, None]], axis=2)
        return arr.astype(np.float32), np.zeros((size, size), np.float32)
    return _cached(("weathering", size), gen)

def load_project_tex(fname, name, max_size=1024, brighten=None):
    """Render proof scene dressing only. Building GLBs embed authored
    textures from this script and no project pack maps."""
    path = os.path.join(TEXDIR, fname)
    im = bpy.data.images.load(path)
    im.name = name
    if max(im.size) > max_size:
        s = max_size / max(im.size)
        im.scale(int(im.size[0] * s), int(im.size[1] * s))
    if brighten:
        gamma, gain = brighten
        arr = np.empty(len(im.pixels), np.float32)
        im.pixels.foreach_get(arr)
        arr = arr.reshape(-1, 4)
        arr[:, :3] = np.clip(np.power(arr[:, :3], gamma) * gain, 0, 1)
        im.pixels.foreach_set(arr.ravel())
    im.pack()
    return im


# ---------------------------------------------------------------- materials
# name: (image key or None, base color, roughness, metallic, tex world size m,
#        emissive color, emissive strength, alpha, normal strength)
# Folded names (RoofMetal, RoofSlate, Sign, TimberVert, Terracotta,
# CurtainWarm) are aliased in Builder.finalize so prim counts stay in
# budget while geometry code keeps readable material intent.
MATDEF = {
    "Plaster":    ("plaster", (1, 1, 1), 0.94, 0.0, 3.2, None, 0, 1.0, 1.0),
    "Timber":     ("timber", (1, 1, 1), 0.90, 0.0, 1.9, None, 0, 1.0, 1.0),
    "TimberSiding": ("siding", (1, 1, 1), 0.90, 0.0, 2.0, None, 0, 1.0, 1.0),
    "RoofTile":   ("roof", (1, 1, 1), 0.92, 0.0, 2.04, None, 0, 1.0, 1.0),
    "MetalRoof":  ("metalroof", (1, 1, 1), 0.58, 0.72, 1.9, None, 0, 1.0, 1.0),
    "Metal":      ("metal", (1, 1, 1), 0.62, 0.55, 2.0, None, 0, 1.0, 1.0),
    "Concrete":   ("concrete", (1, 1, 1), 0.96, 0.0, 3.0, None, 0, 1.0, 1.0),
    "Stone":      ("stone", (1, 1, 1), 0.95, 0.0, 2.2, None, 0, 1.0, 1.0),
    "Brick":      ("brick", (1, 1, 1), 0.93, 0.0, 1.55, None, 0, 1.0, 1.0),
    "Glass":      (None, (0.17, 0.24, 0.29), 0.08, 0.0, 1.0, None, 0, 0.48, 0),
    "GroundDecal": ("decal", (1, 1, 1), 1.0, 0.0, 1.0, None, 0, 1.0, 0),
    "Weathering": ("weathering", (1, 1, 1), 0.96, 0.0, 1.0, None, 0, 1.0, 0),
    "Curtain":    ("curtain", (1, 1, 1), 0.96, 0.0, 1.1, None, 0, 1.0, 6.0),
    "DoorPaint":  ("door", (1, 1, 1), 0.68, 0.0, 1.1, None, 0, 1.0, 8.0),
    "Paint":      ("paint", (1, 1, 1), 0.70, 0.0, 1.2, None, 0, 1.0, 5.0),
    "LampGlow":   (None, (1, 1, 1), 0.4, 0.0, 1.0, (1.0, 0.62, 0.28), 2.4, 1.0, 0),
    "Burlap":     ("burlap", (1, 1, 1), 0.98, 0.0, 0.9, None, 0, 1.0, 7.0),
    "Foliage":    ("foliage", (1, 1, 1), 0.97, 0.0, 0.9, None, 0, 1.0, 11.0),
}
TEXSCALE = {k: v[4] for k, v in MATDEF.items()}
TEXSCALE.update({"RoofMetal": 1.9, "RoofSlate": 2.04, "Sign": 1.9,
                 "TimberVert": 1.8, "Terracotta": 1.2, "CurtainWarm": 1.1,
                 "SignPaint": 1.2})

TEXGEN = {
    "plaster": tex_plaster, "timber": tex_timber, "roof": tex_roof_tile,
    "metal": tex_metal, "concrete": tex_concrete, "stone": tex_stone,
    "brick": tex_brick, "curtain": tex_curtain, "door": tex_door,
    "paint": tex_painted_wood, "burlap": tex_burlap, "foliage": tex_foliage,
    "decal": tex_decal, "weathering": tex_weathering,
}
# LOD0 color size per texture; LOD1 halves and drops normal maps.
TEXSIZE = {"plaster": 1024, "timber": 1024, "roof": 1024, "metal": 1024,
           "concrete": 1024, "stone": 1024, "brick": 1024, "curtain": 512,
           "door": 512, "paint": 512, "burlap": 512, "foliage": 512, "decal": 256,
           "weathering": 256}

def _facade_img(fname, non_color=False):
    """Load one shared facade pack map. The datablock name carries the
    pack file stem so fixup_glb can swap the embedded copy Blender
    writes for a relative URI into desktop-v3."""
    path = os.path.join(FACADE, fname)
    assert os.path.exists(path), "facade pack missing " + path + \
        " run tools/generate_facade_textures.py"
    im = bpy.data.images.load(path, check_existing=False)
    im.name = "bk-" + fname[:-5]
    if non_color:
        im.colorspace_settings.name = 'Non-Color'
    im.pack()
    return im

def make_materials(detail=0, variant=0):
    """detail 1 is the far LOD. Facade materials read the shared
    photographic pack at both LODs (one download, no per GLB copy);
    variant 1 and 2 swap color grades. Small authored textures halve
    and drop normals at LOD1 as before."""
    cache = getattr(make_materials, "_cache", None)
    if cache and cache[0] == (detail, variant):
        return cache[1]
    for m in list(bpy.data.materials):
        if m.name.startswith("bk-") or m.name.split(".")[0] in MATDEF:
            bpy.data.materials.remove(m)
    images = {}
    for key, gen in TEXGEN.items():
        if key in FACADE_KEY:
            continue
        size = TEXSIZE[key] // (2 if detail else 1)
        color, height = gen(size)
        images[key] = (_img("bk-" + key, color), height, color)
    facade = {}
    for imgkey, pack in FACADE_KEY.items():
        color_pack = FACADE_VARIANT.get(variant, {}).get(pack, pack)
        facade[imgkey] = (
            _facade_img(color_pack + "-color.webp"),
            _facade_img(pack + "-normal.webp", non_color=True),
            _facade_img(pack + "-orm.webp", non_color=True))
    mats = {}
    for name, (imgkey, col, rough, metal, _ts, emis, estr, alpha, nstr) \
            in MATDEF.items():
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        nt = mat.node_tree
        bsdf = nt.nodes["Principled BSDF"]
        bsdf.inputs["Roughness"].default_value = rough
        bsdf.inputs["Metallic"].default_value = metal
        bsdf.inputs["Alpha"].default_value = alpha
        vc = nt.nodes.new("ShaderNodeVertexColor"); vc.layer_name = "Color"
        if imgkey:
            tex = nt.nodes.new("ShaderNodeTexImage")
            tex.image = facade[imgkey][0] if imgkey in facade \
                else images[imgkey][0]
            tex.interpolation = 'Linear'
            mix = nt.nodes.new("ShaderNodeMixRGB"); mix.blend_type = 'MULTIPLY'
            mix.inputs[0].default_value = 1.0
            nt.links.new(tex.outputs["Color"], mix.inputs[1])
            nt.links.new(vc.outputs["Color"], mix.inputs[2])
            if imgkey in ("decal", "weathering"):
                nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
            if col != (1, 1, 1):
                mix2 = nt.nodes.new("ShaderNodeMixRGB"); mix2.blend_type = 'MULTIPLY'
                mix2.inputs[0].default_value = 1.0
                mix2.inputs[2].default_value = (*col, 1.0)
                nt.links.new(mix.outputs["Color"], mix2.inputs[1])
                nt.links.new(mix2.outputs["Color"], bsdf.inputs["Base Color"])
            else:
                nt.links.new(mix.outputs["Color"], bsdf.inputs["Base Color"])
            if imgkey in facade:
                # Photographic PBR: capture normal plus packed ORM.
                # Separate RGB feeds roughness from G and metalness
                # from B, which the glTF exporter writes as one
                # metallicRoughnessTexture; fixup_glb points
                # occlusionTexture at the same image (R channel).
                ntex = nt.nodes.new("ShaderNodeTexImage")
                ntex.image = facade[imgkey][1]
                ntex.interpolation = 'Linear'
                nmap = nt.nodes.new("ShaderNodeNormalMap")
                nmap.inputs["Strength"].default_value = 0.92
                nt.links.new(ntex.outputs["Color"], nmap.inputs["Color"])
                nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
                otex = nt.nodes.new("ShaderNodeTexImage")
                otex.image = facade[imgkey][2]
                otex.interpolation = 'Linear'
                sep = nt.nodes.new("ShaderNodeSeparateColor")
                sep.mode = 'RGB'
                nt.links.new(otex.outputs["Color"], sep.inputs["Color"])
                nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
                nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
            elif detail == 0 and nstr > 0:
                hgt = images[imgkey][1]
                hh, hw = hgt.shape
                hgt = hgt.reshape(hh // 2, 2, hw // 2, 2).mean(axis=(1, 3))
                nimg = _img("bk-" + imgkey + "-normal",
                            _normal_arr(hgt.astype(np.float32), nstr * 0.5),
                            non_color=True)
                ntex = nt.nodes.new("ShaderNodeTexImage")
                ntex.image = nimg
                ntex.interpolation = 'Linear'
                nmap = nt.nodes.new("ShaderNodeNormalMap")
                nmap.inputs["Strength"].default_value = 1.0
                nt.links.new(ntex.outputs["Color"], nmap.inputs["Color"])
                nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
            if detail == 0 and imgkey not in facade and imgkey not in (
                    "curtain", "burlap", "foliage", "decal", "weathering"):
                # roughness variation from height and luminance, texel
                # normalized around 1 so it multiplies the scalar base:
                # worn low spots sheen, raised dry grain stays matte
                hgt = images[imgkey][1]; carr = images[imgkey][2]
                hh, hw = hgt.shape
                h2 = hgt.reshape(hh // 2, 2, hw // 2, 2).mean(axis=(1, 3))
                lum = carr[:, :, :3].mean(axis=2)
                l2 = lum.reshape(hh // 2, 2, hw // 2, 2).mean(axis=(1, 3))
                dev = (0.52 - h2) * 0.55 + (l2 - 0.55) * 0.35
                amp = 0.95 if rough < 0.75 else 0.45
                rarr = np.clip(1.0 + dev * amp, 0.38, 1.0).astype(np.float32)
                rimg = _img("bk-" + imgkey + "-rough",
                            np.stack([rarr] * 3, axis=2),
                            non_color=True, check=False)
                rtex = nt.nodes.new("ShaderNodeTexImage")
                rtex.image = rimg
                rtex.interpolation = 'Linear'
                nt.links.new(rtex.outputs["Color"], bsdf.inputs["Roughness"])
        else:
            mix = nt.nodes.new("ShaderNodeMixRGB"); mix.blend_type = 'MULTIPLY'
            mix.inputs[0].default_value = 1.0
            mix.inputs[1].default_value = (*col, 1.0)
            nt.links.new(vc.outputs["Color"], mix.inputs[2])
            nt.links.new(mix.outputs["Color"], bsdf.inputs["Base Color"])
        if name == "Glass":
            # Dark reflective glazing: deep blue grey base, near mirror
            # roughness so the environment probe draws the sky streak,
            # curtain and warm backing stay readable behind it.
            bsdf.inputs["IOR"].default_value = 1.5
            try:
                bsdf.inputs["Specular IOR Level"].default_value = 1.0
            except Exception:
                pass
        if emis:
            bsdf.inputs["Emission Color"].default_value = (*emis, 1.0)
            bsdf.inputs["Emission Strength"].default_value = estr
        try:
            mat.use_backface_culling = name not in ("Glass", "Curtain", "GroundDecal",
                                                    "Weathering")
        except Exception:
            pass
        mats[name] = mat
    make_materials._cache = ((detail, variant), mats)
    return mats

# ---------------------------------------------------------------- builder
def C(r, g, b):
    return (r, g, b)

MAT_ALIAS = {"RoofMetal": "MetalRoof", "RoofSlate": "RoofTile", "Sign": "Timber",
             "TimberVert": "Timber", "Terracotta": "Paint",
             "CurtainWarm": "Curtain", "SignPaint": "Paint"}
# Far LOD folds small detail materials into near neighbors. Vertex tint
# carries the color, so a door, curtain or lamp still reads at range
# while prim count and embedded images drop.
MAT_ALIAS_LOD1 = dict(MAT_ALIAS, Curtain="Paint", DoorPaint="Paint",
                      LampGlow="Paint", Burlap="Plaster", Brick="Stone",
                      Concrete="Stone")

class Builder:
    def __init__(self, detail=0):
        self.detail = detail
        self.verts = []
        self.faces = []  # (indices, mat, uvs, colors, smooth)

    def _face(self, pts, mat, uvs, cols, smooth=False):
        base = len(self.verts)
        self.verts.extend(pts)
        self.faces.append((tuple(range(base, base + len(pts))), mat,
                           tuple(uvs), tuple(cols), smooth))

    def tri_count(self):
        return sum(len(f[0]) - 2 for f in self.faces)

    def quad(self, p1, p2, p3, p4, mat, tint=(1, 1, 1), ao=1.0, uv=None, smooth=False):
        if uv is None:
            s = TEXSCALE.get(mat, 2.0)
            uv = [(0, 0), ((Vector(p2) - Vector(p1)).length / s, 0),
                  ((Vector(p2) - Vector(p1)).length / s, (Vector(p4) - Vector(p1)).length / s),
                  (0, (Vector(p4) - Vector(p1)).length / s)]
        col = tuple(t * ao for t in tint)
        self._face([p1, p2, p3, p4], mat, uv, [col] * 4, smooth)

    def box(self, cx, cy, cz, sx, sy, sz, mat, tint=(1, 1, 1), ao=1.0,
            ao_bottom=None, rot=(0, 0, 0), uv_off=(0, 0), uv_swap=False):
        """Axis box, optional Euler rotation about its center. World based UV
        when unrotated so texture runs continuous across wall segments."""
        hx, hy, hz = sx / 2, sy / 2, sz / 2
        local = [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
                 (-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]
        m = Matrix.Translation((cx, cy, cz)) @ Euler(rot, 'XYZ').to_matrix().to_4x4()
        pts = [tuple(m @ Vector(p)) for p in local]
        s = TEXSCALE.get(mat, 2.0)
        ab = ao if ao_bottom is None else ao_bottom
        def col(i):
            f = ab if local[i][2] < 0 else ao
            return tuple(t * f for t in tint)
        faces = [(0, 1, 5, 4), (2, 3, 7, 6), (1, 2, 6, 5),
                 (3, 0, 4, 7), (4, 5, 6, 7), (1, 0, 3, 2)]
        for fi, f in enumerate(faces):
            if rot == (0, 0, 0):
                uvs = []
                for i in f:
                    x, y, z = pts[i]
                    if fi in (0, 1): u, v = x / s, z / s
                    elif fi in (2, 3): u, v = y / s, z / s
                    else: u, v = x / s, y / s
                    if uv_swap and fi in (0, 1, 2, 3):
                        u, v = v, u
                    uvs.append((u + uv_off[0], v + uv_off[1]))
            else:
                dims = [(sx, sz), (sx, sz), (sy, sz), (sy, sz), (sx, sy), (sx, sy)][fi]
                if uv_swap and fi in (0, 1, 2, 3):
                    dims = (dims[1], dims[0])
                uvs = [(0, 0), (dims[0] / s, 0), (dims[0] / s, dims[1] / s), (0, dims[1] / s)]
            self._face([pts[i] for i in f], mat, uvs, [col(i) for i in f])

    def tapered_box(self, cx, cy, cz, sx, sy, sz, inset, mat, tint=(1, 1, 1), ao=1.0):
        """Box with top face inset, reads as chamfered cap or plinth."""
        hx, hy, hz = sx / 2, sy / 2, sz / 2
        tx, ty = max(0.01, hx - inset), max(0.01, hy - inset)
        bot = [(cx - hx, cy - hy, cz - hz), (cx + hx, cy - hy, cz - hz),
               (cx + hx, cy + hy, cz - hz), (cx - hx, cy + hy, cz - hz)]
        top = [(cx - tx, cy - ty, cz + hz), (cx + tx, cy - ty, cz + hz),
               (cx + tx, cy + ty, cz + hz), (cx - tx, cy + ty, cz + hz)]
        s = TEXSCALE.get(mat, 2.0)
        colb = tuple(t * ao * 0.8 for t in tint); colt = tuple(t * ao for t in tint)
        for i in range(4):
            j = (i + 1) % 4
            u0 = (bot[i][0] + bot[i][1]) / s; u1 = (bot[j][0] + bot[j][1]) / s
            self._face([bot[i], bot[j], top[j], top[i]], mat,
                       [(u0, bot[i][2] / s), (u1, bot[j][2] / s),
                        (u1, top[j][2] / s), (u0, top[i][2] / s)],
                       [colb, colb, colt, colt])
        self._face(top, mat, [(p[0] / s, p[1] / s) for p in top], [colt] * 4)
        self._face([bot[1], bot[0], bot[3], bot[2]], mat,
                   [(p[0] / s, p[1] / s) for p in (bot[1], bot[0], bot[3], bot[2])],
                   [colb] * 4)

    def cyl(self, cx, cy, cz, r, h, mat, axis='z', seg=12, tint=(1, 1, 1),
            ao=1.0, cap=True, r_top=None, rot=(0, 0, 0), uv_swap=False):
        rt = r if r_top is None else r_top
        s = TEXSCALE.get(mat, 2.0)
        def pt(a, rr, t):
            # t in -h/2..h/2 along axis
            if axis == 'z': p = (cx + rr * math.cos(a), cy + rr * math.sin(a), cz + t)
            elif axis == 'x': p = (cx + t, cy + rr * math.cos(a), cz + rr * math.sin(a))
            else: p = (cx + rr * math.cos(a), cy + t, cz + rr * math.sin(a))
            if rot != (0, 0, 0):
                m = Matrix.Translation((cx, cy, cz)) @ Euler(rot, 'XYZ').to_matrix().to_4x4() \
                    @ Matrix.Translation((-cx, -cy, -cz))
                p = tuple(m @ Vector(p))
            return p
        col = tuple(t * ao for t in tint)
        colb = tuple(t * ao * 0.82 for t in tint)
        for i in range(seg):
            a0 = i / seg * math.tau; a1 = (i + 1) / seg * math.tau
            u0 = a0 * r / s; u1 = a1 * r / s
            # winding chosen so normals point outward for z axis; x/y flipped below
            quad = [pt(a0, r, -h / 2), pt(a1, r, -h / 2), pt(a1, rt, h / 2), pt(a0, rt, h / 2)]
            if axis in ('x', 'y'):
                quad = [quad[1], quad[0], quad[3], quad[2]]
            uvs = [(0, u0), (0, u1), (h / s, u1), (h / s, u0)] if uv_swap else \
                [(u0, 0), (u1, 0), (u1, h / s), (u0, h / s)]
            self._face(quad, mat, uvs, [colb, colb, col, col], smooth=True)
        if cap:
            for t, rr, flip in ((h / 2, rt, False), (-h / 2, r, True)):
                center = pt(0, 0, t)
                for i in range(seg):
                    a0 = i / seg * math.tau; a1 = (i + 1) / seg * math.tau
                    p0, p1 = pt(a0, rr, t), pt(a1, rr, t)
                    tri = [center, p1, p0] if flip != (axis in ('x', 'y')) else [center, p0, p1]
                    self._face(tri, mat, [(0.5, 0.5), (p0[0] / s, p0[1] / s),
                                          (p1[0] / s, p1[1] / s)], [col] * 3)

    def sheet(self, origin, uvec, vvec, nvec, us, vs, profile, lift, mat,
              tint=(1, 1, 1), ao=1.0, smooth=True, skirt=0.0, skirt_mat=None,
              uv_u0=0.0, uv_v0=0.0, color_fn=None):
        """Grid surface: point = origin + U*u + V*v + N*(profile(u)+lift(v)).
        us/vs are coordinate lists. Optional edge skirt dropping -N."""
        O, U, V, N = Vector(origin), Vector(uvec), Vector(vvec), Vector(nvec)
        s = TEXSCALE.get(mat, 2.0)
        grid = []
        for vi, v in enumerate(vs):
            lv = lift[vi] if isinstance(lift, (list, tuple)) else lift(v)
            row = []
            for u in us:
                p = O + U * u + V * v + N * (profile(u) + lv)
                row.append(tuple(p))
            grid.append(row)
        col = tuple(t * ao for t in tint)
        for j in range(len(vs) - 1):
            for i in range(len(us) - 1):
                pts = [grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]]
                if color_fn:
                    cols = []
                    for (uu, vv) in [(us[i], vs[j]), (us[i + 1], vs[j]),
                                     (us[i + 1], vs[j + 1]), (us[i], vs[j + 1])]:
                        f = color_fn(uu, vv)
                        cols.append(tuple(min(1.0, t * ao * f[k]) for k, t in enumerate(tint)))
                else:
                    cols = [col] * 4
                uvs = [((us[i] + uv_u0) / s, (vs[j] + uv_v0) / s),
                       ((us[i + 1] + uv_u0) / s, (vs[j] + uv_v0) / s),
                       ((us[i + 1] + uv_u0) / s, (vs[j + 1] + uv_v0) / s),
                       ((us[i] + uv_u0) / s, (vs[j + 1] + uv_v0) / s)]
                self._face(pts, mat, uvs, cols, smooth)
        if skirt > 0:
            sm = skirt_mat or mat
            edges = []
            edges.append([grid[0][i] for i in range(len(us))])
            edges.append([grid[-1][i] for i in reversed(range(len(us)))])
            edges.append([grid[j][-1] for j in range(len(vs))])
            edges.append([grid[j][0] for j in reversed(range(len(vs)))])
            scol = tuple(t * ao * 0.72 for t in tint)
            for edge in edges:
                for i in range(len(edge) - 1):
                    p0, p1 = Vector(edge[i]), Vector(edge[i + 1])
                    q0 = tuple(p0 - N * skirt); q1 = tuple(p1 - N * skirt)
                    self.quad(tuple(p0), tuple(p1), q1, q0, sm,
                              tint=tuple(t * ao * 0.72 for t in tint))

    def prism_xz(self, poly, y0, y1, mat, tint=(1, 1, 1), ao=1.0):
        """Polygon in (x,z) extruded between y0 (front) and y1 (back)."""
        s = TEXSCALE.get(mat, 2.0)
        col = tuple(t * ao for t in tint)
        front = [(x, y0, z) for x, z in poly]
        back = [(x, y1, z) for x, z in poly]
        # front face normal -Y: reverse order; back +Y as listed (poly CCW in XZ
        # seen from -Y means x right, z up, CCW gives normal -Y? cross x cross z
        # is -Y, so CCW in XZ plane faces -Y directly.)
        self._face(front, mat, [(x / s, z / s) for x, z in poly], [col] * len(poly))
        self._face(list(reversed(back)), mat,
                   [(x / s, z / s) for x, z in reversed(poly)], [col] * len(poly))
        n = len(poly)
        for i in range(n):
            j = (i + 1) % n
            self.quad(front[i], front[j], back[j], back[i], mat, tint=tint, ao=ao * 0.9)

    def finalize(self, name, mats):
        # weld identical loops (pos+uv+color+material+smooth) so smooth
        # surfaces shade continuously and GLB vertex count stays sane
        welded = {}
        verts = []
        faces = []
        for idx, mat, uvs, cols, smooth in self.faces:
            new_idx = []
            for vi, uv, col in zip(idx, uvs, cols):
                p = self.verts[vi]
                key = (round(p[0], 4), round(p[1], 4), round(p[2], 4),
                       round(uv[0], 4), round(uv[1], 4),
                       round(col[0], 3), round(col[1], 3), round(col[2], 3),
                       mat, smooth)
                if key not in welded:
                    welded[key] = len(verts)
                    verts.append(p)
                new_idx.append(welded[key])
            faces.append((tuple(new_idx), mat, uvs, cols, smooth))
        alias = MAT_ALIAS_LOD1 if self.detail else MAT_ALIAS
        faces = [(idx, alias.get(mat, mat), uvs, cols, sm)
                 for idx, mat, uvs, cols, sm in faces]
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(verts, [], [f[0] for f in faces])
        mat_index = {}
        for _idx, mat, _uv, _col, _sm in faces:
            if mat not in mat_index:
                mat_index[mat] = len(mat_index)
                mesh.materials.append(mats[mat])
        # rename material slots to clean names for GLB (shared datablocks keep
        # bk- prefix internally; exporter uses datablock name, so rename here
        # and restore after export is handled by caller via clean names list)
        uv_layer = mesh.uv_layers.new(name="UVMap")
        color_attr = mesh.color_attributes.new(name="Color", type='BYTE_COLOR', domain='CORNER')
        for poly, (_idx, mat, uvs, cols, smooth) in zip(mesh.polygons, faces):
            poly.material_index = mat_index[mat]
            poly.use_smooth = smooth
            for li, uv, col in zip(poly.loop_indices, uvs, cols):
                uv_layer.data[li].uv = uv
                color_attr.data[li].color = (min(1, col[0]), min(1, col[1]),
                                             min(1, col[2]), 1.0)
        mesh.color_attributes.active_color = color_attr
        mesh.update()
        ob = bpy.data.objects.new(name, mesh)
        bpy.context.collection.objects.link(ob)
        return ob

# ---------------------------------------------------------------- wall space
# side: front/back/left/right. u along wall, n outward from outer face, z up.
def side_point(side, W, D, u, n, z):
    if side == 'front': return (u, -D / 2 - n, z)
    if side == 'back': return (u, D / 2 + n, z)
    if side == 'left': return (-W / 2 - n, u, z)
    return (W / 2 + n, u, z)

def side_flip(side):
    return side in ('back', 'left')

def wbox(b, side, W, D, u, n, z, su, sn, sz, mat, tint=(1, 1, 1), ao=1.0,
         ao_bottom=None, tilt=0.0, uv_swap=False):
    cx, cy, cz = side_point(side, W, D, u, n, z)
    if side in ('front', 'back'):
        rot = (tilt if side == 'front' else -tilt, 0, 0)
        b.box(cx, cy, cz, su, sn, sz, mat, tint=tint, ao=ao, ao_bottom=ao_bottom,
              rot=rot, uv_swap=uv_swap)
    else:
        rot = (0, -tilt if side == 'right' else tilt, 0)
        b.box(cx, cy, cz, sn, su, sz, mat, tint=tint, ao=ao, ao_bottom=ao_bottom,
              rot=rot, uv_swap=uv_swap)

def wquad(b, side, W, D, pts, mat, tint=(1, 1, 1), ao=1.0, flip=False):
    """pts: list of (u,n,z). Winding faces outward unless flip."""
    xyz = [side_point(side, W, D, u, n, z) for u, n, z in pts]
    if side_flip(side) != flip:
        xyz = [xyz[0], xyz[3], xyz[2], xyz[1]] if len(xyz) == 4 else list(reversed(xyz))
    s = TEXSCALE.get(mat, 2.0)
    uvs = [(u / s, z / s) for u, n, z in pts]
    if side_flip(side) != flip and len(xyz) == 4:
        uvs = [uvs[0], uvs[3], uvs[2], uvs[1]]
    col = tuple(t * ao for t in tint)
    b._face(xyz, mat, uvs, [col] * len(xyz))

def wquad_uv(b, side, W, D, pts, mat, uvs, tint=(1, 1, 1), ao=1.0):
    """Wall quad with explicit UVs, for alpha decal crops. pts are
    (u, n, z) in wall space, winding faces outward."""
    xyz = [side_point(side, W, D, u, n, z) for u, n, z in pts]
    if side_flip(side):
        xyz = [xyz[0], xyz[3], xyz[2], xyz[1]]
        uvs = [uvs[0], uvs[3], uvs[2], uvs[1]]
    col = tuple(t * ao for t in tint)
    b._face(xyz, mat, uvs, [col] * len(xyz))

def weathering(b, side, W, D, u_c, z_top, w, h, tint=(1, 1, 1), seed=0,
               n_off=0.024):
    """One alpha weathering quad hanging from z_top. The UV crop is
    hashed from seed so neighbouring quads never show the same streak
    pattern. Tint multiplies the stain color: near white is dark grey
    grime, warm tint is rust, green tint is moss, pale tint is a
    limewash fade on dark siding."""
    hv = ((int(seed * 131.7) * 2654435761) % 1000) / 1000.0
    ua = hv * 0.42
    uw = 0.46 + 0.12 * (((int(seed * 57.3) * 40503) % 100) / 100.0)
    if int(seed * 7.1) % 2:
        ua, uw = ua + uw, -uw  # mirrored crop
    pts = [(u_c - w / 2, n_off, z_top - h), (u_c + w / 2, n_off, z_top - h),
           (u_c + w / 2, n_off, z_top), (u_c - w / 2, n_off, z_top)]
    uvs = [(ua, 0.0), (ua + uw, 0.0), (ua + uw, 1.0), (ua, 1.0)]
    wquad_uv(b, side, W, D, pts, "Weathering", uvs, tint=tint)

def eave_weathering(b, side, W, D, length, z_top, tint=(1, 1, 1), seed=0,
                    h=1.15):
    """Segmented grime band under an eave or canopy line, the large
    value shape that stops a facade reading as one clean dollhouse
    plane at frame distance."""
    n = max(2, int(length / 3.4))
    for i in range(n):
        u_c = -length / 2 + (i + 0.5) * length / n
        weathering(b, side, W, D, u_c, z_top, length / n + 0.35, h,
                   tint=tint, seed=seed + i * 3.7 + length)

def foundation_weathering(b, side, W, D, length, z_top=1.02,
                          tint=(0.92, 1.0, 0.88), seed=0):
    """Splash and moss band rising from the plinth line."""
    n = max(2, int(length / 3.8))
    for i in range(n):
        u_c = -length / 2 + (i + 0.5) * length / n
        weathering(b, side, W, D, u_c, z_top, length / n + 0.3, z_top,
                   tint=tint, seed=seed + 40 + i * 5.1 + length, n_off=0.026)

def facade_weathering(b, W, D, wall_top, seed=0, eave_tint=(1, 1, 1),
                      found_tint=(0.92, 1.0, 0.88), eave_h=1.15,
                      found_top=1.02):
    """Eave plus foundation weathering on all four walls."""
    for i, (side, length) in enumerate((('front', W), ('back', W),
                                        ('left', D), ('right', D))):
        eave_weathering(b, side, W, D, length, wall_top - 0.06,
                        tint=eave_tint, seed=seed + i * 17.3, h=eave_h)
        foundation_weathering(b, side, W, D, length, z_top=found_top,
                              tint=found_tint, seed=seed + i * 23.9)

def ground_ao(z):
    return 0.66 + 0.34 * min(1.0, max(0.0, z) / 1.10)

def wall(b, side, W, D, length, z0, z1, thick, openings, mat, tint=(1, 1, 1),
         siding=False, corrugated=False, detail=0, ao_top_band=True,
         shade_top=None, shade_factor=0.76, shade_u=None):
    """Wall with real openings. openings: (u0,u1,oz0,oz1) absolute z.
    Outer face at n=0, body extends to n=-thick."""
    xs = sorted(set([-length / 2, length / 2] +
                    [v for o in openings for v in (o[0], o[1])]))
    # extra splits resolve the foundation damp gradient and eave band
    band = [z0 + d for d in (0.34, 0.82) if z0 + d < z1 - 0.2] if detail == 0 else []
    band += [z1 - 0.5] if detail == 0 and z1 - 0.5 > z0 + 0.9 else []
    zs = sorted(set([z0, z1] + band + [v for o in openings for v in (o[2], o[3])]))
    base_tint = tuple(t * 0.68 for t in tint) if siding else tint
    cells = []
    for i in range(len(xs) - 1):
        for j in range(len(zs) - 1):
            cu, cz = (xs[i] + xs[i + 1]) / 2, (zs[j] + zs[j + 1]) / 2
            if any(o[0] < cu < o[1] and o[2] < cz < o[3] for o in openings):
                continue
            cells.append((xs[i], xs[i + 1], zs[j], zs[j + 1]))
            ao_t = ground_ao(zs[j + 1]); ao_b = ground_ao(zs[j])
            if ao_top_band and zs[j + 1] >= z1 - 0.01:
                ao_t *= 0.87
            hv = ((int(cu * 13.7) * 73856093) ^ (int(cz * 17.3) * 19349663)) % 100 / 100.0
            streak = 0.91 if ((int(cu * 3.1) * 2654435761) % 100) < 16 else 1.0
            # large repaired or faded patch zones, low amplitude so the
            # facade gains broad value variety without a quilt read
            patch_hv = ((int((cu + length / 2) / 2.6) * 73856093) ^
                        (int(cz / 1.9) * 19349663) ^
                        (len(side) * 83492791)) % 100 / 100.0
            patch_f = 0.965 + 0.055 * patch_hv
            patch_warm = 0.99 + 0.03 * patch_hv
            cell_tint = [min(1.0, t * (0.94 + 0.09 * hv) * streak * patch_f *
                             (patch_warm if k == 0 else 2.0 - patch_warm))
                         for k, t in enumerate(base_tint)]
            # foundation damp and moss, strongest at the plinth line
            damp = max(0.0, 1.0 - (cz - z0) / 0.95)
            if damp > 0:
                moss = (0.66, 0.74, 0.58)
                cell_tint = [t * (1 - damp * 0.42) + t * moss[k] * damp * 0.42
                             for k, t in enumerate(cell_tint)]
            # porch or canopy shade baked into the wall cells it covers,
            # darkest just under the porch roof, bounce light near ground
            if shade_top and cz < shade_top and \
                    (shade_u is None or shade_u[0] < cu < shade_u[1]):
                f = 1.0 - (1.0 - shade_factor) * min(1.0, cz / shade_top)
                cell_tint = [t * f for t in cell_tint]
            cell_tint = tuple(cell_tint)
            wbox(b, side, W, D, cu, -thick / 2, cz, xs[i + 1] - xs[i], thick,
                 zs[j + 1] - zs[j], mat, tint=cell_tint, ao=ao_t, ao_bottom=ao_b)
    if siding:
        row_h = 0.20 if detail == 0 else 0.53
        z = z0
        while z < z1 - 0.01:
            zh = min(row_h, z1 - z)
            # u intervals not blocked by openings crossing this row
            blocked = sorted([(o[0], o[1]) for o in openings
                              if o[2] < z + zh - 0.02 and o[3] > z + 0.02])
            segs = []; cur = -length / 2
            for b0, b1 in blocked:
                if b0 > cur: segs.append((cur, b0))
                cur = max(cur, b1)
            if cur < length / 2: segs.append((cur, length / 2))
            row_f = 0.93 + 0.11 * (((int(z * 23.7) * 40503) % 100) / 100.0)
            board_hash = (int(z * 41.3) * 2654435761) % 100
            if board_hash < 6:
                row_f *= 1.10  # pale replacement board
            elif board_hash < 12:
                row_f *= 0.87  # dark wet board
            if z < z0 + row_h * 1.5:
                row_f *= 0.83  # splash zone
            row_tint = [min(1.0, t * row_f) for t in tint]
            damp = max(0.0, 1.0 - (z + zh / 2 - z0) / 0.95)
            if damp > 0:
                moss = (0.66, 0.74, 0.58)
                row_tint = [t * (1 - damp * 0.40) + t * moss[k] * damp * 0.40
                            for k, t in enumerate(row_tint)]
            if shade_top and z + zh / 2 < shade_top:
                f = 1.0 - (1.0 - shade_factor) * min(1.0, (z + zh / 2) / shade_top)
                row_tint = [t * f for t in row_tint]
            row_tint = tuple(row_tint)
            for s0, s1 in segs:
                if s1 - s0 < 0.03: continue
                wbox(b, side, W, D, (s0 + s1) / 2, 0.018, z + zh / 2, s1 - s0,
                     0.045, zh - 0.028, "TimberSiding", tint=row_tint,
                     ao=ground_ao(z + zh), ao_bottom=ground_ao(z) * 0.85)
                if detail == 0:
                    # staggered butt joints so boards end like real siding
                    jx = s0 + 0.9 + ((int(z * 7.3) * 37) % 5) * 0.48
                    while jx < s1 - 0.25:
                        wbox(b, side, W, D, jx, 0.042, z + zh / 2, 0.022,
                             0.012, zh - 0.04, mat,
                             tint=tuple(t * 0.52 for t in row_tint), ao=0.85)
                        jx += 2.4
            z += row_h
    if corrugated:
        for (u0, u1, cz0, cz1) in cells:
            if cz1 - cz0 < 0.05 or u1 - u0 < 0.05: continue
            corrugated_patch(b, side, W, D, u0, u1, cz0, cz1, mat, tint, detail)
    # reveals lining each opening, from outer face into the recess
    for (u0, u1, oz0, oz1) in openings:
        rec = thick
        rt = tuple(t * 0.92 for t in tint)
        # side reveals (face into opening)
        wquad(b, side, W, D, [(u0, 0, oz0), (u0, -rec, oz0), (u0, -rec, oz1), (u0, 0, oz1)],
              mat, tint=rt, ao=0.78, flip=True)
        wquad(b, side, W, D, [(u1, -rec, oz0), (u1, 0, oz0), (u1, 0, oz1), (u1, -rec, oz1)],
              mat, tint=rt, ao=0.78, flip=True)
        # head reveal (soffit, darkest) and sill reveal
        wquad(b, side, W, D, [(u0, 0, oz1), (u1, 0, oz1), (u1, -rec, oz1), (u0, -rec, oz1)],
              mat, tint=rt, ao=0.62, flip=True)
        wquad(b, side, W, D, [(u0, -rec, oz0), (u1, -rec, oz0), (u1, 0, oz0), (u0, 0, oz0)],
              mat, tint=rt, ao=0.85, flip=True)

def rib_profile(period, amp):
    def f(u):
        t = (u / period) % 1.0
        # trapezoid-ish rib: flat crest, sloped webs, flat valley
        if t < 0.30: v = 1.0
        elif t < 0.50: v = 1.0 - (t - 0.30) / 0.20
        elif t < 0.80: v = 0.0
        else: v = (t - 0.80) / 0.20
        return amp * v
    return f

def corrugated_patch(b, side, W, D, u0, u1, z0, z1, mat, tint, detail=0,
                     period=0.19, amp=0.035, n_off=0.012):
    seg_per = 4 if detail == 0 else 2
    if detail == 1:
        period *= 4
    steps = max(2, int(round((u1 - u0) / period * seg_per)))
    us = [i / steps * (u1 - u0) for i in range(steps + 1)]
    prof = rib_profile(period, amp)
    if side == 'front':
        origin = (u0, -D / 2 - n_off, z0); U = (1, 0, 0); N = (0, -1, 0); phase = u0
    elif side == 'back':
        origin = (u1, D / 2 + n_off, z0); U = (-1, 0, 0); N = (0, 1, 0); phase = u1
    elif side == 'left':
        origin = (-W / 2 - n_off, u1, z0); U = (0, -1, 0); N = (-1, 0, 0); phase = u1
    else:
        origin = (W / 2 + n_off, u0, z0); U = (0, 1, 0); N = (1, 0, 0); phase = u0
    direction = 1 if side in ('front', 'right') else -1
    ao = ground_ao((z0 + z1) / 2)
    def streak_color(uu, vv):
        col = int((phase + direction * uu) * 2.3)
        hv = ((col * 2654435761) % 100) / 100.0
        if hv < 0.17:  # rust weep column, stronger low on the sheet
            f = 0.54 + 0.34 * (vv / max(0.01, z1 - z0))
            return (f * 1.08, f * 0.80, f * 0.66)
        f = 0.92 + 0.12 * hv
        return (f, f, f)
    b.sheet(origin, U, (0, 0, 1), N, us, [0, z1 - z0],
            lambda uu: prof(phase + direction * uu), lambda v: 0.0,
            mat, tint=tint, ao=ao, smooth=False, uv_u0=phase, uv_v0=z0,
            color_fn=streak_color)

# ---------------------------------------------------------------- openings
def shutter_panel(b, side, W, D, u_c, z_bot, w, h, tint, detail=0, n_off=0.045):
    """One louver shutter panel centered at u_c. Used open beside a
    window and closed across it; a closed panel is a large value patch
    that breaks the uniform window grid at frame distance."""
    for du in (-w / 2 + 0.035, w / 2 - 0.035):
        wbox(b, side, W, D, u_c + du, n_off, z_bot + h / 2, 0.07, 0.045, h,
             "Paint", tint=tint, ao=0.92)
    for dz in (0.05, h - 0.05, h / 2):
        wbox(b, side, W, D, u_c, n_off, z_bot + dz, w, 0.045, 0.09,
             "Paint", tint=tint, ao=0.92)
    if detail == 1:
        wbox(b, side, W, D, u_c, n_off - 0.012, z_bot + h / 2, w - 0.08, 0.03,
             h - 0.16, "Paint", tint=tuple(t * 0.94 for t in tint), ao=0.88,
             uv_swap=True)
        return
    nslat = max(6, int(h / 0.11))
    for i in range(nslat):
        dz = 0.12 + i * (h - 0.24) / max(1, nslat - 1)
        if abs(dz - h / 2) < 0.07:
            continue
        sf = 0.82 + 0.24 * (((i * 37 + int(u_c * 10)) % 7) / 6.0)
        slat_tint = tuple(min(1.0, t * sf) for t in tint)
        wquad(b, side, W, D,
              [(u_c - (w - 0.1) / 2, n_off + 0.033, z_bot + dz - 0.042),
               (u_c + (w - 0.1) / 2, n_off + 0.033, z_bot + dz - 0.042),
               (u_c + (w - 0.1) / 2, n_off - 0.017, z_bot + dz + 0.042),
               (u_c - (w - 0.1) / 2, n_off - 0.017, z_bot + dz + 0.042)],
              "Paint", tint=slat_tint, ao=0.88)

def window_awning(b, side, W, D, u_c, z_top, w, tint, detail=0,
                  striped=False):
    """Sloped canvas hood over a window or door. Adds a shadow line and
    a color accent that survives at frame distance. Striped canvas is
    alternating segment boxes in tint and weathered cream."""
    aw = w + 0.55
    nseg = 7 if striped else 1
    for i in range(nseg):
        du = -aw / 2 + (i + 0.5) * aw / nseg
        seg_tint = tint if (not striped or i % 2 == 0) else (0.82, 0.78, 0.70)
        seg_tint = tuple(t * (0.92 + 0.10 * ((i * 29) % 4) / 3.0)
                         for t in seg_tint)
        wbox(b, side, W, D, u_c + du, 0.44, z_top - 0.17, aw / nseg + 0.012,
             0.98, 0.035, "Burlap", tint=seg_tint, ao=0.94, tilt=0.40)
    # valance strip hanging at the outer edge
    wbox(b, side, W, D, u_c, 0.875, z_top - 0.42, aw, 0.03, 0.16,
         "Burlap", tint=tuple(t * 0.9 for t in tint), ao=0.9)
    # side brackets
    for sgn in (-1, 1):
        wbox(b, side, W, D, u_c + sgn * (aw / 2 - 0.06), 0.30, z_top - 0.42,
             0.045, 0.72, 0.045, "Metal", tint=(0.30, 0.31, 0.33),
             ao=0.9, tilt=-0.55)

def window_unit(b, side, W, D, u_c, z_bot, w, h, thick=0.28, detail=0,
                frame_tint=(0.75, 0.73, 0.68), cols=2, rows=3, backing='curtain',
                shutters=False, shutter_tint=(0.45, 0.55, 0.45), sill=True,
                lintel=None, flower=False, curtain_tint=None,
                shutter_state=None, awning=None, awning_striped=False,
                glass_tint=None, curtain_cover=None):
    """Recessed window inside an opening of size w x h at u_c, z_bot."""
    rec = thick - 0.06
    ft = 0.07  # frame width
    # outer trim architrave on wall face
    # Architrave at both LODs: at 45 to 55 m the pale trim ring is
    # what separates a window from a dark hole in the facade, and
    # dropping it at LOD1 was a dollhouse tell. Three boxes a window.
    trim = [(-w/2 - 0.06, h/2, 0.12, h + 0.24), (w/2 + 0.06, h/2, 0.12, h + 0.24),
            (0, h + 0.06, w + 0.24, 0.12)]
    for (du, dz, su, sz) in trim:
        wbox(b, side, W, D, u_c + du, 0.02, z_bot + dz, su, 0.05, sz,
             "Paint", tint=frame_tint, ao=0.95)
    # frame at recess depth
    for (du, dz, su, sz) in [(-w/2 + ft/2, h/2, ft, h), (w/2 - ft/2, h/2, ft, h),
                             (0, h - ft/2, w, ft), (0, ft/2, w, ft)]:
        wbox(b, side, W, D, u_c + du, -rec, z_bot + dz, su, 0.09, sz,
             "Paint", tint=frame_tint, ao=0.9)
    # mullions
    if detail == 0:
        for i in range(1, cols):
            du = -w / 2 + i * w / cols
            wbox(b, side, W, D, u_c + du, -rec, z_bot + h / 2, 0.045, 0.06, h - ft,
                 "Paint", tint=frame_tint, ao=0.88)
        for j in range(1, rows):
            dz = j * h / rows
            wbox(b, side, W, D, u_c, -rec, z_bot + dz, w - ft, 0.06, 0.045,
                 "Paint", tint=frame_tint, ao=0.88)
    else:
        wbox(b, side, W, D, u_c, -rec, z_bot + h / 2, 0.09, 0.06, h - ft,
             "Paint", tint=frame_tint, ao=0.92)
        wbox(b, side, W, D, u_c, -rec, z_bot + h / 2, w - ft, 0.06, 0.09,
             "Paint", tint=frame_tint, ao=0.92)
    # glass
    wquad(b, side, W, D,
          [(u_c - w/2 + 0.03, -rec - 0.035, z_bot + 0.03),
           (u_c + w/2 - 0.03, -rec - 0.035, z_bot + 0.03),
           (u_c + w/2 - 0.03, -rec - 0.035, z_bot + h - 0.03),
           (u_c - w/2 + 0.03, -rec - 0.035, z_bot + h - 0.03)],
          "Glass", tint=glass_tint or (
              # per window glass value state: sky reflection, warm
              # interior, or dark room, so the window grid stops
              # reading as identical pale rectangles at distance
              (0.88, 0.94, 1.0) if abs(int(u_c * 11 + z_bot * 5)) % 4 == 0
              else (0.96, 0.82, 0.62) if abs(int(u_c * 11 + z_bot * 5)) % 4 == 1
              else (0.42, 0.48, 0.52) if abs(int(u_c * 11 + z_bot * 5)) % 4 == 2
              else (0.68, 0.76, 0.82)), ao=1.0)
    if curtain_tint is None:
        palette = [(0.66, 0.58, 0.47), (0.52, 0.60, 0.48), (0.48, 0.56, 0.64),
                   (0.64, 0.50, 0.40), (0.58, 0.52, 0.46)]
        curtain_tint = palette[abs(int(u_c * 7 + z_bot * 13)) % len(palette)]
        if backing == 'warm':
            curtain_tint = (0.97, 0.80, 0.58)
    # backing: curtain sheet with folds, or dark interior panel
    if backing in ('curtain', 'warm'):
        mat = "Curtain"
        # deterministic half drawn curtains: dark room shows beside the
        # fabric so windows do not read as uniform bright rectangles
        draw_hash = abs(int(u_c * 13 + z_bot * 7)) % 10
        cover = curtain_cover if curtain_cover is not None else \
            (0.55 if draw_hash < 4 else 1.0)
        from_left = draw_hash % 2 == 0
        cw = (w - 0.04) * cover
        u_start = u_c - w/2 + 0.02 if from_left else u_c + w/2 - 0.02 - cw
        seg = 24 if detail == 0 else 4
        us = [i / seg * cw for i in range(seg + 1)]
        origin = side_point(side, W, D, u_start, -rec - 0.21, z_bot + 0.02)
        if side == 'front': U, N = (1, 0, 0), (0, -1, 0)
        elif side == 'back': U, N = (-1, 0, 0), (0, 1, 0)
        elif side == 'left': U, N = (0, -1, 0), (-1, 0, 0)
        else: U, N = (0, 1, 0), (1, 0, 0)
        if side in ('back', 'left'):
            origin = side_point(side, W, D, u_start + cw, -rec - 0.21, z_bot + 0.02)
        # dark room behind the curtain gap gives real depth through glass
        wquad(b, side, W, D,
              [(u_c - w/2, -rec - 0.30, z_bot), (u_c + w/2, -rec - 0.30, z_bot),
               (u_c + w/2, -rec - 0.30, z_bot + h), (u_c - w/2, -rec - 0.30, z_bot + h)],
              "Metal", tint=(0.17, 0.15, 0.13), ao=1.0)
        def curtain_grad(uu, vv, w=cw, h=h):
            edge = min(uu, w - uu) / max(0.01, w * 0.5)
            f = (0.64 + 0.36 * min(1.0, edge)) * (0.84 + 0.16 * vv / max(0.01, h))
            return (f, f, f * 0.97)
        b.sheet(origin, U, (0, 0, 1), N, us, [0, h - 0.04],
                lambda uu: 0.045 * (0.5 + 0.5 * math.sin(uu / max(cw, 0.01) * math.pi * 7)),
                lambda v: 0.0, mat, tint=curtain_tint, ao=0.96, smooth=True,
                color_fn=curtain_grad)
    elif backing == 'dark':
        wquad(b, side, W, D,
              [(u_c - w/2, -rec - 0.16, z_bot), (u_c + w/2, -rec - 0.16, z_bot),
               (u_c + w/2, -rec - 0.16, z_bot + h), (u_c - w/2, -rec - 0.16, z_bot + h)],
              "Metal", tint=(0.23, 0.24, 0.25), ao=1.0)
    if sill:
        # sloped stone sill protruding past wall face
        cx, cy, cz = side_point(side, W, D, u_c, 0.05, z_bot - 0.045)
        if side in ('front', 'back'):
            b.box(cx, cy, cz, w + 0.24, 0.30, 0.09, "Stone",
                  tint=(0.95, 0.93, 0.9), ao=0.92,
                  rot=((0.10 if side == 'front' else -0.10), 0, 0))
        else:
            b.box(cx, cy, cz, 0.30, w + 0.24, 0.09, "Stone",
                  tint=(0.95, 0.93, 0.9), ao=0.92,
                  rot=(0, (-0.10 if side == 'right' else 0.10), 0))
    if sill and z_bot > 0.9:
        # rain drip stain under the sill, alpha streak decal cropped
        # per window so no two drips match
        weathering(b, side, W, D, u_c, z_bot - 0.10, w * 1.25, 0.92,
                   tint=(1.05, 1.02, 0.98), seed=u_c * 3.1 + z_bot * 7.7,
                   n_off=0.020)
    if lintel and detail == 0:
        wbox(b, side, W, D, u_c, 0.05, z_bot + h + 0.13, w + 0.42, 0.16, 0.17,
             "Timber", tint=lintel, ao=0.9)
    if detail == 0:
        # galvanized drip flashing over the head trim, sloped to throw
        # water clear of the frame; the shadow line reads at distance
        wbox(b, side, W, D, u_c, 0.075, z_bot + h + 0.115, w + 0.30, 0.17,
             0.028, "Metal", tint=(0.42, 0.45, 0.47), ao=0.9, tilt=0.32)
    if shutters or shutter_state:
        state = shutter_state or 'open'
        sw = min(0.54, w * 0.54)
        if state == 'closed':
            # two panels meeting at the center, one slightly proud and
            # paler, as if replaced at a different time
            pw = w / 2 + 0.09
            shutter_panel(b, side, W, D, u_c - pw / 2 + 0.01, z_bot, pw, h,
                          shutter_tint, detail=detail, n_off=0.055)
            shutter_panel(b, side, W, D, u_c + pw / 2 - 0.01, z_bot, pw, h,
                          tuple(min(1.0, t * 1.10 + 0.02)
                                for t in shutter_tint),
                          detail=detail, n_off=0.068)
        elif state == 'one':
            # one panel removed for repair, the other still open
            shutter_panel(b, side, W, D, u_c - (w / 2 + 0.10 + sw / 2),
                          z_bot, sw, h, shutter_tint, detail=detail)
        else:
            for sgn in (-1, 1):
                side_tint = shutter_tint if sgn < 0 else \
                    tuple(min(1.0, t * 1.07 + 0.02) for t in shutter_tint)
                shutter_panel(b, side, W, D,
                              u_c + sgn * (w / 2 + 0.10 + sw / 2),
                              z_bot, sw, h, side_tint, detail=detail)
    if awning is not None:
        window_awning(b, side, W, D, u_c, z_bot + h + 0.22, w, awning,
                      detail=detail, striped=awning_striped)
    if flower and detail == 0:
        flower_box(b, side, W, D, u_c, z_bot - 0.28, w)

def flower_box(b, side, W, D, u_c, z, w):
    wbox(b, side, W, D, u_c, 0.16, z, w + 0.1, 0.26, 0.24, "Timber",
         tint=(0.5, 0.38, 0.28), ao=0.85)
    rng = random.Random(int(u_c * 10) + int(z * 10))
    for i in range(9):
        du = -w/2 + (i + 0.5) * w / 9
        cx, cy, cz = side_point(side, W, D, u_c + du, 0.17, z + 0.17)
        r = rng.uniform(0.085, 0.12)
        ellipsoid(b, cx, cy, cz, r, r * 0.85, r * 0.72, "Foliage",
                  tint=(rng.uniform(0.85, 1.1), rng.uniform(0.95, 1.15), rng.uniform(0.8, 1.0)),
                  seg=7, rings=5, jitter=0.18, seed=rng.uniform(0, 6.28))
        for _ in range(2):
            fx, fy, fz = side_point(side, W, D,
                                    u_c + du + rng.uniform(-0.07, 0.07), 0.27,
                                    z + 0.22 + rng.uniform(-0.03, 0.06))
            b.box(fx, fy, fz, 0.04, 0.04, 0.04, "Paint",
                  tint=rng.choice([(0.72, 0.26, 0.26), (0.80, 0.44, 0.46),
                                   (0.84, 0.58, 0.32), (0.90, 0.86, 0.80)]))

def shrub(b, cx, cy, cz, r, rng, detail=0):
    seg = 10 if detail == 0 else 6
    rings = 6 if detail == 0 else 4
    blobs = [(0, 0, 0.55, 1.0), (-0.55, 0.12, 0.38, 0.72), (0.58, -0.08, 0.42, 0.78),
             (0.08, 0.42, 0.34, 0.62), (-0.15, -0.45, 0.36, 0.66)]
    if detail == 1:
        blobs = blobs[:3]
    for (dx, dy, dz, sc) in blobs:
        tint = (rng.uniform(0.78, 1.08), rng.uniform(0.88, 1.12), rng.uniform(0.72, 0.98))
        ellipsoid(b, cx + dx * r, cy + dy * r, cz + dz * r * 0.85,
                  r * sc * rng.uniform(0.9, 1.1), r * sc * 0.88, r * sc * 0.62,
                  "Foliage", tint=tint, seg=seg, rings=rings,
                  jitter=0.34, seed=rng.uniform(0, 6.28))

def ellipsoid(b, cx, cy, cz, rx, ry, rz, mat, tint=(1, 1, 1), seg=10, rings=7,
              jitter=0.0, seed=0):
    col = tint
    pts = []
    for j in range(rings + 1):
        phi = j / rings * math.pi
        row = []
        for i in range(seg + 1):
            th = i / seg * math.tau
            jf = 1.0 + jitter * math.sin(5 * th + 3 * phi + seed) \
                + jitter * 0.6 * math.sin(9 * th - 4 * phi + seed * 2)
            row.append((cx + rx * jf * math.sin(phi) * math.cos(th),
                        cy + ry * jf * math.sin(phi) * math.sin(th),
                        cz + rz * math.cos(phi) * (1.0 + jitter * 0.5 * math.sin(7 * th + seed))))
        pts.append(row)
    for j in range(rings):
        for i in range(seg):
            quad = [pts[j][i], pts[j][i + 1], pts[j + 1][i + 1], pts[j + 1][i]]
            u0, u1 = i / seg * 2.0, (i + 1) / seg * 2.0
            v0, v1 = j / rings * 1.5, (j + 1) / rings * 1.5
            b._face(quad, mat, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)],
                    [col] * 4, smooth=True)

def door_unit(b, side, W, D, u_c, z_bot, w, h, thick=0.28, detail=0,
              tint=(0.24, 0.42, 0.44), frame_tint=(0.75, 0.73, 0.68),
              double=False, glass_top=False, panels=True):
    rec = thick - 0.08
    for (du, dz, su, sz) in [(-w/2 - 0.05, h/2, 0.10, h + 0.1), (w/2 + 0.05, h/2, 0.10, h + 0.1),
                             (0, h + 0.05, w + 0.2, 0.10)]:
        wbox(b, side, W, D, u_c + du, 0.025, z_bot + dz, su, 0.06, sz,
             "Paint", tint=frame_tint, ao=0.95)
    # slab(s)
    slabs = [(-w/4, w/2), (w/4, w/2)] if double else [(0, w)]
    for du, sw in slabs:
        wbox(b, side, W, D, u_c + du, -rec, z_bot + h/2, sw - 0.02, 0.07, h - 0.02,
             "DoorPaint", tint=tint, ao=0.94, ao_bottom=0.78)
        if panels and detail == 0:
            for (pz, ph) in [(h * 0.72, h * 0.34), (h * 0.30, h * 0.40)]:
                if glass_top and pz > h * 0.5: continue
                pw = sw - 0.30
                for (pdu, pdz, psu, psz) in [(-pw/2, 0, 0.05, ph), (pw/2, 0, 0.05, ph),
                                             (0, ph/2, pw, 0.05), (0, -ph/2, pw, 0.05)]:
                    wbox(b, side, W, D, u_c + du + pdu, -rec + 0.045, z_bot + pz + pdz,
                         psu, 0.025, psz, "DoorPaint",
                         tint=tuple(min(1.0, t * 1.09) for t in tint), ao=0.96)
    if glass_top:
        gw, gh = w - 0.34, h * 0.30
        gz = z_bot + h * 0.66
        wquad(b, side, W, D,
              [(u_c - gw/2, -rec + 0.045, gz), (u_c + gw/2, -rec + 0.045, gz),
               (u_c + gw/2, -rec + 0.045, gz + gh), (u_c - gw/2, -rec + 0.045, gz + gh)],
              "Glass", tint=(0.55, 0.66, 0.74))
        wquad(b, side, W, D,
              [(u_c - gw/2, -rec - 0.06, gz), (u_c + gw/2, -rec - 0.06, gz),
               (u_c + gw/2, -rec - 0.06, gz + gh), (u_c - gw/2, -rec - 0.06, gz + gh)],
              "Curtain", tint=(0.94, 0.78, 0.58))
        for i in range(1, 3):
            wbox(b, side, W, D, u_c - gw/2 + i * gw / 3, -rec + 0.05, gz + gh/2,
                 0.04, 0.03, gh, "DoorPaint", tint=tuple(t * 1.1 for t in tint))
    # handle + plate + kick plate
    hu = u_c + (0.09 if double else w/2 - 0.14)
    wbox(b, side, W, D, hu, -rec + 0.05, z_bot + 1.02, 0.055, 0.03, 0.30,
         "Metal", tint=(0.85, 0.72, 0.4), ao=1.0)
    hx, hy, hz = side_point(side, W, D, hu, -rec + 0.10, z_bot + 1.02)
    ellipsoid(b, hx, hy, hz, 0.045, 0.045, 0.045, "Metal", tint=(0.9, 0.75, 0.42), seg=8, rings=6)
    if double:
        hu2 = u_c - 0.09
        wbox(b, side, W, D, hu2, -rec + 0.05, z_bot + 1.02, 0.055, 0.03, 0.30,
             "Metal", tint=(0.85, 0.72, 0.4))
        hx, hy, hz = side_point(side, W, D, hu2, -rec + 0.10, z_bot + 1.02)
        ellipsoid(b, hx, hy, hz, 0.045, 0.045, 0.045, "Metal", tint=(0.9, 0.75, 0.42), seg=8, rings=6)
    wbox(b, side, W, D, u_c, -rec + 0.042, z_bot + 0.14, w - 0.1, 0.015, 0.24,
         "Metal", tint=(0.44, 0.43, 0.41), ao=0.8)
    # threshold
    wbox(b, side, W, D, u_c, 0.02, z_bot - 0.03, w + 0.16, thick + 0.22, 0.07,
         "Stone", tint=(0.9, 0.88, 0.85), ao=0.9)

def lantern(b, side, W, D, u, z, detail=0):
    wbox(b, side, W, D, u, 0.10, z + 0.22, 0.05, 0.24, 0.05, "Metal",
         tint=(0.25, 0.25, 0.27))
    cx, cy, cz = side_point(side, W, D, u, 0.22, z)
    b.tapered_box(cx, cy, cz + 0.13, 0.24, 0.24, 0.07, 0.07, "Metal", tint=(0.22, 0.22, 0.24))
    b.box(cx, cy, cz, 0.15, 0.15, 0.20, "LampGlow", tint=(1.0, 0.80, 0.52))
    if detail == 0:
        for dx in (-0.085, 0.085):
            for dy in (-0.085, 0.085):
                b.box(cx + dx, cy + dy, cz, 0.025, 0.025, 0.22, "Metal", tint=(0.22, 0.22, 0.24))
    b.box(cx, cy, cz - 0.12, 0.20, 0.20, 0.03, "Metal", tint=(0.22, 0.22, 0.24))

def louver_vent(b, side, W, D, u_c, z_c, w, h, detail=0, tint=(0.35, 0.38, 0.4)):
    wbox(b, side, W, D, u_c, -0.02, z_c, w, 0.10, h, "Metal", tint=(0.14, 0.15, 0.16), ao=0.9)
    for (du, dz, su, sz) in [(-w/2, 0, 0.07, h + 0.1), (w/2, 0, 0.07, h + 0.1),
                             (0, h/2, w + 0.1, 0.07), (0, -h/2, w + 0.1, 0.07)]:
        wbox(b, side, W, D, u_c + du, 0.03, z_c + dz, su, 0.06, sz, "Metal", tint=tint)
    n = max(4, int(h / 0.13)) if detail == 0 else 4
    for i in range(n):
        dz = -h/2 + (i + 0.5) * h / n
        wbox(b, side, W, D, u_c, 0.02, z_c + dz, w - 0.06, 0.02, h / n * 0.95,
             "Metal", tint=tuple(t * 1.15 for t in tint), ao=0.85, tilt=0.7)

# ---------------------------------------------------------------- roofs
def tile_profile(period=0.17, amp=0.034):
    def f(u):
        t = (u / period) % 1.0
        return amp * (0.5 + 0.5 * math.cos((t - 0.5) * math.tau)) ** 0.75
    return f

def roof_sheet(b, x0, x1, eave_y, eave_z, ridge_y, ridge_z, kind, tint, detail,
               mat=None):
    """One gable slope, ridge along X. eave_y sign gives facing."""
    dy = ridge_y - eave_y; dz = ridge_z - eave_z
    slope_len = math.hypot(dy, dz)
    vy, vz = dy / slope_len, dz / slope_len
    # outward normal: perpendicular, pointing away from building center/up
    ny, nz = -vz * (1 if eave_y < 0 else -1), abs(vy)
    # check: front slope eave_y<0, vy>0; normal should be (0,-sin? ) use rotate V by -90 around X for front
    if eave_y < 0:
        ny, nz = -vz, vy
    else:
        ny, nz = vz, -vy
        # back slope vy<0 so nz=-vy>0, ny=vz>0 outward +Y good
    if kind == 'tile':
        period, amp, seg_per = 0.17, 0.034, (3 if detail == 0 else 1)
        if detail == 1:
            period *= 2
        mat = mat or "RoofTile"
        # 0.408 m exposed row aligns with the 5 row tile texture repeat
        row = 0.408 if detail == 0 else 0.816
        vs = [0.0]; lifts = [0.026]
        v = row
        while v < slope_len - 0.05:
            vs += [v - 0.014, v]; lifts += [0.0, 0.026]
            v += row
        vs.append(slope_len); lifts.append(0.010)
        prof = tile_profile(period, amp)
    else:
        period, amp, seg_per = 0.1875, 0.028, (3 if detail == 0 else 1)
        mat = mat or "MetalRoof"
        vs = [0.0]; lifts = [0.0]
        v = 0.95
        while detail == 0 and v < slope_len - 0.1:
            if abs(v / 1.9 - round(v / 1.9)) < 0.01:
                vs += [v - 0.02, v]; lifts += [0.0, 0.010]
            else:
                vs.append(v); lifts.append(0.004)
            v += 0.95
        vs.append(slope_len); lifts.append(0.0)
        prof = rib_profile(period, amp)
    steps = max(4, int(round((x1 - x0) / period * seg_per)))
    if kind == 'metal' and detail == 1:
        steps = max(20, int((x1 - x0) / 0.7))
    us = [i / steps * (x1 - x0) for i in range(steps + 1)]
    # U direction: front slope +X gives normal U x V = ? x cross (0,vy,vz) =
    # (0,-vz,vy) which matches front normal. Back slope needs U=-X.
    if eave_y < 0:
        origin = (x0, eave_y, eave_z); U = (1, 0, 0); phase = x0; direction = 1
    else:
        origin = (x1, eave_y, eave_z); U = (-1, 0, 0); phase = x1; direction = -1
    def tile_color(uu, vv):
        # large repair and aged patch zones plus a wet eave band: the
        # broad value variety a roof needs at frame distance, where
        # per tile variance only reads as checker noise
        bx = int((phase + direction * uu + 40.0) / 2.45)
        bz = int(vv / 1.85)
        patch_hv = ((bx * 73856093) ^ (bz * 19349663) ^
                    (int(phase * 3.0) * 83492791)) % 100 / 100.0
        eave_f = 0.74 + 0.26 * min(1.0, vv / 1.45)
        if kind != 'tile':
            hv = ((int((phase + direction * uu) * 2.1) * 73856093) ^
                  (int(vv * 1.7) * 19349663)) % 100 / 100.0
            col_hv = ((int((phase + direction * uu) * 1.35) * 2654435761) % 100) / 100.0
            if col_hv < 0.16:  # rust streak running down the slope
                f = (0.70 + 0.18 * hv) * eave_f
                return (f * 1.06, f * 0.86, f * 0.74)
            f = (0.76 + 0.34 * hv) * eave_f
            if patch_hv < 0.13:  # replaced sheet, cooler and paler
                return (f * 0.92, f * 0.99, f * 1.06)
            if patch_hv < 0.24:  # aged sheet, darker and warmer
                return (f * 0.84, f * 0.78, f * 0.72)
            return (f, f * (0.96 + 0.05 * hv), f * (0.94 + 0.04 * hv))
        col_i = int((phase + direction * uu) / period)
        row_i = int(vv / 0.408)
        hv = ((col_i * 73856093) ^ (row_i * 19349663)) % 100 / 100.0
        col_hv = ((col_i * 2654435761) % 100) / 100.0
        if col_hv < 0.09:  # wet streak column running down the slope
            f = (0.70 + 0.14 * hv) * eave_f
            return (f * 0.94, f * 1.02, f * 0.92)
        # moss concentrates on the eave courses where water lingers
        moss_p = 0.13 if vv < 0.85 else 0.045
        if hv > 1.0 - moss_p:
            return (0.54 * eave_f, 0.66 * eave_f, 0.50 * eave_f)
        if hv < 0.04:  # pale replacement tile
            return (1.10 * eave_f, 1.04 * eave_f, 0.96 * eave_f)
        f = (0.84 + 0.22 * hv) * eave_f
        if patch_hv < 0.13:  # re-tiled patch, paler and greyer
            return (f * 1.08, f * 1.04, f * 0.98)
        if patch_hv < 0.25:  # old patch, darker and browner
            return (f * 0.74, f * 0.65, f * 0.56)
        return (f, f * (0.92 + 0.10 * hv), f * (0.88 + 0.09 * hv))
    b.sheet(origin, U, (0, vy, vz), (0, ny, nz), us, vs,
            lambda uu: prof(phase + direction * uu), lifts,
            mat, tint=tint, ao=1.0, smooth=(kind == 'tile'),
            skirt=0.09, skirt_mat="Timber", uv_u0=phase, uv_v0=0.0,
            color_fn=tile_color)
    return slope_len, math.atan2(dz, abs(dy))

def gable_roof(b, W, D, z_eave, rise, ov_x, ov_y, kind, tint, detail=0,
               fascia_tint=(0.35, 0.26, 0.2), rafters=True, gutters=True,
               ridge_tint=None, wall_top=None, roof_mat=None):
    x0, x1 = -W / 2 - ov_x, W / 2 + ov_x
    ey_f, ey_b = -D / 2 - ov_y, D / 2 + ov_y
    rz = z_eave + rise
    slope_len, ang = roof_sheet(b, x0, x1, ey_f, z_eave, 0, rz, kind, tint, detail,
                                mat=roof_mat)
    roof_sheet(b, x0, x1, ey_b, z_eave, 0, rz, kind, tint, detail, mat=roof_mat)
    # ridge cap: half-round roll + end caps
    rt = ridge_tint or tuple(t * 0.86 for t in tint)
    b.cyl(0, 0, rz + 0.015, 0.185 if kind == 'tile' else 0.14, x1 - x0 - 0.02,
          roof_mat or ("RoofTile" if kind == 'tile' else "MetalRoof"),
          axis='x', seg=10, tint=rt)
    if kind == 'tile' and detail == 0:
        # ridge tile segment bumps
        n = int((x1 - x0) / 0.42)
        for i in range(n):
            x = x0 + (i + 0.5) * (x1 - x0) / n
            b.cyl(x, 0, rz + 0.02, 0.165, 0.05, roof_mat or "RoofTile",
                  axis='x', seg=8,
                  tint=tuple(t * 0.92 for t in rt))
    # fascia boards at eaves
    for ey in (ey_f, ey_b):
        b.box(0, ey + (0.02 if ey > 0 else -0.02), z_eave - 0.075,
              x1 - x0, 0.05, 0.28, "Timber",
              tint=tuple(t * 0.78 for t in fascia_tint), ao=0.86)
        # soffit under overhang
        wy = -D / 2 if ey < 0 else D / 2
        b.quad((-W/2 - ov_x + 0.05, ey, z_eave - 0.10), (W/2 + ov_x - 0.05, ey, z_eave - 0.10),
               (W/2 + ov_x - 0.05, wy, z_eave - 0.10), (-W/2 - ov_x + 0.05, wy, z_eave - 0.10),
               "Timber", tint=(0.62, 0.55, 0.46), ao=0.50) if ey < 0 else \
        b.quad((W/2 + ov_x - 0.05, ey, z_eave - 0.10), (-W/2 - ov_x + 0.05, ey, z_eave - 0.10),
               (-W/2 - ov_x + 0.05, wy, z_eave - 0.10), (W/2 + ov_x - 0.05, wy, z_eave - 0.10),
               "Timber", tint=(0.62, 0.55, 0.46), ao=0.50)
    # barge boards on gable ends following slopes
    for sx in (-1, 1):
        for sgn in (-1, 1):
            ey = ey_f if sgn < 0 else ey_b
            my, mz = ey / 2, (z_eave + rz) / 2 - 0.04
            b.box(sx * (W / 2 + ov_x - 0.035), my, mz, 0.055, slope_len + 0.05, 0.27,
                  "Timber", tint=tuple(t * 0.80 for t in fascia_tint), ao=0.90,
                  rot=((ang if sgn < 0 else -ang), 0, 0))
    # rafter tails under front and back eaves
    if rafters and detail == 0:
        n = int(W / 0.68)
        for i in range(n + 1):
            x = -W / 2 + 0.2 + i * (W - 0.4) / max(1, n)
            for sgn in (-1, 1):
                ey = ey_f if sgn < 0 else ey_b
                wy = -D / 2 if sgn < 0 else D / 2
                my = (ey + wy) / 2
                b.box(x, my, z_eave - 0.10, 0.085, ov_y + 0.16, 0.11, "Timber",
                      tint=tuple(t * 0.82 for t in fascia_tint), ao=0.78,
                      rot=((-ang * 0.55 if sgn < 0 else ang * 0.55), 0, 0))
    if gutters:
        for sgn in (-1, 1):
            ey = ey_f if sgn < 0 else ey_b
            gy = ey + sgn * 0.07
            b.cyl(0, gy, z_eave - 0.17, 0.07, x1 - x0 - 0.06, "Metal", axis='x',
                  seg=8, tint=(0.34, 0.36, 0.38), ao=0.9)
            for sx in (-1, 1):
                dx = sx * (W / 2 - 0.28)
                wy = sgn * (D / 2 + 0.13)
                # elbow from gutter to wall, vertical pipe, shoe
                b.cyl(dx, (gy + wy) / 2, z_eave - 0.30, 0.045,
                      abs(gy - wy) + 0.18, "Metal", axis='y', seg=8,
                      tint=(0.32, 0.34, 0.36), rot=(0.5 * sgn, 0, 0))
                pipe_h = z_eave - 0.42
                b.cyl(dx, wy, pipe_h / 2 + 0.12, 0.045, pipe_h, "Metal", axis='z',
                      seg=8, tint=(0.34, 0.36, 0.38), ao=0.9)
                for bz in ((0.6, pipe_h * 0.55, pipe_h - 0.2) if detail == 0 else ()):
                    if bz > 0.3:
                        b.box(dx, sgn * (D / 2 + 0.065), bz, 0.13, 0.13, 0.04,
                              "Metal", tint=(0.28, 0.3, 0.32))
                b.cyl(dx, wy + sgn * 0.09, 0.16, 0.045, 0.34, "Metal", axis='z',
                      seg=8, tint=(0.32, 0.34, 0.36), rot=(0.55 * sgn, 0, 0))
                b.box(dx, wy + sgn * 0.30, 0.05, 0.36, 0.55, 0.10, "Stone",
                      tint=(0.72, 0.70, 0.66), ao=0.88, ao_bottom=0.55,
                      rot=(0.10 * sgn, 0, 0))
    return rz

def lean_to_roof(b, x0, x1, y_high, z_high, y_low, z_low, kind, tint, detail=0,
                 fascia_tint=(0.35, 0.26, 0.2)):
    roof_sheet(b, x0, x1, y_low, z_low, y_high, z_high, kind, tint, detail)
    b.box((x0 + x1) / 2, y_low - 0.02, z_low - 0.05, x1 - x0, 0.045, 0.19,
          "Timber", tint=fascia_tint, ao=0.9)
    b.cyl((x0 + x1) / 2, y_low - 0.09, z_low - 0.16, 0.06, x1 - x0 - 0.05,
          "Metal", axis='x', seg=8, tint=(0.34, 0.36, 0.38))

def chimney(b, x, y, z_base, z_top, detail=0, w=0.64, mat="Brick", tint=(1, 1, 1)):
    h = z_top - z_base
    b.box(x, y, z_base + h / 2, w, w, h, mat, tint=tint, ao=0.95, ao_bottom=0.8)
    b.tapered_box(x, y, z_base + 0.28, w + 0.24, w + 0.24, 0.16, 0.10,
                  "Metal", tint=(0.4, 0.42, 0.44), ao=0.85)
    b.box(x, y, z_base + 0.46, w + 0.07, w + 0.07, 0.20, "Metal",
          tint=(0.34, 0.36, 0.38), ao=0.82, ao_bottom=0.66)
    # soot wash below the cap, fading down the stack
    b.box(x, y, z_top - 0.46, w + 0.025, w + 0.025, 0.52, mat,
          tint=tuple(t * 0.62 for t in tint), ao=0.52, ao_bottom=0.96)
    # corbelled cap courses + slab + pots
    b.box(x, y, z_top - 0.16, w + 0.14, w + 0.14, 0.14, mat, tint=tint, ao=0.95)
    b.tapered_box(x, y, z_top - 0.02, w + 0.26, w + 0.26, 0.13, 0.08,
                  "Stone", tint=(0.92, 0.9, 0.86), ao=0.95)
    for dx in (-0.15, 0.15):
        b.cyl(x + dx, y, z_top + 0.22, 0.135, 0.44, "Paint", axis='z',
              seg=10, tint=(0.60, 0.36, 0.27), r_top=0.16)
        b.cyl(x + dx, y, z_top + 0.45, 0.125, 0.03, "Metal", axis='z', seg=10,
              tint=(0.08, 0.08, 0.08))

def gable_end(b, sx, W, D, z_wall_top, rise, thick, mat, tint, detail=0):
    """Triangular gable infill at x = sx*W/2, inset by thick."""
    x_out = sx * W / 2
    x_in = sx * (W / 2 - thick)
    poly = [(-D / 2, z_wall_top - 0.02), (D / 2, z_wall_top - 0.02),
            (0, z_wall_top + rise - 0.06)]
    # prism in (y,z) extruded along x: build manually
    s = TEXSCALE.get(mat, 2.0)
    col = tuple(t * 0.96 for t in tint)
    outer = [(x_out, y, z) for y, z in poly]
    inner = [(x_in, y, z) for y, z in poly]
    # outer normal sx*X. poly CCW in (y,z): y right z up, normal +X? y cross z = +X.
    if sx > 0:
        b._face(outer, mat, [(y / s, z / s) for y, z in poly], [col] * 3)
        b._face(list(reversed(inner)), mat,
                [(y / s, z / s) for y, z in reversed(poly)], [col] * 3)
    else:
        b._face(list(reversed(outer)), mat,
                [(y / s, z / s) for y, z in reversed(poly)], [col] * 3)
        b._face(inner, mat, [(y / s, z / s) for y, z in poly], [col] * 3)
    for i in range(3):
        j = (i + 1) % 3
        b.quad(outer[i], outer[j], inner[j], inner[i], mat, tint=tint, ao=0.85) \
            if sx > 0 else b.quad(outer[j], outer[i], inner[i], inner[j], mat,
                                   tint=tint, ao=0.85)

def round_window(b, side, W, D, u_c, z_c, r, detail=0, frame_tint=(0.75, 0.73, 0.68),
                 backing='warm'):
    seg = 20 if detail == 0 else 12
    # recess ring: torus-like band of quads from wall face to glass
    for i in range(seg):
        a0 = i / seg * math.tau; a1 = (i + 1) / seg * math.tau
        p = lambda a, n, rr: side_point(side, W, D, u_c + rr * math.cos(a), n,
                                        z_c + rr * math.sin(a))
        b.quad(p(a0, 0.03, r + 0.07), p(a1, 0.03, r + 0.07), p(a1, -0.16, r),
               p(a0, -0.16, r), "Paint", tint=frame_tint, ao=0.85)
    # glass disc + backing disc
    center = side_point(side, W, D, u_c, -0.17, z_c)
    for i in range(seg):
        a0 = i / seg * math.tau; a1 = (i + 1) / seg * math.tau
        p0 = side_point(side, W, D, u_c + r * math.cos(a0), -0.17, z_c + r * math.sin(a0))
        p1 = side_point(side, W, D, u_c + r * math.cos(a1), -0.17, z_c + r * math.sin(a1))
        tri = [center, p0, p1]
        if side_flip(side): tri = [center, p1, p0]
        b._face(tri, "Glass", [(0.5, 0.5), (0, 0), (1, 0)],
                [(0.48, 0.60, 0.70)] * 3)
        cb = side_point(side, W, D, u_c, -0.26, z_c)
        q0 = side_point(side, W, D, u_c + r * math.cos(a0), -0.26, z_c + r * math.sin(a0))
        q1 = side_point(side, W, D, u_c + r * math.cos(a1), -0.26, z_c + r * math.sin(a1))
        tri2 = [cb, q0, q1]
        if side_flip(side): tri2 = [cb, q1, q0]
        warm_tint = (0.88, 0.71, 0.51) if backing == 'warm' else (0.80, 0.76, 0.68)
        b._face(tri2, "Curtain", [(0.5, 0.5), (0, 0), (1, 0)], [warm_tint] * 3)
    # cross mullions
    wbox(b, side, W, D, u_c, -0.14, z_c, 0.05, 0.05, r * 2 - 0.04, "Paint", tint=frame_tint)
    wbox(b, side, W, D, u_c, -0.14, z_c, r * 2 - 0.04, 0.05, 0.05, "Paint", tint=frame_tint)

def surface_window(b, side, W, D, u_c, z_bot, w, h, detail=0,
                   frame_tint=(0.75, 0.73, 0.68), backing='warm', cols=2, rows=2):
    """Window applied on a solid gable face with a deep housing frame."""
    # housing cheeks
    for (du, dz, su, sz) in [(-w/2 - 0.04, h/2, 0.09, h + 0.16), (w/2 + 0.04, h/2, 0.09, h + 0.16),
                             (0, h + 0.04, w + 0.16, 0.09), (0, -0.04, w + 0.16, 0.09)]:
        wbox(b, side, W, D, u_c + du, 0.09, z_bot + dz, su, 0.20, sz,
             "Paint", tint=frame_tint, ao=0.92)
    warm_tint = (0.88, 0.71, 0.51) if backing == 'warm' else (0.80, 0.76, 0.68)
    wquad(b, side, W, D,
          [(u_c - w/2, 0.015, z_bot), (u_c + w/2, 0.015, z_bot),
           (u_c + w/2, 0.015, z_bot + h), (u_c - w/2, 0.015, z_bot + h)],
          "Curtain", tint=warm_tint)
    wquad(b, side, W, D,
          [(u_c - w/2, 0.10, z_bot), (u_c + w/2, 0.10, z_bot),
           (u_c + w/2, 0.10, z_bot + h), (u_c - w/2, 0.10, z_bot + h)],
          "Glass", tint=(0.52, 0.64, 0.72))
    for i in range(1, cols):
        wbox(b, side, W, D, u_c - w/2 + i * w / cols, 0.11, z_bot + h/2,
             0.045, 0.05, h, "Paint", tint=frame_tint, ao=0.9)
    for j in range(1, rows):
        wbox(b, side, W, D, u_c, 0.11, z_bot + j * h / rows,
             w, 0.05, 0.045, "Paint", tint=frame_tint, ao=0.9)
    # sill
    cx, cy, cz = side_point(side, W, D, u_c, 0.10, z_bot - 0.10)
    if side in ('front', 'back'):
        b.box(cx, cy, cz, w + 0.3, 0.34, 0.09, "Stone", tint=(0.95, 0.93, 0.9), ao=0.92)
    else:
        b.box(cx, cy, cz, 0.34, w + 0.3, 0.09, "Stone", tint=(0.95, 0.93, 0.9), ao=0.92)

# ---------------------------------------------------------------- signs/props
def sign_text(b, text, center, width, facing='front', tint=(0.95, 0.93, 0.88),
              depth=0.025, yaw=0.0):
    """Original extruded lettering merged into the builder."""
    cu = bpy.data.curves.new("bk-sign", 'FONT')
    cu.body = text
    cu.align_x = 'CENTER'; cu.align_y = 'CENTER'
    cu.size = 1.0
    cu.extrude = depth / 2
    cu.bevel_depth = 0.0
    cu.resolution_u = 2
    ob = bpy.data.objects.new("bk-sign", cu)
    bpy.context.collection.objects.link(ob)
    dg = bpy.context.evaluated_depsgraph_get()
    mesh = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    xs = [v.co.x for v in mesh.vertices]; ys = [v.co.y for v in mesh.vertices]
    w0 = max(xs) - min(xs); h0 = max(ys) - min(ys)
    scale = width / max(w0, 0.001)
    if facing == 'front':
        rot = Euler((math.pi / 2, 0, 0), 'XYZ').to_matrix().to_4x4()
    elif facing == 'right':   # readable from +X: normal +X, reading toward +Y
        rot = (Euler((0, 0, math.pi / 2), 'XYZ').to_matrix().to_4x4() @
               Euler((math.pi / 2, 0, 0), 'XYZ').to_matrix().to_4x4())
    elif facing == 'left':    # readable from -X: normal -X, reading toward -Y
        rot = (Euler((0, 0, -math.pi / 2), 'XYZ').to_matrix().to_4x4() @
               Euler((math.pi / 2, 0, 0), 'XYZ').to_matrix().to_4x4())
    else:                     # back, readable from +Y
        rot = (Euler((0, 0, math.pi), 'XYZ').to_matrix().to_4x4() @
               Euler((math.pi / 2, 0, 0), 'XYZ').to_matrix().to_4x4())
    if yaw:
        rot = Euler((0, 0, yaw), 'XYZ').to_matrix().to_4x4() @ rot
    m = Matrix.Translation(center) @ rot @ Matrix.Scale(scale, 4)
    mesh.calc_loop_triangles()
    col = tint
    for tri in mesh.loop_triangles:
        pts = [tuple(m @ mesh.vertices[i].co) for i in tri.vertices]
        b._face(pts, "SignPaint", [(0, 0), (0.2, 0), (0.2, 0.2)], [col] * 3)
    bpy.data.objects.remove(ob)
    bpy.data.curves.remove(cu)
    bpy.data.meshes.remove(mesh)
    return width * h0 / max(w0, 0.001)

def sign_board(b, center, w, h, text=None, facing='front', detail=0,
               board_tint=(0.30, 0.24, 0.19), text_tint=(0.95, 0.92, 0.85)):
    cx, cy, cz = center
    if facing in ('front', 'back'):
        b.box(cx, cy, cz, w, 0.07, h, "Timber", tint=board_tint, ao=0.95)
        if detail == 0:
            fy = cy - 0.04 if facing == 'front' else cy + 0.04
            for dz in (-h / 6, h / 6):
                b.box(cx, fy, cz + dz, w - 0.04, 0.015, 0.018, "Timber",
                      tint=tuple(t * 0.55 for t in board_tint))
            for dx in (-w / 2 + 0.12, w / 2 - 0.12):
                for dz in (-h / 2 + 0.10, h / 2 - 0.10):
                    b.cyl(cx + dx, fy, cz + dz, 0.022, 0.03, "Metal", axis='y',
                          seg=8, tint=(0.55, 0.48, 0.38))
        for dz in (-h/2 + 0.045, h/2 - 0.045):
            b.box(cx, cy - 0.045, cz + dz, w - 0.06, 0.03, 0.05, "Timber",
                  tint=(0.55, 0.42, 0.3))
        tc = (cx, cy - 0.055, cz) if facing == 'front' else (cx, cy + 0.055, cz)
    else:
        b.box(cx, cy, cz, 0.07, w, h, "Timber", tint=board_tint, ao=0.95)
        tc = (cx + 0.055, cy, cz) if facing == 'right' else (cx - 0.055, cy, cz)
    if text and detail == 0:
        sign_text(b, text, tc, w * 0.86, facing=facing, tint=text_tint)

def crate(b, x, y, z, size=0.8, rot=0.0, tint=(0.84, 0.79, 0.72), detail=0):
    """z is bottom. Plank box with edge battens and diagonal brace front."""
    c, s = math.cos(rot), math.sin(rot)
    def P(dx, dy):
        return (x + dx * c - dy * s, y + dx * s + dy * c)
    cx, cy = P(0, 0)
    b.box(cx, cy, z + size / 2, size, size, size, "Timber", tint=tint,
          ao=0.92, ao_bottom=0.7, rot=(0, 0, rot))
    bt = tuple(t * 0.78 for t in tint)
    e = size / 2 - 0.045
    for dx in (-e, e):
        for dy in (-e, e):
            px, py = P(dx, dy)
            b.box(px, py, z + size / 2, 0.09, 0.09, size + 0.02, "Timber",
                  tint=bt, ao=0.9, rot=(0, 0, rot), uv_swap=True)
    for dz in ((0.05, size - 0.05) if detail == 0 else ()):
        for dy in (-e, e):
            px, py = P(0, dy)
            b.box(px, py, z + dz, size + 0.02, 0.09, 0.09, "Timber",
                  tint=bt, ao=0.9, rot=(0, 0, rot))
        for dx in (-e, e):
            px, py = P(dx, 0)
            b.box(px, py, z + dz, 0.09, size + 0.02, 0.09, "Timber",
                  tint=bt, ao=0.9, rot=(0, 0, rot))
    # diagonal brace on front (-Y local) face
    if detail == 1:
        return
    px, py = P(0, -size / 2 - 0.02)
    b.box(px, py, z + size / 2, size * 1.28, 0.04, 0.13, "Timber", tint=bt,
          ao=0.9, rot=(0, 0.72, rot))
    # faded stencil label patch on the front face
    lx, ly = P(size * 0.18, -size / 2 - 0.012)
    b.box(lx, ly, z + size * 0.68, size * 0.34, 0.02, size * 0.20, "Paint",
          tint=(0.78, 0.74, 0.66), ao=0.92, rot=(0, 0, rot))

def barrel(b, x, y, z, tint=(0.45, 0.55, 0.58), h=0.92, r=0.31, detail=0):
    """z bottom. Bulged steel drum with rolled ribs and lid."""
    seg = 14 if detail == 0 else 10
    prof = [(0.0, r * 0.94), (0.06, r), (0.30, r * 1.02), (0.38, r * 1.06),
            (0.46, r * 1.02), (0.62, r * 1.02), (0.70, r * 1.06),
            (0.78, r * 1.02), (0.94, r), (1.0, r * 0.94)]
    rings = []
    for t, rr in prof:
        rings.append([(x + rr * math.cos(i / seg * math.tau),
                       y + rr * math.sin(i / seg * math.tau), z + t * h)
                      for i in range(seg + 1)])
    col = tint
    for j in range(len(prof) - 1):
        ao = 0.68 + 0.32 * prof[j][0]
        c = tuple(t * ao for t in col)
        for i in range(seg):
            b._face([rings[j][i], rings[j][i + 1], rings[j + 1][i + 1], rings[j + 1][i]],
                    "Metal", [(i / seg * 2, prof[j][0]), ((i + 1) / seg * 2, prof[j][0]),
                              ((i + 1) / seg * 2, prof[j + 1][0]), (i / seg * 2, prof[j + 1][0])],
                    [c] * 4, smooth=True)
    b.cyl(x, y, z + h - 0.015, r * 0.93, 0.03, "Metal", axis='z', seg=seg,
          tint=tuple(t * 0.82 for t in tint))
    b.cyl(x + r * 0.45, y, z + h + 0.012, 0.045, 0.035, "Metal", axis='z', seg=10,
          tint=(0.3, 0.3, 0.32))

def pallet(b, x, y, z, rot=0.0, tint=(0.78, 0.66, 0.51), detail=0):
    c, s = math.cos(rot), math.sin(rot)
    def box_at(dx, dy, dz, sx, sy, sz):
        b.box(x + dx * c - dy * s, y + dx * s + dy * c, z + dz, sx, sy, sz,
              "Timber", tint=tint, ao=0.9, ao_bottom=0.7, rot=(0, 0, rot))
    for i in range(5 if detail == 0 else 3):
        box_at(0, -0.48 + i * (0.24 if detail == 0 else 0.48), 0.135, 1.2, 0.17, 0.03)
    for dx in (-0.52, 0, 0.52):
        box_at(dx, 0, 0.07, 0.09, 1.05, 0.10)
    for i in range(3):
        box_at(0, -0.48 + i * 0.48, 0.015, 1.2, 0.17, 0.03)

def sack(b, x, y, z, rot=0.0, tint=(1, 1, 1), scale=1.0, detail=0):
    seed = (x * 12.9 + y * 7.7) % 6.28
    # squashed filled sack: wide flat base, bulging belly, pinched neck
    seg = 13 if detail == 0 else 10
    ellipsoid(b, x, y, z + 0.23 * scale, 0.39 * scale, 0.29 * scale, 0.27 * scale,
              "Burlap", tint=tint, seg=seg, rings=8 if detail == 0 else 6,
              jitter=0.07, seed=seed)
    ellipsoid(b, x, y, z + 0.42 * scale, 0.27 * scale, 0.21 * scale, 0.16 * scale,
              "Burlap", tint=tuple(t * 0.97 for t in tint),
              seg=11 if detail == 0 else 9, rings=7 if detail == 0 else 5,
              jitter=0.08, seed=seed + 2.0)
    # twine band + offset tied knot with two ears
    b.cyl(x, y, z + 0.53 * scale, 0.115 * scale, 0.045 * scale, "Timber", axis='z',
          seg=12, tint=(0.42, 0.33, 0.22))
    kx = x + 0.05 * scale * math.cos(seed)
    ky = y + 0.05 * scale * math.sin(seed)
    ellipsoid(b, kx, ky, z + 0.60 * scale, 0.10 * scale, 0.085 * scale, 0.09 * scale,
              "Burlap", tint=tuple(t * 0.92 for t in tint), seg=9, rings=6,
              jitter=0.12, seed=seed + 4.0)
    for sgn in (-1, 1):
        b.box(kx + sgn * 0.10 * scale, ky, z + 0.63 * scale, 0.13 * scale,
              0.045 * scale, 0.07 * scale, "Burlap",
              tint=tuple(t * 0.9 for t in tint), rot=(0, sgn * 0.55, seed))
    # stencilled patch on the belly front
    px = x + 0.30 * scale * math.cos(seed + 3.6)
    py = y + 0.30 * scale * math.sin(seed + 3.6)
    b.box(px, py, z + 0.26 * scale, 0.20 * scale, 0.20 * scale, 0.16 * scale,
          "Burlap", tint=tuple(t * 0.72 for t in tint), rot=(0, 0, seed + 3.6))

def fence_run(b, x0, y0, x1, y1, detail=0, tint=(0.74, 0.70, 0.64), h=1.05,
              style='picket'):
    if style == 'hedge':
        # clipped hedge row: irregular foliage masses over a low timber
        # edge, reads as a dark green band at distance
        length = math.hypot(x1 - x0, y1 - y0)
        rng = random.Random(int(x0 * 43 + y0 * 61 + x1 * 19))
        b.box((x0 + x1) / 2, (y0 + y1) / 2, 0.10, length, 0.10, 0.20,
              "Timber", tint=(0.42, 0.36, 0.29), ao=0.9, ao_bottom=0.6,
              rot=(0, 0, math.atan2(y1 - y0, x1 - x0)))
        n = max(2, int(length / 0.58))
        for i in range(n):
            t = (i + 0.5) / n
            px = x0 + (x1 - x0) * t + rng.uniform(-0.05, 0.05)
            py = y0 + (y1 - y0) * t + rng.uniform(-0.05, 0.05)
            r = rng.uniform(0.40, 0.55)
            ellipsoid(b, px, py, h * 0.52, r * 1.25, r * 0.82, r * 0.95,
                      "Foliage",
                      tint=(rng.uniform(0.52, 0.72), rng.uniform(0.70, 0.92),
                            rng.uniform(0.48, 0.66)),
                      seg=9 if detail == 0 else 6,
                      rings=6 if detail == 0 else 4,
                      jitter=0.36, seed=rng.uniform(0, 6.28))
        return
    if style == 'stone':
        # low rubble stone wall with cap stones and gate posts
        length = math.hypot(x1 - x0, y1 - y0)
        ang = math.atan2(y1 - y0, x1 - x0)
        rng = random.Random(int(x0 * 37 + y0 * 53 + x1 * 11))
        n = max(2, int(length / 1.35))
        for i in range(n):
            t = (i + 0.5) / n
            px, py = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
            seg_len = length / n
            tone = rng.uniform(0.82, 1.0)
            b.box(px, py, h * 0.30, seg_len + 0.03, 0.34, h * 0.60,
                  "Stone", tint=(0.84 * tone, 0.82 * tone, 0.78 * tone),
                  ao=0.92, ao_bottom=0.55, rot=(0, 0, ang))
            b.box(px, py, h * 0.60 + 0.045, seg_len * 0.92, 0.42, 0.09,
                  "Stone", tint=(0.90 * tone, 0.88 * tone, 0.84 * tone),
                  ao=0.95, rot=(rng.uniform(-0.02, 0.02),
                                rng.uniform(-0.02, 0.02), ang))
        for (px, py) in ((x0, y0), (x1, y1)):
            b.box(px, py, h * 0.55, 0.34, 0.34, h * 1.1, "Stone",
                  tint=(0.86, 0.84, 0.80), ao=0.92, ao_bottom=0.6)
            b.tapered_box(px, py, h * 1.1 + 0.06, 0.46, 0.46, 0.12, 0.10,
                          "Stone", tint=(0.90, 0.88, 0.84), ao=0.95)
        return
    length = math.hypot(x1 - x0, y1 - y0)
    ang = math.atan2(y1 - y0, x1 - x0)
    ux, uy = math.cos(ang), math.sin(ang)
    rng = random.Random(int(x0 * 31 + y0 * 57 + x1 * 13 + y1 * 7))
    npost = max(2, int(length / 1.8) + 1)
    for i in range(npost):
        t = i / (npost - 1)
        px, py = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
        ph = h + rng.uniform(-0.06, 0.06)
        ptint = tuple(min(1.0, c * rng.uniform(0.86, 1.05)) for c in tint)
        b.box(px, py, ph / 2, 0.11, 0.11, ph + 0.06, "Timber", tint=ptint,
              ao=0.92, ao_bottom=0.58, rot=(rng.uniform(-0.025, 0.025),
                                            rng.uniform(-0.025, 0.025), ang),
              uv_swap=True)
        b.tapered_box(px, py, ph + 0.08, 0.16, 0.16, 0.07, 0.05, "Timber",
                      tint=ptint, ao=0.95)
    for rz in ((0.30, h * 0.55, h - 0.16) if style == 'rail'
               else (0.32, h - 0.22)):
        for i in range(npost - 1):
            t0, t1 = i / (npost - 1), (i + 1) / (npost - 1)
            mx = x0 + (x1 - x0) * (t0 + t1) / 2 - uy * 0.045
            my = y0 + (y1 - y0) * (t0 + t1) / 2 + ux * 0.045
            seg_len = length / (npost - 1)
            rtint = tuple(min(1.0, t * rng.uniform(0.82, 1.02)) for t in tint)
            b.box(mx, my, rz + rng.uniform(-0.022, 0.022), seg_len + 0.04, 0.04, 0.11,
                  "Timber", tint=rtint, ao=0.9,
                  rot=(rng.uniform(-0.01, 0.01), rng.uniform(-0.018, 0.018), ang))
    if style == 'rail':
        return
    spacing = 0.19 if detail == 0 else 0.42
    n = int(length / spacing)
    for i in range(n):
        if detail == 0 and rng.random() < 0.028:
            continue  # missing picket
        t = (i + 0.5) / n
        px, py = x0 + (x1 - x0) * t + rng.uniform(-0.012, 0.012), \
            y0 + (y1 - y0) * t + rng.uniform(-0.012, 0.012)
        ph = h - 0.06 + rng.uniform(-0.10, 0.05)
        if rng.random() < 0.07:  # pale replacement picket
            ptint = tuple(min(1.0, c * 1.12) for c in tint)
        elif rng.random() < 0.10:  # grey weathered picket
            ptint = tuple(c * 0.68 for c in tint)
        else:
            ptint = tuple(min(1.0, c * rng.uniform(0.80, 1.06)) for c in tint)
        lean = rng.uniform(-0.045, 0.045) if rng.random() < 0.16 else rng.uniform(-0.015, 0.015)
        b.box(px, py, ph / 2, 0.135, 0.04, ph, "Timber", tint=ptint,
              ao=0.94, ao_bottom=0.50,
              rot=(rng.uniform(-0.03, 0.03), lean,
                   ang + rng.uniform(-0.02, 0.02)), uv_swap=True)
        # pointed tip
        tip = [(px - ux * 0.057, py - uy * 0.057, ph), (px + ux * 0.057, py + uy * 0.057, ph),
               (px, py, ph + 0.09)]
        b._face(tip, "Timber", [(0, 0), (0.1, 0), (0.05, 0.1)],
                [tuple(t * 0.94 for t in ptint)] * 3)
        if detail == 0:
            tip2 = [(px + ux * 0.057 - uy * 0.02, py + uy * 0.057 + ux * 0.02, ph),
                    (px - ux * 0.057 - uy * 0.02, py - uy * 0.057 + ux * 0.02, ph),
                    (px - uy * 0.02, py + ux * 0.02, ph + 0.09)]
            b._face(tip2, "Timber", [(0, 0), (0.1, 0), (0.05, 0.1)],
                    [tuple(t * 0.9 for t in ptint)] * 3)

def path_stones(b, x0, y0, x1, y1, detail=0, w=0.85):
    length = math.hypot(x1 - x0, y1 - y0)
    ang = math.atan2(y1 - y0, x1 - x0)
    rng = random.Random(int(x0 * 17 + y0 * 29 + x1 * 7))
    # worn dirt bed fading into the ground, no slab edge
    contact_decal(b, (x0 + x1) / 2, (y0 + y1) / 2, length + 1.1, w + 1.15,
                  z=0.014, rot=ang)
    n = max(2, int(length / (0.72 if detail == 0 else 1.1)))
    for i in range(n):
        t = (i + 0.5) / n
        px = x0 + (x1 - x0) * t + rng.uniform(-0.07, 0.07)
        py = y0 + (y1 - y0) * t + rng.uniform(-0.07, 0.07)
        tone = rng.uniform(0.82, 1.02)
        b.box(px, py, 0.042, w * rng.uniform(0.95, 1.22), rng.uniform(0.56, 0.74),
              0.075, "Stone", tint=(0.78 * tone, 0.76 * tone, 0.71 * tone),
              ao=0.9, ao_bottom=0.6,
              rot=(rng.uniform(-0.03, 0.03), rng.uniform(-0.03, 0.03),
                   ang + math.pi / 2 + rng.uniform(-0.09, 0.09)))
        if detail == 0:
            for sgn in (-1, 1):
                if rng.random() < 0.45:
                    continue
                ex = px + math.cos(ang + math.pi / 2) * sgn * (w / 2 + 0.14)
                ey = py + math.sin(ang + math.pi / 2) * sgn * (w / 2 + 0.14)
                r = rng.uniform(0.05, 0.10)
                ellipsoid(b, ex, ey, 0.025, r, r * 0.8, r * 0.45, "Stone",
                          tint=(0.8, 0.78, 0.74), seg=8, rings=5,
                          jitter=0.15, seed=rng.uniform(0, 6.28))

def wood_pile(b, x, y, z, rot=0.0, rows=4, length=1.5, detail=0):
    """Logs axis along local X, stacked pyramid. z bottom."""
    c, s = math.cos(rot), math.sin(rot)
    rng = random.Random(17)
    for row in range(rows):
        count = 5 - row
        for i in range(count):
            dy = (i - (count - 1) / 2) * 0.27
            dz = 0.14 + row * 0.235
            px, py = x - dy * s, y + dy * c
            r = rng.uniform(0.115, 0.14)
            # log body: cylinder rotated so axis follows local X
            b.cyl(px, py, z + dz, r, length, "Timber", axis='x',
                  seg=10 if detail == 0 else 7,
                  tint=(0.40, 0.32, 0.25), ao=0.9, rot=(0, 0, rot),
                  uv_swap=True)
            for end in ((-1, 1) if detail == 0 else ()):
                ex = px + end * (length / 2 + 0.006) * c
                ey = py + end * (length / 2 + 0.006) * s
                b.cyl(ex, ey, z + dz, r * 0.92, 0.015, "DoorPaint", axis='x',
                      seg=10, tint=(0.80, 0.67, 0.49), rot=(0, 0, rot))
    # side stakes
    for dy in (-0.78, 0.78):
        px, py = x - dy * s, y + dy * c
        b.box(px, py, z + 0.5, 0.08, 0.08, 1.05, "Timber", tint=(0.4, 0.32, 0.24),
              rot=(0, 0, rot))

def antenna(b, x, y, z_base, h=1.7, rot=0.0):
    """Roof television antenna, original. A thin silhouette break on
    the ridge line that reads lived in at frame distance."""
    b.cyl(x, y, z_base + h / 2, 0.022, h, "Metal", axis='z', seg=6,
          tint=(0.34, 0.35, 0.37), ao=0.9)
    c, sn = math.cos(rot), math.sin(rot)
    for i, (dz, arm) in enumerate(((h - 0.12, 0.95), (h - 0.42, 0.78),
                                   (h - 0.72, 0.60))):
        b.box(x, y, z_base + dz, arm, 0.025, 0.025, "Metal",
              tint=(0.38, 0.39, 0.41), rot=(0, 0, rot))
        for t in (-0.42, -0.21, 0.0, 0.21, 0.42):
            px = x + t * arm * c
            py = y + t * arm * sn
            b.box(px, py, z_base + dz, 0.018, 0.30 - i * 0.05, 0.018,
                  "Metal", tint=(0.40, 0.41, 0.43), rot=(0, 0, rot))

def garden_beds(b, cx, cy, rot=0.0, beds=2, detail=0, seed=5):
    """Raised crop beds: soil, timber edging, crop rows and stakes.
    Yard composition that differs per variant instead of one shrub
    strip repeated on every house."""
    rng = random.Random(seed * 97 + int(cx * 13))
    c, sn = math.cos(rot), math.sin(rot)
    def P(dx, dy):
        return (cx + dx * c - dy * sn, cy + dx * sn + dy * c)
    for bi in range(beds):
        dy0 = (bi - (beds - 1) / 2) * 1.25
        bx, by = P(0, dy0)
        b.box(bx, by, 0.19, 2.9, 1.08, 0.38, "Timber",
              tint=(0.48, 0.39, 0.30), ao=0.9, ao_bottom=0.62,
              rot=(0, 0, rot))
        b.box(bx, by, 0.34, 2.44, 0.80, 0.08, "Concrete",
              tint=(0.30, 0.25, 0.19), ao=0.92, rot=(0, 0, rot))
        for row in (-0.22, 0.22):
            n = 6 if detail == 0 else 4
            for i in range(n):
                dx = -1.05 + i * (2.1 / max(1, n - 1)) + rng.uniform(-0.05, 0.05)
                px, py = P(dx, dy0 + row + rng.uniform(-0.04, 0.04))
                r = rng.uniform(0.20, 0.30)
                ellipsoid(b, px, py, 0.46, r * 1.15, r, r * 0.8, "Foliage",
                          tint=(rng.uniform(0.62, 0.92),
                                rng.uniform(0.88, 1.12),
                                rng.uniform(0.55, 0.80)),
                          seg=8 if detail == 0 else 6,
                          rings=5 if detail == 0 else 4,
                          jitter=0.38, seed=rng.uniform(0, 6.28))
        for dx in (-1.15, 0.0, 1.15):
            px, py = P(dx, dy0 - 0.34)
            b.box(px, py, 0.62, 0.045, 0.045, 0.85, "Timber",
                  tint=(0.52, 0.43, 0.33), ao=0.9, ao_bottom=0.7,
                  rot=(0, rng.uniform(-0.05, 0.05), rot))

def laundry_line(b, x0, y0, x1, y1, z=2.05, detail=0, seed=9):
    """Clothes line with muted cloth panels. Strong lived in read at
    distance, all original, no logos or text."""
    rng = random.Random(seed * 61 + int(x0 * 7))
    for (px, py) in ((x0, y0), (x1, y1)):
        b.box(px, py, z / 2, 0.09, 0.09, z + 0.25, "Timber",
              tint=(0.46, 0.38, 0.30), ao=0.92, ao_bottom=0.62)
        b.box(px, py, z + 0.16, 0.55, 0.06, 0.06, "Timber",
              tint=(0.46, 0.38, 0.30), rot=(0, 0, math.atan2(y1 - y0, x1 - x0)))
    length = math.hypot(x1 - x0, y1 - y0)
    ang = math.atan2(y1 - y0, x1 - x0)
    b.box((x0 + x1) / 2, (y0 + y1) / 2, z + 0.12, length, 0.018, 0.018,
          "Metal", tint=(0.55, 0.55, 0.55), rot=(0, 0, ang))
    cloth_tints = [(0.84, 0.82, 0.76), (0.58, 0.66, 0.74), (0.72, 0.52, 0.44),
                   (0.66, 0.72, 0.60), (0.80, 0.74, 0.64)]
    n = 4 if detail == 0 else 3
    for i in range(n):
        t = 0.16 + 0.68 * i / max(1, n - 1)
        px = x0 + (x1 - x0) * t
        py = y0 + (y1 - y0) * t
        cw = rng.uniform(0.62, 0.92)
        ch = rng.uniform(0.75, 1.10)
        b.box(px, py, z + 0.10 - ch / 2, cw, 0.028, ch, "Burlap",
              tint=cloth_tints[(i + seed) % len(cloth_tints)], ao=0.96,
              ao_bottom=0.86,
              rot=(rng.uniform(-0.05, 0.05), rng.uniform(-0.04, 0.04), ang))

def surface_door(b, side, W, D, u_c, z_bot, w, h, tint, detail=0,
                 frame_tint=(0.75, 0.73, 0.68)):
    """Door applied proud of a solid annex wall, with frame, panels,
    handle and threshold. For annexes whose wall is a solid box."""
    for (du, dz, su, sz) in [(-w/2 - 0.05, h/2, 0.10, h + 0.1),
                             (w/2 + 0.05, h/2, 0.10, h + 0.1),
                             (0, h + 0.05, w + 0.2, 0.10)]:
        wbox(b, side, W, D, u_c + du, 0.05, z_bot + dz, su, 0.10, sz,
             "Paint", tint=frame_tint, ao=0.95)
    wbox(b, side, W, D, u_c, 0.045, z_bot + h / 2, w, 0.07, h,
         "DoorPaint", tint=tint, ao=0.94, ao_bottom=0.78)
    if detail == 0:
        for (pz, ph) in [(h * 0.72, h * 0.34), (h * 0.30, h * 0.40)]:
            pw = w - 0.30
            for (pdu, pdz, psu, psz) in [(-pw/2, 0, 0.05, ph), (pw/2, 0, 0.05, ph),
                                         (0, ph/2, pw, 0.05), (0, -ph/2, pw, 0.05)]:
                wbox(b, side, W, D, u_c + pdu, 0.09, z_bot + pz + pdz,
                     psu, 0.025, psz, "DoorPaint",
                     tint=tuple(min(1.0, t * 1.09) for t in tint), ao=0.96)
    hx, hy, hz = side_point(side, W, D, u_c + w / 2 - 0.14, 0.13, z_bot + 1.02)
    ellipsoid(b, hx, hy, hz, 0.045, 0.045, 0.045, "Metal",
              tint=(0.9, 0.75, 0.42), seg=8, rings=6)
    wbox(b, side, W, D, u_c, 0.10, z_bot - 0.03, w + 0.16, 0.34, 0.07,
         "Stone", tint=(0.9, 0.88, 0.85), ao=0.9)

def side_annex(b, sx, W, y0, y1, height, wall_mat, wall_tint, roof_kind,
               roof_tint, detail=0, door_tint=(0.40, 0.32, 0.24),
               depth=2.3, seed=3):
    """Lean-to annex against a gable side wall. The asymmetric mass is
    the cheapest honest silhouette break between variant houses: one
    placement has a store or workshop wing, the next does not."""
    x_in = sx * W / 2
    x_out = sx * (W / 2 + depth)
    cx = (x_in + x_out) / 2
    cy = (y0 + y1) / 2
    dy = y1 - y0
    # plinth and walls: outer wall, front and back end walls
    b.box(cx, cy, 0.25, depth + 0.24, dy + 0.24, 0.5, "Stone",
          tint=(0.86, 0.84, 0.80), ao=0.94, ao_bottom=0.55)
    b.box(x_out - sx * 0.13, cy, height / 2 + 0.25, 0.26, dy, height,
          wall_mat, tint=wall_tint, ao=0.96, ao_bottom=0.72)
    for ey in (y0 + 0.13, y1 - 0.13):
        b.box(cx, ey, height / 2 + 0.25, depth, 0.26, height,
              wall_mat, tint=tuple(t * 0.97 for t in wall_tint),
              ao=0.96, ao_bottom=0.72)
    # sloped roof slab falling away from the main wall, with fascia
    roof_mat = "RoofTile" if roof_kind == 'tile' else "Metal"
    b.box(cx + sx * 0.12, cy, height + 0.52, depth + 0.85, dy + 0.55, 0.13,
          roof_mat, tint=roof_tint, ao=0.98, rot=(0, sx * 0.30, 0))
    b.box(x_out + sx * 0.42, cy, height + 0.16, 0.06, dy + 0.55, 0.20,
          "Timber", tint=(0.40, 0.32, 0.25), ao=0.9)
    b.cyl(x_out + sx * 0.50, cy, height + 0.02, 0.06, dy + 0.45, "Metal",
          axis='y', seg=8, tint=(0.34, 0.36, 0.38))
    # door on the outer wall, window on the front end wall
    fake_W = 2 * (W / 2 + depth)
    side = 'right' if sx > 0 else 'left'
    surface_door(b, side, fake_W, dy, cy - dy * 0.18, 0.5, 0.95, 2.05,
                 door_tint, detail=detail)
    fake_D = -2 * y0
    surface_window(b, 'front', 10.0, fake_D, cx, 1.35, 0.85, 1.05,
                   detail=detail, backing='curtain', cols=2, rows=2)
    weathering(b, side, fake_W, dy, cy, height + 0.18, dy * 0.92, 1.0,
               tint=(1.0, 1.0, 0.96), seed=seed * 3.3)
    contact_decal(b, cx + sx * 0.4, cy, depth + 2.6, dy + 2.2, z=0.014)
    return x_out

def bollard(b, x, y, tint=(0.30, 0.34, 0.36)):
    b.cyl(x, y, 0.42, 0.11, 0.84, "Metal", axis='z', seg=10, tint=tint, ao=0.92)
    b.cyl(x, y, 0.88, 0.115, 0.09, "Metal", axis='z', seg=10, tint=tint, r_top=0.07)
    b.cyl(x, y, 0.68, 0.115, 0.13, "Paint", axis='z', seg=10, tint=(0.92, 0.75, 0.25))
    b.cyl(x, y, 0.035, 0.17, 0.07, "Concrete", axis='z', seg=10, tint=(0.9, 0.9, 0.88))

def power_pole(b, x, y, h=7.8, rot=0.0, transformer=False):
    b.cyl(x, y, h / 2, 0.17, h, "Timber", axis='z', seg=12,
          tint=(0.38, 0.31, 0.25), ao=0.92, r_top=0.12, uv_swap=True)
    c, s = math.cos(rot), math.sin(rot)
    # crossarm along local X
    b.box(x, y, h - 0.55, 2.3, 0.12, 0.16, "Timber", tint=(0.42, 0.34, 0.27),
          rot=(0, 0, rot))
    b.box(x, y, h - 1.35, 1.7, 0.11, 0.14, "Timber", tint=(0.42, 0.34, 0.27),
          rot=(0, 0, rot))
    for dx in (-1.0, -0.35, 0.35, 1.0):
        px, py = x + dx * c, y + dx * s
        b.cyl(px, py, h - 0.38, 0.05, 0.20, "Paint", axis='z', seg=8,
              tint=(0.75, 0.82, 0.85), r_top=0.035)
        b.cyl(px, py, h - 0.30, 0.065, 0.05, "Paint", axis='z', seg=8,
              tint=(0.7, 0.78, 0.82))
    for dx in (-0.65, 0.65):
        px, py = x + dx * c, y + dx * s
        b.box(px, py, h - 0.95, 0.06, 0.06, 1.05, "Metal", tint=(0.35, 0.36, 0.38),
              rot=(0, (0.7 if dx > 0 else -0.7), rot))
    if transformer:
        tx, ty = x + 0.55 * c - 0.0 * s, y + 0.55 * s
        b.cyl(tx, ty, h - 2.15, 0.34, 1.05, "Metal", axis='z', seg=16,
              tint=(0.45, 0.52, 0.54), ao=0.92)
        b.cyl(tx, ty, h - 1.60, 0.36, 0.08, "Metal", axis='z', seg=16,
              tint=(0.38, 0.45, 0.47))
        for dx in (-0.16, 0, 0.16):
            px, py = tx + dx * c, ty + dx * s
            b.cyl(px, py, h - 1.42, 0.035, 0.28, "Paint", axis='z', seg=8,
                  tint=(0.6, 0.35, 0.28), r_top=0.02)
    # climbing pegs + base stones
    for i in range(6):
        b.box(x + 0.16, y, 1.2 + i * 0.55, 0.22, 0.04, 0.04, "Metal",
              tint=(0.35, 0.36, 0.38))
    b.tapered_box(x, y, 0.09, 0.85, 0.85, 0.18, 0.12, "Concrete",
                  tint=(0.88, 0.88, 0.85), ao=0.85)

def signpost(b, x, y, detail=0, boards_text=("HARBOR", "COFFEE")):
    b.box(x, y, 1.35, 0.13, 0.13, 2.7, "Timber", tint=(0.44, 0.36, 0.28),
          ao=0.92, ao_bottom=0.60, uv_swap=True)
    b.tapered_box(x, y, 2.78, 0.22, 0.22, 0.14, 0.08, "Timber", tint=(0.45, 0.36, 0.28))
    # two direction boards, slight angles, original place names
    boards = [(2.42, 0.38, boards_text[0]), (1.98, -0.48, boards_text[1])]
    for z, ang, text in boards:
        # board along direction ang from post
        cx = x + math.cos(ang) * 0.62; cy = y + math.sin(ang) * 0.62
        b.box(cx, cy, z, 1.45, 0.055, 0.34, "Timber", tint=(0.36, 0.30, 0.24),
              rot=(0, 0, ang))
        # pointed end
        ex = x + math.cos(ang) * 1.33; ey = y + math.sin(ang) * 1.33
        px_, py_ = -math.sin(ang), math.cos(ang)
        tri = [(ex - px_ * 0.17, ey - py_ * 0.17, z - 0.17),
               (ex + px_ * 0.17, ey + py_ * 0.17, z - 0.17),
               (x + math.cos(ang) * 1.58, y + math.sin(ang) * 1.58, z)]
        b._face(tri, "Timber", [(0, 0), (0.3, 0), (0.15, 0.3)], [(0.36, 0.30, 0.24)] * 3)
        tri2 = [(ex + px_ * 0.17, ey + py_ * 0.17, z + 0.17),
                (ex - px_ * 0.17, ey - py_ * 0.17, z + 0.17),
                (x + math.cos(ang) * 1.58, y + math.sin(ang) * 1.58, z)]
        b._face(tri2, "Timber", [(0, 0), (0.3, 0), (0.15, 0.3)], [(0.36, 0.30, 0.24)] * 3)
        if detail == 0:
            # letters facing -Y-ish side of board: approximate with front facing
            # text offset perpendicular; readable from front-left approach
            tx = cx + math.sin(ang) * 0.045; ty = cy - math.cos(ang) * 0.045
            sign_text(b, text, (tx, ty, z), 1.05, facing='front',
                      tint=(0.94, 0.91, 0.84), yaw=ang)
    b.tapered_box(x, y, 0.10, 0.7, 0.7, 0.2, 0.14, "Stone", tint=(0.9, 0.88, 0.84), ao=0.85)

def steps(b, x, y, z_top, w, n=3, run=0.34, mat="Stone", tint=(0.92, 0.9, 0.86),
          direction=-1):
    """Steps descending toward direction in Y from edge y."""
    for i in range(n):
        h = z_top * (n - i) / n
        cy = y + direction * (i + 0.5) * run
        b.box(x, cy, h / 2, w, run + 0.04, h, mat, tint=tint,
              ao=0.92, ao_bottom=0.7)

def contact_decal(b, cx, cy, sx, sy, z=0.016, rot=0.0):
    """Alpha contact shadow quad, UV 0..1 across the soft blob texture."""
    c, sn = math.cos(rot), math.sin(rot)
    pts = []
    for dx, dy in ((-sx/2, -sy/2), (sx/2, -sy/2), (sx/2, sy/2), (-sx/2, sy/2)):
        pts.append((cx + dx * c - dy * sn, cy + dx * sn + dy * c, z))
    b._face(pts, "GroundDecal", [(0, 0), (1, 0), (1, 1), (0, 1)],
            [(1, 1, 1)] * 4)

def vine(b, x, y, z0, z1, detail=0, lean=0.0):
    """Climbing vine flattened against a front wall at y, stems plus
    muted leaf masses, denser low where it is rooted."""
    rng = random.Random(int(x * 41 + z1 * 13))
    n = 14 if detail == 0 else 5
    for i in range(n):
        t = i / max(1, n - 1)
        z = z0 + (z1 - z0) * t + rng.uniform(-0.10, 0.10)
        r = 0.46 * (1.0 - 0.40 * t) * rng.uniform(0.75, 1.25)
        ellipsoid(b, x + lean * t + rng.uniform(-0.36, 0.36), y, z,
                  r * 1.30, 0.12, r * 0.72, "Foliage",
                  tint=(rng.uniform(0.48, 0.68), rng.uniform(0.64, 0.86),
                        rng.uniform(0.44, 0.60)),
                  seg=9 if detail == 0 else 6, rings=6 if detail == 0 else 4,
                  jitter=0.44, seed=rng.uniform(0, 6.28))
    if detail == 0:
        for dx in (-0.18, 0.05, 0.24):
            b.cyl(x + dx, y + 0.05, (z0 + z1) / 2, 0.022, z1 - z0, "Timber",
                  axis='z', seg=6, tint=(0.36, 0.30, 0.22),
                  rot=(0, lean * 0.18, 0))

def plinth(b, W, D, h, mat="Stone", tint=(0.95, 0.93, 0.9), over=0.16):
    # packed dirt contact strip grounding the building, broken edge so it
    # never reads as a placed slab: main strip plus rotated satellite
    # patches and scattered stones along the front and sides
    contact_decal(b, 0, 0, W + 3.1, D + 3.1, z=0.016)
    b.box(0, 0, 0.022, W + 0.95, D + 0.95, 0.045, "Concrete",
          tint=(0.40, 0.36, 0.30), ao=0.90, ao_bottom=0.68)
    rng = random.Random(int(W * 31 + D * 17))
    for i in range(7):
        side = i % 4
        t = rng.uniform(-0.42, 0.42)
        if side == 0: px, py = t * W, -D / 2 - rng.uniform(0.42, 0.72)
        elif side == 1: px, py = t * W, D / 2 + rng.uniform(0.42, 0.72)
        elif side == 2: px, py = -W / 2 - rng.uniform(0.42, 0.72), t * D
        else: px, py = W / 2 + rng.uniform(0.42, 0.72), t * D
        b.box(px, py, 0.010, rng.uniform(0.9, 1.8), rng.uniform(0.45, 0.80), 0.02,
              "Concrete", tint=(0.62, 0.57, 0.49), ao=0.9,
              rot=(0, 0, rng.uniform(-0.5, 0.5)))
    for i in range(14):
        side = i % 4
        t = rng.uniform(-0.48, 0.48)
        if side == 0: px, py = t * W, -D / 2 - rng.uniform(0.3, 0.85)
        elif side == 1: px, py = t * W, D / 2 + rng.uniform(0.3, 0.85)
        elif side == 2: px, py = -W / 2 - rng.uniform(0.3, 0.85), t * D
        else: px, py = W / 2 + rng.uniform(0.3, 0.85), t * D
        r = rng.uniform(0.05, 0.13)
        ellipsoid(b, px, py, 0.02, r, r * 0.82, r * 0.42, "Stone",
                  tint=(0.78, 0.76, 0.72), seg=8, rings=5,
                  jitter=0.18, seed=rng.uniform(0, 6.28))
    b.box(0, 0, h / 2, W + over * 2, D + over * 2, h, mat, tint=tint,
          ao=0.95, ao_bottom=0.50)
    # moss and damp line hugging the foundation base on all four sides
    for (mx, my, msx, msy) in [(0, -D / 2 - over - 0.012, W + over * 2, 0.035),
                               (0, D / 2 + over + 0.012, W + over * 2, 0.035),
                               (-W / 2 - over - 0.012, 0, 0.035, D + over * 2),
                               (W / 2 + over + 0.012, 0, 0.035, D + over * 2)]:
        b.box(mx, my, 0.09, msx, msy, 0.18, "Foliage",
              tint=(0.54, 0.66, 0.50), ao=0.72, ao_bottom=0.45)
    b.tapered_box(0, 0, h + 0.035, W + over * 2 + 0.1, D + over * 2 + 0.1, 0.09,
                  0.07, mat, tint=tuple(min(1, t * 1.04) for t in tint), ao=0.97)
    # interior floor + ceiling closure
    b.box(0, 0, h - 0.02, W - 0.05, D - 0.05, 0.08, "Timber", tint=(0.4, 0.33, 0.27))

def corner_posts(b, W, D, z0, z1, size=0.24, tint=(0.42, 0.32, 0.24), mat="Timber"):
    for sx in (-1, 1):
        for sy in (-1, 1):
            b.box(sx * (W / 2 - size / 2 + 0.035), sy * (D / 2 - size / 2 + 0.035),
                  (z0 + z1) / 2, size, size, z1 - z0, mat, tint=tint,
                  ao=0.95, ao_bottom=0.66, uv_swap=True)

def stone_quoins(b, W, D, z0, z1, detail=0):
    """Alternating long and short dressed stone corner blocks, proud
    of the plaster by 0.03 m. Masonry cue that breaks the clean box
    corner read; LOD1 keeps the corner post only."""
    if detail:
        return
    z = z0
    i = 0
    while z < z1 - 0.18:
        zh = min(0.34, z1 - z)
        long_x = i % 2 == 0
        for sx in (-1, 1):
            for sy in (-1, 1):
                lx = 0.52 if long_x else 0.34
                ly = 0.34 if long_x else 0.52
                b.box(sx * (W / 2 - lx / 2 + 0.03),
                      sy * (D / 2 - ly / 2 + 0.03), z + zh / 2,
                      lx, ly, zh - 0.025, "Stone",
                      tint=(0.92, 0.90, 0.86) if i % 2 else (0.84, 0.82, 0.78),
                      ao=0.94, ao_bottom=0.80)
        z += zh
        i += 1

def beam_band(b, W, D, z, h=0.22, tint=(0.42, 0.32, 0.24), proud=0.045, mat="Timber", detail=0):
    def seg_tint(i):
        f = 0.88 + 0.18 * (((i * 53 + int(z * 10)) % 9) / 8.0)
        return tuple(min(1.0, t * f) for t in tint)
    n = max(3, int(W / 1.6)) if detail == 0 else 1
    for i in range(n):
        cx = -W / 2 + (i + 0.5) * W / n
        b.box(cx, -D / 2 - proud / 2, z, W / n + 0.01, proud + 0.06, h, mat,
              tint=seg_tint(i), ao=0.92)
        b.box(cx, D / 2 + proud / 2, z, W / n + 0.01, proud + 0.06, h, mat,
              tint=seg_tint(i + 4), ao=0.92)
    m = max(3, int(D / 1.6)) if detail == 0 else 1
    for i in range(m):
        cy = -D / 2 + (i + 0.5) * D / m
        b.box(-W / 2 - proud / 2, cy, z, proud + 0.06, D / m + 0.01, h, mat,
              tint=seg_tint(i + 8), ao=0.92)
        b.box(W / 2 + proud / 2, cy, z, proud + 0.06, D / m + 0.01, h, mat,
              tint=seg_tint(i + 12), ao=0.92)

# ---------------------------------------------------------------- warehouse
def roller_door(b, side, W, D, u_c, z_bot, w, h, detail=0, tint=(0.54, 0.59, 0.60)):
    # guide rails + header drum housing
    for sgn in (-1, 1):
        wbox(b, side, W, D, u_c + sgn * (w / 2 + 0.07), 0.06, z_bot + h / 2,
             0.16, 0.22, h + 0.15, "Metal", tint=(0.32, 0.38, 0.40), ao=0.9)
    wbox(b, side, W, D, u_c, 0.10, z_bot + h + 0.22, w + 0.42, 0.34, 0.44,
         "Metal", tint=(0.36, 0.43, 0.45), ao=0.88)
    # slats with rolled rib
    slat_h = 0.27 if detail == 0 else 0.63
    n = int(h / slat_h)
    for i in range(n):
        z = z_bot + (i + 0.5) * h / n
        shade = 0.94 + 0.10 * ((i * 37) % 5) / 4
        wbox(b, side, W, D, u_c, -0.10, z, w, 0.07, h / n - 0.018, "Metal",
             tint=tuple(t * shade for t in tint), ao=0.95,
             ao_bottom=0.72 if i == 0 else 0.88)
        if detail == 0:
            wbox(b, side, W, D, u_c, -0.055, z - h / n / 2 + 0.035, w, 0.035, 0.045,
                 "Metal", tint=tuple(t * 1.14 for t in tint), ao=0.95)
    # window row in one slat band
    if detail == 0:
        wz = z_bot + h * 0.68
        for i in range(4):
            du = -w / 2 + (i + 0.5) * w / 4
            wbox(b, side, W, D, u_c + du, -0.045, wz, w / 4 - 0.34, 0.03, 0.20,
                 "Glass", tint=(0.65, 0.75, 0.85), ao=1.0)
            wbox(b, side, W, D, u_c + du, -0.06, wz, w / 4 - 0.26, 0.02, 0.27,
                 "Metal", tint=(0.3, 0.35, 0.37), ao=0.9)
    # bottom bar, handle, lock
    wbox(b, side, W, D, u_c, -0.06, z_bot + 0.09, w, 0.12, 0.18, "Metal",
         tint=(0.34, 0.39, 0.41), ao=0.9)
    wbox(b, side, W, D, u_c, 0.03, z_bot + 0.32, 0.34, 0.05, 0.06, "Metal",
         tint=(0.25, 0.27, 0.29))
    # dock bumpers
    for sgn in (-1, 1):
        wbox(b, side, W, D, u_c + sgn * (w / 2 - 0.35), 0.16, z_bot - 0.42,
             0.42, 0.18, 0.55, "Metal", tint=(0.13, 0.13, 0.14), ao=0.85)

def build_warehouse(detail=0, variant=0):
    # variant 0 Karang Harbor teal, 1 North Dock warm grey brown with
    # side store annex, different bay numbers and roundel letter
    b = Builder(detail)
    W, D = 18.0, 10.0
    wall_top = 5.6
    plinth(b, W, D, 0.55, mat="Concrete", tint=(0.86, 0.86, 0.84), over=0.22)
    tint = ((0.63, 0.79, 0.75), (0.81, 0.71, 0.63))[variant]
    roof_tint = ((0.62, 0.72, 0.72), (0.70, 0.66, 0.62))[variant]
    doors = [-5.7, 0.0, 5.7]
    front_open = [(u - 1.7, u + 1.7, 1.15, 4.30) for u in doors]
    front_open.append((7.95 - 0.52, 7.95 + 0.52, 1.15, 3.30))  # personnel
    cler = [-7.6, -4.55, -1.5, 1.5, 4.55, 7.6]
    front_open += [(u - 0.75, u + 0.75, 4.72, 5.38) for u in cler]
    wall(b, 'front', W, D, W, 0.55, wall_top, 0.30, front_open, "MetalRoof",
         tint=tint, corrugated=True, detail=detail,
         shade_top=4.35, shade_factor=0.84)
    back_open = [(-1.7, 1.7, 1.15, 4.30), (-6.2, -5.1, 1.15, 3.3)]
    back_open += [(u - 0.75, u + 0.75, 4.72, 5.38) for u in cler]
    back_open += [(u - 0.7, u + 0.7, 2.5, 3.9) for u in (-7.6, 4.2, 7.4)]
    wall(b, 'back', W, D, W, 0.55, wall_top, 0.30, back_open, "MetalRoof",
         tint=tuple(t * 0.94 for t in tint), corrugated=True, detail=detail)
    for side in ('left', 'right'):
        side_open = [(u - 0.72, u + 0.72, 2.55, 4.05) for u in (-2.6, 2.6)]
        if side == 'right':
            side_open.append((-0.55, 0.55, 0.55, 2.75))
        wall(b, side, W, D, D, 0.55, wall_top, 0.30, side_open, "MetalRoof",
             tint=tuple(t * 0.97 for t in tint), corrugated=True, detail=detail)
        for u in (-2.6, 2.6):
            window_unit(b, side, W, D, u, 2.55, 1.44, 1.5, thick=0.30, detail=detail,
                        frame_tint=(0.34, 0.40, 0.42), cols=3, rows=3, backing='dark')
        louver_vent(b, side, W, D, 0, 6.55, 1.5, 1.0, detail=detail)
        # X brace flat bars on side wall
        sx = -W / 2 - 0.09 if side == 'left' else W / 2 + 0.09
        for sgn in (-1, 1):
            b.box(sx, 0, 2.15, 0.05, 5.6, 0.14, "Metal", tint=(0.34, 0.42, 0.42),
                  ao=0.9, rot=(sgn * 0.62, 0, 0))
    door_unit(b, 'right', W, D, 0, 0.55, 1.1, 2.2, thick=0.30, detail=detail,
              tint=(0.28, 0.40, 0.42), frame_tint=(0.38, 0.44, 0.46))
    b.box(W / 2 + 0.42, 0, 0.27, 0.85, 1.5, 0.55, "Concrete",
          tint=(0.85, 0.85, 0.83), ao=0.92, ao_bottom=0.62)
    b.box(W / 2 + 1.0, 0, 0.14, 0.4, 1.5, 0.28, "Concrete",
          tint=(0.85, 0.85, 0.83), ao=0.92, ao_bottom=0.62)
    # front units
    for u in doors:
        roller_door(b, 'front', W, D, u, 1.15, 3.4, 3.15, detail=detail)
    roller_door(b, 'back', W, D, 0, 1.15, 3.4, 3.15, detail=detail)
    door_unit(b, 'front', W, D, 7.95, 1.15, 1.04, 2.15, thick=0.30, detail=detail,
              tint=(0.26, 0.40, 0.42), frame_tint=(0.40, 0.46, 0.48), glass_top=True)
    door_unit(b, 'back', W, D, -5.65, 1.15, 1.1, 2.15, thick=0.30, detail=detail,
              tint=(0.26, 0.40, 0.42), frame_tint=(0.40, 0.46, 0.48))
    for u in cler:
        window_unit(b, 'front', W, D, u, 4.72, 1.5, 0.66, thick=0.30, detail=detail,
                    frame_tint=(0.34, 0.40, 0.42), cols=3, rows=1,
                    backing='warm' if u in ((-1.5, 4.55) if variant == 0
                                            else (-4.55, 1.5, 7.6))
                    else 'dark', sill=False)
        window_unit(b, 'back', W, D, u, 4.72, 1.5, 0.66, thick=0.30, detail=detail,
                    frame_tint=(0.34, 0.40, 0.42), cols=3, rows=1, backing='dark',
                    sill=False)
    for u in (-7.6, 4.2, 7.4):
        window_unit(b, 'back', W, D, u, 2.5, 1.4, 1.4, thick=0.30, detail=detail,
                    frame_tint=(0.34, 0.40, 0.42), cols=2, rows=2, backing='dark')
    # steel corner posts + girt beams
    corner_posts(b, W, D, 0.55, wall_top, size=0.26, tint=(0.28, 0.38, 0.38), mat="Metal")
    for gz in (2.28, 4.52):
        beam_band(b, W, D, gz, h=0.20, tint=(0.32, 0.42, 0.42), proud=0.07, mat="Metal", detail=detail)
    # gables + roof
    rise = 2.6
    for sx in (-1, 1):
        gable_end(b, sx, W, D, wall_top, rise, 0.30, "Metal",
                  tuple(t * 0.96 for t in tint), detail)
    gable_roof(b, W, D, wall_top, rise, 0.55, 0.60, 'metal', roof_tint,
               detail=detail, fascia_tint=(0.28, 0.36, 0.36), rafters=False)
    if variant == 1:
        # storage silo beside the east gable: vertical silhouette break
        # no other warehouse placement has
        sx_, sy_ = W / 2 + 2.35, 2.9
        for dx in (-0.78, 0.78):
            for dy in (-0.78, 0.78):
                b.box(sx_ + dx, sy_ + dy, 0.85, 0.14, 0.14, 1.7, "Metal",
                      tint=(0.34, 0.36, 0.38), ao=0.9, ao_bottom=0.65)
        b.cyl(sx_, sy_, 1.7 + 1.9, 1.12, 3.8, "Metal", axis='z', seg=18,
              tint=(0.62, 0.60, 0.56), ao=0.96)
        for rz in (2.6, 3.7, 4.8):
            b.cyl(sx_, sy_, rz, 1.16, 0.09, "Metal", axis='z', seg=18,
                  tint=(0.48, 0.46, 0.43), ao=0.92)
        b.cyl(sx_, sy_, 5.85, 1.18, 0.72, "Metal", axis='z', seg=18,
              tint=(0.50, 0.44, 0.40), r_top=0.18)
        b.cyl(sx_, sy_, 1.55, 0.55, 0.65, "Metal", axis='z', seg=14,
              tint=(0.52, 0.50, 0.47), r_top=1.05)
        b.cyl(sx_ - 1.25, sy_, 3.4, 0.09, 3.4, "Metal", axis='x', seg=8,
              tint=(0.40, 0.42, 0.44), rot=(0, 0.5, 0))
        contact_decal(b, sx_, sy_, 4.6, 4.6, z=0.014)
    # roof turbine vents
    for vx in ((-4.6, 4.6) if variant == 0 else (-6.2, 0.0, 6.2)):
        vy, vz = -1.35, wall_top + rise - 1.35 / (D / 2 + 0.6) * rise
        b.cyl(vx, vy, vz + 0.18, 0.30, 0.62, "Metal", axis='z', seg=10,
              tint=(0.55, 0.60, 0.61), ao=0.92)
        for i in range(10 if detail == 0 else 0):
            a = i / (10 if detail == 0 else 6) * math.tau
            b.box(vx + 0.34 * math.cos(a), vy + 0.34 * math.sin(a), vz + 0.62,
                  0.03, 0.16, 0.42, "Metal", tint=(0.62, 0.67, 0.68),
                  rot=(0, 0, a + 0.5))
        b.cyl(vx, vy, vz + 0.92, 0.40, 0.26, "Metal", axis='z', seg=10,
              tint=(0.5, 0.56, 0.57), r_top=0.06)
    # loading dock + canopy
    b.box(0, -6.05, 0.575, 17.4, 2.1, 1.15, "Concrete", tint=(0.85, 0.85, 0.83),
          ao=0.95, ao_bottom=0.6)
    b.box(0, -7.02, 1.16, 17.4, 0.16, 0.035, "Paint", tint=(0.88, 0.70, 0.22), ao=0.9)
    # dock face panel seams + wheel guides
    for gx in (range(-8, 9, 2) if detail == 0 else ()):
        b.box(gx, -7.115, 0.58, 0.035, 0.02, 1.1, "Concrete", tint=(0.45, 0.45, 0.44))
    # steps at east end of dock, ramp at west end
    for i in range(4):
        h = 1.15 * (4 - i) / 4
        b.box(8.95 + i * 0.34, -6.05, h / 2, 0.36, 1.5, h, "Concrete",
              tint=(0.85, 0.85, 0.83), ao=0.92, ao_bottom=0.66)
    # ramp wedge west
    b.prism_xz([(-12.3, 0.02), (-8.7, 1.15), (-8.7, 0.02)], -6.8, -5.3,
               "Concrete", tint=(0.83, 0.83, 0.81), ao=0.92)
    lean_to_roof(b, -8.95, 8.95, -4.95, 4.78, -7.25, 4.34, 'metal',
                 tuple(t * 0.96 for t in roof_tint), detail=detail,
                 fascia_tint=(0.26, 0.35, 0.35))
    for px in (-8.4, -4.2, 0.0, 4.2, 8.4):
        b.box(px, -6.95, (1.15 + 4.30) / 2, 0.16, 0.16, 4.30 - 1.15, "Metal",
              tint=(0.32, 0.40, 0.40), ao=0.92, ao_bottom=0.75)
        b.box(px, -6.95, 1.20, 0.34, 0.34, 0.06, "Metal", tint=(0.28, 0.34, 0.34))
        b.box(px, -6.55, 4.02, 0.07, 1.15, 0.07, "Metal", tint=(0.32, 0.40, 0.40),
              rot=(0.72, 0, 0))
    # sign under canopy + painted bay number
    sign_board(b, (0, -7.30, 3.82), 6.8, 0.82,
               text="KARANG HARBOR" if variant == 0 else "NORTH DOCK",
               facing='front', detail=detail,
               board_tint=((0.12, 0.20, 0.21), (0.26, 0.18, 0.13))[variant],
               text_tint=(0.93, 0.90, 0.82))
    for dz in (-0.46, 0.46):  # ochre trim lines framing the sign
        b.box(0, -7.36, 3.82 + dz, 6.95, 0.04, 0.07, "Paint",
              tint=(0.85, 0.62, 0.24), ao=0.95)
    for sx in (-2.6, 2.6):
        b.box(sx, -7.28, 4.22, 0.05, 0.05, 0.28, "Metal", tint=(0.3, 0.32, 0.34))
    if detail == 0:
        bay_nums = ("1", "2", "3") if variant == 0 else ("4", "5", "6")
        for num, bx in zip(bay_nums, (-8.55, -2.85, 2.85)):
            sign_text(b, num, (bx, -5.10, 3.35), 0.85, facing='front',
                      tint=(0.90, 0.87, 0.80), depth=0.015)
        # painted roundel on the east gable, readable down the street
        b.cyl(W / 2 + 0.06, 0, 6.55, 0.78, 0.07, "Paint", axis='x', seg=24,
              tint=(0.84, 0.80, 0.72), ao=0.95)
        b.cyl(W / 2 + 0.10, 0, 6.55, 0.66, 0.05, "Metal", axis='x', seg=24,
              tint=((0.16, 0.30, 0.31), (0.34, 0.22, 0.16))[variant], ao=0.95)
        sign_text(b, "K" if variant == 0 else "N",
                  (W / 2 + 0.16, 0, 6.55), 0.62, facing='right',
                  tint=(0.92, 0.88, 0.80), depth=0.02)
        if variant == 1:
            # faded painted wall sign on the west gable
            sign_text(b, "NORTH", (-W / 2 - 0.06, 0, 6.35), 3.4,
                      facing='left', tint=(0.78, 0.74, 0.66), depth=0.015)
        # oil stains and tyre scuffs on the apron
        rng = random.Random(53)
        for i in range(7):
            sx = rng.uniform(-8.5, 8.5); sy = rng.uniform(-10.3, -7.6)
            r = rng.uniform(0.35, 0.85)
            ellipsoid(b, sx, sy, 0.122, r, r * rng.uniform(0.5, 0.8), 0.007,
                      "Concrete", tint=(0.58, 0.57, 0.54), seg=16, rings=4,
                      jitter=0.30, seed=rng.uniform(0, 6.28))
    # apron slab with joints + painted line
    b.box(0, -8.95, 0.06, 20.4, 3.7, 0.12, "Concrete", tint=(0.88, 0.88, 0.86),
          ao=0.96, ao_bottom=0.8)
    for gx in (range(-9, 10, 3) if detail == 0 else ()):
        b.box(gx, -8.95, 0.125, 0.04, 3.7, 0.012, "Concrete", tint=(0.42, 0.42, 0.41))
    b.box(0, -8.95, 0.125, 20.4, 0.04, 0.012, "Concrete", tint=(0.42, 0.42, 0.41))
    b.box(0, -10.45, 0.128, 19.6, 0.14, 0.014, "Paint", tint=(0.9, 0.88, 0.82), ao=0.92)
    # back apron strip
    b.box(0, 6.1, 0.06, 19.0, 2.2, 0.12, "Concrete", tint=(0.85, 0.85, 0.83), ao=0.94)
    # dock props: crates west, barrels east, pallet + sacks center-west
    crate(b, -7.6, -6.15, 1.15, 0.95, rot=0.06, detail=detail)
    crate(b, -6.55, -6.25, 1.15, 0.8, rot=-0.12, detail=detail)
    if detail == 0:
        crate(b, -7.35, -6.2, 2.10, 0.72, rot=0.28, detail=detail)
    pallet(b, -3.4, -6.15, 1.15, rot=0.05, detail=detail)
    sack(b, -3.65, -6.2, 1.30, detail=detail); sack(b, -3.1, -6.05, 1.30, tint=(0.92, 0.88, 0.8), detail=detail)
    sack(b, -3.38, -6.12, 1.78, scale=0.92, detail=detail)
    barrel_spots = [(6.9, -6.35), (7.6, -6.1), (7.25, -5.65), (8.15, -6.45)]
    for i, (bx, by) in enumerate(barrel_spots if detail == 0 else barrel_spots[:2]):
        barrel(b, bx, by, 1.15, tint=[(0.40, 0.52, 0.55), (0.58, 0.37, 0.26),
                                      (0.37, 0.46, 0.39), (0.48, 0.50, 0.52)][i],
               detail=detail)
    for bx in (-8.6, -2.85, 2.85, 8.6):
        bollard(b, bx, -7.75)
    # rubber dock bumpers and worn painted bay lines on the apron
    for bx in doors:
        for dx in (-1.15, 1.15):
            b.box(bx + dx, -7.16, 0.72, 0.52, 0.14, 0.58, "Metal",
                  tint=(0.15, 0.15, 0.16), ao=0.9, ao_bottom=0.62)
        if detail == 0:
            for seg_i in range(3):
                b.box(bx - 1.55 + seg_i * 0.02, -8.15 - seg_i * 0.72, 0.128,
                      0.13, 0.55, 0.012, "Paint", tint=(0.80, 0.66, 0.30),
                      ao=0.82)
                b.box(bx + 1.55 - seg_i * 0.02, -8.15 - seg_i * 0.72, 0.128,
                      0.13, 0.55, 0.012, "Paint", tint=(0.80, 0.66, 0.30),
                      ao=0.82)
    # wall lamps under canopy + conduit + electrical cabinet
    for lx in (-2.85, 2.85):
        lantern(b, 'front', W, D, lx, 3.95, detail)
    b.cyl(8.62, -5.16, 2.6, 0.035, 4.4, "Metal", axis='z', seg=8, tint=(0.4, 0.42, 0.44))
    b.box(8.62, -5.28, 1.85, 0.55, 0.28, 0.95, "Metal", tint=(0.48, 0.55, 0.54), ao=0.92)
    b.box(8.62, -5.44, 2.05, 0.4, 0.03, 0.3, "Paint", tint=(0.88, 0.72, 0.25))
    # rust weeps under the canopy line and girt beams, splash at dock
    eave_weathering(b, 'front', W, D, W, 4.62, tint=(1.25, 0.92, 0.72),
                    seed=700 + variant * 31, h=1.5)
    eave_weathering(b, 'back', W, D, W, wall_top - 0.06,
                    tint=(1.18, 0.95, 0.80), seed=730 + variant * 31, h=1.4)
    for side in ('left', 'right'):
        eave_weathering(b, side, W, D, D, wall_top - 0.06,
                        tint=(1.18, 0.95, 0.80), seed=760 + variant * 31,
                        h=1.4)
        foundation_weathering(b, side, W, D, D, z_top=1.1,
                              tint=(1.05, 0.95, 0.85), seed=790)
    foundation_weathering(b, 'back', W, D, W, z_top=1.1,
                          tint=(1.05, 0.95, 0.85), seed=820)
    return b

# ---------------------------------------------------------------- village
def build_village(detail=0, variant=0):
    # variant 0 base house, 1 bakery with annex and dormer, 2 siding
    # upper floor house with hedge and laundry yard. Same footprint and
    # placement contract, different silhouette, palette and yard.
    b = Builder(detail)
    W, D = 8.6, 6.8
    wall_top = 5.9
    plinth(b, W, D, 0.6, mat="Stone",
           tint=((0.88, 0.86, 0.82), (0.84, 0.83, 0.79),
                 (0.80, 0.78, 0.74))[variant])
    tint = ((0.87, 0.82, 0.74), (0.83, 0.83, 0.72),
            (0.81, 0.75, 0.67))[variant]
    shutter_tint = ((0.27, 0.36, 0.30), (0.21, 0.30, 0.25),
                    (0.34, 0.27, 0.20))[variant]
    roof_kind = ('tile', 'metal', 'tile')[variant]
    roof_tint = ((0.90, 0.68, 0.57), (0.62, 0.70, 0.66),
                 (0.72, 0.60, 0.54))[variant]
    front_open = [(-2.2 - 0.55, -2.2 + 0.55, 0.6, 2.85),
                  (0.7 - 0.55, 0.7 + 0.55, 1.35, 2.95),
                  (3.0 - 0.55, 3.0 + 0.55, 1.35, 2.95)]
    front_open += [(u - 0.52, u + 0.52, 3.95, 5.5) for u in (-2.9, 0.0, 2.9)]
    if variant == 2:
        lower_open = [o for o in front_open if o[3] < 3.6]
        upper_open = [o for o in front_open if o[2] > 3.6]
        wall(b, 'front', W, D, W, 0.6, 3.42, 0.3, lower_open, "Plaster",
             tint=tint, detail=detail, shade_top=3.55, shade_factor=0.86,
             shade_u=(-3.7, -0.7), ao_top_band=False)
        wall(b, 'front', W, D, W, 3.42, wall_top, 0.3, upper_open, "Timber",
             tint=(0.93, 0.81, 0.67), siding=True, detail=detail)
    else:
        wall(b, 'front', W, D, W, 0.6, wall_top, 0.3, front_open, "Plaster",
             tint=tint, detail=detail, shade_top=3.55, shade_factor=0.86,
             shade_u=(-3.7, -0.7))
    back_open = [(1.8 - 0.5, 1.8 + 0.5, 0.6, 2.8),
                 (-2.4 - 0.55, -2.4 + 0.55, 1.35, 2.95),
                 (-0.2 - 0.55, -0.2 + 0.55, 1.35, 2.95)]
    back_open += [(u - 0.52, u + 0.52, 3.95, 5.5) for u in (-2.6, 0.4, 3.0)]
    wall(b, 'back', W, D, W, 0.6, wall_top, 0.3, back_open, "Plaster",
         tint=tuple(t * 0.97 for t in tint), detail=detail)
    for side in ('left', 'right'):
        side_open = [(-1.6 - 0.5, -1.6 + 0.5, 1.4, 2.9), (1.7 - 0.5, 1.7 + 0.5, 1.4, 2.9),
                     (0.0 - 0.5, 0.0 + 0.5, 4.0, 5.45)]
        wall(b, side, W, D, D, 0.6, wall_top, 0.3, side_open, "Plaster",
             tint=tuple(t * 0.98 for t in tint), detail=detail)
        for (u, zb, hh) in [(-1.6, 1.4, 1.5), (1.7, 1.4, 1.5), (0.0, 4.0, 1.45)]:
            if (variant == 1 and side == 'right' and u == -1.6) or \
                    (variant == 2 and side == 'left' and u == 1.7):
                # annex covers this bay; fill the opening flush
                wbox(b, side, W, D, u, -0.15, zb + hh / 2, 1.0, 0.3, hh,
                     "Plaster", tint=tint, ao=0.9, ao_bottom=0.7)
                continue
            window_unit(b, side, W, D, u, zb, 1.0, hh, thick=0.3, detail=detail,
                        cols=2, rows=3, backing='warm' if zb > 3 else 'curtain',
                        shutters=(side == 'right'), shutter_tint=shutter_tint,
                        shutter_state=('closed' if (variant == 1 and side == 'right'
                                                    and zb > 3) else None),
                        lintel=(0.52, 0.44, 0.36))
    door_tint = ((0.22, 0.41, 0.43), (0.52, 0.30, 0.22),
                 (0.20, 0.36, 0.34))[variant]
    door_unit(b, 'front', W, D, -2.2, 0.6, 1.1, 2.25, thick=0.3, detail=detail,
              tint=door_tint, glass_top=True)
    door_unit(b, 'back', W, D, 1.8, 0.6, 1.0, 2.2, thick=0.3, detail=detail,
              tint=(0.47, 0.31, 0.24))
    front_states = {
        0: {(2.9, 3.95): 'closed', (0.0, 3.95): 'one'},
        1: {(-2.9, 3.95): 'closed', (2.9, 3.95): 'one'},
        2: {(0.0, 3.95): 'closed', (3.0, 1.35): 'one'},
    }[variant]
    for (u, zb, hh, warm, flower) in [(0.7, 1.35, 1.6, False, True),
                                      (3.0, 1.35, 1.6, True, True),
                                      (-2.9, 3.95, 1.55, False, False),
                                      (0.0, 3.95, 1.55, True, True),
                                      (2.9, 3.95, 1.55, False, False)]:
        window_unit(b, 'front', W, D, u, zb, 1.04, hh,
                    thick=0.3, detail=detail, cols=2, rows=3,
                    backing='warm' if warm else 'curtain', shutters=True,
                    shutter_tint=shutter_tint,
                    shutter_state=front_states.get((u, zb)),
                    lintel=(0.52, 0.44, 0.36),
                    flower=flower and variant != 1,
                    awning=((0.62, 0.36, 0.28) if (variant == 1 and zb < 3)
                            else (0.40, 0.48, 0.44) if (variant == 2 and zb < 3
                                                        and u > 2)
                            else None),
                    awning_striped=(variant == 1),
                    curtain_cover=(1.0 if (variant == 2 and zb > 3) else None),
                    glass_tint=((0.62, 0.72, 0.80) if variant == 1 else None))
    for (u, zb) in [(-2.4, 1.35), (-0.2, 1.35), (-2.6, 3.95), (0.4, 3.95), (3.0, 3.95)]:
        window_unit(b, 'back', W, D, u, zb, 1.04, 1.55, thick=0.3, detail=detail,
                    cols=2, rows=3, backing='curtain', lintel=(0.52, 0.44, 0.36))
    # half-timber frame: corners, floor band, studs, braces
    timber = (0.60, 0.51, 0.43)
    corner_posts(b, W, D, 0.6, wall_top, size=0.24, tint=timber)
    beam_band(b, W, D, 3.42, h=0.24, tint=timber, detail=detail)
    beam_band(b, W, D, 5.78, h=0.22, tint=timber, detail=detail)
    for u in (-3.85, -1.45, 1.85, 3.85):
        wbox(b, 'front', W, D, u, 0.03, 4.65, 0.16, 0.07, 2.2, "Timber", tint=timber, ao=0.94)
        wbox(b, 'front', W, D, u, 0.03, 2.0, 0.16, 0.07, 2.55, "Timber", tint=timber, ao=0.94)
    # gables with attic windows + roof
    rise = 2.9
    for sx in (-1, 1):
        gable_end(b, sx, W, D, wall_top, rise, 0.3, "Plaster", tint, detail)
        surface_window(b, 'right' if sx > 0 else 'left', W, D, 0, 6.35, 0.85, 1.05,
                       detail=detail, backing='warm', cols=2, rows=2)
        # gable timber king post + struts
        gx = sx * (W / 2 + 0.03)
        b.box(gx, 0, 6.9, 0.07, 0.16, 1.9, "Timber", tint=timber, ao=0.92)
    gable_roof(b, W, D, wall_top, rise, 0.75, 0.78, roof_kind, roof_tint,
               detail=detail, fascia_tint=timber)
    chimney_x = (2.7, -2.7, 0.2)[variant]
    chimney(b, chimney_x, -0.35, 6.9, 9.30, detail=detail,
            mat="Brick" if variant != 2 else "Stone",
            tint=(1, 1, 1) if variant != 2 else (0.88, 0.86, 0.82))
    antenna(b, -3.4 if variant != 1 else 3.4, 0.55, 8.05,
            rot=0.5 + variant * 0.7)
    if variant == 1:
        dormer(b, 1.55, -D / 2 - 0.55, 5.95, 1.5, 1.32, detail=detail,
               tint=roof_tint, wall_tint=tint)
        side_annex(b, 1, W, -2.9, 0.9, 2.55, "Plaster",
                   tuple(t * 0.96 for t in tint), 'metal', roof_tint,
                   detail=detail, door_tint=door_tint, depth=1.9, seed=11)
        sign_board(b, (1.85, -D / 2 - 0.20, 3.42), 3.3, 0.56,
                   text="KARANG BAKERY", facing='front', detail=detail,
                   board_tint=(0.24, 0.20, 0.16))
    if variant == 2:
        side_annex(b, -1, W, -0.6, 2.6, 2.35, "Timber", (0.66, 0.55, 0.44),
                   'tile', roof_tint, detail=detail,
                   door_tint=(0.36, 0.28, 0.21), depth=1.8, seed=17)
    # entry porch over door
    px0, px1 = -3.55, -0.85
    lean_to_roof(b, px0, px1, -D / 2 + 0.05, 3.62, -D / 2 - 1.62, 3.08,
                 roof_kind, tuple(min(1.0, t * 1.03) for t in roof_tint),
                 detail=detail, fascia_tint=timber)
    for px in (px0 + 0.18, px1 - 0.18):
        b.box(px, -D / 2 - 1.42, (0.55 + 3.02) / 2, 0.15, 0.15, 3.02 - 0.55,
              "Timber", tint=timber, ao=0.92, ao_bottom=0.7)
        b.tapered_box(px, -D / 2 - 1.42, 0.62, 0.34, 0.34, 0.24, 0.08, "Stone",
                      tint=(0.94, 0.92, 0.88), ao=0.9)
        b.box(px, -D / 2 - 1.18, 2.78, 0.09, 0.75, 0.09, "Timber", tint=timber,
              rot=(0.7, 0, 0))
    # porch deck + steps + bench + lantern
    b.box(-2.2, -D / 2 - 0.82, 0.30, 2.9, 1.75, 0.6, "Stone",
          tint=(0.82, 0.80, 0.76), ao=0.82, ao_bottom=0.52)
    steps(b, -2.2, -D / 2 - 1.70, 0.6, 1.5, n=3, run=0.36)
    lantern(b, 'front', W, D, -1.35, 2.45, detail)
    # bench beside door
    bx, by = -0.55, -D / 2 - 0.55
    b.box(bx, by, 0.78, 1.25, 0.42, 0.07, "Timber", tint=(0.55, 0.42, 0.31), ao=0.92)
    for dx in (-0.52, 0.52):
        b.box(bx + dx, by, 0.55, 0.09, 0.38, 0.42, "Timber", tint=(0.48, 0.37, 0.27))
    crate(b, 3.95, -D / 2 - 0.55, 0, 0.72, rot=0.15, detail=detail)
    barrel(b, 3.15, -D / 2 - 0.62, 0, tint=(0.44, 0.38, 0.31), h=0.85, detail=detail)
    # wood pile on right side, path, fences
    if variant != 1:
        wood_pile(b, W / 2 + 0.85, 1.9, 0, rot=math.pi / 2, rows=4,
                  length=1.6, detail=detail)
    else:
        wood_pile(b, -W / 2 - 0.85, 1.9, 0, rot=math.pi / 2, rows=3,
                  length=1.4, detail=detail)
    path_stones(b, -2.2, -D / 2 - 2.75, -2.2, -D / 2 - 4.6, detail=detail)
    fence_style = ('picket', 'rail', 'hedge')[variant]
    fence_tint = ((0.68, 0.65, 0.59), (0.63, 0.59, 0.54),
                  (0.68, 0.65, 0.59))[variant]
    fence_run(b, -6.4, -D / 2 - 2.55, -3.15, -D / 2 - 2.55, detail=detail,
              tint=fence_tint, style=fence_style)
    fence_run(b, -1.25, -D / 2 - 2.55, 6.4, -D / 2 - 2.55, detail=detail,
              tint=fence_tint, style=fence_style)
    fence_run(b, -6.4, -D / 2 - 2.55, -6.4, 1.5, detail=detail,
              tint=fence_tint, style='picket' if variant == 2 else fence_style)
    fence_run(b, 6.4, -D / 2 - 2.55, 6.4, 1.5, detail=detail,
              tint=fence_tint, style='picket' if variant == 2 else fence_style)
    if variant == 1:
        garden_beds(b, -4.9, -D / 2 - 1.35, beds=2, detail=detail, seed=21)
    if variant == 2:
        garden_beds(b, 5.2, -1.2, rot=math.pi / 2, beds=2, detail=detail, seed=27)
        laundry_line(b, 5.1, 0.6, 5.1, 4.1, detail=detail, seed=31)
    # garden bed strip along front wall with shrubs
    b.box(1.85, -D / 2 - 0.42, 0.14, 4.6, 0.75, 0.28, "Stone",
          tint=(0.85, 0.83, 0.79), ao=0.9, ao_bottom=0.60)
    b.box(1.85, -D / 2 - 0.42, 0.30, 4.45, 0.62, 0.06, "Concrete",
          tint=(0.34, 0.29, 0.22), ao=0.9, ao_bottom=0.7)
    rng = random.Random(23)
    for i in range(6 if detail == 0 else 4):
        sx = 0.1 + i * 0.72 + rng.uniform(-0.08, 0.08)
        shrub(b, sx, -D / 2 - 0.42, 0.26, rng.uniform(0.34, 0.46), rng, detail)
    if variant == 0:
        vine(b, 4.02, -D / 2 - 0.13, 0.75, 4.55, detail=detail, lean=-0.55)
    elif variant == 1:
        vine(b, -4.02, -D / 2 - 0.13, 0.75, 3.9, detail=detail, lean=0.5)
    facade_weathering(b, W, D, wall_top, seed=100 + variant * 37,
                      eave_tint=(1.0, 0.98, 0.94),
                      found_tint=(0.90, 1.0, 0.86))
    return b

# ---------------------------------------------------------------- coffee
def build_coffee(detail=0, variant=0):
    # variant 0 Karang Coffee rust metal roof, 1 Roast House pale sage
    # siding with tile roof and dormer, 2 Hill Coffee grey brown siding
    # with slate metal roof and hedge yard. Same porch footprint.
    b = Builder(detail)
    W, D = 11.0, 7.2
    wall_top = 3.95
    plinth(b, W, D, 0.5, mat="Stone", tint=(0.87, 0.85, 0.81))
    # Distance luminance: the facade texture mean already carries
    # the surface value, so vertex tints near 0.5 multiplied it down
    # again into dollhouse dark. Tints now carry hue at near full
    # value; variant separation stays in the ratios.
    siding_tint = ((1.0, 0.92, 0.80), (0.94, 1.0, 0.88),
                   (0.85, 0.77, 0.69))[variant]
    shutter_tint = ((0.36, 0.29, 0.23), (0.24, 0.34, 0.29),
                    (0.28, 0.30, 0.34))[variant]
    roof_kind = ('metal', 'tile', 'metal')[variant]
    roof_tint = ((0.80, 0.68, 0.62), (0.88, 0.70, 0.58),
                 (0.64, 0.72, 0.80))[variant]
    sign_text_main = ("KARANG COFFEE", "ROAST HOUSE", "HILL COFFEE")[variant]
    front_open = [(-0.85, 0.85, 0.5, 2.95),
                  (-3.55 - 0.65, -3.55 + 0.65, 1.05, 3.0),
                  (3.55 - 0.65, 3.55 + 0.65, 1.05, 3.0),
                  (-5.0 - 0.4, -5.0 + 0.4, 1.3, 2.7),
                  (5.0 - 0.4, 5.0 + 0.4, 1.3, 2.7)]
    wall(b, 'front', W, D, W, 0.5, wall_top, 0.28, front_open, "Timber",
         tint=siding_tint, siding=True, detail=detail,
         shade_top=3.95, shade_factor=0.83)
    back_open = [(2.6 - 0.5, 2.6 + 0.5, 0.5, 2.75),
                 (-3.2 - 0.6, -3.2 + 0.6, 1.15, 2.9),
                 (0.2 - 0.6, 0.2 + 0.6, 1.15, 2.9),
                 (4.6 - 0.45, 4.6 + 0.45, 1.3, 2.7)]
    wall(b, 'back', W, D, W, 0.5, wall_top, 0.28, back_open, "Timber",
         tint=tuple(t * 0.95 for t in siding_tint), siding=True, detail=detail)
    for side in ('left', 'right'):
        side_open = [(-1.9 - 0.55, -1.9 + 0.55, 1.15, 2.9),
                     (1.9 - 0.55, 1.9 + 0.55, 1.15, 2.9)]
        wall(b, side, W, D, D, 0.5, wall_top, 0.28, side_open, "Timber",
             tint=tuple(t * 0.97 for t in siding_tint), siding=True, detail=detail)
        for u in (-1.9, 1.9):
            window_unit(b, side, W, D, u, 1.15, 1.1, 1.75, thick=0.28, detail=detail,
                        cols=2, rows=3, backing='warm' if u > 0 else 'curtain',
                        shutters=True, shutter_tint=shutter_tint,
                        shutter_state=('closed' if (variant == 0 and side == 'right'
                                                    and u < 0) else
                                       'one' if (variant == 2 and side == 'left'
                                                 and u > 0) else None),
                        awning=((0.46, 0.52, 0.48) if variant == 2 else None),
                        frame_tint=(0.76, 0.73, 0.67))
    door_tint = ((0.45, 0.30, 0.21), (0.24, 0.40, 0.38),
                 (0.52, 0.32, 0.24))[variant]
    door_unit(b, 'front', W, D, 0, 0.5, 1.7, 2.45, thick=0.28, detail=detail,
              tint=door_tint, double=True, glass_top=True,
              frame_tint=(0.76, 0.73, 0.67))
    door_unit(b, 'back', W, D, 2.6, 0.5, 1.0, 2.25, thick=0.28, detail=detail,
              tint=door_tint, frame_tint=(0.76, 0.73, 0.67))
    for (u, w, zb, hh, warm) in [(-3.55, 1.3, 1.05, 1.95, True), (3.55, 1.3, 1.05, 1.95, True),
                                 (-5.0, 0.8, 1.3, 1.4, False), (5.0, 0.8, 1.3, 1.4, False)]:
        window_unit(b, 'front', W, D, u, zb, w, hh, thick=0.28, detail=detail,
                    cols=2, rows=3, backing='warm' if warm else 'curtain',
                    shutters=(w > 1.0), shutter_tint=shutter_tint,
                    shutter_state=('closed' if (variant == 2 and u == -5.0)
                                   else 'one' if (variant == 1 and u == 5.0)
                                   else None),
                    frame_tint=(0.76, 0.73, 0.67),
                    flower=(w > 1.0 and variant != 2),
                    curtain_cover=(0.45 if variant == 1 and warm else None))
    for (u, w, zb, hh) in [(-3.2, 1.2, 1.15, 1.75), (0.2, 1.2, 1.15, 1.75),
                           (4.6, 0.9, 1.3, 1.4)]:
        window_unit(b, 'back', W, D, u, zb, w, hh, thick=0.28, detail=detail,
                    cols=2, rows=3, backing='curtain', frame_tint=(0.76, 0.73, 0.67))
    timber = (0.57, 0.47, 0.37)
    corner_posts(b, W, D, 0.5, wall_top, size=0.22, tint=timber)
    beam_band(b, W, D, wall_top - 0.10, h=0.22, tint=timber, detail=detail)
    # gables plaster with loft windows, low wide metal roof
    rise = 2.45
    for sx in (-1, 1):
        gable_end(b, sx, W, D, wall_top, rise, 0.28, "Plaster",
                  ((0.86, 0.80, 0.70), (0.84, 0.84, 0.74),
                   (0.78, 0.74, 0.68))[variant], detail)
        surface_window(b, 'right' if sx > 0 else 'left', W, D, 0, 4.55, 0.95, 1.15,
                       detail=detail, backing='warm', cols=2, rows=2)
        gx = sx * (W / 2 + 0.03)
        b.box(gx, 0, 5.15, 0.07, 0.15, 2.2, "Timber", tint=timber, ao=0.92)
        for sgn in (-1, 1):
            b.box(gx, sgn * 0.85, 4.85, 0.06, 1.9, 0.13, "Timber", tint=timber,
                  ao=0.9, rot=(sgn * 0.62, 0, 0))
    gable_roof(b, W, D, wall_top, rise, 0.72, 0.92, roof_kind, roof_tint,
               detail=detail, fascia_tint=timber)
    chimney_x = (-3.9, 3.9, -1.8)[variant]
    chimney(b, chimney_x, 0.4, 4.9, 7.05, detail=detail,
            mat="Stone" if variant != 1 else "Brick",
            tint=(0.88, 0.86, 0.82) if variant != 1 else (1, 1, 1))
    antenna(b, 4.6 if variant == 0 else -4.6, 0.7, 6.15,
            rot=0.4 + variant * 0.9)
    if variant == 1:
        dormer(b, 2.7, -D / 2 - 0.45, 4.15, 1.5, 1.28, detail=detail,
               tint=roof_tint, wall_tint=(0.92, 0.92, 0.82))
    if variant == 2:
        dormer(b, -2.9, -D / 2 - 0.45, 4.15, 1.3, 1.15, detail=detail,
               tint=roof_tint, wall_tint=(0.88, 0.82, 0.74))
    if variant == 0:
        # louvered roof vent stack breaking the long metal slope
        b.box(1.9, -0.9, 6.05, 0.55, 0.55, 0.75, "MetalRoof",
              tint=(0.72, 0.66, 0.60), ao=0.92)
        b.cyl(1.9, -0.9, 6.58, 0.42, 0.22, "Metal", axis='z', seg=12,
              tint=(0.55, 0.52, 0.48), r_top=0.10)
    if variant == 2:
        # stovepipe with rain cap beside the chimney
        b.cyl(2.9, -0.9, 6.15, 0.11, 1.5, "Metal", axis='z', seg=10,
              tint=(0.36, 0.37, 0.39), ao=0.92)
        b.cyl(2.9, -0.9, 6.98, 0.20, 0.16, "Metal", axis='z', seg=10,
              tint=(0.32, 0.33, 0.35), r_top=0.05)
    # full width porch: deck planks, posts, lean-to roof, railing
    deck_y0, deck_y1 = -D / 2 - 2.45, -D / 2 + 0.05
    b.box(0, (deck_y0 + deck_y1) / 2, 0.22, W + 0.5, deck_y1 - deck_y0, 0.44,
          "Stone", tint=(0.86, 0.84, 0.80), ao=0.94, ao_bottom=0.58)
    plank_n = 9
    for i in range(plank_n):
        py = deck_y0 + (i + 0.5) * (deck_y1 - deck_y0) / plank_n
        shade = (0.9 + 0.16 * ((i * 29) % 4) / 3) * (1.02 - 0.34 * i / max(1, plank_n - 1))
        b.box(0, py, 0.475, W + 0.44, (deck_y1 - deck_y0) / plank_n - 0.025, 0.07,
              "Timber", tint=tuple(t * shade for t in (0.62, 0.50, 0.38)), ao=0.94)
    post_xs = [-5.25, -3.15, -1.05, 1.05, 3.15, 5.25]
    for px in post_xs:
        b.box(px, deck_y0 + 0.22, (0.51 + 3.18) / 2, 0.16, 0.16, 3.18 - 0.51,
              "Timber", tint=timber, ao=0.94, ao_bottom=0.78)
        b.tapered_box(px, deck_y0 + 0.22, 0.60, 0.36, 0.36, 0.20, 0.09, "Stone",
                      tint=(0.94, 0.92, 0.88), ao=0.92)
        b.box(px, deck_y0 + 0.52, 2.92, 0.09, 0.85, 0.09, "Timber", tint=timber,
              rot=(0.72, 0, 0))
    # porch beam + roof
    b.box(0, deck_y0 + 0.22, 3.24, W + 0.6, 0.18, 0.20, "Timber", tint=timber, ao=0.92)
    lean_to_roof(b, -W / 2 - 0.55, W / 2 + 0.55, -D / 2 + 0.10, 4.02,
                 deck_y0 - 0.28, 3.30, roof_kind,
                 tuple(t * 0.98 for t in roof_tint),
                 detail=detail, fascia_tint=timber)
    # railing between posts, gap at center steps
    for i in range(len(post_xs) - 1):
        x0, x1 = post_xs[i], post_xs[i + 1]
        if x0 < 0 < x1:
            continue
        b.box((x0 + x1) / 2, deck_y0 + 0.22, 1.42, x1 - x0, 0.07, 0.09,
              "Timber", tint=timber, ao=0.94)
        b.box((x0 + x1) / 2, deck_y0 + 0.22, 0.78, x1 - x0, 0.06, 0.08,
              "Timber", tint=timber, ao=0.9)
        if detail == 0:
            nbal = int((x1 - x0) / 0.17)
            for j in range(nbal):
                bx = x0 + (j + 0.5) * (x1 - x0) / nbal
                b.box(bx, deck_y0 + 0.22, 1.02, 0.045, 0.045, 0.86, "Timber",
                      tint=tuple(t * 1.08 for t in timber), ao=0.92)
    steps(b, 0, deck_y0, 0.51, 2.0, n=3, run=0.36, mat="Stone")
    contact_decal(b, 0, deck_y0 - 0.55, W + 2.2, 2.6, z=0.014)
    if detail == 0:
        # A frame menu board by the steps, chalk panel with pale lines
        for sgn in (-1, 1):
            b.box(1.72, deck_y0 + 0.62 + sgn * 0.17, 0.98, 0.72, 0.045, 1.02,
                  "Timber", tint=(0.40, 0.32, 0.24), ao=0.92,
                  rot=(sgn * 0.30, 0, 0))
        b.box(1.72, deck_y0 + 0.42, 1.00, 0.58, 0.02, 0.82, "Paint",
              tint=(0.16, 0.19, 0.18), ao=0.95, rot=(-0.30, 0, 0))
        for li in range(4):
            b.box(1.72, deck_y0 + 0.40 - li * 0.012, 1.26 - li * 0.17,
                  0.42 - li * 0.05, 0.012, 0.035, "Paint",
                  tint=(0.84, 0.82, 0.76), ao=0.9, rot=(-0.30, 0, 0))
    # hanging sign perpendicular at east porch post, readable from +X approach
    sign_x = 5.25 if variant != 1 else -5.25
    sign_face = 'right' if variant != 1 else 'left'
    b.box(sign_x, deck_y0 - 0.05, 3.02, 0.07, 1.15, 0.07, "Metal", tint=(0.28, 0.28, 0.3))
    b.box(sign_x, deck_y0 - 0.52, 2.86, 0.05, 0.05, 0.34, "Metal", tint=(0.28, 0.28, 0.3))
    sign_board(b, (sign_x, deck_y0 - 0.52, 2.38), 1.55, 0.58,
               text=sign_text_main, facing=sign_face, detail=detail,
               board_tint=((0.19, 0.25, 0.20), (0.30, 0.22, 0.16),
                           (0.20, 0.24, 0.28))[variant])
    if detail == 0:
        sign_text(b, sign_text_main,
                  (sign_x + (0.055 if variant == 1 else -0.055),
                   deck_y0 - 0.52, 2.38), 1.33,
                  facing='right' if variant == 1 else 'left',
                  tint=(0.95, 0.92, 0.85))
    lantern(b, 'front', W, D, -1.25, 2.55, detail)
    lantern(b, 'front', W, D, 1.25, 2.55, detail)
    # porch furniture and coffee work props
    for tx in (-4.3, 4.3):
        b.cyl(tx, deck_y0 + 1.05, 1.22, 0.52, 0.06, "Timber", axis='z', seg=16,
              tint=(0.6, 0.48, 0.36), ao=0.94)
        b.cyl(tx, deck_y0 + 1.05, 0.86, 0.07, 0.68, "Timber", axis='z', seg=10,
              tint=timber)
        for ca in ((0.6, 2.7) if detail == 0 else ()):
            cx = tx + 0.85 * math.cos(ca); cy = deck_y0 + 1.05 + 0.85 * math.sin(ca)
            b.box(cx, cy, 0.93, 0.44, 0.42, 0.06, "Timber", tint=(0.58, 0.46, 0.35),
                  rot=(0, 0, -ca))
            b.box(cx - 0.20 * math.cos(ca), cy - 0.20 * math.sin(ca), 1.28,
                  0.06, 0.44, 0.62, "Timber", tint=(0.58, 0.46, 0.35), rot=(0, 0, -ca))
            for lx in (-0.18, 0.18):
                for ly in (-0.16, 0.16):
                    b.box(cx + lx, cy + ly, 0.71, 0.05, 0.05, 0.42, "Timber", tint=timber)
        # cups on table
        if detail == 0:
            for (ox, oy) in [(-0.22, 0.1), (0.18, -0.14)]:
                b.cyl(tx + ox, deck_y0 + 1.05 + oy, 1.30, 0.05, 0.09, "Paint",
                      axis='z', seg=10, tint=(0.95, 0.93, 0.9), r_top=0.06)
    # sacks and crates on porch west end, barrels east end
    sack(b, -4.95, -D / 2 - 0.55, 0.51, detail=detail)
    sack(b, -4.35, -D / 2 - 0.5, 0.51, tint=(0.9, 0.85, 0.76), detail=detail)
    sack(b, -4.66, -D / 2 - 0.52, 0.98, scale=0.9, detail=detail)
    crate(b, 4.75, -D / 2 - 0.62, 0.51, 0.78, rot=-0.08, detail=detail)
    crate(b, 4.85, -D / 2 - 0.58, 1.29, 0.62, rot=0.22, detail=detail)
    barrel(b, 3.85, -D / 2 - 0.55, 0.51, tint=(0.50, 0.39, 0.30), h=0.88, detail=detail)
    # drying rack beside a side wall with bean tray, side varies
    rx, ry = (W / 2 + 1.7 if variant != 1 else -W / 2 - 1.7), -1.2
    for dx in (-1.05, 1.05):
        for dy in (-0.55, 0.55):
            b.box(rx + dx, ry + dy, 0.48, 0.09, 0.09, 0.96, "Timber", tint=timber,
                  ao=0.9, ao_bottom=0.65)
    b.box(rx, ry, 0.99, 2.35, 1.3, 0.07, "Timber", tint=(0.66, 0.54, 0.4), ao=0.94)
    b.box(rx, ry, 1.06, 2.2, 1.15, 0.07, "Burlap", tint=(0.52, 0.34, 0.24), ao=0.96)
    for dx in (-1.14, 1.14):
        b.box(rx + dx, ry, 1.10, 0.06, 1.3, 0.16, "Timber", tint=timber)
    for dy in (-0.62, 0.62):
        b.box(rx, ry + dy, 1.10, 2.35, 0.06, 0.16, "Timber", tint=timber)
    for dy in (-0.55, 0.55):
        b.box(rx, ry + dy, 0.48, 2.25, 0.06, 0.08, "Timber", tint=timber,
              ao=0.9, rot=(0, 0.42, 0))
        b.box(rx, ry + dy, 0.48, 2.25, 0.06, 0.08, "Timber", tint=timber,
              ao=0.9, rot=(0, -0.42, 0))
    contact_decal(b, rx, ry, 3.6, 2.5, z=0.014)
    sack(b, rx - 1.55, ry + 0.5, 0, detail=detail); sack(b, rx + 1.5, ry - 0.6, 0, tint=(0.92, 0.87, 0.78), detail=detail)
    # path, fence, signpost, shrubs
    path_stones(b, 0, deck_y0 - 1.15, 0.35, deck_y0 - 3.1, detail=detail, w=1.0)
    fence_style = ('picket', 'rail', 'hedge')[variant]
    fence_tint = ((0.67, 0.64, 0.58), (0.62, 0.59, 0.54),
                  (0.67, 0.64, 0.58))[variant]
    fence_run(b, -7.6, deck_y0 - 1.45, -1.3, deck_y0 - 1.45, detail=detail,
              tint=fence_tint, style=fence_style)
    fence_run(b, 1.7, deck_y0 - 1.45, 7.6, deck_y0 - 1.45, detail=detail,
              tint=fence_tint, style=fence_style)
    signpost(b, 2.6, deck_y0 - 1.95, detail=detail,
             boards_text=(("COFFEE", "VILLAGE"), ("ROAST", "HARBOR"),
                          ("HILL", "VILLAGE"))[variant])
    rng = random.Random(31 + variant * 7)
    shrub_x0 = -6.7 if variant != 1 else 4.6
    for i in range(5 if detail == 0 else 3):
        shrub(b, shrub_x0 + i * 0.55, -D / 2 - 1.15, 0.02,
              rng.uniform(0.38, 0.52), rng, detail)
    if variant == 0:
        garden_beds(b, 6.9, deck_y0 + 0.55, rot=math.pi / 2, beds=2,
                    detail=detail, seed=43)
    elif variant == 1:
        garden_beds(b, -6.9, deck_y0 + 0.55, rot=math.pi / 2, beds=2,
                    detail=detail, seed=47)
    else:
        wood_pile(b, W / 2 + 0.9, 1.8, 0, rot=math.pi / 2, rows=4,
                  length=1.6, detail=detail)
        laundry_line(b, -7.0, 0.8, -7.0, 4.3, detail=detail, seed=53)
    facade_weathering(b, W, D, wall_top, seed=300 + variant * 41,
                      eave_tint=(1.02, 0.98, 0.92) if variant == 2
                      else (1.0, 0.97, 0.93),
                      found_tint=(0.90, 1.0, 0.86), eave_h=0.95)
    return b

# ---------------------------------------------------------------- keeper
def dormer(b, x_c, y_front, z_base, w, h, detail=0, tint=(0.38, 0.42, 0.50),
           wall_tint=(0.87, 0.83, 0.76)):
    """Front dormer: cheeks, face with window, own gable cap ridge along Y."""
    depth = 1.55
    y_back = y_front + depth
    # face wall
    b.box(x_c, y_front + 0.09, z_base + h / 2, w, 0.18, h, "Plaster",
          tint=wall_tint, ao=0.96, ao_bottom=0.85)
    # cheeks
    for sgn in (-1, 1):
        b.box(x_c + sgn * (w / 2 - 0.06), y_front + depth / 2, z_base + h / 2 - 0.15,
              0.12, depth, h + 0.3, "Plaster", tint=tuple(t * 0.94 for t in wall_tint),
              ao=0.9)
    # window on face (surface unit against face plane)
    # emulate side front with D such that -D/2 = y_front
    fake_D = -2 * y_front
    surface_window(b, 'front', 10.0, fake_D, x_c, z_base + 0.28, w - 0.55, h - 0.55,
                   detail=detail, backing='warm', cols=2, rows=3,
                   frame_tint=(0.76, 0.74, 0.69))
    # gable cap: two sloped tile sheets
    rz = z_base + h + 0.62
    for sgn in (-1, 1):
        ex = x_c + sgn * (w / 2 + 0.28)
        ez = z_base + h - 0.02
        # sheet from eave (ex,ez) to ridge (x_c,rz), extruded along Y
        slope = math.hypot(w / 2 + 0.28, 0.64)
        vx, vz = (x_c - ex) / slope, (rz - ez) / slope
        # U along Y: choose sign so U x V faces outward/up
        if sgn < 0:
            origin = (ex, y_front - 0.22, ez); U = (0, 1, 0); N = (-vz, 0, vx)
            # U x V = (1*vz - 0, 0 - 0, 0 - vx)?? compute: (0,1,0)x(vx,0,vz)=(vz,0,-vx)
            N = (vz, 0, -vx)
        else:
            origin = (ex, y_back + 0.1, ez); U = (0, -1, 0)
            N = (-vz, 0, vx)
        us = [i / 8 * (depth + 0.32) for i in range(9)]
        vs = [0, slope * 0.38, slope * 0.4, slope * 0.72, slope * 0.74, slope]
        lifts = [0.024, 0.0, 0.024, 0.0, 0.024, 0.008]
        prof = tile_profile(0.17, 0.03)
        # profile varies along slope direction for dormer (tiles run down X slope)
        b.sheet(origin, U, (vx, 0, vz), N, us, vs,
                lambda uu: 0.0, lifts, "RoofTile", tint=tint, ao=1.0,
                smooth=True, skirt=0.07, skirt_mat="Timber")
    b.cyl(x_c, (y_front - 0.22 + y_back + 0.1) / 2, rz + 0.02, 0.13,
          depth + 0.36, "RoofTile", axis='y', seg=10, tint=tint)
    # barge trim on dormer front
    for sgn in (-1, 1):
        ang = math.atan2(0.64, w / 2 + 0.28)
        b.box(x_c + sgn * (w / 4 + 0.10), y_front - 0.20, z_base + h + 0.27,
              w / 2 + 0.34, 0.05, 0.15, "Timber", tint=(0.48, 0.39, 0.31),
              rot=(0, sgn * ang, 0))

def build_keeper(detail=0, variant=0):
    # variant 0 slate roof keeper cottage, 1 warm tile roof cottage
    # with mirrored dormer and chimney, stone fence and laundry yard
    b = Builder(detail)
    W, D = 6.6, 5.8
    wall_top = 4.35
    plinth(b, W, D, 0.75, mat="Stone", tint=(0.88, 0.86, 0.82), over=0.2)
    tint = ((0.89, 0.85, 0.78), (0.86, 0.86, 0.82))[variant]
    shutter_tint = ((0.24, 0.30, 0.38), (0.21, 0.32, 0.26))[variant]
    front_open = [(1.7 - 0.52, 1.7 + 0.52, 0.75, 3.0),
                  (-1.9 - 0.55, -1.9 + 0.55, 1.45, 3.05),
                  (0.1 - 0.42, 0.1 + 0.42, 1.6, 2.9)]
    wall(b, 'front', W, D, W, 0.75, wall_top, 0.3, front_open, "Plaster",
         tint=tint, detail=detail, shade_top=3.30, shade_factor=0.87,
         shade_u=(0.6, 2.8))
    back_open = [(-1.5 - 0.55, -1.5 + 0.55, 1.45, 3.05),
                 (1.6 - 0.5, 1.6 + 0.5, 0.75, 2.95),
                 (0.0 - 0.42, 0.0 + 0.42, 3.3, 4.1)]
    wall(b, 'back', W, D, W, 0.75, wall_top, 0.3, back_open, "Plaster",
         tint=tuple(t * 0.97 for t in tint), detail=detail)
    for side in ('left', 'right'):
        side_open = [(-1.35 - 0.5, -1.35 + 0.5, 1.5, 3.0),
                     (1.45 - 0.45, 1.45 + 0.45, 1.6, 2.9)]
        wall(b, side, W, D, D, 0.75, wall_top, 0.3, side_open, "Plaster",
             tint=tuple(t * 0.98 for t in tint), detail=detail)
        for (u, zb, w, hh) in [(-1.35, 1.5, 1.0, 1.5), (1.45, 1.6, 0.9, 1.3)]:
            window_unit(b, side, W, D, u, zb, w, hh, thick=0.3, detail=detail,
                        cols=3, rows=4, backing='warm' if u < 0 else 'curtain',
                        shutters=True, shutter_tint=shutter_tint,
                        lintel=(0.52, 0.44, 0.36))
    door_tint = ((0.55, 0.28, 0.23), (0.22, 0.42, 0.44))[variant]
    door_unit(b, 'front', W, D, 1.7, 0.75, 1.04, 2.25, thick=0.3, detail=detail,
              tint=door_tint, glass_top=False)
    door_unit(b, 'back', W, D, 1.6, 0.75, 1.0, 2.2, thick=0.3, detail=detail,
              tint=door_tint)
    window_unit(b, 'front', W, D, -1.9, 1.45, 1.1, 1.6, thick=0.3, detail=detail,
                cols=3, rows=4, backing='warm', shutters=True,
                shutter_tint=shutter_tint, lintel=(0.52, 0.44, 0.36),
                shutter_state=('one' if variant == 1 else None),
                awning=((0.52, 0.40, 0.32) if variant == 1 else None),
                flower=(variant == 0))
    window_unit(b, 'front', W, D, 0.1, 1.6, 0.84, 1.3, thick=0.3, detail=detail,
                cols=2, rows=3, backing='curtain', lintel=(0.52, 0.44, 0.36))
    window_unit(b, 'back', W, D, -1.5, 1.45, 1.1, 1.6, thick=0.3, detail=detail,
                cols=3, rows=4, backing='curtain', lintel=(0.52, 0.44, 0.36))
    window_unit(b, 'back', W, D, 0.0, 3.3, 0.84, 0.8, thick=0.3, detail=detail,
                cols=2, rows=2, backing='warm')
    timber = (0.57, 0.47, 0.38)
    stone_quoins(b, W, D, 0.75, wall_top, detail=detail)
    corner_posts(b, W, D, 0.75, wall_top, size=0.20, tint=timber)
    beam_band(b, W, D, wall_top - 0.08, h=0.2, tint=timber, detail=detail)
    # steep slate tile roof + dormer + chimney
    rise = 2.75
    slate = ((0.62, 0.70, 0.84), (0.82, 0.62, 0.53))[variant]
    for sx in (-1, 1):
        gable_end(b, sx, W, D, wall_top, rise, 0.3, "Plaster", tint, detail)
    # round window on one gable, applied proud of face, side varies
    round_side = 'right' if variant == 0 else 'left'
    surf_side = 'left' if variant == 0 else 'right'
    round_window(b, round_side, W + 0.42, D, 0, 5.55, 0.42, detail=detail,
                 backing='warm')
    surface_window(b, surf_side, W, D, 0, 5.05, 0.8, 1.0, detail=detail,
                   backing='curtain', cols=2, rows=2)
    gable_roof(b, W, D, wall_top, rise, 0.68, 0.72, 'tile', slate,
               detail=detail, fascia_tint=timber, roof_mat="RoofTile")
    dormer(b, -1.55 if variant == 0 else 1.55, -D / 2 - 0.55, 4.62, 1.5,
           1.35, detail=detail, tint=slate, wall_tint=tint)
    chimney(b, 2.25 if variant == 0 else -2.25, -0.25, 5.6, 7.95,
            detail=detail, mat="Brick" if variant == 0 else "Stone",
            tint=(1, 1, 1) if variant == 0 else (0.88, 0.86, 0.82))
    antenna(b, -2.6 if variant == 0 else 2.6, 0.6, 6.55,
            rot=0.8 + variant * 0.6)
    # gabled entry porch over door on brackets + posts
    py = -D / 2 - 1.05
    for sgn in (-1, 1):
        ex = 1.7 + sgn * 1.05
        ez, rz = 3.28, 3.92
        slope = math.hypot(1.05, rz - ez)
        vx, vz = (1.7 - ex) / slope, (rz - ez) / slope
        if sgn < 0:
            origin = (ex, py - 0.18, ez); U = (0, 1, 0); N = (vz, 0, -vx)
        else:
            origin = (ex, -D / 2 + 0.12, ez); U = (0, -1, 0); N = (-vz, 0, vx)
        us = [i / 6 * 1.35 for i in range(7)]
        vs = [0, slope * 0.5, slope * 0.52, slope]
        b.sheet(origin, U, (vx, 0, vz), N, us, vs, lambda uu: 0.0,
                [0.024, 0.0, 0.024, 0.008], "RoofTile", tint=slate, ao=1.0,
                smooth=True, skirt=0.07, skirt_mat="Timber")
    b.cyl(1.7, (py - 0.18 - D / 2 + 0.12) / 2, 3.94, 0.12, 1.42, "RoofTile",
          axis='y', seg=10, tint=slate)
    for px in (0.85, 2.55):
        b.box(px, py + 0.12, (0.72 + 3.22) / 2, 0.14, 0.14, 3.22 - 0.72,
              "Timber", tint=timber, ao=0.94, ao_bottom=0.72)
        b.tapered_box(px, py + 0.12, 0.80, 0.32, 0.32, 0.22, 0.08, "Stone",
                      tint=(0.94, 0.92, 0.88), ao=0.92)
    b.box(1.7, py + 0.12, 3.26, 2.0, 0.15, 0.18, "Timber", tint=timber, ao=0.92)
    # entry deck + steps + lantern + name plaque
    b.box(1.7, -D / 2 - 0.62, 0.36, 2.2, 1.35, 0.72, "Stone",
          tint=(0.87, 0.85, 0.81), ao=0.94, ao_bottom=0.58)
    steps(b, 1.7, -D / 2 - 1.30, 0.72, 1.4, n=3, run=0.36)
    lantern(b, 'front', W, D, 0.82, 2.62, detail)
    sign_board(b, (1.7, py - 0.02, 2.98), 1.15, 0.38,
               text="KEEPER" if variant == 0 else "COTTAGE 7",
               facing='front', detail=detail, board_tint=(0.23, 0.20, 0.17))
    # wood pile west side, rain barrel under downspout, crates, path, fence
    wood_pile(b, -W / 2 - 0.85, 1.55, 0, rot=math.pi / 2, rows=4, length=1.5, detail=detail)
    barrel(b, -2.95, -D / 2 - 0.55, 0, tint=(0.40, 0.35, 0.29), h=0.88, detail=detail)
    crate(b, 3.15, -D / 2 - 0.5, 0, 0.66, rot=0.18, detail=detail)
    path_stones(b, 1.7, -D / 2 - 2.55, 1.85, -D / 2 - 4.5, detail=detail)
    fence_style = 'picket' if variant == 0 else 'stone'
    fence_run(b, -5.6, -D / 2 - 2.4, 0.75, -D / 2 - 2.4, detail=detail,
              tint=(0.56, 0.54, 0.50), style=fence_style, h=1.0)
    fence_run(b, 2.85, -D / 2 - 2.4, 5.6, -D / 2 - 2.4, detail=detail,
              tint=(0.56, 0.54, 0.50), style=fence_style, h=1.0)
    rng = random.Random(41 + variant * 9)
    for i in range(5 if detail == 0 else 3):
        shrub(b, -2.85 + i * 0.62, -D / 2 - 0.48, 0.22, rng.uniform(0.32, 0.44), rng, detail)
    if variant == 0:
        vine(b, -3.02, -D / 2 - 0.13, 0.85, 3.85, detail=detail, lean=0.45)
    else:
        vine(b, 3.02, -D / 2 - 0.13, 0.85, 3.6, detail=detail, lean=-0.45)
        garden_beds(b, 4.55, -D / 2 - 1.25, beds=2, detail=detail, seed=59)
        laundry_line(b, -4.9, 0.4, -4.9, 3.9, detail=detail, seed=61)
    facade_weathering(b, W, D, wall_top, seed=500 + variant * 43,
                      eave_tint=(1.0, 0.98, 0.95),
                      found_tint=(0.90, 1.0, 0.86))
    return b

# ---------------------------------------------------------------- props
def build_props(detail=0, variant=0):
    # variant 1 mirrors the yard layout, rail fence, blue grey tarp and
    # swapped signpost boards so repeated laybys stop matching
    b = Builder(detail)
    m = 1.0 if variant == 0 else -1.0
    # packed gravel yard with broken irregular edge, never a placed slab:
    # overlapping rotated dirt patches at slightly varied heights
    rng = random.Random(67)
    contact_decal(b, 0, 0, 11.4, 8.8, z=0.012)
    b.box(0, 0, 0.035, 8.6, 6.2, 0.07, "Concrete",
          tint=(0.78, 0.72, 0.62), ao=0.95, ao_bottom=0.76)
    for i in range(12):
        ang = i / 12.0 * math.tau + rng.uniform(-0.15, 0.15)
        px = math.cos(ang) * rng.uniform(3.9, 4.9)
        py = math.sin(ang) * rng.uniform(2.8, 3.6)
        b.box(px, py, 0.012, rng.uniform(1.4, 2.6), rng.uniform(0.8, 1.4), 0.025,
              "Concrete", tint=(0.72, 0.66, 0.56), ao=0.92,
              rot=(0, 0, ang + rng.uniform(-0.4, 0.4)))
    for i in range(10):  # worn darker patches inside the yard
        px, py = rng.uniform(-3.8, 3.8), rng.uniform(-2.6, 2.6)
        r = rng.uniform(0.5, 1.1)
        ellipsoid(b, px, py, 0.072, r, r * 0.7, 0.012, "Concrete",
                  tint=(0.62, 0.57, 0.50), seg=11, rings=4,
                  jitter=0.25, seed=rng.uniform(0, 6.28))
    for (px, py, r) in [(-2.6, -1.2, 1.5), (1.8, -1.5, 1.3), (1.15, 0.75, 1.4),
                        (-2.2, 2.35, 1.2), (3.1, 2.15, 0.8)]:
        # contact shadow pool under each prop cluster
        ellipsoid(b, px, py, 0.074, r, r * 0.78, 0.010, "Concrete",
                  tint=(0.45, 0.42, 0.38), seg=12, rings=4,
                  jitter=0.18, seed=px + py)
    for i in range(16):
        ang = rng.uniform(0, math.tau)
        px = math.cos(ang) * rng.uniform(4.2, 5.3)
        py = math.sin(ang) * rng.uniform(3.0, 3.9)
        r = rng.uniform(0.05, 0.13)
        ellipsoid(b, px, py, 0.02, r, r * 0.82, r * 0.45, "Stone",
                  tint=(0.78, 0.76, 0.72), seg=8, rings=5,
                  jitter=0.18, seed=rng.uniform(0, 6.28))
        if i % 3 == 0:  # grass tuft reclaiming the yard edge
            ellipsoid(b, px * 1.04, py * 1.04, 0.06, 0.27, 0.23, 0.075,
                      "Foliage", tint=(0.82, 1.0, 0.78), seg=10, rings=5,
                      jitter=0.32, seed=rng.uniform(0, 6.28))
    crate(b, m * -2.9, -1.5, 0.10, 0.95, rot=m * 0.08, detail=detail)
    crate(b, m * -1.85, -1.65, 0.10, 0.8, rot=m * -0.14, detail=detail)
    crate(b, m * -2.65, -1.55, 1.05, 0.72, rot=m * 0.30, detail=detail)
    crate(b, m * -3.55, -0.35, 0.10, 0.78, rot=m * 0.5, detail=detail)
    pallet(b, m * -0.4, -1.7, 0.10, rot=m * 0.04, detail=detail)
    sack(b, m * -0.68, -1.78, 0.25, detail=detail)
    sack(b, m * -0.12, -1.6, 0.25, tint=(0.92, 0.87, 0.78), detail=detail)
    sack(b, m * -0.42, -1.68, 0.72, scale=0.92, detail=detail)
    for i, (bx, by) in enumerate([(1.35, -1.85), (2.05, -1.55), (1.7, -0.95), (2.45, -2.15)]):
        barrel(b, m * bx, by, 0.10,
               tint=[(0.40, 0.52, 0.55), (0.58, 0.37, 0.26),
                     (0.37, 0.46, 0.39), (0.50, 0.52, 0.54)][(i + variant) % 4],
               detail=detail)
    fence_run(b, m * -4.1, 1.15, m * -0.4, 1.15, detail=detail,
              tint=(0.54, 0.52, 0.48),
              style='picket' if variant == 0 else 'rail')
    fence_run(b, m * -4.1, 1.15, m * -4.1, 2.9, detail=detail,
              tint=(0.54, 0.52, 0.48),
              style='picket' if variant == 0 else 'rail')
    signpost(b, m * 3.35, -0.55, detail=detail,
             boards_text=("HARBOR", "COFFEE") if variant == 0
             else ("VILLAGE", "HARBOR"))
    power_pole(b, m * 3.1, 2.15, h=7.8, rot=m * 0.35, transformer=True)
    bollard(b, 0.9, -2.75); bollard(b, 3.9, -2.75)
    wood_pile(b, -2.2, 2.35, 0.10, rot=0.0, rows=3, length=1.5, detail=detail)
    # hand cart: bed, wheels, handles, sacks
    cx, cy = 1.15, 0.75
    b.box(cx, cy, 0.78, 1.7, 0.95, 0.08, "Timber", tint=(0.58, 0.46, 0.34), ao=0.94)
    for dy in (-0.48, 0.48):
        b.box(cx, cy + dy, 0.98, 1.7, 0.05, 0.34, "Timber", tint=(0.55, 0.43, 0.32))
    for dx in (-0.84, 0.84):
        b.box(cx + dx, cy, 0.98, 0.05, 0.95, 0.34, "Timber", tint=(0.55, 0.43, 0.32))
    for dy in (-0.56, 0.56):
        b.cyl(cx - 0.15, cy + dy, 0.42, 0.42, 0.07, "Timber", axis='y', seg=18,
              tint=(0.48, 0.37, 0.27), ao=0.9)
        b.cyl(cx - 0.15, cy + dy, 0.42, 0.10, 0.11, "Metal", axis='y', seg=12,
              tint=(0.35, 0.36, 0.38))
        if detail == 0:
            for i in range(6):
                a = i / 6 * math.pi
                b.box(cx - 0.15, cy + dy, 0.42, 0.05, 0.09, 0.78, "Timber",
                      tint=(0.52, 0.41, 0.30), rot=(a, 0, 0))
    for dy in (-0.34, 0.34):
        b.box(cx + 1.25, cy + dy, 0.62, 1.05, 0.07, 0.07, "Timber",
              tint=(0.5, 0.39, 0.29), rot=(0, -0.30, 0))
        b.box(cx + 0.62, cy + dy, 0.38, 0.08, 0.08, 0.72, "Timber",
              tint=(0.5, 0.39, 0.29))
    sack(b, cx - 0.35, cy, 0.82, scale=0.95, detail=detail)
    sack(b, cx + 0.38, cy + 0.08, 0.82, scale=0.88, tint=(0.92, 0.87, 0.78),
         detail=detail)
    crate(b, cx + 0.05, cy - 0.05, 1.28, 0.55, rot=0.2, detail=detail)
    # worked yard dressing: canvas tarp over the crate stack, leaning
    # planks on the fence, a rust bucket and broken slats on the ground
    tarp = ((0.46, 0.49, 0.39), (0.42, 0.50, 0.58))[variant]
    b.box(m * -2.62, -1.52, 1.84, 1.55, 1.35, 0.07, "Burlap", tint=tarp,
          ao=0.96, rot=(0.06, m * -0.05, m * 0.18))
    b.box(m * -2.62, -2.22, 1.48, 1.55, 0.06, 0.78, "Burlap",
          tint=tuple(t * 0.88 for t in tarp), ao=0.9, rot=(0.10, 0, m * 0.18))
    b.box(m * -3.38, -1.45, 1.50, 0.06, 1.30, 0.72, "Burlap",
          tint=tuple(t * 0.82 for t in tarp), ao=0.88,
          rot=(0, m * -0.10, m * 0.18))
    for i, lx in enumerate((-3.55, -3.28, -3.02)):
        b.box(lx, 0.86, 0.78, 0.24, 0.045, 1.85, "Timber",
              tint=(0.72 - i * 0.07, 0.62 - i * 0.05, 0.50 - i * 0.04),
              ao=0.92, ao_bottom=0.62, rot=(0.42, 0, 0.03 * (i - 1)),
              uv_swap=True)
    b.cyl(2.95, -1.15, 0.26, 0.21, 0.42, "Metal", axis='z', seg=13,
          tint=(0.52, 0.44, 0.36), ao=0.92, r_top=0.26)
    b.cyl(2.95, -1.15, 0.48, 0.265, 0.035, "Metal", axis='z', seg=13,
          tint=(0.44, 0.38, 0.32), ao=0.9)
    for i in range(4):
        b.box(-0.9 + i * 0.55, -2.55 + (i % 2) * 0.22, 0.10, 0.85, 0.13, 0.035,
              "Timber", tint=(0.66, 0.56, 0.44), ao=0.9,
              rot=(0, 0, 0.35 + i * 0.42))
    return b

BUILDINGS = {
    "warehouse": (build_warehouse, "building-harbor-warehouse"),
    "warehouse-b": (lambda detail: build_warehouse(detail, 1),
                    "building-harbor-warehouse-b"),
    "village": (build_village, "building-village-house"),
    "village-b": (lambda detail: build_village(detail, 1),
                  "building-village-house-b"),
    "village-c": (lambda detail: build_village(detail, 2),
                  "building-village-house-c"),
    "coffee": (build_coffee, "building-coffee-farmhouse"),
    "coffee-b": (lambda detail: build_coffee(detail, 1),
                 "building-coffee-farmhouse-b"),
    "coffee-c": (lambda detail: build_coffee(detail, 2),
                 "building-coffee-farmhouse-c"),
    "keeper": (build_keeper, "building-keeper-cottage"),
    "keeper-b": (lambda detail: build_keeper(detail, 1),
                 "building-keeper-cottage-b"),
    "props": (build_props, "building-props-cluster"),
    "props-b": (lambda detail: build_props(detail, 1),
                "building-props-cluster-b"),
}

# ---------------------------------------------------------------- export
def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    make_materials._cache = None

def fixup_glb(path):
    """Normalize Blender glTF export to standard compact form.
    Blender puts real vertex colors in COLOR_1 when a base color texture is
    multiplied in nodes and adds a white COLOR_0; swap them, drop orphan
    accessors/views, pack COLOR_0 to uint8 and indices to uint16 where they
    fit, and set Glass to blend. Facade pack images become relative
    URIs into desktop-v3 (shared, not embedded per GLB) and the ORM
    image doubles as occlusionTexture. Deterministic, no geometry
    change."""
    import array as _array
    data = open(path, 'rb').read()
    assert data[:4] == b'glTF'
    jlen = struct.unpack('<I', data[12:16])[0]
    js = json.loads(data[20:20 + jlen])
    rest = data[20 + jlen:]
    blen = struct.unpack('<I', rest[:4])[0]
    bin_data = rest[8:8 + blen]
    for mesh in js.get('meshes', []):
        for prim in mesh['primitives']:
            attrs = prim['attributes']
            if 'COLOR_1' in attrs:
                attrs['COLOR_0'] = attrs.pop('COLOR_1')
    for mat in js.get('materials', []):
        if mat['name'] == 'Glass':
            mat['alphaMode'] = 'BLEND'
            mat['doubleSided'] = True
        if mat['name'] in ('GroundDecal', 'Weathering'):
            mat['alphaMode'] = 'BLEND'
            mat['doubleSided'] = False
        if mat['name'] in MATDEF:
            col = MATDEF[mat['name']][1]
            alpha = MATDEF[mat['name']][7]
            pbr = mat.setdefault('pbrMetallicRoughness', {})
            pbr['baseColorFactor'] = [col[0], col[1], col[2], alpha]
            # Scalar factors multiply the ORM texels; keep them at 1
            # so capture roughness and metalness read as authored.
            if 'metallicRoughnessTexture' in pbr:
                pbr['roughnessFactor'] = 1.0
                pbr['metallicFactor'] = 1.0
                mat['occlusionTexture'] = {
                    'index': pbr['metallicRoughnessTexture']['index'],
                    'strength': 0.34}
    facade_files = set(os.listdir(FACADE)) if os.path.isdir(FACADE) else set()
    for im in js.get('images', []):
        stem = im.get('name', '')
        fname = stem[3:] + '.webp' if stem.startswith('bk-') else ''
        if fname in facade_files:
            im.pop('bufferView', None)
            im['uri'] = FACADE_URI + fname
            im['mimeType'] = 'image/webp' 
    used_acc = set()
    for mesh in js.get('meshes', []):
        for prim in mesh['primitives']:
            used_acc.update(prim['attributes'].values())
            if 'indices' in prim:
                used_acc.add(prim['indices'])
    acc_map = {}
    new_acc = []
    for i, acc in enumerate(js['accessors']):
        if i in used_acc:
            acc_map[i] = len(new_acc)
            new_acc.append(acc)
    for mesh in js.get('meshes', []):
        for prim in mesh['primitives']:
            prim['attributes'] = {k: acc_map[v] for k, v in prim['attributes'].items()}
            if 'indices' in prim:
                prim['indices'] = acc_map[prim['indices']]
    js['accessors'] = new_acc
    color_views = set()
    index_views = set()
    for mesh in js.get('meshes', []):
        for prim in mesh['primitives']:
            if 'COLOR_0' in prim['attributes']:
                color_views.add(js['accessors'][prim['attributes']['COLOR_0']]['bufferView'])
            if 'indices' in prim:
                index_views.add(js['accessors'][prim['indices']]['bufferView'])
    view_users = {}
    for acc in js['accessors']:
        view_users.setdefault(acc['bufferView'], []).append(acc)
    used_views = set(view_users) | {im['bufferView'] for im in js.get('images', [])
                                   if 'bufferView' in im}
    view_map = {}
    new_views = []
    new_bin = bytearray()
    for i, view in enumerate(js['bufferViews']):
        if i not in used_views:
            continue
        start = view.get('byteOffset', 0)
        chunk = bin_data[start:start + view['byteLength']]
        users = view_users.get(i, [])
        if i in color_views and users and all(
                u['componentType'] == 5123 and u['type'] == 'VEC4' for u in users):
            arr = _array.array('H')
            arr.frombytes(chunk[:len(chunk) // 2 * 2])
            chunk = bytes(v >> 8 for v in arr)
            for u in users:
                u['componentType'] = 5121
        elif i in index_views and users and all(
                u['componentType'] == 5125 for u in users):
            arr = _array.array('I')
            arr.frombytes(chunk[:len(chunk) // 4 * 4])
            if not arr or max(arr) < 65536:
                chunk = _array.array('H', arr).tobytes()
                for u in users:
                    u['componentType'] = 5123
        while len(new_bin) % 4:
            new_bin.append(0)
        view_map[i] = len(new_views)
        nv = dict(view)
        nv['byteOffset'] = len(new_bin)
        nv['byteLength'] = len(chunk)
        new_views.append(nv)
        new_bin.extend(chunk)
    for acc in js['accessors']:
        acc['bufferView'] = view_map[acc['bufferView']]
    for im in js.get('images', []):
        if 'bufferView' in im:
            im['bufferView'] = view_map[im['bufferView']]
    js['bufferViews'] = new_views
    js['buffers'][0]['byteLength'] = len(new_bin)
    jb = json.dumps(js, separators=(',', ':')).encode()
    jb += b' ' * ((4 - len(jb) % 4) % 4)
    bb = bytes(new_bin)
    bb += b'\x00' * ((4 - len(bb) % 4) % 4)
    total = 12 + 8 + len(jb) + 8 + len(bb)
    out = b'glTF' + struct.pack('<II', 2, total) + struct.pack('<I', len(jb)) \
        + b'JSON' + jb + struct.pack('<I', len(bb)) + b'BIN\x00' + bb
    open(path, 'wb').write(out)


def _accessor_array(js, bin_data, index):
    acc = js['accessors'][index]
    view = js['bufferViews'][acc['bufferView']]
    start = view.get('byteOffset', 0) + acc.get('byteOffset', 0)
    comp = {5120: 'b', 5121: 'B', 5122: 'h', 5123: 'H', 5125: 'I',
            5126: 'f'}[acc['componentType']]
    ncomp = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}[acc['type']]
    count = acc['count'] * ncomp
    raw = bin_data[start:start + count * struct.calcsize(comp)]
    arr = np.frombuffer(raw, dtype=np.dtype(comp)).astype(np.float64)
    if acc.get('normalized'):
        arr = arr / float(np.iinfo(np.dtype(comp)).max)
    return arr.reshape(-1, ncomp), acc

def validate_glb(path):
    data = open(path, 'rb').read()
    assert data[:4] == b'glTF', path
    assert struct.unpack('<I', data[8:12])[0] == len(data), path
    jlen = struct.unpack('<I', data[12:16])[0]
    js = json.loads(data[20:20 + jlen])
    rest = data[20 + jlen:]
    blen = struct.unpack('<I', rest[:4])[0]
    bin_data = rest[8:8 + blen]
    uv_min, uv_max = 1e9, -1e9
    normal_err = 0.0
    index_ok = True
    finite_ok = True
    for mesh in js.get('meshes', []):
        for prim in mesh['primitives']:
            pos, _ = _accessor_array(js, bin_data,
                                     prim['attributes']['POSITION'])
            finite_ok &= bool(np.isfinite(pos).all())
            if 'TEXCOORD_0' in prim['attributes']:
                uv, _ = _accessor_array(js, bin_data,
                                        prim['attributes']['TEXCOORD_0'])
                finite_ok &= bool(np.isfinite(uv).all())
                uv_min = min(uv_min, float(uv.min()))
                uv_max = max(uv_max, float(uv.max()))
            if 'NORMAL' in prim['attributes']:
                nrm, _ = _accessor_array(js, bin_data,
                                         prim['attributes']['NORMAL'])
                lens = np.linalg.norm(nrm, axis=1)
                normal_err = max(normal_err,
                                 float(np.abs(lens - 1.0).max(initial=0.0)))
            if 'indices' in prim:
                idx, _ = _accessor_array(js, bin_data, prim['indices'])
                index_ok &= bool(idx.max(initial=0) < len(pos))
    tris = 0; prims = 0
    mins = [1e9] * 3; maxs = [-1e9] * 3
    has_uv = has_n = has_c = True
    for mesh in js.get('meshes', []):
        for prim in mesh['primitives']:
            prims += 1
            if 'indices' in prim:
                tris += js['accessors'][prim['indices']]['count'] // 3
            else:
                tris += js['accessors'][prim['attributes']['POSITION']]['count'] // 3
            acc = js['accessors'][prim['attributes']['POSITION']]
            for i in range(3):
                mins[i] = min(mins[i], acc['min'][i]); maxs[i] = max(maxs[i], acc['max'][i])
            has_uv &= 'TEXCOORD_0' in prim['attributes']
            has_n &= 'NORMAL' in prim['attributes']
            has_c &= 'COLOR_0' in prim['attributes']
    images = []
    for im in js.get('images', []):
        if 'uri' in im:
            ext = os.path.normpath(os.path.join(os.path.dirname(path),
                                                im['uri']))
            images.append({"name": im.get('name', '?'),
                           "mime": im.get('mimeType', '?'),
                           "uri": im['uri'],
                           "bytes": os.path.getsize(ext)
                           if os.path.exists(ext) else -1})
        else:
            bv = js['bufferViews'][im['bufferView']]
            images.append({"name": im.get('name', '?'),
                           "mime": im.get('mimeType', '?'),
                           "bytes": bv['byteLength']})
    return {
        "file": os.path.basename(path), "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest()[:16],
        "triangles": tris, "primitives": prims,
        "materials": sorted(m['name'] for m in js.get('materials', [])),
        "normal_textures": sum(1 for m in js.get('materials', [])
                               if 'normalTexture' in m),
        "roughness_textures": sum(
            1 for m in js.get('materials', [])
            if 'metallicRoughnessTexture' in m.get('pbrMetallicRoughness', {})),
        "blend_materials": sorted(m['name'] for m in js.get('materials', [])
                                  if m.get('alphaMode') == 'BLEND'),
        "images": images,
        "image_bytes": sum(i["bytes"] for i in images if "uri" not in i),
        "external_images": sum(1 for i in images if "uri" in i),
        "external_image_bytes": sum(i["bytes"] for i in images
                                    if "uri" in i),
        "bbox_min": [round(v, 2) for v in mins],
        "bbox_max": [round(v, 2) for v in maxs],
        "size_m": [round(maxs[i] - mins[i], 2) for i in range(3)],
        "uv": has_uv, "normals": has_n, "color0": has_c,
        "uv_range": [round(uv_min, 3), round(uv_max, 3)],
        "normal_length_err": round(normal_err, 4),
        "index_ok": index_ok, "finite_ok": finite_ok,
        "material_count": len(js.get('materials', [])),
        "valid": bool(has_uv and has_n and has_c and index_ok
                      and finite_ok and normal_err < 0.02
                      and all(i["bytes"] > 0 for i in images)),
    }

def export_building(name, detail):
    fn, stem = BUILDINGS[name]
    reset_scene()
    variant = 1 if name.endswith("-b") else 2 if name.endswith("-c") else 0
    mats = make_materials(detail, variant)
    builder = fn(detail)
    ob = builder.finalize(stem + f"-lod{detail}", mats)
    bpy.ops.object.select_all(action='DESELECT')
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    os.makedirs(MODELS, exist_ok=True)
    path = os.path.join(MODELS, stem + f"-lod{detail}.glb")
    bpy.ops.export_scene.gltf(filepath=path, export_format='GLB',
                              use_selection=True, export_apply=True,
                              export_yup=True, export_image_format='JPEG',
                              export_jpeg_quality=84)
    fixup_glb(path)
    info = validate_glb(path)
    assert info["valid"], info
    info["builder_triangles"] = builder.tri_count()
    print("METRIC " + json.dumps(info))
    return info

def save_blend():
    reset_scene()
    mats = make_materials(0)
    x, y = -42, 0
    for i, (name, (fn, stem)) in enumerate(BUILDINGS.items()):
        if i == 6:
            x, y = -42, 26
        ob = fn(0).finalize(stem + "-lod0", mats)
        ob.location.x = x
        ob.location.y = y
        x += 17
    path = os.path.join(os.path.dirname(__file__), "building-kit.blend")
    bpy.ops.wm.save_as_mainfile(filepath=path)
    print("BLEND", path, os.path.getsize(path))

# ---------------------------------------------------------------- render
def plain_mat(name, color, rough=0.95, image=None, emission=0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = rough
    if image:
        tex = mat.node_tree.nodes.new("ShaderNodeTexImage")
        tex.image = image
        mix = mat.node_tree.nodes.new("ShaderNodeMixRGB")
        mix.blend_type = 'MULTIPLY'; mix.inputs[0].default_value = 1.0
        mix.inputs[2].default_value = (*color, 1.0)
        mat.node_tree.links.new(tex.outputs["Color"], mix.inputs[1])
        mat.node_tree.links.new(mix.outputs["Color"], bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    if emission:
        bsdf.inputs["Emission Color"].default_value = (*color, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission
    return mat

def ground_plane(name, cx, cy, sx, sy, z, mat, uv_repeat):
    mesh = bpy.data.meshes.new(name)
    verts = [(cx - sx/2, cy - sy/2, z), (cx + sx/2, cy - sy/2, z),
             (cx + sx/2, cy + sy/2, z), (cx - sx/2, cy + sy/2, z)]
    mesh.from_pydata(verts, [], [(0, 1, 2, 3)])
    uv = mesh.uv_layers.new(name="UVMap")
    rx, ry = uv_repeat
    for li, co in zip(mesh.polygons[0].loop_indices,
                      [(0, 0), (rx, 0), (rx, ry), (0, ry)]):
        uv.data[li].uv = co
    mesh.materials.append(mat)
    ob = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(ob)
    return ob

def import_glb(stem, loc=(0, 0, 0), rot_z=0.0, scale=1.0, lod=0):
    path = os.path.join(MODELS, stem + f"-lod{lod}.glb")
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    root = bpy.data.objects.new(stem + "-root", None)
    bpy.context.collection.objects.link(root)
    for o in new:
        if o.parent is None:
            o.parent = root
    root.location = loc
    root.rotation_euler.z = rot_z
    root.scale = (scale, scale, scale)
    return root

def setup_render_scene():
    reset_scene()
    sc = bpy.context.scene
    # sky + sun, late afternoon from front-left
    world = bpy.data.worlds.new("World")
    sc.world = world
    world.use_nodes = True
    nt = world.node_tree
    bg = nt.nodes["Background"]
    # late-afternoon gradient sky; horizon warm, sun disc behind camera
    coord = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.47
    ramp.color_ramp.elements[0].color = (0.98, 0.82, 0.62, 1.0)
    ramp.color_ramp.elements[1].position = 0.63
    ramp.color_ramp.elements[1].color = (0.45, 0.64, 0.85, 1.0)
    el = ramp.color_ramp.elements.new(0.85)
    el.color = (0.24, 0.42, 0.70, 1.0)
    el2 = ramp.color_ramp.elements.new(0.30)
    el2.color = (0.72, 0.68, 0.60, 1.0)
    math_node = nt.nodes.new("ShaderNodeMath")
    math_node.operation = 'MULTIPLY_ADD'
    math_node.inputs[1].default_value = -0.5
    math_node.inputs[2].default_value = 0.5
    nt.links.new(coord.outputs["Normal"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["Z"], math_node.inputs[0])
    nt.links.new(math_node.outputs["Value"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 0.70
    sun_data = bpy.data.lights.new("Sun", 'SUN')
    sun_data.energy = 4.4
    sun_data.color = (1.0, 0.80, 0.60)
    sun_data.angle = math.radians(1.6)
    sun = bpy.data.objects.new("Sun", sun_data)
    bpy.context.collection.objects.link(sun)
    sun.location = (-26, -26, 17)
    direction = Vector((0, 0, 2)) - sun.location
    sun.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
    # ground
    grass = plain_mat("bk-grassmat", (0.86, 0.92, 0.84), 1.0, image=tex_grass(512))
    ground_plane("ground", 0, 18, 280, 240, -0.02, grass, (46, 40))
    # hazy hills backdrop
    hill_mat = plain_mat("bk-hill", (0.33, 0.45, 0.43), 1.0)
    hill2_mat = plain_mat("bk-hill2", (0.43, 0.55, 0.54), 1.0)
    for (hx, hy, hz, r, mat) in [(-58, 66, -7, 46, hill_mat), (38, 78, -9, 58, hill2_mat),
                                 (90, 44, -8, 40, hill_mat), (-98, 34, -6, 38, hill2_mat)]:
        bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16,
                                             radius=r, location=(hx, hy, hz))
        ob = bpy.context.object
        ob.scale = (1.25, 0.8, 0.34)
        ob.data.materials.append(mat)
        for p in ob.data.polygons:
            p.use_smooth = True
    # render settings
    engine = os.environ.get("BK_ENGINE", "CYCLES")
    if engine == "EEVEE":
        sc.render.engine = 'BLENDER_EEVEE'
        try:
            sc.eevee.taa_render_samples = 64
            sc.eevee.use_shadow = True
            sc.eevee.shadow_ray_count = 2
            sc.eevee.shadow_step_count = 6
        except Exception:
            pass
    else:
        sc.render.engine = 'CYCLES' 
    sc.cycles.samples = int(os.environ.get("BK_SAMPLES", "48"))
    sc.cycles.use_denoising = True
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = float(os.environ.get("BK_THRESHOLD", "0.05"))
    sc.cycles.max_bounces = 4
    sc.cycles.diffuse_bounces = 2
    sc.cycles.glossy_bounces = 2
    sc.cycles.transparent_max_bounces = 4
    sc.cycles.caustics_reflective = False
    sc.cycles.caustics_refractive = False
    sc.cycles.use_light_tree = False
    sc.cycles.sample_clamp_indirect = 3.0
    try:
        sc.cycles.use_fast_gi_approximation = True
        sc.cycles.ao_bounces = 1
    except Exception:
        pass
    scale = float(os.environ.get("BK_SCALE", "1.0"))
    sc.render.resolution_x = int(1920 * scale)
    sc.render.resolution_y = int(1080 * scale)
    sc.render.resolution_percentage = 100
    try:
        sc.view_settings.view_transform = 'AgX'
        sc.view_settings.look = 'Medium High Contrast'
    except Exception:
        pass
    sc.view_settings.exposure = 0.05
    return sc

def add_road(cy, width=7.6, length=150, dirt=False, cx=0):
    img = load_project_tex("road-dirt-color.webp" if dirt else "road-asphalt-color.webp",
                           "bk-road", 1024)
    mat = plain_mat("bk-roadmat", (1, 1, 1) if dirt else (0.82, 0.83, 0.85), 0.96, image=img)
    ground_plane("road", cx, cy, length, width, 0.015, mat,
                 (length / 9.0, width / 9.0))
    if not dirt:
        line = plain_mat("bk-line", (0.88, 0.86, 0.80), 0.9)
        for dy in (-width / 2 + 0.35, width / 2 - 0.35):
            ground_plane("edge-line", cx, cy + dy, length, 0.14, 0.03, line, (1, 1))
        for i in range(-14, 15):
            ground_plane("dash", cx + i * 4.6, cy, 2.2, 0.16, 0.03, line, (1, 1))
        conc = plain_mat("bk-sidewalk", (1, 1, 1), 0.95,
                         image=load_project_tex("road-concrete-color.webp", "bk-sw", 512))
        ground_plane("sidewalk", cx, cy + width / 2 + 1.1, length, 2.2, 0.045,
                     conc, (length / 4.0, 0.55))

def set_camera(sc, loc, target, lens=34):
    cam_data = bpy.data.cameras.new("Cam")
    cam_data.lens = lens
    cam_data.clip_end = 500
    cam = bpy.data.objects.new("Cam", cam_data)
    bpy.context.collection.objects.link(cam)
    cam.location = loc
    direction = Vector(target) - Vector(loc)
    cam.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
    sc.camera = cam

def render_to(sc, filename):
    os.makedirs(PREVIEW, exist_ok=True)
    sc.render.filepath = os.path.join(PREVIEW, filename)
    bpy.ops.render.render(write_still=True)
    print("RENDER", sc.render.filepath)

def render_individual(name):
    sc = setup_render_scene()
    _fn, stem = BUILDINGS[name]
    import_glb(stem)
    views = {
        "warehouse": ((17.5, -21, 6.2), (0, -1.5, 3.0), 33),
        "village": ((13.8, -17.4, 5.8), (0, -0.5, 3.2), 34),
        "coffee": ((13.5, -15.5, 4.4), (0, -1.0, 2.5), 34),
        "keeper": ((9.8, -12.5, 4.2), (0, -0.4, 2.9), 34),
        "props": ((9.8, -12.2, 6.0), (0.2, 0, 2.0), 34),
    }
    base = name.split('-')[0]
    loc, target, lens = views[base]
    if base == "warehouse":
        add_road(-14.6)
    elif base == "coffee":
        add_road(-13.4, width=6.4, dirt=True)
    set_camera(sc, loc, target, lens)
    render_to(sc, stem + "-front-three-quarter.png")
    close_views = {
        "warehouse": ((9.0, -14.5, 3.4), (-1.5, -4.0, 2.6), 36),
        "village": ((5.8, -10.0, 2.7), (-0.6, -1.0, 2.7), 36),
        "coffee": ((9.2, -10.5, 2.9), (0.5, -2.2, 2.2), 36),
        "keeper": ((5.4, -8.8, 2.5), (0.2, -0.8, 2.7), 36),
        "props": ((5.8, -7.8, 3.2), (-0.3, -0.2, 1.0), 36),
    }
    if os.environ.get("BK_VIEWS") == "front":
        return
    loc, target, lens = close_views[base]
    set_camera(sc, loc, target, lens)
    render_to(sc, stem + "-close.png")

def render_harbor():
    sc = setup_render_scene()
    import_glb("building-harbor-warehouse", loc=(-5.5, 7.5, 0), rot_z=0.05)
    import_glb("building-village-house", loc=(13.8, 9.0, 0), rot_z=-0.10)
    import_glb("building-props-cluster", loc=(10.8, -2.6, 0), rot_z=0.45, scale=0.92)
    add_road(-9.6)
    set_camera(sc, (17.5, -25, 7.6), (-1.5, 2.5, 2.8), 32)
    render_to(sc, "harbor-street-diorama.png")

def render_village_scene():
    sc = setup_render_scene()
    import_glb("building-coffee-farmhouse", loc=(-8.0, 5.5, 0), rot_z=0.05)
    import_glb("building-village-house", loc=(6.6, 7.0, 0), rot_z=-0.07)
    import_glb("building-keeper-cottage", loc=(16.8, 4.6, 0), rot_z=-0.20)
    import_glb("building-props-cluster", loc=(-17.5, 0.5, 0), rot_z=-0.3, scale=0.9)
    add_road(-8.2, width=6.6, dirt=True)
    set_camera(sc, (1.5, -24.5, 7.0), (2.5, 2.0, 2.5), 32)
    render_to(sc, "village-coffee-diorama.png")

def render_distance():
    """Variant rows at frame distance, the read the gate scores.
    Village row uses LOD1 at about 55 m, coffee row LOD0 at about
    45 m, keeper and warehouse row LOD1. Proof stage only, flat grass
    and one sun, not an in game frame."""
    rows = [
        ("distance-village-row-lod1.png",
         [("building-village-house", -17, 14, 0.04, 1.15),
          ("building-village-house-b", 0, 16, -0.03, 1.22),
          ("building-village-house-c", 17, 14, 0.06, 1.10)], 1,
         (0, -40, 6.5), (0, 8, 3.0)),
        ("distance-coffee-row-lod0.png",
         [("building-coffee-farmhouse", -19, 12, 0.05, 1.10),
          ("building-coffee-farmhouse-b", 0, 14, -0.04, 1.18),
          ("building-coffee-farmhouse-c", 19, 12, 0.03, 1.05)], 0,
         (0, -43, 6.0), (0, 6, 2.6)),
        ("distance-keeper-warehouse-row-lod1.png",
         [("building-keeper-cottage", -24, 12, 0.05, 1.05),
          ("building-keeper-cottage-b", -13, 14, -0.04, 1.12),
          ("building-harbor-warehouse", 6, 16, 0.02, 1.05),
          ("building-harbor-warehouse-b", 27, 15, -0.03, 1.10)], 1,
         (1, -47, 7.0), (1, 8, 3.0)),
    ]
    for filename, items, lod, cam, target in rows:
        sc = setup_render_scene()
        for stem, x, y, rot, scale in items:
            import_glb(stem, loc=(x, y, 0), rot_z=rot, scale=scale, lod=lod)
        add_road(-9.5, width=7.0, dirt=True)
        set_camera(sc, cam, target, 34)
        render_to(sc, filename)

# ---------------------------------------------------------------- main
def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else ["all"]
    mode = argv[0] if argv else "all"
    names = argv[1:]
    if mode == "blend":
        save_blend()
    if mode == "textures":
        reset_scene()
        make_materials(0)
        os.makedirs(PREVIEW, exist_ok=True)
        for im in sorted(bpy.data.images, key=lambda i: i.name):
            if not im.name.startswith("bk-"):
                continue
            im.filepath_raw = os.path.join(PREVIEW, "tex-" + im.name + ".png")
            im.file_format = 'PNG'
            im.save()
            print("TEXTURE", im.name, tuple(im.size),
                  os.path.getsize(im.filepath_raw))
    if mode in ("build", "all"):
        targets = names or list(BUILDINGS)
        for name in targets:
            for detail in (0, 1):
                if name.startswith("props") and detail == 1:
                    continue
                export_building(name, detail)
        if not names:
            save_blend()
    if mode in ("render", "all"):
        targets = names or list(BUILDINGS) + ["harbor", "village-scene",
                                              "distance"]
        for name in targets:
            if name == "distance":
                render_distance()
            elif name == "harbor":
                render_harbor()
            elif name == "village-scene":
                render_village_scene()
            else:
                render_individual(name)
    print("DONE", mode)

main()
