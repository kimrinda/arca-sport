#!/usr/bin/env python3
"""Original procedural texture set for the Arca Sport fidelity slice.

Every pixel is painted by this script: periodic multi-scale value noise,
domain warping, scattered aggregate and stones, strata, furrows, individual
leaves, needles, fronds and blades. No external image, photograph, brand
asset or third party texture is read. Output is deterministic for a given
Pillow and NumPy version because all random streams use fixed seeds.

Writes WebP files plus manifest.json into public/assets/jp-v1/signs and a labeled
contact sheet into the staging folder next to the workspace projects tree.
Normal maps use the OpenGL tangent space convention (green up) expected by
Three.js. Alpha cards are painted with hard leaf silhouettes and dark green
RGB under transparent pixels so alphaTest around 0.38 shows no white fringe.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "public" / "assets" / "jp-v1" / "signs"
WORKSPACE = Path(__file__).resolve().parents[3]
CONTACT = (
    WORKSPACE
    / "your_files"
    / "arca-sport-0.3.0-fidelity-slice-staging"
    / "textures-contact-sheet.jpg"
)
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

REGISTRY: list[dict] = []


# ---------------------------------------------------------------- noise core

def _sample(grid: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    gy, gx = grid.shape
    x = u * gx
    y = v * gy
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    fx = x - x0
    fy = y - y0
    sx = fx * fx * (3.0 - 2.0 * fx)
    sy = fy * fy * (3.0 - 2.0 * fy)
    x0m = x0 % gx
    x1m = (x0 + 1) % gx
    y0m = y0 % gy
    y1m = (y0 + 1) % gy
    top = grid[y0m, x0m] * (1 - sx) + grid[y0m, x1m] * sx
    bot = grid[y1m, x0m] * (1 - sx) + grid[y1m, x1m] * sx
    return top * (1 - sy) + bot * sy


def _coords(w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    u = np.broadcast_to((np.arange(w, dtype=np.float32) / w)[None, :], (h, w)).copy()
    v = np.broadcast_to((np.arange(h, dtype=np.float32) / h)[:, None], (h, w)).copy()
    return u, v


def fbm(w, h, seed, fx, fy=None, octaves=5, gain=0.55, warp=0.0):
    """Periodic value-noise fbm in 0..1. Integer base frequencies tile."""
    fy = fx if fy is None else fy
    rng = np.random.default_rng(seed)
    u, v = _coords(w, h)
    if warp > 0:
        wu = fbm(w, h, seed + 7919, 3, 3, 3)
        wv = fbm(w, h, seed + 104729, 3, 3, 3)
        u = u + (wu - 0.5) * warp
        v = v + (wv - 0.5) * warp
    total = np.zeros((h, w), dtype=np.float32)
    amp, norm = 1.0, 0.0
    for i in range(octaves):
        grid = rng.random((fy * (2 ** i), fx * (2 ** i)), dtype=np.float32)
        total += amp * _sample(grid, u, v)
        norm += amp
        amp *= gain
    total /= norm
    return np.clip((total - 0.5) * 1.25 + 0.5, 0.0, 1.0).astype(np.float32)


def ridged(w, h, seed, fx, fy=None, octaves=5):
    n = fbm(w, h, seed, fx, fy, octaves)
    r = 1.0 - np.abs(2.0 * n - 1.0)
    return (r * r).astype(np.float32)


def ramp(t: np.ndarray, stops) -> np.ndarray:
    xs = [s[0] for s in stops]
    out = np.empty(t.shape + (3,), dtype=np.float32)
    flat = t.ravel()
    for c in range(3):
        ys = [s[1][c] / 255.0 for s in stops]
        out[..., c] = np.interp(flat, xs, ys).reshape(t.shape)
    return out


def mix(a, b, m: np.ndarray) -> np.ndarray:
    b = np.asarray(b, dtype=np.float32)
    if b.ndim == 1:
        b = b / 255.0
    return a * (1.0 - m[..., None]) + b * m[..., None]


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def to_img(arr: np.ndarray) -> Image.Image:
    return Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8), "RGB")


def gray_img(arr: np.ndarray) -> Image.Image:
    g = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(np.stack([g, g, g], axis=-1), "RGB")


def normal_from_height(height: np.ndarray, strength: float) -> Image.Image:
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * strength
    dy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * strength
    nx, ny, nz = -dx, dy, np.ones_like(height)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    rgb = np.stack([nx * inv, ny * inv, nz * inv], axis=-1) * 0.5 + 0.5
    return to_img(rgb)


def normal_at(height, size, strength):
    if height.shape[0] != size:
        height = np.asarray(gray_img(height).resize(
            (size, size), Image.LANCZOS).convert("L")).astype(np.float32) / 255.0
    return normal_from_height(height, strength)


def register(name, img, quality, usage, tileable, alpha=False):
    REGISTRY.append(
        dict(name=name, img=img, quality=quality, usage=usage,
             tileable=tileable, alpha=alpha)
    )


# ------------------------------------------------------------- draw helpers

def wrap_offsets(x, y, w, h, margin):
    ox = [0]
    oy = [0]
    if x < margin:
        ox.append(w)
    if x > w - margin:
        ox.append(-w)
    if y < margin:
        oy.append(h)
    if y > h - margin:
        oy.append(-h)
    return [(a, b) for a in ox for b in oy]


def poly_wrap(draw, pts, w, h, fill):
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    margin = max(abs(p[0] - cx) for p in pts) + max(abs(p[1] - cy) for p in pts) + 2
    for ox, oy in wrap_offsets(cx, cy, w, h, margin):
        draw.polygon([(x + ox, y + oy) for x, y in pts], fill=fill)


def line_wrap(draw, pts, w, h, fill, width=1):
    cx, cy = pts[0]
    margin = max(max(abs(p[0] - cx), abs(p[1] - cy)) for p in pts) + width + 2
    for ox, oy in wrap_offsets(cx, cy, w, h, margin):
        draw.line([(x + ox, y + oy) for x, y in pts], fill=fill, width=width)


def shade(base, f):
    return tuple(int(min(255, max(0, c * f))) for c in base)


def lerp_color(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def scatter_stones(img, height_img, seed, count, rmin, rmax, palette,
                   dark_edge=True):
    """Angular aggregate or talus stones, wrapped so the tile stays seamless."""
    rng = np.random.default_rng(seed)
    w, h = img.size
    d = ImageDraw.Draw(img)
    dh = ImageDraw.Draw(height_img) if height_img is not None else None
    for _ in range(count):
        cx, cy = rng.random() * w, rng.random() * h
        r = rmin + (rmax - rmin) * rng.random() ** 1.6
        n = int(rng.integers(5, 8))
        a0 = rng.random() * math.tau
        pts = []
        for i in range(n):
            a = a0 + i * math.tau / n + (rng.random() - 0.5) * 0.5
            rr = r * (0.65 + 0.5 * rng.random())
            pts.append((cx + math.cos(a) * rr, cy + math.sin(a) * rr * 0.82))
        base = palette[int(rng.integers(0, len(palette)))]
        f = 0.72 + 0.62 * rng.random()
        if dark_edge:
            shadow = [(x + r * 0.16, y + r * 0.22) for x, y in pts]
            poly_wrap(d, shadow, w, h, shade(base, f * 0.52))
        poly_wrap(d, pts, w, h, shade(base, f))
        # lit facet on the upper left of larger stones
        if r > rmin + 2.5:
            facet = [(cx + (x - cx) * 0.55 - r * 0.14,
                      cy + (y - cy) * 0.55 - r * 0.18) for x, y in pts]
            poly_wrap(d, facet, w, h, shade(base, f * 1.16))
        if dh is not None:
            g = int(120 + 110 * rng.random())
            poly_wrap(dh, pts, w, h, (g, g, g))


def crack_walks(img, height_img, seed, count, w, h, color, steps=(14, 42),
                width=2, vertical_bias=0.0):
    rng = np.random.default_rng(seed)
    d = ImageDraw.Draw(img)
    dh = ImageDraw.Draw(height_img) if height_img is not None else None
    for _ in range(count):
        x, y = rng.random() * w, rng.random() * h
        ang = rng.random() * math.tau
        if vertical_bias:
            ang = math.pi / 2 + (rng.random() - 0.5) * vertical_bias
            if rng.random() < 0.5:
                ang += math.pi
        pts = [(x, y)]
        for _s in range(int(rng.integers(*steps))):
            ang += (rng.random() - 0.5) * 0.85
            step = 7 + rng.random() * 15
            x = (x + math.cos(ang) * step) % w
            y = (y + math.sin(ang) * step) % h
            if abs(x - pts[-1][0]) > w / 2 or abs(y - pts[-1][1]) > h / 2:
                line_wrap(d, pts, w, h, color, width)
                if dh is not None:
                    line_wrap(dh, pts, w, h, (28, 28, 28), width + 1)
                pts = [(x, y)]
            else:
                pts.append((x, y))
            if rng.random() < 0.045:  # branch
                bx, by, ba = x, y, ang + (0.7 if rng.random() < 0.5 else -0.7)
                bpts = [(bx, by)]
                for _b in range(int(rng.integers(4, 12))):
                    ba += (rng.random() - 0.5) * 0.7
                    bx = (bx + math.cos(ba) * 9) % w
                    by = (by + math.sin(ba) * 9) % h
                    if abs(bx - bpts[-1][0]) > w / 2 or abs(by - bpts[-1][1]) > h / 2:
                        break
                    bpts.append((bx, by))
                if len(bpts) > 1:
                    line_wrap(d, bpts, w, h, color, max(1, width - 1))
        if len(pts) > 1:
            line_wrap(d, pts, w, h, color, width)
            if dh is not None:
                line_wrap(dh, pts, w, h, (28, 28, 28), width + 1)


def grain_overlay(img, seed, amount=0.10, fx=180):
    w, h = img.size
    n = fbm(w, h, seed, fx, fx, 3)
    arr = np.asarray(img).astype(np.float32) / 255.0
    arr *= (1.0 - amount / 2 + amount * n)[..., None]
    return to_img(arr)


# ------------------------------------------------------------------- asphalt

def make_asphalt():
    S = 2048
    patch = fbm(S, S, 101, 3, 3, 4, warp=0.05)          # large tonal patches
    mottle = fbm(S, S, 102, 14, 14, 5, warp=0.03)
    fine = fbm(S, S, 103, 90, 90, 4)
    tar = smoothstep(0.60, 0.74, fbm(S, S, 104, 2, 2, 3, warp=0.06))
    worn = smoothstep(0.58, 0.78, fbm(S, S, 105, 5, 5, 4, warp=0.04))
    tone = 0.42 * patch + 0.36 * mottle + 0.22 * fine
    arr = ramp(tone, [(0.0, (34, 36, 40)), (0.42, (52, 54, 58)),
                      (0.72, (74, 74, 76)), (1.0, (98, 96, 92))])
    arr = mix(arr, (26, 27, 30), tar * 0.75)             # tar rich repairs
    arr = mix(arr, (104, 100, 92), worn * 0.35)          # polished wear
    # faint brown dust settled in the low spots
    dust = smoothstep(0.62, 0.85, fbm(S, S, 106, 7, 7, 4)) * 0.30
    arr = mix(arr, (96, 84, 66), dust)
    img = to_img(arr)
    height = 0.35 + 0.30 * fine + 0.20 * mottle - 0.18 * tar
    himg = gray_img(height)
    palette = [(82, 80, 77), (66, 68, 72), (92, 86, 76),
               (54, 56, 62), (76, 71, 64), (100, 97, 90)]
    scatter_stones(img, himg, 107, 17000, 2.0, 7.2, palette)
    scatter_stones(img, himg, 108, 520, 7.0, 12.0, palette)
    # sand speckle between aggregate
    rng = np.random.default_rng(109)
    sp = rng.random((S, S), dtype=np.float32)
    a = np.asarray(img).astype(np.float32)
    light = sp > 0.9982
    dark = sp < 0.0035
    a[light] = a[light] * 0.78 + np.array([132, 128, 120]) * 0.22
    a[dark] = a[dark] * 0.45
    img = Image.fromarray(a.astype(np.uint8))
    crack_walks(img, himg, 110, 46, S, S, (22, 22, 24), steps=(16, 48), width=2)
    img = grain_overlay(grain_overlay(img, 111, 0.08, 220), 112, 0.055, 430)
    height = np.asarray(himg.convert("L")).astype(np.float32) / 255.0
    height = 0.55 * height + 0.45 * (0.3 + 0.7 * fine)
    rough = 0.88 - 0.18 * tar - 0.10 * worn + 0.08 * (fine - 0.5)
    register("asphalt-color.webp", img, 98,
             "Road surface color, aggregate and tar repair detail", True)
    register("asphalt-normal.webp",
             normal_at(height, 1024, 3.4),
             95, "Road surface tangent space normal", True)
    register("asphalt-rough.webp",
             gray_img(rough).resize((1024, 1024), Image.LANCZOS),
             92, "Road roughness, smoother tar and polished wear", True)


# --------------------------------------------------------------------- cliff

def make_cliff():
    S = 2048
    u, v = _coords(S, S)
    warp = fbm(S, S, 201, 3, 3, 4)
    strata_v = v + (warp - 0.5) * 0.17 + (fbm(S, S, 212, 9, 3, 3) - 0.5) * 0.06
    layers = 13
    phase = (strata_v * layers) % 1.0
    layer_id = np.floor(strata_v * layers) % layers
    layer_tint = (np.sin(layer_id * 12.9898) * 43758.5453) % 1.0
    face = fbm(S, S, 202, 6, 6, 5, warp=0.05)
    columns = ridged(S, S, 203, 42, 4, 4)               # vertical fractures
    detail = fbm(S, S, 204, 64, 64, 4)
    tone = 0.50 * face + 0.10 * layer_tint + 0.22 * detail + 0.18 * columns
    arr = ramp(tone, [(0.0, (48, 42, 38)), (0.35, (84, 72, 60)),
                      (0.62, (116, 100, 82)), (0.85, (142, 126, 102)),
                      (1.0, (164, 148, 122))])
    # ochre and grey basalt bands alternate through the strata
    ochre = smoothstep(0.55, 0.8, layer_tint) * 0.26
    arr = mix(arr, (150, 110, 74), ochre)
    basalt = smoothstep(0.45, 0.2, layer_tint) * 0.5
    arr = mix(arr, (86, 88, 92), basalt)
    # shadow line under each stratum lip, lit top edge
    lip_shadow = smoothstep(0.10, 0.0, phase) * 0.22
    lip_light = smoothstep(0.86, 1.0, phase) * smoothstep(1.0, 0.97, phase)
    arr = mix(arr, (38, 32, 28), lip_shadow)
    arr = mix(arr, (196, 176, 144), lip_light * 0.30)
    # deep vertical fracture shading
    arr = mix(arr, (34, 30, 28), smoothstep(0.72, 0.96, columns) * 0.78)
    # moss and lichen in damp crevices
    damp = smoothstep(0.58, 0.8, fbm(S, S, 205, 5, 5, 4, warp=0.04))
    moss = damp * smoothstep(0.48, 0.82, columns) * 1.0
    arr = mix(arr, (52, 80, 40), moss)
    lichen = smoothstep(0.80, 0.92, fbm(S, S, 206, 26, 26, 3)) * 0.30
    arr = mix(arr, (158, 162, 132), lichen)
    streak = smoothstep(0.58, 0.85, fbm(S, S, 213, 56, 3, 4)) * 0.42
    arr = mix(arr, (52, 44, 38), streak)          # rain washed vertical stains
    scree = smoothstep(0.62, 0.86, fbm(S, S, 214, 8, 8, 4, warp=0.05)) * 0.4
    arr = mix(arr, (126, 108, 86), scree)         # talus fans over the bands
    img = to_img(arr)
    height = (0.30 + 0.34 * face + 0.22 * (1 - columns)
              + 0.20 * smoothstep(0.0, 0.35, phase) - 0.14 * lip_shadow)
    himg = gray_img(height)
    palette = [(122, 104, 82), (96, 84, 70), (140, 122, 98),
               (82, 80, 80), (108, 92, 72)]
    scatter_stones(img, himg, 207, 4800, 2.0, 8.0, palette)
    scatter_stones(img, himg, 208, 360, 9.0, 22.0, palette)
    crack_walks(img, himg, 209, 84, S, S, (36, 30, 26), steps=(18, 55),
                width=3, vertical_bias=0.9)
    crack_walks(img, himg, 210, 26, S, S, (44, 38, 32), steps=(10, 30), width=2)
    img = grain_overlay(grain_overlay(img, 211, 0.12, 160), 215, 0.05, 400)
    height = np.asarray(himg.convert("L")).astype(np.float32) / 255.0
    height = 0.6 * height + 0.4 * np.clip(height + 0.3 * (detail - 0.5), 0, 1)
    rough = 0.93 - 0.16 * moss - 0.08 * lip_light + 0.12 * (detail - 0.5) + 0.06 * (columns - 0.5)
    register("cliff-color.webp", img, 98,
             "Volcanic cliff strata, fractures, moss and talus color", True)
    register("cliff-normal.webp",
             normal_at(height, 1024, 3.2),
             95, "Cliff tangent space normal, strata lips and fractures", True)
    register("cliff-rough.webp",
             gray_img(rough).resize((1024, 1024), Image.LANCZOS),
             92, "Cliff roughness, damp moss slightly smoother", True)


# -------------------------------------------------------------------- ground

def make_ground():
    S = 2048
    patch = fbm(S, S, 301, 3, 3, 4, warp=0.05)
    mottle = fbm(S, S, 302, 16, 16, 5, warp=0.03)
    fine = fbm(S, S, 303, 110, 110, 3)
    tone = 0.45 * patch + 0.38 * mottle + 0.17 * fine
    arr = ramp(tone, [(0.0, (29, 47, 23)), (0.4, (47, 73, 31)),
                      (0.7, (73, 99, 41)), (1.0, (107, 121, 59))])
    dry = smoothstep(0.60, 0.82, fbm(S, S, 304, 4, 4, 4, warp=0.05))
    arr = mix(arr, (138, 122, 74), dry * 0.68)          # sun dried grass
    dirt = smoothstep(0.62, 0.79, fbm(S, S, 305, 6, 6, 5, warp=0.07))
    arr = mix(arr, (104, 82, 56), dirt * 0.85)          # bare soil
    dirt2 = smoothstep(0.72, 0.88, fbm(S, S, 306, 22, 22, 4))
    arr = mix(arr, (82, 64, 44), dirt2 * dirt * 0.7)
    img = to_img(arr)
    height = 0.45 + 0.3 * mottle - 0.25 * dirt + 0.15 * fine
    himg = gray_img(height)
    palette = [(128, 118, 104), (100, 94, 84), (146, 136, 118), (86, 80, 72)]
    scatter_stones(img, himg, 307, 2600, 2.0, 7.0, palette)
    # individual grass blades, denser and greener away from dirt patches
    rng = np.random.default_rng(308)
    d = ImageDraw.Draw(img)
    dirt_small = np.asarray(Image.fromarray((dirt * 255).astype(np.uint8))
                            .resize((512, 512))).astype(np.float32) / 255
    greens = [(40, 72, 28), (57, 94, 34), (76, 112, 43),
              (99, 126, 56), (128, 136, 74), (34, 60, 25)]
    drawn = 0
    tries = 0
    while drawn < 34000 and tries < 90000:
        tries += 1
        x, y = rng.random() * S, rng.random() * S
        if rng.random() < dirt_small[int(y) // 4, int(x) // 4] * 0.92:
            continue
        ang = -math.pi / 2 + (rng.random() - 0.5) * 1.5
        length = 7 + rng.random() * 15
        bend = (rng.random() - 0.5) * 7
        mx = x + math.cos(ang) * length * 0.55
        my = y + math.sin(ang) * length * 0.55
        tx = x + math.cos(ang) * length + bend
        ty = y + math.sin(ang) * length
        col = greens[int(rng.integers(0, len(greens)))]
        col = shade(col, 0.75 + 0.55 * rng.random())
        line_wrap(d, [(x, y), (mx, my), (tx, ty)], S, S, col,
                  3 if rng.random() < 0.3 else 2)
        drawn += 1
    # clover and tiny wildflowers
    for _ in range(1500):
        x, y = rng.random() * S, rng.random() * S
        r = 2.5 + rng.random() * 3.5
        col = shade((54, 100, 46), 0.8 + 0.5 * rng.random())
        for k in range(3):
            a = k * math.tau / 3 + rng.random()
            cx, cy = x + math.cos(a) * r, y + math.sin(a) * r
            for ox, oy in wrap_offsets(cx, cy, S, S, r * 2):
                d.ellipse([cx - r + ox, cy - r + oy, cx + r + ox, cy + r + oy],
                          fill=col)
    for _ in range(420):
        x, y = rng.random() * S, rng.random() * S
        col = [(238, 236, 220), (240, 206, 92), (226, 170, 196)][
            int(rng.integers(0, 3))]
        r = 2.2 + rng.random() * 2.4
        for ox, oy in wrap_offsets(x, y, S, S, 8):
            d.ellipse([x - r + ox, y - r + oy, x + r + ox, y + r + oy], fill=col)
    img = grain_overlay(grain_overlay(img, 309, 0.07, 240), 310, 0.05, 430)
    height = np.asarray(himg.convert("L")).astype(np.float32) / 255.0
    height = 0.5 * height + 0.5 * np.clip(0.35 + 0.65 * fine - 0.3 * dirt, 0, 1)
    register("ground-color.webp", img, 98,
             "Grass and soil ground color with blades, clover and stones", True)
    register("ground-normal.webp",
             normal_at(height, 1024, 2.8),
             95, "Ground tangent space normal", True)


# ---------------------------------------------------------------------- bark

def make_bark():
    S = 1024
    u, v = _coords(S, S)
    warp = fbm(S, S, 401, 4, 2, 3)
    furrow = ridged(S, S, 402, 30, 3, 4)                # vertical ridges
    plates = fbm(S, S, 403, 18, 5, 4, warp=0.02)
    detail = fbm(S, S, 404, 90, 40, 3)
    tone = 0.42 * furrow + 0.34 * plates + 0.24 * detail
    arr = ramp(tone, [(0.0, (40, 30, 22)), (0.38, (78, 58, 40)),
                      (0.68, (112, 86, 60)), (1.0, (146, 118, 88))])
    grey = smoothstep(0.6, 0.85, fbm(S, S, 405, 5, 3, 3)) * 0.45
    arr = mix(arr, (122, 116, 106), grey)                # weathered grey bark
    arr = mix(arr, (26, 19, 14), smoothstep(0.82, 0.98, furrow) * 0.0
              + smoothstep(0.30, 0.05, furrow) * 0.55)  # deep furrow shadow
    moss = smoothstep(0.64, 0.85, fbm(S, S, 406, 6, 6, 4)) * \
        smoothstep(0.5, 0.2, furrow) * 0.7
    arr = mix(arr, (58, 88, 42), moss)
    img = to_img(arr)
    height = 0.25 + 0.55 * furrow + 0.2 * plates
    himg = gray_img(height)
    # elongated bark plates with lit left edge and dark right crack
    rng = np.random.default_rng(407)
    d = ImageDraw.Draw(img)
    dh = ImageDraw.Draw(himg)
    for _ in range(620):
        cx, cy = rng.random() * S, rng.random() * S
        wdt = 8 + rng.random() * 16
        lng = 95 + rng.random() * 195
        lean = (rng.random() - 0.5) * 14
        pts = [(cx - wdt / 2, cy - lng / 2), (cx + wdt / 2, cy - lng / 2 + 8),
               (cx + wdt / 2 + lean, cy + lng / 2),
               (cx - wdt / 2 + lean, cy + lng / 2 - 8)]
        base = [(104, 78, 54), (88, 64, 44), (118, 92, 64),
                (98, 76, 54)][int(rng.integers(0, 4))]
        f = 0.75 + 0.55 * rng.random()
        poly_wrap(d, [(x + 3, y + 4) for x, y in pts], S, S, shade(base, f * 0.4))
        poly_wrap(d, pts, S, S, shade(base, f))
        line_wrap(d, [pts[0], pts[3]], S, S, shade(base, f * 1.35), 3)
        g = int(140 + 90 * rng.random())
        poly_wrap(dh, pts, S, S, (g, g, g))
    crack_walks(img, himg, 408, 34, S, S, (30, 21, 15), steps=(10, 30),
                width=2, vertical_bias=0.45)
    img = grain_overlay(grain_overlay(img, 409, 0.10, 200), 410, 0.05, 360)
    height = np.asarray(himg.convert("L")).astype(np.float32) / 255.0
    height = 0.62 * height + 0.38 * np.clip(0.2 + 0.8 * furrow, 0, 1)
    register("bark-color.webp", img, 97,
             "Tree bark color, vertical plates, furrows and moss", True)
    register("bark-normal.webp",
             normal_at(height, 512, 3.0),
             95, "Bark tangent space normal", True)


# ---------------------------------------------------------------------- roof

def make_roof():
    S = 1024
    img = Image.new("RGB", (S, S), (70, 52, 44))
    d = ImageDraw.Draw(img)
    rng = np.random.default_rng(501)
    row_h, tile_w = 64, 128
    palette = [(138, 82, 62), (126, 70, 54), (148, 92, 70),
               (116, 64, 50), (132, 84, 64), (112, 76, 62)]
    for row in range(S // row_h + 1):
        y0 = row * row_h
        offset = (row % 2) * tile_w // 2
        for col in range(-1, S // tile_w + 1):
            x0 = col * tile_w + offset
            base = palette[int(rng.integers(0, len(palette)))]
            f = 0.8 + 0.42 * rng.random()
            # barrel tile shading across its width, shadow at the row lip
            for x in range(tile_w):
                t = x / tile_w
                shadef = f * (0.62 + 0.55 * math.sin(math.pi * min(1, t * 1.06)))
                d.line([(x0 + x, y0), (x0 + x, y0 + row_h + 14)],
                       fill=shade(base, shadef))
            d.rectangle([x0, y0 + row_h + 6, x0 + tile_w, y0 + row_h + 15],
                        fill=shade(base, f * 0.38))
            d.line([(x0 + 3, y0), (x0 + 3, y0 + row_h + 12)],
                   fill=shade(base, f * 0.42), width=9)
            d.line([(x0 + tile_w // 2, y0), (x0 + tile_w // 2, y0 + row_h + 10)],
                   fill=shade(base, f * 1.34), width=7)
            for gy in range(16):
                d.line([(x0, y0 + row_h - 2 + gy), (x0 + tile_w, y0 + row_h - 2 + gy)],
                       fill=shade(base, f * (0.78 - 0.035 * gy)))
            if rng.random() < 0.10:  # mossy tile
                mx, my = x0 + rng.random() * tile_w, y0 + rng.random() * row_h
                for _ in range(16):
                    px, py = mx + (rng.random() - 0.5) * 44, my + (rng.random() - 0.5) * 30
                    r = 2 + rng.random() * 5
                    d.ellipse([px - r, py - r, px + r, py + r],
                              fill=shade((74, 104, 52), 0.7 + 0.6 * rng.random()))
    # grime streaks running down the slope
    for _ in range(240):
        x, y = rng.random() * S, rng.random() * S
        ln = 30 + rng.random() * 130
        line_wrap(d, [(x, y), (x + (rng.random() - 0.5) * 8, y + ln)], S, S,
                  (66, 50, 42), 3)
    img = grain_overlay(grain_overlay(img, 502, 0.13, 150), 503, 0.06, 320)
    register("roof-color.webp", img, 97,
             "Weathered clay barrel tile roof color", True)


# --------------------------------------------------------------- alpha cards

def leaf(draw, cx, cy, ang, length, width, color, vein=True):
    ca, sa = math.cos(ang), math.sin(ang)
    px, py = -sa, ca
    tip = (cx + ca * length, cy + sa * length)
    base = (cx - ca * length * 0.32, cy - sa * length * 0.32)
    pts = []
    for t, wdt in [(0.0, 0.0), (0.25, 0.85), (0.55, 1.0), (0.82, 0.55), (1.0, 0.0)]:
        bx = base[0] + (tip[0] - base[0]) * t
        by = base[1] + (tip[1] - base[1]) * t
        pts.append((bx + px * width * wdt, by + py * width * wdt))
    for t, wdt in [(0.82, 0.55), (0.55, 1.0), (0.25, 0.85)]:
        bx = base[0] + (tip[0] - base[0]) * t
        by = base[1] + (tip[1] - base[1]) * t
        pts.append((bx - px * width * wdt, by - py * width * wdt))
    rgba = draw.im.mode == "RGBA"
    draw.polygon(pts, fill=color + (255,) if rgba else color)
    if vein and length > 24:
        vein_col = shade(color, 0.62)
        draw.line([base, tip], fill=vein_col + (255,) if rgba else vein_col,
                  width=2)


def finish_alpha(img: Image.Image, seed: int) -> Image.Image:
    """Crisp alphaTest edge, dark leaf RGB under transparency, no white fringe."""
    arr = np.asarray(img).astype(np.float32)
    alpha = Image.fromarray(arr[..., 3].astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(0.7))
    a = np.asarray(alpha).astype(np.float32)
    a = np.clip((a - 34.0) * 1.55, 0, 255)
    blurred = np.asarray(img.convert("RGB").filter(
        ImageFilter.GaussianBlur(9))).astype(np.float32)
    rgb = arr[..., :3]
    rows = np.linspace(0.0, 1.0, img.height, dtype=np.float32)[:, None]
    rgb = rgb * (1.0 - 0.26 * rows ** 1.6)[..., None]  # interior occlusion
    hole = a < 8
    rgb[hole] = blurred[hole] * 0.55 + np.array([24, 42, 20]) * 0.45
    out = np.dstack([rgb, a]).astype(np.uint8)
    return Image.fromarray(out, "RGBA")


def leaf_cluster_card(seed, centers, leaves_per, leaf_len, palette,
                      branch_color=(74, 56, 40), branch_from=None,
                      flowers=0, berries=0):
    S = 1024
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    rng = np.random.default_rng(seed)
    if branch_from:
        for (cx, cy, _r) in centers:
            mx = (branch_from[0] + cx) / 2 + (rng.random() - 0.5) * 90
            my = (branch_from[1] + cy) / 2 + (rng.random() - 0.5) * 60
            d.line([branch_from, (mx, my), (cx, cy)],
                   fill=branch_color + (255,), width=13)
            d.line([branch_from, (mx, my), (cx, cy)],
                   fill=shade(branch_color, 1.3) + (255,), width=5)
    # three depth passes: shadow interior, mid tone, backlit rim highlights
    passes = [(0.42, 1.18, 0.0), (0.38, 1.0, 0.45), (0.20, 0.8, 1.0)]
    for pi, (frac, size_f, light_f) in enumerate(passes):
        for (cx, cy, r) in centers:
            count = int(leaves_per * frac)
            for _ in range(count):
                a = rng.random() * math.tau
                rr = r * math.sqrt(rng.random())
                if pi == 2:
                    rr = r * (0.62 + 0.38 * rng.random())  # rim leaves
                x = cx + math.cos(a) * rr
                y = cy + math.sin(a) * rr * 0.86
                if pi == 2 and y > cy + r * 0.35 and rng.random() < 0.6:
                    continue  # backlight favors the top and sides
                ang = a + (rng.random() - 0.5) * 1.7
                length = leaf_len * size_f * (0.65 + 0.7 * rng.random())
                t = np.clip(light_f * 0.75 + rng.random() * 0.45
                            - (y - (cy - r)) / (2.4 * r), 0, 1)
                idx = t * (len(palette) - 1)
                lo = int(math.floor(idx))
                hi = min(lo + 1, len(palette) - 1)
                col = lerp_color(palette[lo], palette[hi], idx - lo)
                col = shade(col, 0.85 + 0.35 * rng.random())
                leaf(d, x, y, ang, length, length * 0.30, col)
    for _ in range(flowers):
        cx, cy, r = centers[int(rng.integers(0, len(centers)))]
        a, rr = rng.random() * math.tau, r * math.sqrt(rng.random())
        x, y = cx + math.cos(a) * rr, cy + math.sin(a) * rr * 0.86
        col = [(244, 238, 222), (240, 198, 210), (248, 220, 130)][
            int(rng.integers(0, 3))]
        for k in range(5):
            pa = k * math.tau / 5
            px, py = x + math.cos(pa) * 6, y + math.sin(pa) * 6
            d.ellipse([px - 5, py - 5, px + 5, py + 5], fill=col + (255,))
        d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(232, 178, 64, 255))
    for _ in range(berries):
        cx, cy, r = centers[int(rng.integers(0, len(centers)))]
        a, rr = rng.random() * math.tau, r * (0.4 + 0.6 * rng.random())
        x, y = cx + math.cos(a) * rr, cy + math.sin(a) * rr * 0.86
        for _b in range(4):
            px, py = x + (rng.random() - 0.5) * 18, y + (rng.random() - 0.5) * 18
            d.ellipse([px - 5, py - 5, px + 5, py + 5],
                      fill=(168, 44, 40, 255))
            d.ellipse([px - 2, py - 3, px + 1, py], fill=(226, 120, 104, 255))
    return finish_alpha(img, seed)


def make_canopy():
    rng = np.random.default_rng(601)
    centers = [(512, 470, 300)]
    for i in range(11):
        a = i * math.tau / 11 + rng.random() * 0.4
        rr = 190 + rng.random() * 170
        centers.append((512 + math.cos(a) * rr,
                        470 + math.sin(a) * rr * 0.80,
                        120 + rng.random() * 95))
    palette = [(19, 39, 21), (31, 63, 27), (49, 91, 35),
               (79, 119, 47), (121, 147, 67), (166, 176, 97)]
    img = leaf_cluster_card(602, centers, 420, 40, palette,
                            branch_from=(512, 1010), flowers=10)
    register("canopy-alpha.webp", img, 98,
             "Broadleaf canopy alpha card, layered leaves and backlit rim",
             False, alpha=True)


def make_shrub():
    rng = np.random.default_rng(701)
    centers = [(512, 600, 330)]
    for i in range(9):
        a = math.pi + i * math.pi / 8 + (rng.random() - 0.5) * 0.3
        rr = 210 + rng.random() * 130
        centers.append((512 + math.cos(a) * rr,
                        620 + math.sin(a) * rr * 0.72,
                        105 + rng.random() * 80))
    centers.append((512, 430, 190))
    palette = [(18, 38, 22), (30, 62, 29), (47, 88, 37),
               (74, 114, 47), (113, 140, 66), (156, 168, 95)]
    img = leaf_cluster_card(702, centers, 380, 30, palette,
                            branch_from=(512, 1020), flowers=30, berries=14)
    register("shrub-alpha.webp", img, 98,
             "Shrub alpha card, small leaves, flowers and berries",
             False, alpha=True)


def make_pine():
    S = 1024
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    rng = np.random.default_rng(801)
    # trunk with bark streaks, visible below the lowest whorl
    d.polygon([(492, 1024), (532, 1024), (520, 180), (504, 180)],
              fill=(84, 62, 44, 255))
    for _ in range(60):
        x = 496 + rng.random() * 32
        y = 240 + rng.random() * 760
        d.line([(x, y), (x + (rng.random() - 0.5) * 6, y + 40 + rng.random() * 90)],
               fill=shade((84, 62, 44), 0.55 + 0.8 * rng.random()) + (255,),
               width=3)
    palette = [(17, 37, 27), (25, 57, 35), (37, 79, 45),
               (59, 105, 59), (95, 131, 77)]
    tiers = 10
    for tier in range(tiers):
        t = tier / (tiers - 1)              # 0 top, 1 bottom
        y_base = 120 + t * 700
        reach = 90 + t * 360
        branches = 5
        for side in (-1, 1):
            for b in range(branches):
                bt = b / (branches - 1)
                length = reach * (0.55 + 0.55 * bt) * (0.85 + 0.3 * rng.random())
                droop = 46 + 90 * t + rng.random() * 40
                x0, y0 = 512 + (rng.random() - 0.5) * 34, y_base + (rng.random() - 0.5) * 26
                pts = []
                for s_i in range(9):
                    s = s_i / 8
                    pts.append((x0 + side * length * s,
                                y0 - 34 * math.sin(s * math.pi * 0.7)
                                + droop * s * s))
                d.line(pts, fill=(70, 52, 38, 255), width=6)
                # needle sprays along the branch, denser and longer near tip
                for s_i in range(26):
                    s = 0.12 + 0.88 * s_i / 25
                    bx = x0 + side * length * s
                    by = y0 - 34 * math.sin(s * math.pi * 0.7) + droop * s * s
                    for _n in range(7):
                        ang = (0.5 + rng.random() * 1.15) * (1 if rng.random() < 0.72 else -0.55)
                        if side < 0:
                            ang = math.pi - ang
                        nl = (26 + 44 * s) * (0.7 + 0.6 * rng.random())
                        tipx = bx + math.cos(ang) * nl
                        tipy = by + math.sin(ang) * nl + nl * 0.22
                        light = np.clip(s * 0.7 + rng.random() * 0.5
                                        - t * 0.25, 0, 1)
                        idx = light * (len(palette) - 1)
                        lo = int(math.floor(idx))
                        hi = min(lo + 1, len(palette) - 1)
                        col = lerp_color(palette[lo], palette[hi], idx - lo)
                        col = shade(col, 0.82 + 0.4 * rng.random())
                        d.line([(bx, by), (tipx, tipy)], fill=col + (255,),
                               width=3)
                if rng.random() < 0.4:  # hanging cone
                    cx, cy = pts[-2][0], pts[-2][1] + 16
                    d.ellipse([cx - 11, cy - 20, cx + 11, cy + 20],
                              fill=(112, 78, 48, 255))
                    for k in range(5):
                        yy = cy - 14 + k * 8
                        d.arc([cx - 10, yy - 6, cx + 10, yy + 8], 15, 165,
                              fill=(74, 50, 30, 255), width=3)
    # leader shoot at the top
    for _ in range(240):
        a = -math.pi / 2 + (rng.random() - 0.5) * 1.9
        nl = 34 + rng.random() * 66
        bx, by = 512 + (rng.random() - 0.5) * 26, 128 + rng.random() * 40
        col = shade(palette[int(rng.integers(1, 5))], 0.85 + 0.4 * rng.random())
        d.line([(bx, by), (bx + math.cos(a) * nl, by + math.sin(a) * nl)],
               fill=col + (255,), width=3)
    register("pine-alpha.webp", finish_alpha(img, 802), 98,
             "Pine alpha card, whorled needle sprays, cones and trunk",
             False, alpha=True)


def make_palm():
    S = 1024
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    rng = np.random.default_rng(901)
    cx, cy = 512, 470
    palette = [(23, 58, 29), (36, 82, 35), (56, 106, 43),
               (88, 130, 56), (132, 150, 75)]
    fronds = []
    for i in range(15):
        t = i / 14
        ang = math.radians(-178 + t * 176) + (rng.random() - 0.5) * 0.16
        length = 400 + rng.random() * 90 - abs(t - 0.5) * 90
        fronds.append((ang, length, False))
    fronds.append((math.radians(38), 295, True))    # dry lower fronds
    fronds.append((math.radians(142), 295, True))
    fronds.sort(key=lambda f: -abs(math.sin(f[0])))  # upright fronds last
    for ang, length, dry in fronds:
        droop = 66 + 128 * abs(math.cos(ang))
        pts = []
        for s_i in range(21):
            s = s_i / 20
            pts.append((cx + math.cos(ang) * length * s,
                        cy + math.sin(ang) * length * s + droop * s * s))
        stem = (150, 124, 74) if dry else (96, 110, 58)
        d.line(pts, fill=stem + (255,), width=7)
        for s_i in range(3, 56):
            s = s_i / 56
            bx = cx + math.cos(ang) * length * s
            by = cy + math.sin(ang) * length * s + droop * s * s
            tangent = math.atan2(math.sin(ang) * length + 2 * droop * s,
                                 math.cos(ang) * length)
            leaf_len = (150 * math.sin(math.pi * min(1, s * 1.12)) + 26) \
                * (0.85 + 0.3 * rng.random())
            for side in (-1, 1):
                la = tangent + side * (0.92 - 0.25 * s) \
                    + (rng.random() - 0.5) * 0.22
                mx = bx + math.cos(la) * leaf_len * 0.55
                my = by + math.sin(la) * leaf_len * 0.55
                tx = bx + math.cos(la) * leaf_len
                ty = by + math.sin(la) * leaf_len + leaf_len * 0.30
                if dry:
                    col = shade((168, 138, 78), 0.75 + 0.5 * rng.random())
                else:
                    light = np.clip(s * 0.55 + rng.random() * 0.55, 0, 1)
                    idx = light * (len(palette) - 1)
                    lo = int(math.floor(idx))
                    hi = min(lo + 1, len(palette) - 1)
                    col = shade(lerp_color(palette[lo], palette[hi], idx - lo),
                                0.82 + 0.4 * rng.random())
                d.line([(bx, by), (mx, my)], fill=col + (255,), width=6)
                d.line([(mx, my), (tx, ty)], fill=shade(col, 1.08) + (255,),
                       width=4)
    # crown shaft and coconuts
    d.polygon([(cx - 26, cy + 6), (cx + 26, cy + 6), (cx + 15, cy + 120),
               (cx - 15, cy + 120)], fill=(104, 128, 70, 255))
    for dx, dy, r in [(-38, 34, 30), (6, 48, 34), (44, 28, 28), (-6, 12, 26)]:
        d.ellipse([cx + dx - r, cy + dy - r, cx + dx + r, cy + dy + r],
                  fill=(122, 102, 58, 255))
        d.ellipse([cx + dx - r * 0.55, cy + dy - r * 0.7,
                   cx + dx + r * 0.1, cy + dy - r * 0.05],
                  fill=(164, 142, 88, 255))
    register("palm-alpha.webp", finish_alpha(img, 902), 98,
             "Palm crown alpha card, feather fronds and coconuts",
             False, alpha=True)


def make_grass():
    S = 512
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    rng = np.random.default_rng(1001)
    palette = [(28, 58, 24), (42, 80, 30), (61, 102, 38),
               (88, 124, 51), (126, 142, 72), (160, 158, 96)]
    # back layer pale and tall, front layer darker and shorter
    for layer, (count, hmin, hmax, light) in enumerate(
            [(420, 300, 500, 0.55), (520, 210, 420, 0.3), (460, 120, 300, 0.0)]):
        for _ in range(count):
            x = rng.random() * S
            height = hmin + rng.random() * (hmax - hmin)
            bend = (rng.random() - 0.5) * 130
            wdt = 3.2 + rng.random() * 3.6
            pts_l, pts_r = [], []
            for s_i in range(7):
                s = s_i / 6
                bx = x + bend * s * s
                by = S - height * s
                w_here = wdt * (1 - s) ** 0.8
                pts_l.append((bx - w_here, by))
                pts_r.append((bx + w_here, by))
            t = np.clip(light + rng.random() * 0.55, 0, 1)
            idx = t * (len(palette) - 1)
            lo = int(math.floor(idx))
            hi = min(lo + 1, len(palette) - 1)
            col = shade(lerp_color(palette[lo], palette[hi], idx - lo),
                        0.82 + 0.4 * rng.random())
            d.polygon(pts_l + pts_r[::-1], fill=col + (255,))
            if rng.random() < 0.032:  # seed head
                tx, ty = x + bend, S - height
                d.line([(tx, ty + 26), (tx, ty - 8)],
                       fill=shade((196, 176, 110), 0.85 + 0.3 * rng.random())
                       + (255,), width=3)
                for k in range(7):
                    yy = ty - 6 + k * 5
                    d.ellipse([tx - 5, yy - 4, tx + 5, yy + 4],
                               fill=shade((210, 188, 120),
                                          0.8 + 0.4 * rng.random()) + (255,))
    register("grass-alpha.webp", finish_alpha(img, 1002), 98,
             "Grass tuft alpha card, tapered blades and seed heads",
             False, alpha=True)


# -------------------------------------------------------------------- facade

def make_facade():
    W, H = 2048, 1024
    img = Image.new("RGB", (W, H), (226, 214, 192))
    d = ImageDraw.Draw(img)
    rng = np.random.default_rng(1101)
    # plaster mottling and hairline cracks
    plaster = fbm(W, H, 1102, 8, 4, 5, warp=0.03)
    arr = ramp(plaster, [(0.0, (204, 188, 162)), (0.5, (228, 216, 194)),
                         (1.0, (242, 234, 216))])
    img = to_img(arr)
    d = ImageDraw.Draw(img)
    crack_walks(img, None, 1103, 22, W, H, (176, 160, 138),
                steps=(8, 26), width=2)
    d = ImageDraw.Draw(img)
    timber = (92, 64, 42)
    timber_dark = (66, 44, 28)
    # stone base course
    d.rectangle([0, 856, W, H], fill=(128, 118, 104))
    for row in range(3):
        y0 = 856 + row * 56
        x = -int(rng.random() * 120)
        while x < W:
            wdt = 150 + rng.random() * 170
            base = [(138, 128, 112), (118, 108, 96), (150, 138, 118),
                    (108, 102, 94)][int(rng.integers(0, 4))]
            f = 0.82 + 0.36 * rng.random()
            d.rounded_rectangle([x + 5, y0 + 5, x + wdt - 5, y0 + 51],
                                radius=14, fill=shade(base, f))
            d.line([(x + 12, y0 + 10), (x + wdt - 16, y0 + 10)],
                   fill=shade(base, f * 1.22), width=4)
            x += wdt
    # roof trim band at the top: fascia, rafter tails and tile lip
    d.rectangle([0, 0, W, 58], fill=(150, 84, 58))
    for x in range(0, W, 64):
        d.arc([x - 4, -34, x + 68, 66], 0, 180, fill=(112, 60, 42), width=9)
        d.arc([x + 2, -28, x + 62, 60], 0, 180, fill=(176, 104, 72), width=6)
    d.rectangle([0, 58, W, 96], fill=timber_dark)
    for x in range(40, W, 128):
        d.rectangle([x, 62, x + 34, 118], fill=timber)  # rafter tails
        d.rectangle([x, 110, x + 34, 118], fill=timber_dark)
    d.rectangle([0, 118, W, 140], fill=timber)
    # timber frame: posts, rails and diagonal braces
    posts = [24, 470, 930, 1390, 1964]
    for x in posts:
        d.rectangle([x, 140, x + 60, 856], fill=timber)
        d.line([(x + 8, 140), (x + 8, 856)], fill=shade(timber, 1.3), width=5)
        d.line([(x + 52, 140), (x + 52, 856)], fill=timber_dark, width=6)
    d.rectangle([0, 470, W, 522], fill=timber)
    d.line([(0, 478), (W, 478)], fill=shade(timber, 1.28), width=5)
    d.rectangle([0, 806, W, 856], fill=timber)
    for bx, by, dx, dy in [(84, 522, 190, 190), (470, 522, -190, 190),
                           (1450, 522, 190, 190), (1964, 522, -190, 190),
                           (84, 470, 170, -170), (1964, 470, -170, -170)]:
        d.line([(bx, by), (bx + dx, by + dy)], fill=timber, width=40)
        d.line([(bx, by), (bx + dx, by + dy)], fill=shade(timber, 1.22), width=11)
    # wood grain on the beams
    beam_zones = [(x, 140, x + 60, 856) for x in posts] + \
        [(0, 118, W, 140), (0, 470, W, 522), (0, 806, W, 856)]
    for _ in range(900):
        zx0, zy0, zx1, zy1 = beam_zones[int(rng.integers(0, len(beam_zones)))]
        x = zx0 + rng.random() * (zx1 - zx0)
        y = zy0 + rng.random() * max(10, zy1 - zy0 - 60)
        ln = 24 + rng.random() * 70
        if zx1 - zx0 > zy1 - zy0:
            d.line([(x, y), (x + ln, y + (rng.random() - 0.5) * 5)],
                   fill=shade(timber, 0.7 + 0.6 * rng.random()), width=2)
        else:
            d.line([(x, y), (x + (rng.random() - 0.5) * 5, y + ln)],
                   fill=shade(timber, 0.7 + 0.6 * rng.random()), width=2)
    def window(cx, cy, wdt, hgt, shutter=True):
        x0, y0, x1, y1 = cx - wdt // 2, cy - hgt // 2, cx + wdt // 2, cy + hgt // 2
        if shutter:
            for sx0, sx1 in [(x0 - 108, x0 - 14), (x1 + 14, x1 + 108)]:
                d.rectangle([sx0, y0 - 6, sx1, y1 + 6], fill=(74, 104, 84))
                for yy in range(y0 + 14, y1 - 8, 26):
                    d.line([(sx0 + 8, yy), (sx1 - 8, yy + 10)],
                           fill=(52, 78, 62), width=7)
                d.rectangle([sx0, y0 - 6, sx1, y0 + 16], fill=(88, 120, 98))
                d.rectangle([sx0, y1 - 16, sx1, y1 + 6], fill=(60, 86, 70))
        d.rectangle([x0 - 16, y0 - 16, x1 + 16, y1 + 16], fill=(240, 234, 218))
        d.rectangle([x0 - 16, y1 + 16, x1 + 16, y1 + 34], fill=(214, 204, 182))
        # glass: sky gradient, distant hill, curtain edges, diagonal sheen
        for yy in range(y0, y1):
            t = (yy - y0) / hgt
            col = lerp_color((168, 198, 220), (86, 116, 128), t)
            d.line([(x0, yy), (x1, yy)], fill=col)
        hill = [(x0, y1 - hgt * 0.30)]
        for i in range(9):
            hill.append((x0 + wdt * i / 8,
                         y1 - hgt * (0.30 + 0.13 * math.sin(i * 1.7 + cx))))
        hill += [(x1, y1), (x0, y1)]
        d.polygon(hill, fill=(96, 128, 96))
        for side in (0, 1):
            for i in range(6):
                xx = x0 + i * 13 if side == 0 else x1 - i * 13
                d.line([(xx, y0), (xx + (10 if side == 0 else -10), y1)],
                       fill=(238, 228, 206) if i % 2 else (216, 202, 176),
                       width=11)
        d.polygon([(x0 + wdt * 0.22, y1), (x0 + wdt * 0.52, y0),
                   (x0 + wdt * 0.72, y0), (x0 + wdt * 0.42, y1)],
                  fill=(226, 240, 248))
        # muntins
        d.rectangle([cx - 7, y0, cx + 7, y1], fill=(240, 234, 218))
        d.rectangle([x0, cy - 7, x1, cy + 7], fill=(240, 234, 218))
        d.rectangle([x0, y0, x1, y0 + 10], fill=(248, 244, 230))
        # flower box under the sill
        d.rectangle([x0 - 6, y1 + 34, x1 + 6, y1 + 74], fill=(104, 72, 46))
        for _ in range(90):
            fx = x0 + rng.random() * wdt
            fy = y1 + 22 + rng.random() * 26
            leaf(d, fx, fy, -math.pi / 2 + (rng.random() - 0.5) * 1.6,
                 20 + rng.random() * 16, 7,
                 shade((66, 118, 52), 0.75 + 0.6 * rng.random()), vein=False)
        for _ in range(26):
            fx = x0 + rng.random() * wdt
            fy = y1 + 18 + rng.random() * 24
            col = [(214, 84, 84), (240, 220, 150), (238, 238, 232)][
                int(rng.integers(0, 3))]
            d.ellipse([fx - 6, fy - 6, fx + 6, fy + 6], fill=col)
        # damp streak below the sill
        for _ in range(12):
            sx = x0 + rng.random() * wdt
            d.line([(sx, y1 + 78), (sx, y1 + 78 + 40 + rng.random() * 90)],
                   fill=(196, 180, 154), width=5)
    window(730, 330, 250, 250)
    window(1690, 330, 250, 250)
    window(280, 640, 210, 230, shutter=False)
    window(1730, 640, 210, 230, shutter=False)
    # plank door with iron hardware, small glazed top and lantern
    dx0, dy0, dx1, dy1 = 1010, 330, 1310, 856
    d.rectangle([dx0 - 22, dy0 - 22, dx1 + 22, dy1], fill=(240, 234, 218))
    for i in range(5):
        px0 = dx0 + i * 60
        base = shade((96, 128, 96), 0.82 + 0.3 * rng.random())
        d.rectangle([px0, dy0, px0 + 58, dy1], fill=base)
        for _ in range(26):
            gx = px0 + 6 + rng.random() * 46
            gy = dy0 + rng.random() * 480
            d.line([(gx, gy), (gx + (rng.random() - 0.5) * 5,
                                gy + 40 + rng.random() * 110)],
                   fill=shade(base, 0.72 + 0.55 * rng.random()), width=2)
    d.rectangle([dx0, dy0 + 150, dx1, dy0 + 196], fill=(80, 108, 80))
    d.rectangle([dx0, dy1 - 120, dx1, dy1 - 74], fill=(80, 108, 80))
    d.line([(dx0 + 6, dy1 - 80), (dx1 - 6, dy0 + 202)], fill=(80, 108, 80),
           width=40)
    # glazed door light
    d.rectangle([dx0 + 74, dy0 + 30, dx1 - 74, dy0 + 132], fill=(150, 186, 208))
    d.polygon([(dx0 + 104, dy0 + 132), (dx0 + 160, dy0 + 30),
               (dx0 + 196, dy0 + 30), (dx0 + 140, dy0 + 132)],
              fill=(222, 238, 246))
    d.rectangle([dx0 + 74, dy0 + 30, dx1 - 74, dy0 + 132],
                outline=(240, 234, 218), width=10)
    d.line([(dx0 + 150, dy0 + 30), (dx0 + 150, dy0 + 132)],
           fill=(240, 234, 218), width=8)
    for yy in (dy0 + 170, dy1 - 100):  # strap hinges
        d.rectangle([dx0, yy, dx0 + 150, yy + 18], fill=(44, 42, 44))
        d.ellipse([dx0 + 2, yy - 4, dx0 + 28, yy + 22], fill=(58, 56, 58))
    d.ellipse([dx1 - 76, 596, dx1 - 28, 644], outline=(40, 38, 40), width=9)
    d.ellipse([dx1 - 62, 582, dx1 - 42, 602], fill=(40, 38, 40))
    # wall lantern beside the door
    lx, ly = 1420, 420
    d.line([(lx - 60, ly - 70), (lx, ly - 70), (lx, ly - 40)],
           fill=(44, 42, 44), width=9)
    d.polygon([(lx - 34, ly - 40), (lx + 34, ly - 40), (lx + 24, ly + 44),
               (lx - 24, ly + 44)], fill=(246, 206, 130))
    d.polygon([(lx - 34, ly - 40), (lx + 34, ly - 40), (lx + 24, ly + 44),
               (lx - 24, ly + 44)], outline=(44, 42, 44), width=7)
    d.polygon([(lx - 42, ly - 40), (lx + 42, ly - 40), (lx, ly - 78)],
              fill=(44, 42, 44))
    # climbing vine in the left corner
    vx, vy = 120, 856
    for _ in range(46):
        vy -= 12 + rng.random() * 16
        vx += (rng.random() - 0.38) * 44
        vx = max(30, min(330, vx))
        d.line([(vx, vy + 26), (vx, vy)], fill=(84, 70, 48), width=5)
        for _l in range(7):
            leaf(d, vx + (rng.random() - 0.5) * 90, vy + (rng.random() - 0.5) * 44,
                 rng.random() * math.tau, 26 + rng.random() * 22, 10,
                 shade((62, 112, 50), 0.7 + 0.65 * rng.random()), vein=False)
        if vy < 180:
            break
    weather = np.asarray(img).astype(np.float32) / 255.0
    streak = fbm(W, H, 1105, 46, 3, 4)
    weather *= (0.90 + 0.16 * streak)[..., None]
    grime = fbm(W, H, 1106, 6, 3, 4, warp=0.03)
    weather = mix(weather, (112, 98, 80), smoothstep(0.58, 0.85, grime) * 0.28)
    rows = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
    weather *= (1.0 - 0.20 * smoothstep(0.72, 1.0, rows))[..., None]
    eaves = np.exp(-((rows * H - 150.0) / 64.0) ** 2) * 0.30
    weather *= (1.0 - eaves)[..., None]           # shadow cast by the roof lip
    gray = weather.mean(axis=-1, keepdims=True)
    weather = weather * 0.88 + gray * 0.12
    img = grain_overlay(grain_overlay(to_img(weather), 1104, 0.07, 170), 1107, 0.045, 380)
    register("facade-color.webp", img, 98,
             "Cottage facade atlas, plaster, timber frame, windows and door",
             False)


# ------------------------------------------------------------------ tirewall

def make_tirewall():
    W, H = 1024, 512
    img = Image.new("RGB", (W, H), (52, 50, 48))
    d = ImageDraw.Draw(img)
    rng = np.random.default_rng(1201)
    # packed dirt behind the tires
    dirt = fbm(W, H, 1202, 10, 5, 4)
    img = to_img(ramp(dirt, [(0.0, (58, 50, 42)), (0.55, (92, 80, 64)),
                             (1.0, (122, 106, 84))]))
    d = ImageDraw.Draw(img)
    radius, step = 76, 128
    rows = [(80, 0), (208, 64), (336, 0), (464, 64)]
    for ri, (cy, offset) in enumerate(rows):
        for i in range(-1, W // step + 1):
            cx = i * step + offset
            painted = (ri == 0 and i % 2 == 0)
            red = (ri == 0 and i % 2 == 1)
            for ox in (0, -W, W):
                x = cx + ox
                if x < -radius or x > W + radius:
                    continue
                # contact shadow
                d.ellipse([x - radius, cy - radius + 12, x + radius,
                           cy + radius + 12], fill=(30, 27, 24))
                base = shade((38, 38, 42), 0.8 + 0.45 * rng.random())
                d.ellipse([x - radius, cy - radius, x + radius, cy + radius],
                          fill=base)
                # tread blocks around the circumference
                for k in range(28):
                    a = k * math.tau / 28 + ri * 0.11
                    tx, ty = x + math.cos(a) * (radius - 7), cy + math.sin(a) * (radius - 7)
                    d.line([(tx - math.sin(a) * 9, ty + math.cos(a) * 9),
                            (tx + math.sin(a) * 9, ty - math.cos(a) * 9)],
                           fill=shade(base, 1.45), width=7)
                # sidewall rings and lettering ticks
                d.ellipse([x - 56, cy - 56, x + 56, cy + 56],
                          outline=shade(base, 1.7), width=5)
                d.ellipse([x - 44, cy - 44, x + 44, cy + 44],
                          outline=shade(base, 0.62), width=4)
                for k in range(18):
                    a = k * math.tau / 18
                    tx, ty = x + math.cos(a) * 50, cy + math.sin(a) * 50
                    d.line([(tx, ty), (x + math.cos(a) * 55,
                                       cy + math.sin(a) * 55)],
                           fill=shade(base, 1.9), width=3)
                if painted or red:
                    col = (232, 230, 224) if painted else (178, 52, 44)
                    d.arc([x - radius + 4, cy - radius + 4, x + radius - 4,
                           cy + radius - 4], 205, 335, fill=col, width=17)
                    for _ in range(26):  # paint worn through
                        a = math.radians(205 + rng.random() * 130)
                        px = x + math.cos(a) * (radius - 12)
                        py = cy + math.sin(a) * (radius - 12)
                        d.ellipse([px - 4, py - 3, px + 4, py + 3], fill=base)
                # rim well
                d.ellipse([x - 34, cy - 34, x + 34, cy + 34], fill=(24, 24, 27))
                d.ellipse([x - 34, cy - 34, x + 34, cy + 34],
                          outline=shade(base, 2.0), width=4)
                d.ellipse([x - 20, cy - 20, x + 20, cy + 20], fill=(66, 68, 72))
                for k in range(5):
                    a = k * math.tau / 5 + 0.4
                    hx, hy = x + math.cos(a) * 12, cy + math.sin(a) * 12
                    d.ellipse([hx - 4, hy - 4, hx + 4, hy + 4], fill=(30, 30, 33))
                # dust settled on the lower half
                for _ in range(40):
                    a = rng.random() * math.pi
                    rr = 40 + rng.random() * 34
                    px, py = x + math.cos(a) * rr, cy + math.sin(a) * rr
                    d.ellipse([px - 3, py - 2, px + 3, py + 2],
                              fill=shade((128, 110, 86), 0.7 + 0.6 * rng.random()))
    img = grain_overlay(img, 1203, 0.09, 200)
    register("tirewall-color.webp", img, 97,
             "Stacked tire barrier color, painted top row, repeats horizontally",
             False)


# ----------------------------------------------------------------- sign atlas

def fit_font(text, max_w, start=120):
    size = start
    while size > 18:
        font = ImageFont.truetype(FONT_BOLD, size)
        box = font.getbbox(text)
        if box[2] - box[0] <= max_w:
            return font
        size -= 6
    return ImageFont.truetype(FONT_BOLD, 18)


def board(d, box, bg, border, rng, radius=18):
    x0, y0, x1, y1 = box
    d.rounded_rectangle([x0 + 6, y0 + 10, x1 + 6, y1 + 10], radius=radius,
                        fill=(34, 32, 30))
    d.rounded_rectangle(box, radius=radius, fill=bg, outline=border, width=10)
    for bx, by in [(x0 + 30, y0 + 30), (x1 - 30, y0 + 30),
                   (x0 + 30, y1 - 30), (x1 - 30, y1 - 30)]:
        d.ellipse([bx - 9, by - 9, bx + 9, by + 9], fill=(96, 98, 100))
        d.ellipse([bx - 4, by - 5, bx + 3, by + 2], fill=(168, 170, 172))
        d.line([(bx, by + 9), (bx + (rng.random() - 0.5) * 8, by + 44)],
               fill=(120, 84, 58), width=5)  # rust weep


def center_text(d, cx, cy, text, font, fill):
    box = d.textbbox((0, 0), text, font=font)
    d.text((cx - (box[2] - box[0]) / 2 - box[0],
            cy - (box[3] - box[1]) / 2 - box[1]), text, font=font, fill=fill)


def arrow(d, cx, cy, length, direction, color, width=26):
    x1 = cx + direction * length / 2
    x0 = cx - direction * length / 2
    d.line([(x0, cy), (x1 - direction * 44, cy)], fill=color, width=width)
    d.polygon([(x1, cy), (x1 - direction * 78, cy - 52),
               (x1 - direction * 78, cy + 52)], fill=color)


def chevrons(d, box, count, color, bg):
    x0, y0, x1, y1 = box
    d.rectangle(box, fill=bg)
    step = (x1 - x0) / count
    for i in range(count):
        cx = x0 + step * (i + 0.5)
        wdt, hgt = step * 0.62, (y1 - y0) * 0.34
        cy = (y0 + y1) / 2
        for sign in (1,):
            pts = [(cx - wdt / 2, cy - hgt), (cx + wdt / 2, cy),
                   (cx - wdt / 2, cy + hgt), (cx - wdt / 2 + wdt * 0.42, cy + hgt),
                   (cx + wdt / 2 - wdt * 0.42, cy),
                   (cx - wdt / 2 + wdt * 0.42, cy - hgt)]
            d.polygon(pts, fill=color)


def make_signs():
    W, H = 2048, 1024
    img = Image.new("RGB", (W, H), (58, 56, 52))
    d = ImageDraw.Draw(img)
    rng = np.random.default_rng(1301)
    teal, cream, ink = (18, 84, 88), (244, 240, 226), (26, 28, 30)
    amber = (242, 178, 36)
    # Row 1: place board, lighthouse direction, hairpin warning, speed roundel
    board(d, (24, 24, 664, 488), teal, cream, rng)
    center_text(d, 344, 150, "KARANG", fit_font("KARANG", 540, 132), cream)
    center_text(d, 344, 282, "SELATAN", fit_font("SELATAN", 540, 132), cream)
    for i in range(3):  # wave lines
        pts = [(90 + x * 10, 392 + i * 26 + math.sin(x * 0.55 + i) * 9)
               for x in range(52)]
        d.line(pts, fill=(126, 196, 198), width=8)
    board(d, (688, 24, 1328, 488), cream, teal, rng)
    # lighthouse pictogram
    lx, ly = 830, 120
    for i, col in enumerate([(196, 62, 52), cream, (196, 62, 52), cream]):
        ty = ly + 74 + i * 62
        wdt = 44 + i * 11
        d.polygon([(lx - wdt, ty + 62), (lx + wdt, ty + 62),
                   (lx + wdt - 9, ty), (lx - wdt + 9, ty)], fill=col,
                  outline=ink)
    d.rectangle([lx - 34, ly + 30, lx + 34, ly + 76], fill=ink)
    d.polygon([(lx - 46, ly + 32), (lx + 46, ly + 32), (lx, ly - 18)], fill=ink)
    d.ellipse([lx - 16, ly + 40, lx + 16, ly + 68], fill=(250, 214, 110))
    for sign in (-1, 1):
        d.polygon([(lx + sign * 40, ly + 54), (lx + sign * 116, ly + 14),
                   (lx + sign * 116, ly + 90)], fill=(250, 226, 150))
    d.ellipse([lx - 16, ly + 40, lx + 16, ly + 68], fill=(250, 214, 110))
    center_text(d, 1110, 190, "LIGHT-", fit_font("LIGHT-", 330, 104), teal)
    center_text(d, 1110, 300, "HOUSE", fit_font("HOUSE", 330, 104), teal)
    arrow(d, 1110, 416, 300, 1, teal)
    board(d, (1352, 24, 1736, 488), amber, ink, rng)
    center_text(d, 1544, 116, "HAIRPIN", fit_font("HAIRPIN", 320, 92), ink)
    chevrons(d, (1392, 196, 1696, 356), 2, ink, amber)
    center_text(d, 1544, 424, "300 m", fit_font("300 m", 260, 88), ink)
    board(d, (1760, 24, 2024, 488), cream, ink, rng)
    d.ellipse([1792, 74, 1992, 274], fill=cream, outline=(196, 52, 44), width=30)
    center_text(d, 1892, 176, "40", fit_font("40", 150, 116), ink)
    center_text(d, 1892, 356, "SLOW", fit_font("SLOW", 200, 76), ink)
    center_text(d, 1892, 432, "AHEAD", fit_font("AHEAD", 200, 64), ink)
    # Row 2: chevron panel, kilometer boards, hairpin left, place direction
    board(d, (24, 536, 792, 1000), ink, amber, rng)
    chevrons(d, (64, 596, 752, 940), 3, amber, ink)
    for i, km in enumerate(["KM 1", "KM 2"]):
        x0 = 816 + i * 272
        board(d, (x0, 536, x0 + 248, 1000), cream, teal, rng)
        center_text(d, x0 + 124, 660, "KM", fit_font("KM", 170, 110), teal)
        center_text(d, x0 + 124, 850, km.split()[1],
                    fit_font(km.split()[1], 150, 190), ink)
        d.rectangle([x0 + 34, 724, x0 + 214, 738], fill=teal)
    board(d, (1384, 536, 1736, 1000), amber, ink, rng)
    center_text(d, 1560, 628, "HAIRPIN", fit_font("HAIRPIN", 300, 84), ink)
    d.arc([1454, 706, 1666, 918], 90, 360, fill=ink, width=34)
    d.polygon([(1454, 812), (1408, 740), (1518, 748)], fill=ink)
    board(d, (1760, 536, 2024, 1000), teal, cream, rng)
    center_text(d, 1892, 640, "KARANG", fit_font("KARANG", 220, 62), cream)
    center_text(d, 1892, 716, "SELATAN", fit_font("SELATAN", 220, 62), cream)
    arrow(d, 1892, 864, 190, -1, cream, width=22)
    # weathering: grime, scratches, faded patches
    grime = fbm(W, H, 1302, 12, 6, 4)
    arr = np.asarray(img).astype(np.float32) / 255.0
    arr *= (0.88 + 0.20 * grime)[..., None]
    img = to_img(arr)
    d = ImageDraw.Draw(img)
    for _ in range(260):
        x, y = rng.random() * W, rng.random() * H
        ang = rng.random() * math.tau
        ln = 14 + rng.random() * 90
        col = (210, 204, 188) if rng.random() < 0.5 else (70, 66, 60)
        d.line([(x, y), (x + math.cos(ang) * ln, y + math.sin(ang) * ln)],
               fill=col, width=2)
    img = grain_overlay(img, 1303, 0.06, 260)
    register("sign-atlas.webp", img, 98,
             "Original road sign atlas, place, lighthouse, hairpin, chevrons, "
             "kilometer boards", False)


# ------------------------------------------------------------ carbon and lamp

def make_carbon():
    S, cell = 512, 16
    img = Image.new("RGB", (S, S), (18, 18, 20))
    d = ImageDraw.Draw(img)
    rng = np.random.default_rng(1401)
    for gy in range(S // cell):
        for gx in range(S // cell):
            horizontal = (gx + gy) % 2 == 0  # 2 by 2 twill checker of tows
            x0, y0 = gx * cell, gy * cell
            f = 0.9 + 0.2 * rng.random()
            for i in range(cell):
                t = i / cell
                glow = math.sin(math.pi * t) ** 1.4
                col = shade((52, 54, 60), f * (0.35 + 1.15 * glow))
                if horizontal:
                    d.line([(x0, y0 + i), (x0 + cell, y0 + i)], fill=col)
                else:
                    d.line([(x0 + i, y0), (x0 + i, y0 + cell)], fill=col)
            # fiber striations along the tow
            for _ in range(9):
                off = rng.random() * cell
                col = shade((86, 90, 100), 0.6 + 0.7 * rng.random())
                if horizontal:
                    d.line([(x0, y0 + off), (x0 + cell, y0 + off)], fill=col)
                else:
                    d.line([(x0 + off, y0), (x0 + off, y0 + cell)], fill=col)
            d.rectangle([x0, y0, x0 + cell - 1, y0 + cell - 1],
                        outline=(10, 10, 12), width=2)
    register("carbon-color.webp", img, 97,
             "Carbon fiber 2 by 2 twill color for aero trim", True)


def make_lamp():
    S = 512
    img = Image.new("RGB", (S, S), (16, 17, 20))
    d = ImageDraw.Draw(img)
    rng = np.random.default_rng(1501)
    d.rounded_rectangle([18, 58, 494, 454], radius=64, fill=(26, 28, 33),
                        outline=(74, 78, 86), width=5)
    # reflector facets behind the projectors
    for _ in range(420):
        x, y = 40 + rng.random() * 432, 80 + rng.random() * 352
        r = 8 + rng.random() * 22
        col = shade((120, 130, 142), 0.35 + 0.9 * rng.random())
        d.polygon([(x, y - r), (x + r, y + r * 0.7), (x - r, y + r * 0.7)],
                  fill=col)
    def projector(cx, cy, r):
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(20, 22, 26),
                  outline=(150, 158, 168), width=6)
        for rr, col in [(0.82, (70, 84, 100)), (0.62, (112, 132, 152)),
                        (0.42, (168, 192, 214)), (0.24, (226, 240, 250))]:
            d.ellipse([cx - r * rr, cy - r * rr, cx + r * rr, cy + r * rr],
                      fill=col)
        for k in range(12):  # lens fluting
            a = k * math.tau / 12
            d.line([(cx + math.cos(a) * r * 0.3, cy + math.sin(a) * r * 0.3),
                    (cx + math.cos(a) * r * 0.8, cy + math.sin(a) * r * 0.8)],
                   fill=(140, 162, 184), width=4)
        d.ellipse([cx - r * 0.34, cy - r * 0.52, cx - r * 0.02, cy - r * 0.2],
                  fill=(252, 254, 255))
    projector(168, 238, 104)
    projector(352, 238, 82)
    # daytime running light strip and amber indicator
    d.rounded_rectangle([52, 92, 460, 128], radius=18, fill=(214, 232, 246))
    for x in range(76, 452, 34):
        d.ellipse([x - 11, 97, x + 11, 123], fill=(248, 252, 255))
    d.rounded_rectangle([52, 384, 460, 428], radius=20, fill=(196, 110, 28))
    for x in range(60, 452, 26):
        d.line([(x, 388), (x + 12, 424)], fill=(238, 156, 52), width=8)
    # glass sheen and screws
    sheen = Image.new("RGB", (S, S), (0, 0, 0))
    sd = ImageDraw.Draw(sheen)
    sd.polygon([(150, 454), (318, 58), (378, 58), (210, 454)],
               fill=(46, 54, 64))
    img = Image.fromarray(np.clip(
        np.asarray(img).astype(np.int16) + np.asarray(sheen).astype(np.int16),
        0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    for bx, by in [(52, 92), (460, 92), (52, 420), (460, 420)]:
        d.ellipse([bx - 10, by - 10, bx + 10, by + 10], fill=(140, 146, 154))
        d.line([(bx - 6, by), (bx + 6, by)], fill=(70, 74, 80), width=4)
    register("lamp-lens.webp", img, 97,
             "Headlamp lens color, twin projectors, DRL and indicator", False)


# --------------------------------------------------------------------- output

def save_all():
    OUT.mkdir(parents=True, exist_ok=True)
    CONTACT.parent.mkdir(parents=True, exist_ok=True)
    files = []
    total = 0
    megapixels = 0.0
    for entry in REGISTRY:
        img, name = entry["img"], entry["name"]
        path = OUT / name
        kwargs = dict(format="WEBP", quality=entry["quality"], method=6)
        if entry["alpha"]:
            kwargs["alpha_quality"] = 100
        img.save(path, **kwargs)
        data = path.read_bytes()
        total += len(data)
        megapixels += img.width * img.height / 1e6
        files.append({
            "name": name,
            "width": img.width,
            "height": img.height,
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "usage": entry["usage"],
            "tileable": entry["tileable"],
            "alpha": entry["alpha"],
        })
        print(f"{name:24s} {img.width}x{img.height}  {len(data)/1024:9.1f} KiB")
    manifest = {
        "generator": "tools/generate_slice_textures.py",
        "license": "Original procedural artwork for Arca Sport",
        "totalBytes": total,
        "totalMegapixels": round(megapixels, 3),
        "files": files,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"TOTAL {total} bytes ({total/1e6:.2f} MB), {megapixels:.2f} MP, "
          f"{len(files)} files")
    make_contact_sheet()
    print(f"contact sheet: {CONTACT}")


def make_contact_sheet():
    cols, cell_w, cell_h = 5, 600, 470
    rows = math.ceil(len(REGISTRY) / cols)
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (24, 25, 28))
    d = ImageDraw.Draw(sheet)
    font = ImageFont.truetype(FONT_BOLD, 27)
    small = ImageFont.truetype(FONT_REG, 22)
    for i, entry in enumerate(REGISTRY):
        cx, cy = (i % cols) * cell_w, (i // cols) * cell_h
        img = entry["img"].copy()
        img.thumbnail((cell_w - 28, cell_h - 96), Image.LANCZOS)
        # checkerboard behind alpha cards, sky gradient behind canopy types
        bg = Image.new("RGB", img.size, (96, 140, 180))
        bd = ImageDraw.Draw(bg)
        if entry["alpha"]:
            for yy in range(0, img.height, 24):
                for xx in range(0, img.width, 24):
                    if (xx // 24 + yy // 24) % 2:
                        bd.rectangle([xx, yy, xx + 24, yy + 24],
                                     fill=(70, 110, 150))
            bg.paste(img, (0, 0), img)
        else:
            bg = img.convert("RGB")
        sheet.paste(bg, (cx + (cell_w - img.width) // 2, cy + 12))
        label = entry["name"]
        d.text((cx + 16, cy + cell_h - 76), label, font=font,
               fill=(240, 240, 238))
        meta = f"{entry['img'].width}x{entry['img'].height}"
        meta += "  tileable" if entry["tileable"] else ""
        meta += "  alpha" if entry["alpha"] else ""
        d.text((cx + 16, cy + cell_h - 40), meta, font=small,
               fill=(168, 172, 178))
    sheet.save(CONTACT, quality=88)


def main():
    make_asphalt()
    make_cliff()
    make_ground()
    make_bark()
    make_canopy()
    make_pine()
    make_palm()
    make_shrub()
    make_grass()
    make_facade()
    make_roof()
    make_tirewall()
    make_signs()
    make_carbon()
    make_lamp()
    save_all()


if __name__ == "__main__":
    main()
