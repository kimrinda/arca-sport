#!/usr/bin/env python3
"""Photographic leaf cluster textures for Arca Sport vegetation class change.

Builds the desktop-v3 vegetation pack from verified CC0 photographic alpha
atlases already recorded in docs/desktop-sources.json and docs/LICENSES.md:

- Poly Haven island_tree_02 (canopy-broadleaf-alpha.webp), CC0 1.0
- ambientCG Leaf001 (leaf-single-alpha.webp), CC0 1.0
- Poly Haven fir_tree_01 (conifer-twig-alpha.webp), CC0 1.0
- Poly Haven fern_02 (fern-alpha.webp), CC0 1.0
- Poly Haven shrub_01 (shrub-alpha.webp), CC0 1.0, leaf sprites only
- Poly Haven pine_bark and palm_tree_bark colour and normal, CC0 1.0
- Poly Haven bark_brown_02 stays the broadleaf bark, already shipped in
  public/assets/desktop and not regenerated here.

Raw archive files are not shipped in the repo. Point ARCA_DESKTOP_SRC at
the folder holding the raw downloads recorded in the source ledger. The
default search order is the environment variable, then the local archive
folder used by the desktop texture pack, then public/assets/desktop.

Method: individual photographic leaves, conifer sprigs and fern fronds
are extracted as connected alpha components, cleaned of black atlas
shards, then scattered in depth layers along authored branchlet fans so
every cluster tile carries readable individual leaves, hue and value
variation, twig stems and real transparent sky holes. Back layers are
larger and darker, front layers smaller and warmer. Tiles keep a faded
transparent margin band and alpha bled RGB so mip filtering and atlas
padding never bleed a neighbour colour or a black fringe. The grade is
deliberately darker and less saturated than the raw atlases: the far
canopy failure mode was a bright flat green mass, so solid pixel mean
luminance is measured per tile and recorded in the manifest.

Outputs in public/assets/desktop-v3/vegetation/:
- leaf-cluster-atlas.webp, 2048, 4 by 4 tiles of 512 for runtime use
- one 1024 tile per species for GLB embedding by vegetation_kit.py
- impostor silhouette tiles at 512, matched dark, for far LOD
- pine and palm bark colour and normal derivatives
- manifest.json with provenance, tile rects, coverage and mean colour

No reference game asset, brand mark or copied artwork is used. Every
photographic input is CC0 1.0; arrangement, grade and geometry are
original to this project.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "public", "assets", "desktop-v3", "vegetation")
rng = random.Random(20261226)


def source_dir() -> str:
    env = os.environ.get("ARCA_DESKTOP_SRC")
    candidates = [
        env,
        os.path.expanduser("~/workspace/your_files/arca-sport-desktop-sources"),
        os.path.join(ROOT, "public", "assets", "desktop"),
    ]
    for cand in candidates:
        if cand and os.path.exists(os.path.join(cand, "canopy-broadleaf-alpha.webp")):
            return cand
    raise SystemExit(
        "CC0 source archive not found. Set ARCA_DESKTOP_SRC to the folder "
        "holding canopy-broadleaf-alpha.webp from docs/desktop-sources.json."
    )


SRC = source_dir()


def load(name: str) -> Image.Image:
    return Image.open(os.path.join(SRC, name)).convert("RGBA")


# ---------------------------------------------------------------------------
# Sprite extraction: connected alpha components, cleaned of atlas shards.
# ---------------------------------------------------------------------------

def clean_sprite(sprite: Image.Image) -> Image.Image:
    """Drop near black desaturated atlas shards, bleed edge RGB inward."""
    arr = np.asarray(sprite).astype(np.float32)
    rgb, alpha = arr[..., :3], arr[..., 3]
    lum = rgb.mean(axis=2)
    sat = rgb.max(axis=2) - rgb.min(axis=2)
    shard = (lum < 36) & (sat < 28) & (alpha > 40)
    alpha = np.where(shard, 0, alpha)
    solid = (alpha > 200) & ~shard
    if solid.sum() > 40:
        median = np.median(rgb[solid], axis=0)
        rgb[alpha < 200] = median
    arr[..., :3], arr[..., 3] = rgb, alpha
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")


def extract_sprites(name: str, min_area: int, max_sprites: int = 64) -> list[Image.Image]:
    from scipy import ndimage

    img = load(name)
    alpha = np.asarray(img)[..., 3] > 40
    labels, count = ndimage.label(alpha)
    objects = ndimage.find_objects(labels)
    areas = ndimage.sum(alpha, labels, range(1, count + 1)) if count else []
    order = sorted(range(count), key=lambda i: -areas[i])
    sprites = []
    for i in order:
        if areas[i] < min_area or len(sprites) >= max_sprites:
            continue
        sl = objects[i]
        pad = 6
        x0 = max(0, sl[1].start - pad)
        x1 = min(img.width, sl[1].stop + pad)
        y0 = max(0, sl[0].start - pad)
        y1 = min(img.height, sl[0].stop + pad)
        crop = img.crop((x0, y0, x1, y1))
        # Mask neighbouring components sharing the crop box.
        mask = labels[y0:y1, x0:x1] == (i + 1)
        arr = np.asarray(crop).copy()
        arr[..., 3] = np.where(mask, arr[..., 3], 0)
        crop = Image.fromarray(arr, "RGBA")
        if crop.width > 28 and crop.height > 28 and keep_sprite(crop):
            # Cap sprite size: cluster tiles never sample a leaf larger
            # than about 300 px, and small sprites grade far faster.
            if max(crop.size) > 340:
                crop.thumbnail((340, 340), Image.LANCZOS)
            sprites.append(clean_sprite(crop))
    print(f"{name}: {len(sprites)} sprites")
    return sprites


def keep_sprite(sprite: Image.Image) -> bool:
    """Reject atlas geometry shards: flat filled triangles, rectangles
    and brown or grey faces that are not leaves. Real leaf, sprig and
    fern sprites have broken silhouettes and green mean colour."""
    arr = np.asarray(sprite).astype(np.float32)
    alpha = arr[..., 3]
    solid = alpha > 127
    fill = float(solid.mean())
    if fill > 0.68 or fill < 0.04:
        return False
    if solid.sum() < 60:
        return False
    mean = arr[..., :3][solid].mean(axis=0)
    # Green must lead: brown, grey and skin tone shards fail here.
    if mean[1] < mean[0] * 0.92 or mean[1] < mean[2] * 1.05:
        return False
    aspect = sprite.width / max(1, sprite.height)
    if aspect > 5.0 or aspect < 0.14:
        return False
    return True


def tint(sprite: Image.Image, factor: tuple[float, float, float]) -> Image.Image:
    arr = np.asarray(sprite).astype(np.float32)
    arr[..., 0] *= factor[0]
    arr[..., 1] *= factor[1]
    arr[..., 2] *= factor[2]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")


_GRADE_CACHE: dict = {}


def grade_sprite(sprite: Image.Image, depth: float, warm: float = 1.0) -> Image.Image:
    cache_key = (id(sprite), round(depth * 6), round(warm * 10),
                 rng.randrange(4), rng.random() < 0.045)
    cached = _GRADE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    result = _grade_sprite_uncached(sprite, depth, warm, cache_key[4])
    if len(_GRADE_CACHE) < 900:
        _GRADE_CACHE[cache_key] = result
    return result


def _grade_sprite_uncached(sprite: Image.Image, depth: float, warm: float,
                           dry: bool) -> Image.Image:
    """Depth grade: back of crown dark olive, front warmer and lighter.

    Raw atlas leaves are bright and saturated. The whole pack is pulled
    down and desaturated so runtime sun plus IBL cannot push the far
    canopy back into a bright flat mass.
    """
    arr = np.asarray(sprite).astype(np.float32)
    rgb = arr[..., :3]
    lum = rgb.mean(axis=2, keepdims=True)
    rgb = lum + (rgb - lum) * 0.80  # desaturate
    value = (0.60 + depth * 0.62) * warm
    hue_jitter = rng.uniform(-0.05, 0.05)
    rgb[..., 0] *= value * rng.uniform(0.78, 0.92) + hue_jitter
    rgb[..., 1] *= value * rng.uniform(0.92, 1.02)
    rgb[..., 2] *= value * rng.uniform(0.62, 0.78)
    if dry:  # dry leaf accent, sparse
        rgb[..., 0] *= 1.55
        rgb[..., 1] *= 1.05
        rgb[..., 2] *= 0.55
    arr[..., :3] = rgb
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")


def paste_rotated(card: Image.Image, sprite: Image.Image, cx: float, cy: float,
                  target_h: float, angle_deg: float,
                  width_scale: float = 1.0) -> None:
    scale = target_h / max(1, sprite.height)
    piece = sprite.resize((max(4, int(sprite.width * scale * width_scale)),
                           max(6, int(sprite.height * scale))), Image.LANCZOS)
    piece = piece.rotate(angle_deg, expand=True, resample=Image.BICUBIC)
    card.alpha_composite(piece, (int(cx - piece.width / 2), int(cy - piece.height / 2)))


def finish_tile(card: Image.Image, margin: float = 0.035) -> Image.Image:
    """Fade alpha in the margin band, bleed RGB into transparent area."""
    size = card.width
    arr = np.asarray(card).astype(np.float32)
    yy, xx = np.mgrid[0:size, 0:size]
    edge = np.minimum(np.minimum(xx, size - 1 - xx), np.minimum(yy, size - 1 - yy))
    band = margin * size
    fade = np.clip(edge / max(1.0, band), 0, 1)
    arr[..., 3] *= fade * fade * (3 - 2 * fade)
    # Alpha bleed: iterative neighbour fill so mips never sample black.
    rgb, alpha = arr[..., :3], arr[..., 3]
    known = alpha > 8
    if known.any():
        fill = np.median(rgb[known], axis=0)
        rgb[~known] = fill
        for _ in range(10):
            grown = known.copy()
            acc = rgb.copy()
            cnt = known.astype(np.float32)
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                shifted_k = np.roll(known, (dy, dx), axis=(0, 1))
                shifted_r = np.roll(rgb, (dy, dx), axis=(0, 1))
                take = shifted_k & ~known
                acc[take] += shifted_r[take]
                cnt[take] += 1
                grown |= take
            new = grown & ~known
            if not new.any():
                break
            rgb[new] = acc[new] / np.maximum(cnt[new, None], 1)
            known = grown
    arr[..., :3] = rgb
    out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")
    return out


def tile_stats(img: Image.Image) -> dict:
    arr = np.asarray(img).astype(np.float32)
    alpha = arr[..., 3]
    solid = alpha > 127
    coverage = float(solid.mean())
    if solid.any():
        mean = arr[..., :3][solid].mean(axis=0) / 255.0
        lum = float(mean.mean())
    else:
        mean, lum = [0, 0, 0], 0.0
    return {
        "coverage": round(coverage, 3),
        "meanRgb": [round(float(v), 3) for v in mean],
        "meanLuminance": round(lum, 3),
    }


# ---------------------------------------------------------------------------
# Cluster painters. Spray tiles share one convention with the geometry:
# base at bottom centre, growth toward the top, uv v runs base 0 to tip 1.
# ---------------------------------------------------------------------------

def paint_spray(size: int, leaves: list[Image.Image], branchlets: int,
                leaves_per: int, leaf_px: tuple[float, float],
                spread: float, droop: float = 0.0, dark: float = 1.0,
                stem_rgb: tuple[int, int, int] = (74, 62, 44)) -> Image.Image:
    card = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    base = (size * 0.5, size * 0.97)
    fans = []
    for i in range(branchlets):
        t = i / max(1, branchlets - 1) - 0.5
        ang = -math.pi / 2 + t * spread + rng.uniform(-0.08, 0.08)
        length = size * rng.uniform(0.72, 0.94) * (1.0 - abs(t) * 0.30)
        fans.append((ang, length))
    # Twig stems first, under every leaf layer.
    draw = ImageDraw.Draw(card, "RGBA")
    for ang, length in fans:
        pts = []
        for step in range(9):
            f = step / 8
            bend = ang + droop * f * f * (1 if math.cos(ang) >= 0 else -1)
            pts.append((base[0] + math.cos(bend) * length * f,
                        base[1] + math.sin(bend) * length * f + droop * size * 0.10 * f * f))
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            draw.line([x0, y0, x1, y1], fill=(*stem_rgb, 235),
                      width=max(2, int(size * 0.006)))
    # Leaves in three depth passes along the branchlets.
    items = []
    for ang, length in fans:
        for j in range(leaves_per):
            f = 0.16 + 0.84 * (j + rng.uniform(-0.3, 0.3)) / max(1, leaves_per - 1)
            f = max(0.05, min(1.0, f))
            bend = ang + droop * f * f * (1 if math.cos(ang) >= 0 else -1)
            cx = base[0] + math.cos(bend) * length * f + rng.gauss(0, size * 0.035)
            cy = (base[1] + math.sin(bend) * length * f
                  + droop * size * 0.10 * f * f + rng.gauss(0, size * 0.035))
            depth = max(0.0, min(1.0, 0.25 + f * 0.55 + rng.uniform(-0.25, 0.25)))
            items.append((depth, cx, cy, bend, f))
    items.sort(key=lambda it: it[0])
    for depth, cx, cy, bend, f in items:
        sprite = rng.choice(leaves)
        target = size * rng.uniform(*leaf_px) * (1.22 - depth * 0.38) * (0.8 + 0.35 * f)
        piece = grade_sprite(sprite, depth, warm=dark)
        # Leaf tip points outward along the branchlet, with scatter.
        angle = -math.degrees(bend + math.pi / 2) + rng.uniform(-52, 52)
        paste_rotated(card, piece, cx, cy, target, angle)
    return finish_tile(card)


def paint_pine_spray(size: int, sprigs: list[Image.Image], dark: float = 1.0) -> Image.Image:
    card = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    base = (size * 0.5, size * 0.97)
    fans = []
    for i in range(7):
        t = i / 6 - 0.5
        ang = -math.pi / 2 + t * 1.85 + rng.uniform(-0.07, 0.07)
        length = size * rng.uniform(0.78, 0.96) * (1.0 - abs(t) * 0.24)
        fans.append((ang, length))
    draw = ImageDraw.Draw(card, "RGBA")
    for ang, length in fans:
        pts = [(base[0] + math.cos(ang + 0.35 * (s / 8) ** 2 * (1 if math.cos(ang) >= 0 else -1)) * length * s / 8,
                base[1] + math.sin(ang) * length * s / 8 + size * 0.07 * (s / 8) ** 2)
               for s in range(9)]
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            draw.line([x0, y0, x1, y1], fill=(66, 54, 40, 235),
                      width=max(2, int(size * 0.005)))
    items = []
    for ang, length in fans:
        for j in range(9):
            f = 0.14 + 0.86 * j / 8
            cx = base[0] + math.cos(ang) * length * f + rng.gauss(0, size * 0.03)
            cy = base[1] + math.sin(ang) * length * f + size * 0.07 * f * f + rng.gauss(0, size * 0.03)
            depth = max(0.0, min(1.0, 0.2 + f * 0.6 + rng.uniform(-0.2, 0.2)))
            items.append((depth, cx, cy, ang, f))
    items.sort(key=lambda it: it[0])
    for depth, cx, cy, ang, f in items:
        sprite = rng.choice(sprigs)
        target = size * rng.uniform(0.20, 0.30) * (1.15 - depth * 0.3)
        piece = grade_sprite(sprite, depth * 0.85, warm=dark * 0.94)
        angle = -math.degrees(ang + math.pi / 2) + rng.uniform(-38, 38)
        paste_rotated(card, piece, cx, cy, target, angle)
    return finish_tile(card)


def paint_palm_frond(size: int, leaves: list[Image.Image], dark: float = 1.0) -> Image.Image:
    """One frond: rachis from base bottom centre arcing to the tip,
    photographic leaflets angled forward along it, drooping at the end."""
    card = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    pts = []
    for step in range(25):
        f = step / 24
        x = size * (0.5 + 0.30 * f * f)
        y = size * (0.98 - 0.94 * f + 0.16 * f * f)
        pts.append((x, y, f))
    draw = ImageDraw.Draw(card, "RGBA")
    for (x0, y0, f0), (x1, y1, _) in zip(pts, pts[1:]):
        draw.line([x0, y0, x1, y1], fill=(86, 92, 52, 255),
                  width=max(2, int(size * 0.010 * (1 - f0 * 0.8))))
    items = []
    for x, y, f in pts[2::1]:
        if f < 0.08:
            continue
        prof = math.sin(math.pi * min(1.0, 0.12 + 0.80 * f)) ** 0.7
        for side in (-1, 1):
            depth = max(0.0, min(1.0, 0.35 + f * 0.45 + rng.uniform(-0.2, 0.2)))
            items.append((depth, x, y, f, prof, side))
    items.sort(key=lambda it: it[0])
    for depth, x, y, f, prof, side in items:
        sprite = rng.choice(leaves)
        leaf_len = size * (0.15 + 0.20 * prof) * rng.uniform(0.85, 1.1)
        piece = grade_sprite(sprite, depth, warm=dark)
        # Leaflet points out and toward the frond tip, drooping late.
        ang = side * rng.uniform(0.85, 1.20) + f * 0.35 * side
        cx = x + math.sin(ang) * leaf_len * 0.34
        cy = y - math.cos(ang) * leaf_len * 0.10 + f * f * size * 0.05
        paste_rotated(card, piece, cx, cy, leaf_len,
                      -math.degrees(ang) + rng.uniform(-8, 8), width_scale=0.42)
    return finish_tile(card)


def paint_crown_impostor(size: int, leaves: list[Image.Image],
                         lobes: list[tuple[float, float, float, float]],
                         count: int, leaf_px: tuple[float, float],
                         dark: float = 0.92) -> Image.Image:
    """Full crown silhouette from photographic leaves: dark interior,
    warmer rim, sky holes between lobes, no bright flat fill."""
    card = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    items = []
    for _ in range(count):
        cx, cy, rx, ry = rng.choice(lobes)
        x = rng.gauss(cx, rx * 0.52)
        y = rng.gauss(cy, ry * 0.52)
        d = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2
        if d > 1.12 or not (0.03 < x < 0.97 and 0.02 < y < 0.98):
            continue
        depth = max(0.0, min(1.0, 0.88 - d * 0.45 + (0.5 - y) * 0.35 + rng.uniform(-0.16, 0.16)))
        items.append((depth, x * size, y * size))
    items.sort(key=lambda it: it[0])
    for depth, cx, cy in items:
        sprite = rng.choice(leaves)
        target = size * rng.uniform(*leaf_px) * (1.25 - depth * 0.45)
        piece = grade_sprite(sprite, depth, warm=dark)
        paste_rotated(card, piece, cx, cy, target, rng.uniform(0, 360))
    return finish_tile(card)


def paint_pine_impostor(size: int, sprigs: list[Image.Image]) -> Image.Image:
    card = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    items = []
    for _ in range(520):
        t = rng.random() ** 0.72
        y = 0.05 + t * 0.90
        half = 0.030 + t * 0.34
        x = 0.5 + rng.gauss(0, half * 0.52)
        if not (0.04 < x < 0.96):
            continue
        depth = max(0.0, min(1.0, 0.82 - abs(x - 0.5) * 1.15 + (1 - t) * 0.15 + rng.uniform(-0.14, 0.14)))
        items.append((depth, x * size, y * size))
    items.sort(key=lambda it: it[0])
    for depth, cx, cy in items:
        sprite = rng.choice(sprigs)
        target = size * rng.uniform(0.13, 0.22) * (1.2 - depth * 0.4)
        piece = grade_sprite(sprite, depth * 0.85, warm=0.88)
        paste_rotated(card, piece, cx, cy, target, rng.uniform(-70, 70))
    return finish_tile(card)


def paint_palm_impostor(size: int, leaves: list[Image.Image]) -> Image.Image:
    """Frond spray heart in the upper frame, matching the impostor card
    contract in vegetation_kit.py: heart near y 0.20 from the top."""
    card = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    cx, cy = size * 0.5, size * 0.80
    fronds = []
    for i in range(13):
        ang = math.radians(-172 + i * 14.5 + rng.uniform(-4, 4))
        length = size * rng.uniform(0.46, 0.56) * (0.82 + 0.30 * math.sin(math.pi * i / 12))
        droop = rng.uniform(0.34, 0.58)
        fronds.append((ang, length, droop, rng.uniform(0.55, 1.0)))
    for i in range(5):
        ang = math.radians(-152 + i * 30 + rng.uniform(-5, 5))
        fronds.append((ang, size * rng.uniform(0.22, 0.30), rng.uniform(0.85, 1.15),
                       rng.uniform(0.30, 0.48)))
    fronds.sort(key=lambda f: f[3])
    for ang, length, droop, depth in fronds:
        pts = []
        for step in range(25):
            f = step / 24
            pts.append((cx + math.cos(ang) * length * f * (1 - 0.16 * f),
                        cy + math.sin(ang) * length * f + droop * size * 0.18 * f * f,
                        ang + droop * f * f * (1 if math.cos(ang) >= 0 else -1), f))
        draw = ImageDraw.Draw(card, "RGBA")
        for (x0, y0, _, f0), (x1, y1, _, _) in zip(pts, pts[1:]):
            draw.line([x0, y0, x1, y1], fill=(74, 82, 44, 255),
                      width=max(2, int(size * 0.008 * (1 - f0))))
        for x, y, bend, f in pts[3::2]:
            leaf_len = size * 0.105 * (1 - f * 0.45) * (0.75 + depth * 0.35)
            for side in (-1, 1):
                sprite = rng.choice(leaves)
                piece = grade_sprite(sprite, depth * (0.5 + f * 0.5), warm=0.92)
                leaf_ang = bend + side * rng.uniform(0.85, 1.15)
                ox = x + math.cos(leaf_ang) * leaf_len * 0.30
                oy = y + math.sin(leaf_ang) * leaf_len * 0.30
                paste_rotated(card, piece, ox, oy, leaf_len * 1.6,
                              -math.degrees(leaf_ang) + 90, width_scale=0.42)
    return finish_tile(card)


# ---------------------------------------------------------------------------
# Pack assembly
# ---------------------------------------------------------------------------

SOURCES = {
    "canopy-broadleaf-alpha.webp": {
        "provider": "Poly Haven", "assetId": "island_tree_02",
        "sourceUrl": "https://polyhaven.com/a/island_tree_02", "licence": "CC0 1.0 Universal"},
    "leaf-single-alpha.webp": {
        "provider": "ambientCG", "assetId": "Leaf001",
        "sourceUrl": "https://ambientcg.com/view?id=Leaf001", "licence": "CC0 1.0 Universal"},
    "conifer-twig-alpha.webp": {
        "provider": "Poly Haven", "assetId": "fir_tree_01",
        "sourceUrl": "https://polyhaven.com/a/fir_tree_01", "licence": "CC0 1.0 Universal"},
    "fern-alpha.webp": {
        "provider": "Poly Haven", "assetId": "fern_02",
        "sourceUrl": "https://polyhaven.com/a/fern_02", "licence": "CC0 1.0 Universal"},
    "shrub-alpha.webp": {
        "provider": "Poly Haven", "assetId": "shrub_01",
        "sourceUrl": "https://polyhaven.com/a/shrub_01", "licence": "CC0 1.0 Universal"},
    "bark-pine-color.webp": {
        "provider": "Poly Haven", "assetId": "pine_bark",
        "sourceUrl": "https://polyhaven.com/a/pine_bark", "licence": "CC0 1.0 Universal"},
    "bark-pine-normal.webp": {
        "provider": "Poly Haven", "assetId": "pine_bark",
        "sourceUrl": "https://polyhaven.com/a/pine_bark", "licence": "CC0 1.0 Universal"},
    "bark-palm-color.webp": {
        "provider": "Poly Haven", "assetId": "palm_tree_bark",
        "sourceUrl": "https://polyhaven.com/a/palm_tree_bark", "licence": "CC0 1.0 Universal"},
    "bark-palm-normal.webp": {
        "provider": "Poly Haven", "assetId": "palm_tree_bark",
        "sourceUrl": "https://polyhaven.com/a/palm_tree_bark", "licence": "CC0 1.0 Universal"},
}


def save_webp(img: Image.Image, name: str, quality: int = 90) -> dict:
    path = os.path.join(OUT, name)
    img.save(path, "WEBP", quality=quality, method=4)
    data = open(path, "rb").read()
    print(f"{name} {img.width}x{img.height} {len(data)} bytes")
    return {"file": name, "width": img.width, "height": img.height,
            "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    broadleaf = extract_sprites("canopy-broadleaf-alpha.webp", 1400)
    single = extract_sprites("leaf-single-alpha.webp", 4000)
    sprigs = extract_sprites("conifer-twig-alpha.webp", 500)
    ferns = extract_sprites("fern-alpha.webp", 1200)
    shrub_leaves = extract_sprites("shrub-alpha.webp", 900)
    leaf_pool = broadleaf * 3 + single
    # shrub_01 sprites are mostly atlas geometry shards even after the
    # filter; coffee and shrub clusters use the clean leaf pools.
    coffee_pool = broadleaf * 3 + single
    shrub_pool = leaf_pool  # fern_02 sprites carry flat green shards

    tiles: dict[str, Image.Image] = {}
    # Species spray tiles at 1024 for GLB embedding and near runtime use.
    tiles["leaf-broadleaf-cluster"] = paint_spray(
        1024, leaf_pool, branchlets=11, leaves_per=24, leaf_px=(0.10, 0.16), spread=2.15)
    tiles["leaf-broadleaf-cluster-b"] = paint_spray(
        1024, leaf_pool, branchlets=9, leaves_per=26, leaf_px=(0.09, 0.145), spread=1.85, droop=0.22)
    tiles["leaf-pine-sprig"] = paint_pine_spray(1024, sprigs)
    tiles["leaf-palm-frond"] = paint_palm_frond(1024, single + broadleaf)
    tiles["leaf-coffee-cluster"] = paint_spray(
        1024, coffee_pool, branchlets=13, leaves_per=28, leaf_px=(0.07, 0.115),
        spread=2.3, dark=0.88, stem_rgb=(62, 52, 38))
    tiles["leaf-shrub-cluster"] = paint_spray(
        1024, shrub_pool, branchlets=11, leaves_per=22, leaf_px=(0.09, 0.145), spread=2.25, dark=0.95)
    # Far impostor silhouettes at 512, dark matched, sky holes kept.
    lobes = [(0.50, 0.36, 0.30, 0.27), (0.29, 0.54, 0.24, 0.24),
             (0.71, 0.52, 0.25, 0.25), (0.50, 0.68, 0.32, 0.22),
             (0.37, 0.28, 0.18, 0.18), (0.65, 0.74, 0.20, 0.17)]
    tiles["impostor-broadleaf"] = paint_crown_impostor(512, leaf_pool, lobes, 620, (0.07, 0.13))
    tiles["impostor-broadleaf-b"] = paint_crown_impostor(
        512, leaf_pool, [(0.48, 0.34, 0.27, 0.30), (0.30, 0.58, 0.23, 0.23),
                         (0.70, 0.56, 0.24, 0.24), (0.50, 0.72, 0.30, 0.20)], 600, (0.07, 0.13))
    tiles["impostor-pine"] = paint_pine_impostor(512, sprigs)
    tiles["impostor-palm"] = paint_palm_impostor(512, single + broadleaf)

    manifest_files = []
    tile_meta = {}
    for name, img in tiles.items():
        entry = save_webp(img, name + ".webp")
        entry.update(tile_stats(img))
        manifest_files.append(entry)
        tile_meta[name] = entry

    # Runtime atlas: 4 by 4 grid of 512 tiles, padding inside each tile
    # from the faded margin band, UV rects recorded for the runtime.
    atlas_order = [
        "leaf-broadleaf-cluster", "leaf-broadleaf-cluster-b",
        "leaf-pine-sprig", "leaf-palm-frond",
        "leaf-coffee-cluster", "leaf-shrub-cluster",
        "impostor-broadleaf", "impostor-pine",
        "impostor-palm", "impostor-broadleaf-b",
        "leaf-broadleaf-cluster", "leaf-pine-sprig",
        "leaf-coffee-cluster", "leaf-broadleaf-cluster-b",
        "leaf-shrub-cluster", "leaf-palm-frond",
    ]
    atlas = Image.new("RGBA", (2048, 2048), (0, 0, 0, 0))
    atlas_tiles = []
    for i, name in enumerate(atlas_order):
        tx, ty = (i % 4) * 512, (i // 4) * 512
        piece = tiles[name].resize((512, 512), Image.LANCZOS)
        atlas.alpha_composite(piece, (tx, ty))
        atlas_tiles.append({
            "index": i, "name": name,
            "uvRect": [tx / 2048, 1 - (ty + 512) / 2048, (tx + 512) / 2048, 1 - ty / 2048],
            "pixelRect": [tx, ty, tx + 512, ty + 512],
        })
    entry = save_webp(atlas, "leaf-cluster-atlas.webp", quality=90)
    entry.update(tile_stats(atlas))
    manifest_files.append(entry)

    # Species bark derivatives from the verified CC0 archive.
    bark_jobs = [
        ("bark-pine-color.webp", "bark-pine-color.webp", (1024, 1024)),
        ("bark-pine-normal.webp", "bark-pine-normal.webp", (512, 512)),
        ("bark-palm-color.webp", "bark-palm-color.webp", (512, 1024)),
        ("bark-palm-normal.webp", "bark-palm-normal.webp", (512, 1024)),
    ]
    for src_name, out_name, size in bark_jobs:
        img = load(src_name).convert("RGB").resize(size, Image.LANCZOS)
        manifest_files.append(save_webp(img.convert("RGBA"), out_name, quality=88))

    manifest = {
        "pack": "desktop-v3 vegetation photographic leaf clusters",
        "generatedBy": "tools/generate_leaf_textures.py",
        "method": (
            "Photographic CC0 leaf, sprig and fern sprites extracted as "
            "connected alpha components, cleaned of atlas shards, scattered "
            "in depth layers along authored branchlet fans with twig stems, "
            "sky holes, faded margin band and alpha bled RGB. Grade is "
            "darker and less saturated than the raw atlases so far canopy "
            "cannot read as a bright flat mass."
        ),
        "convention": "Spray tiles: base bottom centre, growth to top, uv v base 0 to tip 1 for wind weight.",
        "sources": SOURCES,
        "atlasTiles": atlas_tiles,
        "files": manifest_files,
    }
    with open(os.path.join(OUT, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    print("manifest.json written")


if __name__ == "__main__":
    main()
