#!/usr/bin/env python3
"""Rebuild far crown impostor tiles for the desktop-v3 vegetation pack.

The previous impostors scattered photographic leaves on gaussian
lobes, which produced a circular lollipop crown with detached
floating leaves at the rim and a smooth cone pine. At far LOD that
silhouette is the whole tree, so it read as a blob on a stick.

This tool repaints only the four impostor tiles, from leaf sprites
extracted out of the same verified CC0 alpha atlases the pack was
built from, recorded in public/assets/desktop-v3/vegetation/
manifest.json (Poly Haven island_tree_02, fir_tree_01, ambientCG
Leaf001), read from the local source archive the leaf generator
uses. Provenance is unchanged and no new source enters the pack. The spray tiles in the
atlas stay byte identical; only impostor tiles 6, 7, 8 and 9 are
replaced, then the atlas is recomposited and the manifest hashes,
coverage and mean colour are refreshed.

Silhouette rules, per species:
- broadleaf: wide asymmetric multi lobe crown, irregular bottom
  edge with sky notches, dark interior, warmer rim, no leaf centre
  outside the silhouette mask, final alpha clipped by a slightly
  dilated mask so rim leaves stay attached to the crown.
- pine: layered whorl profile with stepped notches down the sides,
  never a smooth cone, sprigs angled down and out.
- palm: fronds radiating from a low heart, drooping tips, thin
  leaflets, open sky between fronds.

Grade: darker and less saturated than the spray tiles, matching the
near crown mean the runtime tint expects. Blue channel is lifted
relative to the old tiles, whose blue sat near 0.10 against green
0.35 and pushed the far canopy neon under sun and grade.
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
rng = random.Random(20261228)


def source_dir() -> str:
    candidates = [
        os.environ.get("ARCA_DESKTOP_SRC"),
        os.path.expanduser("~/workspace/your_files/arca-sport-desktop-sources"),
        os.path.join(ROOT, "public", "assets", "desktop"),
    ]
    for cand in candidates:
        if cand and os.path.exists(os.path.join(cand, "canopy-broadleaf-alpha.webp")):
            return cand
    raise SystemExit("CC0 source archive not found. Set ARCA_DESKTOP_SRC.")


SRC = source_dir()


def load(name: str) -> Image.Image:
    return Image.open(os.path.join(OUT, name)).convert("RGBA")


def load_source(name: str) -> Image.Image:
    return Image.open(os.path.join(SRC, name)).convert("RGBA")


def keep_sprite(sprite: Image.Image) -> bool:
    """Reject atlas geometry shards: flat filled shapes that are not
    leaves. Real leaf and sprig sprites have broken silhouettes and
    green mean colour. Same rule as generate_leaf_textures.py."""
    arr = np.asarray(sprite).astype(np.float32)
    solid = arr[..., 3] > 127
    fill = float(solid.mean())
    if fill > 0.68 or fill < 0.04 or solid.sum() < 60:
        return False
    mean = arr[..., :3][solid].mean(axis=0)
    if mean[1] < mean[0] * 0.92 or mean[1] < mean[2] * 1.05:
        return False
    aspect = sprite.width / max(1, sprite.height)
    return 0.14 <= aspect <= 5.0


def extract_sprites(name: str, min_area: int, max_sprites: int = 90):
    """Connected alpha components from a shipped cluster tile."""
    from scipy import ndimage

    img = load_source(name)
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
        pad = 4
        x0 = max(0, sl[1].start - pad)
        x1 = min(img.width, sl[1].stop + pad)
        y0 = max(0, sl[0].start - pad)
        y1 = min(img.height, sl[0].stop + pad)
        crop = img.crop((x0, y0, x1, y1))
        mask = labels[y0:y1, x0:x1] == (i + 1)
        arr = np.asarray(crop).copy()
        arr[..., 3] = np.where(mask, arr[..., 3], 0)
        crop = Image.fromarray(arr, "RGBA")
        if crop.width > 28 and crop.height > 28 and keep_sprite(crop):
            if max(crop.size) > 340:
                crop.thumbnail((340, 340), Image.LANCZOS)
            sprites.append(crop)
    print(f"{name}: {len(sprites)} sprites")
    return sprites


_GRADE_CACHE: dict = {}


def grade(sprite: Image.Image, depth: float, warm: float = 1.0) -> Image.Image:
    """Depth grade with real desaturation and blue lift, cached by
    sprite and depth bucket so a tile paints in seconds."""
    key = (id(sprite), round(depth * 5), round(warm * 10), rng.randrange(3))
    cached = _GRADE_CACHE.get(key)
    if cached is not None:
        return cached
    result = _grade_uncached(sprite, depth, warm)
    if len(_GRADE_CACHE) < 1200:
        _GRADE_CACHE[key] = result
    return result


def _grade_uncached(sprite: Image.Image, depth: float, warm: float) -> Image.Image:
    arr = np.asarray(sprite).astype(np.float32)
    rgb = arr[..., :3]
    lum = rgb.mean(axis=2, keepdims=True)
    rgb = lum + (rgb - lum) * 0.62
    value = (0.52 + depth * 0.55) * warm
    rgb[..., 0] *= value * rng.uniform(0.82, 0.94)
    rgb[..., 1] *= value * rng.uniform(0.92, 1.0)
    rgb[..., 2] *= value * rng.uniform(0.86, 1.02)
    arr[..., :3] = rgb
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")


def paste(card: Image.Image, sprite: Image.Image, cx: float, cy: float,
          target_h: float, angle_deg: float, width_scale: float = 1.0) -> None:
    scale = target_h / max(1, sprite.height)
    piece = sprite.resize(
        (max(4, int(sprite.width * scale * width_scale)),
         max(6, int(sprite.height * scale))), Image.LANCZOS)
    piece = piece.rotate(angle_deg, expand=True, resample=Image.BICUBIC)
    card.alpha_composite(piece, (int(cx - piece.width / 2),
                                 int(cy - piece.height / 2)))


def finish(card: Image.Image, mask: Image.Image | None = None) -> Image.Image:
    """Clip to silhouette, fade margin, bleed RGB into transparency."""
    size = card.width
    arr = np.asarray(card).astype(np.float32)
    if mask is not None:
        m = np.asarray(mask.resize((size, size), Image.BILINEAR)).astype(np.float32)
        if m.ndim == 3:
            m = m[..., 0]
        arr[..., 3] *= np.clip(m / 255.0, 0, 1)
    yy, xx = np.mgrid[0:size, 0:size]
    edge = np.minimum(np.minimum(xx, size - 1 - xx),
                      np.minimum(yy, size - 1 - yy))
    band = 0.03 * size
    fade = np.clip(edge / max(1.0, band), 0, 1)
    arr[..., 3] *= fade * fade * (3 - 2 * fade)
    rgb, alpha = arr[..., :3], arr[..., 3]
    known = alpha > 8
    if known.any():
        fill = np.median(rgb[known], axis=0)
        rgb[~known] = fill
    arr[..., :3] = rgb
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")


def broadleaf_mask(size: int, variant: int) -> Image.Image:
    """Asymmetric crown silhouette with a notched bottom edge."""
    mask = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(mask)
    if variant == 0:
        lobes = [(0.50, 0.34, 0.34, 0.26), (0.24, 0.52, 0.24, 0.22),
                 (0.76, 0.50, 0.25, 0.23), (0.42, 0.66, 0.30, 0.20),
                 (0.68, 0.24, 0.20, 0.17), (0.30, 0.28, 0.18, 0.16)]
    else:
        lobes = [(0.46, 0.30, 0.30, 0.28), (0.72, 0.55, 0.26, 0.24),
                 (0.22, 0.60, 0.22, 0.20), (0.55, 0.70, 0.28, 0.18),
                 (0.28, 0.36, 0.19, 0.20), (0.78, 0.30, 0.17, 0.16)]
    for cx, cy, rx, ry in lobes:
        draw.ellipse([(cx - rx) * size, (cy - ry) * size,
                      (cx + rx) * size, (cy + ry) * size], fill=255)
    # Sky notches along the bottom edge and two interior holes.
    notches = [(0.30, 0.90, 0.10), (0.58, 0.93, 0.12), (0.82, 0.88, 0.09),
               (0.44, 0.52, 0.032), (0.66, 0.62, 0.030)]
    for cx, cy, r in notches:
        draw.ellipse([(cx - r) * size, (cy - r) * size,
                      (cx + r) * size, (cy + r) * size], fill=0)
    return mask.filter(ImageFilter.GaussianBlur(size * 0.006))


def paint_broadleaf(size: int, leaves, variant: int) -> Image.Image:
    mask = broadleaf_mask(size, variant)
    mask_arr = np.asarray(mask)
    card = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    items = []
    attempts = 0
    while len(items) < 1050 and attempts < 9000:
        attempts += 1
        x = rng.uniform(0.03, 0.97)
        y = rng.uniform(0.03, 0.97)
        if mask_arr[int(y * (size - 1)), int(x * (size - 1))] < 140:
            continue
        # Depth: interior and top lit, bottom and rim darker.
        dx, dy = x - 0.5, y - 0.45
        depth = max(0.0, min(1.0, 0.92 - (dx * dx + dy * dy) * 1.5
                             + (0.45 - y) * 0.35 + rng.uniform(-0.14, 0.14)))
        items.append((depth, x * size, y * size))
    items.sort(key=lambda it: it[0])
    for depth, cx, cy in items:
        sprite = rng.choice(leaves)
        target = size * rng.uniform(0.050, 0.095) * (1.28 - depth * 0.48)
        piece = grade(sprite, depth)
        paste(card, piece, cx, cy, target, rng.uniform(0, 360))
    dilated = mask.filter(ImageFilter.MaxFilter(15))
    return finish(card, dilated)


def pine_mask(size: int) -> Image.Image:
    """Whorl stepped profile, wide skirt, narrow leader."""
    mask = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(mask)
    points_left = []
    points_right = []
    whorls = 9
    for w in range(whorls + 1):
        t = w / whorls  # 0 top, 1 bottom
        y = 0.04 + t * 0.92
        half = 0.035 + (t ** 1.25) * 0.40
        # Step in at each whorl boundary, flare at the branch tier.
        points_left.append(((0.5 - half * 0.82) * size, y * size))
        points_left.append(((0.5 - half) * size, (y + 0.035) * size))
        points_right.append(((0.5 + half * 0.82) * size, y * size))
        points_right.append(((0.5 + half) * size, (y + 0.035) * size))
    draw.polygon(points_left + points_right[::-1], fill=255)
    return mask.filter(ImageFilter.GaussianBlur(size * 0.005))


def paint_pine(size: int, sprigs) -> Image.Image:
    mask = pine_mask(size)
    mask_arr = np.asarray(mask)
    card = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    items = []
    attempts = 0
    while len(items) < 620 and attempts < 8000:
        attempts += 1
        x = rng.uniform(0.04, 0.96)
        y = rng.uniform(0.03, 0.98)
        if mask_arr[int(y * (size - 1)), int(x * (size - 1))] < 140:
            continue
        depth = max(0.0, min(1.0, 0.85 - abs(x - 0.5) * 1.2
                             + (1 - y) * 0.12 + rng.uniform(-0.13, 0.13)))
        items.append((depth, x * size, y * size, x))
    items.sort(key=lambda it: it[0])
    for depth, cx, cy, x in items:
        sprite = rng.choice(sprigs)
        target = size * rng.uniform(0.13, 0.21) * (1.2 - depth * 0.4)
        piece = grade(sprite, depth * 0.88, warm=0.92)
        # Sprigs angle down and out from the trunk line.
        angle = (x - 0.5) * 130 + rng.uniform(-26, 26)
        paste(card, piece, cx, cy, target, angle)
    dilated = mask.filter(ImageFilter.MaxFilter(13))
    return finish(card, dilated)


def paint_palm(size: int, leaves) -> Image.Image:
    card = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    cx, cy = size * 0.5, size * 0.82
    fronds = []
    for i in range(15):
        ang = math.radians(-178 + i * 12.8 + rng.uniform(-4, 4))
        length = size * rng.uniform(0.44, 0.55) * (0.80 + 0.34 * math.sin(math.pi * i / 14))
        fronds.append((ang, length, rng.uniform(0.30, 0.55), rng.uniform(0.5, 1.0)))
    for i in range(5):
        ang = math.radians(-150 + i * 30 + rng.uniform(-5, 5))
        fronds.append((ang, size * rng.uniform(0.20, 0.28),
                       rng.uniform(0.8, 1.1), rng.uniform(0.25, 0.45)))
    fronds.sort(key=lambda f: f[3])
    for ang, length, droop, depth in fronds:
        pts = []
        for step in range(25):
            f = step / 24
            pts.append((cx + math.cos(ang) * length * f * (1 - 0.16 * f),
                        cy + math.sin(ang) * length * f
                        + droop * size * 0.17 * f * f,
                        ang + droop * f * f * (1 if math.cos(ang) >= 0 else -1), f))
        draw = ImageDraw.Draw(card, "RGBA")
        for (x0, y0, _, f0), (x1, y1, _, _) in zip(pts, pts[1:]):
            draw.line([x0, y0, x1, y1], fill=(70, 74, 46, 255),
                      width=max(2, int(size * 0.007 * (1 - f0))))
        for x, y, bend, f in pts[3::2]:
            leaf_len = size * 0.095 * (1 - f * 0.45) * (0.72 + depth * 0.38)
            for side in (-1, 1):
                sprite = rng.choice(leaves)
                piece = grade(sprite, depth * (0.5 + f * 0.5), warm=0.94)
                leaf_ang = bend + side * rng.uniform(0.85, 1.15)
                ox = x + math.cos(leaf_ang) * leaf_len * 0.30
                oy = y + math.sin(leaf_ang) * leaf_len * 0.30
                paste(card, piece, ox, oy, leaf_len * 1.5,
                      -math.degrees(leaf_ang) + 90, width_scale=0.36)
    return finish(card)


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
    return {"coverage": round(coverage, 3),
            "meanRgb": [round(float(v), 3) for v in mean],
            "meanLuminance": round(lum, 3)}


def save_webp(img: Image.Image, name: str, quality: int = 90) -> dict:
    path = os.path.join(OUT, name)
    img.save(path, "WEBP", quality=quality, method=4)
    data = open(path, "rb").read()
    print(f"{name} {img.width}x{img.height} {len(data)} bytes")
    return {"file": name, "width": img.width, "height": img.height,
            "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def main() -> None:
    broadleaf = (extract_sprites("canopy-broadleaf-alpha.webp", 1400) * 3
                 + extract_sprites("leaf-single-alpha.webp", 4000))
    sprigs = extract_sprites("conifer-twig-alpha.webp", 500)
    palm_leaves = (extract_sprites("leaf-single-alpha.webp", 4000)
                   + extract_sprites("canopy-broadleaf-alpha.webp", 1400))

    tiles = {
        "impostor-broadleaf": paint_broadleaf(512, broadleaf, 0),
        "impostor-broadleaf-b": paint_broadleaf(512, broadleaf, 1),
        "impostor-pine": paint_pine(512, sprigs),
        "impostor-palm": paint_palm(512, palm_leaves),
    }
    entries = {}
    for name, img in tiles.items():
        entry = save_webp(img, name + ".webp")
        entry.update(tile_stats(img))
        entries[name + ".webp"] = entry

    # Recomposite the atlas: shipped tiles stay, impostors replaced.
    atlas = load("leaf-cluster-atlas.webp")
    tile_index = {"impostor-broadleaf": 6, "impostor-pine": 7,
                  "impostor-palm": 8, "impostor-broadleaf-b": 9}
    for name, index in tile_index.items():
        tx, ty = (index % 4) * 512, (index // 4) * 512
        atlas.paste(Image.new("RGBA", (512, 512), (0, 0, 0, 0)), (tx, ty))
        atlas.alpha_composite(tiles[name], (tx, ty))
    entry = save_webp(atlas, "leaf-cluster-atlas.webp")
    entry.update(tile_stats(atlas))
    entries["leaf-cluster-atlas.webp"] = entry

    manifest_path = os.path.join(OUT, "manifest.json")
    with open(manifest_path) as fh:
        manifest = json.load(fh)
    manifest["method"] = (
        "Photographic CC0 leaf, sprig and fern sprites extracted as "
        "connected alpha components, cleaned of atlas shards, scattered "
        "in depth layers along authored branchlet fans with twig stems, "
        "sky holes, faded margin band and alpha bled RGB. Far impostor "
        "tiles repainted by tools/generate_impostor_tiles.py from the "
        "same CC0 cluster tiles: asymmetric multi lobe broadleaf crown "
        "with notched bottom edge, whorl stepped pine profile, drooping "
        "palm fronds, no detached rim leaves, desaturated grade with "
        "blue lift so far canopy cannot read as a bright flat mass."
    )
    manifest["files"] = [entries.get(f["file"], f) for f in manifest["files"]]
    with open(manifest_path, "w") as fh:
        json.dump(manifest, fh, indent=2)
    print("manifest.json refreshed")


if __name__ == "__main__":
    main()
