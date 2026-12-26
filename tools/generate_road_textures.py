#!/usr/bin/env python3
"""Generate the desktop-v3 road relief texture set for Arca Sport.

Provenance: every photographic input is an existing CC0 1.0 file already
recorded in docs/LICENSES.md (Poly Haven asphalt_02, rocky_gravel,
gravel_road and leafy_grass). This script only grades, composites and
paints original detail over those CC0 bases: aggregate speckle, tar
seams, blotch registers, a hand painted decal atlas (cracks, repair
patches, tar seams, tire marks) and worn road paint. No external asset,
no brand artwork and no reference game material is used.

Outputs land in public/assets/desktop-v3/road/ with a manifest.json
recording dimensions, bytes, sha256 and per file provenance so the
coordinator can fold the set into docs/LICENSES.md at integration time.

Run from the project root: python3 tools/generate_road_textures.py
Deterministic: fixed seed, same inputs give the same outputs.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "public" / "assets" / "desktop-v3" / "road"
SEED = 20261226


def load_rgb(rel: str, size: int) -> np.ndarray:
    img = Image.open(ROOT / rel).convert("RGB")
    if img.size != (size, size):
        img = img.resize((size, size), Image.LANCZOS)
    return np.asarray(img).astype(np.float32) / 255.0


def tileable_noise(rng: np.random.Generator, size: int, waves: int,
                   max_freq: int) -> np.ndarray:
    """Sum of random sinusoids with integer frequencies, so it tiles."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    xx /= size
    yy /= size
    field = np.zeros((size, size), dtype=np.float32)
    for _ in range(waves):
        fx = int(rng.integers(-max_freq, max_freq + 1))
        fy = int(rng.integers(-max_freq, max_freq + 1))
        if fx == 0 and fy == 0:
            continue
        phase = rng.uniform(0, math.tau)
        amp = 1.0 / (1.0 + abs(fx) + abs(fy))
        field += amp * np.sin(math.tau * (fx * xx + fy * yy) + phase)
    field -= field.min()
    span = max(1e-6, float(field.max()))
    return field / span


def speckle(rng: np.random.Generator, size: int, count: int,
            radius: tuple[float, float]) -> np.ndarray:
    """Tileable aggregate dots rendered with wrap copies."""
    layer = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(layer)
    for _ in range(count):
        x = rng.uniform(0, size)
        y = rng.uniform(0, size)
        r = rng.uniform(*radius)
        v = int(rng.uniform(90, 255))
        for dx in (-size, 0, size):
            for dy in (-size, 0, size):
                draw.ellipse([x + dx - r, y + dy - r, x + dx + r, y + dy + r],
                             fill=v)
    return np.asarray(layer).astype(np.float32) / 255.0


def save_webp(arr: np.ndarray, name: str, quality: int = 88) -> dict:
    img = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8))
    path = OUT / name
    img.save(path, "WEBP", quality=quality, method=6)
    data = path.read_bytes()
    return {
        "file": name,
        "width": img.width,
        "height": img.height,
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def height_to_normal(height: np.ndarray, strength: float) -> np.ndarray:
    gx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * strength
    gy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * strength
    nz = np.ones_like(height)
    length = np.sqrt(gx * gx + gy * gy + nz * nz)
    normal = np.stack([-gx / length, gy / length, nz / length], axis=-1)
    return normal * 0.5 + 0.5


def blend_normals(a: np.ndarray, b: np.ndarray, weight_b: float) -> np.ndarray:
    va = a * 2.0 - 1.0
    vb = b * 2.0 - 1.0
    v = va * (1.0 - weight_b) + vb * weight_b
    length = np.sqrt((v * v).sum(axis=-1, keepdims=True))
    return (v / np.maximum(length, 1e-6)) * 0.5 + 0.5

def make_tileable(color: np.ndarray, fade: int = 220) -> np.ndarray:
    """Crossfade a rolled copy over the borders so the tile wraps."""
    size = color.shape[0]
    rolled = np.roll(np.roll(color, size // 2, axis=0), size // 2, axis=1)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    edge = np.minimum(np.minimum(xx, size - xx), np.minimum(yy, size - yy))
    weight = np.clip(edge / fade, 0, 1)
    weight = (weight * weight * (3 - 2 * weight))[..., None]
    return color * weight + rolled * (1.0 - weight)


def crop_band(rel: str, size: int, x0: float, x1: float) -> np.ndarray:
    """Crop the plain surface band out of a road composite texture.

    The existing desktop road composites bake edge lines, center dashes
    and shoulder bands into one ribbon texture. The relief mesh tiles
    plain asphalt instead and carries markings as separate geometry,
    so the photographic lane interior is cropped and made tileable.
    """
    img = Image.open(ROOT / rel).convert("RGB")
    w, h = img.size
    crop = img.crop((int(w * x0), 0, int(w * x1), h)).resize(
        (size, size), Image.LANCZOS)
    return np.asarray(crop).astype(np.float32) / 255.0


def build_asphalt(rng: np.random.Generator) -> list[dict]:
    size = 2048
    base = crop_band("public/assets/desktop/final/road-asphalt-color.webp",
                     size, 0.105, 0.845)
    # Inpaint any baked paint remnants (bright or yellow pixels) from a
    # shifted copy of the lane interior; markings are geometry here.
    lum = base.mean(axis=-1)
    yellow = (base[..., 0] - base[..., 2]) > 0.032
    paint_mask = ((lum > 0.37) | yellow).astype(np.float32)
    mask_img = Image.fromarray((paint_mask * 255).astype(np.uint8))
    paint_mask = np.asarray(mask_img.filter(
        ImageFilter.GaussianBlur(6))).astype(np.float32) / 255.0
    donor = np.roll(base, 560, axis=1)
    base = base * (1.0 - paint_mask[..., None]) + donor * paint_mask[..., None]
    base = make_tileable(base)
    # Cool, slightly darker grade so the relief reads as aged coastal
    # asphalt under late sun instead of pale new tarmac.
    color = base * np.array([0.86, 0.88, 0.92], dtype=np.float32)
    blotch = tileable_noise(rng, size, 90, 5)
    color *= (0.88 + blotch[..., None] * 0.22)
    fine = tileable_noise(rng, size, 160, 48)
    color *= (0.94 + fine[..., None] * 0.12)
    # Exposed aggregate: pale stone flecks plus dark binder pits.
    pale = speckle(rng, size, 26000, (0.7, 2.1))
    pits = speckle(rng, size, 15000, (0.7, 1.8))
    color += pale[..., None] * np.array([0.10, 0.095, 0.085], dtype=np.float32)
    color -= pits[..., None] * 0.075
    # Tar seams on the tile borders. The relief UV maps one tile to
    # 5.55 m across and along the road, so the vertical seam lands on
    # the centerline and both edge lines, the horizontal seam reads as
    # a transverse construction joint every tile.
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    wobble = tileable_noise(rng, size, 40, 6) * 14.0 - 7.0
    seam_x = np.minimum(xx, size - xx)
    seam_v = np.exp(-(((seam_x + wobble) / 5.0) ** 2))
    seam_y = np.minimum(yy, size - yy)
    seam_h = np.exp(-(((seam_y + wobble) / 4.0) ** 2)) * 0.7
    seam = np.maximum(seam_v, seam_h)
    color *= (1.0 - seam[..., None] * 0.38)
    entries = [save_webp(color, "asphalt-color.webp", 90)]
    entries[-1]["provenance"] = (
        "Derived from Poly Haven asphalt_02 CC0 1.0 via "
        "public/assets/desktop/final/road-asphalt-color.webp; original "
        "grade, aggregate speckle, blotch registers and tar seams painted "
        "by tools/generate_road_textures.py."
    )
    entries[-1]["srgb"] = True
    entries[-1]["tileMeters"] = 5.55

    nsize = 1024
    cc0_normal = load_rgb(
        "public/assets/desktop/final/road-asphalt-normal.webp", nsize)
    agg = speckle(rng, nsize, 20000, (0.6, 1.9))
    grain = tileable_noise(rng, nsize, 140, 40)
    height = agg * 0.75 + grain * 0.35
    height_img = Image.fromarray((height * 255).astype(np.uint8))
    height = np.asarray(height_img.filter(
        ImageFilter.GaussianBlur(0.7))).astype(np.float32) / 255.0
    detail_normal = height_to_normal(height, 2.6)
    normal = blend_normals(cc0_normal, detail_normal, 0.45)
    entries.append(save_webp(normal, "asphalt-normal.webp", 92))
    entries[-1]["provenance"] = (
        "Poly Haven asphalt_02 CC0 1.0 normal blended with an original "
        "aggregate height field from tools/generate_road_textures.py."
    )
    entries[-1]["srgb"] = False

    rough = load_rgb("public/assets/desktop/final/road-asphalt-rough.webp",
                     nsize)
    r_blotch = tileable_noise(rng, nsize, 70, 5)
    rough[..., 1] = np.clip(rough[..., 1] * (0.92 + r_blotch * 0.14), 0, 1)
    # Tar seams and binder rich patches polish smoother than aggregate.
    seam_small = np.asarray(Image.fromarray(
        (seam * 255).astype(np.uint8)).resize((nsize, nsize),
                                               Image.LANCZOS)
    ).astype(np.float32) / 255.0
    rough[..., 1] *= (1.0 - seam_small * 0.35)
    rough[..., 0] = rough[..., 1]
    rough[..., 2] = rough[..., 1]
    entries.append(save_webp(rough, "asphalt-rough.webp", 90))
    entries[-1]["provenance"] = (
        "Poly Haven asphalt_02 CC0 1.0 roughness with original blotch "
        "and tar seam polish variation."
    )
    entries[-1]["srgb"] = False
    return entries


def build_shoulder(rng: np.random.Generator) -> list[dict]:
    size = 1024
    gravel = make_tileable(crop_band(
        "public/assets/desktop/final/road-gravel-color.webp",
        size, 0.16, 0.84), fade=140)
    dirt = load_rgb("public/assets/desktop-v2/dirt-color.webp", size)
    mask = tileable_noise(rng, size, 80, 5)
    mask = np.clip((mask - 0.32) / 0.4, 0, 1)[..., None]
    color = gravel * (1.0 - mask * 0.55) + dirt * (mask * 0.55)
    color *= np.array([1.34, 1.26, 1.14], dtype=np.float32)
    damp = tileable_noise(rng, size, 60, 4)
    color *= (0.82 + damp[..., None] * 0.30)
    stones = speckle(rng, size, 16000, (0.8, 3.0))
    color += stones[..., None] * 0.13
    pits = speckle(rng, size, 9000, (0.8, 2.4))
    color -= pits[..., None] * 0.08
    # Sparse grass flecks so the shoulder already leans toward the
    # grass blend instead of ending as clean gravel.
    fleck = speckle(rng, size, 2600, (0.7, 1.6))
    green = np.array([0.16, 0.24, 0.09], dtype=np.float32)
    color = color * (1.0 - fleck[..., None] * 0.5) + green * fleck[..., None] * 0.5
    entries = [save_webp(color, "shoulder-color.webp", 88)]
    entries[-1]["provenance"] = (
        "Composite of Poly Haven rocky_gravel and gravel_road CC0 1.0 "
        "via existing desktop and desktop-v2 files; original damp "
        "blotches, stone speckle and grass flecks."
    )
    entries[-1]["srgb"] = True
    entries[-1]["tileMeters"] = 3.1

    normal = load_rgb("public/assets/desktop/final/road-gravel-normal.webp",
                      512)
    entries.append(save_webp(normal, "shoulder-normal.webp", 90))
    entries[-1]["provenance"] = (
        "Poly Haven rocky_gravel CC0 1.0 normal, re-encoded at 512."
    )
    entries[-1]["srgb"] = False
    return entries


def build_grassdirt(rng: np.random.Generator) -> list[dict]:
    size = 1024
    grass = load_rgb("public/assets/desktop-v2/grass-color.webp", size)
    dirt = load_rgb("public/assets/desktop-v2/dirt-color.webp", size)
    mask = tileable_noise(rng, size, 90, 6)
    mask = np.clip((mask - 0.28) / 0.45, 0, 1)[..., None]
    color = dirt * (1.0 - mask) + grass * mask
    color *= np.array([0.74, 0.78, 0.66], dtype=np.float32)
    gray = color.mean(axis=-1, keepdims=True)
    color = color * 0.72 + gray * 0.28
    litter = speckle(rng, size, 7000, (0.7, 2.0))
    color += litter[..., None] * np.array([0.05, 0.035, 0.01],
                                          dtype=np.float32)
    entries = [save_webp(color, "grassdirt-color.webp", 88)]
    entries[-1]["provenance"] = (
        "Composite of Poly Haven leafy_grass and gravel_road CC0 1.0 "
        "via existing desktop-v2 files; original patch mask and litter "
        "speckle. Outer splat blend layer for the road relief."
    )
    entries[-1]["srgb"] = True
    entries[-1]["tileMeters"] = 4.3
    return entries


def build_decal_atlas(rng: np.random.Generator) -> list[dict]:
    """Original painted 2x2 atlas: crack, patch, tar seam, tire mark."""
    ss = 2048
    cell = ss // 2
    img = Image.new("RGBA", (ss, ss), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Cell 0,0: branching crack network, dark core with pale dust rim.
    def crack(x: float, y: float, angle: float, length: float,
              width: float, depth: int) -> None:
        steps = max(4, int(length / 26))
        px, py = x, y
        for i in range(steps):
            angle += rng.uniform(-0.42, 0.42)
            nx = px + math.cos(angle) * length / steps
            ny = py + math.sin(angle) * length / steps
            w = max(1.0, width * (1.0 - i / steps * 0.7))
            draw.line([px, py, nx, ny], fill=(196, 188, 172, 70),
                      width=int(w * 2.6))
            draw.line([px, py, nx, ny], fill=(16, 15, 14, 235),
                      width=int(w))
            if depth < 2 and rng.random() < 0.30:
                crack(px, py, angle + rng.choice([-1, 1]) * rng.uniform(0.6, 1.2),
                      length * rng.uniform(0.3, 0.55), width * 0.6, depth + 1)
            px, py = nx, ny

    crack(cell * 0.08, cell * 0.55, -0.25, cell * 0.9, 10.0, 0)
    crack(cell * 0.45, cell * 0.95, -1.9, cell * 0.55, 5.0, 0)
    crack(cell * 0.85, cell * 0.10, 2.4, cell * 0.5, 4.5, 0)

    # Cell 1,0: repair patch, darker fresh asphalt, tar border, feather.
    px0, py0 = cell + 70, 90
    px1, py1 = ss - 80, cell - 110
    patch = Image.new("RGBA", (ss, ss), (0, 0, 0, 0))
    pdraw = ImageDraw.Draw(patch)
    pdraw.rounded_rectangle([px0, py0, px1, py1], radius=36,
                            fill=(24, 25, 27, 255))
    for _ in range(9000):
        x = rng.uniform(px0, px1)
        y = rng.uniform(py0, py1)
        r = rng.uniform(0.8, 2.6)
        v = int(rng.uniform(38, 96))
        pdraw.ellipse([x - r, y - r, x + r, y + r], fill=(v, v, v + 4, 255))
    pdraw.rounded_rectangle([px0, py0, px1, py1], radius=36,
                           outline=(10, 10, 11, 255), width=14)
    patch = patch.filter(ImageFilter.GaussianBlur(3.0))
    img.alpha_composite(patch)

    # Cell 0,1: wavy tar seam ribbon with glossy dark core.
    points = []
    for i in range(41):
        t = i / 40
        x = 40 + t * (cell - 80)
        y = cell + cell * 0.5 + math.sin(t * 9.0) * 46 + rng.uniform(-9, 9)
        points.append((x, y))
    draw.line(points, fill=(12, 12, 13, 120), width=52, joint="curve")
    draw.line(points, fill=(14, 14, 15, 235), width=30, joint="curve")
    draw.line([(x, y - 6) for x, y in points], fill=(70, 72, 76, 90),
              width=7, joint="curve")

    # Cell 1,1: paired tire marks with tread breakup.
    for lane in (0.34, 0.66):
        cx = cell + cell * lane
        for i in range(90):
            t = i / 90
            y = cell + 30 + t * (cell - 60)
            x = cx + math.sin(t * 4.2 + lane * 5.0) * 26
            w = 58 * (0.75 + 0.25 * math.sin(t * 22.0))
            alpha = int(165 * (0.55 + 0.45 * abs(math.sin(t * math.pi))))
            if rng.random() < 0.05:
                continue
            draw.rounded_rectangle([x - w / 2, y - 14, x + w / 2, y + 14],
                                   radius=8, fill=(18, 17, 16, alpha))
    img = img.resize((1024, 1024), Image.LANCZOS)
    path = OUT / "decal-atlas.webp"
    img.save(path, "WEBP", quality=90, method=6)
    data = path.read_bytes()
    return [{
        "file": "decal-atlas.webp",
        "width": 1024,
        "height": 1024,
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "provenance": (
            "Original painted artwork by tools/generate_road_textures.py: "
            "crack network, repair patch, tar seam and tire marks in a "
            "2x2 atlas. No external source."
        ),
        "srgb": True,
        "cells": ["crack", "patch", "tarSeam", "tireMark"],
    }]


def build_marking(rng: np.random.Generator) -> list[dict]:
    """Worn road paint strip, tileable along its length."""
    w, h = 256, 1024
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    edge = np.clip(1.0 - np.abs(xx - w / 2) / (w * 0.42), 0, 1)
    edge = np.clip(edge * 3.0, 0, 1)
    erosion = tileable_noise(rng, h, 120, 26)[:h, :w]
    wear = np.clip(0.25 + erosion * 0.95, 0, 1)
    chips = speckle(rng, h, 5000, (1.0, 4.5))[:h, :w]
    alpha = edge * wear * (1.0 - chips * 0.45)
    paint = np.zeros((h, w, 4), dtype=np.float32)
    tint = 0.82 + tileable_noise(rng, h, 60, 8)[:h, :w] * 0.16
    paint[..., 0] = 0.88 * tint
    paint[..., 1] = 0.86 * tint
    paint[..., 2] = 0.78 * tint
    paint[..., 3] = np.clip(alpha, 0, 1) * 0.94
    path = OUT / "marking-worn.webp"
    Image.fromarray((paint * 255).astype(np.uint8), "RGBA").save(
        path, "WEBP", quality=90, method=6)
    data = path.read_bytes()
    return [{
        "file": "marking-worn.webp",
        "width": w,
        "height": h,
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "provenance": (
            "Original worn road paint strip painted by "
            "tools/generate_road_textures.py. No external source, no "
            "brand or reference marking copied."
        ),
        "srgb": True,
    }]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    entries: list[dict] = []
    entries += build_asphalt(rng)
    entries += build_shoulder(rng)
    entries += build_grassdirt(rng)
    entries += build_decal_atlas(rng)
    entries += build_marking(rng)
    manifest = {
        "generated": "2026-12-26",
        "purpose": (
            "Road relief mesh textures for src/render/roadRelief.ts. "
            "Photographic bases are existing CC0 1.0 Poly Haven files "
            "already ledgered in docs/LICENSES.md; all grading, "
            "compositing and painted detail is original work by "
            "tools/generate_road_textures.py."
        ),
        "licenceSummary": (
            "CC0 1.0 Universal photographic bases, original derivations. "
            "No attribution required. Coordinator should add these rows "
            "to docs/LICENSES.md at integration time."
        ),
        "totalBytes": sum(e["bytes"] for e in entries),
        "assets": entries,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    for entry in entries:
        print(entry["file"], entry["width"], "x", entry["height"],
              entry["bytes"], "bytes")
    print("total", manifest["totalBytes"], "bytes")


if __name__ == "__main__":
    main()
