#!/usr/bin/env python3
"""Seamless nature surface pack for Arca Sport (desktop-v4/nature).

Why this pack exists: the 0.10.0 nature audit measured the shipped
ground layers and found the Minecraft read was not texel density.
Color tiles carried 452 to 706 texels per metre, but the source
photographs were resized full frame and repeat wrapped, so every
2.4 to 3.6 m tile edge ruled a seam line down the corridor (seam
gradient 1.17 to 1.92 times the interior gradient on dirt, scree,
cliff and concrete). Height packed in the color alpha ran down to
0.35, which quantizes RGB through premultiplied decode into visible
banding. Grass and forest saturation averaged 0.59 and 0.66 in HSV,
well past natural ground under a warm sun and grade. Dirt and
concrete luminance standard deviation sat near 0.02 with an 8 px
WebP block boundary ratio near 1.4, so smooth soil printed codec
blocks instead of grain.

This generator derives a drop in replacement set from the CC0
photographic files already shipped and ledgered in docs/LICENSES.md
(Poly Haven leafy_grass, forest_leaves_02, gravel_road, rocky_gravel,
cliff_side, concrete_floor_worn_001, asphalt_02, plus the rock face
and bark sets). No new external source is introduced. Every output
is an original derivation:

- seamless tiling by offset crossfade: the image blends with its
  half offset copy under a mask that reaches one at both edges, so
  opposite borders are adjacent columns of the original photograph
  and the repeat seam disappears without mirror symmetry axes;
- natural grade: saturation scaled toward luminance per layer,
  cliff and rock cooled out of the orange register, sand derived
  from scree and dirt at low saturation for the shore register;
- micro grain restored with a high pass of the same photograph, so
  smooth dirt and concrete carry aggregate instead of codec blocks;
- height alpha remapped from 0.35..1.0 to 0.72..1.0, keeping the
  height sharpened splat blend alive while premultiplied decode
  keeps most of the RGB precision;
- normals seamless blended and renormalized, never mirrored, so
  tangent direction stays honest across the tile border.

Outputs land in public/assets/desktop-v4/nature with a manifest
recording provenance, dimensions, bytes, sha256 and before after
seam and saturation statistics. Dimensions match the files they
replace, so GPU residency is unchanged when the loader paths move.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np
from PIL import Image, ImageFilter

ROOT = os.path.join(os.path.dirname(__file__), "..")
ASSETS = os.path.join(ROOT, "public", "assets")
OUT = os.path.join(ASSETS, "desktop-v4", "nature")


def load(rel: str, size: int | None = None) -> np.ndarray:
    img = Image.open(os.path.join(ASSETS, rel)).convert("RGBA")
    if size and img.width != size:
        img = img.resize((size, size), Image.LANCZOS)
    return np.asarray(img).astype(np.float32)


def seamless(arr: np.ndarray) -> np.ndarray:
    """Offset crossfade tiling. Mask is one at both borders and zero
    at the centre, with a smoothstep profile, so the blend partner
    (the half offset copy) owns the border columns and opposite
    edges meet as neighbours from the source photograph."""
    h, w = arr.shape[:2]
    def ramp(n: int) -> np.ndarray:
        # One at the border column, zero 16 percent into the tile.
        # A full width mask ghosted the whole photograph and made
        # already tileable Poly Haven normals worse; the narrow
        # band leaves the interior untouched.
        idx = np.arange(n, dtype=np.float32)
        dist = np.minimum(idx, n - 1 - idx)
        t = np.clip(1.0 - dist / (0.16 * n), 0.0, 1.0)
        return (t * t * (3.0 - 2.0 * t)).astype(np.float32)
    ry = ramp(h)[:, None, None]
    rx = ramp(w)[None, :, None]
    mask = np.maximum(rx, ry)
    shifted = np.roll(arr, (h // 2, w // 2), axis=(0, 1))
    return arr * (1.0 - mask) + shifted * mask


def grade(arr: np.ndarray, saturation: float,
          tint: tuple[float, float, float] = (1.0, 1.0, 1.0),
          lift: float = 1.0) -> np.ndarray:
    out = arr.copy()
    rgb = out[:, :, :3]
    lum = rgb.mean(axis=2, keepdims=True)
    rgb = lum + (rgb - lum) * saturation
    rgb = rgb * np.array(tint, dtype=np.float32) * lift
    out[:, :, :3] = rgb
    return out


def micro_grain(arr: np.ndarray, amount: float) -> np.ndarray:
    """Add the photograph high pass back at two scales so smooth
    registers keep aggregate grain after the seamless crossfade."""
    if amount <= 0:
        return arr
    out = arr.copy()
    img = Image.fromarray(np.clip(arr[:, :, :3], 0, 255).astype(np.uint8))
    # Wrap padded blur: a plain blur clamps at the border and
    # prints its own seam back into the seamless tile.
    pad = 10
    padded = Image.fromarray(np.pad(
        np.asarray(img), ((pad, pad), (pad, pad), (0, 0)), mode="wrap"))
    blur = np.asarray(padded.filter(
        ImageFilter.GaussianBlur(2.2))).astype(np.float32)[pad:-pad, pad:-pad]
    high = arr[:, :, :3] - blur
    half = img.resize((img.width // 2, img.height // 2), Image.LANCZOS)
    half = half.resize((img.width, img.height), Image.NEAREST)
    half_pad = Image.fromarray(np.pad(
        np.asarray(half), ((pad, pad), (pad, pad), (0, 0)), mode="wrap"))
    half_blur = np.asarray(half_pad.filter(
        ImageFilter.GaussianBlur(1.4))).astype(np.float32)[pad:-pad, pad:-pad]
    high2 = np.asarray(half).astype(np.float32) - half_blur
    # Deterministic aggregate speckle at pixel scale. Smooth soil
    # photographs carry almost no high frequency of their own, so
    # the codec block grid was the finest detail on dirt and
    # concrete. Wrap blurred noise breaks the 8 px grid without
    # touching the tile seam.
    rng = np.random.default_rng(20261228)
    noise = rng.normal(0.0, 1.0, arr.shape[:2]).astype(np.float32)
    noise_img = Image.fromarray(np.pad(
        ((noise - noise.min()) / max(noise.max() - noise.min(), 1e-6)
         * 255).astype(np.uint8), ((pad, pad), (pad, pad)), mode="wrap"))
    noise_soft = np.asarray(noise_img.filter(
        ImageFilter.GaussianBlur(0.7))).astype(np.float32)[pad:-pad, pad:-pad]
    speckle = (noise_soft - noise_soft.mean()) / max(noise_soft.std(), 1e-6)
    out[:, :, :3] = (arr[:, :, :3] + high * amount + high2 * amount * 0.45
                     + speckle[:, :, None] * amount * 5.5)
    return out


def remap_height(arr: np.ndarray, floor: float = 0.72) -> np.ndarray:
    out = arr.copy()
    alpha = np.clip(out[:, :, 3] / 255.0, 0.0, 1.0)
    # Source height alpha spans roughly 0.35..1.0. Normalize that
    # span, then pack it into floor..1.0.
    norm = np.clip((alpha - 0.35) / 0.65, 0.0, 1.0)
    out[:, :, 3] = (floor + norm * (1.0 - floor)) * 255.0
    return out


def opaque(arr: np.ndarray) -> np.ndarray:
    out = arr.copy()
    out[:, :, 3] = 255.0
    return out


def normal_finish(arr: np.ndarray, strength: float = 1.06) -> np.ndarray:
    out = arr.copy()
    xy = (out[:, :, :2] / 255.0) * 2.0 - 1.0
    xy *= strength
    z = np.sqrt(np.clip(1.0 - (xy[:, :, 0] ** 2 + xy[:, :, 1] ** 2), 0.04, 1.0))
    out[:, :, 0] = (xy[:, :, 0] * 0.5 + 0.5) * 255.0
    out[:, :, 1] = (xy[:, :, 1] * 0.5 + 0.5) * 255.0
    out[:, :, 2] = z * 255.0
    out[:, :, 3] = 255.0
    return out


def stats(arr: np.ndarray) -> dict:
    rgb = np.clip(arr[:, :, :3], 0, 255) / 255.0
    lum = rgb.mean(axis=2)
    mx = rgb.max(axis=2)
    mn = rgb.min(axis=2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    gx = np.abs(np.diff(lum, axis=1))
    gy = np.abs(np.diff(lum, axis=0))
    interior = max((gx.mean() + gy.mean()) / 2.0, 1e-9)
    seam = (np.abs(lum[:, 0] - lum[:, -1]).mean()
            + np.abs(lum[0, :] - lum[-1, :]).mean()) / 2.0 / interior
    block = ((gx[:, 7::8].mean() + gy[7::8, :].mean()) / 2.0) / interior
    return {
        "meanRgb": [round(float(v), 1) for v in rgb.reshape(-1, 3).mean(axis=0) * 255],
        "lumMean": round(float(lum.mean()), 3),
        "lumStd": round(float(lum.std()), 3),
        "satMean": round(float(sat.mean()), 3),
        "seamRatio": round(float(seam), 3),
        "block8Ratio": round(float(block), 3),
        "alphaMin": round(float(arr[:, :, 3].min() / 255.0), 3),
    }


def save(arr: np.ndarray, name: str, quality: int) -> dict:
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")
    if float(arr[:, :, 3].min()) >= 254.5:
        img = img.convert("RGB")
    img.save(path, "WEBP", quality=quality, alpha_quality=80, method=4)
    data = open(path, "rb").read()
    print(f"{name} {img.width}x{img.height} {len(data)} bytes")
    return {
        "file": name,
        "width": img.width,
        "height": img.height,
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


# name, source, size, saturation, tint, lift, grain, height alpha,
# tile metres, provenance
COLORS = [
    ("grass-color.webp", "desktop-v2/grass-color.webp", None, 0.76,
     (0.97, 1.0, 0.94), 1.0, 0.22, True, 3.2,
     "Poly Haven leafy_grass CC0 1.0 via desktop-v2 grass layer"),
    ("forest-color.webp", "desktop-v2/forest-color.webp", None, 0.70,
     (0.98, 1.0, 0.95), 1.04, 0.22, True, 3.6,
     "Poly Haven forest_leaves_02 CC0 1.0 via desktop-v2 forest layer"),
    ("dirt-color.webp", "desktop-v2/dirt-color.webp", None, 0.82,
     (0.98, 1.0, 1.02), 1.0, 0.85, True, 2.8,
     "Poly Haven gravel_road CC0 1.0 via desktop-v2 dirt layer"),
    ("scree-color.webp", "desktop-v2/scree-color.webp", None, 0.80,
     (0.96, 1.0, 1.05), 1.05, 0.30, True, 2.4,
     "Poly Haven rocky_gravel CC0 1.0 via desktop-v2 scree layer"),
    ("cliff-color.webp", "desktop-v2/cliff-color.webp", None, 0.86,
     (0.96, 1.0, 1.05), 0.98, 0.34, True, 2.9,
     "Poly Haven cliff_side CC0 1.0 via desktop-v2 cliff layer"),
    ("concrete-color.webp", "desktop-v2/concrete-color.webp", None, 0.88,
     (0.99, 1.0, 1.01), 1.0, 0.60, True, 3.4,
     "Poly Haven concrete_floor_worn_001 CC0 1.0 via desktop-v2 concrete layer"),
    ("asphalt-color.webp", "desktop-v3/road/asphalt-color.webp", None, 0.92,
     (0.99, 1.0, 1.02), 1.0, 0.30, False, 5.55,
     "Poly Haven asphalt_02 CC0 1.0 via desktop-v3 road asphalt"),
    ("shoulder-color.webp", "desktop-v3/road/shoulder-color.webp", None, 0.76,
     (0.96, 1.0, 1.05), 1.02, 0.34, False, 3.1,
     "Poly Haven rocky_gravel and gravel_road CC0 1.0 via desktop-v3 shoulder"),
    ("grassdirt-color.webp", "desktop-v3/road/grassdirt-color.webp", None, 0.78,
     (0.97, 1.0, 0.95), 1.03, 0.30, False, 4.3,
     "Poly Haven leafy_grass and gravel_road CC0 1.0 via desktop-v3 grass dirt"),
    ("rock-color.webp", "desktop/rock-face-color.webp", None, 0.84,
     (0.96, 1.0, 1.05), 0.94, 0.32, False, 5.0,
     "Rock face CC0 set via desktop pack, ledgered in docs/LICENSES.md"),
    ("bark-color.webp", "desktop/bark-broadleaf-color.webp", None, 0.84,
     (0.98, 1.0, 1.0), 1.0, 0.26, False, 2.2,
     "Bark broadleaf CC0 set via desktop pack, ledgered in docs/LICENSES.md"),
]

NORMALS = [
    ("grass-normal.webp", "desktop-v2/grass-normal.webp", None, 3.2,
     "Poly Haven leafy_grass CC0 1.0 normal via desktop-v2"),
    ("forest-normal.webp", "desktop-v2/forest-normal.webp", None, 3.6,
     "Poly Haven forest_leaves_02 CC0 1.0 normal via desktop-v2"),
    ("cliff-normal.webp", "desktop/cliff-normal.webp", 1024, 2.9,
     "Poly Haven cliff_side CC0 1.0 normal via desktop pack"),
    ("gravel-normal.webp", "desktop-v2/gravel-normal.webp", None, 2.4,
     "Poly Haven rocky_gravel CC0 1.0 normal via desktop-v2"),
    ("dirt-normal.webp", "desktop/final/road-dirt-normal.webp", 1024, 2.8,
     "Poly Haven gravel_road CC0 1.0 normal via desktop road dirt set"),
    ("concrete-normal.webp", "desktop/final/road-concrete-normal.webp", 1024, 3.4,
     "Poly Haven concrete_floor_worn_001 CC0 1.0 normal via desktop road concrete set"),
    ("asphalt-normal.webp", "desktop-v3/road/asphalt-normal.webp", None, 5.55,
     "Poly Haven asphalt_02 CC0 1.0 normal via desktop-v3 road asphalt"),
    ("shoulder-normal.webp", "desktop-v3/road/shoulder-normal.webp", None, 3.1,
     "Poly Haven rocky_gravel CC0 1.0 normal via desktop-v3 shoulder"),
    ("rock-normal.webp", "desktop/rock-face-normal.webp", None, 5.0,
     "Rock face CC0 normal via desktop pack, ledgered in docs/LICENSES.md"),
    ("bark-normal.webp", "desktop/bark-broadleaf-normal.webp", None, 2.2,
     "Bark broadleaf CC0 normal via desktop pack, ledgered in docs/LICENSES.md"),
]


def build_sand(entries: list) -> None:
    """Shore sand register: scree stones softened into damp sand with
    dirt fines, low saturation, no pale plate blowout. Original
    composite of two CC0 layers already in the pack."""
    scree = load("desktop-v2/scree-color.webp", 1024)
    dirt = load("desktop-v2/dirt-color.webp", 1024)
    blur = Image.fromarray(np.clip(scree[:, :, :3], 0, 255).astype(np.uint8))
    soft = np.asarray(blur.filter(ImageFilter.GaussianBlur(1.5))).astype(np.float32)
    base = scree.copy()
    base[:, :, :3] = soft * 0.68 + dirt[:, :, :3] * 0.32
    before = stats(base)
    out = seamless(base)
    out = grade(out, 0.52, (1.02, 1.0, 0.94), 1.28)
    out = micro_grain(out, 0.72)
    out = opaque(out)
    entry = save(out, "sand-color.webp", 89)
    entry.update({
        "tileMeters": 3.0,
        "provenance": "Original composite of Poly Haven rocky_gravel and "
                      "gravel_road CC0 1.0 layers from desktop-v2",
        "before": before, "after": stats(out),
    })
    entries.append(entry)
    nrm = load("desktop-v2/gravel-normal.webp", 512)
    n_before = stats(nrm)
    n_out = normal_finish(seamless(nrm), 0.72)
    n_entry = save(n_out, "sand-normal.webp", 92)
    n_entry.update({
        "tileMeters": 3.0,
        "provenance": "Poly Haven rocky_gravel CC0 1.0 normal, softened for sand",
        "before": n_before, "after": stats(n_out),
    })
    entries.append(n_entry)


# Blend partners for registers whose source photograph is too
# smooth or too blotchy to carry the surface alone. Dirt gains
# scree aggregate, shoulder gains dirt fines over its camouflage
# blotches. Both partners are CC0 layers already in the pack.
BLENDS = {
    "dirt-color.webp": ("desktop-v2/scree-color.webp", 0.34),
    "shoulder-color.webp": ("desktop-v2/dirt-color.webp", 0.30),
    "grassdirt-color.webp": ("desktop-v2/forest-color.webp", 0.22),
}


def main() -> None:
    entries = []
    for (name, source, size, sat, tint, lift, grain,
         height_alpha, tile, provenance) in COLORS:
        arr = load(source, size)
        before = stats(arr)
        if name in BLENDS:
            partner_rel, partner_amt = BLENDS[name]
            partner = load(partner_rel, arr.shape[1])
            arr = arr.copy()
            arr[:, :, :3] = (arr[:, :, :3] * (1.0 - partner_amt)
                             + partner[:, :, :3] * partner_amt)
        out = seamless(arr)
        out = grade(out, sat, tint, lift)
        out = micro_grain(out, grain)
        out = remap_height(out) if height_alpha else opaque(out)
        entry = save(out, name, 89)
        entry.update({
            "source": source, "tileMeters": tile,
            "texelsPerMeter": round(entry["width"] / tile),
            "provenance": provenance,
            "before": before, "after": stats(out),
        })
        entries.append(entry)
    for name, source, size, tile, provenance in NORMALS:
        arr = load(source, size)
        before = stats(arr)
        out = normal_finish(seamless(arr))
        entry = save(out, name, 92)
        entry.update({
            "source": source, "tileMeters": tile,
            "texelsPerMeter": round(entry["width"] / tile),
            "provenance": provenance,
            "before": before, "after": stats(out),
        })
        entries.append(entry)
    # Roughness maps: seamless only, values preserved so wet and
    # polished registers keep their authored response.
    for name, source, tile, provenance in [
        ("asphalt-rough.webp", "desktop-v3/road/asphalt-rough.webp", 5.55,
         "Poly Haven asphalt_02 CC0 1.0 roughness via desktop-v3 road asphalt"),
        ("rock-rough.webp", "desktop/rock-face-rough.webp", 5.0,
         "Rock face CC0 roughness via desktop pack, ledgered in docs/LICENSES.md"),
    ]:
        arr = load(source)
        before = stats(arr)
        out = opaque(seamless(arr))
        entry = save(out, name, 90)
        entry.update({
            "source": source, "tileMeters": tile,
            "texelsPerMeter": round(entry["width"] / tile),
            "provenance": provenance,
            "before": before, "after": stats(out),
        })
        entries.append(entry)
    build_sand(entries)
    total = sum(e["bytes"] for e in entries)
    manifest = {
        "generated": "2026-12-28",
        "purpose": "Seamless nature surfaces for terrain, cliff, soil, "
                   "road shoulder, retaining rock, sand and bark. "
                   "Drop in replacements at identical dimensions for "
                   "the desktop-v2 ground layers, the desktop-v3 road "
                   "shoulder set and the desktop rock and bark sets.",
        "licenceSummary": "Every photographic source is CC0 1.0 already "
                          "shipped and ledgered in docs/LICENSES.md. "
                          "Seamless tiling, grade, grain and sand "
                          "composite are original derivations for Arca "
                          "Sport. No attribution required.",
        "generator": "tools/generate_nature_textures.py",
        "totalBytes": total,
        "assets": entries,
    }
    with open(os.path.join(OUT, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    print(f"manifest {len(entries)} files {total} bytes")


if __name__ == "__main__":
    main()
