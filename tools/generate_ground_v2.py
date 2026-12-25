#!/usr/bin/env python3
"""Ground photographic layer pack for Arca Sport (asset cycle v2).

Derives six tiling ground layers plus four detail normals into
public/assets/desktop-v2/ from the verified CC0 photographic source
pack recorded per file in docs/desktop-sources.json (Poly Haven,
CC0 1.0 Universal, verified on each asset page). Point
ARCA_DESKTOP_SRC at the raw source folder to regenerate; the default
search also checks the workspace source archive used by
tools/generate_desktop_textures.py. No reference game assets, brand
marks or copied artwork are used.

Each color map is graded into one late afternoon coastal palette,
has its source AO baked in at partial strength so crevices keep
contact depth under flat light, and carries a height field in the
alpha channel (mapped to 0.35..1.0) that the ground blend shader in
src/render/textures.ts uses for height sharpened layer transitions.
Normals ship at 1024 and stay linear data. Tile sizes in metres are
recorded in the manifest and mirrored as shader constants.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "public", "assets", "desktop-v2")
REPO_DESKTOP = os.path.join(ROOT, "public", "assets", "desktop")


def source_dir() -> str:
    env = os.environ.get("ARCA_DESKTOP_SRC")
    candidates = [
        env,
        os.path.expanduser("~/workspace/your_files/arca-sport-desktop-sources"),
        REPO_DESKTOP,
    ]
    for cand in candidates:
        if cand and os.path.isfile(os.path.join(cand, "grass-leafy-color.webp")):
            return cand
    raise SystemExit(
        "CC0 source pack not found. Set ARCA_DESKTOP_SRC to the folder "
        "holding grass-leafy-color.webp and the other raw sources "
        "recorded in docs/desktop-sources.json."
    )


SRC = source_dir()


def load(name: str) -> Image.Image:
    path = os.path.join(SRC, name)
    if not os.path.isfile(path):
        # Grass and cliff normals were already derived into the repo
        # desktop pack from the same verified assets.
        path = os.path.join(REPO_DESKTOP, name)
    return Image.open(path).convert("RGB")


def grade(img: Image.Image, gains, saturation=1.0, contrast=1.0,
          brightness=1.0) -> np.ndarray:
    out = img
    if saturation != 1.0:
        out = ImageEnhance.Color(out).enhance(saturation)
    if contrast != 1.0:
        out = ImageEnhance.Contrast(out).enhance(contrast)
    if brightness != 1.0:
        out = ImageEnhance.Brightness(out).enhance(brightness)
    arr = np.asarray(out).astype(np.float32)
    arr *= np.array(gains, dtype=np.float32)
    return arr


def height_field(color_arr: np.ndarray, ao: Image.Image | None,
                 ao_weight: float, size: int) -> np.ndarray:
    """Height from source AO plus albedo luminance detail."""
    lum = (color_arr[..., 0] * 0.299 + color_arr[..., 1] * 0.587
           + color_arr[..., 2] * 0.114) / 255.0
    lo, hi = np.percentile(lum, 4), np.percentile(lum, 96)
    lum_n = np.clip((lum - lo) / max(hi - lo, 1e-4), 0, 1)
    if ao is not None:
        ao_arr = np.asarray(ao.resize((size, size), Image.LANCZOS)).astype(np.float32) / 255.0
        h = ao_weight * ao_arr + (1.0 - ao_weight) * lum_n
    else:
        h = lum_n
    return 0.35 + 0.65 * np.clip(h, 0, 1)


# name, source color, source ao, size, tile metres, gains, saturation,
# contrast, brightness, ao bake strength, height ao weight, provenance
LAYERS = [
    ("grass", "grass-leafy-color.webp", "grass-leafy-ao.webp", 2048, 3.2,
     (0.58, 0.78, 0.58), 1.16, 1.08, 1.0, 0.55, 0.55,
     "Poly Haven leafy_grass, CC0 1.0, source tile 2.0 m"),
    ("forest", "forest-floor-color.webp", "forest-floor-ao.webp", 2048, 3.6,
     (0.55, 0.68, 0.66), 1.06, 1.10, 1.0, 0.62, 0.65,
     "Poly Haven forest_leaves_02, CC0 1.0, source tile 3.0 m"),
    ("dirt", "dirt-road-color.webp", "dirt-road-ao.webp", 1536, 2.8,
     (0.80, 0.84, 0.84), 0.96, 1.07, 1.0, 0.35, 0.40,
     "Poly Haven gravel_road, CC0 1.0, source tile 2.0 m"),
    ("scree", "gravel-color.webp", "gravel-ao.webp", 1536, 2.4,
     (0.88, 1.00, 1.24), 0.82, 1.09, 0.97, 0.60, 0.75,
     "Poly Haven rocky_gravel, CC0 1.0, source tile 1.81 m"),
    ("cliff", "cliff-color.webp", "cliff-ao.webp", 2048, 2.9,
     (0.84, 1.00, 1.28), 0.84, 1.10, 1.0, 0.30, 0.25,
     "Poly Haven cliff_side, CC0 1.0, source tile 1.83 m"),
    ("concrete", "concrete-color.webp", "concrete-ao.webp", 1536, 3.4,
     (1.16, 1.15, 1.12), 0.72, 1.06, 1.04, 0.30, 0.35,
     "Poly Haven concrete_floor_worn_001, CC0 1.0, source tile 3.0 m"),
]

NORMALS = [
    ("grass-normal", "grass-leafy-normal.webp",
     "Poly Haven leafy_grass OpenGL normal, CC0 1.0, via repo desktop pack"),
    ("forest-normal", "forest-floor-normal.webp",
     "Poly Haven forest_leaves_02 OpenGL normal, CC0 1.0"),
    ("cliff-normal", "cliff-normal.webp",
     "Poly Haven cliff_side OpenGL normal, CC0 1.0, via repo desktop pack"),
    ("gravel-normal", "gravel-normal.webp",
     "Poly Haven rocky_gravel OpenGL normal, CC0 1.0"),
]


def save_webp(img: Image.Image, name: str, quality: int = 85) -> dict:
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    img.save(path, "WEBP", quality=quality, alpha_quality=72, method=5)
    data = open(path, "rb").read()
    print(f"{name} {img.width}x{img.height} {len(data)} bytes")
    return {
        "file": name,
        "width": img.width,
        "height": img.height,
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def main() -> None:
    manifest = {
        "generated": "2026-12-25",
        "purpose": "Ground photographic layers for the blend shader in "
                   "src/render/textures.ts. Color maps are sRGB with a "
                   "height field in alpha (0.35..1.0). Normals are "
                   "linear OpenGL tangent space. All repeat wrap.",
        "licenceSummary": "Every photographic source is CC0 1.0 "
                          "Universal from Poly Haven, verified per asset "
                          "in docs/desktop-sources.json. Grades, AO bake "
                          "and height fields are original derivations "
                          "for Arca Sport. No attribution required.",
        "generator": "tools/generate_ground_v2.py",
        "layers": [],
        "normals": [],
    }
    for (name, color_file, ao_file, size, tile_m, gains, sat, con,
         bri, ao_bake, height_ao, provenance) in LAYERS:
        color = load(color_file).resize((size, size), Image.LANCZOS)
        arr = grade(color, gains, sat, con, bri)
        ao = None
        ao_path = os.path.join(SRC, ao_file)
        if os.path.isfile(ao_path):
            ao = Image.open(ao_path).convert("L")
            ao_arr = np.asarray(
                ao.resize((size, size), Image.LANCZOS)).astype(np.float32) / 255.0
            arr *= (1.0 - ao_bake + ao_bake * ao_arr)[..., None]
        height = height_field(arr, ao, height_ao, size)
        # Height only steers blend interlock at centimetre scale.
        # Blur and quantize it so the alpha channel does not triple
        # the WebP download with per pixel noise.
        h_img = Image.fromarray((height * 255.0).astype(np.uint8), "L")
        h_img = h_img.filter(ImageFilter.GaussianBlur(1.7))
        height = (np.round(np.asarray(h_img).astype(np.float32) / 9.0) * 9.0) / 255.0
        rgba = np.dstack([np.clip(arr, 0, 255), height * 255.0]).astype(np.uint8)
        entry = save_webp(Image.fromarray(rgba, "RGBA"), f"{name}-color.webp")
        entry.update({
            "layer": name,
            "tileMeters": tile_m,
            "texelsPerMeter": round(size / tile_m),
            "source": color_file,
            "provenance": provenance,
            "grade": {"gains": gains, "saturation": sat, "contrast": con,
                      "brightness": bri, "aoBake": ao_bake},
            "meanRgb": [round(float(v), 1) for v in rgba[..., :3].reshape(-1, 3).mean(axis=0)],
        })
        manifest["layers"].append(entry)
    for name, file, provenance in NORMALS:
        normal = load(file).resize((1024, 1024), Image.LANCZOS)
        entry = save_webp(normal, f"{name}.webp", quality=84)
        entry.update({"source": file, "provenance": provenance})
        manifest["normals"].append(entry)
    total_bytes = sum(e["bytes"] for e in manifest["layers"] + manifest["normals"])
    total_mp = sum(e["width"] * e["height"]
                   for e in manifest["layers"] + manifest["normals"]) / 1e6
    manifest["totalBytes"] = total_bytes
    manifest["totalMegapixels"] = round(total_mp, 2)
    manifest["gpuMegabytesWithMips"] = round(total_mp * 4 * 4 / 3, 1)
    with open(os.path.join(OUT, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    print(f"total {total_bytes} bytes, {total_mp:.2f} MP, "
          f"GPU about {manifest['gpuMegabytesWithMips']} MB with mips")


if __name__ == "__main__":
    sys.exit(main())
