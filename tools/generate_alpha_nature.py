#!/usr/bin/env python3
"""Re-grade and alpha-bleed the shipped CC0 foliage cutouts in place.

The 0.9.0 canopy, pine, palm, shrub and grass alpha files carried
near-black RGB under transparent texels. Every mip level and edge
sample pulled that black into leaf borders, which read as a hard
sticker halo. This original derivation keeps the same CC0 source
artwork and dimensions, desaturates the opaque leaves toward a
natural olive register, and floods transparent RGB with the nearest
opaque leaf colour so filtering can never invent a dark fringe.
Provenance for every input file is recorded in docs/LICENSES.md.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "public" / "assets" / "desktop" / "final"
FILES = {
    "canopy-alpha.webp": 0.78,
    "pine-alpha.webp": 0.84,
    "palm-alpha.webp": 0.78,
    "shrub-alpha.webp": 0.78,
    "grass-alpha.webp": 0.88,
}


def stats(rgb: np.ndarray, alpha: np.ndarray) -> dict:
    opaque = alpha > 0.55
    transparent = alpha < 0.05
    px = rgb[opaque]
    mx = px.max(axis=1)
    mn = px.min(axis=1)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    return {
        "opaqueCoverage": round(float(opaque.mean()), 4),
        "satMean": round(float(sat.mean()), 4),
        "satP90": round(float(np.quantile(sat, 0.9)), 4),
        "opaqueLum": round(float(px.mean()), 2),
        "transparentRgbLum": round(float(rgb[transparent].mean()), 2)
        if transparent.any() else None,
    }


def bleed(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Fill every transparent texel with its nearest leaf colour."""
    from scipy.ndimage import distance_transform_edt

    source = alpha > 0.35
    _, indices = distance_transform_edt(
        ~source, return_distances=True, return_indices=True
    )
    nearest = rgb[indices[0], indices[1]]
    own = np.clip(alpha * 1.6, 0, 1)[..., None]
    return rgb * own + nearest * (1.0 - own)


def grade(rgb: np.ndarray, sat_keep: float) -> np.ndarray:
    hsv = np.asarray(
        Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), "RGB")
        .convert("HSV")
    ).astype(np.float32)
    hsv[..., 1] *= sat_keep
    out = np.asarray(
        Image.fromarray(np.clip(hsv, 0, 255).astype(np.uint8), "HSV")
        .convert("RGB")
    ).astype(np.float32)
    # Lift the blue channel slightly: the old leaves sat near zero
    # blue, which is the neon yellow-green register.
    out[..., 2] = np.clip(out[..., 2] * 1.10 + 4, 0, 255)
    return out


def main() -> int:
    report = {}
    for name, sat_keep in FILES.items():
        path = FINAL / name
        image = Image.open(path).convert("RGBA")
        arr = np.asarray(image).astype(np.float32)
        rgb, alpha = arr[..., :3], arr[..., 3] / 255.0
        before = stats(rgb, alpha)
        graded = grade(rgb, sat_keep)
        filled = bleed(graded, alpha)
        out = np.dstack([np.clip(filled, 0, 255), arr[..., 3]])
        Image.fromarray(out.astype(np.uint8), "RGBA").save(
            path, "WEBP", quality=88, alpha_quality=92, method=6
        )
        after = stats(filled, alpha)
        data = path.read_bytes()
        report[name] = {
            "width": image.width,
            "height": image.height,
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "before": before,
            "after": after,
        }
        print(name, before, "->", after, len(data))
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
