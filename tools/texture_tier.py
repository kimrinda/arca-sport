#!/usr/bin/env python3
"""Texture tier pass: resize low frequency maps to the Route A
caps, with vectors renormalized for normal maps.

Caps: building facade color 1024 and ORM 512 in KTX2 (owned
by tools/encode_ktx2.mjs --tier-facade), building normals 512
WebP here, critical road roughness and normal 512 WebP here.
Normal maps stay WebP on purpose: ETC1S banding shows first
in tangent space data, so the tier lever for normals is
resolution, not codec. A 1024 map is 5.3 MiB of RGBA GPU
memory with mips, a 512 map is 1.3 MiB, so halving quarters
residency and cuts first load at the same time. Roughness is
low frequency data; halving it is invisible at chase
distance. Hero color surfaces keep their size: asphalt and
ground color, alpha cards and the sign atlas move to KTX2
instead of shrinking.

Manifests that carry bytes or dimensions for a changed file
are updated in place: jp-v1 buildings and jp-v1
nature. The desktop manifest carries no sizes. Licence
ledger rows in docs/LICENSES.md are a coordinator update;
this tool prints the new numbers for that pass.

Usage: python3 tools/texture_tier.py [--dry-run]
       [--report out.json]
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "public"

# (relative path, max dimension, webp quality, kind)
BUILDING_NORMALS = [
    "brick", "concrete", "door", "metal", "metal-roof", "paint",
    "plaster", "roof-tile", "siding", "stone", "timber",
]
RESIZE = [
    (f"assets/jp-v1/buildings/{name}-normal.webp", 512, 92, "normal")
    for name in BUILDING_NORMALS
] + [
    # Critical road data maps. Asphalt color stays 2048; its
    # roughness and normal are low frequency relief read at
    # chase distance, and roadRelief shares both files, so
    # one tier serves both loaders with no duplicate copy.
    ("assets/jp-v1/nature/asphalt-rough.webp", 512, 88, "data"),
    ("assets/jp-v1/nature/asphalt-normal.webp", 512, 92, "normal"),
    # Deferred nature normals above the 512 cap. Cliff, dirt,
    # rock and bark relief reads through the color layer and
    # macro shading at driving distance.
    ("assets/jp-v1/nature/cliff-normal.webp", 512, 92, "normal"),
    ("assets/jp-v1/nature/dirt-normal.webp", 512, 92, "normal"),
    ("assets/jp-v1/nature/rock-normal.webp", 512, 92, "normal"),
    ("assets/jp-v1/nature/bark-normal.webp", 512, 92, "normal"),
    ("assets/jp-v1/nature/concrete-normal.webp", 512, 92, "normal"),
]

# (relative path, webp quality) same dimensions, smaller file.
REENCODE = []


def residency(width: int, height: int) -> int:
    return int(width * height * 4 * 4 / 3)


def renormalize(image: Image.Image) -> Image.Image:
    """Unit length tangent space normals after a resize."""
    import numpy as np

    data = np.asarray(image.convert("RGB")).astype(np.float64) / 255.0
    vectors = data * 2.0 - 1.0
    length = np.sqrt((vectors ** 2).sum(axis=2, keepdims=True))
    length[length == 0] = 1.0
    vectors = vectors / length
    out = np.clip((vectors * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(out, "RGB")


def encode(image: Image.Image, quality: int) -> bytes:
    buffer = io.BytesIO()
    image.save(
        buffer, "WEBP", quality=quality, method=4, alpha_quality=95
    )
    return buffer.getvalue()


def psnr(before: Image.Image, after_bytes: bytes) -> float:
    import numpy as np

    after = Image.open(io.BytesIO(after_bytes)).convert("RGBA")
    a = np.asarray(before.convert("RGBA")).astype(np.float64)
    b = np.asarray(after).astype(np.float64)
    mse = float(((a - b) ** 2).mean())
    if mse == 0:
        return 99.0
    return 10 * math.log10(255 * 255 / mse)


def update_manifests(changed: dict[str, dict]) -> list[str]:
    """Refresh bytes, sha256 and dimensions where a manifest
    records them for a changed file."""
    updated = []
    buildings_path = PUBLIC / "assets/jp-v1/buildings/manifest.json"
    if buildings_path.exists():
        manifest = json.loads(buildings_path.read_text())
        touched = False
        for entry in manifest.get("files", []):
            rel = f"assets/jp-v1/buildings/{entry['file']}"
            if rel in changed:
                info = changed[rel]
                entry["bytes"] = info["bytesAfter"]
                entry["sha256"] = info["sha256After"]
                entry["dimensions"] = [info["widthAfter"], info["heightAfter"]]
                touched = True
        if touched:
            manifest["totalBytes"] = sum(
                e["bytes"] for e in manifest["files"]
            )
            buildings_path.write_text(
                json.dumps(manifest, indent=1) + "\n"
            )
            updated.append(str(buildings_path.relative_to(ROOT)))
    nature_path = PUBLIC / "assets/jp-v1/nature/manifest.json"
    if nature_path.exists():
        manifest = json.loads(nature_path.read_text())
        touched = False
        for entry in manifest.get("assets", []):
            rel = f"assets/jp-v1/nature/{entry['file']}"
            if rel in changed:
                info = changed[rel]
                entry["bytes"] = info["bytesAfter"]
                entry["sha256"] = info["sha256After"]
                entry["width"] = info["widthAfter"]
                entry["height"] = info["heightAfter"]
                touched = True
        if touched:
            manifest["totalBytes"] = sum(
                e["bytes"] for e in manifest["assets"]
            )
            nature_path.write_text(
                json.dumps(manifest, indent=1) + "\n"
            )
            updated.append(str(nature_path.relative_to(ROOT)))
    return updated


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--report", default="")
    args = parser.parse_args()

    rows = []
    changed: dict[str, dict] = {}
    for rel, max_dim, quality, kind in RESIZE:
        path = PUBLIC / rel
        if not path.exists():
            rows.append({"file": rel, "skipped": "missing"})
            continue
        image = Image.open(path)
        image.load()
        before_bytes = path.stat().st_size
        if max(image.size) <= max_dim:
            rows.append({"file": rel, "skipped": "already at tier",
                         "width": image.width, "height": image.height})
            continue
        scale = max_dim / max(image.size)
        size = (round(image.width * scale), round(image.height * scale))
        resized = image.resize(size, Image.LANCZOS)
        if kind == "normal":
            resized = renormalize(resized)
        data = encode(resized, quality)
        row = {
            "file": rel, "kind": kind,
            "widthBefore": image.width, "heightBefore": image.height,
            "widthAfter": size[0], "heightAfter": size[1],
            "bytesBefore": before_bytes, "bytesAfter": len(data),
            "residencyBefore": residency(image.width, image.height),
            "residencyAfter": residency(size[0], size[1]),
            "sha256After": hashlib.sha256(data).hexdigest(),
        }
        rows.append(row)
        changed[rel] = row
        if not args.dry_run:
            path.write_bytes(data)

    for rel, quality in REENCODE:
        path = PUBLIC / rel
        if not path.exists():
            rows.append({"file": rel, "skipped": "missing"})
            continue
        image = Image.open(path)
        image.load()
        before_bytes = path.stat().st_size
        data = encode(image, quality)
        row = {
            "file": rel, "kind": "reencode", "quality": quality,
            "widthBefore": image.width, "heightBefore": image.height,
            "widthAfter": image.width, "heightAfter": image.height,
            "bytesBefore": before_bytes, "bytesAfter": len(data),
            "residencyBefore": residency(image.width, image.height),
            "residencyAfter": residency(image.width, image.height),
            "psnr": round(psnr(image, data), 1),
            "sha256After": hashlib.sha256(data).hexdigest(),
        }
        if len(data) >= before_bytes:
            row["skipped"] = "not smaller"
            rows.append(row)
            continue
        rows.append(row)
        changed[rel] = row
        if not args.dry_run:
            path.write_bytes(data)

    manifests = [] if args.dry_run else update_manifests(changed)
    report = {
        "dryRun": args.dry_run,
        "rows": rows,
        "bytesBefore": sum(r.get("bytesBefore", 0) for r in rows),
        "bytesAfter": sum(
            r.get("bytesAfter", r.get("bytesBefore", 0)) for r in rows
        ),
        "residencyBefore": sum(r.get("residencyBefore", 0) for r in rows),
        "residencyAfter": sum(r.get("residencyAfter", 0) for r in rows),
        "manifestsUpdated": manifests,
    }
    print(json.dumps(report, indent=1))
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
