#!/usr/bin/env python3
"""Texture tier pass: resize low frequency maps, re-encode the
heaviest color maps at a measured quality floor.

Residency is the target, not just download bytes. A 1024 map
is 5.3 MiB of RGBA GPU memory with mips, a 512 map is
1.3 MiB, a 2048 map is 21.3 MiB. Roughness and ORM style
data is low frequency, so halving it is invisible at chase
distance and quarters its residency. The three 2048 building
normal maps halve to 1024 with vectors renormalized after
the resize, matching the rest of the facade pack. Atlas and
roof color halve to 1024 for the same reason: both are
repeat or atlas surfaces read at distance, never hero close
ups. Hero close surfaces keep their size on purpose: road
asphalt, ground color, cliff, bark, rock, alpha cards and
the sign atlas are not touched here.

Re-encode targets were measured before this pass: WebP
quality 84 against the shipped files holds PSNR at or above
39 dB on ground and asphalt detail and at or above 40 dB on
the desktop-v2 ground layers, alpha height field included,
which clears the 38 dB floor tools/compress_assets.py uses
for that alpha. A file is only replaced when the new encode
is smaller.

Manifests that carry bytes or dimensions for a changed file
are updated in place: desktop-v2 and desktop-v3 buildings.
The desktop manifest carries no sizes. Licence ledger rows
in docs/LICENSES.md are a coordinator update; this tool
prints the new numbers for that pass.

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
RESIZE = [
    ("assets/desktop-v3/buildings/metal-roof-normal.webp", 1024, 92, "normal"),
    ("assets/desktop-v3/buildings/roof-tile-normal.webp", 1024, 92, "normal"),
    ("assets/desktop-v3/buildings/siding-normal.webp", 1024, 92, "normal"),
    ("assets/desktop/final/road-asphalt-rough.webp", 512, 88, "data"),
    ("assets/desktop/final/road-concrete-rough.webp", 512, 88, "data"),
    ("assets/desktop/final/road-gravel-rough.webp", 512, 88, "data"),
    ("assets/desktop/final/road-dirt-rough.webp", 512, 88, "data"),
    ("assets/desktop/asphalt-rough.webp", 512, 88, "data"),
    ("assets/desktop/grass-leafy-rough.webp", 512, 88, "data"),
    ("assets/desktop/rock-face-rough.webp", 512, 88, "data"),
    ("assets/desktop/cliff-rough.webp", 512, 88, "data"),
    ("assets/desktop-v2/grass-normal.webp", 512, 92, "normal"),
    ("assets/desktop-v2/forest-normal.webp", 512, 92, "normal"),
    ("assets/desktop-v2/cliff-normal.webp", 512, 92, "normal"),
    ("assets/desktop-v2/gravel-normal.webp", 512, 92, "normal"),
    ("assets/desktop/final/atlas-color.webp", 1024, 84, "color"),
    ("assets/desktop/final/roof-color.webp", 1024, 84, "color"),
]

# (relative path, webp quality) same dimensions, smaller file.
REENCODE = [
    ("assets/desktop-v2/grass-color.webp", 84),
    ("assets/desktop-v2/forest-color.webp", 84),
    ("assets/desktop-v2/cliff-color.webp", 84),
    ("assets/desktop-v2/dirt-color.webp", 84),
    ("assets/desktop-v2/scree-color.webp", 84),
    ("assets/desktop-v2/concrete-color.webp", 84),
    ("assets/desktop/final/ground-color.webp", 84),
    ("assets/desktop/final/asphalt-detail-color.webp", 84),
]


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
    v2_path = PUBLIC / "assets/desktop-v2/manifest.json"
    if v2_path.exists():
        manifest = json.loads(v2_path.read_text())
        touched = False
        for section in ("layers", "normals"):
            for entry in manifest.get(section, []):
                rel = f"assets/desktop-v2/{entry['file']}"
                if rel in changed:
                    info = changed[rel]
                    entry["bytes"] = info["bytesAfter"]
                    entry["sha256"] = info["sha256After"]
                    entry["width"] = info["widthAfter"]
                    entry["height"] = info["heightAfter"]
                    touched = True
        if touched:
            entries = manifest.get("layers", []) + manifest.get("normals", [])
            manifest["totalBytes"] = sum(e["bytes"] for e in entries)
            pixels = sum(e["width"] * e["height"] for e in entries)
            manifest["totalMegapixels"] = round(pixels / 1_000_000, 3)
            manifest["gpuMegabytesWithMips"] = round(
                sum(residency(e["width"], e["height"]) for e in entries)
                / 1_000_000, 1
            )
            v2_path.write_text(json.dumps(manifest, indent=1) + "\n")
            updated.append(str(v2_path.relative_to(ROOT)))
    buildings_path = PUBLIC / "assets/desktop-v3/buildings/manifest.json"
    if buildings_path.exists():
        manifest = json.loads(buildings_path.read_text())
        touched = False
        for entry in manifest.get("files", []):
            rel = f"assets/desktop-v3/buildings/{entry['file']}"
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
