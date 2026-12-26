#!/usr/bin/env python3
"""Audit dist size, first load estimate and GLB composition.

Read only. Categories come from the dist tree, first load critical
bytes come from the loader code paths (desktop manifest entries,
desktop-v2 ground layers, slice sign atlas, wave 1 authored GLBs,
Kaze LOD0, JS and CSS bundle, index and favicon), and GLB
composition splits embedded image bytes from geometry bytes and
finds duplicate embedded images across model files by SHA256.

Usage: python3 tools/audit_dist.py [--dist dist] [--public public]
       [--json out.json]
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import struct
from pathlib import Path

# Wave 1 authored files, from loadAuthoredGateAssets in
# src/render/world.ts: building LOD1 A variants, props and coffee
# shrub singles, tree A LOD1, ground A singles.
WAVE1 = [
    "building-harbor-warehouse-lod1.glb",
    "building-village-house-lod1.glb",
    "building-coffee-farmhouse-lod1.glb",
    "building-keeper-cottage-lod1.glb",
    "building-props-cluster-lod0.glb",
    "vegetation-coffee-shrub.glb",
    "vegetation-broadleaf-lod1.glb",
    "vegetation-pine-lod1.glb",
    "vegetation-palm-lod1.glb",
    "vegetation-shrub-fern.glb",
    "vegetation-grass-clump.glb",
    "vegetation-groundcover.glb",
]
WAVE2 = [
    "building-harbor-warehouse-lod0.glb",
    "building-village-house-lod0.glb",
    "building-coffee-farmhouse-lod0.glb",
    "building-keeper-cottage-lod0.glb",
    "building-coffee-farmhouse-b-lod0.glb",
    "building-coffee-farmhouse-c-lod0.glb",
    "building-village-house-b-lod0.glb",
    "building-village-house-c-lod0.glb",
    "vegetation-broadleaf-lod0.glb",
    "vegetation-pine-lod0.glb",
    "vegetation-palm-lod0.glb",
]
WAVE3 = [
    "vegetation-broadleaf-impostor.glb",
    "vegetation-pine-impostor.glb",
    "vegetation-palm-impostor.glb",
    "vegetation-broadleaf-b-lod1.glb",
    "vegetation-pine-b-lod1.glb",
    "vegetation-palm-b-lod1.glb",
    "vegetation-shrub-fern-b.glb",
    "vegetation-grass-clump-b.glb",
    "vegetation-groundcover-b.glb",
    "building-harbor-warehouse-b-lod1.glb",
    "building-village-house-b-lod1.glb",
    "building-village-house-c-lod1.glb",
    "building-coffee-farmhouse-b-lod1.glb",
    "building-coffee-farmhouse-c-lod1.glb",
    "building-keeper-cottage-b-lod1.glb",
    "building-props-cluster-b-lod0.glb",
]
WAVE4 = [
    "vegetation-broadleaf-b-lod0.glb",
    "vegetation-pine-b-lod0.glb",
    "vegetation-palm-b-lod0.glb",
    "vegetation-broadleaf-b-impostor.glb",
    "vegetation-pine-b-impostor.glb",
    "vegetation-palm-b-impostor.glb",
    "building-harbor-warehouse-b-lod0.glb",
    "building-village-house-b-lod0.glb",
    "building-village-house-c-lod0.glb",
    "building-coffee-farmhouse-b-lod0.glb",
    "building-coffee-farmhouse-c-lod0.glb",
    "building-keeper-cottage-b-lod0.glb",
]
GROUND_LAYERS = [
    "grass-color.webp", "forest-color.webp", "dirt-color.webp",
    "scree-color.webp", "cliff-color.webp", "concrete-color.webp",
    "grass-normal.webp", "forest-normal.webp", "cliff-normal.webp",
    "gravel-normal.webp",
]


def read_glb(path: Path) -> tuple[dict, bytes]:
    data = path.read_bytes()
    if data[:4] != b"glTF":
        raise ValueError(f"{path} is not a GLB")
    json_len = struct.unpack_from("<I", data, 12)[0]
    document = json.loads(data[20:20 + json_len])
    offset = 20 + json_len
    binary = b""
    if offset + 8 <= len(data):
        bin_len = struct.unpack_from("<I", data, offset)[0]
        binary = data[offset + 8:offset + 8 + bin_len]
    return document, binary


def size_of(path: Path) -> int:
    return path.stat().st_size if path.exists() else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", default="dist")
    parser.add_argument("--public", default="public")
    parser.add_argument("--json", default="")
    args = parser.parse_args()
    dist = Path(args.dist)
    public = Path(args.public)
    report: dict = {}

    files = sorted(p for p in dist.rglob("*") if p.is_file())
    categories: dict[str, dict] = {}
    for path in files:
        rel = path.relative_to(dist).as_posix()
        parts = rel.split("/")
        if rel.startswith("assets/models/"):
            cat = "models"
        elif rel.startswith("assets/desktop/final/"):
            cat = "desktop/final"
        elif rel.startswith("assets/desktop/"):
            cat = "desktop"
        elif rel.startswith("assets/desktop-v2/"):
            cat = "desktop-v2 ground layers"
        elif rel.startswith("assets/slice/"):
            cat = "slice"
        elif rel.endswith((".js", ".css")):
            cat = "bundle js/css"
        else:
            cat = "root html/og/favicon"
        entry = categories.setdefault(cat, {"files": 0, "bytes": 0})
        entry["files"] += 1
        entry["bytes"] += path.stat().st_size
    report["dist"] = {
        "files": len(files),
        "bytes": sum(p.stat().st_size for p in files),
        "categories": categories,
        "largest": [
            {"file": p.relative_to(dist).as_posix(), "bytes": p.stat().st_size}
            for p in sorted(files, key=lambda p: -p.stat().st_size)[:20]
        ],
    }

    # First load critical estimate. Everything below is requested
    # before or during the first authored frame on desktop High:
    # bundle, desktop manifest pack (all entries load in parallel,
    # including the HDR sky), ten ground layers, slice sign atlas
    # (the only slice file not overridden), wave 1 GLBs and the
    # Kaze LOD0 the menu car loads. Waves 2 to 4 stream after.
    models = public / "assets" / "models"
    manifest = json.loads(
        (public / "assets" / "desktop" / "manifest.json").read_text())
    desktop_files = sorted({e["file"] for e in manifest["assets"]})
    first: dict[str, int] = {}
    first["bundle js/css/index"] = sum(
        size_of(p) for p in dist.rglob("*")
        if p.is_file() and (p.suffix in (".js", ".css")
                            or p.name in ("index.html", "favicon.svg")))
    first["desktop manifest pack"] = sum(
        size_of(public / "assets" / "desktop" / f) for f in desktop_files)
    first["desktop manifest json"] = size_of(
        public / "assets" / "desktop" / "manifest.json")
    first["ground layers desktop-v2"] = sum(
        size_of(public / "assets" / "desktop-v2" / f)
        for f in GROUND_LAYERS)
    first["slice sign atlas"] = size_of(
        public / "assets" / "slice" / "sign-atlas.webp")
    first["wave1 authored glb"] = sum(size_of(models / f) for f in WAVE1)
    first["kaze lod0"] = size_of(models / "kaze-gt-lod0.glb")
    report["first_load_critical"] = {
        "parts": first,
        "bytes": sum(first.values()),
        "note": "Uncompressed transfer bytes, no HTTP compression. "
                "GitHub Pages serves gzip for text and js; webp, hdr "
                "and glb are already dense and gain little.",
    }
    report["waves"] = {
        name: {"files": len(lst),
               "bytes": sum(size_of(models / f) for f in lst)}
        for name, lst in (("wave1", WAVE1), ("wave2", WAVE2),
                          ("wave3", WAVE3), ("wave4", WAVE4))
    }

    # GLB composition and duplicate embedded images.
    image_hashes: dict[str, list[dict]] = collections.defaultdict(list)
    glb_rows = []
    for path in sorted(models.glob("*.glb")):
        document, binary = read_glb(path)
        image_bytes = 0
        for image in document.get("images", []):
            view_index = image.get("bufferView")
            if view_index is None:
                continue
            view = document["bufferViews"][view_index]
            start = view.get("byteOffset", 0)
            blob = binary[start:start + view["byteLength"]]
            image_bytes += len(blob)
            digest = hashlib.sha256(blob).hexdigest()
            image_hashes[digest].append({
                "file": path.name,
                "name": image.get("name", ""),
                "mime": image.get("mimeType", ""),
                "bytes": len(blob),
            })
        glb_rows.append({
            "file": path.name,
            "bytes": path.stat().st_size,
            "embedded_image_bytes": image_bytes,
            "geometry_and_json_bytes": path.stat().st_size - image_bytes,
            "extensions": document.get("extensionsUsed", []),
        })
    duplicates = [v for v in image_hashes.values() if len(v) > 1]
    report["glb"] = {
        "files": len(glb_rows),
        "bytes": sum(r["bytes"] for r in glb_rows),
        "embedded_image_bytes": sum(
            r["embedded_image_bytes"] for r in glb_rows),
        "duplicate_image_groups": len(duplicates),
        "duplicate_image_wasted_bytes": sum(
            v[0]["bytes"] * (len(v) - 1) for v in duplicates),
        "largest_duplicates": sorted(
            ({"bytes_each": v[0]["bytes"], "copies": len(v),
              "name": v[0]["name"], "mime": v[0]["mime"],
              "files": [x["file"] for x in v]} for v in duplicates),
            key=lambda d: -d["bytes_each"] * (d["copies"] - 1))[:12],
        "rows": glb_rows,
    }

    print(f"dist {report['dist']['bytes']} bytes, "
          f"{report['dist']['files']} files")
    for cat, entry in sorted(categories.items(),
                             key=lambda kv: -kv[1]["bytes"]):
        print(f"  {cat}: {entry['bytes']} bytes, {entry['files']} files")
    print(f"first load critical {report['first_load_critical']['bytes']} bytes")
    for name, value in first.items():
        print(f"  {name}: {value}")
    for name, wave in report["waves"].items():
        print(f"  {name}: {wave['bytes']} bytes, {wave['files']} files")
    print(f"glb embedded images {report['glb']['embedded_image_bytes']} bytes, "
          f"duplicate waste {report['glb']['duplicate_image_wasted_bytes']} bytes "
          f"in {report['glb']['duplicate_image_groups']} groups")
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2) + "\n")
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
