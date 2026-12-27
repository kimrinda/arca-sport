#!/usr/bin/env python3
"""Audit dist size, first load estimate, texture residency and
GLB composition.

Read only. Categories come from the dist tree. First load
critical bytes mirror the priority streaming split in
src/render/textures.ts (CRITICAL_TEXTURE_ROLES plus the sign
atlas) and the authored wave 1 path in world.ts, including
the external textures those GLBs reference and the Basis
transcoder the first KTX2 facade map fetches. Everything
else a High session streams after the garage opens is the
deferred estimate. Texture residency estimates GPU bytes
with mips per shipped image: RGBA8 for WebP, PNG and JPEG,
BC1 class half byte per pixel for ETC1S KTX2, half float
for the HDR sky. It is an if everything were resident
ceiling, not a measured allocation.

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
# Mirror of CRITICAL_TEXTURE_ROLES in src/render/textures.ts.
CRITICAL_ROLES = {
    "roadAsphaltColor", "roadAsphaltNormal", "roadAsphaltRough",
    "groundColor", "groundNormal", "groundRough",
    "canopyAlpha", "pineAlpha", "palmAlpha", "shrubAlpha",
    "grassAlpha", "facadeColor",
}

GROUND_LAYERS = [
    "grass-color.webp", "forest-color.webp", "dirt-color.webp",
    "scree-color.webp", "cliff-color.webp", "concrete-color.webp",
    "grass-normal.webp", "forest-normal.webp", "cliff-normal.webp",
    "gravel-normal.webp", "sand-color.webp",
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


def image_size(path: Path) -> tuple[int, int, str]:
    """Dimensions and format class without external deps."""
    data = path.read_bytes()[:64]
    suffix = path.suffix.lower()
    if suffix == ".ktx2" and len(data) >= 28:
        width, height = struct.unpack_from("<II", data, 20)
        return width, height, "ktx2"
    if suffix == ".png" and len(data) >= 24:
        width, height = struct.unpack_from(">II", data, 16)
        return width, height, "rgba"
    if suffix == ".webp":
        # Pillow is already a texture tool dependency; the
        # WebP header variants are not worth hand parsing.
        try:
            from PIL import Image
            with Image.open(path) as image:
                return image.width, image.height, "rgba"
        except Exception:
            return 0, 0, "rgba"
    if suffix in (".jpg", ".jpeg"):
        try:
            from PIL import Image
            with Image.open(path) as image:
                return image.width, image.height, "rgba"
        except Exception:
            return 0, 0, "rgba"
    if suffix == ".hdr":
        head = path.read_bytes()[:512].decode("latin1", "ignore")
        for line in head.splitlines():
            parts = line.split()
            if len(parts) == 4 and parts[0] == "-Y" and parts[2] == "+X":
                return int(parts[3]), int(parts[1]), "hdr"
    return 0, 0, "other"


def residency_bytes(width: int, height: int, kind: str) -> int:
    if width == 0 or height == 0:
        return 0
    if kind == "ktx2":
        # ETC1S transcodes to BC1 or ETC2 RGB at half a byte
        # per pixel, mips included in the file and on GPU.
        return int(width * height * 0.5 * 4 / 3)
    if kind == "hdr":
        return int(width * height * 8 * 4 / 3)
    return int(width * height * 4 * 4 / 3)


def glb_external_textures(models: Path, glb_files: list[str]) -> set[str]:
    """External image URIs referenced by the given GLBs,
    resolved against public/assets/models."""
    found: set[str] = set()
    for name in glb_files:
        path = models / name
        if not path.exists():
            continue
        document, _ = read_glb(path)
        for image in document.get("images", []):
            uri = image.get("uri")
            if uri and not uri.startswith("data:"):
                found.add((models / uri).resolve().as_posix())
    return found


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
        elif rel.startswith("assets/desktop-v4/"):
            cat = "desktop-v4 nature"
        elif rel.startswith("assets/desktop-v3/buildings/"):
            cat = "desktop-v3 buildings"
        elif rel.startswith("assets/desktop-v3/vegetation/"):
            cat = "desktop-v3 vegetation"
        elif rel.startswith("assets/desktop-v3/road/"):
            cat = "desktop-v3 road"
        elif "basis_transcoder-" in rel:
            cat = "basis transcoder"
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

    # First load critical estimate, desktop High, cold cache.
    # Critical is what gates the garage: bundle, desktop
    # manifest, critical texture roles, sign atlas, authored
    # wave 1 GLBs with the external textures they reference,
    # the Basis transcoder those KTX2 maps fetch, and the
    # Kaze LOD0 menu car with its shared textures. Deferred
    # is the rest of a High session: remaining desktop roles,
    # ground layers, HDR sky, waves 2 to 4 with their external
    # textures, and the branch vegetation and road relief
    # packs their deferred phases load. Other cars, other Kaze
    # LODs and the social preview image are not in either sum.
    models = public / "assets" / "models"
    manifest = json.loads(
        (public / "assets" / "desktop" / "manifest.json").read_text())
    def entry_path(e):
        return f"{e.get('pack', 'desktop')}/{e['file']}"
    critical_files = sorted({entry_path(e) for e in manifest["assets"]
                             if e["role"] in CRITICAL_ROLES})
    deferred_files = sorted({entry_path(e) for e in manifest["assets"]
                             if e["role"] not in CRITICAL_ROLES}
                            - set(critical_files))
    wave1_textures = glb_external_textures(models, WAVE1)
    kaze_textures = glb_external_textures(models, ["kaze-gt-lod0.glb"])
    later_textures = glb_external_textures(
        models, WAVE2 + WAVE3 + WAVE4) - wave1_textures - kaze_textures
    first: dict[str, int] = {}
    first["bundle js/css/index"] = sum(
        size_of(p) for p in dist.rglob("*")
        if p.is_file() and (p.suffix in (".js", ".css")
                            or p.name in ("index.html", "favicon.svg")))
    first["desktop manifest json"] = size_of(
        public / "assets" / "desktop" / "manifest.json")
    first["critical texture roles"] = sum(
        size_of(public / "assets" / f) for f in critical_files)
    first["slice sign atlas"] = size_of(
        public / "assets" / "slice" / "sign-atlas.webp")
    first["wave1 authored glb"] = sum(size_of(models / f) for f in WAVE1)
    first["wave1 external textures"] = sum(
        size_of(Path(f)) for f in wave1_textures)
    first["basis transcoder"] = sum(
        size_of(p) for p in dist.rglob("basis_transcoder-*")
        if p.is_file())
    first["kaze lod0"] = size_of(models / "kaze-gt-lod0.glb")
    first["kaze shared textures"] = sum(
        size_of(Path(f)) for f in kaze_textures)
    report["first_load_critical"] = {
        "parts": first,
        "bytes": sum(first.values()),
        "criticalTextureFiles": critical_files,
        "note": "Uncompressed transfer bytes, no HTTP compression. "
                "GitHub Pages serves gzip for text and js; webp, "
                "ktx2, hdr and glb are already dense and gain little.",
    }
    deferred: dict[str, int] = {}
    deferred["deferred desktop roles and sky"] = sum(
        size_of(public / "assets" / f) for f in deferred_files)
    deferred["ground layers desktop-v4 nature"] = sum(
        size_of(public / "assets" / "desktop-v4" / "nature" / f)
        for f in GROUND_LAYERS)
    deferred["waves2-4 authored glb"] = sum(
        size_of(models / f) for f in WAVE2 + WAVE3 + WAVE4)
    deferred["waves2-4 external textures"] = sum(
        size_of(Path(f)) for f in later_textures)
    deferred["branch vegetation pack"] = sum(
        size_of(p) for p in
        (public / "assets" / "desktop-v3" / "vegetation").glob("*.webp"))
    # Road relief surface files are already counted through the
    # desktop roles and ground layers above; only its shoulder
    # color and painted decal and marking files are extra.
    deferred["road relief extra"] = sum(
        size_of(public / "assets" / rel) for rel in (
            "desktop-v4/nature/shoulder-color.webp",
            "desktop-v3/road/decal-atlas.webp",
            "desktop-v3/road/marking-worn.webp",
        ))
    report["deferred_stream"] = {
        "parts": deferred,
        "bytes": sum(deferred.values()),
        "note": "Streams after the garage opens, authored waves "
                "and deferred texture queue alike. Branch and "
                "road packs count whole; their loaders fetch "
                "most files in each pack.",
    }

    # Texture residency ceiling per pack, if every shipped
    # image were resident at once. KTX2 rows use the BC1
    # class rate; a GPU without compressed formats transcodes
    # back to RGBA32 and the ceiling returns for that pack.
    residency: dict[str, dict] = {}
    for path in sorted(public.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in (
                ".webp", ".png", ".jpg", ".jpeg", ".ktx2", ".hdr"):
            continue
        rel = path.relative_to(public).as_posix()
        pack = "/".join(rel.split("/")[:-1]) or "root"
        width, height, kind = image_size(path)
        entry = residency.setdefault(
            pack, {"files": 0, "bytes": 0, "residencyBytes": 0})
        entry["files"] += 1
        entry["bytes"] += path.stat().st_size
        entry["residencyBytes"] += residency_bytes(width, height, kind)
    report["texture_residency"] = {
        "packs": residency,
        "bytes": sum(e["bytes"] for e in residency.values()),
        "residencyBytes": sum(
            e["residencyBytes"] for e in residency.values()),
        "note": "RGBA8 plus mips for webp, png and jpeg; half "
                "byte per pixel plus mips for ETC1S ktx2; half "
                "float plus mips for hdr. Canvas fallbacks, "
                "render targets, shadow maps and PMREM are not "
                "counted. Duplicate roles sharing one Source "
                "count once per file here, matching GPU dedupe.",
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
    print(f"deferred stream {report['deferred_stream']['bytes']} bytes")
    for name, value in deferred.items():
        print(f"  {name}: {value}")
    print(f"texture residency ceiling "
          f"{report['texture_residency']['residencyBytes']} bytes "
          f"from {report['texture_residency']['bytes']} image bytes")
    for pack, entry in sorted(
            residency.items(), key=lambda kv: -kv[1]["residencyBytes"]):
        print(f"  {pack}: {entry['residencyBytes']} residency, "
              f"{entry['bytes']} bytes, {entry['files']} files")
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
