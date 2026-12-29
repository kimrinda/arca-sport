#!/usr/bin/env python3
"""Audit dist size, first load estimate, texture residency,
GLB composition, asset references and perf budgets.

Read only. Categories come from the dist tree. First load
critical bytes mirror the priority streaming split in
src/render/textures.ts (CRITICAL_TEXTURE_ROLES plus the sign
atlas) and the authored wave 1 path in world.ts, including
the external textures those GLBs reference, the Basis
transcoder the first KTX2 map fetches, and the menu shell
background. Raw bytes and cold transfer bytes are reported
side by side: GitHub Pages serves gzip for JS, CSS, HTML,
JSON, SVG and wasm, so those files count at gzip size in
the transfer total, measured per file at level 9. KTX2,
WebP, GLB and HDR payloads are already dense and count raw.
The Basis transcoder JS counts once, in its own part, never
again inside the bundle part.

Transfer to ready is reported separately from first load
critical: the loading gate waits for authored wave 3, so
waves 1 to 3 GLBs and their external textures all land
before the ready button, even though only wave 1 is in the
critical definition the 14 MB Route A target uses.

Texture residency estimates GPU bytes with mips per shipped
image: RGBA8 for WebP, PNG and JPEG, BC1 class half byte
per pixel for opaque ETC1S KTX2, BC3 class one byte per
pixel for alpha ETC1S KTX2, half float for the HDR sky. It
is an if everything were resident ceiling, not a measured
allocation. Asset references scan src, index.html, tests,
pack manifests and GLB image URIs per public file.

Usage: python3 tools/audit_dist.py [--dist dist] [--public public]
       [--json out.json] [--budget]
--budget exits nonzero when cold transfer exceeds 14 MB.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import struct
from pathlib import Path

# Authored waves from loadAuthoredGateAssets in src/render/world.ts
# after the Japan identity suppression. Wave 1 is tree A LOD1,
# ground A singles and tree A impostors. Wave 2 is tree A LOD0.
# Wave 3 reuses resident tree A LOD1 for far cells, so it adds no
# new GLB download. Wave 4 is tree B LOD0 plus tree B impostors.
WAVE1 = [
    "vegetation-broadleaf-lod1.glb",
    "vegetation-pine-lod1.glb",
    "vegetation-shrub-fern.glb",
    "vegetation-grass-clump.glb",
    "vegetation-groundcover.glb",
    "vegetation-broadleaf-impostor.glb",
    "vegetation-pine-impostor.glb",
]
WAVE2 = [
    "vegetation-broadleaf-lod0.glb",
    "vegetation-pine-lod0.glb",
]
WAVE3 = []
WAVE4 = [
    "vegetation-broadleaf-b-lod0.glb",
    "vegetation-pine-b-lod0.glb",
    "vegetation-broadleaf-b-impostor.glb",
    "vegetation-pine-b-impostor.glb",
]
# Mirror of CRITICAL_TEXTURE_ROLES in src/render/textures.ts.
CRITICAL_ROLES = {
    "roadAsphaltColor", "roadAsphaltNormal", "roadAsphaltRough",
    "groundColor", "groundNormal", "groundRough",
    "canopyAlpha", "pineAlpha", "shrubAlpha",
    "grassAlpha",
}

GROUND_LAYERS = [
    "grass-color.ktx2", "forest-color.ktx2", "dirt-color.ktx2",
    "scree-color.ktx2", "cliff-color.ktx2", "concrete-color.ktx2",
    "grass-normal.webp", "forest-normal.webp", "cliff-normal.webp",
    "gravel-normal.webp", "sand-color.ktx2",
]

GZIP_SUFFIXES = {".js", ".css", ".html", ".json", ".svg", ".wasm"}


def transfer_bytes(path: Path) -> int:
    """Cold transfer bytes for one file: gzip level 9 for the
    text and wasm payloads GitHub Pages compresses, raw for
    already dense KTX2, WebP, GLB and HDR payloads."""
    if not path.exists():
        return 0
    if path.suffix.lower() in GZIP_SUFFIXES:
        return len(gzip.compress(path.read_bytes(), compresslevel=9))
    return path.stat().st_size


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


ALPHA_KTX2_HINTS = ("-alpha", "leaf-", "impostor-", "foliage")
# Ground color layers carry height in alpha; the same file
# names in the buildings pack are opaque facade maps.
ALPHA_KTX2_PATHS = {
    "assets/jp-v1/nature/grass-color.ktx2",
    "assets/jp-v1/nature/forest-color.ktx2",
    "assets/jp-v1/nature/cliff-color.ktx2",
    "assets/jp-v1/nature/concrete-color.ktx2",
    "assets/jp-v1/nature/scree-color.ktx2",
    "assets/jp-v1/nature/dirt-color.ktx2",
}


def residency_bytes(width: int, height: int, kind: str,
                    name: str = "") -> int:
    if width == 0 or height == 0:
        return 0
    if kind == "ktx2":
        # ETC1S transcodes to BC1 or ETC2 RGB at half a byte
        # per pixel opaque, BC3 or ETC2 RGBA at one byte per
        # pixel with alpha, mips included in file and on GPU.
        rate = 1.0 if name in ALPHA_KTX2_PATHS or any(
            h in name for h in ALPHA_KTX2_HINTS) else 0.5
        return int(width * height * rate * 4 / 3)
    if kind == "hdr":
        return int(width * height * 8 * 4 / 3)
    return int(width * height * 4 * 4 / 3)


def glb_external_textures(models: Path, glb_files: list[str]) -> set[str]:
    """External image URIs referenced by the given GLBs,
    resolved against public/assets/jp-v1/models."""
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
    parser.add_argument("--budget", action="store_true",
                        help="exit nonzero over the 14 MB cold budget")
    args = parser.parse_args()
    dist = Path(args.dist)
    public = Path(args.public)
    report: dict = {}

    files = sorted(p for p in dist.rglob("*") if p.is_file())
    categories: dict[str, dict] = {}
    for path in files:
        rel = path.relative_to(dist).as_posix()
        parts = rel.split("/")
        if rel.startswith("assets/jp-v1/models/"):
            cat = "jp-v1 models"
        elif rel.startswith("assets/jp-v1/cars/"):
            cat = "jp-v1 cars"
        elif rel.startswith("assets/jp-v1/final/"):
            cat = "jp-v1 final"
        elif rel.startswith("assets/jp-v1/cabin/"):
            cat = "jp-v1 cabin"
        elif rel.startswith("assets/jp-v1/nature/"):
            cat = "jp-v1 nature"
        elif rel.startswith("assets/jp-v1/vegetation/"):
            cat = "jp-v1 vegetation"
        elif rel.startswith("assets/jp-v1/road/"):
            cat = "jp-v1 road"
        elif rel.startswith("assets/jp-v1/signs/"):
            cat = "jp-v1 signs"
        elif rel.startswith("assets/jp-v1/"):
            cat = "jp-v1 manifest"
        elif "basis_transcoder-" in rel:
            cat = "basis transcoder"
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
    # Critical is what gates the garage: bundle, jp-v1
    # manifest, critical texture roles, sign atlas, authored
    # wave 1 GLBs with the external textures they reference,
    # the Basis transcoder those KTX2 maps fetch, and the
    # Kaze LOD0 menu car with its shared textures. Deferred
    # is the rest of a High session: remaining jp-v1 roles,
    # ground layers, HDR sky, waves 2 to 4 with their external
    # textures, and the branch vegetation and road relief
    # packs their deferred phases load. Other cars, other Kaze
    # LODs and the social preview image are not in either sum.
    models = public / "assets" / "jp-v1" / "models"
    manifest = json.loads(
        (public / "assets" / "jp-v1" / "manifest.json").read_text())
    def entry_path(e):
        return f"{e.get('pack', 'jp-v1')}/{e['file']}"
    critical_files = sorted({entry_path(e) for e in manifest["assets"]
                             if e["role"] in CRITICAL_ROLES})
    deferred_files = sorted({entry_path(e) for e in manifest["assets"]
                             if e["role"] not in CRITICAL_ROLES}
                            - set(critical_files))
    wave1_textures = glb_external_textures(models, WAVE1)
    kaze_textures = glb_external_textures(models, ["kaze-gt-lod0.glb"])
    later_textures = glb_external_textures(
        models, WAVE2 + WAVE3 + WAVE4) - wave1_textures - kaze_textures
    # Parts as file lists so raw and gzip transfer totals
    # come from the same inventory, each file counted once.
    bundle_files = [
        p for p in dist.rglob("*")
        if p.is_file() and (p.suffix in (".js", ".css")
                            or p.name in ("index.html", "favicon.svg"))
        and "basis_transcoder-" not in p.name]
    transcoder_files = [
        p for p in dist.rglob("basis_transcoder-*") if p.is_file()]
    sign_atlas = public / "assets" / "jp-v1" / "signs" / "sign-atlas.ktx2"
    if not sign_atlas.exists():
        sign_atlas = public / "assets" / "jp-v1" / "signs" / "sign-atlas.webp"
    part_files: dict[str, list[Path]] = {
        "bundle js/css/index": bundle_files,
        "menu shell background": [public / "menu-bg.webp"],
        "jp-v1 manifest json": [
            public / "assets" / "jp-v1" / "manifest.json"],
        "critical texture roles": [
            public / "assets" / f for f in critical_files],
        "sign atlas": [sign_atlas],
        "wave1 authored glb": [models / f for f in WAVE1],
        "wave1 external textures": [Path(f) for f in wave1_textures],
        "basis transcoder": transcoder_files,
        "kaze lod0": [models / "kaze-gt-lod0.glb"],
        "kaze shared textures": [Path(f) for f in kaze_textures],
    }
    first = {name: sum(size_of(p) for p in paths)
             for name, paths in part_files.items()}
    first_transfer = {
        name: sum(transfer_bytes(p) for p in paths)
        for name, paths in part_files.items()}
    report["first_load_critical"] = {
        "parts": first,
        "bytes": sum(first.values()),
        "transferParts": first_transfer,
        "transferBytes": sum(first_transfer.values()),
        "budgetBytes": 14_000_000,
        "withinBudget": sum(first_transfer.values()) <= 14_000_000,
        "criticalTextureFiles": critical_files,
        "note": "Raw bytes beside cold transfer bytes. Gzip "
                "level 9 measured per file for js, css, html, "
                "json, svg and wasm, which GitHub Pages "
                "compresses; ktx2, webp, glb and hdr count "
                "raw. Bundle figures come from dist, asset "
                "figures from public, so rebuild before "
                "quoting a release number.",
    }
    # Transfer to the ready button: the gate waits for wave 3
    # authored placement, so waves 2 and 3 GLBs and their
    # external textures land before ready on top of critical.
    wave23_glbs = [models / f for f in WAVE2 + WAVE3]
    wave23_textures = [
        Path(f) for f in glb_external_textures(models, WAVE2 + WAVE3)
        - wave1_textures - kaze_textures]
    report["transfer_to_ready"] = {
        "transferBytes": (
            sum(first_transfer.values())
            + sum(transfer_bytes(p) for p in wave23_glbs + wave23_textures)),
        "wave23GlbBytes": sum(size_of(p) for p in wave23_glbs),
        "wave23ExternalTextureBytes": sum(
            size_of(p) for p in wave23_textures),
        "note": "Critical transfer plus authored waves 2 and 3, "
                "which the loading gate waits for. Deferred "
                "texture streaming that lands in the same "
                "window is not counted, so this is a floor.",
    }
    deferred: dict[str, int] = {}
    deferred["deferred jp-v1 roles and sky"] = sum(
        size_of(public / "assets" / f) for f in deferred_files)
    # Ground layer files that a deferred desktop role already
    # counts (cliff, concrete, scree, dirt) download once
    # through the shared image cache, so they count once here.
    deferred_role_paths = {
        (public / "assets" / f).resolve() for f in deferred_files}
    deferred["ground layers jp-v1 nature"] = sum(
        size_of(public / "assets" / "jp-v1" / "nature" / f)
        for f in GROUND_LAYERS
        if (public / "assets" / "jp-v1" / "nature" / f).resolve()
        not in deferred_role_paths)
    deferred["waves2-4 authored glb"] = sum(
        size_of(models / f) for f in WAVE2 + WAVE3 + WAVE4)
    deferred["waves2-4 external textures"] = sum(
        size_of(Path(f)) for f in later_textures)
    deferred["branch vegetation pack"] = sum(
        size_of(p) for p in
        (public / "assets" / "jp-v1" / "vegetation").glob("*.*"))
    # Road relief surface files are already counted through the
    # jp-v1 roles and ground layers above; only its shoulder
    # color and painted decal and marking files are extra.
    deferred["road relief extra"] = sum(
        size_of(public / "assets" / rel) for rel in (
            "jp-v1/nature/shoulder-color.ktx2",
            "jp-v1/road/decal-atlas.ktx2",
            "jp-v1/road/marking-worn.ktx2",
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
        entry["residencyBytes"] += residency_bytes(width, height, kind, rel)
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
    for path in sorted((public / "assets" / "jp-v1").rglob("*.glb")):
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
                "file": path.relative_to(public).as_posix(),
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
        "meshoptFiles": sum(
            1 for r in glb_rows
            if "EXT_meshopt_compression" in r["extensions"]),
        "basisuFiles": sum(
            1 for r in glb_rows
            if "KHR_texture_basisu" in r["extensions"]),
    }

    # Per file reference scan across public. A file counts as
    # referenced when its name appears in src, index.html or
    # tests, in a pack manifest, or as a GLB image URI.
    # Basename matching is conservative: dynamic loaders build
    # paths from pack plus file name, so a basename hit keeps
    # a file alive in this scan even when the exact loader
    # path is assembled at runtime. The cars Kaze set is the
    # known exception in the other direction: src/sim/cars.ts
    # lists it in modelLods, but carView overrides Kaze to the
    # detailed models set, so no runtime path loads it.
    root = Path(__file__).resolve().parents[1]
    source_text = ""
    for base in (root / "src", root / "tests"):
        for path in sorted(base.rglob("*")):
            if path.is_file() and path.suffix in (".ts", ".css"):
                source_text += path.read_text(errors="ignore") + "\n"
    index_path = root / "index.html"
    if index_path.exists():
        source_text += index_path.read_text(errors="ignore")
    manifest_text = ""
    for path in sorted(public.rglob("manifest.json")):
        manifest_text += path.read_text(errors="ignore") + "\n"
    glb_uri_refs: collections.Counter = collections.Counter()
    for path in sorted(public.rglob("*.glb")):
        try:
            document, _ = read_glb(path)
        except Exception:
            continue
        for image in document.get("images", []):
            uri = image.get("uri")
            if uri and not uri.startswith("data:"):
                resolved = (path.parent / uri).resolve()
                try:
                    rel = resolved.relative_to(public.resolve()).as_posix()
                except ValueError:
                    rel = uri
                glb_uri_refs[rel] += 1
    reference_rows = []
    for path in sorted(public.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(public).as_posix()
        runtime_dead = False
        reference_rows.append({
            "file": rel,
            "bytes": path.stat().st_size,
            "inSource": path.name in source_text,
            "inManifest": path.name in manifest_text,
            "glbUriRefs": glb_uri_refs.get(rel, 0),
            "runtimeDead": runtime_dead,
        })
    dead = [r for r in reference_rows
            if not r["inSource"] and not r["inManifest"]
            and r["glbUriRefs"] == 0]
    report["asset_references"] = {
        "files": len(reference_rows),
        "bytes": sum(r["bytes"] for r in reference_rows),
        "deadFiles": dead,
        "deadBytes": sum(r["bytes"] for r in dead),
        "runtimeDeadSpecReferenced": [
            r for r in reference_rows if r["runtimeDead"]],
        "rows": reference_rows,
        "note": "All shipped assets live under assets/jp-v1. "
                "Suppressed building, palm and coffee GLBs, the "
                "facade pack and the duplicate contract Kaze set "
                "were deleted in 0.17.0 after the reference scan.",
    }
    report["perf_budgets"] = {
        "coldTransferBytes": report["first_load_critical"]["transferBytes"],
        "coldTransferBudgetBytes": 14_000_000,
        "drawCallBudget": 140,
        "shadowDrawCallBudget": 50,
        "triangleBudget": 650_000,
        "submitBudgetMs": 8.0,
        "note": "Draw, triangle and submit budgets are runtime "
                "figures exposed on body dataset arcaPerfBudget "
                "by src/main.ts; this script gates transfer.",
    }

    print(f"dist {report['dist']['bytes']} bytes, "
          f"{report['dist']['files']} files")
    for cat, entry in sorted(categories.items(),
                             key=lambda kv: -kv[1]["bytes"]):
        print(f"  {cat}: {entry['bytes']} bytes, {entry['files']} files")
    print(f"first load critical {report['first_load_critical']['bytes']} raw bytes, "
          f"{report['first_load_critical']['transferBytes']} cold transfer bytes "
          f"(budget 14000000, "
          f"{'within' if report['first_load_critical']['withinBudget'] else 'OVER'})")
    for name, value in first.items():
        print(f"  {name}: {value} raw, {first_transfer[name]} transfer")
    print(f"transfer to ready floor "
          f"{report['transfer_to_ready']['transferBytes']} bytes "
          f"(waves2-3 glb {report['transfer_to_ready']['wave23GlbBytes']}, "
          f"external {report['transfer_to_ready']['wave23ExternalTextureBytes']})")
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
    print(f"asset references {report['asset_references']['files']} files, "
          f"dead {len(report['asset_references']['deadFiles'])} files "
          f"{report['asset_references']['deadBytes']} bytes, "
          f"runtime dead spec referenced "
          f"{len(report['asset_references']['runtimeDeadSpecReferenced'])} files "
          f"{sum(r['bytes'] for r in report['asset_references']['runtimeDeadSpecReferenced'])} bytes")
    for row in report["asset_references"]["deadFiles"]:
        print(f"  dead {row['file']}: {row['bytes']}")
    print(f"glb meshopt {report['glb']['meshoptFiles']}/{report['glb']['files']} files, "
          f"basisu {report['glb']['basisuFiles']}/{report['glb']['files']} files")
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2) + "\n")
        print(f"wrote {args.json}")
    if args.budget and not report["first_load_critical"]["withinBudget"]:
        print("budget FAIL: cold transfer over 14000000 bytes")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
