#!/usr/bin/env python3
"""Generate the photographic facade PBR pack for the building kit.

Class change from procedural facade textures to photographic capture:
every base map is a CC0 Poly Haven texture from the verified desktop
source archive (see docs/desktop-sources.json and docs/LICENSES.md),
graded into the muted building palette, aligned to the authored
geometry periods (siding boards, corrugated ribs, roof tile rows,
brick courses), given baked ambient occlusion plus original streak
and damp weathering, and packed as color, normal and ORM
(occlusion in R, roughness in G, metalness in B) WebP files.

Output: public/assets/desktop-v3/buildings/*.webp plus manifest.json
with per file provenance. The building GLBs reference these files by
relative URI (../desktop-v3/buildings/...) so one shared pack serves
all 22 building files instead of embedding a copy per GLB.

Usage:
  python3 tools/generate_facade_textures.py [--source-dir DIR]

The source archive is the CC0 download set recorded in
docs/desktop-sources.json. It is not shipped; only the graded
derivatives in desktop-v3 are. No reference game or brand asset is
used. All signs and names in the kit remain original.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "public" / "assets" / "desktop-v3" / "buildings"
LEDGER = ROOT / "docs" / "desktop-sources.json"

# Archive file stem -> shipped material key. Physical tile meters and
# licence provenance come from the ledger at run time.
SOURCES = {
    "plaster": "plaster",
    "brick": "brick",
    "stone": "stone-wall",
    "roof-tile": "roof-clay",
    "metal-roof": "roof-metal",
    "siding": "wood-planks",
    "timber": "wood-planks",
    "concrete": "concrete",
    "metal": "rust-metal",
    "paint": "wood-planks",
    "door": "wood-planks",
}

# Grade targets: mean sRGB the graded color should land near, so the
# existing vertex tint palette keeps its authored values. Desaturate
# pulls photographic saturation into the muted bible. Gamma below 1
# lifts dark captures. AO bake multiplies the capture AO map in.
# Distance grade v2: the first pack stacked texture AO bake, ORM
# occlusion, vertex AO and runtime grade multiplies, so facades read
# dark dollhouse at chase distance even though isolation proof was
# bright. Mean targets lift 6 to 12 percent, AO bake roughly halves
# (the ORM occlusion term still carries relief shading), streak and
# damp drop about a quarter, and grade() adds a mild contrast curve
# so the lift does not wash the capture flat or candy.
GRADE = {
    #          mean target        desat  gamma  ao_bake  streak  damp
    "plaster":    ((0.73, 0.69, 0.61), 0.16, 0.94, 0.16, 0.42, 0.27),
    "brick":      ((0.47, 0.34, 0.28), 0.20, 0.92, 0.22, 0.27, 0.35),
    "stone":      ((0.51, 0.48, 0.42), 0.14, 0.97, 0.24, 0.23, 0.42),
    "roof-tile":  ((0.64, 0.52, 0.44), 0.42, 0.96, 0.22, 0.23, 0.31),
    "metal-roof": ((0.62, 0.62, 0.60), 0.27, 0.60, 0.18, 0.50, 0.23),
    "siding":     ((0.60, 0.52, 0.43), 0.12, 0.95, 0.20, 0.31, 0.31),
    "timber":     ((0.57, 0.48, 0.39), 0.10, 0.96, 0.16, 0.19, 0.23),
    "concrete":   ((0.60, 0.59, 0.56), 0.18, 0.70, 0.20, 0.42, 0.38),
    "metal":      ((0.58, 0.56, 0.54), 0.64, 0.88, 0.16, 0.31, 0.23),
    "paint":      ((0.84, 0.82, 0.77), 0.52, 0.84, 0.12, 0.15, 0.11),
    "door":       ((0.77, 0.74, 0.69), 0.42, 0.87, 0.14, 0.23, 0.19),
}

# Variant color grades. Same capture, different authored grade and
# weathering seed, so variant B and C facades never match the base
# stamp while normal and ORM maps stay shared.
VARIANTS = {
    "plaster-b": ("plaster", (0.95, 1.02, 0.96), 0.16, 101),
    "plaster-c": ("plaster", (1.03, 0.99, 0.94), 0.11, 202),
    "siding-b": ("siding", (0.93, 1.01, 0.96), 0.17, 303),
    "siding-c": ("siding", (0.94, 0.87, 0.80), 0.14, 404),
    "roof-tile-b": ("roof-tile", (0.94, 0.90, 0.93), 0.11, 505),
    "metal-roof-b": ("metal-roof", (1.00, 0.94, 0.88), 0.08, 606),
    "brick-b": ("brick", (0.98, 0.93, 0.93), 0.09, 707),
    "stone-b": ("stone", (0.96, 0.98, 1.00), 0.06, 808),
}

COLOR_SIZE = {k: 2048 for k in SOURCES}
COLOR_SIZE.update({"paint": 1024, "door": 1024, "metal": 1024})
# Smooth captures compress poorly at high quality for no visible
# gain at frame distance; keep the bytes for relief maps.
# Distance grade v2 colors are brighter and less AO crushed, which
# compresses worse: the first v2 pack grew 1.36 MB. Color quality
# drops a step on the large maps to buy the bytes back; at facade
# distance the WebP artifacts stay under the capture grain.
COLOR_QUALITY = {"plaster": 68, "stone": 72, "roof-tile": 72,
                 "metal": 70, "brick": 74, "siding": 76,
                 "timber": 76, "concrete": 76, "metal-roof": 76}
# Color ships 2048 for every facade material. Normal ships 2048 where
# relief carries the read at frame distance (siding boards, roof tile
# rows, corrugated ribs) and 1024 where the capture relief is fine
# grain or mortar that already resolves at that size.
NORMAL_SIZE = {"siding": 2048, "roof-tile": 2048, "metal-roof": 2048}
METALNESS = {"metal-roof": 0.72, "metal": 0.55}


def load_rgb(path: Path, size: int | None = None) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    if size and im.size != (size, size):
        im = im.resize((size, size), Image.LANCZOS)
    return np.asarray(im).astype(np.float32) / 255.0


def save_webp(arr: np.ndarray, path: Path, quality: int) -> None:
    im = Image.fromarray((np.clip(arr, 0, 1) * 255 + 0.5).astype(np.uint8))
    im.save(path, "WEBP", quality=quality, method=6)


def noise(h: int, w: int, cx: int, cy: int, rng) -> np.ndarray:
    """Tileable value noise, cx by cy cells across."""
    g = rng.random((cy, cx)).astype(np.float32)
    xs = np.linspace(0, cx, w, endpoint=False)
    ys = np.linspace(0, cy, h, endpoint=False)
    x0 = np.floor(xs).astype(int); y0 = np.floor(ys).astype(int)
    fx = (xs - x0)[None, :]; fy = (ys - y0)[:, None]
    x1 = (x0 + 1) % cx; y1 = (y0 + 1) % cy
    x0 %= cx; y0 %= cy
    top = g[np.ix_(y0, x0)] * (1 - fx) + g[np.ix_(y0, x1)] * fx
    bot = g[np.ix_(y1, x0)] * (1 - fx) + g[np.ix_(y1, x1)] * fx
    return top * (1 - fy) + bot * fy


def fbm(h: int, w: int, base: int, octaves: int, rng,
        stretch_y: float = 1.0) -> np.ndarray:
    out = np.zeros((h, h if w == h else w), np.float32)
    out = np.zeros((h, w), np.float32)
    amp = 1.0; tot = 0.0
    for o in range(octaves):
        c = base * (2 ** o)
        out += amp * noise(h, w, c, max(1, int(c * stretch_y)), rng)
        tot += amp; amp *= 0.55
    return out / tot


def period_px(profile: np.ndarray, lo: int, hi: int) -> float:
    """Dominant period of a 1D profile by autocorrelation."""
    p = profile - profile.mean()
    best, best_v = lo, -1e18
    for lag in range(lo, hi):
        v = float(np.dot(p[:-lag], p[lag:]) / (len(p) - lag))
        if v > best_v:
            best, best_v = lag, v
    return float(best)


def crop_periods(arr: np.ndarray, axis: int, count: int,
                 lo: int, hi: int) -> np.ndarray:
    """Crop along axis to exactly count capture periods, so a square
    resize lands seams on the authored geometry period."""
    gray = arr.mean(axis=2)
    profile = gray.mean(axis=1 - axis)
    per = period_px(profile, lo, hi)
    span = int(round(per * count))
    start = max(0, (arr.shape[axis] - span) // 2)
    sl = [slice(None)] * 3
    sl[axis] = slice(start, start + span)
    return arr[tuple(sl)]


def resize_arr(arr: np.ndarray, size: int) -> np.ndarray:
    im = Image.fromarray((np.clip(arr, 0, 1) * 255 + 0.5).astype(np.uint8))
    return np.asarray(im.resize((size, size), Image.LANCZOS),
                      np.float32) / 255.0


def align_capture(key: str, color: np.ndarray, normal: np.ndarray,
                  ao: np.ndarray, rough: np.ndarray):
    """Crop or rotate captures so texture periods match geometry.

    siding: 10 boards per 2.0 m tile, one board per 0.20 m siding row.
    metal-roof: 10 ribs per 1.9 m tile, one rib per 0.19 m geometry rib.
    roof-tile: 12 columns by 5 rows per 2.04 m tile, matching the
      0.17 m tile profile period and 0.408 m exposed row.
    brick: full capture per 1.55 m tile, about 6.5 bricks by 13
      courses, so brick length and course height stay physical.
    timber and paint: 10 plank boards per tile like siding; painted
      boards read correctly on shutters, trim and fences.
    door: vertical planks, 6 boards per 1.1 m tile.
    """
    maps = [color, normal, ao, rough]
    if key == "siding":
        maps = [crop_periods(m, 0, 10, 90, 220) for m in maps]
    elif key == "metal-roof":
        maps = [crop_periods(m, 1, 10, 30, 90) for m in maps]
    elif key == "roof-tile":
        maps = [crop_periods(crop_periods(m, 1, 12, 60, 200), 0, 5, 90, 320)
                for m in maps]
    elif key in ("timber", "paint"):
        maps = [crop_periods(m, 0, 10, 90, 220) for m in maps]
    elif key == "door":
        maps = [np.rot90(crop_periods(m, 0, 6, 90, 220)) for m in maps]
    return maps


def weather(color: np.ndarray, ao: np.ndarray, streak_amt: float,
            damp_amt: float, seed: int) -> np.ndarray:
    """Original water path weathering over the capture: vertical drip
    streak columns, damp blotches with a moss shift in deep AO, and a
    fine grain floor. All fields tile, so the map stays seamless."""
    h, w = color.shape[:2]
    rng = np.random.default_rng(seed)
    streak = noise(h, w, max(24, w // 28), 2, rng)
    streak = np.clip((streak - 0.55) * 3.2, 0, 1) ** 1.6
    fade = fbm(h, w, 3, 3, rng, stretch_y=0.35)
    streak *= 0.35 + 0.65 * fade
    damp = np.clip((fbm(h, w, 4, 4, rng) - 0.52) * 2.6, 0, 1) ** 1.5
    out = color.copy()
    grey = np.array([0.42, 0.41, 0.38], np.float32)
    s = (streak * streak_amt * 0.34)[:, :, None]
    out = out * (1 - s) + grey[None, None, :] * s
    moss = np.array([0.36, 0.42, 0.30], np.float32)
    d = (damp * damp_amt * 0.30 * (1.15 - ao[:, :, 0]))[:, :, None]
    out = out * (1 - d) + moss[None, None, :] * d
    grain = np.where(rng.random((h, w)) < 0.30,
                     rng.uniform(0.93, 1.06, (h, w)), 1.0).astype(np.float32)
    return out * grain[:, :, None]


def grade(key: str, color: np.ndarray, ao: np.ndarray,
          seed: int) -> np.ndarray:
    mean_t, desat, gamma, ao_bake, streak, damp = GRADE[key]
    out = np.clip(color, 0, 1) ** gamma
    lum = out.mean(axis=2, keepdims=True)
    out = out * (1 - desat) + lum * desat
    out *= (1 - ao_bake) + ao_bake * ao
    # Mild contrast curve with a lifted toe: shadows open for the
    # distance read while mortar, tile and board relief keep their
    # photographic separation instead of going pale.
    out = np.clip((out - 0.5) * 1.09 + 0.525, 0, 1)
    out = weather(out, ao, streak, damp, seed)
    mean = out.reshape(-1, 3).mean(axis=0)
    out *= (np.array(mean_t, np.float32) / np.maximum(mean, 1e-4))[None, None, :]
    return np.clip(out, 0, 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-dir", default=os.environ.get("FACADE_SOURCE_DIR"))
    ap.add_argument("--only", default="",
                    help="comma list of material keys to regenerate")
    args = ap.parse_args()
    candidates = [args.source_dir,
                  str(Path.home() / "workspace" / "your_files" /
                      "arca-sport-desktop-sources")]
    src = next((Path(c) for c in candidates if c and Path(c).is_dir()), None)
    if src is None:
        print("source archive not found, pass --source-dir", file=sys.stderr)
        return 1
    ledger = {}
    if LEDGER.exists():
        for f in json.loads(LEDGER.read_text())["files"]:
            ledger[f["name"]] = f
    OUT.mkdir(parents=True, exist_ok=True)
    only = {k.strip() for k in args.only.split(",") if k.strip()}
    manifest = {"pack": "desktop-v3 buildings facade PBR",
                "generator": "tools/generate_facade_textures.py",
                "orm": "R occlusion, G roughness, B metalness",
                "files": []}
    if only and (OUT / "manifest.json").exists():
        manifest = json.loads((OUT / "manifest.json").read_text())
    graded: dict[str, np.ndarray] = {}
    ao_maps: dict[str, np.ndarray] = {}

    def record(path: Path, role: str, key: str, note: str) -> None:
        manifest["files"] = [f for f in manifest["files"]
                             if f["file"] != path.name]
        data = path.read_bytes()
        stem = SOURCES[VARIANTS.get(key, (key,))[0]]
        entry = ledger.get(stem + "-color.webp", {})
        source = entry.get("source", {})
        with Image.open(path) as im:
            dims = list(im.size)
        manifest["files"].append({
            "file": path.name, "role": role, "material": key,
            "dimensions": dims, "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "sourceArchive": stem + "-*.webp",
            "sourceAsset": source.get("assetId", "unknown"),
            "sourceUrl": source.get("sourceUrl", ""),
            "licence": source.get("licence", "CC0 1.0 Universal"),
            "processing": note,
        })

    for key, stem in SOURCES.items():
        if only and key not in only and not any(
                VARIANTS[v][0] == key for v in only if v in VARIANTS):
            continue
        paths = {m: src / f"{stem}-{m}.webp"
                 for m in ("color", "normal", "ao", "rough")}
        missing = [str(p) for p in paths.values() if not p.exists()]
        if missing:
            print("missing source maps:", missing, file=sys.stderr)
            return 1
        color = load_rgb(paths["color"])
        normal = load_rgb(paths["normal"])
        ao = load_rgb(paths["ao"])
        rough = load_rgb(paths["rough"])
        # AO and roughness ship at 1k in the archive; upscale to the
        # color grid before alignment so crops share coordinates.
        ao = resize_arr(ao, color.shape[0])
        rough = resize_arr(rough, color.shape[0])
        color, normal, ao, rough = align_capture(key, color, normal, ao, rough)
        csize = COLOR_SIZE[key]
        color_r = resize_arr(color, csize)
        ao_r = resize_arr(ao, csize)
        seed = 1000 + sum(ord(c) for c in key) * 17
        graded[key] = grade(key, color_r, ao_r, seed)
        ao_maps[key] = ao_r
        cpath = OUT / f"{key}-color.webp"
        save_webp(graded[key], cpath, COLOR_QUALITY.get(key, 82))
        record(cpath, "color", key,
               "CC0 capture graded to palette mean, AO baked, original "
               "streak and damp weathering, period aligned to geometry")
        nsize = NORMAL_SIZE.get(key, 1024)
        npath = OUT / f"{key}-normal.webp"
        save_webp(resize_arr(normal, nsize), npath, 88)
        record(npath, "normal", key,
               "CC0 OpenGL normal, period aligned, resized")
        osize = 1024
        ao_o = resize_arr(ao, osize)[:, :, 0]
        rough_o = resize_arr(rough, osize)[:, :, 0]
        # Keep roughness in a photographic band around the material
        # scalar the kit sets: capture variation, never mirror or chalk.
        rough_o = np.clip(0.55 + 0.45 * rough_o, 0.35, 1.0)
        metal_o = np.full_like(ao_o, METALNESS.get(key, 0.0))
        if key in METALNESS:
            # Painted and rusted patches stop being metal where the
            # capture roughness is high.
            metal_o = metal_o * np.clip(1.25 - rough_o, 0.15, 1.0)
        orm = np.stack([ao_o, rough_o, metal_o], axis=2)
        opath = OUT / f"{key}-orm.webp"
        save_webp(orm, opath, 85)
        record(opath, "orm", key,
               "Packed from CC0 AO and roughness, authored metalness")
        print(key, "color", cpath.stat().st_size,
              "normal", npath.stat().st_size, "orm", opath.stat().st_size)

    for vkey, (base, tint, extra_desat, seed) in VARIANTS.items():
        if only and vkey not in only and base not in only:
            continue
        if base not in graded:
            continue
        out = graded[base].copy()
        lum = out.mean(axis=2, keepdims=True)
        out = out * (1 - extra_desat) + lum * extra_desat
        out *= np.array(tint, np.float32)[None, None, :]
        _m, _d, _g, _a, streak, damp = GRADE[base]
        out = weather(np.clip(out, 0, 1), ao_maps[base],
                      streak * 1.15, damp * 1.1, seed)
        cpath = OUT / f"{vkey}-color.webp"
        save_webp(np.clip(out, 0, 1), cpath, COLOR_QUALITY.get(base, 82))
        record(cpath, "color variant", vkey,
               "Variant grade and weathering seed over the base capture, "
               "shares base normal and ORM")
        print(vkey, "color", cpath.stat().st_size)

    manifest["files"].sort(key=lambda f: f["file"])
    manifest["totalBytes"] = sum(f["bytes"] for f in manifest["files"])
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print("TOTAL", manifest["totalBytes"], "files", len(manifest["files"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
