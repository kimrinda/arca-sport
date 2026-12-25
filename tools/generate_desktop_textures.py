#!/usr/bin/env python3
"""Composite desktop textures for Arca Sport from CC0 photographic sources.

Raw CC0 PBR and alpha atlases are recorded per file in the source
ledger (docs/desktop-sources.json). Point ARCA_DESKTOP_SRC at a folder
holding the raw downloads to regenerate; shipped composites live in
public/assets/desktop/final/. This script derives the textures
the game actually samples where a raw tiling photo cannot carry the job:

- Road strips: photographic asphalt, concrete, gravel and dirt with
  shoulders, worn edge lines, center dashes, wheel polish, patches and
  cracks painted into the strip the ribbon UVs expect (u across 14.8 m,
  v every 12 m).
- Facade and atlas: photographic plaster, rust, wood, container, clay
  and metal roof crops with authored windows, doors and sign text.
- Alpha vegetation cards: hundreds of photographic leaves, conifer
  sprigs, fern fronds and grass blades scattered into crown, whorl,
  shrub and tuft silhouettes.
- Ground and cliff color grades so photographic sources sit in one
  natural late afternoon palette instead of fighting each other.

Outputs land in public/assets/desktop/final/. Every source is CC0 1.0;
see docs/LICENSES.md for the per file ledger. No reference game assets,
brand marks or copied artwork are used.
"""

from __future__ import annotations

import math
import os
import random
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

ROOT = os.path.join(os.path.dirname(__file__), "..")
SRC = os.environ.get("ARCA_DESKTOP_SRC", os.path.join(ROOT, "public", "assets", "desktop"))
OUT = os.path.join(ROOT, "public", "assets", "desktop", "final")
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_COND = "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf"
rng = random.Random(20261225)


def load(name: str) -> Image.Image:
    return Image.open(os.path.join(SRC, name)).convert("RGBA")


def save(img: Image.Image, name: str, quality: int = 88) -> None:
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    img.save(path, "WEBP", quality=quality, method=6)
    print(f"{name} {img.width}x{img.height} {os.path.getsize(path)} bytes")


def tile_mirror(img: Image.Image, width: int, height: int, tiles_x: int, tiles_y: int) -> Image.Image:
    """Tile with alternating flips so photographic seams never rule a line."""
    tw = math.ceil(width / tiles_x)
    th = math.ceil(height / tiles_y)
    tile = img.resize((tw, th), Image.LANCZOS)
    out = Image.new("RGBA", (width, height))
    for ty in range(tiles_y):
        for tx in range(tiles_x):
            piece = tile
            if tx % 2:
                piece = piece.transpose(Image.FLIP_LEFT_RIGHT)
            if ty % 2:
                piece = piece.transpose(Image.FLIP_TOP_BOTTOM)
            out.paste(piece, (tx * tw, ty * th))
    return out


def grade(img: Image.Image, color: float = 1.0, brightness: float = 1.0,
          contrast: float = 1.0, tint: tuple[float, float, float] = (1, 1, 1)) -> Image.Image:
    out = img.convert("RGB")
    if color != 1.0:
        out = ImageEnhance.Color(out).enhance(color)
    if brightness != 1.0:
        out = ImageEnhance.Brightness(out).enhance(brightness)
    if contrast != 1.0:
        out = ImageEnhance.Contrast(out).enhance(contrast)
    if tint != (1, 1, 1):
        arr = np.asarray(out).astype(np.float32)
        arr *= np.array(tint, dtype=np.float32)
        out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    alpha = img.getchannel("A") if img.mode == "RGBA" else None
    out = out.convert("RGBA")
    if alpha is not None:
        out.putalpha(alpha)
    return out


def vertical_band(draw_img: Image.Image, cx: float, half_width: float,
                  rgba: tuple[int, int, int, int]) -> None:
    """Soft vertical gradient band, used for wheel polish and ruts."""
    w, h = draw_img.size
    band = Image.new("RGBA", (w, 1), (0, 0, 0, 0))
    px = band.load()
    for x in range(w):
        t = abs(x / w - cx) / half_width
        if t < 1:
            a = int(rgba[3] * (math.cos(t * math.pi) * 0.5 + 0.5))
            px[x, 0] = (rgba[0], rgba[1], rgba[2], a)
    draw_img.alpha_composite(band.resize((w, h)))


def wear_paint(img: Image.Image, base: Image.Image, regions: list[tuple[int, int, int, int]],
               count: int = 2600) -> None:
    """Knock painted markings back with flecks of the surface beneath."""
    for _ in range(count):
        x0, y0, x1, y1 = rng.choice(regions)
        x = rng.randint(x0, max(x0, x1 - 3))
        y = rng.randint(y0, max(y0, y1 - 3))
        r = rng.randint(1, 4)
        patch = base.crop((x, y, x + r * 2, y + r * 2))
        img.paste(patch, (x, y))


def road_strip(name: str, base_file: str, normal_file: str, rough_file: str,
               shoulder_file: str, tint: tuple[float, float, float],
               markings: bool = True, joints: bool = False,
               tire_lines: bool = False, ruts: bool = False,
               dash_color: tuple[int, int, int] = (196, 164, 104)) -> None:
    size = 2048
    base = tile_mirror(load(base_file), size, size, 4, 4)
    base = grade(base, color=0.92, brightness=0.96, tint=tint)
    normal = tile_mirror(load(normal_file), size, size, 4, 4)
    rough = tile_mirror(load(rough_file), 1024, 1024, 4, 4).convert("RGB").convert("RGBA")

    # Shoulders: gravel or dirt photo outside the paint, feathered in.
    shoulder = grade(tile_mirror(load(shoulder_file), size, size, 3, 4),
                     color=0.42, brightness=0.72, tint=(0.82, 0.84, 0.80))
    mask = Image.new("L", (size, 1), 0)
    mpx = mask.load()
    for x in range(size):
        u = x / size
        edge = min(u, 1 - u)
        mpx[x, 0] = int(255 * max(0.0, min(1.0, (0.145 - edge) / 0.035)))
    base.paste(shoulder, (0, 0), mask.resize((size, size)))

    # Large soft tonal drift so one 12 m tile never reads as wallpaper.
    drift = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    dd = ImageDraw.Draw(drift)
    for _ in range(26):
        x, y = rng.uniform(0, size), rng.uniform(0, size)
        r = rng.uniform(180, 520)
        dark = rng.random() < 0.6
        dd.ellipse([x - r, y - r * 0.6, x + r, y + r * 0.6],
                   fill=(18, 19, 20, 26) if dark else (150, 146, 132, 18))
    base.alpha_composite(drift.filter(ImageFilter.GaussianBlur(90)))

    # Wheel polish or compacted tire lines at the two wheel bands.
    for cx in (0.385, 0.615):
        if ruts:
            vertical_band(base, cx, 0.075, (38, 28, 18, 120))
            vertical_band(base, cx, 0.035, (24, 18, 12, 90))
        elif tire_lines:
            vertical_band(base, cx, 0.08, (52, 46, 36, 84))
        else:
            vertical_band(base, cx, 0.085, (12, 13, 14, 42))
        # Polished bands reflect a little more sky.
        rb = Image.new("RGBA", (1024, 1024), (0, 0, 0, 0))
        vertical_band(rb, cx, 0.07, (70, 70, 70, 70))
        rough.alpha_composite(rb)

    if joints:
        d = ImageDraw.Draw(base)
        dn = ImageDraw.Draw(normal)
        for y in (0, size // 2):
            d.rectangle([0, y - 3, size, y + 3], fill=(30, 30, 28, 220))
            d.rectangle([0, y + 3, size, y + 6], fill=(205, 198, 180, 90))
            dn.rectangle([0, y - 3, size, y + 3], fill=(128, 90, 200, 255))
        for fx in (0.25, 0.75):
            x = int(size * fx)
            d.rectangle([x - 2, 0, x + 2, size], fill=(40, 40, 38, 110))

    if markings:
        paint = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        pd = ImageDraw.Draw(paint)
        line = (214, 208, 192, 205)
        for fx in (0.1365, 0.8555):
            x = int(size * fx)
            pd.rectangle([x, 0, x + int(size * 0.008), size], fill=line)
        for fy in (0.06, 0.56):
            pd.rectangle([int(size * 0.496), int(size * fy),
                          int(size * 0.504), int(size * (fy + 0.26))],
                         fill=dash_color + (190,))
        base.alpha_composite(paint)
        regions = [
            (int(size * 0.128), 0, int(size * 0.156), size),
            (int(size * 0.847), 0, int(size * 0.875), size),
            (int(size * 0.488), 0, int(size * 0.514), size),
        ]
        wear_paint(base, grade(tile_mirror(load(base_file), size, size, 4, 4),
                               color=0.92, brightness=0.96, tint=tint), regions)
        # Paint sits flatter than aggregate: calm the normal under lines.
        flat = Image.new("RGBA", (size, size), (128, 128, 255, 0))
        fd = ImageDraw.Draw(flat)
        for fx in (0.1365, 0.8555):
            x = int(size * fx)
            fd.rectangle([x, 0, x + int(size * 0.008), size], fill=(128, 128, 255, 170))
        normal.alpha_composite(flat)

    # Repair patches and tar cracks, sparse so the repeat stays quiet.
    # Drawn on their own layer: ImageDraw on RGBA replaces alpha instead
    # of blending, which turned translucent patches into black slabs.
    overlay = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    for _ in range(3):
        x = rng.uniform(size * 0.2, size * 0.72)
        y = rng.uniform(0, size * 0.85)
        w = rng.uniform(120, 340)
        h = rng.uniform(90, 260)
        d.rounded_rectangle([x, y, x + w, y + h], radius=22, fill=(22, 23, 25, 18),
                            outline=(14, 14, 15, 24), width=3)
    for _ in range(6):
        x = rng.uniform(size * 0.18, size * 0.82)
        pts = []
        for y in range(-20, size + 20, 128):
            x += rng.uniform(-26, 26)
            pts.append((x, y))
        d.line(pts, fill=(16, 16, 17, 78), width=rng.randint(2, 4))
    base.alpha_composite(overlay)

    save(base.convert("RGB").convert("RGBA"), f"{name}-color.webp")
    save(normal.resize((1024, 1024), Image.LANCZOS).convert("RGB").convert("RGBA"),
         f"{name}-normal.webp")
    save(rough.convert("RGB").convert("RGBA"), f"{name}-rough.webp", quality=82)


def facade() -> Image.Image:
    size = 1024
    img = grade(tile_mirror(load("plaster-color.webp"), size, size, 2, 2),
                color=0.72, brightness=1.04, tint=(1.03, 0.99, 0.92))
    wood = grade(tile_mirror(load("wood-planks-color.webp"), size, size, 2, 2),
                 brightness=0.72, tint=(0.9, 0.78, 0.66))
    d = ImageDraw.Draw(img, "RGBA")
    # Stone base course and roofline shadow.
    stone = grade(tile_mirror(load("stone-wall-color.webp"), size, 150, 3, 1),
                  brightness=0.82, tint=(0.94, 0.9, 0.84))
    img.paste(stone, (0, size - 150))
    d.rectangle([0, 0, size, 46], fill=(40, 34, 28, 70))
    d.rectangle([0, size - 156, size, size - 150], fill=(30, 26, 22, 120))

    def window(cx: int, cy: int, w: int = 132, h: int = 300, lit: bool = False) -> None:
        # Shutters from photographic wood, frame, glass gradient, sill.
        for sx in (cx - w // 2 - 58, cx + w // 2 + 8):
            img.paste(wood.crop((sx % 512, 0, sx % 512 + 50, h + 16)), (sx, cy - h // 2 - 8))
            d.rectangle([sx, cy - h // 2 - 8, sx + 50, cy + h // 2 + 8],
                        outline=(38, 30, 24, 160), width=3)
            for sy in range(cy - h // 2 + 6, cy + h // 2, 16):
                d.line([sx + 5, sy, sx + 45, sy + 7], fill=(24, 18, 14, 130), width=4)
        d.rectangle([cx - w // 2 - 10, cy - h // 2 - 10, cx + w // 2 + 10, cy + h // 2 + 10],
                    fill=(238, 232, 218, 255))
        glass_top = (96, 118, 132) if not lit else (214, 164, 104)
        glass_bot = (30, 42, 52) if not lit else (138, 96, 58)
        for i in range(h):
            t = i / h
            col = tuple(int(glass_top[k] + (glass_bot[k] - glass_top[k]) * t) for k in range(3))
            d.line([cx - w // 2, cy - h // 2 + i, cx + w // 2, cy - h // 2 + i], fill=col + (255,))
        # Sky reflection slash and mullions.
        d.polygon([(cx - w // 2 + 12, cy + h // 2), (cx - 6, cy - h // 2),
                   (cx + 34, cy - h // 2), (cx - w // 2 + 52, cy + h // 2)],
                  fill=(225, 238, 246, 30 if not lit else 12))
        d.rectangle([cx - 4, cy - h // 2, cx + 4, cy + h // 2], fill=(238, 232, 218, 255))
        d.rectangle([cx - w // 2, cy - 4, cx + w // 2, cy + 4], fill=(238, 232, 218, 255))
        d.rectangle([cx - w // 2 - 18, cy + h // 2 + 10, cx + w // 2 + 18, cy + h // 2 + 24],
                    fill=(210, 202, 186, 255))
        d.rectangle([cx - w // 2 - 18, cy + h // 2 + 24, cx + w // 2 + 18, cy + h // 2 + 34],
                    fill=(60, 52, 44, 70))

    window(232, 238)
    window(792, 238, lit=True)
    window(232, 668)
    window(792, 668)
    # Door with wood leaf, step and lantern glow.
    dx, dy, dw, dh = 512, 742, 150, 452
    img.paste(wood.crop((0, 0, dw, dh)), (dx - dw // 2, dy - dh // 2))
    d.rectangle([dx - dw // 2 - 10, dy - dh // 2 - 10, dx + dw // 2 + 10, dy + dh // 2],
                outline=(240, 234, 220, 255), width=12)
    d.rectangle([dx - dw // 2 + 18, dy - dh // 2 + 22, dx + dw // 2 - 18, dy - 30],
                outline=(30, 24, 18, 150), width=5)
    d.ellipse([dx + dw // 2 - 34, dy + 6, dx + dw // 2 - 16, dy + 24], fill=(216, 184, 110, 255))
    d.rectangle([dx - dw // 2 - 26, dy + dh // 2, dx + dw // 2 + 26, dy + dh // 2 + 16],
                fill=(168, 160, 146, 255))
    glow = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.ellipse([dx + 92, dy - 190, dx + 212, dy - 70], fill=(255, 190, 96, 90))
    img.alpha_composite(glow.filter(ImageFilter.GaussianBlur(26)))
    d.rectangle([dx + 138, dy - 162, dx + 166, dy - 118], fill=(36, 32, 28, 255))
    d.rectangle([dx + 144, dy - 154, dx + 160, dy - 126], fill=(255, 205, 120, 255))
    # Weathering: streaks under sills, grime at the base. Overlay layer
    # again, translucent ImageDraw on the base would erase alpha.
    weather = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    wd = ImageDraw.Draw(weather)
    for _ in range(46):
        x = rng.uniform(0, size)
        y = rng.uniform(120, 760)
        wd.line([x, y, x + rng.uniform(-4, 4), y + rng.uniform(40, 170)],
               fill=(88, 80, 68, rng.randint(14, 40)), width=rng.randint(2, 6))
    img.alpha_composite(weather)
    grime = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    gpx = grime.load()
    for y in range(size):
        a = int(88 * max(0.0, (y - 780) / 244) ** 1.6)
        for x in range(0, size, 4):
            for k in range(4):
                gpx[x + k, y] = (52, 48, 38, a)
    img.alpha_composite(grime)
    return img


CELL_DEFS = {
    "welcome": (0, 0, 512, 256), "harbor": (512, 0, 256, 256),
    "lighthouseSign": (768, 0, 256, 256), "coffee": (0, 256, 256, 256),
    "warehouse": (256, 256, 512, 256), "house": (768, 256, 256, 256),
    "container": (0, 512, 512, 256), "lighthouseStripes": (512, 512, 128, 256),
    "roofTile": (640, 512, 192, 256), "roofMetal": (832, 512, 192, 256),
    "banner": (0, 768, 512, 128), "crate": (512, 768, 128, 128),
    "chevronL": (640, 768, 128, 128), "chevronR": (768, 768, 128, 128),
    "checker": (896, 768, 128, 128), "sector1": (0, 896, 128, 128),
    "sector2": (128, 896, 128, 128), "sector3": (256, 896, 128, 128),
    "km1": (384, 896, 128, 128), "km2": (512, 896, 128, 128),
    "startBoard": (640, 896, 128, 128), "hairpin": (768, 896, 128, 128),
    "arrowUp": (896, 896, 128, 128),
}


def atlas(facade_img: Image.Image) -> None:
    scale = 2
    size = 1024 * scale
    img = Image.new("RGBA", (size, size), (34, 37, 42, 255))
    wood_dark = grade(tile_mirror(load("wood-planks-color.webp"), size, size, 4, 4),
                      brightness=0.42, tint=(0.82, 0.72, 0.62))

    def cell(name: str) -> tuple[int, int, int, int]:
        x, y, w, h = CELL_DEFS[name]
        return x * scale, y * scale, w * scale, h * scale

    def paste_fill(name: str, source: Image.Image) -> None:
        x, y, w, h = cell(name)
        img.paste(source.resize((w, h), Image.LANCZOS), (x, y))

    def sign(name: str, title: str, sub: str, accent: tuple[int, int, int],
             title_size: int) -> None:
        x, y, w, h = cell(name)
        img.paste(wood_dark.crop((x, y, x + w, y + h)), (x, y))
        d = ImageDraw.Draw(img, "RGBA")
        d.rectangle([x + 14, y + 14, x + w - 14, y + h - 14], outline=accent + (255,), width=9)
        font_path = FONT_COND if os.path.exists(FONT_COND) else FONT_BOLD
        words = title.split(" ")
        lines = [title]
        if w <= 512 and len(words) > 1:
            lines = [" ".join(words[:len(words) // 2]), " ".join(words[len(words) // 2:])]
        size_px = title_size * scale
        while size_px > 20:
            font = ImageFont.truetype(font_path, size_px)
            if all(d.textlength(line, font=font) < w - 70 for line in lines):
                break
            size_px -= 6
        font = ImageFont.truetype(font_path, size_px)
        total_h = size_px * 1.08 * len(lines)
        ty = y + (h - total_h) / 2 - (26 if sub else 0)
        for line in lines:
            tw = d.textlength(line, font=font)
            d.text((x + (w - tw) / 2 + 3, ty + 3), line, font=font, fill=(10, 12, 12, 160))
            d.text((x + (w - tw) / 2, ty), line, font=font, fill=(244, 239, 224, 255))
            ty += size_px * 1.08
        if sub:
            sfont = ImageFont.truetype(font_path, max(22, int(size_px * 0.42)))
            tw = d.textlength(sub, font=sfont)
            d.text((x + (w - tw) / 2, y + h - size_px * 0.78), sub,
                   font=sfont, fill=accent + (255,))

    sign("welcome", "KARANG SELATAN", "COASTAL VOLCANIC CIRCUIT", (240, 180, 92), 62)
    sign("harbor", "HARBOR", "FISHING PORT >", (232, 226, 210), 54)
    sign("lighthouseSign", "LIGHTHOUSE", "HAIRPIN >", (244, 240, 228), 40)
    sign("coffee", "COFFEE HIGHLAND", "ESTATE ROWS", (232, 216, 168), 42)
    sign("banner", "ARCA SPORT", "", (240, 180, 92), 54)
    sign("sector1", "S1", "HARBOR", (240, 180, 92), 54)
    sign("sector2", "S2", "HIGHLAND", (240, 180, 92), 54)
    sign("sector3", "S3", "LIGHTHOUSE", (240, 180, 92), 44)
    sign("km1", "1 KM", "", (232, 226, 210), 48)
    sign("km2", "2 KM", "", (232, 226, 210), 48)
    sign("startBoard", "START", "", (240, 180, 92), 44)
    sign("hairpin", "HAIRPIN", "SLOW", (244, 120, 84), 40)

    # Warehouse: pale weathered sheet panels with rust streaks, three
    # roller doors and a clerestory band. The cell repeats along each
    # segmented warehouse bay, so openings stay at building scale.
    x, y, w, h = cell("warehouse")
    sheet = grade(tile_mirror(load("roof-metal-color.webp"), w, h, 3, 1),
                  color=0.46, brightness=1.18, tint=(0.92, 0.94, 0.94))
    img.paste(sheet, (x, y))
    rust = grade(tile_mirror(load("rust-metal-color.webp"), w, h, 2, 1),
                 color=0.62, brightness=0.92, tint=(0.96, 0.90, 0.84))
    rust.putalpha(74)
    img.alpha_composite(rust, (x, y))
    d = ImageDraw.Draw(img, "RGBA")
    for i in range(17):
        lx = x + int(w * i / 16)
        d.line([lx, y, lx, y + h], fill=(52, 56, 58, 92), width=4)
        d.line([lx + 5, y, lx + 5, y + h], fill=(238, 240, 236, 52), width=3)
    d.rectangle([x, y, x + w, y + 26], fill=(42, 46, 48, 150))
    d.rectangle([x, y + h - 34, x + w, y + h], fill=(48, 46, 42, 170))
    # Clerestory glass band with mullions and sky reflection.
    gy0, gy1 = y + int(h * 0.14), y + int(h * 0.34)
    for i in range(12):
        gx0 = x + int(w * (0.035 + i * 0.079))
        gx1 = gx0 + int(w * 0.058)
        for row in range(gy0, gy1):
            t = (row - gy0) / max(1, gy1 - gy0)
            col = (int(112 - 54 * t), int(132 - 58 * t), int(140 - 52 * t), 255)
            d.line([gx0, row, gx1, row], fill=col)
        d.rectangle([gx0, gy0, gx1, gy1], outline=(232, 230, 220, 255), width=5)
        d.line([gx0 + 8, gy1 - 6, gx0 + int(w * 0.034), gy0 + 6],
               fill=(236, 244, 246, 72), width=9)
    # Three roller doors with slats, frames and dock bumpers.
    for i in range(3):
        door_w, door_h = int(w * 0.20), int(h * 0.46)
        dx = x + int(w * (0.075 + i * 0.315))
        dy = y + h - 30 - door_h
        door = grade(tile_mirror(load("roof-metal-color.webp"), door_w, door_h, 2, 1),
                     color=0.38, brightness=0.82, tint=(0.88, 0.92, 0.96))
        img.paste(door, (dx, dy))
        d = ImageDraw.Draw(img, "RGBA")
        for row in range(dy + 14, dy + door_h, 22):
            d.line([dx, row, dx + door_w, row], fill=(30, 34, 38, 128), width=5)
            d.line([dx, row + 5, dx + door_w, row + 5], fill=(226, 232, 234, 58), width=3)
        d.rectangle([dx, dy, dx + door_w, dy + door_h], outline=(34, 36, 38, 255), width=9)
        d.rectangle([dx + 18, dy + door_h - 34, dx + 58, dy + door_h - 8], fill=(24, 25, 26, 255))
        d.rectangle([dx + door_w - 58, dy + door_h - 34, dx + door_w - 18, dy + door_h - 8],
                    fill=(24, 25, 26, 255))
    for _ in range(90):
        sx = rng.uniform(x, x + w)
        sy = rng.uniform(y + h * 0.3, y + h * 0.75)
        d.line([sx, sy, sx + rng.uniform(-3, 3), sy + rng.uniform(28, 120)],
               fill=(104, 72, 50, rng.randint(24, 66)), width=rng.randint(2, 6))

    paste_fill("house", facade_img)
    paste_fill("container", grade(load("container-color.webp"), color=0.14,
                                  brightness=1.28, contrast=1.04, tint=(1.04, 1.04, 1.02)))
    x, y, w, h = cell("container")
    d = ImageDraw.Draw(img, "RGBA")
    for i in range(18):
        lx = x + int(w * i / 18)
        d.line([lx, y, lx, y + h], fill=(24, 26, 28, 64), width=7)
        d.line([lx + 12, y, lx + 12, y + h], fill=(240, 242, 240, 34), width=5)
    d.rectangle([x, y, x + w, y + 22], fill=(16, 24, 18, 110))
    d.rectangle([x, y + h - 30, x + w, y + h], fill=(16, 20, 16, 130))
    # Lighthouse stripes with photographic plaster grain.
    x, y, w, h = cell("lighthouseStripes")
    stripes = grade(tile_mirror(load("plaster-color.webp"), w, h, 1, 2),
                    color=0.5, brightness=1.02)
    sd = ImageDraw.Draw(stripes, "RGBA")
    for i, yy in enumerate(range(0, h, h // 4)):
        if i % 2 == 0:
            sd.rectangle([0, yy, w, yy + h // 4], fill=(168, 52, 42, 218))
    img.paste(stripes, (x, y))
    paste_fill("roofTile", grade(load("roof-clay-color.webp"), color=0.8,
                                 brightness=0.92, tint=(0.96, 0.9, 0.86)))
    paste_fill("roofMetal", grade(load("roof-metal-color.webp"), brightness=0.9))
    # Crate: wood with frame battens and stencil mark.
    x, y, w, h = cell("crate")
    crate = grade(tile_mirror(load("wood-planks-color.webp"), w, h, 1, 1), brightness=0.88)
    img.paste(crate, (x, y))
    d = ImageDraw.Draw(img, "RGBA")
    d.rectangle([x + 8, y + 8, x + w - 8, y + h - 8], outline=(74, 54, 36, 255), width=18)
    d.line([x + 10, y + 10, x + w - 10, y + h - 10], fill=(74, 54, 36, 200), width=14)
    d.line([x + w - 10, y + 10, x + 10, y + h - 10], fill=(74, 54, 36, 200), width=14)
    # Chevrons painted on rusted sheet.
    for name, flip in (("chevronL", False), ("chevronR", True)):
        x, y, w, h = cell(name)
        sheet = grade(tile_mirror(load("rust-metal-color.webp"), w, h, 1, 1),
                      color=0.6, brightness=0.55)
        img.paste(sheet, (x, y))
        d = ImageDraw.Draw(img, "RGBA")
        for i in range(2):
            ox = x + 34 + i * 92
            pts = [(ox, y + 34), (ox + 78, y + h // 2), (ox, y + h - 34)]
            if flip:
                pts = [(2 * x + w - px, py) for px, py in pts]
            d.line(pts, fill=(246, 196, 84, 235), width=34, joint="curve")
    # Checker at true flag scale, worn with asphalt flecks.
    x, y, w, h = cell("checker")
    sq = w // 8
    for r in range(8):
        for c in range(8):
            col = (232, 230, 222, 255) if (r + c) % 2 == 0 else (22, 23, 25, 255)
            d.rectangle([x + c * sq, y + r * sq, x + (c + 1) * sq, y + (r + 1) * sq], fill=col)
    for _ in range(900):
        px, py = rng.uniform(x, x + w), rng.uniform(y, y + h)
        r = rng.uniform(1, 5)
        d.ellipse([px - r, py - r, px + r, py + r], fill=(70, 68, 62, rng.randint(30, 110)))
    # Arrow board.
    x, y, w, h = cell("arrowUp")
    img.paste(wood_dark.crop((x, y, x + w, y + h)), (x, y))
    d = ImageDraw.Draw(img, "RGBA")
    d.rectangle([x + 12, y + 12, x + w - 12, y + h - 12], outline=(240, 180, 92, 255), width=8)
    cx = x + w // 2
    d.polygon([(cx, y + 34), (cx + 62, y + 118), (cx + 24, y + 118),
               (cx + 24, y + h - 38), (cx - 24, y + h - 38), (cx - 24, y + 118),
               (cx - 62, y + 118)], fill=(244, 239, 224, 255))
    save(img, "atlas-color.webp", quality=90)


def extract_sprites(name: str, min_area: int = 900) -> list[Image.Image]:
    """Cut individual leaves or sprigs out of a photographic alpha atlas."""
    img = load(name)
    alpha = np.asarray(img.getchannel("A")) > 42
    small = alpha[::3, ::3]
    h, w = small.shape
    labels = np.zeros((h, w), dtype=np.int32)
    current = 0
    boxes: dict[int, list[int]] = {}
    for sy in range(h):
        for sx in range(w):
            if not small[sy, sx] or labels[sy, sx]:
                continue
            current += 1
            stack = [(sy, sx)]
            labels[sy, sx] = current
            minx = maxx = sx
            miny = maxy = sy
            area = 0
            while stack:
                cy, cx = stack.pop()
                area += 1
                minx, maxx = min(minx, cx), max(maxx, cx)
                miny, maxy = min(miny, cy), max(maxy, cy)
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < h and 0 <= nx < w and small[ny, nx] and not labels[ny, nx]:
                        labels[ny, nx] = current
                        stack.append((ny, nx))
            boxes[current] = [minx * 3, miny * 3, maxx * 3 + 3, maxy * 3 + 3, area * 9]
    sprites = []
    for x0, y0, x1, y1, area in boxes.values():
        if area < min_area:
            continue
        pad = 6
        crop = img.crop((max(0, x0 - pad), max(0, y0 - pad),
                         min(img.width, x1 + pad), min(img.height, y1 + pad)))
        if crop.width > 24 and crop.height > 24:
            sprites.append(clean_sprite(crop))
    print(f"{name}: {len(sprites)} sprites")
    return sprites


def clean_sprite(sprite: Image.Image) -> Image.Image:
    """Remove black atlas shards and black fringe from a leaf sprite.

    Source atlases carry near black twig and shadow geometry between
    leaves. Pixels that are very dark and desaturated become transparent,
    and semi transparent edge pixels take the sprite median leaf color
    so mip filtering never bleeds black into the crown.
    """
    arr = np.asarray(sprite).astype(np.float32)
    rgb = arr[..., :3]
    alpha = arr[..., 3]
    lum = rgb.mean(axis=2)
    sat = rgb.max(axis=2) - rgb.min(axis=2)
    shard = (lum < 34) & (sat < 26) & (alpha > 40)
    alpha = np.where(shard, 0, alpha)
    solid = (alpha > 200) & ~shard
    if solid.sum() > 40:
        median = np.median(rgb[solid], axis=0)
        edge = alpha < 200
        rgb[edge] = median
    arr[..., :3] = rgb
    arr[..., 3] = alpha
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")


def tint_sprite(sprite: Image.Image, factor: tuple[float, float, float]) -> Image.Image:
    arr = np.asarray(sprite).astype(np.float32)
    arr[..., 0] *= factor[0]
    arr[..., 1] *= factor[1]
    arr[..., 2] *= factor[2]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")


def scatter_card(name: str, sprites: list[Image.Image], size: int,
                 sampler, count: int, sprite_px: tuple[int, int],
                 dark_first: bool = True) -> None:
    """Scatter photographic sprites into a silhouette.

    sampler() returns (x, y, depth) in 0..1 card space; depth 0 is the
    dark back of the crown, 1 is the sunlit front. Back sprites draw
    first, larger and darker; front sprites smaller and warmer.
    """
    card = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    items = []
    for _ in range(count):
        x, y, depth = sampler()
        items.append((depth, x, y))
    items.sort(key=lambda item: item[0] if dark_first else -item[0])
    for depth, fx, fy in items:
        sprite = rng.choice(sprites)
        target = rng.uniform(*sprite_px) * (1.18 - depth * 0.34)
        scale = target / max(sprite.width, sprite.height)
        piece = sprite.resize((max(8, int(sprite.width * scale)),
                               max(8, int(sprite.height * scale))), Image.LANCZOS)
        piece = piece.rotate(rng.uniform(0, 360), expand=True, resample=Image.BICUBIC)
        warm = 0.42 + depth * 0.46
        piece = tint_sprite(piece, (warm * rng.uniform(0.70, 0.86),
                                    warm * rng.uniform(0.88, 1.0),
                                    warm * rng.uniform(0.62, 0.78)))
        card.alpha_composite(piece, (int(fx * size - piece.width / 2),
                                     int(fy * size - piece.height / 2)))
    # Feather the silhouette edge so cards never end in a ruled cut.
    alpha = card.getchannel("A").filter(ImageFilter.GaussianBlur(1.2))
    card.putalpha(alpha)
    save(card, name, quality=90)


def vegetation_cards() -> None:
    leaves = extract_sprites("canopy-broadleaf-alpha.webp", 1400)
    single = extract_sprites("leaf-single-alpha.webp", 4000)
    sprigs = extract_sprites("conifer-twig-alpha.webp", 500)
    ferns = extract_sprites("fern-alpha.webp", 1200)
    tufts = extract_sprites("grass-tuft-alpha.webp", 300)
    blades = extract_sprites("grass-blade-alpha.webp", 200)
    leaf_pool = leaves * 3 + single

    canopy_lobes = [(0.50, 0.34, 0.30, 0.26), (0.30, 0.52, 0.24, 0.24),
                    (0.71, 0.50, 0.25, 0.25), (0.50, 0.66, 0.32, 0.22),
                    (0.38, 0.28, 0.18, 0.18), (0.65, 0.72, 0.20, 0.17)]

    def canopy_sample():
        while True:
            cx, cy, rx, ry = rng.choice(canopy_lobes)
            x = rng.gauss(cx, rx * 0.52)
            y = rng.gauss(cy, ry * 0.52)
            d = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2
            if d < 1.15 and 0.03 < x < 0.97 and 0.02 < y < 0.96:
                depth = max(0.0, min(1.0, 0.92 - d * 0.42 + (0.48 - y) * 0.42 + rng.uniform(-0.18, 0.18)))
                return x, y, depth

    scatter_card("canopy-alpha.webp", leaf_pool, 1024, canopy_sample, 980, (52, 116))

    def pine_sample():
        # Whorl rows: narrow crown tip, wide skirt, slight trunk gap.
        t = rng.random() ** 0.72
        y = 0.06 + t * 0.86
        half = 0.035 + t * 0.335
        x = 0.5 + rng.gauss(0, half * 0.52)
        x = max(0.05, min(0.95, x))
        depth = max(0.0, min(1.0, 0.85 - abs(x - 0.5) * 1.1 + (1 - t) * 0.18 + rng.uniform(-0.15, 0.15)))
        return x, y, depth

    scatter_card("pine-alpha.webp", sprigs, 1024, pine_sample, 820, (72, 152))

    shrub_lobes = [(0.50, 0.48, 0.30, 0.28), (0.28, 0.66, 0.24, 0.24),
                   (0.73, 0.64, 0.25, 0.25), (0.50, 0.78, 0.34, 0.20)]

    def shrub_sample():
        while True:
            cx, cy, rx, ry = rng.choice(shrub_lobes)
            x = rng.gauss(cx, rx * 0.52)
            y = rng.gauss(cy, ry * 0.52)
            d = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2
            if d < 1.15 and 0.03 < x < 0.97 and 0.10 < y < 0.98:
                depth = max(0.0, min(1.0, 0.9 - d * 0.4 + (0.58 - y) * 0.38 + rng.uniform(-0.16, 0.16)))
                return x, y, depth

    scatter_card("shrub-alpha.webp", leaf_pool + ferns, 1024, shrub_sample, 820, (42, 94))

    # Palm crown card: authored fronds built from photographic single
    # leaves laid as leaflets along curved rachises. No lawful CC0 palm
    # atlas was found, and the old procedural fan read as flat triangles.
    size = 1024
    card = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    cx, cy = size * 0.5, size * 0.54
    fronds = []
    for i in range(11):
        ang = math.radians(-168 + i * 15.6 + rng.uniform(-4, 4))
        length = rng.uniform(420, 535) * (0.82 + 0.30 * math.sin(math.pi * i / 10))
        droop = rng.uniform(0.34, 0.58)
        fronds.append((ang, length, droop, rng.uniform(0.55, 1.0)))
    for i in range(5):
        ang = math.radians(-150 + i * 30 + rng.uniform(-5, 5))
        fronds.append((ang, rng.uniform(240, 320), rng.uniform(0.85, 1.15), rng.uniform(0.30, 0.48)))
    fronds.sort(key=lambda f: f[3])
    for ang, length, droop, depth in fronds:
        pts = []
        for step in range(25):
            t = step / 24
            bend = ang + droop * t * t * (1 if math.cos(ang) >= 0 else -1) * 0.62
            dist = length * t
            pts.append((cx + math.cos(ang) * dist * (1 - 0.16 * t),
                        cy + math.sin(ang) * dist + droop * 190 * t * t,
                        bend, t))
        draw = ImageDraw.Draw(card, "RGBA")
        for (x0, y0, _a0, t0), (x1, y1, _a1, _t1) in zip(pts, pts[1:]):
            draw.line([x0, y0, x1, y1], fill=(74, 82, 44, 255),
                      width=max(2, int(7 * (1 - t0))))
        for x, y, bend, t in pts[3::2]:
            leaf_len = (66 * (1 - t * 0.45)) * (0.75 + depth * 0.35)
            for side in (-1, 1):
                sprite = rng.choice(single)
                piece = sprite.resize((max(12, int(leaf_len)),
                                       max(5, int(leaf_len * 0.30))), Image.LANCZOS)
                leaf_ang = bend + side * rng.uniform(0.85, 1.15)
                piece = piece.rotate(-math.degrees(leaf_ang),
                                     expand=True, resample=Image.BICUBIC)
                warm = 0.26 + depth * 0.46
                piece = tint_sprite(piece, (warm * rng.uniform(0.72, 0.88),
                                            warm * rng.uniform(0.92, 1.02),
                                            warm * rng.uniform(0.62, 0.78)))
                ox = x + math.cos(leaf_ang) * leaf_len * 0.30
                oy = y + math.sin(leaf_ang) * leaf_len * 0.30
                card.alpha_composite(piece, (int(ox - piece.width / 2), int(oy - piece.height / 2)))
    save(card, "palm-alpha.webp", quality=90)

    # Grass tuft card: photographic tufts and blades rooted at the base.
    size = 512
    card = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    thin_blades = [b for b in blades if b.height > b.width * 2.6] or blades
    for _ in range(170):
        sprite = rng.choice(thin_blades)
        target_h = rng.uniform(170, 400)
        scale = target_h / sprite.height
        piece = sprite.resize((max(4, min(20, int(sprite.width * scale))), int(target_h)),
                              Image.LANCZOS)
        piece = piece.rotate(rng.uniform(-16, 16), expand=True, resample=Image.BICUBIC)
        warm = rng.uniform(0.52, 0.92)
        piece = tint_sprite(piece, (warm * 0.82, warm * 1.0, warm * 0.68))
        x = int(rng.gauss(size / 2, size * 0.20) - piece.width / 2)
        card.alpha_composite(piece, (x, size - piece.height + rng.randint(-6, 10)))
    for _ in range(30):
        sprite = rng.choice(tufts)
        target_w = rng.uniform(150, 300)
        scale = target_w / sprite.width
        piece = sprite.resize((int(target_w), max(20, int(sprite.height * scale))),
                              Image.LANCZOS)
        warm = rng.uniform(0.58, 0.94)
        piece = tint_sprite(piece, (warm * 0.84, warm * 1.0, warm * 0.70))
        x = int(rng.gauss(size / 2, size * 0.19) - piece.width / 2)
        card.alpha_composite(piece, (x, size - piece.height + rng.randint(-4, 8)))
    save(card, "grass-alpha.webp", quality=90)


def ground_and_cliff() -> None:
    size = 2048
    grass = grade(tile_mirror(load("grass-leafy-color.webp"), size, size, 3, 3),
                  color=1.10, brightness=0.88, contrast=1.12, tint=(0.82, 0.98, 0.74))
    forest = grade(tile_mirror(load("forest-floor-color.webp"), size, size, 3, 3),
                   color=0.98, brightness=0.78, contrast=1.10, tint=(0.84, 0.96, 0.76))
    # Patch mask from blurred noise blobs: leaf litter under trees,
    # leafy grass in the open, no hard tile boundary anywhere.
    mask = Image.new("L", (256, 256), 0)
    md = ImageDraw.Draw(mask)
    for _ in range(240):
        x, y = rng.uniform(0, 256), rng.uniform(0, 256)
        r = rng.uniform(14, 58)
        md.ellipse([x - r, y - r, x + r, y + r], fill=rng.randint(90, 210))
    mask = mask.resize((size, size), Image.BICUBIC).filter(ImageFilter.GaussianBlur(46))
    grass.paste(forest, (0, 0), mask)
    save(grass, "ground-color.webp")
    cliff = grade(load("cliff-color.webp"), color=0.62, brightness=0.94,
                  tint=(0.94, 0.93, 0.96))
    save(cliff, "cliff-color.webp")
    roof = grade(load("roof-clay-color.webp"), color=0.78, brightness=0.92,
                 tint=(0.97, 0.92, 0.88))
    save(roof, "roof-color.webp")


def tirewall() -> None:
    size = 1024
    img = grade(tile_mirror(load("rubber-color.webp"), size, size, 2, 2),
                brightness=1.5, tint=(1.02, 1.0, 0.98))
    d = ImageDraw.Draw(img, "RGBA")
    # Stacked tire rows: dark torus shading bands with worn paint stripes.
    row_h = size // 4
    for row in range(4):
        y0 = row * row_h
        for i in range(row_h):
            t = i / row_h
            shade = int(70 * math.sin(t * math.pi))
            d.line([0, y0 + i, size, y0 + i], fill=(0, 0, 0, 90 - shade))
        stripe = (206, 200, 186, 205) if row % 2 == 0 else (168, 52, 42, 205)
        d.rectangle([0, y0 + row_h * 0.34, size, y0 + row_h * 0.58], fill=stripe)
        d.line([0, y0 + row_h - 3, size, y0 + row_h - 3], fill=(8, 8, 9, 200), width=6)
    for _ in range(2400):
        x, y = rng.uniform(0, size), rng.uniform(0, size)
        r = rng.uniform(1, 5)
        d.ellipse([x - r, y - r, x + r, y + r], fill=(24, 24, 25, rng.randint(40, 130)))
    save(img, "tirewall-color.webp")


def main() -> None:
    if "veg" in sys.argv:
        vegetation_cards()
        return
    road_strip("road-asphalt", "asphalt-color.webp", "asphalt-normal.webp",
               "asphalt-rough.webp", "gravel-color.webp", (0.87, 0.86, 0.84))
    road_strip("road-concrete", "concrete-color.webp", "concrete-normal.webp",
               "concrete-rough.webp", "gravel-color.webp", (1.12, 1.10, 1.05),
               joints=True)
    road_strip("road-gravel", "gravel-color.webp", "gravel-normal.webp",
               "gravel-rough.webp", "dirt-road-color.webp", (0.68, 0.70, 0.72),
               markings=False, tire_lines=True)
    road_strip("road-dirt", "dirt-road-color.webp", "dirt-road-normal.webp",
               "dirt-road-rough.webp", "grass-leafy-color.webp", (0.90, 0.85, 0.78),
               markings=False, ruts=True)
    # Detail wash over the hairpin ribbon: pure photographic asphalt.
    detail = grade(tile_mirror(load("asphalt-color.webp"), 2048, 2048, 3, 3),
                   color=0.9, brightness=0.88, tint=(0.90, 0.90, 0.90))
    save(detail, "asphalt-detail-color.webp")
    facade_img = facade()
    save(facade_img, "facade-color.webp", quality=90)
    atlas(facade_img)
    vegetation_cards()
    ground_and_cliff()
    tirewall()


if __name__ == "__main__":
    main()
