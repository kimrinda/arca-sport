#!/usr/bin/env python3
"""Downscale a Radiance HDR (32-bit_rle_rgbe) by 2x with box filter.

Original utility for Arca Sport. Reads RGBE scanlines, averages each
2x2 block in linear float, writes flat (uncompressed) RGBE scanlines
which every HDR loader accepts.
"""
import math
import struct
import sys


def read_hdr(path):
    with open(path, "rb") as fh:
        data = fh.read()
    pos = 0
    while True:
        line_end = data.index(b"\n", pos)
        line = data[pos:line_end].decode("ascii", "replace")
        pos = line_end + 1
        if line == "":
            break
    line_end = data.index(b"\n", pos)
    dims = data[pos:line_end].decode("ascii").split()
    pos = line_end + 1
    height = int(dims[1])
    width = int(dims[3])
    pixels = bytearray(width * height * 4)
    for y in range(height):
        if data[pos] == 2 and data[pos + 1] == 2:
            scan_width = (data[pos + 2] << 8) | data[pos + 3]
            assert scan_width == width
            pos += 4
            for channel in range(4):
                x = 0
                while x < width:
                    count = data[pos]
                    pos += 1
                    if count > 128:
                        value = data[pos]
                        pos += 1
                        for _ in range(count - 128):
                            pixels[(y * width + x) * 4 + channel] = value
                            x += 1
                    else:
                        for _ in range(count):
                            pixels[(y * width + x) * 4 + channel] = data[pos]
                            pos += 1
                            x += 1
        else:
            row = data[pos:pos + width * 4]
            pixels[y * width * 4:(y + 1) * width * 4] = row
            pos += width * 4
    return width, height, pixels


def rgbe_to_float(r, g, b, e):
    if e == 0:
        return (0.0, 0.0, 0.0)
    scale = math.ldexp(1.0, e - 136)
    return (r * scale, g * scale, b * scale)


def float_to_rgbe(r, g, b):
    peak = max(r, g, b)
    if peak < 1e-32:
        return (0, 0, 0, 0)
    mantissa, exponent = math.frexp(peak)
    scale = mantissa * 256.0 / peak
    return (
        min(255, int(r * scale)),
        min(255, int(g * scale)),
        min(255, int(b * scale)),
        exponent + 128,
    )


def main():
    src, dst = sys.argv[1], sys.argv[2]
    width, height, pixels = read_hdr(src)
    out_w, out_h = width // 2, height // 2
    out = bytearray()
    out += b"#?RADIANCE\n# Downscaled 2x box filter, Arca Sport tools/downscale_hdr.py\n"
    out += b"FORMAT=32-bit_rle_rgbe\n\n"
    out += f"-Y {out_h} +X {out_w}\n".encode("ascii")
    rows = []
    for y in range(out_h):
        row = bytearray()
        for x in range(out_w):
            acc = [0.0, 0.0, 0.0]
            for dy in (0, 1):
                for dx in (0, 1):
                    i = ((y * 2 + dy) * width + (x * 2 + dx)) * 4
                    rgb = rgbe_to_float(pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3])
                    for c in range(3):
                        acc[c] += rgb[c] * 0.25
            row += struct.pack("BBBB", *float_to_rgbe(*acc))
        rows.append(row)
    for row in rows:
        out += bytes([2, 2, out_w >> 8, out_w & 255])
        for channel in range(4):
            plane = row[channel::4]
            i = 0
            while i < len(plane):
                run = 1
                while i + run < len(plane) and plane[i + run] == plane[i] and run < 127:
                    run += 1
                if run >= 4:
                    out += bytes([128 + run, plane[i]])
                    i += run
                else:
                    start = i
                    i += run
                    while i < len(plane) and i - start < 128:
                        r = 1
                        while i + r < len(plane) and plane[i + r] == plane[i] and r < 4:
                            r += 1
                        if r >= 4:
                            break
                        i += min(r, 128 - (i - start))
                    out += bytes([i - start]) + plane[start:i]
    with open(dst, "wb") as fh:
        fh.write(out)
    print(f"{src} {width}x{height} -> {dst} {out_w}x{out_h} {len(out)} bytes")


if __name__ == "__main__":
    main()
