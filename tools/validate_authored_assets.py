#!/usr/bin/env python3
"""Validate authored Blender GLB assets without external dependencies.

Reads the glTF JSON chunk and accessor metadata only. It reports triangle
counts, primitive and material counts, named nodes, UV and normal coverage,
file sizes and SHA256 hashes for the asset gate manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path


def read_glb(path: Path) -> dict:
    data = path.read_bytes()
    if len(data) < 20 or data[:4] != b"glTF":
        raise ValueError(f"{path} is not a binary glTF file")
    version, length = struct.unpack_from("<II", data, 4)
    if version != 2 or length != len(data):
        raise ValueError(f"{path} has unsupported GLB header version={version} length={length}")
    offset = 12
    document = None
    while offset + 8 <= len(data):
        chunk_length, chunk_type = struct.unpack_from("<I4s", data, offset)
        offset += 8
        chunk = data[offset:offset + chunk_length]
        if chunk_type == b"JSON":
            document = json.loads(chunk.decode("utf-8"))
        offset += chunk_length
    if document is None:
        raise ValueError(f"{path} has no JSON chunk")
    return document


def accessor_count(document: dict, index: int | None) -> int:
    if index is None:
        return 0
    return int(document.get("accessors", [])[index].get("count", 0))


def inspect(path: Path) -> dict:
    document = read_glb(path)
    triangles = 0
    primitives = 0
    uv_primitives = 0
    normal_primitives = 0
    color_primitives = 0
    for mesh in document.get("meshes", []):
        for primitive in mesh.get("primitives", []):
            primitives += 1
            attributes = primitive.get("attributes", {})
            if "TEXCOORD_0" in attributes:
                uv_primitives += 1
            if "NORMAL" in attributes:
                normal_primitives += 1
            if "COLOR_0" in attributes:
                color_primitives += 1
            mode = primitive.get("mode", 4)
            count = accessor_count(document, primitive.get("indices"))
            if count == 0:
                count = accessor_count(document, attributes.get("POSITION"))
            if mode == 4:
                triangles += count // 3
            elif mode in (5, 6):
                triangles += max(0, count - 2)
    nodes = [node.get("name", "") for node in document.get("nodes", [])]
    materials = [material.get("name", "") for material in document.get("materials", [])]
    images = document.get("images", [])
    return {
        "file": path.name,
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "triangles": triangles,
        "primitives": primitives,
        "meshes": len(document.get("meshes", [])),
        "nodes": [name for name in nodes if name],
        "materials": [name for name in materials if name],
        "images": len(images),
        "uvPrimitives": uv_primitives,
        "normalPrimitives": normal_primitives,
        "colorPrimitives": color_primitives,
        "extensionsUsed": document.get("extensionsUsed", []),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="*", type=Path)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()
    paths = args.paths
    if not paths:
        root = Path(__file__).resolve().parents[1] / "public" / "assets" / "models"
        paths = sorted(root.glob("*.glb"))
    reports = []
    failed = False
    for path in paths:
        try:
            reports.append(inspect(path))
        except Exception as error:  # report every bad asset, then fail once
            failed = True
            reports.append({"file": str(path), "error": str(error)})
    if args.as_json:
        print(json.dumps(reports, indent=2))
    else:
        for report in reports:
            if "error" in report:
                print(f"FAIL {report['file']}: {report['error']}")
            else:
                print(
                    f"{report['file']}: {report['triangles']} tris, "
                    f"{report['primitives']} primitives, {len(report['materials'])} materials, "
                    f"{report['bytes']} bytes, uv {report['uvPrimitives']}/{report['primitives']}, "
                    f"normals {report['normalPrimitives']}/{report['primitives']}"
                )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
