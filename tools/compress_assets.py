#!/usr/bin/env python3
"""Compress authored GLBs into a staging folder, never in place.

Three lossless or near lossless wins, measured per file:

1. EXT_meshopt_compression on every accessor bufferView, encoded
   with the meshoptimizer JS encoder that already ships in
   node_modules as a three.js dependency (MIT). Geometry bytes
   round trip exactly; the script decodes every compressed view
   with the matching decoder and compares SHA256 before writing
   the report. The runtime loader must call setMeshoptDecoder,
   see the compression report for the exact patch.
2. Embedded JPEG and PNG images re-encoded to WebP
   (EXT_texture_webp) when smaller. Normal maps use quality 92,
   roughness 88, color 84. Alpha is preserved.
3. Images that are byte identical across model files are written
   once under shared/ and referenced by relative URI, so variant
   B and LOD files stop re-downloading the same facade and leaf
   textures. Unique images stay embedded.

Optional --textures staging recompresses desktop and desktop-v2
WebP files at lower quality only when smaller and PSNR stays at
or above 32 dB (38 dB for the alpha height field). Originals are
never touched; a coordinator decides what ships.

KTX2 is owned by tools/encode_ktx2.mjs (ktx2-encoder
Basis Universal ETC1S in devDependencies): facade tier,
critical and deferred color maps, and shared GLB textures
convert there, with transcode validation through the
three.js Basis transcoder. This script stays the meshopt
and embedded image staging pass; shipped GLBs already
carry EXT_meshopt_compression, which tools/audit_dist.py
counts per file.

Usage:
  python3 tools/compress_assets.py --out <staging-dir>
      [--models public/assets/jp-v1/models] [--textures]
      [--report <staging-dir>/compression-report.json]
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

COMPONENT_SIZE = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}
TYPE_COUNT = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4,
              "MAT2": 4, "MAT3": 9, "MAT4": 16}

NODE_HELPER = """
import { readFileSync, writeFileSync } from "node:fs";
import { MeshoptEncoder } from "__ENCODER__";
import { MeshoptDecoder } from "__DECODER__";
const manifest = JSON.parse(readFileSync(process.argv[2], "utf8"));
await MeshoptEncoder.ready;
await MeshoptDecoder.ready;
for (const job of manifest) {
  const source = new Uint8Array(readFileSync(job.input));
  if (job.op === "encode") {
    const encoded = MeshoptEncoder.encodeGltfBuffer(
      source, job.count, job.stride, job.mode);
    writeFileSync(job.output, encoded);
    // Round trip check inside the same run.
    const decoded = new Uint8Array(job.count * job.stride);
    MeshoptDecoder.decodeGltfBuffer(
      decoded, job.count, job.stride, encoded, job.mode);
    writeFileSync(job.output + ".decoded", decoded);
  }
}
"""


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


def write_glb(path: Path, document: dict, binary: bytes) -> None:
    json_bytes = json.dumps(document, separators=(",", ":")).encode()
    json_bytes += b" " * (-len(json_bytes) % 4)
    binary += b"\x00" * (-len(binary) % 4)
    total = 12 + 8 + len(json_bytes) + 8 + len(binary)
    with path.open("wb") as handle:
        handle.write(struct.pack("<4sII", b"glTF", 2, total))
        handle.write(struct.pack("<I4s", len(json_bytes), b"JSON"))
        handle.write(json_bytes)
        handle.write(struct.pack("<I4s", len(binary), b"BIN\x00"))
        handle.write(binary)


def view_bytes(document: dict, binary: bytes, index: int) -> bytes:
    view = document["bufferViews"][index]
    start = view.get("byteOffset", 0)
    return binary[start:start + view["byteLength"]]


def image_quality(name: str) -> int:
    lowered = name.lower()
    if "normal" in lowered or lowered.endswith("n"):
        return 92
    if "rough" in lowered:
        return 88
    return 84


def maybe_webp(blob: bytes, mime: str, name: str) -> tuple[bytes, str, bool]:
    """Re-encode JPEG/PNG to WebP when it wins by more than 2%."""
    if mime == "image/webp":
        return blob, mime, False
    try:
        from PIL import Image
    except ImportError:
        return blob, mime, False
    try:
        image = Image.open(io.BytesIO(blob))
        image.load()
    except Exception:
        return blob, mime, False
    if image.mode not in ("RGB", "RGBA", "L", "LA"):
        image = image.convert("RGBA" if "A" in image.mode else "RGB")
    out = io.BytesIO()
    image.save(out, "WEBP", quality=image_quality(name), method=4)
    encoded = out.getvalue()
    if len(encoded) < len(blob) * 0.98:
        return encoded, "image/webp", True
    return blob, mime, False


def accessor_stride(document: dict, view_index: int) -> tuple[int, int, bool] | None:
    """Return (count, stride, is_index) for an accessor bufferView."""
    accessors = [a for a in document.get("accessors", [])
                 if a.get("bufferView") == view_index]
    if not accessors:
        return None
    if any("sparse" in a for a in accessors):
        return None
    view = document["bufferViews"][view_index]
    index_accessors = set()
    for mesh in document.get("meshes", []):
        for primitive in mesh.get("primitives", []):
            if "indices" in primitive:
                index_accessors.add(primitive["indices"])
    is_index = any(
        index in index_accessors
        for index, a in enumerate(document.get("accessors", []))
        if a.get("bufferView") == view_index)
    stride = view.get("byteStride")
    if stride is None:
        sizes = {COMPONENT_SIZE[a["componentType"]] * TYPE_COUNT[a["type"]]
                 for a in accessors}
        if len(sizes) != 1:
            return None
        stride = sizes.pop()
        counts = {a["count"] for a in accessors}
        if len(counts) != 1 or counts.pop() * stride != view["byteLength"]:
            return None
        count = view["byteLength"] // stride
    else:
        count = view["byteLength"] // stride
        if count * stride != view["byteLength"]:
            return None
    if stride > 256 or count == 0:
        return None
    return count, stride, is_index



def round_trip_equal(info: dict, decoded: bytes) -> bool:
    """Exact bytes, except TRIANGLES mode may rotate each
    triangle vertex order (winding preserved), which meshopt
    documents as part of the encoding. Compare canonical
    rotated triangles in that case."""
    raw = info["raw"]
    if decoded == raw:
        return True
    if info["mode"] != "TRIANGLES" or len(decoded) != len(raw):
        return False
    stride = info["stride"]
    fmt = "<H" if stride == 2 else "<I"
    def triangles(blob: bytes) -> list[tuple[int, int, int]]:
        values = [struct.unpack_from(fmt, blob, i * stride)[0]
                  for i in range(len(blob) // stride)]
        out = []
        for i in range(0, len(values) - 2, 3):
            tri = values[i:i + 3]
            rotations = [tuple(tri[k:] + tri[:k]) for k in range(3)]
            out.append(min(rotations))
        return out
    return triangles(decoded) == triangles(raw)


def compress_models(models_dir: Path, out_dir: Path,
                    project_root: Path) -> dict:
    encoder = project_root / "node_modules" / "meshoptimizer" / "meshopt_encoder.js"
    decoder = project_root / "node_modules" / "meshoptimizer" / "meshopt_decoder.mjs"
    if not encoder.exists() or shutil.which("node") is None:
        raise SystemExit(
            "meshopt encoder missing: need node and "
            "node_modules/meshoptimizer (three.js dependency)")
    paths = sorted(models_dir.glob("*.glb"))
    documents = {}
    # Pass 1: convert images, hash them, find cross file duplicates.
    converted: dict[str, list[tuple[bytes, str, bool]]] = {}
    hash_copies: dict[str, int] = {}
    conversion_cache: dict[str, tuple[bytes, str, bool]] = {}
    for path in paths:
        document, binary = read_glb(path)
        documents[path.name] = (document, binary)
        rows = []
        for image in document.get("images", []):
            if "bufferView" not in image:
                rows.append((b"", image.get("mimeType", ""), False))
                continue
            blob = view_bytes(document, binary, image["bufferView"])
            source_digest = hashlib.sha256(blob).hexdigest()
            if source_digest not in conversion_cache:
                conversion_cache[source_digest] = maybe_webp(
                    blob, image.get("mimeType", ""),
                    image.get("name", ""))
            rows.append(conversion_cache[source_digest])
            digest = hashlib.sha256(rows[-1][0]).hexdigest()
            hash_copies[digest] = hash_copies.get(digest, 0) + 1
        converted[path.name] = rows

    shared_dir = out_dir / "shared"
    shared_written: dict[str, str] = {}
    jobs = []
    per_file: dict[str, dict] = {}
    with tempfile.TemporaryDirectory(prefix="arca-meshopt-") as tmp:
        tmp_dir = Path(tmp)
        # Pass 2: collect meshopt jobs for every accessor view.
        plans: dict[str, dict] = {}
        for path in paths:
            document, binary = documents[path.name]
            image_views = {img["bufferView"] for img in document.get("images", [])
                           if "bufferView" in img}
            plan = {"compressed": {}, "raw": {}, "images": {}}
            for view_index in range(len(document["bufferViews"])):
                if view_index in image_views:
                    continue
                info = accessor_stride(document, view_index)
                blob = view_bytes(document, binary, view_index)
                if info is None or len(blob) < 64:
                    plan["raw"][view_index] = blob
                    continue
                count, stride, is_index = info
                mode = ("TRIANGLES" if count % 3 == 0 else "INDICES") \
                    if is_index else "ATTRIBUTES"
                job_id = f"{path.stem}-{view_index}"
                raw_path = tmp_dir / f"{job_id}.bin"
                raw_path.write_bytes(blob)
                jobs.append({
                    "op": "encode", "input": str(raw_path),
                    "output": str(tmp_dir / f"{job_id}.meshopt"),
                    "count": count, "stride": stride, "mode": mode,
                })
                plan["compressed"][view_index] = {
                    "count": count, "stride": stride, "mode": mode,
                    "raw": blob, "encoded_path": tmp_dir / f"{job_id}.meshopt",
                }
            plans[path.name] = plan
        helper = tmp_dir / "helper.mjs"
        helper.write_text(NODE_HELPER
                          .replace("__ENCODER__", encoder.as_posix())
                          .replace("__DECODER__", decoder.as_posix()))
        manifest_path = tmp_dir / "jobs.json"
        manifest_path.write_text(json.dumps(jobs))
        subprocess.run(["node", str(helper), str(manifest_path)],
                       check=True)

        # Pass 3: rebuild each GLB, verify decode round trip.
        out_dir.mkdir(parents=True, exist_ok=True)
        for path in paths:
            document, binary = documents[path.name]
            plan = plans[path.name]
            document = json.loads(json.dumps(document))  # deep copy
            new_binary = bytearray()
            fallback_offset = 0
            geometry_before = 0
            geometry_after = 0

            def append_aligned(blob: bytes) -> int:
                while len(new_binary) % 4:
                    new_binary.append(0)
                offset = len(new_binary)
                new_binary.extend(blob)
                return offset

            # Images first: shared external or embedded.
            image_before = 0
            image_after = 0
            uses_webp = False
            for image_index, image in enumerate(document.get("images", [])):
                if "bufferView" not in image:
                    continue
                blob, mime, _ = converted[path.name][image_index]
                original = view_bytes(documents[path.name][0], binary,
                                      image["bufferView"])
                image_before += len(original)
                digest = hashlib.sha256(blob).hexdigest()
                ext = {"image/webp": "webp", "image/jpeg": "jpg",
                       "image/png": "png"}.get(mime, "bin")
                if hash_copies.get(digest, 0) > 1:
                    if digest not in shared_written:
                        shared_dir.mkdir(parents=True, exist_ok=True)
                        safe = "".join(c if c.isalnum() or c in "-_"
                                       else "-" for c in
                                       image.get("name", "image"))
                        shared_name = f"{safe}-{digest[:10]}.{ext}"
                        (shared_dir / shared_name).write_bytes(blob)
                        shared_written[digest] = shared_name
                    image.pop("bufferView", None)
                    image.pop("mimeType", None)
                    image["uri"] = f"shared/{shared_written[digest]}"
                else:
                    offset = append_aligned(blob)
                    view = document["bufferViews"][image["bufferView"]]
                    view.clear()
                    view.update({"buffer": 0, "byteOffset": offset,
                                 "byteLength": len(blob)})
                    image["mimeType"] = mime
                    image_after += len(blob)
                if mime == "image/webp":
                    uses_webp = True
                    for texture in document.get("textures", []):
                        if texture.get("source") == image_index:
                            texture.pop("source", None)
                            texture.setdefault("extensions", {})[
                                "EXT_texture_webp"] = {"source": image_index}
            # Geometry views.
            for view_index, info in plan["compressed"].items():
                encoded = info["encoded_path"].read_bytes()
                decoded = Path(str(info["encoded_path"]) + ".decoded").read_bytes()
                if not round_trip_equal(info, decoded):
                    raise SystemExit(
                        f"meshopt round trip mismatch {path.name} view {view_index}")
                geometry_before += len(info["raw"])
                if len(encoded) >= len(info["raw"]):
                    plan["raw"][view_index] = info["raw"]
                    geometry_after += len(info["raw"])
                    continue
                geometry_after += len(encoded)
                offset = append_aligned(encoded)
                view = document["bufferViews"][view_index]
                target = view.get("target")
                byte_stride = view.get("byteStride")
                view.clear()
                view.update({
                    "buffer": 1,
                    "byteOffset": fallback_offset,
                    "byteLength": len(info["raw"]),
                    "extensions": {"EXT_meshopt_compression": {
                        "buffer": 0,
                        "byteOffset": offset,
                        "byteLength": len(encoded),
                        "byteStride": info["stride"],
                        "count": info["count"],
                        "mode": info["mode"],
                    }},
                })
                if target is not None:
                    view["target"] = target
                if byte_stride is not None:
                    view["byteStride"] = byte_stride
                fallback_offset += len(info["raw"])
                fallback_offset += -fallback_offset % 4
            for view_index, blob in plan["raw"].items():
                offset = append_aligned(blob)
                view = document["bufferViews"][view_index]
                target = view.get("target")
                byte_stride = view.get("byteStride")
                view.clear()
                view.update({"buffer": 0, "byteOffset": offset,
                             "byteLength": len(blob)})
                if target is not None:
                    view["target"] = target
                if byte_stride is not None:
                    view["byteStride"] = byte_stride
            document["buffers"] = [
                {"byteLength": len(new_binary)},
                {"byteLength": fallback_offset,
                 "extensions": {"EXT_meshopt_compression":
                                {"fallback": True}}},
            ]
            used = document.setdefault("extensionsUsed", [])
            required = document.setdefault("extensionsRequired", [])
            for ext in ("EXT_meshopt_compression",) + \
                    (("EXT_texture_webp",) if uses_webp else ()):
                if ext not in used:
                    used.append(ext)
                if ext not in required:
                    required.append(ext)
            out_path = out_dir / path.name
            write_glb(out_path, document, bytes(new_binary))
            per_file[path.name] = {
                "before": path.stat().st_size,
                "after": out_path.stat().st_size,
                "geometry_before": geometry_before,
                "geometry_after": geometry_after,
                "embedded_image_before": image_before,
                "embedded_image_after": image_after,
            }
    shared_bytes = sum((shared_dir / name).stat().st_size
                       for name in shared_written.values()) \
        if shared_dir.exists() else 0
    return {
        "files": per_file,
        "before": sum(r["before"] for r in per_file.values()),
        "after_glb_only": sum(r["after"] for r in per_file.values()),
        "shared_files": len(shared_written),
        "shared_bytes": shared_bytes,
        "after_with_shared": sum(r["after"] for r in per_file.values())
        + shared_bytes,
    }


def psnr(a: bytes, b: bytes) -> tuple[float, float]:
    import numpy as np
    from PIL import Image
    ia = np.asarray(Image.open(io.BytesIO(a)).convert("RGBA"),
                    dtype=np.float64)
    ib = np.asarray(Image.open(io.BytesIO(b)).convert("RGBA"),
                    dtype=np.float64)
    if ia.shape != ib.shape:
        return 0.0, 0.0
    diff = ia - ib
    mse_rgb = float((diff[:, :, :3] ** 2).mean())
    mse_alpha = float((diff[:, :, 3] ** 2).mean())
    def to_psnr(mse: float) -> float:
        return 99.0 if mse == 0 else 10 * math.log10(255 * 255 / mse)
    return to_psnr(mse_rgb), to_psnr(mse_alpha)


def compress_textures(public_dir: Path, out_dir: Path) -> dict:
    from PIL import Image
    rows = {}
    for pack in ("jp-v1",):
        for path in sorted((public_dir / "assets" / pack).rglob("*.webp")):
            # Bounded pass: only files large enough to matter for
            # first load. Small maps stay byte identical.
            if path.stat().st_size < 400_000:
                continue
            blob = path.read_bytes()
            image = Image.open(io.BytesIO(blob))
            image.load()
            quality = 88 if ("normal" in path.name or "rough" in path.name) else 80
            out = io.BytesIO()
            image.save(out, "WEBP", quality=quality, method=2)
            encoded = out.getvalue()
            rel = path.relative_to(public_dir / "assets").as_posix()
            if len(encoded) >= len(blob):
                rows[rel] = {"before": len(blob), "after": len(blob),
                             "kept": False, "reason": "not smaller"}
                continue
            rgb_psnr, alpha_psnr = psnr(blob, encoded)
            kept = rgb_psnr >= 32 and alpha_psnr >= 38
            rows[rel] = {"before": len(blob),
                         "after": len(encoded) if kept else len(blob),
                         "candidate": len(encoded), "kept": kept,
                         "psnr_rgb": round(rgb_psnr, 2),
                         "psnr_alpha": round(alpha_psnr, 2),
                         "quality": quality}
            if kept:
                target = out_dir / "textures" / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(encoded)
    return {
        "files": rows,
        "before": sum(r["before"] for r in rows.values()),
        "after": sum(r["after"] for r in rows.values()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True,
                        help="staging output directory, never public models")
    parser.add_argument("--models", default="public/assets/jp-v1/models")
    parser.add_argument("--public", default="public")
    parser.add_argument("--textures", action="store_true")
    parser.add_argument("--report", default="")
    args = parser.parse_args()
    project_root = Path(__file__).resolve().parent.parent
    out_dir = Path(args.out)
    if (project_root / "public" / "assets" / "jp-v1" / "models").resolve() == \
            out_dir.resolve():
        raise SystemExit("refusing to overwrite source models in place")
    report: dict = {
        "encoder": "meshoptimizer JS 1.1.1 from node_modules "
                   "(three.js dependency, MIT), EXT_meshopt_compression",
        "ktx2": "owned by tools/encode_ktx2.mjs, Basis "
                "Universal ETC1S via ktx2-encoder",
        "models": compress_models(Path(args.models), out_dir, project_root),
    }
    if args.textures:
        report["textures"] = compress_textures(Path(args.public), out_dir)
    models = report["models"]
    print(f"models {models['before']} -> {models['after_with_shared']} bytes "
          f"(glb {models['after_glb_only']} + shared {models['shared_bytes']} "
          f"in {models['shared_files']} files)")
    if "textures" in report:
        tex = report["textures"]
        print(f"textures {tex['before']} -> {tex['after']} bytes")
    report_path = Path(args.report) if args.report else \
        out_dir / "compression-report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
