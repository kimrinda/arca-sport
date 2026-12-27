#!/usr/bin/env node
// Encode the desktop-v3 buildings facade pack to KTX2 ETC1S and
// point the building GLBs at it through KHR_texture_basisu.
//
// Why: a 2048 facade color map is 21.3 MiB of RGBA GPU
// residency with mips. ETC1S transcodes to BC1 on desktop
// Windows and ETC2 elsewhere, about 2.8 MiB with mips, and
// the mip chain ships in the file so upload skips mip
// generation. The whole pack was 523 MiB of residency if
// every map landed; color and ORM in KTX2 plus WebP normals
// bring that to roughly a fifth. Normal maps stay WebP on
// purpose: ETC1S banding shows first in tangent space data,
// and the 2048 normals are resized by tools/texture_tier.py
// instead. UASTC was measured and rejected for this pack:
// plaster color was 4.4 MB against 0.60 MB WebP, which trades
// the residency win for a first load regression. ETC1S at
// quality 160 measured 0.68 MB for the same map.
//
// Encoder: ktx2-encoder (MIT, Basis Universal wasm). It is a
// build time tool only, nothing ships from it except the
// .ktx2 files. Install it as a dev dependency, or point
// KTX2_ENCODER_DIR at an existing install:
//   npm install --save-dev ktx2-encoder@0.6.0
// WebP decode uses python3 with Pillow, the same dependency
// the other texture tools already use. Each file encodes in
// a child process: the wasm encoder holds several hundred
// megabytes on a 2048 map and a fresh process per file keeps
// peak memory bounded and makes an interrupted run resumable.
// Existing .ktx2 files are skipped unless --force is passed.
//
// Vite emits the Basis transcoder from the three package
// when authoredAssets.ts dynamically imports KTX2Loader, so
// no transcoder copy ships in public. The script rewrites
// building GLB image URIs
// plus the pack manifest so bytes and hashes stay honest.
// Source WebP files are removed after a successful encode
// and GLB rewrite; --keep-webp keeps them for comparison,
// at the cost of shipping both copies in dist.
//
// Usage:
//   node tools/encode_ktx2.mjs [--quality 160] [--force]
//     [--keep-webp] [--dry-run] [--report out.json]

import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import {
  existsSync, readFileSync,
  readdirSync, rmSync, statSync, writeFileSync
} from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const packDir = join(root, "public/assets/desktop-v3/buildings");
const modelsDir = join(root, "public/assets/models");
const args = process.argv.slice(2);
const flag = (name) => args.includes(name);
const option = (name, fallback) => {
  const index = args.indexOf(name);
  return index >= 0 && args[index + 1] ? args[index + 1] : fallback;
};
const quality = Number(option("--quality", "160"));
const KTX2_MAGIC = Buffer.from([
  0xab, 0x4b, 0x54, 0x58, 0x20, 0x32, 0x30, 0xbb,
  0x0d, 0x0a, 0x1a, 0x0a
]);

function sha256(buffer) {
  return createHash("sha256").update(buffer).digest("hex");
}

function parseKtx2Header(buffer) {
  if (buffer.length < 80 || !buffer.subarray(0, 12).equals(KTX2_MAGIC)) {
    throw new Error("not a KTX2 file");
  }
  return {
    vkFormat: buffer.readUInt32LE(12),
    width: buffer.readUInt32LE(20),
    height: buffer.readUInt32LE(24),
    levels: buffer.readUInt32LE(40),
    supercompression: buffer.readUInt32LE(44)
  };
}

async function loadEncoder() {
  try {
    return await import("ktx2-encoder");
  } catch {
    const dir = process.env.KTX2_ENCODER_DIR;
    if (dir) {
      return import(pathToFileURL(join(dir, "dist/node/index.js")).href)
        .catch(() => import(pathToFileURL(join(dir, "index.js")).href));
    }
    throw new Error(
      "ktx2-encoder not found. Run: npm install --save-dev " +
      "ktx2-encoder@0.6.0, or set KTX2_ENCODER_DIR to an install."
    );
  }
}

// Child mode: encode one WebP file to KTX2 and exit. The
// parent spawns this per file for memory isolation.
async function encodeOne(webpPath, ktx2Path) {
  const { encodeToKTX2 } = await loadEncoder();
  const rawPath = join(
    tmpdir(), `arca-ktx2-${process.pid}-${Date.now()}.rgba`
  );
  const decode = spawnSync("python3", ["-c", `
import sys
from PIL import Image
image = Image.open(sys.argv[1]).convert("RGBA")
open(sys.argv[2], "wb").write(image.tobytes())
print(image.width, image.height)
`, webpPath, rawPath], { encoding: "utf8" });
  if (decode.status !== 0) {
    throw new Error(`Pillow decode failed for ${webpPath}: ${decode.stderr}`);
  }
  const [width, height] = decode.stdout.trim().split(/\s+/).map(Number);
  const raw = new Uint8Array(readFileSync(rawPath));
  rmSync(rawPath, { force: true });
  const srgb = /-color\.webp$/.test(webpPath);
  const started = Date.now();
  const out = await encodeToKTX2(raw, {
    isUASTC: false,
    generateMipmap: true,
    isKTX2File: true,
    needSupercompression: true,
    qualityLevel: quality,
    compressionLevel: 1,
    isPerceptual: srgb,
    isSetKTX2SRGBTransferFunc: srgb,
    imageDecoder: async () => ({ width, height, data: raw })
  });
  const header = parseKtx2Header(Buffer.from(out));
  if (header.width !== width || header.height !== height) {
    throw new Error(
      `KTX2 size mismatch for ${webpPath}: ${header.width}x${header.height}` +
      ` against source ${width}x${height}`
    );
  }
  writeFileSync(ktx2Path, out);
  console.log(JSON.stringify({
    file: ktx2Path.split("/").pop(),
    width, height,
    bytes: out.length,
    levels: header.levels,
    ms: Date.now() - started
  }));
}

function readGlb(path) {
  const data = readFileSync(path);
  if (data.subarray(0, 4).toString() !== "glTF") {
    throw new Error(`${path} is not a GLB`);
  }
  const jsonLength = data.readUInt32LE(12);
  const document = JSON.parse(data.subarray(20, 20 + jsonLength).toString());
  const offset = 20 + jsonLength;
  let binary = Buffer.alloc(0);
  if (offset + 8 <= data.length) {
    const binLength = data.readUInt32LE(offset);
    binary = data.subarray(offset + 8, offset + 8 + binLength);
  }
  return { document, binary };
}

function writeGlb(path, document, binary) {
  let json = Buffer.from(JSON.stringify(document));
  json = Buffer.concat([json, Buffer.alloc((4 - (json.length % 4)) % 4, 0x20)]);
  const bin = Buffer.concat([binary, Buffer.alloc((4 - (binary.length % 4)) % 4)]);
  const total = 12 + 8 + json.length + 8 + bin.length;
  const header = Buffer.alloc(12);
  header.write("glTF", 0);
  header.writeUInt32LE(2, 4);
  header.writeUInt32LE(total, 8);
  const jsonHeader = Buffer.alloc(8);
  jsonHeader.writeUInt32LE(json.length, 0);
  jsonHeader.write("JSON", 4);
  const binHeader = Buffer.alloc(8);
  binHeader.writeUInt32LE(bin.length, 0);
  binHeader.write("BIN\0", 4);
  writeFileSync(path, Buffer.concat([header, jsonHeader, json, binHeader, bin]));
}

// Point every building GLB image that referenced a converted
// facade WebP at the KTX2 file, with the basisu extension on
// each texture that uses it. Idempotent: already converted
// URIs are left alone, so a resumed run is safe.
function rewriteGlbs(converted) {
  const changed = [];
  for (const file of readdirSync(modelsDir).filter((f) => f.endsWith(".glb"))) {
    const path = join(modelsDir, file);
    const { document, binary } = readGlb(path);
    let touched = false;
    const convertedImages = new Set();
    (document.images ?? []).forEach((image, index) => {
      if (!image.uri) return;
      const name = image.uri.split("/").pop();
      if (image.uri.includes("desktop-v3/buildings/") && converted.has(name)) {
        image.uri = image.uri.replace(/\.webp$/, ".ktx2");
        image.mimeType = "image/ktx2";
        convertedImages.add(index);
        touched = true;
      } else if (
        image.uri.includes("desktop-v3/buildings/") &&
        image.uri.endsWith(".ktx2")
      ) {
        convertedImages.add(index);
      }
    });
    if (convertedImages.size === 0) continue;
    for (const texture of document.textures ?? []) {
      const source = texture.extensions?.EXT_texture_webp?.source ??
        texture.source;
      if (source === undefined || !convertedImages.has(source)) continue;
      texture.extensions = texture.extensions ?? {};
      if (!texture.extensions.KHR_texture_basisu) {
        texture.extensions.KHR_texture_basisu = { source };
        touched = true;
      }
      if (texture.extensions.EXT_texture_webp) {
        delete texture.extensions.EXT_texture_webp;
        touched = true;
      }
      // Keep texture.source as the fallback pointer at the
      // same image; the basisu extension wins in loaders
      // that support it, and authoredAssets always sets one.
      texture.source = source;
    }
    for (const listName of ["extensionsUsed", "extensionsRequired"]) {
      document[listName] = document[listName] ?? [];
      if (!document[listName].includes("KHR_texture_basisu")) {
        document[listName].push("KHR_texture_basisu");
        touched = true;
      }
    }
    if (touched && !flag("--dry-run")) {
      writeGlb(path, document, binary);
      changed.push(file);
    }
  }
  return changed;
}

function updateManifest(converted) {
  const manifestPath = join(packDir, "manifest.json");
  const manifest = JSON.parse(readFileSync(manifestPath, "utf8"));
  for (const entry of manifest.files) {
    const ktx2Name = entry.file.replace(/\.webp$/, ".ktx2");
    if (converted.has(entry.file) || existsSync(join(packDir, ktx2Name)) &&
        /-(color|orm)\.webp$/.test(entry.file)) {
      const data = readFileSync(join(packDir, ktx2Name));
      const header = parseKtx2Header(data);
      entry.file = ktx2Name;
      entry.bytes = data.length;
      entry.sha256 = sha256(data);
      entry.dimensions = [header.width, header.height];
      entry.format = "KTX2 ETC1S, mip chain in file";
      if (!entry.processing.includes("KTX2 ETC1S")) {
        entry.processing +=
          ` Re-encoded to KTX2 ETC1S quality ${quality} by ` +
          "tools/encode_ktx2.mjs, same pixels and provenance.";
      }
    } else if (existsSync(join(packDir, entry.file))) {
      const data = readFileSync(join(packDir, entry.file));
      entry.bytes = data.length;
      entry.sha256 = sha256(data);
    }
  }
  manifest.totalBytes = manifest.files.reduce(
    (sum, entry) => sum + entry.bytes, 0
  );
  manifest.ktx2 = {
    tool: "tools/encode_ktx2.mjs",
    encoder: "ktx2-encoder 0.6.0, Basis Universal ETC1S",
    qualityLevel: quality,
    scope: "color and ORM maps; normal maps stay WebP",
    transcoder: "emitted by Vite from the three package"
  };
  if (!flag("--dry-run")) {
    writeFileSync(manifestPath, JSON.stringify(manifest, null, 1) + "\n");
  }
  return manifest.totalBytes;
}

async function main() {
  if (args[0] === "--encode-one") {
    await encodeOne(args[1], args[2]);
    return;
  }
  const targets = readdirSync(packDir)
    .filter((file) => /-(color|orm)\.webp$/.test(file))
    .sort();
  const already = readdirSync(packDir)
    .filter((file) => /-(color|orm)\.ktx2$/.test(file))
    .map((file) => file.replace(/\.ktx2$/, ".webp"));
  const converted = new Set(already);
  const rows = [];
  for (const file of targets) {
    const webpPath = join(packDir, file);
    const ktx2Path = webpPath.replace(/\.webp$/, ".ktx2");
    const webpBytes = statSync(webpPath).size;
    if (existsSync(ktx2Path) && !flag("--force")) {
      rows.push({ file, webpBytes, ktx2Bytes: statSync(ktx2Path).size, skipped: true });
      converted.add(file);
      continue;
    }
    if (flag("--dry-run")) {
      rows.push({ file, webpBytes, ktx2Bytes: null, dryRun: true });
      converted.add(file);
      continue;
    }
    console.log(`encode ${file} (${webpBytes} bytes)`);
    const child = spawnSync(
      process.execPath,
      [fileURLToPath(import.meta.url), "--encode-one", webpPath, ktx2Path],
      {
        encoding: "utf8",
        env: { ...process.env },
        maxBuffer: 16 * 1024 * 1024
      }
    );
    if (child.status !== 0) {
      throw new Error(`encode failed for ${file}:\n${child.stderr || child.stdout}`);
    }
    const row = JSON.parse(child.stdout.trim().split("\n").pop());
    rows.push({ file, webpBytes, ktx2Bytes: row.bytes, ms: row.ms });
    converted.add(file);
  }
  const glbsChanged = rewriteGlbs(converted);
  const manifestTotal = flag("--dry-run") ? null : updateManifest(converted);
  if (!flag("--keep-webp") && !flag("--dry-run")) {
    for (const file of converted) {
      const webpPath = join(packDir, file);
      const ktx2Path = webpPath.replace(/\.webp$/, ".ktx2");
      if (existsSync(ktx2Path)) rmSync(webpPath, { force: true });
    }
  }
  const report = {
    quality,
    files: rows,
    webpBytes: rows.reduce((sum, row) => sum + row.webpBytes, 0),
    ktx2Bytes: rows.reduce((sum, row) => sum + (row.ktx2Bytes ?? 0), 0),
    glbsChanged,
    manifestTotalBytes: manifestTotal
  };
  console.log(JSON.stringify(report, null, 1));
  const reportPath = option("--report", "");
  if (reportPath) writeFileSync(reportPath, JSON.stringify(report, null, 1) + "\n");
}

main().catch((error) => {
  console.error(error.message);
  process.exit(1);
});
