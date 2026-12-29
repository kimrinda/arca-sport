#!/usr/bin/env node
// Encode the jp-v1 buildings facade pack to KTX2 ETC1S and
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
//   node tools/encode_ktx2.mjs --encode-files <image>...
//     [--quality 160] [--max-dim N] [--srgb|--linear]
//     [--remove-source] [--force] [--report out.json]
//     Generic ETC1S encode beside each source image. A result
//     that is not smaller than its source is deleted and
//     reported as skipped unless --force is passed, so a map
//     whose alpha slice makes KTX2 grow (facade-color, measured
//     138,300 WebP to 177,904 KTX2) stays WebP on transfer.
//   node tools/encode_ktx2.mjs --tier-facade [--dry-run]
//     [--report out.json]
//     Route A facade tier: building color 2048 to 1024 and ORM
//     1024 to 512. The shipped pack has no WebP color source
//     left, so each KTX2 is decoded to RGBA with the three.js
//     Basis transcoder, box downscaled one mip step, and
//     re-encoded at the same quality. Stripping mip level 0
//     from the container was measured and rejected: the Basis
//     supercompression global data still describes the dropped
//     level and startTranscoding fails on the stripped file.
//   node tools/encode_ktx2.mjs --encode-glb-textures <dir>
//     [--quality 160] [--report out.json]
//     Encode color and alpha images in a GLB shared texture
//     directory to KTX2, point every model GLB image URI at
//     the KTX2 file through KHR_texture_basisu, and remove
//     sources that KTX2 beat. Normal maps stay WebP.
//   node tools/encode_ktx2.mjs --validate <file.ktx2>...
//     Transcode level 0 to RGBA32 with the Basis transcoder
//     and report dimensions, levels and alpha per file.

import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import {
  existsSync, readFileSync,
  readdirSync, rmSync, statSync, writeFileSync
} from "node:fs";
import { tmpdir } from "node:os";
import { basename, dirname, join, resolve } from "node:path";
import vm from "node:vm";
import { fileURLToPath, pathToFileURL } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const packDir = join(root, "public/assets/jp-v1/buildings");
const modelsDir = join(root, "public/assets/jp-v1/models");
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

// sRGB by role name: color, alpha cutout, atlas, facade and
// sign maps are authored color. ORM, roughness and normal
// data stay linear. --srgb and --linear override per run.
function isSrgbName(name) {
  if (flag("--srgb")) return true;
  if (flag("--linear")) return false;
  return /-(color|alpha)\.(webp|png|jpe?g)$/.test(name) ||
    /(atlas|facade|sign|leaf|foliage|impostor|decal|burlap|curtain|weathering)/.test(name) &&
    !/-(normal|rough|orm)/.test(name);
}

async function encodeRaw(raw, width, height, srgb, ktx2Path, label) {
  const { encodeToKTX2 } = await loadEncoder();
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
      `KTX2 size mismatch for ${label}: ${header.width}x${header.height}` +
      ` against source ${width}x${height}`
    );
  }
  writeFileSync(ktx2Path, out);
  return {
    file: basename(ktx2Path),
    width, height, srgb,
    bytes: out.length,
    levels: header.levels,
    ms: Date.now() - started
  };
}

// Child mode: encode one image file to KTX2 and exit. The
// parent spawns this per file for memory isolation.
async function encodeOne(webpPath, ktx2Path) {
  const rawPath = join(
    tmpdir(), `arca-ktx2-${process.pid}-${Date.now()}.rgba`
  );
  const maxDim = Number(option("--max-dim", "0")) || 0;
  const decode = spawnSync("python3", ["-c", `
import sys
from PIL import Image
image = Image.open(sys.argv[1]).convert("RGBA")
max_dim = int(sys.argv[3])
if max_dim and max(image.size) > max_dim:
    scale = max_dim / max(image.size)
    image = image.resize(
        (max(1, round(image.width * scale)),
         max(1, round(image.height * scale))), Image.LANCZOS)
open(sys.argv[2], "wb").write(image.tobytes())
print(image.width, image.height)
`, webpPath, rawPath, String(maxDim)], { encoding: "utf8" });
  if (decode.status !== 0) {
    throw new Error(`Pillow decode failed for ${webpPath}: ${decode.stderr}`);
  }
  const [width, height] = decode.stdout.trim().split(/\s+/).map(Number);
  const raw = new Uint8Array(readFileSync(rawPath));
  rmSync(rawPath, { force: true });
  const row = await encodeRaw(
    raw, width, height, isSrgbName(basename(webpPath)), ktx2Path, webpPath);
  console.log(JSON.stringify(row));
}

// Basis transcoder from the three package, the same build the
// runtime KTX2Loader ships. Used to decode shipped KTX2 for
// the facade tier pass and to validate encodes by transcoding
// them back to RGBA32.
let basisModule = null;
async function loadBasis() {
  if (basisModule) return basisModule;
  const basisDir = join(
    root, "node_modules/three/examples/jsm/libs/basis");
  const js = readFileSync(join(basisDir, "basis_transcoder.js"), "utf8");
  const wasmBinary = readFileSync(join(basisDir, "basis_transcoder.wasm"));
  const sandbox = { module: { exports: {} }, exports: {}, console };
  sandbox.exports = sandbox.module.exports;
  vm.runInNewContext(js, sandbox);
  const BASIS = sandbox.module.exports;
  const mod = { wasmBinary };
  await BASIS(mod);
  mod.initializeBasis();
  basisModule = mod;
  return mod;
}

async function decodeKtx2Level0(path) {
  const mod = await loadBasis();
  const data = new Uint8Array(readFileSync(path));
  const file = new mod.KTX2File(data);
  try {
    if (!file.isValid() || !file.startTranscoding()) {
      throw new Error(`Basis transcoder rejected ${path}`);
    }
    const width = file.getWidth();
    const height = file.getHeight();
    const dst = new Uint8Array(width * height * 4);
    // Transcoder format 13 is RGBA32 in the KTX2Loader table.
    const ok = file.transcodeImage(dst, 0, 0, 0, 13, 0, -1, -1);
    if (!ok) throw new Error(`Basis transcode failed for ${path}`);
    return {
      width, height, levels: file.getLevels(),
      hasAlpha: Boolean(file.getHasAlpha()), rgba: dst
    };
  } finally {
    file.close();
    file.delete();
  }
}

function boxDownscale2x(rgba, width, height) {
  const outWidth = Math.max(1, width >> 1);
  const outHeight = Math.max(1, height >> 1);
  const out = new Uint8Array(outWidth * outHeight * 4);
  for (let y = 0; y < outHeight; y++) {
    for (let x = 0; x < outWidth; x++) {
      const dst = (y * outWidth + x) * 4;
      for (let c = 0; c < 4; c++) {
        let sum = 0;
        for (let dy = 0; dy < 2; dy++) {
          for (let dx = 0; dx < 2; dx++) {
            const sx = Math.min(width - 1, x * 2 + dx);
            const sy = Math.min(height - 1, y * 2 + dy);
            sum += rgba[(sy * width + sx) * 4 + c];
          }
        }
        out[dst + c] = Math.round(sum / 4);
      }
    }
  }
  return { rgba: out, width: outWidth, height: outHeight };
}

function psnrRgba(a, b) {
  let mse = 0;
  for (let i = 0; i < a.length; i++) {
    const diff = a[i] - b[i];
    mse += diff * diff;
  }
  mse /= a.length;
  return mse === 0 ? 99 : 10 * Math.log10(255 * 255 / mse);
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
      if (image.uri.includes("buildings/") && converted.has(name)) {
        image.uri = image.uri.replace(/\.webp$/, ".ktx2");
        image.mimeType = "image/ktx2";
        convertedImages.add(index);
        touched = true;
      } else if (
        image.uri.includes("buildings/") &&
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

function writeReport(report) {
  console.log(JSON.stringify(report, null, 1));
  const reportPath = option("--report", "");
  if (reportPath) writeFileSync(reportPath, JSON.stringify(report, null, 1) + "\n");
}

// Generic encode beside each source image, one child process
// per file. Results that grow transfer are removed and
// reported unless --force, because residency alone does not
// pay for a bigger first load on the critical set.
async function encodeFiles(files) {
  const rows = [];
  for (const file of files) {
    const sourcePath = resolve(file);
    const ktx2Path = sourcePath.replace(/\.(webp|png|jpe?g)$/i, ".ktx2");
    const sourceBytes = statSync(sourcePath).size;
    if (existsSync(ktx2Path) && !flag("--force")) {
      rows.push({
        file, sourceBytes,
        ktx2Bytes: statSync(ktx2Path).size, skipped: "ktx2 exists"
      });
      continue;
    }
    const childArgs = [
      fileURLToPath(import.meta.url), "--encode-one", sourcePath, ktx2Path,
      "--quality", String(quality)
    ];
    if (option("--max-dim", "")) childArgs.push("--max-dim", option("--max-dim", ""));
    if (flag("--srgb")) childArgs.push("--srgb");
    if (flag("--linear")) childArgs.push("--linear");
    const child = spawnSync(process.execPath, childArgs, {
      encoding: "utf8",
      env: { ...process.env },
      maxBuffer: 16 * 1024 * 1024
    });
    if (child.status !== 0) {
      throw new Error(`encode failed for ${file}:\n${child.stderr || child.stdout}`);
    }
    const row = JSON.parse(child.stdout.trim().split("\n").pop());
    const kept = row.bytes < sourceBytes || flag("--force");
    if (!kept) rmSync(ktx2Path, { force: true });
    if (kept && flag("--remove-source")) rmSync(sourcePath, { force: true });
    rows.push({
      file, sourceBytes, ktx2Bytes: row.bytes,
      width: row.width, height: row.height, srgb: row.srgb,
      kept, skipped: kept ? undefined : "ktx2 not smaller"
    });
    console.log(
      `${file}: ${sourceBytes} -> ${row.bytes}` +
      (kept ? "" : " (skipped, not smaller)"));
  }
  writeReport({
    quality,
    files: rows,
    sourceBytes: rows.reduce((sum, row) => sum + row.sourceBytes, 0),
    keptBytes: rows.reduce(
      (sum, row) => sum + (row.kept ? row.ktx2Bytes : row.sourceBytes), 0)
  });
}

// Route A facade tier. Color maps above 1024 and ORM maps
// above 512 decode, box downscale one mip step and
// re-encode. The manifest records the new tier so bytes,
// hashes and dimensions stay honest for the licence ledger.
async function tierFacade() {
  const manifestPath = join(packDir, "manifest.json");
  const manifest = JSON.parse(readFileSync(manifestPath, "utf8"));
  const rows = [];
  for (const entry of manifest.files) {
    const cap = /-color\.ktx2$/.test(entry.file) ? 1024
      : /-orm\.ktx2$/.test(entry.file) ? 512 : 0;
    if (!cap) continue;
    const path = join(packDir, entry.file);
    const header = parseKtx2Header(readFileSync(path));
    if (Math.max(header.width, header.height) <= cap) {
      rows.push({
        file: entry.file, skipped: "already at tier",
        width: header.width, height: header.height,
        bytes: statSync(path).size
      });
      continue;
    }
    const beforeBytes = statSync(path).size;
    const decoded = await decodeKtx2Level0(path);
    const down = boxDownscale2x(decoded.rgba, decoded.width, decoded.height);
    if (flag("--dry-run")) {
      rows.push({
        file: entry.file, dryRun: true, beforeBytes,
        widthBefore: decoded.width, heightBefore: decoded.height,
        widthAfter: down.width, heightAfter: down.height
      });
      continue;
    }
    const tmpPath = `${path}.tier-tmp`;
    const srgb = /-color\.ktx2$/.test(entry.file);
    const row = await encodeRaw(
      down.rgba, down.width, down.height, srgb, tmpPath, entry.file);
    const check = await decodeKtx2Level0(tmpPath);
    const psnr = psnrRgba(down.rgba, check.rgba);
    if (check.width !== down.width || check.height !== down.height) {
      rmSync(tmpPath, { force: true });
      throw new Error(`tier validation size mismatch for ${entry.file}`);
    }
    const data = readFileSync(tmpPath);
    writeFileSync(path, data);
    rmSync(tmpPath, { force: true });
    entry.bytes = data.length;
    entry.sha256 = sha256(data);
    entry.dimensions = [down.width, down.height];
    if (!entry.processing.includes("Route A tier")) {
      entry.processing +=
        ` Route A tier ${decoded.width} to ${down.width}: decoded with` +
        " the Basis transcoder, box downscaled, re-encoded ETC1S" +
        ` quality ${quality} by tools/encode_ktx2.mjs --tier-facade.`;
    }
    rows.push({
      file: entry.file, beforeBytes, afterBytes: data.length,
      widthBefore: decoded.width, heightBefore: decoded.height,
      widthAfter: down.width, heightAfter: down.height,
      psnrVsDownscaledDecode: Math.round(psnr * 10) / 10, ms: row.ms
    });
    console.log(
      `${entry.file}: ${decoded.width} ${beforeBytes} -> ` +
      `${down.width} ${data.length} psnr ${psnr.toFixed(1)}`);
  }
  if (!flag("--dry-run")) {
    manifest.totalBytes = manifest.files.reduce(
      (sum, entry) => sum + entry.bytes, 0);
    manifest.ktx2 = {
      ...(manifest.ktx2 ?? {}),
      tool: "tools/encode_ktx2.mjs",
      encoder: "ktx2-encoder 0.6.0, Basis Universal ETC1S",
      qualityLevel: quality,
      scope: "color capped 1024 and ORM capped 512 by --tier-facade; " +
        "normal maps stay WebP, capped 512 by tools/texture_tier.py",
      transcoder: "emitted by Vite from the three package"
    };
    writeFileSync(manifestPath, JSON.stringify(manifest, null, 1) + "\n");
  }
  writeReport({
    quality,
    dryRun: flag("--dry-run"),
    files: rows,
    beforeBytes: rows.reduce((sum, row) => sum + (row.beforeBytes ?? row.bytes ?? 0), 0),
    afterBytes: rows.reduce(
      (sum, row) => sum + (row.afterBytes ?? row.beforeBytes ?? row.bytes ?? 0), 0)
  });
}

// Shared GLB texture conversion. External images under
// models/shared are referenced by relative URI from many
// GLBs; converting the file and rewriting every URI keeps
// one compressed copy instead of one WebP per variant.
async function encodeGlbTextures(dir) {
  const textureDir = resolve(dir);
  const candidates = readdirSync(textureDir)
    .filter((file) => /\.(webp|png|jpe?g)$/i.test(file))
    .filter((file) => !/normal/i.test(file) && !/N-[0-9a-f]+\.webp$/i.test(file))
    .filter((file) => statSync(join(textureDir, file)).size >= 20000)
    .sort();
  const rows = [];
  const converted = new Map();
  for (const file of candidates) {
    const sourcePath = join(textureDir, file);
    const ktx2Name = file.replace(/\.(webp|png|jpe?g)$/i, ".ktx2");
    const ktx2Path = join(textureDir, ktx2Name);
    const sourceBytes = statSync(sourcePath).size;
    if (!existsSync(ktx2Path) || flag("--force")) {
      const child = spawnSync(process.execPath, [
        fileURLToPath(import.meta.url), "--encode-one",
        sourcePath, ktx2Path, "--quality", String(quality)
      ], {
        encoding: "utf8",
        env: { ...process.env },
        maxBuffer: 16 * 1024 * 1024
      });
      if (child.status !== 0) {
        throw new Error(`encode failed for ${file}:\n${child.stderr || child.stdout}`);
      }
    }
    const ktx2Bytes = statSync(ktx2Path).size;
    const kept = ktx2Bytes < sourceBytes || flag("--force");
    if (kept) {
      converted.set(file, ktx2Name);
    } else {
      rmSync(ktx2Path, { force: true });
    }
    rows.push({ file, sourceBytes, ktx2Bytes, kept });
    console.log(`${file}: ${sourceBytes} -> ${ktx2Bytes}` +
      (kept ? "" : " (skipped, not smaller)"));
  }
  const glbsChanged = [];
  for (const file of readdirSync(modelsDir).filter((f) => f.endsWith(".glb"))) {
    const path = join(modelsDir, file);
    const { document, binary } = readGlb(path);
    let touched = false;
    const convertedImages = new Set();
    (document.images ?? []).forEach((image, index) => {
      if (!image.uri) return;
      const name = image.uri.split("/").pop();
      if (converted.has(name)) {
        image.uri = image.uri.replace(name, converted.get(name));
        image.mimeType = "image/ktx2";
        convertedImages.add(index);
        touched = true;
      } else if (image.uri.endsWith(".ktx2")) {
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
      texture.source = source;
    }
    for (const listName of ["extensionsUsed", "extensionsRequired"]) {
      document[listName] = document[listName] ?? [];
      if (!document[listName].includes("KHR_texture_basisu")) {
        document[listName].push("KHR_texture_basisu");
        touched = true;
      }
    }
    if (touched) {
      writeGlb(path, document, binary);
      glbsChanged.push(file);
    }
  }
  for (const file of converted.keys()) {
    rmSync(join(textureDir, file), { force: true });
  }
  writeReport({
    quality,
    files: rows,
    sourceBytes: rows.reduce((sum, row) => sum + row.sourceBytes, 0),
    keptBytes: rows.reduce(
      (sum, row) => sum + (row.kept ? row.ktx2Bytes : row.sourceBytes), 0),
    glbsChanged
  });
}

async function validateFiles(files) {
  const rows = [];
  for (const file of files) {
    const decoded = await decodeKtx2Level0(resolve(file));
    let alphaMin = 255;
    let alphaMax = 0;
    for (let i = 3; i < decoded.rgba.length; i += 4) {
      if (decoded.rgba[i] < alphaMin) alphaMin = decoded.rgba[i];
      if (decoded.rgba[i] > alphaMax) alphaMax = decoded.rgba[i];
    }
    rows.push({
      file, bytes: statSync(resolve(file)).size,
      width: decoded.width, height: decoded.height,
      levels: decoded.levels, hasAlpha: decoded.hasAlpha,
      alphaMin, alphaMax, transcode: "rgba32 ok"
    });
  }
  writeReport({ files: rows });
}

async function main() {
  if (args[0] === "--encode-one") {
    await encodeOne(args[1], args[2]);
    return;
  }
  if (args[0] === "--encode-files") {
    await encodeFiles(args.slice(1).filter((arg) =>
      /\.(webp|png|jpe?g)$/i.test(arg)));
    return;
  }
  if (flag("--tier-facade")) {
    await tierFacade();
    return;
  }
  if (args[0] === "--encode-glb-textures") {
    await encodeGlbTextures(args[1]);
    return;
  }
  if (args[0] === "--validate") {
    await validateFiles(args.slice(1).filter((arg) => !arg.startsWith("--")));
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
