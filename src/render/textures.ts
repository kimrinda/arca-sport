import * as THREE from "three";
import { HDRLoader } from "three/addons/loaders/HDRLoader.js";
import { queueStartupTextureUploads } from "./startupScheduler.js";

// Original procedural canvas textures for Karang Selatan. Every surface set
// carries a color map, a roughness map and a normal map derived from a
// painted height field, so asphalt aggregate, basalt columns, roof tiles and
// gravel stones catch the late afternoon sun instead of reading as flat fill.

export interface SurfaceSet {
  map: THREE.Texture;
  roughnessMap: THREE.Texture;
  normalMap: THREE.Texture;
}

export interface AtlasRect {
  u0: number;
  v0: number;
  u1: number;
  v1: number;
}

export interface WorldTextures {
  asphalt: SurfaceSet;
  concrete: SurfaceSet;
  gravel: SurfaceSet;
  dirt: SurfaceSet;
  ground: SurfaceSet;
  rock: SurfaceSet;
  basalt: SurfaceSet;
  atlas: THREE.CanvasTexture;
  cells: Record<string, AtlasRect>;
  patch: THREE.CanvasTexture;
  crack: THREE.CanvasTexture;
  all: THREE.Texture[];
}

function mulberry(seed: number): () => number {
  let value = seed >>> 0;
  return () => {
    value += 0x6d2b79f5;
    let t = value;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

interface Painter {
  c: CanvasRenderingContext2D;
  h: CanvasRenderingContext2D;
  r: CanvasRenderingContext2D;
  size: number;
  rng: () => number;
}

function makeCanvas(width: number, height: number): [HTMLCanvasElement, CanvasRenderingContext2D] {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d") as CanvasRenderingContext2D;
  return [canvas, ctx];
}

// Staging diagnostics: nomip=1 and aniso=N let software-rendered
// screenshot runs skip mipmap generation and anisotropic sampling,
// which dominate first-frame cost on a CPU rasterizer. Normal play
// never sets these, so shipped sampling stays quality driven.
const stagingParams = typeof location !== "undefined"
  ? new URLSearchParams(location.search) : null;

// Single source for the late afternoon sun direction. world.ts builds its
// directional light, sky shader and sea specular from this vector, and the
// environment canvas below paints its sun blob at the equirect UV of the
// same vector, so IBL highlights and cast shadows agree on azimuth.
export const ENV_SUN_DIRECTION: readonly [number, number, number] = [-0.58, 0.47, 0.37];

export function applyTextureSampling(texture: THREE.Texture, anisotropy: number): void {
  const noMip = stagingParams?.get("nomip") === "1";
  const override = Number(stagingParams?.get("aniso"));
  texture.generateMipmaps = !noMip;
  texture.minFilter = noMip ? THREE.LinearFilter : THREE.LinearMipmapLinearFilter;
  texture.magFilter = THREE.LinearFilter;
  texture.anisotropy = Number.isFinite(override) && override > 0 ? override : anisotropy;
}

// KTX2 critical and deferred color maps. ETC1S keeps color
// and alpha maps compressed in VRAM (a 1024 alpha card drops
// from 5.3 MiB RGBA with mips to under 0.7 MiB in BC1 or ETC2
// form) and ships its mip chain in the file, so upload skips
// mip generation. Normal maps stay WebP: ETC1S banding shows
// first in tangent space data, so normals take the 512 tier
// in tools/texture_tier.py instead. The loader chunk and
// Basis transcoder load lazily on first KTX2 task, the same
// split authoredAssets uses for building GLBs, so the menu
// shell never parses them. Main registers the renderer once
// beside setAuthoredStartupRenderer; without it KTX2 tasks
// fall back to their canvas surfaces instead of blanking.
let textureStartupRenderer: THREE.WebGLRenderer | null = null;
let ktx2LoaderPromise: Promise<{
  loadAsync: (url: string) => Promise<THREE.CompressedTexture>;
} | null> | null = null;
const ktx2Cache = new Map<string, Promise<THREE.CompressedTexture | null>>();

export function setTextureStartupRenderer(
  renderer: THREE.WebGLRenderer | null
): void {
  textureStartupRenderer = renderer;
}

function loadKtx2(url: string): Promise<THREE.CompressedTexture | null> {
  let cached = ktx2Cache.get(url);
  if (cached) return cached;
  cached = (async () => {
    if (!textureStartupRenderer) return null;
    if (!ktx2LoaderPromise) {
      ktx2LoaderPromise = import("three/addons/loaders/KTX2Loader.js")
        .then(({ KTX2Loader }) => {
          const loader = new KTX2Loader();
          loader.setWorkerLimit(2);
          loader.detectSupport(textureStartupRenderer as THREE.WebGLRenderer);
          if (typeof document !== "undefined") {
            document.body.dataset.arcaTextureKtx2 = "1";
          }
          return loader;
        })
        .catch(() => null);
    }
    const loader = await ktx2LoaderPromise;
    if (!loader) return null;
    try {
      return await loader.loadAsync(url);
    } catch {
      return null;
    }
  })();
  ktx2Cache.set(url, cached);
  return cached;
}

// Swap a canvas fallback texture object into a compressed
// texture in place. Materials across world.ts already hold
// the fallback object, so identity must survive the swap:
// mipmaps, format and the compressed flag move onto it and
// the canvas GPU copy is disposed first. Roles sharing one
// KTX2 file share the decoded mipmaps array; each texture
// object still uploads its own compressed copy, which at
// BC1 rates stays far below the single RGBA copy it replaces.
function applyCompressedTexture(
  target: THREE.Texture,
  compressed: THREE.CompressedTexture,
  options: { srgb: boolean; repeat: boolean; anisotropy: number }
): void {
  target.dispose();
  const mutable = target as THREE.Texture & {
    isCompressedTexture?: boolean;
    mipmaps: THREE.CompressedTexture["mipmaps"];
  };
  mutable.isCompressedTexture = true;
  mutable.mipmaps = compressed.mipmaps;
  target.format = compressed.format;
  target.type = compressed.type;
  target.image = compressed.image;
  target.premultiplyAlpha = compressed.premultiplyAlpha;
  target.wrapS = options.repeat
    ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
  target.wrapT = options.repeat
    ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
  target.colorSpace = options.srgb
    ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  applyTextureSampling(target, options.anisotropy);
  // Mips ship in the KTX2 file; generating them again would
  // need an uncompressed source that no longer exists.
  target.generateMipmaps = false;
  target.minFilter = compressed.mipmaps.length > 1
    ? THREE.LinearMipmapLinearFilter : THREE.LinearFilter;
  target.needsUpdate = true;
}


export async function loadCompressedTextureInto(
  target: THREE.Texture,
  url: string,
  options: { srgb: boolean; repeat: boolean; anisotropy: number }
): Promise<boolean> {
  const compressed = await loadKtx2(url);
  if (!compressed) return false;
  applyCompressedTexture(target, compressed, options);
  return true;
}

export function compressedTexturePlaceholder(
  srgb: boolean,
  repeat: boolean,
  anisotropy: number
): THREE.Texture {
  const canvas = typeof document !== "undefined"
    ? document.createElement("canvas") : null;
  if (canvas) { canvas.width = 4; canvas.height = 4; }
  const texture = new THREE.Texture(canvas as HTMLCanvasElement);
  texture.wrapS = repeat ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
  texture.wrapT = repeat ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
  texture.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  applyTextureSampling(texture, anisotropy);
  texture.needsUpdate = true;
  return texture;
}

function toTexture(canvas: HTMLCanvasElement, srgb: boolean, anisotropy: number): THREE.CanvasTexture {
  const texture = new THREE.CanvasTexture(canvas);
  texture.wrapS = THREE.RepeatWrapping;
  texture.wrapT = THREE.RepeatWrapping;
  applyTextureSampling(texture, anisotropy);
  if (srgb) texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}

function normalFromHeight(height: HTMLCanvasElement, strength: number): HTMLCanvasElement {
  const size = height.width;
  const src = (height.getContext("2d") as CanvasRenderingContext2D).getImageData(0, 0, size, size).data;
  const [canvas, ctx] = makeCanvas(size, size);
  const out = ctx.createImageData(size, size);
  const at = (x: number, y: number): number => {
    const wx = ((x % size) + size) % size;
    const wy = ((y % size) + size) % size;
    return src[(wy * size + wx) * 4] / 255;
  };
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const dx = (at(x + 1, y) - at(x - 1, y)) * strength;
      const dy = (at(x, y + 1) - at(x, y - 1)) * strength;
      const inv = 1 / Math.hypot(dx, dy, 1);
      const i = (y * size + x) * 4;
      out.data[i] = (-dx * inv * 0.5 + 0.5) * 255;
      out.data[i + 1] = (dy * inv * 0.5 + 0.5) * 255;
      out.data[i + 2] = inv * 255;
      out.data[i + 3] = 255;
    }
  }
  ctx.putImageData(out, 0, 0);
  return canvas;
}

function surfaceSet(
  size: number,
  seed: number,
  anisotropy: number,
  normalStrength: number,
  paint: (p: Painter) => void
): SurfaceSet {
  const [colorCanvas, c] = makeCanvas(size, size);
  const [heightCanvas, h] = makeCanvas(size, size);
  const [roughCanvas, r] = makeCanvas(size, size);
  h.fillStyle = "#808080";
  h.fillRect(0, 0, size, size);
  r.fillStyle = "#e8e8e8";
  r.fillRect(0, 0, size, size);
  paint({ c, h, r, size, rng: mulberry(seed) });
  return {
    map: toTexture(colorCanvas, true, anisotropy),
    roughnessMap: toTexture(roughCanvas, false, anisotropy),
    normalMap: toTexture(normalFromHeight(heightCanvas, normalStrength), false, anisotropy)
  };
}

function speckle(p: Painter, count: number, colors: string[], minR: number, maxR: number, region?: [number, number, number, number]): void {
  // Counts were authored for 512 px fallbacks. Photographic desktop
  // textures replace these within seconds, so scale the work down with
  // the fallback size instead of painting detail nobody will see.
  count = Math.max(24, Math.round(count * (p.size / 512) ** 2));
  const [rx, ry, rw, rh] = region ?? [0, 0, p.size, p.size];
  for (let i = 0; i < count; i++) {
    const x = rx + p.rng() * rw;
    const y = ry + p.rng() * rh;
    const rad = minR + p.rng() * (maxR - minR);
    p.c.fillStyle = colors[Math.floor(p.rng() * colors.length)];
    p.c.beginPath();
    p.c.ellipse(x, y, rad, rad * (0.55 + p.rng() * 0.6), p.rng() * Math.PI, 0, Math.PI * 2);
    p.c.fill();
    const hv = 96 + Math.floor(p.rng() * 110);
    p.h.fillStyle = `rgb(${hv},${hv},${hv})`;
    p.h.beginPath();
    p.h.ellipse(x, y, rad, rad * 0.7, 0, 0, Math.PI * 2);
    p.h.fill();
  }
}

function blotches(p: Painter, count: number, color: string, minR: number, maxR: number): void {
  count = Math.max(4, Math.round(count * (p.size / 512)));
  for (let i = 0; i < count; i++) {
    const x = p.rng() * p.size;
    const y = p.rng() * p.size;
    const rad = minR + p.rng() * (maxR - minR);
    const grad = p.c.createRadialGradient(x, y, 0, x, y, rad);
    grad.addColorStop(0, color);
    grad.addColorStop(1, "rgba(0,0,0,0)");
    p.c.fillStyle = grad;
    p.c.beginPath();
    p.c.arc(x, y, rad, 0, Math.PI * 2);
    p.c.fill();
  }
}

function buildAsphalt(anisotropy: number): SurfaceSet {
  return surfaceSet(256, 1101, anisotropy, 1.6, (p) => {
    p.c.fillStyle = "#30343a";
    p.c.fillRect(0, 0, p.size, p.size);
    blotches(p, 22, "rgba(20,21,24,0.18)", 40, 130);
    blotches(p, 16, "rgba(96,94,86,0.10)", 30, 90);
    speckle(p, 9000, ["#3d4249", "#2a2e34", "#464b52", "#4a4740", "#23262b"], 0.4, 1.1);
    // Tar seams wandering along the direction of travel.
    p.c.strokeStyle = "rgba(18,19,20,0.38)";
    p.h.strokeStyle = "rgba(40,40,40,0.8)";
    for (let i = 0; i < 7; i++) {
      let x = p.size * (0.18 + p.rng() * 0.64);
      p.c.lineWidth = 2 + p.rng() * 2.5;
      p.h.lineWidth = p.c.lineWidth;
      p.c.beginPath();
      p.h.beginPath();
      p.c.moveTo(x, -8);
      p.h.moveTo(x, -8);
      for (let y = 0; y <= p.size + 8; y += 42) {
        x += (p.rng() - 0.5) * 26;
        p.c.lineTo(x, y);
        p.h.lineTo(x, y);
      }
      p.c.stroke();
      p.h.stroke();
    }
  });
}

function buildConcrete(anisotropy: number): SurfaceSet {
  return surfaceSet(256, 2202, anisotropy, 1.2, (p) => {
    p.c.fillStyle = "#97917f";
    p.c.fillRect(0, 0, p.size, p.size);
    blotches(p, 22, "rgba(120,114,96,0.30)", 40, 120);
    blotches(p, 14, "rgba(70,72,66,0.22)", 26, 80);
    speckle(p, 7000, ["#a8a28e", "#86816e", "#b5ae98", "#74705f"], 0.7, 2.2);
    // Expansion joints across the deck, two per tile, plus a center seam.
    for (const y of [0, p.size / 2]) {
      p.c.fillStyle = "rgba(52,52,48,0.85)";
      p.c.fillRect(0, y - 2, p.size, 4);
      p.h.fillStyle = "#2a2a2a";
      p.h.fillRect(0, y - 2, p.size, 4);
      p.c.fillStyle = "rgba(210,204,186,0.5)";
      p.c.fillRect(0, y + 2, p.size, 2);
    }
    p.c.fillStyle = "rgba(70,70,64,0.5)";
    p.c.fillRect(p.size * 0.25, 0, 2, p.size);
    p.c.fillRect(p.size * 0.75, 0, 2, p.size);
  });
}

function buildGravel(anisotropy: number): SurfaceSet {
  return surfaceSet(256, 3303, anisotropy, 1.05, (p) => {
    p.c.fillStyle = "#6b6050";
    p.c.fillRect(0, 0, p.size, p.size);
    blotches(p, 22, "rgba(82,72,58,0.34)", 40, 120);
    blotches(p, 14, "rgba(122,110,90,0.20)", 30, 90);
    // Fine aggregate everywhere first, gray brown and muted. At road
    // tile scale these radii land at 1 to 3 cm stones.
    speckle(p, 15000, ["#7a6e5c", "#584e40", "#8a7c66", "#4c4438", "#6d6252", "#5f5c54"], 0.4, 1.15);
    speckle(p, 2600, ["#94876e", "#40382e"], 0.8, 1.7);
    // Compacted tire lines at the wheel bands: smoother, darker and
    // flatter in the height field than the loose surface around them.
    for (const cx of [0.385, 0.615]) {
      const grad = p.c.createLinearGradient(p.size * (cx - 0.075), 0, p.size * (cx + 0.075), 0);
      grad.addColorStop(0, "rgba(52,46,38,0)");
      grad.addColorStop(0.5, "rgba(54,48,40,0.34)");
      grad.addColorStop(1, "rgba(52,46,38,0)");
      p.c.fillStyle = grad;
      p.c.fillRect(p.size * (cx - 0.075), 0, p.size * 0.15, p.size);
      const hg = p.h.createLinearGradient(p.size * (cx - 0.07), 0, p.size * (cx + 0.07), 0);
      hg.addColorStop(0, "rgba(70,70,70,0)");
      hg.addColorStop(0.5, "rgba(70,70,70,0.65)");
      hg.addColorStop(1, "rgba(70,70,70,0)");
      p.h.fillStyle = hg;
      p.h.fillRect(p.size * (cx - 0.07), 0, p.size * 0.14, p.size);
      // Polished compacted lines are a touch smoother to light.
      p.r.fillStyle = "rgba(150,150,150,0.35)";
      p.r.fillRect(p.size * (cx - 0.045), 0, p.size * 0.09, p.size);
    }
    // Loose crown between the tire lines stays paler and rougher.
    const crown = p.c.createLinearGradient(p.size * 0.44, 0, p.size * 0.56, 0);
    crown.addColorStop(0, "rgba(146,130,104,0)");
    crown.addColorStop(0.5, "rgba(140,126,102,0.15)");
    crown.addColorStop(1, "rgba(146,130,104,0)");
    p.c.fillStyle = crown;
    p.c.fillRect(p.size * 0.44, 0, p.size * 0.12, p.size);
    speckle(p, 1600, ["#9a8a6e", "#6a5e4c"], 0.5, 1.3, [p.size * 0.45, 0, p.size * 0.10, p.size]);
    // Edges blend into dirt and grass instead of ending at a ruled line.
    for (const region of [[0, 0, p.size * 0.13, p.size], [p.size * 0.87, 0, p.size * 0.13, p.size]] as const) {
      speckle(p, 1500, ["#5d6e42", "#6d7f4c", "#4c5c38", "#77664e"], 0.5, 1.6, [...region]);
    }
    // A few pale marker stones worn into the edge, small and sparse.
    speckle(p, 260, ["#b8ae96", "#9c927c"], 0.7, 1.5, [p.size * 0.115, 0, p.size * 0.03, p.size]);
    speckle(p, 260, ["#b8ae96", "#9c927c"], 0.7, 1.5, [p.size * 0.855, 0, p.size * 0.03, p.size]);
  });
}

function buildDirt(anisotropy: number): SurfaceSet {
  return surfaceSet(256, 4404, anisotropy, 2.2, (p) => {
    p.c.fillStyle = "#6d563e";
    p.c.fillRect(0, 0, p.size, p.size);
    blotches(p, 24, "rgba(94,68,44,0.4)", 40, 130);
    blotches(p, 12, "rgba(140,110,76,0.3)", 30, 90);
    // Ruts: dark damp troughs, lighter ridge between and outside.
    for (const cx of [0.385, 0.615]) {
      const grad = p.c.createLinearGradient(p.size * (cx - 0.07), 0, p.size * (cx + 0.07), 0);
      grad.addColorStop(0, "rgba(0,0,0,0)");
      grad.addColorStop(0.5, "rgba(52,38,26,0.65)");
      grad.addColorStop(1, "rgba(0,0,0,0)");
      p.c.fillStyle = grad;
      p.c.fillRect(p.size * (cx - 0.07), 0, p.size * 0.14, p.size);
      const hg = p.h.createLinearGradient(p.size * (cx - 0.07), 0, p.size * (cx + 0.07), 0);
      hg.addColorStop(0, "rgba(128,128,128,0)");
      hg.addColorStop(0.5, "rgba(40,40,40,0.9)");
      hg.addColorStop(1, "rgba(128,128,128,0)");
      p.h.fillStyle = hg;
      p.h.fillRect(p.size * (cx - 0.07), 0, p.size * 0.14, p.size);
      // Damp sheen inside the ruts: darker roughness reads as wet clay.
      p.r.fillStyle = "rgba(60,60,60,0.5)";
      p.r.fillRect(p.size * (cx - 0.035), 0, p.size * 0.07, p.size);
    }
    speckle(p, 7000, ["#7d6448", "#5c4630", "#8f7454", "#4c3a28", "#6a5a44"], 0.5, 1.9);
    // Grass flecks creeping in from the edges.
    speckle(p, 900, ["#5d7440", "#6d8548", "#4c6338"], 1, 3, [0, 0, p.size * 0.13, p.size]);
    speckle(p, 900, ["#5d7440", "#6d8548", "#4c6338"], 1, 3, [p.size * 0.87, 0, p.size * 0.13, p.size]);
  });
}

function buildGround(anisotropy: number): SurfaceSet {
  // Mostly luminance detail; biome color comes from terrain vertex colors.
  return surfaceSet(256, 5505, anisotropy, 1.8, (p) => {
    p.c.fillStyle = "#87976f";
    p.c.fillRect(0, 0, p.size, p.size);
    blotches(p, 34, "rgba(58,80,50,0.44)", 40, 130);
    blotches(p, 18, "rgba(158,152,112,0.18)", 30, 100);
    blotches(p, 14, "rgba(44,62,42,0.36)", 24, 70);
    speckle(p, 8000, ["#71855c", "#9cab84", "#5d7350", "#aab696"], 0.6, 2.0);
    // Short blade strokes.
    for (let i = 0; i < 2600; i++) {
      const x = p.rng() * p.size;
      const y = p.rng() * p.size;
      const len = 3 + p.rng() * 6;
      const lean = (p.rng() - 0.5) * 4;
      p.c.strokeStyle = p.rng() < 0.5 ? "rgba(84,104,64,0.72)" : "rgba(148,160,120,0.62)";
      p.c.lineWidth = 1.2;
      p.c.beginPath();
      p.c.moveTo(x, y);
      p.c.lineTo(x + lean, y - len);
      p.c.stroke();
      p.h.strokeStyle = "rgba(200,200,200,0.6)";
      p.h.lineWidth = 1.2;
      p.h.beginPath();
      p.h.moveTo(x, y);
      p.h.lineTo(x + lean, y - len);
      p.h.stroke();
    }
  });
}

function buildRock(anisotropy: number): SurfaceSet {
  return surfaceSet(256, 6606, anisotropy, 3.0, (p) => {
    p.c.fillStyle = "#7a7266";
    p.c.fillRect(0, 0, p.size, p.size);
    // Volcanic strata bands, slightly diagonal, wrapping in v.
    const bands = ["#6d6458", "#8d8172", "#5f574e", "#9a8c78", "#776c5e", "#685e52"];
    let y = 0;
    let bi = 0;
    while (y < p.size) {
      const bh = 26 + p.rng() * 54;
      p.c.fillStyle = bands[bi % bands.length];
      p.c.beginPath();
      p.c.moveTo(0, y);
      for (let x = 0; x <= p.size; x += 64) p.c.lineTo(x, y + Math.sin(x * 0.02 + bi * 2.1) * 7);
      p.c.lineTo(p.size, y + bh);
      p.c.lineTo(0, y + bh);
      p.c.closePath();
      p.c.fill();
      const hv = 90 + (bi % 5) * 22;
      p.h.fillStyle = `rgb(${hv},${hv},${hv})`;
      p.h.fillRect(0, y, p.size, bh);
      y += bh;
      bi++;
    }
    speckle(p, 8000, ["#8d8172", "#5a534a", "#a2947e", "#4c463f"], 0.6, 2.2);
    // Fracture cracks.
    p.c.strokeStyle = "rgba(30,28,25,0.75)";
    p.h.strokeStyle = "rgba(30,30,30,0.9)";
    for (let i = 0; i < 26; i++) {
      let x = p.rng() * p.size;
      let yy = p.rng() * p.size;
      p.c.lineWidth = 1 + p.rng() * 1.8;
      p.h.lineWidth = p.c.lineWidth + 1;
      p.c.beginPath();
      p.h.beginPath();
      p.c.moveTo(x, yy);
      p.h.moveTo(x, yy);
      const steps = 4 + Math.floor(p.rng() * 5);
      for (let sIdx = 0; sIdx < steps; sIdx++) {
        x += (p.rng() - 0.5) * 70;
        yy += p.rng() * 46;
        p.c.lineTo(x, yy);
        p.h.lineTo(x, yy);
      }
      p.c.stroke();
      p.h.stroke();
    }
    // Moss and lichen in the damp lower bands.
    speckle(p, 1400, ["#647c46", "#7d9464", "#aeb894"], 0.9, 2.8, [0, p.size * 0.45, p.size, p.size * 0.55]);
  });
}

function buildBasalt(anisotropy: number): SurfaceSet {
  // Columnar basalt block wall for retaining faces and quay edges.
  return surfaceSet(256, 7707, anisotropy, 3.4, (p) => {
    p.c.fillStyle = "#3f3b37";
    p.c.fillRect(0, 0, p.size, p.size);
    const rows = 5;
    const rowH = p.size / rows;
    for (let row = 0; row < rows; row++) {
      let x = row % 2 ? -40 : 0;
      while (x < p.size) {
        const w = 62 + p.rng() * 58;
        const tone = 86 + Math.floor(p.rng() * 34);
        p.c.fillStyle = `rgb(${tone},${tone - 4},${tone - 10})`;
        p.c.fillRect(x + 3, row * rowH + 3, w - 6, rowH - 6);
        // Columnar vertical joints inside each block.
        p.c.strokeStyle = "rgba(28,26,24,0.55)";
        p.c.lineWidth = 2;
        for (let jx = x + 14; jx < x + w - 8; jx += 13 + p.rng() * 8) {
          p.c.beginPath();
          p.c.moveTo(jx, row * rowH + 5);
          p.c.lineTo(jx + (p.rng() - 0.5) * 5, (row + 1) * rowH - 5);
          p.c.stroke();
        }
        const hv = 120 + Math.floor(p.rng() * 90);
        p.h.fillStyle = `rgb(${hv},${hv},${hv})`;
        p.h.fillRect(x + 3, row * rowH + 3, w - 6, rowH - 6);
        p.c.fillStyle = "rgba(230,224,205,0.16)";
        p.c.fillRect(x + 3, row * rowH + 3, w - 6, 4);
        x += w;
      }
    }
    speckle(p, 2600, ["#57504a", "#332f2c", "#6b6259"], 0.8, 2.6);
    speckle(p, 700, ["#5d7440", "#4c6338"], 1.2, 3.6, [0, p.size * 0.72, p.size, p.size * 0.28]);
  });
}

// ---------------------------------------------------------------------------
// Sign and facade atlas. One 1024 canvas, original fictional lettering only.
// ---------------------------------------------------------------------------

interface CellDef { x: number; y: number; w: number; h: number }

const ATLAS_SIZE = 1024;
const CELL_DEFS: Record<string, CellDef> = {
  welcome: { x: 0, y: 0, w: 512, h: 256 },
  harbor: { x: 512, y: 0, w: 256, h: 256 },
  lighthouseSign: { x: 768, y: 0, w: 256, h: 256 },
  coffee: { x: 0, y: 256, w: 256, h: 256 },
  warehouse: { x: 256, y: 256, w: 512, h: 256 },
  house: { x: 768, y: 256, w: 256, h: 256 },
  container: { x: 0, y: 512, w: 512, h: 256 },
  lighthouseStripes: { x: 512, y: 512, w: 128, h: 256 },
  roofTile: { x: 640, y: 512, w: 192, h: 256 },
  roofMetal: { x: 832, y: 512, w: 192, h: 256 },
  banner: { x: 0, y: 768, w: 512, h: 128 },
  crate: { x: 512, y: 768, w: 128, h: 128 },
  chevronL: { x: 640, y: 768, w: 128, h: 128 },
  chevronR: { x: 768, y: 768, w: 128, h: 128 },
  checker: { x: 896, y: 768, w: 128, h: 128 },
  sector1: { x: 0, y: 896, w: 128, h: 128 },
  sector2: { x: 128, y: 896, w: 128, h: 128 },
  sector3: { x: 256, y: 896, w: 128, h: 128 },
  km1: { x: 384, y: 896, w: 128, h: 128 },
  km2: { x: 512, y: 896, w: 128, h: 128 },
  startBoard: { x: 640, y: 896, w: 128, h: 128 },
  hairpin: { x: 768, y: 896, w: 128, h: 128 },
  arrowUp: { x: 896, y: 896, w: 128, h: 128 }
};

function signBoard(
  ctx: CanvasRenderingContext2D,
  cell: CellDef,
  bg: string,
  border: string,
  title: string,
  sub: string,
  titleSize: number
): void {
  const pad = 10;
  ctx.fillStyle = bg;
  ctx.fillRect(cell.x, cell.y, cell.w, cell.h);
  ctx.strokeStyle = border;
  ctx.lineWidth = 7;
  ctx.strokeRect(cell.x + pad, cell.y + pad, cell.w - pad * 2, cell.h - pad * 2);
  ctx.fillStyle = "#f4efe0";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.font = `900 ${titleSize}px system-ui, sans-serif`;
  const words = title.split(" ");
  if (words.length > 1 && cell.w <= 256) {
    ctx.fillText(words[0], cell.x + cell.w / 2, cell.y + cell.h * 0.34);
    ctx.fillText(words.slice(1).join(" "), cell.x + cell.w / 2, cell.y + cell.h * 0.34 + titleSize * 1.12);
  } else {
    ctx.fillText(title, cell.x + cell.w / 2, cell.y + cell.h * (sub ? 0.42 : 0.5));
  }
  if (sub) {
    ctx.fillStyle = "#f0b45c";
    ctx.font = `700 ${Math.round(titleSize * 0.42)}px system-ui, sans-serif`;
    ctx.fillText(sub, cell.x + cell.w / 2, cell.y + cell.h * 0.78);
  }
}

function buildAtlas(anisotropy: number): { texture: THREE.CanvasTexture; cells: Record<string, AtlasRect> } {
  const [canvas, ctx] = makeCanvas(ATLAS_SIZE / 2, ATLAS_SIZE / 2);
  ctx.scale(0.5, 0.5);
  const rng = mulberry(90210);
  ctx.fillStyle = "#22252a";
  ctx.fillRect(0, 0, ATLAS_SIZE, ATLAS_SIZE);
  const cell = (name: string): CellDef => CELL_DEFS[name];

  // Welcome board with a painted volcano and sea horizon strip.
  {
    const c = cell("welcome");
    signBoard(ctx, c, "#14303c", "#f0b45c", "KARANG SELATAN", "COASTAL VOLCANIC CIRCUIT", 62);
    ctx.fillStyle = "#2d7f8c";
    ctx.fillRect(c.x + 18, c.y + c.h - 52, c.w - 36, 10);
    ctx.fillStyle = "#5d7d5a";
    ctx.beginPath();
    ctx.moveTo(c.x + 40, c.y + c.h - 42);
    ctx.lineTo(c.x + 130, c.y + 34);
    ctx.lineTo(c.x + 190, c.y + c.h - 42);
    ctx.closePath();
    ctx.fill();
    ctx.fillStyle = "#e8e2d2";
    ctx.beginPath();
    ctx.moveTo(c.x + 112, c.y + 58);
    ctx.lineTo(c.x + 130, c.y + 34);
    ctx.lineTo(c.x + 149, c.y + 58);
    ctx.lineTo(c.x + 138, c.y + 50);
    ctx.lineTo(c.x + 130, c.y + 60);
    ctx.lineTo(c.x + 121, c.y + 50);
    ctx.closePath();
    ctx.fill();
  }
  signBoard(ctx, cell("harbor"), "#173a4a", "#e8e2d2", "HARBOR", "FISHING PORT  >", 54);
  signBoard(ctx, cell("lighthouseSign"), "#5a2e28", "#f4efe0", "LIGHTHOUSE", "HAIRPIN  >", 40);
  signBoard(ctx, cell("coffee"), "#2e4226", "#e8d9a8", "COFFEE HIGHLAND", "ESTATE ROWS", 42);
  // Coffee bean pictogram.
  {
    const c = cell("coffee");
    ctx.fillStyle = "#8a5a38";
    ctx.beginPath();
    ctx.ellipse(c.x + c.w / 2, c.y + 52, 26, 34, 0.4, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#4e3420";
    ctx.lineWidth = 5;
    ctx.beginPath();
    ctx.moveTo(c.x + c.w / 2 - 12, c.y + 24);
    ctx.quadraticCurveTo(c.x + c.w / 2 + 14, c.y + 52, c.x + c.w / 2 - 10, c.y + 82);
    ctx.stroke();
  }

  // Warehouse facade: corrugated cladding, roller door, window band, stains.
  {
    const c = cell("warehouse");
    ctx.fillStyle = "#b8b2a2";
    ctx.fillRect(c.x, c.y, c.w, c.h);
    for (let x = c.x; x < c.x + c.w; x += 14) {
      ctx.fillStyle = "rgba(70,72,68,0.28)";
      ctx.fillRect(x, c.y, 3, c.h);
      ctx.fillStyle = "rgba(255,252,240,0.20)";
      ctx.fillRect(x + 5, c.y, 3, c.h);
    }
    ctx.fillStyle = "#8c4f3d";
    ctx.fillRect(c.x, c.y, c.w, 18);
    // Window band.
    for (let i = 0; i < 6; i++) {
      const wx = c.x + 34 + i * 78;
      ctx.fillStyle = "#2c3e46";
      ctx.fillRect(wx, c.y + 38, 54, 44);
      ctx.fillStyle = "rgba(190,220,228,0.55)";
      ctx.fillRect(wx + 4, c.y + 42, 20, 16);
      ctx.strokeStyle = "#5d5a50";
      ctx.lineWidth = 3;
      ctx.strokeRect(wx, c.y + 38, 54, 44);
    }
    // Roller doors.
    for (const dx of [70, 300]) {
      ctx.fillStyle = "#7d8489";
      ctx.fillRect(c.x + dx, c.y + 108, 130, c.h - 108);
      ctx.strokeStyle = "rgba(40,44,48,0.6)";
      ctx.lineWidth = 2;
      for (let y = c.y + 118; y < c.y + c.h - 6; y += 11) {
        ctx.beginPath();
        ctx.moveTo(c.x + dx + 4, y);
        ctx.lineTo(c.x + dx + 126, y);
        ctx.stroke();
      }
      ctx.strokeStyle = "#4c5157";
      ctx.lineWidth = 5;
      ctx.strokeRect(c.x + dx, c.y + 108, 130, c.h - 108);
    }
    ctx.fillStyle = "rgba(60,56,48,0.35)";
    ctx.fillRect(c.x, c.y + c.h - 16, c.w, 16);
    for (let i = 0; i < 40; i++) {
      ctx.fillStyle = `rgba(90,80,64,${0.05 + rng() * 0.12})`;
      ctx.fillRect(c.x + rng() * c.w, c.y + rng() * c.h * 0.5, 3 + rng() * 6, 30 + rng() * 90);
    }
  }

  // House facade: plaster, framed windows with shutters, door, stone base.
  {
    const c = cell("house");
    ctx.fillStyle = "#e3d7bd";
    ctx.fillRect(c.x, c.y, c.w, c.h);
    for (let i = 0; i < 500; i++) {
      ctx.fillStyle = rng() < 0.5 ? "rgba(190,172,140,0.25)" : "rgba(246,240,222,0.25)";
      ctx.fillRect(c.x + rng() * c.w, c.y + rng() * c.h, 3, 3);
    }
    ctx.fillStyle = "#6b6259";
    ctx.fillRect(c.x, c.y + c.h - 34, c.w, 34);
    ctx.strokeStyle = "rgba(40,38,34,0.6)";
    ctx.lineWidth = 2;
    for (let x = c.x + 20; x < c.x + c.w; x += 34) {
      ctx.beginPath();
      ctx.moveTo(x, c.y + c.h - 34);
      ctx.lineTo(x, c.y + c.h);
      ctx.stroke();
    }
    const windowAt = (wx: number, wy: number): void => {
      ctx.fillStyle = "#37505c";
      ctx.fillRect(wx, wy, 40, 56);
      ctx.fillStyle = "rgba(200,228,236,0.6)";
      ctx.fillRect(wx + 4, wy + 4, 14, 22);
      ctx.strokeStyle = "#f0e8d4";
      ctx.lineWidth = 5;
      ctx.strokeRect(wx, wy, 40, 56);
      ctx.beginPath();
      ctx.moveTo(wx + 20, wy);
      ctx.lineTo(wx + 20, wy + 56);
      ctx.moveTo(wx, wy + 28);
      ctx.lineTo(wx + 40, wy + 28);
      ctx.stroke();
      ctx.fillStyle = "#4d6b52";
      ctx.fillRect(wx - 17, wy, 14, 56);
      ctx.fillRect(wx + 43, wy, 14, 56);
    };
    windowAt(c.x + 34, c.y + 42);
    windowAt(c.x + c.w - 74, c.y + 42);
    windowAt(c.x + 34, c.y + 132);
    // Door with step and lantern dot.
    ctx.fillStyle = "#5d4030";
    ctx.fillRect(c.x + c.w - 78, c.y + 128, 46, c.h - 162);
    ctx.strokeStyle = "#3e2b20";
    ctx.lineWidth = 4;
    ctx.strokeRect(c.x + c.w - 78, c.y + 128, 46, c.h - 162);
    ctx.fillStyle = "#f0b45c";
    ctx.beginPath();
    ctx.arc(c.x + c.w - 40, c.y + 168, 4, 0, Math.PI * 2);
    ctx.fill();
  }

  // Container side: corrugation ribs, rails, faded stencil, rust weep.
  {
    const c = cell("container");
    ctx.fillStyle = "#cfd0cc";
    ctx.fillRect(c.x, c.y, c.w, c.h);
    for (let x = c.x + 8; x < c.x + c.w - 8; x += 26) {
      const grad = ctx.createLinearGradient(x, 0, x + 26, 0);
      grad.addColorStop(0, "rgba(0,0,0,0.34)");
      grad.addColorStop(0.45, "rgba(255,255,255,0.30)");
      grad.addColorStop(1, "rgba(0,0,0,0.34)");
      ctx.fillStyle = grad;
      ctx.fillRect(x, c.y + 16, 26, c.h - 32);
    }
    ctx.fillStyle = "rgba(30,32,34,0.55)";
    ctx.fillRect(c.x, c.y, c.w, 16);
    ctx.fillRect(c.x, c.y + c.h - 16, c.w, 16);
    ctx.fillRect(c.x, c.y, 14, c.h);
    ctx.fillRect(c.x + c.w - 14, c.y, 14, c.h);
    ctx.fillStyle = "rgba(40,42,44,0.75)";
    ctx.font = "900 44px system-ui, sans-serif";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText("KARANG LINE", c.x + 40, c.y + 62);
    ctx.font = "700 30px system-ui, sans-serif";
    ctx.fillText("KS 2417  MAX 30480", c.x + 40, c.y + c.h - 52);
    for (let i = 0; i < 26; i++) {
      ctx.fillStyle = `rgba(122,74,44,${0.10 + rng() * 0.22})`;
      const x = c.x + rng() * c.w;
      ctx.fillRect(x, c.y + rng() * c.h * 0.4, 3 + rng() * 5, 40 + rng() * 120);
    }
  }

  // Lighthouse stripes with small windows and a door at the base.
  {
    const c = cell("lighthouseStripes");
    const bands = 6;
    for (let i = 0; i < bands; i++) {
      ctx.fillStyle = i % 2 ? "#e9e1cf" : "#b84a3c";
      ctx.fillRect(c.x, c.y + (i * c.h) / bands, c.w, c.h / bands + 1);
    }
    for (let i = 0; i < 700; i++) {
      ctx.fillStyle = rng() < 0.5 ? "rgba(90,70,58,0.16)" : "rgba(255,250,238,0.14)";
      ctx.fillRect(c.x + rng() * c.w, c.y + rng() * c.h, 2.5, 2.5);
    }
    for (const wy of [0.24, 0.52]) {
      ctx.fillStyle = "#26343b";
      ctx.fillRect(c.x + c.w / 2 - 9, c.y + c.h * wy, 18, 26);
      ctx.strokeStyle = "#f0e8d4";
      ctx.lineWidth = 3;
      ctx.strokeRect(c.x + c.w / 2 - 9, c.y + c.h * wy, 18, 26);
    }
    ctx.fillStyle = "#3a2c22";
    ctx.fillRect(c.x + c.w / 2 - 13, c.y + c.h - 44, 26, 44);
  }

  // Terracotta roof tiles.
  {
    const c = cell("roofTile");
    ctx.fillStyle = "#8c4f3d";
    ctx.fillRect(c.x, c.y, c.w, c.h);
    const rowH = 32;
    for (let row = 0; row * rowH < c.h + rowH; row++) {
      for (let x = -16; x < c.w + 16; x += 32) {
        const tone = 118 + Math.floor(rng() * 44);
        ctx.fillStyle = `rgb(${tone},${Math.round(tone * 0.55)},${Math.round(tone * 0.40)})`;
        ctx.beginPath();
        ctx.arc(c.x + x + (row % 2 ? 16 : 0), c.y + row * rowH + rowH, 17, Math.PI, 0);
        ctx.fill();
        ctx.strokeStyle = "rgba(60,32,24,0.55)";
        ctx.lineWidth = 2;
        ctx.stroke();
      }
      ctx.fillStyle = "rgba(50,28,20,0.35)";
      ctx.fillRect(c.x, c.y + row * rowH + rowH - 3, c.w, 4);
    }
  }

  // Standing seam metal roof.
  {
    const c = cell("roofMetal");
    ctx.fillStyle = "#5d6d72";
    ctx.fillRect(c.x, c.y, c.w, c.h);
    for (let x = 0; x < c.w; x += 24) {
      ctx.fillStyle = "rgba(24,32,36,0.55)";
      ctx.fillRect(c.x + x, c.y, 3, c.h);
      ctx.fillStyle = "rgba(220,235,238,0.28)";
      ctx.fillRect(c.x + x + 4, c.y, 4, c.h);
    }
    for (let i = 0; i < 18; i++) {
      ctx.fillStyle = `rgba(122,84,54,${0.08 + rng() * 0.16})`;
      ctx.fillRect(c.x + rng() * c.w, c.y + rng() * c.h, 4 + rng() * 10, 20 + rng() * 70);
    }
  }

  // Start banner.
  {
    const c = cell("banner");
    ctx.fillStyle = "#10222b";
    ctx.fillRect(c.x, c.y, c.w, c.h);
    ctx.fillStyle = "#d99a4e";
    ctx.fillRect(c.x, c.y + c.h - 14, c.w, 8);
    ctx.fillRect(c.x, c.y + 6, c.w, 4);
    ctx.fillStyle = "#f4f1e6";
    ctx.font = "900 58px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("ARCA SPORT", c.x + c.w / 2, c.y + c.h / 2 - 4);
  }

  // Wooden crate with coffee stencil.
  {
    const c = cell("crate");
    ctx.fillStyle = "#9a7a52";
    ctx.fillRect(c.x, c.y, c.w, c.h);
    for (let y = 0; y < c.h; y += 26) {
      ctx.fillStyle = `rgba(70,50,30,${0.25 + rng() * 0.2})`;
      ctx.fillRect(c.x, c.y + y, c.w, 3);
      for (let i = 0; i < 8; i++) {
        ctx.fillStyle = "rgba(120,92,58,0.5)";
        ctx.fillRect(c.x + rng() * c.w, c.y + y + 5 + rng() * 16, 18 + rng() * 30, 2);
      }
    }
    ctx.strokeStyle = "#6d543a";
    ctx.lineWidth = 10;
    ctx.strokeRect(c.x + 5, c.y + 5, c.w - 10, c.h - 10);
    ctx.beginPath();
    ctx.moveTo(c.x + 8, c.y + 8);
    ctx.lineTo(c.x + c.w - 8, c.y + c.h - 8);
    ctx.moveTo(c.x + c.w - 8, c.y + 8);
    ctx.lineTo(c.x + 8, c.y + c.h - 8);
    ctx.stroke();
    ctx.fillStyle = "rgba(52,38,24,0.85)";
    ctx.font = "900 24px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("COFFEE", c.x + c.w / 2, c.y + c.h / 2);
  }

  const chevron = (name: string, dir: number): void => {
    const c = cell(name);
    ctx.fillStyle = "#1a2e36";
    ctx.fillRect(c.x, c.y, c.w, c.h);
    ctx.strokeStyle = "#d5c9ac";
    ctx.lineWidth = 5;
    ctx.strokeRect(c.x + 5, c.y + 5, c.w - 10, c.h - 10);
    ctx.strokeStyle = "#d99c4c";
    ctx.lineWidth = 14;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    for (const off of [-30, 8]) {
      const cx = c.x + c.w / 2 + off * dir;
      ctx.beginPath();
      ctx.moveTo(cx - 17 * dir, c.y + 30);
      ctx.lineTo(cx + 17 * dir, c.y + c.h / 2);
      ctx.lineTo(cx - 17 * dir, c.y + c.h - 30);
      ctx.stroke();
    }
  };
  chevron("chevronR", 1);
  chevron("chevronL", -1);

  {
    const c = cell("checker");
    const n = 4;
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        ctx.fillStyle = (i + j) % 2 ? "#2c2e30" : "#b3aea0";
        ctx.fillRect(c.x + (i * c.w) / n, c.y + (j * c.h) / n, c.w / n, c.h / n);
      }
    }
  }

  const smallBoard = (name: string, bg: string, main: string, sub: string): void => {
    const c = cell(name);
    ctx.fillStyle = bg;
    ctx.fillRect(c.x, c.y, c.w, c.h);
    ctx.strokeStyle = "#f2e7c9";
    ctx.lineWidth = 6;
    ctx.strokeRect(c.x + 5, c.y + 5, c.w - 10, c.h - 10);
    ctx.fillStyle = "#f4efe0";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.font = "900 44px system-ui, sans-serif";
    ctx.fillText(main, c.x + c.w / 2, c.y + c.h * 0.42);
    ctx.fillStyle = "#f0b45c";
    ctx.font = "700 25px system-ui, sans-serif";
    ctx.fillText(sub, c.x + c.w / 2, c.y + c.h * 0.74);
  };
  smallBoard("sector1", "#17333d", "S1", "SECTOR");
  smallBoard("sector2", "#17333d", "S2", "SECTOR");
  smallBoard("sector3", "#17333d", "S3", "SECTOR");
  smallBoard("km1", "#2e4226", "1", "KM");
  smallBoard("km2", "#2e4226", "2", "KM");
  smallBoard("startBoard", "#10222b", "START", "KARANG");
  {
    const c = cell("hairpin");
    ctx.fillStyle = "#f2e7c9";
    ctx.fillRect(c.x, c.y, c.w, c.h);
    ctx.strokeStyle = "#b84a3c";
    ctx.lineWidth = 8;
    ctx.strokeRect(c.x + 6, c.y + 6, c.w - 12, c.h - 12);
    ctx.strokeStyle = "#26343b";
    ctx.lineWidth = 13;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(c.x + 38, c.y + 104);
    ctx.lineTo(c.x + 38, c.y + 58);
    ctx.quadraticCurveTo(c.x + 38, c.y + 30, c.x + 64, c.y + 30);
    ctx.quadraticCurveTo(c.x + 92, c.y + 30, c.x + 92, c.y + 58);
    ctx.lineTo(c.x + 92, c.y + 84);
    ctx.stroke();
    ctx.fillStyle = "#26343b";
    ctx.beginPath();
    ctx.moveTo(c.x + 92, c.y + 108);
    ctx.lineTo(c.x + 78, c.y + 82);
    ctx.lineTo(c.x + 106, c.y + 82);
    ctx.closePath();
    ctx.fill();
  }
  {
    const c = cell("arrowUp");
    ctx.fillStyle = "#17333d";
    ctx.fillRect(c.x, c.y, c.w, c.h);
    ctx.fillStyle = "#f4efe0";
    ctx.beginPath();
    ctx.moveTo(c.x + 64, c.y + 22);
    ctx.lineTo(c.x + 98, c.y + 66);
    ctx.lineTo(c.x + 76, c.y + 66);
    ctx.lineTo(c.x + 76, c.y + 108);
    ctx.lineTo(c.x + 52, c.y + 108);
    ctx.lineTo(c.x + 52, c.y + 66);
    ctx.lineTo(c.x + 30, c.y + 66);
    ctx.closePath();
    ctx.fill();
  }

  const texture = toTexture(canvas, true, anisotropy);
  texture.wrapS = THREE.ClampToEdgeWrapping;
  texture.wrapT = THREE.ClampToEdgeWrapping;
  const cells: Record<string, AtlasRect> = {};
  for (const [name, def] of Object.entries(CELL_DEFS)) {
    // Inset half a texel worth of margin so mip bleeding stays inside cells.
    const inset = 1.5 / ATLAS_SIZE;
    cells[name] = {
      u0: def.x / ATLAS_SIZE + inset,
      u1: (def.x + def.w) / ATLAS_SIZE - inset,
      v0: 1 - (def.y + def.h) / ATLAS_SIZE + inset,
      v1: 1 - def.y / ATLAS_SIZE - inset
    };
  }
  return { texture, cells };
}

function buildPatch(anisotropy: number): THREE.CanvasTexture {
  const [canvas, ctx] = makeCanvas(256, 256);
  const rng = mulberry(1357);
  ctx.fillStyle = "#2e3033";
  ctx.fillRect(0, 0, 256, 256);
  for (let i = 0; i < 3200; i++) {
    const shade = 38 + Math.floor(rng() * 42);
    ctx.fillStyle = `rgb(${shade},${shade + 2},${shade + 4})`;
    ctx.fillRect(rng() * 256, rng() * 256, 1.6, 1.6);
  }
  ctx.strokeStyle = "rgba(14,15,16,0.9)";
  ctx.lineWidth = 7;
  ctx.strokeRect(4, 4, 248, 248);
  ctx.strokeStyle = "rgba(120,118,108,0.35)";
  ctx.lineWidth = 2;
  ctx.strokeRect(10, 10, 236, 236);
  const texture = toTexture(canvas, true, anisotropy);
  texture.wrapS = THREE.ClampToEdgeWrapping;
  texture.wrapT = THREE.ClampToEdgeWrapping;
  return texture;
}

function buildCrack(anisotropy: number): THREE.CanvasTexture {
  const [canvas, ctx] = makeCanvas(256, 256);
  const rng = mulberry(2468);
  ctx.clearRect(0, 0, 256, 256);
  ctx.strokeStyle = "rgba(16,17,18,0.85)";
  ctx.lineCap = "round";
  const branch = (x: number, y: number, angle: number, length: number, width: number): void => {
    let cx = x;
    let cy = y;
    let a = angle;
    ctx.lineWidth = width;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    const steps = Math.max(3, Math.floor(length / 22));
    for (let i = 0; i < steps; i++) {
      a += (rng() - 0.5) * 0.7;
      cx += Math.cos(a) * 22;
      cy += Math.sin(a) * 22;
      ctx.lineTo(cx, cy);
      if (width > 1.4 && rng() < 0.4) branch(cx, cy, a + (rng() < 0.5 ? 0.9 : -0.9), length * 0.45, width * 0.6);
    }
    ctx.stroke();
  };
  branch(20, 128, 0.1, 220, 3.2);
  branch(128, 10, Math.PI / 2 - 0.15, 200, 2.6);
  branch(240, 220, Math.PI + 0.5, 160, 2.2);
  const texture = toTexture(canvas, true, anisotropy);
  texture.wrapS = THREE.ClampToEdgeWrapping;
  texture.wrapT = THREE.ClampToEdgeWrapping;
  return texture;
}

export function buildWorldTextures(anisotropy: number): WorldTextures {
  const timing = typeof location !== "undefined" && location.search.includes("timing=1");
  const timed = <T,>(label: string, fn: () => T): T => {
    const start = performance.now();
    const value = fn();
    if (timing) console.info(`[arca-timing] texture ${label} ${Math.round(performance.now() - start)}ms`);
    return value;
  };
  const asphalt = timed("asphalt", () => buildAsphalt(anisotropy));
  const concrete = timed("concrete", () => buildConcrete(anisotropy));
  const gravel = timed("gravel", () => buildGravel(anisotropy));
  const dirt = timed("dirt", () => buildDirt(anisotropy));
  const ground = timed("ground", () => buildGround(anisotropy));
  const rock = timed("rock", () => buildRock(anisotropy));
  const basalt = timed("basalt", () => buildBasalt(anisotropy));
  const { texture: atlas, cells } = timed("atlas", () => buildAtlas(anisotropy));
  const patch = timed("patch", () => buildPatch(anisotropy));
  const crack = timed("crack", () => buildCrack(anisotropy));
  const all: THREE.Texture[] = [atlas, patch, crack];
  for (const set of [asphalt, concrete, gravel, dirt, ground, rock, basalt]) {
    all.push(set.map, set.roughnessMap, set.normalMap);
  }
  return { asphalt, concrete, gravel, dirt, ground, rock, basalt, atlas, cells, patch, crack, all };
}

// Equirectangular gradient with a warm sun blob, used as the scene
// environment so car paint and puddles pick up sky and horizon color.
// This is the baseline IBL before the photographic HDRI resolves and
// the fallback if it fails, so it carries the same horizon language
// as the sky shader and fog: deep blue zenith, pale warm horizon
// strip, dark tree band just below it, warm ground bounce under
// that. A smooth gradient with no horizon structure made every
// vertical surface reflect one flat field in flat light.
export function buildEnvironmentTexture(): THREE.CanvasTexture {
  const [canvas, ctx] = makeCanvas(1024, 512);
  const grad = ctx.createLinearGradient(0, 0, 0, 512);
  grad.addColorStop(0, "#1e4e86");
  grad.addColorStop(0.28, "#5d94c4");
  grad.addColorStop(0.43, "#a9c9d8");
  grad.addColorStop(0.49, "#f0d9a8");
  grad.addColorStop(0.51, "#dcc49c");
  grad.addColorStop(0.545, "#55624a");
  grad.addColorStop(0.62, "#37422f");
  grad.addColorStop(0.72, "#5d5340");
  grad.addColorStop(1, "#20261e");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 1024, 512);
  // Sun blob at the equirect UV of ENV_SUN_DIRECTION, using the same
  // direction to UV mapping Three uses for equirect env sampling:
  // u = atan2(z, x) / 2pi + 0.5, v = asin(y) / pi + 0.5, canvas y flips v.
  const [sx, sy, sz] = ENV_SUN_DIRECTION;
  const sunLen = Math.hypot(sx, sy, sz);
  const sunU = Math.atan2(sz, sx) / (Math.PI * 2) + 0.5;
  const sunV = Math.asin(sy / sunLen) / Math.PI + 0.5;
  const sunX = sunU * 1024;
  const sunY = (1 - sunV) * 512;
  for (const wrapX of [sunX - 1024, sunX, sunX + 1024]) {
    const glow = ctx.createRadialGradient(wrapX, sunY, 0, wrapX, sunY, 236);
    glow.addColorStop(0, "rgba(255,238,198,0.95)");
    glow.addColorStop(0.10, "rgba(255,208,138,0.72)");
    glow.addColorStop(0.38, "rgba(255,186,104,0.20)");
    glow.addColorStop(1, "rgba(255,180,100,0)");
    ctx.fillStyle = glow;
    ctx.fillRect(0, 0, 1024, 512);
  }
  // Tree and roofline silhouettes in the dark band under the
  // horizon strip, wrapped at the seam, so vertical paint, glass
  // and facade surfaces reflect a structured edge instead of a
  // smooth ramp. Deterministic pseudo random from the index.
  ctx.fillStyle = "rgba(26,34,28,0.78)";
  for (let i = 0; i < 72; i++) {
    const w = 16 + ((i * 37) % 44);
    const h = 22 + ((i * 53) % 58);
    const bx = (i * 149) % 1024;
    for (const wrapX of [bx - 1024, bx, bx + 1024]) {
      ctx.fillRect(wrapX, 512 * 0.615 - h, w, h);
    }
  }
  // Sea sheen band opposite the hills, kept muted so harbor water and
  // warehouse roofs do not blow out under IBL.
  const sea = ctx.createLinearGradient(0, 256, 0, 332);
  sea.addColorStop(0, "rgba(64,118,138,0.46)");
  sea.addColorStop(1, "rgba(74,124,140,0)");
  ctx.fillStyle = sea;
  ctx.fillRect(0, 256, 1024, 76);
  const texture = new THREE.CanvasTexture(canvas);
  texture.mapping = THREE.EquirectangularReflectionMapping;
  texture.colorSpace = THREE.SRGBColorSpace;
  applyTextureSampling(texture, 1);
  return texture;
}

// ---------------------------------------------------------------------------
// Hairpin fidelity slice textures. Authored WebP files live under
// public/assets/jp-v1/signs and load asynchronously. Every texture starts life
// showing a procedural canvas fallback, so geometry never waits on the
// network and a missing or failed file degrades to the canvas surface
// instead of a blank or black material. Color and alpha maps are sRGB,
// normal and roughness maps stay linear. Tiling sets repeat, cutout cards
// and the sign board clamp.
// ---------------------------------------------------------------------------

export interface SliceTextures {
  asphalt: SurfaceSet;
  cliff: SurfaceSet;
  ground: SurfaceSet;
  bark: SurfaceSet;
  canopy: THREE.Texture;
  pine: THREE.Texture;
  palm: THREE.Texture;
  shrub: THREE.Texture;
  grass: THREE.Texture;
  facade: THREE.Texture;
  roof: THREE.Texture;
  tirewall: THREE.Texture;
  signAtlas: THREE.Texture;
  /** Photographic ground layers for applyGroundBlend (jp-v1/nature). */
  groundLayers: GroundLayers;
  all: THREE.Texture[];
  /** Resolves once every file has either loaded or fallen back,
   *  critical and deferred stream alike. */
  ready: Promise<{ loaded: string[]; fallback: string[] }>;
  /** Resolves once the critical set has loaded or fallen back.
   *  The loading card progress event counts this set only, so
   *  the garage can open while deferred detail still streams
   *  over canvas fallbacks, the same contract authored waves
   *  already use. Shot staging loads everything as critical. */
  criticalReady: Promise<{ loaded: string[]; fallback: string[] }>;
}

// Shipped slice files. Since 0.4.0 only the sign atlas remains in
// public/assets/jp-v1/signs: the desktop photographic pack overrides every
// other slice role, so the retired files were never downloaded and only
// inflated dist. Slice texture objects below still exist as canvas
// fallback targets that desktop entries swap in place.
export const SLICE_TEXTURE_FILES = [
  "sign-atlas.ktx2"
] as const;

type AlphaKind = "canopy" | "pine" | "palm" | "shrub" | "grass";

// Procedural cutout foliage used until the authored alpha card arrives and
// kept if it never does. Leaf clusters are painted with a dark underside and
// warm lit tips so the fallback still reads as vegetation, not a green quad.
function alphaFallbackCanvas(kind: AlphaKind, seed: number): HTMLCanvasElement {
  const size = 256;
  const [canvas, ctx] = makeCanvas(size, size);
  const rng = mulberry(seed);
  ctx.clearRect(0, 0, size, size);
  const leaf = (x: number, y: number, w: number, h: number, angle: number, color: string): void => {
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(angle);
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.ellipse(0, 0, w, h, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  };
  const greens = (t: number): string => {
    // t 0 shaded underside, 1 sunlit tip. Olive range, never neon.
    const r = Math.round(34 + t * 52 + rng() * 16);
    const g = Math.round(58 + t * 68 + rng() * 18);
    const b = Math.round(29 + t * 30 + rng() * 11);
    return `rgb(${r},${g},${b})`;
  };
  if (kind === "canopy" || kind === "shrub") {
    const cx = size / 2;
    const cy = kind === "canopy" ? size * 0.52 : size * 0.58;
    const rx = kind === "canopy" ? size * 0.46 : size * 0.48;
    const ry = kind === "canopy" ? size * 0.42 : size * 0.38;
    for (let i = 0; i < 1500; i++) {
      const a = rng() * Math.PI * 2;
      const dist = Math.sqrt(rng());
      const x = cx + Math.cos(a) * dist * rx;
      const y = cy + Math.sin(a) * dist * ry;
      const lit = clamp01(1 - (y / size) * 1.15 + (rng() - 0.5) * 0.35);
      const w = 9 + rng() * 17;
      leaf(x, y, w, w * (0.42 + rng() * 0.3), rng() * Math.PI, greens(lit * (1 - dist * 0.25)));
    }
    // Twig hints showing through the lower crown.
    ctx.strokeStyle = "rgba(74,56,38,0.85)";
    for (let i = 0; i < 9; i++) {
      ctx.lineWidth = 3 + rng() * 3;
      ctx.beginPath();
      ctx.moveTo(cx + (rng() - 0.5) * 60, size * 0.98);
      ctx.quadraticCurveTo(
        cx + (rng() - 0.5) * 190, cy + ry * 0.45,
        cx + (rng() - 0.5) * rx * 1.5, cy - rng() * ry * 0.7
      );
      ctx.stroke();
    }
  } else if (kind === "pine") {
    // Whole whorled tree: trunk center, needle tiers shrinking upward.
    ctx.strokeStyle = "rgba(84,60,40,0.95)";
    ctx.lineWidth = 13;
    ctx.beginPath();
    ctx.moveTo(size / 2, size);
    ctx.lineTo(size / 2, size * 0.10);
    ctx.stroke();
    for (let tier = 0; tier < 7; tier++) {
      const t = tier / 6;
      const tierY = size * (0.88 - t * 0.72);
      const halfW = size * (0.47 - t * 0.33);
      for (let spray = 0; spray < 30; spray++) {
        const spread = (spray / 29 - 0.5) * 2;
        const baseX = size / 2 + spread * halfW * 0.16;
        const tipX = size / 2 + spread * halfW * (0.85 + rng() * 0.2);
        const tipY = tierY + size * (0.05 + Math.abs(spread) * 0.07) + (rng() - 0.5) * 12;
        const steps = 16;
        for (let sIdx = 0; sIdx < steps; sIdx++) {
          const u = sIdx / steps;
          const x = baseX + (tipX - baseX) * u + (rng() - 0.5) * 12;
          const y = tierY + (tipY - tierY) * u * u + (rng() - 0.5) * 9;
          const lit = clamp01(0.30 + t * 0.5 - u * 0.25 + (rng() - 0.5) * 0.3);
          const w = 12 - u * 5 + rng() * 5;
          leaf(x, y, w, w * 0.30, Math.atan2(tipY - tierY, tipX - baseX) + (rng() - 0.5) * 0.6, greens(lit * 0.75));
        }
      }
    }
  } else if (kind === "palm") {
    // Whole crown: feather fronds fanning from a center nut cluster, green
    // above and a dry skirt hanging below.
    const cx = size / 2;
    const cy = size * 0.50;
    for (let frond = 0; frond < 15; frond++) {
      const a = (frond / 14) * Math.PI * 2 + rng() * 0.3;
      const dry = Math.sin(a) > 0.55;
      const len = size * (0.34 + rng() * 0.13);
      const tipX = cx + Math.cos(a) * len;
      const tipY = cy + Math.sin(a) * len * 0.82 + (dry ? size * 0.16 : -size * 0.03);
      const midX = cx + Math.cos(a) * len * 0.55;
      const midY = cy + Math.sin(a) * len * 0.4 - size * 0.07;
      for (let i = 0; i < 30; i++) {
        const t = i / 29;
        const x = (1 - t) * (1 - t) * cx + 2 * (1 - t) * t * midX + t * t * tipX;
        const y = (1 - t) * (1 - t) * cy + 2 * (1 - t) * t * midY + t * t * tipY;
        const leafLen = (0.16 - Math.abs(t - 0.45) * 0.16) * size * (0.7 + rng() * 0.5);
        for (const dir of [-1, 1]) {
          const angle = a + dir * (0.95 - t * 0.3);
          ctx.strokeStyle = dry
            ? `rgba(${150 + Math.floor(rng() * 40)},${118 + Math.floor(rng() * 30)},62,0.9)`
            : greens(clamp01(0.35 + t * 0.5 + (rng() - 0.5) * 0.3));
          ctx.lineWidth = 4 - t * 1.8 + rng() * 1.6;
          ctx.beginPath();
          ctx.moveTo(x, y);
          ctx.quadraticCurveTo(
            x + Math.cos(angle) * leafLen * 0.55, y + Math.sin(angle) * leafLen * 0.55,
            x + Math.cos(angle) * leafLen, y + Math.sin(angle) * leafLen + leafLen * 0.18
          );
          ctx.stroke();
        }
      }
    }
    for (let i = 0; i < 4; i++) {
      ctx.fillStyle = "rgb(122,96,58)";
      ctx.beginPath();
      ctx.arc(cx + (rng() - 0.5) * 56, cy + 12 + rng() * 26, 17 + rng() * 7, 0, Math.PI * 2);
      ctx.fill();
    }
  } else {
    // Grass: tapered blades fanning from a dense root line, straw tips.
    for (let i = 0; i < 430; i++) {
      const rootX = size * (0.06 + rng() * 0.88);
      const height = size * (0.42 + rng() * 0.52);
      const lean = (rootX - size / 2) * 0.55 + (rng() - 0.5) * 90;
      const width = 2.4 + rng() * 3.2;
      const lit = rng();
      ctx.fillStyle = greens(0.25 + lit * 0.6);
      ctx.beginPath();
      ctx.moveTo(rootX - width, size);
      ctx.quadraticCurveTo(rootX - width * 0.4 + lean * 0.4, size - height * 0.6, rootX + lean, size - height);
      ctx.quadraticCurveTo(rootX + width * 0.4 + lean * 0.4, size - height * 0.6, rootX + width, size);
      ctx.closePath();
      ctx.fill();
      if (rng() < 0.08) {
        ctx.fillStyle = "rgba(176,154,96,0.55)";
        ctx.beginPath();
        ctx.ellipse(rootX + lean, size - height, 3.4, 9, lean * 0.004, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }
  return canvas;
}

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, v));
}

interface SliceLoadOptions {
  srgb: boolean;
  repeat: boolean;
  repeatScale?: [number, number];
}

// Startup priority streaming. Before this split every desktop
// entry, the HDR sky and all ten ground layers downloaded in
// parallel and the loading card waited for the whole 37 MB
// before its grace clock even started, competing with the
// authored GLB waves and the menu car for the same pipe.
// Critical is what the garage and spawn sector read first:
// road asphalt, ground, canopy and grass cards, facade and
// the sign atlas. Everything else swaps in over its canvas
// fallback in the deferred order below, sky first because
// the HDRI pop is the most visible late swap, then ground
// blend layers, then the remaining surfaces by how soon a
// first drive reaches them. tools/audit_dist.py mirrors
// these lists for the first load critical estimate; keep
// the two in step.
export const CRITICAL_TEXTURE_ROLES = [
  "roadAsphaltColor", "roadAsphaltNormal", "roadAsphaltRough",
  "groundColor", "groundNormal", "groundRough",
  "canopyAlpha", "pineAlpha", "shrubAlpha",
  "grassAlpha"
] as const;

export const DEFERRED_TEXTURE_ORDER = [
  "skyHdri",
  "groundLayer:grass-color.ktx2", "groundLayer:forest-color.ktx2",
  "groundLayer:grass-normal.webp", "groundLayer:forest-normal.webp",
  "asphaltDetailColor", "asphaltDetailNormal", "asphaltDetailRough",
  "roofColor", "barkColor", "barkNormal",
  "cliffColor", "cliffNormal", "cliffRough",
  "rockColor", "rockNormal", "rockRough",
  "basaltColor", "basaltNormal", "basaltRough",
  "roadConcreteColor", "roadConcreteNormal", "roadConcreteRough",
  "roadGravelColor", "roadGravelNormal", "roadGravelRough",
  "roadDirtColor", "roadDirtNormal", "roadDirtRough",
  "groundLayer:dirt-color.ktx2", "groundLayer:scree-color.ktx2",
  "groundLayer:cliff-color.ktx2", "groundLayer:concrete-color.ktx2",
  "groundLayer:cliff-normal.webp", "groundLayer:gravel-normal.webp",
  "groundLayer:sand-color.ktx2", "groundLayer:sand-normal.webp",
  "atlasColor", "tirewallColor", "signAtlas"
] as const;

export function loadSliceTextures(anisotropy: number, fallback: WorldTextures): SliceTextures {
  const loader = new THREE.TextureLoader();
  const base = import.meta.env.BASE_URL.endsWith("/")
    ? import.meta.env.BASE_URL
    : `${import.meta.env.BASE_URL}/`;
  const loaded: string[] = [];
  const fellBack: string[] = [];
  const all: THREE.Texture[] = [];
  const sliceTasks: Array<{ file: string; texture: THREE.Texture }> = [];

  // Priority task queue. Critical tasks gate the loading card
  // progress event; deferred tasks stream after them at lower
  // concurrency and only publish dataset counters, so the bar
  // never claims 100 percent for work still in flight and the
  // garage opens on the critical set plus authored grace.
  // Shot staging captures must show final textures, so shot
  // mode promotes every task to critical.
  const shotSync = stagingParams?.get("shot") === "1";
  interface TextureTask {
    key: string;
    critical: boolean;
    order: number;
    run: () => Promise<void>;
  }
  const tasks: TextureTask[] = [];
  const deferredRank = new Map<string, number>(
    DEFERRED_TEXTURE_ORDER.map((key, index) => [key, index])
  );
  const criticalRoles = new Set<string>(CRITICAL_TEXTURE_ROLES);
  let progressDone = 0;
  let progressTotal = 1;
  let deferredDone = 0;
  let deferredTotal = 0;
  const publishStreamDataset = (): void => {
    if (typeof document === "undefined") return;
    const data = document.body.dataset;
    data.arcaTextureCriticalDone = String(progressDone);
    data.arcaTextureCriticalTotal = String(progressTotal);
    data.arcaTextureDeferredDone = String(deferredDone);
    data.arcaTextureDeferredTotal = String(deferredTotal);
    data.arcaTextureStreamDone =
      deferredDone >= deferredTotal && progressDone >= progressTotal
        ? "1" : "0";
  };
  const reportProgress = (label = "circuit textures") => {
    publishStreamDataset();
    if (typeof window !== "undefined") {
      window.dispatchEvent(new CustomEvent("arca-texture-progress", {
        detail: { done: progressDone, total: progressTotal, label }
      }));
    }
  };
  const addTask = (
    key: string,
    critical: boolean,
    run: () => Promise<void>
  ): void => {
    tasks.push({
      key,
      critical: critical || shotSync,
      order: deferredRank.get(key) ?? DEFERRED_TEXTURE_ORDER.length,
      run
    });
  };
  const taskDone = (task: TextureTask, label: string): void => {
    if (task.critical) {
      progressDone++;
      reportProgress(label);
    } else {
      deferredDone++;
      publishStreamDataset();
    }
  };
  // After a swap the texture still has to upload and build
  // mips. Queue that through the shared startup budget when a
  // renderer is registered, high priority for critical maps,
  // normal for deferred, instead of bursting on first sample.
  const queueUpload = (
    textures: THREE.Texture[],
    critical: boolean,
    label: string
  ): void => {
    void queueStartupTextureUploads(textures, {
      label: `world-texture-upload:${label}`,
      // Deferred uploads are low priority: if the stream is
      // still landing when driving starts, merges and
      // critical uploads win the 2.5 ms driving budget and
      // aging still guarantees these land within seconds.
      priority: critical ? "high" : "low"
    });
  };

  const make = (
    file: string,
    fallbackImage: CanvasImageSource,
    options: SliceLoadOptions
  ): THREE.Texture => {
    const texture: THREE.Texture = new THREE.Texture(fallbackImage as HTMLCanvasElement);
    texture.wrapS = options.repeat ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
    texture.wrapT = options.repeat ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
    applyTextureSampling(texture, anisotropy);
    if (options.srgb) texture.colorSpace = THREE.SRGBColorSpace;
    if (options.repeatScale) texture.repeat.set(options.repeatScale[0], options.repeatScale[1]);
    texture.needsUpdate = true;
    texture.name = file;
    all.push(texture);
    sliceTasks.push({ file, texture });
    return texture;
  };

  const tiling = { srgb: true, repeat: true } as const;
  const linearTiling = { srgb: false, repeat: true } as const;
  const cutout = { srgb: true, repeat: false } as const;

  const asphalt: SurfaceSet = {
    map: make("asphalt-color.ktx2", fallback.asphalt.map.image as HTMLCanvasElement, tiling),
    normalMap: make("asphalt-normal.webp", fallback.asphalt.normalMap.image as HTMLCanvasElement, linearTiling),
    roughnessMap: make("asphalt-rough.webp", fallback.asphalt.roughnessMap.image as HTMLCanvasElement, linearTiling)
  };
  const cliff: SurfaceSet = {
    map: make("cliff-color.ktx2", fallback.rock.map.image as HTMLCanvasElement, tiling),
    normalMap: make("cliff-normal.webp", fallback.rock.normalMap.image as HTMLCanvasElement, linearTiling),
    roughnessMap: make("cliff-rough.webp", fallback.rock.roughnessMap.image as HTMLCanvasElement, linearTiling)
  };
  const ground: SurfaceSet = {
    map: make("ground-color.webp", fallback.ground.map.image as HTMLCanvasElement, tiling),
    normalMap: make("ground-normal.webp", fallback.ground.normalMap.image as HTMLCanvasElement, linearTiling),
    roughnessMap: fallback.ground.roughnessMap
  };
  const bark: SurfaceSet = {
    map: make("bark-color.ktx2", fallback.rock.map.image as HTMLCanvasElement, { srgb: true, repeat: true, repeatScale: [2, 3] }),
    normalMap: make("bark-normal.webp", fallback.rock.normalMap.image as HTMLCanvasElement, { srgb: false, repeat: true, repeatScale: [2, 3] }),
    roughnessMap: fallback.rock.roughnessMap
  };
  const canopy = make("canopy-alpha.ktx2", alphaFallbackCanvas("canopy", 41001), cutout);
  const pine = make("pine-alpha.ktx2", alphaFallbackCanvas("pine", 42002), cutout);
  const palm = canopy; // Palm identity is suppressed in the Japan valley; keep the material slot on canopy alpha.
  const shrub = make("shrub-alpha.ktx2", alphaFallbackCanvas("shrub", 44004), cutout);
  const grass = make("grass-alpha.ktx2", alphaFallbackCanvas("grass", 45005), cutout);
  const facade = fallback.atlas; // Authored building facade pack is retired; Japan houses use vertex color.
  const roof = make("roof-color.webp", fallback.atlas.image as HTMLCanvasElement, { srgb: true, repeat: true, repeatScale: [2, 2] });
  const tirewall = make("tirewall-color.webp", fallback.patch.image as HTMLCanvasElement, tiling);
  const signAtlas = make("sign-atlas.ktx2", fallback.atlas.image as HTMLCanvasElement, cutout);

  // Desktop CC0 photographic overrides. The manifest is generated with
  // the asset ledger; missing manifest or files keep the authored slice
  // and canvas fallbacks, so the game never depends on one texture host.
  const desktopTargets: Record<string, THREE.Texture[]> = {
    roadAsphaltColor: [fallback.asphalt.map],
    roadAsphaltNormal: [fallback.asphalt.normalMap],
    roadAsphaltRough: [fallback.asphalt.roughnessMap],
    asphaltDetailColor: [asphalt.map],
    asphaltDetailNormal: [asphalt.normalMap],
    asphaltDetailRough: [asphalt.roughnessMap],
    roadConcreteColor: [fallback.concrete.map],
    roadConcreteNormal: [fallback.concrete.normalMap],
    roadConcreteRough: [fallback.concrete.roughnessMap],
    roadGravelColor: [fallback.gravel.map],
    roadGravelNormal: [fallback.gravel.normalMap],
    roadGravelRough: [fallback.gravel.roughnessMap],
    roadDirtColor: [fallback.dirt.map],
    roadDirtNormal: [fallback.dirt.normalMap],
    roadDirtRough: [fallback.dirt.roughnessMap],
    groundColor: [fallback.ground.map, ground.map],
    groundNormal: [fallback.ground.normalMap, ground.normalMap],
    groundRough: [fallback.ground.roughnessMap, ground.roughnessMap],
    rockColor: [fallback.rock.map],
    rockNormal: [fallback.rock.normalMap],
    rockRough: [fallback.rock.roughnessMap],
    cliffColor: [cliff.map],
    cliffNormal: [cliff.normalMap],
    cliffRough: [cliff.roughnessMap],
    basaltColor: [fallback.basalt.map],
    basaltNormal: [fallback.basalt.normalMap],
    basaltRough: [fallback.basalt.roughnessMap],
    barkColor: [bark.map],
    barkNormal: [bark.normalMap],
    canopyAlpha: [canopy],
    pineAlpha: [pine],
    shrubAlpha: [shrub],
    grassAlpha: [grass],
    roofColor: [roof],
    signAtlas: [signAtlas],
    atlasColor: [fallback.atlas],
    tirewallColor: [tirewall]
  };
  // Slice files that a desktop entry overrides are never downloaded or
  // uploaded at all. The manifest fetch decides, so slice loads start
  // only after it resolves; canvas fallbacks cover the gap either way.
  const sliceRoleByFile: Record<string, string> = {
    "asphalt-color.ktx2": "asphaltDetailColor",
    "asphalt-normal.webp": "asphaltDetailNormal",
    "asphalt-rough.webp": "asphaltDetailRough",
    "cliff-color.ktx2": "cliffColor",
    "cliff-normal.webp": "cliffNormal",
    "cliff-rough.webp": "cliffRough",
    "ground-color.webp": "groundColor",
    "ground-normal.webp": "groundNormal",
    "bark-color.ktx2": "barkColor",
    "bark-normal.webp": "barkNormal",
    "canopy-alpha.ktx2": "canopyAlpha",
    "pine-alpha.ktx2": "pineAlpha",
    "shrub-alpha.ktx2": "shrubAlpha",
    "grass-alpha.ktx2": "grassAlpha",
    "roof-color.webp": "roofColor",
    "tirewall-color.webp": "tirewallColor"
  };
  const desktopImageCache = new Map<string, Promise<HTMLImageElement | null>>();
  // One GPU copy per file. Rock and basalt roles, and the two
  // ground targets, share a decoded image but used to upload
  // it once per Texture object, about 64 MiB of duplicate
  // residency. Three dedupes GPU textures per Source plus
  // sampling state, so later roles adopt the first role
  // Source instead of minting their own.
  const desktopSourceCache = new Map<string, THREE.Texture["source"]>();
  const loadDesktopImage = (
    file: string,
    pack = "jp-v1"
  ): Promise<HTMLImageElement | null> => {
    const cacheKey = `${pack}/${file}`;
    let imagePromise = desktopImageCache.get(cacheKey);
    if (!imagePromise) {
      imagePromise = new Promise<HTMLImageElement | null>((resolveImage) => {
        loader.load(
          `${base}assets/${pack}/${file}`,
          (image) => resolveImage(image.image as HTMLImageElement),
          undefined,
          () => resolveImage(null)
        );
      });
      desktopImageCache.set(cacheKey, imagePromise);
    }
    return imagePromise;
  };

  // Build the task list once the manifest decides which slice
  // files are overridden, then run critical tasks at higher
  // concurrency and deferred tasks behind them. Ground layer
  // tasks register below before the runner starts, so both
  // sources share one priority order.
  const buildDesktopTasks = async (): Promise<void> => {
    let entries: Array<{ role: string; file: string; pack?: string; srgb?: boolean; repeat?: boolean }> = [];
    try {
      const response = await fetch(`${base}assets/jp-v1/manifest.json`, { cache: "force-cache" });
      if (response.ok) {
        const manifest = await response.json() as { assets?: typeof entries };
        entries = (manifest.assets ?? []).filter((entry) =>
          desktopTargets[entry.role] || entry.role === "skyHdri" || entry.file.endsWith(".hdr"));
      }
    } catch {
      entries = [];
    }
    const overridden = new Set(entries.map((entry) => entry.role));
    const sliceToLoad = sliceTasks.filter((task) => !overridden.has(sliceRoleByFile[task.file] ?? ""));
    for (const task of sliceToLoad) {
      // The shipped sign atlas is critical: spawn signage reads
      // it in the first frame. Any other slice file only loads
      // when the desktop pack is absent, and then it is the
      // surface itself, so it is critical too.
      addTask(`slice:${task.file}`, true, () => new Promise<void>((resolve) => {
        if (task.file.endsWith(".ktx2")) {
          void loadKtx2(`${base}assets/jp-v1/signs/${task.file}`).then((compressed) => {
            if (compressed) {
              applyCompressedTexture(task.texture, compressed, {
                srgb: true, repeat: false, anisotropy
              });
              loaded.push(task.file);
              queueUpload([task.texture], true, task.file);
            } else {
              fellBack.push(task.file);
            }
            resolve();
          });
          return;
        }
        loader.load(
          `${base}assets/jp-v1/signs/${task.file}`,
          (image) => {
            task.texture.dispose();
            task.texture.image = image.image as HTMLImageElement;
            task.texture.needsUpdate = true;
            loaded.push(task.file);
            queueUpload([task.texture], true, task.file);
            resolve();
          },
          undefined,
          () => {
            fellBack.push(task.file);
            resolve();
          }
        );
      }));
    }
    for (const entry of entries) {
      const critical = criticalRoles.has(entry.role);
      if (entry.role === "skyHdri" || entry.file.endsWith(".hdr")) {
        addTask(entry.role, critical, () => new Promise<void>((resolve) => {
          new HDRLoader().load(
            `${base}assets/${entry.pack ?? "jp-v1"}/${entry.file}`,
            (texture) => {
              texture.mapping = THREE.EquirectangularReflectionMapping;
              texture.colorSpace = THREE.LinearSRGBColorSpace;
              loaded.push(`${entry.pack ?? "jp-v1"}/${entry.file}`);
              // Find the sun texel so the sky dome and IBL can rotate
              // the photo sun onto the directional light azimuth.
              // Without this the HDRI sun sat east-southeast while
              // shadows fell from the west-southwest.
              let sunU: number | undefined;
              const image = texture.image as {
                data?: ArrayLike<number>; width?: number; height?: number;
              } | undefined;
              if (image?.data && image.width && image.height) {
                let best = -1;
                let bestX = 0;
                const stride = Math.max(1, Math.floor(image.width / 512));
                for (let y = 0; y < image.height; y += 2) {
                  for (let x = 0; x < image.width; x += stride) {
                    const i = (y * image.width + x) * 4;
                    const lum = image.data[i] + image.data[i + 1] + image.data[i + 2];
                    if (lum > best) { best = lum; bestX = x; }
                  }
                }
                sunU = (bestX + 0.5) / image.width;
              }
              if (typeof window !== "undefined") {
                window.dispatchEvent(new CustomEvent("arca-sky-hdri", {
                  detail: { texture, sunU }
                }));
              }
              resolve();
            },
            undefined,
            () => {
              fellBack.push(`${entry.pack ?? "jp-v1"}/${entry.file}`);
              resolve();
            }
          );
        }));
        continue;
      }
      addTask(entry.role, critical, async () => {
        if (entry.file.endsWith(".ktx2")) {
          const compressed = await loadKtx2(
            `${base}assets/${entry.pack ?? "jp-v1"}/${entry.file}`);
          if (compressed) {
            for (const texture of desktopTargets[entry.role]) {
              applyCompressedTexture(texture, compressed, {
                srgb: entry.srgb !== false,
                repeat: entry.repeat !== false,
                anisotropy
              });
              if (!all.includes(texture)) all.push(texture);
            }
            loaded.push(`${entry.pack ?? "jp-v1"}/${entry.file}`);
            queueUpload(desktopTargets[entry.role], critical, entry.role);
          } else {
            fellBack.push(`${entry.pack ?? "jp-v1"}/${entry.file}`);
          }
          return;
        }
        // Rock and basalt roles share the same rock-face files. Cache
        // the decoded image per file so duplicates neither download
        // nor decode twice; each role still gets its own texture.
        const imageElement = await loadDesktopImage(entry.file, entry.pack ?? "jp-v1");
        if (imageElement) {
          for (const texture of desktopTargets[entry.role]) {
            texture.dispose();
            const sourceKey = `${entry.pack ?? "jp-v1"}/${entry.file}`;
            const sharedSource = desktopSourceCache.get(sourceKey);
            if (sharedSource) {
              texture.source = sharedSource;
            } else {
              texture.image = imageElement;
              desktopSourceCache.set(sourceKey, texture.source);
            }
            texture.wrapS = entry.repeat === false ? THREE.ClampToEdgeWrapping : THREE.RepeatWrapping;
            texture.wrapT = entry.repeat === false ? THREE.ClampToEdgeWrapping : THREE.RepeatWrapping;
            texture.colorSpace = entry.srgb === false ? THREE.NoColorSpace : THREE.SRGBColorSpace;
            applyTextureSampling(texture, anisotropy);
            texture.needsUpdate = true;
            if (!all.includes(texture)) all.push(texture);
          }
          loaded.push(`${entry.pack ?? "jp-v1"}/${entry.file}`);
          queueUpload(desktopTargets[entry.role], critical, entry.role);
        } else {
          fellBack.push(`${entry.pack ?? "jp-v1"}/${entry.file}`);
        }
      });
    }
  };

  // Ground photographic layers (jp-v1/nature). Each texture starts on a
  // canvas or slice fallback image and swaps in place when its file
  // arrives, the same contract as the slice and desktop sets above,
  // so blend materials built at construction time never wait and a
  // missing pack degrades to the old single map read through the
  // same shader. Color maps carry height in alpha; normals linear.
  const groundLayer = (
    file: string,
    fallbackImage: CanvasImageSource,
    srgb: boolean
  ): THREE.Texture => {
    const texture: THREE.Texture = new THREE.Texture(fallbackImage as HTMLCanvasElement);
    texture.wrapS = THREE.RepeatWrapping;
    texture.wrapT = THREE.RepeatWrapping;
    applyTextureSampling(texture, anisotropy);
    texture.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    texture.needsUpdate = true;
    texture.name = `jp-v1/nature/${file}`;
    all.push(texture);
    // Ground blend layers are deferred detail: the critical
    // ground set already covers the garage read, and these
    // deferred layers swap in behind it in DEFERRED_TEXTURE_ORDER.
    addTask(`groundLayer:${file}`, false, () => new Promise<void>((resolve) => {
      if (file.endsWith(".ktx2")) {
        void loadKtx2(`${base}assets/jp-v1/nature/${file}`)
          .then((compressed) => {
            if (compressed) {
              applyCompressedTexture(texture, compressed, {
                srgb, repeat: true, anisotropy
              });
              loaded.push(`jp-v1/nature/${file}`);
              queueUpload([texture], false, `groundLayer:${file}`);
            } else {
              fellBack.push(`jp-v1/nature/${file}`);
            }
            resolve();
          });
        return;
      }
      loader.load(
        `${base}assets/jp-v1/nature/${file}`,
        (image) => {
          texture.dispose();
          texture.image = image.image as HTMLImageElement;
          texture.wrapS = THREE.RepeatWrapping;
          texture.wrapT = THREE.RepeatWrapping;
          texture.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
          applyTextureSampling(texture, anisotropy);
          texture.needsUpdate = true;
          loaded.push(`jp-v1/nature/${file}`);
          queueUpload([texture], false, `groundLayer:${file}`);
          resolve();
        },
        undefined,
        () => {
          fellBack.push(`jp-v1/nature/${file}`);
          resolve();
        }
      );
    }));
    return texture;
  };
  const groundLayers: GroundLayers = {
    grass: groundLayer("grass-color.ktx2", fallback.ground.map.image as HTMLCanvasElement, true),
    forest: groundLayer("forest-color.ktx2", fallback.ground.map.image as HTMLCanvasElement, true),
    dirt: groundLayer("dirt-color.ktx2", fallback.dirt.map.image as HTMLCanvasElement, true),
    scree: groundLayer("scree-color.ktx2", fallback.gravel.map.image as HTMLCanvasElement, true),
    cliff: groundLayer("cliff-color.ktx2", cliff.map.image as HTMLCanvasElement, true),
    concrete: groundLayer("concrete-color.ktx2", fallback.concrete.map.image as HTMLCanvasElement, true),
    grassNormal: groundLayer("grass-normal.webp", fallback.ground.normalMap.image as HTMLCanvasElement, false),
    forestNormal: groundLayer("forest-normal.webp", fallback.ground.normalMap.image as HTMLCanvasElement, false),
    cliffNormal: groundLayer("cliff-normal.webp", cliff.normalMap.image as HTMLCanvasElement, false),
    gravelNormal: groundLayer("gravel-normal.webp", fallback.gravel.normalMap.image as HTMLCanvasElement, false),
    sand: groundLayer("sand-color.ktx2", fallback.dirt.map.image as HTMLCanvasElement, true),
    sandNormal: groundLayer("sand-normal.webp", fallback.gravel.normalMap.image as HTMLCanvasElement, false),
    all: []
  };
  groundLayers.all = [
    groundLayers.grass, groundLayers.forest, groundLayers.dirt,
    groundLayers.scree, groundLayers.cliff, groundLayers.concrete,
    groundLayers.grassNormal, groundLayers.forestNormal,
    groundLayers.cliffNormal, groundLayers.gravelNormal,
    groundLayers.sand, groundLayers.sandNormal
  ];

  // Runner: manifest first (it decides the desktop task
  // list), then critical tasks six wide, then deferred three
  // wide in priority order. Deferred concurrency stays low so
  // detail streaming does not starve authored GLB waves or
  // the menu car on the same connection pool.
  const runTasks = async (
    list: TextureTask[],
    concurrency: number,
    label: string
  ): Promise<void> => {
    let next = 0;
    const workers = Array.from(
      { length: Math.min(concurrency, list.length) },
      async () => {
        while (next < list.length) {
          const task = list[next++];
          try {
            await task.run();
          } catch {
            // Each task already records its own fallback; a
            // rejected run must not stall the stream.
          }
          taskDone(task, label);
        }
      }
    );
    await Promise.all(workers);
  };
  const stream = (async () => {
    await buildDesktopTasks();
    const critical = tasks.filter((task) => task.critical);
    const deferred = tasks
      .filter((task) => !task.critical)
      .sort((a, b) => a.order - b.order);
    progressTotal = Math.max(1, critical.length);
    deferredTotal = deferred.length;
    reportProgress("desktop textures");
    await runTasks(critical, 6, "circuit textures");
    const criticalSnapshot = {
      loaded: [...loaded],
      fallback: [...fellBack]
    };
    await runTasks(deferred, 3, "detail textures");
    publishStreamDataset();
    return criticalSnapshot;
  })();
  const ready = stream.then(() => ({ loaded, fallback: fellBack }));
  const criticalReady = stream.then((snapshot) => snapshot);

  return {
    asphalt,
    cliff,
    ground,
    bark,
    canopy,
    pine,
    palm,
    shrub,
    grass,
    facade,
    roof,
    tirewall,
    signAtlas,
    groundLayers,
    all,
    ready,
    criticalReady
  };
}

// ---------------------------------------------------------------------------
// Ground photographic blend (asset cycle v2).
//
// Six CC0 photographic layers from public/assets/jp-v1/nature (grass,
// forest floor, dirt, scree, cliff strata, concrete; height in the
// color alpha channel) plus four detail normals, blended in one
// MeshStandardMaterial shader injection. Weights come from geometry
// slope, world height, macro noise, moisture, road distance, baked
// AO and layer bias (per-vertex aGround on gate geometry), and from
// vertex color read either as a register tint (gate overlay, slice
// skins) or as a biome decode (main terrain and shoulder apron,
// whose vertex colors are full surface colors). Cliff samples a
// triplanar dominant pair of planes so strata never stretch on
// risers. Grass and forest sample a second rotated scale mixed by
// macro noise against tiling. Wet flat low ground drops roughness
// into puddle sheen. Draw architecture is untouched: the same
// merged meshes carry a richer material.
//
// Usage: applyGroundBlend(material, sliceTextures.groundLayers,
// { kind: "ground", mode: "biome" }). The material keeps its lights,
// shadows, fog and env response. Its map, normalMap, roughnessMap
// and vertexColors are taken over by the blend; material.color is
// ignored because diffuse is authored in the shader. Geometry needs
// a color attribute (missing color reads as neutral) and, when
// options.data is set, a vec4 aGround attribute:
// x road distance in metres, y moisture 0..1, z baked AO, w layer
// bias (+1 scree lead, -1 planted lead).
// ---------------------------------------------------------------------------

export interface GroundLayers {
  grass: THREE.Texture;
  forest: THREE.Texture;
  dirt: THREE.Texture;
  scree: THREE.Texture;
  cliff: THREE.Texture;
  concrete: THREE.Texture;
  grassNormal: THREE.Texture;
  forestNormal: THREE.Texture;
  cliffNormal: THREE.Texture;
  gravelNormal: THREE.Texture;
  sand: THREE.Texture;
  sandNormal: THREE.Texture;
  all: THREE.Texture[];
}

export type GroundKind = "ground" | "cliff" | "dirt" | "basalt" | "dark";

export interface GroundBlendOptions {
  kind?: GroundKind;
  /** tint: vertex color is a register tint. biome: full surface color. */
  mode?: "tint" | "biome";
  /** Geometry carries the vec4 aGround attribute. */
  data?: boolean;
}

const GROUND_KIND_INDEX: Record<GroundKind, number> = {
  ground: 0, cliff: 1, dirt: 2, basalt: 3, dark: 4
};

// Base layer weights per kind: A grass/forest/dirt/scree,
// B cliff/concrete/moisture boost/puddle boost.
const GROUND_KIND_BASE: Record<GroundKind, [number[], number[]]> = {
  ground: [[1.25, 0.50, 0.10, 0.04], [0.0, 0.0, 0.0, 0.0]],
  cliff: [[0.06, 0.10, 0.08, 0.30], [1.25, 0.0, -0.10, 0.0]],
  dirt: [[0.20, 0.12, 1.0, 0.34], [0.0, 0.0, 0.05, 0.10]],
  basalt: [[0.03, 0.05, 0.10, 0.10], [0.15, 1.15, -0.15, 0.25]],
  dark: [[0.05, 0.55, 0.75, 0.12], [0.0, 0.0, 0.55, 0.80]]
};

const GROUND_VERTEX_DECL = /* glsl */`
#ifndef USE_COLOR
attribute vec3 color;
#endif
#if ARCA_GROUND_DATA
attribute vec4 aGround;
#endif
varying vec3 vArcaWorld;
varying vec3 vArcaNormal;
varying vec3 vArcaTint;
varying vec4 vArcaData;
`;

const GROUND_VERTEX_MAIN = /* glsl */`
#include <begin_vertex>
{
  vec4 arcaWorldPos = modelMatrix * vec4(transformed, 1.0);
  vec3 arcaWorldNormal = mat3(modelMatrix) * objectNormal;
  #ifdef USE_INSTANCING
    arcaWorldPos = modelMatrix * instanceMatrix * vec4(transformed, 1.0);
    arcaWorldNormal = mat3(modelMatrix) * mat3(instanceMatrix) * objectNormal;
  #endif
  vArcaWorld = arcaWorldPos.xyz;
  vArcaNormal = arcaWorldNormal;
  vArcaTint = color;
  #if ARCA_GROUND_DATA
    vArcaData = aGround;
  #else
    vArcaData = vec4(40.0, 0.45, 1.0, 0.0);
  #endif
}
`;

const GROUND_FRAGMENT_DECL = /* glsl */`
uniform sampler2D uArcaGrass;
uniform sampler2D uArcaForest;
uniform sampler2D uArcaDirt;
uniform sampler2D uArcaScree;
uniform sampler2D uArcaCliff;
uniform sampler2D uArcaConcrete;
uniform sampler2D uArcaGrassN;
uniform sampler2D uArcaForestN;
uniform sampler2D uArcaCliffN;
uniform sampler2D uArcaGravelN;
uniform sampler2D uArcaSand;
uniform sampler2D uArcaSandN;
uniform float uArcaKind;
uniform float uArcaMode;
uniform vec4 uArcaBaseA;
uniform vec4 uArcaBaseB;
varying vec3 vArcaWorld;
varying vec3 vArcaNormal;
varying vec3 vArcaTint;
varying vec4 vArcaData;
float arcaHash(vec2 p) {
  // Sin free hash: the blend evaluates noise several times per
  // pixel and software rasterizers pay full price for sin.
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}
float arcaNoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(arcaHash(i), arcaHash(i + vec2(1.0, 0.0)), f.x),
    mix(arcaHash(i + vec2(0.0, 1.0)), arcaHash(i + vec2(1.0, 1.0)), f.x),
    f.y);
}
float arcaFbm(vec2 p) {
  return arcaNoise(p) * 0.55 + arcaNoise(p * 2.13 + 5.2) * 0.30
    + arcaNoise(p * 4.41 + 9.7) * 0.15;
}
vec2 arcaRot(vec2 p) {
  return vec2(p.x * 0.798 - p.y * 0.603, p.x * 0.603 + p.y * 0.798);
}
`;

const GROUND_FRAGMENT_MAIN = /* glsl */`
float arcaRoughness = 0.95;
vec3 arcaTangentNormal = vec3(0.0, 0.0, 1.0);
vec3 arcaCliffNormalW = vec3(0.0, 1.0, 0.0);
float arcaCliffBlend = 0.0;
float arcaNormalStrength = 1.0;
{
  vec3 wp = vArcaWorld;
  vec3 gN = normalize(vArcaNormal);
  if (!gl_FrontFacing) gN = -gN;
  // Slope as grade (tan of face angle), not 1 - ny. The old form
  // read a 30 degree bank as slope 0.13, under every threshold, so
  // the whole hillside stayed one grass layer no matter how steep
  // it looked from the chase camera. Grade 0.58 is 30 degrees,
  // 1.0 is 45, 1.73 is 60.
  float slope = sqrt(max(1.0 - gN.y * gN.y, 0.0)) / max(gN.y, 0.18);
  float steep = smoothstep(0.30, 0.92, slope);
  float cliffness = smoothstep(0.85, 1.85, slope);
  float edge = clamp(fwidth(slope) * 2.6, 0.0, 1.0);
  float camDist = length(cameraPosition - wp);
  float nMacro = arcaFbm(wp.xz * 0.043 + 3.1);
  float nMid = arcaFbm(wp.xz * 0.145 + 7.7);
  float nFine = arcaNoise(wp.xz * 0.46 + 1.3);
  // Mid scale patch fields, 4 to 11 m features. This is the scale
  // the frame was missing: macro noise moved whole hillsides, the
  // photo tile repeats every 3 m, and nothing broke the slope into
  // soil, litter and grass patches at chase distance.
  float nPatch = arcaFbm(arcaRot(wp.xz) * 0.105 + 17.9);
  float nPatch2 = arcaFbm(wp.xz * 0.235 + 4.6);
  float farBlend = smoothstep(34.0, 125.0, camDist);
  float roadDist = vArcaData.x;
  float ao = clamp(vArcaData.z, 0.40, 1.05);
  float bias = vArcaData.w;
  float isBasalt = 1.0 - step(0.5, abs(uArcaKind - 3.0));
  float isDark = 1.0 - step(0.5, abs(uArcaKind - 4.0));

  vec3 tint = vArcaTint;
  float tintLum = dot(tint, vec3(0.3333));
  if (tintLum < 0.01) { tint = vec3(0.85); tintLum = 0.85; }
  vec3 tintOut;
  float greenReg = 0.0;
  float brownReg = 0.0;
  float paleReg = 0.0;
  float darkReg = 0.0;
  float grayReg = 0.0;
  if (uArcaMode > 0.5) {
    // Biome decode: vertex color is the authored surface color.
    greenReg = clamp((tint.g - max(tint.r, tint.b)) * 6.0, 0.0, 1.0);
    brownReg = clamp((tint.r - tint.b) * 5.0, 0.0, 1.0) * (1.0 - greenReg * 0.7);
    grayReg = clamp(1.0 - (max(tint.r, max(tint.g, tint.b))
      - min(tint.r, min(tint.g, tint.b))) * 9.0, 0.0, 1.0);
    darkReg = smoothstep(0.105, 0.035, tintLum);
    // Double tint audit: the photographic layers already carry the
    // biome hue and a baked AO grade. Multiplying a full authored
    // surface color on top squared the saturation and flattened
    // the photo detail into one green mass. Vertex color now only
    // steers hue at low strength and shade at reduced strength.
    vec3 hue = clamp(tint / max(tintLum, 0.02), vec3(0.68), vec3(1.32));
    tintOut = mix(vec3(1.0), hue, 0.20)
      * clamp(0.86 + tintLum * 0.55, 0.86, 1.04);
  } else {
    // Register tint: photo leads, vertex hue and shade steer it.
    // Same double tint fix as biome mode: palette tints were
    // authored as surface colors, so hue is normalized around
    // luminance before it touches the photograph.
    greenReg = clamp((tint.g - max(tint.r, tint.b)) * 3.0, 0.0, 1.0);
    brownReg = clamp((tint.r - tint.b) * 2.4, 0.0, 1.0);
    paleReg = clamp((tintLum - 0.82) * 3.0, 0.0, 1.0);
    darkReg = clamp((0.62 - tintLum) * 2.2, 0.0, 1.0);
    vec3 hue = clamp(tint / max(tintLum, 0.05), vec3(0.70), vec3(1.30));
    tintOut = mix(vec3(1.0), hue, 0.40)
      * clamp(0.70 + tintLum * 0.42, 0.70, 1.10);
  }

  float moisture = clamp(
    vArcaData.y + (nMacro - 0.5) * 0.52 + (nPatch - 0.5) * 0.34
    + smoothstep(7.0, 1.0, wp.y) * 0.18
    - steep * 0.30 + uArcaBaseB.z + darkReg * 0.18, 0.0, 1.0);

  vec4 wA = uArcaBaseA;
  vec4 wB = uArcaBaseB;
  // Patch registers: each mid scale field owns one surface break
  // so neighbouring patches read as different ground, not one
  // layer with a tint wobble. Litter owns wet patch cores, soil
  // owns dry patch cores, scree owns the steep patch fringe.
  float litterPatch = smoothstep(0.52, 0.78, nPatch + moisture * 0.22);
  float soilPatch = smoothstep(0.55, 0.82, nPatch2 + (0.5 - moisture) * 0.30);
  float rockPatch = smoothstep(0.58, 0.85, nPatch * 0.6 + nPatch2 * 0.4
    + steep * 0.28);
  // Forest floor where moisture, macro patch and canopy shade agree.
  wA.y *= 0.30 + moisture * 1.35 + nMacro * 0.55;
  wA.y += greenReg * darkReg * 0.55 + clamp(0.88 - ao, 0.0, 0.5) * 1.1
    + max(-bias, 0.0) * 0.45
    + litterPatch * (0.34 + farBlend * 0.30) * (1.0 - cliffness);
  // Grass holds flat to moderate, drained ground. Far away its
  // 3.2 m tile mips to flat green, so distance hands share to the
  // litter and soil patches whose contrast survives the mip chain.
  wA.x *= (1.0 - steep * 0.88) * (1.18 - moisture * 0.55)
    * (1.0 - farBlend * 0.34)
    * (1.0 - litterPatch * 0.45 - soilPatch * 0.38);
  wA.x += greenReg * (1.0 - darkReg) * 0.35 * (1.0 - steep)
    + max(-bias, 0.0) * 0.20;
  // Dry macro patches expose dirt through the grass.
  float dry = smoothstep(0.56, 0.82, nMacro + (0.5 - moisture) * 0.38);
  wA.z += dry * 0.18 * (1.0 - steep) + brownReg * 0.35
    + smoothstep(0.34, 0.85, slope) * (1.0 - cliffness) * 0.42
    + soilPatch * (0.30 + farBlend * 0.22) * (1.0 - cliffness);
  // Shoulder transition: dirt then scree toward the road edge,
  // feathered by noise so the band never rules a line.
  float shoulder = smoothstep(17.0, 11.0, roadDist + (nMid - 0.5) * 3.0)
    * (1.0 - isBasalt);
  wA.z += shoulder * 0.60;
  wA.w += smoothstep(12.5, 9.6, roadDist + (nFine - 0.5) * 1.6)
    * 0.40 * (1.0 - isBasalt);
  // Scree on mid slopes, convex breaks and talus bias.
  wA.w += steep * (1.0 - cliffness) * 0.85 + edge * 0.45
    + paleReg * brownReg * 0.55 + max(bias, 0.0) * 0.95
    + rockPatch * steep * 0.55;
  // Cliff strata take genuinely steep faces on every kind; basalt
  // retaining registers turn to jointed stone instead of concrete.
  wB.x += cliffness * 2.3 + steep * steep * 0.95 + isBasalt * steep * 1.5
    + rockPatch * cliffness * 0.8;
  wB.y *= (1.0 - steep * 0.92);
  wB.y += grayReg * smoothstep(5.0, 2.0, wp.y) * 1.9 * (1.0 - steep);
  wA.x *= (1.0 - isDark * 0.7);
  wA = max(wA, vec4(0.0));
  wB = max(wB, vec4(0.0));

  // Layer samples at registered physical tile sizes. Grass and
  // forest get a second rotated scale against tiling; cliff gets a
  // triplanar dominant pair so strata stay horizontal on risers.
  vec2 uvGrass = wp.xz / 3.2;
  vec4 sGrass = mix(
    texture2D(uArcaGrass, uvGrass),
    texture2D(uArcaGrass, arcaRot(wp.xz) * 0.116 + 0.37),
    smoothstep(0.36, 0.64, nMid));
  vec2 uvForest = wp.xz / 3.6;
  vec4 sForest = mix(
    texture2D(uArcaForest, uvForest),
    texture2D(uArcaForest, arcaRot(wp.xz) * 0.103 + 0.71),
    smoothstep(0.36, 0.64, nMacro));
  // Dirt, scree and concrete get the same rotated second scale as
  // grass and forest. They only lead on shoulders, talus and pads,
  // exactly where the eye rests, and one axis aligned tile there
  // read as a repeating stamp down the corridor.
  vec4 sDirt = mix(
    texture2D(uArcaDirt, wp.xz / 2.8),
    texture2D(uArcaDirt, arcaRot(wp.xz) * 0.128 + 0.53),
    smoothstep(0.36, 0.64, nPatch2));
  vec4 sScree = mix(
    texture2D(uArcaScree, wp.xz / 2.4),
    texture2D(uArcaScree, arcaRot(wp.xz) * 0.151 + 0.19),
    smoothstep(0.36, 0.64, nPatch));
  vec4 sConcrete = mix(
    texture2D(uArcaConcrete, wp.xz / 3.4),
    texture2D(uArcaConcrete, arcaRot(wp.xz) * 0.105 + 0.81),
    smoothstep(0.36, 0.64, nMid));
  vec3 axN = abs(gN);
  vec2 uvCliffSide = axN.x > axN.z ? vec2(wp.z, wp.y) / 2.9
    : vec2(wp.x, wp.y) / 2.9;
  float sideW = smoothstep(0.22, 0.58, max(axN.x, axN.z));
  vec4 sCliff = mix(
    texture2D(uArcaCliff, wp.xz / 2.9),
    texture2D(uArcaCliff, uvCliffSide),
    sideW);
  // Layer gains stay near neutral: the pack grade already baked
  // saturation and AO into the photographs, and vertex tint plus
  // these gains were the second and third green multiplies.
  sGrass.rgb *= vec3(0.95, 1.00, 0.90);
  sForest.rgb *= vec3(0.94, 0.99, 0.88);
  sDirt.rgb *= 1.00;
  sScree.rgb *= 1.06;
  sCliff.rgb *= 1.02;
  sConcrete.rgb *= 1.02;

  // Height sharpened blend: stones, leaves and strata lips keep
  // their silhouette through transitions instead of crossfade mush.
  wA.x *= exp((sGrass.a - 0.62) * 2.0);
  wA.y *= exp((sForest.a - 0.62) * 2.0);
  wA.z *= exp((sDirt.a - 0.62) * 2.0);
  wA.w *= exp((sScree.a - 0.62) * 2.0);
  wB.x *= exp((sCliff.a - 0.62) * 2.0);
  wB.y *= exp((sConcrete.a - 0.62) * 2.0);
  float wSum = max(wA.x + wA.y + wA.z + wA.w + wB.x + wB.y, 0.0001);
  vec4 nA = wA / wSum;
  vec2 nB = wB.xy / wSum;

  vec3 col = sGrass.rgb * nA.x + sForest.rgb * nA.y + sDirt.rgb * nA.z
    + sScree.rgb * nA.w + sCliff.rgb * nB.x + sConcrete.rgb * nB.y;
  // Shore sand is a real photographic register, not a tan vertex
  // lerp. It owns flat low ground and fades through patch noise so
  // the waterline never rules a straight color boundary.
  vec4 sSand = mix(
    texture2D(uArcaSand, wp.xz / 3.0),
    texture2D(uArcaSand, arcaRot(wp.xz) * 0.121 + 0.43),
    smoothstep(0.36, 0.64, nPatch));
  float sandW = smoothstep(2.35, 0.75, wp.y + (nPatch - 0.5) * 1.15)
    * (1.0 - steep) * (1.0 - isBasalt) * (1.0 - isDark);
  col = mix(col, sSand.rgb, clamp(sandW * 0.92, 0.0, 0.92));
  float rough = 0.96 * nA.x + 0.97 * nA.y + 0.94 * nA.z + 0.95 * nA.w
    + 0.93 * nB.x + 0.86 * nB.y;
  rough = mix(rough, 0.97, sandW);

  // Macro albedo variation and dry straw shift break the repeat at
  // chase distance where detail texels are long gone. Contrast
  // grows with distance instead of fading, because the mip chain
  // is already removing the photographic contrast there.
  col *= 0.84 + nMacro * 0.30;
  col *= 0.92 + nMid * 0.16;
  col *= 1.0 + (nPatch - 0.5) * (0.16 + farBlend * 0.22);
  col *= 1.0 + (nPatch2 - 0.5) * 0.10;
  col = mix(col, col * vec3(1.08, 1.00, 0.78), dry * 0.30 * nA.x);
  col = mix(col, col * vec3(0.88, 1.02, 0.84), litterPatch * 0.20);
  col = mix(col, col * vec3(1.10, 0.98, 0.80), soilPatch * 0.18);
  // Canopy dapple and leaf litter flecks under forest and shade.
  float dapple = arcaFbm(wp.xz * 0.30 + 13.7);
  col *= 1.0 - smoothstep(0.55, 0.86, dapple) * 0.26
    * clamp(nA.y + (0.92 - ao), 0.0, 1.0);
  float litter = smoothstep(0.70, 0.92, arcaNoise(wp.xz * 6.5 + 4.2))
    * smoothstep(46.0, 16.0, camDist);
  col = mix(col, vec3(0.20, 0.13, 0.06),
    litter * 0.45 * clamp(nA.y + (1.0 - ao) * 0.8, 0.0, 1.0));
  // Root and litter streaks run down the fall line on planted
  // slopes: dark organic lines the eye reads as drainage and root
  // structure between the photo patches.
  float streakAxis = abs(gN.x) > abs(gN.z) ? wp.z : wp.x;
  float streak = smoothstep(0.68, 0.92,
    arcaNoise(vec2(streakAxis * 1.35, wp.y * 0.16) + 9.1));
  col *= 1.0 - streak * 0.20 * steep * (1.0 - cliffness)
    * clamp(nA.x + nA.y + moisture * 0.5, 0.0, 1.0);
  // Strata seams and fracture moss on the cliff register.
  float seamD = min(fract(wp.y / 0.85 + nMid * 0.30),
    1.0 - fract(wp.y / 0.85 + nMid * 0.30)) * 0.85;
  col *= 1.0 - smoothstep(0.055, 0.012, seamD) * 0.20 * nB.x;
  float crack = smoothstep(0.58, 0.36, sCliff.a);
  col = mix(col, col * vec3(0.55, 0.82, 0.50),
    crack * moisture * 0.50 * nB.x);
  // Concrete slab joints on flat apron, block courses on steep
  // basalt retaining faces.
  vec2 slabD = vec2(
    min(fract(wp.x / 4.6), 1.0 - fract(wp.x / 4.6)) * 4.6,
    min(fract(wp.z / 4.6), 1.0 - fract(wp.z / 4.6)) * 4.6);
  col *= 1.0 - smoothstep(0.040, 0.010, min(slabD.x, slabD.y))
    * 0.30 * nB.y * (1.0 - steep);
  float courseD = min(fract(wp.y / 0.55), 1.0 - fract(wp.y / 0.55)) * 0.55;
  float axisCoord = axN.x > axN.z ? wp.z : wp.x;
  float rowOff = mod(floor(wp.y / 0.55), 2.0) * 0.55;
  float blockD = min(fract((axisCoord + rowOff) / 1.1),
    1.0 - fract((axisCoord + rowOff) / 1.1)) * 1.1;
  float wallJoint = max(smoothstep(0.030, 0.008, courseD),
    smoothstep(0.025, 0.008, blockD));
  col *= 1.0 - wallJoint * 0.40 * isBasalt * steep;
  col = mix(col, col * vec3(0.60, 0.85, 0.55),
    wallJoint * moisture * 0.35 * isBasalt * steep);
  // Contact and drainage darkening, baked AO, wet soil.
  col *= ao;
  col *= 1.0 - smoothstep(1.3, 0.25, abs(roadDist - 10.9)) * 0.12
    * (1.0 - isBasalt);
  col *= 1.0 - moisture * 0.10;
  col *= 1.0 - edge * 0.10;
  rough -= moisture * 0.12;
  // Puddles pool on wet flat low ground and in dark channels.
  float pool = smoothstep(0.70, 0.90,
      moisture + (nMid - 0.5) * 0.34 + uArcaBaseB.w * 0.22)
    * (1.0 - steep) * smoothstep(10.0, 3.5, wp.y + isDark * -4.0);
  col *= 1.0 - pool * 0.36;
  rough = mix(rough, 0.12, pool * 0.85);

  // Detail normals at registered scale, weighted like the color.
  vec3 nGrass = texture2D(uArcaGrassN, uvGrass).rgb * 2.0 - 1.0;
  vec3 nForest = texture2D(uArcaForestN, uvForest).rgb * 2.0 - 1.0;
  vec3 nGravel = texture2D(uArcaGravelN, wp.xz / 2.4).rgb * 2.0 - 1.0;
  vec3 nCliff = texture2D(uArcaCliffN, uvCliffSide).rgb * 2.0 - 1.0;
  float detailFade = smoothstep(72.0, 22.0, camDist);
  vec3 nDetail = texture2D(uArcaGrassN, arcaRot(wp.xz) / 0.85).rgb
    * 2.0 - 1.0;
  // Mid scale normal from the forest map at 1.9 m, patch weighted,
  // so relief shading survives past the detail fade instead of the
  // slope going lambert flat at exactly chase distance.
  vec3 nMidNormal = texture2D(uArcaForestN, arcaRot(wp.xz) / 1.9 + 0.31).rgb
    * 2.0 - 1.0;
  vec3 nSand = texture2D(uArcaSandN, wp.xz / 3.0).rgb * 2.0 - 1.0;
  vec2 perturbXY = nSand.xy * (sandW * 0.75)
    + nGrass.xy * (nA.x * 0.85 * (1.0 - sandW))
    + nForest.xy * (nA.y * 0.90)
    + nGravel.xy * ((nA.z + nA.w) * 1.0 + nB.y * 0.35)
    + nDetail.xy * (0.38 * detailFade * (nA.x + nA.y * 0.6))
    + nMidNormal.xy * (0.34 * (0.35 + litterPatch * 0.65)
      * (nA.x + nA.y) * (1.0 - farBlend * 0.45));
  arcaTangentNormal = normalize(vec3(perturbXY, 1.0));
  // Cliff normal in world space from its dominant plane axes.
  vec3 cliffAxisU = axN.x > axN.z ? vec3(0.0, 0.0, sign(gN.x))
    : vec3(sign(gN.z), 0.0, 0.0);
  vec3 cliffAxisN = axN.x > axN.z ? vec3(sign(gN.x), 0.0, 0.0)
    : vec3(0.0, 0.0, sign(gN.z));
  arcaCliffNormalW = normalize(
    cliffAxisU * (nCliff.x * 1.15)
    + vec3(0.0, 1.0, 0.0) * (nCliff.y * 1.15)
    + cliffAxisN * max(nCliff.z, 0.25));
  arcaCliffBlend = clamp(nB.x * sideW * 1.15, 0.0, 0.92);
  arcaNormalStrength = mix(1.05, 0.62, smoothstep(60.0, 230.0, camDist))
    * (1.0 - pool * 0.72);
  arcaRoughness = clamp(rough, 0.05, 1.0);
  vec3 graded = col * tintOut;
  float gradedLum = dot(graded, vec3(0.3333));
  float gradedMax = max(graded.r, max(graded.g, graded.b));
  float gradedMin = min(graded.r, min(graded.g, graded.b));
  float gradedSat = gradedMax > 0.001
    ? (gradedMax - gradedMin) / gradedMax : 0.0;
  graded = mix(graded, vec3(gradedLum),
    smoothstep(0.52, 0.78, gradedSat) * 0.42);
  diffuseColor.rgb = graded;
}
`;

const GROUND_NORMAL_MAIN = /* glsl */`
{
  vec3 q0 = dFdx(vArcaWorld);
  vec3 q1 = dFdy(vArcaWorld);
  vec2 st0 = dFdx(vArcaWorld.xz);
  vec2 st1 = dFdy(vArcaWorld.xz);
  vec3 gNw = normalize(vArcaNormal);
  if (!gl_FrontFacing) gNw = -gNw;
  vec3 q1perp = cross(q1, gNw);
  vec3 q0perp = cross(gNw, q0);
  vec3 tVec = q1perp * st0.x + q0perp * st1.x;
  vec3 bVec = q1perp * st0.y + q0perp * st1.y;
  float det = max(dot(tVec, tVec), dot(bVec, bVec));
  float invDet = det == 0.0 ? 0.0 : inversesqrt(det);
  vec3 perturb = arcaTangentNormal;
  perturb.xy *= arcaNormalStrength;
  vec3 worldNormal = normalize(
    tVec * (perturb.x * invDet)
    + bVec * (perturb.y * invDet)
    + gNw * perturb.z);
  worldNormal = normalize(mix(worldNormal,
    normalize(mix(gNw, arcaCliffNormalW, arcaNormalStrength)),
    arcaCliffBlend));
  normal = normalize((viewMatrix * vec4(worldNormal, 0.0)).xyz);
}
`;

/**
 * Dress a MeshStandardMaterial with the photographic ground blend.
 * Safe to call once at construction, before first render. The same
 * layer textures can back any number of materials; kind and mode
 * select the register. See the section comment for the contract.
 */
export function applyGroundBlend(
  material: THREE.MeshStandardMaterial,
  layers: GroundLayers,
  options: GroundBlendOptions = {}
): void {
  const kind = options.kind ?? "ground";
  const mode = options.mode ?? "tint";
  const data = options.data ?? false;
  material.map = null;
  material.normalMap = null;
  material.roughnessMap = null;
  material.vertexColors = false;
  material.color.setRGB(1, 1, 1);
  material.defines = {
    ...(material.defines ?? {}),
    ARCA_GROUND_DATA: data ? 1 : 0
  };
  const [baseA, baseB] = GROUND_KIND_BASE[kind];
  material.onBeforeCompile = (shader) => {
    shader.uniforms.uArcaGrass = { value: layers.grass };
    shader.uniforms.uArcaForest = { value: layers.forest };
    shader.uniforms.uArcaDirt = { value: layers.dirt };
    shader.uniforms.uArcaScree = { value: layers.scree };
    shader.uniforms.uArcaCliff = { value: layers.cliff };
    shader.uniforms.uArcaConcrete = { value: layers.concrete };
    shader.uniforms.uArcaGrassN = { value: layers.grassNormal };
    shader.uniforms.uArcaForestN = { value: layers.forestNormal };
    shader.uniforms.uArcaCliffN = { value: layers.cliffNormal };
    shader.uniforms.uArcaGravelN = { value: layers.gravelNormal };
    shader.uniforms.uArcaSand = { value: layers.sand };
    shader.uniforms.uArcaSandN = { value: layers.sandNormal };
    shader.uniforms.uArcaKind = { value: GROUND_KIND_INDEX[kind] };
    shader.uniforms.uArcaMode = { value: mode === "biome" ? 1 : 0 };
    shader.uniforms.uArcaBaseA = { value: new THREE.Vector4(...baseA) };
    shader.uniforms.uArcaBaseB = { value: new THREE.Vector4(...baseB) };
    shader.vertexShader = shader.vertexShader
      .replace("#include <common>", `#include <common>\n${GROUND_VERTEX_DECL}`)
      .replace("#include <begin_vertex>", GROUND_VERTEX_MAIN);
    shader.fragmentShader = shader.fragmentShader
      .replace("#include <common>", `#include <common>\n${GROUND_FRAGMENT_DECL}`)
      .replace("#include <map_fragment>", GROUND_FRAGMENT_MAIN)
      .replace("#include <roughnessmap_fragment>",
        "float roughnessFactor = arcaRoughness;")
      .replace("#include <normal_fragment_maps>", GROUND_NORMAL_MAIN);
  };
  material.customProgramCacheKey = () =>
    `arca-ground-v4-${kind}-${mode}-${data ? 1 : 0}`;
  material.needsUpdate = true;
}
