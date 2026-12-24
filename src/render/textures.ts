import * as THREE from "three";

// Original procedural canvas textures for Karang Selatan. Every surface set
// carries a color map, a roughness map and a normal map derived from a
// painted height field, so asphalt aggregate, basalt columns, roof tiles and
// gravel stones catch the late afternoon sun instead of reading as flat fill.

export interface SurfaceSet {
  map: THREE.CanvasTexture;
  roughnessMap: THREE.CanvasTexture;
  normalMap: THREE.CanvasTexture;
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

function toTexture(canvas: HTMLCanvasElement, srgb: boolean, anisotropy: number): THREE.CanvasTexture {
  const texture = new THREE.CanvasTexture(canvas);
  texture.wrapS = THREE.RepeatWrapping;
  texture.wrapT = THREE.RepeatWrapping;
  texture.generateMipmaps = true;
  texture.minFilter = THREE.LinearMipmapLinearFilter;
  texture.magFilter = THREE.LinearFilter;
  texture.anisotropy = anisotropy;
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

// Painted road furniture shared by asphalt and concrete. The road ribbon maps
// u across 14.8 m, so the paved edge lines sit at u 0.125 and 0.875 and the
// wheel polish bands near u 0.385 and 0.615. v tiles every 12 m of travel.
function paintRoadMarkings(p: Painter, lineColor: string, dashColor: string): void {
  const s = p.size;
  p.c.fillStyle = "rgba(12,13,14,0.20)";
  p.c.fillRect(s * 0.335, 0, s * 0.10, s);
  p.c.fillRect(s * 0.565, 0, s * 0.10, s);
  p.r.fillStyle = "rgba(70,70,70,0.55)";
  p.r.fillRect(s * 0.335, 0, s * 0.10, s);
  p.r.fillRect(s * 0.565, 0, s * 0.10, s);
  // Gravel shoulders outside the paint.
  p.c.fillStyle = "#8a7558";
  p.c.fillRect(0, 0, s * 0.115, s);
  p.c.fillRect(s * 0.885, 0, s * 0.115, s);
  speckle(p, 900, ["#a68d68", "#77644c", "#bfa57c", "#5f5142"], 1, 3.2, [0, 0, s * 0.115, s]);
  speckle(p, 900, ["#a68d68", "#77644c", "#bfa57c", "#5f5142"], 1, 3.2, [s * 0.885, 0, s * 0.115, s]);
  // Worn solid edge lines.
  p.c.fillStyle = lineColor;
  p.c.fillRect(s * 0.118, 0, s * 0.014, s);
  p.c.fillRect(s * 0.868, 0, s * 0.014, s);
  // Center dashes, two per tile.
  p.c.fillStyle = dashColor;
  p.c.fillRect(s * 0.493, s * 0.04, s * 0.014, s * 0.34);
  p.c.fillRect(s * 0.493, s * 0.54, s * 0.014, s * 0.34);
  // Wear: knock the paint back with surface colored flecks.
  p.c.globalAlpha = 0.5;
  speckle(p, 500, ["#3c3f42", "#55534c"], 0.8, 2.2, [s * 0.11, 0, s * 0.03, s]);
  speckle(p, 500, ["#3c3f42", "#55534c"], 0.8, 2.2, [s * 0.86, 0, s * 0.03, s]);
  speckle(p, 260, ["#3c3f42", "#55534c"], 0.8, 2.0, [s * 0.485, 0, s * 0.03, s]);
  p.c.globalAlpha = 1;
}

function buildAsphalt(anisotropy: number): SurfaceSet {
  return surfaceSet(512, 1101, anisotropy, 1.6, (p) => {
    p.c.fillStyle = "#3b3e41";
    p.c.fillRect(0, 0, p.size, p.size);
    blotches(p, 26, "rgba(24,25,27,0.35)", 40, 130);
    blotches(p, 18, "rgba(96,94,88,0.20)", 30, 90);
    speckle(p, 5200, ["#44474a", "#33363a", "#4e5050", "#57544c", "#2c2f33"], 0.6, 1.6);
    // Tar seams wandering along the direction of travel.
    p.c.strokeStyle = "rgba(18,19,20,0.55)";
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
    paintRoadMarkings(p, "#ddd6c2", "#e3c26a");
  });
}

function buildConcrete(anisotropy: number): SurfaceSet {
  return surfaceSet(512, 2202, anisotropy, 1.2, (p) => {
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
    paintRoadMarkings(p, "#e6dfca", "#e8e2d0");
  });
}

function buildGravel(anisotropy: number): SurfaceSet {
  return surfaceSet(512, 3303, anisotropy, 2.6, (p) => {
    p.c.fillStyle = "#8d795c";
    p.c.fillRect(0, 0, p.size, p.size);
    blotches(p, 20, "rgba(104,86,62,0.35)", 40, 120);
    // Packed wheel lines with a loose crown between them.
    p.c.fillStyle = "rgba(96,80,58,0.55)";
    p.c.fillRect(p.size * 0.32, 0, p.size * 0.13, p.size);
    p.c.fillRect(p.size * 0.55, 0, p.size * 0.13, p.size);
    p.h.fillStyle = "rgba(70,70,70,0.6)";
    p.h.fillRect(p.size * 0.32, 0, p.size * 0.13, p.size);
    p.h.fillRect(p.size * 0.55, 0, p.size * 0.13, p.size);
    speckle(p, 5200, ["#b49b72", "#77644c", "#c9b183", "#5f5142", "#9c8663", "#6d6a63"], 1.2, 4.2);
    speckle(p, 700, ["#d8c49a", "#4e4234"], 2.5, 5.5);
    // Faint white edge stones instead of paint.
    speckle(p, 420, ["#ddd6c2", "#c9c0a8"], 1.6, 3.4, [p.size * 0.105, 0, p.size * 0.035, p.size]);
    speckle(p, 420, ["#ddd6c2", "#c9c0a8"], 1.6, 3.4, [p.size * 0.86, 0, p.size * 0.035, p.size]);
  });
}

function buildDirt(anisotropy: number): SurfaceSet {
  return surfaceSet(512, 4404, anisotropy, 2.2, (p) => {
    p.c.fillStyle = "#7d5f42";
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
    speckle(p, 4200, ["#8f7050", "#684c34", "#a3805c", "#54402c", "#77644c"], 1, 3.6);
    // Grass flecks creeping in from the edges.
    speckle(p, 900, ["#5d7440", "#6d8548", "#4c6338"], 1, 3, [0, 0, p.size * 0.13, p.size]);
    speckle(p, 900, ["#5d7440", "#6d8548", "#4c6338"], 1, 3, [p.size * 0.87, 0, p.size * 0.13, p.size]);
  });
}

function buildGround(anisotropy: number): SurfaceSet {
  // Mostly luminance detail; biome color comes from terrain vertex colors.
  return surfaceSet(512, 5505, anisotropy, 1.8, (p) => {
    p.c.fillStyle = "#b9bfae";
    p.c.fillRect(0, 0, p.size, p.size);
    blotches(p, 30, "rgba(140,150,120,0.35)", 40, 130);
    blotches(p, 20, "rgba(210,205,180,0.30)", 30, 100);
    speckle(p, 6000, ["#9aa58c", "#cdd2bd", "#8a9478", "#e2e0cc"], 0.8, 2.6);
    // Short blade strokes.
    for (let i = 0; i < 2600; i++) {
      const x = p.rng() * p.size;
      const y = p.rng() * p.size;
      const len = 3 + p.rng() * 6;
      const lean = (p.rng() - 0.5) * 4;
      p.c.strokeStyle = p.rng() < 0.5 ? "rgba(110,125,92,0.7)" : "rgba(190,198,168,0.7)";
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
  return surfaceSet(512, 6606, anisotropy, 3.0, (p) => {
    p.c.fillStyle = "#6b6259";
    p.c.fillRect(0, 0, p.size, p.size);
    // Volcanic strata bands, slightly diagonal, wrapping in v.
    const bands = ["#5d554d", "#776c60", "#4e4841", "#83766a", "#655a4e", "#57504a"];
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
    speckle(p, 5200, ["#7d7266", "#4a443e", "#8d8072", "#3e3a35"], 1, 3.4);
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
    speckle(p, 800, ["#5d7440", "#71855a", "#a8b08a"], 1.4, 4, [0, p.size * 0.55, p.size, p.size * 0.45]);
  });
}

function buildBasalt(anisotropy: number): SurfaceSet {
  // Columnar basalt block wall for retaining faces and quay edges.
  return surfaceSet(512, 7707, anisotropy, 3.4, (p) => {
    p.c.fillStyle = "#3f3b37";
    p.c.fillRect(0, 0, p.size, p.size);
    const rows = 5;
    const rowH = p.size / rows;
    for (let row = 0; row < rows; row++) {
      let x = row % 2 ? -40 : 0;
      while (x < p.size) {
        const w = 62 + p.rng() * 58;
        const tone = 74 + Math.floor(p.rng() * 34);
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
  const [canvas, ctx] = makeCanvas(ATLAS_SIZE, ATLAS_SIZE);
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
    ctx.fillStyle = "#f0b45c";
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
    ctx.fillStyle = "#17333d";
    ctx.fillRect(c.x, c.y, c.w, c.h);
    ctx.strokeStyle = "#f2e7c9";
    ctx.lineWidth = 6;
    ctx.strokeRect(c.x + 5, c.y + 5, c.w - 10, c.h - 10);
    ctx.strokeStyle = "#ffb454";
    ctx.lineWidth = 17;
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
        ctx.fillStyle = (i + j) % 2 ? "#191b1d" : "#ece7d8";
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
  const asphalt = buildAsphalt(anisotropy);
  const concrete = buildConcrete(anisotropy);
  const gravel = buildGravel(anisotropy);
  const dirt = buildDirt(anisotropy);
  const ground = buildGround(anisotropy);
  const rock = buildRock(anisotropy);
  const basalt = buildBasalt(anisotropy);
  const { texture: atlas, cells } = buildAtlas(anisotropy);
  const patch = buildPatch(anisotropy);
  const crack = buildCrack(anisotropy);
  const all: THREE.Texture[] = [atlas, patch, crack];
  for (const set of [asphalt, concrete, gravel, dirt, ground, rock, basalt]) {
    all.push(set.map, set.roughnessMap, set.normalMap);
  }
  return { asphalt, concrete, gravel, dirt, ground, rock, basalt, atlas, cells, patch, crack, all };
}

// Equirectangular gradient with a warm sun blob, used as the scene
// environment so car paint and puddles pick up sky and horizon color.
export function buildEnvironmentTexture(): THREE.CanvasTexture {
  const [canvas, ctx] = makeCanvas(512, 256);
  const grad = ctx.createLinearGradient(0, 0, 0, 256);
  grad.addColorStop(0, "#4d84ad");
  grad.addColorStop(0.38, "#9fc3d4");
  grad.addColorStop(0.52, "#f2d9a8");
  grad.addColorStop(0.56, "#c9b98f");
  grad.addColorStop(0.72, "#5d6b4c");
  grad.addColorStop(1, "#33392c");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 512, 256);
  // Sun sits west-southwest, matching the directional light azimuth.
  const sunX = 512 * 0.86;
  const sunY = 256 * 0.40;
  const glow = ctx.createRadialGradient(sunX, sunY, 0, sunX, sunY, 130);
  glow.addColorStop(0, "rgba(255,240,205,1)");
  glow.addColorStop(0.12, "rgba(255,214,150,0.85)");
  glow.addColorStop(1, "rgba(255,190,110,0)");
  ctx.fillStyle = glow;
  ctx.fillRect(0, 0, 512, 256);
  // Sea sheen band opposite the hills.
  const sea = ctx.createLinearGradient(0, 128, 0, 168);
  sea.addColorStop(0, "rgba(90,150,165,0.55)");
  sea.addColorStop(1, "rgba(90,150,165,0)");
  ctx.fillStyle = sea;
  ctx.fillRect(0, 128, 512, 40);
  const texture = new THREE.CanvasTexture(canvas);
  texture.mapping = THREE.EquirectangularReflectionMapping;
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.generateMipmaps = true;
  texture.minFilter = THREE.LinearMipmapLinearFilter;
  return texture;
}
