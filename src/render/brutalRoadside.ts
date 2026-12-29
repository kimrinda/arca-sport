import * as THREE from "three";
import {
  MOUNTAIN_PASS,
  TRACK_LENGTH,
  TRACK_SAMPLES,
  mountainPassCliffSide,
  sampleAtDistance,
  type TrackSample
} from "../sim/track.js";
import { inRoadReliefCorridor } from "./roadRelief.js";

// Roadside rebuild for the authored gate corridors: continuous W beam
// guardrail ribbon, grounded posts with blockouts and bolt heads,
// reflectors, turned down end terminals, rumble shoulder strip, wet
// drainage line with culverts, chevron boards, tire wall at the sharp
// corners, road wear decals, plus the original scatter dressing.
// Everything is original procedural geometry and canvas texture work,
// deterministic from the spline, merged or instanced per regional chunk
// so frustum culling keeps the visible draw count bounded.
//
// Why a ribbon and not instanced panels: the old panel instances were
// yaw only, stepped two samples (2.676 m) with a 2.74 m panel. On the
// coffee grade each step rises about 0.29 m against a 0.36 m tall beam,
// so panels stair stepped a full beam height per segment. The outside
// of a curve stretches the rail arc to 2.676 * (1 + curvature * offset),
// up to 3.89 m at fraction 0.924, leaving metre wide gaps no fixed
// panel length can close without stacking on the inside. Instance
// height also extrapolated road bank to the rail offset, which put the
// coffee right rail a median 0.98 m above the terrain at its line and
// buried the left rail to a median top height of 0.03 m. The ribbon
// follows the smoothed shoulder surface at the rail line, pitches with
// the grade, and has no segment ends to gap, stack or bench.
//
// Integration contract: this module owns the guardrail inside
// GUARDRAIL_CONTINUOUS_RANGES. The coordinator must suppress the old
// instanced panels from world.ts buildBarriersAndSigns inside those
// ranges, or the two rails will overlap. Outside the ranges the old
// panels continue and meet this ribbon at butt joints.

export const GUARDRAIL_CONTINUOUS_RANGES: Array<[number, number]> = [
  [MOUNTAIN_PASS.startFraction, MOUNTAIN_PASS.endFraction],
  [0.90, 1.15]
];

export interface BrutalRoadsideOptions {
  quality: string;
  heightAt: (x: number, z: number) => number;
  roadHeightAt: (sample: TrackSample, offset: number) => number;
}

export interface BrutalRoadsideStats {
  instances: number;
  trianglesEstimate: number;
  draws: number;
  railMeters: number;
  railRuns: number;
  posts: number;
  reflectors: number;
  boltHeads: number;
  terminals: number;
  chevrons: number;
  tireStacks: number;
  culverts: number;
  wearDecals: number;
  textureBytes: number;
  chunkDraws: number;
  quality: string;
  colliders: number;
  visibleDraws: number;
  visibleTriangles: number;
  shadowDraws: number;
}

export type BrutalRoadsideCollider =
  | { kind: "circle"; x: number; z: number; radius: number; tag: string }
  | { kind: "segment"; ax: number; az: number; bx: number; bz: number;
      radius: number; tag: string };

const SAMPLE_COUNT = TRACK_SAMPLES.length;
const SAMPLE_SPACING = TRACK_LENGTH / SAMPLE_COUNT;

function rng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state * 1664525 + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function smoothstep(a: number, b: number, v: number): number {
  const t = clamp((v - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
}

function hash2(x: number, y: number): number {
  const s = Math.sin(x * 127.1 + y * 311.7) * 43758.5453;
  return s - Math.floor(s);
}

function valueNoise(x: number, y: number): number {
  const xi = Math.floor(x);
  const yi = Math.floor(y);
  const xf = x - xi;
  const yf = y - yi;
  const u = xf * xf * (3 - 2 * xf);
  const v = yf * yf * (3 - 2 * yf);
  return lerp(
    lerp(hash2(xi, yi), hash2(xi + 1, yi), u),
    lerp(hash2(xi, yi + 1), hash2(xi + 1, yi + 1), u),
    v
  );
}

function wrapIndex(index: number): number {
  return ((index % SAMPLE_COUNT) + SAMPLE_COUNT) % SAMPLE_COUNT;
}

function sampleAtFraction(fraction: number): TrackSample {
  const wrapped = ((fraction % 1) + 1) % 1;
  return TRACK_SAMPLES[Math.floor(wrapped * SAMPLE_COUNT) % SAMPLE_COUNT];
}

function inRanges(fraction: number, ranges: Array<[number, number]>): boolean {
  for (const [start, end] of ranges) {
    const f = fraction < start - 0.5 ? fraction + 1 : fraction;
    if (f >= start && f < end) return true;
  }
  return false;
}

// ---------------------------------------------------------------------------
// Procedural canvas textures. Original artwork drawn in code, so the
// download cost is zero and the licence ledger needs no new entry.
// ---------------------------------------------------------------------------

interface RoadsideTextures {
  galvanized: THREE.Texture | null;
  galvanizedRough: THREE.Texture | null;
  wearAtlas: THREE.Texture | null;
  chevron: THREE.Texture | null;
  shoulder: THREE.Texture | null;
  bytes: number;
}

function makeCanvas(w: number, h: number): [HTMLCanvasElement, CanvasRenderingContext2D] | null {
  if (typeof document === "undefined") return null;
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  return [canvas, ctx];
}

function toTexture(
  canvas: HTMLCanvasElement,
  srgb: boolean,
  repeat: boolean,
  anisotropy: number
): THREE.Texture {
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  texture.wrapS = repeat ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
  texture.wrapT = repeat ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
  texture.anisotropy = anisotropy;
  texture.generateMipmaps = true;
  texture.minFilter = THREE.LinearMipmapLinearFilter;
  return texture;
}

function buildTextures(scale: number, anisotropy: number): RoadsideTextures {
  const random = rng(424242);
  let bytes = 0;
  const account = (w: number, h: number): void => {
    bytes += Math.round(w * h * 4 * 1.333);
  };

  // Galvanized steel: spangle crystals, vertical weather streaks, rust
  // weep along the bottom edge, scratches, one dark splice seam at the
  // panel joint (u wraps every 3.81 m of rail).
  let galvanized: THREE.Texture | null = null;
  let galvanizedRough: THREE.Texture | null = null;
  {
    const w = Math.max(64, Math.round(512 * scale));
    const h = Math.max(32, Math.round(256 * scale));
    const made = makeCanvas(w, h);
    if (made) {
      const [canvas, c] = made;
      c.fillStyle = "#969da0";
      c.fillRect(0, 0, w, h);
      for (let i = 0; i < 900; i++) {
        const x = random() * w;
        const y = random() * h;
        const r = (3 + random() * 13) * scale + 1;
        const tone = 138 + Math.floor(random() * 52);
        c.fillStyle = `rgba(${tone},${tone + 5},${tone + 8},${0.16 + random() * 0.22})`;
        c.beginPath();
        const sides = 5 + Math.floor(random() * 3);
        for (let k = 0; k < sides; k++) {
          const a = (k / sides) * Math.PI * 2 + random() * 0.5;
          const px = x + Math.cos(a) * r;
          const py = y + Math.sin(a) * r * 0.72;
          if (k === 0) c.moveTo(px, py); else c.lineTo(px, py);
        }
        c.closePath();
        c.fill();
      }
      for (let i = 0; i < 130; i++) {
        const x = random() * w;
        const len = h * (0.25 + random() * 0.75);
        const dark = random() < 0.62;
        c.fillStyle = dark ? "rgba(72,76,78,0.13)" : "rgba(196,202,204,0.12)";
        c.fillRect(x, random() * h * 0.3, 1 + random() * 2.4 * scale, len);
      }
      // Road grime and rust weep near the bottom edge (v near 1 in
      // canvas space is the beam bottom after the flip).
      const grime = c.createLinearGradient(0, h * 0.72, 0, h);
      grime.addColorStop(0, "rgba(88,78,64,0)");
      grime.addColorStop(1, "rgba(96,72,50,0.42)");
      c.fillStyle = grime;
      c.fillRect(0, h * 0.72, w, h * 0.28);
      for (let i = 0; i < 46; i++) {
        const x = random() * w;
        c.fillStyle = `rgba(122,78,44,${0.12 + random() * 0.25})`;
        c.fillRect(x, h * (0.8 + random() * 0.12), 1.5 + random() * 3 * scale, h * 0.2);
      }
      for (let i = 0; i < 26; i++) {
        c.strokeStyle = `rgba(210,214,216,${0.18 + random() * 0.3})`;
        c.lineWidth = 0.8 + random();
        const x = random() * w;
        const y = random() * h;
        c.beginPath();
        c.moveTo(x, y);
        c.lineTo(x + (random() - 0.3) * 60 * scale, y + (random() - 0.5) * 14 * scale);
        c.stroke();
      }
      c.fillStyle = "rgba(52,56,58,0.55)";
      c.fillRect(0, 0, Math.max(1.5, 3 * scale), h);
      c.fillStyle = "rgba(200,205,207,0.35)";
      c.fillRect(Math.max(1.5, 3 * scale), 0, Math.max(1, 1.6 * scale), h);
      galvanized = toTexture(canvas, true, true, anisotropy);
    }
    account(w, h);
    const rw = Math.max(32, Math.round(256 * scale));
    const rh = Math.max(16, Math.round(128 * scale));
    const madeRough = makeCanvas(rw, rh);
    if (madeRough) {
      const [canvas, c] = madeRough;
      c.fillStyle = "#8c8c8c";
      c.fillRect(0, 0, rw, rh);
      for (let i = 0; i < 500; i++) {
        const tone = 96 + Math.floor(random() * 90);
        c.fillStyle = `rgba(${tone},${tone},${tone},0.35)`;
        c.beginPath();
        c.arc(random() * rw, random() * rh, 2 + random() * 10 * scale, 0, Math.PI * 2);
        c.fill();
      }
      const rust = c.createLinearGradient(0, rh * 0.7, 0, rh);
      rust.addColorStop(0, "rgba(235,235,235,0)");
      rust.addColorStop(1, "rgba(235,235,235,0.75)");
      c.fillStyle = rust;
      c.fillRect(0, rh * 0.7, rw, rh * 0.3);
      galvanizedRough = toTexture(canvas, false, true, anisotropy);
    }
    account(rw, rh);
  }

  // Wobbled closed blob path for wear atlas cells, so patch, paint
  // and repair cells have irregular silhouettes instead of rectangles.
  const blobPath = (
    c: CanvasRenderingContext2D, cx: number, cy: number,
    rx: number, ry: number, seed: number
  ): void => {
    c.beginPath();
    const steps = 26;
    for (let i = 0; i <= steps; i++) {
      const a = (i / steps) * Math.PI * 2;
      const wobble = 0.78 + valueNoise(
        Math.cos(a) * 1.8 + seed, Math.sin(a) * 1.8 - seed) * 0.4;
      const x = cx + Math.cos(a) * rx * wobble;
      const y = cy + Math.sin(a) * ry * wobble;
      if (i === 0) c.moveTo(x, y);
      else c.lineTo(x, y);
    }
    c.closePath();
  };

  // Wear atlas, four by two cells: crack web, tar patch, worn paint,
  // tire polish, gravel spill, oil stain, tar seam, pale repair.
  let wearAtlas: THREE.Texture | null = null;
  {
    const size = Math.max(128, Math.round(512 * scale));
    const made = makeCanvas(size, size);
    if (made) {
      const [canvas, c] = made;
      const cell = size / 4;
      const rowH = size / 2;
      c.clearRect(0, 0, size, size);
      const cellAt = (col: number, row: number): [number, number] => [col * cell, row * rowH];
      // Crack web.
      {
        const [ox, oy] = cellAt(0, 0);
        c.strokeStyle = "rgba(16,17,18,0.88)";
        for (let i = 0; i < 9; i++) {
          let x = ox + cell * (0.15 + random() * 0.7);
          let y = oy + rowH * (0.1 + random() * 0.3);
          c.lineWidth = 1 + random() * 1.8 * scale;
          c.beginPath();
          c.moveTo(x, y);
          const steps = 5 + Math.floor(random() * 5);
          for (let k = 0; k < steps; k++) {
            x += (random() - 0.5) * cell * 0.34;
            y += rowH * (0.08 + random() * 0.12);
            c.lineTo(x, y);
            if (random() < 0.55) {
              c.moveTo(x, y);
              c.lineTo(x + (random() - 0.5) * cell * 0.4, y + (random() - 0.5) * rowH * 0.3);
              c.moveTo(x, y);
            }
          }
          c.stroke();
        }
      }
      // Tar patch with feathered edge.
      {
        const [ox, oy] = cellAt(1, 0);
        const grad = c.createRadialGradient(
          ox + cell / 2, oy + rowH / 2, cell * 0.1,
          ox + cell / 2, oy + rowH / 2, cell * 0.52
        );
        grad.addColorStop(0, "rgba(24,25,27,0.92)");
        grad.addColorStop(0.78, "rgba(28,29,31,0.88)");
        grad.addColorStop(1, "rgba(28,29,31,0)");
        c.fillStyle = grad;
        blobPath(c, ox + cell / 2, oy + rowH / 2, cell * 0.48, rowH * 0.46, 3.1);
        c.fill();
        for (let i = 0; i < 260; i++) {
          const tone = 34 + Math.floor(random() * 30);
          c.fillStyle = `rgba(${tone},${tone},${tone + 2},0.5)`;
          c.fillRect(ox + cell * (0.08 + random() * 0.84), oy + rowH * (0.1 + random() * 0.8), 1.4, 1.4);
        }
      }
      // Worn paint: pale flecks with asphalt showing through.
      {
        const [ox, oy] = cellAt(2, 0);
        c.fillStyle = "rgba(214,208,188,0.92)";
        blobPath(c, ox + cell / 2, oy + rowH / 2, cell * 0.47, rowH * 0.45, 7.7);
        c.fill();
        c.save();
        blobPath(c, ox + cell / 2, oy + rowH / 2, cell * 0.47, rowH * 0.45, 7.7);
        c.clip();
        for (let i = 0; i < 900; i++) {
          const tone = 42 + Math.floor(random() * 36);
          c.fillStyle = `rgba(${tone},${tone},${tone + 3},${0.35 + random() * 0.55})`;
          c.fillRect(
            ox + cell * (0.06 + random() * 0.88),
            oy + rowH * (0.08 + random() * 0.84),
            1 + random() * 3.4 * scale, 1 + random() * 2.4 * scale
          );
        }
        c.restore();
      }
      // Tire polish: soft dark band.
      {
        const [ox, oy] = cellAt(3, 0);
        const grad = c.createLinearGradient(ox, 0, ox + cell, 0);
        grad.addColorStop(0, "rgba(12,13,14,0)");
        grad.addColorStop(0.5, "rgba(12,13,14,0.62)");
        grad.addColorStop(1, "rgba(12,13,14,0)");
        c.fillStyle = grad;
        c.fillRect(ox, oy, cell, rowH);
        for (let i = 0; i < 40; i++) {
          c.fillStyle = `rgba(70,72,74,${0.05 + random() * 0.1})`;
          c.fillRect(ox + cell * (0.3 + random() * 0.4), oy + random() * rowH, 1 + random() * 2, rowH * 0.2);
        }
      }
      // Gravel spill.
      {
        const [ox, oy] = cellAt(0, 1);
        for (let i = 0; i < 1100; i++) {
          const dx = (random() - 0.5) * cell;
          const dy = (random() - 0.5) * rowH;
          const fall = 1 - Math.min(1, Math.hypot(dx / (cell * 0.5), dy / (rowH * 0.5)));
          if (random() > fall) continue;
          const tones = ["#7a6e5c", "#5d5244", "#8a7c66", "#4c4438", "#6d6252"];
          c.fillStyle = tones[Math.floor(random() * tones.length)];
          c.globalAlpha = 0.55 + random() * 0.45;
          c.fillRect(ox + cell / 2 + dx, oy + rowH / 2 + dy, 1 + random() * 2.6 * scale, 1 + random() * 2 * scale);
        }
        c.globalAlpha = 1;
      }
      // Oil stain.
      {
        const [ox, oy] = cellAt(1, 1);
        for (let i = 0; i < 7; i++) {
          const x = ox + cell * (0.3 + random() * 0.4);
          const y = oy + rowH * (0.3 + random() * 0.4);
          const r = cell * (0.1 + random() * 0.2);
          const grad = c.createRadialGradient(x, y, 1, x, y, r);
          grad.addColorStop(0, "rgba(10,11,13,0.78)");
          grad.addColorStop(1, "rgba(10,11,13,0)");
          c.fillStyle = grad;
          c.beginPath();
          c.arc(x, y, r, 0, Math.PI * 2);
          c.fill();
        }
      }
      // Tar seam wandering line.
      {
        const [ox, oy] = cellAt(2, 1);
        c.strokeStyle = "rgba(14,15,16,0.9)";
        c.lineWidth = Math.max(2, 5 * scale);
        c.beginPath();
        let x = ox + cell * 0.5;
        c.moveTo(x, oy);
        for (let y = 0; y <= rowH; y += rowH / 8) {
          x += (random() - 0.5) * cell * 0.16;
          c.lineTo(x, oy + y);
        }
        c.stroke();
      }
      // Pale concrete repair.
      {
        const [ox, oy] = cellAt(3, 1);
        const grad = c.createRadialGradient(
          ox + cell / 2, oy + rowH / 2, cell * 0.08,
          ox + cell / 2, oy + rowH / 2, cell * 0.52
        );
        // Irregular pale repair with a feathered rim and aggregate
        // flecks. The old cell drew a stroked rectangle inside the
        // gradient, which read as a tan square card on the road.
        grad.addColorStop(0, "rgba(126,120,106,0.62)");
        grad.addColorStop(0.75, "rgba(118,112,98,0.5)");
        grad.addColorStop(1, "rgba(118,112,98,0)");
        c.fillStyle = grad;
        blobPath(c, ox + cell / 2, oy + rowH / 2, cell * 0.48, rowH * 0.46, 11.3);
        c.fill();
        for (let i = 0; i < 420; i++) {
          const tone = 88 + Math.floor(random() * 52);
          c.fillStyle = `rgba(${tone},${tone - 4},${tone - 14},${0.25 + random() * 0.4})`;
          const a = random() * Math.PI * 2;
          const r = Math.sqrt(random()) * 0.42;
          c.fillRect(
            ox + cell / 2 + Math.cos(a) * r * cell,
            oy + rowH / 2 + Math.sin(a) * r * rowH,
            1 + random() * 2.2 * scale, 1 + random() * 1.8 * scale
          );
        }
      }
      wearAtlas = toTexture(canvas, true, false, anisotropy);
    }
    account(size, size);
  }

  // Chevron board: deep green plate, amber chevrons, grime. The dark
  // corner block doubles as the post and back plate UV region.
  let chevron: THREE.Texture | null = null;
  {
    const w = Math.max(64, Math.round(256 * scale));
    const h = Math.max(32, Math.round(128 * scale));
    const made = makeCanvas(w, h);
    if (made) {
      const [canvas, c] = made;
      c.fillStyle = "#1d3a2e";
      c.fillRect(0, 0, w, h);
      c.strokeStyle = "rgba(226,222,204,0.9)";
      c.lineWidth = Math.max(2, 5 * scale);
      c.strokeRect(4 * scale, 4 * scale, w - 8 * scale, h - 8 * scale);
      c.fillStyle = "#e8b23a";
      for (let i = 0; i < 3; i++) {
        const x = w * (0.16 + i * 0.27);
        c.beginPath();
        c.moveTo(x, h * 0.18);
        c.lineTo(x + w * 0.17, h * 0.5);
        c.lineTo(x, h * 0.82);
        c.lineTo(x + w * 0.075, h * 0.82);
        c.lineTo(x + w * 0.245, h * 0.5);
        c.lineTo(x + w * 0.075, h * 0.18);
        c.closePath();
        c.fill();
      }
      for (let i = 0; i < 320; i++) {
        c.fillStyle = `rgba(20,24,20,${0.08 + random() * 0.2})`;
        c.fillRect(random() * w, random() * h, 1 + random() * 3 * scale, 1 + random() * 2 * scale);
      }
      const grime = c.createLinearGradient(0, h * 0.75, 0, h);
      grime.addColorStop(0, "rgba(40,36,28,0)");
      grime.addColorStop(1, "rgba(40,36,28,0.45)");
      c.fillStyle = grime;
      c.fillRect(0, h * 0.75, w, h * 0.25);
      c.fillStyle = "#2c2f31";
      c.fillRect(0, h - Math.max(4, 10 * scale), Math.max(8, 20 * scale), Math.max(4, 10 * scale));
      chevron = toTexture(canvas, true, false, anisotropy);
    }
    account(w, h);
  }

  // Shoulder strip: gravel and dirt across the width, rumble grooves
  // in the inner band, grass flecks toward the outer edge. u runs
  // across the strip (0 at the road), v repeats every 1.2 m.
  let shoulder: THREE.Texture | null = null;
  {
    const size = Math.max(64, Math.round(256 * scale));
    const made = makeCanvas(size, size);
    if (made) {
      const [canvas, c] = made;
      const grad = c.createLinearGradient(0, 0, size, 0);
      grad.addColorStop(0, "#5c5346");
      grad.addColorStop(0.45, "#6a5f4c");
      grad.addColorStop(0.8, "#5f5c42");
      grad.addColorStop(1, "#4e5c3a");
      c.fillStyle = grad;
      c.fillRect(0, 0, size, size);
      for (let i = 0; i < 5200; i++) {
        const tones = ["#7a6e5c", "#584e40", "#8a7c66", "#4c4438", "#6d6252", "#77664e"];
        c.fillStyle = tones[Math.floor(random() * tones.length)];
        c.globalAlpha = 0.5 + random() * 0.5;
        c.fillRect(random() * size, random() * size, 1 + random() * 2.2 * scale, 1 + random() * 1.8 * scale);
      }
      c.globalAlpha = 1;
      for (let i = 0; i < 700; i++) {
        c.fillStyle = random() < 0.5 ? "#5d6e42" : "#6d7f4c";
        c.globalAlpha = 0.35 + random() * 0.45;
        const x = size * (0.62 + random() * 0.38);
        c.fillRect(x, random() * size, 1 + random() * 2 * scale, 2 + random() * 4 * scale);
      }
      c.globalAlpha = 1;
      // Rumble grooves: two dark slots per tile in the inner band.
      for (const y0 of [0.08, 0.58]) {
        c.fillStyle = "rgba(30,28,24,0.85)";
        c.fillRect(size * 0.10, size * y0, size * 0.20, size * 0.30);
        c.fillStyle = "rgba(150,140,120,0.5)";
        c.fillRect(size * 0.10, size * (y0 + 0.30), size * 0.20, size * 0.035);
        c.fillStyle = "rgba(20,19,17,0.6)";
        c.fillRect(size * 0.10, size * y0, size * 0.20, size * 0.04);
      }
      // Worn tire track where cars drop a wheel onto the shoulder.
      const track = c.createLinearGradient(size * 0.3, 0, size * 0.62, 0);
      track.addColorStop(0, "rgba(44,40,34,0)");
      track.addColorStop(0.5, "rgba(44,40,34,0.34)");
      track.addColorStop(1, "rgba(44,40,34,0)");
      c.fillStyle = track;
      c.fillRect(size * 0.3, 0, size * 0.32, size);
      shoulder = toTexture(canvas, true, true, anisotropy);
    }
    account(size, size);
  }

  return { galvanized, galvanizedRough, wearAtlas, chevron, shoulder, bytes };
}

// ---------------------------------------------------------------------------
// Merged geometry builder with vertex colors and UVs, one per chunk and
// material class. Ribbons share vertices along their length and split
// across profile bands, so folds stay crisp while the line stays smooth.
// ---------------------------------------------------------------------------

type Vec3 = [number, number, number];
type Rgb = [number, number, number];

class Builder {
  positions: number[] = [];
  colors: number[] = [];
  uvs: number[] = [];
  indices: number[] = [];

  get triangles(): number {
    return this.indices.length / 3;
  }

  get empty(): boolean {
    return this.indices.length === 0;
  }

  vertex(p: Vec3, color: Rgb, u: number, v: number): number {
    const index = this.positions.length / 3;
    this.positions.push(p[0], p[1], p[2]);
    this.colors.push(color[0], color[1], color[2]);
    this.uvs.push(u, v);
    return index;
  }

  quad(a: Vec3, b: Vec3, c: Vec3, d: Vec3, color: Rgb, uv: [number, number, number, number]): void {
    // a b / d c corners, uv as u0 v0 u1 v1.
    const i0 = this.vertex(a, color, uv[0], uv[1]);
    const i1 = this.vertex(b, color, uv[2], uv[1]);
    const i2 = this.vertex(c, color, uv[2], uv[3]);
    const i3 = this.vertex(d, color, uv[0], uv[3]);
    this.indices.push(i0, i1, i2, i0, i2, i3);
  }

  // Ribbon from station rows. Each row is a list of points across the
  // profile with per point color and uv. Bands get their own vertices.
  ribbon(rows: Array<Array<{ p: Vec3; c: Rgb; u: number; v: number }>>): void {
    if (rows.length < 2) return;
    const cols = rows[0].length;
    for (let band = 0; band < cols - 1; band++) {
      const base = this.positions.length / 3;
      for (const row of rows) {
        for (const col of [band, band + 1]) {
          const point = row[col];
          this.vertex(point.p, point.c, point.u, point.v);
        }
      }
      for (let r = 0; r < rows.length - 1; r++) {
        const a = base + r * 2;
        const b = a + 1;
        const cNext = a + 2;
        const d = a + 3;
        this.indices.push(a, b, cNext, b, d, cNext);
      }
    }
  }

  // Oriented box. Axes are unit vectors, size is full extent per axis.
  box(center: Vec3, axisX: Vec3, axisY: Vec3, axisZ: Vec3, size: Vec3, color: Rgb,
    uv: [number, number, number, number] = [0, 0, 1, 1]): void {
    const corner = (sx: number, sy: number, sz: number): Vec3 => [
      center[0] + axisX[0] * sx * size[0] / 2 + axisY[0] * sy * size[1] / 2 + axisZ[0] * sz * size[2] / 2,
      center[1] + axisX[1] * sx * size[0] / 2 + axisY[1] * sy * size[1] / 2 + axisZ[1] * sz * size[2] / 2,
      center[2] + axisX[2] * sx * size[0] / 2 + axisY[2] * sy * size[1] / 2 + axisZ[2] * sz * size[2] / 2
    ];
    const faces: Array<[Vec3, Vec3, Vec3, Vec3]> = [
      [corner(-1, -1, 1), corner(1, -1, 1), corner(1, 1, 1), corner(-1, 1, 1)],
      [corner(1, -1, -1), corner(-1, -1, -1), corner(-1, 1, -1), corner(1, 1, -1)],
      [corner(1, -1, 1), corner(1, -1, -1), corner(1, 1, -1), corner(1, 1, 1)],
      [corner(-1, -1, -1), corner(-1, -1, 1), corner(-1, 1, 1), corner(-1, 1, -1)],
      [corner(-1, 1, 1), corner(1, 1, 1), corner(1, 1, -1), corner(-1, 1, -1)],
      [corner(-1, -1, -1), corner(1, -1, -1), corner(1, -1, 1), corner(-1, -1, 1)]
    ];
    for (const [a, b, c, d] of faces) this.quad(a, b, c, d, color, uv);
  }

  cylinder(a: Vec3, b: Vec3, radius: number, segments: number, color: Rgb, capped = true): void {
    const axis: Vec3 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    const length = Math.max(0.001, Math.hypot(axis[0], axis[1], axis[2]));
    const dir: Vec3 = [axis[0] / length, axis[1] / length, axis[2] / length];
    const helper: Vec3 = Math.abs(dir[1]) > 0.9 ? [1, 0, 0] : [0, 1, 0];
    const side: Vec3 = [
      dir[1] * helper[2] - dir[2] * helper[1],
      dir[2] * helper[0] - dir[0] * helper[2],
      dir[0] * helper[1] - dir[1] * helper[0]
    ];
    const sideLen = Math.max(0.001, Math.hypot(side[0], side[1], side[2]));
    side[0] /= sideLen; side[1] /= sideLen; side[2] /= sideLen;
    const up: Vec3 = [
      side[1] * dir[2] - side[2] * dir[1],
      side[2] * dir[0] - side[0] * dir[2],
      side[0] * dir[1] - side[1] * dir[0]
    ];
    const ring = (center: Vec3): Vec3[] => {
      const points: Vec3[] = [];
      for (let i = 0; i < segments; i++) {
        const angle = (i / segments) * Math.PI * 2;
        const ox = side[0] * Math.cos(angle) + up[0] * Math.sin(angle);
        const oy = side[1] * Math.cos(angle) + up[1] * Math.sin(angle);
        const oz = side[2] * Math.cos(angle) + up[2] * Math.sin(angle);
        points.push([center[0] + ox * radius, center[1] + oy * radius, center[2] + oz * radius]);
      }
      return points;
    };
    const ringA = ring(a);
    const ringB = ring(b);
    const base = this.positions.length / 3;
    for (let i = 0; i < segments; i++) {
      this.vertex(ringA[i], color, i / segments, 0);
      this.vertex(ringB[i], color, i / segments, 1);
    }
    for (let i = 0; i < segments; i++) {
      const next = (i + 1) % segments;
      const a0 = base + i * 2;
      const b0 = a0 + 1;
      const a1 = base + next * 2;
      const b1 = a1 + 1;
      this.indices.push(a0, a1, b0, a1, b1, b0);
    }
    if (capped) {
      for (const [center, ringPoints, flip] of [[a, ringA, true], [b, ringB, false]] as const) {
        const centerIndex = this.vertex(center, color, 0.5, 0.5);
        const ringBase = this.positions.length / 3;
        for (const point of ringPoints) this.vertex(point, color, 0.5, 0.5);
        for (let i = 0; i < segments; i++) {
          const next = (i + 1) % segments;
          if (flip) this.indices.push(centerIndex, ringBase + next, ringBase + i);
          else this.indices.push(centerIndex, ringBase + i, ringBase + next);
        }
      }
    }
  }

  torus(center: Vec3, yaw: number, ringRadius: number, tubeRadius: number,
    ringSegments: number, tubeSegments: number, color: Rgb): void {
    const cos = Math.cos(yaw);
    const sin = Math.sin(yaw);
    const base = this.positions.length / 3;
    for (let i = 0; i <= ringSegments; i++) {
      const a = (i / ringSegments) * Math.PI * 2;
      for (let j = 0; j <= tubeSegments; j++) {
        const b = (j / tubeSegments) * Math.PI * 2;
        const localX = (ringRadius + tubeRadius * Math.cos(b)) * Math.cos(a);
        const localZ = (ringRadius + tubeRadius * Math.cos(b)) * Math.sin(a);
        const localY = tubeRadius * Math.sin(b);
        this.vertex([
          center[0] + localX * cos - localZ * sin,
          center[1] + localY,
          center[2] + localX * sin + localZ * cos
        ], color, i / ringSegments, j / tubeSegments);
      }
    }
    const stride = tubeSegments + 1;
    for (let i = 0; i < ringSegments; i++) {
      for (let j = 0; j < tubeSegments; j++) {
        const a0 = base + i * stride + j;
        const b0 = a0 + stride;
        this.indices.push(a0, b0, a0 + 1, b0, b0 + 1, a0 + 1);
      }
    }
  }

  build(): THREE.BufferGeometry {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(this.positions), 3));
    geometry.setAttribute("color", new THREE.BufferAttribute(new Float32Array(this.colors), 3));
    geometry.setAttribute("uv", new THREE.BufferAttribute(new Float32Array(this.uvs), 2));
    geometry.setIndex(this.indices);
    geometry.computeVertexNormals();
    geometry.computeBoundingSphere();
    return geometry;
  }
}

// ---------------------------------------------------------------------------
// Scatter dressing placements, kept from the previous roadside pass with
// offsets corrected so nothing sits inside the rail line or the ditch.
// ---------------------------------------------------------------------------

interface Placement {
  x: number;
  y: number;
  z: number;
  yaw: number;
  tiltX: number;
  tiltZ: number;
  sx: number;
  sy: number;
  sz: number;
  color: THREE.Color;
}

function makeInstanced(
  geometry: THREE.BufferGeometry,
  material: THREE.Material,
  placements: Placement[],
  castShadow: boolean,
  receiveShadow: boolean
): THREE.InstancedMesh {
  const mesh = new THREE.InstancedMesh(geometry, material, Math.max(1, placements.length));
  const matrix = new THREE.Matrix4();
  const position = new THREE.Vector3();
  const quaternion = new THREE.Quaternion();
  const euler = new THREE.Euler();
  const scale = new THREE.Vector3();
  placements.forEach((item, index) => {
    position.set(item.x, item.y, item.z);
    euler.set(item.tiltX, item.yaw, item.tiltZ);
    quaternion.setFromEuler(euler);
    scale.set(item.sx, item.sy, item.sz);
    matrix.compose(position, quaternion, scale);
    mesh.setMatrixAt(index, matrix);
    mesh.setColorAt(index, item.color);
  });
  mesh.count = placements.length;
  mesh.castShadow = castShadow;
  mesh.receiveShadow = receiveShadow;
  mesh.instanceMatrix.needsUpdate = true;
  if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  mesh.frustumCulled = true;
  mesh.computeBoundingSphere();
  return mesh;
}

// Side selection mirrors world.ts buildBarriersAndSigns so the ribbon
// covers exactly the runs the old panels covered inside the ranges.
function railSidesAt(sample: TrackSample, fraction: number): number[] {
  const outside = Math.abs(sample.curvature) > 0.0012 ? (sample.curvature > 0 ? -1 : 1) : 0;
  const sides: number[] = [];
  if (fraction >= MOUNTAIN_PASS.startFraction &&
      fraction < MOUNTAIN_PASS.endFraction) {
    // Mountain pass: the ravine lip always carries rail. The cliff
    // side stays open rock except at the hairpin and genuinely sharp
    // corners, where a scrape needs a visible barrier to deflect from.
    const cliffSide = mountainPassCliffSide(fraction) > 0 ? 1 : -1;
    sides.push(-cliffSide);
    if ((fraction > 0.535 && fraction < 0.65) ||
        Math.abs(sample.curvature) > 0.0062) {
      sides.push(cliffSide);
    }
  } else if (fraction > 0.27 && fraction < 0.54) {
    if (outside !== 0 && Math.abs(sample.curvature) > 0.0028) sides.push(outside);
    if (Math.abs(sample.curvature) > 0.0075) sides.push(-outside);
  } else if (fraction > 0.70 && fraction < 0.985) {
    const seaSide = sample.x * sample.nx + (sample.z + 20) * sample.nz > 0 ? 1 : -1;
    sides.push(seaSide);
    if (Math.abs(sample.curvature) > 0.0075 && outside !== 0) sides.push(-outside);
  } else if (fraction < 0.135 || fraction > 0.985) {
    if (sample.s % 95 > 15) sides.push(sample.nz > 0 ? 1 : -1);
  } else {
    sides.push(-1, 1);
  }
  return sides;
}

interface RailStation {
  index: number;
  sample: TrackSample;
  fraction: number;
  offset: number;
  shoulderY: number;
  terrainY: number;
  taper: number;
}

interface RailRun {
  side: number;
  startIndex: number;
  endIndex: number;
  taperStart: boolean;
  taperEnd: boolean;
  stations: RailStation[];
}

export function buildBrutalRoadside(options: BrutalRoadsideOptions): {
  group: THREE.Group;
  stats: BrutalRoadsideStats;
  colliders: BrutalRoadsideCollider[];
  update: (focus: { x: number; z: number }) => void;
} {
  const quality = options.quality;
  const isHigh = quality === "high" || quality === "ultra";
  const isMedium = quality === "medium";
  const density = quality === "ultra" ? 1.25 : isHigh ? 1 : isMedium ? 0.55 : 0.28;
  const stationStep = isHigh ? 2 : isMedium ? 3 : 4;
  const chunkCount = isHigh ? 14 : 7;
  const random = rng(90210);
  const textures = buildTextures(isHigh ? 1 : isMedium ? 0.5 : 0.25, isHigh ? 16 : isMedium ? 8 : 4);

  const group = new THREE.Group();
  group.name = "BrutalRoadsideV4";
  const colliders: BrutalRoadsideCollider[] = [];

  const stats: BrutalRoadsideStats = {
    instances: 0,
    trianglesEstimate: 0,
    draws: 0,
    railMeters: 0,
    railRuns: 0,
    posts: 0,
    reflectors: 0,
    boltHeads: 0,
    terminals: 0,
    chevrons: 0,
    tireStacks: 0,
    culverts: 0,
    wearDecals: 0,
    textureBytes: textures.bytes,
    chunkDraws: 0,
    quality,
    colliders: 0,
    visibleDraws: 0,
    visibleTriangles: 0,
    shadowDraws: 0
  };

  // Materials. Galvanized steel carries the canvas spangle map, a
  // roughness map and vertex color fold shading. Metalness stays
  // moderate because the environment intensity is authored low; full
  // metal would go black on the shadow side.
  const galvanizedMaterial = new THREE.MeshStandardMaterial({
    ...(textures.galvanized ? { map: textures.galvanized } : {}),
    ...(textures.galvanizedRough
      ? { roughnessMap: textures.galvanizedRough, bumpMap: textures.galvanizedRough }
      : {}),
    bumpScale: 0.6,
    vertexColors: true,
    roughness: 0.58,
    metalness: 0.62,
    envMapIntensity: 0.85,
    side: THREE.DoubleSide
  });
  const postMaterial = new THREE.MeshStandardMaterial({
    ...(textures.galvanized ? { map: textures.galvanized } : {}),
    vertexColors: true,
    roughness: 0.66,
    metalness: 0.5,
    envMapIntensity: 0.6
  });
  const propMaterial = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.92,
    metalness: 0.02,
    envMapIntensity: 0.32,
    side: THREE.DoubleSide,
    polygonOffset: true,
    polygonOffsetFactor: -1,
    polygonOffsetUnits: -1
  });
  const shoulderMaterial = new THREE.MeshStandardMaterial({
    ...(textures.shoulder ? { map: textures.shoulder } : {}),
    vertexColors: true,
    roughness: 0.97,
    metalness: 0,
    envMapIntensity: 0.22,
    side: THREE.DoubleSide,
    polygonOffset: true,
    polygonOffsetFactor: -2,
    polygonOffsetUnits: -2
  });
  const ditchMaterial = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.14,
    metalness: 0.05,
    envMapIntensity: 1.35,
    transparent: true,
    opacity: 0.88,
    depthWrite: false,
    side: THREE.DoubleSide,
    polygonOffset: true,
    polygonOffsetFactor: -3,
    polygonOffsetUnits: -3
  });
  const wearMaterial = new THREE.MeshStandardMaterial({
    ...(textures.wearAtlas ? { map: textures.wearAtlas } : {}),
    vertexColors: true,
    roughness: 0.62,
    metalness: 0,
    envMapIntensity: 0.55,
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    polygonOffset: true,
    polygonOffsetFactor: -4,
    polygonOffsetUnits: -4
  });
  const chevronMaterial = new THREE.MeshStandardMaterial({
    ...(textures.chevron ? { map: textures.chevron } : {}),
    vertexColors: true,
    roughness: 0.55,
    metalness: 0.08,
    envMapIntensity: 0.5,
    side: THREE.DoubleSide
  });

  // Per chunk builders per material class.
  interface ChunkBuilders {
    rail: Builder;
    props: Builder;
    shoulder: Builder;
    ditch: Builder;
    wear: Builder;
    chevron: Builder;
    posts: Placement[];
  }
  const chunks: ChunkBuilders[] = [];
  for (let i = 0; i < chunkCount; i++) {
    chunks.push({
      rail: new Builder(), props: new Builder(), shoulder: new Builder(),
      ditch: new Builder(), wear: new Builder(), chevron: new Builder(), posts: []
    });
  }
  const chunkOf = (fraction: number): ChunkBuilders => {
    const wrapped = ((fraction % 1) + 1) % 1;
    return chunks[Math.floor(wrapped * chunkCount) % chunkCount];
  };

  const tangentOf = (sample: TrackSample): Vec3 => [sample.tx, 0, sample.tz];
  const normalOf = (sample: TrackSample): Vec3 => [sample.nx, 0, sample.nz];
  const UP: Vec3 = [0, 1, 0];

  // Shoulder surface height at a lateral offset: terrain clamped near
  // road grade so falling banks keep the rail at road height and cut
  // banks do not bury it. This replaces the old bank extrapolation.
  const shoulderYAt = (sample: TrackSample, signedOffset: number): number => {
    const x = sample.x + sample.nx * signedOffset;
    const z = sample.z + sample.nz * signedOffset;
    const terrain = options.heightAt(x, z);
    const roadGrade = options.roadHeightAt(sample, Math.sign(signedOffset) * 7.4) - 0.05;
    return clamp(terrain + 0.06, roadGrade - 0.80, roadGrade + 0.55);
  };
  const shoulderAndTerrainAt = (
    sample: TrackSample,
    signedOffset: number
  ): { shoulderY: number; terrainY: number } => {
    const x = sample.x + sample.nx * signedOffset;
    const z = sample.z + sample.nz * signedOffset;
    const terrain = options.heightAt(x, z);
    const roadGrade = options.roadHeightAt(sample, Math.sign(signedOffset) * 7.4) - 0.05;
    return {
      shoulderY: clamp(terrain + 0.06, roadGrade - 0.80, roadGrade + 0.55),
      terrainY: terrain
    };
  };

  // -----------------------------------------------------------------------
  // Guardrail runs. On and off per sample per side, short curvature
  // flicker gaps filled, harbor entry gaps kept open with terminals.
  // -----------------------------------------------------------------------
  const buildRuns = (side: number): RailRun[] => {
    const on: boolean[] = new Array(SAMPLE_COUNT).fill(false);
    const inRange: boolean[] = new Array(SAMPLE_COUNT).fill(false);
    for (let i = 0; i < SAMPLE_COUNT; i++) {
      const sample = TRACK_SAMPLES[i];
      const fraction = sample.s / TRACK_LENGTH;
      inRange[i] = inRanges(fraction, GUARDRAIL_CONTINUOUS_RANGES);
      on[i] = inRange[i] && railSidesAt(sample, fraction).includes(side);
    }
    // Fill flicker gaps up to 6 samples outside the harbor entry sector.
    let gapStart = -1;
    for (let i = 0; i <= SAMPLE_COUNT; i++) {
      const idx = i % SAMPLE_COUNT;
      if (!on[idx] && inRange[idx]) {
        if (gapStart < 0) gapStart = i;
      } else {
        if (gapStart >= 0) {
          const gapLength = i - gapStart;
          const midFraction = TRACK_SAMPLES[(gapStart + (gapLength >> 1)) % SAMPLE_COUNT].s / TRACK_LENGTH;
          const harborSector = midFraction < 0.16 || midFraction > 0.94;
          if (gapLength <= 6 && !harborSector && gapStart > 0 && i < SAMPLE_COUNT) {
            for (let k = gapStart; k < i; k++) on[k % SAMPLE_COUNT] = true;
          }
          gapStart = -1;
        }
      }
    }
    const runs: RailRun[] = [];
    let start = -1;
    // Walk a doubled array offset so a run crossing the wrap stays whole.
    const origin = Math.floor(SAMPLE_COUNT * 0.5);
    for (let step = 0; step <= SAMPLE_COUNT; step++) {
      const i = origin + step;
      const idx = wrapIndex(i);
      if (step < SAMPLE_COUNT && on[idx]) {
        if (start < 0) start = i;
      } else if (start >= 0) {
        const end = i - 1;
        if (end - start >= 7) {
          const beforeIdx = wrapIndex(start - 1);
          const afterIdx = wrapIndex(end + 1);
          runs.push({
            side,
            startIndex: start,
            endIndex: end,
            taperStart: inRange[beforeIdx],
            taperEnd: inRange[afterIdx],
            stations: []
          });
        }
        start = -1;
      }
    }
    // Station data with smoothed offset and shoulder height. Offset
    // smoothing tapers the corridor width jump at the hairpin entry
    // over about 32 m instead of stepping the rail 1.65 m sideways.
    for (const run of runs) {
      const raw: RailStation[] = [];
      for (let i = run.startIndex; i <= run.endIndex; i++) {
        const sample = TRACK_SAMPLES[wrapIndex(i)];
        const fraction = sample.s / TRACK_LENGTH;
        raw.push({
          index: i,
          sample,
          fraction,
          offset: side * (sample.corridorHalf + 0.55),
          shoulderY: 0,
          terrainY: 0,
          taper: 0
        });
      }
      for (const station of raw) {
        let offsetSum = 0;
        let weightSum = 0;
        for (let k = -12; k <= 12; k++) {
          const idx = clamp(station.index - run.startIndex + k, 0, raw.length - 1);
          const weight = 1 - Math.abs(k) / 13;
          offsetSum += raw[idx].offset * weight;
          weightSum += weight;
        }
        station.offset = offsetSum / weightSum;
      }
      for (const station of raw) {
        const probed = shoulderAndTerrainAt(station.sample, station.offset);
        station.shoulderY = probed.shoulderY;
        station.terrainY = probed.terrainY;
      }
      // Smooth shoulder height over plus and minus 3 samples. The
      // symmetric window preserves a constant grade exactly, so the
      // beam pitches with the road instead of stair stepping.
      const smoothed = raw.map((station, i) => {
        let sum = 0;
        let weightSum = 0;
        for (let k = -3; k <= 3; k++) {
          const idx = clamp(i + k, 0, raw.length - 1);
          const weight = 4 - Math.abs(k);
          sum += raw[idx].shoulderY * weight;
          weightSum += weight;
        }
        return sum / weightSum;
      });
      raw.forEach((station, i) => {
        station.shoulderY = smoothed[i];
        const fromStart = (station.index - run.startIndex) * SAMPLE_SPACING;
        const fromEnd = (run.endIndex - station.index) * SAMPLE_SPACING;
        let taper = 1;
        if (run.taperStart) taper = Math.min(taper, smoothstep(0, 6.5, fromStart));
        if (run.taperEnd) taper = Math.min(taper, smoothstep(0, 6.5, fromEnd));
        station.taper = taper;
        // Terminal flare: the rail bends away from the road and dives
        // to its anchor over the taper length.
        station.offset += side * (1 - taper) * 1.15;
      });
      run.stations = raw;
    }
    return runs;
  };

  const runs: RailRun[] = [...buildRuns(-1), ...buildRuns(1)];
  stats.railRuns = runs.length;
  for (const run of runs) {
    stats.railMeters += (run.endIndex - run.startIndex) * SAMPLE_SPACING;
  }

  // W profile, bottom to top: height above beam bottom, depth toward
  // the road from the rail line, baked fold shade. Real W beam is
  // 312 mm tall and 83 mm deep; this is scaled a touch for read at
  // chase distance, top of rail 0.76 m above the shoulder.
  const PROFILE_HIGH: Array<[number, number, number]> = [
    [0.00, -0.010, 0.62],
    [0.025, 0.045, 0.86],
    [0.075, 0.018, 0.58],
    [0.125, 0.082, 0.98],
    [0.180, 0.098, 1.12],
    [0.235, 0.082, 1.00],
    [0.285, 0.018, 0.60],
    [0.335, 0.045, 0.92],
    [0.360, -0.010, 0.78]
  ];
  const PROFILE_LOW: Array<[number, number, number]> = [
    [0.00, -0.010, 0.62],
    [0.075, 0.018, 0.58],
    [0.180, 0.098, 1.12],
    [0.285, 0.018, 0.60],
    [0.360, -0.010, 0.78]
  ];
  const profile = isHigh ? PROFILE_HIGH : PROFILE_LOW;
  const BEAM_BOTTOM = 0.40;
  const BEAM_TOP = 0.76;

  const stationPoint = (
    station: RailStation,
    side: number,
    heightAboveShoulder: number,
    depthTowardRoad: number
  ): Vec3 => {
    const sample = station.sample;
    const lateral = station.offset - side * depthTowardRoad;
    return [
      sample.x + sample.nx * lateral,
      station.shoulderY + heightAboveShoulder,
      sample.z + sample.nz * lateral
    ];
  };

  // Emit one run into chunk builders, splitting rows at chunk borders
  // so each chunk mesh frustum culls on its own bounds.
  const emitRailRun = (run: RailRun): void => {
    const side = run.side;
    const rows: Array<Array<{ p: Vec3; c: Rgb; u: number; v: number }>> = [];
    const rowChunks: ChunkBuilders[] = [];
    const contactRows: Array<Array<{ p: Vec3; c: Rgb; u: number; v: number }>> = [];
    const ditchRows: Array<Array<{ p: Vec3; c: Rgb; u: number; v: number }>> = [];
    const ditchChunks: ChunkBuilders[] = [];

    for (let i = 0; i < run.stations.length; i += stationStep) {
      const station = run.stations[i];
      const sample = station.sample;
      const taper = station.taper;
      const beamBottom = lerp(0.06, BEAM_BOTTOM, taper);
      const beamScale = lerp(0.55, 1, taper);
      // Panel splice shading: darken near each 3.81 m joint, drift
      // panel tone so the line does not read as one extrusion.
      const panelPhase = ((sample.s / 3.81) % 1 + 1) % 1;
      const splice = 0.86 + 0.14 * smoothstep(0, 0.055, Math.min(panelPhase, 1 - panelPhase));
      const panelTone = 0.94 + hash2(Math.floor(sample.s / 3.81), side * 7) * 0.11;
      const weather = 0.92 + valueNoise(sample.s * 0.045, side * 3.1) * 0.16;
      const row: Array<{ p: Vec3; c: Rgb; u: number; v: number }> = [];
      // Back plate bottom, then the W profile bottom to top, then the
      // back plate top. The ribbon bands between them form the back,
      // the folds and the top cap in one strip.
      const backShade = 0.42 * splice * panelTone;
      row.push({
        p: stationPoint(station, side, beamBottom, -0.058),
        c: [backShade * 0.92, backShade * 0.96, backShade * 1.04],
        u: sample.s / 3.81, v: 0
      });
      for (const [height, depth, shade] of profile) {
        const y = beamBottom + height * beamScale;
        const rust = height < 0.08 ? 0.35 : height < 0.14 ? 0.14 : 0;
        const value = shade * splice * panelTone * weather;
        row.push({
          p: stationPoint(station, side, y, depth * beamScale),
          c: [
            value * lerp(0.96, 1.08, rust),
            value * lerp(0.99, 0.82, rust),
            value * lerp(1.03, 0.66, rust)
          ],
          u: sample.s / 3.81,
          v: height / 0.36
        });
      }
      row.push({
        p: stationPoint(station, side, beamBottom + 0.36 * beamScale, -0.058),
        c: [backShade * 0.92, backShade * 0.96, backShade * 1.04],
        u: sample.s / 3.81, v: 1
      });
      rows.push(row);
      rowChunks.push(chunkOf(station.fraction));

      // Contact shadow strip under the rail, opaque dark register
      // riding just over the shoulder so the line grounds even where
      // the shadow map is coarse or casting is off at Medium.
      const contactShade = 0.16 + valueNoise(sample.s * 0.2, side * 5) * 0.08;
      const contactRow: Array<{ p: Vec3; c: Rgb; u: number; v: number }> = [];
      // One terrain probe at the rail line, edge columns derived from
      // it. Probing every column tripled the heightAt cost of the run.
      const contactGround = clamp(
        station.terrainY + 0.05,
        station.shoulderY - 0.42,
        station.shoulderY + 0.18
      );
      for (const [lateralShift, shade, drop] of [[-0.42, 0.55, 0.02], [0.05, 1, 0], [0.62, 0.7, 0.10]] as const) {
        const lateral = station.offset + side * lateralShift;
        const x = sample.x + sample.nx * lateral;
        const z = sample.z + sample.nz * lateral;
        contactRow.push({
          p: [x, contactGround - drop + 0.015, z],
          c: [contactShade * shade * 0.9, contactShade * shade, contactShade * shade * 0.82],
          u: sample.s / 2.4, v: lateralShift
        });
      }
      contactRows.push(contactRow);

      // Wet drainage line behind the rail. Broken by a moisture gate
      // so it reads as standing water in a ditch, not a canal.
      const moisture = valueNoise(sample.s * 0.016, side * 11.3);
      if (moisture > 0.38) {
        const ditchRow: Array<{ p: Vec3; c: Rgb; u: number; v: number }> = [];
        const ditchGround = clamp(
          contactGround - 0.13,
          station.shoulderY - 0.62,
          station.shoulderY + 0.10
        );
        for (const [lateralShift, shade, lift] of [[0.72, 0.5, 0.09], [1.02, 1, 0], [1.34, 0.55, 0.12]] as const) {
          const lateral = station.offset + side * lateralShift;
          const x = sample.x + sample.nx * lateral;
          const z = sample.z + sample.nz * lateral;
          const wet = shade * (0.55 + moisture * 0.45);
          ditchRow.push({
            p: [x, ditchGround + lift + 0.02, z],
            c: [0.10 * wet + 0.03, 0.16 * wet + 0.04, 0.17 * wet + 0.05],
            u: sample.s / 3, v: lateralShift
          });
        }
        ditchRows.push(ditchRow);
        ditchChunks.push(chunkOf(station.fraction));
      } else if (ditchRows.length > 0) {
        ditchRows.push([]);
        ditchChunks.push(chunkOf(station.fraction));
      }
    }

    const emitRows = (
      allRows: Array<Array<{ p: Vec3; c: Rgb; u: number; v: number }>>,
      rowChunkList: ChunkBuilders[],
      pick: (chunk: ChunkBuilders) => Builder
    ): void => {
      let segmentStart = 0;
      for (let i = 1; i <= allRows.length; i++) {
        const boundary = i === allRows.length
          || allRows[i].length === 0
          || rowChunkList[i] !== rowChunkList[segmentStart];
        if (!boundary) continue;
        const segment = allRows.slice(segmentStart, i).filter((row) => row.length > 0);
        if (segment.length >= 2) pick(rowChunkList[segmentStart]).ribbon(segment);
        segmentStart = i;
        if (i < allRows.length && allRows[i].length === 0) segmentStart = i + 1;
      }
    };
    emitRows(rows, rowChunks, (chunk) => chunk.rail);
    emitRows(contactRows, rowChunks, (chunk) => chunk.props);
    emitRows(ditchRows, ditchChunks, (chunk) => chunk.ditch);

    // Posts, blockouts, bolt heads and reflectors. Posts are instanced
    // C channel sections scaled to reach from buried foot to beam top;
    // blockouts and hardware merge into the rail chunk geometry.
    const postEvery = isHigh || isMedium ? 2 : 4;
    let postOrdinal = 0;
    for (let i = 0; i < run.stations.length; i += postEvery) {
      const station = run.stations[i];
      if (station.taper < 0.55) continue;
      const sample = station.sample;
      const chunk = chunkOf(station.fraction);
      const lateral = station.offset + side * 0.17;
      const x = sample.x + sample.nx * lateral;
      const z = sample.z + sample.nz * lateral;
      const terrain = options.heightAt(x, z);
      const footY = Math.min(station.shoulderY, terrain + 0.05) - 0.52;
      const topY = station.shoulderY + BEAM_TOP - 0.05;
      const length = Math.max(0.7, topY - footY);
      const tone = 0.52 + hash2(station.index, side * 13) * 0.22;
      chunk.posts.push({
        x, y: footY, z,
        yaw: -sample.heading + (side > 0 ? Math.PI : 0),
        tiltX: 0, tiltZ: 0,
        sx: 1, sy: length, sz: 1,
        color: new THREE.Color(tone * 0.94, tone * 0.97, tone * 1.02)
      });
      stats.posts++;
      postOrdinal++;

      const tangent = tangentOf(sample);
      const towardRoad: Vec3 = [-side * sample.nx, 0, -side * sample.nz];
      // Timber blockout spacer between post face and rail back.
      const blockCenter = stationPoint(station, side, (BEAM_BOTTOM + BEAM_TOP) / 2, -0.115);
      const woodTone = 0.30 + hash2(station.index, side * 17) * 0.14;
      chunk.rail.box(blockCenter, tangent, UP, towardRoad, [0.15, 0.30, 0.13],
        [woodTone * 1.18, woodTone * 0.92, woodTone * 0.68], [0.02, 0.02, 0.10, 0.10]);
      // Bolt head on the center rib at the post line.
      const boltBase = stationPoint(station, side, BEAM_BOTTOM + 0.18, 0.096);
      const boltTip: Vec3 = [
        boltBase[0] + towardRoad[0] * 0.035,
        boltBase[1],
        boltBase[2] + towardRoad[2] * 0.035
      ];
      chunk.rail.cylinder(boltBase, boltTip, 0.028, isHigh ? 8 : 6,
        [0.62, 0.65, 0.68]);
      stats.boltHeads++;
      // Reflector every fourth post, white on the right of travel,
      // red on the left, bright vertex color for retroreflector pop.
      if (postOrdinal % 4 === 1) {
        const reflectorCenter = stationPoint(station, side, BEAM_BOTTOM + 0.285, 0.052);
        const color: Rgb = side > 0 ? [2.3, 2.25, 2.05] : [2.5, 0.32, 0.20];
        chunk.rail.box(reflectorCenter, tangent, UP, towardRoad, [0.11, 0.085, 0.03],
          color, [0.02, 0.02, 0.08, 0.08]);
        stats.reflectors++;
      }
    }

    // End terminals: concrete anchor block and striped end plate
    // where the run truly ends inside the ranges.
    const terminalAt = (station: RailStation, outward: number): void => {
      const sample = station.sample;
      const chunk = chunkOf(station.fraction);
      const tangent = tangentOf(sample);
      const towardRoad: Vec3 = [-side * sample.nx, 0, -side * sample.nz];
      const anchorCenter = stationPoint(station, side, 0.10, -0.05);
      chunk.props.box(anchorCenter, tangent, UP, towardRoad, [0.85, 0.52, 0.62],
        [0.42, 0.41, 0.38]);
      const plateCenter: Vec3 = [
        anchorCenter[0] + tangent[0] * outward * 0.46,
        station.shoulderY + 0.34,
        anchorCenter[2] + tangent[2] * outward * 0.46
      ];
      chunk.chevron.box(plateCenter, towardRoad, UP, tangent, [0.44, 0.40, 0.05],
        [1, 1, 1], [0.03, 0.55, 0.30, 0.95]);
      // Marker post with reflector at the gap edge.
      const markerLateral = station.offset - side * 0.55;
      const mx = sample.x + sample.nx * markerLateral;
      const mz = sample.z + sample.nz * markerLateral;
      const ground = clamp(options.heightAt(mx, mz), station.shoulderY - 0.6, station.shoulderY + 0.2);
      chunk.props.box([mx, ground + 0.42, mz], tangent, UP, towardRoad, [0.09, 0.92, 0.09],
        [0.78, 0.77, 0.72]);
      chunk.props.box(
        [mx - tangent[0] * 0.055, ground + 0.78, mz - tangent[2] * 0.055],
        towardRoad, UP, tangent, [0.13, 0.10, 0.03], [2.4, 0.3, 0.18]
      );
      stats.terminals++;
    };
    if (run.taperStart) terminalAt(run.stations[1], -1);
    if (run.taperEnd) terminalAt(run.stations[run.stations.length - 2], 1);

    // Culvert pipes crossing under the shoulder where the ditch runs
    // wet, with concrete headwalls at the ditch mouth.
    let lastCulvertS = -1000;
    for (let i = 0; i < run.stations.length; i += 4) {
      const station = run.stations[i];
      const sample = station.sample;
      if (sample.s - lastCulvertS < 52) continue;
      if (valueNoise(sample.s * 0.016, side * 11.3) < 0.52) continue;
      lastCulvertS = sample.s;
      const chunk = chunkOf(station.fraction);
      const innerLateral = station.offset - side * 1.55;
      const outerLateral = station.offset + side * 1.25;
      const inner: Vec3 = [
        sample.x + sample.nx * innerLateral,
        station.shoulderY - 0.30,
        sample.z + sample.nz * innerLateral
      ];
      const outer: Vec3 = [
        sample.x + sample.nx * outerLateral,
        station.shoulderY - 0.38,
        sample.z + sample.nz * outerLateral
      ];
      chunk.props.cylinder(inner, outer, 0.21, isHigh ? 10 : 8, [0.40, 0.41, 0.42], false);
      const tangent = tangentOf(sample);
      const towardRoad: Vec3 = [-side * sample.nx, 0, -side * sample.nz];
      chunk.props.box(
        [outer[0], outer[1] + 0.10, outer[2]],
        tangent, UP, towardRoad, [0.95, 0.62, 0.22], [0.44, 0.43, 0.40]
      );
      stats.culverts++;
    }
  };

  for (const run of runs) emitRailRun(run);

  // -----------------------------------------------------------------------
  // Rumble shoulder strip both sides through the gate ranges. Covers
  // the pale warm shoulder band on the road ribbon with gravel, dirt
  // and grass blend plus rumble grooves at the edge line.
  // -----------------------------------------------------------------------
  const SHOULDER_COLS: Array<[number, number]> = [
    [5.58, 0.0], [5.95, 0.19], [6.45, 0.45], [7.05, 0.75], [7.55, 1.0]
  ];
  for (const side of [-1, 1]) {
    let rows: Array<Array<{ p: Vec3; c: Rgb; u: number; v: number }>> = [];
    let rowChunk: ChunkBuilders | null = null;
    const flush = (): void => {
      if (rowChunk && rows.length >= 2) rowChunk.shoulder.ribbon(rows);
      rows = [];
      rowChunk = null;
    };
    for (let i = 0; i < SAMPLE_COUNT; i += stationStep) {
      const sample = TRACK_SAMPLES[i];
      const fraction = sample.s / TRACK_LENGTH;
      if (!inRanges(fraction, GUARDRAIL_CONTINUOUS_RANGES)) {
        flush();
        continue;
      }
      // Inside the relief corridors this flat ribbon floats above the
      // relief shoulder and covers the drainage approach. The relief
      // splat shoulder, channel and bench carry that read there; the
      // ribbon continues outside the corridors and butts into them.
      if (inRoadReliefCorridor(fraction)) {
        flush();
        continue;
      }
      const chunk = chunkOf(fraction);
      if (rowChunk && chunk !== rowChunk) flush();
      rowChunk = chunk;
      const gravelSector = fraction > 0.47 && fraction < 0.575;
      const dirtSector = fraction > 0.705 && fraction < 0.775;
      const harborSector = fraction < 0.16 || fraction > 0.94;
      const row: Array<{ p: Vec3; c: Rgb; u: number; v: number }> = [];
      for (const [dist, u] of SHOULDER_COLS) {
        const offset = side * dist;
        const x = sample.x + sample.nx * offset;
        const z = sample.z + sample.nz * offset;
        const jitter = (valueNoise(sample.s * 0.14, side * dist) - 0.5) * 0.05;
        const y = options.roadHeightAt(sample, offset) + 0.020 + jitter * u;
        const drift = 0.86 + valueNoise(sample.s * 0.03, side * 7 + dist) * 0.26;
        let color: Rgb;
        if (harborSector) color = [0.92 * drift, 0.91 * drift, 0.88 * drift];
        else if (dirtSector) color = [0.98 * drift, 0.84 * drift, 0.66 * drift];
        else if (gravelSector) color = [0.94 * drift, 0.88 * drift, 0.76 * drift];
        else color = [0.90 * drift, 0.88 * drift, 0.80 * drift];
        row.push({
          p: [x, y, z],
          c: color,
          u,
          v: sample.s / 1.2
        });
      }
      // Ribbon bands need columns ordered across the strip; mirror
      // the row on the left side so winding and texture agree.
      if (side < 0) row.reverse();
      rows.push(row);
    }
    flush();
  }

  // -----------------------------------------------------------------------
  // Chevron boards outside sharp corners. The old boards are
  // suppressed inside the gate cores, so the coffee and hairpin
  // corners currently have no direction signing at all.
  // -----------------------------------------------------------------------
  {
    let lastChevronS = -1000;
    for (let i = 30; i < SAMPLE_COUNT - 30; i += 2) {
      const sample = TRACK_SAMPLES[i];
      const fraction = sample.s / TRACK_LENGTH;
      if (!inRanges(fraction, GUARDRAIL_CONTINUOUS_RANGES)) continue;
      if (Math.abs(sample.curvature) < 0.0062) continue;
      if (sample.s - lastChevronS < 68) continue;
      const before = Math.abs(TRACK_SAMPLES[i - 24].curvature);
      const after = Math.abs(TRACK_SAMPLES[i + 24].curvature);
      if (Math.abs(sample.curvature) < before || Math.abs(sample.curvature) < after) continue;
      lastChevronS = sample.s;
      const side = sample.curvature > 0 ? -1 : 1;
      const offset = side * (sample.corridorHalf + 3.3);
      const x = sample.x + sample.nx * offset;
      const z = sample.z + sample.nz * offset;
      const ground = clamp(
        options.heightAt(x, z),
        shoulderYAt(sample, offset) - 0.7,
        shoulderYAt(sample, offset) + 0.6
      );
      const chunk = chunkOf(fraction);
      const tangent = tangentOf(sample);
      const normal = normalOf(sample);
      const boardCenter: Vec3 = [x, ground + 1.12, z];
      const halfW = 0.85;
      const halfH = 0.48;
      const corner = (alongNormal: number, up: number, alongTangent: number): Vec3 => [
        boardCenter[0] + normal[0] * alongNormal + tangent[0] * alongTangent,
        boardCenter[1] + up,
        boardCenter[2] + normal[2] * alongNormal + tangent[2] * alongTangent
      ];
      // Face toward approaching traffic, chevrons point into the turn.
      const flip = sample.curvature > 0;
      const uv: [number, number, number, number] = flip ? [0.985, 0.06, 0.015, 0.94] : [0.015, 0.06, 0.985, 0.94];
      chunk.chevron.quad(
        corner(-halfW, -halfH, -0.03), corner(halfW, -halfH, -0.03),
        corner(halfW, halfH, -0.03), corner(-halfW, halfH, -0.03),
        [1.06, 1.04, 1.0], uv
      );
      chunk.chevron.quad(
        corner(halfW, -halfH, 0.03), corner(-halfW, -halfH, 0.03),
        corner(-halfW, halfH, 0.03), corner(halfW, halfH, 0.03),
        [0.5, 0.5, 0.5], [0.01, 0.01, 0.07, 0.07]
      );
      for (const spread of [-0.55, 0.55]) {
        const px = x + sample.nx * spread;
        const pz = z + sample.nz * spread;
        const postGround = clamp(options.heightAt(px, pz), ground - 0.6, ground + 0.4);
        const height = ground + 1.0 - (postGround - 0.35);
        chunk.chevron.box(
          [px, postGround - 0.35 + height / 2, pz],
          tangent, UP, normal, [0.07, height, 0.07],
          [0.55, 0.55, 0.55], [0.01, 0.01, 0.07, 0.07]
        );
      }
      stats.chevrons++;
      colliders.push({
        kind: "circle",
        x: sample.x + sample.nx * offset,
        z: sample.z + sample.nz * offset,
        radius: 0.45, tag: "chevron-board"
      });
    }
  }

  // -----------------------------------------------------------------------
  // Tire wall behind the rail at the sharpest corners, faded painted
  // stacks that read as circuit furniture, not toy rings.
  // -----------------------------------------------------------------------
  {
    const tireColors: Rgb[] = [
      [0.16, 0.16, 0.17], [0.42, 0.20, 0.15], [0.55, 0.52, 0.46], [0.13, 0.13, 0.14]
    ];
    let lastWallS = -1000;
    for (let i = 40; i < SAMPLE_COUNT - 40; i += 2) {
      const sample = TRACK_SAMPLES[i];
      const fraction = sample.s / TRACK_LENGTH;
      if (!inRanges(fraction, GUARDRAIL_CONTINUOUS_RANGES)) continue;
      if (Math.abs(sample.curvature) < 0.0105) continue;
      if (sample.s - lastWallS < 130) continue;
      if (Math.abs(sample.curvature) < Math.abs(TRACK_SAMPLES[i - 30].curvature)) continue;
      if (Math.abs(sample.curvature) < Math.abs(TRACK_SAMPLES[i + 30].curvature)) continue;
      lastWallS = sample.s;
      const side = sample.curvature > 0 ? -1 : 1;
      const stacks = isHigh ? 13 : 9;
      for (let k = 0; k < stacks; k++) {
        const idx = wrapIndex(i + (k - (stacks >> 1)) * 2);
        const s2 = TRACK_SAMPLES[idx];
        const offset = side * (s2.corridorHalf + 2.05);
        const x = s2.x + s2.nx * offset;
        const z = s2.z + s2.nz * offset;
        const ground = clamp(
          options.heightAt(x, z),
          shoulderYAt(s2, offset) - 0.65,
          shoulderYAt(s2, offset) + 0.45
        );
        const chunk = chunkOf(s2.s / TRACK_LENGTH);
        for (let level = 0; level < 3; level++) {
          const color = tireColors[(k + level) % tireColors.length];
          const shade = 0.85 + hash2(idx, level * 3) * 0.3;
          chunk.props.torus(
            [x, ground + 0.17 + level * 0.31, z],
            hash2(idx, level) * Math.PI,
            0.33, 0.165,
            isHigh ? 11 : 8, isHigh ? 6 : 5,
            [color[0] * shade, color[1] * shade, color[2] * shade]
          );
        }
        stats.tireStacks++;
        colliders.push({ kind: "circle", x, z, radius: 0.62, tag: "tire-stack" });
      }
    }
  }

  // -----------------------------------------------------------------------
  // Road wear decals. Atlas quads and broken longitudinal ribbons that
  // break the wide flat gray ribbon: cracks, tar patches, worn paint
  // repair, tire polish in the wheel bands, gravel spill at the edge,
  // oil stains and tar seams. Heights ride the crown and rut profile
  // through roadHeightAt, lifts staggered against z fighting.
  // -----------------------------------------------------------------------
  const ATLAS: Record<string, [number, number, number, number]> = {
    crack: [0.01, 0.51, 0.24, 0.99],
    patch: [0.26, 0.51, 0.49, 0.99],
    paint: [0.51, 0.51, 0.74, 0.99],
    polish: [0.76, 0.51, 0.99, 0.99],
    gravel: [0.01, 0.01, 0.24, 0.49],
    oil: [0.26, 0.01, 0.49, 0.49],
    seam: [0.51, 0.01, 0.74, 0.49],
    repair: [0.76, 0.01, 0.99, 0.49]
  };
  const decalQuad = (
    sample: TrackSample,
    offset: number,
    along: number,
    width: number,
    length: number,
    yawJitter: number,
    cell: string,
    color: Rgb,
    lift: number
  ): void => {
    const chunk = chunkOf(sample.s / TRACK_LENGTH);
    const cos = Math.cos(yawJitter);
    const sin = Math.sin(yawJitter);
    // Corners pull toward the center by a hashed amount, so the quad
    // silhouette is an irregular worn shape, never a clean rectangle.
    // Every grid vertex samples the spline at its own station and
    // reads roadHeightAt there: the old centre sample plus slope
    // extrapolation floated paint segments on crests and hairpins,
    // where grade and heading both change inside one 5.4 m quad.
    const cornerSeed = Math.abs(sample.s * 0.37 + offset * 13.1 + width * 7.7);
    const point = (dw: number, da: number): Vec3 => {
      const edgeW = width > 0 ? Math.abs(dw) / (width / 2) : 0;
      const edgeA = length > 0 ? Math.abs(da) / (length / 2) : 0;
      const pullW = 1 - edgeW * (1 - (0.78 + hash2(
        cornerSeed + Math.sign(dw) * 3.3, Math.sign(da) * 5.9) * 0.22));
      const pullA = 1 - edgeA * (1 - (0.82 + hash2(
        cornerSeed - Math.sign(dw) * 1.7, Math.sign(da) * 9.4) * 0.18));
      const w = dw * pullW;
      const a = da * pullA;
      const localOffset = offset + w * cos - a * sin;
      const localAlong = along + w * sin + a * cos;
      const station = sampleAtDistance(sample.s + localAlong);
      const x = station.x + station.nx * localOffset;
      const z = station.z + station.nz * localOffset;
      const y = options.roadHeightAt(station, clamp(localOffset, -7.6, 7.6))
        + lift;
      return [x, y, z];
    };
    const alongSegs = Math.max(1, Math.min(8, Math.ceil(length / 1.1)));
    const acrossSegs = Math.max(1, Math.min(6, Math.ceil(width / 1.1)));
    const uv = ATLAS[cell];
    const ids: number[][] = [];
    for (let i = 0; i <= alongSegs; i++) {
      ids.push([]);
      const da = (i / alongSegs - 0.5) * length;
      for (let j = 0; j <= acrossSegs; j++) {
        const dw = (j / acrossSegs - 0.5) * width;
        ids[i].push(chunk.wear.vertex(
          point(dw, da), color,
          uv[0] + (j / acrossSegs) * (uv[2] - uv[0]),
          uv[1] + (i / alongSegs) * (uv[3] - uv[1])
        ));
      }
    }
    for (let i = 0; i < alongSegs; i++) {
      for (let j = 0; j < acrossSegs; j++) {
        const a = ids[i][j];
        const b = ids[i][j + 1];
        const c = ids[i + 1][j];
        const d = ids[i + 1][j + 1];
        // b across, c along: across cross along faces up.
        chunk.wear.indices.push(a, b, c, b, d, c);
      }
    }
    stats.wearDecals++;
  };

  {
    const wearRandom = rng(777123);
    const scatterCount = Math.round(620 * density);
    for (let i = 0; i < scatterCount; i++) {
      // Inside the road relief corridors the relief mesh carries its
      // own ground hugging wear. Stacking these flat atlas quads on
      // top was the square patch read in the garage and coffee
      // foreground, so scatter lands only outside the corridors and
      // keeps its count there.
      let fraction = 0;
      let placed = false;
      for (let attempt = 0; attempt < 24 && !placed; attempt++) {
        fraction = wearRandom() < 0.62
          ? 0.345 + wearRandom() * 0.40
          : 0.90 + wearRandom() * 0.25;
        placed = !inRoadReliefCorridor(fraction);
      }
      if (!placed) continue;
      const sample = sampleAtFraction(fraction);
      const roll = wearRandom();
      if (roll < 0.34) {
        decalQuad(sample, (wearRandom() - 0.5) * 9.6, 0,
          1.4 + wearRandom() * 2.2, 1.6 + wearRandom() * 2.6,
          (wearRandom() - 0.5) * 1.4, "crack",
          [0.9, 0.9, 0.9], 0.030);
      } else if (roll < 0.58) {
        const pale = wearRandom() < 0.12;
        decalQuad(sample, (wearRandom() - 0.5) * 8.8, 0,
          1.4 + wearRandom() * 1.6, 2.6 + wearRandom() * 3.4,
          (wearRandom() - 0.5) * 0.5, pale ? "repair" : "patch",
          [0.88, 0.88, 0.88], 0.026);
      } else if (roll < 0.72) {
        const side = wearRandom() < 0.5 ? -1 : 1;
        decalQuad(sample, side * (5.7 + wearRandom() * 1.1), 0,
          1.1 + wearRandom() * 1.3, 1.6 + wearRandom() * 2.4,
          (wearRandom() - 0.5) * 0.8, "gravel",
          [0.95, 0.92, 0.86], 0.034);
      } else if (roll < 0.84) {
        decalQuad(sample, (wearRandom() - 0.5) * 3.4, 0,
          1.2 + wearRandom() * 1.6, 1.8 + wearRandom() * 2.6,
          (wearRandom() - 0.5) * 0.7, "oil",
          [0.9, 0.9, 0.92], 0.028);
      } else {
        const side = wearRandom() < 0.5 ? -1 : 1;
        decalQuad(sample, side * (2.6 + wearRandom() * 2.2), 0,
          0.5 + wearRandom() * 0.4, 3.4 + wearRandom() * 3.4,
          (wearRandom() - 0.5) * 0.24, "seam",
          [0.9, 0.9, 0.9], 0.032);
      }
    }

    // Worn paint repair: center dashes and edge line segments laid
    // over the texture paint in broken runs, brighter where repainted.
    for (let s = 0; s < TRACK_LENGTH; s += 6) {
      const fraction = s / TRACK_LENGTH;
      if (!inRanges(fraction, GUARDRAIL_CONTINUOUS_RANGES)) continue;
      // Relief markings carry the paint inside their corridors.
      if (inRoadReliefCorridor(fraction)) continue;
      const sample = sampleAtFraction(fraction);
      if (valueNoise(s * 0.021, 4.4) > 0.42) {
        decalQuad(sample, 0, 0, 0.16, 3.0, 0, "paint", [0.98, 0.88, 0.62], 0.036);
      }
      for (const side of [-1, 1]) {
        if (valueNoise(s * 0.017, side * 8.8) > 0.48) {
          decalQuad(sample, side * 5.32, 0, 0.15, 5.4, 0, "paint",
            [0.96, 0.95, 0.90], 0.035);
        }
      }
    }

    // Tire polish ribbons in both wheel bands, broken by noise so
    // the darkening follows braking and cornering load, not a rule.
    for (const side of [-1, 1]) {
      let rows: Array<Array<{ p: Vec3; c: Rgb; u: number; v: number }>> = [];
      let rowChunk: ChunkBuilders | null = null;
      const flush = (): void => {
        if (rowChunk && rows.length >= 2) rowChunk.wear.ribbon(rows);
        rows = [];
        rowChunk = null;
      };
      for (let i = 0; i < SAMPLE_COUNT; i += 2) {
        const sample = TRACK_SAMPLES[i];
        const fraction = sample.s / TRACK_LENGTH;
        const load = valueNoise(sample.s * 0.012, side * 2.2)
          + Math.abs(sample.curvature) * 26;
        if (!inRanges(fraction, GUARDRAIL_CONTINUOUS_RANGES) || load < 0.52
          || inRoadReliefCorridor(fraction)) {
          flush();
          continue;
        }
        const chunk = chunkOf(fraction);
        if (rowChunk && chunk !== rowChunk) flush();
        rowChunk = chunk;
        const center = side * (1.7 + Math.sin(sample.s * 0.008 + side) * 0.22);
        const strength = clamp((load - 0.52) * 1.6, 0.25, 1);
        const row: Array<{ p: Vec3; c: Rgb; u: number; v: number }> = [];
        for (const [dw, u] of [[-0.46, 0.76], [0, 0.875], [0.46, 0.99]] as const) {
          const offset = center + dw;
          row.push({
            p: [
              sample.x + sample.nx * offset,
              options.roadHeightAt(sample, offset) + 0.024,
              sample.z + sample.nz * offset
            ],
            c: [strength, strength, strength * 1.02],
            u,
            v: 0.51 + ((sample.s / 7) % 1) * 0.48
          });
        }
        if (side < 0) row.reverse();
        rows.push(row);
      }
      flush();
    }
  }

  // -----------------------------------------------------------------------
  // Scatter dressing behind the rail: rocks, gravel spill, leaf
  // litter, puddles, wildflowers and a timber fence set back behind
  // the ditch. The old fence stood at 9.7 m, inside the ditch and
  // colliding with the rail line at 9.35 m; it now sits at 12.7 m.
  // -----------------------------------------------------------------------
  const rocks: Placement[] = [];
  const gravel: Placement[] = [];
  const litter: Placement[] = [];
  const puddles: Placement[] = [];
  const flowers: Placement[] = [];
  const fencePosts: Placement[] = [];
  const fenceRails: Placement[] = [];

  const rockPalette = [0x6b6257, 0x7a6a55, 0x5d5a52, 0x86745c, 0x4f554c].map((c) => new THREE.Color(c));
  const litterPalette = [0x5a4a2c, 0x6d5a33, 0x44552e, 0x7a6638, 0x3d4c2a].map((c) => new THREE.Color(c));
  const flowerPalette = [0xe8c84a, 0xf2ead2, 0xb58ac8, 0xe08a4c, 0xd96a7a].map((c) => new THREE.Color(c));
  const woodPalette = [0x6e5136, 0x7d5f40, 0x5d4430, 0x8a6b48].map((c) => new THREE.Color(c));

  const placeOnBank = (
    list: Placement[],
    fraction: number,
    side: number,
    minOffset: number,
    maxOffset: number,
    scaleMin: number,
    scaleMax: number,
    palette: THREE.Color[],
    flatten = 1
  ): void => {
    const sample = sampleAtFraction(fraction);
    const offset = side * (minOffset + random() * (maxOffset - minOffset));
    const along = (random() - 0.5) * 3.2;
    const x = sample.x + sample.nx * offset + sample.tx * along;
    const z = sample.z + sample.nz * offset + sample.tz * along;
    const scale = scaleMin + random() * (scaleMax - scaleMin);
    // Shoulder scatter grounds on the road profile without a terrain
    // probe, bank scatter grounds on the terrain.
    const groundY = Math.abs(offset) < 8.6
      ? options.roadHeightAt(sample, clamp(offset, -7.6, 7.6)) - 0.02
      : options.heightAt(x, z);
    list.push({
      x,
      y: groundY + scale * 0.16 * flatten,
      z,
      yaw: random() * Math.PI * 2,
      tiltX: (random() - 0.5) * 0.55,
      tiltZ: (random() - 0.5) * 0.55,
      sx: scale * (0.75 + random() * 0.7),
      sy: scale * flatten * (0.65 + random() * 0.7),
      sz: scale * (0.75 + random() * 0.7),
      color: palette[Math.floor(random() * palette.length)].clone()
        .multiplyScalar(0.82 + random() * 0.36)
    });
  };

  const SCATTER_RANGES: Array<[number, number]> = [
    [0.345, 0.745],
    [0.94, 1.15]
  ];
  for (const [start, end] of SCATTER_RANGES) {
    const length = (end - start) * TRACK_LENGTH;
    const steps = Math.floor(length / 2.1);
    for (let i = 0; i < steps; i++) {
      const fraction = start + (i / steps) * (end - start);
      const sample = sampleAtFraction(fraction);
      for (const side of [-1, 1]) {
        if (random() < 0.62 * density) {
          placeOnBank(rocks, fraction, side, 10.4, 19, 0.16, 0.95, rockPalette, 0.72);
        }
        const gravelCount = Math.round((2 + random() * 3) * density);
        for (let g = 0; g < gravelCount; g++) {
          placeOnBank(gravel, fraction, side, 6.7, 9.0, 0.05, 0.20, rockPalette, 0.55);
        }
        const litterCount = Math.round((2 + random() * 4) * density);
        for (let l = 0; l < litterCount; l++) {
          placeOnBank(litter, fraction, side, 8.9, 17, 0.35, 1.15, litterPalette, 0.06);
        }
        if (random() < 0.55 * density) {
          const flowerCount = 2 + Math.floor(random() * 5);
          for (let f = 0; f < flowerCount; f++) {
            placeOnBank(flowers, fraction, side, 10.6, 16.5, 0.05, 0.13, flowerPalette, 1.5);
          }
        }
      }
      // Roadside puddle scatter retired: it stacked a third pale disc
      // system over relief and world puddles and read as floating
      // half circles. Relief rut puddles own the wet road read.
      // Timber fence behind the ditch on the coffee and spawn sides.
      const wrapped = ((fraction % 1) + 1) % 1;
      const fenceSector = (wrapped > 0.375 && wrapped < 0.4805) || wrapped > 0.955 || wrapped < 0.10;
      if (fenceSector && i % 2 === 0) {
        for (const side of [-1, 1]) {
          if (random() < 0.30) continue;
          const offset = side * 12.7;
          const x = sample.x + sample.nx * offset;
          const z = sample.z + sample.nz * offset;
          const y = options.heightAt(x, z);
          if (Math.abs(y - sample.y) > 6) continue;
          const color = woodPalette[Math.floor(random() * woodPalette.length)].clone()
            .multiplyScalar(0.85 + random() * 0.3);
          fencePosts.push({
            x, y: y + 0.42, z,
            yaw: sample.heading, tiltX: (random() - 0.5) * 0.06, tiltZ: (random() - 0.5) * 0.06,
            sx: 0.11, sy: 0.9 + random() * 0.18, sz: 0.11, color
          });
          if (random() < 0.82) {
            fenceRails.push({
              x: x + sample.tx * 2.1, y: y + 0.68, z: z + sample.tz * 2.1,
              yaw: -sample.heading, tiltX: 0, tiltZ: (random() - 0.5) * 0.035,
              sx: 4.25, sy: 0.075, sz: 0.055, color: color.clone().multiplyScalar(0.94)
            });
            fenceRails.push({
              x: x + sample.tx * 2.1, y: y + 0.38, z: z + sample.tz * 2.1,
              yaw: -sample.heading, tiltX: 0, tiltZ: (random() - 0.5) * 0.035,
              sx: 4.25, sy: 0.07, sz: 0.05, color: color.clone().multiplyScalar(0.88)
            });
          }
        }
      }
    }
  }

  const rockMaterial = new THREE.MeshStandardMaterial({
    roughness: 0.96, metalness: 0, envMapIntensity: 0.30, flatShading: true
  });
  const litterMaterial = new THREE.MeshStandardMaterial({
    roughness: 1, metalness: 0, envMapIntensity: 0.16,
    polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2
  });
  const puddleMaterial = new THREE.MeshStandardMaterial({
    color: 0x24333c, roughness: 0.05, metalness: 0.0, envMapIntensity: 0.9,
    transparent: true, opacity: 0.38, depthWrite: false,
    polygonOffset: true, polygonOffsetFactor: -5, polygonOffsetUnits: -5
  });
  const flowerMaterial = new THREE.MeshStandardMaterial({
    roughness: 0.72, metalness: 0, envMapIntensity: 0.35,
    emissive: 0x1a1408, emissiveIntensity: 0.35
  });
  const woodMaterial = new THREE.MeshStandardMaterial({
    roughness: 0.92, metalness: 0, envMapIntensity: 0.28
  });

  const litterGeometry = new THREE.CircleGeometry(0.62, 10);
  litterGeometry.rotateX(-Math.PI / 2);
  // Spatial bins: circuit-wide scatter meshes submitted every rock,
  // puddle and fence in every frame. Bins cull by frustum for real.
  const binned = (
    geometry: THREE.BufferGeometry, material: THREE.Material,
    placements: Placement[], cast: boolean, receive: boolean
  ): THREE.InstancedMesh[] => {
    const bins = new Map<string, Placement[]>();
    for (const item of placements) {
      const key = `${Math.floor(item.x / 150)},${Math.floor(item.z / 150)}`;
      const bin = bins.get(key) ?? [];
      bin.push(item);
      bins.set(key, bin);
    }
    return [...bins.values()].map((bin) => makeInstanced(geometry, material, bin, cast, receive));
  };
  const scatterMeshes = [
    ...binned(new THREE.DodecahedronGeometry(0.62, 0), rockMaterial, rocks, true, true),
    ...binned(new THREE.TetrahedronGeometry(0.55, 0), rockMaterial, gravel, false, true),
    ...binned(litterGeometry, litterMaterial, litter, false, true),
    ...binned(new THREE.CircleGeometry(0.72, 18), puddleMaterial, puddles, false, false),
    ...binned(new THREE.IcosahedronGeometry(0.62, 0), flowerMaterial, flowers, false, false),
    ...binned(new THREE.BoxGeometry(1, 1, 1), woodMaterial, fencePosts, true, true),
    ...binned(new THREE.BoxGeometry(1, 1, 1), woodMaterial, fenceRails, true, true)
  ];
  for (const mesh of scatterMeshes) group.add(mesh);
  const scatterInstances = rocks.length + gravel.length + litter.length + puddles.length
    + flowers.length + fencePosts.length + fenceRails.length;
  const scatterTriangles = rocks.length * 36 + gravel.length * 4 + litter.length * 10
    + puddles.length * 18 + flowers.length * 20
    + (fencePosts.length + fenceRails.length) * 12;

  // -----------------------------------------------------------------------
  // Chunk assembly. Post geometry is a C channel in unit height space,
  // origin at the foot, local +Z toward the road, scaled per instance
  // to the buried length each post needs.
  // -----------------------------------------------------------------------
  const postBuilder = new Builder();
  {
    const web: Rgb = [0.82, 0.85, 0.88];
    const flange: Rgb = [0.68, 0.71, 0.75];
    postBuilder.box([0, 0.5, -0.045], [1, 0, 0], UP, [0, 0, 1], [0.15, 1, 0.035], web);
    postBuilder.box([-0.058, 0.5, 0.005], [1, 0, 0], UP, [0, 0, 1], [0.035, 1, 0.135], flange);
    postBuilder.box([0.058, 0.5, 0.005], [1, 0, 0], UP, [0, 0, 1], [0.035, 1, 0.135], flange);
  }
  const postGeometry = postBuilder.build();
  const postTriangles = postBuilder.triangles;

  let chunkTriangles = 0;
  let chunkDraws = 0;
  const cullMeshes: Array<{
    mesh: THREE.Mesh; center: THREE.Vector3; radius: number;
    triangles: number; range: number; shadow: boolean;
  }> = [];
  const registerCull = (mesh: THREE.Mesh, triangles: number,
    range: number, shadow: boolean): void => {
    const sphere = (mesh as THREE.InstancedMesh).boundingSphere
      ?? mesh.geometry.boundingSphere;
    if (!sphere) return;
    cullMeshes.push({
      mesh, center: sphere.center.clone(), radius: sphere.radius,
      triangles, range, shadow
    });
  };
  const addChunkMesh = (
    builder: Builder,
    material: THREE.Material,
    castShadow: boolean,
    receiveShadow: boolean,
    renderOrder = 0,
    name = "roadside"
  ): void => {
    if (builder.empty) return;
    const mesh = new THREE.Mesh(builder.build(), material);
    mesh.name = name;
    mesh.castShadow = castShadow;
    mesh.receiveShadow = receiveShadow;
    mesh.renderOrder = renderOrder;
    mesh.frustumCulled = true;
    group.add(mesh);
    chunkTriangles += builder.triangles;
    chunkDraws++;
    const range = name === "roadWear" || name === "drainageDitch"
      ? 340 : name === "rumbleShoulder" ? 420 : 560;
    registerCull(mesh, builder.triangles, range, castShadow);
  };

  for (const mesh of scatterMeshes) {
    const count = mesh.count;
    const geoTris = (mesh.geometry.index ? mesh.geometry.index.count
      : mesh.geometry.attributes.position.count) / 3;
    registerCull(mesh, geoTris * count, 300, mesh.castShadow);
  }
  for (const chunk of chunks) {
    addChunkMesh(chunk.rail, galvanizedMaterial, isHigh, true, 0, "guardrailRibbon");
    addChunkMesh(chunk.props, propMaterial, isHigh, true, 0, "roadsideProps");
    addChunkMesh(chunk.shoulder, shoulderMaterial, false, true, 0, "rumbleShoulder");
    addChunkMesh(chunk.ditch, ditchMaterial, false, false, 1, "drainageDitch");
    addChunkMesh(chunk.wear, wearMaterial, false, true, 2, "roadWear");
    addChunkMesh(chunk.chevron, chevronMaterial, isHigh, true, 0, "chevronBoards");
    if (chunk.posts.length > 0) {
      const mesh = makeInstanced(postGeometry, postMaterial, chunk.posts, isHigh, true);
      mesh.name = "guardrailPosts";
      mesh.frustumCulled = true;
      mesh.computeBoundingSphere();
      group.add(mesh);
      registerCull(mesh, postTriangles * chunk.posts.length, 460, isHigh);
      chunkTriangles += postTriangles * chunk.posts.length;
      chunkDraws++;
    }
  }

  stats.instances = scatterInstances + stats.posts;
  stats.trianglesEstimate = scatterTriangles + chunkTriangles;
  stats.chunkDraws = chunkDraws;
  stats.draws = chunkDraws + scatterMeshes.length;
  stats.colliders = colliders.length;
  stats.visibleDraws = stats.draws;
  stats.visibleTriangles = stats.trianglesEstimate;
  const update = (focus: { x: number; z: number }): void => {
    let draws = 0;
    let triangles = 0;
    let shadowDraws = 0;
    for (const entry of cullMeshes) {
      const dist = Math.hypot(focus.x - entry.center.x,
        focus.z - entry.center.z) - entry.radius;
      const visible = dist < entry.range;
      entry.mesh.visible = visible;
      // Shadow whitelist by distance: rail and props past the shadow
      // camera reach stop replaying into the shadow map.
      const cast = visible && entry.shadow && dist < 110;
      entry.mesh.castShadow = cast;
      if (visible) { draws++; triangles += entry.triangles; }
      if (cast) shadowDraws++;
    }
    stats.visibleDraws = draws;
    stats.visibleTriangles = Math.round(triangles);
    stats.shadowDraws = shadowDraws;
  };
  return { group, stats, colliders, update };
}
