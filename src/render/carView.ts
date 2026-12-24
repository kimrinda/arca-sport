// Hero car rendering for Arca Sport.
//
// Four original procedural cars share one construction system: a smooth
// lofted lower body with many sections and ring points, a separate lofted
// greenhouse, merged detail parts grouped by material, detailed wheels and
// a simple interior. No downloaded models and no real brand marks. Every
// silhouette, light signature, grille, wing and wheel design is drawn from
// the per car profile table below so each class reads differently at a
// glance while the dimensions always come from the sim spec.
//
// Local space: forward is +X, up is +Y, right side is +Z. The group is
// rotated with rotation.y = -yaw, matching the sim heading convention.

import * as THREE from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import type { CarState } from "../sim/car.js";
import { getCarSpec, type CarId, type CarSpec } from "../sim/cars.js";

export type CarViewMode = "exterior" | "hood" | "cockpit" | "bumper";

// ---------------------------------------------------------------------------
// Spec resolution
// ---------------------------------------------------------------------------

const FALLBACK_SPEC = {
  id: "kaze-gt",
  name: "Kaze GT",
  colors: [0xb3232a, 0x1d4e89, 0xe8e6df, 0x15171c],
  length: 4.72,
  width: 1.95,
  wheelbase: 2.82,
  trackWidth: 1.66,
  rideHeight: 0.13,
  wheelRadius: 0.35,
  frontAxle: 1.42,
  rearAxle: 1.40
} as unknown as CarSpec;

function finiteOr(value: unknown, fallback: number): number {
  return typeof value === "number" && Number.isFinite(value) && value > 0 ? value : fallback;
}

function resolveSpec(input?: CarSpec | CarId | string | boolean): CarSpec {
  let spec: CarSpec | undefined;
  if (input && typeof input === "object") {
    let base: CarSpec = FALLBACK_SPEC;
    const id = (input as { id?: unknown }).id;
    if (typeof id === "string") {
      try { base = getCarSpec(id as CarId) ?? FALLBACK_SPEC; } catch { base = FALLBACK_SPEC; }
    }
    spec = { ...base, ...input } as CarSpec;
  } else if (typeof input === "string") {
    try { spec = getCarSpec(input as CarId) ?? undefined; } catch { spec = undefined; }
    if (!spec) spec = { ...FALLBACK_SPEC, id: input } as CarSpec;
  } else {
    try { spec = getCarSpec("kaze-gt" as CarId) ?? FALLBACK_SPEC; } catch { spec = FALLBACK_SPEC; }
  }
  const raw = spec as unknown as Record<string, unknown>;
  const fb = FALLBACK_SPEC as unknown as Record<string, number>;
  for (const key of ["length", "width", "wheelbase", "trackWidth", "rideHeight", "wheelRadius", "frontAxle", "rearAxle"]) {
    raw[key] = finiteOr(raw[key], fb[key]);
  }
  if (typeof raw.id !== "string" || !raw.id) raw.id = "kaze-gt";
  return spec;
}

function parseColor(value: unknown): number | undefined {
  if (typeof value === "number" && Number.isFinite(value)) return value;
  if (typeof value === "string") {
    const cleaned = value.trim().replace(/^#/, "");
    const parsed = Number.parseInt(cleaned, 16);
    if (Number.isFinite(parsed)) return parsed;
  }
  if (value && typeof value === "object") {
    const record = value as Record<string, unknown>;
    return parseColor(record.hex ?? record.color ?? record.value);
  }
  return undefined;
}

function specColor(spec: CarSpec): number {
  const colors = (spec as unknown as { colors?: unknown }).colors;
  if (Array.isArray(colors)) {
    for (const entry of colors) {
      const parsed = parseColor(entry);
      if (parsed !== undefined) return parsed;
    }
  }
  return parseColor(colors) ?? 0xb3232a;
}

// ---------------------------------------------------------------------------
// Per car design profiles. Heights are metres at a nominal 4.68 m length and
// get scaled gently with the spec length. Cabin x values are fractions of
// length, negative toward the tail.
// ---------------------------------------------------------------------------

type GrilleKind = "honeycomb" | "slatsV" | "diamond" | "slatsH";

interface Profile {
  belt: number; noseTop: number; hoodTop: number; cowlTop: number;
  deckTop: number; tailTop: number; roofTop: number;
  cabinFront: number; cabinRear: number; roofFront: number; roofRear: number;
  cabinHalf: number; haunch: number; fenderPeak: number; archLip: number;
  archGap: number; shoulderDrop: number; hoodCrown: number; deckCrown: number;
  grille: GrilleKind; grilleW: number; grilleH: number; grilleY: number;
  head: "twin" | "slim" | "swept" | "angular";
  tail: "pods" | "slimL" | "bar" | "hex";
  wing: "gt" | "ducktail" | "ducktailTall" | "active";
  exhaust: "quad" | "dualTrap" | "dual" | "center";
  wheel: "twin5" | "splitY" | "twist5" | "star5";
  rimColor: number; accent: number; caliper: number;
  roof: "carbon" | "paint" | "black";
  hoodVent: "twinLouver" | "creases" | "centerVent" | "nostrils";
  sideVent: "frontVent" | "fenderSlash" | "sculpt" | "scoop";
  splitter: number; diffuserFins: number; creaseY: number;
  mirror: "sport" | "clean" | "teardrop" | "blade";
  seatColor: number; canards: number; rearBench: boolean;
}

const PROFILES: Record<string, Profile> = {
  // Japanese AWD twin turbo GT coupe: muscular, wide, tall beltline, big
  // haunches, deep splitter, pedestal GT wing, quad exhaust.
  "kaze-gt": {
    belt: 0.92, noseTop: 0.68, hoodTop: 0.80, cowlTop: 0.90, deckTop: 0.95,
    tailTop: 0.90, roofTop: 1.32, cabinFront: 0.14, cabinRear: -0.30,
    roofFront: 0.04, roofRear: -0.19, cabinHalf: 0.83, haunch: 0.055,
    fenderPeak: 0.035, archLip: 0.042, archGap: 0.056, shoulderDrop: 0.20,
    hoodCrown: 0.035, deckCrown: 0.02, grille: "honeycomb", grilleW: 0.52,
    grilleH: 0.30, grilleY: 0.46, head: "twin", tail: "pods", wing: "gt",
    exhaust: "quad", wheel: "twin5", rimColor: 0x8a6b48, accent: 0xd7263d,
    caliper: 0xc22430, roof: "carbon", hoodVent: "twinLouver",
    sideVent: "frontVent", splitter: 1.15, diffuserFins: 5, creaseY: 0.72,
    mirror: "sport", seatColor: 0x1c1e24, canards: 2, rearBench: true
  },
  // German RWD performance coupe: clean surfacing, long hood, short deck,
  // slim lights, subtle ducktail, thin split spoke wheels, cognac cabin.
  "alpen-rs": {
    belt: 0.90, noseTop: 0.66, hoodTop: 0.78, cowlTop: 0.88, deckTop: 0.92,
    tailTop: 0.88, roofTop: 1.34, cabinFront: 0.15, cabinRear: -0.28,
    roofFront: 0.05, roofRear: -0.17, cabinHalf: 0.82, haunch: 0.030,
    fenderPeak: 0.020, archLip: 0.026, archGap: 0.046, shoulderDrop: 0.17,
    hoodCrown: 0.028, deckCrown: 0.015, grille: "slatsV", grilleW: 0.58,
    grilleH: 0.24, grilleY: 0.48, head: "slim", tail: "slimL",
    wing: "ducktail", exhaust: "dualTrap", wheel: "splitY",
    rimColor: 0xc9ccd1, accent: 0x2e6fd8, caliper: 0x2456c8, roof: "paint",
    hoodVent: "creases", sideVent: "fenderSlash", splitter: 0.80,
    diffuserFins: 4, creaseY: 0.74, mirror: "clean", seatColor: 0x5a3d2a,
    canards: 0, rearBench: true
  },
  // Japanese FR turbo coupe: sleek, low nose, very long hood, cabin set far
  // back, fender peaks, teardrop glass, tall integrated ducktail.
  "sakura-rz": {
    belt: 0.84, noseTop: 0.58, hoodTop: 0.70, cowlTop: 0.82, deckTop: 0.88,
    tailTop: 0.84, roofTop: 1.24, cabinFront: 0.08, cabinRear: -0.32,
    roofFront: -0.02, roofRear: -0.21, cabinHalf: 0.79, haunch: 0.040,
    fenderPeak: 0.055, archLip: 0.030, archGap: 0.049, shoulderDrop: 0.15,
    hoodCrown: -0.012, deckCrown: 0.02, grille: "diamond", grilleW: 0.40,
    grilleH: 0.18, grilleY: 0.40, head: "swept", tail: "bar",
    wing: "ducktailTall", exhaust: "dual", wheel: "twist5",
    rimColor: 0x3c4147, accent: 0xe58bb1, caliper: 0xd94f70, roof: "black",
    hoodVent: "centerVent", sideVent: "sculpt", splitter: 0.90,
    diffuserFins: 4, creaseY: 0.66, mirror: "teardrop", seatColor: 0x26202a,
    canards: 1, rearBench: true
  },
  // Italian mid engine V10: low wide wedge, cab forward, huge side intake,
  // vented engine deck with visible plenums, center exhaust, active blade.
  "vulcano-v10": {
    belt: 0.86, noseTop: 0.56, hoodTop: 0.64, cowlTop: 0.78, deckTop: 0.90,
    tailTop: 0.86, roofTop: 1.18, cabinFront: 0.22, cabinRear: -0.08,
    roofFront: 0.11, roofRear: -0.05, cabinHalf: 0.81, haunch: 0.070,
    fenderPeak: 0.040, archLip: 0.040, archGap: 0.058, shoulderDrop: 0.19,
    hoodCrown: -0.008, deckCrown: 0.035, grille: "slatsH", grilleW: 0.62,
    grilleH: 0.20, grilleY: 0.38, head: "angular", tail: "hex",
    wing: "active", exhaust: "center", wheel: "star5", rimColor: 0x17181c,
    accent: 0xf5c518, caliper: 0xf0b90b, roof: "carbon",
    hoodVent: "nostrils", sideVent: "scoop", splitter: 1.30,
    diffuserFins: 6, creaseY: 0.70, mirror: "blade", seatColor: 0x20181a,
    canards: 2, rearBench: false
  }
};

function profileFor(id: string): Profile {
  const key = id.toLowerCase();
  if (PROFILES[key]) return PROFILES[key];
  if (key.includes("alpen")) return PROFILES["alpen-rs"];
  if (key.includes("sakura")) return PROFILES["sakura-rz"];
  if (key.includes("vulcano") || key.includes("volcano")) return PROFILES["vulcano-v10"];
  return PROFILES["kaze-gt"];
}

// ---------------------------------------------------------------------------
// Procedural canvas textures, cached for the whole session. Guarded so the
// module can also load outside a browser for budget checks.
// ---------------------------------------------------------------------------

const textureCache = new Map<string, THREE.Texture | null>();

function makeCanvas(width: number, height: number): [HTMLCanvasElement, CanvasRenderingContext2D] | null {
  if (typeof document === "undefined") return null;
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  return ctx ? [canvas, ctx] : null;
}

function canvasTexture(key: string, build: () => THREE.Texture | null): THREE.Texture | null {
  if (!textureCache.has(key)) textureCache.set(key, build());
  return textureCache.get(key) ?? null;
}

function finishTexture(canvas: HTMLCanvasElement, srgb: boolean, repeatX = 1, repeatY = 1): THREE.Texture {
  const texture = new THREE.CanvasTexture(canvas);
  texture.wrapS = THREE.RepeatWrapping;
  texture.wrapT = THREE.RepeatWrapping;
  texture.repeat.set(repeatX, repeatY);
  texture.anisotropy = 8;
  if (srgb) texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}

// Soft sky gradient with a sun blob and dark ground band. Assigned as a
// material env map so clearcoat paint, glass and chrome pick up believable
// reflections even though the scene itself has no environment map.
function envTexture(): THREE.Texture | null {
  return canvasTexture("env", () => {
    const made = makeCanvas(512, 256);
    if (!made) return null;
    const [canvas, ctx] = made;
    const sky = ctx.createLinearGradient(0, 0, 0, 256);
    sky.addColorStop(0, "#7fb2d9");
    sky.addColorStop(0.42, "#cfe4ee");
    sky.addColorStop(0.52, "#f4e8cf");
    sky.addColorStop(0.56, "#5d6650");
    sky.addColorStop(1, "#23281f");
    ctx.fillStyle = sky;
    ctx.fillRect(0, 0, 512, 256);
    const sun = ctx.createRadialGradient(150, 92, 2, 150, 92, 70);
    sun.addColorStop(0, "rgba(255,250,230,1)");
    sun.addColorStop(0.25, "rgba(255,236,190,0.85)");
    sun.addColorStop(1, "rgba(255,236,190,0)");
    ctx.fillStyle = sun;
    ctx.fillRect(40, 0, 230, 200);
    ctx.fillStyle = "rgba(40,48,44,0.55)";
    for (let i = 0; i < 26; i++) {
      const w = 10 + ((i * 37) % 26);
      const h = 14 + ((i * 53) % 34);
      ctx.fillRect((i * 83) % 512, 142 - h, w, h);
    }
    const texture = finishTexture(canvas, true);
    texture.mapping = THREE.EquirectangularReflectionMapping;
    return texture;
  });
}

function flakeNormalTexture(): THREE.Texture | null {
  return canvasTexture("flake", () => {
    const made = makeCanvas(256, 256);
    if (!made) return null;
    const [canvas, ctx] = made;
    ctx.fillStyle = "rgb(128,128,255)";
    ctx.fillRect(0, 0, 256, 256);
    let seed = 1234567;
    const rand = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
    for (let i = 0; i < 5200; i++) {
      const r = 112 + Math.floor(rand() * 32);
      const g = 112 + Math.floor(rand() * 32);
      ctx.fillStyle = `rgb(${r},${g},255)`;
      ctx.fillRect(rand() * 256, rand() * 256, 1.4, 1.4);
    }
    return finishTexture(canvas, false, 10, 4);
  });
}

function carbonTexture(): THREE.Texture | null {
  return canvasTexture("carbon", () => {
    const made = makeCanvas(128, 128);
    if (!made) return null;
    const [canvas, ctx] = made;
    const cell = 16;
    for (let y = 0; y < 8; y++) {
      for (let x = 0; x < 8; x++) {
        const horizontal = (x + y) % 2 === 0;
        const grad = horizontal
          ? ctx.createLinearGradient(x * cell, y * cell, x * cell, (y + 1) * cell)
          : ctx.createLinearGradient(x * cell, y * cell, (x + 1) * cell, y * cell);
        grad.addColorStop(0, "#0c0d0f");
        grad.addColorStop(0.5, "#3a3f45");
        grad.addColorStop(1, "#0c0d0f");
        ctx.fillStyle = grad;
        ctx.fillRect(x * cell, y * cell, cell, cell);
      }
    }
    return finishTexture(canvas, true, 6, 6);
  });
}

function grilleTexture(kind: GrilleKind): THREE.Texture | null {
  return canvasTexture(`grille-${kind}`, () => {
    const made = makeCanvas(256, 256);
    if (!made) return null;
    const [canvas, ctx] = made;
    ctx.fillStyle = "#070809";
    ctx.fillRect(0, 0, 256, 256);
    ctx.strokeStyle = "#4b5258";
    ctx.lineWidth = 3;
    if (kind === "slatsV") {
      ctx.fillStyle = "#596168";
      for (let x = 6; x < 256; x += 26) ctx.fillRect(x, 0, 9, 256);
      ctx.fillStyle = "rgba(0,0,0,0.35)";
      for (let x = 6; x < 256; x += 26) ctx.fillRect(x + 6, 0, 3, 256);
    } else if (kind === "slatsH") {
      ctx.fillStyle = "#3c4249";
      for (let y = 8; y < 256; y += 30) ctx.fillRect(0, y, 256, 8);
    } else {
      const r = kind === "honeycomb" ? 17 : 20;
      for (let row = 0; row * r * 0.87 < 280; row++) {
        for (let col = -1; col * r * 1.5 < 280; col++) {
          const cx = col * r * 1.5;
          const cy = row * r * 0.87 + (col % 2 ? r * 0.435 : 0);
          ctx.beginPath();
          for (let k = 0; k < 6; k++) {
            const a = (k / 6) * Math.PI * 2 + Math.PI / 6;
            const px = cx + Math.cos(a) * r * 0.92;
            const py = cy + Math.sin(a) * r * 0.92;
            if (k === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
          }
          ctx.closePath();
          ctx.stroke();
        }
      }
    }
    return finishTexture(canvas, true, 3, 2);
  });
}

// Tire texture wraps around the lathe: u is circumference, v runs bead to
// bead across the profile, so the tread band sits in the middle rows and
// the sidewall rings near the edges. Symmetric top to bottom on purpose.
function tireTexture(): THREE.Texture | null {
  return canvasTexture("tire", () => {
    const made = makeCanvas(256, 256);
    if (!made) return null;
    const [canvas, ctx] = made;
    ctx.fillStyle = "#101214";
    ctx.fillRect(0, 0, 256, 256);
    // Sidewall rings and generic size ticks, no lettering.
    ctx.strokeStyle = "#23272b";
    ctx.lineWidth = 5;
    for (const y of [26, 44, 212, 230]) {
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(256, y); ctx.stroke();
    }
    ctx.fillStyle = "#2b3036";
    for (let x = 0; x < 256; x += 32) {
      ctx.fillRect(x, 56, 14, 5);
      ctx.fillRect(x + 8, 195, 14, 5);
    }
    // Tread: center rib, chevron blocks and shoulder sipes.
    ctx.fillStyle = "#171a1d";
    ctx.fillRect(0, 84, 256, 88);
    ctx.fillStyle = "#050607";
    ctx.fillRect(0, 124, 256, 8);
    ctx.fillRect(0, 96, 256, 5);
    ctx.fillRect(0, 155, 256, 5);
    ctx.strokeStyle = "#040505";
    ctx.lineWidth = 7;
    for (let x = -32; x < 288; x += 32) {
      ctx.beginPath();
      ctx.moveTo(x, 84); ctx.lineTo(x + 18, 124); ctx.lineTo(x, 172);
      ctx.stroke();
    }
    ctx.strokeStyle = "#2e3339";
    ctx.lineWidth = 2;
    for (let x = 0; x < 256; x += 16) {
      ctx.beginPath(); ctx.moveTo(x, 84); ctx.lineTo(x + 7, 96); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(x + 7, 160); ctx.lineTo(x, 172); ctx.stroke();
    }
    return finishTexture(canvas, true, 26, 1);
  });
}

function discTexture(): THREE.Texture | null {
  return canvasTexture("disc", () => {
    const made = makeCanvas(256, 256);
    if (!made) return null;
    const [canvas, ctx] = made;
    ctx.fillStyle = "#26282c";
    ctx.fillRect(0, 0, 256, 256);
    const ring = (r: number, style: string, width: number) => {
      ctx.strokeStyle = style;
      ctx.lineWidth = width;
      ctx.beginPath(); ctx.arc(128, 128, r, 0, Math.PI * 2); ctx.stroke();
    };
    ring(118, "#565d64", 16);
    ring(96, "#454b52", 30);
    ring(72, "#33383e", 18);
    ring(40, "#1d1f23", 26);
    ctx.fillStyle = "#101215";
    for (let i = 0; i < 24; i++) {
      const a = (i / 24) * Math.PI * 2;
      const r = i % 2 ? 88 : 104;
      ctx.beginPath();
      ctx.arc(128 + Math.cos(a) * r, 128 + Math.sin(a) * r, 4.5, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.strokeStyle = "#14161a";
    ctx.lineWidth = 6;
    for (let i = 0; i < 8; i++) {
      const a = (i / 8) * Math.PI * 2;
      ctx.beginPath();
      ctx.arc(128, 128, 80, a, a + 0.5);
      ctx.stroke();
    }
    ctx.fillStyle = "#6b727a";
    for (let i = 0; i < 5; i++) {
      const a = (i / 5) * Math.PI * 2;
      ctx.beginPath();
      ctx.arc(128 + Math.cos(a) * 26, 128 + Math.sin(a) * 26, 6, 0, Math.PI * 2);
      ctx.fill();
    }
    return finishTexture(canvas, true);
  });
}

function glowTexture(): THREE.Texture | null {
  return canvasTexture("glow", () => {
    const made = makeCanvas(128, 128);
    if (!made) return null;
    const [canvas, ctx] = made;
    const grad = ctx.createRadialGradient(64, 64, 2, 64, 64, 62);
    grad.addColorStop(0, "rgba(255,246,220,0.9)");
    grad.addColorStop(0.35, "rgba(255,236,190,0.35)");
    grad.addColorStop(1, "rgba(255,236,190,0)");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 128, 128);
    return finishTexture(canvas, true);
  });
}

function blobTexture(spec: CarSpec): THREE.Texture | null {
  const made = makeCanvas(256, 128);
  if (!made) return null;
  const [canvas, ctx] = made;
  ctx.clearRect(0, 0, 256, 128);
  const body = ctx.createRadialGradient(128, 64, 10, 128, 64, 124);
  body.addColorStop(0, "rgba(4,8,10,0.62)");
  body.addColorStop(0.62, "rgba(4,8,10,0.42)");
  body.addColorStop(0.88, "rgba(4,8,10,0.16)");
  body.addColorStop(1, "rgba(4,8,10,0)");
  ctx.save();
  ctx.translate(128, 64);
  ctx.scale(1, 0.5);
  ctx.translate(-128, -64);
  ctx.fillStyle = body;
  ctx.fillRect(0, -64, 256, 256);
  ctx.restore();
  // Darker contact patches under each tire.
  const px = (x: number) => ((x / (spec.length + 0.7)) + 0.5) * 256;
  const pz = (z: number) => ((z / (spec.width + 0.55)) + 0.5) * 128;
  for (const x of [spec.frontAxle, -spec.rearAxle]) {
    for (const side of [-1, 1]) {
      const cx = px(x);
      const cy = pz(side * spec.trackWidth * 0.5);
      const patch = ctx.createRadialGradient(cx, cy, 2, cx, cy, 26);
      patch.addColorStop(0, "rgba(2,4,6,0.55)");
      patch.addColorStop(1, "rgba(2,4,6,0)");
      ctx.save();
      ctx.translate(cx, cy);
      ctx.scale(1.25, 0.62);
      ctx.translate(-cx, -cy);
      ctx.fillStyle = patch;
      ctx.fillRect(cx - 34, cy - 34, 68, 68);
      ctx.restore();
    }
  }
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}

// ---------------------------------------------------------------------------
// Geometry helpers. Static parts are collected into buckets by material and
// merged, so a whole car stays around fifty draw calls.
// ---------------------------------------------------------------------------

const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;

class Collector {
  private buckets = new Map<string, THREE.BufferGeometry[]>();

  add(bucket: string, geometry: THREE.BufferGeometry): void {
    let geo = geometry.index ? geometry.toNonIndexed() : geometry;
    if (geo !== geometry) geometry.dispose();
    for (const name of Object.keys(geo.attributes)) {
      if (name !== "position" && name !== "normal" && name !== "uv") geo.deleteAttribute(name);
    }
    if (!geo.attributes.uv) {
      const count = geo.attributes.position.count;
      geo.setAttribute("uv", new THREE.BufferAttribute(new Float32Array(count * 2), 2));
    }
    if (!geo.attributes.normal) geo.computeVertexNormals();
    const list = this.buckets.get(bucket);
    if (list) list.push(geo); else this.buckets.set(bucket, [geo]);
  }

  build(
    materials: Record<string, THREE.Material>,
    parent: THREE.Object3D,
    castShadow: ReadonlySet<string>
  ): Map<string, THREE.Mesh> {
    const meshes = new Map<string, THREE.Mesh>();
    for (const [bucket, geos] of this.buckets) {
      const material = materials[bucket];
      if (!material) continue;
      const merged = geos.length === 1 ? geos[0] : mergeGeometries(geos, false);
      if (merged) {
        if (geos.length > 1) for (const geo of geos) geo.dispose();
        const mesh = new THREE.Mesh(merged, material);
        mesh.castShadow = castShadow.has(bucket);
        mesh.receiveShadow = false;
        parent.add(mesh);
        meshes.set(bucket, mesh);
      } else {
        for (const geo of geos) {
          const mesh = new THREE.Mesh(geo, material);
          mesh.castShadow = castShadow.has(bucket);
          parent.add(mesh);
          if (!meshes.has(bucket)) meshes.set(bucket, mesh);
        }
      }
    }
    this.buckets.clear();
    return meshes;
  }
}

type Vec3 = [number, number, number];

function xform(
  geometry: THREE.BufferGeometry,
  pos: Vec3,
  rot: Vec3 = [0, 0, 0],
  scale: Vec3 = [1, 1, 1]
): THREE.BufferGeometry {
  const matrix = new THREE.Matrix4().compose(
    new THREE.Vector3(...pos),
    new THREE.Quaternion().setFromEuler(new THREE.Euler(...rot)),
    new THREE.Vector3(...scale)
  );
  geometry.applyMatrix4(matrix);
  return geometry;
}

function addBox(c: Collector, bucket: string, size: Vec3, pos: Vec3, rot: Vec3 = [0, 0, 0]): void {
  c.add(bucket, xform(new THREE.BoxGeometry(...size), pos, rot));
}

function addEllipsoid(c: Collector, bucket: string, radii: Vec3, pos: Vec3, rot: Vec3 = [0, 0, 0]): void {
  c.add(bucket, xform(new THREE.SphereGeometry(1, 18, 12), pos, rot, radii));
}

function addCapsule(
  c: Collector, bucket: string, radius: number, length: number,
  pos: Vec3, rot: Vec3 = [0, 0, 0], scale: Vec3 = [1, 1, 1]
): void {
  c.add(bucket, xform(new THREE.CapsuleGeometry(radius, length, 4, 12), pos, rot, scale));
}

// Cylinder whose axis runs along X, Y or Z.
function addCylinder(
  c: Collector, bucket: string, radiusTop: number, radiusBottom: number,
  length: number, axis: "x" | "y" | "z", pos: Vec3, rot: Vec3 = [0, 0, 0],
  segments = 18, open = false, scale: Vec3 = [1, 1, 1]
): void {
  const base: Vec3 = axis === "x" ? [0, 0, Math.PI / 2] : axis === "z" ? [Math.PI / 2, 0, 0] : [0, 0, 0];
  const geo = new THREE.CylinderGeometry(radiusTop, radiusBottom, length, segments, 1, open);
  geo.applyMatrix4(new THREE.Matrix4().makeRotationFromEuler(new THREE.Euler(...base)));
  c.add(bucket, xform(geo, pos, rot, scale));
}

function addTorus(
  c: Collector, bucket: string, radius: number, tube: number,
  pos: Vec3, rot: Vec3 = [0, 0, 0], arc = Math.PI * 2, scale: Vec3 = [1, 1, 1]
): void {
  c.add(bucket, xform(new THREE.TorusGeometry(radius, tube, 9, 30, arc), pos, rot, scale));
}

function tubeBetween(c: Collector, bucket: string, a: Vec3, b: Vec3, radius: number, segments = 10): void {
  const start = new THREE.Vector3(...a);
  const end = new THREE.Vector3(...b);
  const dir = end.clone().sub(start);
  const length = dir.length();
  if (length < 1e-5) return;
  const geo = new THREE.CylinderGeometry(radius, radius, length, segments);
  const quat = new THREE.Quaternion().setFromUnitVectors(
    new THREE.Vector3(0, 1, 0), dir.clone().normalize()
  );
  const mid = start.add(end).multiplyScalar(0.5);
  geo.applyMatrix4(new THREE.Matrix4().compose(mid, quat, new THREE.Vector3(1, 1, 1)));
  c.add(bucket, geo);
}

function beamBetween(
  c: Collector, bucket: string, a: Vec3, b: Vec3,
  height: number, depth: number, upHint: Vec3 = [0, 0, 1]
): void {
  const start = new THREE.Vector3(...a);
  const end = new THREE.Vector3(...b);
  const xAxis = end.clone().sub(start);
  const length = xAxis.length();
  if (length < 1e-5) return;
  xAxis.normalize();
  let zAxis = new THREE.Vector3().crossVectors(xAxis, new THREE.Vector3(...upHint));
  if (zAxis.lengthSq() < 1e-6) zAxis = new THREE.Vector3(0, 0, 1);
  zAxis.normalize();
  const yAxis = new THREE.Vector3().crossVectors(zAxis, xAxis).normalize();
  const matrix = new THREE.Matrix4().makeBasis(xAxis, yAxis, zAxis);
  matrix.setPosition(start.add(end).multiplyScalar(0.5));
  const geo = new THREE.BoxGeometry(length, height, depth);
  geo.applyMatrix4(matrix);
  c.add(bucket, geo);
}

function tubeCurve(c: Collector, bucket: string, points: Vec3[], radius: number, segments = 28): void {
  if (points.length < 2) return;
  const curve = new THREE.CatmullRomCurve3(points.map((p) => new THREE.Vector3(...p)));
  c.add(bucket, new THREE.TubeGeometry(curve, segments, radius, 6, false));
}

// Flat polygon panel through 3D points, triangulated with ShapeUtils.
// Points must run around the perimeter; the first three set the facing.
function addPanel(c: Collector, bucket: string, points: Vec3[], uvScale = 1): void {
  if (points.length < 3) return;
  const pts = points.map((p) => new THREE.Vector3(...p));
  const normal = new THREE.Vector3();
  for (let i = 0; i < pts.length; i++) {
    const a = pts[i];
    const b = pts[(i + 1) % pts.length];
    normal.x += (a.y - b.y) * (a.z + b.z);
    normal.y += (a.z - b.z) * (a.x + b.x);
    normal.z += (a.x - b.x) * (a.y + b.y);
  }
  if (normal.lengthSq() < 1e-10) return;
  normal.normalize();
  const drop = Math.abs(normal.x) >= Math.abs(normal.y) && Math.abs(normal.x) >= Math.abs(normal.z)
    ? 0 : Math.abs(normal.y) >= Math.abs(normal.z) ? 1 : 2;
  const contour = pts.map((p) => {
    const v = [p.x, p.y, p.z];
    const kept = v.filter((_, i) => i !== drop);
    return new THREE.Vector2(kept[0], kept[1]);
  });
  let faces: number[][];
  try {
    faces = THREE.ShapeUtils.triangulateShape(contour, []);
  } catch {
    return;
  }
  const positions: number[] = [];
  const normals: number[] = [];
  const uvs: number[] = [];
  for (const face of faces) {
    const [i0, i1, i2] = face;
    const edgeA = pts[i1].clone().sub(pts[i0]);
    const edgeB = pts[i2].clone().sub(pts[i0]);
    const faceNormal = new THREE.Vector3().crossVectors(edgeA, edgeB);
    const order = faceNormal.dot(normal) < 0 ? [i0, i2, i1] : [i0, i1, i2];
    for (const index of order) {
      positions.push(pts[index].x, pts[index].y, pts[index].z);
      normals.push(normal.x, normal.y, normal.z);
      uvs.push(contour[index].x * uvScale, contour[index].y * uvScale);
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute("normal", new THREE.Float32BufferAttribute(normals, 3));
  geo.setAttribute("uv", new THREE.Float32BufferAttribute(uvs, 2));
  c.add(bucket, geo);
}

// Panel on a car side. Points are [x, y] around the perimeter, z comes from
// zAt so the panel can follow the body taper.
function sidePanel(
  c: Collector, bucket: string, points: Array<[number, number]>,
  side: number, zAt: (x: number, y: number) => number, uvScale = 1
): void {
  const pts: Vec3[] = points.map(([x, y]) => [x, y, side * zAt(x, y)]);
  if (side < 0) pts.reverse();
  addPanel(c, bucket, pts, uvScale);
}

// Panel on the nose or tail. Points are [z, y], x comes from xAt so the
// panel can wrap around the fascia curve.
function fasciaPanel(
  c: Collector, bucket: string, points: Array<[number, number]>,
  facing: 1 | -1, xAt: (z: number, y: number) => number, uvScale = 1
): void {
  const pts: Vec3[] = points.map(([z, y]) => [xAt(z, y), y, z]);
  if (facing > 0) pts.reverse();
  addPanel(c, bucket, pts, uvScale);
}

// Horizontal panel, points are [x, z], y comes from yAt.
function planPanel(
  c: Collector, bucket: string, points: Array<[number, number]>,
  yAt: (x: number, z: number) => number, uvScale = 1
): void {
  const pts: Vec3[] = points.map(([x, z]) => [x, yAt(x, z), z]);
  pts.reverse();
  addPanel(c, bucket, pts, uvScale);
}

// Extruded side profile, thickness across Z. Used for wing blades,
// endplates, diffuser fins and the antenna fin.
function sideExtrude(
  c: Collector, bucket: string, points: Array<[number, number]>,
  zCenter: number, thickness: number, bevel = 0.006
): void {
  const shape = new THREE.Shape();
  points.forEach(([x, y], i) => { if (i === 0) shape.moveTo(x, y); else shape.lineTo(x, y); });
  shape.closePath();
  const geo = new THREE.ExtrudeGeometry(shape, {
    depth: Math.max(0.004, thickness - bevel * 2),
    bevelEnabled: bevel > 0,
    bevelThickness: bevel,
    bevelSize: bevel * 0.8,
    bevelSegments: 1,
    steps: 1
  });
  geo.translate(0, 0, zCenter - thickness / 2);
  c.add(bucket, geo);
}

// Extruded plan shape, thickness downward from yTop. Used for the splitter,
// canards and console tops. Points are [x, z].
function planExtrude(
  c: Collector, bucket: string, points: Array<[number, number]>,
  yTop: number, thickness: number, bevel = 0.006
): void {
  const shape = new THREE.Shape();
  points.forEach(([x, z], i) => { if (i === 0) shape.moveTo(x, z); else shape.lineTo(x, z); });
  shape.closePath();
  const geo = new THREE.ExtrudeGeometry(shape, {
    depth: Math.max(0.004, thickness - bevel * 2),
    bevelEnabled: bevel > 0,
    bevelThickness: bevel,
    bevelSize: bevel * 0.8,
    bevelSegments: 1,
    steps: 1
  });
  geo.applyMatrix4(new THREE.Matrix4().makeRotationX(Math.PI / 2));
  geo.translate(0, yTop, 0);
  c.add(bucket, geo);
}

// Smooth scalar interpolation through control points with Catmull-Rom.
function sampleControls(controls: Array<[number, number]>, t: number): number {
  if (t <= controls[0][0]) return controls[0][1];
  const last = controls[controls.length - 1];
  if (t >= last[0]) return last[1];
  let i = 0;
  while (i < controls.length - 2 && controls[i + 1][0] < t) i++;
  const p1 = controls[i];
  const p2 = controls[i + 1];
  const p0 = controls[Math.max(0, i - 1)];
  const p3 = controls[Math.min(controls.length - 1, i + 2)];
  const span = Math.max(1e-6, p2[0] - p1[0]);
  const u = (t - p1[0]) / span;
  const m1 = ((p2[1] - p0[1]) / Math.max(1e-6, p2[0] - p0[0])) * span;
  const m2 = ((p3[1] - p1[1]) / Math.max(1e-6, p3[0] - p1[0])) * span;
  const u2 = u * u;
  const u3 = u2 * u;
  return (2 * u3 - 3 * u2 + 1) * p1[1]
    + (u3 - 2 * u2 + u) * m1
    + (-2 * u3 + 3 * u2) * p2[1]
    + (u3 - u2) * m2;
}

interface LoftSection {
  x: number;
  halfWidth: number;
  bottom: number;
  top: number;
  crown: number;
  shoulderDrop: number;
  tuck: number;
}

// Closed loft through many sections. The ring runs from the floor center up
// one side, over the crown and down the other side. A duplicated shoulder
// point breaks the normals there so the shoulder reads as a crease while
// every other transition stays smooth.
function loftGeometry(sections: LoftSection[], cabinStyle = false): THREE.BufferGeometry {
  const ringFor = (s: LoftSection): Array<[number, number]> => {
    const span = s.top - s.bottom;
    const half: Array<[number, number]> = cabinStyle
      ? [
          [0, s.bottom - 0.03],
          [0.52, s.bottom - 0.01],
          [0.86, s.bottom + span * 0.10],
          [1.0, s.bottom + span * 0.34],
          [0.985, s.bottom + span * 0.58],
          [0.92, s.top - span * 0.22],
          [0.78, s.top - span * 0.07],
          [0.78, s.top - span * 0.07],
          [0.52, s.top + s.crown * 0.55],
          [0.24, s.top + s.crown * 0.92],
          [0, s.top + s.crown]
        ]
      : [
          [0, s.bottom - 0.02],
          [0.44, s.bottom],
          [0.80 * s.tuck, s.bottom + 0.015],
          [0.94 * s.tuck, s.bottom + span * 0.16],
          [0.995, s.bottom + span * 0.40],
          [1.0, s.top - s.shoulderDrop],
          [0.985, s.top - span * 0.10],
          [0.905, s.top - 0.012],
          [0.905, s.top - 0.012],
          [0.74, s.top + s.crown * 0.30],
          [0.48, s.top + s.crown * 0.78],
          [0.22, s.top + s.crown * 0.97],
          [0, s.top + s.crown]
        ];
    const ring: Array<[number, number]> = [];
    for (const [z, y] of half) ring.push([z * s.halfWidth, y]);
    for (let i = half.length - 2; i >= 1; i--) ring.push([-half[i][0] * s.halfWidth, half[i][1]]);
    return ring;
  };

  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];
  const rings = sections.map(ringFor);
  const ringSize = rings[0].length;
  const xMin = sections[0].x;
  const xSpan = Math.max(0.001, sections[sections.length - 1].x - xMin);
  sections.forEach((section, si) => {
    rings[si].forEach(([z, y], ri) => {
      positions.push(section.x, y, z);
      uvs.push(((section.x - xMin) / xSpan) * 5, (ri / ringSize) * 2.5);
    });
  });
  for (let s = 0; s < sections.length - 1; s++) {
    for (let i = 0; i < ringSize; i++) {
      const a = s * ringSize + i;
      const b = s * ringSize + ((i + 1) % ringSize);
      const cc = (s + 1) * ringSize + i;
      const d = (s + 1) * ringSize + ((i + 1) % ringSize);
      indices.push(a, cc, b, b, cc, d);
    }
  }
  for (const end of [0, sections.length - 1]) {
    const section = sections[end];
    const centerIndex = positions.length / 3;
    positions.push(section.x, (section.bottom + section.top) / 2, 0);
    uvs.push(end === 0 ? 0 : 5, 1.25);
    for (let i = 0; i < ringSize; i++) {
      const a = end * ringSize + i;
      const b = end * ringSize + ((i + 1) % ringSize);
      if (end === 0) indices.push(centerIndex, b, a);
      else indices.push(centerIndex, a, b);
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute("uv", new THREE.Float32BufferAttribute(uvs, 2));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  return geometry;
}

// Grid strip across the car: rows along X, columns across Z, height from a
// callback. Used for the roof skin, ducktails and the engine deck glass.
function stripGeometry(
  rows: Array<{ x: number; halfWidth: number }>,
  yAt: (x: number, zFraction: number) => number,
  columns = 12
): THREE.BufferGeometry {
  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];
  rows.forEach((row, ri) => {
    for (let ci = 0; ci <= columns; ci++) {
      const f = (ci / columns) * 2 - 1;
      positions.push(row.x, yAt(row.x, f), f * row.halfWidth);
      uvs.push(ri * 0.4, (f + 1) * 0.5);
    }
  });
  const stride = columns + 1;
  for (let r = 0; r < rows.length - 1; r++) {
    for (let ci = 0; ci < columns; ci++) {
      const a = r * stride + ci;
      const b = a + 1;
      const cc = a + stride;
      const d = cc + 1;
      indices.push(a, b, cc, b, d, cc);
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute("uv", new THREE.Float32BufferAttribute(uvs, 2));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  return geometry;
}

function roundedRectPoints(cx: number, cy: number, w: number, h: number, r: number): Array<[number, number]> {
  const points: Array<[number, number]> = [];
  const corners: Array<[number, number, number]> = [
    [cx + w / 2 - r, cy + h / 2 - r, 0],
    [cx - w / 2 + r, cy + h / 2 - r, Math.PI / 2],
    [cx - w / 2 + r, cy - h / 2 + r, Math.PI],
    [cx + w / 2 - r, cy - h / 2 + r, Math.PI * 1.5]
  ];
  for (const [ccx, ccy, start] of corners) {
    for (let i = 0; i <= 3; i++) {
      const a = start + (i / 3) * Math.PI / 2;
      points.push([ccx + Math.cos(a) * r, ccy + Math.sin(a) * r]);
    }
  }
  return points;
}

function ellipsePoints(cx: number, cy: number, rx: number, ry: number, count = 20): Array<[number, number]> {
  const points: Array<[number, number]> = [];
  for (let i = 0; i < count; i++) {
    const a = (i / count) * Math.PI * 2;
    points.push([cx + Math.cos(a) * rx, cy + Math.sin(a) * ry]);
  }
  return points;
}

// ---------------------------------------------------------------------------
// Materials
// ---------------------------------------------------------------------------

const ALL_BUCKETS = [
  "paint", "carbon", "black", "matte", "chrome", "satin", "darkMetal",
  "grille", "glass", "lensClear", "drl", "headLens", "tailLens",
  "reverseLens", "amber", "reflector", "accent", "exhaustMetal", "plate",
  "interior", "headliner", "seat", "screen", "tire", "rim", "disc", "caliper", "glow"
] as const;

const CAST_BUCKETS: ReadonlySet<string> = new Set([
  "paint", "carbon", "black", "matte", "grille", "glass", "tire", "rim"
]);

interface MaterialSet {
  byBucket: Record<string, THREE.Material>;
  all: THREE.Material[];
  paint: THREE.MeshPhysicalMaterial;
  ghost: THREE.MeshPhysicalMaterial;
  tail: THREE.MeshStandardMaterial;
  reverse: THREE.MeshStandardMaterial;
  drl: THREE.MeshStandardMaterial;
  head: THREE.MeshStandardMaterial;
}

function makeMaterials(profile: Profile, colorHex: number, ghost: boolean): MaterialSet {
  const env = envTexture();
  const paint = new THREE.MeshPhysicalMaterial({
    color: colorHex,
    roughness: 0.34,
    metalness: 0.05,
    clearcoat: 1,
    clearcoatRoughness: 0.08,
    normalScale: new THREE.Vector2(0.018, 0.018),
    envMapIntensity: 0.55,
    side: THREE.DoubleSide
  });
  const ghostMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color(colorHex).lerp(new THREE.Color(0xbfe6f2), 0.72),
    roughness: 0.35,
    metalness: 0,
    transparent: true,
    opacity: 0.30,
    depthWrite: false,
    clearcoat: 0.6,
    envMapIntensity: 0.7,
    side: THREE.DoubleSide
  });
  const carbon = new THREE.MeshPhysicalMaterial({
    color: 0xffffff,
    roughness: 0.38,
    metalness: 0.25,
    clearcoat: 0.8,
    clearcoatRoughness: 0.25,
    envMapIntensity: 0.5,
    side: THREE.DoubleSide
  });
  if (!carbon.map) carbon.color.set(0x17191c);
  const standard = (params: THREE.MeshStandardMaterialParameters) =>
    new THREE.MeshStandardMaterial(params);
  const tail = standard({
    color: 0x4d0a10, emissive: 0xff1f26, emissiveIntensity: 0.65, roughness: 0.3
  });
  const reverse = standard({
    color: 0xd8dee2, emissive: 0xffffff, emissiveIntensity: 0.06, roughness: 0.3
  });
  const drl = standard({
    color: 0xeaf4ff, emissive: 0xcfe6ff, emissiveIntensity: 1.9, roughness: 0.25
  });
  const head = standard({
    color: 0xfff6da, emissive: 0xffe9b0, emissiveIntensity: 2.1, roughness: 0.2
  });
  const byBucket: Record<string, THREE.Material> = {
    paint,
    carbon,
    black: standard({ color: 0x14171a, roughness: 0.52, metalness: 0.25, side: THREE.DoubleSide }),
    matte: standard({ color: 0x0b0d0f, roughness: 0.92, metalness: 0.05, side: THREE.DoubleSide }),
    chrome: standard({
      color: 0xf2f4f6, roughness: 0.16, metalness: 1,
      envMapIntensity: 1.05
    }),
    satin: standard({
      color: 0xb9bec4, roughness: 0.34, metalness: 0.92,
      envMapIntensity: 0.8
    }),
    darkMetal: standard({ color: 0x2c3034, roughness: 0.45, metalness: 0.8, side: THREE.DoubleSide }),
    grille: standard({
      color: 0xffffff,
      roughness: 0.62, metalness: 0.35, side: THREE.DoubleSide
    }),
    glass: new THREE.MeshPhysicalMaterial({
      color: 0x14262f, roughness: 0.06, metalness: 0.1,
      transparent: true, opacity: 0.62, depthWrite: false,
      clearcoat: 1, clearcoatRoughness: 0.05,
      envMapIntensity: 1.25
    }),
    lensClear: new THREE.MeshPhysicalMaterial({
      color: 0xcfe0e8, roughness: 0.08, metalness: 0,
      transparent: true, opacity: 0.19, depthWrite: false,
      clearcoat: 1, envMapIntensity: 1.1
    }),
    drl,
    headLens: head,
    tailLens: tail,
    reverseLens: reverse,
    amber: standard({ color: 0x7a3c08, emissive: 0xff8c1a, emissiveIntensity: 0.4, roughness: 0.35 }),
    reflector: standard({ color: 0x5c0d12, emissive: 0xd81f26, emissiveIntensity: 0.3, roughness: 0.4 }),
    accent: standard({ color: profile.accent, roughness: 0.38, metalness: 0.3 }),
    exhaustMetal: standard({
      color: 0x9aa0a6, roughness: 0.26, metalness: 1,
      envMapIntensity: 0.9
    }),
    plate: standard({ color: 0xd9dde0, roughness: 0.5, metalness: 0.1 }),
    interior: standard({ color: 0x1d1f23, roughness: 0.86, metalness: 0.05, side: THREE.DoubleSide }),
    headliner: standard({ color: 0x232529, roughness: 0.92, metalness: 0.02, side: THREE.DoubleSide }),
    seat: new THREE.MeshPhysicalMaterial({
      color: profile.seatColor, roughness: 0.78, metalness: 0,
      sheen: 0.5, sheenColor: new THREE.Color(profile.accent), sheenRoughness: 0.7
    }),
    screen: standard({
      color: 0x0a1418, emissive: 0x1d5f6e, emissiveIntensity: 1.15, roughness: 0.25
    }),
    tire: standard({
      color: 0xffffff, roughness: 0.95, metalness: 0
    }),
    rim: standard({
      color: profile.rimColor, roughness: 0.32, metalness: 0.85,
      envMapIntensity: 0.75, side: THREE.DoubleSide
    }),
    disc: standard({
      color: 0xffffff, roughness: 0.45, metalness: 0.7
    }),
    caliper: standard({ color: profile.caliper, roughness: 0.35, metalness: 0.2 }),
    glow: new THREE.MeshBasicMaterial({
      color: 0xfff0c8, transparent: true,
      opacity: 0.16, depthWrite: false, blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide
    })
  };
  // Textures are assigned only when canvas support produced them, so the
  // materials stay valid and warning free outside a browser too.
  const flake = flakeNormalTexture();
  if (flake) paint.normalMap = flake;
  const carbonMap = carbonTexture();
  if (carbonMap) carbon.map = carbonMap;
  const grilleMap = grilleTexture(profile.grille);
  if (grilleMap) (byBucket.grille as THREE.MeshStandardMaterial).map = grilleMap;
  const tireMap = tireTexture();
  if (tireMap) (byBucket.tire as THREE.MeshStandardMaterial).map = tireMap;
  const discMap = discTexture();
  if (discMap) (byBucket.disc as THREE.MeshStandardMaterial).map = discMap;
  const glowMap = glowTexture();
  if (glowMap) (byBucket.glow as THREE.MeshBasicMaterial).map = glowMap;
  if (env) {
    for (const material of [paint, ghostMat, carbon,
      byBucket.chrome, byBucket.satin, byBucket.glass, byBucket.lensClear,
      byBucket.exhaustMetal, byBucket.rim]) {
      (material as THREE.MeshStandardMaterial).envMap = env;
    }
  }
  if (!byBucket.grille || !(byBucket.grille as THREE.MeshStandardMaterial).map) {
    (byBucket.grille as THREE.MeshStandardMaterial).color.set(0x111417);
  }
  if (!(byBucket.tire as THREE.MeshStandardMaterial).map) {
    (byBucket.tire as THREE.MeshStandardMaterial).color.set(0x121416);
  }
  if (!(byBucket.disc as THREE.MeshStandardMaterial).map) {
    (byBucket.disc as THREE.MeshStandardMaterial).color.set(0x4a5057);
  }
  const all = [...Object.values(byBucket), ghostMat];
  if (ghost) {
    for (const bucket of ALL_BUCKETS) byBucket[bucket] = ghostMat;
  }
  return { byBucket, all, paint, ghost: ghostMat, tail, reverse, drl, head };
}

// ---------------------------------------------------------------------------
// Derived dimensions for one build
// ---------------------------------------------------------------------------

interface Dims {
  L: number; W: number; halfW: number; noseX: number; tailX: number;
  frontX: number; rearX: number; track: number; wheelR: number; ride: number;
  belt: number; noseTop: number; hoodTop: number; cowl: number; deck: number;
  tailTop: number; roof: number;
  cabinFrontX: number; cabinRearX: number; roofFrontX: number; roofRearX: number;
  cabinHalfW: number; doorFrontX: number; doorRearX: number;
  archR: number; rimR: number; discR: number;
  tireWidthFront: number; tireWidthRear: number;
  topYAt: (x: number) => number;
  halfWAt: (x: number) => number;
  sideZ: (x: number, y: number) => number;
}

function computeDims(spec: CarSpec, p: Profile): Dims {
  const L = spec.length;
  const W = spec.width;
  const halfW = W / 2;
  const hs = clamp(L / 4.68, 0.94, 1.06);
  const belt = p.belt * hs;
  const cabinFrontX = p.cabinFront * L;
  const cabinRearX = p.cabinRear * L;
  const doorFrontX = cabinFrontX - 0.34;
  const doorRearX = Math.max(cabinRearX + 0.52, doorFrontX - 1.18);
  const topControls: Array<[number, number]> = [
    [-L / 2, p.tailTop * hs],
    [-spec.rearAxle, Math.max(belt, p.deckTop * hs - 0.02)],
    [cabinRearX, belt + 0.01],
    [0, belt],
    [cabinFrontX, p.cowlTop * hs],
    [spec.frontAxle, (p.hoodTop + p.fenderPeak * 0.5) * hs],
    [L / 2 - 0.38, (p.noseTop + 0.05) * hs],
    [L / 2, p.noseTop * hs]
  ].sort((a, b) => a[0] - b[0]) as Array<[number, number]>;
  const widthControls: Array<[number, number]> = [
    [-L / 2, 0.84], [-L * 0.44, 0.96], [-spec.rearAxle, 1.0],
    [-L * 0.02, 0.955], [spec.frontAxle, 0.99], [L * 0.40, 0.94], [L / 2, 0.70]
  ];
  const halfWAt = (x: number) => clamp(sampleControls(widthControls, x), 0.62, 1.01) * halfW;
  const sideZ = (x: number, y: number) => {
    const dy = belt - y;
    let factor: number;
    if (dy < 0) factor = 0.90;
    else if (dy < 0.03) factor = lerp(0.915, 0.97, dy / 0.03);
    else if (dy < 0.10) factor = lerp(0.97, 0.995, (dy - 0.03) / 0.07);
    else if (dy < 0.45) factor = lerp(0.995, 1.0, (dy - 0.10) / 0.35);
    else factor = lerp(1.0, 0.95, clamp((dy - 0.45) / 0.3, 0, 1));
    return halfWAt(x) * factor + 0.004;
  };
  const outerTarget = halfW + 0.016;
  const tireWidthFront = clamp(2 * (outerTarget - spec.trackWidth / 2), 0.23, 0.34);
  const tireWidthRear = clamp(tireWidthFront + 0.045, 0.26, 0.385);
  return {
    L, W, halfW, noseX: L / 2, tailX: -L / 2,
    frontX: spec.frontAxle, rearX: -spec.rearAxle,
    track: spec.trackWidth, wheelR: spec.wheelRadius, ride: spec.rideHeight,
    belt, noseTop: p.noseTop * hs, hoodTop: p.hoodTop * hs,
    cowl: p.cowlTop * hs, deck: p.deckTop * hs, tailTop: p.tailTop * hs,
    roof: p.roofTop * hs,
    cabinFrontX, cabinRearX,
    roofFrontX: p.roofFront * L, roofRearX: p.roofRear * L,
    cabinHalfW: p.cabinHalf * halfW,
    doorFrontX, doorRearX,
    archR: spec.wheelRadius + p.archGap,
    rimR: spec.wheelRadius * 0.66,
    discR: spec.wheelRadius * 0.66 * 0.80,
    tireWidthFront, tireWidthRear,
    topYAt: (x) => sampleControls(topControls, x),
    halfWAt, sideZ
  };
}

interface ExhaustTip { y: number; z: number; r: number; scaleY: number; scaleZ: number }

function exhaustLayout(d: Dims, p: Profile): ExhaustTip[] {
  const y = d.ride + 0.21;
  switch (p.exhaust) {
    case "quad": {
      const tips: ExhaustTip[] = [];
      for (const side of [-1, 1]) {
        tips.push({ y, z: side * d.halfW * 0.56, r: 0.046, scaleY: 1, scaleZ: 1 });
        tips.push({ y, z: side * (d.halfW * 0.56 + 0.118), r: 0.046, scaleY: 1, scaleZ: 1 });
      }
      return tips;
    }
    case "dualTrap":
      return [-1, 1].map((side) => ({
        y, z: side * d.halfW * 0.62, r: 0.052, scaleY: 0.78, scaleZ: 1.45
      }));
    case "center":
      return [-1, 1].map((side) => ({
        y: d.ride + 0.36, z: side * 0.095, r: 0.053, scaleY: 1, scaleZ: 1
      }));
    default:
      return [-1, 1].map((side) => ({
        y, z: side * d.halfW * 0.60, r: 0.050, scaleY: 1, scaleZ: 1
      }));
  }
}

interface Ctx {
  spec: CarSpec;
  p: Profile;
  d: Dims;
  detail: boolean;
  glowPoints: Vec3[];
}

// ---------------------------------------------------------------------------
// Lower body and greenhouse lofts
// ---------------------------------------------------------------------------

function buildBodyShell(c: Collector, ctx: Ctx): void {
  const { d, p } = ctx;
  interface Ctrl { x: number; hw: number; bottom: number; top: number; crown: number }
  const valley = -0.165;
  const crownAt = (x: number) => {
    if (x < d.cabinRearX - 0.08) return p.deckCrown;
    if (x < d.cabinFrontX - 0.10) return valley;
    if (x < d.cabinFrontX + 0.25) return lerp(-0.04, p.hoodCrown, (x - d.cabinFrontX + 0.1) / 0.35);
    return p.hoodCrown;
  };
  const controls: Ctrl[] = [
    { x: d.tailX, hw: 0.82, bottom: d.ride + 0.17, top: d.tailTop - 0.035, crown: 0.008 },
    { x: d.tailX + 0.07, hw: 0.895, bottom: d.ride + 0.075, top: d.tailTop, crown: 0.014 },
    { x: d.tailX + 0.32, hw: 0.955, bottom: d.ride + 0.032, top: d.deck, crown: p.deckCrown },
    { x: d.rearX - 0.38, hw: 0.985, bottom: d.ride + 0.008, top: Math.max(d.belt, d.deck - 0.03) + p.haunch * 0.35, crown: crownAt(d.rearX - 0.38) },
    { x: d.rearX, hw: 1.0, bottom: d.ride, top: Math.max(d.belt + p.haunch * 0.55, d.cabinRearX < d.rearX ? d.deck - 0.02 : d.belt), crown: crownAt(d.rearX) },
    { x: d.rearX + 0.48, hw: 0.962, bottom: d.ride, top: d.belt, crown: crownAt(d.rearX + 0.48) },
    { x: (d.doorFrontX + d.doorRearX) / 2, hw: 0.955, bottom: d.ride, top: d.belt, crown: valley },
    { x: d.cabinFrontX - 0.28, hw: 0.962, bottom: d.ride, top: d.belt + 0.015, crown: -0.13 },
    { x: d.cabinFrontX, hw: 0.968, bottom: d.ride, top: d.cowl, crown: -0.04 },
    { x: d.cabinFrontX + 0.30, hw: 0.975, bottom: d.ride, top: lerp(d.cowl, d.hoodTop, 0.72), crown: p.hoodCrown * 0.8 },
    { x: d.frontX, hw: 0.992, bottom: d.ride, top: d.hoodTop + p.fenderPeak, crown: p.hoodCrown },
    { x: d.frontX + 0.44, hw: 0.960, bottom: d.ride + 0.012, top: d.hoodTop - 0.015, crown: p.hoodCrown },
    { x: d.noseX - 0.40, hw: 0.912, bottom: d.ride + 0.045, top: d.noseTop + 0.055, crown: p.hoodCrown * 0.6 },
    { x: d.noseX - 0.11, hw: 0.835, bottom: d.ride + 0.095, top: d.noseTop + 0.012, crown: 0.010 },
    { x: d.noseX, hw: 0.70, bottom: d.ride + 0.16, top: d.noseTop - 0.04, crown: 0.004 }
  ].sort((a, b) => a.x - b.x);
  // Keep the cabin floor valley from dropping the door top, and merge any
  // controls that land on top of each other for short or long wheelbases.
  const merged: Ctrl[] = [];
  for (const ctrl of controls) {
    if (ctrl.x > d.cabinRearX && ctrl.x < d.cabinFrontX) {
      ctrl.top = Math.max(ctrl.top, d.belt - 0.005);
    }
    const prev = merged[merged.length - 1];
    if (prev && ctrl.x - prev.x < 0.04) {
      prev.hw = Math.max(prev.hw, ctrl.hw);
      prev.top = Math.max(prev.top, ctrl.top);
      prev.bottom = Math.min(prev.bottom, ctrl.bottom);
      prev.crown = (prev.crown + ctrl.crown) / 2;
    } else {
      merged.push({ ...ctrl });
    }
  }
  const pick = (key: keyof Ctrl) => merged.map((ctrl) => [ctrl.x, ctrl[key]] as [number, number]);
  const hwC = pick("hw");
  const bottomC = pick("bottom");
  const topC = pick("top");
  const crownC = pick("crown");
  const sections: LoftSection[] = [];
  const count = 56;
  for (let i = 0; i < count; i++) {
    const x = lerp(d.tailX, d.noseX, i / (count - 1));
    let top = clamp(sampleControls(topC, x), 0.42, 1.04);
    if (x > d.noseX - 0.42) top = Math.min(top, d.noseTop + 0.075);
    if (x < d.tailX + 0.34) top = Math.min(top, d.deck + 0.02);
    const bottom = clamp(sampleControls(bottomC, x), d.ride - 0.005, d.ride + 0.24);
    sections.push({
      x,
      halfWidth: clamp(sampleControls(hwC, x), 0.62, 1.008) * d.halfW,
      bottom,
      top,
      crown: clamp(sampleControls(crownC, x), -0.18, 0.05),
      shoulderDrop: p.shoulderDrop * clamp((top - bottom) / 0.75, 0.55, 1.1),
      tuck: 0.95 + 0.05 * Math.sin(Math.PI * clamp((x - d.tailX) / d.L, 0, 1))
    });
  }
  c.add("paint", loftGeometry(sections));
}

function buildGreenhouse(c: Collector, ctx: Ctx): void {
  const { d, p } = ctx;
  interface Ctrl { x: number; hw: number; top: number; bottom: number }
  const controls: Ctrl[] = [
    { x: d.cabinRearX, hw: 0.50, top: d.belt + 0.07, bottom: d.belt - 0.13 },
    { x: d.cabinRearX + 0.20, hw: 0.80, top: lerp(d.belt, d.roof, 0.48), bottom: d.belt - 0.13 },
    { x: d.roofRearX, hw: 0.965, top: d.roof - 0.01, bottom: d.belt - 0.13 },
    { x: (d.roofRearX + d.roofFrontX) / 2, hw: 1.0, top: d.roof + 0.008, bottom: d.belt - 0.13 },
    { x: d.roofFrontX, hw: 0.96, top: d.roof - 0.012, bottom: d.belt - 0.13 },
    { x: lerp(d.roofFrontX, d.cabinFrontX, 0.55), hw: 0.90, top: lerp(d.roof, d.cowl, 0.55) + 0.03, bottom: d.belt - 0.14 },
    { x: d.cabinFrontX, hw: 0.76, top: d.cowl + 0.015, bottom: d.cowl - 0.16 }
  ].sort((a, b) => a.x - b.x);
  const merged: Ctrl[] = [];
  for (const ctrl of controls) {
    const prev = merged[merged.length - 1];
    if (prev && ctrl.x - prev.x < 0.04) {
      prev.hw = Math.max(prev.hw, ctrl.hw);
      prev.top = Math.max(prev.top, ctrl.top);
    } else merged.push({ ...ctrl });
  }
  const pick = (key: keyof Ctrl) => merged.map((ctrl) => [ctrl.x, ctrl[key]] as [number, number]);
  const sections: LoftSection[] = [];
  const count = 36;
  for (let i = 0; i < count; i++) {
    const x = lerp(d.cabinRearX, d.cabinFrontX, i / (count - 1));
    sections.push({
      x,
      halfWidth: clamp(sampleControls(pick("hw"), x), 0.4, 1.02) * d.cabinHalfW,
      bottom: sampleControls(pick("bottom"), x),
      top: clamp(sampleControls(pick("top"), x), d.belt, d.roof + 0.02),
      crown: 0.035,
      shoulderDrop: 0.12,
      tuck: 1
    });
  }
  c.add("glass", loftGeometry(sections, true));

  // Roof skin over the glass crown.
  const roofBucket = p.roof === "paint" ? "paint" : p.roof === "black" ? "black" : "carbon";
  const roofRows: Array<{ x: number; halfWidth: number }> = [];
  for (let i = 0; i <= 8; i++) {
    const t = i / 8;
    roofRows.push({
      x: lerp(d.roofRearX - 0.05, d.roofFrontX + 0.05, t),
      halfWidth: d.cabinHalfW * 0.80 * (1 - 0.10 * Math.pow(Math.abs(t * 2 - 1), 2))
    });
  }
  c.add(roofBucket, stripGeometry(roofRows, (x, f) => {
    const endDrop = 0.022 * Math.pow(clamp(Math.abs(x - (d.roofRearX + d.roofFrontX) / 2)
      / Math.max(0.2, (d.roofFrontX - d.roofRearX) / 2 + 0.05), 0, 1), 3);
    return d.roof + 0.016 - 0.052 * Math.pow(Math.abs(f), 2.2) - endDrop;
  }));

  const pillarBucket = p.roof === "paint" ? "paint" : p.roof === "black" ? "black" : "carbon";
  const trimBucket = ctx.spec.id.toLowerCase().includes("alpen") ? "chrome" : "black";
  for (const side of [-1, 1]) {
    // A pillar, B pillar and the painted C pillar sail.
    beamBetween(c, pillarBucket,
      [d.cabinFrontX - 0.02, d.cowl + 0.01, side * d.cabinHalfW * 0.80],
      [d.roofFrontX + 0.02, d.roof - 0.04, side * d.cabinHalfW * 0.76],
      0.062, 0.040);
    const bX = lerp(d.roofRearX, d.roofFrontX, 0.36);
    beamBetween(c, "black",
      [bX, d.belt - 0.02, side * d.cabinHalfW * 0.99],
      [bX - 0.03, d.roof - 0.06, side * d.cabinHalfW * 0.84],
      0.075, 0.034);
    if (p.sideVent === "scoop") {
      sidePanel(c, "carbon", [
        [d.roofRearX + 0.04, d.roof - 0.05],
        [d.cabinRearX - 0.62, d.deck - 0.01],
        [d.cabinRearX - 0.30, d.belt - 0.05],
        [d.roofRearX - 0.18, d.belt - 0.02]
      ], side, (_x, y) => d.cabinHalfW * (y > d.roof - 0.22 ? 0.80 : 1.02) + 0.01);
    } else {
      sidePanel(c, "paint", [
        [d.roofRearX + 0.05, d.roof - 0.05],
        [d.cabinRearX + 0.04, d.belt + 0.08],
        [d.roofRearX - 0.30, d.belt - 0.01]
      ], side, (_x, y) => d.cabinHalfW * (y > d.roof - 0.22 ? 0.80 : 0.99) + 0.006);
    }
    // Window surround: beltline trim and roof rail sweep.
    tubeCurve(c, trimBucket, [
      [d.cabinRearX + 0.06, d.belt + 0.015, side * d.cabinHalfW * 0.96],
      [(d.cabinRearX + d.cabinFrontX) / 2, d.belt + 0.01, side * d.cabinHalfW * 1.0],
      [d.cabinFrontX - 0.04, d.cowl - 0.03, side * d.cabinHalfW * 0.86]
    ], 0.013, 20);
    tubeCurve(c, trimBucket, [
      [d.cabinFrontX - 0.03, d.cowl + 0.03, side * d.cabinHalfW * 0.82],
      [d.roofFrontX + 0.02, d.roof - 0.045, side * d.cabinHalfW * 0.79],
      [(d.roofRearX + d.roofFrontX) / 2, d.roof - 0.035, side * d.cabinHalfW * 0.81],
      [d.roofRearX - 0.02, d.roof - 0.05, side * d.cabinHalfW * 0.79],
      [d.cabinRearX + 0.08, d.belt + 0.07, side * d.cabinHalfW * 0.92]
    ], 0.012, 32);
    buildMirror(c, ctx, side);
  }

  // Shark fin antenna, or a low roof scoop on the mid engine car.
  if (p.sideVent === "scoop") {
    addBox(c, "carbon", [0.34, 0.055, 0.20], [d.roofRearX + 0.10, d.roof + 0.035, 0], [0, 0, 0.05]);
    fasciaPanel(c, "matte", roundedRectPoints(0, d.roof + 0.038, 0.15, 0.038, 0.018),
      1, () => d.roofRearX + 0.275);
  } else if (ctx.detail) {
    sideExtrude(c, pillarBucket, [
      [d.roofRearX - 0.02, d.roof - 0.005],
      [d.roofRearX + 0.17, d.roof - 0.005],
      [d.roofRearX + 0.10, d.roof + 0.085],
      [d.roofRearX + 0.045, d.roof + 0.075]
    ], 0, 0.028);
  }

  // Wipers resting on the windshield base.
  if (ctx.detail) {
    const wiperSides = p.sideVent === "scoop" ? [0] : [-1, 1];
    for (const side of wiperSides) {
      const z0 = side * d.cabinHalfW * 0.30;
      const z1 = side === 0 ? d.cabinHalfW * 0.55 : side * d.cabinHalfW * 0.72;
      beamBetween(c, "matte",
        [d.cabinFrontX - 0.03, d.cowl + 0.045, z0],
        [d.cabinFrontX - 0.30, d.cowl + 0.24, z1],
        0.016, 0.007, [1, 0, 0]);
      tubeBetween(c, "matte",
        [d.cabinFrontX - 0.01, d.cowl + 0.02, side * d.cabinHalfW * 0.12],
        [d.cabinFrontX - 0.16, d.cowl + 0.14, (z0 + z1) / 2], 0.007);
    }
  }
}

function buildMirror(c: Collector, ctx: Ctx, side: number): void {
  const { d, p } = ctx;
  const housingX = d.cabinFrontX - 0.10;
  const housingY = d.belt + 0.17;
  const housingZ = side * (d.cabinHalfW + 0.135);
  tubeBetween(c, "black",
    [d.cabinFrontX - 0.16, d.belt + 0.03, side * d.halfW * 0.90],
    [housingX - 0.01, housingY - 0.045, housingZ - side * 0.07], 0.020);
  const radii: Vec3 = p.mirror === "blade" ? [0.075, 0.045, 0.115]
    : p.mirror === "teardrop" ? [0.10, 0.055, 0.105]
    : p.mirror === "clean" ? [0.085, 0.058, 0.115]
    : [0.09, 0.052, 0.12];
  addEllipsoid(c, p.mirror === "blade" ? "carbon" : "paint", radii,
    [housingX, housingY, housingZ], [0, -side * 0.18, 0]);
  // Mirror glass facing the driver and an indicator strip on the front.
  const glass = new THREE.CircleGeometry(1, 20);
  glass.applyMatrix4(new THREE.Matrix4().makeRotationY(-Math.PI / 2));
  c.add("chrome", xform(glass, [housingX - radii[0] * 0.92, housingY, housingZ],
    [0, -side * 0.18, 0], [1, radii[1] * 0.82, radii[2] * 0.86]));
  if (ctx.detail) {
    addBox(c, "amber", [0.018, 0.016, radii[2] * 1.5],
      [housingX + radii[0] * 0.88, housingY - 0.012, housingZ], [0, -side * 0.18, 0]);
  }
}

// ---------------------------------------------------------------------------
// Front fascia: grille, intakes, splitter, headlights with projectors
// ---------------------------------------------------------------------------

function grillePoints(p: Profile, d: Dims, grow = 0): Array<[number, number]> {
  const w = p.grilleW * d.W + grow * 2;
  const h = p.grilleH + grow * 2;
  const cy = p.grilleY;
  switch (p.grille) {
    case "honeycomb":
      return [
        [-w * 0.42, cy + h / 2], [w * 0.42, cy + h / 2], [w / 2, cy + h * 0.08],
        [w * 0.36, cy - h / 2], [-w * 0.36, cy - h / 2], [-w / 2, cy + h * 0.08]
      ];
    case "slatsV":
      return roundedRectPoints(0, cy, w, h, h * 0.42);
    case "diamond":
      return ellipsePoints(0, cy, w / 2, h / 2, 22);
    default:
      return [
        [-w * 0.38, cy + h / 2], [w * 0.38, cy + h / 2], [w / 2, cy - h / 2],
        [-w / 2, cy - h / 2]
      ];
  }
}

function buildFront(c: Collector, ctx: Ctx): void {
  const { d, p } = ctx;
  const noseCurve = (z: number) => d.noseX + 0.014 - 0.13 * Math.pow(Math.abs(z) / d.halfW, 2.2);

  // Grille frame, mesh insert and a small generic emblem, no lettering.
  fasciaPanel(c, p.grille === "slatsV" ? "chrome" : "carbon",
    grillePoints(p, d, 0.028), 1, (z) => noseCurve(z) - 0.012);
  fasciaPanel(c, "grille", grillePoints(p, d), 1, (z) => noseCurve(z), 2.2);
  if (ctx.detail) {
    const emblemY = p.grille === "slatsH" ? d.noseTop - 0.055 : p.grilleY + p.grilleH / 2 + 0.055;
    fasciaPanel(c, "chrome", ellipsePoints(0, emblemY, 0.045, 0.045, 18), 1,
      () => d.noseX + 0.02 - 0.02 * Math.abs(emblemY - d.noseTop));
    fasciaPanel(c, "accent", ellipsePoints(0, emblemY, 0.026, 0.026, 14), 1,
      () => d.noseX + 0.026 - 0.02 * Math.abs(emblemY - d.noseTop));
  }

  // Lower intake mouth with vertical strakes.
  const intakeW = d.W * (p.head === "angular" ? 0.80 : 0.72);
  const intakeY = d.ride + 0.155;
  fasciaPanel(c, "matte", [
    [-intakeW * 0.40, intakeY + 0.085], [intakeW * 0.40, intakeY + 0.085],
    [intakeW / 2, intakeY - 0.075], [-intakeW / 2, intakeY - 0.075]
  ], 1, (z) => noseCurve(z) - 0.02);
  if (ctx.detail) {
    for (const f of [-0.30, -0.15, 0, 0.15, 0.30]) {
      const z = f * d.W;
      addBox(c, "carbon", [0.05, 0.15, 0.018], [noseCurve(z) - 0.015, intakeY, z], [0, 0, -0.10]);
    }
    // Parking sensors and a tow strap on the track focused cars.
    for (const f of [-0.34, -0.13, 0.13, 0.34]) {
      const z = f * d.W;
      const dot = new THREE.CircleGeometry(0.013, 10);
      dot.applyMatrix4(new THREE.Matrix4().makeRotationY(Math.PI / 2));
      c.add("matte", xform(dot, [noseCurve(z) + 0.004, d.ride + 0.30, z]));
    }
    if (p.canards >= 2) {
      addTorus(c, "accent", 0.035, 0.009,
        [d.noseX - 0.02, d.ride + 0.17, d.halfW * 0.42], [0, Math.PI / 2, 0.4]);
    }
    if (p.grille === "slatsV" || p.grille === "diamond") {
      fasciaPanel(c, "black", roundedRectPoints(0, d.ride + 0.315, 0.47, 0.125, 0.02),
        1, (z) => noseCurve(z) + 0.002);
      fasciaPanel(c, "plate", roundedRectPoints(0, d.ride + 0.315, 0.44, 0.105, 0.015),
        1, (z) => noseCurve(z) + 0.008);
    }
  }

  // Splitter with end fences and support rods on the aggressive cars.
  const splitFront = d.noseX + 0.10 * p.splitter;
  planExtrude(c, "carbon", [
    [splitFront, 0],
    [d.noseX + 0.02, d.halfW * 0.88],
    [d.noseX - 0.52, d.halfW * 0.94],
    [d.noseX - 0.78, d.halfW * 0.72],
    [d.noseX - 0.78, -d.halfW * 0.72],
    [d.noseX - 0.52, -d.halfW * 0.94],
    [d.noseX + 0.02, -d.halfW * 0.88]
  ], d.ride + 0.015, 0.038);
  for (const side of [-1, 1]) {
    sidePanel(c, "carbon", [
      [splitFront - 0.04, d.ride + 0.01],
      [d.noseX - 0.34, d.ride + 0.01],
      [d.noseX - 0.30, d.ride + 0.13]
    ], side, () => d.halfW * 0.90);
    if (p.splitter > 1 && ctx.detail) {
      tubeBetween(c, "satin",
        [splitFront - 0.06, d.ride + 0.03, side * d.halfW * 0.34],
        [d.noseX - 0.05, d.ride + 0.24, side * d.halfW * 0.34], 0.008);
    }
    // Corner intake with a vertical fin and optional dive planes.
    addEllipsoid(c, "matte", [0.15, 0.115, 0.17],
      [d.noseX - 0.20, d.ride + 0.27, side * d.halfW * 0.80], [0, -side * 0.55, 0]);
    addBox(c, "carbon", [0.20, 0.17, 0.016],
      [d.noseX - 0.13, d.ride + 0.27, side * d.halfW * 0.86], [0, -side * 0.35, 0]);
    for (let i = 0; i < p.canards; i++) {
      const y = d.ride + 0.20 + i * 0.11;
      planExtrude(c, "carbon", [
        [d.noseX + 0.03 - i * 0.05, side * d.halfW * 0.82],
        [d.noseX - 0.10 - i * 0.05, side * d.halfW * 1.0],
        [d.noseX - 0.34 - i * 0.04, side * d.halfW * 0.97],
        [d.noseX - 0.26 - i * 0.04, side * d.halfW * 0.80]
      ], y, 0.016, 0.003);
    }
    buildHeadlight(c, ctx, side);
  }
}

function buildHeadlight(c: Collector, ctx: Ctx, side: number): void {
  const { d, p } = ctx;
  const lightY = d.noseTop - (p.head === "angular" ? 0.115 : 0.098);
  const lightZ = d.halfW * 0.64;
  const wrap = -side * (p.head === "swept" ? 0.58 : p.head === "angular" ? 0.48 : 0.42);
  const tilt = p.head === "swept" ? -side * 0.13 : p.head === "angular" ? -side * 0.10 : -side * 0.04;
  const housingRadii: Vec3 = p.head === "slim" ? [0.15, 0.052, 0.31]
    : p.head === "swept" ? [0.16, 0.058, 0.32]
    : p.head === "angular" ? [0.16, 0.068, 0.30]
    : [0.17, 0.070, 0.30];
  addEllipsoid(c, "black", housingRadii,
    [d.noseX - 0.14, lightY, side * lightZ], [tilt, wrap, 0]);

  // Projector barrels with chrome rings and emissive lenses.
  const projectors: Array<{ dz: number; r: number; dy: number }> =
    p.head === "twin" ? [{ dz: -0.15, r: 0.052, dy: 0.005 }, { dz: 0.01, r: 0.052, dy: 0.012 }, { dz: 0.16, r: 0.036, dy: 0.02 }]
    : p.head === "slim" ? [{ dz: -0.13, r: 0.038, dy: 0 }, { dz: 0.04, r: 0.038, dy: 0.006 }, { dz: 0.18, r: 0.028, dy: 0.012 }]
    : p.head === "swept" ? [{ dz: -0.08, r: 0.046, dy: -0.004 }, { dz: 0.10, r: 0.034, dy: 0.022 }]
    : [{ dz: -0.12, r: 0.044, dy: 0.018 }, { dz: 0.05, r: 0.044, dy: -0.014 }, { dz: 0.19, r: 0.030, dy: 0.010 }];
  for (const proj of projectors) {
    const z = side * (lightZ + proj.dz);
    const x = d.noseX - 0.045 - Math.max(0, proj.dz) * 0.62 + Math.min(0, proj.dz) * 0.10;
    const y = lightY + proj.dy + proj.dz * (p.head === "swept" ? 0.16 : 0.05);
    addCylinder(c, "darkMetal", proj.r * 1.12, proj.r * 1.12, 0.075, "x", [x - 0.02, y, z], [0, 0, 0], 16);
    addTorus(c, "chrome", proj.r, 0.0085, [x + 0.018, y, z], [0, Math.PI / 2, 0]);
    addEllipsoid(c, "headLens", [0.026, proj.r * 0.84, proj.r * 0.84], [x + 0.02, y, z]);
    ctx.glowPoints.push([x + 0.075, y, z]);
  }

  // Daytime running light signature, distinct per car, wrapping the corner.
  const drlY = lightY - housingRadii[1] * 0.72;
  const sweep = p.head === "swept" ? 0.16 : p.head === "angular" ? 0.10 : 0.045;
  const main: Vec3[] = [
    [d.noseX - 0.015, drlY, side * d.halfW * 0.36],
    [d.noseX - 0.035, drlY + sweep * 0.25, side * d.halfW * 0.58],
    [d.noseX - 0.11, drlY + sweep * 0.7, side * d.halfW * 0.78],
    [d.noseX - 0.30, drlY + sweep, side * d.halfW * 0.92]
  ];
  tubeCurve(c, "drl", main, 0.0115, 24);
  if (p.head === "angular") {
    // Forked branch dropping toward the intake.
    tubeCurve(c, "drl", [
      [d.noseX - 0.03, drlY + 0.01, side * d.halfW * 0.50],
      [d.noseX - 0.045, drlY - 0.075, side * d.halfW * 0.56],
      [d.noseX - 0.10, drlY - 0.13, side * d.halfW * 0.68]
    ], 0.010, 14);
  } else if (p.head === "slim") {
    // Short downward hook at the inner end.
    tubeCurve(c, "drl", [
      [d.noseX - 0.015, drlY, side * d.halfW * 0.36],
      [d.noseX - 0.02, drlY - 0.055, side * d.halfW * 0.38]
    ], 0.010, 6);
  } else if (p.head === "twin") {
    // Upper brow line echoing the main signature.
    tubeCurve(c, "drl", main.map(([x, y, z]) => [x - 0.01, y + housingRadii[1] * 1.35, z] as Vec3), 0.008, 24);
  }
  // Clear lens cover over the whole cluster.
  addEllipsoid(c, "lensClear",
    [housingRadii[0] * 0.92, housingRadii[1] * 1.04, housingRadii[2] * 1.02],
    [d.noseX - 0.115, lightY, side * lightZ], [tilt, wrap, 0]);
  if (ctx.detail) {
    addBox(c, "amber", [0.10, 0.022, 0.05],
      [d.noseX - 0.34, lightY + sweep * 0.8, side * d.halfW * 0.94], [0, -side * 0.5, 0]);
  }
}

// ---------------------------------------------------------------------------
// Rear fascia: light signatures, diffuser, exhaust, wing or ducktail
// ---------------------------------------------------------------------------

function buildRear(c: Collector, ctx: Ctx): void {
  const { d, p } = ctx;
  const tailCurve = (z: number) => d.tailX - 0.012 + 0.11 * Math.pow(Math.abs(z) / d.halfW, 2.2);
  const tailY = d.tailTop - 0.14;

  // Dark rear panel on the aggressive cars, body color elsewhere.
  if (p.tail === "pods" || p.tail === "hex") {
    fasciaPanel(c, "black", roundedRectPoints(0, tailY - 0.01, d.W * 0.86, 0.30, 0.07),
      -1, (z) => tailCurve(z) + 0.006);
  }
  // Taillight housing band behind the lens segments.
  fasciaPanel(c, "black", roundedRectPoints(0, tailY, d.W * 0.88, 0.17, 0.06),
    -1, (z) => tailCurve(z) + 0.002);

  const lensX = (z: number) => tailCurve(z) - 0.016;
  if (p.tail === "pods") {
    for (const f of [-0.63, -0.35, 0.35, 0.63]) {
      const z = f * d.halfW;
      addEllipsoid(c, "chrome", [0.020, 0.062, 0.115], [lensX(z) + 0.008, tailY, z]);
      addEllipsoid(c, "tailLens", [0.024, 0.052, 0.102], [lensX(z), tailY, z]);
    }
  } else if (p.tail === "slimL") {
    for (const side of [-1, 1]) {
      fasciaPanel(c, "tailLens", roundedRectPoints(side * d.halfW * 0.50, tailY + 0.02, d.halfW * 0.62, 0.048, 0.022),
        -1, lensX);
      addBox(c, "tailLens", [0.035, 0.11, 0.045],
        [tailCurve(side * d.halfW * 0.82) - 0.01, tailY - 0.03, side * d.halfW * 0.82],
        [0, side * 0.45, 0]);
    }
  } else if (p.tail === "bar") {
    fasciaPanel(c, "tailLens", roundedRectPoints(0, tailY + 0.025, d.W * 0.80, 0.042, 0.02),
      -1, lensX);
    for (const side of [-1, 1]) {
      addEllipsoid(c, "tailLens", [0.024, 0.045, 0.13],
        [lensX(side * d.halfW * 0.68), tailY - 0.035, side * d.halfW * 0.68]);
    }
    fasciaPanel(c, "accent", roundedRectPoints(0, tailY - 0.045, 0.16, 0.020, 0.009), -1, lensX);
  } else {
    for (const side of [-1, 1]) {
      const cz = side * d.halfW * 0.56;
      const hex: Array<[number, number]> = [];
      for (let i = 0; i < 6; i++) {
        const a = (i / 6) * Math.PI * 2;
        hex.push([cz + Math.cos(a) * 0.17, tailY + Math.sin(a) * 0.075]);
      }
      fasciaPanel(c, "chrome", hex.map(([z, y]) => [cz + (z - cz) * 1.10, tailY + (y - tailY) * 1.16] as [number, number]),
        -1, (z) => lensX(z) + 0.008);
      fasciaPanel(c, "tailLens", hex, -1, lensX);
    }
    fasciaPanel(c, "tailLens", roundedRectPoints(0, tailY, d.halfW * 0.72, 0.030, 0.014), -1, lensX);
  }
  // Reverse lamps, indicators and reflectors.
  for (const side of [-1, 1]) {
    fasciaPanel(c, "reverseLens",
      roundedRectPoints(side * d.halfW * 0.16, tailY - 0.055, 0.13, 0.038, 0.016), -1, lensX);
    addBox(c, "amber", [0.03, 0.035, 0.09],
      [tailCurve(side * d.halfW * 0.88) - 0.005, tailY + 0.01, side * d.halfW * 0.88],
      [0, side * 0.55, 0]);
    fasciaPanel(c, "reflector",
      roundedRectPoints(side * d.halfW * 0.72, d.ride + 0.30, 0.20, 0.035, 0.016),
      -1, (z) => tailCurve(z) - 0.01);
  }

  if (ctx.detail) {
    // Emblem, plate recess with blank plate, plate light and camera dot.
    fasciaPanel(c, "chrome", ellipsePoints(0, tailY + 0.16, 0.042, 0.042, 18), -1,
      () => d.tailX - 0.03);
    fasciaPanel(c, "black", roundedRectPoints(0, tailY - 0.27, 0.50, 0.15, 0.02), -1,
      (z) => tailCurve(z) - 0.004);
    fasciaPanel(c, "plate", roundedRectPoints(0, tailY - 0.27, 0.46, 0.125, 0.015), -1,
      (z) => tailCurve(z) - 0.012);
    addBox(c, "reverseLens", [0.02, 0.016, 0.20], [d.tailX - 0.035, tailY - 0.185, 0]);
    const cam = new THREE.CircleGeometry(0.014, 10);
    cam.applyMatrix4(new THREE.Matrix4().makeRotationY(-Math.PI / 2));
    c.add("matte", xform(cam, [d.tailX - 0.04, tailY - 0.16, 0]));
  }

  // Diffuser tray and vertical fins.
  addBox(c, "carbon", [0.58, 0.035, d.W * 0.82],
    [d.tailX + 0.20, d.ride + 0.105, 0], [0, 0, -0.30]);
  const finCount = p.diffuserFins;
  for (let i = 0; i < finCount; i++) {
    const z = finCount === 1 ? 0 : lerp(-d.halfW * 0.66, d.halfW * 0.66, i / (finCount - 1));
    sideExtrude(c, "carbon", [
      [d.tailX + 0.46, d.ride + 0.015],
      [d.tailX - 0.03, d.ride + 0.205],
      [d.tailX - 0.03, d.ride + 0.015]
    ], z, 0.018, 0.003);
  }
  // Rear corner vents behind the wheels.
  for (const side of [-1, 1]) {
    sidePanel(c, "matte", [
      [d.tailX + 0.08, d.ride + 0.42],
      [d.tailX + 0.42, d.ride + 0.40],
      [d.tailX + 0.46, d.ride + 0.18],
      [d.tailX + 0.14, d.ride + 0.16]
    ], side, (x, y) => d.sideZ(x, y) + 0.002);
  }

  // Exhaust tips: outer shell, rolled rim and dark inner bore.
  for (const tip of exhaustLayout(d, p)) {
    addCylinder(c, "exhaustMetal", tip.r, tip.r * 1.04, 0.24, "x",
      [d.tailX + 0.045, tip.y, tip.z], [0, 0, 0], 20, false, [1, tip.scaleY, tip.scaleZ]);
    addTorus(c, p.exhaust === "quad" ? "accent" : "chrome", tip.r * 0.98, 0.009,
      [d.tailX - 0.072, tip.y, tip.z], [0, Math.PI / 2, 0], Math.PI * 2,
      [1, tip.scaleY, tip.scaleZ]);
    const bore = new THREE.CircleGeometry(tip.r * 0.86, 18);
    bore.applyMatrix4(new THREE.Matrix4().makeRotationY(-Math.PI / 2));
    c.add("matte", xform(bore, [d.tailX - 0.068, tip.y, tip.z], [0, 0, 0],
      [1, tip.scaleY, tip.scaleZ]));
    addCylinder(c, "darkMetal", tip.r * 0.86, tip.r * 0.86, 0.10, "x",
      [d.tailX - 0.02, tip.y, tip.z], [0, 0, 0], 16, true, [1, tip.scaleY, tip.scaleZ]);
  }

  buildWing(c, ctx);
}

function wingBlade(
  c: Collector, bucket: string, centerX: number, y: number,
  chord: number, span: number, tilt: number
): void {
  // Airfoil-ish side profile extruded across the span, then tilted.
  const half = chord / 2;
  const profile: Array<[number, number]> = [
    [half, 0.004], [half * 0.45, 0.020], [-half * 0.35, 0.026],
    [-half, 0.012], [-half, -0.010], [-half * 0.2, -0.020],
    [half * 0.55, -0.014]
  ];
  const shape = new THREE.Shape();
  profile.forEach(([x, yy], i) => { if (i === 0) shape.moveTo(x, yy); else shape.lineTo(x, yy); });
  shape.closePath();
  const geo = new THREE.ExtrudeGeometry(shape, {
    depth: span, bevelEnabled: true, bevelThickness: 0.012,
    bevelSize: 0.010, bevelSegments: 1, steps: 1
  });
  geo.translate(0, 0, -span / 2);
  c.add(bucket, xform(geo, [centerX, y, 0], [0, 0, tilt]));
}

function buildWing(c: Collector, ctx: Ctx): void {
  const { d, p } = ctx;
  if (p.wing === "gt") {
    const bladeY = d.deck + 0.36;
    const bladeX = d.tailX + 0.12;
    wingBlade(c, "carbon", bladeX, bladeY, 0.36, d.W * 0.94, -0.13);
    for (const side of [-1, 1]) {
      sideExtrude(c, "carbon", [
        [bladeX + 0.24, bladeY + 0.10],
        [bladeX - 0.26, bladeY + 0.13],
        [bladeX - 0.28, bladeY - 0.13],
        [bladeX + 0.16, bladeY - 0.10]
      ], side * d.W * 0.47, 0.020);
      // Swan neck mount from the deck to the top of the blade.
      tubeCurve(c, "carbon", [
        [d.tailX + 0.52, d.deck - 0.02, side * d.halfW * 0.30],
        [d.tailX + 0.46, d.deck + 0.20, side * d.halfW * 0.30],
        [bladeX + 0.10, bladeY + 0.10, side * d.halfW * 0.30],
        [bladeX - 0.02, bladeY + 0.025, side * d.halfW * 0.30]
      ], 0.020, 20);
      addBox(c, "carbon", [0.20, 0.03, 0.10],
        [d.tailX + 0.52, d.deck - 0.01, side * d.halfW * 0.30]);
    }
    if (ctx.detail) {
      addBox(c, "accent", [0.03, 0.045, d.W * 0.90],
        [bladeX - 0.185, bladeY + 0.045, 0], [0, 0, -0.13]);
    }
  } else if (p.wing === "active") {
    const bladeY = d.deck + 0.135;
    const bladeX = d.tailX + 0.04;
    wingBlade(c, "carbon", bladeX, bladeY, 0.30, d.W * 0.90, -0.20);
    for (const side of [-1, 1]) {
      sideExtrude(c, "carbon", [
        [bladeX + 0.16, bladeY + 0.05],
        [bladeX - 0.18, bladeY + 0.065],
        [bladeX - 0.19, bladeY - 0.06],
        [bladeX + 0.10, bladeY - 0.045]
      ], side * d.W * 0.45, 0.018);
      beamBetween(c, "darkMetal",
        [d.tailX + 0.34, d.deck - 0.03, side * d.halfW * 0.34],
        [bladeX + 0.02, bladeY - 0.03, side * d.halfW * 0.34],
        0.055, 0.030);
    }
  } else {
    // Integrated ducktail lip following the deck edge, taller and more
    // sculpted on the sleek coupe, with a small Gurney strip.
    const tall = p.wing === "ducktailTall";
    const lipY = d.tailTop + (tall ? 0.085 : 0.045);
    const rows: Array<{ x: number; halfWidth: number }> = [
      { x: d.tailX + 0.42, halfWidth: d.halfW * 0.80 },
      { x: d.tailX + 0.20, halfWidth: d.halfW * 0.84 },
      { x: d.tailX + 0.02, halfWidth: d.halfW * 0.85 },
      { x: d.tailX - 0.03, halfWidth: d.halfW * 0.84 }
    ];
    c.add("paint", stripGeometry(rows, (x, f) => {
      const t = clamp((d.tailX + 0.42 - x) / 0.45, 0, 1);
      const centerDip = tall ? 0.028 * (1 - Math.abs(f)) * t : 0;
      return lerp(d.deck - 0.015, lipY, Math.pow(t, 1.6))
        - 0.055 * Math.pow(Math.abs(f), 2.4) - centerDip;
    }));
    addBox(c, "carbon", [0.022, tall ? 0.035 : 0.026, d.W * 0.80],
      [d.tailX - 0.035, lipY + 0.008, 0], [0, 0, 0.35]);
  }
}

// ---------------------------------------------------------------------------
// Sides: wheel arches, haunches, skirts, door lines, vents and intakes
// ---------------------------------------------------------------------------

function buildSides(c: Collector, ctx: Ctx): void {
  const { d, p } = ctx;
  const archDiscZ = d.halfW * (p.archLip > 0.045 ? 1.004 : 0.995);

  for (const side of [-1, 1]) {
    // Arch cavity disc, liner ring and painted lip flare for each wheel.
    for (const wheelX of [d.frontX, d.rearX]) {
      const disc = new THREE.CircleGeometry(d.archR - 0.008, 34, -0.42, Math.PI + 0.84);
      if (side < 0) disc.applyMatrix4(new THREE.Matrix4().makeRotationY(Math.PI));
      c.add("matte", xform(disc, [wheelX, d.wheelR, side * archDiscZ]));
      const linerArc = Math.PI * 1.18;
      const liner = new THREE.TorusGeometry(d.archR - 0.018, 0.020, 8, 30, linerArc);
      liner.applyMatrix4(new THREE.Matrix4().makeRotationZ((Math.PI - linerArc) / 2));
      c.add("matte", xform(liner, [wheelX, d.wheelR, side * archDiscZ],
        [0, 0, 0], [1, 1, 0.6]));
      const arc = Math.PI * 1.18;
      const lip = new THREE.TorusGeometry(d.archR + 0.006, p.archLip, 10, 36, arc);
      lip.applyMatrix4(new THREE.Matrix4().makeRotationZ((Math.PI - arc) / 2));
      c.add("paint", xform(lip, [wheelX, d.wheelR, side * d.halfW * 0.998],
        [0, 0, 0], [1, 1, 0.55]));
    }

    // Fender haunches: elongated forms blended into the shoulder.
    addEllipsoid(c, "paint", [0.56, 0.17, 0.10],
      [d.rearX + 0.05, d.belt - 0.07, side * d.halfW * 0.905], [0, 0, 0.05]);
    addEllipsoid(c, "paint", [0.50, 0.115, 0.072],
      [d.frontX, d.hoodTop + p.fenderPeak - 0.12, side * d.halfW * 0.92], [0, 0, -0.04]);
    if (p.head === "swept") {
      // Raised fender peaks running back from the headlights.
      addCapsule(c, "paint", 0.055, 0.85,
        [d.frontX + 0.28, d.hoodTop + 0.015, side * d.halfW * 0.80],
        [0, 0, Math.PI / 2 - 0.06], [1, 1, 0.75]);
    }

    // Side skirt with an accent pinstripe and a rear finlet.
    const skirtFront = d.frontX - d.archR - 0.04;
    const skirtRear = d.rearX + d.archR + 0.04;
    const skirtLength = Math.max(0.4, skirtFront - skirtRear);
    addBox(c, "carbon", [skirtLength, 0.14, 0.075],
      [(skirtFront + skirtRear) / 2, d.ride + 0.065, side * d.halfW * 0.945]);
    if (ctx.detail && (p.wing === "gt" || p.wing === "active")) {
      addBox(c, "accent", [skirtLength * 0.92, 0.018, 0.012],
        [(skirtFront + skirtRear) / 2, d.ride + 0.125, side * d.halfW * 0.988]);
    }
    sidePanel(c, "carbon", [
      [skirtRear + 0.05, d.ride + 0.16],
      [skirtRear - 0.16, d.ride + 0.03],
      [skirtRear + 0.10, d.ride + 0.02]
    ], side, () => d.halfW * 0.99);

    // Character crease catching light along the shoulder.
    const creaseY = p.creaseY;
    tubeCurve(c, "paint", [
      [d.frontX + 0.34, creaseY + 0.05, side * d.sideZ(d.frontX + 0.34, creaseY + 0.05)],
      [d.doorFrontX, creaseY, side * d.sideZ(d.doorFrontX, creaseY)],
      [(d.doorFrontX + d.doorRearX) / 2, creaseY - 0.015, side * d.sideZ((d.doorFrontX + d.doorRearX) / 2, creaseY)],
      [d.rearX + 0.30, creaseY + 0.07, side * d.sideZ(d.rearX + 0.30, creaseY + 0.07)],
      [d.tailX + 0.16, creaseY + 0.10, side * d.sideZ(d.tailX + 0.16, creaseY + 0.10)]
    ], 0.013, 36);
    if (p.sideVent !== "scoop") {
      // Lower door sculpt line breaking up the flat door slab.
      tubeCurve(c, "black", [
        [d.frontX - 0.34, d.ride + 0.32, side * d.sideZ(d.frontX - 0.34, d.ride + 0.32)],
        [(d.doorFrontX + d.doorRearX) / 2, d.ride + 0.25, side * d.sideZ((d.doorFrontX + d.doorRearX) / 2, d.ride + 0.25)],
        [d.rearX + 0.44, d.ride + 0.38, side * d.sideZ(d.rearX + 0.44, d.ride + 0.38)]
      ], 0.0075, 24);
    }
    if (p.sideVent === "sculpt") {
      // Second sculpt line on the sleek coupe.
      tubeCurve(c, "black", [
        [d.frontX - 0.30, d.ride + 0.34, side * d.sideZ(d.frontX - 0.30, d.ride + 0.34)],
        [(d.doorFrontX + d.doorRearX) / 2, d.ride + 0.26, side * d.sideZ((d.doorFrontX + d.doorRearX) / 2, d.ride + 0.26)],
        [d.rearX + 0.42, d.ride + 0.40, side * d.sideZ(d.rearX + 0.42, d.ride + 0.40)]
      ], 0.009, 24);
    }

    buildSideVent(c, ctx, side);

    if (!ctx.detail) continue;
    // Door shut lines, flush handle and keyhole.
    const doorTop = d.belt - 0.025;
    const doorBottom = d.ride + 0.17;
    const shut = (points: Array<[number, number]>) => {
      tubeCurve(c, "black",
        points.map(([x, y]) => [x, y, side * d.sideZ(x, y)] as Vec3), 0.0068, 16);
    };
    shut([[d.doorFrontX, doorTop], [d.doorFrontX - 0.015, (doorTop + doorBottom) / 2], [d.doorFrontX - 0.05, doorBottom]]);
    shut([[d.doorRearX, doorTop], [d.doorRearX + 0.02, (doorTop + doorBottom) / 2], [d.doorRearX + 0.03, doorBottom]]);
    shut([[d.doorFrontX - 0.05, doorBottom], [(d.doorFrontX + d.doorRearX) / 2, doorBottom - 0.012], [d.doorRearX + 0.03, doorBottom]]);
    const handleX = d.doorRearX + 0.20;
    const handleY = d.belt - 0.095;
    sidePanel(c, "black", roundedRectPoints(handleX, handleY, 0.24, 0.045, 0.02),
      side, (x, y) => d.sideZ(x, y) + 0.001);
    addCapsule(c, "paint", 0.016, 0.13,
      [handleX, handleY, side * (d.sideZ(handleX, handleY) + 0.012)],
      [0, 0, Math.PI / 2], [1, 1, 0.62]);
    const keyhole = new THREE.CircleGeometry(0.009, 8);
    if (side < 0) keyhole.applyMatrix4(new THREE.Matrix4().makeRotationY(Math.PI));
    c.add("chrome", xform(keyhole,
      [handleX - 0.16, handleY, side * (d.sideZ(handleX - 0.16, handleY) + 0.003)]));

    // Side markers and the fuel flap on the right rear fender.
    addBox(c, "amber", [0.09, 0.026, 0.014],
      [d.frontX + d.archR + 0.14, d.ride + 0.34, side * d.sideZ(d.frontX + d.archR + 0.14, d.ride + 0.34)],
      [0, side * 0.15, 0]);
    addBox(c, "reflector", [0.09, 0.026, 0.014],
      [d.rearX - d.archR - 0.13, d.ride + 0.36, side * d.sideZ(d.rearX - d.archR - 0.13, d.ride + 0.36)],
      [0, -side * 0.15, 0]);
    if (side > 0 && p.sideVent !== "scoop") {
      addTorus(c, "black", 0.058, 0.006,
        [d.rearX + 0.44, d.belt - 0.05, d.sideZ(d.rearX + 0.44, d.belt - 0.05) + 0.002],
        [0.18, 0, 0]);
    }
  }
}

function buildSideVent(c: Collector, ctx: Ctx, side: number): void {
  const { d, p } = ctx;
  if (p.sideVent === "scoop") {
    // Large mid engine intake carved into the rear haunch.
    const xFront = d.cabinRearX - 0.04;
    const xRear = d.rearX + 0.34;
    const topY = d.belt - 0.04;
    const lowY = d.ride + 0.30;
    sidePanel(c, "matte", [
      [xFront, topY - 0.10],
      [xRear + 0.10, topY],
      [xRear - 0.06, (topY + lowY) / 2],
      [xRear + 0.16, lowY],
      [xFront - 0.16, lowY + 0.10]
    ], side, (x, y) => d.sideZ(x, y) + 0.004);
    sidePanel(c, "grille", [
      [xFront - 0.10, topY - 0.16],
      [xRear + 0.02, topY - 0.07],
      [xRear - 0.02, lowY + 0.16],
      [xFront - 0.20, lowY + 0.16]
    ], side, (x, y) => d.sideZ(x, y) + 0.008, 2.4);
    // Painted lip sweeping over the intake mouth.
    tubeCurve(c, "paint", [
      [xFront + 0.06, topY - 0.02, side * (d.sideZ(xFront, topY) + 0.02)],
      [(xFront + xRear) / 2, topY + 0.045, side * (d.halfW * 1.005)],
      [xRear - 0.02, topY - 0.01, side * (d.sideZ(xRear, topY) + 0.02)]
    ], 0.024, 20);
    addBox(c, "carbon", [0.05, topY - lowY - 0.14, 0.03],
      [(xFront + xRear) / 2 - 0.06, (topY + lowY) / 2, side * d.halfW * 0.995],
      [0, 0, 0.16]);
    return;
  }
  if (p.sideVent === "frontVent") {
    // Fender vent behind the front wheel plus a rear haunch outlet.
    const vx = d.frontX - d.archR - 0.20;
    sidePanel(c, "matte", [
      [vx + 0.10, d.belt - 0.16],
      [vx - 0.14, d.belt - 0.20],
      [vx - 0.18, d.ride + 0.38],
      [vx + 0.06, d.ride + 0.36]
    ], side, (x, y) => d.sideZ(x, y) + 0.003);
    for (let i = 0; i < 3; i++) {
      const y = d.belt - 0.26 - i * 0.09;
      addBox(c, "carbon", [0.24, 0.018, 0.014],
        [vx - 0.03, y, side * (d.sideZ(vx, y) + 0.006)], [0, 0, -0.10]);
    }
    tubeCurve(c, "chrome", [
      [vx + 0.12, d.belt - 0.14, side * (d.sideZ(vx + 0.12, d.belt - 0.14) + 0.008)],
      [vx - 0.16, d.ride + 0.34, side * (d.sideZ(vx - 0.16, d.ride + 0.34) + 0.008)]
    ], 0.009, 10);
    const rx = d.rearX + d.archR + 0.16;
    sidePanel(c, "matte", [
      [rx + 0.12, d.belt - 0.22],
      [rx - 0.10, d.belt - 0.26],
      [rx - 0.12, d.ride + 0.40],
      [rx + 0.10, d.ride + 0.40]
    ], side, (x, y) => d.sideZ(x, y) + 0.003);
    return;
  }
  if (p.sideVent === "fenderSlash") {
    // Single clean slash vent with a satin blade.
    const vx = d.frontX - d.archR - 0.18;
    sidePanel(c, "matte", [
      [vx + 0.16, d.belt - 0.20],
      [vx - 0.12, d.belt - 0.24],
      [vx - 0.16, d.belt - 0.38],
      [vx + 0.12, d.belt - 0.34]
    ], side, (x, y) => d.sideZ(x, y) + 0.003);
    tubeCurve(c, "satin", [
      [vx + 0.18, d.belt - 0.18, side * (d.sideZ(vx + 0.18, d.belt - 0.18) + 0.008)],
      [vx - 0.14, d.belt - 0.30, side * (d.sideZ(vx - 0.14, d.belt - 0.30) + 0.008)]
    ], 0.010, 10);
    return;
  }
  // Sleek coupe: small low vent tucked behind the front arch.
  const vx = d.frontX - d.archR - 0.16;
  sidePanel(c, "matte", [
    [vx + 0.12, d.ride + 0.44],
    [vx - 0.14, d.ride + 0.42],
    [vx - 0.16, d.ride + 0.28],
    [vx + 0.10, d.ride + 0.28]
  ], side, (x, y) => d.sideZ(x, y) + 0.003);
  tubeCurve(c, "accent", [
    [vx + 0.13, d.ride + 0.46, side * (d.sideZ(vx + 0.13, d.ride + 0.46) + 0.006)],
    [vx - 0.15, d.ride + 0.44, side * (d.sideZ(vx - 0.15, d.ride + 0.44) + 0.006)]
  ], 0.007, 8);
}

// ---------------------------------------------------------------------------
// Top surfaces: hood vents and creases, shut lines, engine deck
// ---------------------------------------------------------------------------

function hoodYAt(ctx: Ctx, x: number, zFraction: number): number {
  const { d, p } = ctx;
  const center = d.topYAt(x) + p.hoodCrown * 0.85;
  const edge = d.topYAt(x) - 0.012;
  return lerp(center, edge, Math.pow(Math.abs(zFraction), 1.6)) + 0.004;
}

function buildTop(c: Collector, ctx: Ctx): void {
  const { d, p } = ctx;
  const hoodFrontX = d.noseX - 0.42;
  const hoodRearX = d.cabinFrontX + 0.06;

  if (p.hoodVent === "twinLouver") {
    for (const side of [-1, 1]) {
      const cx = lerp(hoodRearX, hoodFrontX, 0.52);
      const cz = side * d.halfW * 0.42;
      planPanel(c, "matte", [
        [cx + 0.30, cz - side * 0.15], [cx + 0.30, cz + side * 0.15],
        [cx - 0.30, cz + side * 0.17], [cx - 0.30, cz - side * 0.17]
      ], (x, z) => hoodYAt(ctx, x, z / d.halfW));
      for (let i = 0; i < 4; i++) {
        const x = cx + 0.20 - i * 0.13;
        addBox(c, "carbon", [0.055, 0.016, 0.30],
          [x, hoodYAt(ctx, x, cz / d.halfW) + 0.010, cz], [0, 0, 0.42]);
      }
    }
    // Power dome creases.
    for (const side of [-1, 1]) {
      tubeCurve(c, "paint", [
        [hoodRearX + 0.05, hoodYAt(ctx, hoodRearX + 0.05, side * 0.30), side * d.halfW * 0.30],
        [(hoodRearX + hoodFrontX) / 2, hoodYAt(ctx, (hoodRearX + hoodFrontX) / 2, side * 0.34), side * d.halfW * 0.34],
        [hoodFrontX, hoodYAt(ctx, hoodFrontX, side * 0.30), side * d.halfW * 0.30]
      ], 0.011, 20);
    }
  } else if (p.hoodVent === "creases") {
    for (const side of [-1, 1]) {
      tubeCurve(c, "paint", [
        [hoodRearX + 0.02, hoodYAt(ctx, hoodRearX + 0.02, side * 0.36), side * d.halfW * 0.36],
        [(hoodRearX + hoodFrontX) / 2, hoodYAt(ctx, (hoodRearX + hoodFrontX) / 2, side * 0.40), side * d.halfW * 0.40],
        [hoodFrontX - 0.05, hoodYAt(ctx, hoodFrontX - 0.05, side * 0.34), side * d.halfW * 0.34]
      ], 0.010, 20);
    }
  } else if (p.hoodVent === "centerVent") {
    const cx = lerp(hoodRearX, hoodFrontX, 0.38);
    planPanel(c, "matte", [
      [cx + 0.26, -0.17], [cx + 0.26, 0.17], [cx - 0.26, 0.20], [cx - 0.26, -0.20]
    ], (x, z) => hoodYAt(ctx, x, z / d.halfW));
    for (let i = 0; i < 4; i++) {
      const x = cx + 0.17 - i * 0.11;
      addBox(c, "carbon", [0.05, 0.015, 0.34],
        [x, hoodYAt(ctx, x, 0) + 0.009, 0], [0, 0, 0.42]);
    }
    tubeCurve(c, "paint", [
      [hoodRearX, hoodYAt(ctx, hoodRearX, 0), 0],
      [cx + 0.34, hoodYAt(ctx, cx + 0.34, 0), 0],
      [hoodFrontX, hoodYAt(ctx, hoodFrontX, 0), 0]
    ], 0.009, 20);
  } else {
    // Twin nostril vents in the short front deck.
    for (const side of [-1, 1]) {
      const cx = d.noseX - 0.55;
      const cz = side * d.halfW * 0.38;
      planPanel(c, "matte", ellipsePoints(cx, cz, 0.24, 0.13, 18),
        (x, z) => hoodYAt(ctx, x, z / d.halfW) + 0.002);
      for (let i = 0; i < 3; i++) {
        const x = cx + 0.12 - i * 0.12;
        addBox(c, "carbon", [0.045, 0.014, 0.22],
          [x, hoodYAt(ctx, x, cz / d.halfW) + 0.009, cz], [0, 0, 0.45]);
      }
    }
  }

  if (!ctx.detail) return;
  // Hood shut lines following the panel edges.
  for (const side of [-1, 1]) {
    const points: Vec3[] = [];
    for (let i = 0; i <= 5; i++) {
      const x = lerp(hoodRearX, hoodFrontX + 0.18, i / 5);
      const z = side * d.halfWAt(x) * 0.76;
      points.push([x, hoodYAt(ctx, x, z / d.halfW) + 0.002, z]);
    }
    tubeCurve(c, "black", points, 0.0058, 24);
  }
  // Rear deck: glass engine cover with plenums on the mid engine car,
  // trunk shut lines and a subtle deck panel on the coupes.
  if (p.sideVent === "scoop") {
    const deckFrontX = d.cabinRearX - 0.10;
    const deckRearX = d.tailX + 0.55;
    const rows: Array<{ x: number; halfWidth: number }> = [];
    for (let i = 0; i <= 6; i++) {
      const t = i / 6;
      rows.push({
        x: lerp(deckRearX, deckFrontX, t),
        halfWidth: d.halfW * (0.40 + 0.10 * Math.sin(t * Math.PI))
      });
    }
    c.add("glass", stripGeometry(rows, (x, f) => {
      const t = clamp((x - deckRearX) / Math.max(0.1, deckFrontX - deckRearX), 0, 1);
      return lerp(d.tailTop + 0.035, d.deck + 0.045, t) - 0.030 * Math.pow(Math.abs(f), 2);
    }));
    for (const side of [-1, 1]) {
      // Intake plenum and runners visible under the glass.
      addEllipsoid(c, "darkMetal", [0.42, 0.075, 0.13],
        [(deckFrontX + deckRearX) / 2, d.deck - 0.055, side * d.halfW * 0.24]);
      addBox(c, "accent", [0.55, 0.022, 0.05],
        [(deckFrontX + deckRearX) / 2, d.deck + 0.005, side * d.halfW * 0.24]);
      for (let i = 0; i < 5; i++) {
        const x = lerp(deckRearX + 0.18, deckFrontX - 0.18, i / 4);
        tubeBetween(c, "satin",
          [x, d.deck - 0.06, side * d.halfW * 0.13],
          [x, d.deck - 0.11, side * d.halfW * 0.38], 0.020);
      }
      // Louvered deck shoulders beside the glass.
      for (let i = 0; i < 5; i++) {
        const x = lerp(deckRearX + 0.05, deckFrontX - 0.05, i / 4);
        addBox(c, "carbon", [0.07, 0.016, d.halfW * 0.34],
          [x, d.topYAt(x) + 0.012, side * d.halfW * 0.68], [side * 0.10, 0, 0.30]);
      }
    }
  } else {
    for (const side of [-1, 1]) {
      const points: Vec3[] = [];
      for (let i = 0; i <= 4; i++) {
        const x = lerp(d.cabinRearX - 0.06, d.tailX + 0.22, i / 4);
        const z = side * d.halfWAt(x) * 0.74;
        points.push([x, d.topYAt(x) + 0.006, z]);
      }
      tubeCurve(c, "black", points, 0.0058, 20);
    }
  }
}

// ---------------------------------------------------------------------------
// Interior: dash, screens, console, sport seats, door cards, steering wheel
// ---------------------------------------------------------------------------

function buildInterior(c: Collector, ctx: Ctx): THREE.Group {
  const { d, p } = ctx;
  const dashX = d.cabinFrontX - 0.27;
  const seatX = (d.roofFrontX + d.roofRearX) / 2 - 0.04;
  const cabinW = d.cabinHalfW;

  // Floor, tunnel and headliner underside.
  addBox(c, "interior", [d.cabinFrontX - d.cabinRearX + 0.5, 0.06, cabinW * 1.9],
    [(d.cabinFrontX + d.cabinRearX) / 2, 0.42, 0]);
  addBox(c, "interior", [1.15, 0.20, 0.30], [dashX - 0.62, 0.52, 0], [0, 0, 0.03]);
  const headlinerRows: Array<{ x: number; halfWidth: number }> = [];
  for (let i = 0; i <= 6; i++) {
    headlinerRows.push({
      x: lerp(d.roofRearX - 0.03, d.roofFrontX + 0.03, i / 6),
      halfWidth: cabinW * 0.76
    });
  }
  c.add("headliner", stripGeometry(headlinerRows,
    (_x, f) => d.roof - 0.018 - 0.045 * Math.pow(Math.abs(f), 2.2)));

  // Dash shell, top pad, screens, vents and trim.
  addEllipsoid(c, "interior", [0.30, 0.17, cabinW * 0.94], [dashX, d.belt - 0.06, 0]);
  addEllipsoid(c, "interior", [0.34, 0.060, cabinW * 0.96], [dashX + 0.04, d.belt + 0.030, 0]);
  addBox(c, "black", [0.035, 0.21, 0.37], [dashX - 0.20, d.belt + 0.020, 0.02], [0, 0, -0.16]);
  addBox(c, "screen", [0.018, 0.185, 0.34], [dashX - 0.222, d.belt + 0.020, 0.02], [0, 0, -0.16]);
  addBox(c, "black", [0.10, 0.05, 0.36], [dashX - 0.16, d.belt + 0.095, -0.38], [0, 0, -0.10]);
  addBox(c, "screen", [0.02, 0.125, 0.30], [dashX - 0.24, d.belt + 0.020, -0.38], [0, 0, -0.22]);
  for (const z of [-0.62, -0.14, 0.20, 0.62]) {
    addBox(c, "matte", [0.03, 0.055, 0.16], [dashX - 0.235, d.belt - 0.055, z * cabinW], [0, 0, -0.12]);
    addBox(c, "chrome", [0.012, 0.012, 0.14], [dashX - 0.252, d.belt - 0.055, z * cabinW], [0, 0, -0.12]);
  }
  tubeCurve(c, "accent", [
    [dashX - 0.24, d.belt - 0.13, -cabinW * 0.85],
    [dashX - 0.27, d.belt - 0.145, 0],
    [dashX - 0.24, d.belt - 0.13, cabinW * 0.85]
  ], 0.008, 16);
  addBox(c, "interior", [0.04, 0.20, cabinW * 0.72], [dashX - 0.20, d.belt - 0.27, cabinW * 0.42], [0, 0, -0.08]);

  // Console top, shifter, dial, cupholders and armrest.
  addBox(c, "carbon", [0.98, 0.035, 0.27], [dashX - 0.62, 0.635, 0], [0, 0, 0.03]);
  addCylinder(c, "interior", 0.045, 0.065, 0.09, "y", [dashX - 0.58, 0.685, 0], [0, 0, 0], 14);
  addEllipsoid(c, "accent", [0.035, 0.045, 0.035], [dashX - 0.58, 0.755, 0]);
  addCylinder(c, "darkMetal", 0.038, 0.038, 0.025, "y", [dashX - 0.40, 0.66, 0.085], [0, 0, 0], 18);
  for (const dx of [-0.86, -1.02]) {
    const cup = new THREE.CircleGeometry(0.042, 16);
    cup.applyMatrix4(new THREE.Matrix4().makeRotationX(-Math.PI / 2));
    c.add("matte", xform(cup, [dashX + dx, 0.655, 0]));
  }
  addBox(c, "seat", [0.42, 0.09, 0.26], [dashX - 1.18, 0.66, 0], [0, 0, 0.02]);

  // Pedals and footrest.
  addBox(c, "darkMetal", [0.03, 0.16, 0.09], [dashX - 0.10, 0.34, -0.30], [0, 0, -0.45]);
  addBox(c, "darkMetal", [0.03, 0.13, 0.07], [dashX - 0.10, 0.33, -0.46], [0, 0, -0.45]);
  addBox(c, "darkMetal", [0.03, 0.18, 0.10], [dashX - 0.08, 0.36, -0.62], [0, 0, -0.40]);

  // Sport bucket seats with bolsters, inserts and harness slots.
  for (const side of [-1, 1]) {
    const z = side * 0.38;
    addBox(c, "darkMetal", [0.42, 0.05, 0.40], [seatX - 0.02, 0.455, z]);
    addEllipsoid(c, "seat", [0.31, 0.095, 0.27], [seatX, 0.535, z]);
    addEllipsoid(c, "seat", [0.115, 0.44, 0.285], [seatX - 0.315, 0.86, z], [0, 0, 0.27]);
    addEllipsoid(c, "carbon", [0.055, 0.42, 0.27], [seatX - 0.40, 0.86, z], [0, 0, 0.27]);
    for (const bolsterSide of [-1, 1]) {
      addEllipsoid(c, "seat", [0.27, 0.10, 0.085],
        [seatX + 0.02, 0.575, z + bolsterSide * 0.235]);
      addEllipsoid(c, "seat", [0.095, 0.34, 0.085],
        [seatX - 0.29, 0.84, z + bolsterSide * 0.24], [0, 0, 0.27]);
    }
    addEllipsoid(c, "seat", [0.09, 0.135, 0.175], [seatX - 0.435, 1.15 * (d.roof / 1.3), z], [0, 0, 0.22]);
    addEllipsoid(c, "accent", [0.045, 0.30, 0.13], [seatX - 0.225, 0.84, z], [0, 0, 0.27]);
    for (const slotSide of [-1, 1]) {
      addBox(c, "matte", [0.03, 0.035, 0.09],
        [seatX - 0.335, 1.04 * (d.roof / 1.3), z + slotSide * 0.10], [0, 0, 0.27]);
    }
  }

  // Rear bench on the coupes, firewall with a small window on the V10.
  if (p.rearBench) {
    const benchX = d.cabinRearX + 0.42;
    addEllipsoid(c, "seat", [0.26, 0.10, cabinW * 0.82], [benchX, 0.54, 0]);
    addEllipsoid(c, "seat", [0.11, 0.34, cabinW * 0.84], [benchX - 0.26, 0.80, 0], [0, 0, 0.30]);
    for (const side of [-1, 1]) {
      addEllipsoid(c, "seat", [0.07, 0.10, 0.15],
        [benchX - 0.36, 1.01 * (d.roof / 1.3), side * 0.36], [0, 0, 0.25]);
    }
  } else {
    addBox(c, "interior", [0.06, 0.72, cabinW * 1.8], [d.cabinRearX + 0.10, 0.78, 0]);
    addBox(c, "glass", [0.02, 0.26, 0.62], [d.cabinRearX + 0.065, 0.92, 0]);
  }

  // Door cards with armrest, pull handle and speaker.
  for (const side of [-1, 1]) {
    sidePanel(c, "interior", [
      [d.doorFrontX + 0.05, d.belt - 0.04],
      [d.doorRearX - 0.05, d.belt - 0.04],
      [d.doorRearX - 0.08, 0.46],
      [d.doorFrontX - 0.02, 0.46]
    ], side, () => cabinW * 0.97);
    addBox(c, "seat", [0.62, 0.07, 0.09],
      [(d.doorFrontX + d.doorRearX) / 2, d.belt - 0.24, side * cabinW * 0.92]);
    tubeCurve(c, "chrome", [
      [d.doorFrontX - 0.18, d.belt - 0.13, side * cabinW * 0.93],
      [(d.doorFrontX + d.doorRearX) / 2, d.belt - 0.17, side * cabinW * 0.90],
      [d.doorRearX + 0.16, d.belt - 0.13, side * cabinW * 0.93]
    ], 0.011, 14);
    const speaker = new THREE.CircleGeometry(0.085, 20);
    if (side < 0) speaker.applyMatrix4(new THREE.Matrix4().makeRotationY(Math.PI));
    c.add("matte", xform(speaker, [d.doorFrontX - 0.22, 0.58, side * cabinW * 0.955]));
    addTorus(c, "satin", 0.085, 0.007, [d.doorFrontX - 0.22, 0.58, side * cabinW * 0.955]);
  }

  // Rear view mirror and sun visors.
  addBox(c, "headliner", [0.035, 0.075, 0.26], [d.roofFrontX + 0.16, d.roof - 0.13, 0], [0, 0, -0.15]);
  addBox(c, "headliner", [0.012, 0.062, 0.24], [d.roofFrontX + 0.138, d.roof - 0.13, 0], [0, 0, -0.15]);
  for (const side of [-1, 1]) {
    addBox(c, "headliner", [0.20, 0.018, 0.34],
      [d.roofFrontX + 0.06, d.roof - 0.075, side * 0.38], [0, 0, -0.35]);
  }

  // Steering column into the dash, wheel itself in its own rotating group.
  const wheelX = dashX - 0.36;
  const wheelY = d.belt + 0.030;
  tubeBetween(c, "black", [dashX - 0.08, d.belt - 0.01, -0.38], [wheelX + 0.05, wheelY, -0.38], 0.032);
  const steering = new THREE.Group();
  steering.position.set(wheelX, wheelY, -0.38);
  steering.rotation.z = -0.30;
  const spin = new THREE.Group();
  steering.add(spin);
  const sc = new Collector();
  addTorus(sc, "interior", 0.185, 0.021, [0, 0, 0], [0, Math.PI / 2, 0]);
  addTorus(sc, "accent", 0.185, 0.0055, [-0.019, 0, 0], [0, Math.PI / 2, 0]);
  addBox(sc, "carbon", [0.035, 0.042, 0.335], [0.012, -0.012, 0]);
  addBox(sc, "carbon", [0.035, 0.175, 0.048], [0.012, -0.105, 0]);
  for (const side of [-1, 1]) {
    addBox(sc, "carbon", [0.032, 0.13, 0.040], [0.012, 0.075, side * 0.105], [side * 0.62, 0, 0]);
    addBox(sc, "carbon", [0.018, 0.055, 0.10], [0.075, 0.045, side * 0.145], [side * 0.25, 0, 0]);
  }
  addCylinder(sc, "carbon", 0.058, 0.064, 0.075, "x", [0.01, 0, 0], [0, 0, 0], 18);
  addEllipsoid(sc, "accent", [0.020, 0.038, 0.038], [-0.032, 0, 0]);
  addBox(sc, "accent", [0.046, 0.030, 0.052], [0, 0.185, 0]);
  steering.userData.spin = spin;
  steering.userData.collector = sc;
  return steering;
}

// ---------------------------------------------------------------------------
// Wheels: lathed tire with tread texture, distinct spoke designs, brakes
// ---------------------------------------------------------------------------

interface WheelRig {
  steer: THREE.Group;
  spin: THREE.Group;
  front: boolean;
  side: number;
}

function buildWheel(
  ctx: Ctx, materials: Record<string, THREE.Material>, front: boolean, side: number
): WheelRig {
  const { d, p } = ctx;
  const tireW = front ? d.tireWidthFront : d.tireWidthRear;
  const hw = tireW / 2;
  const steer = new THREE.Group();
  steer.rotation.order = "YXZ";
  steer.position.set(front ? d.frontX : d.rearX, d.wheelR, side * d.track / 2);
  const spin = new THREE.Group();
  steer.add(spin);

  const c = new Collector();
  // Tire carcass lathed bead to bead so the sidewall bulges and the
  // shoulder rounds into the tread band.
  const profilePts: Array<[number, number]> = [
    [d.rimR * 0.99, -hw * 0.80],
    [d.rimR + (d.wheelR - d.rimR) * 0.28, -hw * 0.97],
    [d.wheelR * 0.90, -hw],
    [d.wheelR * 0.985, -hw * 0.87],
    [d.wheelR, -hw * 0.62],
    [d.wheelR, 0],
    [d.wheelR, hw * 0.62],
    [d.wheelR * 0.985, hw * 0.87],
    [d.wheelR * 0.90, hw],
    [d.rimR + (d.wheelR - d.rimR) * 0.28, hw * 0.97],
    [d.rimR * 0.99, hw * 0.80]
  ];
  const tire = new THREE.LatheGeometry(
    profilePts.map(([r, y]) => new THREE.Vector2(r, y)), 40);
  tire.applyMatrix4(new THREE.Matrix4().makeRotationX(Math.PI / 2));
  c.add("tire", tire);
  // Raised sidewall ring on the outer face.
  addTorus(c, "tire", d.wheelR * 0.845, 0.0045, [0, 0, side * hw * 0.985]);

  // Rim barrel, polished outer lip and hub.
  addCylinder(c, "rim", d.rimR, d.rimR, tireW * 0.84, "z", [0, 0, 0], [0, 0, 0], 32, true);
  addTorus(c, "rim", d.rimR - 0.004, 0.017, [0, 0, side * (hw - 0.020)]);
  addTorus(c, "darkMetal", d.rimR - 0.006, 0.012, [0, 0, -side * (hw - 0.032)]);
  addCylinder(c, "rim", 0.056, 0.062, tireW * 0.72, "z",
    [0, 0, side * hw * 0.22], [0, 0, 0], 20);

  // Spokes per design: twin five, split Y, twisted five or thick star.
  const spokeStyle = {
    twin5: { pairs: 5, pairGap: 0.135, w0: 0.026, w1: 0.019, depth: 0.042, twist: 0 },
    splitY: { pairs: 5, pairGap: 0.165, w0: 0.020, w1: 0.013, depth: 0.038, twist: 0 },
    twist5: { pairs: 5, pairGap: 0, w0: 0.052, w1: 0.027, depth: 0.046, twist: 0.38 },
    star5: { pairs: 5, pairGap: 0, w0: 0.058, w1: 0.034, depth: 0.052, twist: 0 }
  }[p.wheel];
  const shape = new THREE.Shape();
  shape.moveTo(-spokeStyle.w0, 0.040);
  shape.lineTo(spokeStyle.w0, 0.040);
  shape.lineTo(spokeStyle.w1, d.rimR - 0.008);
  shape.lineTo(-spokeStyle.w1, d.rimR - 0.008);
  shape.closePath();
  const spokeBase = new THREE.ExtrudeGeometry(shape, {
    depth: spokeStyle.depth - 0.012, bevelEnabled: true,
    bevelThickness: 0.006, bevelSize: 0.005, bevelSegments: 1, steps: 1
  });
  spokeBase.translate(0, 0, -spokeStyle.depth / 2);
  const spokeZ = side * (hw - 0.058);
  for (let i = 0; i < spokeStyle.pairs; i++) {
    const baseAngle = (i / spokeStyle.pairs) * Math.PI * 2 + 0.32;
    const offsets = spokeStyle.pairGap > 0 ? [-spokeStyle.pairGap, spokeStyle.pairGap] : [0];
    for (const offset of offsets) {
      const spoke = spokeBase.clone();
      if (spokeStyle.twist) {
        spoke.applyMatrix4(new THREE.Matrix4().makeRotationY(spokeStyle.twist * side));
      }
      spoke.applyMatrix4(new THREE.Matrix4().makeRotationZ(baseAngle + offset));
      spoke.translate(0, 0, spokeZ);
      c.add("rim", spoke);
    }
  }
  spokeBase.dispose();

  if (ctx.detail) {
    // Center cap, lug nuts or center lock, valve stem.
    if (p.wheel === "star5") {
      addCylinder(c, "accent", 0.037, 0.037, 0.035, "z",
        [0, 0, side * (hw - 0.040)], [0, 0, 0], 6);
    } else {
      addCylinder(c, "darkMetal", 0.033, 0.033, 0.022, "z",
        [0, 0, side * (hw - 0.042)], [0, 0, 0], 18);
      addCylinder(c, "accent", 0.016, 0.016, 0.026, "z",
        [0, 0, side * (hw - 0.042)], [0, 0, 0], 12);
      for (let i = 0; i < 5; i++) {
        const a = (i / 5) * Math.PI * 2 + 0.32;
        addCylinder(c, "darkMetal", 0.011, 0.011, 0.020, "z",
          [Math.cos(a + Math.PI / 2) * 0.040, Math.sin(a + Math.PI / 2) * 0.040, side * (hw - 0.048)],
          [0, 0, 0], 6);
      }
    }
    tubeBetween(c, "darkMetal",
      [d.rimR * 0.92, -0.03, side * (hw - 0.05)],
      [d.rimR * 0.99, -0.045, side * (hw - 0.028)], 0.006);
    // Brake disc with drilled face texture, spinning with the wheel.
    addCylinder(c, "darkMetal", d.discR, d.discR, 0.026, "z",
      [0, 0, side * (hw - 0.108)], [0, 0, 0], 32);
    const discFace = new THREE.CircleGeometry(d.discR, 36);
    if (side < 0) discFace.applyMatrix4(new THREE.Matrix4().makeRotationY(Math.PI));
    c.add("disc", xform(discFace, [0, 0, side * (hw - 0.093)]));
  }
  c.build(materials, spin, CAST_BUCKETS);

  if (ctx.detail) {
    // Caliper stays with the upright while the disc spins past it.
    const cc = new Collector();
    const caliperX = (front ? -1 : 1) * d.discR * 0.80;
    addEllipsoid(cc, "caliper", [0.058, 0.092, 0.038],
      [caliperX, 0.035, side * (hw - 0.088)], [0, 0, front ? -0.18 : 0.18]);
    addBox(cc, "caliper", [0.020, 0.10, 0.012],
      [caliperX * 1.04, 0.035, side * (hw - 0.048)], [0, 0, front ? -0.18 : 0.18]);
    cc.build(materials, steer, CAST_BUCKETS);
  }
  return { steer, spin, front, side };
}

// ---------------------------------------------------------------------------
// Assembly
// ---------------------------------------------------------------------------

interface BuiltCar {
  bodyRoot: THREE.Group;
  chassis: THREE.Group;
  cabinGroup: THREE.Group;
  interiorGroup: THREE.Group;
  glassMesh: THREE.Mesh | null;
  glowMesh: THREE.Mesh | null;
  headlinerMesh: THREE.Mesh | null;
  wheels: WheelRig[];
  steeringSpin: THREE.Group | null;
  flameGroup: THREE.Group;
  flameOuter: THREE.MeshBasicMaterial;
  flameInner: THREE.MeshBasicMaterial;
  materials: MaterialSet;
  dims: Dims;
  profile: Profile;
}

function buildCar(spec: CarSpec, colorHex: number, ghost: boolean): BuiltCar {
  const profile = profileFor(String(spec.id));
  const dims = computeDims(spec, profile);
  const materials = makeMaterials(profile, colorHex, ghost);
  const ctx: Ctx = { spec, p: profile, d: dims, detail: !ghost, glowPoints: [] };

  const bodyRoot = new THREE.Group();
  bodyRoot.name = typeof spec.name === "string" ? spec.name : String(spec.id);
  const chassis = new THREE.Group();
  bodyRoot.add(chassis);

  const exterior = new THREE.Group();
  const exteriorCollector = new Collector();
  buildBodyShell(exteriorCollector, ctx);
  buildFront(exteriorCollector, ctx);
  buildRear(exteriorCollector, ctx);
  buildSides(exteriorCollector, ctx);
  buildTop(exteriorCollector, ctx);
  // Headlight glow quads, additive and depth sorted last.
  if (!ghost) {
    for (const point of ctx.glowPoints) {
      const quad = new THREE.CircleGeometry(0.085, 18);
      quad.applyMatrix4(new THREE.Matrix4().makeRotationY(Math.PI / 2));
      exteriorCollector.add("glow", xform(quad, point));
    }
  }
  const exteriorMeshes = exteriorCollector.build(materials.byBucket, exterior, CAST_BUCKETS);
  const lensMesh = exteriorMeshes.get("lensClear");
  if (lensMesh) lensMesh.renderOrder = 5;
  const glowMesh = exteriorMeshes.get("glow") ?? null;
  if (glowMesh) glowMesh.renderOrder = 6;
  chassis.add(exterior);

  const cabinGroup = new THREE.Group();
  const cabinCollector = new Collector();
  buildGreenhouse(cabinCollector, ctx);
  const cabinMeshes = cabinCollector.build(materials.byBucket, cabinGroup, CAST_BUCKETS);
  const glassMesh = cabinMeshes.get("glass") ?? null;
  if (glassMesh) glassMesh.renderOrder = 4;
  chassis.add(cabinGroup);

  const interiorGroup = new THREE.Group();
  let steeringSpin: THREE.Group | null = null;
  let headlinerMesh: THREE.Mesh | null = null;
  if (!ghost) {
    const interiorCollector = new Collector();
    const steering = buildInterior(interiorCollector, ctx);
    const interiorMeshes = interiorCollector.build(materials.byBucket, interiorGroup, CAST_BUCKETS);
    headlinerMesh = interiorMeshes.get("headliner") ?? null;
    const sc = steering.userData.collector as Collector;
    steeringSpin = steering.userData.spin as THREE.Group;
    sc.build(materials.byBucket, steeringSpin, CAST_BUCKETS);
    interiorGroup.add(steering);
  }
  chassis.add(interiorGroup);

  const wheels: WheelRig[] = [];
  // Order matches the sim suspension corners: front left, front right,
  // rear left, rear right in sim terms, here z negative then positive.
  for (const [front, side] of [[true, -1], [true, 1], [false, -1], [false, 1]] as const) {
    const wheel = buildWheel(ctx, materials.byBucket, front, side);
    wheels.push(wheel);
    bodyRoot.add(wheel.steer);
  }

  // Exhaust flame cones merged into one mesh per layer, origin at the tip
  // plane so scaling stretches the flame backward from the exhausts.
  const flameGroup = new THREE.Group();
  flameGroup.position.x = dims.tailX - 0.085;
  flameGroup.visible = false;
  const flameOuter = new THREE.MeshBasicMaterial({
    color: 0xff7a26, transparent: true, opacity: 0.55,
    blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide
  });
  const flameInner = new THREE.MeshBasicMaterial({
    color: 0xffe6a8, transparent: true, opacity: 0.85,
    blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide
  });
  materials.all.push(flameOuter, flameInner);
  const flameCollector = new Collector();
  for (const tip of exhaustLayout(dims, profile)) {
    const outer = new THREE.ConeGeometry(tip.r * 0.82, 0.36, 14, 1, true);
    outer.applyMatrix4(new THREE.Matrix4().makeRotationZ(Math.PI / 2));
    outer.translate(-0.18, tip.y, tip.z);
    flameCollector.add("outer", outer);
    const inner = new THREE.ConeGeometry(tip.r * 0.48, 0.23, 12, 1, true);
    inner.applyMatrix4(new THREE.Matrix4().makeRotationZ(Math.PI / 2));
    inner.translate(-0.115, tip.y, tip.z);
    flameCollector.add("inner", inner);
  }
  const flameMeshes = flameCollector.build(
    { outer: flameOuter, inner: flameInner }, flameGroup, new Set());
  for (const mesh of flameMeshes.values()) mesh.renderOrder = 7;
  chassis.add(flameGroup);

  return {
    bodyRoot, chassis, cabinGroup, interiorGroup, glassMesh, glowMesh, headlinerMesh, wheels,
    steeringSpin, flameGroup, flameOuter, flameInner, materials, dims, profile
  };
}

function disposeBuilt(built: BuiltCar): void {
  built.bodyRoot.traverse((object) => {
    const mesh = object as THREE.Mesh;
    if (mesh.geometry) mesh.geometry.dispose();
  });
  for (const material of built.materials.all) material.dispose();
}

// ---------------------------------------------------------------------------
// CarView public API
// ---------------------------------------------------------------------------

export class CarView {
  readonly group = new THREE.Group();
  readonly blobShadow: THREE.Mesh;
  private built: BuiltCar;
  private spec: CarSpec;
  private colorHex: number;
  private ghost: boolean;
  private viewMode: CarViewMode = "exterior";
  private roll = 0;
  private pitch = 0;
  private heave = 0;
  private steeringVisual = 0;
  private flameIntensity = 0;
  private flameBlue = false;
  private time = 0;
  private blobMaterial: THREE.MeshBasicMaterial;
  private blobTexture: THREE.Texture | null = null;

  constructor(
    specOrId?: CarSpec | CarId | string | boolean,
    colorHex?: number | boolean,
    ghost = false
  ) {
    // Boolean first argument keeps the old new CarView(true) ghost call
    // working while the new contract passes spec, color and ghost.
    if (typeof specOrId === "boolean") {
      ghost = specOrId;
      specOrId = undefined;
    }
    if (typeof colorHex === "boolean") {
      ghost = colorHex;
      colorHex = undefined;
    }
    this.ghost = ghost;
    this.spec = resolveSpec(specOrId);
    this.colorHex = typeof colorHex === "number" ? colorHex : specColor(this.spec);
    this.blobMaterial = new THREE.MeshBasicMaterial({
      transparent: true, opacity: ghost ? 0.5 : 1, depthWrite: false
    });
    this.blobShadow = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), this.blobMaterial);
    this.blobShadow.rotation.x = -Math.PI / 2;
    this.blobShadow.renderOrder = 2;
    this.built = buildCar(this.spec, this.colorHex, this.ghost);
    this.group.add(this.built.bodyRoot);
    this.refreshBlob();
    this.applyViewMode();
  }

  setCar(specOrId: CarSpec | CarId | string, colorHex?: number): void {
    this.spec = resolveSpec(specOrId);
    this.colorHex = typeof colorHex === "number" ? colorHex : specColor(this.spec);
    const old = this.built;
    this.group.remove(old.bodyRoot);
    disposeBuilt(old);
    this.built = buildCar(this.spec, this.colorHex, this.ghost);
    this.group.add(this.built.bodyRoot);
    this.roll = 0;
    this.pitch = 0;
    this.heave = 0;
    this.flameIntensity = 0;
    this.refreshBlob();
    this.applyViewMode();
  }

  setColor(colorHex: number): void {
    this.colorHex = colorHex;
    if (this.ghost) {
      this.built.materials.ghost.color
        .set(colorHex)
        .lerp(new THREE.Color(0xbfe6f2), 0.72);
    } else {
      this.built.materials.paint.color.set(colorHex);
    }
  }

  setViewMode(mode: CarViewMode): void {
    this.viewMode = mode;
    this.applyViewMode();
  }

  private refreshBlob(): void {
    const { dims } = this.built;
    this.blobShadow.geometry.dispose();
    const blobGeo = new THREE.CircleGeometry(0.5, 40);
    blobGeo.scale(dims.L + 0.7, dims.W + 0.55, 1);
    this.blobShadow.geometry = blobGeo;
    if (this.blobTexture) this.blobTexture.dispose();
    this.blobTexture = blobTexture(this.spec);
    this.blobMaterial.map = this.blobTexture;
    this.blobMaterial.color.set(this.blobTexture ? 0xffffff : 0x071015);
    this.blobMaterial.opacity = this.blobTexture ? (this.ghost ? 0.5 : 1) : (this.ghost ? 0.14 : 0.30);
    this.blobMaterial.needsUpdate = true;
  }

  private applyViewMode(): void {
    const built = this.built;
    built.bodyRoot.visible = this.viewMode !== "bumper";
    // Hood view drops the greenhouse and cabin so only the nose and front
    // fenders frame the shot. Cockpit keeps the dash and wheel but removes
    // the tinted glass. Bumper hides the whole car.
    built.cabinGroup.visible = this.viewMode === "exterior";
    if (built.headlinerMesh) built.headlinerMesh.visible = this.viewMode === "exterior";
    built.interiorGroup.visible = this.viewMode === "exterior" || this.viewMode === "cockpit";
    if (built.glassMesh) built.glassMesh.visible = this.viewMode !== "cockpit";
    if (built.glowMesh) built.glowMesh.visible = this.viewMode === "exterior";
    this.blobShadow.visible = this.viewMode !== "bumper";
  }

  update(state: CarState, brake: number, visible = true, dt?: number): void {
    const step = dt === undefined ? 1 / 60 : clamp(dt, 0, 0.05);
    this.time += step;
    this.group.visible = visible;
    this.blobShadow.visible = visible && this.viewMode !== "bumper";
    if (!visible) return;

    const built = this.built;
    const dims = built.dims;
    this.group.position.set(state.x, state.y + 0.02, state.z);
    this.group.rotation.set(0, -state.yaw, 0);

    const suspension = state.suspension ?? [0, 0, 0, 0];
    const speed = Math.hypot(state.forwardSpeed, state.sideSpeed);
    const heaveTarget = (suspension[0] + suspension[1] + suspension[2] + suspension[3]) / 4 * 0.45;
    const rollTarget = clamp(
      state.sideSpeed * 0.016 + state.yawRate * speed * 0.0022
        - ((suspension[1] + suspension[3]) - (suspension[0] + suspension[2])) * 0.16,
      -0.09, 0.09);
    const pitchTarget = clamp(
      state.loadTransfer * 0.50
        + ((suspension[0] + suspension[1]) - (suspension[2] + suspension[3])) / 2 * 0.30
        - clamp(brake, 0, 1) * clamp(speed / 30, 0, 1) * 0.014,
      -0.06, 0.06);
    const blend = 1 - Math.exp(-step * 9);
    this.heave += (heaveTarget - this.heave) * blend;
    this.roll += (rollTarget - this.roll) * blend;
    this.pitch += (pitchTarget - this.pitch) * blend;
    const idleShake = Math.sin(this.time * 43) * 0.0012
      * clamp((state.rpm ?? 1000) / 6500, 0, 1) * (speed < 2 ? 1 : 0.35);
    built.chassis.position.y = this.heave + idleShake;
    built.chassis.rotation.x = this.roll;
    built.chassis.rotation.z = this.pitch;

    built.wheels.forEach((wheel, index) => {
      wheel.steer.position.y = dims.wheelR + clamp((suspension[index] ?? 0) * 0.68, -0.075, 0.09);
      if (wheel.front) {
        const ackermann = 1 - wheel.side * Math.sign(state.steerAngle) * 0.10;
        wheel.steer.rotation.y = -state.steerAngle * ackermann;
      } else {
        wheel.steer.rotation.y = wheel.side * 0.003;
      }
      const baseCamber = wheel.front ? 0.026 : 0.038;
      wheel.steer.rotation.x = -wheel.side * baseCamber + this.roll * 0.30;
      wheel.spin.rotation.z = -state.wheelSpin;
    });

    if (built.steeringSpin) {
      const target = state.steerAngle * 2.45;
      this.steeringVisual += (target - this.steeringVisual) * (1 - Math.exp(-step * 18));
      built.steeringSpin.rotation.x = this.steeringVisual;
    }

    if (!this.ghost) {
      built.materials.tail.emissiveIntensity = 0.60 + clamp(brake, 0, 1) * 3.1;
      built.materials.reverse.emissiveIntensity = state.forwardSpeed < -0.35 ? 2.4 : 0.06;
      built.materials.drl.emissiveIntensity = 1.9;
      built.materials.head.emissiveIntensity = 2.1;
    }

    // Exhaust flame: pops from the sim if present, blue flame on nitro.
    const popRaw = (state as unknown as { exhaustPop?: unknown }).exhaustPop;
    const popIntensity = typeof popRaw === "number"
      ? clamp(popRaw, 0, 1) : popRaw ? 1 : 0;
    if (popIntensity > this.flameIntensity) this.flameIntensity = popIntensity;
    else this.flameIntensity *= Math.exp(-step * 13);
    const nitroFlame = state.nitroActive ? 0.62 * (0.88 + 0.12 * Math.sin(this.time * 71)) : 0;
    const shown = Math.max(this.flameIntensity, nitroFlame);
    const blue = nitroFlame > this.flameIntensity;
    if (blue !== this.flameBlue) {
      this.flameBlue = blue;
      built.flameOuter.color.set(blue ? 0x2f7bff : 0xff7a26);
      built.flameInner.color.set(blue ? 0xbfe6ff : 0xffe6a8);
    }
    built.flameGroup.visible = shown > 0.03 && this.viewMode !== "bumper";
    if (built.flameGroup.visible) {
      const flicker = 0.90 + 0.18 * Math.sin(this.time * 89) + 0.08 * Math.sin(this.time * 137);
      built.flameGroup.scale.set(
        0.35 + shown * 1.20 * flicker,
        0.72 + shown * 0.48,
        0.72 + shown * 0.48);
    }

    this.blobShadow.position.set(state.x, state.y + 0.035, state.z);
    // Plane length axis must line up with the car forward vector
    // (cos yaw, sin yaw) in world XZ, which needs the negative sign here.
    this.blobShadow.rotation.set(-Math.PI / 2, 0, -state.yaw);
    const blobScale = 1 + clamp(-this.heave, -0.04, 0.07);
    this.blobShadow.scale.set(blobScale, blobScale, 1);
  }
}

// ---------------------------------------------------------------------------
// Effects: pooled soft particles for smoke, dust, nitro and exhaust pops,
// plus instanced skid marks. All emission positions follow the car spec.
// ---------------------------------------------------------------------------

interface ParticleSpawn {
  x: number; y: number; z: number;
  vx: number; vy: number; vz: number;
  life: number; size: number; growth: number; alpha: number;
  r: number; g: number; b: number;
  drag: number; buoy: number; gravity: number;
}

class ParticlePool {
  readonly points: THREE.Points;
  private capacity: number;
  private cursor = 0;
  private positions: Float32Array;
  private colors: Float32Array;
  private sizes: Float32Array;
  private velocities: Float32Array;
  private life: Float32Array;
  private maxLife: Float32Array;
  private growth: Float32Array;
  private alpha: Float32Array;
  private drag: Float32Array;
  private buoy: Float32Array;
  private gravity: Float32Array;

  constructor(capacity: number, blending: THREE.Blending) {
    this.capacity = capacity;
    this.positions = new Float32Array(capacity * 3);
    this.colors = new Float32Array(capacity * 4);
    this.sizes = new Float32Array(capacity);
    this.velocities = new Float32Array(capacity * 3);
    this.life = new Float32Array(capacity);
    this.maxLife = new Float32Array(capacity).fill(1);
    this.growth = new Float32Array(capacity);
    this.alpha = new Float32Array(capacity);
    this.drag = new Float32Array(capacity);
    this.buoy = new Float32Array(capacity);
    this.gravity = new Float32Array(capacity);
    for (let i = 0; i < capacity; i++) this.positions[i * 3 + 1] = -100;
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(this.positions, 3).setUsage(THREE.DynamicDrawUsage));
    geometry.setAttribute("aColor", new THREE.BufferAttribute(this.colors, 4).setUsage(THREE.DynamicDrawUsage));
    geometry.setAttribute("aSize", new THREE.BufferAttribute(this.sizes, 1).setUsage(THREE.DynamicDrawUsage));
    const material = new THREE.ShaderMaterial({
      uniforms: { uScale: { value: 640 } },
      transparent: true,
      depthWrite: false,
      blending,
      vertexShader: [
        "attribute vec4 aColor;",
        "attribute float aSize;",
        "uniform float uScale;",
        "varying vec4 vColor;",
        "void main() {",
        "  vColor = aColor;",
        "  vec4 mv = modelViewMatrix * vec4(position, 1.0);",
        "  gl_PointSize = clamp(aSize * uScale / max(1.0, -mv.z), 1.0, 220.0);",
        "  gl_Position = projectionMatrix * mv;",
        "}"
      ].join("\n"),
      fragmentShader: [
        "varying vec4 vColor;",
        "void main() {",
        "  float d = length(gl_PointCoord - vec2(0.5));",
        "  float falloff = smoothstep(0.5, 0.08, d);",
        "  float a = vColor.a * falloff;",
        "  if (a < 0.004) discard;",
        "  gl_FragColor = vec4(vColor.rgb, a);",
        "}"
      ].join("\n")
    });
    this.points = new THREE.Points(geometry, material);
    this.points.frustumCulled = false;
    this.points.renderOrder = 8;
  }

  spawn(spawn: ParticleSpawn): void {
    const i = this.cursor;
    this.cursor = (this.cursor + 1) % this.capacity;
    this.positions[i * 3] = spawn.x;
    this.positions[i * 3 + 1] = spawn.y;
    this.positions[i * 3 + 2] = spawn.z;
    this.velocities[i * 3] = spawn.vx;
    this.velocities[i * 3 + 1] = spawn.vy;
    this.velocities[i * 3 + 2] = spawn.vz;
    this.colors[i * 4] = spawn.r;
    this.colors[i * 4 + 1] = spawn.g;
    this.colors[i * 4 + 2] = spawn.b;
    this.colors[i * 4 + 3] = 0;
    this.sizes[i] = spawn.size;
    this.growth[i] = spawn.growth;
    this.alpha[i] = spawn.alpha;
    this.drag[i] = spawn.drag;
    this.buoy[i] = spawn.buoy;
    this.gravity[i] = spawn.gravity;
    this.life[i] = spawn.life;
    this.maxLife[i] = spawn.life;
  }

  update(dt: number): void {
    for (let i = 0; i < this.capacity; i++) {
      if (this.life[i] <= 0) continue;
      this.life[i] -= dt;
      if (this.life[i] <= 0) {
        this.positions[i * 3 + 1] = -100;
        this.colors[i * 4 + 3] = 0;
        continue;
      }
      const dragFactor = Math.exp(-dt * this.drag[i]);
      this.velocities[i * 3] *= dragFactor;
      this.velocities[i * 3 + 2] *= dragFactor;
      this.velocities[i * 3 + 1] = this.velocities[i * 3 + 1] * dragFactor
        + (this.buoy[i] - this.gravity[i]) * dt;
      this.positions[i * 3] += this.velocities[i * 3] * dt;
      this.positions[i * 3 + 1] += this.velocities[i * 3 + 1] * dt;
      this.positions[i * 3 + 2] += this.velocities[i * 3 + 2] * dt;
      this.sizes[i] = Math.max(0.01, this.sizes[i] + this.growth[i] * dt);
      const age = this.maxLife[i] - this.life[i];
      const fadeIn = clamp(age / Math.max(0.02, this.maxLife[i] * 0.12), 0, 1);
      const fadeOut = clamp(this.life[i] / Math.max(0.02, this.maxLife[i] * 0.45), 0, 1);
      this.colors[i * 4 + 3] = this.alpha[i] * fadeIn * fadeOut;
    }
    const geometry = this.points.geometry;
    (geometry.attributes.position as THREE.BufferAttribute).needsUpdate = true;
    (geometry.attributes.aColor as THREE.BufferAttribute).needsUpdate = true;
    (geometry.attributes.aSize as THREE.BufferAttribute).needsUpdate = true;
  }
}

export class Effects {
  readonly group = new THREE.Group();
  private smoke = new ParticlePool(750, THREE.NormalBlending);
  private sparks = new ParticlePool(320, THREE.AdditiveBlending);
  private skidMesh: THREE.InstancedMesh;
  private skidCapacity = 420;
  private skidCursor = 0;
  private skidAge = new Float32Array(this.skidCapacity).fill(99);
  private skidData = new Float32Array(this.skidCapacity * 5);
  private skidTimer = 0;
  private dummy = new THREE.Object3D();
  private particleScale = 1;
  private smokeAcc = 0;
  private dustAcc = 0;
  private nitroAcc = 0;
  private popCooldown = 0;
  private spawnSide = 1;
  private specId = "";
  private dims: Dims;
  private profile: Profile;

  constructor() {
    const spec = resolveSpec(undefined);
    this.specId = String(spec.id);
    this.profile = profileFor(this.specId);
    this.dims = computeDims(spec, this.profile);
    this.group.add(this.smoke.points, this.sparks.points);
    this.skidMesh = new THREE.InstancedMesh(
      new THREE.PlaneGeometry(1, 1),
      new THREE.MeshBasicMaterial({
        color: 0x101214, transparent: true, opacity: 0.40,
        depthWrite: false, polygonOffset: true, polygonOffsetFactor: -2
      }),
      this.skidCapacity
    );
    this.skidMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.skidMesh.frustumCulled = false;
    this.skidMesh.renderOrder = 3;
    for (let i = 0; i < this.skidCapacity; i++) {
      this.dummy.position.set(0, -100, 0);
      this.dummy.scale.setScalar(0.001);
      this.dummy.rotation.set(0, 0, 0);
      this.dummy.updateMatrix();
      this.skidMesh.setMatrixAt(i, this.dummy.matrix);
    }
    this.group.add(this.skidMesh);
  }

  setParticleScale(scale: number): void {
    this.particleScale = clamp(scale, 0.2, 2);
  }

  private refreshSpec(specOrId?: CarSpec | CarId | string): void {
    if (specOrId === undefined) return;
    const id = typeof specOrId === "string" ? specOrId : String(specOrId.id);
    if (id === this.specId) return;
    const spec = resolveSpec(specOrId);
    this.specId = String(spec.id);
    this.profile = profileFor(this.specId);
    this.dims = computeDims(spec, this.profile);
  }

  update(
    dt: number,
    state: CarState,
    handbrake: boolean,
    specOrId?: CarSpec | CarId | string
  ): void {
    const step = clamp(dt, 0, 0.05);
    if (step <= 0) return;
    this.refreshSpec(specOrId);
    const d = this.dims;
    const speed = Math.hypot(state.forwardSpeed, state.sideSpeed);
    const fx = Math.cos(state.yaw);
    const fz = Math.sin(state.yaw);
    const rx = -fz;
    const rz = fx;
    const world = (lx: number, lz: number): [number, number] => [
      state.x + fx * lx + rx * lz,
      state.z + fz * lx + rz * lz
    ];
    const loose = state.surface === "gravel" || state.surface === "dirt" || state.surface === "grass";
    const sizeScale = 0.85 + this.particleScale * 0.18;

    // Tire smoke from slip, handbrake and burnouts.
    let smokeRate = 0;
    if (speed > 6 && state.skid > 0.18) smokeRate = state.skid * 95;
    if (handbrake && speed > 4) smokeRate = Math.max(smokeRate, 75);
    if (handbrake && speed <= 6 && Math.abs(state.forwardSpeed) > 1) smokeRate = Math.max(smokeRate, 50);
    this.smokeAcc += smokeRate * step * this.particleScale;
    while (this.smokeAcc >= 1) {
      this.smokeAcc -= 1;
      this.spawnSide = -this.spawnSide;
      const front = state.skid > 0.55 && Math.random() < 0.30;
      const [x, z] = world(front ? d.frontX : d.rearX,
        this.spawnSide * d.track / 2 + (Math.random() - 0.5) * 0.16);
      const shade = 0.78 + Math.random() * 0.14;
      this.smoke.spawn({
        x, y: state.y + 0.16, z,
        vx: -state.vx * 0.14 + rx * this.spawnSide * (0.4 + Math.random() * 0.7),
        vy: 0.7 + Math.random() * 0.9,
        vz: -state.vz * 0.14 + rz * this.spawnSide * (0.4 + Math.random() * 0.7),
        life: 0.8 + Math.random() * 0.8,
        size: (0.34 + Math.random() * 0.26) * sizeScale,
        growth: 1.55, alpha: 0.30,
        r: shade, g: shade * 0.99, b: shade * 0.97,
        drag: 1.7, buoy: 0.9, gravity: 0
      });
    }

    // Dust kicked up on loose surfaces, tinted by the surface kind.
    let dustRate = 0;
    if (loose && speed > 7) dustRate = Math.min(85, speed * 2.4);
    this.dustAcc += dustRate * step * this.particleScale;
    const dustColor = state.surface === "grass" ? [0.52, 0.60, 0.38]
      : state.surface === "dirt" ? [0.58, 0.44, 0.30]
      : [0.70, 0.62, 0.48];
    while (this.dustAcc >= 1) {
      this.dustAcc -= 1;
      this.spawnSide = -this.spawnSide;
      const front = Math.random() < 0.35;
      const [x, z] = world(front ? d.frontX : d.rearX,
        this.spawnSide * d.track / 2 + (Math.random() - 0.5) * 0.2);
      const vary = 0.9 + Math.random() * 0.2;
      this.smoke.spawn({
        x, y: state.y + 0.20, z,
        vx: -state.vx * 0.20 + (Math.random() - 0.5) * 0.8,
        vy: 0.55 + Math.random() * 0.8,
        vz: -state.vz * 0.20 + (Math.random() - 0.5) * 0.8,
        life: 1.0 + Math.random() * 0.9,
        size: (0.48 + Math.random() * 0.3) * sizeScale,
        growth: 2.1, alpha: 0.34,
        r: dustColor[0] * vary, g: dustColor[1] * vary, b: dustColor[2] * vary,
        drag: 1.5, buoy: 0.55, gravity: 0
      });
    }

    // Nitro flame particles streaming from the exhaust tips.
    if (state.nitroActive) {
      this.nitroAcc += 115 * step * this.particleScale;
      const tips = exhaustLayout(d, this.profile);
      while (this.nitroAcc >= 1) {
        this.nitroAcc -= 1;
        const tip = tips[Math.floor(Math.random() * tips.length)];
        const [x, z] = world(d.tailX - 0.12, tip.z);
        const white = Math.random() < 0.35;
        this.sparks.spawn({
          x, y: state.y + tip.y, z,
          vx: -fx * (11 + Math.random() * 5) + state.vx * 0.35,
          vy: (Math.random() - 0.5) * 0.7,
          vz: -fz * (11 + Math.random() * 5) + state.vz * 0.35,
          life: 0.18 + Math.random() * 0.12,
          size: (0.17 + Math.random() * 0.10) * sizeScale,
          growth: -0.55, alpha: 0.80,
          r: white ? 0.85 : 0.25, g: white ? 0.95 : 0.55, b: 1,
          drag: 0.4, buoy: 0, gravity: 0
        });
      }
    }

    // Exhaust pop burst with sparks and a dark puff.
    this.popCooldown -= step;
    const popRaw = (state as unknown as { exhaustPop?: unknown }).exhaustPop;
    const popping = typeof popRaw === "number" ? popRaw > 0.25 : Boolean(popRaw);
    if (popping && this.popCooldown <= 0) {
      this.popCooldown = 0.14;
      for (const tip of exhaustLayout(d, this.profile)) {
        const [x, z] = world(d.tailX - 0.12, tip.z);
        for (let i = 0; i < 7; i++) {
          const back = 5 + Math.random() * 6;
          const yellow = Math.random() < 0.5;
          this.sparks.spawn({
            x, y: state.y + tip.y, z,
            vx: -fx * back + rx * (Math.random() - 0.5) * 2.2 + state.vx * 0.3,
            vy: (Math.random() - 0.3) * 1.8,
            vz: -fz * back + rz * (Math.random() - 0.5) * 2.2 + state.vz * 0.3,
            life: 0.16 + Math.random() * 0.20,
            size: 0.08 + Math.random() * 0.08,
            growth: -0.20, alpha: 0.92,
            r: 1, g: yellow ? 0.82 : 0.45, b: yellow ? 0.35 : 0.12,
            drag: 0.8, buoy: 0, gravity: 3.2
          });
        }
        this.smoke.spawn({
          x, y: state.y + tip.y, z,
          vx: -fx * 2.4 + state.vx * 0.3, vy: 0.35, vz: -fz * 2.4 + state.vz * 0.3,
          life: 0.55, size: 0.20 * sizeScale, growth: 0.9, alpha: 0.30,
          r: 0.32, g: 0.31, b: 0.30, drag: 1.6, buoy: 0.7, gravity: 0
        });
      }
    }

    this.smoke.update(step);
    this.sparks.update(step);
    this.updateSkids(step, state, handbrake, speed, world);
  }

  private updateSkids(
    dt: number,
    state: CarState,
    handbrake: boolean,
    speed: number,
    world: (lx: number, lz: number) => [number, number]
  ): void {
    const d = this.dims;
    this.skidTimer -= dt;
    if ((state.skid > 0.28 || handbrake) && speed > 6.5 && this.skidTimer <= 0) {
      this.skidTimer = 0.038;
      const travelAngle = Math.atan2(state.vz, state.vx);
      const length = clamp(speed * 0.055, 0.55, 1.7);
      const marks: Array<{ lx: number; width: number }> = [
        { lx: d.rearX, width: d.tireWidthRear * 0.92 }
      ];
      if (state.skid > 0.55) marks.push({ lx: d.frontX, width: d.tireWidthFront * 0.90 });
      for (const mark of marks) {
        for (const side of [-1, 1]) {
          const [x, z] = world(mark.lx, side * d.track / 2);
          const i = this.skidCursor;
          this.skidCursor = (this.skidCursor + 1) % this.skidCapacity;
          this.skidAge[i] = 0;
          this.skidData.set([x, state.y + 0.045, z, travelAngle, length], i * 5);
          this.dummy.position.set(x, state.y + 0.045, z);
          this.dummy.rotation.set(-Math.PI / 2, 0, -travelAngle);
          this.dummy.scale.set(length, mark.width, 1);
          this.dummy.updateMatrix();
          this.skidMesh.setMatrixAt(i, this.dummy.matrix);
        }
      }
      this.skidMesh.instanceMatrix.needsUpdate = true;
    }
    let changed = false;
    for (let i = 0; i < this.skidCapacity; i++) {
      if (this.skidAge[i] > 15) continue;
      this.skidAge[i] += dt;
      if (this.skidAge[i] > 12) {
        const fade = clamp(1 - (this.skidAge[i] - 12) / 3, 0.001, 1);
        const base = i * 5;
        this.dummy.position.set(
          this.skidData[base], this.skidData[base + 1], this.skidData[base + 2]);
        this.dummy.rotation.set(-Math.PI / 2, 0, -this.skidData[base + 3]);
        this.dummy.scale.set(this.skidData[base + 4], 0.30 * fade, 1);
        this.dummy.updateMatrix();
        this.skidMesh.setMatrixAt(i, this.dummy.matrix);
        changed = true;
      }
    }
    if (changed) this.skidMesh.instanceMatrix.needsUpdate = true;
  }
}
