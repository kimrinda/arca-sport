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
// The Kaze GT is the fidelity slice hero car. It keeps the shared system
// but adds a sculpted body ring (fender flare, haunch and door scallop as
// a function of position along the car), layered fascia and lamp depth, a
// swan neck wing with a second element, tread block wheels with drilled
// disc detail, a calmer cockpit and vertex colored trim buckets that merge
// many small material groups into a few draws. The other three cars keep
// their previous construction and budgets.
//
// Round two rear identity rule: the dark inset fascia, quad ring lamps,
// plate recess, valance, diffuser, large quad exhausts, thick wing with
// big endplates, arch AO trim, side skirt and glass seals are core Kaze
// geometry at every tier including Low and ghost, with segment counts
// scaled by tier. High only adds micro detail on top. A rear that only
// exists at High reads as a washed toy in the Low garage and chase views,
// which is exactly the failure this structure prevents.
//
// Detail levels: 0 is High, 1 is Medium, 2 is Low. setDetailLevel rebuilds
// the car at the requested tier, so triangle and draw counts really drop:
// fewer loft sections, coarser primitive segments, hero extras removed at
// Medium, and a minimal interior plus no glow at Low. Ghost cars always
// build at the Low tier with no interior, whatever level was requested.
//
// Local space: forward is +X, up is +Y, right side is +Z. The group is
// rotated with rotation.y = -yaw, matching the sim heading convention.

import * as THREE from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import type { CarState } from "../sim/car.js";
import { getCarSpec, type CarId, type CarSpec } from "../sim/cars.js";
import { cloneAuthoredModel, loadAuthoredModel } from "./authoredAssets.js";
import {
  ENV_SUN_DIRECTION,
  loadCompressedTextureInto
} from "./textures.js";

const BLOB_BASE_QUATERNION = new THREE.Quaternion().setFromEuler(
  new THREE.Euler(-Math.PI / 2, 0, 0));

export type CarViewMode = "exterior" | "hood" | "cockpit" | "bumper";

/** Detail tier: -1 Ultra, 0 High, 1 Medium, 2 Low. */
export type CarDetailLevel = -1 | 0 | 1 | 2;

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
    belt: 0.95, noseTop: 0.67, hoodTop: 0.80, cowlTop: 0.87, deckTop: 0.99,
    tailTop: 0.96, roofTop: 1.36, cabinFront: 0.12, cabinRear: -0.278,
    roofFront: -0.004, roofRear: -0.152, cabinHalf: 0.72, haunch: 0.055,
    fenderPeak: 0.030, archLip: 0.024, archGap: 0.028, shoulderDrop: 0.18,
    hoodCrown: 0.028, deckCrown: 0.018, grille: "slatsV", grilleW: 0.40,
    grilleH: 0.22, grilleY: 0.47, head: "twin", tail: "pods", wing: "gt",
    exhaust: "dual", wheel: "twin5", rimColor: 0x2b3036, accent: 0x1d4f9c,
    caliper: 0x1d4f9c, roof: "carbon", hoodVent: "twinLouver",
    sideVent: "frontVent", splitter: 0.78, diffuserFins: 7, creaseY: 0.78,
    mirror: "sport", seatColor: 0x1c1e24, canards: 0, rearBench: true
  },
  // German RWD performance coupe: clean surfacing, long hood, short deck,
  // slim lights, subtle ducktail, thin split spoke wheels, cognac cabin.
  "mistral-w16": {
    belt: 0.89, noseTop: 0.66, hoodTop: 0.78, cowlTop: 0.87, deckTop: 0.91,
    tailTop: 0.87, roofTop: 1.31, cabinFront: 0.17, cabinRear: -0.31,
    roofFront: 0.03, roofRear: -0.19, cabinHalf: 0.80, haunch: 0.030,
    fenderPeak: 0.020, archLip: 0.020, archGap: 0.030, shoulderDrop: 0.17,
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
    belt: 0.83, noseTop: 0.58, hoodTop: 0.70, cowlTop: 0.81, deckTop: 0.87,
    tailTop: 0.83, roofTop: 1.22, cabinFront: 0.10, cabinRear: -0.34,
    roofFront: -0.03, roofRear: -0.22, cabinHalf: 0.77, haunch: 0.040,
    fenderPeak: 0.055, archLip: 0.022, archGap: 0.032, shoulderDrop: 0.15,
    hoodCrown: -0.012, deckCrown: 0.02, grille: "diamond", grilleW: 0.40,
    grilleH: 0.18, grilleY: 0.40, head: "swept", tail: "bar",
    wing: "ducktailTall", exhaust: "dual", wheel: "twist5",
    rimColor: 0x3c4147, accent: 0xe58bb1, caliper: 0xd94f70, roof: "black",
    hoodVent: "centerVent", sideVent: "sculpt", splitter: 0.90,
    diffuserFins: 4, creaseY: 0.66, mirror: "teardrop", seatColor: 0x26202a,
    canards: 0, rearBench: true
  },
  // Italian mid engine V10: low wide wedge, cab forward, huge side intake,
  // vented engine deck with visible plenums, center exhaust, active blade.
  "toro-v12": {
    belt: 0.85, noseTop: 0.56, hoodTop: 0.64, cowlTop: 0.77, deckTop: 0.89,
    tailTop: 0.85, roofTop: 1.16, cabinFront: 0.23, cabinRear: -0.09,
    roofFront: 0.10, roofRear: -0.06, cabinHalf: 0.78, haunch: 0.070,
    fenderPeak: 0.040, archLip: 0.026, archGap: 0.036, shoulderDrop: 0.19,
    hoodCrown: -0.008, deckCrown: 0.035, grille: "slatsH", grilleW: 0.62,
    grilleH: 0.20, grilleY: 0.38, head: "angular", tail: "hex",
    wing: "active", exhaust: "center", wheel: "star5", rimColor: 0x17181c,
    accent: 0xf5c518, caliper: 0xf0b90b, roof: "carbon",
    hoodVent: "nostrils", sideVent: "scoop", splitter: 1.30,
    diffuserFins: 6, creaseY: 0.70, mirror: "blade", seatColor: 0x20181a,
    canards: 0, rearBench: false
  }
};

function profileFor(id: string): Profile {
  const key = id.toLowerCase();
  if (PROFILES[key]) return PROFILES[key];
  if (key.includes("mistral")) return PROFILES["mistral-w16"];
  if (key.includes("sakura")) return PROFILES["sakura-rz"];
  if (key.includes("toro")) return PROFILES["toro-v12"];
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
  applyCarTextureSampling(texture);
  if (srgb) texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}

// Same staging diagnostics as the world loader: nomip=1 / aniso=N keep
// software screenshot runs affordable. Unset in normal play.
function applyCarTextureSampling(texture: THREE.Texture): void {
  const params = typeof location !== "undefined"
    ? new URLSearchParams(location.search) : null;
  const noMip = params?.get("nomip") === "1";
  const override = Number(params?.get("aniso"));
  texture.generateMipmaps = !noMip;
  texture.minFilter = noMip ? THREE.LinearFilter : THREE.LinearMipmapLinearFilter;
  texture.magFilter = THREE.LinearFilter;
  texture.anisotropy = Number.isFinite(override) && override > 0 ? override : 8;
}

// Soft sky gradient with a sun blob and dark ground band. Assigned as a
// material env map so clearcoat paint, glass and chrome pick up believable
// reflections even though the scene itself has no environment map.
function envTexture(hero = false): THREE.Texture | null {
  return canvasTexture(hero ? "env-hero" : "env", () => {
    const W = hero ? 1024 : 512;
    const H = hero ? 512 : 256;
    const made = makeCanvas(W, H);
    if (!made) return null;
    const [canvas, ctx] = made;
    const sky = ctx.createLinearGradient(0, 0, 0, H);
    if (hero) {
      // Designed flank environment, v2. A near vertical door panel
      // reflects directions close to horizontal, slightly downward
      // for the shoulder roll and slightly upward for the lower
      // crest, so the register read lives in the band around the
      // horizon line (canvas y 0.50), not in the zenith. The v1
      // gradient put a broad warm wash under the horizon and the
      // whole door reflected one maroon field in garage light.
      // Now the horizon itself is a bright pale strip, a dark tree
      // and building band sits just below it, and a warm road
      // bounce returns under that. Shoulder, valley and crest
      // normals sweep across bright, dark and warm in order, which
      // is the three band read real paint gets from a street edge.
      // Zenith stays deep blue so roof and hood keep a cool streak
      // that separates from the warm flank band.
      sky.addColorStop(0, "#35679c");
      sky.addColorStop(0.26, "#7fb0d4");
      sky.addColorStop(0.42, "#c2d9e2");
      sky.addColorStop(0.485, "#f2e7c8");
      sky.addColorStop(0.505, "#e8d9b4");
      sky.addColorStop(0.535, "#5d6650");
      sky.addColorStop(0.60, "#39412f");
      sky.addColorStop(0.68, "#6f6248");
      sky.addColorStop(0.78, "#4a4636");
      sky.addColorStop(1, "#191c16");
    } else {
      sky.addColorStop(0, "#7fb2d9");
      sky.addColorStop(0.42, "#cfe4ee");
      sky.addColorStop(0.52, "#f4e8cf");
      sky.addColorStop(0.56, "#5d6650");
      sky.addColorStop(1, "#23281f");
    }
    ctx.fillStyle = sky;
    ctx.fillRect(0, 0, W, H);
    // Sun blob at the equirect UV of the world sun direction, the
    // same mapping textures.ts uses for the scene environment, so
    // the clearcoat sun streak, the directional light and the cast
    // shadow agree on azimuth. The old fixed 0.30 position put the
    // paint sun roughly opposite the real one in the garage frame.
    const [sx, sy, sz] = ENV_SUN_DIRECTION;
    const sunLen = Math.hypot(sx, sy, sz);
    const sunX = (Math.atan2(sz, sx) / (Math.PI * 2) + 0.5) * W;
    const sunY = (1 - (Math.asin(sy / sunLen) / Math.PI + 0.5)) * H;
    const sunR = H * (hero ? 0.30 : 0.27);
    for (const wrapX of [sunX - W, sunX, sunX + W]) {
      const sun = ctx.createRadialGradient(wrapX, sunY, 2, wrapX, sunY, sunR);
      sun.addColorStop(0, "rgba(255,252,238,1)");
      sun.addColorStop(hero ? 0.10 : 0.25, hero ? "rgba(255,240,198,0.72)" : "rgba(255,240,198,0.92)");
      sun.addColorStop(1, "rgba(255,236,190,0)");
      ctx.fillStyle = sun;
      ctx.fillRect(wrapX - sunR, 0, sunR * 2, H * 0.72);
    }
    if (hero) {
      // Bright cloud streaks give the roof and hood long reflections.
      // Drawn wrapped so the equirect seam never cuts a streak.
      ctx.fillStyle = "rgba(255,255,255,0.24)";
      for (let i = 0; i < 14; i++) {
        const y = H * (0.10 + (i % 5) * 0.055);
        const x = ((i * 173) % W);
        for (const wrapX of [x - W, x, x + W]) {
          ctx.beginPath();
          ctx.ellipse(wrapX, y, 90 + (i * 37) % 130, 7 + (i % 3) * 4, 0, 0, Math.PI * 2);
          ctx.fill();
        }
      }
      // Pale vertical light cards opposite the sun azimuth: a soft
      // bright opening in the tree band so the shade flank still
      // carries one designed reflection edge instead of flat dark.
      const cardX = ((sunX + W * 0.5) % W);
      for (const wrapX of [cardX - W, cardX, cardX + W]) {
        const card = ctx.createLinearGradient(wrapX - W * 0.09, 0, wrapX + W * 0.09, 0);
        card.addColorStop(0, "rgba(214,228,232,0)");
        card.addColorStop(0.5, "rgba(214,228,232,0.34)");
        card.addColorStop(1, "rgba(214,228,232,0)");
        ctx.fillStyle = card;
        ctx.fillRect(wrapX - W * 0.09, H * 0.40, W * 0.18, H * 0.20);
      }
    }
    ctx.fillStyle = hero ? "rgba(24,32,28,0.80)" : "rgba(40,48,44,0.55)";
    const blocks = hero ? 44 : 26;
    for (let i = 0; i < blocks; i++) {
      const w = (10 + ((i * 37) % 26)) * (W / 512);
      const h = (14 + ((i * 53) % 34)) * (H / 256);
      const bx = (i * 83 * (W / 512)) % W;
      // Tree and roofline band just under the horizon strip: this
      // is the dark register the door valley reflects.
      const baseY = hero ? H * 0.60 : H * 0.555;
      for (const wrapX of [bx - W, bx, bx + W]) {
        ctx.fillRect(wrapX, baseY - h, w, h);
      }
    }
    const texture = finishTexture(canvas, true);
    texture.mapping = THREE.EquirectangularReflectionMapping;
    return texture;
  });
}

function flakeNormalTexture(hero = false): THREE.Texture | null {
  return canvasTexture(hero ? "flake-hero" : "flake", () => {
    const size = hero ? 512 : 256;
    const made = makeCanvas(size, size);
    if (!made) return null;
    const [canvas, ctx] = made;
    ctx.fillStyle = "rgb(128,128,255)";
    ctx.fillRect(0, 0, size, size);
    let seed = 1234567;
    const rand = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
    if (hero) {
      // Low frequency orange peel under the flake: soft blotches that break
      // up long clearcoat reflections the way real paint does.
      for (let i = 0; i < 900; i++) {
        const r = 118 + Math.floor(rand() * 20);
        const g = 118 + Math.floor(rand() * 20);
        const radius = 6 + rand() * 16;
        const x = rand() * size;
        const y = rand() * size;
        const blob = ctx.createRadialGradient(x, y, 0, x, y, radius);
        blob.addColorStop(0, `rgba(${r},${g},255,0.55)`);
        blob.addColorStop(1, "rgba(128,128,255,0)");
        ctx.fillStyle = blob;
        ctx.beginPath();
        ctx.arc(x, y, radius, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    const flakes = hero ? 16000 : 5200;
    for (let i = 0; i < flakes; i++) {
      const r = 108 + Math.floor(rand() * 40);
      const g = 108 + Math.floor(rand() * 40);
      ctx.fillStyle = `rgb(${r},${g},255)`;
      ctx.fillRect(rand() * size, rand() * size, 1.4, 1.4);
    }
    return finishTexture(canvas, false, hero ? 16 : 10, hero ? 7 : 4);
  });
}

// Desktop CC0 photographic overrides for carbon and cabin leather. The
// canvas texture stays as the instant fallback; the photo swaps in when
// it arrives, same pattern as the world texture loader.
const desktopTextureLoads = new Set<string>();
function upgradeToDesktopTexture(
  texture: THREE.Texture | null, file: string, repeat: number, srgb = true
): void {
  if (!texture || typeof window === "undefined") return;
  const key = `${file}:${repeat}`;
  if (desktopTextureLoads.has(key)) return;
  desktopTextureLoads.add(key);
  const base = import.meta.env.BASE_URL.endsWith("/")
    ? import.meta.env.BASE_URL
    : `${import.meta.env.BASE_URL}/`;
  if (file.endsWith(".ktx2")) {
    void loadCompressedTextureInto(
      texture, `${base}assets/jp-v1/cabin/${file}`,
      { srgb, repeat: true, anisotropy: 8 }
    ).then((ok) => {
      if (ok) texture.repeat.set(repeat, repeat);
    });
    return;
  }
  new THREE.TextureLoader().load(`${base}assets/jp-v1/cabin/${file}`, (image) => {
    texture.dispose();
    texture.image = image.image as HTMLImageElement;
    texture.wrapS = THREE.RepeatWrapping;
    texture.wrapT = THREE.RepeatWrapping;
    texture.repeat.set(repeat, repeat);
    texture.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    applyCarTextureSampling(texture);
    texture.needsUpdate = true;
  }, undefined, () => undefined);
}

function plainDataTexture(key: string, fill: string): THREE.Texture | null {
  return canvasTexture(key, () => {
    const made = makeCanvas(64, 64);
    if (!made) return null;
    const [canvas, ctx] = made;
    ctx.fillStyle = fill;
    ctx.fillRect(0, 0, 64, 64);
    return finishTexture(canvas, false, 1, 1);
  });
}

function leatherTexture(kind: "black" | "suede"): THREE.Texture | null {
  return canvasTexture(`leather-${kind}`, () => {
    const made = makeCanvas(128, 128);
    if (!made) return null;
    const [canvas, ctx] = made;
    ctx.fillStyle = kind === "black" ? "#17181a" : "#8a7a68";
    ctx.fillRect(0, 0, 128, 128);
    return finishTexture(canvas, true, 3, 3);
  });
}

function carbonTexture(hero = false): THREE.Texture | null {
  return canvasTexture(hero ? "carbon-hero" : "carbon", () => {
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
        grad.addColorStop(0.5, hero ? "#272c32" : "#3a3f45");
        grad.addColorStop(1, "#0c0d0f");
        ctx.fillStyle = grad;
        ctx.fillRect(x * cell, y * cell, cell, cell);
      }
    }
    return finishTexture(canvas, true, hero ? 11 : 6, hero ? 11 : 6);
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
  const hero = String(spec.id).toLowerCase().includes("kaze");
  const body = ctx.createRadialGradient(128, 64, 10, 128, 64, 124);
  body.addColorStop(0, hero ? "rgba(3,6,8,0.80)" : "rgba(4,8,10,0.62)");
  body.addColorStop(0.55, hero ? "rgba(3,6,8,0.58)" : "rgba(4,8,10,0.42)");
  body.addColorStop(0.82, hero ? "rgba(3,6,8,0.30)" : "rgba(4,8,10,0.16)");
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
      patch.addColorStop(0, hero ? "rgba(1,3,4,0.78)" : "rgba(2,4,6,0.55)");
      patch.addColorStop(0.55, hero ? "rgba(1,3,4,0.42)" : "rgba(2,4,6,0.22)");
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
  if (hero) {
    // Sill shadow bands between the wheels and darker bumper ends, so the
    // body sits on the road instead of floating over a soft ellipse.
    ctx.fillStyle = "rgba(2,4,6,0.34)";
    for (const side of [-1, 1]) {
      const y = pz(side * spec.width * 0.47);
      ctx.beginPath();
      ctx.ellipse(128, y, 74, 7.5, 0, 0, Math.PI * 2);
      ctx.fill();
    }
    for (const endX of [px(spec.length / 2 - 0.12), px(-spec.length / 2 + 0.12)]) {
      const end = ctx.createRadialGradient(endX, 64, 2, endX, 64, 34);
      end.addColorStop(0, "rgba(2,4,6,0.36)");
      end.addColorStop(1, "rgba(2,4,6,0)");
      ctx.fillStyle = end;
      ctx.fillRect(endX - 36, 28, 72, 72);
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

// Primitive segment scale for the build in progress. Builds are synchronous,
// so one module level value is safe: High hero builds run slightly finer,
// Medium and Low builds run coarser and really do submit fewer triangles.
let segScale = 1;
function seg(count: number, min = 5): number {
  return Math.max(min, Math.round(count * segScale));
}

/** Bucket remap entry: merge a source bucket into a target bucket, tinted. */
interface BucketRemapEntry { bucket: string; color?: number }
type BucketRemap = Record<string, BucketRemapEntry>;

interface CollectedGeo { geo: THREE.BufferGeometry; color?: number }

class Collector {
  private buckets = new Map<string, CollectedGeo[]>();

  add(bucket: string, geometry: THREE.BufferGeometry, color?: number): void {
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
    const entry: CollectedGeo = color === undefined ? { geo } : { geo, color };
    const list = this.buckets.get(bucket);
    if (list) list.push(entry); else this.buckets.set(bucket, [entry]);
  }

  // Merge each bucket into one mesh. An optional remap folds several source
  // buckets into one vertex colored target bucket, which is how the hero
  // car keeps its draw count low while gaining detail. The returned map is
  // keyed by target bucket name and each mesh is named after its bucket.
  build(
    materials: Record<string, THREE.Material>,
    parent: THREE.Object3D,
    castShadow: ReadonlySet<string>,
    remap?: BucketRemap
  ): Map<string, THREE.Mesh> {
    const groups = new Map<string, { entries: CollectedGeo[]; cast: boolean }>();
    for (const [bucket, entries] of this.buckets) {
      const mapped = remap?.[bucket];
      const target = mapped?.bucket ?? bucket;
      let group = groups.get(target);
      if (!group) {
        group = { entries: [], cast: false };
        groups.set(target, group);
      }
      if (castShadow.has(bucket) || castShadow.has(target)) group.cast = true;
      for (const entry of entries) {
        group.entries.push(
          entry.color === undefined && mapped?.color !== undefined
            ? { geo: entry.geo, color: mapped.color }
            : entry);
      }
    }
    const meshes = new Map<string, THREE.Mesh>();
    for (const [bucket, group] of groups) {
      const material = materials[bucket];
      if (!material) continue;
      const geos = group.entries.map((entry) => entry.geo);
      const wantsColor = (material as THREE.MeshStandardMaterial).vertexColors === true;
      if (wantsColor) {
        const tint = new THREE.Color();
        for (const entry of group.entries) {
          tint.set(entry.color ?? 0xffffff);
          const count = entry.geo.attributes.position.count;
          const colors = new Float32Array(count * 3);
          for (let i = 0; i < count; i++) {
            colors[i * 3] = tint.r;
            colors[i * 3 + 1] = tint.g;
            colors[i * 3 + 2] = tint.b;
          }
          entry.geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
        }
      }
      const merged = geos.length === 1 ? geos[0] : mergeGeometries(geos, false);
      if (merged) {
        if (geos.length > 1) for (const geo of geos) geo.dispose();
        const mesh = new THREE.Mesh(merged, material);
        mesh.name = bucket;
        mesh.castShadow = group.cast;
        mesh.receiveShadow = false;
        parent.add(mesh);
        meshes.set(bucket, mesh);
      } else {
        for (const geo of geos) {
          const mesh = new THREE.Mesh(geo, material);
          mesh.name = bucket;
          mesh.castShadow = group.cast;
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

function addBox(
  c: Collector, bucket: string, size: Vec3, pos: Vec3, rot: Vec3 = [0, 0, 0], color?: number
): void {
  c.add(bucket, xform(new THREE.BoxGeometry(...size), pos, rot), color);
}

function addEllipsoid(
  c: Collector, bucket: string, radii: Vec3, pos: Vec3, rot: Vec3 = [0, 0, 0], color?: number
): void {
  c.add(bucket, xform(new THREE.SphereGeometry(1, seg(18, 8), seg(12, 6)), pos, rot, radii), color);
}

function addCapsule(
  c: Collector, bucket: string, radius: number, length: number,
  pos: Vec3, rot: Vec3 = [0, 0, 0], scale: Vec3 = [1, 1, 1], color?: number
): void {
  c.add(bucket, xform(new THREE.CapsuleGeometry(radius, length, seg(4, 2), seg(12, 7)), pos, rot, scale), color);
}

// Cylinder whose axis runs along X, Y or Z.
function addCylinder(
  c: Collector, bucket: string, radiusTop: number, radiusBottom: number,
  length: number, axis: "x" | "y" | "z", pos: Vec3, rot: Vec3 = [0, 0, 0],
  segments = 18, open = false, scale: Vec3 = [1, 1, 1], color?: number
): void {
  const base: Vec3 = axis === "x" ? [0, 0, Math.PI / 2] : axis === "z" ? [Math.PI / 2, 0, 0] : [0, 0, 0];
  const geo = new THREE.CylinderGeometry(radiusTop, radiusBottom, length, seg(segments, 5), 1, open);
  geo.applyMatrix4(new THREE.Matrix4().makeRotationFromEuler(new THREE.Euler(...base)));
  c.add(bucket, xform(geo, pos, rot, scale), color);
}

function addTorus(
  c: Collector, bucket: string, radius: number, tube: number,
  pos: Vec3, rot: Vec3 = [0, 0, 0], arc = Math.PI * 2, scale: Vec3 = [1, 1, 1], color?: number
): void {
  c.add(bucket, xform(new THREE.TorusGeometry(radius, tube, seg(9, 5), seg(30, 12), arc), pos, rot, scale), color);
}

function tubeBetween(c: Collector, bucket: string, a: Vec3, b: Vec3, radius: number, segments = 10, color?: number): void {
  const start = new THREE.Vector3(...a);
  const end = new THREE.Vector3(...b);
  const dir = end.clone().sub(start);
  const length = dir.length();
  if (length < 1e-5) return;
  const geo = new THREE.CylinderGeometry(radius, radius, length, seg(segments, 6));
  const quat = new THREE.Quaternion().setFromUnitVectors(
    new THREE.Vector3(0, 1, 0), dir.clone().normalize()
  );
  const mid = start.add(end).multiplyScalar(0.5);
  geo.applyMatrix4(new THREE.Matrix4().compose(mid, quat, new THREE.Vector3(1, 1, 1)));
  c.add(bucket, geo, color);
}

function beamBetween(
  c: Collector, bucket: string, a: Vec3, b: Vec3,
  height: number, depth: number, upHint: Vec3 = [0, 0, 1], color?: number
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
  c.add(bucket, geo, color);
}

function tubeCurve(c: Collector, bucket: string, points: Vec3[], radius: number, segments = 28, color?: number): void {
  if (points.length < 2) return;
  const curve = new THREE.CatmullRomCurve3(points.map((p) => new THREE.Vector3(...p)));
  c.add(bucket, new THREE.TubeGeometry(curve, seg(segments, 6), radius, seg(6, 5), false), color);
}

// Flat polygon panel through 3D points, triangulated with ShapeUtils.
// Points must run around the perimeter; the first three set the facing.
function addPanel(c: Collector, bucket: string, points: Vec3[], uvScale = 1, color?: number): void {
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
  c.add(bucket, geo, color);
}

// Panel on a car side. Points are [x, y] around the perimeter, z comes from
// zAt so the panel can follow the body taper.
function sidePanel(
  c: Collector, bucket: string, points: Array<[number, number]>,
  side: number, zAt: (x: number, y: number) => number, uvScale = 1, color?: number
): void {
  const pts: Vec3[] = points.map(([x, y]) => [x, y, side * zAt(x, y)]);
  if (side < 0) pts.reverse();
  addPanel(c, bucket, pts, uvScale, color);
}

// Panel on the nose or tail. Points are [z, y], x comes from xAt so the
// panel can wrap around the fascia curve.
function fasciaPanel(
  c: Collector, bucket: string, points: Array<[number, number]>,
  facing: 1 | -1, xAt: (z: number, y: number) => number, uvScale = 1, color?: number
): void {
  const pts: Vec3[] = points.map(([z, y]) => [xAt(z, y), y, z]);
  if (facing > 0) pts.reverse();
  addPanel(c, bucket, pts, uvScale, color);
}

// Horizontal panel, points are [x, z], y comes from yAt.
function planPanel(
  c: Collector, bucket: string, points: Array<[number, number]>,
  yAt: (x: number, z: number) => number, uvScale = 1, color?: number
): void {
  const pts: Vec3[] = points.map(([x, z]) => [x, yAt(x, z), z]);
  pts.reverse();
  addPanel(c, bucket, pts, uvScale, color);
}

// Extruded side profile, thickness across Z. Used for wing blades,
// endplates, diffuser fins and the antenna fin.
function sideExtrude(
  c: Collector, bucket: string, points: Array<[number, number]>,
  zCenter: number, thickness: number, bevel = 0.006, color?: number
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
  c.add(bucket, geo, color);
}

// Extruded plan shape, thickness downward from yTop. Used for the splitter,
// canards and console tops. Points are [x, z].
function planExtrude(
  c: Collector, bucket: string, points: Array<[number, number]>,
  yTop: number, thickness: number, bevel = 0.006, color?: number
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
  c.add(bucket, geo, color);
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
  /** Hero sculpt: fender flare strength at this station, 0 to about 1.15. */
  flare?: number;
  /** Hero sculpt: door scallop inset strength at this station, 0 to 1. */
  scallop?: number;
}

// Closed loft through many sections. The ring runs from the floor center up
// one side, over the crown and down the other side. A duplicated shoulder
// point breaks the normals there so the shoulder reads as a crease while
// every other transition stays smooth.
function loftGeometry(
  sections: LoftSection[], cabinStyle = false, heroRing = false, coarseRing = false
): THREE.BufferGeometry {
  const ringFor = (s: LoftSection): Array<[number, number]> => {
    const span = s.top - s.bottom;
    const flare = s.flare ?? 0;
    const scallop = s.scallop ?? 0;
    // Hero body ring: rocker tuck, scalloped lower door, a real shoulder
    // maximum that swells over the axles, a rolled fender top and a crease
    // break before the crown. The flare and scallop terms vary along the
    // car, so the extra sections carry shape, not just smoothness.
    const heroBody: Array<[number, number]> = [
      [0, s.bottom - 0.02],
      [0.36, s.bottom - 0.006],
      [0.62 * s.tuck, s.bottom + 0.004],
      [0.80 * s.tuck, s.bottom + 0.030],
      [0.90 * s.tuck, s.bottom + span * 0.10],
      [0.945 - 0.030 * scallop, s.bottom + span * 0.20],
      [0.972 - 0.026 * scallop, s.bottom + span * 0.32],
      [0.992 - 0.012 * scallop, s.bottom + span * 0.46],
      [1.0 + 0.020 * flare, s.bottom + span * 0.60],
      [1.004 + 0.038 * flare, s.top - s.shoulderDrop],
      [0.988 + 0.030 * flare, s.top - span * 0.17],
      [0.945 + 0.020 * flare, s.top - 0.048],
      [0.895 + 0.010 * flare, s.top - 0.020],
      [0.868, s.top - 0.012],
      [0.868, s.top - 0.012],
      [0.785, s.top + s.crown * 0.16],
      [0.665, s.top + s.crown * 0.42],
      [0.520, s.top + s.crown * 0.68],
      [0.370, s.top + s.crown * 0.86],
      [0.220, s.top + s.crown * 0.96],
      [0.100, s.top + s.crown * 0.995],
      [0, s.top + s.crown]
    ];
    // Hero greenhouse ring: belt inset, glass bulge, strong tumblehome and
    // a flatter roof crown with a crease break at the roof rail.
    const heroCabin: Array<[number, number]> = [
      [0, s.bottom - 0.03],
      [0.46, s.bottom - 0.012],
      [0.78, s.bottom + span * 0.06],
      [0.94, s.bottom + span * 0.20],
      [1.0, s.bottom + span * 0.38],
      [0.990, s.bottom + span * 0.52],
      [0.940, s.bottom + span * 0.66],
      [0.862, s.top - span * 0.24],
      [0.782, s.top - span * 0.13],
      [0.722, s.top - span * 0.07],
      [0.722, s.top - span * 0.07],
      [0.600, s.top + s.crown * 0.34],
      [0.440, s.top + s.crown * 0.66],
      [0.275, s.top + s.crown * 0.88],
      [0.130, s.top + s.crown * 0.98],
      [0, s.top + s.crown]
    ];
    let half: Array<[number, number]> = heroRing
      ? (cabinStyle ? heroCabin : heroBody)
      : cabinStyle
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
    if (coarseRing && heroRing) {
      // Low tier keeps the sculpt silhouette with about two thirds of the
      // ring points. The crease duplicate pair is always kept.
      half = half.filter((_, i) => i % 3 !== 1 || i === half.length - 1);
    }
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
  "interior", "headliner", "seat", "screen", "tire", "rim", "disc", "caliper", "glow",
  // Vertex colored merge targets, used by the hero car bucket remap.
  "trimVC", "matteVC"
] as const;

const CAST_BUCKETS: ReadonlySet<string> = new Set([
  "paint", "carbon", "black", "matte", "grille", "glass", "tire", "rim",
  "trimVC", "matteVC"
]);
const NO_CAST: ReadonlySet<string> = new Set();

interface MaterialSet {
  byBucket: Record<string, THREE.Material>;
  all: THREE.Material[];
  paint: THREE.MeshPhysicalMaterial;
  ghost: THREE.MeshPhysicalMaterial;
  tail: THREE.MeshStandardMaterial;
  reverse: THREE.MeshStandardMaterial;
  drl: THREE.MeshStandardMaterial;
  head: THREE.MeshStandardMaterial;
  disc: THREE.MeshStandardMaterial;
}

function makeMaterials(profile: Profile, colorHex: number, ghost: boolean, hero = false): MaterialSet {
  const env = envTexture(hero);
  const paint = new THREE.MeshPhysicalMaterial({
    color: colorHex,
    roughness: 0.38,
    metalness: 0,
    clearcoat: 0.9,
    clearcoatRoughness: 0.06,
    specularIntensity: 0.55,
    normalScale: new THREE.Vector2(hero ? 0.034 : 0.018, hero ? 0.034 : 0.018),
    envMapIntensity: 0.78,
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
    color: 0x55585c,
    roughness: 0.58,
    metalness: 0.05,
    clearcoat: 0.2,
    clearcoatRoughness: 0.3,
    envMapIntensity: 0.18,
    side: THREE.DoubleSide
  });
  if (!carbon.map) carbon.color.set(0x17191c);
  const standard = (params: THREE.MeshStandardMaterialParameters) =>
    new THREE.MeshStandardMaterial(params);
  const tail = standard({
    color: 0x2b0509, emissive: 0xb80f1a, emissiveIntensity: 0.38, roughness: 0.22
  });
  const reverse = standard({
    color: 0xd8dee2, emissive: 0xffffff, emissiveIntensity: 0.06, roughness: 0.3
  });
  const drl = standard({
    color: 0xdfeaf2, emissive: 0xbcd9f2, emissiveIntensity: 0.55, roughness: 0.22
  });
  const head = standard({
    color: 0xe8e2cf, emissive: 0xffe2a0, emissiveIntensity: 0.30, roughness: 0.2
  });
  const byBucket: Record<string, THREE.Material> = {
    paint,
    carbon,
    black: standard({ color: 0x14171a, roughness: 0.52, metalness: 0.25, envMapIntensity: 0.35, side: THREE.DoubleSide }),
    matte: standard({ color: 0x0b0d0f, roughness: 0.92, metalness: 0.05, envMapIntensity: 0.15, side: THREE.DoubleSide }),
    chrome: standard({
      color: 0xd7dde2, roughness: 0.22, metalness: 1,
      envMapIntensity: 1.05
    }),
    satin: standard({
      color: 0xb9bec4, roughness: 0.34, metalness: 0.92,
      envMapIntensity: 0.8
    }),
    darkMetal: standard({ color: 0x2c3034, roughness: 0.45, metalness: 0.8, side: THREE.DoubleSide }),
    grille: standard({
      color: 0x8b9096,
      roughness: 0.62, metalness: 0.35, envMapIntensity: 0.35, side: THREE.DoubleSide
    }),
    glass: new THREE.MeshPhysicalMaterial({
      color: 0x0d1c24, roughness: 0.06, metalness: 0,
      transparent: true, opacity: 0.68, depthWrite: false,
      clearcoat: 1, clearcoatRoughness: 0.04,
      envMapIntensity: 1.15
    }),
    lensClear: new THREE.MeshPhysicalMaterial({
      color: 0xcfe0e8, roughness: 0.08, metalness: 0,
      transparent: true, opacity: hero ? 0.08 : 0.11, depthWrite: false,
      clearcoat: 1, envMapIntensity: hero ? 0.75 : 0.6
    }),
    drl,
    headLens: head,
    tailLens: tail,
    reverseLens: reverse,
    amber: standard({ color: 0x7a3c08, emissive: 0xff8c1a, emissiveIntensity: 0.4, roughness: 0.35 }),
    reflector: standard({ color: 0x5c0d12, emissive: 0xd81f26, emissiveIntensity: 0.3, roughness: 0.4 }),
    accent: standard({ color: profile.accent, roughness: 0.38, metalness: 0.3 }),
    exhaustMetal: standard({
      color: 0x7d848b, roughness: 0.34, metalness: 1,
      envMapIntensity: 0.9
    }),
    plate: standard({ color: 0xd9dde0, roughness: 0.5, metalness: 0.1 }),
    interior: standard({ color: 0x1d1f23, roughness: 0.86, metalness: 0.05, side: THREE.DoubleSide }),
    headliner: standard({ color: 0x232529, roughness: 0.92, metalness: 0.02, side: THREE.DoubleSide }),
    seat: new THREE.MeshPhysicalMaterial({
      color: profile.seatColor, roughness: hero ? 0.84 : 0.78, metalness: 0,
      // Hero seats stay charcoal through the rear glass: no colored sheen.
      sheen: hero ? 0.25 : 0.5,
      sheenColor: new THREE.Color(hero ? 0x3a3f46 : profile.accent),
      sheenRoughness: 0.8
    }),
    screen: standard({
      color: 0x0a1418, emissive: 0x1d5f6e, emissiveIntensity: 0.75, roughness: 0.3
    }),
    tire: standard({
      color: hero ? 0xc9c9c9 : 0xffffff, roughness: hero ? 0.92 : 0.95, metalness: 0
    }),
    rim: standard({
      color: profile.rimColor, roughness: hero ? 0.34 : 0.32, metalness: hero ? 0.92 : 0.85,
      envMapIntensity: hero ? 0.8 : 0.75, side: THREE.DoubleSide
    }),
    disc: standard({
      color: 0xffffff, roughness: hero ? 0.38 : 0.45, metalness: hero ? 0.85 : 0.7,
      envMapIntensity: hero ? 0.8 : 0.5
    }),
    caliper: standard({ color: 0xffffff, vertexColors: true, roughness: 0.35, metalness: 0.2 }),
    // Vertex colored merge targets for the hero car. trimVC carries gloss
    // black, chrome, satin, dark metal, plate, amber and accent tints in
    // one satin metal material. matteVC carries near black rough surfaces
    // such as arch liners, intake cavities and cabin trim.
    trimVC: standard({
      color: 0xffffff, vertexColors: true, roughness: 0.46, metalness: 0.62,
      envMapIntensity: 0.7, side: THREE.DoubleSide
    }),
    matteVC: standard({
      color: 0xffffff, vertexColors: true, roughness: 0.90, metalness: 0.06,
      envMapIntensity: 0.22, side: THREE.DoubleSide
    }),
    glow: new THREE.MeshBasicMaterial({
      color: 0xfff0c8, transparent: true,
      opacity: 0.16, depthWrite: false, blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide
    })
  };
  // Textures are assigned only when canvas support produced them, so the
  // materials stay valid and warning free outside a browser too.
  const flake = flakeNormalTexture(hero);
  if (flake) paint.normalMap = flake;
  const carbonMap = carbonTexture(hero);
  if (carbonMap) {
    carbon.map = carbonMap;
    upgradeToDesktopTexture(carbonMap, "carbon-fiber-color.webp", hero ? 14 : 9);
    const carbonNormal = plainDataTexture("carbon-normal", "rgb(128,128,255)");
    if (carbonNormal) {
      carbon.normalMap = carbonNormal;
      carbon.normalScale.set(0.55, 0.55);
      upgradeToDesktopTexture(carbonNormal, "carbon-fiber-normal.webp", hero ? 14 : 9, false);
    }
    const carbonRough = plainDataTexture("carbon-rough", "rgb(110,110,110)");
    if (carbonRough) {
      carbon.roughnessMap = carbonRough;
      upgradeToDesktopTexture(carbonRough, "carbon-fiber-rough.webp", hero ? 14 : 9, false);
    }
  }
  const seatMap = leatherTexture("black");
  if (seatMap) {
    (byBucket.seat as THREE.MeshPhysicalMaterial).map = seatMap;
    (byBucket.seat as THREE.MeshPhysicalMaterial).color.lerp(new THREE.Color(0xffffff), 0.45);
    upgradeToDesktopTexture(seatMap, "leather-black-color.webp", 3);
    const seatNormal = plainDataTexture("leather-black-normal", "rgb(128,128,255)");
    if (seatNormal) {
      (byBucket.seat as THREE.MeshPhysicalMaterial).normalMap = seatNormal;
      (byBucket.seat as THREE.MeshPhysicalMaterial).normalScale.set(0.5, 0.5);
      upgradeToDesktopTexture(seatNormal, "leather-black-normal.webp", 3, false);
    }
    const seatRough = plainDataTexture("leather-black-rough", "rgb(190,190,190)");
    if (seatRough) {
      (byBucket.seat as THREE.MeshPhysicalMaterial).roughnessMap = seatRough;
      upgradeToDesktopTexture(seatRough, "leather-black-rough.webp", 3, false);
    }
  }
  const cabinMap = leatherTexture("suede");
  if (cabinMap) {
    (byBucket.interior as THREE.MeshStandardMaterial).map = cabinMap;
    (byBucket.interior as THREE.MeshStandardMaterial).color.set(0x55565c);
    (byBucket.headliner as THREE.MeshStandardMaterial).map = cabinMap;
    (byBucket.headliner as THREE.MeshStandardMaterial).color.set(0x44454b);
    upgradeToDesktopTexture(cabinMap, "leather-suede-color.ktx2", 3);
    const cabinNormal = plainDataTexture("leather-suede-normal", "rgb(128,128,255)");
    if (cabinNormal) {
      (byBucket.interior as THREE.MeshStandardMaterial).normalMap = cabinNormal;
      (byBucket.interior as THREE.MeshStandardMaterial).normalScale.set(0.45, 0.45);
      upgradeToDesktopTexture(cabinNormal, "leather-suede-normal.webp", 3, false);
    }
    const cabinRough = plainDataTexture("leather-suede-rough", "rgb(205,205,205)");
    if (cabinRough) {
      (byBucket.interior as THREE.MeshStandardMaterial).roughnessMap = cabinRough;
      upgradeToDesktopTexture(cabinRough, "leather-suede-rough.ktx2", 3, false);
    }
  }
  const grilleMap = grilleTexture(profile.grille);
  if (grilleMap) (byBucket.grille as THREE.MeshStandardMaterial).map = grilleMap;
  const tireMap = tireTexture();
  if (tireMap) {
    (byBucket.tire as THREE.MeshStandardMaterial).map = tireMap;
    if (hero) {
      (byBucket.tire as THREE.MeshStandardMaterial).bumpMap = tireMap;
      (byBucket.tire as THREE.MeshStandardMaterial).bumpScale = 0.25;
    }
  }
  const discMap = discTexture();
  if (discMap) (byBucket.disc as THREE.MeshStandardMaterial).map = discMap;
  const glowMap = glowTexture();
  if (glowMap) (byBucket.glow as THREE.MeshBasicMaterial).map = glowMap;
  if (env) {
    for (const material of [paint, ghostMat, carbon,
      byBucket.chrome, byBucket.satin, byBucket.glass, byBucket.lensClear,
      byBucket.exhaustMetal, byBucket.rim, byBucket.trimVC, byBucket.disc]) {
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
  return { byBucket, all, paint, ghost: ghostMat, tail, reverse, drl, head, disc: byBucket.disc as THREE.MeshStandardMaterial };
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
  const kazeShape = true;
  const sideZ = (x: number, y: number) => {
    const dy = belt - y;
    let factor: number;
    if (dy < 0) factor = 0.865;
    else if (dy < 0.03) factor = lerp(0.88, 0.935, dy / 0.03);
    else if (dy < 0.10) factor = lerp(0.935, 0.972, (dy - 0.03) / 0.07);
    else if (dy < 0.45) factor = lerp(0.972, 1.0, (dy - 0.10) / 0.35);
    else factor = lerp(1.0, 0.95, clamp((dy - 0.45) / 0.3, 0, 1));
    let z = halfWAt(x) * factor + 0.004;
    if (kazeShape) {
      // Match the hero loft: shoulder swells over the axles, lower door
      // scallops inward between the shut lines.
      const shoulder = clamp(1 - Math.abs(dy - 0.20) / 0.34, 0, 1);
      z += halfW * 0.036 * flareAt(x, spec.frontAxle, -spec.rearAxle) * shoulder;
      const lowDoor = clamp(1 - Math.abs(y - (spec.rideHeight + 0.34)) / 0.30, 0, 1);
      z -= 0.024 * scallopAt(x, doorFrontX, doorRearX) * lowDoor;
    }
    return z;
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
        tips.push({ y: d.ride + 0.225, z: side * d.halfW * 0.542, r: 0.064, scaleY: 1, scaleZ: 1 });
        tips.push({ y: d.ride + 0.225, z: side * d.halfW * 0.695, r: 0.064, scaleY: 1, scaleZ: 1 });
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
  /** Small detail parts: on at High and Medium, off at Low and ghost. */
  detail: boolean;
  /** Tiny trim parts: High only. */
  fine: boolean;
  lod: CarDetailLevel;
  /** Kaze-specific authored panels. */
  kaze: boolean;
  /** Desktop hero detail for every car at Ultra and High. */
  hero: boolean;
  ultra: boolean;
  glowPoints: Vec3[];
}

// Hero body sculpt fields, shared by the loft and by sideZ so attached
// panels, shut lines and vents sit on the sculpted surface.
function flareAt(x: number, frontX: number, rearX: number): number {
  const front = Math.exp(-Math.pow((x - frontX) / 0.54, 2));
  const rear = 1.15 * Math.exp(-Math.pow((x - rearX) / 0.60, 2));
  return Math.max(front, rear);
}

function scallopAt(x: number, doorFrontX: number, doorRearX: number): number {
  const span = Math.max(0.2, doorFrontX - doorRearX);
  const t = (x - doorRearX) / span;
  if (t <= 0 || t >= 1) return 0;
  return Math.pow(Math.sin(t * Math.PI), 1.4);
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
    { x: d.tailX, hw: 0.88, bottom: d.ride + 0.17, top: d.tailTop - 0.035, crown: 0.008 },
    { x: d.tailX + 0.07, hw: 0.93, bottom: d.ride + 0.075, top: d.tailTop, crown: 0.014 },
    { x: d.tailX + 0.32, hw: 0.97, bottom: d.ride + 0.032, top: d.deck, crown: p.deckCrown },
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
    { x: d.noseX - 0.11, hw: 0.87, bottom: d.ride + 0.095, top: d.noseTop + 0.012, crown: 0.010 },
    { x: d.noseX, hw: 0.76, bottom: d.ride + 0.16, top: d.noseTop - 0.04, crown: 0.004 }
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
  // Hero body gets far more stations because flare, haunch and scallop
  // vary along the car. Medium and Low keep the same sculpt fields with
  // fewer stations and, at Low, a coarser ring.
  const count = ctx.ultra ? 132 : [104, 78, 38][ctx.lod];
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
      tuck: 0.95 + 0.05 * Math.sin(Math.PI * clamp((x - d.tailX) / d.L, 0, 1)),
      flare: flareAt(x, d.frontX, d.rearX) * (0.72 + p.haunch * 5),
      scallop: scallopAt(x, d.doorFrontX, d.doorRearX)
    });
  }
  c.add("paint", loftGeometry(sections, false, true, ctx.lod === 2));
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
  const count = ctx.ultra ? 80 : [64, 50, 26][ctx.lod];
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
  c.add("glass", loftGeometry(sections, true, true, ctx.lod === 2));

  // Roof skin over the glass crown.
  const roofBucket = p.roof === "paint" ? "paint" : p.roof === "black" ? "black" : "carbon";
  const roofRows: Array<{ x: number; halfWidth: number }> = [];
  const roofSteps = ctx.ultra ? 16 : [12, 9, 6][ctx.lod];
  for (let i = 0; i <= roofSteps; i++) {
    const t = i / roofSteps;
    roofRows.push({
      x: lerp(d.roofRearX - 0.05, d.roofFrontX + 0.05, t),
      halfWidth: d.cabinHalfW * 0.80
        * (1 - 0.10 * Math.pow(Math.abs(t * 2 - 1), 2))
    });
  }
  c.add(roofBucket, stripGeometry(roofRows, (x, f) => {
    const endDrop = 0.022 * Math.pow(clamp(Math.abs(x - (d.roofRearX + d.roofFrontX) / 2)
      / Math.max(0.2, (d.roofFrontX - d.roofRearX) / 2 + 0.05), 0, 1), 3);
    return d.roof + 0.016 - 0.040 * Math.pow(Math.abs(f), 2.2) - endDrop;
  }, ctx.ultra ? 24 : [18, 14, 10][ctx.lod]));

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
  if (ctx.kaze && ctx.detail) buildKazeCabin(c, ctx);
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
// Kaze GT hero detail. Additive layered construction on top of the shared
// builders: fascia depth, lamp housings, arch flare bands, door sculpt
// lines, wing second element, cabin seals and a calmer cockpit. Small trim
// parts use the vertex colored trimVC and matteVC buckets with explicit
// tints so they merge into two draws instead of a dozen.
// ---------------------------------------------------------------------------

const TRIM_GLOSS = 0x14171a;
const TRIM_SATIN = 0xb9bec4;
const TRIM_CHROME = 0xeef1f4;
const TRIM_DARK_METAL = 0x2c3034;
const TRIM_STEEL = 0x9aa0a6;
const TRIM_AMBER = 0xd97a16;
const MATTE_CAVITY = 0x07090b;
const MATTE_SOFT = 0x101214;
const MATTE_CLOTH = 0x1d1f23;

// Triangulated grid through rows of points. Used for arch flare bands and
// liner bands where the profile must follow the sculpted body surface.
function gridGeometry(rows: Vec3[][], flip = false): THREE.BufferGeometry {
  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];
  rows.forEach((row, ri) => {
    row.forEach((point, ci) => {
      positions.push(point[0], point[1], point[2]);
      uvs.push(ri * 0.25, ci * 0.25);
    });
  });
  const cols = rows[0].length;
  for (let r = 0; r < rows.length - 1; r++) {
    for (let ci = 0; ci < cols - 1; ci++) {
      const a = r * cols + ci;
      const b = a + 1;
      const cc = a + cols;
      const dd = cc + 1;
      if (flip) indices.push(a, cc, b, b, cc, dd);
      else indices.push(a, b, cc, b, dd, cc);
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute("uv", new THREE.Float32BufferAttribute(uvs, 2));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  return geometry;
}

// Rectangular rear fascia grid between z0..z1 and y0..y1, sampling the
// tail curve at every vertex so the surface stays behind the body end
// cap across its whole area. Corner rows pull in slightly for a bevelled
// edge instead of a hard rectangle.
function fasciaGrid(
  c: Collector, bucket: string, z0: number, z1: number,
  y0: number, y1: number, xAt: (z: number, y: number) => number,
  cols = 14, color?: number
): void {
  const rows: Vec3[][] = [];
  const levels: Array<[number, number]> = [
    [y0, 0.94], [y0 + Math.min(0.035, (y1 - y0) * 0.2), 1],
    [(y0 + y1) / 2, 1],
    [y1 - Math.min(0.035, (y1 - y0) * 0.2), 1], [y1, 0.94]
  ];
  for (const [y, pull] of levels) {
    const row: Vec3[] = [];
    const center = (z0 + z1) / 2;
    for (let i = 0; i <= cols; i++) {
      const z = center + (lerp(z0, z1, i / cols) - center) * pull;
      row.push([xAt(z, y), y, z]);
    }
    rows.push(row);
  }
  c.add(bucket, gridGeometry(rows), color);
}

// Painted arch flare band plus a dark liner band inside it. The crest sits
// just outside the tire sidewall at the top of the arch and tapers into the
// body at both ends, so wheel, arch and fender read as one assembly. Runs
// at every tier for the Kaze GT because it carries the silhouette.
function buildKazeArch(c: Collector, ctx: Ctx, side: number, wheelX: number, rear: boolean): void {
  const { d } = ctx;
  const steps = [38, 30, 22][ctx.lod];
  const crestTop = d.halfW * (rear ? 1.042 : 1.030);
  const flareRows: Vec3[][] = [];
  const linerRows: Vec3[][] = [];
  for (let i = 0; i <= steps; i++) {
    const theta = -0.44 + (i / steps) * (Math.PI + 0.88);
    const sin = Math.sin(theta);
    const cos = Math.cos(theta);
    const lift = Math.pow(clamp(sin, 0, 1), 1.35);
    const crest = lerp(d.halfW * 0.982, crestTop, lift);
    const profile: Array<[number, number]> = [
      [d.archR - 0.014, crest - 0.040],
      [d.archR + 0.016, crest],
      [d.archR + 0.072, crest - 0.016],
      [d.archR + 0.165, d.halfW * 0.978]
    ];
    flareRows.push(profile.map(([r, z]) => [
      wheelX + cos * r, d.wheelR + sin * r, side * z
    ] as Vec3));
    const linerProfile: Array<[number, number]> = [
      [d.archR - 0.058, d.halfW * 0.915],
      [d.archR - 0.022, crest - 0.048],
      [d.archR + 0.012, crest - 0.010]
    ];
    linerRows.push(linerProfile.map(([r, z]) => [
      wheelX + cos * r, d.wheelR + sin * r, side * z
    ] as Vec3));
  }
  c.add("paint", gridGeometry(flareRows, side < 0));
  c.add("matteVC", gridGeometry(linerRows, side < 0), MATTE_CAVITY);
  // AO trim: a narrow shadow band where the flare rolls into the fender,
  // plus a dark lip line tracing the crest. Both are cheap grids and
  // tubes, so they run at every tier.
  const aoRows: Vec3[][] = [];
  const lipPoints: Vec3[] = [];
  for (let i = 0; i <= steps; i++) {
    const theta = -0.30 + (i / steps) * (Math.PI + 0.60);
    const sin = Math.sin(theta);
    const cos = Math.cos(theta);
    const lift = Math.pow(clamp(sin, 0, 1), 1.35);
    const crest = lerp(d.halfW * 0.982, crestTop, lift);
    aoRows.push([
      [wheelX + cos * (d.archR + 0.078), d.wheelR + sin * (d.archR + 0.078), side * (crest - 0.004)],
      [wheelX + cos * (d.archR + 0.150), d.wheelR + sin * (d.archR + 0.150), side * (crest - 0.030)]
    ]);
    if (i % 2 === 0) {
      lipPoints.push([
        wheelX + cos * (d.archR + 0.020), d.wheelR + sin * (d.archR + 0.020),
        side * (crest + 0.002)
      ]);
    }
  }
  c.add("matteVC", gridGeometry(aoRows, side < 0), 0x0d1013);
  tubeCurve(c, "matteVC", lipPoints, 0.0085, 30, MATTE_CAVITY);
  if (ctx.hero) {
    // Stone guard texture band low on the rear flare and a thin shadow
    // line where the flare meets the door or bumper.
    const guardRows: Vec3[][] = [];
    for (let i = 0; i <= 10; i++) {
      const theta = (rear ? Math.PI - 0.55 : -0.10) + (i / 10) * 0.62;
      const sin = Math.sin(theta);
      const cos = Math.cos(theta);
      const lift = Math.pow(clamp(sin, 0, 1), 1.35);
      const crest = lerp(d.halfW * 0.982, crestTop, lift);
      guardRows.push([
        [wheelX + cos * (d.archR + 0.020), d.wheelR + sin * (d.archR + 0.020), side * (crest + 0.002)],
        [wheelX + cos * (d.archR + 0.105), d.wheelR + sin * (d.archR + 0.105), side * (crest - 0.010)]
      ]);
    }
    c.add("matteVC", gridGeometry(guardRows, side < 0), 0x15181b);
  }
}

function buildKazeFront(c: Collector, ctx: Ctx): void {
  const { d, p } = ctx;
  const noseCurve = (z: number) => d.noseX + 0.014 - 0.13 * Math.pow(Math.abs(z) / d.halfW, 2.2);

  // Grille depth: gloss frame lip following the grille outline, vertical
  // bars and a center blade standing proud of the honeycomb mesh, and a
  // dark cavity wall visible at the grille edges.
  const outline = grillePoints(p, d, 0.012);
  const lipPoints: Vec3[] = outline.map(([z, y]) => [noseCurve(z) + 0.010, y, z] as Vec3);
  lipPoints.push(lipPoints[0]);
  tubeCurve(c, "trimVC", lipPoints, 0.013, 34, TRIM_GLOSS);
  const grilleW = p.grilleW * d.W;
  for (let i = 0; i < 9; i++) {
    const z = lerp(-grilleW * 0.40, grilleW * 0.40, i / 8);
    addBox(c, "trimVC", [0.018, p.grilleH * 0.84, 0.020],
      [noseCurve(z) + 0.002, p.grilleY, z], [0, 0, 0], TRIM_DARK_METAL);
  }
  addBox(c, "trimVC", [0.030, 0.034, grilleW * 0.88],
    [d.noseX + 0.016, p.grilleY + 0.01, 0], [0, 0, 0], TRIM_GLOSS);
  addBox(c, "matteVC", [0.09, p.grilleH * 0.98, grilleW * 0.96],
    [d.noseX - 0.075, p.grilleY, 0], [0, 0, 0], MATTE_CAVITY);
  // Nose shut line above the grille and bumper corner creases.
  const shutPoints: Vec3[] = [];
  for (let i = 0; i <= 8; i++) {
    const z = lerp(-d.halfW * 0.78, d.halfW * 0.78, i / 8);
    shutPoints.push([noseCurve(z) + 0.006, d.noseTop - 0.028 - 0.05 * Math.pow(Math.abs(z) / d.halfW, 2), z]);
  }
  tubeCurve(c, "matteVC", shutPoints, 0.0055, 24, MATTE_CAVITY);

  // Lower intake: recessed mesh, a horizontal blade and duct walls so the
  // mouth has depth instead of reading as a black sticker.
  const intakeW = d.W * 0.72;
  const intakeY = d.ride + 0.155;
  fasciaPanel(c, "grille", [
    [-intakeW * 0.38, intakeY + 0.072], [intakeW * 0.38, intakeY + 0.072],
    [intakeW * 0.46, intakeY - 0.062], [-intakeW * 0.46, intakeY - 0.062]
  ], 1, (z) => noseCurve(z) - 0.055, 2.6);
  addBox(c, "carbon", [0.16, 0.018, intakeW * 0.86],
    [d.noseX - 0.055, intakeY + 0.012, 0], [0, 0, -0.06]);
  addBox(c, "matteVC", [0.20, 0.02, intakeW * 0.92],
    [d.noseX - 0.07, intakeY + 0.088, 0], [0, 0, 0.10], MATTE_CAVITY);
  addBox(c, "matteVC", [0.20, 0.02, intakeW * 0.92],
    [d.noseX - 0.07, intakeY - 0.082, 0], [0, 0, -0.10], MATTE_CAVITY);

  // Splitter end fences and canard endplates.
  for (const side of [-1, 1]) {
    sidePanel(c, "carbon", [
      [d.noseX + 0.06, d.ride + 0.012],
      [d.noseX - 0.40, d.ride + 0.012],
      [d.noseX - 0.34, d.ride + 0.185],
      [d.noseX - 0.02, d.ride + 0.145]
    ], side, () => d.halfW * 0.905);
    // Brake duct mouth in the corner intake: ring, dark throat and vanes.
    const ductX = d.noseX - 0.115;
    const ductY = d.ride + 0.27;
    const ductZ = side * d.halfW * 0.845;
    addTorus(c, "trimVC", 0.072, 0.013, [ductX, ductY, ductZ],
      [0, Math.PI / 2 - side * 0.42, 0], Math.PI * 2, [1, 1.18, 1], TRIM_GLOSS);
    const throat = new THREE.CircleGeometry(0.068, seg(22, 12));
    throat.applyMatrix4(new THREE.Matrix4().makeRotationY(Math.PI / 2 - side * 0.42));
    c.add("matteVC", xform(throat, [ductX - 0.035, ductY, ductZ - side * 0.016],
      [0, 0, 0], [1, 1.18, 1]), MATTE_CAVITY);
    for (let i = 0; i < 3; i++) {
      addBox(c, "trimVC", [0.05, 0.014, 0.115],
        [ductX - 0.012, ductY - 0.042 + i * 0.042, ductZ],
        [0, -side * 0.42, 0], TRIM_DARK_METAL);
    }
    // Canard endplates and support struts.
    for (let i = 0; i < p.canards; i++) {
      const y = d.ride + 0.20 + i * 0.11;
      sidePanel(c, "carbon", [
        [d.noseX - 0.06 - i * 0.05, y + 0.012],
        [d.noseX - 0.30 - i * 0.04, y + 0.012],
        [d.noseX - 0.28 - i * 0.04, y + 0.075],
        [d.noseX - 0.10 - i * 0.05, y + 0.062]
      ], side, () => d.halfW * 0.985);
      tubeBetween(c, "trimVC",
        [d.noseX - 0.16 - i * 0.05, y, side * d.halfW * 0.94],
        [d.noseX - 0.20 - i * 0.05, y - 0.075, side * d.halfW * 0.90],
        0.006, 8, TRIM_STEEL);
    }
    buildKazeHeadlight(c, ctx, side);
  }
}

// Headlight housing depth on top of the shared cluster: seal lip around the
// housing, reflector cones behind each projector, inner lens elements and a
// segmented turn signal at the outer end.
function buildKazeHeadlight(c: Collector, ctx: Ctx, side: number): void {
  const { d } = ctx;
  const lightY = d.noseTop - 0.058;
  const lightZ = d.halfW * 0.64;
  const sealPoints: Vec3[] = [];
  for (let i = 0; i <= 22; i++) {
    const a = (i / 22) * Math.PI * 2;
    const dz = Math.cos(a) * 0.305;
    const y = lightY + Math.sin(a) * 0.080 + dz * 0.045;
    const x = d.noseX - 0.055 - 0.10 * Math.pow(Math.abs(dz) / 0.305, 2)
      - Math.max(0, dz) * 0.25;
    sealPoints.push([x, y, side * (lightZ + dz)]);
  }
  tubeCurve(c, "trimVC", sealPoints, 0.0115, 38, TRIM_GLOSS);
  const projectors = [
    { dz: -0.15, r: 0.052, dy: 0.005 },
    { dz: 0.01, r: 0.052, dy: 0.012 },
    { dz: 0.16, r: 0.036, dy: 0.020 }
  ];
  for (const proj of projectors) {
    const z = side * (lightZ + proj.dz);
    const x = d.noseX - 0.045 - Math.max(0, proj.dz) * 0.62 + Math.min(0, proj.dz) * 0.10;
    const y = lightY + proj.dy + proj.dz * 0.05;
    // Reflector cone opening toward the lens, barrel step rings and a
    // smaller bright inner element so the lamp has visible depth.
    const cone = new THREE.CylinderGeometry(proj.r * 0.52, proj.r * 1.28, 0.075, seg(24, 12), 1, true);
    cone.applyMatrix4(new THREE.Matrix4().makeRotationZ(Math.PI / 2));
    c.add("trimVC", xform(cone, [x - 0.018, y, z]), 0x8f979e);
    const innerLens = new THREE.CircleGeometry(proj.r * 0.48, seg(20, 10));
    innerLens.applyMatrix4(new THREE.Matrix4().makeRotationY(Math.PI / 2));
    c.add("drl", xform(innerLens, [x + 0.032, y, z]));
    addTorus(c, "trimVC", proj.r * 0.62, 0.0045, [x + 0.026, y, z],
      [0, Math.PI / 2, 0], Math.PI * 2, [1, 1, 1], TRIM_CHROME);
  }
  // Segmented turn signal blocks wrapping the outer corner.
  for (let i = 0; i < 4; i++) {
    const dz = 0.20 + i * 0.052;
    addBox(c, "trimVC", [0.055, 0.026, 0.042],
      [d.noseX - 0.045 - dz * 0.62, lightY - 0.038 + dz * 0.05, side * (lightZ + dz)],
      [0, -side * 0.45, 0], TRIM_AMBER);
  }
  // Washer cover and housing lower shadow line.
  addBox(c, "paint", [0.07, 0.012, 0.09],
    [d.noseX - 0.10, lightY - 0.105, side * d.halfW * 0.52], [0, -side * 0.2, -0.08]);
}

// Kaze GT rear, core geometry at every tier. Layered from the body end
// cap outward: paint bumper sculpt low, dark fascia base, bevelled gloss
// frame proud of a recessed inner panel, black lamp housings with round
// ring lamps, plate recess with real walls, carbon valance and a deep
// diffuser with large fins around large quad exhaust tips. High adds
// reflector facets, plate screws and heat tint rings only. No badge and
// no lettering anywhere on the tail.
function buildKazeRear(c: Collector, ctx: Ctx): void {
  const { d, p } = ctx;
  const cols = [18, 14, 10][ctx.lod];
  // Tail surface x at a given z. The center sits proud of the flat body
  // end cap and the corners wrap forward into the body, so every layer
  // below is built from grids that sample this curve per vertex.
  const faceX = (z: number, proud = 0) =>
    d.tailX - 0.016 - proud + 0.042 * Math.pow(Math.abs(z) / d.halfW, 2.6);
  const lampY = d.tailTop - 0.150;

  // Trunk lip: carbon blade across the deck edge with a Gurney strip,
  // plus the trunk shut line ahead of it. This breaks the flat deck to
  // fascia transition that made the tail read as one slab.
  planExtrude(c, "carbon", [
    [d.tailX - 0.045, -d.halfW * 0.74],
    [d.tailX + 0.02, -d.halfW * 0.80],
    [d.tailX + 0.20, -d.halfW * 0.76],
    [d.tailX + 0.22, 0],
    [d.tailX + 0.20, d.halfW * 0.76],
    [d.tailX + 0.02, d.halfW * 0.80],
    [d.tailX - 0.045, d.halfW * 0.74]
  ], d.tailTop + 0.038, 0.034, 0.006);
  addBox(c, "carbon", [0.018, 0.048, d.W * 0.72],
    [d.tailX - 0.040, d.tailTop + 0.048, 0], [0, 0, 0.28]);
  const trunkPoints: Vec3[] = [];
  for (let i = 0; i <= 8; i++) {
    const z = lerp(-d.halfW * 0.78, d.halfW * 0.78, i / 8);
    trunkPoints.push([d.tailX + 0.26, d.topYAt(d.tailX + 0.26) + 0.010
      - 0.028 * Math.pow(Math.abs(z) / d.halfW, 2), z]);
  }
  tubeCurve(c, "matteVC", trunkPoints, 0.0055, 24, MATTE_CAVITY);

  // Dark fascia base, then a bevelled gloss frame standing proud of a
  // recessed inner panel. The frame is four sloped strips, so the inset
  // has a real bevel highlight and shadow instead of a printed border.
  fasciaGrid(c, "matteVC", -d.halfW * 0.80, d.halfW * 0.80, 0.475, 0.845,
    (z) => faceX(z), cols, 0x0b0d0f);
  const frameOuter = { z: d.halfW * 0.765, y0: 0.498, y1: 0.822 };
  const frameInner = { z: d.halfW * 0.685, y0: 0.542, y1: 0.775 };
  fasciaGrid(c, "trimVC", -frameOuter.z, frameOuter.z, frameInner.y1, frameOuter.y1,
    (z, y) => faceX(z, lerp(0.004, 0.027, (y - frameInner.y1) / (frameOuter.y1 - frameInner.y1))),
    cols, TRIM_GLOSS);
  fasciaGrid(c, "trimVC", -frameOuter.z, frameOuter.z, frameOuter.y0, frameInner.y0,
    (z, y) => faceX(z, lerp(0.027, 0.004, (y - frameOuter.y0) / (frameInner.y0 - frameOuter.y0))),
    cols, TRIM_GLOSS);
  for (const side of [-1, 1]) {
    const z0 = side > 0 ? frameInner.z : -frameOuter.z;
    const z1 = side > 0 ? frameOuter.z : -frameInner.z;
    fasciaGrid(c, "trimVC", z0, z1, frameInner.y0, frameInner.y1,
      (z) => faceX(z, lerp(0.004, 0.027,
        (Math.abs(z) - frameInner.z) / (frameOuter.z - frameInner.z))),
      3, TRIM_GLOSS);
  }
  const lipOutline = roundedRectPoints(0, (frameOuter.y0 + frameOuter.y1) / 2,
    frameOuter.z * 2, frameOuter.y1 - frameOuter.y0, 0.055);
  const lipPoints: Vec3[] = lipOutline.map(([z, y]) => [faceX(z, 0.029), y, z] as Vec3);
  lipPoints.push(lipPoints[0]);
  tubeCurve(c, "trimVC", lipPoints, 0.009, 44, 0x1d2126);
  // Recessed inner panel, a tone lighter than the base so the step reads.
  fasciaGrid(c, "matteVC", -frameInner.z, frameInner.z, frameInner.y0, frameInner.y1,
    (z) => faceX(z, 0.003), cols, 0x12161a);

  // Quad ring tail lamps. Each lamp is a stack with real depth: black
  // housing barrel, smoked outer lens ring, satin reflector dish, red
  // emissive ring on the tailLens material so it brightens under braking,
  // and a dark center with a satin dot and divider bar. Round rings, not
  // flat ovals, and the same stack at Low with coarser segments.
  for (const f of [-0.575, -0.295, 0.295, 0.575]) {
    const z = f * d.halfW;
    const lampX = faceX(z, 0.018);
    addCylinder(c, "trimVC", 0.082, 0.082, 0.080, "x",
      [lampX + 0.018, lampY, z], [0, 0, 0], 28, false, [1, 1, 1], 0x0d0f11);
    addTorus(c, "trimVC", 0.074, 0.011, [lampX - 0.022, lampY, z],
      [0, Math.PI / 2, 0], Math.PI * 2, [1, 1, 1], 0x20060a);
    const dish = new THREE.CircleGeometry(0.066, seg(28, 14));
    dish.applyMatrix4(new THREE.Matrix4().makeRotationY(-Math.PI / 2));
    c.add("trimVC", xform(dish, [lampX - 0.019, lampY, z]), 0x565e66);
    addCylinder(c, "trimVC", 0.066, 0.037, 0.034, "x",
      [lampX - 0.004, lampY, z], [0, 0, 0], 28, true, [1, 1, 1], 0x8b939b);
    addTorus(c, "tailLens", 0.050, 0.010, [lampX - 0.030, lampY, z],
      [0, Math.PI / 2, 0], Math.PI * 2);
    addCylinder(c, "matteVC", 0.034, 0.034, 0.020, "x",
      [lampX - 0.018, lampY, z], [0, 0, 0], 22, false, [1, 1, 1], MATTE_CAVITY);
    addBox(c, "trimVC", [0.014, 0.010, 0.070], [lampX - 0.031, lampY, z],
      [0, 0, 0], TRIM_GLOSS);
    addCylinder(c, "trimVC", 0.016, 0.016, 0.014, "x",
      [lampX - 0.030, lampY, z], [0, 0, 0], 16, false, [1, 1, 1], TRIM_SATIN);
    if (ctx.hero) {
      // Reflector facets around the dish and an amber segment on the
      // outer lamps, High only micro detail.
      for (let i = 0; i < 8; i++) {
        const a = (i / 8) * Math.PI * 2 + 0.2;
        addBox(c, "trimVC", [0.010, 0.018, 0.026],
          [lampX - 0.023, lampY + Math.sin(a) * 0.058, z + Math.cos(a) * 0.058],
          [a, 0, 0], 0xc3c9cf);
      }
    }
    if (Math.abs(f) > 0.5) {
      addBox(c, "trimVC", [0.016, 0.026, 0.032],
        [lampX - 0.026, lampY - 0.054, z + Math.sign(f) * 0.066],
        [0, 0, 0], TRIM_AMBER);
    }
  }
  // Segmented reverse strips under the inner lamps and a plate light.
  for (const side of [-1, 1]) {
    for (let i = 0; i < 3; i++) {
      const z = side * d.halfW * 0.310 + (i - 1) * 0.050;
      addBox(c, "reverseLens", [0.018, 0.030, 0.042],
        [faceX(z, 0.020), lampY - 0.124, z]);
    }
  }
  addBox(c, "reverseLens", [0.020, 0.016, 0.22],
    [faceX(0, 0.030), lampY - 0.114, 0]);

  // Plate recess: deep frame walls proud of the fascia, blank plate set
  // back inside them with a dark border. Generic, no lettering.
  const plateY = 0.548;
  for (const dy of [-0.082, 0.082]) {
    addBox(c, "matteVC", [0.050, 0.032, 0.520], [d.tailX - 0.038, plateY + dy, 0],
      [0, 0, 0], MATTE_CAVITY);
  }
  for (const dz of [-0.244, 0.244]) {
    addBox(c, "matteVC", [0.050, 0.196, 0.032], [d.tailX - 0.038, plateY, dz],
      [0, 0, 0], MATTE_CAVITY);
  }
  addBox(c, "trimVC", [0.016, 0.148, 0.452], [d.tailX - 0.034, plateY, 0],
    [0, 0, 0], 0xc7ccd1);
  for (const dy of [-0.062, 0.062]) {
    addBox(c, "trimVC", [0.006, 0.012, 0.420], [d.tailX - 0.0435, plateY + dy, 0],
      [0, 0, 0], 0x3a4046);
  }
  for (const dz of [-0.204, 0.204]) {
    addBox(c, "trimVC", [0.006, 0.112, 0.012], [d.tailX - 0.0435, plateY, dz],
      [0, 0, 0], 0x3a4046);
  }
  if (ctx.detail) {
    for (const dz of [-0.19, 0.19]) {
      for (const dy of [-0.042, 0.042]) {
        addCylinder(c, "trimVC", 0.007, 0.007, 0.012, "x",
          [d.tailX - 0.046, plateY + dy, dz], [0, 0, 0], 10, false, [1, 1, 1], TRIM_STEEL);
      }
    }
  }

  // Paint bumper sculpt below the fascia: a body color band with a shadow
  // crease under the fascia step and a highlight roll above the valance,
  // so the lower tail is shaped instead of one vertical wall.
  fasciaGrid(c, "paint", -d.halfW * 0.845, d.halfW * 0.845, 0.295, 0.445,
    (z) => faceX(z, -0.006), cols);
  const creasePoints: Vec3[] = [];
  const rollPoints: Vec3[] = [];
  for (let i = 0; i <= 10; i++) {
    const z = lerp(-d.halfW * 0.76, d.halfW * 0.76, i / 10);
    creasePoints.push([faceX(z, 0.008), 0.438, z]);
    rollPoints.push([faceX(z, -0.001), 0.402, z]);
  }
  tubeCurve(c, "matteVC", creasePoints, 0.007, 28, MATTE_CAVITY);
  tubeCurve(c, "paint", rollPoints, 0.010, 28);
  // Reflectors in the bumper band.
  for (const side of [-1, 1]) {
    const z = side * d.halfW * 0.50;
    addBox(c, "tailLens", [0.020, 0.032, 0.170], [faceX(z, 0.006), 0.402, z]);
  }

  // Carbon lower valance with a rolled top lip following the tail curve,
  // dark exhaust surrounds and a center rain light.
  fasciaGrid(c, "carbon", -d.halfW * 0.83, d.halfW * 0.83, 0.200, 0.368,
    (z) => faceX(z, 0.004), cols);
  const valanceLip: Vec3[] = [];
  for (let i = 0; i <= 10; i++) {
    const z = lerp(-d.halfW * 0.76, d.halfW * 0.76, i / 10);
    valanceLip.push([faceX(z, 0.014), 0.368, z]);
  }
  tubeCurve(c, "carbon", valanceLip, 0.014, 28);
  for (const side of [-1, 1]) {
    const z0 = side > 0 ? d.halfW * 0.45 : -d.halfW * 0.80;
    const z1 = side > 0 ? d.halfW * 0.80 : -d.halfW * 0.45;
    fasciaGrid(c, "matteVC", z0, z1, 0.252, 0.428,
      (z) => faceX(z, 0.008), 6, MATTE_CAVITY);
  }
  // Rain light mounted proud of the center diffuser fin, so the fin
  // edge does not slice through it from behind.
  addBox(c, "tailLens", [0.020, 0.030, 0.120], [faceX(0, 0.052), 0.255, 0]);

  // Rear corner vents on the body sides behind the rear wheels, with
  // carbon slats, tying the fascia into the haunches in three quarter.
  for (const side of [-1, 1]) {
    sidePanel(c, "matteVC", [
      [d.tailX + 0.10, 0.460],
      [d.tailX + 0.44, 0.440],
      [d.tailX + 0.48, 0.240],
      [d.tailX + 0.16, 0.220]
    ], side, (x, y) => d.sideZ(x, y) + 0.003, 1, MATTE_CAVITY);
    for (let i = 0; i < 3; i++) {
      const y = 0.295 + i * 0.058;
      addBox(c, "carbon", [0.260, 0.016, 0.016],
        [d.tailX + 0.28, y, side * (d.sideZ(d.tailX + 0.28, y) + 0.008)],
        [0, 0, -0.05]);
    }
  }

  // Diffuser: angled tray, seven large fins with a tall rear face, side
  // fences and the muffler body visible between the fins. The fins run
  // at every tier because they carry the lower rear silhouette.
  addBox(c, "matteVC", [0.36, 0.18, d.W * 0.66],
    [d.tailX + 0.32, d.ride + 0.24, 0], [0, 0, 0], 0x171a1d);
  addBox(c, "carbon", [0.62, 0.035, d.W * 0.84],
    [d.tailX + 0.18, d.ride + 0.10, 0], [0, 0, -0.32]);
  const finCount = 7;
  for (let i = 0; i < finCount; i++) {
    const z = lerp(-d.halfW * 0.695, d.halfW * 0.695, i / (finCount - 1));
    sideExtrude(c, "carbon", [
      [d.tailX + 0.52, d.ride + 0.020],
      [d.tailX - 0.055, d.ride + 0.240],
      [d.tailX - 0.055, d.ride + 0.015]
    ], z, 0.024, 0.003);
  }
  for (const side of [-1, 1]) {
    sidePanel(c, "carbon", [
      [d.tailX + 0.52, d.ride + 0.020],
      [d.tailX - 0.06, d.ride + 0.020],
      [d.tailX - 0.06, d.ride + 0.270],
      [d.tailX + 0.34, d.ride + 0.200]
    ], side, () => d.halfW * 0.815);
  }

  // Quad exhaust: large shell, polished rolled rim, dark inner wall and
  // bore set back inside the tip so the opening has depth.
  for (const tip of exhaustLayout(d, p)) {
    addCylinder(c, "exhaustMetal", tip.r, tip.r * 1.05, 0.27, "x",
      [d.tailX + 0.025, tip.y, tip.z], [0, 0, 0], 26, false,
      [1, tip.scaleY, tip.scaleZ]);
    addTorus(c, "trimVC", tip.r * 0.925, 0.012,
      [d.tailX - 0.108, tip.y, tip.z], [0, Math.PI / 2, 0],
      Math.PI * 2, [1, tip.scaleY, tip.scaleZ], 0x9aa1a8);
    addCylinder(c, "trimVC", tip.r * 0.83, tip.r * 0.72, 0.10, "x",
      [d.tailX - 0.062, tip.y, tip.z], [0, 0, 0], 22, true,
      [1, tip.scaleY, tip.scaleZ], 0x3c4248);
    const bore = new THREE.CircleGeometry(tip.r * 0.74, seg(22, 12));
    bore.applyMatrix4(new THREE.Matrix4().makeRotationY(-Math.PI / 2));
    c.add("matteVC", xform(bore, [d.tailX - 0.030, tip.y, tip.z], [0, 0, 0],
      [1, tip.scaleY, tip.scaleZ]), MATTE_CAVITY);
    if (ctx.detail) {
      addTorus(c, "trimVC", tip.r * 0.85, 0.004,
        [d.tailX - 0.100, tip.y, tip.z], [0, Math.PI / 2, 0],
        Math.PI * 2, [1, tip.scaleY, tip.scaleZ], 0x6d7fa8);
    }
  }
}

// Kaze GT wing, core geometry at every tier: thick airfoil main blade
// with a second element and Gurney strip, large sculpted endplates and
// broad swan neck fins with deck feet. The old thin blade, small
// endplates and tube mounts read as a toy spoiler from behind, and the
// second element only existed at High.
function buildKazeWing(c: Collector, ctx: Ctx): void {
  const { d } = ctx;
  const bladeY = d.deck + 0.30;
  const bladeX = d.tailX + 0.10;
  wingBlade(c, "carbon", bladeX, bladeY, 0.36, d.W * 0.93, -0.14, 1.25);
  wingBlade(c, "carbon", bladeX - 0.155, bladeY + 0.062, 0.20, d.W * 0.88, -0.34, 1.15);
  addBox(c, "carbon", [0.016, 0.050, d.W * 0.90],
    [bladeX - 0.315, bladeY + 0.125, 0], [0, 0, -0.34]);
  // Thin accent pinstripe on the main blade trailing edge.
  addBox(c, "trimVC", [0.012, 0.012, d.W * 0.94],
    [bladeX - 0.225, bladeY + 0.028, 0], [0, 0, -0.14], ctx.p.accent);
  for (const side of [-1, 1]) {
    // Large endplate with a stepped lower edge and an accent stripe on
    // the outer face.
    sideExtrude(c, "carbon", [
      [bladeX + 0.22, bladeY + 0.065],
      [bladeX - 0.24, bladeY + 0.095],
      [bladeX - 0.29, bladeY + 0.008],
      [bladeX - 0.24, bladeY - 0.085],
      [bladeX - 0.07, bladeY - 0.105],
      [bladeX + 0.15, bladeY - 0.065]
    ], side * d.W * 0.478, 0.026, 0.004);
    addBox(c, "trimVC", [0.44, 0.014, 0.010],
      [bladeX - 0.04, bladeY + 0.075, side * (d.W * 0.478 + 0.016)],
      [0, 0, 0.05], ctx.p.accent);
    // Swan neck fin: a broad extruded blade from the deck foot up and
    // back to the top of the main element, not a thin tube.
    sideExtrude(c, "carbon", [
      [d.tailX + 0.66, d.deck - 0.03],
      [d.tailX + 0.58, d.deck + 0.16],
      [bladeX + 0.20, bladeY + 0.10],
      [bladeX - 0.02, bladeY + 0.06],
      [bladeX + 0.10, bladeY - 0.02],
      [d.tailX + 0.42, d.deck + 0.08],
      [d.tailX + 0.42, d.deck - 0.03]
    ], side * d.halfW * 0.30, 0.048, 0.005);
    addEllipsoid(c, "carbon", [0.19, 0.040, 0.085],
      [d.tailX + 0.54, d.deck + 0.005, side * d.halfW * 0.30]);
    if (ctx.detail) {
      for (const dx of [-0.07, 0.07]) {
        addCylinder(c, "trimVC", 0.011, 0.011, 0.016, "y",
          [d.tailX + 0.54 + dx, d.deck + 0.032, side * d.halfW * 0.30],
          [0, 0, 0], 6, false, [1, 1, 1], TRIM_STEEL);
      }
      // Flap support struts from the endplates.
      tubeBetween(c, "trimVC",
        [bladeX - 0.10, bladeY + 0.02, side * d.W * 0.45],
        [bladeX - 0.19, bladeY + 0.095, side * d.W * 0.45],
        0.008, 8, TRIM_DARK_METAL);
    }
  }
  // Decklid base strip under the mounts.
  addBox(c, "carbon", [0.34, 0.024, d.W * 0.72],
    [d.tailX + 0.40, d.deck + 0.010, 0], [0, 0, 0.04]);
}

function buildKazeSide(c: Collector, ctx: Ctx, side: number): void {
  const { d } = ctx;
  const doorMidX = (d.doorFrontX + d.doorRearX) / 2;
  // Haunch shading: a paint highlight roll over the rear fender peak and
  // a shadow line under it sweeping into the tail, so the haunch reads
  // as a shaped muscle in rear three quarter instead of a flat flank.
  tubeCurve(c, "paint", [
    [d.rearX + 0.54, d.belt - 0.17, side * (d.sideZ(d.rearX + 0.54, d.belt - 0.17) + 0.005)],
    [d.rearX + 0.02, d.belt - 0.10, side * (d.sideZ(d.rearX + 0.02, d.belt - 0.10) + 0.007)],
    [d.tailX + 0.30, d.belt - 0.15, side * (d.sideZ(d.tailX + 0.30, d.belt - 0.15) + 0.004)]
  ], 0.013, 24);
  tubeCurve(c, "matteVC", [
    [d.rearX + 0.50, d.belt - 0.36, side * (d.sideZ(d.rearX + 0.50, d.belt - 0.36) + 0.003)],
    [d.rearX - 0.02, d.belt - 0.31, side * (d.sideZ(d.rearX - 0.02, d.belt - 0.31) + 0.004)],
    [d.tailX + 0.32, d.belt - 0.34, side * (d.sideZ(d.tailX + 0.32, d.belt - 0.34) + 0.003)]
  ], 0.008, 24, MATTE_CAVITY);
  // Door shut lines at Low, where the shared detail pass is off. Medium
  // and High already draw them in buildSides.
  if (!ctx.detail) {
    const doorTop = d.belt - 0.025;
    const doorBottom = d.ride + 0.17;
    const shut = (points: Array<[number, number]>) => {
      tubeCurve(c, "matteVC",
        points.map(([x, y]) => [x, y, side * d.sideZ(x, y)] as Vec3),
        0.0068, 14, MATTE_CAVITY);
    };
    shut([[d.doorFrontX, doorTop], [d.doorFrontX - 0.015, (doorTop + doorBottom) / 2], [d.doorFrontX - 0.05, doorBottom]]);
    shut([[d.doorRearX, doorTop], [d.doorRearX + 0.02, (doorTop + doorBottom) / 2], [d.doorRearX + 0.03, doorBottom]]);
    shut([[d.doorFrontX - 0.05, doorBottom], [doorMidX, doorBottom - 0.012], [d.doorRearX + 0.03, doorBottom]]);
  }
  // Door scallop highlight and shadow lines following the sculpted inset,
  // so the door reads as a shaped panel instead of a flat slab.
  tubeCurve(c, "paint", [
    [d.doorFrontX - 0.06, d.belt - 0.30, side * (d.sideZ(d.doorFrontX - 0.06, d.belt - 0.30) + 0.004)],
    [doorMidX, d.belt - 0.36, side * (d.sideZ(doorMidX, d.belt - 0.36) + 0.006)],
    [d.doorRearX + 0.10, d.belt - 0.26, side * (d.sideZ(d.doorRearX + 0.10, d.belt - 0.26) + 0.004)]
  ], 0.010, 22);
  tubeCurve(c, "matteVC", [
    [d.doorFrontX - 0.08, d.ride + 0.30, side * (d.sideZ(d.doorFrontX - 0.08, d.ride + 0.30) + 0.003)],
    [doorMidX, d.ride + 0.24, side * (d.sideZ(doorMidX, d.ride + 0.24) + 0.004)],
    [d.doorRearX + 0.12, d.ride + 0.34, side * (d.sideZ(d.doorRearX + 0.12, d.ride + 0.34) + 0.003)]
  ], 0.006, 22, MATTE_CAVITY);
  // Rocker shadow band and layered side skirt blade with a front flick.
  const skirtFront = d.frontX - d.archR - 0.04;
  const skirtRear = d.rearX + d.archR + 0.04;
  sidePanel(c, "matteVC", [
    [skirtFront, d.ride + 0.115],
    [skirtRear, d.ride + 0.115],
    [skirtRear, d.ride + 0.015],
    [skirtFront, d.ride + 0.015]
  ], side, (x, y) => d.sideZ(x, y) + 0.001, 1, 0x0a0c0e);
  planExtrude(c, "carbon", [
    [skirtFront + 0.10, side * d.halfW * 0.90],
    [skirtFront - 0.06, side * d.halfW * 1.005],
    [skirtRear + 0.16, side * d.halfW * 1.005],
    [skirtRear - 0.10, side * d.halfW * 0.93],
    [skirtRear - 0.02, side * d.halfW * 0.86],
    [skirtFront - 0.02, side * d.halfW * 0.86]
  ], d.ride + 0.045, 0.026, 0.004);
  sidePanel(c, "carbon", [
    [skirtFront + 0.12, d.ride + 0.03],
    [skirtFront - 0.14, d.ride + 0.03],
    [skirtFront - 0.10, d.ride + 0.17]
  ], side, () => d.halfW * 0.985);
  addBox(c, "carbon", [skirtFront - skirtRear, 0.022, 0.05],
    [(skirtFront + skirtRear) / 2, d.ride + 0.145, side * d.halfW * 0.955]);
  // Handle lever in satin metal over the shared recess, plus a keyhole cap.
  const handleX = d.doorRearX + 0.20;
  const handleY = d.belt - 0.095;
  addCapsule(c, "trimVC", 0.013, 0.115,
    [handleX + 0.01, handleY + 0.004, side * (d.sideZ(handleX, handleY) + 0.020)],
    [0, 0, Math.PI / 2], [1, 1, 0.55], TRIM_SATIN);
  // Fender vent extra slats and a lower brake duct outlet behind the
  // front wheel, with vanes inside a dark mouth.
  const vx = d.frontX - d.archR - 0.20;
  for (let i = 0; i < 2; i++) {
    const y = d.belt - 0.44 - i * 0.075;
    addBox(c, "carbon", [0.20, 0.015, 0.014],
      [vx - 0.04, y, side * (d.sideZ(vx, y) + 0.006)], [0, 0, -0.10]);
  }
  const ductX = d.frontX - d.archR - 0.22;
  sidePanel(c, "matteVC", [
    [ductX + 0.13, d.ride + 0.34],
    [ductX - 0.13, d.ride + 0.34],
    [ductX - 0.16, d.ride + 0.17],
    [ductX + 0.10, d.ride + 0.17]
  ], side, (x, y) => d.sideZ(x, y) + 0.004, 1, MATTE_CAVITY);
  if (ctx.detail) {
    for (let i = 0; i < 3; i++) {
      const y = d.ride + 0.205 + i * 0.05;
      addBox(c, "trimVC", [0.22, 0.012, 0.012],
        [ductX - 0.01, y, side * (d.sideZ(ductX, y) + 0.008)], [0, 0, 0.08], TRIM_DARK_METAL);
    }
  }
  // Rear haunch outlet slats over the shared dark panel.
  const rx = d.rearX + d.archR + 0.16;
  for (let i = 0; i < 3; i++) {
    const y = d.belt - 0.30 - i * 0.085;
    addBox(c, "carbon", [0.18, 0.016, 0.014],
      [rx, y, side * (d.sideZ(rx, y) + 0.007)], [0, 0, 0.06]);
  }
  // Fuel door disc with ring and hinge tick on the right rear fender.
  if (side > 0 && ctx.detail) {
    const fuelX = d.rearX + 0.44;
    const fuelY = d.belt - 0.05;
    const fuelZ = d.sideZ(fuelX, fuelY) + 0.004;
    const disc = new THREE.CircleGeometry(0.052, seg(28, 14));
    c.add("paint", xform(disc, [fuelX, fuelY, fuelZ]));
    addTorus(c, "matteVC", 0.055, 0.005, [fuelX, fuelY, fuelZ + 0.002],
      [0.18, 0, 0], Math.PI * 2, [1, 1, 1], MATTE_CAVITY);
    addBox(c, "matteVC", [0.030, 0.008, 0.006],
      [fuelX + 0.045, fuelY, fuelZ + 0.004], [0, 0, 0], MATTE_CAVITY);
  }
  // Underfloor edge and sill jack points, visible in low chase shots.
  addBox(c, "matteVC", [skirtFront - skirtRear + 0.5, 0.03, 0.10],
    [(skirtFront + skirtRear) / 2, d.ride - 0.015, side * d.halfW * 0.82],
    [0, 0, 0], MATTE_CAVITY);
}

function buildKazeTop(c: Collector, ctx: Ctx): void {
  const { d } = ctx;
  const hoodFrontX = d.noseX - 0.42;
  const hoodRearX = d.cabinFrontX + 0.06;
  // Center power bulge between the hood vents, with crease tubes along its
  // edges. The strip fades into the hood at both ends and both sides.
  const rows: Array<{ x: number; halfWidth: number }> = [];
  const steps = 12;
  for (let i = 0; i <= steps; i++) {
    const t = i / steps;
    rows.push({
      x: lerp(hoodRearX - 0.04, hoodFrontX + 0.10, t),
      halfWidth: d.halfW * 0.345 * (0.72 + 0.28 * Math.sin(Math.PI * clamp(t, 0, 1)))
    });
  }
  c.add("paint", stripGeometry(rows, (x, f) => {
    const t = clamp((x - hoodRearX + 0.04) / Math.max(0.2, hoodFrontX - hoodRearX + 0.14), 0, 1);
    const lift = 0.034 * Math.pow(Math.sin(Math.PI * t), 0.75) * (1 - Math.pow(Math.abs(f), 2.4));
    return hoodYAt(ctx, x, f * 0.345) + 0.003 + lift;
  }, 20));
  for (const side of [-1, 1]) {
    const points: Vec3[] = [];
    for (let i = 0; i <= 6; i++) {
      const t = i / 6;
      const x = lerp(hoodRearX, hoodFrontX + 0.06, t);
      const z = side * d.halfW * 0.345 * (0.72 + 0.28 * Math.sin(Math.PI * t));
      points.push([x, hoodYAt(ctx, x, z / d.halfW) + 0.006, z]);
    }
    tubeCurve(c, "paint", points, 0.008, 22);
    // Vent recess frame, mesh floor and two extra louver slats per side.
    const cx = lerp(hoodRearX, hoodFrontX, 0.52);
    const cz = side * d.halfW * 0.42;
    planPanel(c, "grille", [
      [cx + 0.27, cz - side * 0.135], [cx + 0.27, cz + side * 0.135],
      [cx - 0.27, cz + side * 0.155], [cx - 0.27, cz - side * 0.155]
    ], (x, z) => hoodYAt(ctx, x, z / d.halfW) + 0.002, 2.4);
    for (const edge of [-1, 1]) {
      tubeBetween(c, "trimVC",
        [cx + 0.30, hoodYAt(ctx, cx + 0.30, (cz + edge * side * 0.16) / d.halfW) + 0.008, cz + edge * side * 0.16],
        [cx - 0.30, hoodYAt(ctx, cx - 0.30, (cz + edge * side * 0.18) / d.halfW) + 0.008, cz + edge * side * 0.18],
        0.009, 8, TRIM_GLOSS);
    }
    for (let i = 0; i < 2; i++) {
      const x = cx - 0.335 - i * 0.115;
      addBox(c, "carbon", [0.050, 0.015, 0.29],
        [x, hoodYAt(ctx, x, cz / d.halfW) + 0.009, cz], [0, 0, 0.42]);
    }
  }
  // Cowl panel at the windshield base with wiper park recesses.
  planPanel(c, "matteVC", [
    [d.cabinFrontX + 0.24, -d.cabinHalfW * 0.88],
    [d.cabinFrontX + 0.24, d.cabinHalfW * 0.88],
    [d.cabinFrontX - 0.02, d.cabinHalfW * 0.80],
    [d.cabinFrontX - 0.02, -d.cabinHalfW * 0.80]
  ], (x, z) => hoodYAt(ctx, x, z / d.halfW) + 0.010, 1, MATTE_SOFT);
  for (const side of [-1, 1]) {
    addBox(c, "matteVC", [0.16, 0.014, 0.30],
      [d.cabinFrontX + 0.08, d.cowl + 0.018, side * d.cabinHalfW * 0.42],
      [0, 0, 0.10], MATTE_CAVITY);
  }
  // Rear deck panel with crown and crease lines, under the wing mounts.
  const deckRows: Array<{ x: number; halfWidth: number }> = [];
  for (let i = 0; i <= 8; i++) {
    const t = i / 8;
    deckRows.push({
      x: lerp(d.tailX + 0.16, d.cabinRearX - 0.02, t),
      halfWidth: d.halfW * (0.66 + 0.08 * Math.sin(Math.PI * t))
    });
  }
  c.add("paint", stripGeometry(deckRows, (x, f) => {
    return d.topYAt(x) + 0.006 + 0.012 * (1 - Math.pow(Math.abs(f), 2.2));
  }, 18));
  for (const side of [-1, 1]) {
    const points: Vec3[] = [];
    for (let i = 0; i <= 5; i++) {
      const x = lerp(d.tailX + 0.20, d.cabinRearX - 0.06, i / 5);
      points.push([x, d.topYAt(x) + 0.014, side * d.halfW * 0.68]);
    }
    tubeCurve(c, "paint", points, 0.0075, 18);
  }
}

// Cabin seals, pillar overlays, mirror hardware and rear glass detail.
// Runs in the cabin collector so hood and cockpit views hide it together
// with the greenhouse.
function buildKazeCabin(c: Collector, ctx: Ctx): void {
  const { d } = ctx;
  for (const side of [-1, 1]) {
    // Thick glass seal following the side glass perimeter, under the trim
    // rail the shared builder draws.
    tubeCurve(c, "matteVC", [
      [d.cabinFrontX - 0.05, d.cowl - 0.02, side * d.cabinHalfW * 0.88],
      [d.roofFrontX + 0.03, d.roof - 0.055, side * d.cabinHalfW * 0.80],
      [(d.roofRearX + d.roofFrontX) / 2, d.roof - 0.045, side * d.cabinHalfW * 0.82],
      [d.roofRearX - 0.01, d.roof - 0.06, side * d.cabinHalfW * 0.80],
      [d.cabinRearX + 0.10, d.belt + 0.06, side * d.cabinHalfW * 0.94]
    ], 0.016, 30, MATTE_SOFT);
    tubeCurve(c, "matteVC", [
      [d.cabinRearX + 0.08, d.belt + 0.005, side * d.cabinHalfW * 0.98],
      [(d.cabinRearX + d.cabinFrontX) / 2, d.belt - 0.005, side * d.cabinHalfW * 1.01],
      [d.cabinFrontX - 0.06, d.cowl - 0.05, side * d.cabinHalfW * 0.90]
    ], 0.015, 22, MATTE_SOFT);
    // Gloss B pillar overlay and a C pillar crease line.
    const bX = lerp(d.roofRearX, d.roofFrontX, 0.36);
    beamBetween(c, "trimVC",
      [bX, d.belt - 0.01, side * d.cabinHalfW * 1.005],
      [bX - 0.03, d.roof - 0.055, side * d.cabinHalfW * 0.855],
      0.058, 0.020, [0, 0, 1], TRIM_GLOSS);
    tubeCurve(c, "paint", [
      [d.roofRearX + 0.02, d.roof - 0.07, side * d.cabinHalfW * 0.84],
      [lerp(d.roofRearX, d.cabinRearX, 0.55), lerp(d.roof, d.belt, 0.55), side * d.cabinHalfW * 0.97],
      [d.cabinRearX + 0.06, d.belt + 0.03, side * d.cabinHalfW * 1.0]
    ], 0.009, 16);
    // C pillar rear glass seal following the glass edge down to the deck.
    tubeCurve(c, "matteVC", [
      [d.roofRearX - 0.01, d.roof - 0.06, side * d.cabinHalfW * 0.80],
      [lerp(d.roofRearX, d.cabinRearX, 0.55), lerp(d.roof, d.belt, 0.55), side * d.cabinHalfW * 0.93],
      [d.cabinRearX + 0.05, d.belt + 0.05, side * d.cabinHalfW * 0.96]
    ], 0.015, 18, MATTE_SOFT);
    if (ctx.detail) {
    // Mirror carbon cap, twin stalk, segmented indicator and glass frame.
    const housingX = d.cabinFrontX - 0.10;
    const housingY = d.belt + 0.17;
    const housingZ = side * (d.cabinHalfW + 0.135);
    addEllipsoid(c, "carbon", [0.082, 0.046, 0.112],
      [housingX + 0.012, housingY + 0.014, housingZ], [0, -side * 0.18, 0]);
    tubeBetween(c, "trimVC",
      [d.cabinFrontX - 0.20, d.belt + 0.015, side * d.halfW * 0.885],
      [housingX - 0.03, housingY - 0.055, housingZ - side * 0.075],
      0.011, 8, TRIM_GLOSS);
    addEllipsoid(c, "trimVC", [0.045, 0.030, 0.055],
      [d.cabinFrontX - 0.17, d.belt + 0.035, side * d.halfW * 0.90],
      [0, 0, 0], TRIM_GLOSS);
    for (let i = 0; i < 3; i++) {
      addBox(c, "trimVC", [0.016, 0.014, 0.052],
        [housingX + 0.082, housingY - 0.014, housingZ + side * (i - 1) * 0.058],
        [0, -side * 0.18, 0], TRIM_AMBER);
    }
    addTorus(c, "trimVC", 0.098, 0.007,
      [housingX - 0.084, housingY, housingZ], [0, Math.PI / 2 - side * 0.18, 0],
      Math.PI * 2, [1, 0.52, 1.06], TRIM_GLOSS);
    }
    // Roof edge rail in carbon over the roof skin shoulder, framing the
    // carbon roof panel against the glass at every tier.
    tubeCurve(c, "carbon", [
      [d.roofFrontX + 0.03, d.roof - 0.030, side * d.cabinHalfW * 0.76],
      [(d.roofRearX + d.roofFrontX) / 2, d.roof - 0.022, side * d.cabinHalfW * 0.78],
      [d.roofRearX - 0.02, d.roof - 0.034, side * d.cabinHalfW * 0.76]
    ], 0.011, 18);
  }
  // Windshield header panel, rear glass seal and defroster lines just
  // inside the rear glass.
  addBox(c, "carbon", [0.10, 0.035, d.cabinHalfW * 1.52],
    [d.roofFrontX + 0.055, d.roof - 0.028, 0], [0, 0, -0.22]);
  tubeBetween(c, "matteVC",
    [d.roofRearX - 0.02, d.roof - 0.035, -d.cabinHalfW * 0.72],
    [d.roofRearX - 0.02, d.roof - 0.035, d.cabinHalfW * 0.72],
    0.013, 10, MATTE_SOFT);
  tubeBetween(c, "matteVC",
    [d.cabinRearX + 0.04, d.belt + 0.075, -d.cabinHalfW * 0.62],
    [d.cabinRearX + 0.04, d.belt + 0.075, d.cabinHalfW * 0.62],
    0.014, 10, MATTE_SOFT);
  for (let i = 0; ctx.detail && i < 5; i++) {
    const t = 0.22 + i * 0.16;
    const x = lerp(d.roofRearX, d.cabinRearX + 0.06, t);
    const y = lerp(d.roof - 0.045, d.belt + 0.09, t) - 0.012;
    const half = d.cabinHalfW * lerp(0.62, 0.50, t);
    tubeBetween(c, "matteVC", [x, y, -half], [x, y, half], 0.0032, 6, 0x2a2e33);
  }
  // Antenna base fairing under the shared fin.
  addEllipsoid(c, "carbon", [0.13, 0.022, 0.045],
    [d.roofRearX + 0.075, d.roof + 0.008, 0]);
  // Wiper arm joints and blade spines over the shared wipers, hero only.
  for (const side of ctx.hero ? [-1, 1] : []) {
    const z0 = side * d.cabinHalfW * 0.30;
    const z1 = side * d.cabinHalfW * 0.72;
    addCylinder(c, "trimVC", 0.020, 0.024, 0.030, "y",
      [d.cabinFrontX - 0.02, d.cowl + 0.035, side * d.cabinHalfW * 0.14],
      [0, 0, 0], 12, false, [1, 1, 1], TRIM_GLOSS);
    beamBetween(c, "matteVC",
      [d.cabinFrontX - 0.045, d.cowl + 0.055, z0],
      [d.cabinFrontX - 0.315, d.cowl + 0.255, z1],
      0.022, 0.010, [1, 0, 0], MATTE_SOFT);
    for (let i = 1; i <= 3; i++) {
      const t = i / 4;
      addBox(c, "trimVC", [0.018, 0.012, 0.030],
        [lerp(d.cabinFrontX - 0.045, d.cabinFrontX - 0.315, t),
          lerp(d.cowl + 0.055, d.cowl + 0.255, t) + 0.008,
          lerp(z0, z1, t)],
        [0, 0, 0.6], TRIM_DARK_METAL);
    }
  }
}

// Cockpit layering on top of the shared interior: stitching, vent slats,
// dial rings, screen bezel, console hardware, harness straps, parcel shelf
// and door card layers. Colors stay charcoal with satin accents.
function buildKazeInterior(c: Collector, ctx: Ctx): void {
  const { d } = ctx;
  const dashX = d.cabinFrontX - 0.27;
  const seatX = (d.roofFrontX + d.roofRearX) / 2 - 0.04;
  const cabinW = d.cabinHalfW;
  // Dash stitching lines and a satin trim blade under the screens.
  for (const dy of [0.055, -0.115]) {
    tubeCurve(c, "trimVC", [
      [dashX - 0.245, d.belt + dy, -cabinW * 0.82],
      [dashX - 0.275, d.belt + dy - 0.012, 0],
      [dashX - 0.245, d.belt + dy, cabinW * 0.82]
    ], 0.0032, 18, 0x767d85);
  }
  addBox(c, "trimVC", [0.016, 0.020, cabinW * 1.62],
    [dashX - 0.258, d.belt - 0.145, 0], [0, 0, -0.10], TRIM_SATIN);
  // Vent slats inside each shared vent housing.
  for (const z of [-0.62, -0.14, 0.20, 0.62]) {
    for (let i = 0; i < 3; i++) {
      addBox(c, "trimVC", [0.010, 0.007, 0.135],
        [dashX - 0.256, d.belt - 0.072 + i * 0.017, z * cabinW],
        [0, 0, -0.12], 0x565d64);
    }
    addBox(c, "trimVC", [0.012, 0.030, 0.014],
      [dashX - 0.260, d.belt - 0.055, z * cabinW], [0, 0, -0.12], TRIM_SATIN);
  }
  // Instrument dial rings and needles over the cluster screen.
  for (const dz of [-0.078, 0.078]) {
    addCylinder(c, "trimVC", 0.046, 0.046, 0.012, "x",
      [dashX - 0.258, d.belt + 0.022, -0.38 + dz], [0, 0, 0], 24, true,
      [1, 1, 1], 0x3c4249);
    addBox(c, "trimVC", [0.008, 0.036, 0.006],
      [dashX - 0.262, d.belt + 0.032, -0.38 + dz], [0.7, 0, 0], ctx.p.accent);
  }
  // Center screen gloss bezel frame.
  addBox(c, "trimVC", [0.014, 0.016, 0.37], [dashX - 0.232, d.belt + 0.118, 0.02],
    [0, 0, -0.16], TRIM_GLOSS);
  addBox(c, "trimVC", [0.014, 0.016, 0.37], [dashX - 0.200, d.belt - 0.078, 0.02],
    [0, 0, -0.16], TRIM_GLOSS);
  // Console side trim, dial knurl ticks, shifter boot and buttons.
  for (const side of [-1, 1]) {
    tubeCurve(c, "trimVC", [
      [dashX - 0.18, 0.625, side * 0.145],
      [dashX - 0.62, 0.640, side * 0.150],
      [dashX - 1.05, 0.630, side * 0.140]
    ], 0.006, 16, TRIM_SATIN);
  }
  for (let i = 0; i < 10; i++) {
    const a = (i / 10) * Math.PI * 2;
    addBox(c, "trimVC", [0.010, 0.020, 0.010],
      [dashX - 0.40 + Math.cos(a) * 0.040, 0.662, 0.085 + Math.sin(a) * 0.040],
      [0, -a, 0], TRIM_SATIN);
  }
  addCylinder(c, "matteVC", 0.030, 0.058, 0.075, "y",
    [dashX - 0.58, 0.678, 0], [0, 0, 0], 16, false, [1, 1, 1], MATTE_CLOTH);
  addTorus(c, "trimVC", 0.034, 0.005, [dashX - 0.58, 0.718, 0],
    [Math.PI / 2, 0, 0], Math.PI * 2, [1, 1, 1], TRIM_SATIN);
  for (let i = 0; i < 4; i++) {
    addBox(c, "trimVC", [0.055, 0.010, 0.032],
      [dashX - 0.30 - i * 0.001, 0.648, -0.075 + i * 0.050],
      [0, 0, 0.03], TRIM_GLOSS);
  }
  // Seat harness straps, buckles, headrest posts and bolster piping.
  for (const side of [-1, 1]) {
    const z = side * 0.38;
    for (const strapSide of [-1, 1]) {
      addBox(c, "matteVC", [0.018, 0.52, 0.062],
        [seatX - 0.190, 0.86, z + strapSide * 0.105], [0, 0, 0.27], 0x23262b);
      addBox(c, "trimVC", [0.014, 0.055, 0.066],
        [seatX - 0.145, 0.66, z + strapSide * 0.105], [0, 0, 0.27], TRIM_SATIN);
    }
    addBox(c, "trimVC", [0.020, 0.045, 0.075],
      [seatX - 0.155, 0.60, z], [0, 0, 0.2], TRIM_DARK_METAL);
    for (const postSide of [-1, 1]) {
      tubeBetween(c, "trimVC",
        [seatX - 0.40, 1.02, z + postSide * 0.07],
        [seatX - 0.435, 1.10, z + postSide * 0.07],
        0.008, 8, TRIM_STEEL);
    }
    tubeCurve(c, "trimVC", [
      [seatX + 0.24, 0.60, z + side * 0.27],
      [seatX - 0.05, 0.62, z + side * 0.30],
      [seatX - 0.30, 0.78, z + side * 0.29],
      [seatX - 0.40, 1.05, z + side * 0.24]
    ], 0.0045, 18, ctx.p.accent);
    // Door card upper trim, pocket and speaker grille dots.
    addBox(c, "trimVC", [0.95, 0.022, 0.030],
      [(d.doorFrontX + d.doorRearX) / 2, d.belt - 0.115, side * cabinW * 0.945],
      [0, 0, 0], TRIM_SATIN);
    addBox(c, "matteVC", [0.70, 0.13, 0.035],
      [(d.doorFrontX + d.doorRearX) / 2 - 0.05, 0.55, side * cabinW * 0.94],
      [0, 0, 0], MATTE_SOFT);
    for (let i = 0; i < 7; i++) {
      const a = (i / 7) * Math.PI * 2;
      addCylinder(c, "matteVC", 0.006, 0.006, 0.010, "z",
        [d.doorFrontX - 0.22 + Math.cos(a) * 0.045, 0.58 + Math.sin(a) * 0.045,
          side * cabinW * 0.962],
        [0, 0, 0], 8, false, [1, 1, 1], MATTE_CAVITY);
    }
  }
  // Parcel shelf behind the rear bench so the view through the rear glass
  // is dark trim and seat backs, not a bright bench top.
  addBox(c, "matteVC", [0.52, 0.028, cabinW * 1.58],
    [d.cabinRearX + 0.30, d.belt + 0.015, 0], [0, 0, 0.04], 0x15171b);
  addBox(c, "matteVC", [0.06, 0.10, cabinW * 1.50],
    [d.cabinRearX + 0.08, d.belt - 0.04, 0], [0, 0, 0], MATTE_CLOTH);
  // Pedal pads with rubber grip strips.
  for (const [z, h] of [[-0.30, 0.16], [-0.46, 0.13]] as const) {
    addBox(c, "trimVC", [0.012, h, 0.075], [dashX - 0.125, 0.345, z],
      [0, 0, -0.45], TRIM_SATIN);
    for (let i = 0; i < 3; i++) {
      addBox(c, "matteVC", [0.008, 0.016, 0.065],
        [dashX - 0.135 - i * 0.018, 0.30 + i * 0.045, z],
        [0, 0, -0.45], MATTE_CAVITY);
    }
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
  if (ctx.fine) {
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
    for (const f of ctx.fine ? [-0.34, -0.13, 0.13, 0.34] : []) {
      const z = f * d.W;
      const dot = new THREE.CircleGeometry(0.013, 10);
      dot.applyMatrix4(new THREE.Matrix4().makeRotationY(Math.PI / 2));
      c.add("matte", xform(dot, [noseCurve(z) + 0.004, d.ride + 0.30, z]));
    }
    if (p.canards >= 2 && ctx.fine) {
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
  const splitFront = d.noseX + 0.04 * p.splitter;
  planExtrude(c, "matte", [
    [splitFront, 0],
    [d.noseX + 0.02, d.halfW * 0.88],
    [d.noseX - 0.52, d.halfW * 0.94],
    [d.noseX - 0.78, d.halfW * 0.72],
    [d.noseX - 0.78, -d.halfW * 0.72],
    [d.noseX - 0.52, -d.halfW * 0.94],
    [d.noseX + 0.02, -d.halfW * 0.88]
  ], d.ride + 0.015, 0.022);
  for (const side of [-1, 1]) {
    sidePanel(c, "matte", [
      [splitFront - 0.04, d.ride + 0.01],
      [d.noseX - 0.34, d.ride + 0.01],
      [d.noseX - 0.30, d.ride + 0.09]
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
  if (ctx.kaze && ctx.hero) buildKazeFront(c, ctx);
}

function buildHeadlight(c: Collector, ctx: Ctx, side: number): void {
  const { d, p } = ctx;
  const lightY = d.noseTop - (p.head === "angular" ? 0.075 : 0.058);
  const lightZ = d.halfW * 0.64;
  const wrap = -side * (p.head === "swept" ? 0.58 : p.head === "angular" ? 0.48 : 0.42);
  const tilt = p.head === "swept" ? -side * 0.13 : p.head === "angular" ? -side * 0.10 : -side * 0.04;
  const housingRadii: Vec3 = p.head === "slim" ? [0.23, 0.042, 0.20]
    : p.head === "swept" ? [0.24, 0.048, 0.20]
    : p.head === "angular" ? [0.23, 0.055, 0.19]
    : [0.24, 0.056, 0.19];
  addEllipsoid(c, "black", housingRadii,
    [d.noseX - 0.17, lightY, side * lightZ], [tilt, wrap * 0.55, 0]);

  // Projector barrels with chrome rings and emissive lenses.
  const projectors: Array<{ dz: number; r: number; dy: number }> =
    p.head === "twin" ? [{ dz: -0.15, r: 0.052, dy: 0.005 }, { dz: 0.01, r: 0.052, dy: 0.012 }, { dz: 0.16, r: 0.036, dy: 0.02 }]
    : p.head === "slim" ? [{ dz: -0.13, r: 0.038, dy: 0 }, { dz: 0.04, r: 0.038, dy: 0.006 }, { dz: 0.18, r: 0.028, dy: 0.012 }]
    : p.head === "swept" ? [{ dz: -0.08, r: 0.046, dy: -0.004 }, { dz: 0.10, r: 0.034, dy: 0.022 }]
    : [{ dz: -0.12, r: 0.044, dy: 0.018 }, { dz: 0.05, r: 0.044, dy: -0.014 }, { dz: 0.19, r: 0.030, dy: 0.010 }];
  for (const proj of projectors) {
    const z = side * (lightZ + proj.dz);
    const x = d.noseX - 0.05 - Math.max(0, proj.dz) * 0.62 + Math.min(0, proj.dz) * 0.10;
    const y = lightY + proj.dy + proj.dz * (p.head === "swept" ? 0.16 : 0.05);
    addCylinder(c, "darkMetal", proj.r * 1.12, proj.r * 1.12, 0.075, "x", [x - 0.02, y, z], [0, 0, 0], 16);
    addTorus(c, "chrome", proj.r, 0.005, [x + 0.018, y, z], [0, Math.PI / 2, 0]);
    addEllipsoid(c, "headLens", [0.026, proj.r * 0.84, proj.r * 0.84], [x + 0.02, y, z]);
    ctx.glowPoints.push([x + 0.075, y, z]);
  }

  // Daytime running light signature, distinct per car, wrapping the corner.
  const drlY = lightY - housingRadii[1] * 0.72;
  const sweep = p.head === "swept" ? 0.16 : p.head === "angular" ? 0.10 : 0.045;
  const main: Vec3[] = [
    [d.noseX - 0.01, drlY, side * d.halfW * 0.36],
    [d.noseX - 0.03, drlY + sweep * 0.25, side * d.halfW * 0.58],
    [d.noseX - 0.10, drlY + sweep * 0.7, side * d.halfW * 0.78],
    [d.noseX - 0.27, drlY + sweep, side * d.halfW * 0.92]
  ];
  tubeCurve(c, "drl", main, 0.008, 24);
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
    [housingRadii[0] * 0.86, housingRadii[1] * 0.96, housingRadii[2] * 0.96],
    [d.noseX - 0.15, lightY, side * lightZ], [tilt, wrap * 0.55, 0]);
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
  if (ctx.kaze) {
    buildKazeRear(c, ctx);
    buildWing(c, ctx);
    return;
  }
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
    // The hero car draws its own recessed emblem and plate in buildKazeRear.
    if (ctx.fine && !ctx.kaze) {
      fasciaPanel(c, "chrome", ellipsePoints(0, tailY + 0.16, 0.042, 0.042, 18), -1,
        () => d.tailX - 0.03);
    }
    fasciaPanel(c, "black", roundedRectPoints(0, tailY - 0.27, 0.50, 0.15, 0.02), -1,
      (z) => tailCurve(z) - 0.004);
    fasciaPanel(c, "plate", roundedRectPoints(0, tailY - 0.27, 0.46, 0.125, 0.015), -1,
      (z) => tailCurve(z) - 0.012);
    if (ctx.fine) {
      addBox(c, "reverseLens", [0.02, 0.016, 0.20], [d.tailX - 0.035, tailY - 0.185, 0]);
      const cam = new THREE.CircleGeometry(0.014, 10);
      cam.applyMatrix4(new THREE.Matrix4().makeRotationY(-Math.PI / 2));
      c.add("matte", xform(cam, [d.tailX - 0.04, tailY - 0.16, 0]));
    }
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
    addTorus(c, ctx.hero ? "chrome" : p.exhaust === "quad" ? "accent" : "chrome", tip.r * 0.98, 0.009,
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
  chord: number, span: number, tilt: number, thickness = 1
): void {
  // Airfoil-ish side profile extruded across the span, then tilted.
  const half = chord / 2;
  const profile: Array<[number, number]> = [
    [half, 0.004], [half * 0.45, 0.020], [-half * 0.35, 0.026],
    [-half, 0.012], [-half, -0.010], [-half * 0.2, -0.020],
    [half * 0.55, -0.014]
  ].map(([x, yy]) => [x, yy * thickness] as [number, number]);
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
  if (p.wing === "gt" && ctx.kaze) {
    buildKazeWing(c, ctx);
  } else if (p.wing === "gt") {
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
    if (ctx.fine) {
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
      const liner = new THREE.TorusGeometry(d.archR - 0.018, 0.020, seg(8, 5), seg(30, 14), linerArc);
      liner.applyMatrix4(new THREE.Matrix4().makeRotationZ((Math.PI - linerArc) / 2));
      c.add("matte", xform(liner, [wheelX, d.wheelR, side * archDiscZ],
        [0, 0, 0], [1, 1, 0.6]));
      if (ctx.kaze) {
        buildKazeArch(c, ctx, side, wheelX, wheelX === d.rearX);
      } else {
        const arc = Math.PI * 1.18;
        const lip = new THREE.TorusGeometry(d.archR + 0.006, p.archLip, seg(10, 6), seg(36, 16), arc);
        lip.applyMatrix4(new THREE.Matrix4().makeRotationZ((Math.PI - arc) / 2));
        c.add("paint", xform(lip, [wheelX, d.wheelR, side * d.halfW * 0.998],
          [0, 0, 0], [1, 1, 0.55]));
      }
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
    if (ctx.detail && !ctx.kaze && (p.wing === "gt" || p.wing === "active")) {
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
      tubeCurve(c, "paint", [
        [d.frontX - 0.34, d.ride + 0.32, side * d.sideZ(d.frontX - 0.34, d.ride + 0.32)],
        [(d.doorFrontX + d.doorRearX) / 2, d.ride + 0.25, side * d.sideZ((d.doorFrontX + d.doorRearX) / 2, d.ride + 0.25)],
        [d.rearX + 0.44, d.ride + 0.38, side * d.sideZ(d.rearX + 0.44, d.ride + 0.38)]
      ], 0.006, 24);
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
    if (ctx.kaze && ctx.hero) buildKazeSide(c, ctx, side);

    if (!ctx.detail) continue;
    // Door shut lines, flush handle and keyhole.
    const doorTop = d.belt - 0.025;
    const doorBottom = d.ride + 0.17;
    const shut = (points: Array<[number, number]>) => {
      tubeCurve(c, "matteVC",
        points.map(([x, y]) => [x, y, side * d.sideZ(x, y)] as Vec3), 0.0038, 16, MATTE_CAVITY);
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
    if (ctx.fine) {
      const keyhole = new THREE.CircleGeometry(0.009, 8);
      if (side < 0) keyhole.applyMatrix4(new THREE.Matrix4().makeRotationY(Math.PI));
      c.add("chrome", xform(keyhole,
        [handleX - 0.16, handleY, side * (d.sideZ(handleX - 0.16, handleY) + 0.003)]));
    }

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
      [vx + 0.08, d.belt - 0.24],
      [vx - 0.10, d.belt - 0.27],
      [vx - 0.13, d.ride + 0.42],
      [vx + 0.05, d.ride + 0.41]
    ], side, (x, y) => d.sideZ(x, y) + 0.003);
    for (let i = 0; i < 2; i++) {
      const y = d.belt - 0.33 - i * 0.08;
      addBox(c, "carbon", [0.17, 0.014, 0.012],
        [vx - 0.02, y, side * (d.sideZ(vx, y) + 0.006)], [0, 0, -0.08]);
    }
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
  if (ctx.kaze && ctx.hero) buildKazeTop(c, ctx);
}

// ---------------------------------------------------------------------------
// Interior: dash, screens, console, sport seats, door cards, steering wheel
// ---------------------------------------------------------------------------

function buildInterior(c: Collector, ctx: Ctx): THREE.Group {
  const { d, p } = ctx;
  const dashX = d.cabinFrontX - 0.27;
  const seatX = (d.roofFrontX + d.roofRearX) / 2 - 0.04;
  const cabinW = d.cabinHalfW;

  if (ctx.lod === 2) {
    // Low tier cockpit minimum: floor, dash shell, both screens, console
    // and seat backs, so cockpit view still frames correctly at distance.
    // The steering wheel below is shared with the full interior.
    addBox(c, "interior", [d.cabinFrontX - d.cabinRearX + 0.5, 0.06, cabinW * 1.9],
      [(d.cabinFrontX + d.cabinRearX) / 2, 0.42, 0]);
    addEllipsoid(c, "interior", [0.30, 0.17, cabinW * 0.94], [dashX, d.belt - 0.06, 0]);
    addEllipsoid(c, "interior", [0.34, 0.060, cabinW * 0.96], [dashX + 0.04, d.belt + 0.030, 0]);
    addBox(c, "screen", [0.018, 0.185, 0.34], [dashX - 0.222, d.belt + 0.020, 0.02], [0, 0, -0.16]);
    addBox(c, "screen", [0.02, 0.125, 0.30], [dashX - 0.24, d.belt + 0.020, -0.38], [0, 0, -0.22]);
    addBox(c, "carbon", [0.98, 0.035, 0.27], [dashX - 0.62, 0.635, 0], [0, 0, 0.03]);
    for (const side of [-1, 1]) {
      const z = side * 0.38;
      addEllipsoid(c, "seat", [0.31, 0.095, 0.27], [seatX, 0.535, z]);
      addEllipsoid(c, "seat", [0.115, 0.44, 0.285], [seatX - 0.315, 0.86, z], [0, 0, 0.27]);
      addEllipsoid(c, "seat", [0.09, 0.135, 0.175],
        [seatX - 0.435, 1.15 * (d.roof / 1.3), z], [0, 0, 0.22]);
    }
  } else {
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
  tubeCurve(c, ctx.kaze ? "carbon" : "accent", [
    [dashX - 0.24, d.belt - 0.13, -cabinW * 0.85],
    [dashX - 0.27, d.belt - 0.145, 0],
    [dashX - 0.24, d.belt - 0.13, cabinW * 0.85]
  ], 0.008, 16);
  addBox(c, "interior", [0.04, 0.20, cabinW * 0.72], [dashX - 0.20, d.belt - 0.27, cabinW * 0.42], [0, 0, -0.08]);

  // Console top, shifter, dial, cupholders and armrest.
  addBox(c, "carbon", [0.98, 0.035, 0.27], [dashX - 0.62, 0.635, 0], [0, 0, 0.03]);
  addCylinder(c, "interior", 0.045, 0.065, 0.09, "y", [dashX - 0.58, 0.685, 0], [0, 0, 0], 14);
  addEllipsoid(c, ctx.kaze ? "darkMetal" : "accent", [0.035, 0.045, 0.035], [dashX - 0.58, 0.755, 0]);
  addCylinder(c, "darkMetal", 0.038, 0.038, 0.025, "y", [dashX - 0.40, 0.66, 0.085], [0, 0, 0], 18);
  for (const dx of ctx.fine ? [-0.86, -1.02] : []) {
    const cup = new THREE.CircleGeometry(0.042, 16);
    cup.applyMatrix4(new THREE.Matrix4().makeRotationX(-Math.PI / 2));
    c.add("matte", xform(cup, [dashX + dx, 0.655, 0]));
  }
  addBox(c, "seat", [0.42, 0.09, 0.26], [dashX - 1.18, 0.66, 0], [0, 0, 0.02]);

  // Pedals and footrest.
  if (ctx.fine) {
    addBox(c, "darkMetal", [0.03, 0.16, 0.09], [dashX - 0.10, 0.34, -0.30], [0, 0, -0.45]);
    addBox(c, "darkMetal", [0.03, 0.13, 0.07], [dashX - 0.10, 0.33, -0.46], [0, 0, -0.45]);
    addBox(c, "darkMetal", [0.03, 0.18, 0.10], [dashX - 0.08, 0.36, -0.62], [0, 0, -0.40]);
  }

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
    if (ctx.kaze) {
      // Charcoal insert so the seats stay quiet through the rear glass.
      addEllipsoid(c, "matteVC", [0.045, 0.30, 0.13], [seatX - 0.225, 0.84, z],
        [0, 0, 0.27], 0x26292f);
      tubeCurve(c, "trimVC", [
        [seatX - 0.185, 1.08, z - 0.115],
        [seatX - 0.165, 0.84, z - 0.13],
        [seatX - 0.185, 0.60, z - 0.115]
      ], 0.004, 14, p.accent);
      tubeCurve(c, "trimVC", [
        [seatX - 0.185, 1.08, z + 0.115],
        [seatX - 0.165, 0.84, z + 0.13],
        [seatX - 0.185, 0.60, z + 0.115]
      ], 0.004, 14, p.accent);
    } else {
      addEllipsoid(c, "accent", [0.045, 0.30, 0.13], [seatX - 0.225, 0.84, z], [0, 0, 0.27]);
    }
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
  if (ctx.fine) {
    for (const side of [-1, 1]) {
      addBox(c, "headliner", [0.20, 0.018, 0.34],
        [d.roofFrontX + 0.06, d.roof - 0.075, side * 0.38], [0, 0, -0.35]);
    }
  }

  if (ctx.kaze && ctx.hero) buildKazeInterior(c, ctx);
  }

  // Steering column into the dash, wheel itself in its own rotating group.
  // The Kaze GT wheel is smaller and dark: 344 mm rim, charcoal spokes, a
  // small accent tick at twelve o clock and a tiny hub dot. No full accent
  // ring and no oversized hub badge in the cockpit view.
  const wheelR = ctx.kaze ? 0.172 : 0.185;
  const wheelX = dashX - (ctx.kaze ? 0.34 : 0.36);
  const wheelY = d.belt + (ctx.kaze ? 0.012 : 0.030);
  tubeBetween(c, "black", [dashX - 0.08, d.belt - 0.01, -0.38], [wheelX + 0.05, wheelY, -0.38], 0.032);
  if (ctx.kaze) {
    addBox(c, "matteVC", [0.16, 0.09, 0.13], [dashX - 0.16, d.belt - 0.005, -0.38],
      [0, 0, -0.18], MATTE_SOFT);
  }
  const steering = new THREE.Group();
  steering.position.set(wheelX, wheelY, -0.38);
  steering.rotation.z = -0.30;
  const spin = new THREE.Group();
  steering.add(spin);
  const sc = new Collector();
  addTorus(sc, "interior", wheelR, ctx.kaze ? 0.0195 : 0.021, [0, 0, 0], [0, Math.PI / 2, 0]);
  if (!ctx.kaze) {
    addTorus(sc, "accent", wheelR, 0.0055, [-0.019, 0, 0], [0, Math.PI / 2, 0]);
  }
  const spokeBucket = ctx.kaze ? "matteVC" : "carbon";
  const spokeColor = ctx.kaze ? 0x1b1e22 : undefined;
  addBox(sc, spokeBucket, [0.035, 0.042, wheelR * 1.81], [0.012, -0.012, 0],
    [0, 0, 0], spokeColor);
  addBox(sc, spokeBucket, [0.035, wheelR * 0.95, 0.048], [0.012, -wheelR * 0.57, 0],
    [0, 0, 0], spokeColor);
  for (const side of [-1, 1]) {
    addBox(sc, spokeBucket, [0.032, 0.13, 0.040],
      [0.012, wheelR * 0.40, side * wheelR * 0.57], [side * 0.62, 0, 0], spokeColor);
    addBox(sc, spokeBucket, [0.018, 0.055, 0.10],
      [0.075, wheelR * 0.24, side * wheelR * 0.78], [side * 0.25, 0, 0], spokeColor);
    if (ctx.kaze) {
      // Thumb grip swell and a small dark button pod on each spoke.
      addEllipsoid(sc, "matteVC", [0.024, 0.030, 0.052],
        [-0.004, wheelR * 0.52, side * wheelR * 0.86], [side * 0.5, 0, 0], MATTE_CLOTH);
      addBox(sc, "trimVC", [0.014, 0.028, 0.055],
        [-0.012, -0.012, side * wheelR * 0.52], [0, 0, 0], TRIM_GLOSS);
      addBox(sc, "trimVC", [0.010, 0.010, 0.030],
        [-0.020, -0.012, side * wheelR * 0.52], [0, 0, 0], TRIM_SATIN);
    }
  }
  addCylinder(sc, spokeBucket, ctx.kaze ? 0.050 : 0.058, ctx.kaze ? 0.056 : 0.064,
    0.075, "x", [0.01, 0, 0], [0, 0, 0], 18, false, [1, 1, 1], spokeColor);
  if (ctx.kaze) {
    addEllipsoid(sc, "matteVC", [0.018, 0.040, 0.040], [-0.030, 0, 0],
      [0, 0, 0], 0x23262b);
    addEllipsoid(sc, "trimVC", [0.008, 0.013, 0.013], [-0.046, 0, 0],
      [0, 0, 0], p.accent);
    addBox(sc, "trimVC", [0.044, 0.020, 0.026], [0, wheelR, 0],
      [0, 0, 0], p.accent);
    addCylinder(sc, "trimVC", 0.052, 0.052, 0.008, "x", [-0.028, 0, 0],
      [0, 0, 0], 24, true, [1, 1, 1], TRIM_SATIN);
  } else {
    addEllipsoid(sc, "accent", [0.020, 0.038, 0.038], [-0.032, 0, 0]);
    addBox(sc, "accent", [0.046, 0.030, 0.052], [0, wheelR, 0]);
  }
  steering.userData.spin = spin;
  steering.userData.collector = sc;
  return steering;
}

// ---------------------------------------------------------------------------
// Wheels: lathed tire with tread texture, distinct spoke designs, brakes
// ---------------------------------------------------------------------------

interface WheelRig {
  // Object3D, not Group: GLTFLoader builds empty GLB nodes (the authored
  // Steer, Camber and Spin empties) as plain Object3D, and only mesh nodes
  // with several primitives become Groups.
  steer: THREE.Object3D;
  spin: THREE.Object3D;
  front: boolean;
  side: number;
  // Rest height of the steer node as authored or built. Suspension
  // travel offsets from this instead of assuming the spec wheel radius,
  // so a regenerated GLB with a different hub height stays planted.
  baseY: number;
}

// Hero wheel detail in the spinning collector: real tread blocks in two
// chevron rows, raised sidewall rings with generic size ticks (no
// lettering), a polished rim lip ring, hub ring, disc bell and vent slots
// over the drilled disc face. Everything merges into the tire, rim and
// disc buckets, so the wheel stays three draws.
function buildKazeWheelDetail(
  c: Collector, ctx: Ctx, front: boolean, side: number, tireW: number
): void {
  const { d } = ctx;
  const hw = tireW / 2;
  // Tread blocks. Outer face sits 3 mm proud of the carcass, well inside
  // the arch gap, and the two rows are offset half a pitch as a chevron.
  const blocks = 32;
  for (let i = 0; i < blocks; i++) {
    for (const row of [-1, 1]) {
      const a = ((i + (row > 0 ? 0.5 : 0)) / blocks) * Math.PI * 2;
      const geo = new THREE.BoxGeometry(0.016, 0.046, tireW * 0.32);
      const quat = new THREE.Quaternion().setFromEuler(
        new THREE.Euler(row * 0.22, 0, a, "ZYX"));
      const matrix = new THREE.Matrix4().compose(
        new THREE.Vector3(
          Math.cos(a) * (d.wheelR - 0.005),
          Math.sin(a) * (d.wheelR - 0.005),
          row * tireW * 0.205),
        quat,
        new THREE.Vector3(1, 1, 1));
      geo.applyMatrix4(matrix);
      c.add("tire", geo);
    }
    // Shoulder blocks wrapping the tread edge.
    const a = ((i + 0.25) / blocks) * Math.PI * 2;
    for (const row of [-1, 1]) {
      const geo = new THREE.BoxGeometry(0.014, 0.042, tireW * 0.16);
      const quat = new THREE.Quaternion().setFromEuler(
        new THREE.Euler(row * 0.16, -row * 0.55, a, "ZXY"));
      const matrix = new THREE.Matrix4().compose(
        new THREE.Vector3(
          Math.cos(a) * (d.wheelR - 0.012),
          Math.sin(a) * (d.wheelR - 0.012),
          row * tireW * 0.42),
        quat,
        new THREE.Vector3(1, 1, 1));
      geo.applyMatrix4(matrix);
      c.add("tire", geo);
    }
  }
  // Sidewall rings and generic size ticks on the outer face.
  addTorus(c, "tire", d.wheelR * 0.895, 0.0032, [0, 0, side * hw * 0.972]);
  for (let i = 0; i < 18; i++) {
    const a = (i / 18) * Math.PI * 2;
    const long = i % 6 === 0;
    addBox(c, "tire", [long ? 0.034 : 0.020, 0.007, 0.005],
      [Math.cos(a) * d.wheelR * 0.845, Math.sin(a) * d.wheelR * 0.845,
        side * hw * 0.99],
      [0, 0, a + Math.PI / 2]);
  }
  // Rim lip ring, hub ring and spoke root fillets.
  addTorus(c, "rim", d.rimR - 0.001, 0.0085, [0, 0, side * (hw - 0.010)]);
  addCylinder(c, "rim", 0.054, 0.054, 0.014, "z",
    [0, 0, side * (hw - 0.040)], [0, 0, 0], 24, true);
  for (let i = 0; i < 5; i++) {
    const a = (i / 5) * Math.PI * 2 + 0.32;
    addCylinder(c, "rim", 0.030, 0.034, 0.052, "z",
      [Math.cos(a + Math.PI / 2) * 0.062, Math.sin(a + Math.PI / 2) * 0.062,
        side * (hw - 0.058)], [0, 0, 0], 12);
    // Lightening pocket shadow between each twin spoke pair, as a dark
    // inset panel behind the spoke faces.
    addBox(c, "matteVC", [0.055, 0.11, 0.010],
      [Math.cos(a + Math.PI / 2) * d.rimR * 0.62,
        Math.sin(a + Math.PI / 2) * d.rimR * 0.62,
        side * (hw - 0.082)],
      [0, 0, a], MATTE_CAVITY);
  }
  // Disc bell and vent slots over the drilled face texture. Slots merge
  // into the tire bucket through the wheel remap, staying dark.
  addCylinder(c, "disc", 0.078, 0.078, 0.014, "z",
    [0, 0, side * (hw - 0.098)], [0, 0, 0], 36);
  addCylinder(c, "disc", d.discR * 0.99, d.discR * 0.99, 0.010, "z",
    [0, 0, side * (hw - 0.094)], [0, 0, 0], 40, true);
  for (let i = 0; i < 16; i++) {
    const a = (i / 16) * Math.PI * 2;
    addBox(c, "matteVC", [0.034, 0.009, 0.006],
      [Math.cos(a) * d.discR * 0.80, Math.sin(a) * d.discR * 0.80,
        side * (hw - 0.091)],
      [0, 0, a + Math.PI / 2 + 0.45], MATTE_CAVITY);
    const b = a + Math.PI / 16;
    addCylinder(c, "matteVC", 0.0055, 0.0055, 0.006, "z",
      [Math.cos(b) * d.discR * 0.64, Math.sin(b) * d.discR * 0.64,
        side * (hw - 0.091)],
      [0, 0, 0], 8, false, [1, 1, 1], MATTE_CAVITY);
  }
  void front;
}

function buildWheel(
  ctx: Ctx, materials: Record<string, THREE.Material>, front: boolean, side: number,
  remap?: BucketRemap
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
  const profilePts: Array<[number, number]> = ctx.kaze
    ? [
        [d.rimR * 0.99, -hw * 0.80],
        [d.rimR + (d.wheelR - d.rimR) * 0.16, -hw * 0.93],
        [d.rimR + (d.wheelR - d.rimR) * 0.34, -hw * 0.995],
        [d.wheelR * 0.915, -hw],
        [d.wheelR * 0.962, -hw * 0.945],
        [d.wheelR * 0.992, -hw * 0.82],
        [d.wheelR, -hw * 0.62],
        [d.wheelR * 1.002, -hw * 0.30],
        [d.wheelR * 1.002, 0],
        [d.wheelR * 1.002, hw * 0.30],
        [d.wheelR, hw * 0.62],
        [d.wheelR * 0.992, hw * 0.82],
        [d.wheelR * 0.962, hw * 0.945],
        [d.wheelR * 0.915, hw],
        [d.rimR + (d.wheelR - d.rimR) * 0.34, hw * 0.995],
        [d.rimR + (d.wheelR - d.rimR) * 0.16, hw * 0.93],
        [d.rimR * 0.99, hw * 0.80]
      ]
    : [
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
  const tireSegments = ctx.kaze ? [64, 52, 28][ctx.lod] : [40, 34, 26][ctx.lod];
  const tire = new THREE.LatheGeometry(
    profilePts.map(([r, y]) => new THREE.Vector2(r, y)), tireSegments);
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
    twin5: ctx.kaze
      ? { pairs: 5, pairGap: 0.128, w0: 0.031, w1: 0.021, depth: 0.050, twist: 0 }
      : { pairs: 5, pairGap: 0.135, w0: 0.026, w1: 0.019, depth: 0.042, twist: 0 },
    splitY: { pairs: 5, pairGap: 0.165, w0: 0.020, w1: 0.013, depth: 0.038, twist: 0 },
    twist5: { pairs: 5, pairGap: 0, w0: 0.052, w1: 0.027, depth: 0.046, twist: 0.38 },
    star5: { pairs: 5, pairGap: 0, w0: 0.058, w1: 0.034, depth: 0.052, twist: 0 }
  }[p.wheel];
  const shape = new THREE.Shape();
  if (ctx.hero) {
    // Tapered spoke with a waist, so each twin spoke catches a highlight
    // along its edges instead of reading as a flat bar.
    shape.moveTo(-spokeStyle.w0, 0.038);
    shape.lineTo(spokeStyle.w0, 0.038);
    shape.lineTo(spokeStyle.w0 * 0.78, d.rimR * 0.52);
    shape.lineTo(spokeStyle.w1, d.rimR - 0.010);
    shape.lineTo(-spokeStyle.w1, d.rimR - 0.010);
    shape.lineTo(-spokeStyle.w0 * 0.78, d.rimR * 0.52);
  } else {
    shape.moveTo(-spokeStyle.w0, 0.040);
    shape.lineTo(spokeStyle.w0, 0.040);
    shape.lineTo(spokeStyle.w1, d.rimR - 0.008);
    shape.lineTo(-spokeStyle.w1, d.rimR - 0.008);
  }
  shape.closePath();
  const spokeBase = new THREE.ExtrudeGeometry(shape, {
    depth: spokeStyle.depth - 0.012, bevelEnabled: true,
    bevelThickness: 0.006, bevelSize: 0.005,
    bevelSegments: ctx.hero ? 2 : 1, steps: 1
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
    addCylinder(c, ctx.kaze ? "disc" : "darkMetal", d.discR, d.discR, 0.026, "z",
      [0, 0, side * (hw - 0.108)], [0, 0, 0], ctx.kaze ? 44 : 32);
    const discFace = new THREE.CircleGeometry(d.discR, ctx.kaze ? seg(48, 20) : 36);
    if (side < 0) discFace.applyMatrix4(new THREE.Matrix4().makeRotationY(Math.PI));
    c.add("disc", xform(discFace, [0, 0, side * (hw - 0.093)]));
  }
  if (ctx.hero) buildKazeWheelDetail(c, ctx, front, side, tireW);
  if (ctx.kaze && !ctx.detail) {
    addCylinder(c, "matteVC", d.discR, d.discR, 0.024, "z",
      [0, 0, side * (hw - 0.100)], [0, 0, 0], 26, false,
      [1, 1, 1], 0x2e3339);
  }
  c.build(materials, spin, CAST_BUCKETS, remap);

  if (ctx.kaze && !ctx.detail) {
    const cc = new Collector();
    const caliperX = (front ? -1 : 1) * d.discR * 0.80;
    addEllipsoid(cc, "caliper", [0.058, 0.092, 0.038],
      [caliperX, 0.035, side * (hw - 0.088)], [0, 0, front ? -0.18 : 0.18]);
    cc.build(materials, steer, CAST_BUCKETS, {
      caliper: { bucket: "caliper", color: p.caliper }
    });
  }
  if (ctx.detail) {
    // Caliper stays with the upright while the disc spins past it.
    const cc = new Collector();
    const caliperX = (front ? -1 : 1) * d.discR * 0.80;
    if (ctx.hero) {
      // Sculpted caliper body with a bridge, piston caps and bleeder.
      const tilt = front ? -0.18 : 0.18;
      sideExtrude(cc, "caliper", [
        [caliperX - 0.052, -0.055],
        [caliperX + 0.045, -0.070],
        [caliperX + 0.062, 0.010],
        [caliperX + 0.048, 0.105],
        [caliperX - 0.038, 0.125],
        [caliperX - 0.062, 0.040]
      ], side * (hw - 0.088), 0.072, 0.010);
      addBox(cc, "caliper", [0.026, 0.13, 0.016],
        [caliperX * 1.05, 0.035, side * (hw - 0.046)], [0, 0, tilt]);
      for (const dy of [-0.028, 0.035, 0.095]) {
        addCylinder(cc, "trimVC", 0.016, 0.016, 0.012, "z",
          [caliperX + dy * tilt, dy, side * (hw - 0.048)],
          [0, 0, 0], 14, false, [1, 1, 1], 0xd8dde2);
      }
      tubeBetween(cc, "trimVC",
        [caliperX - 0.02, 0.125, side * (hw - 0.075)],
        [caliperX - 0.035, 0.155, side * (hw - 0.065)],
        0.006, 8, TRIM_STEEL);
    } else {
      addEllipsoid(cc, "caliper", [0.058, 0.092, 0.038],
        [caliperX, 0.035, side * (hw - 0.088)], [0, 0, front ? -0.18 : 0.18]);
      addBox(cc, "caliper", [0.020, 0.10, 0.012],
        [caliperX * 1.04, 0.035, side * (hw - 0.048)], [0, 0, front ? -0.18 : 0.18]);
    }
    cc.build(materials, steer, CAST_BUCKETS, {
      caliper: { bucket: "caliper", color: p.caliper },
      trimVC: { bucket: "caliper" }
    });
  }
  return { steer, spin, front, side, baseY: steer.position.y };
}

// ---------------------------------------------------------------------------
// Assembly
// ---------------------------------------------------------------------------

interface BuiltCar {
  bodyRoot: THREE.Group;
  chassis: THREE.Group;
  cabinGroup: THREE.Object3D;
  interiorGroup: THREE.Object3D;
  glassMesh: THREE.Object3D | null;
  glowMesh: THREE.Mesh | null;
  headlinerMesh: THREE.Object3D | null;
  wheels: WheelRig[];
  steeringSpin: THREE.Group | null;
  flameGroup: THREE.Group;
  flameOuter: THREE.MeshBasicMaterial;
  flameInner: THREE.MeshBasicMaterial;
  flameCore: THREE.MeshBasicMaterial;
  flameLight: THREE.PointLight;
  materials: MaterialSet;
  dims: Dims;
  profile: Profile;
  authored?: boolean;
  // Cloned materials holding the authored roof and headliner triangles.
  // Visible from outside, hidden in cockpit and hood so the header band
  // does not eat the top of the frame. Empty for procedural cars.
  cockpitRoofMaterials?: THREE.Material[];
  driverGroup?: THREE.Object3D | null;
  driverHead?: THREE.Object3D | null;
}

// Bucket remaps for the Kaze GT. Small trim buckets fold into the vertex
// colored trimVC and matteVC targets with their original tints, and the
// projector lens folds into the DRL material. This is what keeps the hero
// car at or under forty draws while detail geometry grows. Other cars
// build without a remap and keep their previous material groups.
function kazeRemaps(profile: Profile): {
  exterior: BucketRemap; cabin: BucketRemap; interior: BucketRemap;
  steering: BucketRemap; wheel: BucketRemap;
} {
  const trim = (color: number): BucketRemapEntry => ({ bucket: "trimVC", color });
  const matte = (color: number): BucketRemapEntry => ({ bucket: "matteVC", color });
  return {
    exterior: {
      black: trim(TRIM_GLOSS), chrome: trim(TRIM_CHROME),
      satin: trim(TRIM_SATIN), darkMetal: trim(TRIM_DARK_METAL),
      exhaustMetal: trim(TRIM_STEEL), plate: trim(0xd9dde0),
      accent: trim(profile.accent), amber: trim(TRIM_AMBER),
      reflector: trim(0xa31620), matte: matte(MATTE_CAVITY),
      headLens: { bucket: "drl" }
    },
    cabin: {
      black: trim(TRIM_GLOSS), chrome: trim(TRIM_CHROME),
      amber: trim(TRIM_AMBER), matte: trim(TRIM_GLOSS),
      accent: trim(profile.accent)
    },
    interior: {
      interior: matte(MATTE_CLOTH), black: matte(MATTE_SOFT),
      matte: matte(MATTE_CAVITY), chrome: trim(TRIM_CHROME),
      satin: trim(TRIM_SATIN),
      accent: trim(profile.accent), darkMetal: trim(TRIM_DARK_METAL)
    },
    steering: {
      interior: matte(MATTE_CLOTH), carbon: matte(0x191b1f),
      black: matte(MATTE_SOFT), accent: trim(profile.accent),
      chrome: trim(TRIM_CHROME), darkMetal: trim(TRIM_DARK_METAL)
    },
    wheel: {
      darkMetal: { bucket: "rim" }, accent: { bucket: "rim" },
      black: { bucket: "rim" }, chrome: { bucket: "rim" },
      matteVC: { bucket: "tire" }
    }
  };
}


function buildDesktopDetail(c: Collector, ctx: Ctx): void {
  if (!ctx.hero) return;
  const { d, p } = ctx;
  // Panel shut lines, handles, sensors and side skirt blades for every car.
  for (const side of [-1, 1]) {
    const zAt = (x: number, y: number) => side * (d.sideZ(x, y) + 0.006);
    for (const x of [d.doorFrontX, d.doorRearX]) {
      tubeCurve(c, "matteVC", [
        [x, d.ride + 0.24, zAt(x, d.ride + 0.24)],
        [x - 0.015, d.belt - 0.28, zAt(x, d.belt - 0.28)],
        [x - 0.03, d.belt - 0.045, zAt(x, d.belt - 0.045)]
      ], 0.006, 18, MATTE_CAVITY);
    }
    tubeCurve(c, "matteVC", [
      [d.doorRearX, d.ride + 0.23, zAt(d.doorRearX, d.ride + 0.23)],
      [(d.doorRearX + d.doorFrontX) / 2, d.ride + 0.20, zAt(0, d.ride + 0.20)],
      [d.doorFrontX, d.ride + 0.23, zAt(d.doorFrontX, d.ride + 0.23)]
    ], 0.006, 22, MATTE_CAVITY);
    addBox(c, "trimVC", [0.24, 0.025, 0.018],
      [d.doorRearX + 0.28, d.belt - 0.13, side * (d.sideZ(d.doorRearX + 0.28, d.belt - 0.13) + 0.012)],
      [0, 0, side * 0.03], TRIM_GLOSS);
    addBox(c, "matteVC", [Math.abs(d.doorFrontX - d.doorRearX) + 0.62, 0.055, 0.075],
      [(d.doorFrontX + d.doorRearX) / 2, d.ride + 0.075, side * d.halfW * 0.965],
      [0, 0, side * 0.04], MATTE_CAVITY);
    // Front corner intake slats and parking sensors.
    for (let i = 0; i < 4; i++) {
      addBox(c, "trimVC", [0.025, 0.018, 0.34],
        [d.noseX - 0.10 - i * 0.018, d.ride + 0.24 + i * 0.055, side * d.halfW * 0.68],
        [0, side * 0.18, 0], TRIM_GLOSS);
    }
    for (const f of [0.28, 0.58, 0.84]) {
      addCylinder(c, "trimVC", 0.016, 0.016, 0.012, "x",
        [d.noseX - 0.035 - f * 0.08, d.ride + 0.43, side * d.halfW * f],
        [0, 0, 0], 14, false, [1, 1, 1], TRIM_DARK_METAL);
      addCylinder(c, "trimVC", 0.015, 0.015, 0.012, "x",
        [d.tailX + 0.035 + f * 0.06, d.ride + 0.48, side * d.halfW * f],
        [0, 0, 0], 14, false, [1, 1, 1], TRIM_DARK_METAL);
    }
  }
  // Hood and deck shut lines.
  for (const side of [-1, 1]) {
    tubeCurve(c, "matteVC", [
      [d.cabinFrontX + 0.03, d.cowl + 0.018, side * d.cabinHalfW * 0.82],
      [d.frontX + 0.18, d.hoodTop + 0.035, side * d.halfW * 0.72],
      [d.noseX - 0.34, d.noseTop + 0.055, side * d.halfW * 0.58]
    ], 0.0055, 24, MATTE_CAVITY);
    tubeCurve(c, "matteVC", [
      [d.cabinRearX - 0.02, d.belt + 0.025, side * d.cabinHalfW * 0.84],
      [d.rearX - 0.25, d.deck + 0.025, side * d.halfW * 0.74],
      [d.tailX + 0.22, d.tailTop + 0.018, side * d.halfW * 0.70]
    ], 0.0055, 24, MATTE_CAVITY);
  }
  // Rear diffuser strakes and flat underbody. The splitter itself is
  // built once in buildFront; a second slab read as silver teeth.
  for (let i = -3; i <= 3; i++) {
    addBox(c, "carbon", [0.34, 0.16, 0.018],
      [d.tailX + 0.18, d.ride + 0.16, i * d.halfW * 0.19], [0, 0, 0.10]);
  }
  addBox(c, "matteVC", [d.L * 0.72, 0.035, d.W * 0.82],
    [0, d.ride + 0.018, 0], [0, 0, 0], MATTE_CAVITY);
  // Fuel door and charge style flap, generic and unbranded.
  addCylinder(c, "trimVC", 0.075, 0.075, 0.012, "z",
    [d.rearX - 0.42, d.belt - 0.16, d.sideZ(d.rearX - 0.42, d.belt - 0.16) + 0.008],
    [0, 0, 0], 28, false, [1, 1, 1], TRIM_GLOSS);
  void p;
}

function buildCar(
  spec: CarSpec, colorHex: number, ghost: boolean, lod: CarDetailLevel = 0
): BuiltCar {
  const profile = profileFor(String(spec.id));
  const dims = computeDims(spec, profile);
  const kaze = String(spec.id).toLowerCase().includes("kaze");
  // Ghost cars always build at the Low tier with no interior, so a ghost
  // never carries hero detail even if High was requested.
  const ultra = !ghost && lod === -1;
  const effectiveLod: CarDetailLevel = ghost ? 2 : lod === -1 ? 0 : lod;
  const hero = !ghost && effectiveLod === 0;
  const materials = makeMaterials(profile, colorHex, ghost, hero);
  if (kaze && !ghost) {
    // Procedural fallback wears the same v3 paint presentation as the
    // authored car, so the garage frame before the GLB resolves and a
    // failed load both read as the same car. Other cars are untouched.
    presentAuthoredPaint(materials.paint, colorHex);
    materials.paint.metalness = 0;
    materials.paint.roughness = 0.30;
    materials.paint.clearcoat = 1;
    materials.paint.clearcoatRoughness = 0.08;
    materials.paint.specularIntensity = 0.85;
    materials.paint.envMapIntensity = 1.08;
  }
  const ctx: Ctx = {
    spec, p: profile, d: dims,
    detail: !ghost && effectiveLod < 2,
    fine: hero,
    lod: effectiveLod,
    kaze,
    hero,
    ultra,
    glowPoints: []
  };
  const remaps = !ghost ? kazeRemaps(profile) : undefined;
  segScale = (ultra ? 1.42 : [1.08, 0.68, 0.42][effectiveLod]) * (ghost ? 0.62 : 1);
  try {
    return buildCarInner(ctx, materials, remaps, ghost);
  } finally {
    segScale = 1;
  }
}

function buildCarInner(
  ctx: Ctx,
  materials: MaterialSet,
  remaps: ReturnType<typeof kazeRemaps> | undefined,
  ghost: boolean
): BuiltCar {
  const { spec, p: profile, d: dims } = ctx;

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
  buildDesktopDetail(exteriorCollector, ctx);
  // Headlight glow quads, additive and depth sorted last. Low tier drops
  // the glow mesh entirely and relies on the emissive lamp materials.
  if (!ghost && ctx.lod < 2) {
    for (const point of ctx.glowPoints) {
      const quad = new THREE.CircleGeometry(0.085, 18);
      quad.applyMatrix4(new THREE.Matrix4().makeRotationY(Math.PI / 2));
      exteriorCollector.add("glow", xform(quad, point));
    }
  }
  const exteriorMeshes = exteriorCollector.build(materials.byBucket, exterior, CAST_BUCKETS, remaps?.exterior);
  const lensMesh = exteriorMeshes.get("lensClear");
  if (lensMesh) lensMesh.renderOrder = 5;
  const glowMesh = exteriorMeshes.get("glow") ?? null;
  if (glowMesh) glowMesh.renderOrder = 6;
  chassis.add(exterior);

  const cabinGroup = new THREE.Group();
  const cabinCollector = new Collector();
  buildGreenhouse(cabinCollector, ctx);
  const cabinMeshes = cabinCollector.build(materials.byBucket, cabinGroup, CAST_BUCKETS, remaps?.cabin);
  const glassMesh = cabinMeshes.get("glass") ?? null;
  if (glassMesh) glassMesh.renderOrder = 4;
  chassis.add(cabinGroup);

  const interiorGroup = new THREE.Group();
  let steeringSpin: THREE.Group | null = null;
  let headlinerMesh: THREE.Mesh | null = null;
  if (!ghost) {
    const interiorCollector = new Collector();
    const steering = buildInterior(interiorCollector, ctx);
    // Hero interior does not cast shadows: cabin self shadowing is not
    // visible through the glass and the shadow pass stays cheaper.
    const interiorMeshes = interiorCollector.build(
      materials.byBucket, interiorGroup,
      ctx.hero ? NO_CAST : CAST_BUCKETS, remaps?.interior);
    headlinerMesh = interiorMeshes.get("headliner") ?? null;
    const sc = steering.userData.collector as Collector;
    steeringSpin = steering.userData.spin as THREE.Group;
    sc.build(materials.byBucket, steeringSpin, ctx.hero ? NO_CAST : CAST_BUCKETS, remaps?.steering);
    interiorGroup.add(steering);
  }
  chassis.add(interiorGroup);

  const wheels: WheelRig[] = [];
  // Order matches the sim suspension corners: front left, front right,
  // rear left, rear right in sim terms, here z negative then positive.
  for (const [front, side] of [[true, -1], [true, 1], [false, -1], [false, 1]] as const) {
    const wheel = buildWheel(ctx, materials.byBucket, front, side, remaps?.wheel);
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
    color: 0xffb03a, transparent: true, opacity: 0.78,
    blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide
  });
  const flameCore = new THREE.MeshBasicMaterial({
    color: 0xfff3c4, transparent: true, opacity: 0.95,
    blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide
  });
  materials.all.push(flameOuter, flameInner, flameCore);
  const flameCollector = new Collector();
  for (const tip of exhaustLayout(dims, profile)) {
    // Three nested tongues per tip: broad orange outer, amber inner,
    // near white core at the pipe mouth. Origin stays at the tip
    // plane so scale stretches the flame backward, never into the
    // bumper. Trap tips squash the tongue to the tip shape.
    const outer = new THREE.ConeGeometry(tip.r * 0.95, 0.52, 14, 1, true);
    outer.applyMatrix4(new THREE.Matrix4().makeRotationZ(Math.PI / 2));
    outer.scale(1, tip.scaleY, tip.scaleZ);
    outer.translate(-0.26, tip.y, tip.z);
    flameCollector.add("outer", outer);
    const inner = new THREE.ConeGeometry(tip.r * 0.62, 0.38, 12, 1, true);
    inner.applyMatrix4(new THREE.Matrix4().makeRotationZ(Math.PI / 2));
    inner.scale(1, tip.scaleY, tip.scaleZ);
    inner.translate(-0.19, tip.y, tip.z);
    flameCollector.add("inner", inner);
    const core = new THREE.ConeGeometry(tip.r * 0.34, 0.22, 10, 1, true);
    core.applyMatrix4(new THREE.Matrix4().makeRotationZ(Math.PI / 2));
    core.scale(1, tip.scaleY, tip.scaleZ);
    core.translate(-0.11, tip.y, tip.z);
    flameCollector.add("core", core);
  }
  const flameMeshes = flameCollector.build(
    { outer: flameOuter, inner: flameInner, core: flameCore }, flameGroup, new Set());
  for (const mesh of flameMeshes.values()) mesh.renderOrder = 7;
  const flameLight = new THREE.PointLight(0xff8a3a, 0, 5.5, 2.2);
  flameLight.position.set(-0.35, dims.ride + 0.3, 0);
  flameGroup.add(flameLight);
  chassis.add(flameGroup);

  return {
    bodyRoot, chassis, cabinGroup, interiorGroup, glassMesh, glowMesh, headlinerMesh, wheels,
    steeringSpin, flameGroup, flameOuter, flameInner, flameCore, flameLight,
    materials, dims, profile
  };
}


function findAuthoredNode(root: THREE.Object3D, names: string[]): THREE.Object3D | null {
  for (const name of names) {
    const found = root.getObjectByName(name);
    if (found) return found;
  }
  const lowered = names.map((name) => name.toLowerCase());
  let result: THREE.Object3D | null = null;
  root.traverse((node) => {
    if (!result && lowered.includes(node.name.toLowerCase())) result = node;
  });
  return result;
}

function authoredMaterial(
  root: THREE.Object3D,
  names: string[]
): THREE.MeshStandardMaterial | null {
  const lowered = names.map((name) => name.toLowerCase());
  let result: THREE.MeshStandardMaterial | null = null;
  root.traverse((node) => {
    if (result || !(node instanceof THREE.Mesh)) return;
    const materials = Array.isArray(node.material) ? node.material : [node.material];
    for (const material of materials) {
      if (material instanceof THREE.MeshStandardMaterial &&
          lowered.includes(material.name.toLowerCase())) {
        result = material;
        return;
      }
    }
  });
  return result;
}

export interface KazeMaterialAuditEntry {
  name: string;
  colorHex: string;
  metalness: number;
  roughness: number;
  envMapIntensity: number;
  vertexColors: boolean;
  clearcoat: number;
  clearcoatRoughness: number;
  side: string;
  heroEnv: boolean;
}

/**
 * Material audit for the authored Kaze after runtime restatement.
 * Coordinator tooling reads this (or the arcaKazeMaterials dataset
 * JSON written on authored load) to verify the front material split
 * in the live build: LampHousing and GrilleFrame must stay dark and
 * cool, AeroCarbon must not carry the roof Carbon HDR lift, and Rim
 * must stay graphite. Paint and Plate are included so the side
 * reflection contract (clearcoat, env) and the single sided plate
 * can be verified from the same dataset. Names absent from an older
 * GLB are omitted.
 */
export function kazeMaterialAudit(
  root: THREE.Object3D
): KazeMaterialAuditEntry[] {
  const wanted = ["Paint", "Plate", "LampHousing", "GrilleFrame",
    "AeroCarbon", "Rim", "Metal", "Carbon", "Grille", "Trim"];
  const found = new Map<string, KazeMaterialAuditEntry>();
  root.traverse((node) => {
    if (!(node instanceof THREE.Mesh)) return;
    const materials = Array.isArray(node.material)
      ? node.material : [node.material];
    for (const material of materials) {
      if (!(material instanceof THREE.MeshStandardMaterial)) continue;
      if (!wanted.includes(material.name) || found.has(material.name)) {
        continue;
      }
      const physical = material instanceof THREE.MeshPhysicalMaterial
        ? material : null;
      found.set(material.name, {
        name: material.name,
        colorHex: "#" + material.color.getHexString(),
        metalness: material.metalness,
        roughness: material.roughness,
        envMapIntensity: material.envMapIntensity,
        vertexColors: material.vertexColors,
        clearcoat: physical ? physical.clearcoat : 0,
        clearcoatRoughness: physical ? physical.clearcoatRoughness : 0,
        side: material.side === THREE.DoubleSide ? "double"
          : material.side === THREE.BackSide ? "back" : "front",
        heroEnv: Boolean(material.userData.arcaHeroEnv)
      });
    }
  });
  return wanted.filter((name) => found.has(name))
    .map((name) => found.get(name) as KazeMaterialAuditEntry);
}

// Hero paint presentation v3. Dark saturated paint (Crimson Gale
// 0x7e1224, Midnight Indigo, Deep Teal) sank to near black maroon or
// navy on the shade side: the diffuse is only about 0.21 linear in its
// lead channel, vertex AO multiplies it down again, and the clearcoat
// streak carried the whole read. Lift dark saturated colors toward a
// lightness target in linear space, capped so the color stays itself
// in the garage. Light, pale and desaturated colors (silver, pearl,
// graphite, amber) pass through untouched, so every Kaze paint option
// keeps its identity. Saturated reds also get their blue channel
// capped against green, because blue led red under a white blue sky
// probe lifts toward pink magenta instead of staying sport red.
function authoredPaintColor(colorHex: number): THREE.Color {
  const color = new THREE.Color(colorHex);
  const hsl = { h: 0, s: 0, l: 0 };
  color.getHSL(hsl, THREE.SRGBColorSpace);
  if (hsl.s > 0.30 && hsl.l < 0.36) {
    const lift = Math.min(1.12, 0.36 / Math.max(hsl.l, 0.10));
    color.multiplyScalar(lift);
    if (hsl.h > 0.92 || hsl.h < 0.04) {
      color.b = Math.min(color.b, color.g * 1.6);
    }
  }
  return color;
}

// One presentation entry point for authored paint, its cockpit roof
// clones and the procedural Kaze fallback, so a garage colour change
// can never leave the roof or the sheen on the previous color. The
// colored sheen is a grazing angle lift: flank and haunch edges keep
// a red or teal rim in shade instead of falling to black, while the
// clearcoat lobe above it carries the sky streak.
function presentAuthoredPaint(
  material: THREE.MeshPhysicalMaterial, colorHex: number
): void {
  const color = authoredPaintColor(colorHex);
  material.color.copy(color);
  material.sheen = 0.03;
  material.sheenRoughness = 0.60;
  material.sheenColor.copy(color).lerp(new THREE.Color(0xffffff), 0.10);
}

// Per material env response for the authored Kaze. The old blanket
// floor of 0.55 on every material washed the arch liner, trim, rubber
// and interior grey and flattened the black parts of the car, while
// paint at 1.08 reflected so much white env that deep red went pink.
// Paint and clearcoat stay reflective, glass and lens more so, and
// everything matte or black is kept near the floor.
// Base colours for the authored materials, restated at runtime. The
// Blender graph multiplies base colour by vertex colour AO through a
// mix node; with the legacy MixRGB node the glTF exporter dropped that
// constant and shipped Trim, Leather, Rim, Caliper and friends with a
// white baseColorFactor, so in game they rendered as white times
// vertex colour (grey arch liner, pale cabin, mirror-dark rims, a
// caliper that was not red) while the Cycles proof looked correct.
// The authoring script now uses the modern Mix node and the factors
// export correctly; restating them here keeps the in-game material on
// spec even if an older GLB is ever loaded. Textured materials keep
// white so their maps read as made.
// Textured entries (Grille, Carbon, Plate, Rubber, BrakeDisc) restate
// white on purpose. Their embedded maps are already near black (carbon
// and grille strands peak near 14 of 255, tire tread near 8), so the old
// dark restated factors multiplied them down again and the weave, mesh
// and tread vanished into flat black. The per material branches below
// apply a measured HDR multiplier where the map itself needs lifting.
const AUTHORED_COLOR: Record<string, number> = {
  Trim: 0x23262a, Interior: 0x2a2c30, Leather: 0x38302a,
  Fabric: 0x4c4e54, Rim: 0x525b64, Caliper: 0xc22418,
  Metal: 0x4a5058, TailLens: 0x7a0d12, DRL: 0xa9c2d2,
  // Split front materials: housing, grille frame and aero carbon
  // used to share Metal and Carbon with exhaust, interior, roof and
  // wing, so one restate could not keep the fascia dark without
  // dulling the rest. These names are authored in the GLB and pinned
  // dark and cool here; vertex colour stays on as authored AO.
  LampHousing: 0x1a222b, GrilleFrame: 0x20262e, AeroCarbon: 0xffffff,
  AmberLens: 0x4a2408, Grille: 0xffffff, Carbon: 0xffffff,
  ReverseLens: 0xb4babe, BrakeDisc: 0xffffff, Plate: 0xffffff,
  Rubber: 0xffffff
};

// Paint env was 0.58 against a scene environment intensity near 0.45, so
// the shade side fell to near black and the probe never read on the
// panels. Paint, glass and carbon carry the reflection now; interior,
// fabric and rubber stay near the floor so the cockpit reads matte and
// dark instead of washed grey. Metal drops: the same material is the
// grille frame and the steering spokes, and at 0.9 both read as bright
// hardware, a bronze fascia outside and a white stripe in the cockpit.
const AUTHORED_ENV: Record<string, number> = {
  Paint: 0.85, Carbon: 0.42, Glass: 1.25, LampLens: 1.15, Trim: 0.16,
  Grille: 0.14, Rubber: 0.22, Rim: 0.80, BrakeDisc: 0.90,
  LampHousing: 0.32, GrilleFrame: 0.30, AeroCarbon: 0.34,
  Caliper: 0.65, Metal: 0.45, Interior: 0.08, Leather: 0.14,
  Fabric: 0.08, Screen: 0.35, Plate: 0.35, DRL: 0.45, TailLens: 0.45,
  AmberLens: 0.35, ReverseLens: 0.50, Mirror: 1.2, MirrorGlass: 1.2,
  Tire: 0.22, ExhaustMetal: 0.70, ExhaustTip: 0.70, Accent: 0.50,
  HeadLens: 0.90, Taillight: 0.45
};

// Env response for material names a future authored interior may split
// out (dash, headliner, seat, mirror). Unknown cabin materials must not
// fall back to a bright default and wash the cockpit out.
function authoredEnvFor(name: string): number {
  const known = AUTHORED_ENV[name];
  if (known !== undefined) return known;
  if (/mirror/i.test(name)) return 1.2;
  if (/interior|leather|fabric|headliner|dash|seat|carpet|suede|microfiber/i.test(name)) return 0.08;
  return 0.35;
}

/**
 * The authored grille surround and bars are part of the Paint primitive.
 * Sunlit Crimson Gale on that flat rectangular frame read as an orange
 * graphic fascia in every garage frame, whatever the amber and metal
 * materials did. Reassign front fascia triangles (centroid ahead of the
 * front axle line, below the lamp band) to the Trim material group so
 * the frame reads as dark hardware around the mesh, the way the Blender
 * proof intended. Geometry is cloned first: the template is shared.
 */
/**
 * Matrix from a mesh node's geometry space into model space. Plain
 * GLBs give identity; KHR_mesh_quantization GLBs carry per-mesh node
 * scale and offset, and position.getX returns normalized -1..1, so
 * metre thresholds must run on transformed centroids or the fascia
 * and roof splits silently stop matching.
 */
function modelSpaceMatrix(
  model: THREE.Group,
  node: THREE.Object3D
): THREE.Matrix4 {
  model.updateMatrixWorld(true);
  return new THREE.Matrix4()
    .copy(model.matrixWorld)
    .invert()
    .multiply(node.matrixWorld);
}

function centroidInModelSpace(
  position: THREE.BufferAttribute,
  index: ArrayLike<number>,
  i: number,
  matrix: THREE.Matrix4,
  out: THREE.Vector3
): THREE.Vector3 {
  const a = index[i], b = index[i + 1], c = index[i + 2];
  out.set(
    (position.getX(a) + position.getX(b) + position.getX(c)) / 3,
    (position.getY(a) + position.getY(b) + position.getY(c)) / 3,
    (position.getZ(a) + position.getZ(b) + position.getZ(c)) / 3
  );
  return out.applyMatrix4(matrix);
}

function reassignKazeFascia(model: THREE.Group, contractGlb = false): void {
  if (contractGlb) return;
  // GLTFLoader splits multi primitive meshes into one child mesh per
  // primitive, so the body arrives as single material meshes named
  // BodyLOD0 and friends. Find the shared Trim material first, then
  // split the Paint mesh index into paint and trim groups.
  let trimMaterial: THREE.Material | null = null;
  model.traverse((node) => {
    if (!(node instanceof THREE.Mesh)) return;
    const materials = Array.isArray(node.material) ? node.material : [node.material];
    for (const material of materials) {
      if (material.name === "Trim") trimMaterial = material;
    }
  });
  if (!trimMaterial) return;
  model.traverse((node) => {
    if (!(node instanceof THREE.Mesh) || Array.isArray(node.material)) return;
    if (!node.name.startsWith("Body") || node.material.name !== "Paint") return;
    const geometry = node.geometry as THREE.BufferGeometry;
    if (!geometry.index) return;
    const position = geometry.attributes.position as THREE.BufferAttribute;
    const index = geometry.index.array as ArrayLike<number>;
    const toModel = modelSpaceMatrix(model, node);
    const centroid = new THREE.Vector3();
    const paintBucket: number[] = [];
    const trimBucket: number[] = [];
    for (let i = 0; i < index.length; i += 3) {
      const a = index[i], b = index[i + 1], c = index[i + 2];
      centroidInModelSpace(position, index, i, toModel, centroid);
      const cx = centroid.x, cy = centroid.y, cz = centroid.z;
      // The resurfaced GLB authors a painted bumper with a recessed
      // intake cavity, so only paint triangles inside the cavity
      // mouth move to Trim. The old whole nose rule (x over 2.12,
      // height under 0.88) repainted the bumper black and recreated
      // the flat mask the new surfacing removed.
      if (cx > 2.26 && cy > 0.16 && cy < 0.54 && Math.abs(cz) < 0.74) {
        trimBucket.push(a, b, c);
      }
      else paintBucket.push(a, b, c);
    }
    if (trimBucket.length === 0) return;
    const next = geometry.clone();
    next.setIndex(paintBucket.concat(trimBucket));
    next.clearGroups();
    next.addGroup(0, paintBucket.length, 0);
    next.addGroup(paintBucket.length, trimBucket.length, 1);
    node.geometry = next;
    node.material = [node.material, trimMaterial as THREE.Material];
  });
}

/**
 * The authored roof, header and headliner are merged into the Body and
 * Interior primitives, so the old cabin and headliner node toggles never
 * hid them: the cockpit frame kept a thick black roof band and the eye
 * had to sit 0.35 m behind the steering wheel to see under it, which
 * made the wheel fill the frame. Split roof triangles (centroid above
 * the beltline glass band, ahead of the rear header) into cloned
 * materials that applyViewMode hides in cockpit and hood only. The
 * dash top near y 1.00 is well under the threshold. Thresholds are
 * in car local meters and tolerate a regenerated interior as long as the
 * roof still sits near y 1.22 to 1.35; if a future GLB splits the roof
 * into its own node, the name toggle in applyViewMode covers it and
 * this split simply finds fewer triangles.
 *
 * Feel batch 4 spare zones, measured on the authored GLB in car local
 * meters. The old mirror spare (x over -0.05, |z| under 0.16) also
 * kept the headliner center strip, the overhead console and a roof
 * center patch, which hung in the top of the cockpit frame as dark
 * shapes with no structure around them. The mirror housing and stalk
 * actually span x 0.20 to 0.28, |z| under 0.11, y 1.23 to 1.32 after
 * the interior warp, so the spare is now that box with margin. The
 * A pillar interior trim tube (x 0.17 to 0.69, |z| 0.53 to 0.71) is
 * spared by its own band so the pillar reads finished from the eye
 * instead of amputated at the 1.17 threshold; the headliner edge
 * centroid sits near |z| 0.48, under the band, so no floating
 * headliner corners survive. Visors, console and roof rails behind
 * the pillar band stay hidden with the roof.
 */
function splitCockpitRoof(model: THREE.Group, thresholdY = 1.17): THREE.Material[] {
  const roofMaterials: THREE.Material[] = [];
  const skip = /^(Wheel|Caliper|FrontLamps|BrakeLight|ReverseLights|Wing|SteeringWheel|Suspension)/;
  model.traverse((node) => {
    if (!(node instanceof THREE.Mesh) || skip.test(node.name)) return;
    const geometry = node.geometry as THREE.BufferGeometry;
    if (!geometry.index) return;
    const position = geometry.attributes.position as THREE.BufferAttribute;
    const index = geometry.index.array as ArrayLike<number>;
    const toModel = modelSpaceMatrix(model, node);
    const centroid = new THREE.Vector3();
    const materials = Array.isArray(node.material) ? node.material : [node.material];
    const groups = geometry.groups.length > 0
      ? geometry.groups
      : [{ start: 0, count: index.length, materialIndex: 0 }];
    const isRoof = (i: number): boolean => {
      centroidInModelSpace(position, index, i, toModel, centroid);
      const cx = centroid.x, cy = centroid.y, cz = centroid.z;
      // Model 1 guide loft: the hull is one uncut shell, so its inner
      // cabin skin surrounds the eye. Hide Body_Paint cabin-zone
      // triangles in cockpit and hood views, leaving hood ahead of
      // x 0.85, lower doors, dash, seats and wheel. Exterior clones
      // restore the shell unchanged.
      if (/^Body_Paint/.test(node.name) && cy > 0.55 &&
          cx < 0.85 && cx > -1.45) return true;
      if (cy < thresholdY || cx > 0.50 || cx < -1.35) return false;
      // Spare only the rear view mirror housing and its stalk, the
      // measured box in the function note above. Anything wider
      // keeps headliner and console shapes floating in frame.
      if (cx > 0.14 && cx < 0.34 && Math.abs(cz) < 0.135 && cy < 1.33) {
        return false;
      }
      // Spare the A pillar interior trim so the pillar reaches the
      // header line instead of ending in a cut at the threshold.
      if (cx > 0.10 && Math.abs(cz) > 0.50 && cy < 1.29) return false;
      return true;
    };
    let roofCount = 0;
    for (const group of groups) {
      for (let i = group.start; i + 2 < group.start + group.count; i += 3) {
        if (isRoof(i)) roofCount++;
      }
    }
    if (roofCount === 0) return;
    const nextIndex: number[] = [];
    const nextMaterials: THREE.Material[] = [];
    const nextGroups: Array<{ start: number; count: number; materialIndex: number }> = [];
    for (const group of groups) {
      const source = materials[group.materialIndex ?? 0] ?? materials[0];
      const keep: number[] = [];
      const roof: number[] = [];
      for (let i = group.start; i + 2 < group.start + group.count; i += 3) {
        (isRoof(i) ? roof : keep).push(index[i], index[i + 1], index[i + 2]);
      }
      if (keep.length > 0) {
        nextGroups.push({ start: nextIndex.length, count: keep.length, materialIndex: nextMaterials.length });
        nextMaterials.push(source);
        for (const v of keep) nextIndex.push(v);
      }
      if (roof.length > 0) {
        const clone = source.clone();
        clone.userData.arcaCockpitRoof = true;
        if (source.name === "Paint") clone.userData.arcaPaintClone = true;
        roofMaterials.push(clone);
        nextGroups.push({ start: nextIndex.length, count: roof.length, materialIndex: nextMaterials.length });
        nextMaterials.push(clone);
        for (const v of roof) nextIndex.push(v);
      }
    }
    const next = geometry.clone();
    next.setIndex(nextIndex);
    next.clearGroups();
    for (const group of nextGroups) next.addGroup(group.start, group.count, group.materialIndex);
    node.geometry = next;
    node.material = nextMaterials.length === 1 ? nextMaterials[0] : nextMaterials;
  });
  return roofMaterials;
}

function buildAuthoredKaze(
  template: THREE.Group,
  spec: CarSpec,
  colorHex: number,
  ghost: boolean,
  lod: CarDetailLevel
): BuiltCar {
  const profile = profileFor(String(spec.id));
  const dims = computeDims(spec, profile);
  const fallbackMaterials = makeMaterials(profile, colorHex, ghost, !ghost && lod <= 0);
  const model = cloneAuthoredModel(template, true);
  // GLB auto grounding and axle registration, measured from the
  // model itself: find the front and rear hub nodes, shift the car
  // so the hub midpoint sits at the physics centre of gravity
  // ((frontAxle - rearAxle) / 2), then snap the tyre contact bbox
  // to y = 0. Contract GLBs author hubs at +-wheelbase/2 on the
  // ground plane; the detailed Kaze authors them at +1.40/-1.38,
  // which this resolves to the same -0.12 m shift the old hardcoded
  // offset applied. Visual wheels, smoke, skid marks, blob shadow
  // and camera then agree with the physics axles for every car.
  const contractGlb = Boolean(findAuthoredNode(model, ["Body_Paint"]));
  {
    model.updateMatrixWorld(true);
    const frontHub = findAuthoredNode(model,
      ["WheelFL_Steer", "Wheel_FL", "WheelFL"]);
    const rearHub = findAuthoredNode(model,
      ["WheelRL_Steer", "Wheel_RL", "WheelRL"]);
    if (frontHub && rearHub) {
      const frontLocal = model.worldToLocal(
        frontHub.getWorldPosition(new THREE.Vector3()));
      const rearLocal = model.worldToLocal(
        rearHub.getWorldPosition(new THREE.Vector3()));
      const hubMid = (frontLocal.x + rearLocal.x) / 2;
      model.position.x = (spec.frontAxle - spec.rearAxle) / 2 - hubMid;
    } else if (contractGlb) {
      model.position.x = (spec.frontAxle - spec.rearAxle) / 2;
    } else {
      model.position.x = -0.12;
    }
    if (contractGlb) {
      // Contract bbox minimum is the tyre contact patch. The hero
      // Kaze authors trim 37 mm below contact, so snapping its bbox
      // would float the tyres; its ground plane stays as authored.
      model.updateMatrixWorld(true);
      const bbox = new THREE.Box3().setFromObject(model);
      if (Number.isFinite(bbox.min.y)) model.position.y -= bbox.min.y;
    }
  }
  reassignKazeFascia(model, contractGlb);
  const bodyRoot = new THREE.Group();
  bodyRoot.name = `${spec.name} authored`;
  bodyRoot.userData.authored = true;
  const chassis = new THREE.Group();
  chassis.name = "AuthoredChassis";
  bodyRoot.add(chassis);
  chassis.add(model);
  bodyRoot.updateMatrixWorld(true);

  const paintSource = authoredMaterial(model, ["Paint", "CarPaint", "BodyPaint"]);
  let paint = fallbackMaterials.paint;
  if (paintSource instanceof THREE.MeshPhysicalMaterial) {
    paint = paintSource;
  } else if (paintSource) {
    paint = new THREE.MeshPhysicalMaterial({
      color: authoredPaintColor(colorHex),
      map: paintSource.map,
      normalMap: paintSource.normalMap,
      roughnessMap: paintSource.roughnessMap,
      roughness: 0.24,
      metalness: 0,
      clearcoat: 1,
      clearcoatRoughness: 0.085,
      specularIntensity: 0.92,
      envMapIntensity: AUTHORED_ENV.Paint,
      side: THREE.DoubleSide
    });
    model.traverse((node) => {
      if (!(node instanceof THREE.Mesh)) return;
      if (Array.isArray(node.material)) {
        node.material = node.material.map((material) => material === paintSource ? paint : material);
      } else if (node.material === paintSource) {
        node.material = paint;
      }
    });
  }
  if (!ghost) presentAuthoredPaint(paint, colorHex);
  // Metalness 0 keeps the whole lifted diffuse alive on the shade
  // side; any metalness tints the reflection and eats diffuse, which
  // is how deep red went maroon. Base roughness 0.28 and a full
  // clearcoat with a tight 0.05 lobe draw two defined sky streaks
  // over the shoulder roll and the lower door crest, with the valley
  // between them falling off, instead of one broad wash over a flat
  // flank. Env stays 1.50 against the scene environment near 0.45:
  // higher values lifted shade panels but washed deep red pink, so
  // the side read now comes from the sculpted registers and the
  // sharper lobe, not from more environment.
  paint.metalness = 0;
  // Proportion pass paint: base lobe broader (0.30) so colour holds
  // as a living natural red instead of a candy mirror, clearcoat
  // lobe tighter (0.06) so the horizon reflection reads as one
  // defined band travelling over shoulder, valley and crest, env
  // down to 1.28. Sheen cut in presentAuthoredPaint: at 0.38 it
  // gave paint a fabric rim that read fake at grazing angles.
  paint.roughness = 0.30;
  paint.side = THREE.DoubleSide;
  paint.clearcoat = 1;
  paint.clearcoatRoughness = 0.08;
  paint.specularIntensity = 0.85;
  paint.envMapIntensity = AUTHORED_ENV.Paint;

  const tail = authoredMaterial(model, ["TailLens", "BrakeLight", "TailLight", "Taillight"]) ?? fallbackMaterials.tail;
  const reverse = authoredMaterial(model, ["ReverseLens", "ReverseLight"]) ?? fallbackMaterials.reverse;
  const drl = authoredMaterial(model, ["DRL", "DaytimeRunningLight"]) ?? fallbackMaterials.drl;
  const head = authoredMaterial(model, ["HeadLens", "HeadlightLens", "ProjectorLens"]) ?? fallbackMaterials.head;
  tail.emissive.set(0xc01018);
  reverse.emissive.set(0xf2f4f6);
  drl.emissive.set(0xcfe6ff);
  head.emissive.set(0xffe2a0);
  // Daytime gate frames: projectors and DRL are lens detail, not light
  // sources. Cap emissive so they stop reading as bright targets and
  // the orange graphic fascia read dies with the darker amber base.
  // The authored GLB has no separate HeadLens material, the projector
  // lenses ride the DRL primitive, so the DRL cap is the one that
  // matters; update() re-applies these caps every frame for authored
  // cars instead of forcing the old bright values back on.
  head.emissiveIntensity = 0.24;
  drl.emissiveIntensity = 0.32;
  tail.emissiveIntensity = 0.50;

  const allMaterials = new Set<THREE.Material>(fallbackMaterials.all);
  model.traverse((node) => {
    if (!(node instanceof THREE.Mesh)) return;
    // Shadow whitelist: only silhouette primitives cast. Body paint,
    // glass, carbon aero and tyre primitives are eight draws; lens,
    // interior, exhaust, caliper and trim hardware no longer pay a
    // shadow pass each. The blob contact shadow carries grounding.
    const mats = Array.isArray(node.material) ? node.material : [node.material];
    node.castShadow = !ghost && mats.some((material) =>
      /^(Paint|Glass|Carbon|Tire)$/.test(material.name));
    node.receiveShadow = true;
    const materials = Array.isArray(node.material) ? node.material : [node.material];
    for (const material of materials) {
      allMaterials.add(material);
      if (ghost) continue;
      if (material instanceof THREE.MeshStandardMaterial) {
        material.envMapIntensity = authoredEnvFor(material.name);
        // Paint marriage: the authored Kaze reflective set carries
        // the designed hero environment as its baseline envMap
        // instead of the scene HDRI probe. The scene probe horizon
        // sits wherever the photographic sky puts it, and in the
        // garage frame the vertical door reflected dark ground
        // across the whole panel, which is the flat slab read that
        // survived three geometry passes. The hero env places a
        // bright horizon strip, a dark tree band and a warm road
        // bounce at the reflection heights the flank registers
        // actually sample, with the sun blob on the world sun
        // azimuth. This is the baseline for menu, Low and Medium
        // (no dynamic probe) and for shot captures; on High and
        // Ultra the staggered cube probe in main.ts still replaces
        // envMap with the live circuit capture once its first
        // cycle completes, so driving reflections stay dynamic.
        // Matte, interior and dark hardware materials keep the
        // scene environment at their low authored intensity.
        if (/^(Paint|Glass|Rim|BrakeDisc|Carbon|LampLens|MirrorGlass|Caliper|ExhaustTip|HeadLens|Chrome)$/
            .test(material.name)) {
          const heroEnv = envTexture(true);
          if (heroEnv) {
            material.envMap = heroEnv;
            material.userData.arcaHeroEnv = true;
          }
        }
        // Contract GLBs author correct base colours per car (bronze
        // Sakura rims, yellow Toro calipers); the restated table is
        // only for the legacy hero GLB whose exporter dropped them.
        const authoredColor = contractGlb
          ? undefined : AUTHORED_COLOR[material.name];
        if (authoredColor !== undefined) material.color.set(authoredColor);
        if (material.map) material.map.anisotropy = 8;
        if (/mirror/i.test(material.name)) {
          // Rear view and side mirror glass, if the authored interior
          // splits it out: dark reflective, never a white blank card.
          material.color.set(0x10161c);
          material.metalness = 0.9;
          material.roughness = 0.05;
          if (material instanceof THREE.MeshPhysicalMaterial) {
            material.clearcoat = 1;
            material.clearcoatRoughness = 0.05;
            material.specularIntensity = 1;
          }
          material.emissive.set(0x000000);
          material.emissiveIntensity = 0;
        } else if (material.name === "Glass") {
          // Dark enough tint that the cabin reads as depth behind a sky
          // streak instead of pale seats in a hollow shell, light enough
          // that dash and harness still read through the side glass.
          material.transparent = true;
          material.side = THREE.DoubleSide;
          material.color.set(0x2b4250);
          // 0.55 opacity with a hard clearcoat and strong env: the
          // sky streak and the cabin depth both read, instead of a
          // pale hollow shell or a black glass slab. DoubleSide
          // matters on the contract glasshouse loft, whose far and
          // near shells otherwise cull into a dark interior box in
          // side view. Interior values below are darkened to match,
          // so dash and seats stay depth, not display.
          material.opacity = 0.55;
          material.envMapIntensity = 1.6;
          material.roughness = 0.03;
          material.metalness = 0;
          material.depthWrite = false;
          if (material instanceof THREE.MeshPhysicalMaterial) {
            material.clearcoat = 1;
            material.clearcoatRoughness = 0.05;
            material.specularIntensity = 1;
            material.ior = 1.45;
          }
        } else if (material.name === "Metal") {
          // Metal is now only small hardware: exhaust tips, splitter
          // struts, tow eye and interior brightwork. Lamp housing and
          // grille frame split into LampHousing and GrilleFrame in the
          // GLB, because sharing this satin grey restate is what made
          // flat housing and frame facets reflect warm sun and ground
          // as one gold sheet. Vertex color off for hardware.
          material.vertexColors = false;
          // Flat grille bars facing the sun and reflecting dry ground
          // in the probe read as a gold panel at high metalness. Darker,
          // rougher and less metallic keeps them dark hardware; the
          // steering spokes sharing this material go gunmetal, which
          // also fixes their white stripe in the cockpit.
          // Satin gunmetal with enough env to separate the bars
          // from the black mesh behind them. Vertex colour is off
          // above, so no copper tint can return through the base.
          material.metalness = 0.78;
          material.roughness = 0.40;
          material.envMapIntensity = AUTHORED_ENV.Metal;
        } else if (material.name === "AmberLens") {
          // The grille surround and bars share this material in the GLB.
          // At authored emissive it read as a flat orange graphic fascia
          // in daylight. Keep it a dark bronze lens register instead.
          material.emissive.set(0x6a3208);
          material.emissiveIntensity = 0.08;
          material.roughness = 0.32;
          if (material instanceof THREE.MeshPhysicalMaterial) {
            material.clearcoat = 0.7;
            material.clearcoatRoughness = 0.12;
          }
        } else if (material.name === "Screen") {
          // Cluster and center screen: the GLB emissive is white at
          // strength 1.1, which blew the graphics out to a pale card in
          // the cockpit. Cool tint at moderate strength keeps the dial
          // graphics readable without competing with the road.
          material.color.set(0x0a1116);
          // White emissive so the authored UI colours read as drawn;
          // the texture is now filled panels and a big dial, bright
          // enough at 1.05 without blooming over the dash.
          material.emissive.set(0xffffff);
          // 0.85 with a glossy clearcoat face: dial graphics stay
          // readable, the screen still catches a cabin reflection,
          // and it stops competing with the road through the glass.
          material.emissiveIntensity = 0.85;
          material.roughness = 0.22;
          material.metalness = 0;
          if (material instanceof THREE.MeshPhysicalMaterial) {
            material.clearcoat = 0.8;
            material.clearcoatRoughness = 0.12;
            material.specularIntensity = 0.8;
          }
        } else if (/interior|leather|fabric|headliner|dash|seat|carpet|suede|microfiber/i.test(material.name)) {
          // Cockpit surfaces are matte: high roughness, no metalness, so
          // sun through the windshield shades the dash instead of giving
          // it a satin slab highlight. Colors come from AUTHORED_COLOR.
          material.roughness = /leather/i.test(material.name) ? 0.82 : 0.92;
          material.metalness = 0;
          if (material instanceof THREE.MeshPhysicalMaterial &&
              /leather|fabric|suede/i.test(material.name)) {
            // Suede-like seat and insert surfaces: a soft sheen rim
            // separates seat, bolster and dash planes in shade
            // without a satin slab highlight across the cockpit.
            material.sheen = 0.35;
            material.sheenRoughness = 0.7;
            material.sheenColor.set(0x55504a);
          }
        } else if (material.name === "TailLens" ||
            material.name === "Taillight" || material.name === "HeadLens" ||
            material.name === "DRL" || material.name === "ReverseLens") {
          // Lens finish only. Emissive strength is capped at build
          // and in update, so daytime lamps read as deep red and
          // pale blue glass with a sky edge, not light sources.
          // Brake and reverse states still step up hard in update.
          material.roughness = 0.18;
          material.metalness = 0;
          if (material instanceof THREE.MeshPhysicalMaterial) {
            material.clearcoat = 0.9;
            material.clearcoatRoughness = 0.08;
            material.specularIntensity = 0.9;
          }
        } else if (material.name === "Trim") {
          // Fascia frame and bars are Trim and Carbon over near black
          // diffuse, yet the panel read tan gold: broad specular and
          // env reflection of warm sun and dry ground across a flat
          // panel facing the camera. Rough, non metal, low env in the
          // table keeps it dark hardware instead of a lit panel.
          material.roughness = 0.66;
          material.metalness = 0.08;
          // Low specular level: flat trim reflected sun and warm
          // ground as a grey or gold sheet at default F0.
          if (material instanceof THREE.MeshPhysicalMaterial) {
            material.specularIntensity = 0.38;
          }
        } else if (material.name === "LampLens") {
          material.transparent = true;
          material.color.set(0x2c3842);
          // Thinner shell, harder reflection: projector and DRL
          // detail shows through, the lens edge still catches sky.
          material.opacity = 0.10;
          material.roughness = 0.03;
          material.metalness = 0;
          material.depthWrite = false;
          if (material instanceof THREE.MeshPhysicalMaterial) {
            material.clearcoat = 1;
            material.clearcoatRoughness = 0.05;
            material.specularIntensity = 1;
          }
        } else if (material.name === "Grille") {
          // Alpha tested mesh over a deep cavity. A lower threshold
          // keeps the diamond holes open at distance instead of the
          // mip average closing them into vertical bars. Feel batch 4
          // diamonds are larger with thinner strands, so the
          // threshold drops with them or the mesh closes into a
          // solid sheet behind the slats at garage distance.
          material.transparent = false;
          material.alphaTest = 0.22;
          // The grille map strands peak near 12 of 255. A 2.2x HDR
          // multiplier lifts them to dark gray hardware over the
          // black cavity instead of one flat black panel, while the
          // alpha holes stay open. Slight blue keeps it cool against
          // warm sun and dry ground reflection.
          material.color.setRGB(1.55, 1.60, 1.70);
          material.side = THREE.DoubleSide;
          // Matte and non metal: the curved mesh must stay a dark
          // cavity in direct sun, never a reflective sheet.
          material.roughness = 0.80;
          material.metalness = 0;
          if (material instanceof THREE.MeshPhysicalMaterial) {
            material.specularIntensity = 0.28;
          }
        } else if (material.name === "Plate") {
          // White multiplier: the plate map is already mid gray, the
          // old 0xd6d6d6 factor grayed the text down again.
          material.color.set(0xffffff);
          material.roughness = 0.38;
          material.metalness = 0;
          // Front side only, matching the authored single sided
          // plate: the mirrored back of the panel can never render
          // through the recess or the glass. The plate is not
          // mirrored in the GLB and must not be flipped here.
          // Measured on all three LODs: one quad at x -2.394 to
          // -2.392 with a 2 mm rake, u rises from 0 at z -0.26 to 1
          // at z 0.26, and +Z is the right hand side of a viewer
          // behind the car, so u rises toward viewer right and
          // ARCA-01 reads left to right in chase view. There is no
          // front plate by design, so the garage front view carries
          // no plate text. Flipping would mirror a correct plate.
          // This guard only normalizes a stray repeat, offset or
          // rotation on a cloned texture, so a shared template
          // texture is never mutated.
          material.side = THREE.FrontSide;
          if (material.map) {
            const map = material.map;
            if (map.repeat.x !== 1 || map.repeat.y !== 1 ||
                map.offset.x !== 0 || map.offset.y !== 0 ||
                map.rotation !== 0) {
              const cloned = map.clone();
              cloned.repeat.set(1, 1);
              cloned.offset.set(0, 0);
              cloned.rotation = 0;
              cloned.wrapS = THREE.ClampToEdgeWrapping;
              cloned.wrapT = THREE.ClampToEdgeWrapping;
              cloned.colorSpace = THREE.SRGBColorSpace;
              cloned.anisotropy = 8;
              cloned.needsUpdate = true;
              material.map = cloned;
            }
          }
        } else if (material.name === "Chrome") {
          material.metalness = 1.0;
          material.roughness = 0.14;
          if (material instanceof THREE.MeshPhysicalMaterial) {
            material.clearcoat = 0.6;
            material.clearcoatRoughness = 0.08;
          }
        } else if (material.name === "Rim") {
          // Graphite rim, not silver and not gold: mid graphite
          // base in the table, hero env and a tighter lobe so the
          // chunkier spokes separate from the tire and arch shadow
          // in flat light without reading as silver hardware.
          material.roughness = 0.32;
          material.metalness = 0.85;
        } else if (material.name === "BrakeDisc") {
          // Disc map mean is mid gray already; a small lift plus
          // env separates drilled face, hat and caliper behind the
          // spokes.
          material.color.setRGB(1.12, 1.14, 1.16);
          material.roughness = 0.34;
          material.metalness = 0.90;
        } else if (material.name === "Caliper") {
          material.roughness = 0.30;
          material.metalness = 0.05;
          if (material instanceof THREE.MeshPhysicalMaterial) {
            material.clearcoat = 0.65;
            material.clearcoatRoughness = 0.18;
          }
        } else if (material.name === "Tire") {
          material.roughness = 0.92;
          material.metalness = 0;
          if (material instanceof THREE.MeshPhysicalMaterial) {
            material.specularIntensity = 0.32;
          }
        } else if (material.name === "ExhaustMetal" ||
            material.name === "ExhaustTip") {
          material.metalness = 0.90;
          material.roughness = material.name === "ExhaustTip" ? 0.28 : 0.34;
          if (material instanceof THREE.MeshPhysicalMaterial) {
            material.clearcoat = 0.5;
            material.clearcoatRoughness = 0.20;
          }
        } else if (material.name === "Rubber") {
          // Tire map tread peaks near 8 of 255 and sidewall ticks
          // near 27. A 1.7x multiplier keeps the tire black while
          // tread, shoulder and sidewall rings separate in sun.
          material.color.setRGB(1.7, 1.7, 1.75);
          material.roughness = 0.90;
          material.metalness = 0;
          if (material instanceof THREE.MeshPhysicalMaterial) {
            material.specularIntensity = 0.32;
          }
        } else if (material.name === "LampHousing") {
          // Dark cool housing, low metalness and low env: the flat
          // plate facing the garage camera must stay near black blue
          // grey under warm sun, never a gold or silver sheet.
          material.vertexColors = true;
          material.metalness = 0.45;
          material.roughness = 0.42;
          material.envMapIntensity = AUTHORED_ENV.LampHousing;
          material.emissive.set(0x000000);
          material.emissiveIntensity = 0;
          if (material instanceof THREE.MeshPhysicalMaterial) {
            material.clearcoat = 0.5;
            material.clearcoatRoughness = 0.18;
            material.specularIntensity = 0.35;
          }
        } else if (material.name === "GrilleFrame") {
          // Grille frame, louvers, fins and emblem: same dark cool
          // contract as the housing, slightly more metallic so the
          // frame separates from the black mesh behind it.
          material.vertexColors = true;
          material.metalness = 0.55;
          material.roughness = 0.42;
          material.envMapIntensity = AUTHORED_ENV.GrilleFrame;
          material.emissive.set(0x000000);
          material.emissiveIntensity = 0;
          if (material instanceof THREE.MeshPhysicalMaterial) {
            material.specularIntensity = 0.32;
          }
        } else if (material.name === "AeroCarbon") {
          // Splitter, canards and skirts. No HDR lift: the Carbon
          // multiplier below exists for roof and wing weave and
          // turned the splitter into a grey shelf.
          material.vertexColors = true;
          material.color.setRGB(1.05, 1.08, 1.15);
          material.metalness = 0.05;
          // Rough and low specular: the skirt top ledge faces the
          // sky and reflected the probe as a silver sill band at
          // roughness 0.52. Splitter and canards share the contract
          // and stay dark hardware, which is the same trade.
          material.roughness = 0.55;
          material.envMapIntensity = AUTHORED_ENV.AeroCarbon;
          if (material instanceof THREE.MeshPhysicalMaterial) {
            material.clearcoat = 0.15;
            material.clearcoatRoughness = 0.40;
            material.specularIntensity = 0.30;
          }
        } else if (material.name === "Carbon") {
          // The fascia panel is Carbon with a near black map and grey
          // vertex AO, yet it read as a gold panel in every garage
          // frame: clearcoat reflection of the warm sun and ground
          // HDRI across a flat panel facing the camera. Weaker, rougher
          // clearcoat and lower env keep carbon dark with a sheen
          // instead of a bronze wash. Roof and splitter share this and
          // lose a little gloss, which is the right trade.
          // The carbon map peaks near 14 of 255, so at a white
          // multiplier the weave is invisible and only the clearcoat
          // wash showed, which read gold. Lift the map itself with
          // a cool HDR multiplier and give the clearcoat a real but
          // controlled lobe: weave reads dark, the streak stays
          // neutral, and the fascia stops being a bronze panel.
          // The HDR lift assumes the near-black carbon map; contract
          // GLBs ship no map and author the dark base directly.
          if (material.map) material.color.setRGB(0.20, 0.21, 0.23);
          material.roughness = 0.62;
          if (material instanceof THREE.MeshPhysicalMaterial) {
            material.clearcoat = 0.18;
            material.clearcoatRoughness = 0.42;
            material.specularIntensity = 0.30;
          }
        }
        material.needsUpdate = true;
      }
    }
    if (ghost) {
      node.material = Array.isArray(node.material)
        ? node.material.map(() => fallbackMaterials.ghost)
        : fallbackMaterials.ghost;
      node.castShadow = false;
    }
  });

  // After material tuning, so roof clones inherit the tuned values.
  // Ghost cars are only ever seen from outside; skip the split there.
  const cockpitRoofMaterials = ghost ? [] : splitCockpitRoof(model, spec.height - 0.16);
  for (const material of cockpitRoofMaterials) allMaterials.add(material);

  const wheelDefs = [
    { names: ["WheelFL_Steer", "Wheel_FL", "WheelFL", "FrontLeftWheel"], spinNames: ["WheelFL_Spin"], caliper: "Caliper_FL", front: true, side: -1 },
    { names: ["WheelFR_Steer", "Wheel_FR", "WheelFR", "FrontRightWheel"], spinNames: ["WheelFR_Spin"], caliper: "Caliper_FR", front: true, side: 1 },
    { names: ["WheelRL_Steer", "Wheel_RL", "WheelRL", "RearLeftWheel"], spinNames: ["WheelRL_Spin"], caliper: "Caliper_RL", front: false, side: -1 },
    { names: ["WheelRR_Steer", "Wheel_RR", "WheelRR", "RearRightWheel"], spinNames: ["WheelRR_Spin"], caliper: "Caliper_RR", front: false, side: 1 }
  ] as const;
  const wheels: WheelRig[] = [];
  for (const def of wheelDefs) {
    // Use the authored nodes as they are. The Steer and Spin empties load
    // as plain Object3D, so gating on THREE.Group here used to wrap the
    // spin node in a fresh Group that was never added to the car: the
    // wheel meshes were orphaned and only the calipers, siblings of Spin
    // under Camber, stayed in the arches.
    const found = findAuthoredNode(model, [...def.names]);
    if (found instanceof THREE.Mesh) {
      // Contract GLB: Wheel_* is the tyre and rim mesh itself, with
      // Rotor_* as its child and Caliper_* as a root sibling. The
      // old path spun only the rotor while the tyre stood still.
      // Wrap it: steer group at the hub, spin group inside, wheel
      // mesh and rotor under spin, caliper under steer so it
      // follows steering and suspension without spinning.
      bodyRoot.updateMatrixWorld(true);
      const hub = bodyRoot.worldToLocal(
        found.getWorldPosition(new THREE.Vector3()));
      const steer = new THREE.Group();
      steer.name = `${found.name}_SteerRig`;
      steer.position.copy(hub);
      bodyRoot.add(steer);
      const spin = new THREE.Group();
      spin.name = `${found.name}_SpinRig`;
      steer.add(spin);
      spin.attach(found);
      const caliper = findAuthoredNode(model, [def.caliper]);
      if (caliper) steer.attach(caliper);
      wheels.push({ steer, spin, front: def.front, side: def.side, baseY: steer.position.y });
      continue;
    }
    const steer: THREE.Object3D = found ?? new THREE.Group();
    if (!found) {
      steer.position.set(
        def.front ? spec.frontAxle : -spec.rearAxle,
        spec.wheelRadius,
        def.side * spec.trackWidth / 2
      );
    }
    bodyRoot.attach(steer);
    let spinNode = findAuthoredNode(steer, [...def.spinNames]);
    if (!spinNode) {
      spinNode = steer.children.find((child) => /spin/i.test(child.name)) ?? null;
    }
    const spin: THREE.Object3D = spinNode ?? new THREE.Group();
    if (!spinNode) {
      // The spin group must already sit at the hub before attach()
      // moves the wheel primitives under it. Contract GLBs load
      // Wheel_* as a multi-primitive Group at the hub, not a Mesh.
      // Attaching its children to a detached identity group first
      // baked the hub offset into every child, then adding that
      // group under steer applied the hub a second time: all four
      // wheels floated at twice their hub offset in 0.18.0.
      steer.add(spin);
      bodyRoot.updateMatrixWorld(true);
      const children = [...steer.children].filter((child) => child !== spin);
      for (const child of children) spin.attach(child);
    }
    // Contract calipers are root siblings of the wheel group; attach
    // them to steer so suspension and steering carry them while the
    // rotor spins inside. Hero calipers already ride under Camber
    // and use a different name, so this never double-attaches.
    const caliper = findAuthoredNode(model, [def.caliper]);
    if (caliper && caliper.parent !== steer) steer.attach(caliper);
    wheels.push({ steer, spin, front: def.front, side: def.side, baseY: steer.position.y });
  }

  const cabinNode = findAuthoredNode(model, ["Cabin", "Greenhouse", "Glasshouse"]);
  const cabinGroup: THREE.Object3D = cabinNode ?? new THREE.Group();
  if (!cabinNode) chassis.add(cabinGroup);
  const interiorNode = findAuthoredNode(model, ["Interior", "Cockpit", "CabinInterior"]);
  const glassNode = findAuthoredNode(model, ["Glass", "Windshield", "Windows"]);
  const glassMesh = glassNode ?? null;
  const headlinerNode = findAuthoredNode(model, ["Headliner"]);
  const headlinerMesh = headlinerNode ?? null;

  let steeringSpin: THREE.Group | null = null;
  const steeringNode = findAuthoredNode(model, ["SteeringWheelSpin", "SteeringWheel"]);
  if (steeringNode) {
    if (/spin/i.test(steeringNode.name) && steeringNode instanceof THREE.Group) {
      steeringSpin = steeringNode;
    } else {
      steeringSpin = new THREE.Group();
      steeringSpin.name = "SteeringWheelSpinAdapter";
      const parent = steeringNode.parent ?? chassis;
      steeringSpin.position.copy(steeringNode.position);
      steeringSpin.quaternion.copy(steeringNode.quaternion);
      parent.add(steeringSpin);
      steeringSpin.attach(steeringNode);
    }
  }

  const interiorGroup = new THREE.Group();
  interiorGroup.name = "AuthoredInterior";
  chassis.add(interiorGroup);
  bodyRoot.updateMatrixWorld(true);
  if (interiorNode) interiorGroup.attach(interiorNode);
  if (steeringSpin) interiorGroup.attach(steeringSpin);

  const flameGroup = new THREE.Group();
  flameGroup.name = "AuthoredExhaustFlames";
  flameGroup.visible = false;
  const flameOuter = new THREE.MeshBasicMaterial({
    color: 0xff7a26, transparent: true, opacity: 0.55,
    blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide
  });
  const flameInner = new THREE.MeshBasicMaterial({
    color: 0xffb03a, transparent: true, opacity: 0.78,
    blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide
  });
  const flameCore = new THREE.MeshBasicMaterial({
    color: 0xfff3c4, transparent: true, opacity: 0.95,
    blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide
  });
  allMaterials.add(flameOuter);
  allMaterials.add(flameInner);
  allMaterials.add(flameCore);
  let anchors = ["ExhaustFlameL", "ExhaustFlameR", "ExhaustFlameFL", "ExhaustFlameFR"]
    .map((name) => findAuthoredNode(model, [name]))
    .filter((node): node is THREE.Object3D => Boolean(node));
  if (!anchors.length) {
    // Contract GLBs mark the tips with Exhaust_L/R node translations.
    anchors = ["Exhaust_L", "Exhaust_R"]
      .map((name) => findAuthoredNode(model, [name]))
      .filter((node): node is THREE.Object3D => Boolean(node));
  }
  const flamePoints: THREE.Vector3[] = [];
  if (anchors.length) {
    bodyRoot.updateMatrixWorld(true);
    for (const anchor of anchors) {
      const point = new THREE.Vector3();
      anchor.getWorldPosition(point);
      flamePoints.push(bodyRoot.worldToLocal(point));
    }
  } else {
    for (const tip of exhaustLayout(dims, profile)) {
      flamePoints.push(new THREE.Vector3(dims.tailX - 0.085, tip.y, tip.z));
    }
  }
  for (const point of flamePoints) {
    const outer = new THREE.Mesh(new THREE.ConeGeometry(0.06, 0.52, 14, 1, true), flameOuter);
    outer.rotation.z = Math.PI / 2;
    outer.position.copy(point).x -= 0.26;
    outer.renderOrder = 7;
    const inner = new THREE.Mesh(new THREE.ConeGeometry(0.04, 0.38, 12, 1, true), flameInner);
    inner.rotation.z = Math.PI / 2;
    inner.position.copy(point).x -= 0.19;
    inner.renderOrder = 7;
    const core = new THREE.Mesh(new THREE.ConeGeometry(0.021, 0.22, 10, 1, true), flameCore);
    core.rotation.z = Math.PI / 2;
    core.position.copy(point).x -= 0.11;
    core.renderOrder = 7;
    flameGroup.add(outer, inner, core);
  }
  const flameLight = new THREE.PointLight(0xff8a3a, 0, 5.5, 2.2);
  flameLight.position.set(dims.tailX - 0.45, dims.ride + 0.3, 0);
  flameGroup.add(flameLight);
  chassis.add(flameGroup);

  const driverNode = findAuthoredNode(model, ["Driver"]);
  const driverHeadNode = findAuthoredNode(model, ["DriverHead"]);
  if (driverNode) interiorGroup.attach(driverNode);

  const materials: MaterialSet = {
    byBucket: { ...fallbackMaterials.byBucket, paint },
    all: [...allMaterials],
    paint,
    ghost: fallbackMaterials.ghost,
    tail,
    reverse,
    drl,
    head,
    disc: ([...allMaterials].find((m) =>
      m instanceof THREE.MeshStandardMaterial && /brakedisc/i.test(m.name)
    ) as THREE.MeshStandardMaterial | undefined) ?? fallbackMaterials.disc
  };
  return {
    bodyRoot, chassis, cabinGroup, interiorGroup, glassMesh, glowMesh: null,
    headlinerMesh, wheels, steeringSpin, flameGroup, flameOuter, flameInner,
    flameCore, flameLight,
    materials, dims, profile, authored: true, cockpitRoofMaterials,
    driverGroup: driverNode ?? null, driverHead: driverHeadNode ?? null
  };
}

function disposeBuilt(built: BuiltCar): void {
  built.bodyRoot.traverse((object) => {
    const mesh = object as THREE.Mesh;
    // Authored GLB clones share cached template geometry. Only the small
    // runtime exhaust flame cones are owned by this view.
    if (mesh.geometry && (!built.authored || built.flameGroup.children.includes(mesh))) {
      mesh.geometry.dispose();
    }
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
  private detailLevel: CarDetailLevel = 0;
  private viewMode: CarViewMode = "exterior";
  private roll = 0;
  private pitch = 0;
  private heave = 0;
  private rollVelocity = 0;
  private pitchVelocity = 0;
  private heaveVelocity = 0;
  private steeringVisual = 0;
  private steeringVelocity = 0;
  private flameIntensity = 0;
  private flameBlue = false;
  private time = 0;
  private blobMaterial: THREE.MeshBasicMaterial;
  private blobTexture: THREE.Texture | null = null;
  private authoredGeneration = 0;

  constructor(
    specOrId?: CarSpec | CarId | string | boolean,
    colorHex?: number | boolean,
    ghost = false,
    detailLevel: CarDetailLevel = 0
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
    this.detailLevel = detailLevel;
    this.spec = resolveSpec(specOrId);
    this.colorHex = typeof colorHex === "number" ? colorHex : specColor(this.spec);
    this.blobMaterial = new THREE.MeshBasicMaterial({
      transparent: true, opacity: ghost ? 0.5 : 1, depthWrite: false
    });
    this.blobShadow = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), this.blobMaterial);
    this.blobShadow.rotation.x = -Math.PI / 2;
    this.blobShadow.renderOrder = 2;
    this.built = buildCar(this.spec, this.colorHex, this.ghost, this.detailLevel);
    this.group.add(this.built.bodyRoot);
    this.refreshBlob();
    this.applyViewMode();
    this.loadAuthoredCar();
  }

  setCar(specOrId: CarSpec | CarId | string, colorHex?: number): void {
    this.spec = resolveSpec(specOrId);
    this.colorHex = typeof colorHex === "number" ? colorHex : specColor(this.spec);
    this.rebuild();
    this.roll = 0;
    this.pitch = 0;
    this.heave = 0;
    this.rollVelocity = 0;
    this.pitchVelocity = 0;
    this.heaveVelocity = 0;
    this.steeringVelocity = 0;
    this.flameIntensity = 0;
    this.refreshBlob();
  }

  /**
   * Set the detail tier: 0 High, 1 Medium, 2 Low. The car is rebuilt at
   * the new tier, so visible triangles and draws really drop at Medium
   * and Low. Calling with the current level is a no-op, which makes it
   * safe to drive from a quality setting or a distance check each frame.
   * Ghost cars always build at Low with no interior, whatever level was
   * requested. The requested level is kept and applies if the same view
   * is later rebuilt as a non ghost through setCar on a fresh instance.
   */
  setDetailLevel(level: CarDetailLevel): void {
    const next: CarDetailLevel = level === -1 || level === 1 || level === 2 ? level : 0;
    if (next === this.detailLevel) return;
    this.detailLevel = next;
    this.rebuild();
  }

  getDetailLevel(): CarDetailLevel {
    return this.detailLevel;
  }

  /** Tier actually built. Ghost cars report 2, the Low tier. */
  getEffectiveDetailLevel(): CarDetailLevel {
    return this.ghost ? 2 : this.detailLevel;
  }

  isGhost(): boolean {
    return this.ghost;
  }

  getCarId(): string {
    return String(this.spec.id);
  }

  /** Triangle and draw inventory for this view. See carViewStats. */
  stats(): CarViewStats {
    return carViewStats(this);
  }

  dispose(): void {
    this.group.remove(this.built.bodyRoot);
    disposeBuilt(this.built);
    this.blobShadow.geometry.dispose();
    this.blobMaterial.dispose();
    if (this.blobTexture) this.blobTexture.dispose();
  }

  private rebuild(): void {
    const old = this.built;
    this.group.remove(old.bodyRoot);
    disposeBuilt(old);
    this.built = buildCar(this.spec, this.colorHex, this.ghost, this.detailLevel);
    this.group.add(this.built.bodyRoot);
    this.applyViewMode();
    this.loadAuthoredCar();
  }

  private loadAuthoredCar(): void {
    const generation = ++this.authoredGeneration;
    // Publish hero readiness for the loading gate. Procedural cars are
    // built synchronously and ready now; the Kaze GT is ready when its
    // authored model lands or when the procedural fallback settles
    // after a load failure. Gating on the authored Kaze dataset alone
    // locked every other car, and a failed Kaze load, out of the game.
    const publishHero = (ready: boolean): void => {
      if (typeof document === "undefined" || this.ghost) return;
      document.body.dataset.arcaHeroCarReady = ready ? "1" : "0";
      document.body.dataset.arcaHeroCarId = String(this.spec.id);
    };
    if (typeof window === "undefined") return;
    publishHero(false);
    const lodIndex = this.ghost || this.detailLevel === 2 ? 2
      : this.detailLevel === 1 ? 1 : 0;
    // All four cars load authored contract GLBs; the Kaze set lives
    // in the models directory (research redesign, same node and
    // grounding contract). Procedural remains only as load failure
    // fallback for every car.
    const lodFile = this.spec.modelLods[lodIndex];
    const spec = this.spec;
    const colorHex = this.colorHex;
    const ghost = this.ghost;
    const detailLevel = this.detailLevel;
    void loadAuthoredModel(lodFile).then((template) => {
      if (generation !== this.authoredGeneration) return;
      if (String(this.spec.id) !== String(spec.id) || this.ghost !== ghost ||
          this.detailLevel !== detailLevel) return;
      const old = this.built;
      const authored = buildAuthoredKaze(template, spec, this.colorHex, ghost, detailLevel);
      this.group.remove(old.bodyRoot);
      disposeBuilt(old);
      this.built = authored;
      this.group.add(authored.bodyRoot);
      this.applyViewMode();
      // Hero only: the ghost loads LOD2 through the same path and used
      // to overwrite this dataset, making capture manifests report the
      // ghost file for a High hero frame.
      if (typeof document !== "undefined" && !ghost) {
        document.body.dataset.arcaAuthoredKaze = lodFile;
        document.body.dataset.arcaKazeMaterials = JSON.stringify(
          kazeMaterialAudit(authored.bodyRoot));
      }
      publishHero(true);
      void colorHex;
    }).catch((error: unknown) => {
      if (generation !== this.authoredGeneration) return;
      // The procedural fallback is the hero car now. Settle the gate
      // instead of leaving loading waiting on a model that failed.
      publishHero(true);
      if (typeof console !== "undefined") {
        console.warn("Authored car failed to load, procedural fallback remains.", error);
      }
    });
  }

  /** Staging diagnostics: authored state plus live wheel rig transforms,
   *  so capture tooling can prove spin and steer move the authored nodes
   *  instead of trusting a still frame. */
  /** Authored Kaze material audit after runtime restatement. */
  materialAudit(): KazeMaterialAuditEntry[] {
    return kazeMaterialAudit(this.built.bodyRoot);
  }

  wheelDiagnostics(): {
    authored: boolean; detailLevel: number; ghost: boolean;
    wheels: Array<{ front: boolean; side: number; spin: number; steer: number;
      x: number; y: number; z: number }>;
  } {
    const pos = new THREE.Vector3();
    return {
      authored: Boolean(this.built.authored),
      detailLevel: this.detailLevel,
      ghost: this.ghost,
      wheels: this.built.wheels.map((wheel) => {
        wheel.spin.getWorldPosition(pos);
        return {
          front: wheel.front, side: wheel.side,
          spin: wheel.spin.rotation.z, steer: wheel.steer.rotation.y,
          x: pos.x, y: pos.y, z: pos.z
        };
      })
    };
  }

  setColor(colorHex: number): void {
    this.colorHex = colorHex;
    if (this.ghost) {
      this.built.materials.ghost.color
        .set(colorHex)
        .lerp(new THREE.Color(0xbfe6f2), 0.72);
    } else if (this.built.authored) {
      presentAuthoredPaint(this.built.materials.paint, colorHex);
      // Roof paint clones from splitCockpitRoof carry their own color
      // and sheen; keep them in step or the roof stays the old color
      // in the garage.
      for (const material of this.built.cockpitRoofMaterials ?? []) {
        if (!material.userData.arcaPaintClone) continue;
        if (material instanceof THREE.MeshPhysicalMaterial) {
          presentAuthoredPaint(material, colorHex);
        } else if (material instanceof THREE.MeshStandardMaterial) {
          material.color.copy(authoredPaintColor(colorHex));
        }
      }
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
    // Authored roof and headliner triangles live in cloned materials
    // (splitCockpitRoof); hide them in cockpit and hood so the header
    // band leaves the frame, restore them for exterior. Named roof,
    // headliner, visor or overhead nodes from a future GLB split get
    // the same treatment. The mirror is deliberately not matched.
    for (const material of built.cockpitRoofMaterials ?? []) {
      material.visible = this.viewMode === "exterior";
    }
    built.bodyRoot.traverse((node) => {
      if (/headliner|visor|overhead|^roof/i.test(node.name)) {
        node.visible = this.viewMode === "exterior";
      }
    });
    built.interiorGroup.visible = this.viewMode === "exterior" || this.viewMode === "cockpit";
    if (built.driverGroup) built.driverGroup.visible = this.viewMode === "exterior";
    if (built.glassMesh) built.glassMesh.visible = this.viewMode === "exterior";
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
    // The whole group rides the fitted road plane: yaw, then road
    // roll, then road pitch in car local axes. The old yaw only
    // group stayed level on an 18 percent descent, so the nose
    // floated and the rear tyres sank by roughly half a metre
    // across the wheelbase. Chassis pitch and roll below are only
    // the small dynamic load offsets on top of the road plane.
    this.group.position.set(state.x, state.y + 0.02, state.z);
    this.group.rotation.order = "YXZ";
    this.group.rotation.set(
      clamp(state.groundRoll ?? 0, -0.22, 0.22),
      -state.yaw,
      clamp(state.groundPitch ?? 0, -0.30, 0.30)
    );

    const suspension = state.suspension ?? [0, 0, 0, 0];
    const speed = Math.hypot(state.forwardSpeed, state.sideSpeed);
    const heaveTarget = (suspension[0] + suspension[1] + suspension[2] + suspension[3]) / 4 * 0.25;
    const rollTarget = clamp(
      state.sideSpeed * 0.012 + state.yawRate * speed * 0.0016,
      -0.055, 0.055);
    const pitchTarget = clamp(
      state.loadTransfer * 0.34
        - clamp(brake, 0, 1) * clamp(speed / 30, 0, 1) * 0.010,
      -0.040, 0.040);
    // Secondary motion timing: underdamped springs give the body
    // anticipation, follow-through, and settle after load changes,
    // while the group above stays locked to the fitted road plane
    // so contact patches never float or sink for style. Overshoot
    // is clamped to a few centimetres and degrees.
    const spring = (
      value: number, velocity: number, target: number,
      omega: number, zeta: number, limit: number
    ): [number, number] => {
      const accel = omega * omega * (target - value) - 2 * zeta * omega * velocity;
      const nextVelocity = clamp(velocity + accel * step, -limit * omega, limit * omega);
      return [clamp(value + nextVelocity * step, -limit, limit), nextVelocity];
    };
    [this.heave, this.heaveVelocity] = spring(
      this.heave, this.heaveVelocity, heaveTarget, 11, 0.58, 0.045);
    [this.roll, this.rollVelocity] = spring(
      this.roll, this.rollVelocity, rollTarget, 10, 0.60, 0.070);
    [this.pitch, this.pitchVelocity] = spring(
      this.pitch, this.pitchVelocity, pitchTarget, 9, 0.56, 0.052);
    const idleShake = Math.sin(this.time * 43) * 0.0012
      * clamp((state.rpm ?? 1000) / 6500, 0, 1) * (speed < 2 ? 1 : 0.35);
    built.chassis.position.y = this.heave + idleShake;
    built.chassis.rotation.x = this.roll;
    built.chassis.rotation.z = this.pitch;

    built.wheels.forEach((wheel, index) => {
      wheel.steer.position.y = wheel.baseY + clamp((suspension[index] ?? 0) * 0.92, -0.080, 0.085);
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
      const steerAccel = 18 * 18 * (target - this.steeringVisual)
        - 2 * 0.78 * 18 * this.steeringVelocity;
      this.steeringVelocity += steerAccel * step;
      this.steeringVisual += this.steeringVelocity * step;
      built.steeringSpin.rotation.x = this.steeringVisual;
    }

    if (built.driverHead) {
      // Head turns toward the drift exit: steering demand plus the
      // velocity slip angle, smoothed and clamped like a neck.
      const slip = Math.atan2(state.sideSpeed,
        Math.max(6, Math.abs(state.forwardSpeed)));
      const target = clamp(state.steerAngle * 0.55 - slip * 0.65, -0.85, 0.85);
      built.driverHead.rotation.y +=
        (target - built.driverHead.rotation.y) * Math.min(1, step * 7);
    }

    if (!this.ghost) {
      // Authored caps stay capped here: this block used to force DRL to
      // 0.85 and head to 0.65 every frame, undoing the build time caps
      // and turning the projector lenses into bright targets in daylight.
      const authored = Boolean(built.authored);
      // Authored daytime caps: tail 0.50 and DRL 0.32 read as lens
      // glass in sun, brake still steps to about 3.0 and reverse to
      // 2.4, so state changes stay unmistakable in chase view.
      built.materials.tail.emissiveIntensity = authored
        ? 0.50 + clamp(brake, 0, 1) * 2.7
        : 0.55 + clamp(brake, 0, 1) * 3.2;
      built.materials.reverse.emissiveIntensity = state.forwardSpeed < -0.35 ? 2.4 : 0.06;
      built.materials.drl.emissiveIntensity = authored ? 0.32 : 0.55;
      built.materials.head.emissiveIntensity = authored ? 0.24 : 0.45;
      // Brake disc heat glow: dull red first, then orange at full
      // cook. One shared disc material, so the hottest wheel sets
      // the read; per wheel smoke in Effects carries the split.
      const heat = Math.max(0, ...(state.brakeHeat ?? [0, 0, 0, 0]));
      const glow = clamp((heat - 0.38) / 0.62, 0, 1);
      built.materials.disc.emissive.setRGB(
        glow * 1.0, glow * glow * 0.22, glow * glow * glow * 0.03);
      built.materials.disc.emissiveIntensity = glow * 2.6;
    }

    // Exhaust flame from the sim energy model. Bangs flash hard and
    // short, overrun crackle licks smaller, boost holds a short blue
    // tongue. Per car tune scales length: V10 longest, Alpen shortest.
    const flameTarget = clamp(state.exhaustFlame ?? state.exhaustPop ?? 0, 0, 1);
    if (flameTarget > this.flameIntensity) this.flameIntensity = flameTarget;
    else this.flameIntensity = Math.max(flameTarget, this.flameIntensity * Math.exp(-step * 11));
    const nitroFlame = state.nitroActive
      ? (0.42 + 0.3 * state.boostLevel) * (0.9 + 0.1 * Math.sin(this.time * 71))
      : 0;
    const shown = clamp(Math.max(this.flameIntensity, nitroFlame), 0, 1);
    const blue = nitroFlame > this.flameIntensity * 0.92 && state.nitroActive;
    if (blue !== this.flameBlue) {
      this.flameBlue = blue;
      built.flameOuter.color.set(blue ? 0x2f7bff : 0xff6a1a);
      built.flameInner.color.set(blue ? 0x7fc4ff : 0xffb03a);
      built.flameCore.color.set(blue ? 0xe8f6ff : 0xfff3c4);
      built.flameLight.color.set(blue ? 0x4f9dff : 0xff8a3a);
    }
    built.flameGroup.visible = false; // retired: ExhaustFxSystem owns flames
    if (built.flameGroup.visible) {
      const flicker = 0.88 + 0.2 * Math.sin(this.time * 97) + 0.09 * Math.sin(this.time * 151);
      const tune = this.spec.exhaustFlame;
      built.flameGroup.scale.set(
        (0.3 + shown * 1.45 * flicker) * tune,
        0.62 + shown * 0.58,
        0.62 + shown * 0.58);
      built.flameOuter.opacity = 0.28 + shown * 0.42;
      built.flameInner.opacity = 0.4 + shown * 0.5;
      built.flameCore.opacity = 0.55 + shown * 0.45;
      built.flameLight.intensity = shown * shown * 26 * tune;
    } else {
      built.flameLight.intensity = 0;
    }

    // Contact shadow offset away from the sun azimuth, matching
    // the cast shadow direction, so the blob reinforces the real
    // shadow instead of sitting as a centred ellipse under the car
    // while the sun shadow falls to one side.
    const sunHoriz = Math.hypot(ENV_SUN_DIRECTION[0], ENV_SUN_DIRECTION[2]);
    this.blobShadow.position.set(
      state.x - (ENV_SUN_DIRECTION[0] / sunHoriz) * 0.30,
      state.y + 0.035,
      state.z - (ENV_SUN_DIRECTION[2] / sunHoriz) * 0.30
    );
    // Contact shadow lies in the same road plane as the tyres.
    // A flat blob on a steep grade buried its uphill half and
    // floated the downhill half away from the contact patches.
    this.blobShadow.quaternion.copy(this.group.quaternion).multiply(BLOB_BASE_QUATERNION);
    const blobScale = 1 + clamp(-this.heave, -0.04, 0.07);
    this.blobShadow.scale.set(blobScale, blobScale, 1);
  }
}

// ---------------------------------------------------------------------------
// Geometry inventory. Counts meshes in the view group with a visible chain
// from the group root, in the current view mode. The blob shadow lives
// outside the group and is not counted. The exhaust flame group is hidden
// unless a pop or nitro is active, so it is excluded from the visible
// counts and included in the total counts. Shadow pass draws are not
// counted; drawCalls is the main pass mesh count.
// ---------------------------------------------------------------------------

export interface CarViewStats {
  carId: string;
  ghost: boolean;
  /** Requested detail level: 0 High, 1 Medium, 2 Low. */
  detailLevel: CarDetailLevel;
  /** Tier actually built. Ghost cars always build Low, level 2. */
  effectiveDetailLevel: CarDetailLevel;
  /** Triangles in meshes with a visible chain from the group root. */
  triangles: number;
  /** Visible meshes, one main pass draw each. */
  drawCalls: number;
  /** Triangles in every mesh in the group, visible or not. */
  totalTriangles: number;
  /** Every mesh in the group, visible or not. */
  totalDrawCalls: number;
  /** Visible triangles and draws keyed by bucket mesh name. */
  byBucket: Record<string, { triangles: number; drawCalls: number }>;
}

export interface CarViewInventoryEntry {
  ultra: CarViewStats;
  high: CarViewStats;
  medium: CarViewStats;
  low: CarViewStats;
  ghost: CarViewStats;
}

export type CarViewInventory = Record<string, CarViewInventoryEntry>;

function meshTriangles(mesh: THREE.Mesh): number {
  const geometry = mesh.geometry;
  if (!geometry) return 0;
  const count = geometry.index
    ? geometry.index.count
    : geometry.attributes.position?.count ?? 0;
  return Math.round(count / 3);
}

/**
 * Inventory one view, or the whole roster when called with no argument.
 * Works headless: canvas textures are guarded, so a test or coordinator
 * script can build views in Node and read real geometry counts.
 */
export function carViewStats(view: CarView): CarViewStats;
export function carViewStats(): CarViewInventory;
export function carViewStats(view?: CarView): CarViewStats | CarViewInventory {
  if (!view) return carViewInventory();
  const stats: CarViewStats = {
    carId: view.getCarId(),
    ghost: view.isGhost(),
    detailLevel: view.getDetailLevel(),
    effectiveDetailLevel: view.getEffectiveDetailLevel(),
    triangles: 0,
    drawCalls: 0,
    totalTriangles: 0,
    totalDrawCalls: 0,
    byBucket: {}
  };
  view.group.traverse((object) => {
    const mesh = object as THREE.Mesh;
    if (!mesh.isMesh) return;
    const triangles = meshTriangles(mesh);
    stats.totalTriangles += triangles;
    stats.totalDrawCalls += 1;
    let visible = true;
    let node: THREE.Object3D | null = mesh;
    while (node && node !== view.group.parent) {
      if (!node.visible) { visible = false; break; }
      if (node === view.group) break;
      node = node.parent;
    }
    if (!visible) return;
    stats.triangles += triangles;
    stats.drawCalls += 1;
    const bucket = mesh.name || "unnamed";
    const entry = stats.byBucket[bucket] ?? { triangles: 0, drawCalls: 0 };
    entry.triangles += triangles;
    entry.drawCalls += 1;
    stats.byBucket[bucket] = entry;
  });
  return stats;
}

/**
 * Build every car at High, Medium, Low and as a ghost, read the counts
 * and dispose the builds. Intended for tests, budget checks and reports,
 * not for per frame use.
 */
export function carViewInventory(
  carIds: string[] = ["kaze-gt", "sakura-rz", "toro-v12", "mistral-w16"]
): CarViewInventory {
  const inventory: CarViewInventory = {};
  for (const carId of carIds) {
    const view = new CarView(carId);
    view.setDetailLevel(-1);
    const ultra = carViewStats(view);
    view.setDetailLevel(0);
    const high = carViewStats(view);
    view.setDetailLevel(1);
    const medium = carViewStats(view);
    view.setDetailLevel(2);
    const low = carViewStats(view);
    view.dispose();
    const ghostView = new CarView(carId, undefined, true);
    const ghost = carViewStats(ghostView);
    ghostView.dispose();
    inventory[carId] = { ultra, high, medium, low, ghost };
  }
  return inventory;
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
  private seeds: Float32Array;
  activeCount = 0;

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
    this.seeds = new Float32Array(capacity);
    for (let i = 0; i < capacity; i++) {
      this.positions[i * 3 + 1] = -100;
      this.seeds[i] = (i * 0.6180339887) % 1;
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(this.positions, 3).setUsage(THREE.DynamicDrawUsage));
    geometry.setAttribute("aColor", new THREE.BufferAttribute(this.colors, 4).setUsage(THREE.DynamicDrawUsage));
    geometry.setAttribute("aSize", new THREE.BufferAttribute(this.sizes, 1).setUsage(THREE.DynamicDrawUsage));
    geometry.setAttribute("aSeed", new THREE.BufferAttribute(this.seeds, 1));
    const material = new THREE.ShaderMaterial({
      uniforms: { uScale: { value: 640 } },
      transparent: true,
      depthWrite: false,
      blending,
      vertexShader: [
        "attribute vec4 aColor;",
        "attribute float aSize;",
        "attribute float aSeed;",
        "uniform float uScale;",
        "varying vec4 vColor;",
        "varying float vSeed;",
        "void main() {",
        "  vColor = aColor;",
        "  vSeed = aSeed;",
        "  vec4 mv = modelViewMatrix * vec4(position, 1.0);",
        "  gl_PointSize = clamp(aSize * uScale / max(1.0, -mv.z), 1.0, 232.0);",
        "  gl_Position = projectionMatrix * mv;",
        "}"
      ].join("\n"),
      fragmentShader: [
        "varying vec4 vColor;",
        "varying float vSeed;",
        "void main() {",
        // Irregular billow edge from angular harmonics, so a smoke
        // puff is a torn cloud, not a perfect radial disc. Seed
        // rotates the lobes per particle.
        "  vec2 pc = gl_PointCoord - vec2(0.5);",
        "  float ang = atan(pc.y, pc.x) + vSeed * 6.2831;",
        "  float lobe = 0.82 + 0.13 * sin(ang * 3.0 + vSeed * 17.0)",
        "    + 0.09 * sin(ang * 5.0 - vSeed * 29.0)",
        "    + 0.05 * sin(ang * 8.0 + vSeed * 41.0);",
        "  float d = length(pc) / max(0.55, lobe);",
        "  float falloff = smoothstep(0.52, 0.10, d);",
        "  float core = smoothstep(0.34, 0.0, d) * 0.35;",
        "  float a = vColor.a * clamp(falloff + core, 0.0, 1.0);",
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
    let alive = 0;
    for (let i = 0; i < this.capacity; i++) {
      if (this.life[i] <= 0) continue;
      alive++;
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
    this.activeCount = alive;
    const geometry = this.points.geometry;
    (geometry.attributes.position as THREE.BufferAttribute).needsUpdate = true;
    (geometry.attributes.aColor as THREE.BufferAttribute).needsUpdate = true;
    (geometry.attributes.aSize as THREE.BufferAttribute).needsUpdate = true;
  }
}

export class Effects {
  readonly group = new THREE.Group();
  private smoke = new ParticlePool(1, THREE.NormalBlending);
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
  private brakeSmokeAcc = 0;
  private popCooldown = 0;
  private spawnSide = 1;
  private specId = "";
  private spec: CarSpec = resolveSpec(undefined);
  /** Live particle counts for metrics and dataset. */
  smokeActive = 0;
  sparkActive = 0;
  private dims: Dims;
  private profile: Profile;

  constructor() {
    const spec = resolveSpec(undefined);
    this.spec = spec;
    this.specId = String(spec.id);
    this.profile = profileFor(this.specId);
    this.dims = computeDims(spec, this.profile);
    this.group.add(this.sparks.points);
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
    this.skidMesh.visible = false;
  }

  setParticleScale(scale: number): void {
    this.particleScale = clamp(scale, 0.2, 2);
  }

  private refreshSpec(specOrId?: CarSpec | CarId | string): void {
    if (specOrId === undefined) return;
    const id = typeof specOrId === "string" ? specOrId : String(specOrId.id);
    if (id === this.specId) return;
    const spec = resolveSpec(specOrId);
    this.spec = spec;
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

    // Thick asphalt drift smoke. Both rear tires emit, fronts join at
    // deep slip, and each emission is a layered pair: a dense low core
    // that hugs the contact patch and a larger billow that rises and
    // spreads downwind. Rate follows slip angle, feedback skid,
    // wheelspin, handbrake lock, and load, so a sustained drift builds
    // a wall of smoke while a brief slide only puffs. Loose surfaces
    // throw dust and mud through tireEffects instead, so white smoke
    // is cut hard there.
    const hardSurface = state.surface === "asphalt" ? 1 : state.surface === "concrete" ? 0.82 : 0.16;
    const slipDeg = Math.abs(state.slipAngle) * 57.2958;
    const driftAmount = clamp(
      Math.max(
        (state.feedbackSkid - 0.08) / 0.92,
        clamp((slipDeg - 4) / 22, 0, 1) * clamp(speed / 14, 0, 1),
        state.wheelSlip * clamp(1 - speed / 30, 0.25, 1),
        state.handbrakeLock * clamp(speed / 12, 0, 1)
      ),
      0, 1
    );
    let smokeRate = 0;
    if (speed > 2.2 && driftAmount > 0.04) {
      smokeRate = (20 + Math.pow(driftAmount, 1.35) * 205) *
        hardSurface * this.spec.smokeScale * clamp(speed / 16, 0.35, 1.15);
    }
    if (state.wheelSlip > 0.22 && speed < 14) {
      smokeRate = Math.max(smokeRate, 105 * state.wheelSlip * hardSurface * this.spec.smokeScale);
    }
    // Legacy drift smoke retired: TireEffectsSystem flipbook smoke
    // owns drift, launch, and brake cook emission. Running both
    // doubled overdraw against the GPU budget.
    smokeRate = 0;
    this.smokeAcc += smokeRate * step * this.particleScale;
    let smokeGuard = 0;
    while (this.smokeAcc >= 1 && smokeGuard < 40) {
      this.smokeAcc -= 1;
      smokeGuard++;
      this.spawnSide = -this.spawnSide;
      const front = driftAmount > 0.45 && Math.random() < 0.34;
      const side = this.spawnSide;
      const [x, z] = world(
        (front ? d.frontX : d.rearX) - 0.12,
        side * d.track / 2 + (Math.random() - 0.5) * 0.22
      );
      // Sunlit top, shaded core: shade varies per puff and deepens
      // with density so the cloud has volume instead of one flat grey.
      const shade = 0.52 + Math.random() * 0.30 - driftAmount * 0.08;
      const backX = -state.vx * 0.16 - fx * (0.5 + driftAmount * 1.6);
      const backZ = -state.vz * 0.16 - fz * (0.5 + driftAmount * 1.6);
      const outX = rx * side * (0.5 + Math.random() * 1.1 + driftAmount * 0.8);
      const outZ = rz * side * (0.5 + Math.random() * 1.1 + driftAmount * 0.8);
      // Dense core at the patch.
      this.smoke.spawn({
        x, y: state.y + 0.13 + Math.random() * 0.1, z,
        vx: backX + outX, vy: 0.35 + Math.random() * 0.55, vz: backZ + outZ,
        life: 0.75 + Math.random() * 0.65 + driftAmount * 0.45,
        size: (0.34 + Math.random() * 0.26 + driftAmount * 0.22) * sizeScale,
        growth: 1.05 + driftAmount * 0.55,
        alpha: (0.27 + driftAmount * 0.22) * (front ? 0.75 : 1),
        r: shade, g: shade * 0.995, b: shade * 0.985,
        drag: 1.45, buoy: 0.55, gravity: 0
      });
      // Billow layer, larger and softer, only once the drift is real.
      if (driftAmount > 0.22 && Math.random() < 0.46) {
        const billowShade = shade + 0.10 + Math.random() * 0.1;
        this.smoke.spawn({
          x: x - fx * 0.25, y: state.y + 0.28 + Math.random() * 0.22, z: z - fz * 0.25,
          vx: backX * 0.8 + outX * 1.25, vy: 0.75 + Math.random() * 0.9,
          vz: backZ * 0.8 + outZ * 1.25,
          life: 1.0 + Math.random() * 0.8 + driftAmount * 0.5,
          size: (0.62 + Math.random() * 0.45 + driftAmount * 0.4) * sizeScale,
          growth: 1.25 + driftAmount * 0.65,
          alpha: 0.18 + driftAmount * 0.17,
          r: billowShade, g: billowShade * 0.995, b: billowShade * 0.99,
          drag: 1.15, buoy: 0.95, gravity: 0
        });
      }
    }
    if (this.smokeAcc > 6) this.smokeAcc = 6;

    // Dust kicked up on loose surfaces, tinted by the surface kind.
    // Loose surface dust retired: tireEffects mud spray owns it now,
    // running both doubled the cloud and hid the roostertail shape.
    let dustRate = 0;
    this.dustAcc += dustRate * step * this.particleScale;
    const dustColor = state.surface === "grass" ? [0.52, 0.60, 0.38]
      : state.surface === "dirt" ? [0.58, 0.44, 0.30]
      : [0.70, 0.62, 0.48];
    let dustGuard = 0;
    while (this.dustAcc >= 1 && dustGuard < 24) {
      dustGuard++;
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
        growth: 1.55, alpha: 0.22,
        r: dustColor[0] * vary, g: dustColor[1] * vary, b: dustColor[2] * vary,
        drag: 1.5, buoy: 0.55, gravity: 0
      });
    }

    // Nitro flame particles streaming from the exhaust tips.
    if (state.nitroActive) {
      this.nitroAcc += 115 * step * this.particleScale;
      const tips = exhaustLayout(d, this.profile);
      let nitroGuard = 0;
      while (this.nitroAcc >= 1 && nitroGuard < 24) {
        nitroGuard++;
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

    // Exhaust bang burst: sparks, flame lick particles, and a dark
    // puff from every tip, scaled by the sim bang pulse and the car
    // tune. Cooldown keeps crackle bursts discrete.
    this.popCooldown -= step;
    const bang = clamp(state.exhaustBang ?? 0, 0, 1);
    const flame = clamp(state.exhaustFlame ?? state.exhaustPop ?? 0, 0, 1);
    if (bang > 0.22 && this.popCooldown <= 0) {
      this.popCooldown = 0.07;
      const tune = this.spec.exhaustFlame;
      for (const tip of exhaustLayout(d, this.profile)) {
        const [x, z] = world(d.tailX - 0.14, tip.z);
        const sparkCount = Math.round((5 + bang * 11) * this.particleScale);
        for (let i = 0; i < sparkCount; i++) {
          const back = (6 + Math.random() * 9) * tune;
          const heat = Math.random();
          this.sparks.spawn({
            x, y: state.y + tip.y + (Math.random() - 0.5) * 0.03, z,
            vx: -fx * back + rx * (Math.random() - 0.5) * 2.6 + state.vx * 0.32,
            vy: (Math.random() - 0.35) * 2.0,
            vz: -fz * back + rz * (Math.random() - 0.5) * 2.6 + state.vz * 0.32,
            life: 0.14 + Math.random() * 0.24,
            size: (0.07 + Math.random() * 0.09) * (0.8 + bang * 0.5),
            growth: -0.22, alpha: 0.95,
            r: 1, g: heat < 0.35 ? 0.9 : heat < 0.75 ? 0.58 : 0.3,
            b: heat < 0.35 ? 0.55 : 0.12,
            drag: 0.7, buoy: 0, gravity: 4.2
          });
        }
        // Flame lick particles stretch the cone tongue with motion.
        const lickCount = Math.round((3 + flame * 7) * this.particleScale);
        for (let i = 0; i < lickCount; i++) {
          const back = (8 + Math.random() * 7) * tune;
          const blue = state.nitroActive && Math.random() < 0.45;
          this.sparks.spawn({
            x, y: state.y + tip.y, z,
            vx: -fx * back + rx * (Math.random() - 0.5) * 1.1 + state.vx * 0.35,
            vy: (Math.random() - 0.5) * 0.8,
            vz: -fz * back + rz * (Math.random() - 0.5) * 1.1 + state.vz * 0.35,
            life: 0.12 + Math.random() * 0.16,
            size: (0.16 + Math.random() * 0.16) * tune,
            growth: 1.6, alpha: 0.75,
            r: blue ? 0.35 : 1, g: blue ? 0.65 : 0.55 + Math.random() * 0.3,
            b: blue ? 1 : 0.16,
            drag: 1.1, buoy: 0.4, gravity: 0
          });
        }
      }
    }

    // Brake smoke: hot discs cook pad material off through the
    // wheel arch. Emission per wheel follows its own heat, rises
    // out of the arch, and keeps going after the car stops, which
    // is when it reads best. Pooled in the same smoke system, hard
    // guard per frame, particle scale applies.
    const brakeHeat = state.brakeHeat ?? [0, 0, 0, 0];
    let brakeRate = 0;
    for (let i = 0; i < 4; i++) {
      brakeRate += clamp((brakeHeat[i] - 0.55) / 0.45, 0, 1) * 26;
    }
    brakeRate = 0; // retired, see drift smoke note above
    this.brakeSmokeAcc += brakeRate * step * this.particleScale;
    let brakeGuard = 0;
    while (this.brakeSmokeAcc >= 1 && brakeGuard < 12) {
      this.brakeSmokeAcc -= 1;
      brakeGuard++;
      // Pick a hot wheel weighted by heat.
      let pick = Math.random() * Math.max(0.0001, brakeRate);
      let wheel = 0;
      for (let i = 0; i < 4; i++) {
        pick -= clamp((brakeHeat[i] - 0.55) / 0.45, 0, 1) * 26;
        if (pick <= 0) { wheel = i; break; }
        wheel = i;
      }
      const front = wheel < 2;
      const side = wheel % 2 === 0 ? -1 : 1;
      const [x, z] = world(
        (front ? d.frontX : d.rearX) + (Math.random() - 0.5) * 0.18,
        side * (d.track / 2 + 0.06));
      const shade = 0.62 + Math.random() * 0.22;
      this.smoke.spawn({
        x, y: state.y + 0.34 + Math.random() * 0.16, z,
        vx: -state.vx * 0.10 + rx * side * (0.25 + Math.random() * 0.4),
        vy: 0.85 + Math.random() * 0.75,
        vz: -state.vz * 0.10 + rz * side * (0.25 + Math.random() * 0.4),
        life: 0.9 + Math.random() * 0.8,
        size: (0.20 + Math.random() * 0.16) * sizeScale,
        growth: 1.35, alpha: 0.30,
        r: shade, g: shade * 0.99, b: shade * 0.98,
        drag: 1.25, buoy: 1.15, gravity: 0
      });
    }
    if (this.brakeSmokeAcc > 4) this.brakeSmokeAcc = 4;

    this.smoke.update(step);
    this.sparks.update(step);
    this.smokeActive = this.smoke.activeCount;
    this.sparkActive = this.sparks.activeCount;
    // Skid quads retired: tireEffects ribbon marks own road marks now.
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
