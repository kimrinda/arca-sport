import * as THREE from "three";

// Shared materials for the original Modern Rural Japan dressing module
// (japanWorld.ts). Everything here is procedural and brand free: vertex
// colors carry the palette, and the only textures are small canvas signs
// with neutral English wording drawn at build time. One material set is
// shared by every sector chunk so the whole dressing layer stays at a
// handful of shader programs no matter how many props are placed.
//
// Canvas textures are guarded for non DOM runtimes (headless tests):
// when no document exists the sign materials fall back to flat colors.

export interface JapanMaterials {
  /** Main merged prop material. Vertex colors carry walls, roofs, timber. */
  solid: THREE.MeshStandardMaterial;
  /** Window glass band material, slightly emissive so it reads at dusk. */
  glass: THREE.MeshStandardMaterial;
  /** Lit panels, vending fronts, reflectors, lantern windows. Vertex colored. */
  emissive: THREE.MeshBasicMaterial;
  /** Rice paddy and canal water. Vertex colored tint over sky reflection. */
  water: THREE.MeshStandardMaterial;
  /** Curve mirror faces. */
  mirror: THREE.MeshStandardMaterial;
  /** Red braking strips laid on the road surface. */
  braking: THREE.MeshStandardMaterial;
  /** Utility wires. */
  wire: THREE.LineBasicMaterial;
  /** Far snow peak backdrop. Fog is off, aerial haze is baked in vertex color. */
  backdrop: THREE.MeshStandardMaterial;
  /** Gantry direction sign face ("Mountain Pass 2 km"). */
  gantrySign: THREE.MeshStandardMaterial;
  /** Convenience store sign band and pole sign. Original, no brand. */
  martSign: THREE.MeshBasicMaterial;
  dispose(): void;
}

function makeCanvasTexture(
  width: number,
  height: number,
  draw: (ctx: CanvasRenderingContext2D, w: number, h: number) => void
): THREE.Texture | null {
  if (typeof document === "undefined") return null;
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  draw(ctx, width, height);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 4;
  return texture;
}

function gantryTexture(): THREE.Texture | null {
  return makeCanvasTexture(512, 160, (ctx, w, h) => {
    // Deep green direction board with a white border, neutral English only.
    ctx.fillStyle = "#14532d";
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = "#f4f6f2";
    ctx.lineWidth = 6;
    ctx.strokeRect(8, 8, w - 16, h - 16);
    ctx.fillStyle = "#f4f6f2";
    ctx.font = "700 52px system-ui, sans-serif";
    ctx.textBaseline = "middle";
    ctx.fillText("Mountain Pass", 34, h / 2 - 30);
    ctx.font = "600 42px system-ui, sans-serif";
    ctx.fillText("2 km", 34, h / 2 + 34);
    // Up arrow on the right side.
    const ax = w - 78;
    const ay = h / 2;
    ctx.beginPath();
    ctx.moveTo(ax, ay - 52);
    ctx.lineTo(ax + 34, ay - 6);
    ctx.lineTo(ax + 13, ay - 6);
    ctx.lineTo(ax + 13, ay + 52);
    ctx.lineTo(ax - 13, ay + 52);
    ctx.lineTo(ax - 13, ay - 6);
    ctx.lineTo(ax - 34, ay - 6);
    ctx.closePath();
    ctx.fill();
  });
}

function martTexture(): THREE.Texture | null {
  return makeCanvasTexture(512, 128, (ctx, w, h) => {
    // Original convenience store band: warm white field, teal and amber
    // stripes, plain English wording. No real world brand is referenced.
    ctx.fillStyle = "#f7f4ec";
    ctx.fillRect(0, 0, w, h);
    ctx.fillStyle = "#0e7c7b";
    ctx.fillRect(0, 0, w, 22);
    ctx.fillStyle = "#e8a13a";
    ctx.fillRect(0, h - 22, w, 22);
    ctx.fillStyle = "#173f3e";
    ctx.font = "800 58px system-ui, sans-serif";
    ctx.textBaseline = "middle";
    ctx.fillText("MART 24", 30, h / 2 + 2);
    ctx.font = "600 30px system-ui, sans-serif";
    ctx.fillStyle = "#0e7c7b";
    ctx.fillText("OPEN", w - 132, h / 2 + 2);
  });
}

export function createJapanMaterials(): JapanMaterials {
  const gantryTex = gantryTexture();
  const martTex = martTexture();

  const solid = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.88,
    metalness: 0.02
  });
  const glass = new THREE.MeshStandardMaterial({
    color: 0x9fc4d4,
    roughness: 0.1,
    metalness: 0.15,
    transparent: true,
    opacity: 0.72,
    emissive: 0x2c4652,
    emissiveIntensity: 0.55,
    envMapIntensity: 1.1
  });
  const emissive = new THREE.MeshBasicMaterial({ vertexColors: true });
  const water = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.12,
    metalness: 0.05,
    transparent: true,
    opacity: 0.84,
    envMapIntensity: 1.25,
    polygonOffset: true,
    polygonOffsetFactor: -1,
    polygonOffsetUnits: -1
  });
  const mirror = new THREE.MeshStandardMaterial({
    color: 0xdfe9ee,
    roughness: 0.1,
    metalness: 0.85,
    envMapIntensity: 1.3
  });
  const braking = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.92,
    metalness: 0,
    polygonOffset: true,
    polygonOffsetFactor: -2,
    polygonOffsetUnits: -2
  });
  const wire = new THREE.LineBasicMaterial({
    color: 0x23272b,
    transparent: true,
    opacity: 0.55
  });
  const backdrop = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 1,
    metalness: 0,
    flatShading: true,
    fog: false
  });
  const gantrySign = new THREE.MeshStandardMaterial({
    color: gantryTex ? 0xffffff : 0x14532d,
    roughness: 0.6,
    metalness: 0.05
  });
  if (gantryTex) gantrySign.map = gantryTex;
  const martSign = new THREE.MeshBasicMaterial({
    color: martTex ? 0xffffff : 0xf7f4ec
  });
  if (martTex) martSign.map = martTex;

  const all: Array<{ dispose(): void }> = [
    solid, glass, emissive, water, mirror, braking, wire, backdrop,
    gantrySign, martSign
  ];
  if (gantryTex) all.push(gantryTex);
  if (martTex) all.push(martTex);

  return {
    solid,
    glass,
    emissive,
    water,
    mirror,
    braking,
    wire,
    backdrop,
    gantrySign,
    martSign,
    dispose() {
      for (const item of all) item.dispose();
    }
  };
}
